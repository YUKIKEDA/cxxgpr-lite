// SPDX-License-Identifier: Apache-2.0
/// @file persist_distance.cpp
/// @brief 距離指定モデル（FittedDistanceGpr および LoadedDistanceGpr）の保存と読み込み。
/// @details 通常の学習データに加えて config.json の distance セクションと各距離スロットにつき 1 つの
/// 下三角パック済みテンソルを書き出し、新規発行スロットでカーネルを再構築し、
/// 保存済みテーブルを再検証して保存済み因子を採用するか再分解することでモデルを復元する。

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/optimizer/optimizer.hpp"
#include "cxxgpr/persist/persist.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "checkpoint_io.hpp"
#include "config_json.hpp"
#include "persist_common.hpp"
#include "kernel/distance_desc.hpp"
#include "linalg/rfp.hpp"
#include "persist/save_id.hpp"
#include "safetensors.hpp"

namespace cxxgpr::persist
{

    namespace
    {
        /// @brief オーバーフローせずにパック済み下三角の長さ n (n + 1) / 2 を計算する。
        /// @param[in] n 対称行列の次数。
        /// @return パック長。std::size_t に収まらない場合は GprError。
        /// @retval GprErrorCode::SizeOverflow n (n + 1) / 2 が std::size_t を超える場合。
        [[nodiscard]] std::expected<std::size_t, GprError> checked_packed_length(std::size_t n)
        {
            if (n == std::numeric_limits<std::size_t>::max())
            {
                return std::unexpected(GprError::size_overflow());
            }
            // 結果が収まる限り積が正確になるよう、偶数の因数を先に 2 で割る。
            return (n % 2U == 0U) ? checked_mul(n / 2U, n + 1U) : checked_mul(n, (n + 1U) / 2U);
        }

        /// @brief スパンの全要素が有限であるかを返す。
        /// @tparam T 浮動小数点要素型。
        /// @param[in] s 走査対象のスパン。
        /// @return NaN または無限大の要素が 1 つもなければ true。
        template <typename T> [[nodiscard]] bool all_finite(std::span<const T> s) noexcept
        {
            return std::ranges::all_of(s, [](T v) { return std::isfinite(v); });
        }

        /// @brief 指定された格納精度のテンソルを読み込み、double へ拡幅する。
        /// @param[in] st マップ済みの safetensors ファイル。
        /// @param[in] name テンソル名。
        /// @param[in] shape 期待されるシェイプ。
        /// @param[in] as_double F64 テンソルを読む場合は true、F32 テンソルを読む場合は false。
        /// @return double 値列。テンソルが欠落しているかシェイプ／dtype が異なる場合は GprError。
        [[nodiscard]] std::expected<std::vector<double>, GprError> read_widened(
            const detail::MappedSafetensors& st,
            std::string_view name,
            std::span<const std::size_t> shape,
            bool as_double
        )
        {
            if (as_double)
            {
                auto sp = st.read_f64(name, shape);
                if (!sp.has_value())
                {
                    return std::unexpected(std::move(sp).error());
                }
                return std::vector<double>(sp->begin(), sp->end());
            }
            auto sp = st.read_f32(name, shape);
            if (!sp.has_value())
            {
                return std::unexpected(std::move(sp).error());
            }
            return std::vector<double>(sp->begin(), sp->end());
        }

        /// @brief 下三角パック済みテーブルを完全な対称 n x n 行列へ展開する。
        /// @param[in] packed 対角成分を含む列ごとのパック済み値列。
        /// @param[in] n テーブルの次数。
        /// @param[out] full 列優先で格納される n * n 値の出力先。
        void unpack_symmetric(std::span<const double> packed, std::size_t n, double* full) noexcept
        {
            std::size_t pos = 0;
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t i = j; i < n; ++i)
                {
                    const double v = packed[pos++];
                    full[(j * n) + i] = v;
                    full[(i * n) + j] = v;
                }
            }
        }

        /// @brief 予測結果を double へ変換する。
        /// @tparam T 変換元スカラー型。
        /// @param[in] p モデルスカラー型の予測結果。
        /// @return double 型の予測結果。
        template <typename T> [[nodiscard]] Prediction<double> widen(const Prediction<T>& p)
        {
            Prediction<double> out;
            out.mean.assign(p.mean.begin(), p.mean.end());
            out.variance.assign(p.variance.begin(), p.variance.end());
            out.variance_kind = p.variance_kind;
            return out;
        }

        /// @brief エラーを保持したまま expected 結果の値を double へ拡幅する。
        /// @tparam T 変換元値型。
        /// @param[in] r モデルスカラー型の結果。
        /// @return double 型の結果。
        template <typename T>
        [[nodiscard]] auto widen_result(std::expected<T, GprError> r) -> std::expected<decltype(widen(*r)), GprError>
        {
            if (!r.has_value())
            {
                return std::unexpected(std::move(r).error());
            }
            return widen(*r);
        }

    }  // namespace

    namespace detail
    {

        /// @brief 距離指定モデルのチェックポイントを検証しアトミックに書き出す。
        /// @details 次元と全テンソルの有限性を検査し、distance セクション付きで config.json をシリアライズし、
        /// 各距離テーブルの下三角を d2.<k> テンソルへパックして、
        /// ステージング用一時ファイル経由で両ファイルを書き出す。
        /// @param[in] input 借用したモデル記述。
        /// @param[in] dir 必要に応じて作成される出力先ディレクトリ。
        /// @param[in] registry 未使用（座標モデルとの対称性のため保持）。
        /// @return 成功時は空の expected、検証・シリアライズ・I/O 失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput 学習点が存在しない、または座標がモードと一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput 永続化対象の値が NaN または無限大の場合。
        /// @retval GprErrorCode::PersistFailed シリアライズ、ディレクトリ作成、または書き込みに失敗した場合。
        std::expected<void, GprError> save_distance_model_impl(
            const DistanceSaveInput& input,
            const std::filesystem::path& dir,
            [[maybe_unused]] const PersistRegistry& registry
        )
        {
            const bool missing_store = std::visit([](const auto* p) noexcept { return p == nullptr; }, input.store);
            if (missing_store)
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::NotPersistable,
                        "supplied-distance model trained without retained distances cannot be saved"
                    )
                );
            }
            const bool with_points = std::holds_alternative<const DistanceKernel<WithPoints>*>(input.kernel);
            if (input.n_train == 0U || with_points != (input.n_features > 0U) || input.y_raw.size() != input.n_train
                || input.x_raw.size() != input.n_train * input.n_features)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (!all_finite(input.x_raw) || !all_finite(input.y_raw)
                || !all_finite(input.l_f64) || !all_finite(input.l_f32) || !all_finite(input.alpha_f64)
                || !all_finite(input.alpha_f32))
            {
                return std::unexpected(GprError::non_finite_input());
            }

            const cxxgpr::detail::DistanceKernelDesc desc = std::visit([](const auto* kernel) {
                return cxxgpr::detail::describe_distance_kernel(*kernel);
            }, input.kernel);
            auto cfg_str = serialize_distance_config_json(input, desc);
            if (!cfg_str.has_value())
            {
                return std::unexpected(std::move(cfg_str).error());
            }

            // 各距離テーブルの下三角をパックする。格納スカラー型によりテンソルの dtype が決まる。
            std::vector<std::vector<double>> packed_f64;
            std::vector<std::vector<float>> packed_f32;
            if (const auto* const* s64 = std::get_if<const CheckedDistanceStore<double>*>(&input.store))
            {
                packed_f64 = cxxgpr::detail::export_packed_distance_tables(**s64);
            }
            else
            {
                packed_f32 = cxxgpr::detail::export_packed_distance_tables(
                    *std::get<const CheckedDistanceStore<float>*>(input.store)
                );
            }

            const std::size_t n = input.n_train;
            const auto packed_len_or = checked_packed_length(n);
            if (!packed_len_or.has_value())
            {
                return std::unexpected(packed_len_or.error());
            }
            const std::size_t packed_len = *packed_len_or;
            std::vector<std::string> names;
            names.reserve(desc.slots.size());
            for (std::size_t k = 0; k < desc.slots.size(); ++k)
            {
                names.push_back("d2." + std::to_string(k));
            }

            std::vector<TensorWriteView> tensors;
            if (input.n_features > 0U)
            {
                tensors.push_back(
                    TensorWriteView{
                        .name = "x",
                        .dtype = TensorDtype::F64,
                        .shape = {n, input.n_features},
                        .bytes = detail::as_bytes(input.x_raw)
                }
                );
            }
            tensors.push_back(
                TensorWriteView{.name = "y", .dtype = TensorDtype::F64, .shape = {n}, .bytes = detail::as_bytes(input.y_raw)}
            );
            if (input.has_factor)
            {
                const bool l_double = !input.l_f64.empty();
                tensors.push_back(
                    TensorWriteView{
                        .name = "l",
                        .dtype = l_double ? TensorDtype::F64 : TensorDtype::F32,
                        .shape = {packed_len},
                        .bytes = l_double ? detail::as_bytes(input.l_f64) : detail::as_bytes(input.l_f32)
                    }
                );
                const bool a_double = !input.alpha_f64.empty();
                tensors.push_back(
                    TensorWriteView{
                        .name = "alpha",
                        .dtype = a_double ? TensorDtype::F64 : TensorDtype::F32,
                        .shape = {n},
                        .bytes = a_double ? detail::as_bytes(input.alpha_f64) : detail::as_bytes(input.alpha_f32)
                    }
                );
            }
            for (std::size_t k = 0; k < desc.slots.size(); ++k)
            {
                std::vector<std::size_t> shape{packed_len};
                if (const auto ard_dims = desc.slots[k].ard_dims; ard_dims.has_value())
                {
                    shape = {*ard_dims, packed_len};
                }
                const bool as_double = !packed_f64.empty();
                tensors.push_back(
                    TensorWriteView{
                        .name = names[k],
                        .dtype = as_double ? TensorDtype::F64 : TensorDtype::F32,
                        .shape = std::move(shape),
                        .bytes = as_double ? detail::as_bytes(std::span<const double>(packed_f64[k]))
                                           : detail::as_bytes(std::span<const float>(packed_f32[k]))
                    }
                );
            }

            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec)
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Io, "failed to create target persistence directory")
                );
            }
            const std::string sid = compute_save_id(*cfg_str, tensors);
            auto cfg_with_id = add_save_id_to_config_json(*cfg_str, sid);
            if (!cfg_with_id.has_value())
            {
                return std::unexpected(std::move(cfg_with_id).error());
            }
            return write_checkpoint_files(dir, *cfg_with_id, tensors, sid);
        }

    }  // namespace detail

    /// @brief 距離指定モデルの復元状態（保存精度における学習済みモデル）。
    /// @tparam C 距離モード。
    template <DistanceModeConcept C> struct LoadedDistanceGpr<C>::Impl
    {
        /// @brief チェックポイントに記録された精度ポリシーの学習済みモデル。
        using Model = std::variant<FittedDistanceGpr<optimizer::NelderMead, C>>;
        /// @brief 保存精度の学習済みモデル。
        Model model;
        /// @brief 学習点数。
        std::size_t n{0};
        /// @brief 座標次元数。
        std::size_t d{0};
        /// @brief 因子と重みがチェックポイントから読み込まれたかどうか。
        bool has_factor{false};
        /// @brief 倍精度因子が所有コピーではなくメモリマップドチェックポイントを参照しているかどうか。
        bool has_mmap_factor{false};
        /// @brief config.json から復元された省略可能な最適化器設定。
        std::optional<detail::OptimizerVariant> optimizer;
        /// @brief 検査／ログ出力用の、永続化された最適化器セクションのコンパクトな JSON テキスト。
        std::optional<std::string> optimizer_config_json;
    };

    namespace
    {

        /// @brief パース済みチェックポイントから精度ポリシー P の学習済みモデルを構築する。
        /// @tparam C 距離モード。
        /// @param[in,out] cfg パース済み設定（変換はモデルへムーブされる）。
        /// @param[in] kernel 学習済みハイパーパラメータを保持する再構築済みカーネル。
        /// @param[in] source チェックポイントから展開され kernel のスロットへバインドされた距離テーブル群。
        /// @param[in] x_raw 生の学習座標（DistanceOnly モデルでは空）。
        /// @param[in] y_raw 生の学習ターゲット。
        /// @param[in] st マップ済みのチェックポイントテンソル群。
        /// @param[in] keepalive マッピングを参照する倍精度因子によって保持されるマッピング所有者。
        /// @param[out] out_is_mmap `l` が @p st から直接メモリマップされたままの場合に true が設定される省略可能なフラグ。
        /// @return 学習済みモデル。保存済み因子またはテーブルが使用不能な場合は GprError。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<FittedDistanceGpr<optimizer::NelderMead, C>, GprError> build_fitted(
            detail::ParsedConfig& cfg,
            const DistanceKernel<C>& kernel,
            const DistanceSource& source,
            std::span<const double> x_raw,
            std::span<const double> y_raw,
            const detail::MappedSafetensors& st,
            const std::shared_ptr<const void>& keepalive,
            bool& out_is_mmap
        )
        {
            using Storage = float;
            using Refine = double;
            out_is_mmap = false;
            constexpr bool with_points = std::same_as<C, WithPoints>;
            const std::size_t n = cfg.n;
            const std::size_t d = cfg.d;
            if (!cfg.likelihood.has_value())
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Config, "missing likelihood configuration")
                );
            }
            const GaussianLikelihood likelihood = *cfg.likelihood;

            std::expected<cxxgpr::detail::DistanceFittedPayload<C>, GprError> payload =
                std::unexpected(GprError::empty_input());
            if (cfg.has_factor)
            {
                auto rfp_len = checked_rfp_size(n);
                if (!rfp_len.has_value())
                {
                    return std::unexpected(std::move(rfp_len).error());
                }
                const std::array<std::size_t, 1> rfp_shape{*rfp_len};
                const std::array<std::size_t, 1> a_shape{n};
                std::variant<std::span<const float>, std::span<const double>> l_var;
                std::span<const Refine> a_span;
                const auto dtype = st.dtype_of("l");
                if (!dtype.has_value())
                {
                    return std::unexpected(
                        GprError::persist_failed(PersistErrorKind::Tensor, "missing tensor in model.safetensors")
                    );
                }
                const bool load_as_f64 = (*dtype == detail::TensorDtype::F64);
                if (load_as_f64)
                {
                    auto l = st.read_f64("l", rfp_shape);
                    if (!l.has_value())
                    {
                        return std::unexpected(std::move(l).error());
                    }
                    l_var = *l;
                    out_is_mmap = true;
                }
                else
                {
                    auto l = st.read_f32("l", rfp_shape);
                    if (!l.has_value())
                    {
                        return std::unexpected(std::move(l).error());
                    }
                    l_var = *l;
                    out_is_mmap = false;
                }
                auto a = st.read_f64("alpha", a_shape);
                if (!a.has_value())
                {
                    return std::unexpected(std::move(a).error());
                }
                a_span = *a;
                std::shared_ptr<const transform::FittedInputTransform> x_fit;
                if constexpr (with_points)
                {
                    x_fit = std::shared_ptr<const transform::FittedInputTransform>(std::move(cfg.x_transform));
                }
                payload = cxxgpr::detail::assemble_distance_payload<C>(
                    kernel, likelihood, source, x_raw, d, y_raw, x_fit,
                    std::shared_ptr<const transform::FittedTargetTransform>(std::move(cfg.y_transform)), l_var, a_span,
                    out_is_mmap ? keepalive : nullptr
                );
            }
            else
            {
                // 保存済み因子がない場合は、保存されたハイパーパラメータで再分解する（最適化は行わない）。
                const cxxgpr::detail::DistanceTrainConfig<C> train_cfg{
                    .kernel = kernel,
                    .likelihood = likelihood,
                    .input_transform = *cfg.x_unfitted,
                    .target_transform = *cfg.y_unfitted,
                    .optimize = false,
                };
                std::optional<cxxgpr::detail::PointMatrixRef> x;
                if constexpr (with_points)
                {
                    x = cxxgpr::detail::PointMatrixRef(MatrixRef<double>(x_raw.data(), n, d, n));
                }
                payload = cxxgpr::detail::train_distance_payload<C>(
                    train_cfg, cxxgpr::detail::DistanceTableRef<Storage>(&source), x,
                    cxxgpr::detail::TargetSpanRef(y_raw), nullptr, nullptr
                );
            }
            if (!payload.has_value())
            {
                return std::unexpected(std::move(payload).error());
            }
            return detail::DistanceModelAccess::make<optimizer::NelderMead, C>(
                std::make_shared<const cxxgpr::detail::DistanceFittedPayload<C>>(std::move(*payload)),
                optimizer::NelderMead{}, std::move(cfg.x_unfitted), std::move(cfg.y_unfitted)
            );
        }

    }  // namespace

    /// @brief 距離指定チェックポイントを読み込む。
    /// @details config.json をパースし、新規発行スロットでカーネルを再構築し、通常のテーブル検証を通じて
    /// 保存済み d2.<k> テーブルを検証・展開して、保存精度の学習済みモデルを復元する。
    /// @tparam C 呼び出し側が期待する距離モード。
    /// @param[in] dir config.json と model.safetensors を格納するディレクトリ。
    /// @param[in] registry カスタムカーネルおよび変換を再生成するレジストリ。
    /// @return 読み込み済みモデル、または GprError。
    /// @retval GprErrorCode::PersistFailed ファイルが読めない・不正である、テンソルが欠落している、または
    /// チェックポイントが別種別のモデルを保持している場合。
    /// @retval GprErrorCode::UnsupportedPersistVersion フォーマットバージョンがサポート対象外の場合。
    /// @retval GprErrorCode::InvalidDistance 保存済み距離テーブルが非有限、負値、または
    /// 非ゼロ対角成分を持つ場合。
    template <DistanceModeConcept C>
    std::expected<LoadedDistanceGpr<C>, GprError> LoadedDistanceGpr<C>::load(
        const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        constexpr bool with_points = std::same_as<C, WithPoints>;
        auto cfg = detail::parse_distance_config_json(dir / "config.json", registry);
        if (!cfg.has_value())
        {
            return std::unexpected(std::move(cfg).error());
        }
        if (cfg->distance_with_points != with_points)
        {
            return std::unexpected(
                GprError::persist_failed(
                    PersistErrorKind::WrongModel,
                    with_points ? "checkpoint is a distance-only model; load it with LoadedDistanceGpr<DistanceOnly>"
                                : "checkpoint is a with-points model; load it with LoadedDistanceGpr<WithPoints>"
                )
            );
        }
        auto st = detail::open_paired_safetensors(dir, cfg->save_id);
        if (!st.has_value())
        {
            return std::unexpected(std::move(st).error());
        }
        const std::size_t n = cfg->n;
        const std::size_t d = cfg->d;
        const std::array<std::size_t, 1> y_shape{n};
        auto y_sp = (*st)->read_f64("y", y_shape);
        if (!y_sp.has_value())
        {
            return std::unexpected(std::move(y_sp).error());
        }
        std::span<const double> x_sp;
        if constexpr (with_points)
        {
            const std::array<std::size_t, 2> x_shape{n, d};
            auto x = (*st)->read_f64("x", x_shape);
            if (!x.has_value())
            {
                return std::unexpected(std::move(x).error());
            }
            x_sp = *x;
        }

        if (!cfg->distance_kernel.has_value())
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Config, "distance kernel is missing"));
        }
        const cxxgpr::detail::DistanceKernelDesc kernel_desc = *cfg->distance_kernel;
        auto kernel = cxxgpr::detail::build_distance_kernel<C>(kernel_desc);
        if (!kernel.has_value())
        {
            return std::unexpected(std::move(kernel).error());
        }

        // 保存されたすべてのテーブルを完全な対称行列へ展開し、新しいスロットへバインドする。
        const bool tables_f64 = false;
        // n は config.json 由来のため、メモリ確保の前に n に関するサイズ演算を検査する。
        const auto packed_len_or = checked_packed_length(n);
        if (!packed_len_or.has_value())
        {
            return std::unexpected(packed_len_or.error());
        }
        const std::size_t packed_len = *packed_len_or;
        const auto full_len = checked_mul(n, n);
        if (!full_len.has_value())
        {
            return std::unexpected(full_len.error());
        }
        const auto slots = kernel->slots();
        std::vector<std::vector<double>> matrices;
        std::vector<std::vector<MatrixRef<double>>> ard_refs(slots.size());
        DistanceSource source;
        for (std::size_t k = 0; k < slots.size(); ++k)
        {
            const std::string name = "d2." + std::to_string(k);
            const std::size_t dims = slots[k].ard_dims.value_or(1U);
            std::vector<std::size_t> shape{packed_len};
            if (slots[k].ard_dims.has_value())
            {
                shape = {dims, packed_len};
            }
            auto packed = read_widened(**st, name, shape, tables_f64);
            if (!packed.has_value())
            {
                return std::unexpected(std::move(packed).error());
            }
            const std::size_t first = matrices.size();
            for (std::size_t m = 0; m < dims; ++m)
            {
                std::vector<double> full(*full_len);
                unpack_symmetric(
                    std::span<const double>(packed->data() + (m * packed_len), packed_len), n, full.data()
                );
                matrices.push_back(std::move(full));
            }
            if (slots[k].ard_dims.has_value())
            {
                for (std::size_t m = 0; m < dims; ++m)
                {
                    ard_refs[k].emplace_back(matrices[first + m].data(), n, n, n);
                }
                source.bind_ard(slots[k].id, ard_refs[k]);
            }
            else
            {
                source.bind_scalar(slots[k].id, MatrixRef<double>(matrices[first].data(), n, n, n));
            }
        }

        // チェックポイントに保存された倍精度因子はマッピング経由で参照し、ペイロードがマッピングを生かし続ける。
        const std::shared_ptr<const void> keepalive = *st;
        bool has_mmap_factor = false;
        std::optional<typename Impl::Model> model;
        {
            auto m = build_fitted<C>(
                *cfg, *kernel, source, x_sp, *y_sp, **st, keepalive, has_mmap_factor
            );
            if (!m.has_value())
            {
                return std::unexpected(std::move(m).error());
            }
            model = typename Impl::Model(std::move(*m));
        }
        auto impl = std::make_unique<Impl>(Impl{
            .model = std::move(*model),
            .n = n,
            .d = d,
            .has_factor = cfg->has_factor,
            .has_mmap_factor = has_mmap_factor,
            .optimizer = std::move(cfg->optimizer),
            .optimizer_config_json = std::move(cfg->optimizer_config_json),
        });
        return LoadedDistanceGpr(std::move(impl));
    }

    /// @brief 復元状態をラップする。
    /// @tparam C 距離モード。
    /// @param[in] impl 復元状態。
    template <DistanceModeConcept C>
    LoadedDistanceGpr<C>::LoadedDistanceGpr(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief 読み込み済みモデルをコピー構築する（コピーは独立したクエリバッファを所有する）。
    /// @tparam C 距離モード。
    /// @param[in] other コピー元のモデル。
    template <DistanceModeConcept C>
    LoadedDistanceGpr<C>::LoadedDistanceGpr(const LoadedDistanceGpr& other) :
        impl_(std::make_unique<Impl>(*other.impl_))
    {
    }

    /// @brief 読み込み済みモデルをコピー代入する（コピーは独立したクエリバッファを所有する）。
    /// @tparam C 距離モード。
    /// @param[in] other コピー元のモデル。
    /// @return このモデル。
    template <DistanceModeConcept C>
    LoadedDistanceGpr<C>& LoadedDistanceGpr<C>::operator=(const LoadedDistanceGpr& other)
    {
        if (this != &other)
        {
            impl_ = std::make_unique<Impl>(*other.impl_);
        }
        return *this;
    }

    /// @brief 読み込み済みモデルをムーブ構築する。
    /// @tparam C 距離モード。
    /// @param[in] other ムーブ元のモデル。
    template <DistanceModeConcept C>
    LoadedDistanceGpr<C>::LoadedDistanceGpr(LoadedDistanceGpr&& other) noexcept = default;

    /// @brief 読み込み済みモデルをムーブ代入する。
    /// @tparam C 距離モード。
    /// @param[in] other ムーブ元のモデル。
    /// @return このモデル。
    template <DistanceModeConcept C>
    LoadedDistanceGpr<C>& LoadedDistanceGpr<C>::operator=(LoadedDistanceGpr&& other) noexcept = default;

    /// @brief 読み込み済みモデルを破棄する。
    /// @tparam C 距離モード。
    template <DistanceModeConcept C> LoadedDistanceGpr<C>::~LoadedDistanceGpr() = default;

    /// @brief 学習点数を返す。
    /// @tparam C 距離モード。
    /// @return 学習点数。
    template <DistanceModeConcept C> std::size_t LoadedDistanceGpr<C>::n() const noexcept
    {
        return impl_->n;
    }

    /// @brief 座標次元数を返す。
    /// @tparam C 距離モード。
    /// @return 座標次元数（DistanceOnly の場合は 0）。
    template <DistanceModeConcept C> std::size_t LoadedDistanceGpr<C>::d() const noexcept
    {
        return impl_->d;
    }
    /// @brief チェックポイントに因子と重みが含まれていたかどうかを返す。
    /// @tparam C 距離モード。
    /// @return 因子が保存されていた場合は true。
    template <DistanceModeConcept C> bool LoadedDistanceGpr<C>::has_factor() const noexcept
    {
        return impl_->has_factor;
    }

    /// @brief 因子がチェックポイントの読み取り専用メモリマップから読み込まれているかを返す。
    /// @tparam C 距離モード。
    /// @return 倍精度因子がマップ済みファイルを参照している場合は true。
    template <DistanceModeConcept C> bool LoadedDistanceGpr<C>::has_mmap_factor() const noexcept
    {
        return impl_->has_mmap_factor;
    }

    /// @brief 新規発行スロットを持つカーネルを返す。
    /// @tparam C 距離モード。
    /// @return 学習済みハイパーパラメータを保持するカーネル。
    template <DistanceModeConcept C> const DistanceKernel<C>& LoadedDistanceGpr<C>::kernel() const
    {
        return std::visit([](const auto& m) -> const DistanceKernel<C>& { return m.kernel(); }, impl_->model);
    }

    /// @brief 学習済みノイズ分散を持つ尤度を返す。
    /// @tparam C 距離モード。
    /// @return ガウス尤度。
    template <DistanceModeConcept C> const GaussianLikelihood& LoadedDistanceGpr<C>::likelihood() const
    {
        return std::visit([](const auto& m) -> const GaussianLikelihood& { return m.likelihood(); }, impl_->model);
    }

    /// @brief チェックポイントの config.json に最適化器設定が記録されていた場合は true を返す。
    /// @tparam C 距離モード。
    /// @return optimizer セクションが存在していた場合は true。
    template <DistanceModeConcept C> bool LoadedDistanceGpr<C>::has_optimizer() const noexcept
    {
        return impl_->optimizer.has_value();
    }

    /// @brief config.json に最適化器種別が存在すれば返す。
    /// @tparam C 距離モード。
    /// @return PersistOptimizerKind タグ、存在しない場合は std::nullopt。
    template <DistanceModeConcept C>
    std::optional<PersistOptimizerKind> LoadedDistanceGpr<C>::optimizer_kind() const noexcept
    {
        return detail::optimizer_kind_opt(impl_->optimizer);
    }

    /// @brief 永続化された最適化器セクションのコンパクトな JSON シリアライズ文字列を返す。
    /// @tparam C 距離モード。
    /// @return JSON テキストビュー、存在しない場合は std::nullopt。
    template <DistanceModeConcept C>
    std::optional<std::string_view> LoadedDistanceGpr<C>::optimizer_config_json() const noexcept
    {
        return detail::optimizer_config_json_opt(impl_->optimizer_config_json);
    }

    /// @brief 永続化されたカスタム最適化器の persist_id を返す。
    /// @tparam C 距離モード。
    /// @return カスタム最適化器の場合は識別子ビュー、それ以外は std::nullopt。
    template <DistanceModeConcept C>
    std::optional<std::string_view> LoadedDistanceGpr<C>::custom_optimizer_persist_id() const noexcept
    {
        return detail::custom_optimizer_persist_id_opt(impl_->optimizer);
    }

    /// @brief 永続化されたカスタム最適化器のシリアライズ済み状態文字列を返す。
    /// @tparam C 距離モード。
    /// @return カスタム最適化器の場合は状態文字列ビュー、それ以外は std::nullopt。
    template <DistanceModeConcept C>
    std::optional<std::string_view> LoadedDistanceGpr<C>::custom_optimizer_state_json() const noexcept
    {
        return detail::custom_optimizer_state_json_opt(impl_->optimizer);
    }

    /// @brief 永続化された最適化器記述子へのポインタを返す（存在しない場合は nullptr）。
    /// @tparam C 距離モード。
    /// @return OptimizerVariant への非所有ポインタ、または nullptr。
    template <DistanceModeConcept C>
    const detail::OptimizerVariant* LoadedDistanceGpr<C>::saved_optimizer() const noexcept
    {
        return impl_->optimizer.has_value() ? &*impl_->optimizer : nullptr;
    }

    namespace
    {

        /// @brief 解決済み最適化器ハンドルを用いて、有効な精度バリアントで LoadedDistanceGpr<C> を再学習する。
        /// @tparam C 距離モード。
        /// @tparam ImplT LoadedDistanceGpr<C>::Impl 型。
        /// @param[in] src 元の LoadedDistanceGpr<C>::Impl。
        /// @param[in] train 正方の学習距離テーブル群。
        /// @param[in] x 省略可能な学習座標（WithPoints の場合に指定）。
        /// @param[in] y 新しい学習ターゲット。
        /// @param[in] registry カスタム最適化器用のレジストリ。
        /// @return 成功時は新しい LoadedDistanceGpr<C>::Impl、失敗時は GprError。
        template <DistanceModeConcept C, typename ImplT>
        [[nodiscard]] std::expected<std::unique_ptr<ImplT>, GprError> refit_distance_impl(
            const ImplT& src,
            const DistanceSource& train,
            std::optional<cxxgpr::detail::PointMatrixRef> x,
            std::span<const double> y,
            const PersistRegistry& registry
        )
        {
            if (!src.optimizer.has_value())
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::Config, "checkpoint does not contain a persisted optimizer configuration"
                    )
                );
            }
            auto resolved = detail::resolve_optimizer_handle(*src.optimizer, registry);
            if (!resolved.has_value())
            {
                return std::unexpected(std::move(resolved).error());
            }
            auto& [handle, should_opt] = *resolved;
            auto cb = [](void* ctx, optimizer::Objective& obj,
                          std::span<const double> init) -> std::expected<optimizer::OptimizerResult, GprError>
            {
                return (*static_cast<CustomOptimizerHandle*>(ctx)).optimize(obj, init);
            };

            return std::visit(
                [&](const auto& m) -> std::expected<std::unique_ptr<ImplT>, GprError>
            {
                                using Storage = float;
                const auto& old_payload = *detail::DistanceModelAccess::payload(m);
                const cxxgpr::detail::DistanceTrainConfig<C> train_cfg{
                    .kernel = old_payload.kernel,
                    .likelihood = old_payload.likelihood,
                    .input_transform = detail::DistanceModelAccess::unfitted_input(m),
                    .target_transform = detail::DistanceModelAccess::unfitted_target(m),
                    .retain_distances = true,
                    .optimize = should_opt,
                    .use_change_indices = handle.uses_change_indices,
                };
                auto payload = cxxgpr::detail::train_distance_payload<C>(
                    train_cfg, cxxgpr::detail::DistanceTableRef<Storage>(&train), x, cxxgpr::detail::TargetSpanRef(y),
                    +cb, &handle
                );
                if (!payload.has_value())
                {
                    return std::unexpected(std::move(payload).error());
                }
                const std::size_t new_n = payload->n_train;
                const std::size_t new_d = payload->n_features;
                auto fitted = detail::DistanceModelAccess::make<optimizer::NelderMead, C>(
                    std::make_shared<const cxxgpr::detail::DistanceFittedPayload<C>>(std::move(*payload)),
                    optimizer::NelderMead{},
                    detail::DistanceModelAccess::unfitted_input(m).clone(),
                    detail::DistanceModelAccess::unfitted_target(m).clone()
                );
                return std::make_unique<ImplT>(ImplT{
                    .model = typename ImplT::Model(std::move(fitted)),
                    .n = new_n,
                    .d = new_d,
                    .has_factor = true,
                    .has_mmap_factor = false,
                    .optimizer = src.optimizer,
                    .optimizer_config_json = src.optimizer_config_json,
                });
            }, src.model
            );
        }

        /// @brief 因子テンソルを含めるか除外して LoadedDistanceGpr<C> を保存する。
        /// @tparam C 距離モード。
        /// @tparam ImplT LoadedDistanceGpr<C>::Impl 型。
        /// @param[in] impl 永続化対象の LoadedDistanceGpr<C>::Impl。
        /// @param[in] dir 出力先ディレクトリ。
        /// @param[in] registry 拡張レジストリ。
        /// @param[in] with_factor L および alpha テンソルを書き出すかどうか。
        /// @return 成功時は空の expected、失敗時は GprError。
        template <DistanceModeConcept C, typename ImplT>
        [[nodiscard]] std::expected<void, GprError> save_loaded_distance_impl(
            const ImplT& impl, const std::filesystem::path& dir, const PersistRegistry& registry, bool with_factor
        )
        {
            return std::visit(
                [&](const auto& m) -> std::expected<void, GprError>
            {
                                const auto& payload = *detail::DistanceModelAccess::payload(m);
                std::span<const double> l_f64;
                std::span<const float> l_f32;
                std::span<const double> alpha_f64;
                std::span<const float> alpha_f32;
                if (with_factor)
                {
                    if (m.uses_f64_factor())
                    {
                        l_f64 = payload.l_factor_f64.view();
                    }
                    else
                    {
                        l_f32 = payload.l_factor.view();
                    }
                    alpha_f64 = payload.alpha;
                }
                const detail::DistanceSaveInput input{
                    .n_train = payload.n_train,
                    .n_features = payload.n_features,
                    .has_factor = with_factor,
                    .kernel = &payload.kernel,
                    .store = payload.store.get(),
                    .likelihood = payload.likelihood,
                    .unfitted_input = detail::DistanceModelAccess::unfitted_input(m),
                    .fitted_input = payload.input_transform.get(),
                    .unfitted_target = detail::DistanceModelAccess::unfitted_target(m),
                    .fitted_target = *payload.target_transform,
                    .x_raw = payload.x_raw,
                    .y_raw = payload.y_raw,
                    .l_f64 = l_f64,
                    .l_f32 = l_f32,
                    .alpha_f64 = alpha_f64,
                    .alpha_f32 = alpha_f32,
                    .optimizer = impl.optimizer.has_value() ? &*impl.optimizer : nullptr,
                };
                return detail::save_distance_model_impl(input, dir, registry);
            }, impl.model
            );
        }

    }  // namespace

    /// @brief 永続化された最適化器を用いて DistanceOnly の LoadedDistanceGpr を再学習する。
    /// @tparam C 距離モード（DistanceOnly）。
    /// @param[in] train 新しい学習距離テーブル群。
    /// @param[in] y 新しい学習ターゲット。
    /// @param[in] registry カスタム最適化器用のレジストリ。
    /// @return 新しく学習された LoadedDistanceGpr。失敗時は *this を変更せず GprError を返す。
    template <DistanceModeConcept C>
    std::expected<LoadedDistanceGpr<C>, GprError> LoadedDistanceGpr<C>::refit(
        const DistanceSource& train, std::span<const double> y, const PersistRegistry& registry
    ) const
        requires std::same_as<C, DistanceOnly>
    {
        auto next = refit_distance_impl<C>(*impl_, train, std::nullopt, y, registry);
        if (!next.has_value())
        {
            return std::unexpected(std::move(next).error());
        }
        return LoadedDistanceGpr<C>(std::move(*next));
    }

    /// @brief 永続化された最適化器を用いて WithPoints の LoadedDistanceGpr を再学習する。
    /// @tparam C 距離モード（WithPoints）。
    /// @param[in] train 新しい学習距離テーブル群。
    /// @param[in] x 新しい学習座標。
    /// @param[in] y 新しい学習ターゲット。
    /// @param[in] registry カスタム最適化器用のレジストリ。
    /// @return 新しく学習された LoadedDistanceGpr。失敗時は *this を変更せず GprError を返す。
    template <DistanceModeConcept C>
    std::expected<LoadedDistanceGpr<C>, GprError> LoadedDistanceGpr<C>::refit(
        const DistanceSource& train, MatrixRef<double> x, std::span<const double> y, const PersistRegistry& registry
    ) const
        requires std::same_as<C, WithPoints>
    {
        auto next = refit_distance_impl<C>(*impl_, train, cxxgpr::detail::PointMatrixRef(x), y, registry);
        if (!next.has_value())
        {
            return std::unexpected(std::move(next).error());
        }
        return LoadedDistanceGpr<C>(std::move(*next));
    }

    /// @brief 型消去された LoadedDistanceGpr を因子なしで保存する。
    /// @tparam C 距離モード。
    /// @param[in] model 読み込み済みまたは再学習済みの距離指定モデル。
    /// @param[in] dir 出力先ディレクトリ。
    /// @param[in] registry 拡張レジストリ。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <DistanceModeConcept C>
    std::expected<void, GprError> save(
        const LoadedDistanceGpr<C>& model, const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        return save_loaded_distance_impl<C>(*model.impl_, dir, registry, false);
    }

    /// @brief 型消去された LoadedDistanceGpr を因子および重みとともに保存する。
    /// @tparam C 距離モード。
    /// @param[in] model 読み込み済みまたは再学習済みの距離指定モデル。
    /// @param[in] dir 出力先ディレクトリ。
    /// @param[in] registry 拡張レジストリ。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <DistanceModeConcept C>
    std::expected<void, GprError> save_with_factor(
        const LoadedDistanceGpr<C>& model, const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        return save_loaded_distance_impl<C>(*model.impl_, dir, registry, true);
    }

    /// @brief DistanceOnly モデルのクエリ点における平均と分散を予測する。
    /// @tparam C 距離モード。
    /// @param[in] cross kernel() のスロットへバインドされた学習点−クエリ点間距離テーブル群。
    /// @param[in] options 分散の選択オプション。
    /// @return double 型の予測結果、または GprError。
    template <DistanceModeConcept C>
    std::expected<Prediction<double>, GprError> LoadedDistanceGpr<C>::predict(
        const DistanceSource& cross, const PredictOptions& options
    ) const
        requires std::same_as<C, DistanceOnly>
    {
        return std::visit([&](const auto& m) { return widen_result(m.predict(cross, options)); }, impl_->model);
    }

    /// @brief WithPoints モデルのクエリ点における平均と分散を予測する。
    /// @tparam C 距離モード。
    /// @param[in] cross kernel() のスロットへバインドされた学習点−クエリ点間距離テーブル群。
    /// @param[in] xq クエリ座標（m x d）。
    /// @param[in] options 分散の選択オプション。
    /// @return double 型の予測結果、または GprError。
    template <DistanceModeConcept C>
    std::expected<Prediction<double>, GprError> LoadedDistanceGpr<C>::predict(
        const DistanceSource& cross, MatrixRef<double> xq, const PredictOptions& options
    ) const
        requires std::same_as<C, WithPoints>
    {
        return std::visit([&](const auto& m) { return widen_result(m.predict(cross, xq, options)); }, impl_->model);
    }

    /// @brief WithPoints モデルの float クエリ座標における平均と分散を予測する。
    /// @tparam C 距離モード。
    /// @param[in] cross kernel() のスロットへバインドされた学習点−クエリ点間距離テーブル群。
    /// @param[in] xq 単精度クエリ座標（m x d）。
    /// @param[in] options 分散の選択オプション。
    /// @return double 型の予測結果、または GprError。
    template <DistanceModeConcept C>
    std::expected<Prediction<double>, GprError> LoadedDistanceGpr<C>::predict(
        const DistanceSource& cross, MatrixRef<float> xq, const PredictOptions& options
    ) const
        requires std::same_as<C, WithPoints>
    {
        return std::visit([&](const auto& m) { return widen_result(m.predict(cross, xq, options)); }, impl_->model);
    }

    /// @brief 学習点における Leave-One-Out 予測を計算する。
    /// @tparam C 距離モード。
    /// @param[in] options 分散の選択オプション。
    /// @return double 型の Leave-One-Out 予測結果、または GprError。
    template <DistanceModeConcept C>
    std::expected<Prediction<double>, GprError> LoadedDistanceGpr<C>::loo_predict(const PredictOptions& options) const
    {
        return std::visit([&](const auto& m) { return widen_result(m.loo_predict(options)); }, impl_->model);
    }

    /// @brief 精度ポリシー P に対する共有学習済み状態を返す。
    /// @tparam C 距離モード。
    /// @return 共有学習済み状態。
    template <DistanceModeConcept C>
    std::shared_ptr<const cxxgpr::detail::DistanceFittedPayload<C>> LoadedDistanceGpr<C>::fitted_payload() const
    {
        const auto& shared =
            detail::DistanceModelAccess::payload(std::get<FittedDistanceGpr<optimizer::NelderMead, C>>(impl_->model));
        if (!shared->l_factor.is_mapped() && !shared->l_factor_f64.is_mapped())
        {
            return shared;
        }
        // 抽出されたモデルはマップ済みファイルに依存してはならないため、因子を所有ストレージへコピーする。
        auto owned = std::make_shared<cxxgpr::detail::DistanceFittedPayload<C>>(*shared);
        if (shared->l_factor.is_mapped())
        {
            const auto view = shared->l_factor.view();
            owned->l_factor.owned.assign(view.begin(), view.end());
            owned->l_factor.mapped = {};
            owned->l_factor.keepalive.reset();
        }
        if (shared->l_factor_f64.is_mapped())
        {
            const auto view = shared->l_factor_f64.view();
            owned->l_factor_f64.owned.assign(view.begin(), view.end());
            owned->l_factor_f64.mapped = {};
            owned->l_factor_f64.keepalive.reset();
        }
        return owned;
    }

    /// @brief 未学習座標変換のコピーを返す。
    /// @tparam C 距離モード。
    /// @return 複製された変換。
    template <DistanceModeConcept C>
    std::unique_ptr<transform::UnfittedInputTransform> LoadedDistanceGpr<C>::unfitted_input_clone() const
    {
        return std::visit([](const auto& m) {
            return detail::DistanceModelAccess::unfitted_input(m).clone();
        }, impl_->model);
    }

    /// @brief 未学習出力変換のコピーを返す。
    /// @tparam C 距離モード。
    /// @return 複製された変換。
    template <DistanceModeConcept C>
    std::unique_ptr<transform::UnfittedTargetTransform> LoadedDistanceGpr<C>::unfitted_target_clone() const
    {
        return std::visit([](const auto& m) {
            return detail::DistanceModelAccess::unfitted_target(m).clone();
        }, impl_->model);
    }

    template class LoadedDistanceGpr<DistanceOnly>;
    template class LoadedDistanceGpr<WithPoints>;

    template std::expected<void, GprError> save<DistanceOnly>(
        const LoadedDistanceGpr<DistanceOnly>&, const std::filesystem::path&, const PersistRegistry&
    );
    template std::expected<void, GprError> save<WithPoints>(
        const LoadedDistanceGpr<WithPoints>&, const std::filesystem::path&, const PersistRegistry&
    );
    template std::expected<void, GprError> save_with_factor<DistanceOnly>(
        const LoadedDistanceGpr<DistanceOnly>&, const std::filesystem::path&, const PersistRegistry&
    );
    template std::expected<void, GprError> save_with_factor<WithPoints>(
        const LoadedDistanceGpr<WithPoints>&, const std::filesystem::path&, const PersistRegistry&
    );


}  // namespace cxxgpr::persist
