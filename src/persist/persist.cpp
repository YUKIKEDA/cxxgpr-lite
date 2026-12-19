// SPDX-License-Identifier: Apache-2.0
/// @file persist.cpp
/// @brief PersistRegistry、LoadedGpr チェックポイント読み込み／推論、およびアトミックなモデル保存の実装。
/// @details persist_id 検証、ファクトリレジストリ検索、F64 Cholesky 因子のゼロコピー mmap または
/// has_factor が false の場合の因子再構築を伴う config.json + model.safetensors 読み込み、
/// double 昇格推論メソッド、型付き FittedPayload 抽出、およびステージング付きアトミック永続化書き込みを実装する。

#include "cxxgpr/persist/persist.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/workspace/inference.hpp"
#include "cxxgpr/workspace/mll.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "checkpoint_io.hpp"
#include "config_json.hpp"
#include "linalg/rfp.hpp"
#include "persist/save_id.hpp"
#include "persist_common.hpp"
#include "safetensors.hpp"
#include "workspace/predict_diagonal.hpp"

namespace cxxgpr::persist
{

    /// @brief カスタム persist_id を空文字、予約プレフィックス、およびエンコーディング規則に対して検証する。
    /// @details 空文字列、RESERVED_PREFIX（"cxxgpr."）で始まる識別子、および有効な UTF-8 でない
    /// 識別子を拒否する。
    /// @param[in] persist_id 候補のカスタム拡張識別子。
    /// @return 成功時は空の expected、違反時は PersistFailed(InvalidPersistId)。
    /// @retval GprErrorCode::PersistFailed persist_id が空、"cxxgpr." で始まる、または有効な UTF-8 でない場合。
    std::expected<void, GprError> validate_persist_id(std::string_view persist_id)
    {
        // 登録またはシリアライズ前に、空・予約済み・エンコード不可の識別子を拒否する。
        if (persist_id.empty())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::InvalidPersistId, "persist_id must not be empty")
            );
        }
        if (persist_id.starts_with(RESERVED_PREFIX))
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::InvalidPersistId, "persist_id must not start with 'cxxgpr.'")
            );
        }
        // config.json は UTF-8 JSON であるため、有効な UTF-8 でない識別子は書き込むことができない。
        if (!detail::is_valid_utf8(persist_id))
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::InvalidPersistId, "persist_id must be valid UTF-8")
            );
        }
        return {};
    }

    namespace
    {

        /// @brief persist_id を検証し、未登録であれば factory を map へ挿入する。
        /// @tparam MapT std::string をファクトリ関数へ対応付ける連想コンテナ。
        /// @tparam FnT MapT::mapped_type に一致するファクトリ呼び出し可能型。
        /// @param[in,out] map 新規エントリを受け取るレジストリマップ。
        /// @param[in] persist_id 候補の一意な拡張識別子。
        /// @param[in] factory persist_id の配下に格納するファクトリ呼び出し可能オブジェクト。
        /// @return 成功時は空の expected、エラーまたは重複キー時は PersistFailed(InvalidPersistId)。
        template <typename MapT, typename FnT>
        [[nodiscard]] std::expected<void, GprError> register_impl(MapT& map, std::string persist_id, FnT factory)
        {
            if (auto v = validate_persist_id(persist_id); !v.has_value())
            {
                return v;
            }
            if (map.contains(persist_id))
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::InvalidPersistId, "duplicate persist_id registration")
                );
            }
            map.emplace(std::move(persist_id), std::move(factory));
            return {};
        }

        /// @brief map から persist_id を検索し、登録済みファクトリを state_json 付きで呼び出す。
        /// @tparam MapT std::string をファクトリ関数へ対応付ける連想コンテナ。
        /// @param[in] map persist_id を検索するレジストリマップ。
        /// @param[in] persist_id config.json から読み込んだ拡張識別子。
        /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態。
        /// @return ファクトリの戻り値 expected。未登録の場合は PersistFailed(UnregisteredId)。
        template <typename MapT>
        [[nodiscard]] auto create_impl(const MapT& map, std::string_view persist_id, std::string_view state_json)
            -> decltype(map.begin()->second(state_json))
        {
            const auto it = map.find(std::string(persist_id));
            if (it == map.end())
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::UnregisteredId, "unregistered persist_id in config.json")
                );
            }
            return it->second(state_json);
        }

        /// @brief LoadedGpr::Impl 内に保持される精度型付き実行時推論状態。
        /// @details コンパイル済みカーネル、変換済み学習テンソル、Cholesky 因子 L ビュー（F64 かつ has_factor のときは
        /// ゼロコピー mmap、それ以外は所有バッファ）、重み alpha、および再利用可能なクエリワークスペースを格納する。
        struct LoadedTypedState
        {
            /// @brief 学習座標および Cholesky 因子 L の格納スカラー型。
            using Storage = float;
            /// @brief 変換済みターゲットおよび重み alpha の反復改良・出力スカラー型。
            using Refine = double;

            /// @brief 復元された kernel_spec と kernel_exp で構成されたコンパイル済みカーネル評価器。
            std::shared_ptr<const CompiledKernel<Storage>> compiled_kernel;
            /// @brief MixedPrecision<ReevaluateKernel> 予測で使用される倍精度コンパイル済みカーネル。
            std::shared_ptr<const CompiledKernel<double>> compiled_kernel_f64;
            /// @brief Storage 精度へキャストされた変換済み列優先学習特徴量（n * d）。
            std::vector<Storage> x_train;
            /// @brief 倍精度の変換済み学習特徴量（MixedPrecision<ReevaluateKernel> 専用）。
            std::vector<double> x_train_f64;
            /// @brief Refine 精度へキャストされた変換済み学習ターゲット（n）。
            std::vector<Refine> y_transformed;
            /// @brief 所有する Cholesky 因子 L ストレージ（ゼロコピー mmap が l_view
            /// を裏付ける場合、またはフォールバック L_f64 を 使用する場合は空）。
            std::vector<Storage> l_owned;
            /// @brief L の有効な読み取り専用ビュー（F64 has_factor 時は mmap、それ以外は l_owned を指す）。
            std::span<const Storage> l_view;
            /// @brief 非 mmap の MixedPrecision フォールバック状態用の所有倍精度フォールバック Cholesky
            /// 因子ストレージ。
            std::vector<double> l_f64_owned;
            /// @brief 倍精度フォールバック因子 L_f64 の有効な読み取り専用ビュー（has_factor RFP 時は mmap、または
            /// l_f64_owned）。
            std::span<const double> l_f64_view;
            /// @brief 反復改良済み予測重み alpha の所有コピー（n）。
            std::vector<Refine> alpha_owned;
            /// @brief alpha_owned に対する有効な読み取り専用スパン（n）。
            std::span<const Refine> alpha_view;
            /// @brief 読み込んだ因子または再構築した因子から計算した負の対数周辺尤度。
            double neg_log_marginal_likelihood{0.0};
            /// @brief predict_into() の繰り返し呼び出しでメモリ確保を回避する再利用可能な可変クエリ作業バッファ。
            mutable QueryWorkspace query_ws;
        };

        /// @brief パース済み設定とマップ済み safetensors から LoadedTypedState を構築する。
        /// @details 復元された変換を生の (x, y) へ適用して有限性を検査し、has_factor が true ならゼロコピー
        /// mmap F64 / 所有 F32 因子をバインドし、has_factor が false なら factor_and_mll() で L と alpha を
        /// 再構築する。
        /// @param[in] cfg パース済みチェックポイントメタデータと複製された変換。
        /// @param[in] st マップ済みメモリを生かし続ける検証済み MappedSafetensors ハンドル。
        /// @param[in] x_raw 倍精度の生列優先学習特徴量（n * d）。
        /// @param[in] y_raw 倍精度の生学習ターゲット（n）。
        /// @param[out] out_is_mmap L がゼロコピー mmap に直接裏付けられている場合にのみ true が設定される出力フラグ。
        /// @return 成功時は構築された LoadedTypedState、変換・テンソル・因子失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed 変換失敗、テンソル検証失敗、または L_ii <= 0 の場合。
        /// @retval GprErrorCode::CholeskyFailed has_factor が false のときの因子再構築に失敗した場合。
        [[nodiscard]] std::expected<LoadedTypedState, GprError> build_typed_state(
            const detail::ParsedConfig& cfg,
            const std::shared_ptr<const detail::MappedSafetensors>& st,
            std::span<const double> x_raw,
            std::span<const double> y_raw,
            bool& out_is_mmap
        )
        {
            using Storage = float;
            using Refine = double;

            const std::size_t n = cfg.n;
            const std::size_t d = cfg.d;
            if (!cfg.kernel_spec.has_value() || !cfg.likelihood.has_value())
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Config, "missing kernel or likelihood configuration")
                );
            }

            // 学習済みの入力変換および出力変換を生の double テンソルへ再適用し、有限性を検証する。
            std::vector<double> x_trans(x_raw.begin(), x_raw.end());
            if (auto ap = cfg.x_transform->apply(x_trans, n, d); !ap.has_value())
            {
                return std::unexpected(std::move(ap).error());
            }
            std::vector<double> y_trans(y_raw.begin(), y_raw.end());
            if (auto tf = cfg.y_transform->transform(y_trans); !tf.has_value())
            {
                return std::unexpected(std::move(tf).error());
            }
            for (const double v : x_trans)
            {
                if (!std::isfinite(v))
                {
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Tensor, "non-finite value after applying x_transform"
                        )
                    );
                }
            }
            for (const double v : y_trans)
            {
                if (!std::isfinite(v))
                {
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Tensor, "non-finite value after applying y_transform"
                        )
                    );
                }
            }

            LoadedTypedState state;
            {
                auto ck =
                    std::make_shared<CompiledKernel<Storage>>(CompiledKernel<Storage>::from_spec(*cfg.kernel_spec));
                state.compiled_kernel = std::move(ck);
            }

            state.x_train.resize(x_trans.size());
            for (std::size_t i = 0; i < x_trans.size(); ++i)
            {
                state.x_train[i] = static_cast<Storage>(x_trans[i]);
            }
            state.y_transformed.resize(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                state.y_transformed[i] = static_cast<Refine>(y_trans[i]);
            }

            if (cfg.has_factor)
            {
                auto rfp_len = checked_rfp_size(n);
                if (!rfp_len.has_value())
                {
                    return std::unexpected(std::move(rfp_len).error());
                }
                const std::array<std::size_t, 1> rfp_shape{*rfp_len};
                const std::array<std::size_t, 1> a_shape{n};
                const auto dtype = st->dtype_of("l");
                if (!dtype.has_value())
                {
                    return std::unexpected(
                        GprError::persist_failed(PersistErrorKind::Tensor, "missing tensor in model.safetensors")
                    );
                }
                const bool load_f64_for_mixed = (*dtype == detail::TensorDtype::F64);
                // F64 フォールバックには永続化された RFP 因子 L をゼロコピー mmap で直接バインドし、F32 Storage
                // はコピーする。
                if (load_f64_for_mixed)
                {
                    auto l_sp = st->read_f64("l", rfp_shape);
                    if (!l_sp.has_value())
                    {
                        return std::unexpected(std::move(l_sp).error());
                    }
                    state.l_f64_view = *l_sp;
                    out_is_mmap = true;
                }
                else
                {
                    auto l_sp = st->read_f32("l", rfp_shape);
                    if (!l_sp.has_value())
                    {
                        return std::unexpected(std::move(l_sp).error());
                    }
                    state.l_owned.assign(l_sp->begin(), l_sp->end());
                    state.l_view = state.l_owned;
                    out_is_mmap = false;
                }
                {
                    auto a_sp = st->read_f64("alpha", a_shape);
                    if (!a_sp.has_value())
                    {
                        return std::unexpected(std::move(a_sp).error());
                    }
                    state.alpha_owned.assign(a_sp->begin(), a_sp->end());
                    state.alpha_view = state.alpha_owned;
                }
                // RfpRef 経由で Cholesky 対角成分の正値性を検証し、抽出ペイロード用に MLL を計算する。
                double quad = 0.0;
                double log_det = 0.0;
                if (!state.l_f64_view.empty())
                {
                    const RfpRef<double> l_rfp(state.l_f64_view.data(), n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        quad += static_cast<double>(state.y_transformed[i]) * static_cast<double>(state.alpha_view[i]);
                        const double l_ii = l_rfp(i, i);
                        if (!(l_ii > 0.0) || !std::isfinite(l_ii))
                        {
                            return std::unexpected(
                                GprError::persist_failed(
                                    PersistErrorKind::Tensor, "loaded Cholesky factor has non-positive diagonal"
                                )
                            );
                        }
                        log_det += std::log(l_ii);
                    }
                }
                else
                {
                    const RfpRef<Storage> l_rfp(state.l_view.data(), n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        quad += static_cast<double>(state.y_transformed[i]) * static_cast<double>(state.alpha_view[i]);
                        const auto l_ii = static_cast<double>(l_rfp(i, i));
                        if (!(l_ii > 0.0) || !std::isfinite(l_ii))
                        {
                            return std::unexpected(
                                GprError::persist_failed(
                                    PersistErrorKind::Tensor, "loaded Cholesky factor has non-positive diagonal"
                                )
                            );
                        }
                        log_det += std::log(l_ii);
                    }
                }
                const double log_2pi = std::log(2.0 * std::numbers::pi);
                state.neg_log_marginal_likelihood = (0.5 * quad) + log_det + (0.5 * static_cast<double>(n) * log_2pi);
                auto ck64 =
                    std::make_shared<CompiledKernel<double>>(CompiledKernel<double>::from_spec(*cfg.kernel_spec));
                state.compiled_kernel_f64 = std::move(ck64);
                state.x_train_f64 = std::move(x_trans);
                return state;
            }

            // 変換済みデータと保存設定から L と alpha を再構築する（has_factor == false）。
            out_is_mmap = false;
            const MatrixRef<double> x_f64_ref(x_trans.data(), n, d, n);
            const MatrixRef<float> x_f32_ref(state.x_train.data(), n, d, n);
            auto res = cxxgpr::detail::factor_mixed_reevaluate_transformed(
                *cfg.kernel_spec, *cfg.likelihood, x_f64_ref, x_f32_ref, y_trans, *state.compiled_kernel
            );
            if (!res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            state.compiled_kernel_f64 = std::move(res->compiled_kernel_f64);
            state.x_train_f64 = std::move(x_trans);
            state.l_owned = std::move(res->l_factor);
            state.l_view = state.l_owned;
            state.l_f64_owned = std::move(res->l_factor_f64);
            state.l_f64_view = state.l_f64_owned;
            state.alpha_owned = std::move(res->alpha);
            state.alpha_view = state.alpha_owned;
            state.neg_log_marginal_likelihood = res->neg_log_marginal_likelihood;
            return state;
        }

        /// @brief クエリ行列を検証・ステージング・変換・キャストして読み込み済み状態のクエリワークスペースへ格納する。
        /// @details 必要に応じて st.query_ws を拡張し、有限性を検査しながら xs を列優先で query_xs へコピーし、
        /// ステージングされた先頭 m * d 要素ちょうどに in_tf を適用して Storage へキャストし query_x へ格納する。
        /// ワークスペースは拡張のみ行うため、すべてのアクセスはベクタ長ではなく m * d で上限管理される。
        /// したがって同じ読み込み済みモデル上で大きいバッチの後に小さいバッチを続けても安全に動作する。
        /// @param[in] st 可変クエリワークスペースを所有する読み込み済み精度型付き状態。
        /// @param[in] in_tf 復元された学習済み入力特徴量変換。
        /// @param[in] n 学習サンプル数 n。
        /// @param[in] d 学習特徴量の次元数 d。
        /// @param[in] xs_var double または float の列優先クエリ特徴量行列（m x d）。
        /// @return st.query_ws.query_x に裏付けられた列優先 MatrixRef<Storage>（m x d）、または GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != d の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        [[nodiscard]] std::expected<MatrixRef<float>, GprError> stage_loaded_query(
            const LoadedTypedState& st,
            const transform::FittedInputTransform& in_tf,
            std::size_t n,
            std::size_t d,
            cxxgpr::detail::PointMatrixRef xs_var
        )
        {
            using Storage = float;

            return std::visit(
                [&](auto xs) -> std::expected<MatrixRef<Storage>, GprError>
            {
                if (xs.is_empty() || xs.data() == nullptr)
                {
                    return std::unexpected(GprError::empty_input());
                }
                const std::size_t m = xs.rows();
                if (xs.cols() != d)
                {
                    return std::unexpected(GprError::dimension_mismatch(xs.cols(), d));
                }
                // ensure() は後続のバッファ添字アクセスの前に m * d のオーバーフローを拒否する。
                if (auto ens = st.query_ws.ensure(n, m, d, st.compiled_kernel->nested_depth()); !ens.has_value())
                {
                    return std::unexpected(std::move(ens).error());
                }
                // 変換前に有限性を検査しながらクエリ座標を列優先でコピー／拡幅する。
                for (std::size_t col = 0; col < d; ++col)
                {
                    for (std::size_t row = 0; row < m; ++row)
                    {
                        const auto val = static_cast<double>(xs(row, col));
                        if (!std::isfinite(val))
                        {
                            return std::unexpected(GprError::non_finite_input());
                        }
                        st.query_ws.query_xs[(col * m) + row] = val;
                    }
                }
                // 変換はスパン長を m * d と照合するため、ステージング済みの先頭プレフィックスちょうどを渡す。
                const std::size_t md = m * d;
                const std::span<double> staged(st.query_ws.query_xs.data(), md);
                if (auto ap = in_tf.apply(staged, m, d); !ap.has_value())
                {
                    return std::unexpected(std::move(ap).error());
                }
                for (std::size_t i = 0; i < md; ++i)
                {
                    st.query_ws.query_x[i] = static_cast<Storage>(st.query_ws.query_xs[i]);
                }
                return MatrixRef<Storage>(st.query_ws.query_x.data(), m, d, m);
            }, xs_var
            );
        }

        /// @brief 読み込み済み精度状態上で double 昇格された事後平均および分散を評価する。
        /// @details xs を検証し、in_tf を適用して Storage へキャストし、FactorValidation::AlreadyValidated 付きで
        /// detail::predict_diagonal_into() を呼び出し（因子は読み込み時に一度検証済み）、Refine が float なら
        /// float 出力を double へ昇格して tgt_tf の逆平均／逆分散変換を適用する。
        /// @param[in] st
        /// コンパイル済みカーネル、因子ビュー、およびクエリワークスペースを所有する読み込み済み精度型付き状態。
        /// @param[in] lik 復元されたガウス観測ノイズ尤度。
        /// @param[in] in_tf 復元された学習済み入力特徴量変換。
        /// @param[in] tgt_tf 復元された学習済み出力変換。
        /// @param[in] n 学習サンプル数 n。
        /// @param[in] d 学習特徴量の次元数 d。
        /// @param[in] xs double または float 精度の列優先クエリ特徴量行列（m x d）。
        /// @param[in] options 予測分散の制御オプション。
        /// @param[out] out 元のターゲットスケールで書き込まれる出力先の倍精度 Prediction 構造体。
        /// @return 成功時は空の expected、クエリ検証・予測・変換失敗時は GprError。
        /// @brief O(nm) の単精度バッファ確保を省き、クエリ座標を検証・入力変換して倍精度ビューを返す。
        /// @param[in] st 読み込み済み精度型付き状態。
        /// @param[in] in_tf 復元された学習済み入力変換。
        /// @param[in] d 学習特徴量次元数。
        /// @param[in] xs_var double または float クエリ特徴量ビュー。
        /// @return 変換済み倍精度クエリ行列ビュー、または検証エラー。
        [[nodiscard]] std::expected<MatrixRef<double>, GprError> stage_loaded_query_f64_only(
            const LoadedTypedState& st,
            const transform::FittedInputTransform& in_tf,
            std::size_t d,
            cxxgpr::detail::PointMatrixRef xs_var
        )
        {
            return std::visit(
                [&](auto xs) -> std::expected<MatrixRef<double>, GprError>
            {
                if (xs.is_empty() || xs.data() == nullptr)
                {
                    return std::unexpected(GprError::empty_input());
                }
                const std::size_t m = xs.rows();
                if (xs.cols() != d)
                {
                    return std::unexpected(GprError::dimension_mismatch(xs.cols(), d));
                }
                auto md = checked_mul(m, d);
                if (!md.has_value())
                {
                    return std::unexpected(std::move(md).error());
                }
                if (st.query_ws.query_xs.size() < *md)
                {
                    st.query_ws.query_xs.resize(*md);
                }
                for (std::size_t col = 0U; col < d; ++col)
                {
                    for (std::size_t row = 0U; row < m; ++row)
                    {
                        const auto val = static_cast<double>(xs(row, col));
                        if (!std::isfinite(val))
                        {
                            return std::unexpected(GprError::non_finite_input());
                        }
                        st.query_ws.query_xs[(col * m) + row] = val;
                    }
                }
                const std::span<double> staged(st.query_ws.query_xs.data(), *md);
                if (auto ap = in_tf.apply(staged, m, d); !ap.has_value())
                {
                    return std::unexpected(std::move(ap).error());
                }
                return MatrixRef<double>(st.query_ws.query_xs.data(), m, d, m);
            }, xs_var
            );
        }

        /// @brief 読み込み済み精度状態上で倍精度の事後平均および分散を評価する。
        /// @param[in] st 読み込み済み精度型付き状態。
        /// @param[in] lik 復元されたガウス観測ノイズ尤度。
        /// @param[in] in_tf 復元された学習済み入力変換。
        /// @param[in] tgt_tf 復元された学習済み出力変換。
        /// @param[in] n 学習サンプル数。
        /// @param[in] d 学習特徴量次元数。
        /// @param[in] xs クエリ特徴量行列ビュー。
        /// @param[in] options 予測オプション。
        /// @param[out] out 出力先の倍精度 Prediction 構造体。
        /// @return 成功時は空の expected、失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> loaded_predict_typed(
            const LoadedTypedState& st,
            const GaussianLikelihood& lik,
            const transform::FittedInputTransform& in_tf,
            const transform::FittedTargetTransform& tgt_tf,
            std::size_t n,
            std::size_t d,
            cxxgpr::detail::PointMatrixRef xs,
            const PredictOptions& options,
            Prediction<double>& out
        )
        {
            using Storage = float;

            if (st.compiled_kernel_f64 && st.x_train_f64.size() == n * d)
            {
                auto xq_f64 = stage_loaded_query_f64_only(st, in_tf, d, xs);
                if (!xq_f64.has_value())
                {
                    return std::unexpected(std::move(xq_f64).error());
                }
                const MatrixRef<double> x_train_f64_ref(st.x_train_f64.data(), n, d, n);
                if (!st.l_f64_view.empty())
                {
                    const RfpRef<double> l_f64_ref(st.l_f64_view.data(), n);
                    if (auto pr = cxxgpr::detail::predict_f64_fallback_into(
                            *st.compiled_kernel_f64, lik, x_train_f64_ref, l_f64_ref, st.alpha_view, *xq_f64, options,
                            st.query_ws, out
                        );
                        !pr.has_value())
                    {
                        return pr;
                    }
                }
                else
                {
                    const RfpRef<Storage> l_ref(st.l_view.data(), n);
                    if (auto pr = cxxgpr::detail::predict_mixed_streamed_into(
                            *st.compiled_kernel_f64, lik, x_train_f64_ref, l_ref, st.alpha_view, *xq_f64, options,
                            st.query_ws, out
                        );
                        !pr.has_value())
                    {
                        return pr;
                    }
                }
            }
            else
            {
                auto xq = stage_loaded_query(st, in_tf, n, d, xs);
                if (!xq.has_value())
                {
                    return std::unexpected(std::move(xq).error());
                }
                const MatrixRef<Storage> x_train_ref(st.x_train.data(), n, d, n);
                const RfpRef<Storage> l_ref(st.l_view.data(), n);
                if (auto pr = cxxgpr::detail::predict_diagonal_into(
                        *st.compiled_kernel, lik, x_train_ref, l_ref, st.alpha_view, *xq, options, st.query_ws, out,
                        linalg::detail::FactorValidation::AlreadyValidated
                    );
                    !pr.has_value())
                {
                    return pr;
                }
            }
            if (auto im = tgt_tf.inverse_transform_mean(out.mean); !im.has_value())
            {
                return im;
            }
            return tgt_tf.inverse_transform_variance(out.variance);
        }

    }  // namespace

    /// @brief persist_id の配下にカスタム未学習入力変換ファクトリを登録する。
    /// @param[in] persist_id 予約プレフィックス外の一意な拡張識別子。
    /// @param[in] factory JSON 状態から UnfittedInputTransform を構築するデシリアライズコールバック。
    /// @return 成功時は空の expected、失敗時は PersistFailed(InvalidPersistId)。
    std::expected<void, GprError> PersistRegistry::register_unfitted_input(
        std::string persist_id, UnfittedInputFactory factory
    )
    {
        return register_impl(unfitted_inputs_, std::move(persist_id), std::move(factory));
    }

    /// @brief persist_id の配下にカスタム学習済み入力変換ファクトリを登録する。
    /// @param[in] persist_id 予約プレフィックス外の一意な拡張識別子。
    /// @param[in] factory JSON 状態から FittedInputTransform を構築するデシリアライズコールバック。
    /// @return 成功時は空の expected、失敗時は PersistFailed(InvalidPersistId)。
    std::expected<void, GprError> PersistRegistry::register_fitted_input(
        std::string persist_id, FittedInputFactory factory
    )
    {
        return register_impl(fitted_inputs_, std::move(persist_id), std::move(factory));
    }

    /// @brief persist_id の配下にカスタム未学習出力変換ファクトリを登録する。
    /// @param[in] persist_id 予約プレフィックス外の一意な拡張識別子。
    /// @param[in] factory JSON 状態から UnfittedTargetTransform を構築するデシリアライズコールバック。
    /// @return 成功時は空の expected、失敗時は PersistFailed(InvalidPersistId)。
    std::expected<void, GprError> PersistRegistry::register_unfitted_target(
        std::string persist_id, UnfittedTargetFactory factory
    )
    {
        return register_impl(unfitted_targets_, std::move(persist_id), std::move(factory));
    }

    /// @brief persist_id の配下にカスタム学習済み出力変換ファクトリを登録する。
    /// @param[in] persist_id 予約プレフィックス外の一意な拡張識別子。
    /// @param[in] factory JSON 状態から FittedTargetTransform を構築するデシリアライズコールバック。
    /// @return 成功時は空の expected、失敗時は PersistFailed(InvalidPersistId)。
    std::expected<void, GprError> PersistRegistry::register_fitted_target(
        std::string persist_id, FittedTargetFactory factory
    )
    {
        return register_impl(fitted_targets_, std::move(persist_id), std::move(factory));
    }

    /// @brief persist_id の配下にカスタム最適化器ファクトリを登録する。
    /// @param[in] persist_id 予約プレフィックス外の一意な拡張識別子。
    /// @param[in] factory JSON 状態から CustomOptimizerHandle を構築するデシリアライズコールバック。
    /// @return 成功時は空の expected、失敗時は PersistFailed(InvalidPersistId)。
    std::expected<void, GprError> PersistRegistry::register_optimizer(
        std::string persist_id, CustomOptimizerFactory factory
    )
    {
        return register_impl(optimizers_, std::move(persist_id), std::move(factory));
    }

    /// @brief persist_id により登録済みカスタム未学習入力変換ファクトリを検索して呼び出す。
    /// @param[in] persist_id config.json 由来のカスタム変換識別子。
    /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
    /// @return 構築された UnfittedInputTransform、または PersistFailed(UnregisteredId) / ファクトリエラー。
    std::expected<std::unique_ptr<transform::UnfittedInputTransform>, GprError> PersistRegistry::create_unfitted_input(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(unfitted_inputs_, persist_id, state_json);
    }

    /// @brief persist_id により登録済みカスタム学習済み入力変換ファクトリを検索して呼び出す。
    /// @param[in] persist_id config.json 由来のカスタム変換識別子。
    /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
    /// @return 構築された FittedInputTransform、または PersistFailed(UnregisteredId) / ファクトリエラー。
    std::expected<std::unique_ptr<transform::FittedInputTransform>, GprError> PersistRegistry::create_fitted_input(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(fitted_inputs_, persist_id, state_json);
    }

    /// @brief persist_id により登録済みカスタム未学習出力変換ファクトリを検索して呼び出す。
    /// @param[in] persist_id config.json 由来のカスタム変換識別子。
    /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
    /// @return 構築された UnfittedTargetTransform、または PersistFailed(UnregisteredId) / ファクトリエラー。
    std::expected<std::unique_ptr<transform::UnfittedTargetTransform>, GprError> PersistRegistry::
        create_unfitted_target(std::string_view persist_id, std::string_view state_json) const
    {
        return create_impl(unfitted_targets_, persist_id, state_json);
    }

    /// @brief persist_id により登録済みカスタム学習済み出力変換ファクトリを検索して呼び出す。
    /// @param[in] persist_id config.json 由来のカスタム変換識別子。
    /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
    /// @return 構築された FittedTargetTransform、または PersistFailed(UnregisteredId) / ファクトリエラー。
    std::expected<std::unique_ptr<transform::FittedTargetTransform>, GprError> PersistRegistry::create_fitted_target(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(fitted_targets_, persist_id, state_json);
    }

    /// @brief persist_id により登録済みカスタム最適化器ファクトリを検索して呼び出す。
    /// @param[in] persist_id config.json 由来のカスタム最適化器識別子。
    /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
    /// @return 構築された CustomOptimizerHandle、または PersistFailed(UnregisteredId) / ファクトリエラー。
    std::expected<CustomOptimizerHandle, GprError> PersistRegistry::create_optimizer(
        std::string_view persist_id, std::string_view state_json
    ) const
    {
        return create_impl(optimizers_, persist_id, state_json);
    }

    /// @brief LoadedGpr のコピー間で共有される不変チェックポイント実装。
    /// @details 復元された設定、変換、マップ済み Safetensors ハンドル、生学習データ、および
    /// precision_kind に対応する単一の構築済み精度型付き状態 optional を所有する。
    struct LoadedGpr::Impl
    {
        /// @brief 学習サンプル数 n。
        std::size_t n{0};
        /// @brief 学習特徴量の次元数 d。
        std::size_t d{0};
        /// @brief チェックポイントにシリアライズ済み l および alpha テンソルが含まれていた場合は true。
        bool has_factor{false};
        /// @brief 有効な F64 Cholesky 因子が読み取り専用 mmap に直接裏付けられている場合は true。
        bool has_mmap_factor{false};
        /// @brief 復元されたカーネル仕様およびハイパーパラメータ。
        KernelSpec kernel_spec;
        /// @brief 復元されたガウス観測ノイズ尤度。
        GaussianLikelihood likelihood;
        /// @brief extract_payload() 用の復元された未学習入力変換プロトタイプ。
        std::unique_ptr<transform::UnfittedInputTransform> x_unfitted;
        /// @brief クエリ前処理用の復元された学習済み入力変換。
        std::unique_ptr<transform::FittedInputTransform> x_transform;
        /// @brief extract_payload() 用の復元された未学習出力変換プロトタイプ。
        std::unique_ptr<transform::UnfittedTargetTransform> y_unfitted;
        /// @brief 予測値逆スケーリング用の復元された学習済み出力変換。
        std::unique_ptr<transform::FittedTargetTransform> y_transform;
        /// @brief F64 mmap スパンを有効に保ち続ける共有メモリマップド Safetensors アーカイブ。
        std::shared_ptr<const detail::MappedSafetensors> safetensors;
        /// @brief 所有する生列優先倍精度学習特徴量（n * d）。
        std::vector<double> x_raw;
        /// @brief 所有する生倍精度学習ターゲット（n）。
        std::vector<double> y_raw;
        /// @brief MixedPrecision<ReevaluateKernel> 用の有効な型付き状態。
        std::optional<LoadedTypedState> mixed_reeval_state;
        /// @brief config.json から復元された省略可能な最適化器設定。
        std::optional<detail::OptimizerVariant> optimizer;
        /// @brief 検査／ログ出力用の、永続化された最適化器セクションのコンパクトな JSON テキスト。
        std::optional<std::string> optimizer_config_json;
    };

    /// @brief LoadedGpr::Impl が完全型である翻訳単位で LoadedGpr をアウトオブライン破棄する。
    LoadedGpr::~LoadedGpr() = default;

    namespace
    {

        /// @brief impl 内の impl.precision_kind に一致する有効な LoadedTypedState を訪問する。
        /// @tparam ImplT LoadedGpr::Impl 型。
        /// @tparam Fn const LoadedTypedState& を受け取る多相呼び出し可能オブジェクト。
        /// @param[in] impl 不変の LoadedGpr 実装インスタンス。
        /// @param[in] fn 有効な型付き状態 optional に対して呼び出される汎用ビジター。
        /// @return fn が返した結果。期待される型付き状態が未設定の場合は PersistFailed(Config)。
        template <typename ImplT, typename Fn> [[nodiscard]] auto with_typed_state(const ImplT& impl, Fn&& fn)
        {
            using Ret = decltype(fn(*impl.mixed_reeval_state));
            if (!impl.mixed_reeval_state.has_value())
            {
                return Ret(
                    std::unexpected(GprError::persist_failed(PersistErrorKind::Config, "missing typed precision state"))
                );
            }
            return fn(*impl.mixed_reeval_state);
        }

    }  // namespace

    /// @brief 永続化された Exact GPR ディレクトリ（config.json および model.safetensors）を読み込み検証する。
    /// @details config.json をパースし、model.safetensors をメモリマップして生の x および y F64 テンソルを検証し、
    /// 有効な LoadedTypedState を初期化する（F64 因子はゼロコピー mmap、has_factor が false の場合は
    /// Cholesky 再構築を行う）。
    /// @param[in] dir config.json と model.safetensors を格納するディレクトリ。
    /// @param[in] registry カスタムカーネルおよび変換のファクトリを提供する拡張レジストリ。
    /// @return 成功時は LoadedGpr ハンドル、I/O・スキーマ・バージョン・テンソル・因子失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed 設定、safetensors、またはレジストリ解決に失敗した場合。
    /// @retval GprErrorCode::UnsupportedPersistVersion アーティファクトの format_version != FORMAT_VERSION の場合。
    /// @retval GprErrorCode::CholeskyFailed has_factor が false のときの因子再構築に失敗した場合。
    std::expected<LoadedGpr, GprError> LoadedGpr::load(
        const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        // model.safetensors をメモリマップする前に config.json スキーマを読み込み検証する。
        auto cfg = detail::parse_config_json(dir / "config.json", registry);
        if (!cfg.has_value())
        {
            return std::unexpected(std::move(cfg).error());
        }
        auto st = detail::open_paired_safetensors(dir, cfg->save_id);
        if (!st.has_value())
        {
            return std::unexpected(std::move(st).error());
        }

        // 必須の生 F64 学習テンソル x (n x d) および y (n) を検証する。
        const std::array<std::size_t, 2> x_shape{cfg->n, cfg->d};
        const std::array<std::size_t, 1> y_shape{cfg->n};
        auto x_sp = (*st)->read_f64("x", x_shape);
        if (!x_sp.has_value())
        {
            return std::unexpected(std::move(x_sp).error());
        }
        auto y_sp = (*st)->read_f64("y", y_shape);
        if (!y_sp.has_value())
        {
            return std::unexpected(std::move(y_sp).error());
        }

        if (!cfg->kernel_spec.has_value() || !cfg->likelihood.has_value())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Config, "missing kernel or likelihood configuration")
            );
        }

        auto impl = std::make_shared<Impl>(Impl{
            .n = cfg->n,
            .d = cfg->d,
            .has_factor = cfg->has_factor,
            .has_mmap_factor = false,
            .kernel_spec = std::move(*cfg->kernel_spec),
            .likelihood = *cfg->likelihood,
            .x_unfitted = std::move(cfg->x_unfitted),
            .x_transform = std::move(cfg->x_transform),
            .y_unfitted = std::move(cfg->y_unfitted),
            .y_transform = std::move(cfg->y_transform),
            .safetensors = *st,
            .x_raw = std::vector<double>(x_sp->begin(), x_sp->end()),
            .y_raw = std::vector<double>(y_sp->begin(), y_sp->end()),
            .mixed_reeval_state = std::nullopt,
            .optimizer = std::move(cfg->optimizer),
            .optimizer_config_json = std::move(cfg->optimizer_config_json),
        });

        detail::ParsedConfig cfg_view{
            .n = impl->n,
            .d = impl->d,
            .has_factor = impl->has_factor,
            .kernel_spec = impl->kernel_spec,
            .likelihood = impl->likelihood,
            .x_unfitted = impl->x_unfitted->clone(),
            .x_transform = impl->x_transform->clone(),
            .y_unfitted = impl->y_unfitted->clone(),
            .y_transform = impl->y_transform->clone(),
            .distance_kernel = std::nullopt,
            .distance_with_points = false,
            .save_id = std::nullopt,
            .optimizer = std::nullopt,
            .optimizer_config_json = std::nullopt,
        };

        {
            auto s = build_typed_state(cfg_view, *st, impl->x_raw, impl->y_raw, impl->has_mmap_factor);
            if (!s.has_value())
            {
                return std::unexpected(std::move(s).error());
            }
            impl->mixed_reeval_state = std::move(*s);
        }

        return LoadedGpr(std::move(impl));
    }

    /// @brief 学習サンプル数 n を返す。
    /// @return 学習サンプル数 n。
    std::size_t LoadedGpr::n() const noexcept
    {
        return impl_->n;
    }

    /// @brief 学習特徴量の次元数 d を返す。
    /// @return 学習特徴量の次元数 d。
    std::size_t LoadedGpr::d() const noexcept
    {
        return impl_->d;
    }

    /// @brief チェックポイントテンソル l と alpha がディスクから読み込まれた場合は true を返す。
    /// @return config.json に has_factor == true が記録されていた場合は true。
    bool LoadedGpr::has_factor() const noexcept
    {
        return impl_->has_factor;
    }

    /// @brief Cholesky 因子が読み取り専用 mmap ビューに直接裏付けられている場合は true を返す。
    /// @return has_factor == true で読み込まれた DoublePrecision チェックポイントの場合は true。
    bool LoadedGpr::has_mmap_factor() const noexcept
    {
        return impl_->has_mmap_factor;
    }

    /// @brief 復元されたカーネル仕様を返す。
    /// @return KernelSpec への const 参照。
    const KernelSpec& LoadedGpr::kernel_spec() const noexcept
    {
        return impl_->kernel_spec;
    }

    /// @brief 復元されたガウス観測ノイズ尤度を返す。
    /// @return GaussianLikelihood への const 参照。
    const GaussianLikelihood& LoadedGpr::likelihood() const noexcept
    {
        return impl_->likelihood;
    }

    /// @brief チェックポイントの config.json に最適化器設定が記録されていた場合は true を返す。
    /// @return optimizer セクションが存在していた場合は true。
    bool LoadedGpr::has_optimizer() const noexcept
    {
        return impl_->optimizer.has_value();
    }

    /// @brief config.json に最適化器種別が存在すれば返す。
    /// @return PersistOptimizerKind タグ、存在しない場合は std::nullopt。
    std::optional<PersistOptimizerKind> LoadedGpr::optimizer_kind() const noexcept
    {
        return detail::optimizer_kind_opt(impl_->optimizer);
    }

    /// @brief 永続化された最適化器セクションのコンパクトな JSON シリアライズ文字列を返す。
    /// @return JSON テキストビュー、存在しない場合は std::nullopt。
    std::optional<std::string_view> LoadedGpr::optimizer_config_json() const noexcept
    {
        return detail::optimizer_config_json_opt(impl_->optimizer_config_json);
    }

    /// @brief 永続化されたカスタム最適化器の persist_id を返す。
    /// @return カスタム最適化器の場合は識別子ビュー、それ以外は std::nullopt。
    std::optional<std::string_view> LoadedGpr::custom_optimizer_persist_id() const noexcept
    {
        return detail::custom_optimizer_persist_id_opt(impl_->optimizer);
    }

    /// @brief 永続化されたカスタム最適化器のシリアライズ済み状態文字列を返す。
    /// @return カスタム最適化器の場合は状態文字列ビュー、それ以外は std::nullopt。
    std::optional<std::string_view> LoadedGpr::custom_optimizer_state_json() const noexcept
    {
        return detail::custom_optimizer_state_json_opt(impl_->optimizer);
    }

    /// @brief 永続化された最適化器記述子へのポインタを返す（存在しない場合は nullptr）。
    /// @return OptimizerVariant への非所有ポインタ、または nullptr。
    const detail::OptimizerVariant* LoadedGpr::saved_optimizer() const noexcept
    {
        return impl_->optimizer.has_value() ? &*impl_->optimizer : nullptr;
    }

    namespace
    {

        /// @brief 新規 FittedPayload が生成したすべてのバッファを所有する LoadedTypedState を構築する。
        /// @param[in,out] payload ベクタが状態へムーブされる新規学習済みペイロード。
        /// @return 所有ベクタへスパンをバインドした所有 LoadedTypedState。
        [[nodiscard]] LoadedTypedState typed_state_from_payload(cxxgpr::detail::FittedPayload& payload)
        {
            LoadedTypedState st;
            st.compiled_kernel = std::move(payload.compiled_kernel);
            st.compiled_kernel_f64 = std::move(payload.compiled_kernel_f64);
            st.x_train = std::move(payload.x_train);
            st.x_train_f64 = std::move(payload.x_train_f64);
            st.y_transformed = std::move(payload.y_transformed);
            st.l_owned = std::move(payload.l_factor);
            st.l_view = std::span<const float>(st.l_owned);
            st.l_f64_owned = std::move(payload.l_factor_f64);
            st.l_f64_view = std::span<const double>(st.l_f64_owned);
            st.alpha_owned = std::move(payload.alpha);
            st.alpha_view = std::span<const double>(st.alpha_owned);
            st.neg_log_marginal_likelihood = payload.neg_log_marginal_likelihood;
            return st;
        }

        /// @brief 単一の精度ポリシー P に対して型消去された再学習を実行し、新しい LoadedGpr::Impl を構築する。
        /// @tparam ImplT LoadedGpr::Impl 型。
        /// @param[in] src 元の LoadedGpr::Impl。
        /// @param[in] x 新しい学習特徴量。
        /// @param[in] y 新しい学習ターゲット。
        /// @param[in] handle 解決済みの最適化器コールバックおよびトレイトフラグ。
        /// @param[in] should_optimize Fixed 最適化器の場合は false、それ以外は true。
        /// @return 成功時は新しい LoadedGpr::Impl、失敗時は GprError。
        template <typename ImplT>
        [[nodiscard]] std::expected<std::shared_ptr<const ImplT>, GprError> refit_for_precision(
            const ImplT& src,
            MatrixRef<double> x,
            std::span<const double> y,
            CustomOptimizerHandle& handle,
            bool should_optimize
        )
        {
            const cxxgpr::detail::TrainConfig cfg{
                .kernel_spec = src.kernel_spec,
                .likelihood = src.likelihood,
                .input_transform = *src.x_unfitted,
                .target_transform = *src.y_unfitted,
                .optimize = should_optimize,
                .use_change_indices = handle.uses_change_indices,
            };
            auto cb = [](void* ctx, optimizer::Objective& obj,
                          std::span<const double> init) -> std::expected<optimizer::OptimizerResult, GprError>
            {
                return (*static_cast<CustomOptimizerHandle*>(ctx)).optimize(obj, init);
            };
            auto payload = cxxgpr::detail::train_or_factor_payload(cfg, x, y, cb, &handle);
            if (!payload.has_value())
            {
                return std::unexpected(std::move(payload).error());
            }

            auto next = std::make_shared<ImplT>(ImplT{
                .n = payload->n_train,
                .d = payload->n_features,
                .has_factor = true,
                .has_mmap_factor = false,
                .kernel_spec = std::move(payload->kernel_spec),
                .likelihood = payload->likelihood,
                .x_unfitted = src.x_unfitted->clone(),
                .x_transform = std::move(payload->input_transform),
                .y_unfitted = src.y_unfitted->clone(),
                .y_transform = std::move(payload->target_transform),
                .safetensors = nullptr,
                .x_raw = std::move(payload->x_raw),
                .y_raw = std::move(payload->y_raw),
                .mixed_reeval_state = std::nullopt,
                .optimizer = src.optimizer,
                .optimizer_config_json = src.optimizer_config_json,
            });
            next->mixed_reeval_state = typed_state_from_payload(*payload);
            return next;
        }

        /// @brief 因子テンソルを含めるか除外して LoadedGpr を保存する。
        /// @tparam ImplT LoadedGpr::Impl 型。
        /// @param[in] impl 不変の LoadedGpr 実装。
        /// @param[in] dir 出力先チェックポイントディレクトリパス。
        /// @param[in] registry カスタム拡張レジストリ。
        /// @param[in] with_factor L および alpha テンソルを永続化するかどうか。
        /// @return 成功時は空の expected、失敗時は GprError。
        template <typename ImplT>
        [[nodiscard]] std::expected<void, GprError> save_loaded_impl(
            const ImplT& impl, const std::filesystem::path& dir, const PersistRegistry& registry, bool with_factor
        )
        {
            std::span<const double> l_f64;
            std::span<const float> l_f32;
            std::span<const double> alpha_f64;
            std::span<const float> alpha_f32;
            if (with_factor)
            {
                auto bind_res = with_typed_state(
                    impl, [&](const auto& st) -> std::expected<void, GprError>
                {
                    using StateT = std::decay_t<decltype(st)>;
                    if constexpr (std::same_as<typename StateT::Storage, double>)
                    {
                        l_f64 = st.l_view;
                    }
                    else if (!st.l_f64_view.empty())
                    {
                        l_f64 = st.l_f64_view;
                    }
                    else
                    {
                        l_f32 = st.l_view;
                    }
                    if constexpr (std::same_as<typename StateT::Refine, double>)
                    {
                        alpha_f64 = st.alpha_view;
                    }
                    else
                    {
                        alpha_f32 = st.alpha_view;
                    }
                    return {};
                }
                );
                if (!bind_res.has_value())
                {
                    return std::unexpected(std::move(bind_res).error());
                }
            }
            const detail::SaveInput input{
                .n_train = impl.n,
                .n_features = impl.d,
                .has_factor = with_factor,
                .kernel_spec = impl.kernel_spec,
                .likelihood = impl.likelihood,
                .unfitted_input = *impl.x_unfitted,
                .fitted_input = *impl.x_transform,
                .unfitted_target = *impl.y_unfitted,
                .fitted_target = *impl.y_transform,
                .x_raw = impl.x_raw,
                .y_raw = impl.y_raw,
                .l_f64 = l_f64,
                .l_f32 = l_f32,
                .alpha_f64 = alpha_f64,
                .alpha_f32 = alpha_f32,
                .optimizer = impl.optimizer.has_value() ? &*impl.optimizer : nullptr,
            };
            return detail::save_model_impl(input, dir, registry);
        }

    }  // namespace

    /// @brief 永続化された精度ポリシーと最適化器を用いて、新しい学習データ上でこの LoadedGpr を再学習する。
    /// @param[in] x 列優先の学習特徴量行列（n x d）。
    /// @param[in] y 学習ターゲットベクトル（長さ n）。
    /// @param[in] registry optimizer_kind() == Custom の場合にカスタム最適化器ファクトリを提供するレジストリ。
    /// @return 新しく学習された LoadedGpr。失敗時は *this を変更せず GprError を返す。
    std::expected<LoadedGpr, GprError> LoadedGpr::refit(
        MatrixRef<double> x, std::span<const double> y, const PersistRegistry& registry
    ) const
    {
        if (!impl_->optimizer.has_value())
        {
            return std::unexpected(
                GprError::persist_failed(
                    PersistErrorKind::Config, "checkpoint does not contain a persisted optimizer configuration"
                )
            );
        }
        auto resolved = detail::resolve_optimizer_handle(*impl_->optimizer, registry);
        if (!resolved.has_value())
        {
            return std::unexpected(std::move(resolved).error());
        }
        auto& [handle, should_opt] = *resolved;
        auto next = refit_for_precision(*impl_, x, y, handle, should_opt);
        if (!next.has_value())
        {
            return std::unexpected(std::move(next).error());
        }
        return LoadedGpr(std::move(*next));
    }

    /// @brief 因子テンソルを含めずに LoadedGpr をアトミックに永続化する。
    /// @param[in] model 読み込み済みまたは再学習済みの LoadedGpr。
    /// @param[in] dir 出力先チェックポイントディレクトリパス。
    /// @param[in] registry カスタム拡張レジストリ。
    /// @return 成功時は空の expected、失敗時は GprError。
    std::expected<void, GprError> save(
        const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        return save_loaded_impl(*model.impl_, dir, registry, false);
    }

    /// @brief 因子 L および重み alpha とともに LoadedGpr をアトミックに永続化する。
    /// @param[in] model 読み込み済みまたは再学習済みの LoadedGpr。
    /// @param[in] dir 出力先チェックポイントディレクトリパス。
    /// @param[in] registry カスタム拡張レジストリ。
    /// @return 成功時は空の expected、失敗時は GprError。
    std::expected<void, GprError> save_with_factor(
        const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry
    )
    {
        return save_loaded_impl(*model.impl_, dir, registry, true);
    }

    /// @brief double 昇格された事後平均および分散を計算して out へ書き込む。
    /// @param[in] xs 列優先のクエリ特徴量行列（m x d）。
    /// @param[out] out 出力先の倍精度 Prediction 構造体。
    /// @param[in] options 省略可能な予測分散制御オプション。
    /// @return 成功時は空の expected、クエリ検証または変換失敗時は GprError。
    std::expected<void, GprError> LoadedGpr::predict_into(
        MatrixRef<double> xs, Prediction<double>& out, const PredictOptions& options
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_predict_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), options, out
            );
        }
        );
    }

    /// @brief 単精度クエリに対して double 昇格された事後平均および対角分散を計算する。
    /// @param[in] xs 列優先の float クエリ特徴量行列（m x d）。
    /// @param[out] out 出力先の倍精度 Prediction 構造体。
    /// @param[in] options 省略可能な予測分散制御オプション。
    /// @return 成功時は空の expected、クエリ検証または変換失敗時は GprError。
    std::expected<void, GprError> LoadedGpr::predict_into(
        MatrixRef<float> xs, Prediction<double>& out, const PredictOptions& options
    ) const
    {
        return with_typed_state(
            *impl_, [&](const auto& st)
        {
            return loaded_predict_typed(
                st, impl_->likelihood, *impl_->x_transform, *impl_->y_transform, impl_->n, impl_->d,
                cxxgpr::detail::PointMatrixRef(xs), options, out
            );
        }
        );
    }

    /// @brief double 昇格された事後平均および対角分散を確保して計算する。
    /// @param[in] xs 列優先のクエリ特徴量行列（m x d）。
    /// @param[in] options 省略可能な予測分散制御オプション。
    /// @return 元のターゲットスケール上の倍精度 Prediction、失敗時は GprError。
    std::expected<Prediction<double>, GprError> LoadedGpr::predict(
        MatrixRef<double> xs, const PredictOptions& options
    ) const
    {
        Prediction<double> out;
        if (auto r = predict_into(xs, out, options); !r.has_value())
        {
            return std::unexpected(std::move(r).error());
        }
        return out;
    }

    /// @brief float クエリに対して double 昇格された事後平均および対角分散を確保して計算する。
    /// @param[in] xs 列優先の float クエリ特徴量行列（m x d）。
    /// @param[in] options 省略可能な予測分散制御オプション。
    /// @return 元のターゲットスケール上の倍精度 Prediction、失敗時は GprError。
    std::expected<Prediction<double>, GprError> LoadedGpr::predict(
        MatrixRef<float> xs, const PredictOptions& options
    ) const
    {
        Prediction<double> out;
        if (auto r = predict_into(xs, out, options); !r.has_value())
        {
            return std::unexpected(std::move(r).error());
        }
        return out;
    }

    /// @brief 元のスケール上で double 昇格された閉形式 Leave-One-Out 予測モーメントを計算する。
    /// @param[in] options 省略可能な予測分散制御オプション。
    /// @return 元のターゲットスケール上の倍精度 LOO Prediction、失敗時は GprError。
    std::expected<Prediction<double>, GprError> LoadedGpr::loo_predict(const PredictOptions& options) const
    {
        auto loo_typed = [&](const LoadedTypedState& st) -> std::expected<Prediction<double>, GprError>
        {
            using Storage = float;
            Prediction<double> out;
            if (!st.l_f64_view.empty())
            {
                const RfpRef<double> l_f64_ref(st.l_f64_view.data(), impl_->n);
                auto loo =
                    cxxgpr::loo_predict_f64(impl_->likelihood, l_f64_ref, st.alpha_view, st.y_transformed, options);
                if (!loo.has_value())
                {
                    return std::unexpected(std::move(loo).error());
                }
                out = std::move(*loo);
            }
            else
            {
                const RfpRef<Storage> l_ref(st.l_view.data(), impl_->n);
                auto loo = cxxgpr::loo_predict(impl_->likelihood, l_ref, st.alpha_view, st.y_transformed, options);
                if (!loo.has_value())
                {
                    return std::unexpected(std::move(loo).error());
                }
                out = std::move(*loo);
            }
            if (auto im = impl_->y_transform->inverse_transform_mean(out.mean); !im.has_value())
            {
                return std::unexpected(std::move(im).error());
            }
            if (auto iv = impl_->y_transform->inverse_transform_variance(out.variance); !iv.has_value())
            {
                return std::unexpected(std::move(iv).error());
            }
            return out;
        };

        return with_typed_state(*impl_, loo_typed);
    }

    /// @brief mmap 生存期間から切り離された所有 FittedPayload へ復元状態をコピーする。
    /// @param[out] out_unfitted_in 複製された未学習入力変換が格納される出力ポインタ。
    /// @param[out] out_unfitted_tgt 複製された未学習出力変換が格納される出力ポインタ。
    /// @return impl_ から構築された所有 FittedPayload。
    std::expected<cxxgpr::detail::FittedPayload, GprError> LoadedGpr::extract_payload(
        std::unique_ptr<transform::UnfittedInputTransform>& out_unfitted_in,
        std::unique_ptr<transform::UnfittedTargetTransform>& out_unfitted_tgt
    ) const
    {
        out_unfitted_in = impl_->x_unfitted->clone();
        out_unfitted_tgt = impl_->y_unfitted->clone();

        if (!impl_->mixed_reeval_state.has_value())
        {
            return std::unexpected(GprError::invalid_config("missing mixed reevaluate state"));
        }
        const auto& st = *impl_->mixed_reeval_state;

        // FittedGpr がマップ済みメモリに依存しないよう、l_view と alpha_view を所有ベクタへコピーする。
        return cxxgpr::detail::FittedPayload{
            .kernel_spec = impl_->kernel_spec,
            .likelihood = impl_->likelihood,
            .compiled_kernel = st.compiled_kernel,
            .compiled_kernel_f64 = st.compiled_kernel_f64,
            .input_transform = impl_->x_transform->clone(),
            .target_transform = impl_->y_transform->clone(),
            .x_raw = impl_->x_raw,
            .y_raw = impl_->y_raw,
            .x_train = st.x_train,
            .x_train_f64 = st.x_train_f64,
            .y_transformed = st.y_transformed,
            .l_factor = std::vector<float>(st.l_view.begin(), st.l_view.end()),
            .l_factor_f64 = std::vector<double>(st.l_f64_view.begin(), st.l_f64_view.end()),
            .alpha = std::vector<double>(st.alpha_view.begin(), st.alpha_view.end()),
            .n_train = impl_->n,
            .n_features = impl_->d,
            .neg_log_marginal_likelihood = st.neg_log_marginal_likelihood,
            .refinement_summary = std::nullopt,
            .optimizer_result = {},
        };
    }

    namespace detail
    {

        /// @brief ステージング用の一時ファイル経由で config.json と model.safetensors
        /// を書き込み、リネームして配置する。
        /// @param[in] dir 既存の出力先ディレクトリ。
        /// @param[in] cfg_str シリアライズ済みの config.json テキスト。
        /// @param[in] tensors model.safetensors に格納するテンソル群。
        /// @param[in] save_id model.safetensors の `__metadata__` に書き込む省略可能なペアリング識別子。
        /// @return 成功時は空の expected、書き込みまたはリネーム失敗時は GprError（一時ファイルは削除される）。
        /// @retval GprErrorCode::PersistFailed ファイルの書き込みまたはリネームに失敗した場合。
        std::expected<void, GprError> write_checkpoint_files(
            const std::filesystem::path& dir,
            const std::string& cfg_str,
            std::span<const TensorWriteView> tensors,
            std::optional<std::string_view> save_id
        )
        {
            std::error_code ec;
            // dir 内にステージング用一時ファイルを書き出し、最終配置先へアトミックにリネームする。
            const std::filesystem::path tmp_st = dir / "model.safetensors.tmp";
            const std::filesystem::path tmp_cfg = dir / "config.json.tmp";

            if (auto wr = write_safetensors_file(tmp_st, tensors, save_id); !wr.has_value())
            {
                std::filesystem::remove(tmp_st, ec);
                return wr;
            }

            {
                std::ofstream ofs(tmp_cfg, std::ios::binary | std::ios::trunc);
                if (!ofs)
                {
                    std::filesystem::remove(tmp_st, ec);
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Io, "failed to open temporary config.json for writing"
                        )
                    );
                }
                ofs.write(cfg_str.data(), static_cast<std::streamsize>(cfg_str.size()));
                ofs.flush();
                if (!ofs)
                {
                    std::filesystem::remove(tmp_st, ec);
                    std::filesystem::remove(tmp_cfg, ec);
                    return std::unexpected(
                        GprError::persist_failed(PersistErrorKind::Io, "failed while writing temporary config.json")
                    );
                }
            }

            // model.safetensors と config.json をアトミックに置き換え、エラー時は残存一時ファイルを削除する。
            std::filesystem::rename(tmp_st, dir / "model.safetensors", ec);
            if (ec)
            {
                std::filesystem::remove(tmp_st, ec);
                std::filesystem::remove(tmp_cfg, ec);
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Io, "failed to atomically replace model.safetensors")
                );
            }
            std::filesystem::rename(tmp_cfg, dir / "config.json", ec);
            if (ec)
            {
                std::filesystem::remove(tmp_cfg, ec);
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Io, "failed to atomically replace config.json")
                );
            }

            return {};
        }

        /// @brief 入力を検証し、config.json と model.safetensors を dir へアトミックに書き出す。
        /// @details 次元とテンソルの有限性を検査し、config.json
        /// をシリアライズしてアライメント済みテンソル記述子を構築し、 dir 内に一時ステージングファイル
        /// model.safetensors.tmp と config.json.tmp を書き出した後、
        /// 失敗時のクリーンアップ付きで最終チェックポイントパスへアトミックにリネームする。
        /// @param[in] input シリアライズ対象の設定および生／因子スパンへの借用参照。
        /// @param[in] dir 必要に応じて作成される出力先ディレクトリパス。
        /// @param[in] registry API の対称性のため保持されている未使用の拡張レジストリパラメータ。
        /// @return 成功時は空の expected、検証・シリアライズ・I/O 失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput n_train または n_features が 0 の場合。
        /// @retval GprErrorCode::NonFiniteInput 永続化対象のテンソル要素に非有限値が含まれる場合。
        /// @retval GprErrorCode::PersistFailed
        /// 設定シリアライズ、ディレクトリ作成、書き込み、またはリネームに失敗した場合。
        std::expected<void, GprError> save_model_impl(
            const SaveInput& input, const std::filesystem::path& dir, [[maybe_unused]] const PersistRegistry& registry
        )
        {
            if (input.n_train == 0U || input.n_features == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
            // ディレクトリを作成する前に、すべての生スパンおよび省略可能な因子／alpha スパンの有限性を検証する。
            auto check_finite_span = [](auto sp) -> std::expected<void, GprError>
            {
                for (const auto v : sp)
                {
                    if (!std::isfinite(v))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                }
                return {};
            };
            if (auto ok = check_finite_span(input.x_raw); !ok.has_value())
            {
                return ok;
            }
            if (auto ok = check_finite_span(input.y_raw); !ok.has_value())
            {
                return ok;
            }
            if (input.has_factor)
            {
                if (auto ok = check_finite_span(input.l_f64); !ok.has_value())
                {
                    return ok;
                }
                if (auto ok = check_finite_span(input.l_f32); !ok.has_value())
                {
                    return ok;
                }
                if (auto ok = check_finite_span(input.alpha_f64); !ok.has_value())
                {
                    return ok;
                }
                if (auto ok = check_finite_span(input.alpha_f32); !ok.has_value())
                {
                    return ok;
                }
            }
            auto cfg_str = serialize_config_json(input);
            if (!cfg_str.has_value())
            {
                return std::unexpected(std::move(cfg_str).error());
            }

            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec)
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Io, "failed to create target persistence directory")
                );
            }

            // 生の F64 テンソルと precision_kind に対応する省略可能な L / alpha テンソルを組み立てる。
            std::vector<TensorWriteView> tensors;
            tensors.push_back(
                TensorWriteView{
                    .name = "x",
                    .dtype = TensorDtype::F64,
                    .shape = {input.n_train, input.n_features},
                    .bytes = detail::as_bytes(input.x_raw),
            }
            );
            tensors.push_back(
                TensorWriteView{
                    .name = "y",
                    .dtype = TensorDtype::F64,
                    .shape = {input.n_train},
                    .bytes = detail::as_bytes(input.y_raw),
                }
            );
            if (input.has_factor)
            {
                auto rfp_len = checked_rfp_size(input.n_train);
                if (!rfp_len.has_value())
                {
                    return std::unexpected(std::move(rfp_len).error());
                }
                if (!input.l_f64.empty())
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "l",
                            .dtype = TensorDtype::F64,
                            .shape = {*rfp_len},
                            .bytes = detail::as_bytes(input.l_f64),
                        }
                    );
                }
                else
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "l",
                            .dtype = TensorDtype::F32,
                            .shape = {*rfp_len},
                            .bytes = detail::as_bytes(input.l_f32),
                        }
                    );
                }
                if (!input.alpha_f64.empty())
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "alpha",
                            .dtype = TensorDtype::F64,
                            .shape = {input.n_train},
                            .bytes = detail::as_bytes(input.alpha_f64),
                        }
                    );
                }
                else
                {
                    tensors.push_back(
                        TensorWriteView{
                            .name = "alpha",
                            .dtype = TensorDtype::F32,
                            .shape = {input.n_train},
                            .bytes = detail::as_bytes(input.alpha_f32),
                        }
                    );
                }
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

}  // namespace cxxgpr::persist
