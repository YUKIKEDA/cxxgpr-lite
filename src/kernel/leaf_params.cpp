// SPDX-License-Identifier: Apache-2.0
/// @file leaf_params.cpp
/// @brief リーフパラメータのメタデータ、アトミックなパラメータ更新、境界取得、および対角カーネル評価。

#include "kernel/leaf_eval_common.hpp"

namespace cxxgpr::detail
{
    using namespace leaf_eval_internal;

    /// @brief 単一のカーネルリーフが必要とする入力座標モードを分類します。
    /// @details `ConstantKernel`/`WhiteKernel` には `Either`、ARDおよび `LinearKernel` リーフには `Points`、
    /// 等方性距離依存リーフには `Dist` を返します。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @return リーフの入力依存性を分類する `CoordMode`。
    CoordMode leaf_coord_mode(const KernelLeaf& leaf) noexcept
    {
        if (std::holds_alternative<ConstantKernel>(leaf) || std::holds_alternative<WhiteKernel>(leaf))
        {
            return CoordMode::Either;
        }
        if (std::holds_alternative<RbfArdKernel>(leaf) || std::holds_alternative<MaternArdKernel>(leaf)
            || std::holds_alternative<RationalQuadraticArdKernel>(leaf) || std::holds_alternative<LinearKernel>(leaf))
        {
            return CoordMode::Points;
        }
        return CoordMode::Dist;
    }

    /// @brief カーネルリーフが所有する対数空間ハイパーパラメータ数を返します。
    /// @details RBF/Matern ARDには `dims`、RQ ARDには `dims + 1`、Periodicおよび等方性RQには `2`、
    /// その他の組み込みスカラーリーフには `1` を返します。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @return `leaf` のハイパーパラメータ数。
    std::size_t leaf_num_params(const KernelLeaf& leaf) noexcept
    {
        if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
        {
            return k->num_params();
        }
        if (const auto* k = std::get_if<MaternArdKernel>(&leaf))
        {
            return k->num_params();
        }
        if (std::holds_alternative<PeriodicKernel>(leaf))
        {
            return PeriodicKernel::num_params();
        }
        if (std::holds_alternative<RationalQuadraticKernel>(leaf))
        {
            return RationalQuadraticKernel::num_params();
        }
        if (const auto* k = std::get_if<RationalQuadraticArdKernel>(&leaf))
        {
            return k->num_params();
        }
        return 1U;
    }

    /// @brief リーフの対数空間ハイパーパラメータを `out` にコピーします。
    /// @details 基底リーフバリアントの `get_params` にディスパッチします。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[out] out 長さ `leaf_num_params(leaf)` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時はエラー。
    /// @retval GprErrorCode::LengthMismatch `out.size()` が `leaf_num_params(leaf)` と異なる場合。
    std::expected<void, GprError> leaf_get_params(const KernelLeaf& leaf, std::span<double> out)
    {
        return std::visit([out](const auto& k) { return k.get_params(out); }, leaf);
    }

    /// @brief 対数空間 `params` からリーフのハイパーパラメータを更新します。
    /// @details 基底リーフバリアントの `set_params` にディスパッチし、エラー時は `leaf` を変更せずに保持します。
    /// @param[in,out] leaf 更新対象のカーネルリーフバリアント。
    /// @param[in] params 長さ `leaf_num_params(leaf)` の対数空間パラメータスパン。
    /// @return 成功時は空の `expected`、長さ・有限性・境界違反時はエラー。
    /// @retval GprErrorCode::LengthMismatch `params.size()` が `leaf_num_params(leaf)` と異なる場合。
    /// @retval GprErrorCode::InvalidHyperparameter いずれかの値がパラメータの開区間外にある場合。
    std::expected<void, GprError> leaf_set_params(KernelLeaf& leaf, std::span<const double> params)
    {
        return std::visit([params](auto& k) { return k.set_params(params); }, leaf);
    }

    /// @brief ヒープ確保なしでARDリーフの長さスケールを事前確保済みバッファへ読み込む内部フレンドアクセサ。
    struct ArdLengthscaleAccess
    {
        /// @brief 容量を再利用しつつARDリーフの有界長さスケール値を `out` にコピーします。
        /// @tparam ArdLeaf `RbfArdKernel`、`MaternArdKernel`、または `RationalQuadraticArdKernel`。
        /// @param[in] leaf ARDカーネルリーフ。
        /// @param[out] out 次元数にリサイズされる出力先ベクタ。
        template <typename ArdLeaf> static void fill(const ArdLeaf& leaf, std::vector<double>& out)
        {
            const std::size_t dims = leaf.lengthscales_.size();
            out.resize(dims);
            for (std::size_t i = 0; i < dims; ++i)
            {
                out[i] = leaf.lengthscales_[i].value();
            }
        }

        /// @brief ヒープ確保なしでARDリーフの境界に対して対数空間長さスケールパラメータを検証します。
        /// @tparam ArdLeaf `RbfArdKernel`、`MaternArdKernel`、または `RationalQuadraticArdKernel`。
        /// @param[in] leaf ARDカーネルリーフ。
        /// @param[in] params 先頭 `dims` 個の対数空間長さスケールパラメータ。
        /// @return 有効であれば空の `expected`、それ以外は `NonFiniteInput` または `InvalidInterval`。
        template <typename ArdLeaf>
        [[nodiscard]] static std::expected<void, GprError> validate_lengthscales(
            const ArdLeaf& leaf, std::span<const double> params
        )
        {
            for (std::size_t i = 0; i < leaf.lengthscales_.size(); ++i)
            {
                const double p = params[i];
                if (!std::isfinite(p))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                if (auto bp = BoundedParam::create(std::exp(p), leaf.lengthscales_[i].interval()); !bp.has_value())
                {
                    return std::unexpected(std::move(bp).error());
                }
            }
            return {};
        }
    };

    namespace
    {
        /// @brief 単一の無制約対数空間パラメータを開区間に対して検証します。
        /// @param[in] log_val 無制約の対数空間パラメータ値。
        /// @param[in] iv ユーザー単位での開境界区間。
        /// @return 有限かつ指数変換後に `iv` 内に収まれば空の `expected`、それ以外は `GprError`。
        [[nodiscard]] std::expected<void, GprError> validate_log_param(double log_val, const Interval& iv)
        {
            if (!std::isfinite(log_val))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            if (auto bp = BoundedParam::create(std::exp(log_val), iv); !bp.has_value())
            {
                return std::unexpected(std::move(bp).error());
            }
            return {};
        }

        /// @brief 組み込みカーネルリーフの全対数空間パラメータを変更・メモリ確保なしで検証します。
        /// @param[in] leaf 検証対象のカーネルリーフバリアント。
        /// @param[in] params `leaf` 用の対数空間パラメータスライス。
        /// @return すべてのパラメータが有効であれば空の `expected`、それ以外は `GprError`。
        [[nodiscard]] std::expected<void, GprError> validate_builtin_leaf_params(
            const KernelLeaf& leaf, std::span<const double> params
        )
        {
            return std::visit(
                [params]<typename LeafT>(const LeafT& k) -> std::expected<void, GprError>
            {
                if constexpr (std::same_as<LeafT, RbfKernel> || std::same_as<LeafT, MaternKernel>
                    || std::same_as<LeafT, ConstantKernel> || std::same_as<LeafT, LinearKernel>
                    || std::same_as<LeafT, WhiteKernel>)
                {
                    return validate_log_param(params[0], k.interval());
                }
                else if constexpr (std::same_as<LeafT, PeriodicKernel>)
                {
                    if (auto r = validate_log_param(params[0], k.lengthscale_interval()); !r.has_value())
                    {
                        return r;
                    }
                    return validate_log_param(params[1], k.period_interval());
                }
                else if constexpr (std::same_as<LeafT, RationalQuadraticKernel>)
                {
                    if (auto r = validate_log_param(params[0], k.lengthscale_interval()); !r.has_value())
                    {
                        return r;
                    }
                    return validate_log_param(params[1], k.alpha_interval());
                }
                else if constexpr (std::same_as<LeafT, RbfArdKernel> || std::same_as<LeafT, MaternArdKernel>)
                {
                    return ArdLengthscaleAccess::validate_lengthscales(k, params);
                }
                else if constexpr (std::same_as<LeafT, RationalQuadraticArdKernel>)
                {
                    const std::size_t dims = k.num_params() - 1U;
                    if (auto r = ArdLengthscaleAccess::validate_lengthscales(k, params.subspan(0, dims));
                        !r.has_value())
                    {
                        return r;
                    }
                    return validate_log_param(params[dims], k.alpha_interval());
                }
                else
                {
                    return {};
                }
            }, leaf
            );
        }
    }  // namespace

    /// @brief 既存容量を再確保せずにリーフごとのARD長さスケールキャッシュベクタをインプレースで設定します。
    /// @param[in] leaves コンパイル済みカーネルリーフベクタ。
    /// @param[in,out] cached_ls `leaves.size()` にリサイズされるリーフごとの長さスケールスナップショットベクタ。
    void refresh_cached_ls_entries(std::span<const KernelLeaf> leaves, std::vector<std::vector<double>>& cached_ls)
    {
        cached_ls.resize(leaves.size());
        for (std::size_t idx = 0; idx < leaves.size(); ++idx)
        {
            if (const auto* k = std::get_if<RbfArdKernel>(&leaves[idx]))
            {
                ArdLengthscaleAccess::fill(*k, cached_ls[idx]);
            }
            else if (const auto* km = std::get_if<MaternArdKernel>(&leaves[idx]))
            {
                ArdLengthscaleAccess::fill(*km, cached_ls[idx]);
            }
            else if (const auto* krq = std::get_if<RationalQuadraticArdKernel>(&leaves[idx]))
            {
                ArdLengthscaleAccess::fill(*krq, cached_ls[idx]);
            }
            else
            {
                cached_ls[idx].clear();
            }
        }
    }

    /// @brief ホットパスでのメモリ確保なしに対数空間 `params` から `leaves`
    /// 内の全リーフハイパーパラメータをアトミックに更新します。
    /// @param[in,out] leaves 更新対象のコンパイル済みカーネルリーフベクタ。
    /// @param[in] params 長さ `expected_params` の対数空間パラメータスパン。
    /// @param[in] expected_params `leaves` 全体で期待される平坦化パラメータ数。
    /// @return 成功時は空の `expected`、エラー時は `leaves` を変更せず `GprError` を返します。
    std::expected<void, GprError> set_leaves_params_atomic(
        std::vector<KernelLeaf>& leaves, std::span<const double> params, std::size_t expected_params
    )
    {
        if (auto cnt = require_count(params.size(), expected_params, "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }

        // ステージングベクタを確保せずにエラー時に全リーフを保持できるよう、先に全組み込みリーフを検証します。
        std::size_t offset = 0;
        for (const auto& leaf : leaves)
        {
            const std::size_t count = leaf_num_params(leaf);
            if (auto res = validate_builtin_leaf_params(leaf, params.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        offset = 0;
        for (auto& leaf : leaves)
        {
            const std::size_t count = leaf_num_params(leaf);
            if (auto res = leaf_set_params(leaf, params.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief リーフのハイパーパラメータ開区間を `out` にコピーします。
    /// @details 基底リーフバリアントの `bounds_into` にディスパッチします。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[out] out 長さ `leaf_num_params(leaf)` の区間出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時はエラー。
    /// @retval GprErrorCode::LengthMismatch `out.size()` が `leaf_num_params(leaf)` と異なる場合。
    std::expected<void, GprError> leaf_bounds_into(const KernelLeaf& leaf, std::span<Interval> out)
    {
        return std::visit([out](const auto& k) { return k.bounds_into(out); }, leaf);
    }

    /// @brief 二乗距離から `leaf` の矩形相互共分散行列を評価します。
    /// @details `eval_leaf_cross_dist` の公開ラッパーです。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] dist 入力の矩形二乗距離行列。
    /// @param[out] out 出力の相互共分散行列。
    /// @param[in] validate_entries `true` の場合、`dist` の全要素が有限であることを検証します。

    /// @brief `leaf_fill_diag` を実行する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] leaf 評価対象の単一カーネルリーフ。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[in,out] out 計算結果の書き込み先出力バッファ。
    /// @param[in] cached_ls `cached_ls` パラメータ。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_fill_diag(
        const KernelLeaf& leaf, MatrixRef<T> x, std::span<T> out, std::span<const double> cached_ls
    )
    {
        // ディスパッチ前に入力座標と対角ベクタ長を検証します。
        if (auto v = validate_points(x); !v.has_value())
        {
            return v;
        }
        if (auto cnt = require_count(out.size(), x.rows(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        return std::visit(
            [&](const auto& k) -> std::expected<void, GprError>
        {
            using LeafT = std::decay_t<decltype(k)>;
            if constexpr (std::is_same_v<LeafT, RbfArdKernel> || std::is_same_v<LeafT, MaternArdKernel>
                || std::is_same_v<LeafT, RationalQuadraticArdKernel>)
            {
                const std::size_t ls_dim = !cached_ls.empty() ? cached_ls.size() : k.lengthscales().size();
                if (auto d = check_ard_dim<T>(x.cols(), ls_dim); !d.has_value())
                {
                    return d;
                }
                std::fill(out.begin(), out.end(), T{1});
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
            {
                std::fill(out.begin(), out.end(), static_cast<T>(k.constant()));
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, WhiteKernel>)
            {
                std::fill(out.begin(), out.end(), static_cast<T>(k.variance()));
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, LinearKernel>)
            {
                // LinearKernel の対角成分は variance * ||x_row||_2^2 に等しい。
                const T var = static_cast<T>(k.variance());
                for (std::size_t row = 0; row < x.rows(); ++row)
                {
                    out[row] = var * dot_points(x, row, x, row);
                }
                return {};
            }
            else
            {
                // 単位振幅の定常等方性リーフは距離0で常に1となる。
                std::fill(out.begin(), out.end(), T{1});
                return {};
            }
        }, leaf
        );
    }

    template std::expected<void, GprError> leaf_fill_diag<double>(
        const KernelLeaf&, MatrixRef<double>, std::span<double>, std::span<const double>
    );
    template std::expected<void, GprError> leaf_fill_diag<float>(
        const KernelLeaf&, MatrixRef<float>, std::span<float>, std::span<const double>
    );

}  // namespace cxxgpr::detail
