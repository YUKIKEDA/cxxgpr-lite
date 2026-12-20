// SPDX-License-Identifier: Apache-2.0
/// @file mll.cpp
/// @brief RFP 負の対数周辺尤度評価の実装および明示的実体化。

#include "cxxgpr/workspace/mll.hpp"

#include "cxxgpr/core/checked.hpp"

#include <utility>

#include "core/finite_simd.hpp"
#include "workspace/predict_common.hpp"

namespace cxxgpr
{

    namespace
    {

        /// @brief `prepare_fit_dist_cache` を実行する。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[in,out] buffers 学習および分解用のワークスペースバッファ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        [[nodiscard]] std::expected<const DistanceCache<float>*, GprError> prepare_fit_dist_cache(
            const CompiledKernel<float>& kernel, MatrixRef<float> x, FitBuffers& buffers
        )
        {
            if (!buffers.dist.has_value() || !kernel.reads_distances())
            {
                return nullptr;
            }
            const bool matches = buffers.dist->num_points() == x.rows() && buffers.dist->num_dims() == x.cols()
                && buffers.dist->has_dist();
            if (!matches)
            {
                if (auto ok = buffers.dist->ensure(x); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
            }
            return &(*buffers.dist);
        }

    }  // namespace

    /// @brief `factor_and_mll` を実行する。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[in] y 目的変数ベクトル。
    /// @param[in,out] buffers 学習および分解用のワークスペースバッファ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    std::expected<double, GprError> factor_and_mll(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x,
        std::span<const float> y,
        FitBuffers& buffers
    )
    {
        using Storage = float;
        if (x.is_empty() || x.data() == nullptr || y.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        // 学習データ形状と有限性を検査した後、検証済み RFP グラム行列を分解して負の MLL を算出する。
        const std::size_t n = buffers.core.order();
        if (x.rows() != n || y.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("training sample count mismatch"));
        }
        if (!detail::all_finite_simd(y.data(), y.size()))
        {
            return std::unexpected(GprError::non_finite_input());
        }

        auto dist_ptr = prepare_fit_dist_cache(kernel, x, buffers);
        if (!dist_ptr.has_value())
        {
            return std::unexpected(std::move(dist_ptr).error());
        }

        if (buffers.core.nested.rfp_depth() < kernel.nested_depth() || buffers.core.nested.rfp_stride() < rfp_size(n))
        {
            buffers.core.nested.resize_rfp(kernel.nested_depth(), n);
        }

        std::expected<void, GprError> eval_res;
        if (*dist_ptr != nullptr && (*dist_ptr)->has_dist())
        {
            eval_res =
                kernel.apply_cached(x, **dist_ptr, buffers.core.k_mut(), buffers.core.exp_mut(), buffers.core.nested);
        }
        else
        {
            eval_res = kernel.apply_points(x, buffers.core.k_mut(), buffers.core.exp_mut(), buffers.core.nested);
        }
        if (!eval_res.has_value())
        {
            return std::unexpected(std::move(eval_res).error());
        }
        return detail::factor_assembled_k_rfp_and_mll<Storage, WorkspaceCore, true>(likelihood, y, buffers.core);
    }

}  // namespace cxxgpr
