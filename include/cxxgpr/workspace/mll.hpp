// SPDX-License-Identifier: Apache-2.0
/// @file mll.hpp
/// @brief 事前確保済み RFP FitBuffers 上での負の周辺対数尤度評価。
/// @details RFP 形式で A = K + sigma_n^2 * I を構築し、MKL 経由で A = L * L^T を分解、
/// alpha = A^-1 * y を解いて 0.5 * (y^T * alpha + log|A| + n * log(2*pi)) を評価する。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/workspace/buffers.hpp"

#include <expected>
#include <span>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief RFP で A = K + sigma_n^2 I を構築し、L を分解して alpha を解き、負の MLL を返す。
    /// @param[in] kernel 格納精度のコンパイル済み実行層カーネルツリー。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] x 格納精度の列優先 n x d 学習座標行列。
    /// @param[in] y 格納精度の学習目的変数ベクトル（長さ n）。
    /// @param[in,out] buffers L と alpha を受け取る事前確保済み FitBuffers。
    /// @return 負の周辺対数尤度。入力無効または分解失敗時は GprError。
        [[nodiscard]] std::expected<double, GprError> factor_and_mll(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x,
        std::span<const float> y,
        FitBuffers& buffers
    );


}  // namespace cxxgpr
