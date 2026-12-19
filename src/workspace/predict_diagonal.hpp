// SPDX-License-Identifier: Apache-2.0
/// @file predict_diagonal.hpp
/// @brief 学習済みおよび借用因子向けの内部予測エントリポイント。
#pragma once

#include "cxxgpr/workspace/inference.hpp"

/// @brief 所有コレスキー因子を用いた予測のための内部ヘルパー。
namespace cxxgpr::detail
{
    /// @brief 倍精度交差カーネル評価を 1 回のみ列ブロック実行し、平均算出と単精度 L 求解・分散算出を融合する。
    /// @param[in] kernel_f64 倍精度コンパイル済みカーネル。
    /// @param[in] likelihood 学習済みガウス尤度。
    /// @param[in] x_train_f64 倍精度学習座標 (`n x d`)。
    /// @param[in] l_f32 検証済みの単精度 RFP コレスキー因子 (`n`)。
    /// @param[in] alpha 改良済み倍精度重み (`n`)。
    /// @param[in] x_query_f64 倍精度クエリ座標 (`m x d`)。
    /// @param[in] options 予測オプション。
    /// @param[in,out] ws 再利用可能クエリワークスペース。
    /// @param[out] out 出力予測モーメント。
    /// @param[in] train_prevalidated x_train_f64 の有限性が事前検証済みである場合は true。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> predict_mixed_streamed_into(
        const CompiledKernel<double>& kernel_f64,
        const GaussianLikelihood& likelihood,
        MatrixRef<double> x_train_f64,
        RfpRef<float> l_f32,
        std::span<const double> alpha,
        MatrixRef<double> x_query_f64,
        const PredictOptions& options,
        QueryWorkspace& ws,
        Prediction<double>& out,
        bool train_prevalidated = false
    );
}  // namespace cxxgpr::detail
