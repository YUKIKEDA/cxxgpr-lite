// SPDX-License-Identifier: Apache-2.0
/// @file predict_diagonal.hpp
/// @brief 学習済みおよび借用因子向けの内部予測エントリポイント。
#pragma once

#include "cxxgpr/workspace/inference.hpp"

#include "linalg/factor_validation.hpp"

/// @brief 所有コレスキー因子を用いた予測のための内部ヘルパー。
namespace cxxgpr::detail
{
    /// @brief 事前確保済みバッファを用いて事後平均および対角予測分散を out へ計算する。
    /// @details compute_mean_and_v_into() を呼んで mu_* と V = L^-1 * K_* を得た後、ヒープ確保なしで
    /// workspace.query_kss に k(x*_j, x*_j) を評価し、max(0, k_** - ||v_j||_2^2) (+ sigma_n^2) を求める。
    /// @param[in] kernel Storage 精度のコンパイル済み実行層カーネル木。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] x_train Storage 精度の列優先 n x d 学習特徴量行列。
    /// @param[in] l_factor A = K + sigma_n^2 I の normal 下三角 RFP コレスキー因子 L (次数 n)。
    /// @param[in] alpha Refine 精度の事前求解済み重みベクトル A^-1 * y (長さ n)。
    /// @param[in] x_query Storage 精度の列優先 m x d クエリ特徴量行列。
    /// @param[in] options 潜在分散または観測分散を選択する予測設定。
    /// @param[in,out] workspace 必要に応じて拡張される再利用可能クエリ予測ワークスペース。
    /// @param[in] validation モデルが検証済み因子を所有しているかどうか。
    /// @param[out] out 長さ m の平均および分散ベクトルが格納される出力先 Prediction 構造体。
    /// @return 成功時は空の expected、不正入力・次元・三角求解失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x_train、x_query、l_factor、または alpha が空の場合。
    /// @retval GprErrorCode::LengthMismatch l_factor.order() != n または alpha.size() != n の場合。
    /// @retval GprErrorCode::DimensionMismatch x_query.cols() != x_train.cols() または ARD 次元と不一致の場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または座標に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::SizeOverflow ワークスペースサイジングが std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor に非正の対角ピボットがある場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
    std::expected<void, GprError> predict_diagonal_into(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x_train,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        MatrixRef<float> x_query,
        const PredictOptions& options,
        QueryWorkspace& workspace,
        Prediction<double>& out,
        linalg::detail::FactorValidation validation
    );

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
        Prediction<double>& out
    );
}  // namespace cxxgpr::detail
