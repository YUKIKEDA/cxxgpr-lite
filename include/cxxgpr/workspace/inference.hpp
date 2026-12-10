// SPDX-License-Identifier: Apache-2.0
/// @file inference.hpp
/// @brief ワークスペースを利用した事後予測、共分散、サンプリング、および LOO 評価ルーチン。
/// @details 事前分解済みの下三角コレスキー因子 L、事前計算済みの重み alpha、および再利用可能な
/// QueryWorkspace バッファ上で動作する精度パラメータ化 Exact GPR 推論関数を宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/workspace/buffers.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief 事前確保済みバッファを用いて事後平均および対角予測分散を out へ計算する。
    /// @details 相互共分散 K_* = k(X, X_*) を評価し、事後平均 mu_* = K_*^T * alpha を計算、
    /// V = L^-1 * K_* をインプレースで解き、対角分散 max(0, k(x_*, x_*) - ||v||_2^2)
    /// （options.variance_kind == VarianceKind::Observation の場合は + sigma_n^2）を評価する。
    /// ワークスペースおよび出力バッファのウォームアップ後はヒープ確保を行わない。
    /// @param[in] kernel 格納精度のコンパイル済み実行層カーネルツリー。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] x_train 格納精度の列優先 n x d 学習特徴量行列。
    /// @param[in] l_factor A = K + sigma_n^2 I の通常下三角 RFP コレスキー因子 L（次数 n）。
    /// @param[in] alpha 改良精度で事前計算された重みベクトル A^-1 * y（長さ n）。
    /// @param[in] x_query 格納精度の列優先 m x d クエリ特徴量行列。
    /// @param[in] options 潜在分散または観測分散を選択する予測構成。
    /// @param[in,out] workspace 必要に応じて拡張される再利用可能なクエリ時予測ワークスペース。
    /// @param[out] out 長さ m の平均および分散ベクトルが書き込まれる出力 Prediction 構造体。
    /// @return 成功時は空の expected、入力無効・次元不一致・三角方程式解法失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x_train、x_query、l_factor、または alpha が空の場合。
    /// @retval GprErrorCode::LengthMismatch l_factor.order() != n または alpha.size() != n の場合。
    /// @retval GprErrorCode::DimensionMismatch x_query.cols() != x_train.cols()、または ARD 次元と不一致の場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または座標に NaN あるいは +/-Inf が含まれる場合。
    /// @retval GprErrorCode::SizeOverflow ワークスペースのサイズ計算が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor に非正の対角ピボットが含まれる場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        [[nodiscard]] std::expected<void, GprError> predict_into(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x_train,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        MatrixRef<float> x_query,
        const PredictOptions& options,
        QueryWorkspace& workspace,
        Prediction<double>& out
    );

    /// @brief クエリ点 x_query に対する事後平均および対角予測分散を計算する。
    /// @details 新しい Prediction<double> 結果を確保し、predict_into() へ委譲する。
    /// @param[in] kernel 格納精度のコンパイル済み実行層カーネルツリー。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] x_train 格納精度の列優先 n x d 学習特徴量行列。
    /// @param[in] l_factor A = K + sigma_n^2 I の通常下三角 RFP コレスキー因子 L（次数 n）。
    /// @param[in] alpha 改良精度で事前計算された重みベクトル A^-1 * y（長さ n）。
    /// @param[in] x_query 格納精度の列優先 m x d クエリ特徴量行列。
    /// @param[in] options 潜在分散または観測分散を選択する予測構成。
    /// @param[in,out] workspace 必要に応じて拡張される再利用可能なクエリ時予測ワークスペース。
    /// @return 計算済み Prediction<double>。predict_into() が失敗した場合は GprError。
    /// @retval GprErrorCode::EmptyInput x_train、x_query、l_factor、または alpha が空の場合。
    /// @retval GprErrorCode::LengthMismatch l_factor.order() != n または alpha.size() != n の場合。
    /// @retval GprErrorCode::DimensionMismatch x_query.cols() != x_train.cols()、または ARD 次元と不一致の場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または座標に NaN あるいは +/-Inf が含まれる場合。
    /// @retval GprErrorCode::SizeOverflow ワークスペースのサイズ計算が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor に非正の対角ピボットが含まれる場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x_train,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        MatrixRef<float> x_query,
        const PredictOptions& options,
        QueryWorkspace& workspace
    );

    /// @brief 閉形式の Leave-One-Out 予測平均および分散（GPML §5.4.2）を out へ計算する。
    /// @details RFP ストレージ上で倍精度により対角精度成分 q_ii = [A^-1]_ii = ||L^-1 e_i||_2^2 を計算し、
    /// mu_LOO,i = y_i - alpha_i / q_ii および sigma^2_LOO,i = 1 / q_ii
    /// （VarianceKind::Latent の場合は sigma_n^2 を減算し 0 でクランプ）を評価する。
    /// out の容量が n 以上であればヒープ確保を行わない。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] l_factor A = K + sigma_n^2 I の通常下三角 RFP コレスキー因子 L（次数 n）。
    /// @param[in] alpha 改良精度で事前計算された重みベクトル A^-1 * y（長さ n）。
    /// @param[in] y_train 改良精度の変換済み学習目的変数ベクトル y（長さ n）。
    /// @param[in] options 潜在または観測 LOO 分散を選択する予測構成。
    /// @param[in,out] scratch_rfp L^-1 計算用に呼び出し元が提供する次数 n の変更可能 RFP ワークスペース。
    /// @param[in,out] scratch_diag [A^-1]_ii を受け取る呼び出し元提供の長さ n の倍精度スパン。
    /// @param[out] out LOO 平均および分散が書き込まれる出力 Prediction 構造体。
    /// @return 成功時は空の expected、入力無効・バッファ不正・非正の q_ii の場合は GprError。
    /// @retval GprErrorCode::EmptyInput l_factor、alpha、または y_train が空の場合。
    /// @retval GprErrorCode::LengthMismatch alpha／y_train／scratch のサイズが l_factor.order() と一致しない場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または y_train に NaN あるいは +/-Inf が含まれる場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor が特異であるか q_ii <= 0 を生じた場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 1 / q_ii、LOO 平均、または LOO 分散がオーバーフローして
    /// 非有限になった場合。
        [[nodiscard]] std::expected<void, GprError> loo_predict_into(
        const GaussianLikelihood& likelihood,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options,
        RfpMut<float> scratch_rfp,
        std::span<double> scratch_diag,
        Prediction<double>& out
    );

    /// @brief 閉形式の Leave-One-Out 予測平均および分散（GPML §5.4.2）を計算する。
    /// @details 一時的な次数 n の RFP バッファおよび長さ n の倍精度スクラッチバッファを確保し、
    /// loo_predict_into() へ委譲する。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] l_factor A = K + sigma_n^2 I の通常下三角 RFP コレスキー因子 L（次数 n）。
    /// @param[in] alpha 改良精度で事前計算された重みベクトル A^-1 * y（長さ n）。
    /// @param[in] y_train 改良精度の変換済み学習目的変数ベクトル y（長さ n）。
    /// @param[in] options 潜在または観測 LOO 分散を選択する予測構成。
    /// @return 計算済み LOO Prediction<double>。失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput l_factor、alpha、または y_train が空の場合。
    /// @retval GprErrorCode::SizeOverflow rfp_size(n) が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::LengthMismatch alpha／y_train の長さが l_factor.order() と一致しない場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または y_train に NaN あるいは +/-Inf が含まれる場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor が特異であるか q_ii <= 0 を生じた場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 1 / q_ii、LOO 平均、または LOO 分散がオーバーフローして
    /// 非有限になった場合。
        [[nodiscard]] std::expected<Prediction<double>, GprError> loo_predict(
        const GaussianLikelihood& likelihood,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options
    );

    /// @brief 倍精度 RFP 因子を用いて閉形式の Leave-One-Out 予測平均および分散を計算する。
    /// @param[in] likelihood 観測ガウスノイズ尤度。
    /// @param[in] l_factor 下三角の倍精度 RFP コレスキー因子。
    /// @param[in] alpha 倍精度の解重みベクトル alpha = A^-1 * y。
    /// @param[in] y_train 倍精度の学習目的変数ベクトル。
    /// @param[in] options Latent または Observation 分散を選択する予測オプション。
    /// @return Leave-One-Out Prediction<double>。入力無効時は GprError。
    [[nodiscard]] std::expected<Prediction<double>, GprError> loo_predict_f64(
        const GaussianLikelihood& likelihood,
        RfpRef<double> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options
    );





}  // namespace cxxgpr
