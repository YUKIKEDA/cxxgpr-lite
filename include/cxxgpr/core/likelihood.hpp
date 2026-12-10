// SPDX-License-Identifier: Apache-2.0
/// @file likelihood.hpp
/// @brief ガウス観測ノイズ尤度のパラメータ化および対角ヘルパ。
/// @details 開区間 Interval 内に制約された等分散観測ノイズ分散 sigma_n^2 をモデル化し、
/// 最適化向けに theta = log(sigma_n^2) としてパラメータ化する。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"

#include <cstddef>
#include <expected>
#include <span>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief 対数空間で theta = log(sigma_n^2) とパラメータ化されるガウス観測ノイズ尤度。
    /// @details ノイズ分散の厳密な正値性と有界性を強制しつつ、ハイパーパラメータ最適化器が期待する
    /// 単一の対数ノイズパラメータインタフェースを提供する。
    class GaussianLikelihood
    {
    public:
        /// @brief 既定境界内の正かつ有限な観測ノイズ分散から尤度を構築する。
        /// @details 先に有限性と正値性を検証し、その後 Interval::default_positive() を確認する。
        /// @param[in] noise_variance ユーザー単位系の観測ノイズ分散 sigma_n^2。
        /// @return 検証済み GaussianLikelihood。分散が無効な場合は GprError。
        /// @retval GprErrorCode::InvalidNoiseVariance noise_variance が非有限または 0 以下の場合。
        /// @retval GprErrorCode::InvalidInterval noise_variance が Interval::default_positive() の範囲外の場合。
        [[nodiscard]] static std::expected<GaussianLikelihood, GprError> create(double noise_variance);

        /// @brief カスタム境界内の正かつ有限な観測ノイズ分散から尤度を構築する。
        /// @details 先に有限性と正値性を検証し、その後 noise_variance が @p bounds の厳密な内部に
        /// あることを確認する。
        /// @param[in] noise_variance ユーザー単位系の観測ノイズ分散 sigma_n^2。
        /// @param[in] bounds sigma_n^2 の境界開区間。
        /// @return 検証済み GaussianLikelihood。分散無効または区間違反時は GprError。
        /// @retval GprErrorCode::InvalidNoiseVariance noise_variance が非有限または 0 以下の場合。
        /// @retval GprErrorCode::InvalidInterval noise_variance が bounds の範囲外の場合。
        [[nodiscard]] static std::expected<GaussianLikelihood, GprError> create(double noise_variance, Interval bounds);

        /// @brief 既定境界内の log(sigma_n^2) から尤度を構築する。
        /// @details Interval::default_positive() を確認する前にオーバーフローとアンダーフローを防ぎつつ
        /// log_noise_variance を安全に指数変換する。
        /// @param[in] log_noise_variance 自然対数 theta = log(sigma_n^2)。
        /// @return 検証済み GaussianLikelihood。対数分散が無効な場合は GprError。
        /// @retval GprErrorCode::InvalidNoiseVariance log_noise_variance が非有限、または
        /// exp() がオーバーフロー／アンダーフローする場合。
        /// @retval GprErrorCode::InvalidInterval exp(log_noise_variance) が
        /// Interval::default_positive() の範囲外の場合。
        [[nodiscard]] static std::expected<GaussianLikelihood, GprError> from_log_noise_variance(
            double log_noise_variance
        );

        /// @brief 観測ノイズ分散 sigma_n^2 = exp(theta) を返す。
        /// @details 有限かつ bounds() の厳密な内部にあることが保証される。
        /// @return ユーザー単位系のノイズ分散。
        [[nodiscard]] constexpr double noise_variance() const noexcept { return noise_variance_.value(); }

        /// @brief 対数ノイズパラメータ theta = log(sigma_n^2) を返す。
        /// @details 最適化器パラメータベクトルのインデックス 0 の値と一致する。
        /// @return noise_variance() の自然対数。
        [[nodiscard]] double log_noise_variance() const noexcept { return noise_variance_.ln(); }

        /// @brief ユーザー単位系で sigma_n^2 を制約する開区間を返す。
        /// @details with_bounds() で更新されない限り Interval::default_positive() が既定となる。
        /// @return noise_variance() の境界 Interval。
        [[nodiscard]] constexpr Interval bounds() const noexcept { return noise_variance_.interval(); }

        /// @brief 現在値が内部に留まることを確認したうえで、ノイズ分散の境界を更新したコピーを返す。
        /// @details *this は変更せず、noise_variance() が bounds の範囲外であればエラーを返す。
        /// @param[in] bounds sigma_n^2 の新しい境界開区間。
        /// @return 更新された GaussianLikelihood。現在の分散が bounds の範囲外なら GprError。
        /// @retval GprErrorCode::InvalidInterval noise_variance() が bounds の厳密な内部にない場合。
        [[nodiscard]] std::expected<GaussianLikelihood, GprError> with_bounds(Interval bounds) const;

        /// @brief 尤度の最適化器パラメータ数を返す（常に 1）。
        /// @details 単一スカラーパラメータ theta = log(sigma_n^2) を表す。
        /// @return 常に 1 を返す。
        [[nodiscard]] constexpr std::size_t num_params() const noexcept { return 1; }

        /// @brief 長さ 1 の出力スパンへ log(sigma_n^2) を書き込む（長さエラー時は out を変更しない）。
        /// @details out.size() == 1 を要求する。
        /// @param[out] out theta = log(sigma_n^2) を受け取る長さ 1 の出力スパン。
        /// @return 成功時は空の expected、長さ不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 長さ 1 のスパンから theta をアトミックに更新する（エラー時は *this を変更しない）。
        /// @details コミット前にスパン長、有限性／exp 範囲、および現在の bounds() を検証する。
        /// @param[in] params 候補となる log(sigma_n^2) を格納した長さ 1 の入力スパン。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 1 の場合。
        /// @retval GprErrorCode::InvalidNoiseVariance params[0] が非有限、または
        /// exp(params[0]) がオーバーフロー／アンダーフローする場合。
        /// @retval GprErrorCode::InvalidInterval exp(params[0]) が bounds() の範囲外の場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief ノイズ分散の Interval を長さ 1 の出力スパンへ書き込む。
        /// @details out.size() == 1 を要求し、長さ不一致時は out を変更しない。
        /// @param[out] out bounds() を受け取る長さ 1 の出力スパン。
        /// @return 成功時は空の expected、長さ不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief カーネル行列の各対角成分に sigma_n^2 を加算する。
        /// @details ゼロアロケーションで要素ごとのインプレース加算 entry += noise_variance() を行う。
        /// @param[in,out] k_diag グラム行列の n 個の対角成分を指す変更可能スパン。
        void add_noise_diag(std::span<double> k_diag) const noexcept;

        /// @brief dK/dtheta_i の対角成分（i = 0 に対して sigma_n^2）を dk_diag に書き込む。
        /// @details d(sigma_n^2)/d(log(sigma_n^2)) = sigma_n^2 を用い、param_idx != 0 は拒否する。
        /// @param[out] dk_diag n 個の対角微分要素を受け取る変更可能スパン。
        /// @param[in] param_idx 0 始まりの尤度パラメータインデックス（0 でなければならない）。
        /// @return 成功時は空の expected、param_idx が範囲外の場合は GprError。
        /// @retval GprErrorCode::IndexOutOfRange param_idx != 0 の場合。
        [[nodiscard]] std::expected<void, GprError> noise_grad_diag(
            std::span<double> dk_diag, std::size_t param_idx
        ) const;

        /// @brief 2 つの GaussianLikelihood インスタンスの値等価性を比較する。
        /// @details 内部の BoundedParam の値と区間を比較する。
        /// @param[in] other 比較対象の GaussianLikelihood インスタンス。
        /// @return ノイズ分散と境界が一致すれば true。
        [[nodiscard]] constexpr bool operator==(const GaussianLikelihood& other) const noexcept = default;

    private:
        /// @brief 検証済み BoundedParam から GaussianLikelihood を構築する。
        /// @details 公開ファクトリが有効な正値性と区間不変条件を保証できるよう非公開としている。
        /// @param[in] noise_variance 検証済みの観測ノイズ分散有界パラメータ。
        explicit constexpr GaussianLikelihood(BoundedParam noise_variance) noexcept : noise_variance_(noise_variance) {}

        /// @brief ユーザー単位系の有界観測ノイズ分散 sigma_n^2。
        BoundedParam noise_variance_;
    };

}  // namespace cxxgpr
