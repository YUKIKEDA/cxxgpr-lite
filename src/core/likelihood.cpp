// SPDX-License-Identifier: Apache-2.0
/// @file likelihood.cpp
/// @brief GaussianLikelihood の構築、パラメータ写像、および対角演算の実装。
/// @details 対数空間とユーザー空間における観測ノイズ分散の変換を検証し、
/// ノイズ対角の更新および微分を適用する。

#include "cxxgpr/core/likelihood.hpp"

#include "cxxgpr/core/checked.hpp"

#include <cmath>
#include <expected>

namespace cxxgpr
{

    namespace
    {

        /// @brief 非有限・オーバーフロー・アンダーフロー入力を拒否しつつ log(sigma_n^2) を安全に指数変換する。
        /// @details 区間境界を検査する前に、不正な対数入力、+Inf へのオーバーフロー、0.0 への
        /// アンダーフローを区別して検出する。
        /// @param[in] log_noise_variance 候補の自然対数ノイズ分散 theta。
        /// @return 狭義正かつ有限のノイズ分散 exp(theta)、または GprError。
        /// @retval GprErrorCode::InvalidNoiseVariance log_noise_variance が非有限、exp が
        /// オーバーフロー、または exp がゼロへアンダーフローした場合。
        std::expected<double, GprError> exp_validated_log_noise_variance(double log_noise_variance)
        {
            // std::exp を呼ぶ前に NaN/Inf の対数値を拒否する。
            if (!std::isfinite(log_noise_variance))
            {
                return std::unexpected(GprError::invalid_noise_variance("log noise variance must be finite"));
            }
            const double variance = std::exp(log_noise_variance);
            // 明確な診断のため、IEEE-754 の +Inf オーバーフローと 0.0 アンダーフローを個別に検出する。
            if (!std::isfinite(variance))
            {
                return std::unexpected(
                    GprError::invalid_noise_variance("noise variance overflowed to a non-finite value")
                );
            }
            if (variance <= 0.0)
            {
                return std::unexpected(GprError::invalid_noise_variance("noise variance underflowed to zero"));
            }
            return variance;
        }

    }  // namespace

    /// @brief デフォルト境界内の正かつ有限な観測ノイズ分散から尤度を構築する。
    /// @details Interval::default_positive() を判定する前に有限性と正値性を検証する。
    /// @param[in] noise_variance 候補の観測ノイズ分散 sigma_n^2。
    /// @return 検証済み GaussianLikelihood、または不正入力時の GprError。
    /// @retval GprErrorCode::InvalidNoiseVariance noise_variance が非有限または <= 0 の場合。
    /// @retval GprErrorCode::InvalidInterval noise_variance が Interval::default_positive() の範囲外の場合。
    std::expected<GaussianLikelihood, GprError> GaussianLikelihood::create(double noise_variance)
    {
        return create(noise_variance, Interval::default_positive());
    }

    /// @brief カスタム境界内の正かつ有限な観測ノイズ分散から尤度を構築する。
    /// @details @p bounds を判定する前に有限性と正値性を検証する。
    /// @param[in] noise_variance 候補の観測ノイズ分散 sigma_n^2。
    /// @param[in] bounds sigma_n^2 の境界開区間。
    /// @return 検証済み GaussianLikelihood、または不正入力・区間違反時の GprError。
    /// @retval GprErrorCode::InvalidNoiseVariance noise_variance が非有限または <= 0 の場合。
    /// @retval GprErrorCode::InvalidInterval noise_variance が bounds の範囲外の場合。
    std::expected<GaussianLikelihood, GprError> GaussianLikelihood::create(double noise_variance, Interval bounds)
    {
        // 区間境界チェックの前に、非有限または非正の入力に対して InvalidNoiseVariance を報告する。
        if (!std::isfinite(noise_variance))
        {
            return std::unexpected(GprError::invalid_noise_variance("noise variance must be finite"));
        }
        if (noise_variance <= 0.0)
        {
            return std::unexpected(GprError::invalid_noise_variance("noise variance must be positive"));
        }
        auto bounded = BoundedParam::create(noise_variance, bounds);
        if (!bounded)
        {
            return std::unexpected(std::move(bounded.error()));
        }
        return GaussianLikelihood{*bounded};
    }

    /// @brief デフォルト境界内の log(sigma_n^2) から尤度を構築する。
    /// @details exp_validated_log_noise_variance() で指数変換し、デフォルト境界に対して検証する。
    /// @param[in] log_noise_variance 候補の対数ノイズ分散 theta = log(sigma_n^2)。
    /// @return 検証済み GaussianLikelihood、または不正入力時の GprError。
    /// @retval GprErrorCode::InvalidNoiseVariance log_noise_variance が有限性または exp() 検査に失敗した場合。
    /// @retval GprErrorCode::InvalidInterval exp(log_noise_variance) が Interval::default_positive() の範囲外の場合。
    std::expected<GaussianLikelihood, GprError> GaussianLikelihood::from_log_noise_variance(double log_noise_variance)
    {
        // まずオーバーフロー/アンダーフロー検査付きで指数変換し、次にデフォルト開区間境界を適用する。
        auto variance = exp_validated_log_noise_variance(log_noise_variance);
        if (!variance)
        {
            return std::unexpected(std::move(variance.error()));
        }
        auto bounded = BoundedParam::default_positive(*variance);
        if (!bounded)
        {
            return std::unexpected(std::move(bounded.error()));
        }
        return GaussianLikelihood{*bounded};
    }

    /// @brief 現在の値が内部に留まることを確認した上で、ノイズ分散境界を更新したコピーを返す。
    /// @details 区間検査を BoundedParam::with_interval() に委譲する。
    /// @param[in] bounds sigma_n^2 の置換用開区間。
    /// @return 更新済み GaussianLikelihood、または現在の分散が bounds 外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval noise_variance() が bounds の範囲外の場合。
    std::expected<GaussianLikelihood, GprError> GaussianLikelihood::with_bounds(Interval bounds) const
    {
        // 現在格納されているノイズ分散を除外する新しい境界を拒否する。
        auto updated = noise_variance_.with_interval(bounds);
        if (!updated)
        {
            return std::unexpected(std::move(updated.error()));
        }
        return GaussianLikelihood{*updated};
    }

    /// @brief 長さエラー時に out を変更せず、長さ 1 の出力スパンへ log(sigma_n^2) を書き込む。
    /// @details 書き込み前に out.size() == 1 を検証する。
    /// @param[out] out 長さ 1 の出力先スパン。
    /// @return 成功時は空の expected、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
    std::expected<void, GprError> GaussianLikelihood::get_params(std::span<double> out) const
    {
        if (auto ok = require_count(out.size(), 1, "likelihood parameter"); !ok)
        {
            return ok;
        }
        out[0] = log_noise_variance();
        return {};
    }

    /// @brief 長さ 1 のスパンから theta をアトミックに更新する。エラー時は *this を変更しない。
    /// @details 長さを検証し、params[0] を指数変換して bounds() を確認した上で noise_variance_ へ代入する。
    /// @param[in] params 候補の log(sigma_n^2) を保持する長さ 1 の入力スパン。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch params.size() != 1 の場合。
    /// @retval GprErrorCode::InvalidNoiseVariance params[0] が非有限、または exp() がオーバーフロー/アンダーフローする場合。
    /// @retval GprErrorCode::InvalidInterval exp(params[0]) が bounds() の範囲外の場合。
    std::expected<void, GprError> GaussianLikelihood::set_params(std::span<const double> params)
    {
        // noise_variance_ を書き換える前に、長さ・対数から分散への変換・開区間境界を検証する。
        if (auto ok = require_count(params.size(), 1, "likelihood parameter"); !ok)
        {
            return ok;
        }
        auto variance = exp_validated_log_noise_variance(params[0]);
        if (!variance)
        {
            return std::unexpected(std::move(variance.error()));
        }
        auto updated = BoundedParam::create(*variance, bounds());
        if (!updated)
        {
            return std::unexpected(std::move(updated.error()));
        }
        noise_variance_ = *updated;
        return {};
    }

    /// @brief ノイズ分散の Interval を長さ 1 の出力スパンへ書き込む。
    /// @details 書き込み前に out.size() == 1 を検証する。
    /// @param[out] out 長さ 1 の出力先スパン。
    /// @return 成功時は空の expected、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
    std::expected<void, GprError> GaussianLikelihood::bounds_into(std::span<Interval> out) const
    {
        if (auto ok = require_count(out.size(), 1, "likelihood parameter"); !ok)
        {
            return ok;
        }
        out[0] = bounds();
        return {};
    }

    /// @brief カーネル行列対角の各要素に sigma_n^2 を加算する。
    /// @details k_diag[i] += sigma_n^2 をインプレースで更新する。
    /// @param[in,out] k_diag カーネル対角要素への可変スパン。
    void GaussianLikelihood::add_noise_diag(std::span<double> k_diag) const noexcept
    {
        // ループ外でスカラー noise_variance() をキャッシュし、全対角要素に一様に sigma_n^2 を加算する。
        const double noise = noise_variance();
        for (double& entry : k_diag)
        {
            entry += noise;
        }
    }

    /// @brief dK/dtheta_i の対角成分 (i = 0 で sigma_n^2) を dk_diag へ書き込む。
    /// @details param_idx == 0 の場合、dk_diag の全要素に sigma_n^2 を設定する。
    /// @param[out] dk_diag 対角勾配要素を受け取る可変スパン。
    /// @param[in] param_idx 尤度内のパラメータインデックス (0 である必要がある)。
    /// @return 成功時は空の expected、param_idx != 0 の場合は GprError。
    /// @retval GprErrorCode::IndexOutOfRange param_idx != 0 の場合。
    std::expected<void, GprError> GaussianLikelihood::noise_grad_diag(
        std::span<double> dk_diag, std::size_t param_idx
    ) const
    {
        if (param_idx != 0)
        {
            return std::unexpected(GprError::index_out_of_range("likelihood has a single parameter at index 0"));
        }
        // theta = log(sigma_n^2) のため、d(sigma_n^2)/dtheta = exp(theta) = sigma_n^2 となる。
        const double dkd_theta = noise_variance();
        for (double& entry : dk_diag)
        {
            entry = dkd_theta;
        }
        return {};
    }

}  // namespace cxxgpr
