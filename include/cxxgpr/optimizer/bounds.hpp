// SPDX-License-Identifier: Apache-2.0
/// @file bounds.hpp
/// @brief 対数空間パラメータ境界および中点単位ヤコビアン・ロジット変換。
/// @details 正の開区間 (lo, hi) について、制約付き対数空間 theta in (log(lo), log(hi)) と
/// 中点で d(theta)/dz = 1 となる無制約空間 z in R^d を相互変換する LogBounds を
/// 宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/core/rng.hpp"
#include "cxxgpr/optimizer/objective.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

/// @brief ハイパーパラメータ最適化インタフェース、座標変換、およびソルバ実装。
namespace cxxgpr::optimizer
{

    /// @brief 中点単位ヤコビアン・ロジット写像を備えた対数空間の開パラメータ境界 (log(lo), log(hi))。
    /// @details theta_i = lo_i + width_i * sigmoid(4 * z_i / width_i) により厳密な内部の対数 theta 座標と
    /// 無制約 z in R^d を相互変換し（中点 z_i = 0 で d(theta_i)/dz_i = 1）、
    /// 決定論的な対数一様リスタートサンプリングを提供する。
    class LogBounds
    {
    public:
        /// @brief Objective::fill_intervals() から対数空間境界を構築する（0 < lo < hi を要求）。
        /// @details obj.dim() を問い合わせ、ユーザー空間の Interval 境界を取得して from_intervals() に委譲する。
        /// @param[in] obj ユーザー空間の開パラメータ区間を提供する最適化目的関数。
        /// @return 検証済み LogBounds。obj が 0 次元または境界無効の場合は GprError。
        /// @retval GprErrorCode::EmptyInput obj.dim() == 0 の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間が 0 < lo < hi または有限対数を満たさない場合。
        [[nodiscard]] static std::expected<LogBounds, GprError> from_objective(const Objective& obj);

        /// @brief 明示的なユーザー空間開区間（0 < lo < hi）から対数空間境界を構築する。
        /// @details LogBounds 構築前に有限性、狭義正値性 lo > 0、順序 lo < hi、および
        /// 対数値の有限性を検証する。
        /// @param[in] intervals ユーザー空間開区間 (lo, hi) のスパン。
        /// @return 検証済み LogBounds。intervals が空または境界無効の場合は GprError。
        /// @retval GprErrorCode::EmptyInput intervals が空の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間が 0 < lo < hi または有限対数を満たさない場合。
        [[nodiscard]] static std::expected<LogBounds, GprError> from_intervals(std::span<const Interval> intervals);

        /// @brief パラメータ次元数を返す。
        /// @details 対数空間の下限および上限の個数と一致する。
        /// @return 有界パラメータの個数。
        [[nodiscard]] std::size_t dim() const noexcept { return lo_log_.size(); }

        /// @brief 対数 theta 空間の排他的下限を返す。
        /// @details 各パラメータ i in [0, dim()) に対する log(lo_i) を保持する。
        /// @return 対数空間下限の読み取り専用スパン。
        [[nodiscard]] std::span<const double> lo_log() const noexcept { return lo_log_; }

        /// @brief 対数 theta 空間の排他的上限を返す。
        /// @details 各パラメータ i in [0, dim()) に対する log(hi_i) を保持する。
        /// @return 対数空間上限の読み取り専用スパン。
        [[nodiscard]] std::span<const double> hi_log() const noexcept { return hi_log_; }

        /// @brief theta が有限で長さが dim() であり、(lo_log, hi_log) の厳密な内部にあるか検証する。
        /// @details 非空性、dim() との長さ一致、有限性、および開区間包含を検査する。
        /// @param[in] theta 候補となる対数空間パラメータベクトル。
        /// @return 成功時は空の expected、個数不正・非有限値・境界逸脱時は GprError。
        /// @retval GprErrorCode::EmptyInput theta が空の場合。
        /// @retval GprErrorCode::LengthMismatch theta.size() != dim() の場合。
        /// @retval GprErrorCode::NonFiniteInput theta のいずれかの要素が NaN または +/-Inf の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの theta[i] が (lo_log_[i], hi_log_[i]) の範囲外の場合。
        [[nodiscard]] std::expected<void, GprError> validate_log_params(std::span<const double> theta) const;

        /// @brief 制約付き対数空間 theta を、中点で d(theta)/dz = 1 となる無制約 z へ写像する。
        /// @details theta が (lo_log, hi_log) の厳密な内部にあることを検証し、p_i = (theta_i - lo_log_i) / width_i
        /// として z_i = 0.25 * width_i * log(p_i / (1 - p_i)) を適用する。
        /// @param[in] theta 長さ dim() の厳密な内部制約付き対数空間ベクトル。
        /// @param[out] out_z 無制約ロジット座標を受け取る長さ dim() の出力スパン。
        /// @return 成功時は空の expected、theta が無効または out_z の長さ不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput theta が空の場合。
        /// @retval GprErrorCode::LengthMismatch theta.size() != dim() または out_z.size() != dim() の場合。
        /// @retval GprErrorCode::NonFiniteInput theta に NaN または +/-Inf が含まれる場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの theta[i] が (lo_log_[i], hi_log_[i]) の範囲外の場合。
        [[nodiscard]] std::expected<void, GprError> to_unconstrained(
            std::span<const double> theta, std::span<double> out_z
        ) const;

        /// @brief 無制約 z を厳密な内部の対数空間 theta へ逆写像する。
        /// @details 数値安定なクランプ付きシグモイド s_i = sigmoid(4 * z_i / width_i) を評価し、
        /// lo_log_i + width_i * s_i を (nextafter(lo, hi), nextafter(hi, lo)) にクランプする。
        /// @param[in] z 長さ dim() の無制約ロジット座標ベクトル。
        /// @param[out] out_theta 内部の対数空間 theta を受け取る長さ dim() の出力スパン。
        void to_constrained(std::span<const double> z, std::span<double> out_theta) const noexcept;

        /// @brief (lo_log, hi_log) の厳密な内部から決定論的な対数一様点をサンプリングする。
        /// @details rng から u ~ open_unit() を引き、lo_log_i + width_i * u を厳密な内部へクランプして写像する。
        /// @param[in,out] rng 決定論的 Xoshiro256PlusPlus 生成器状態。
        /// @param[out] out_theta サンプリングされた対数空間パラメータを受け取る長さ dim() の出力スパン。
        void sample_log_uniform(Xoshiro256PlusPlus& rng, std::span<double> out_theta) const noexcept;

    private:
        /// @brief 検証済みの対数空間下限・上限ベクトルから LogBounds を構築する。
        /// @details 公開ファクトリが有限性と狭義順序 lo_log < hi_log を保証できるよう非公開としている。
        /// @param[in] lo_log 各パラメータの下限 log(lo)。
        /// @param[in] hi_log 各パラメータの上限 log(hi)。
        LogBounds(std::vector<double> lo_log, std::vector<double> hi_log) noexcept :
            lo_log_(std::move(lo_log)),
            hi_log_(std::move(hi_log))
        {
        }

        /// @brief 対数 theta 空間の排他的下限。
        std::vector<double> lo_log_;
        /// @brief 対数 theta 空間の排他的上限。
        std::vector<double> hi_log_;
    };

}  // namespace cxxgpr::optimizer
