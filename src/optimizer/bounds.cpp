// SPDX-License-Identifier: Apache-2.0
/// @file bounds.cpp
/// @brief LogBounds 中点単位ヤコビアンロジット変換の実装。
/// @details 検証済み対数空間開区間境界、オーバーフロー安全なロジット/シグモイド写像、
/// 1 階・2 階連鎖律、決定的な対数一様サンプリング、およびキャッシュ付き評価を実装する。

#include "cxxgpr/optimizer/bounds.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace cxxgpr::optimizer
{
    namespace
    {

        /// @brief オーバーフローを防ぐため、exp() の前にスケール済みロジット入力へ適用する大きさクランプ。
        constexpr double k_logit_clamp = 36.0;

        /// @brief 浮動小数点オーバーフローを起こさずにロジスティックシグモイド 1 / (1 + exp(-s)) を安全に評価する。
        /// @details s を [-k_logit_clamp, k_logit_clamp] にクランプし、exp() が常に非正引数を受け取るよう
        /// s の符号で分岐する。
        /// @param[in] s 入力実数値。
        /// @return 開区間 (0, 1) 内に厳密に収まるロジスティックシグモイド値。
        [[nodiscard]] double stable_sigmoid(double s) noexcept
        {
            // 極端な引数をクランプし、オーバーフローを防ぐため負指数ブランチを選択する。
            const double clamped = std::clamp(s, -k_logit_clamp, k_logit_clamp);
            if (clamped >= 0.0)
            {
                const double e = std::exp(-clamped);
                return 1.0 / (1.0 + e);
            }
            const double e = std::exp(clamped);
            return e / (1.0 + e);
        }

        /// @brief 隣接する表現可能 double 値を用いて val を開区間 (lo, hi) 内に厳密クランプする。
        /// @details シグモイドスケーリングの丸め誤差によって端点 lo や hi に達するのを防ぐ。
        /// @param[in] val (lo, hi) の内部または近傍の候補スカラー値。
        /// @param[in] lo 排他的下界。
        /// @param[in] hi 排他的上界。
        /// @return [std::nextafter(lo, hi), std::nextafter(hi, lo)] にクランプされた値。
        [[nodiscard]] double clamp_strict_interior(double val, double lo, double hi) noexcept
        {
            // 開区間チェックが常に成立するよう、両端点から 1 ULP だけ内側へ寄せる。
            const double min_val = std::nextafter(lo, hi);
            const double max_val = std::nextafter(hi, lo);
            return std::clamp(val, min_val, max_val);
        }

    }  // namespace

    /// @brief 0 < lo < hi を要求しつつ Objective::fill_intervals() から対数空間境界を構築する。
    /// @details obj.dim() を照会してユーザー空間区間を取得し、from_intervals() に委譲する。
    /// @param[in] obj ユーザー空間のパラメータ開区間を提供する最適化目的関数。
    /// @return 検証済み LogBounds、または obj が 0 次元もしくは不正な境界を持つ場合は GprError。
    /// @retval GprErrorCode::EmptyInput obj.dim() == 0 の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの区間が 0 < lo < hi または有限対数条件に違反する場合。
    std::expected<LogBounds, GprError> LogBounds::from_objective(const Objective& obj)
    {
        const std::size_t d = obj.dim();
        if (d == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        std::vector<Interval> intervals(d, Interval::default_positive());
        if (auto res = obj.fill_intervals(intervals); !res.has_value())
        {
            return std::unexpected(std::move(res).error());
        }
        return from_intervals(intervals);
    }

    /// @brief 明示的なユーザー空間開区間 (0 < lo < hi) から対数空間境界を構築する。
    /// @details 非空性・有限性・狭義正値性、および有限かつ順序付けられた対数境界を検証する。
    /// @param[in] intervals ユーザー空間開区間 (lo, hi) のスパン。
    /// @return 検証済み LogBounds、または intervals が空もしくはいずれかの境界が不正な場合は GprError。
    /// @retval GprErrorCode::EmptyInput intervals が空の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの区間が 0 < lo < hi または有限対数条件に違反する場合。
    std::expected<LogBounds, GprError> LogBounds::from_intervals(std::span<const Interval> intervals)
    {
        if (intervals.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        std::vector<double> lo_log;
        std::vector<double> hi_log;
        lo_log.reserve(intervals.size());
        hi_log.reserve(intervals.size());
        // 正のユーザー空間境界 (lo, hi) を順序付きの有限対数空間境界へ変換する。
        for (const auto& iv : intervals)
        {
            if (!std::isfinite(iv.lo()) || !std::isfinite(iv.hi()) || iv.lo() <= 0.0 || iv.lo() >= iv.hi())
            {
                return std::unexpected(GprError::invalid_interval_bounds(iv.lo(), iv.hi()));
            }
            const double l = std::log(iv.lo());
            const double u = std::log(iv.hi());
            if (!std::isfinite(l) || !std::isfinite(u) || l >= u)
            {
                return std::unexpected(GprError::invalid_interval_bounds(iv.lo(), iv.hi()));
            }
            lo_log.push_back(l);
            hi_log.push_back(u);
        }
        return LogBounds(std::move(lo_log), std::move(hi_log));
    }

    /// @brief theta が有限であり、長さ dim() を持ち、(lo_log, hi_log) 内に厳密に含まれることを検証する。
    /// @details 空スパン・次元不一致・非有限値・厳密開区間包含を検査する。
    /// @param[in] theta 候補の対数空間パラメータベクトル。
    /// @return 成功時は空の expected、要素数不正・非有限要素・境界違反時は GprError。
    /// @retval GprErrorCode::EmptyInput theta が空の場合。
    /// @retval GprErrorCode::LengthMismatch theta.size() != dim() の場合。
    /// @retval GprErrorCode::NonFiniteInput theta のいずれかの要素が NaN または +/-Inf の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの theta[i] が (lo_log_[i], hi_log_[i]) の範囲外の場合。
    std::expected<void, GprError> LogBounds::validate_log_params(std::span<const double> theta) const
    {
        const std::size_t d = dim();
        if (theta.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (theta.size() != d)
        {
            return std::unexpected(
                GprError::length_mismatch("initial parameter length must match objective dimension")
            );
        }
        for (std::size_t i = 0; i < d; ++i)
        {
            if (!std::isfinite(theta[i]))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            if (theta[i] <= lo_log_[i] || theta[i] >= hi_log_[i])
            {
                return std::unexpected(GprError::invalid_interval_out_of_range(theta[i], lo_log_[i], hi_log_[i]));
            }
        }
        return {};
    }

    /// @brief 中点で d(theta)/dz = 1 となるよう、制約付き対数空間 theta を無制約 z へ写像する。
    /// @details 開区間内の theta と out_z 長を検証し、正規化座標 p_i in (0, 1) に対して
    /// z_i = 0.25 * width_i * log(p_i / (1 - p_i)) を適用する。
    /// @param[in] theta 長さ dim() の狭義内部制約付き対数空間ベクトル。
    /// @param[out] out_z 無制約ロジット座標を受け取る長さ dim() の出力先スパン。
    /// @return 成功時は空の expected、theta 不正または out_z 長不一致時は GprError。
    /// @retval GprErrorCode::EmptyInput theta が空の場合。
    /// @retval GprErrorCode::LengthMismatch theta.size() != dim() または out_z.size() != dim() の場合。
    /// @retval GprErrorCode::NonFiniteInput theta に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの theta[i] が (lo_log_[i], hi_log_[i]) の範囲外の場合。
    std::expected<void, GprError> LogBounds::to_unconstrained(
        std::span<const double> theta, std::span<double> out_z
    ) const
    {
        if (auto valid = validate_log_params(theta); !valid.has_value())
        {
            return valid;
        }
        const std::size_t d = dim();
        if (out_z.size() != d)
        {
            return std::unexpected(GprError::length_mismatch("unconstrained buffer length must match dimension"));
        }
        // 中点単位ヤコビアンロジットを適用する: z = (w / 4) * log((theta - lo) / (hi - theta))。
        for (std::size_t i = 0; i < d; ++i)
        {
            const double width = hi_log_[i] - lo_log_[i];
            const double p = (theta[i] - lo_log_[i]) / width;
            out_z[i] = 0.25 * width * std::log(p / (1.0 - p));
        }
        return {};
    }

    /// @brief 無制約 z を狭義内部の対数空間 theta へ逆写像する。
    /// @details 狭義内部にクランプした lo_log_i + width_i * sigmoid(4 * z_i / width_i) を評価する。
    /// @param[in] z 長さ dim() の無制約ロジット座標ベクトル。
    /// @param[out] out_theta 内部対数空間 theta を受け取る長さ dim() の出力先スパン。
    void LogBounds::to_constrained(std::span<const double> z, std::span<double> out_theta) const noexcept
    {
        const std::size_t d = dim();
        for (std::size_t i = 0; i < d; ++i)
        {
            const double width = hi_log_[i] - lo_log_[i];
            const double sig = stable_sigmoid((4.0 * z[i]) / width);
            out_theta[i] = clamp_strict_interior(lo_log_[i] + (width * sig), lo_log_[i], hi_log_[i]);
        }
    }

    /// @brief (lo_log, hi_log) 内に厳密に収まる決定的な対数一様点をサンプリングする。
    /// @details (0, 1) 上の rng.open_unit() を用い、各対数空間区間の狭義内部へクランプする。
    /// @param[in,out] rng 決定的な Xoshiro256PlusPlus 乱数生成器状態。
    /// @param[out] out_theta サンプリングされた対数空間パラメータを受け取る長さ dim() の出力先スパン。
    void LogBounds::sample_log_uniform(Xoshiro256PlusPlus& rng, std::span<double> out_theta) const noexcept
    {
        const std::size_t d = dim();
        for (std::size_t i = 0; i < d; ++i)
        {
            const double u = rng.open_unit();
            const double width = hi_log_[i] - lo_log_[i];
            out_theta[i] = clamp_strict_interior(lo_log_[i] + (width * u), lo_log_[i], hi_log_[i]);
        }
    }

}  // namespace cxxgpr::optimizer
