// SPDX-License-Identifier: Apache-2.0
/// @file fsa.cpp
/// @brief コーシー提案および差分更新を備えた高速焼きなまし法 (Fast Simulated Annealing) の実装。
/// @details Clamp/Reflect 境界射影、Ingber 指数冷却、メトロポリス採択、
/// Objective::value_at_changes() 向けのビット厳密変更インデックス追跡、およびマルチスタート再起動を実装する。

#include "cxxgpr/optimizer/fsa.hpp"

#include "cxxgpr/core/rng.hpp"
#include "cxxgpr/optimizer/bounds.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <vector>

#include "common.hpp"

namespace cxxgpr::optimizer
{
    namespace
    {

        /// @brief 提案座標を厳密開区間 (lo, hi) 内に射影し直す。
        /// @details BoundaryPolicy::Clamp では [nextafter(lo, hi), nextafter(hi, lo)] にクランプし、
        /// BoundaryPolicy::Reflect では周期 2*width の三角波を用いて超過距離を lo と hi の間に折り返す。
        /// @param[in] val log-theta 空間での提案スカラー値。
        /// @param[in] lo log-theta 空間での排他的下界。
        /// @param[in] hi log-theta 空間での排他的上界。
        /// @param[in] policy 境界射影戦略 (Clamp または Reflect)。
        /// @return (lo, hi) 内に厳密に収まる射影済み座標。
        [[nodiscard]] double apply_boundary(double val, double lo, double hi, BoundaryPolicy policy) noexcept
        {
            const double lo_bound = std::nextafter(lo, hi);
            const double hi_bound = std::nextafter(hi, lo);
            if (policy == BoundaryPolicy::Clamp)
            {
                return std::clamp(val, lo_bound, hi_bound);
            }
            // 周期 2 * width の周期三角波を用いて、(lo, hi) 外の値を境界で折り返す。
            const double width = hi - lo;
            if (val > lo && val < hi)
            {
                return val;
            }
            const double period = 2.0 * width;
            double offset = std::fmod(val - lo, period);
            if (offset < 0.0)
            {
                offset += period;
            }
            val = (offset <= width) ? (lo + offset) : (hi - (offset - width));
            return std::clamp(val, lo_bound, hi_bound);
        }

        /// @brief initial_theta から単一スタートの高速焼きなまし軌跡を 1 本実行する。
        /// @details obj.value() で initial_theta を評価し、Ingber 冷却下で座標 iter % d を巡回しながら
        /// コーシー歩幅 temp * tan(pi * (u - 0.5)) を提案し、Objective::value_at_changes() 向けに last_eval との
        /// ビット厳密な変更インデックスを検出してメトロポリス基準で採択する。
        /// @param[in,out] obj log-theta 空間で評価される目的関数 (value_at_changes() に対応)。
        /// @param[in] bounds 境界射影用の対数空間開区間境界。
        /// @param[in] initial_theta bounds 内に厳密に収まる初期対数空間パラメータベクトル。
        /// @param[in] max_iterations 実行する最大焼きなましステップ数。
        /// @param[in] initial_temperature 正の初期焼きなまし温度 T_0。
        /// @param[in] cooling_rate 非負の Ingber 冷却係数 c。
        /// @param[in] seed この軌跡用の決定的な 64 ビット PRNG シード。
        /// @param[in] boundary_policy 境界外射影ポリシー (Clamp または Reflect)。
        /// @return 軌跡上で見つかった最良パラメータ、または初期評価失敗時は GprError。
        /// @retval GprErrorCode::NonFiniteInput 初期評価が NaN または +/-Inf を返した場合。
        [[nodiscard]] std::expected<OptimizerResult, GprError> run_fsa_single(
            Objective& obj,
            const LogBounds& bounds,
            std::span<const double> initial_theta,
            std::size_t max_iterations,
            double initial_temperature,
            double cooling_rate,
            std::uint64_t seed,
            BoundaryPolicy boundary_policy
        )
        {
            const std::size_t d = bounds.dim();
            std::vector<double> current(initial_theta.begin(), initial_theta.end());
            auto init_val = obj.value(current);
            if (!init_val.has_value())
            {
                return std::unexpected(std::move(init_val).error());
            }
            if (!std::isfinite(*init_val))
            {
                return std::unexpected(GprError::non_finite_input());
            }

            double current_val = *init_val;
            std::vector<double> best_theta = current;
            double best_val = current_val;

            // 全次元ベクタコピーを避け、candidate を current と同期維持しつつ高々 2 座標の差分を O(1) で追跡する。
            std::vector<double> last_eval = current;
            std::vector<double> candidate = current;
            std::optional<std::size_t> last_unaccepted_coord;
            std::array<std::size_t, 2U> changed_buf{};

            const auto lo_log = bounds.lo_log();
            const auto hi_log = bounds.hi_log();
            Xoshiro256PlusPlus rng(seed);
            const double inv_d = 1.0 / static_cast<double>(d);

            const double inv_max_iter = (max_iterations > 0U) ? (1.0 / static_cast<double>(max_iterations)) : 0.0;
            for (std::size_t iter = 0; iter < max_iterations; ++iter)
            {
                // Ingber 指数冷却スケジュール T(k) = T_0 * exp(-c * (k / K)^(1 / d)) とコーシー提案。
                const double progress = static_cast<double>(iter + 1U) * inv_max_iter;
                const double temp = initial_temperature * std::exp(-cooling_rate * std::pow(progress, inv_d));
                const std::size_t coord = iter % d;
                const double u = rng.open_unit();
                const double step = temp * std::tan(std::numbers::pi * (u - 0.5));

                candidate[coord] = apply_boundary(current[coord] + step, lo_log[coord], hi_log[coord], boundary_policy);

                std::size_t n_changed = 0U;
                const auto push_if_diff = [&](std::size_t idx) noexcept
                {
                    if (std::bit_cast<std::uint64_t>(candidate[idx]) != std::bit_cast<std::uint64_t>(last_eval[idx]))
                    {
                        changed_buf[n_changed++] = idx;
                    }
                };
                if (last_unaccepted_coord.has_value() && *last_unaccepted_coord != coord)
                {
                    const std::size_t p = *last_unaccepted_coord;
                    if (p < coord)
                    {
                        push_if_diff(p);
                        push_if_diff(coord);
                    }
                    else
                    {
                        push_if_diff(coord);
                        push_if_diff(p);
                    }
                }
                else
                {
                    push_if_diff(coord);
                }
                const std::span<const std::size_t> changed_indices(changed_buf.data(), n_changed);

                // 境界クランプによって候補が last_eval と完全に一致した場合は目的関数呼び出しをスキップする。
                auto cand_res = changed_indices.empty() ? std::expected<double, GprError>(current_val)
                                                        : obj.value_at_changes(candidate, changed_indices);
                for (const std::size_t idx : changed_indices)
                {
                    last_eval[idx] = candidate[idx];
                }
                if (!cand_res.has_value() || !std::isfinite(*cand_res))
                {
                    if (!changed_indices.empty())
                    {
                        obj.notify_candidate_accepted(false);
                    }
                    candidate[coord] = current[coord];
                    last_unaccepted_coord =
                        (std::bit_cast<std::uint64_t>(last_eval[coord]) != std::bit_cast<std::uint64_t>(current[coord]))
                        ? std::optional<std::size_t>(coord)
                        : std::nullopt;
                    continue;
                }

                // メトロポリス採択基準: 降下移動はすべて採択し、上昇移動は確率 exp(-delta / temp) で採択する。
                const double cand_val = *cand_res;
                const double delta = cand_val - current_val;
                const bool accept = (delta <= 0.0) || (temp > 0.0 && rng.unit() < std::exp(-delta / temp));
                if (!changed_indices.empty())
                {
                    obj.notify_candidate_accepted(accept);
                }
                if (accept)
                {
                    current[coord] = candidate[coord];
                    current_val = cand_val;
                    last_unaccepted_coord.reset();
                    if (current_val < best_val)
                    {
                        best_val = current_val;
                        best_theta = current;
                    }
                }
                else
                {
                    candidate[coord] = current[coord];
                    last_unaccepted_coord =
                        (std::bit_cast<std::uint64_t>(last_eval[coord]) != std::bit_cast<std::uint64_t>(current[coord]))
                        ? std::optional<std::size_t>(coord)
                        : std::nullopt;
                }
            }

            return OptimizerResult{
                .params = std::move(best_theta),
                .value = best_val,
                .iterations = max_iterations,
                .converged = true,
            };
        }

    }  // namespace

    /// @brief 対数空間の initial_params から開始して obj を最小化する。
    /// @details initial_temperature_ > 0 および cooling_rate_ >= 0 を検証し、軌跡ごとに
    /// run_seed = seed_ + run_idx をインクリメントしながら detail::run_with_restarts() に委譲する。
    /// @param[in,out] obj log-theta 空間で評価される目的関数 (value_at_changes() に対応)。
    /// @param[in] initial_params 目的関数境界内に厳密に収まる初期対数空間パラメータベクトル。
    /// @return 初回実行と再起動全体で最良の OptimizerResult、設定/入力不正時は GprError。
    /// @retval GprErrorCode::InvalidConfig initial_temperature <= 0、cooling_rate < 0、または非有限の場合。
    /// @retval GprErrorCode::EmptyInput obj.dim() == 0 または initial_params が空の場合。
    /// @retval GprErrorCode::LengthMismatch initial_params.size() != obj.dim() の場合。
    /// @retval GprErrorCode::NonFiniteInput initial_params または初期目的関数値が非有限の場合。
    /// @retval GprErrorCode::InvalidInterval 目的関数区間または initial_params が境界外の場合。
    std::expected<OptimizerResult, GprError> FastSimulatedAnnealing::optimize(
        Objective& obj, std::span<const double> initial_params
    ) const
    {
        if (!std::isfinite(initial_temperature_) || initial_temperature_ <= 0.0)
        {
            return std::unexpected(GprError::invalid_config("initial_temperature must be finite and positive"));
        }
        if (!std::isfinite(cooling_rate_) || cooling_rate_ < 0.0)
        {
            return std::unexpected(GprError::invalid_config("cooling_rate must be finite and non-negative"));
        }
        // マルチスタート軌跡が異なるコーシー乱数列を探索するよう、スタートごとの PRNG シードを決定的にずらす。
        std::size_t run_idx = 0U;
        return detail::run_with_restarts(
            obj, initial_params, restarts_, [&](const LogBounds& bounds, std::span<const double> start_theta)
        {
            const std::uint64_t run_seed = seed_ + run_idx;
            ++run_idx;
            return run_fsa_single(
                obj, bounds, start_theta, max_iterations_, initial_temperature_, cooling_rate_, run_seed,
                boundary_policy_
            );
        }
        );
    }

}  // namespace cxxgpr::optimizer
