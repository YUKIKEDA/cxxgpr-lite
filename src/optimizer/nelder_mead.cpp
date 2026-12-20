// SPDX-License-Identifier: Apache-2.0
/// @file nelder_mead.cpp
/// @brief ロジット変換パラメータ境界上での Nelder-Mead 単体法最適化の実装。
/// @details 無制約ロジット座標における微分不要な単体初期化、反射、拡大、外側/内側収縮、
/// 縮小ステップ、およびマルチスタート再起動を実装する。

#include "cxxgpr/optimizer/nelder_mead.hpp"

#include "cxxgpr/optimizer/bounds.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "common.hpp"

namespace cxxgpr::optimizer
{
    namespace
    {

        /// @brief 無制約ロジット座標 z から制約付き log-theta 空間の obj を評価する。
        /// @details z の有限性をガードし、bounds.to_constrained() で z を theta_buf へ写像して
        /// obj.value(theta_buf) を呼び出し、非有限スカラー出力を拒否する。
        /// @param[in,out] obj log-theta 空間で評価される目的関数。
        /// @param[in] bounds z -> theta 変換を規定する対数空間境界。
        /// @param[in] z 長さ bounds.dim() の無制約ロジット座標ベクトル。
        /// @param[in,out] theta_buf 長さ bounds.dim() の呼び出し元提供スクラッチスパン。
        /// @return z における有限の目的関数値、評価失敗または非有限値返却時は GprError。
        /// @retval GprErrorCode::NonFiniteInput z または評価された目的関数値が非有限の場合。
        [[nodiscard]] std::expected<double, GprError> eval_logit(
            Objective& obj, const LogBounds& bounds, std::span<const double> z, std::span<double> theta_buf
        )
        {
            // 対数 theta 開区間境界へ変換する前に、非有限の無制約座標を拒否する。
            for (const double val : z)
            {
                if (!std::isfinite(val))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            bounds.to_constrained(z, theta_buf);
            auto res = obj.value(theta_buf);
            if (!res.has_value())
            {
                return res;
            }
            if (!std::isfinite(*res))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return res;
        }

        /// @brief initial_theta から単一スタートの Nelder-Mead 単体最適化を 1 回実行する。
        /// @details initial_theta をロジット z0 に変換し、軸方向摂動で d + 1 個の単体頂点を構築し、
        /// 目的値幅と単体直径の双方が tolerance を満たすか max_iterations に達するまで、
        /// 反射 (alpha = 1)・拡大 (gamma = 2)・外側/内側収縮 (rho = 0.5)・全単体縮小 (sigma = 0.5)
        /// により最悪頂点を反復更新する。
        /// @param[in,out] obj log-theta 空間で評価される目的関数。
        /// @param[in] bounds z <-> theta 変換を規定する対数空間境界。
        /// @param[in] initial_theta bounds 内に厳密に収まる初期対数空間パラメータベクトル。
        /// @param[in] max_iterations 最大単体反復回数。
        /// @param[in] tolerance 単体値幅および頂点無限大ノルム距離に対する収束許容誤差。
        /// @return log-theta 空間へ逆写像した最良頂点を持つ OptimizerResult、失敗時は GprError。
        /// @retval GprErrorCode::NonFiniteInput いずれかの単体評価が非有限値を生成した場合。
        [[nodiscard]] std::expected<OptimizerResult, GprError> run_nelder_mead_single(
            Objective& obj,
            const LogBounds& bounds,
            std::span<const double> initial_theta,
            std::size_t max_iterations,
            double tolerance
        )
        {
            const std::size_t d = bounds.dim();
            std::vector<double> z0(d);
            if (auto u = bounds.to_unconstrained(initial_theta, z0); !u.has_value())
            {
                return std::unexpected(std::move(u).error());
            }

            // 相対 5% ステップ (0 近傍では 0.25) を用いて z0 の周囲に d + 1 個の単体頂点を初期化する。
            const std::size_t n_verts = d + 1U;
            std::vector<std::vector<double>> verts(n_verts, z0);
            for (std::size_t k = 1; k < n_verts; ++k)
            {
                const std::size_t coord = k - 1U;
                const double step = (std::abs(z0[coord]) > 1e-6) ? (0.05 * z0[coord]) : 0.25;
                verts[k][coord] += step;
            }

            std::vector<double> theta_buf(d);
            std::vector<double> vals(n_verts, 0.0);
            for (std::size_t k = 0; k < n_verts; ++k)
            {
                auto v = eval_logit(obj, bounds, verts[k], theta_buf);
                if (!v.has_value())
                {
                    return std::unexpected(std::move(v).error());
                }
                vals[k] = *v;
            }

            std::vector<std::size_t> order(n_verts);
#if defined(__cpp_lib_ranges_iota) && (__cpp_lib_ranges_iota >= 202202L)
            std::ranges::iota(order, 0U);
#else
            // NOLINTNEXTLINE(modernize-use-ranges)
            std::iota(order.begin(), order.end(), std::size_t{0});
#endif
            auto sort_simplex = [&]()
            {
                std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return vals[a] < vals[b]; });
            };

            // 標準 Nelder-Mead 単体系数: 反射・拡大・収縮・縮小。
            constexpr double k_alpha = 1.0;
            constexpr double k_gamma = 2.0;
            constexpr double k_rho = 0.5;
            constexpr double k_sigma = 0.5;

            std::vector<double> centroid(d);
            std::vector<double> xr(d);
            std::vector<double> xe(d);
            std::vector<double> xc(d);

            std::size_t iter = 0;
            bool converged = false;

            for (; iter < max_iterations; ++iter)
            {
                sort_simplex();
                const std::size_t best_idx = order[0];
                const std::size_t second_worst_idx = order[n_verts - 2U];
                const std::size_t worst_idx = order[n_verts - 1U];

                // 目的値幅と単体直径の双方が tolerance を下回ったときにのみ終了する。
                const double f_diff = vals[worst_idx] - vals[best_idx];
                double max_dist = 0.0;
                for (std::size_t k = 1; k < n_verts; ++k)
                {
                    const auto& vk = verts[order[k]];
                    const auto& v0 = verts[best_idx];
                    for (std::size_t i = 0; i < d; ++i)
                    {
                        max_dist = std::max(max_dist, std::abs(vk[i] - v0[i]));
                    }
                }
                if (f_diff <= tolerance * std::max(1.0, std::abs(vals[best_idx])) && max_dist <= tolerance)
                {
                    converged = true;
                    break;
                }

                // 最悪頂点を除く上位 d 個の頂点の重心を計算する。
                std::ranges::fill(centroid, 0.0);
                for (std::size_t k = 0; k < n_verts - 1U; ++k)
                {
                    const auto& vk = verts[order[k]];
                    for (std::size_t i = 0; i < d; ++i)
                    {
                        centroid[i] += vk[i];
                    }
                }
                const double inv_d = 1.0 / static_cast<double>(d);
                for (std::size_t i = 0; i < d; ++i)
                {
                    centroid[i] *= inv_d;
                }

                // 最悪頂点から遠ざかる方向へ重心に関して反射する。
                for (std::size_t i = 0; i < d; ++i)
                {
                    xr[i] = centroid[i] + (k_alpha * (centroid[i] - verts[worst_idx][i]));
                }
                auto fr = eval_logit(obj, bounds, xr, theta_buf);
                if (!fr.has_value())
                {
                    return std::unexpected(std::move(fr).error());
                }

                if (*fr >= vals[best_idx] && *fr < vals[second_worst_idx])
                {
                    verts[worst_idx] = xr;
                    vals[worst_idx] = *fr;
                    continue;
                }

                if (*fr < vals[best_idx])
                {
                    // 反射が単体の厳密な新最小値を達成した場合に拡大する。
                    for (std::size_t i = 0; i < d; ++i)
                    {
                        xe[i] = centroid[i] + (k_gamma * (xr[i] - centroid[i]));
                    }
                    auto fe = eval_logit(obj, bounds, xe, theta_buf);
                    if (fe.has_value() && *fe < *fr)
                    {
                        verts[worst_idx] = xe;
                        vals[worst_idx] = *fe;
                    }
                    else
                    {
                        verts[worst_idx] = xr;
                        vals[worst_idx] = *fr;
                    }
                    continue;
                }

                // 反射が最悪頂点より改善した場合は外側収縮、そうでなければ内側収縮を行う。
                if (*fr < vals[worst_idx])
                {
                    for (std::size_t i = 0; i < d; ++i)
                    {
                        xc[i] = centroid[i] + (k_rho * (xr[i] - centroid[i]));
                    }
                    auto fc = eval_logit(obj, bounds, xc, theta_buf);
                    if (fc.has_value() && *fc <= *fr)
                    {
                        verts[worst_idx] = xc;
                        vals[worst_idx] = *fc;
                        continue;
                    }
                }
                else
                {
                    for (std::size_t i = 0; i < d; ++i)
                    {
                        xc[i] = centroid[i] - (k_rho * (centroid[i] - verts[worst_idx][i]));
                    }
                    auto fc = eval_logit(obj, bounds, xc, theta_buf);
                    if (fc.has_value() && *fc < vals[worst_idx])
                    {
                        verts[worst_idx] = xc;
                        vals[worst_idx] = *fc;
                        continue;
                    }
                }

                // 収縮に失敗した場合、最良以外の全頂点を最良頂点へ向かって半分縮小する。
                const auto& v_best = verts[best_idx];
                for (std::size_t k = 1; k < n_verts; ++k)
                {
                    const std::size_t idx = order[k];
                    for (std::size_t i = 0; i < d; ++i)
                    {
                        verts[idx][i] = v_best[i] + (k_sigma * (verts[idx][i] - v_best[i]));
                    }
                    auto fs = eval_logit(obj, bounds, verts[idx], theta_buf);
                    if (!fs.has_value())
                    {
                        return std::unexpected(std::move(fs).error());
                    }
                    vals[idx] = *fs;
                }
            }

            if (!converged)
            {
                sort_simplex();
            }
            const std::size_t best_idx = order[0];
            bounds.to_constrained(verts[best_idx], theta_buf);
            return OptimizerResult{
                .params = std::move(theta_buf),
                .value = vals[best_idx],
                .iterations = iter,
                .converged = converged,
            };
        }

    }  // namespace

    /// @brief 対数空間の initial_params から開始して obj を最小化する。
    /// @details tolerance_ >= 0 を検証し、run_nelder_mead_single() を用いて
    /// detail::run_with_restarts() に委譲する。
    /// @param[in,out] obj log-theta 空間で評価される目的関数。
    /// @param[in] initial_params 目的関数境界内に厳密に収まる初期対数空間パラメータベクトル。
    /// @return 初回実行と再起動全体で最良の OptimizerResult、設定/入力不正時は GprError。
    /// @retval GprErrorCode::InvalidConfig tolerance が非有限または負の場合。
    /// @retval GprErrorCode::EmptyInput obj.dim() == 0 または initial_params が空の場合。
    /// @retval GprErrorCode::LengthMismatch initial_params.size() != obj.dim() の場合。
    /// @retval GprErrorCode::NonFiniteInput initial_params または単体評価が非有限値を返す場合。
    /// @retval GprErrorCode::InvalidInterval 目的関数区間または initial_params が境界外の場合。
    std::expected<OptimizerResult, GprError> NelderMead::optimize(
        Objective& obj, std::span<const double> initial_params
    ) const
    {
        if (!std::isfinite(tolerance_) || tolerance_ < 0.0)
        {
            return std::unexpected(GprError::invalid_config("tolerance must be finite and non-negative"));
        }
        return detail::run_with_restarts(
            obj, initial_params, restarts_, [&](const LogBounds& bounds, std::span<const double> start_theta)
        { return run_nelder_mead_single(obj, bounds, start_theta, max_iterations_, tolerance_); }
        );
    }

}  // namespace cxxgpr::optimizer
