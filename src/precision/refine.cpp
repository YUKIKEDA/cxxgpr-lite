// SPDX-License-Identifier: Apache-2.0
/// @file refine.cpp
/// @brief 混合精度反復改良、ノルム計算、および昇格残差の実装。
/// @details 無限大ノルムヘルパー、相対残差スケーリング検査、列優先の
/// float から double への残差計算、および停滞フォールバック付き refine_in_place() ループを実装する。

#include "cxxgpr/precision/refine.hpp"

#include "cxxgpr/core/checked.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <immintrin.h>
#include <limits>
#include <optional>
#include <utility>

namespace cxxgpr
{

    namespace
    {

        /// @brief スケール付き相対残差収束判定の評価結果。
        /// @details 数値的な相対残差としきい値比較フラグの双方を保持する。
        struct ResidualEvaluation
        {
            /// @brief 計算された相対残差 ||r||_inf / (||B||_inf * ||w||_inf + ||b||_inf)。
            double relative_residual = 0.0;
            /// @brief relative_residual が有限かつ停止許容誤差を厳密に下回る場合に true。
            bool converged = false;
        };

        /// @brief 候補反復解に対するスケール付き無限大ノルム停止基準を評価する。
        /// @details ||r||_inf / (||B||_inf * ||w||_inf + ||b||_inf) < tol を比較する前に、
        /// 非有限入力・負ノルム・非正許容誤差・ゼロスケーリング分母をガードする。
        /// @param[in] b_inf 行列の無限大ノルム ||B||_inf。
        /// @param[in] r_inf 残差の無限大ノルム ||r||_inf。
        /// @param[in] w 現在の反復解ベクトル。
        /// @param[in] b 右辺ベクトル。
        /// @param[in] tol 相対残差に対する収束許容誤差。
        /// @return relative_residual と収束判定結果を保持する ResidualEvaluation。
        ResidualEvaluation evaluate_residual_scale(
            double b_inf, double r_inf, std::span<const double> w, std::span<const double> b, double tol
        ) noexcept
        {
            // 不正な作用素ノルムまたは非正の許容誤差を即座に拒否する。
            if (!std::isfinite(b_inf) || b_inf < 0.0 || !std::isfinite(tol) || tol <= 0.0)
            {
                return {
                    .relative_residual = (r_inf == 0.0) ? 0.0 : std::numeric_limits<double>::infinity(),
                    .converged = false
                };
            }
            // 後退誤差スケーリング分母 ||B||_inf * ||w||_inf + ||b||_inf を計算する。
            const double denom = (b_inf * inf_norm(w)) + inf_norm(b);
            if (!std::isfinite(r_inf) || !std::isfinite(denom) || denom <= 0.0)
            {
                return {
                    .relative_residual = (r_inf == 0.0) ? 0.0 : std::numeric_limits<double>::infinity(),
                    .converged = false
                };
            }
            const double rel = r_inf / denom;
            return {.relative_residual = rel, .converged = rel < tol};
        }

    }  // namespace

    /// @brief 無限大ノルム max_i |values[i]| を返す。空の場合は 0.0。
    /// @details いずれかの NaN 要素を検出すると即座に NaN を伝播させる。
    /// @param[in] values 入力スカラーベクトルスパン。
    /// @return 最大絶対値要素。空の場合は 0.0、任意の要素が NaN の場合は NaN。
    double inf_norm(std::span<const double> values) noexcept
    {
        double max_abs = 0.0;
        for (const double value : values)
        {
            const double abs_value = std::abs(value);
            // std::max が不正な残差要素を隠蔽しないよう、即座に NaN を返す。
            if (std::isnan(abs_value))
            {
                return abs_value;
            }
            max_abs = std::max(abs_value, max_abs);
        }
        return max_abs;
    }

    /// @brief denom > 0 かつ ||residual||_inf / (b_inf * ||w||_inf + ||b||_inf) < tol かどうかを評価する。
    /// @details ノルム計算および分母検査を evaluate_residual_scale() に委譲する。
    /// @param[in] b_inf 作用素の無限大ノルム ||B||_inf。
    /// @param[in] w 現在の反復解ベクトル。
    /// @param[in] b 右辺ベクトル。
    /// @param[in] residual 残差ベクトル r = b - B * w。
    /// @param[in] tol 相対残差の収束しきい値。
    /// @return スケール付き相対残差が有限かつ tol 未満の場合に限り true。
    bool meets_relative_residual(
        double b_inf, std::span<const double> w, std::span<const double> b, std::span<const double> residual, double tol
    ) noexcept
    {
        return evaluate_residual_scale(b_inf, inf_norm(residual), w, b, tol).converged;
    }

    /// @brief `accept` を実行する。
    /// @return 常に true を返す。
    std::expected<bool, GprError> RefineSystem::accept(std::span<const double> /*w*/, double /*tol*/)
    {
        return true;
    }

    /// @brief 呼び出し元所有の残差バッファを用い、ヒープ確保なしで初期反復解 w をインプレース改良する。
    /// @details 残差評価、system.accept() による収束ゲート、停滞連続検出、三角求解補正を最大
    /// max_refinement_corrections ステップ実行し、収束を確認できない場合は
    /// system.fallback() にフォールバックする。
    /// @param[in,out] system 残差・補正・採択・フォールバックを提供するポリモーフィック線形システム。
    /// @param[in,out] w 改良済みまたはフォールバック解でインプレース上書きされる初期反復解。
    /// @param[in,out] residual_scratch 長さ >= w.size() の呼び出し元提供バッファ。
    /// @return 最終ステータス・ステップ数・相対残差を記録した RefinementSummary、または GprError。
    /// @retval GprErrorCode::EmptyInput w または system.rhs() が空の場合。
    /// @retval GprErrorCode::LengthMismatch w.size() != system.rhs().size() の場合。
    /// @retval GprErrorCode::WorkspaceTooSmall residual_scratch.size() < w.size() の場合。
    std::expected<RefinementSummary, GprError> refine_in_place(
        RefineSystem& system, std::span<double> w, std::span<double> residual_scratch
    )
    {
        // ゼロアロケーションループに入る前に、反復解・右辺・スクラッチ長を検証する。
        const std::span<const double> b = system.rhs();
        if (w.empty() || b.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto ok = require_count(w.size(), b.size(), "refinement iterate w"); !ok)
        {
            return std::unexpected(std::move(ok).error());
        }
        const std::size_t dim = w.size();
        if (residual_scratch.size() < dim)
        {
            return std::unexpected(GprError::workspace_too_small());
        }

        // 停止しきい値は相対無限大ノルム残差に対する 10 * dim * eps_64。
        const double tol = refinement_tolerance(dim);
        const std::span<double> resid = residual_scratch.first(dim);
        std::optional<double> prev_r_inf;
        std::size_t streak = 0;
        double last_rel_resid = 0.0;

        for (std::size_t step = 0; step < max_refinement_corrections; ++step)
        {
            // ステップ開始時に r = b - B * w と ||B||_inf を評価する。
            auto b_inf = system.residual(w, resid);
            if (!b_inf)
            {
                return std::unexpected(std::move(b_inf).error());
            }

            const double r_inf = inf_norm(resid);
            const ResidualEvaluation eval = evaluate_residual_scale(*b_inf, r_inf, w, b, tol);
            last_rel_resid = eval.relative_residual;

            if (eval.converged)
            {
                // 収束を宣言する前に、オプションの高精度採択検証を実行する。
                auto accepted = system.accept(w, tol);
                if (!accepted)
                {
                    return std::unexpected(std::move(accepted).error());
                }
                if (!*accepted)
                {
                    if (auto fb = system.fallback(w); !fb)
                    {
                        return std::unexpected(std::move(fb).error());
                    }
                    return RefinementSummary{
                        .status = RefinementStatus::RejectedByAccept,
                        .iterations = step,
                        .final_relative_residual = last_rel_resid,
                    };
                }
                return RefinementSummary{
                    .status = RefinementStatus::Converged,
                    .iterations = step,
                    .final_relative_residual = last_rel_resid,
                };
            }

            // 早期フォールバックを発動するため、非改善または非有限な残差ノルムの連続回数を追跡する。
            if (prev_r_inf.has_value())
            {
                const bool non_finite = !std::isfinite(r_inf) || !std::isfinite(*prev_r_inf);
                const double ratio = (!non_finite && (*prev_r_inf > 0.0)) ? (r_inf / *prev_r_inf) : 0.0;
                if (non_finite || !std::isfinite(ratio) || ratio > refinement_stagnation_ratio)
                {
                    ++streak;
                    if (streak >= refinement_stagnation_steps)
                    {
                        if (auto fb = system.fallback(w); !fb)
                        {
                            return std::unexpected(std::move(fb).error());
                        }
                        return RefinementSummary{
                            .status = RefinementStatus::Stagnated,
                            .iterations = step,
                            .final_relative_residual = last_rel_resid,
                        };
                    }
                }
                else
                {
                    streak = 0;
                }
            }

            // 保存済み float コレスキー補正ステップ w <- w + L^{-T} L^{-1} r を適用する。
            prev_r_inf = r_inf;
            if (auto corr = system.correct(resid, w); !corr)
            {
                return std::unexpected(std::move(corr).error());
            }
        }

        // max_refinement_corrections 回の補正で収束しなかった場合、完全な倍精度求解へフォールバックする。
        if (auto fb = system.fallback(w); !fb)
        {
            return std::unexpected(std::move(fb).error());
        }
        return RefinementSummary{
            .status = RefinementStatus::MaxCorrectionsReached,
            .iterations = max_refinement_corrections,
            .final_relative_residual = last_rel_resid,
        };
    }

    /// @brief 残差スクラッチを確保して改良済み反復解ベクトルを返す便宜ラッパー。
    /// @details 非空性を検証し、残差用に w.size() 個の double を確保して refine_in_place() を呼び出す。
    /// @param[in,out] system 残差・補正・採択・フォールバックを提供するポリモーフィック線形システム。
    /// @param[in] w ムーブ入力されインプレース更新される初期反復解ベクトル。
    /// @return 改良済み (またはフォールバック) 解ベクトル、失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput w または system.rhs() が空の場合。
    /// @retval GprErrorCode::LengthMismatch w.size() != system.rhs().size() の場合。
    std::expected<std::vector<double>, GprError> refine(RefineSystem& system, std::vector<double> w)
    {
        // スクラッチ確保前に空入力をガードする。厳密な長さ一致は refine_in_place() が強制する。
        if (w.empty() || system.rhs().empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        std::vector<double> residual_scratch(w.size(), 0.0);
        auto summary = refine_in_place(system, w, residual_scratch);
        if (!summary)
        {
            return std::unexpected(std::move(summary).error());
        }
        return w;
    }

}  // namespace cxxgpr
