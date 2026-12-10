// SPDX-License-Identifier: Apache-2.0
/// @file common.hpp
/// @brief 最適化器向けの決定的マルチスタート再起動ドライバ。
/// @details FastSimulatedAnnealing および NelderMead 実装間で共有される run_with_restarts() を提供する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/rng.hpp"
#include "cxxgpr/optimizer/bounds.hpp"
#include "cxxgpr/optimizer/objective.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <vector>

/// @brief cxxgpr 最適化器実装間で共有される内部ヘルパーユーティリティ。
namespace cxxgpr::optimizer::detail
{

    /// @brief initial_params での単一スタート求解に加え、決定的な対数一様マルチスタートを実行する。
    /// @details obj から LogBounds を構築し、開区間境界に対して initial_params を検証して
    /// run_single(*bounds, initial_params) を実行する。restarts.count > 0 の場合は
    /// Xoshiro256PlusPlus(restarts.seed) により restarts.count 個の追加内部対数一様点をサンプリングし、
    /// 最小の目的関数値を達成した実行可能スタートを保持する。
    /// @tparam RunSingleFn シグネチャ std::expected<OptimizerResult, GprError>(const LogBounds&,
    /// std::span<const double>) を持つ呼び出し可能オブジェクト。
    /// @param[in] obj 次元と開区間パラメータ境界を提供する最適化目的関数。
    /// @param[in] initial_params 呼び出し元提供の初期対数空間パラメータベクトル。
    /// @param[in] restarts マルチスタート再起動回数および決定的な Xoshiro256++ シード。
    /// @param[in] run_single initial_params および各サンプリング再起動に対して呼ばれる単一スタート求解コールバック。
    /// @return 全実行中で最良の OptimizerResult、または初期検証もしくは全実行が失敗した場合は GprError。
    /// @retval GprErrorCode::EmptyInput obj.dim() == 0 または initial_params が空の場合。
    /// @retval GprErrorCode::LengthMismatch initial_params.size() != obj.dim() の場合。
    /// @retval GprErrorCode::NonFiniteInput initial_params に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::InvalidInterval 目的関数区間または initial_params が開区間境界に違反する場合。
    template <typename RunSingleFn>
    [[nodiscard]] std::expected<OptimizerResult, GprError> run_with_restarts(
        const Objective& obj, std::span<const double> initial_params, RestartConfig restarts, RunSingleFn&& run_single
    )
    {
        // 最適化実行を開始する前に、目的関数境界と呼び出し元の初期点を検証する。
        auto bounds = LogBounds::from_objective(obj);
        if (!bounds.has_value())
        {
            return std::unexpected(std::move(bounds).error());
        }
        if (auto valid = bounds->validate_log_params(initial_params); !valid.has_value())
        {
            return std::unexpected(std::move(valid).error());
        }

        // まず呼び出し元提供の開始点から実行し、再起動が指定されていなければそのまま返す。
        std::expected<OptimizerResult, GprError> best = run_single(*bounds, initial_params);
        if (restarts.count == 0U)
        {
            return best;
        }

        // 決定的な対数一様再起動点をサンプリングし、見つかった最小の有限目的関数値を保持する。
        Xoshiro256PlusPlus rng(restarts.seed);
        std::vector<double> start(bounds->dim());
        for (std::size_t r = 0; r < restarts.count; ++r)
        {
            bounds->sample_log_uniform(rng, start);
            auto candidate = run_single(*bounds, start);
            if (!candidate.has_value())
            {
                if (!best.has_value())
                {
                    best = std::move(candidate);
                }
                continue;
            }
            if (!best.has_value() || candidate->value < best->value)
            {
                best = std::move(candidate);
            }
        }
        return best;
    }

}  // namespace cxxgpr::optimizer::detail
