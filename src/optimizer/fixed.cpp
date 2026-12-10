// SPDX-License-Identifier: Apache-2.0
/// @file fixed.cpp
/// @brief 単一点目的関数評価マーカー最適化器 Fixed の実装。
/// @details initial_params 上のパラメータ境界を検証し、最適化ステップを行わずに
/// 目的関数を 1 回だけ評価する。

#include "cxxgpr/optimizer/fixed.hpp"

#include "cxxgpr/optimizer/bounds.hpp"

#include <cmath>
#include <vector>

namespace cxxgpr::optimizer
{

    /// @brief 最適化ステップを行わず、initial_params で目的関数を 1 回だけ評価する。
    /// @details obj から LogBounds を構築し、initial_params が開区間内に厳密に含まれることを検証して
    /// obj.value(initial_params) を呼び出し、非有限出力を拒否して iterations = 0 を返す。
    /// @param[in,out] obj 評価対象の目的関数インスタンス。
    /// @param[in] initial_params 長さ obj.dim() の固定対数空間ハイパーパラメータベクトル。
    /// @return initial_params・評価値・iterations = 0・converged = true を持つ OptimizerResult、
    /// または境界・初期パラメータ・目的関数評価が失敗した場合は GprError。
    /// @retval GprErrorCode::EmptyInput obj.dim() == 0 または initial_params が空の場合。
    /// @retval GprErrorCode::LengthMismatch initial_params.size() != obj.dim() の場合。
    /// @retval GprErrorCode::NonFiniteInput initial_params または評価値が非有限の場合。
    /// @retval GprErrorCode::InvalidInterval 目的関数区間が不正、または params が境界外の場合。
    std::expected<OptimizerResult, GprError> Fixed::optimize(
        Objective& obj, std::span<const double> initial_params
    ) const
    {
        // obj.value() を評価する前に、目的関数境界とパラメータ包含を検証する。
        auto bounds = LogBounds::from_objective(obj);
        if (!bounds.has_value())
        {
            return std::unexpected(std::move(bounds).error());
        }
        if (auto valid = bounds->validate_log_params(initial_params); !valid.has_value())
        {
            return std::unexpected(std::move(valid).error());
        }
        // 1 回評価し、反復 0 回で収束済みとする前に有限なスカラー目的値であることを検証する。
        auto val = obj.value(initial_params);
        if (!val.has_value())
        {
            return std::unexpected(std::move(val).error());
        }
        if (!std::isfinite(*val))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        return OptimizerResult{
            .params = std::vector<double>(initial_params.begin(), initial_params.end()),
            .value = *val,
            .iterations = 0U,
            .converged = true,
        };
    }

}  // namespace cxxgpr::optimizer
