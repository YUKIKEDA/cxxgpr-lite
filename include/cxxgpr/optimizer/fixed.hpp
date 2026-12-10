// SPDX-License-Identifier: Apache-2.0
/// @file fixed.hpp
/// @brief 単一点の目的関数評価のみを行う固定ハイパーパラメータ用マーカー最適化器。
/// @details initial_params の境界を検証し、ハイパーパラメータを更新せずに目的関数を 1 回評価する
/// Fixed を宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/optimizer/objective.hpp"

#include <expected>
#include <span>

/// @brief ハイパーパラメータ最適化インタフェース、座標変換、およびソルバ実装。
namespace cxxgpr::optimizer
{

    /// @brief 最適化反復を行わないマーカー最適化器（ハイパーパラメータ固定時に使用）。
    /// @details 開境界を検証して obj.value(initial_params) を 1 回評価し、
    /// iterations = 0 かつ converged = true を返す。
    class Fixed
    {
    public:
        /// @brief Fixed は単一座標の増分更新を使用しない。
        static constexpr bool uses_change_indices = false;

        /// @brief 最適化ステップを行わず initial_params で目的関数を 1 回評価する。
        /// @details obj.value(initial_params) の評価と有限性確認の前に、LogBounds 経由で
        /// 目的関数の区間と initial_params の包含を検証する。
        /// @param[in,out] obj 評価対象の目的関数インスタンス。
        /// @param[in] initial_params 長さ obj.dim() の固定対数空間ハイパーパラメータベクトル。
        /// @return initial_params、評価値、iterations = 0、converged = true を格納した OptimizerResult。
        /// 境界・初期パラメータ・目的関数評価が失敗した場合は GprError。
        /// @retval GprErrorCode::EmptyInput obj.dim() == 0 または initial_params が空の場合。
        /// @retval GprErrorCode::LengthMismatch initial_params.size() != obj.dim() の場合。
        /// @retval GprErrorCode::NonFiniteInput initial_params または評価値が非有限の場合。
        /// @retval GprErrorCode::InvalidInterval 目的関数区間が無効、または params が境界外の場合。
        [[nodiscard]] std::expected<OptimizerResult, GprError> optimize(
            Objective& obj, std::span<const double> initial_params
        ) const;

        /// @brief 2 つの Fixed インスタンスの値等価性を比較する。
        /// @details ステートレスなマーカーインスタンスは常に等しいと判定される。
        /// @param[in] other 比較対象の Fixed インスタンス。
        /// @return 常に true。
        [[nodiscard]] constexpr bool operator==(const Fixed& other) const noexcept = default;
    };

}  // namespace cxxgpr::optimizer
