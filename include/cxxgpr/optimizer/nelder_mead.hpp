// SPDX-License-Identifier: Apache-2.0
/// @file nelder_mead.hpp
/// @brief ロジット変換されたパラメータ境界上で動作する微分不要ネルダー・ミード単体最適化器。
/// @details Objective::value() を介して無制約の中点単位ヤコビアン・ロジット空間で標準的な単体の反射・
/// 拡大・収縮・縮小ステップを実行する NelderMead を宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/optimizer/objective.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>

/// @brief ハイパーパラメータ最適化インタフェース、座標変換、およびソルバ実装。
namespace cxxgpr::optimizer
{

    /// @brief ロジット座標で動作する微分不要ネルダー・ミード単体最適化器。
    /// @details ロジット変換された開始点の周囲に軸平行な初期単体を構築し、Objective::value() のみを
    /// 用いて反射・拡大・外側／内側収縮・縮小更新を実行する。決定論的マルチスタートリスタートも
    /// サポートする。
    class NelderMead
    {
    public:
        /// @brief NelderMead は単一座標の増分更新を使用しない。
        static constexpr bool uses_change_indices = false;

        /// @brief 既定設定で NelderMead を構築する。
        /// @details 既定値は max_iterations = 100、tolerance = sqrt(eps)、追加リスタート 0 回である。
        NelderMead() noexcept = default;

        /// @brief 最大単体反復回数を更新したコピーを返す。
        /// @details 1 スタートあたりの単体反射・収縮・縮小反復回数の上限を制御する。
        /// @param[in] max_iterations 1 スタートあたりの最大単体反復回数。
        /// @return 更新された NelderMead 構成コピー。
        [[nodiscard]] NelderMead with_max_iterations(std::size_t max_iterations) const noexcept
        {
            NelderMead copy = *this;
            copy.max_iterations_ = max_iterations;
            return copy;
        }

        /// @brief 単体の関数値および直径の収束許容誤差を更新したコピーを返す。
        /// @details optimize() 実行時に有限かつ非負であることが検証される。
        /// @param[in] tolerance 関数値幅と単体の無限ノルム半径の双方に適用される収束閾値（>= 0）。
        /// @return 更新された NelderMead 構成コピー。
        [[nodiscard]] NelderMead with_tolerance(double tolerance) const noexcept
        {
            NelderMead copy = *this;
            copy.tolerance_ = tolerance;
            return copy;
        }

        /// @brief Xoshiro256++ で対数一様サンプリングされる決定論的マルチスタートリスタートを設定する。
        /// @details initial_params を評価した後、対数一様サンプルから count 回の追加スタートを実行する。
        /// @param[in] count 追加ランダムリスタート回数。
        /// @param[in] seed リスタート開始点生成に用いるシード。
        /// @return 更新された NelderMead 構成コピー。
        [[nodiscard]] NelderMead with_restarts(std::size_t count, std::uint64_t seed = 0U) const noexcept
        {
            NelderMead copy = *this;
            copy.restarts_ = RestartConfig{count, seed};
            return copy;
        }

        /// @brief 設定された最大反復回数を返す。
        /// @details 既定値は 100。
        /// @return 1 スタートあたりの最大単体反復回数。
        [[nodiscard]] std::size_t max_iterations() const noexcept { return max_iterations_; }

        /// @brief 設定された収束許容誤差を返す。
        /// @details 既定値は sqrt(std::numeric_limits<double>::epsilon())。
        /// @return 収束許容誤差の閾値。
        [[nodiscard]] double tolerance() const noexcept { return tolerance_; }

        /// @brief 設定されたリスタートポリシーを返す。
        /// @details 既定値は追加リスタート 0 回。
        /// @return 有効な RestartConfig。
        [[nodiscard]] RestartConfig restarts() const noexcept { return restarts_; }

        /// @brief 対数空間の initial_params を開始点として obj を最小化する。
        /// @details tolerance_ >= 0、境界、および initial_params を検証し、無制約ロジット座標上で
        /// 単一またはマルチスタートのネルダー・ミード最適化を実行する。
        /// @param[in,out] obj 対数 theta 空間で評価される目的関数。
        /// @param[in] initial_params 目的関数境界の厳密な内部にある開始対数空間パラメータベクトル。
        /// @return 初回実行とリスタート全体で最良の OptimizerResult。設定・入力無効時は GprError。
        /// @retval GprErrorCode::InvalidConfig tolerance が非有限または負の場合。
        /// @retval GprErrorCode::EmptyInput obj.dim() == 0 または initial_params が空の場合。
        /// @retval GprErrorCode::LengthMismatch initial_params.size() != obj.dim() の場合。
        /// @retval GprErrorCode::NonFiniteInput initial_params または単体評価が非有限値を生じた場合。
        /// @retval GprErrorCode::InvalidInterval 目的関数区間が無効、または initial_params が境界外の場合。
        [[nodiscard]] std::expected<OptimizerResult, GprError> optimize(
            Objective& obj, std::span<const double> initial_params
        ) const;

        /// @brief 2 つの NelderMead 構成の値等価性を比較する。
        /// @details max_iterations_、tolerance_、および restarts_ を比較する。
        /// @param[in] other 比較対象の NelderMead インスタンス。
        /// @return すべてのフィールドが等しければ true。
        [[nodiscard]] bool operator==(const NelderMead& other) const noexcept = default;

    private:
        /// @brief 1 スタートあたりの最大単体反復回数。
        std::size_t max_iterations_{100U};
        /// @brief 単体の関数値幅および頂点距離に対する収束許容誤差。
        double tolerance_{std::sqrt(std::numeric_limits<double>::epsilon())};
        /// @brief 決定論的マルチスタートリスタート設定。
        RestartConfig restarts_{};
    };

}  // namespace cxxgpr::optimizer
