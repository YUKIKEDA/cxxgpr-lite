// SPDX-License-Identifier: Apache-2.0
/// @file fsa.hpp
/// @brief コーシー提案分布と増分リーフキャッシュを用いる高速焼きなまし法 (FSA) 最適化器。
/// @details 単一座標提案を用いて制約付き対数 theta 空間で直接微分不要の大域最適化を行う
/// BoundaryPolicy および FastSimulatedAnnealing を宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/optimizer/objective.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

/// @brief ハイパーパラメータ最適化インタフェース、座標変換、およびソルバ実装。
namespace cxxgpr::optimizer
{

    /// @brief FastSimulatedAnnealing が対数 theta 開境界外の提案を処理する方法を選択する。
    /// @details 候補が (lo_log, hi_log) の厳密な内部に留まるよう、コーシーステップ加算後に
    /// 座標ごとに適用される。
    enum class BoundaryPolicy : std::uint8_t
    {
        /// @brief 境界外の提案を開区間の厳密な内部へクランプする。
        Clamp,
        /// @brief 境界外の提案を区間境界で折り返して反射する。
        Reflect,
    };

    /// @brief 対数 theta 空間で直接動作する高速焼きなまし法 (FSA) 最適化器。
    /// @details 座標巡回コーシー提案、メトロポリス受容判定、Ingber 指数冷却
    /// T(k) = T_0 * exp(-c * (k / K)^(1/d))、および Objective::value_at_changes() による
    /// 増分単一座標更新を使用し、任意の決定論的マルチスタートリスタートに対応する。
    class FastSimulatedAnnealing
    {
    public:
        /// @brief FSA は value_at_changes() による単一座標の増分更新を使用する。
        static constexpr bool uses_change_indices = true;

        /// @brief 既定設定で FastSimulatedAnnealing を構築する。
        /// @details 既定値は max_iterations = 100、initial_temperature = 1.0、cooling_rate = 3.0、
        /// seed = 0、boundary_policy = BoundaryPolicy::Clamp、追加リスタートなしである。
        FastSimulatedAnnealing() noexcept = default;

        /// @brief 最大焼きなまし反復回数を更新したコピーを返す。
        /// @details 冷却スケジュールの期間および 1 試行あたりの単一座標提案回数を制御する。
        /// @param[in] max_iterations 1 スタートあたりの最大焼きなまし反復回数。
        /// @return 更新された FastSimulatedAnnealing 構成コピー。
        [[nodiscard]] FastSimulatedAnnealing with_max_iterations(std::size_t max_iterations) const noexcept
        {
            FastSimulatedAnnealing copy = *this;
            copy.max_iterations_ = max_iterations;
            return copy;
        }

        /// @brief 初期焼きなまし温度（> 0）を更新したコピーを返す。
        /// @details optimize() 実行時に有限かつ厳密に正であることが検証される。
        /// @param[in] initial_temperature コーシーステップおよびメトロポリス受容判定の初期スケール T_0 > 0。
        /// @return 更新された FastSimulatedAnnealing 構成コピー。
        [[nodiscard]] FastSimulatedAnnealing with_initial_temperature(double initial_temperature) const noexcept
        {
            FastSimulatedAnnealing copy = *this;
            copy.initial_temperature_ = initial_temperature;
            return copy;
        }

        /// @brief Ingber 指数冷却率（>= 0）を更新したコピーを返す。
        /// @details optimize() 実行時に有限かつ非負であることが検証される。
        /// @param[in] cooling_rate T_0 * exp(-c * progress^(1/d)) における指数冷却係数 c >= 0。
        /// @return 更新された FastSimulatedAnnealing 構成コピー。
        [[nodiscard]] FastSimulatedAnnealing with_cooling_rate(double cooling_rate) const noexcept
        {
            FastSimulatedAnnealing copy = *this;
            copy.cooling_rate_ = cooling_rate;
            return copy;
        }

        /// @brief 提案および受容判定用の Xoshiro256++ シードを更新したコピーを返す。
        /// @details マルチスタートの各リスタートでは独立性と決定論性を保つため、0 始まりの実行インデックスを
        /// seed に加算する。
        /// @param[in] seed 決定論的な 64 ビット PRNG シード。
        /// @return 更新された FastSimulatedAnnealing 構成コピー。
        [[nodiscard]] FastSimulatedAnnealing with_seed(std::uint64_t seed) const noexcept
        {
            FastSimulatedAnnealing copy = *this;
            copy.seed_ = seed;
            return copy;
        }

        /// @brief 境界処理ポリシー（Clamp または Reflect）を更新したコピーを返す。
        /// @details 境界外の単一座標提案を (lo_log, hi_log) 内部へ写像し直す方法を制御する。
        /// @param[in] boundary_policy 境界射影戦略。
        /// @return 更新された FastSimulatedAnnealing 構成コピー。
        [[nodiscard]] FastSimulatedAnnealing with_boundary_policy(BoundaryPolicy boundary_policy) const noexcept
        {
            FastSimulatedAnnealing copy = *this;
            copy.boundary_policy_ = boundary_policy;
            return copy;
        }

        /// @brief Xoshiro256++ で対数一様サンプリングされる決定論的マルチスタートリスタートを設定する。
        /// @details initial_params を評価した後、対数一様サンプルから count 回の追加リスタートを実行する。
        /// @param[in] count 追加ランダムリスタート回数。
        /// @param[in] seed リスタート開始点生成に用いるシード。
        /// @return 更新された FastSimulatedAnnealing 構成コピー。
        [[nodiscard]] FastSimulatedAnnealing with_restarts(std::size_t count, std::uint64_t seed = 0U) const noexcept
        {
            FastSimulatedAnnealing copy = *this;
            copy.restarts_ = RestartConfig{count, seed};
            return copy;
        }

        /// @brief 設定された最大反復回数を返す。
        /// @details 既定値は 100。
        /// @return 1 スタートあたりの最大焼きなまし反復回数。
        [[nodiscard]] std::size_t max_iterations() const noexcept { return max_iterations_; }

        /// @brief 設定された初期温度を返す。
        /// @details 既定値は 1.0。
        /// @return 初期焼きなまし温度 T_0。
        [[nodiscard]] double initial_temperature() const noexcept { return initial_temperature_; }

        /// @brief 設定された冷却率を返す。
        /// @details 既定値は 3.0。
        /// @return Ingber 指数冷却率 c。
        [[nodiscard]] double cooling_rate() const noexcept { return cooling_rate_; }

        /// @brief 設定された PRNG シードを返す。
        /// @details 既定値は 0。
        /// @return ベースとなる 64 ビット PRNG シード。
        [[nodiscard]] std::uint64_t seed() const noexcept { return seed_; }

        /// @brief 設定された境界ポリシーを返す。
        /// @details 既定値は BoundaryPolicy::Clamp。
        /// @return 有効な BoundaryPolicy。
        [[nodiscard]] BoundaryPolicy boundary_policy() const noexcept { return boundary_policy_; }

        /// @brief 設定されたリスタートポリシーを返す。
        /// @details 既定値は追加リスタート 0 回。
        /// @return 有効な RestartConfig。
        [[nodiscard]] RestartConfig restarts() const noexcept { return restarts_; }

        /// @brief 対数空間の initial_params を開始点として obj を最小化する。
        /// @details initial_temperature_ > 0 と cooling_rate_ >= 0、境界、および initial_params を検証し、
        /// 単一またはマルチスタートの高速焼きなまし法を実行して観測された最小の実行可能目的関数パラメータを
        /// 返す。
        /// @param[in,out] obj 対数 theta 空間で評価される目的関数（value_at_changes() をサポート）。
        /// @param[in] initial_params 目的関数境界の厳密な内部にある開始対数空間パラメータベクトル。
        /// @return 初回実行とリスタート全体で最良の OptimizerResult。設定・入力無効時は GprError。
        /// @retval GprErrorCode::InvalidConfig initial_temperature <= 0、cooling_rate < 0、または非有限の場合。
        /// @retval GprErrorCode::EmptyInput obj.dim() == 0 または initial_params が空の場合。
        /// @retval GprErrorCode::LengthMismatch initial_params.size() != obj.dim() の場合。
        /// @retval GprErrorCode::NonFiniteInput initial_params または初期目的関数値が非有限の場合。
        /// @retval GprErrorCode::InvalidInterval 目的関数区間が無効、または initial_params が境界外の場合。
        [[nodiscard]] std::expected<OptimizerResult, GprError> optimize(
            Objective& obj, std::span<const double> initial_params
        ) const;

        /// @brief 2 つの FastSimulatedAnnealing 構成の値等価性を比較する。
        /// @details すべての構成パラメータとリスタート設定を比較する。
        /// @param[in] other 比較対象の FastSimulatedAnnealing インスタンス。
        /// @return すべてのフィールドが等しければ true。
        [[nodiscard]] bool operator==(const FastSimulatedAnnealing& other) const noexcept = default;

    private:
        /// @brief 1 スタートあたりの最大焼きなまし反復回数。
        std::size_t max_iterations_{100U};
        /// @brief 初期焼きなまし温度 T_0（> 0）。
        double initial_temperature_{1.0};
        /// @brief Ingber 指数冷却率（>= 0）。
        double cooling_rate_{3.0};
        /// @brief コーシー提案およびメトロポリスサンプリング用のベース 64 ビット PRNG シード。
        std::uint64_t seed_{0U};
        /// @brief 境界外提案に適用される境界射影ポリシー。
        BoundaryPolicy boundary_policy_{BoundaryPolicy::Clamp};
        /// @brief 決定論的マルチスタートリスタート設定。
        RestartConfig restarts_{};
    };

}  // namespace cxxgpr::optimizer
