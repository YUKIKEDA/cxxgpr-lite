// SPDX-License-Identifier: Apache-2.0
/// @file objective.hpp
/// @brief 抽象ハイパーパラメータ最適化目的関数階層、結果型、およびトレイト。
/// @details ユーザー空間の開 Interval 境界と対になる対数 theta 空間動作の Objective、
/// および OptimizerResult と RestartConfig を定義する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

/// @brief ハイパーパラメータ最適化インタフェース、座標変換、およびソルバ実装。
namespace cxxgpr::optimizer
{

    /// @brief ユーザー単位系の開境界を持ち対数 theta パラメータ空間で動作する基底最適化目的関数。
    /// @details パラメータ次元数、スカラー目的関数評価、単一座標ステップ向けの任意増分評価、
    /// および fill_intervals() による開パラメータ区間を提供する。
    class Objective
    {
    public:
        /// @brief 目的関数インタフェースインスタンスをデフォルト構築する。
        /// @details 派生目的関数クラス向けに提供される。
        Objective() = default;
        /// @brief 目的関数インタフェースインスタンスをコピー構築する。
        /// @details 派生目的関数向けにデフォルトのコピー構築を提供する。
        Objective(const Objective&) = default;
        /// @brief 目的関数インタフェースインスタンスをコピー代入する。
        /// @details 派生目的関数向けにデフォルトのコピー代入を提供する。
        /// @return この Objective への参照。
        Objective& operator=(const Objective&) = default;
        /// @brief 目的関数インタフェースインスタンスをムーブ構築する。
        /// @details 派生目的関数向けにデフォルトのムーブ構築を提供する。
        Objective(Objective&&) noexcept = default;
        /// @brief 目的関数インタフェースインスタンスをムーブ代入する。
        /// @details 派生目的関数向けにデフォルトのムーブ代入を提供する。
        /// @return この Objective への参照。
        Objective& operator=(Objective&&) noexcept = default;
        /// @brief 多態的な目的関数実装のための仮想デストラクタ。
        /// @details 基底ポインタまたは参照経由で派生目的関数オブジェクトを安全に破棄できる。
        virtual ~Objective() = default;

        /// @brief 対数空間スカラーパラメータの個数を返す。
        /// @details パラメータ、勾配、および区間スパンの期待される長さを定義する。
        /// @return 目的関数のパラメータ数。
        [[nodiscard]] virtual std::size_t dim() const noexcept = 0;

        /// @brief 対数空間パラメータベクトル params におけるスカラー目的関数を評価する。
        /// @details 実装は params における負の周辺対数尤度またはカスタム損失を評価する。
        /// @param[in] params 長さ dim() の対数空間パラメータベクトル。
        /// @return 成功時は有限の目的関数値、評価失敗時は GprError。
        [[nodiscard]] virtual std::expected<double, GprError> value(std::span<const double> params) = 0;

        /// @brief 前回ステップから params の changed_indices のみが変更された場合のスカラー目的関数を評価する。
        /// @details 増分座標提案をサポートする最適化器（FastSimulatedAnnealing など）は changed_indices を
        /// 渡すことで、LeafCache を裏付けとする目的関数がダーティなリーフのみを再計算できるようにする。
        /// 既定実装は value(params) を呼び出す。
        /// @param[in] params 長さ dim() の候補対数空間パラメータベクトル。
        /// @param[in] changed_indices 前回呼び出しから変更されたパラメータインデックスの非空リスト。
        /// @return 成功時は有限の目的関数値、評価失敗時は GprError。
        [[nodiscard]] virtual std::expected<double, GprError> value_at_changes(
            std::span<const double> params, [[maybe_unused]] std::span<const std::size_t> changed_indices
        )
        {
            // 派生クラスがリーフごとの状態をキャッシュしない場合は完全評価へフォールバックする。
            return value(params);
        }

        /// @brief 直前の `value_at_changes` 提案が受容されたかどうかを目的関数へ通知する。
        /// @details 最適化器の提案が棄却された際に受容済みベースラインを変更せず試行状態を確定または破棄できるよう
        /// 増分キャッシュに通知する。既定実装は何もしない。
        /// @param[in] accepted 提案が新しい最適化器状態になった場合は true、棄却または無効の場合は false。
        virtual void notify_candidate_accepted([[maybe_unused]] bool accepted) noexcept {}

        /// @brief 各パラメータについてユーザー単位系の開区間 Interval (lo, hi) を out に書き込む。
        /// @details 最適化器の LogBounds は各区間を (log(lo), log(hi)) 経由で無制約ロジット座標へ変換する。
        /// 実装は out.size() == dim() を強制しなければならない。
        /// @param[out] out ユーザー空間の開パラメータ区間を受け取る長さ dim() の出力スパン。
        /// @return 成功時は空の expected、長さ不一致または境界無効時は GprError。
        [[nodiscard]] virtual std::expected<void, GprError> fill_intervals(std::span<Interval> out) const = 0;
    };

    /// @brief ハイパーパラメータ最適化の最終結果を保持する構造体。
    /// @details 最終パラメータ、目的関数値、反復回数、収束状態をまとめる。
    struct OptimizerResult
    {
        /// @brief 見つかった最良の対数空間パラメータベクトル。
        std::vector<double> params;
        /// @brief params における目的関数値。
        double value{0.0};
        /// @brief 実行された最適化反復回数。
        std::size_t iterations{0};
        /// @brief 最適化器が収束条件を満たした場合に true。
        bool converged{false};

        /// @brief 2 つの OptimizerResult インスタンスの値等価性を比較する。
        /// @details params、value、iterations、および converged を比較する。
        /// @param[in] other 比較対象の OptimizerResult インスタンス。
        /// @return すべてのフィールドが等しければ true。
        [[nodiscard]] bool operator==(const OptimizerResult& other) const noexcept = default;
    };

    /// @brief 決定論的マルチスタート最適化リスタートの構成。
    /// @details seed でシード初期化された Xoshiro256PlusPlus を用いて、追加の対数一様ランダム開始点を
    /// いくつ探索するかを制御する。
    struct RestartConfig
    {
        /// @brief 呼び出し元が指定した初期点に加えて実行する追加ランダム開始点の個数。
        std::size_t count{0};
        /// @brief Xoshiro256++ 決定論的リスタート点サンプリング用のシード。
        std::uint64_t seed{0};

        /// @brief 2 つの RestartConfig インスタンスの値等価性を比較する。
        /// @details count と seed の両方を比較する。
        /// @param[in] other 比較対象の RestartConfig インスタンス。
        /// @return 両リスタート構成フィールドが一致すれば true。
        [[nodiscard]] constexpr bool operator==(const RestartConfig& other) const noexcept = default;
    };

}  // namespace cxxgpr::optimizer
