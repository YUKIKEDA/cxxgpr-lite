// SPDX-License-Identifier: Apache-2.0
/// @file leaf_cache.hpp
/// @brief リーフごとの増分グラム行列キャッシュおよび最適化器変更インデックストレイト。
/// @details FastSimulatedAnnealing などの単一座標最適化提案において、ビット厳密なパラメータ変更マスクを検証し
/// ダーティなリーフのみを再計算するための OptimizerHasChangeIndicesConcept、OptimizerTraits、
/// require_change_indices()、および LeafCache<T> を定義する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{
    /// @brief 増分リーフキャッシュ用の内部実装ヘルパ。
    namespace detail
    {
        /// @brief エンジン間で共有されるライブラリ非公開のポリシー駆動リーフキャッシュ状態機械。
        struct LeafCacheOps;
    }

    /// @brief 静的ブールメンバ uses_change_indices を公開する最適化器型に一致するコンセプト。
    /// @details 増分単一座標目的関数評価のコンパイル時ディスパッチを可能にする。
    /// @tparam O 検査対象の候補最適化器型。
    template <typename O>
    concept OptimizerHasChangeIndicesConcept = requires {
        { O::uses_change_indices } -> std::convertible_to<bool>;
    };

    /// @brief 最適化器型の増分座標ステップ対応を表すトレイト。
    /// @details 全パラメータを同時に更新する最適化器では既定で uses_change_indices が false となる。
    /// @tparam O モデル目的関数が問い合わせる最適化器型。
    template <typename O> struct OptimizerTraits
    {
        /// @brief 最適化器が各評価ステップで変更されたパラメータインデックスを提供する場合に true。
        static constexpr bool uses_change_indices = false;
    };

    /// @brief static constexpr bool uses_change_indices を宣言する最適化器向けの特殊化。
    /// @details true の場合に増分リーフグラムキャッシュを有効化するため O::uses_change_indices を転送する。
    /// @tparam O OptimizerHasChangeIndicesConcept を満たす最適化器型。
    template <OptimizerHasChangeIndicesConcept O> struct OptimizerTraits<O>
    {
        /// @brief 増分リーフキャッシュディスパッチ向けに O::uses_change_indices を反映する。
        static constexpr bool uses_change_indices = static_cast<bool>(O::uses_change_indices);
    };

    /// @brief OptimizerTraits<O>::uses_change_indices を読み取る利便変数テンプレート。
    /// @details 最適化器 O が増分 value_at_changes() 更新をサポートする場合に true へ評価される。
    /// @tparam O コンパイル時に問い合わせる最適化器型。
    template <typename O>
    inline constexpr bool optimizer_uses_change_indices_v = OptimizerTraits<O>::uses_change_indices;

    /// @brief 空でなく範囲内で重複のない変更パラメータインデックススパンを検証する。
    /// @details 増分リーフルックアップ前に空スパン、n_params 以上のインデックス、および重複インデックスを拒否する。
    /// @param[in] indices 変更されたと申告された 0 始まりパラメータインデックスのスパン。
    /// @param[in] n_params 目的関数の総パラメータ数（カーネル + 尤度）。
    /// @return 成功時は空の expected、空・範囲外・重複時は GprError。
    /// @retval GprErrorCode::IndexOutOfRange indices が空、いずれかが n_params 以上、または重複がある場合。
    [[nodiscard]] std::expected<void, GprError> require_change_indices(
        std::span<const std::size_t> indices, std::size_t n_params
    );

    /// @brief ビット厳密な変更インデックス検証と増分更新をサポートするリーフごとのグラム行列キャッシュ。
    /// @details コンパイル済みカーネルリーフごとに n x n 列優先グラム行列を保持し、前回記録ステップ以降に
    /// change_indices 以外のパラメータが変更されていないことを std::bit_cast で検証する。
    /// 変更されたカーネルパラメータを所有するリーフのみを再計算し、全リーフグラムを合成グラム行列へ結合する。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    template <KernelScalarConcept T> class LeafCache
    {
    public:
        /// @brief 空かつ未プライム状態のリーフキャッシュを構築する。
        /// @details resize() または evaluate_incremental() が呼ばれるまでヒープメモリを確保しない。
        LeafCache() noexcept = default;

        /// @brief 次数 `n` の通常下三角 RFP リーフ行列 `n_leaves` 個分の内部ストレージサイズを設定する。
        /// @details レイアウト、形状、および ARD 容量が既に十分であれば容量とプライム状態を維持する。
        /// @param[in] n_leaves コンパイル済みカーネルリーフ数。
        /// @param[in] n 行列次数（学習サンプル数）。
        /// @param[in] ard_dims_per_leaf リーフごとの任意の ARD 次元数（非 ARD リーフは `0`）。
        /// @return 成功時は空の expected、オーバーフローまたはメタデータ長さ不一致時は GprError。
        [[nodiscard]] std::expected<void, GprError> resize_rfp(
            std::size_t n_leaves, std::size_t n, std::span<const std::size_t> ard_dims_per_leaf = {}
        );

        /// @brief ビット厳密比較を用いて change_indices に対して params を検証し、ダーティリーフをマークする。
        /// @details params.size() == total_params と change_indices を検証し、プライム済みなら全座標を
        /// last_params_ と bit_cast 比較して未申告の変更を確実に失敗させたうえで、
        /// [0, kernel.num_params()) 内のインデックスを所有するリーフのみをフラグ付けする。
        /// @param[in] params 候補となる全対数空間パラメータベクトル（カーネルパラメータ + ノイズパラメータ）。
        /// @param[in] change_indices 前回ステップから変更されたパラメータインデックスの非空・重複なしスパン。
        /// @param[in] kernel パラメータインデックスを所有リーフインデックスへ対応付けるコンパイル済みカーネルツリー。
        /// @param[in] total_params 期待される総パラメータ数（kernel.num_params() + 1）。
        /// @return 成功時は空の expected、長さ不一致または未申告のパラメータ変更時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != total_params の場合。
        /// @retval GprErrorCode::IndexOutOfRange change_indices が無効、またはリスト外のパラメータが変更された場合。
        [[nodiscard]] std::expected<void, GprError> prepare_step(
            std::span<const double> params,
            std::span<const std::size_t> change_indices,
            const CompiledKernel<T>& kernel,
            std::size_t total_params
        );

        /// @brief すべてのリーフをダーティとしてマークし、次回評価で全リーフグラム行列を再計算させる。
        /// @details primed_ 状態は維持する。ベースラインパラメータ状態が古い場合は invalidate() を使用すること。
        void mark_all_dirty() noexcept;

        /// @brief 確保済みストレージを解放せずプライム状態を無効化し、すべてのリーフをダーティにする。
        /// @details ステップ途中でリーフ評価またはツリー結合が失敗した場合に自動的に呼び出される。
        void invalidate() noexcept;

        /// @brief 後続のビット厳密変更検査のため、params をベースラインパラメータベクトルとして記録する。
        /// @details params を last_params_ へコピーし、キャッシュをプライム済みにする。
        /// @param[in] params 現在キャッシュされているリーフグラム群と一致する全対数空間パラメータベクトル。
        /// @return 完了時に空の expected。
        [[nodiscard]] std::expected<void, GprError> record(std::span<const double> params);

        /// @brief ダーティなリーフのみを再計算し、全リーフ RFP グラムをヒープ確保なしで `out` へ結合する。
        /// @details 必要に応じて内部 RFP ストレージを確保し、`change_indices` に対してパラメータを検証、
        /// ダーティリーフを RFP 順で増分更新して通常下三角 RFP 出力 `out` へ結合する。
        /// @param[in] kernel コンパイル済み実行層カーネルツリー。
        /// @param[in] x 列優先 n x d 学習座標行列。
        /// @param[in] dist_cache 任意の事前計算済み DistanceCache ポインタ、または nullptr。
        /// @param[in] params 長さ `total_params` の候補全対数空間パラメータベクトル。
        /// @param[in] change_indices 変更されたパラメータインデックスの非空・重複なしスパン。
        /// @param[in] total_params `params` の期待される長さ。
        /// @param[out] out 次数 `n` の出力先通常下三角 RFP 合成グラム行列。
        /// @param[in,out] scratch エイリアシングしない次数 `n` の RFP スクラッチビュー。
        /// @param[in,out] nested 事前確保済み RFP ネストバッファプール。
        /// @param[in] commit_immediately 即座にベースラインを確定する場合は true、非破壊試行の場合は false。
        /// @return 成功時は空の expected、検証・評価・結合失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> evaluate_incremental(
            const CompiledKernel<T>& kernel,
            MatrixRef<T> x,
            const DistanceCache<T>* dist_cache,
            std::span<const double> params,
            std::span<const std::size_t> change_indices,
            std::size_t total_params,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested,
            bool commit_immediately = true
        );

        /// @brief 完全なベースラインパラメータベクトルから全リーフ RFP グラムを評価し、ARD $s^2$ ベースラインをプライムする。
        /// @param[in] kernel コンパイル済み実行層カーネルツリー。
        /// @param[in] x 列優先 n x d 学習座標行列。
        /// @param[in] dist_cache 任意の事前計算済み DistanceCache ポインタ、または nullptr。
        /// @param[in] params `kernel` に一致する完全なベースラインパラメータベクトル。
        /// @param[out] out 次数 `n` の出力先通常下三角 RFP 合成グラム行列。
        /// @param[in,out] scratch エイリアシングしない次数 `n` の RFP スクラッチビュー。
        /// @param[in,out] nested 事前確保済み RFP ネストバッファプール。
        /// @return 成功時は空の expected、評価または結合失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> prime(
            const CompiledKernel<T>& kernel,
            MatrixRef<T> x,
            const DistanceCache<T>* dist_cache,
            std::span<const double> params,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested
        );

        /// @brief evaluate_incremental() によりステージされた保留中の非破壊試行を確定または破棄する。
        /// @details accepted が true の場合、受容された ARD $s^2$ 更新を変更次元あたり $O(n^2)$ で確定（ステップ飽和時は
        /// クリーンに再構築）してベースラインパラメータを進める。accepted が false の場合、受容済み ARD $s^2$ ベースラインを
        /// 変更せずに上書きされたリーフグラムのみを古い状態としてマークし $O(1)$ で破棄する。
        /// @param[in] accepted 保留中の試行が受容状態になった場合は true、破棄する場合は false。
        /// @param[in] kernel 保留中の候補パラメータが現在設定されているコンパイル済みカーネル。
        /// @param[in] x 列優先 n x d 学習座標行列。
        /// @param[in] dist_cache 任意の事前計算済み DistanceCache ポインタ。キャッシュなし評価時は nullptr。
        /// @return 成功時は空の expected、ARD ベースライン確定時の検証失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> commit_candidate(
            bool accepted, const CompiledKernel<T>& kernel, MatrixRef<T> x, const DistanceCache<T>* dist_cache
        );

        /// @brief キャッシュされたリーフグラム群が記録済みパラメータベクトルと一致している場合に true を返す。
        /// @details 最初の record() 呼び出し前、または invalidate()／resize() の後は false。
        /// @return 記録済みベースラインパラメータに対してプライム済みであれば true。
        [[nodiscard]] bool is_primed() const noexcept { return primed_; }

        /// @brief leaf_idx がダーティとしてマークされ再計算が必要な場合に true を返す。
        /// @details leaf_idx >= num_leaves() の場合は false を返す。
        /// @param[in] leaf_idx 0 始まりのリーフインデックス。
        /// @return dirty_[leaf_idx] が非ゼロであれば true。
        [[nodiscard]] bool is_leaf_dirty(std::size_t leaf_idx) const noexcept;

        /// @brief キャッシュされているリーフ数を返す。
        /// @details resize() または evaluate_incremental() 後は CompiledKernel::num_leaves() と一致する。
        /// @return キャッシュ済みリーフ数。
        [[nodiscard]] std::size_t num_leaves() const noexcept { return n_leaves_; }

        /// @brief キャッシュされている各リーフグラム行列の次数 n を返す。
        /// @details 最初の resize() または evaluate_incremental() 呼び出し前は 0。
        /// @return 正方グラム行列の次数 n。
        [[nodiscard]] std::size_t order() const noexcept { return order_; }


        /// @brief `leaf_idx` に対するキャッシュ済みグラム行列の変更可能な通常下三角 RFP ビューを返す。
        /// @details `leaf_idx >= num_leaves()` またはキャッシュが RFP モードでない場合は空の `RfpMut<T>` を返す。
        /// @param[in] leaf_idx `[0, num_leaves())` の範囲の 0 始まりリーフインデックス。
        /// @return `leaf_idx` ストレージの変更可能 RFP ビュー。
        [[nodiscard]] RfpMut<T> leaf_gram_rfp_mut(std::size_t leaf_idx) noexcept;

        /// @brief `leaf_idx` に対するキャッシュ済みグラム行列の読み取り専用通常下三角 RFP ビューを返す。
        /// @details `leaf_idx >= num_leaves()` またはキャッシュが RFP モードでない場合は空の `RfpRef<T>` を返す。
        /// @param[in] leaf_idx `[0, num_leaves())` の範囲の 0 始まりリーフインデックス。
        /// @return `leaf_idx` ストレージの読み取り専用 RFP ビュー。
        [[nodiscard]] RfpRef<T> leaf_gram_rfp(std::size_t leaf_idx) const noexcept;

    private:
        friend struct detail::LeafCacheOps;
        /// @brief 呼び出し元が ARD 次元なしの 2 引数 resize を使用した際の既定のリーフあたり長さスケールスナップショット容量。
        static constexpr std::size_t k_default_ls_cap_ = 64U;
        /// @brief リーフが ARD $s^2$ キャッシュスロットを所有しないことを示す番兵値。
        static constexpr std::size_t k_no_s2_slot_ = ~std::size_t{0};
        /// @brief キャッシュされるリーフグラムスロット数。
        std::size_t n_leaves_ = 0;
        /// @brief 各キャッシュ済みリーフグラムスロットの正方行列次数 n。
        std::size_t order_ = 0;
        /// @brief ARD リーフあたりのパックド下三角要素数（`order_ * (order_ + 1) / 2`）。
        std::size_t ard_per_dim_ = 0;
        /// @brief 全 n_leaves_ 個のリーフグラム行列用の連続な通常下三角 RFP ストレージ。
        std::vector<T> storage_;
        /// @brief storage_ の各リーフスライスを指す事前構築済み読み取り専用 RfpRef ビュー。
        std::vector<RfpRef<T>> rfp_views_;
        /// @brief リーフごとのダーティフラグ（1 = 再計算必要、0 = クリーン）。
        std::vector<std::uint8_t> dirty_;
        /// @brief 受容済みベースラインに対応するベースライン受容対数空間パラメータ。
        std::vector<double> last_params_;
        /// @brief ビット厳密変更インデックス検査用の前回評価済みパラメータベクトル（確定済みまたは試行）。
        std::vector<double> last_eval_params_;
        /// @brief commit_candidate() 待ちの試行候補パラメータ。
        std::vector<double> pending_params_;
        /// @brief 未確定の試行によって変更されたグラムスロットを示すリーフごとのフラグ。
        std::vector<std::uint8_t> trial_modified_;
        /// @brief 棄却された試行によって上書きされたグラムスロットを示すリーフごとのフラグ。
        std::vector<std::uint8_t> stale_after_reject_;
        /// @brief ARD リーフあたり O(n^2) サイズの事前確保済みパックド下三角 ARD s^2 キャッシュ。
        std::vector<T> ard_s2_storage_;
        /// @brief リーフごとの `ard_s2_storage_` 開始インデックス（非 ARD リーフでは `k_no_s2_slot_`）。
        std::vector<std::size_t> ard_s2_offsets_;
        /// @brief リーフ間で動的にパックされた事前確保済み長さスケールスナップショット（合計 `O(d)`）。
        std::vector<double> ard_prev_ls_;
        /// @brief リーフごとの `ard_prev_ls_` 開始インデックス。
        std::vector<std::size_t> ard_ls_offsets_;
        /// @brief リーフごとの `ard_prev_ls_` 内に確保された倍精度容量。
        std::vector<std::size_t> ard_ls_capacities_;
        /// @brief `ard_s2_storage_` のリーフごとの有効性フラグ（1 = 有効、0 = 再構築必要）。
        std::vector<std::uint8_t> ard_s2_valid_;
        /// @brief 前回の完全再構築以降に連続して実行された増分デルタ更新回数のリーフごとのカウンタ。
        std::vector<std::size_t> ard_inc_steps_;
        /// @brief 少なくとも 1 つの受容済みベースラインが記録されると true。
        bool primed_ = false;
        /// @brief 非破壊試行評価が commit_candidate() 待ちの場合に true。
        bool has_pending_ = false;
    };

    extern template class LeafCache<double>;
    extern template class LeafCache<float>;

}  // namespace cxxgpr
