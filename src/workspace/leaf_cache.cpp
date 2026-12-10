// SPDX-License-Identifier: Apache-2.0
/// @file leaf_cache.cpp
/// @brief リーフ単位の差分グラム行列キャッシュの実装および明示的実体化。
/// @details 変更パラメータインデックスの重複/範囲検証、std::bit_cast によるビット厳密な
/// パラメータ追跡、および選択的なダーティリーフのグラム行列再計算を実装する。

#include "cxxgpr/workspace/leaf_cache.hpp"

#include "cxxgpr/core/checked.hpp"
#include "workspace/leaf_cache_ops.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <utility>

namespace cxxgpr
{

    /// @brief 非空・範囲内・重複なしの変更パラメータインデックススパンを検証する。
    /// @details indices が非空であり、各要素が n_params 未満で、かつ
    /// 重複インデックスが存在しないことを検証する。
    /// @param[in] indices 変更されたと主張される 0 始まりパラメータインデックスのスパン。
    /// @param[in] n_params 目的関数パラメータ総数 (カーネル + 尤度)。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::IndexOutOfRange indices が空・範囲外・重複を含む場合。
    std::expected<void, GprError> require_change_indices(std::span<const std::size_t> indices, std::size_t n_params)
    {
        // 空の変更リストを拒否し、全インデックスが一意かつ [0, n_params) 内にあることを検証する。
        if (indices.empty())
        {
            return std::unexpected(GprError::index_out_of_range("change indices must not be empty"));
        }
        for (std::size_t k = 0; k < indices.size(); ++k)
        {
            const std::size_t idx = indices[k];
            if (idx >= n_params)
            {
                return std::unexpected(GprError::index_out_of_range("change index is out of parameter range"));
            }
            for (std::size_t prev = 0; prev < k; ++prev)
            {
                if (indices[prev] == idx)
                {
                    return std::unexpected(GprError::index_out_of_range("change indices must not contain duplicates"));
                }
            }
        }
        return {};
    }

    /// @brief normal 下三角 RFP 格納向けにリーフグラムスロットを確保/リサイズする。容量が十分なら保持する。
    /// @details n_leaves・order_・メタデータベクトル・リーフ別 ARD 容量がすでに十分なら短絡終了する。
    /// そうでなければオーバーフローを検査し、O(n^2) の RFP グラム + ARD s^2 スロットおよび O(d) の長さスケールスナップショットを動的に確保して
    /// 初期化済み状態をリセットする。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] n_leaves 平坦化 CompiledKernel 木内のカーネルリーフ数。
    /// @param[in] n 学習サンプル数 (行列次数)。
    /// @param[in] ard_dims_per_leaf オプションのリーフ別 ARD 次元数 (非 ARD リーフでは `0`)。
    /// @return 成功時は空の expected、オーバーフローまたは次元メタデータ不一致時は GprError。
    /// @retval GprErrorCode::SizeOverflow バッファ要素数が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::LengthMismatch ard_dims_per_leaf が非空かつサイズが n_leaves と異なる場合。
    template <KernelScalarConcept T>
    std::expected<void, GprError> LeafCache<T>::resize_rfp(
        std::size_t n_leaves, std::size_t n, std::span<const std::size_t> ard_dims_per_leaf
    )
    {
        if (!ard_dims_per_leaf.empty() && ard_dims_per_leaf.size() != n_leaves)
        {
            return std::unexpected(GprError::length_mismatch("ARD dimension metadata count mismatch"));
        }

        // 形状および ARD 容量がすでに十分な場合は、初期化済み状態と既存容量を保持する。
        bool can_reuse =
            (n_leaves_ == n_leaves && order_ == n && dirty_.size() == n_leaves
                && rfp_views_.size() == n_leaves
                && ard_s2_offsets_.size() == n_leaves && ard_ls_offsets_.size() == n_leaves
                && ard_ls_capacities_.size() == n_leaves && ard_s2_valid_.size() == n_leaves
                && ard_inc_steps_.size() == n_leaves && trial_modified_.size() == n_leaves
                && stale_after_reject_.size() == n_leaves);
        if (can_reuse)
        {
            for (std::size_t i = 0U; i < n_leaves; ++i)
            {
                const std::size_t req_dim = ard_dims_per_leaf.empty() ? k_default_ls_cap_ : ard_dims_per_leaf[i];
                const bool need_s2 = ard_dims_per_leaf.empty() || (req_dim > 0U);
                if (ard_ls_capacities_[i] < req_dim || (need_s2 && ard_s2_offsets_[i] == k_no_s2_slot_))
                {
                    can_reuse = false;
                    break;
                }
            }
            if (can_reuse)
            {
                return {};
            }
        }

        auto rfp_n = checked_rfp_size(n);
        if (!rfp_n.has_value())
        {
            return std::unexpected(std::move(rfp_n).error());
        }
        const std::size_t per_dim = *rfp_n;
        auto total_len = checked_mul(n_leaves, per_dim);
        if (!total_len.has_value())
        {
            return std::unexpected(std::move(total_len).error());
        }

        std::vector<std::size_t> next_ls_caps(n_leaves, 0U);
        std::vector<std::size_t> next_ls_offsets(n_leaves, 0U);
        std::vector<std::size_t> next_s2_offsets(n_leaves, k_no_s2_slot_);
        std::size_t ls_total = 0U;
        std::size_t ard_total = 0U;
        for (std::size_t i = 0U; i < n_leaves; ++i)
        {
            const std::size_t req_dim = ard_dims_per_leaf.empty() ? k_default_ls_cap_ : ard_dims_per_leaf[i];
            const std::size_t cap = (n_leaves == n_leaves_ && i < ard_ls_capacities_.size())
                ? std::max(ard_ls_capacities_[i], req_dim)
                : req_dim;
            next_ls_caps[i] = cap;
            next_ls_offsets[i] = ls_total;
            auto ls_next = checked_add(ls_total, cap);
            if (!ls_next.has_value())
            {
                return std::unexpected(std::move(ls_next).error());
            }
            ls_total = *ls_next;

            const bool need_s2 = ard_dims_per_leaf.empty() || (cap > 0U);
            if (need_s2)
            {
                next_s2_offsets[i] = ard_total;
                auto ard_next = checked_add(ard_total, per_dim);
                if (!ard_next.has_value())
                {
                    return std::unexpected(std::move(ard_next).error());
                }
                ard_total = *ard_next;
            }
        }

        // 連続記憶域をリーフ別 RFP ビューおよび O(n^2) の ARD s^2 スロットへ分割する。
        n_leaves_ = n_leaves;
        order_ = n;
        ard_per_dim_ = per_dim;
        storage_.assign(*total_len, T{0});
        rfp_views_.resize(n_leaves_);
        for (std::size_t idx = 0; idx < n_leaves_; ++idx)
        {
            rfp_views_[idx] = RfpRef<T>(storage_.data() + (idx * per_dim), order_);
        }
        dirty_.assign(n_leaves_, 1U);
        trial_modified_.assign(n_leaves_, 0U);
        stale_after_reject_.assign(n_leaves_, 0U);
        ard_s2_storage_.assign(ard_total, T{0});
        ard_s2_offsets_ = std::move(next_s2_offsets);
        ard_prev_ls_.assign(ls_total, 0.0);
        ard_ls_offsets_ = std::move(next_ls_offsets);
        ard_ls_capacities_ = std::move(next_ls_caps);
        ard_s2_valid_.assign(n_leaves_, 0U);
        ard_inc_steps_.assign(n_leaves_, 0U);
        primed_ = false;
        has_pending_ = false;
        return {};
    }

    /// @brief ビット厳密比較により change_indices に対して params を検証し、ダーティリーフをマークする。
    /// @details 未初期化またはパラメータ長変化時は全リーフをダーティとする。初期化済みの場合は
    /// change_indices 外の全パラメータを last_eval_params_ と bit_cast<std::uint64_t> 等価比較し、
    /// stale_after_reject_ に残るリーフおよび変更カーネルインデックスを所有するリーフをダーティとマークする。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] params 候補の完全な対数空間パラメータベクトル。
    /// @param[in] change_indices 非空かつ重複なしの変更パラメータインデックススパン。
    /// @param[in] kernel パラメータインデックスを所有リーフインデックスへ対応付けるコンパイル済みカーネル木。
    /// @param[in] total_params 期待される全パラメータ数。
    /// @return 成功時は空の expected、長さ不一致または未宣言パラメータ変更時は GprError。
    /// @retval GprErrorCode::LengthMismatch params.size() != total_params の場合。
    /// @retval GprErrorCode::IndexOutOfRange change_indices が不正、または未列挙パラメータが変化した場合。
    template <KernelScalarConcept T>
    std::expected<void, GprError> LeafCache<T>::prepare_step(
        std::span<const double> params,
        std::span<const std::size_t> change_indices,
        const CompiledKernel<T>& kernel,
        std::size_t total_params
    )
    {
        return detail::LeafCacheOps::prepare_step(
            *this, params, change_indices, kernel.num_params(),
            [&kernel](std::size_t param_idx) { return kernel.leaf_index_for_param(param_idx); }, total_params
        );
    }

    /// @brief 次回評価で全リーフのグラム行列が再計算されるよう、全リーフをダーティとマークする。
    /// @details primed_ を変更せずに dirty_ の全要素を 1 に設定し、キャッシュ済み ARD s^2 状態を無効化する。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @return なし (void)。
    template <KernelScalarConcept T> void LeafCache<T>::mark_all_dirty() noexcept
    {
        std::ranges::fill(dirty_, 1U);
        std::ranges::fill(trial_modified_, 0U);
        std::ranges::fill(stale_after_reject_, 0U);
        std::ranges::fill(ard_s2_valid_, 0U);
        std::ranges::fill(ard_inc_steps_, 0U);
        has_pending_ = false;
    }

    /// @brief 確保済み記憶域を解放せずに初期化済み状態を無効化し、全リーフをダーティとマークする。
    /// @details primed_ を false にリセットし、ARD s^2 キャッシュ有効性をクリアし、全リーフにダーティフラグを立てる。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @return なし (void)。
    template <KernelScalarConcept T> void LeafCache<T>::invalidate() noexcept
    {
        primed_ = false;
        mark_all_dirty();
    }

    /// @brief 後続のビット厳密変更検査のためのベースラインパラメータベクトルとして params を記録する。
    /// @details params を last_params_ と last_eval_params_ にコピーし、試行ステージング容量を予約し、
    /// 古い試行フラグをクリアして primed_ = true を設定する。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] params 現在のキャッシュ済みリーフグラム行列に対応する完全な対数空間パラメータベクトル。
    /// @return 完了時は空の expected。
    template <KernelScalarConcept T> std::expected<void, GprError> LeafCache<T>::record(std::span<const double> params)
    {
        last_params_.resize(params.size());
        std::ranges::copy(params, last_params_.begin());
        last_eval_params_.resize(params.size());
        std::ranges::copy(params, last_eval_params_.begin());
        pending_params_.reserve(params.size());
        std::ranges::fill(trial_modified_, 0U);
        std::ranges::fill(stale_after_reject_, 0U);
        has_pending_ = false;
        primed_ = true;
        return {};
    }

    /// @brief `evaluate_incremental(..., false)` によってステージングされた試行候補を確定または破棄する。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] accepted 最適化器に採択された場合は true、O(1) で破棄する場合は false。
    /// @param[in] kernel 保留中の候補パラメータを保持するコンパイル済みカーネル。
    /// @param[in] x 列優先の n x d 学習座標行列。
    /// @param[in] dist_cache オプションの事前計算済み DistanceCache ポインタ、または nullptr。
    /// @return 成功時は空の expected、ARD $s^2$ 確定に失敗した場合は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> LeafCache<T>::commit_candidate(
        bool accepted, const CompiledKernel<T>& kernel, MatrixRef<T> x, const DistanceCache<T>* dist_cache
    )
    {
        return detail::LeafCacheOps::commit_candidate(
            *this, accepted,
            [&](std::size_t leaf_idx, std::span<T> s2_buf, std::span<double> prev_ls, bool& s2_valid,
                std::size_t& inc_steps) {
                return kernel.commit_leaf_ard_s2_rfp(leaf_idx, x, dist_cache, s2_buf, prev_ls, s2_valid, inc_steps);
            }
        );
    }

    /// @brief leaf_idx がダーティとマークされ再計算が必要な場合に true を返す。
    /// @details leaf_idx を dirty_.size() に対して範囲チェックし、範囲外なら false を返す。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] leaf_idx 0 始まりのリーフインデックス。
    /// @return leaf_idx がダーティなら true、そうでなければ false。
    template <KernelScalarConcept T> bool LeafCache<T>::is_leaf_dirty(std::size_t leaf_idx) const noexcept
    {
        if (leaf_idx >= dirty_.size())
        {
            return false;
        }
        return dirty_[leaf_idx] != 0U;
    }

    /// @brief RFP 格納でダーティリーフを差分評価し、合成グラム行列を結合する。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] kernel コンパイル済みカーネル式木。
    /// @param[in] x 列優先の n x d 学習座標行列。
    /// @param[in] dist_cache オプションの事前計算済み距離キャッシュ。
    /// @param[in] params 完全な候補パラメータベクトル。
    /// @param[in] change_indices ベースラインからの変更が許容されるパラメータのインデックス。
    /// @param[in] total_params 期待される全パラメータ数。
    /// @param[out] out normal 下三角 RFP 出力先グラム行列。
    /// @param[in,out] scratch 非エイリアスの次数 n RFP スクラッチビュー。
    /// @param[in,out] nested 再利用可能なネストワークスペースプール。
    /// @param[in] commit_immediately 採択済みベースライン状態を即座に確定する場合に true。
    /// @return 成功時は空の expected、検証または評価失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> LeafCache<T>::evaluate_incremental(
        const CompiledKernel<T>& kernel,
        MatrixRef<T> x,
        const DistanceCache<T>* dist_cache,
        std::span<const double> params,
        std::span<const std::size_t> change_indices,
        std::size_t total_params,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested,
        bool commit_immediately
    )
    {
        if (x.is_empty() || x.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        return detail::LeafCacheOps::evaluate_incremental(
            *this, kernel.num_leaves(), x.rows(), kernel.ard_dims_per_leaf(), params, change_indices,
            kernel.num_params(),
            [&kernel](std::size_t param_idx) { return kernel.leaf_index_for_param(param_idx); }, total_params,
            commit_immediately,
            [&](std::size_t leaf_idx, RfpMut<T> slot, std::span<T> s2_buf, std::span<double> prev_ls, bool& s2_valid,
                std::size_t& inc_steps, bool commit_s2) {
                return kernel.apply_leaf_incremental(
                    leaf_idx, x, dist_cache, slot, nested, s2_buf, prev_ls, s2_valid, inc_steps, commit_s2
                );
            },
            [&](std::span<const RfpRef<T>> views) { return kernel.combine_from_leaf_grams(views, out, scratch, nested); }
        );
    }

    /// @brief `params` で全リーフ RFP スロットを初期化し、合成 RFP グラム行列を結合する。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] kernel コンパイル済みカーネル式木。
    /// @param[in] x 列優先の n x d 学習座標行列。
    /// @param[in] dist_cache オプションの事前計算済み距離キャッシュ。
    /// @param[in] params 完全な初期パラメータベクトル。
    /// @param[out] out normal 下三角 RFP 出力先グラム行列。
    /// @param[in,out] scratch 非エイリアスの次数 n RFP スクラッチビュー。
    /// @param[in,out] nested 再利用可能なネストワークスペースプール。
    /// @return 成功時は空の expected、検証または評価失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> LeafCache<T>::prime(
        const CompiledKernel<T>& kernel,
        MatrixRef<T> x,
        const DistanceCache<T>* dist_cache,
        std::span<const double> params,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        if (x.is_empty() || x.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        return detail::LeafCacheOps::prime(
            *this, kernel.num_leaves(), x.rows(), kernel.ard_dims_per_leaf(), params,
            [&](std::size_t leaf_idx, RfpMut<T> slot, std::span<T> s2_buf, std::span<double> prev_ls, bool& s2_valid,
                std::size_t& inc_steps, bool commit_s2) {
                return kernel.apply_leaf_incremental(
                    leaf_idx, x, dist_cache, slot, nested, s2_buf, prev_ls, s2_valid, inc_steps, commit_s2
                );
            },
            [&](std::span<const RfpRef<T>> views) { return kernel.combine_from_leaf_grams(views, out, scratch, nested); }
        );
    }


    /// @brief leaf_idx に対するキャッシュ済みグラム行列の可変 normal 下三角 RFP ビューを返す。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] leaf_idx [0, num_leaves()) 内の 0 始まりリーフインデックス。
    /// @return 可変 RfpMut<T> ビュー、または範囲外インデックスの場合は空ビュー。
    template <KernelScalarConcept T> RfpMut<T> LeafCache<T>::leaf_gram_rfp_mut(std::size_t leaf_idx) noexcept
    {
        if (leaf_idx >= n_leaves_)
        {
            return {};
        }
        const std::size_t mat_len = rfp_size(order_);
        return {storage_.data() + (leaf_idx * mat_len), order_};
    }

    /// @brief leaf_idx に対するキャッシュ済みグラム行列の不変 normal 下三角 RFP ビューを返す。
    /// @tparam T KernelScalarConcept を満たす浮動小数点カーネルスカラー型。
    /// @param[in] leaf_idx [0, num_leaves()) 内の 0 始まりリーフインデックス。
    /// @return 不変 RfpRef<T> ビュー、または範囲外インデックスの場合は空ビュー。
    template <KernelScalarConcept T> RfpRef<T> LeafCache<T>::leaf_gram_rfp(std::size_t leaf_idx) const noexcept
    {
        if (leaf_idx >= n_leaves_)
        {
            return {};
        }
        return rfp_views_[leaf_idx];
    }

    template class LeafCache<double>;
    template class LeafCache<float>;

}  // namespace cxxgpr
