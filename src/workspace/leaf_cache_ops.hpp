// SPDX-License-Identifier: Apache-2.0
/// @file leaf_cache_ops.hpp
/// @brief リーフ単位の差分グラム行列および ARD $s^2$ キャッシング用の共有ライブラリ非公開ステートマシン。

#pragma once

#include "cxxgpr/workspace/leaf_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

/// @brief 内部実装名前空間 `cxxgpr::detail`。
namespace cxxgpr::detail
{

    /// @brief 座標ベースおよび距離ベースの両エンジンで使用される、ポリシー駆動の共有差分リーフキャッシュ操作。
    struct LeafCacheOps
    {
        /// @brief キャッシュ内に増分 ARD $s^2$ 差分ドリフトを持つリーフが存在するか判定する。
        /// @tparam T スカラー型。
        /// @param[in] cache 検査対象のリーフキャッシュ。
        /// @return いずれかのリーフで `ard_inc_steps_ > 0` の場合 true。
        template <KernelScalarConcept T>
        [[nodiscard]] static bool has_ard_incremental_drift(const LeafCache<T>& cache) noexcept
        {
            for (const std::size_t steps : cache.ard_inc_steps_)
            {
                if (steps > 0U)
                {
                    return true;
                }
            }
            return false;
        }

        /// @brief `prepare_step` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @tparam LeafIndexFn `LeafIndexFn` テンプレート型パラメータ。
        /// @param[in,out] cache `cache` パラメータ。
        /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
        /// @param[in] change_indices `change_indices` パラメータ。
        /// @param[in] n_kernel_params `n_kernel_params` パラメータ。
        /// @param[in] leaf_index_fn `leaf_index_fn` パラメータ。
        /// @param[in] total_params `total_params` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T, typename LeafIndexFn>
        [[nodiscard]] static std::expected<void, GprError> prepare_step(
            LeafCache<T>& cache,
            std::span<const double> params,
            std::span<const std::size_t> change_indices,
            std::size_t n_kernel_params,
            LeafIndexFn&& leaf_index_fn,
            std::size_t total_params
        )
        {
            if (params.size() != total_params)
            {
                return std::unexpected(GprError::length_mismatch("parameter vector length mismatch"));
            }
            if (auto valid = require_change_indices(change_indices, total_params); !valid.has_value())
            {
                return valid;
            }
            if (cache.dirty_.size() != cache.n_leaves_ || cache.trial_modified_.size() != cache.n_leaves_
                || cache.stale_after_reject_.size() != cache.n_leaves_)
            {
                cache.dirty_.assign(cache.n_leaves_, 1U);
                cache.trial_modified_.assign(cache.n_leaves_, 0U);
                cache.stale_after_reject_.assign(cache.n_leaves_, 0U);
                cache.ard_s2_valid_.assign(cache.n_leaves_, 0U);
                cache.ard_inc_steps_.assign(cache.n_leaves_, 0U);
                cache.primed_ = false;
                cache.has_pending_ = false;
            }

            if (!cache.primed_ || cache.last_eval_params_.size() != total_params)
            {
                std::ranges::fill(cache.dirty_, 1U);
                std::ranges::fill(cache.ard_s2_valid_, 0U);
                std::ranges::fill(cache.ard_inc_steps_, 0U);
                std::ranges::fill(cache.stale_after_reject_, 0U);
                return {};
            }

            const std::size_t n_chg = change_indices.size();
            for (std::size_t j = 0U; j < total_params; ++j)
            {
                const auto prev_bits = std::bit_cast<std::uint64_t>(cache.last_eval_params_[j]);
                const auto next_bits = std::bit_cast<std::uint64_t>(params[j]);
                if (prev_bits != next_bits)
                {
                    const bool declared = (n_chg == 1U)
                        ? (change_indices[0] == j)
                        : ((n_chg == 2U) ? (change_indices[0] == j || change_indices[1] == j)
                                         : (std::ranges::find(change_indices, j) != change_indices.end()));
                    if (!declared)
                    {
                        return std::unexpected(
                            GprError::index_out_of_range("parameter changed outside declared change indices")
                        );
                    }
                }
            }

            std::ranges::copy(cache.stale_after_reject_, cache.dirty_.begin());
            for (const std::size_t j : change_indices)
            {
                if (j < n_kernel_params)
                {
                    auto leaf_idx = leaf_index_fn(j);
                    if (!leaf_idx.has_value())
                    {
                        return std::unexpected(std::move(leaf_idx).error());
                    }
                    if (*leaf_idx < cache.dirty_.size())
                    {
                        cache.dirty_[*leaf_idx] = 1U;
                    }
                }
            }
            return {};
        }

        /// @brief `prime` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @tparam EvalLeafFn `EvalLeafFn` テンプレート型パラメータ。
        /// @tparam CombineFn `CombineFn` テンプレート型パラメータ。
        /// @param[in,out] cache `cache` パラメータ。
        /// @param[in] n_leaves `n_leaves` パラメータ。
        /// @param[in] n 標本数または正方行列の次数。
        /// @param[in] ard_dims `ard_dims` パラメータ。
        /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
        /// @param[in] eval_leaf_fn `eval_leaf_fn` パラメータ。
        /// @param[in] combine_fn `combine_fn` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T, typename EvalLeafFn, typename CombineFn>
        [[nodiscard]] static std::expected<void, GprError> prime(
            LeafCache<T>& cache,
            std::size_t n_leaves,
            std::size_t n,
            std::span<const std::size_t> ard_dims,
            std::span<const double> params,
            EvalLeafFn&& eval_leaf_fn,
            CombineFn&& combine_fn
        )
        {
            if (auto sized = cache.resize_rfp(n_leaves, n, ard_dims); !sized.has_value())
            {
                return sized;
            }
            cache.mark_all_dirty();
            for (std::size_t leaf_idx = 0U; leaf_idx < cache.n_leaves_; ++leaf_idx)
            {
                RfpMut<T> slot = cache.leaf_gram_rfp_mut(leaf_idx);
                const std::span<T> s2_buf = (cache.ard_s2_offsets_[leaf_idx] != LeafCache<T>::k_no_s2_slot_)
                    ? std::span<T>(cache.ard_s2_storage_.data() + cache.ard_s2_offsets_[leaf_idx], cache.ard_per_dim_)
                    : std::span<T>{};
                const std::span<double> prev_ls(
                    cache.ard_prev_ls_.data() + cache.ard_ls_offsets_[leaf_idx], cache.ard_ls_capacities_[leaf_idx]
                );
                bool s2_valid = false;
                std::size_t inc_steps = 0U;
                if (auto res = eval_leaf_fn(leaf_idx, slot, s2_buf, prev_ls, s2_valid, inc_steps, true);
                    !res.has_value())
                {
                    cache.invalidate();
                    return res;
                }
                cache.ard_s2_valid_[leaf_idx] = s2_valid ? 1U : 0U;
                cache.ard_inc_steps_[leaf_idx] = inc_steps;
                cache.dirty_[leaf_idx] = 0U;
            }
            if (auto comb = combine_fn(std::span<const RfpRef<T>>(cache.rfp_views_)); !comb.has_value())
            {
                cache.invalidate();
                return comb;
            }
            return cache.record(params);
        }

        /// @brief `evaluate_incremental` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @tparam LeafIndexFn `LeafIndexFn` テンプレート型パラメータ。
        /// @tparam EvalLeafFn `EvalLeafFn` テンプレート型パラメータ。
        /// @tparam CombineFn `CombineFn` テンプレート型パラメータ。
        /// @param[in,out] cache `cache` パラメータ。
        /// @param[in] n_leaves `n_leaves` パラメータ。
        /// @param[in] n 標本数または正方行列の次数。
        /// @param[in] ard_dims `ard_dims` パラメータ。
        /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
        /// @param[in] change_indices `change_indices` パラメータ。
        /// @param[in] n_kernel_params `n_kernel_params` パラメータ。
        /// @param[in] leaf_index_fn `leaf_index_fn` パラメータ。
        /// @param[in] total_params `total_params` パラメータ。
        /// @param[in] commit_immediately `commit_immediately` パラメータ。
        /// @param[in] eval_leaf_fn `eval_leaf_fn` パラメータ。
        /// @param[in] combine_fn `combine_fn` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T, typename LeafIndexFn, typename EvalLeafFn, typename CombineFn>
        [[nodiscard]] static std::expected<void, GprError> evaluate_incremental(
            LeafCache<T>& cache,
            std::size_t n_leaves,
            std::size_t n,
            std::span<const std::size_t> ard_dims,
            std::span<const double> params,
            std::span<const std::size_t> change_indices,
            std::size_t n_kernel_params,
            LeafIndexFn&& leaf_index_fn,
            std::size_t total_params,
            bool commit_immediately,
            EvalLeafFn&& eval_leaf_fn,
            CombineFn&& combine_fn
        )
        {
            if (auto sized = cache.resize_rfp(n_leaves, n, ard_dims); !sized.has_value())
            {
                return sized;
            }
            if (auto prep = prepare_step(cache, params, change_indices, n_kernel_params, leaf_index_fn, total_params);
                !prep.has_value())
            {
                return prep;
            }

            // 受理済みベースライン last_params_ と実際に異なるパラメータを持つ dirty リーフのみを事前確保済みの
            // trial_modified_ に記録し、MSVC Debug でも動的確保ゼロで棄却後ベースライン復元を判定する。
            std::ranges::fill(cache.trial_modified_, 0U);
            const bool has_accepted_baseline =
                !commit_immediately && cache.primed_ && (cache.last_params_.size() == total_params);
            if (has_accepted_baseline)
            {
                for (std::size_t j = 0U; j < n_kernel_params; ++j)
                {
                    if (std::bit_cast<std::uint64_t>(params[j]) != std::bit_cast<std::uint64_t>(cache.last_params_[j]))
                    {
                        auto l_idx = leaf_index_fn(j);
                        if (l_idx.has_value() && *l_idx < cache.n_leaves_ && cache.dirty_[*l_idx] != 0U)
                        {
                            cache.trial_modified_[*l_idx] = 1U;
                        }
                    }
                }
            }

            for (std::size_t leaf_idx = 0U; leaf_idx < cache.n_leaves_; ++leaf_idx)
            {
                if (cache.dirty_[leaf_idx] == 0U)
                {
                    continue;
                }
                RfpMut<T> slot = cache.leaf_gram_rfp_mut(leaf_idx);
                const std::span<T> s2_buf = (cache.ard_s2_offsets_[leaf_idx] != LeafCache<T>::k_no_s2_slot_)
                    ? std::span<T>(cache.ard_s2_storage_.data() + cache.ard_s2_offsets_[leaf_idx], cache.ard_per_dim_)
                    : std::span<T>{};
                const std::span<double> prev_ls(
                    cache.ard_prev_ls_.data() + cache.ard_ls_offsets_[leaf_idx], cache.ard_ls_capacities_[leaf_idx]
                );
                bool s2_valid = cache.ard_s2_valid_[leaf_idx] != 0U;
                std::size_t inc_steps = cache.ard_inc_steps_[leaf_idx];
                if (auto res = eval_leaf_fn(leaf_idx, slot, s2_buf, prev_ls, s2_valid, inc_steps, commit_immediately);
                    !res.has_value())
                {
                    cache.invalidate();
                    return res;
                }
                if (commit_immediately)
                {
                    cache.ard_s2_valid_[leaf_idx] = s2_valid ? 1U : 0U;
                    cache.ard_inc_steps_[leaf_idx] = inc_steps;
                    cache.stale_after_reject_[leaf_idx] = 0U;
                }
                else if (!has_accepted_baseline)
                {
                    cache.trial_modified_[leaf_idx] = 1U;
                }
                else if (cache.trial_modified_[leaf_idx] == 0U)
                {
                    cache.stale_after_reject_[leaf_idx] = 0U;
                }
                cache.dirty_[leaf_idx] = 0U;
            }

            if (auto comb = combine_fn(std::span<const RfpRef<T>>(cache.rfp_views_)); !comb.has_value())
            {
                cache.invalidate();
                return comb;
            }
            if (commit_immediately)
            {
                return cache.record(params);
            }
            cache.last_eval_params_.resize(params.size());
            std::ranges::copy(params, cache.last_eval_params_.begin());
            cache.pending_params_.resize(params.size());
            std::ranges::copy(params, cache.pending_params_.begin());
            cache.has_pending_ = true;
            return {};
        }

        /// @brief `commit_candidate` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @tparam CommitArdFn `CommitArdFn` テンプレート型パラメータ。
        /// @param[in,out] cache `cache` パラメータ。
        /// @param[in] accepted `accepted` パラメータ。
        /// @param[in] commit_ard_fn `commit_ard_fn` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T, typename CommitArdFn>
        [[nodiscard]] static std::expected<void, GprError> commit_candidate(
            LeafCache<T>& cache, bool accepted, CommitArdFn&& commit_ard_fn
        )
        {
            if (!cache.has_pending_)
            {
                return {};
            }
            if (!accepted)
            {
                for (std::size_t leaf_idx = 0U; leaf_idx < cache.n_leaves_; ++leaf_idx)
                {
                    if (cache.trial_modified_[leaf_idx] != 0U)
                    {
                        cache.stale_after_reject_[leaf_idx] = 1U;
                        cache.trial_modified_[leaf_idx] = 0U;
                    }
                }
                cache.has_pending_ = false;
                return {};
            }

            for (std::size_t leaf_idx = 0U; leaf_idx < cache.n_leaves_; ++leaf_idx)
            {
                if (cache.trial_modified_[leaf_idx] == 0U)
                {
                    continue;
                }
                if (cache.ard_s2_offsets_[leaf_idx] != LeafCache<T>::k_no_s2_slot_
                    && cache.ard_ls_capacities_[leaf_idx] > 0U)
                {
                    const std::span<T> s2_buf(
                        cache.ard_s2_storage_.data() + cache.ard_s2_offsets_[leaf_idx], cache.ard_per_dim_
                    );
                    const std::span<double> prev_ls(
                        cache.ard_prev_ls_.data() + cache.ard_ls_offsets_[leaf_idx], cache.ard_ls_capacities_[leaf_idx]
                    );
                    bool s2_valid = cache.ard_s2_valid_[leaf_idx] != 0U;
                    std::size_t inc_steps = cache.ard_inc_steps_[leaf_idx];
                    if (auto res = commit_ard_fn(leaf_idx, s2_buf, prev_ls, s2_valid, inc_steps); !res.has_value())
                    {
                        cache.invalidate();
                        return res;
                    }
                    cache.ard_s2_valid_[leaf_idx] = s2_valid ? 1U : 0U;
                    cache.ard_inc_steps_[leaf_idx] = inc_steps;
                }
                cache.trial_modified_[leaf_idx] = 0U;
                cache.stale_after_reject_[leaf_idx] = 0U;
            }
            if (cache.last_params_.size() != cache.pending_params_.size())
            {
                cache.invalidate();
                return std::unexpected(GprError::length_mismatch("leaf cache parameter buffer size mismatch"));
            }
            std::ranges::copy(cache.pending_params_, cache.last_params_.begin());
            cache.primed_ = true;
            cache.has_pending_ = false;
            return {};
        }
    };

}  // namespace cxxgpr::detail
