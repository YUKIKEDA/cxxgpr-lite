// SPDX-License-Identifier: Apache-2.0
/// @file buffers.cpp
/// @brief Implementations and explicit instantiations for Exact GPR workspace buffers.
/// @details Implements checked capacity sizing, view accessors, and lazy buffer initialization for
/// HessianScratch, WorkspaceCore, FitBuffers, and QueryWorkspace across all precision policies.

#include "cxxgpr/workspace/buffers.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/precision/refine.hpp"

#include <algorithm>
#include <utility>

namespace cxxgpr
{

    /// @brief Allocates core buffers sized for n training points.
    /// @details Validates n > 0 and checks rfp_size(n) overflow before zero-initializing k_matrix, exp_buf,
    /// rhs, and col_partials.
    /// @param[in] n Training sample count (matrix order).
    /// @return Allocated WorkspaceCore, or GprError if n == 0 or rfp_size(n) overflows.
    /// @retval GprErrorCode::EmptyInput When n == 0.
    /// @retval GprErrorCode::SizeOverflow When rfp_size(n) overflows std::size_t.
        std::expected<WorkspaceCore, GprError> WorkspaceCore::create(std::size_t n)
    {
        // Reject zero-sized workspaces and guard rfp_size(n) against integer overflow.
        if (n == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        auto rfp_n = checked_rfp_size(n);
        if (!rfp_n.has_value())
        {
            return std::unexpected(std::move(rfp_n).error());
        }

        auto cp_len = checked_mul(n, std::size_t{3});
        if (!cp_len.has_value())
        {
            return std::unexpected(std::move(cp_len).error());
        }

        // Pre-allocate primary RFP and length-n/3*n reduction buffers; derivative scratch remains lazy.
        WorkspaceCore core;
        core.order_ = n;
        core.k_matrix.assign(*rfp_n, Storage{0});
        core.exp_buf.assign(*rfp_n, Storage{0});
        core.rhs.assign(n, Storage{0});
        core.col_partials.assign(*cp_len, 0.0);
        return core;
    }

    /// @brief Returns a mutable normal lower RFP view of k_matrix.
    /// @return Mutable normal lower RFP view of k_matrix.
    RfpMut<float> WorkspaceCore::k_mut() noexcept
    {
        return {k_matrix.data(), order_};
    }

    /// @brief Returns an immutable normal lower RFP view of k_matrix.
    /// @return Immutable normal lower RFP view of k_matrix.
    RfpRef<float> WorkspaceCore::k_ref() const noexcept
    {
        return {k_matrix.data(), order_};
    }

    /// @brief Returns a mutable normal lower RFP view of exp_buf.
    /// @return Mutable normal lower RFP view of exp_buf.
    RfpMut<float> WorkspaceCore::exp_mut() noexcept
    {
        return {exp_buf.data(), order_};
    }

    /// @brief Returns an immutable normal lower RFP view of exp_buf.
    /// @return Immutable normal lower RFP view of exp_buf.
    RfpRef<float> WorkspaceCore::exp_ref() const noexcept
    {
        return {exp_buf.data(), order_};
    }

    /// @brief Ensures weighted holds at least n_bufs RFP buffers without reallocating when sufficient.
    /// @details Grows RFP NestedBuffers only if depth or stride fall below the requested shape.
    /// @param[in] n_bufs Minimum number of RFP buffer levels required in weighted.
    /// @return Empty expected on success, or GprError if order_ == 0.
    /// @retval GprErrorCode::EmptyInput When order_ == 0.
        std::expected<void, GprError> WorkspaceCore::ensure_weighted(std::size_t n_bufs)
    {
        if (order_ == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        // Preserve existing RFP NestedBuffers storage whenever depth and stride already suffice.
        if (weighted.rfp_depth() < n_bufs || weighted.rfp_stride() < rfp_size(order_))
        {
            weighted.resize_rfp(n_bufs, order_);
        }
        return {};
    }

    /// @brief Ensures packed lower-triangular ARD $s^2$ buffers fit `n_ard_leaves` without shrinking.
    /// @details Grows monotonically so warmed evaluations reuse allocated capacity with zero heap allocations.
    /// @param[in] n_ard_leaves Number of ARD leaf slots required by the compiled kernel.
    /// @return Empty expected on success, or GprError if `order_ == 0` or total size overflows `std::size_t`.
    /// @retval GprErrorCode::EmptyInput When `order_ == 0`.
    /// @retval GprErrorCode::SizeOverflow When `n_ard_leaves * order_ * (order_ + 1) / 2` overflows `std::size_t`.
        std::expected<void, GprError> WorkspaceCore::ensure_ard_s2(std::size_t n_ard_leaves)
    {
        if (order_ == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (n_ard_leaves == 0U)
        {
            ard_s2_ready.clear();
            return {};
        }
        auto np1 = checked_add(order_, std::size_t{1});
        if (!np1.has_value())
        {
            return std::unexpected(std::move(np1).error());
        }
        auto n_np1 = checked_mul(order_, *np1);
        if (!n_np1.has_value())
        {
            return std::unexpected(std::move(n_np1).error());
        }
        const std::size_t per_dim = *n_np1 / 2U;
        auto total = checked_mul(n_ard_leaves, per_dim);
        if (!total.has_value())
        {
            return std::unexpected(std::move(total).error());
        }
        if (ard_s2_storage.size() < *total)
        {
            ard_s2_storage.assign(*total, Storage{0});
        }
        if (ard_s2_ready.size() < n_ard_leaves)
        {
            ard_s2_ready.assign(n_ard_leaves, std::uint8_t{0});
        }
        std::fill_n(ard_s2_ready.begin(), n_ard_leaves, std::uint8_t{0});
        return {};
    }

    /// @brief Resets forward ARD $s^2$ readiness flags while preserving backing capacity.
    void WorkspaceCore::clear_ard_s2_ready() noexcept
    {
        std::ranges::fill(ard_s2_ready, std::uint8_t{0});
    }

    /// @brief Returns a mutable packed lower-triangular $s^2$ view for ARD leaf slot `ard_slot`.
    /// @param[in] ard_slot Zero-based ARD leaf slot index.
    /// @return Mutable packed span or empty span if out of range.
        std::span<float> WorkspaceCore::ard_s2_mut(std::size_t ard_slot) noexcept
    {
        if (order_ == 0U)
        {
            return {};
        }
        const std::size_t per_dim = (order_ * (order_ + 1U)) / 2U;
        if (per_dim == 0U || ard_slot >= (ard_s2_storage.size() / per_dim))
        {
            return {};
        }
        return std::span<Storage>(ard_s2_storage.data() + (ard_slot * per_dim), per_dim);
    }

    /// @brief Returns an immutable packed lower-triangular $s^2$ view for ARD leaf slot `ard_slot` when ready.
    /// @param[in] ard_slot Zero-based ARD leaf slot index.
    /// @return Immutable packed span when ready, or empty span if unready or out of range.
        std::span<const float> WorkspaceCore::ard_s2_ref(std::size_t ard_slot) const noexcept
    {
        if (order_ == 0U || ard_slot >= ard_s2_ready.size() || ard_s2_ready[ard_slot] == 0U)
        {
            return {};
        }
        const std::size_t per_dim = (order_ * (order_ + 1U)) / 2U;
        if (per_dim == 0U || ard_slot >= (ard_s2_storage.size() / per_dim))
        {
            return {};
        }
        return std::span<const Storage>(ard_s2_storage.data() + (ard_slot * per_dim), per_dim);
    }

    /// @brief Allocates training buffers for n points under the given cache and Cholesky buffer policies.
    /// @details Creates WorkspaceCore, optionally constructs DistanceCache, and allocates w_matrix
    /// only when buffer == CholeskyBuffer::Retain.
    /// @param[in] n Training sample count.
    /// @param[in] cache Distance caching policy (Cached or Uncached).
    /// @param[in] buffer Cholesky buffer retention policy (Retain or Reuse).
    /// @return Allocated FitBuffers, or GprError if n == 0 or size calculation overflows.
    /// @retval GprErrorCode::EmptyInput When n == 0.
    /// @retval GprErrorCode::SizeOverflow When n * n overflows std::size_t.
        std::expected<FitBuffers, GprError> FitBuffers::create(
        std::size_t n, DistanceCachePolicy cache, CholeskyBuffer buffer
    )
    {
        auto core = WorkspaceCore::create(n);
        if (!core.has_value())
        {
            return std::unexpected(std::move(core).error());
        }

        FitBuffers out;
        out.core = std::move(*core);
        out.cache_policy = cache;
        out.buffer_policy = buffer;
        // Construct the optional DistanceCache lazily; actual distance matrices are filled on first fit.
        if (cache == DistanceCachePolicy::Cached)
        {
            out.dist.emplace();
        }
        // Allocate separate W matrix only under Retain; Reuse aliases core.k_matrix instead.
        if (buffer == CholeskyBuffer::Retain)
        {
            out.w_matrix.assign(out.core.k_matrix.size(), Storage{0});
        }
        return out;
    }

    /// @brief Allocates training buffers for n points using a FitPolicy preset.
    /// @details Delegates to the policy-pair overload of FitBuffers::create().
    /// @param[in] n Training sample count.
    /// @param[in] policy Combined distance-cache and Cholesky-buffer preset.
    /// @return Allocated FitBuffers, or GprError if n == 0 or size calculation overflows.
    /// @retval GprErrorCode::EmptyInput When n == 0.
    /// @retval GprErrorCode::SizeOverflow When n * n overflows std::size_t.
        std::expected<FitBuffers, GprError> FitBuffers::create(std::size_t n, FitPolicy policy)
    {
        return create(n, policy.distance_cache, policy.cholesky_buffer);
    }

    /// @brief Returns a mutable normal lower RFP view of the W buffer (dedicated w_matrix or k_matrix).
    /// @details Returns w_matrix under CholeskyBuffer::Retain and aliases core.k_mut() under Reuse.
    /// @return Mutable normal lower RFP view of W.
    RfpMut<float> FitBuffers::w_mut() noexcept
    {
        if (buffer_policy == CholeskyBuffer::Retain)
        {
            return {w_matrix.data(), core.order_};
        }
        return core.k_mut();
    }

    /// @brief Returns an immutable normal lower RFP view of the W buffer.
    /// @details Returns w_matrix under CholeskyBuffer::Retain and aliases core.k_ref() under Reuse.
    /// @return Immutable normal lower RFP view of W.
    RfpRef<float> FitBuffers::w_ref() const noexcept
    {
        if (buffer_policy == CholeskyBuffer::Retain)
        {
            return {w_matrix.data(), core.order_};
        }
        return core.k_ref();
    }

    /// @brief Grows the query workspace to accommodate n training points, m queries, d features, and nested depth.
    /// @details Validates all element counts before growing any buffer, then resizes each vector only when its
    /// current size is insufficient so warmed queries of equal or smaller size perform zero allocations.
    /// @param[in] n Training sample count.
    /// @param[in] m Query point count.
    /// @param[in] d Feature dimension count.
    /// @param[in] nested_depth Kernel tree nested buffer depth.
    /// @return Empty expected on success, or GprError on empty extents or size overflow.
    /// @retval GprErrorCode::EmptyInput When n == 0, m == 0, or d == 0.
    /// @retval GprErrorCode::SizeOverflow When m * d, n * m, or (nested_depth + 1) * m overflows std::size_t.
        std::expected<void, GprError> QueryWorkspace::ensure(
        std::size_t n, std::size_t m, std::size_t d, std::size_t nested_depth
    )
    {
        if (n == 0U || m == 0U || d == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        // Validate all query buffer element counts before growing any workspace storage.
        auto md = checked_mul(m, d);
        if (!md.has_value())
        {
            return std::unexpected(std::move(md).error());
        }
        auto nm = checked_mul(n, m);
        if (!nm.has_value())
        {
            return std::unexpected(std::move(nm).error());
        }
        auto diag_scratch_len = checked_mul(nested_depth + 1U, m);
        if (!diag_scratch_len.has_value())
        {
            return std::unexpected(std::move(diag_scratch_len).error());
        }

        constexpr bool needs_reeval_f64 = true;
        const std::size_t block_cols = std::min(m, refinement_column_block);
        std::size_t block_xd_len = 0U;
        std::size_t block_nm_len = 0U;
        if constexpr (needs_reeval_f64)
        {
            auto bxd = checked_mul(block_cols, d);
            if (!bxd.has_value())
            {
                return std::unexpected(std::move(bxd).error());
            }
            auto bnm = checked_mul(n, block_cols);
            if (!bnm.has_value())
            {
                return std::unexpected(std::move(bnm).error());
            }
            block_xd_len = *bxd;
            block_nm_len = *bnm;
        }

        // Grow monotonically so subsequent queries of equal or smaller size avoid heap allocations.
        if (query_xs.size() < *md)
        {
            query_xs.resize(*md);
        }
        if (query_x.size() < *md)
        {
            query_x.resize(*md);
        }
        if (query_k_star.size() < *nm)
        {
            query_k_star.resize(*nm);
        }
        if (query_scratch.size() < *nm)
        {
            query_scratch.resize(*nm);
        }
        if (query_kss.size() < m)
        {
            query_kss.resize(m);
        }
        if (query_diag_scratch.size() < *diag_scratch_len)
        {
            query_diag_scratch.resize(*diag_scratch_len);
        }
        if (query_nested.depth() < nested_depth || query_nested.rows() < n || query_nested.cols() < m)
        {
            query_nested.resize(nested_depth, n, m);
        }
        if constexpr (needs_reeval_f64)
        {
            if (query_x_block_f64.size() < block_xd_len)
            {
                query_x_block_f64.resize(block_xd_len);
            }
            if (query_k_block_f64.size() < block_nm_len)
            {
                query_k_block_f64.resize(block_nm_len);
            }
            if (query_scratch_block_f64.size() < block_nm_len)
            {
                query_scratch_block_f64.resize(block_nm_len);
            }
            if (query_nested_f64.depth() < nested_depth || query_nested_f64.rows() < n
                || query_nested_f64.cols() < block_cols)
            {
                query_nested_f64.resize(
                    std::max(query_nested_f64.depth(), nested_depth), std::max(query_nested_f64.rows(), n),
                    std::max(query_nested_f64.cols(), block_cols)
                );
            }
            if (query_kss_f64.size() < m)
            {
                query_kss_f64.resize(m);
            }
            if (query_diag_scratch_f64.size() < *diag_scratch_len)
            {
                query_diag_scratch_f64.resize(*diag_scratch_len);
            }
        }
        train_n = n;
        query_m = m;
        dims = d;
        return {};
    }





}  // namespace cxxgpr
