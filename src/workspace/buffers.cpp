// SPDX-License-Identifier: Apache-2.0
/// @file buffers.cpp
/// @brief Implementations and explicit instantiations for Exact GPR workspace buffers.
/// @details Implements checked capacity sizing, view accessors, and lazy buffer initialization for
/// WorkspaceCore, FitBuffers, and QueryWorkspace.

#include "cxxgpr/workspace/buffers.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/precision/refine.hpp"

#include <algorithm>
#include <utility>

namespace cxxgpr
{

    /// @brief Allocates core buffers sized for n training points.
    /// @details Validates n > 0 and checks rfp_size(n) overflow before zero-initializing k_matrix, exp_buf,
    /// and rhs.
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

        // Pre-allocate primary RFP and length-n solve buffers.
        WorkspaceCore core;
        core.order_ = n;
        core.k_matrix.assign(*rfp_n, Storage{0});
        core.exp_buf.assign(*rfp_n, Storage{0});
        core.rhs.assign(n, Storage{0});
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

    /// @brief Allocates training buffers for n points, optionally enabling the distance cache.
    /// @details Creates WorkspaceCore and optionally constructs DistanceCache when enable_distance_cache is true.
    /// @param[in] n Training sample count.
    /// @param[in] enable_distance_cache True to construct an optional DistanceCache for repeated evaluations.
    /// @return Allocated FitBuffers, or GprError if n == 0 or size calculation overflows.
    /// @retval GprErrorCode::EmptyInput When n == 0.
    /// @retval GprErrorCode::SizeOverflow When rfp_size(n) overflows std::size_t.
    std::expected<FitBuffers, GprError> FitBuffers::create(std::size_t n, bool enable_distance_cache)
    {
        auto core = WorkspaceCore::create(n);
        if (!core.has_value())
        {
            return std::unexpected(std::move(core).error());
        }

        FitBuffers out;
        out.core = std::move(*core);
        // Construct the optional DistanceCache lazily; actual distance matrices are filled on first fit.
        if (enable_distance_cache)
        {
            out.dist.emplace();
        }
        return out;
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

        const std::size_t block_cols = std::min(m, refinement_column_block);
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
        const std::size_t block_xd_len = *bxd;
        const std::size_t block_nm_len = *bnm;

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
        train_n = n;
        query_m = m;
        dims = d;
        return {};
    }





}  // namespace cxxgpr
