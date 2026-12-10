// SPDX-License-Identifier: Apache-2.0
/// @file buffers.hpp
/// @brief Pre-allocated training and query-time workspace buffers for Exact GPR.
/// @details Declares WorkspaceCore, FitBuffers, and QueryWorkspace so marginal
/// likelihood and posterior prediction routines execute with zero heap allocations inside
/// optimization and query hot paths.
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

/// @brief Root namespace of the cxxgpr Gaussian Process Regression library.
namespace cxxgpr
{

    /// @brief Reusable core training buffers shared across marginal likelihood evaluations.
    /// @details Owns k_matrix, exp_buf, Cholesky solve rhs/alpha, parameter rollback
    /// buffer, and tree evaluation buffers.
    struct WorkspaceCore
    {
        /// @brief Storage scalar type for Cholesky factors and kernel matrices.
        using Storage = float;

        /// @brief Allocates core buffers sized for n training points.
        /// @details Validates n > 0 and checks rfp_size(n) against std::size_t overflow before allocating k_matrix,
        /// exp_buf, and rhs.
        /// @param[in] n Training sample count (matrix order).
        /// @return Allocated WorkspaceCore, or GprError if n == 0 or rfp_size(n) overflows.
        /// @retval GprErrorCode::EmptyInput When n == 0.
        /// @retval GprErrorCode::SizeOverflow When rfp_size(n) overflows std::size_t.
        [[nodiscard]] static std::expected<WorkspaceCore, GprError> create(std::size_t n);

        /// @brief Returns the training sample count n this workspace was allocated for.
        /// @details Zero for default-constructed uninitialized instances.
        /// @return Training order n.
        [[nodiscard]] std::size_t order() const noexcept { return order_; }

        /// @brief Returns a mutable normal lower RFP view of k_matrix.
        /// @details Addresses the system matrix A = K + sigma_n^2 I or its lower Cholesky factor L.
        /// @return Mutable normal lower RFP view of k_matrix.
        [[nodiscard]] RfpMut<Storage> k_mut() noexcept;
        /// @brief Returns an immutable normal lower RFP view of k_matrix.
        /// @details Addresses the factored lower Cholesky triangle L after factor_and_mll().
        /// @return Immutable normal lower RFP view of k_matrix.
        [[nodiscard]] RfpRef<Storage> k_ref() const noexcept;
        /// @brief Returns a mutable normal lower RFP view of exp_buf.
        /// @details Used as kernel evaluation scratch, Cholesky jitter backup, and derivative/inverse scratch.
        /// @return Mutable normal lower RFP view of exp_buf.
        [[nodiscard]] RfpMut<Storage> exp_mut() noexcept;
        /// @brief Training order n.
        std::size_t order_ = 0;
        /// @brief System matrix A = K + sigma_n^2 I, then lower Cholesky factor L (packed in normal lower RFP).
        std::vector<Storage> k_matrix;
        /// @brief Reusable RFP scratch for kernel evaluation, Cholesky jitter backup, and solves.
        std::vector<Storage> exp_buf;
        /// @brief Right-hand side y then Cholesky solution alpha (length n).
        std::vector<Storage> rhs;
        /// @brief Scratch parameter vector for rollback on failed factorizations.
        std::vector<double> theta;
        /// @brief Pre-allocated nested intermediate buffers for tree evaluation.
        NestedBuffers<Storage> nested;
    };

    /// @brief Training buffers combining WorkspaceCore with an optional DistanceCache.
    /// @details Orchestrates memory/speed tradeoffs across training distance caching.
    struct FitBuffers
    {
        /// @brief Storage scalar type.
        using Storage = float;

        /// @brief Allocates training buffers for n points, optionally enabling the distance cache.
        /// @details Allocates WorkspaceCore and constructs an empty DistanceCache when enable_distance_cache is true.
        /// @param[in] n Training sample count.
        /// @param[in] enable_distance_cache True to allocate an optional DistanceCache for repeated evaluations.
        /// @return Allocated FitBuffers, or GprError if n == 0 or size calculation overflows.
        /// @retval GprErrorCode::EmptyInput When n == 0.
        /// @retval GprErrorCode::SizeOverflow When rfp_size(n) overflows std::size_t.
        [[nodiscard]] static std::expected<FitBuffers, GprError> create(
            std::size_t n,
            bool enable_distance_cache = true
        );

        /// @brief Core factorization and evaluation scratch buffers.
        WorkspaceCore core;
        /// @brief Optional training distance cache (populated during repeated optimization evaluations).
        std::optional<DistanceCache<Storage>> dist;
    };

    /// @brief Reusable query-time prediction workspace owned by fitted models.
    /// @details Grows monotonically to hold query features, cross-covariance K_*, triangular solve V,
    /// prior diagonals k_**, and nested kernel scratch so repeated predictions allocate nothing once warmed.
    struct QueryWorkspace
    {
        /// @brief Storage scalar type.
        using Storage = float;

        /// @brief Ensures buffers can accommodate n training points, m queries, d features, and depth.
        /// @details Checks dimension multiplication bounds first and resizes vectors only when current sizes
        /// are smaller than required, preserving existing heap capacity across matching or smaller queries.
        /// @param[in] n Training sample count.
        /// @param[in] m Query point count.
        /// @param[in] d Feature dimension count.
        /// @param[in] nested_depth Kernel tree nested buffer depth.
        /// @return Empty expected on success, or GprError on empty extents or size overflow.
        /// @retval GprErrorCode::EmptyInput When n == 0, m == 0, or d == 0.
        /// @retval GprErrorCode::SizeOverflow When m * d, n * m, or (nested_depth + 1) * m overflows std::size_t.
        [[nodiscard]] std::expected<void, GprError> ensure(
            std::size_t n, std::size_t m, std::size_t d, std::size_t nested_depth
        );

        /// @brief Transformed query features in double precision (m x d, column-major).
        std::vector<double> query_xs;
        /// @brief Query features cast to Storage scalar (m x d, column-major).
        std::vector<Storage> query_x;
        /// @brief Cross-covariance k(X, X*) then L^-1 K_* (n x m, column-major).
        std::vector<Storage> query_k_star;
        /// @brief Scratch for cross-covariance tree evaluation (n x m, column-major).
        std::vector<Storage> query_scratch;
        /// @brief Nested intermediate buffers for cross-covariance evaluation.
        NestedBuffers<Storage> query_nested;
        /// @brief Prior diagonal k(x*_j, x*_j) for each query point (length m).
        std::vector<Storage> query_kss;
        /// @brief Scratch for zero-allocation diagonal tree evaluation (length >= (nested_depth + 1) * m).
        std::vector<Storage> query_diag_scratch;
        /// @brief Reusable double query coordinate block (min(m, 32) x d) for double-precision cross-kernel predictions.
        std::vector<double> query_x_block_f64;
        /// @brief Reusable double cross-covariance block (n x min(m, 32)) for double-precision cross-kernel predictions.
        std::vector<double> query_k_block_f64;
        /// @brief Reusable double cross-evaluation scratch block (n x min(m, 32)) for double-precision cross-kernel predictions.
        std::vector<double> query_scratch_block_f64;
        /// @brief Reusable double nested tree buffers (depth x n x min(m, 32)) for double-precision cross-kernel predictions.
        NestedBuffers<double> query_nested_f64;
        /// @brief Reusable double prior diagonal k(x*_j, x*_j) buffer (length m) when retaining an f64 factor.
        std::vector<double> query_kss_f64;
        /// @brief Reusable double diagonal scratch ((nested_depth + 1) * m) when retaining an f64 factor.
        std::vector<double> query_diag_scratch_f64;
        /// @brief Current training point capacity n.
        std::size_t train_n = 0;
        /// @brief Current query point capacity m.
        std::size_t query_m = 0;
        /// @brief Current feature dimension capacity d.
        std::size_t dims = 0;
    };





}  // namespace cxxgpr
