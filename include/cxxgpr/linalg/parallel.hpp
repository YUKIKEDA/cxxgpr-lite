// SPDX-License-Identifier: Apache-2.0
/// @file parallel.hpp
/// @brief Area-balanced lower-triangular OpenMP partitioning and deterministic column reductions.
/// @details Provides triangular column partitioning helpers and zero-allocation parallel dispatch primitives whose
/// reductions remain bit-identical across thread counts.

#pragma once

#include "cxxgpr/core/error.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>

/// @brief Dense and factorized linear algebra primitives for cxxgpr.
namespace cxxgpr::linalg
{

    /// @brief Returns the count of lower-triangular entries (including diagonal) in columns [0, col) of an n x n
    /// matrix.
    /// @details Computes col * n - col * (col - 1) / 2 with col clamped to n.
    /// @param[in] n Matrix order (number of rows and columns).
    /// @param[in] col Exclusive ending column index.
    /// @return Number of lower-triangular entries covered by columns [0, min(col, n)).
    [[nodiscard]] std::size_t lower_area(std::size_t n, std::size_t col) noexcept;

    /// @brief Returns the starting column index of an area-balanced partition block in an n x n lower triangle.
    /// @details Searches for the column boundary whose cumulative lower-triangular area is closest to block_idx /
    /// n_blocks of the total triangle area.
    /// @param[in] n Matrix order (number of rows and columns).
    /// @param[in] block_idx Zero-based block index in [0, n_blocks].
    /// @param[in] n_blocks Total number of partition blocks (clamped to at least 1).
    /// @return Starting column index in [0, n].
    [[nodiscard]] std::size_t lower_block_start(std::size_t n, std::size_t block_idx, std::size_t n_blocks) noexcept;

    /// @brief Returns the maximum number of OpenMP threads available for execution.
    /// @details Queries omp_get_max_threads() when OpenMP is enabled and returns 1 otherwise.
    /// @return Positive thread count (always at least 1).
    [[nodiscard]] std::size_t openmp_max_threads() noexcept;

    /// @brief Executes fn(col_begin, col_end, ctx) across area-balanced column blocks covering [0, n).
    /// @details Partitioning balances lower-triangular work across threads while keeping each column exclusive to one
    /// block; passing num_threads == 0 selects openmp_max_threads().
    /// @param[in] n Matrix order specifying column range [0, n).
    /// @param[in] num_threads Requested thread count, or 0 to query openmp_max_threads().
    /// @param[in] fn Callback invoked once per non-empty column block [col_begin, col_end).
    /// @param[in,out] ctx Opaque context pointer forwarded unchanged to fn.
    void parallel_for_lower_blocks_raw(
        std::size_t n,
        std::size_t num_threads,
        void (*fn)(std::size_t col_begin, std::size_t col_end, void* ctx),
        void* ctx
    );

    /// @brief Executes fn(col_begin, col_end) across area-balanced column blocks covering [0, n).
    /// @details Forwards the callable through a stateless trampoline pointer to parallel_for_lower_blocks_raw with zero
    /// heap allocations.
    /// @tparam Fn Callable type invocable as fn(std::size_t col_begin, std::size_t col_end).
    /// @param[in] n Matrix order specifying column range [0, n).
    /// @param[in] num_threads Requested thread count, or 0 to query openmp_max_threads().
    /// @param[in] fn Callable invoked once per non-empty column block [col_begin, col_end).
    template <typename Fn> void parallel_for_lower_blocks(std::size_t n, std::size_t num_threads, Fn&& fn)
    {
        // Forward Fn by raw pointer through a captureless lambda to avoid std::function heap allocations.
        auto* fn_ptr = std::addressof(fn);
        using FnPtr = decltype(fn_ptr);
        parallel_for_lower_blocks_raw(n, num_threads, [](std::size_t col_begin, std::size_t col_end, void* ctx) {
            (*static_cast<FnPtr>(ctx))(col_begin, col_end);
        }, fn_ptr);
    }

}  // namespace cxxgpr::linalg
