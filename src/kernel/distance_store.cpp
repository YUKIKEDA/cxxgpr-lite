// SPDX-License-Identifier: Apache-2.0
/// @file distance_store.cpp
/// @brief CheckedDistanceStore, single-pass distance validation/tidy repair, packing, and double promotion.

#include "kernel/distance_internal.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <atomic>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_simd.hpp"
#include "kernel/distance_desc.hpp"

namespace cxxgpr
{
    /// @brief Constructs a `CheckedDistanceStore<T>` from its validated internal state.
    /// @details Internal constructor called by `DistanceStoreBuilder::build`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] impl Reference-counted pointer to validated distance store state.
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>::CheckedDistanceStore(std::shared_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief Destroys the `CheckedDistanceStore<T>` and releases its shared internal reference.
    /// @details Defined out-of-line where `CheckedDistanceStore<T>::Impl` is complete.
    /// @tparam T Storage floating-point scalar type.
    template <KernelScalarConcept T> CheckedDistanceStore<T>::~CheckedDistanceStore() = default;

    /// @brief Move-constructs a `CheckedDistanceStore<T>`, transferring the shared store pointer.
    /// @details Defined out-of-line where `CheckedDistanceStore<T>::Impl` is complete so the defaulted move can
    /// destroy and relocate the handle.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Store instance to move from.
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>::CheckedDistanceStore(CheckedDistanceStore&& other) noexcept = default;

    /// @brief Move-assigns a `CheckedDistanceStore<T>`, transferring the shared store pointer.
    /// @details Defined out-of-line where `CheckedDistanceStore<T>::Impl` is complete.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Store instance to move from.
    /// @return Reference to this store.
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>& CheckedDistanceStore<T>::operator=(CheckedDistanceStore&& other) noexcept = default;

    /// @brief Copy-constructs a `CheckedDistanceStore<T>`, sharing the immutable validated tables in $O(1)$ time.
    /// @details Defined out-of-line where `CheckedDistanceStore<T>::Impl` is complete.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Store instance to copy from.
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>::CheckedDistanceStore(const CheckedDistanceStore& other) noexcept = default;

    /// @brief Copy-assigns a `CheckedDistanceStore<T>`, sharing the immutable validated tables in $O(1)$ time.
    /// @details Defined out-of-line where `CheckedDistanceStore<T>::Impl` is complete.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Store instance to copy from.
    /// @return Reference to this store.
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>& CheckedDistanceStore<T>::operator=(const CheckedDistanceStore& other) noexcept = default;

    /// @brief Returns the row count of each stored squared-distance block.
    /// @details Equals training point count for square stores or first point set size for cross stores,
    /// or `0` for moved-from stores.
    /// @tparam T Storage floating-point scalar type.
    /// @return Row count `n_rows`.
    template <KernelScalarConcept T> std::size_t CheckedDistanceStore<T>::rows() const noexcept
    {
        return impl_ ? impl_->n_rows : 0U;
    }

    /// @brief Returns the column count of each stored squared-distance block.
    /// @details Equals training point count for square stores or query point set size for cross stores,
    /// or `0` for moved-from stores.
    /// @tparam T Storage floating-point scalar type.
    /// @return Column count `n_cols`.
    template <KernelScalarConcept T> std::size_t CheckedDistanceStore<T>::cols() const noexcept
    {
        return impl_ ? impl_->n_cols : 0U;
    }

    /// @brief Returns true if this store holds square training distance blocks.
    /// @details Distinguishes `prepare_square` outputs from rectangular `prepare_cross` outputs; returns false when
    /// moved-from.
    /// @tparam T Storage floating-point scalar type.
    /// @return True when square training store, false when rectangular cross store or moved-from.
    template <KernelScalarConcept T> bool CheckedDistanceStore<T>::is_square() const noexcept
    {
        return impl_ && impl_->square;
    }

    // --- CompiledDistanceKernel<T>::Impl ---

    /// @brief PIMPL state for a compiled mixed supplied-distance and coordinate kernel.
    /// @details Stores flattened additive and multiplicative AST nodes, parameter bindings, distance slot descriptors,
    /// and cached ARD lengthscales to support zero-allocation evaluation, gradients, and Hessians.
    /// @tparam T Scalar type (@c double or @c float).


    namespace
    {
        /// @brief Tile dimension (rows and columns per block) used during pairwise symmetry validation.
        constexpr std::size_t k_pair_tile = 64U;

        /// @brief Narrows finite @c double value @p val to @p T and reports overflow with coordinates on failure.
        /// @tparam T Target storage scalar type (@c double or @c float).
        /// @param[in] val Repaired non-negative squared distance value to cast.
        /// @param[in] slot Optional packed slot index for diagnostic error context.
        /// @param[in] dim Optional ARD dimension index for diagnostic error context.
        /// @param[in] row Matrix row index where @p val resides.
        /// @param[in] col Matrix column index where @p val resides.
        /// @return Cast value of type @p T on success, or @c GprError::invalid_distance on non-finite overflow.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<T, GprError> checked_cast(
            double val,
            std::optional<std::size_t> slot,
            std::optional<std::size_t> dim,
            std::size_t row,
            std::size_t col
        )
        {
            const auto cast = static_cast<T>(val);
            if (!std::isfinite(cast))
            {
                return std::unexpected(
                    GprError::invalid_distance(slot, dim, std::pair{row, col}, "value overflows storage scalar range")
                );
            }
            return cast;
        }

        /// @brief Checks finiteness and computes the maximum magnitude of `src` in parallel across columns.
        /// @tparam SrcT Source scalar type (@c double or @c float).
        /// @param[in] src Column-major matrix view.
        /// @param[out] out_max_abs Maximum `std::abs` across all entries when all entries are finite.
        /// @return `true` when every entry is finite, `false` otherwise.
        template <typename SrcT>
        [[nodiscard]] bool scan_max_abs_and_finite(MatrixRef<SrcT> src, double& out_max_abs) noexcept
        {
            const std::size_t n_rows = src.rows();
            const std::size_t n_cols = src.cols();
            double max_abs = 0.0;

            if ((n_rows * n_cols) >= 65536U)
            {
#ifdef _OPENMP
                const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
                std::atomic<bool> finite_failed{false};
#    pragma omp parallel shared(src, max_abs, finite_failed, n_rows, cols_s)
                {
                    double local_max = 0.0;
#    pragma omp for schedule(static)
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        if (finite_failed.load(std::memory_order_relaxed))
                        {
                            continue;
                        }
                        const auto col = static_cast<std::size_t>(col_s);
                        const SrcT* const col_ptr = &src(0U, col);
                        if (!detail::all_finite_simd(col_ptr, n_rows))
                        {
                            finite_failed.store(true, std::memory_order_relaxed);
                            continue;
                        }
                        for (std::size_t row = 0U; row < n_rows; ++row)
                        {
                            local_max = std::max(local_max, static_cast<double>(std::abs(col_ptr[row])));
                        }
                    }
#    pragma omp critical
                    {
                        max_abs = std::max(max_abs, local_max);
                    }
                }
                if (finite_failed.load(std::memory_order_relaxed))
                {
                    return false;
                }
#else
                for (std::size_t col = 0U; col < n_cols; ++col)
                {
                    const SrcT* const col_ptr = &src(0U, col);
                    if (!detail::all_finite_simd(col_ptr, n_rows))
                    {
                        return false;
                    }
                    for (std::size_t row = 0U; row < n_rows; ++row)
                    {
                        max_abs = std::max(max_abs, static_cast<double>(std::abs(col_ptr[row])));
                    }
                }
#endif
                out_max_abs = max_abs;
                return true;
            }

            for (std::size_t col = 0U; col < n_cols; ++col)
            {
                const SrcT* const col_ptr = &src(0U, col);
                if (!detail::all_finite_simd(col_ptr, n_rows))
                {
                    return false;
                }
                for (std::size_t row = 0U; row < n_rows; ++row)
                {
                    max_abs = std::max(max_abs, static_cast<double>(std::abs(col_ptr[row])));
                }
            }
            out_max_abs = max_abs;
            return true;
        }

        /// @brief Sequentially determines the canonical first `GprError` for a failing square distance matrix.
        /// @details Preserves deterministic error-priority ordering (`non-finite` > `negative` > `nonzero diagonal` >
        /// `asymmetry` > `overflow`) across arbitrary thread counts.
        /// @tparam SrcT Source input scalar type (`double` or `float`).
        /// @tparam DstT Target storage scalar type (`double` or `float`).
        /// @param[in] src Input square squared-distance matrix view.
        /// @param[in] tidy_tol Optional relative tolerance enabling small negative/diagonal/asymmetry repair.
        /// @param[in] slot_idx Packed slot index for error diagnostics.
        /// @param[in] dim_idx Optional ARD dimension index for error diagnostics.
        /// @return Canonical `GprError` identifying the first failing entry.
        /// @brief Computes and validates scaled tidy tolerance `*tidy_tol * max_abs`, rejecting double overflow.
        /// @param[in] tidy_tol Optional relative tidy tolerance.
        /// @param[in] max_abs Finite maximum absolute distance entry in the block.
        /// @param[in] slot_idx Packed slot index for error diagnostics.
        /// @param[in] dim_idx Optional ARD dimension index for error diagnostics.
        /// @return Scaled absolute tolerance (or `0.0` when untidied), or `InvalidDistance` on overflow.
        [[nodiscard]] std::expected<double, GprError> compute_tidy_tol(
            std::optional<double> tidy_tol,
            double max_abs,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx
        )
        {
            if (!tidy_tol.has_value())
            {
                return 0.0;
            }
            const double tol = *tidy_tol * max_abs;
            if (!std::isfinite(tol))
            {
                return std::unexpected(
                    GprError::invalid_distance(slot_idx, dim_idx, std::pair{0U, 0U}, "tidy tolerance overflow")
                );
            }
            return tol;
        }

        /// @brief Symmetrizes two nearly equal finite distance entries without intermediate `(b - a)` overflow.
        /// @param[in] a Lower-triangle entry `(i, j)`.
        /// @param[in] b Upper-triangle entry `(j, i)`.
        /// @return Non-negative midpoint clamped at `0.0`.
        [[nodiscard]] double safe_tidy_mean(double a, double b) noexcept
        {
            const double mean = (a == b) ? a : ((a * 0.5) + (b * 0.5));
            return std::max(0.0, mean);
        }

        /// @brief Sequentially determines the canonical first `GprError` for a failing square distance matrix.
        /// @tparam SrcT Source input scalar type (`double` or `float`).
        /// @tparam DstT Target storage scalar type (`double` or `float`).
        /// @param[in] src Input square squared-distance matrix view.
        /// @param[in] tidy_tol Optional relative tolerance enabling small negative/diagonal/asymmetry repair.
        /// @param[in] slot_idx Packed slot index for error diagnostics.
        /// @param[in] dim_idx Optional ARD dimension index for error diagnostics.
        /// @return Canonical `GprError` identifying the first failing entry.
        /// @brief Scans @p src for non-finite entries and computes the effective tidy tolerance.
        template <typename SrcT>
        [[nodiscard]] std::expected<double, GprError> diagnose_finiteness_and_tol(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx
        )
        {
            const std::size_t n_rows = src.rows();
            const std::size_t n_cols = src.cols();
            double max_abs = 0.0;
            for (std::size_t col = 0U; col < n_cols; ++col)
            {
                for (std::size_t row = 0U; row < n_rows; ++row)
                {
                    const auto v = static_cast<double>(src(row, col));
                    if (!std::isfinite(v))
                    {
                        return std::unexpected(
                            GprError::invalid_distance(slot_idx, dim_idx, std::pair{row, col}, "distance is not finite")
                        );
                    }
                    max_abs = std::max(std::abs(v), max_abs);
                }
            }
            return compute_tidy_tol(tidy_tol, max_abs, slot_idx, dim_idx);
        }

        /// @brief Scans lower-triangle off-diagonal pairs in tiled order, returning the first error if any.
        template <typename Fn>
        [[nodiscard]] std::optional<GprError> find_tiled_pair_error(std::size_t n, Fn&& check_pair)
        {
            for (std::size_t j0 = 0U; j0 < n; j0 += k_pair_tile)
            {
                const std::size_t j1 = std::min(j0 + k_pair_tile, n);
                for (std::size_t i0 = j0; i0 < n; i0 += k_pair_tile)
                {
                    const std::size_t i1 = std::min(i0 + k_pair_tile, n);
                    for (std::size_t j = j0; j < j1; ++j)
                    {
                        for (std::size_t i = std::max(i0, j + 1U); i < i1; ++i)
                        {
                            if (auto err = check_pair(i, j); err.has_value())
                            {
                                return err;
                            }
                        }
                    }
                }
            }
            return std::nullopt;
        }

        /// @brief Sequentially determines the canonical first `GprError` for a failing distance block (square or rect).
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] GprError diagnose_block_error(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool is_square
        )
        {
            const auto tol_exp = diagnose_finiteness_and_tol<SrcT>(src, tidy_tol, slot_idx, dim_idx);
            if (!tol_exp.has_value())
            {
                return tol_exp.error();
            }
            const double tol = *tol_exp;
            const bool has_tidy = tidy_tol.has_value();

            if (!is_square)
            {
                const std::size_t n_rows = src.rows();
                const std::size_t n_cols = src.cols();
                for (std::size_t col = 0U; col < n_cols; ++col)
                {
                    for (std::size_t row = 0U; row < n_rows; ++row)
                    {
                        const auto v = static_cast<double>(src(row, col));
                        if (!has_tidy && v < 0.0)
                        {
                            return GprError::invalid_distance(
                                slot_idx, dim_idx, std::pair{row, col}, "distance is negative"
                            );
                        }
                        if (has_tidy && v < -tol)
                        {
                            return GprError::invalid_distance(
                                slot_idx, dim_idx, std::pair{row, col}, "negative distance exceeds tidy tolerance"
                            );
                        }
                        if (auto cast = checked_cast<DstT>(std::max(0.0, v), slot_idx, dim_idx, row, col);
                            !cast.has_value())
                        {
                            return std::move(cast).error();
                        }
                    }
                }
                return GprError::invalid_distance(slot_idx, dim_idx, std::pair{0U, 0U}, "invalid squared distance");
            }

            const std::size_t n = src.rows();
            if (!has_tidy)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    const auto diag = static_cast<double>(src(col, col));
                    if (diag < 0.0)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{col, col}, "distance is negative"
                        );
                    }
                    if (diag != 0.0)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{col, col}, "diagonal must be zero"
                        );
                    }
                }
                if (auto err = find_tiled_pair_error(
                        n,
                        [&](std::size_t i, std::size_t j) -> std::optional<GprError>
                        {
                            const auto a = static_cast<double>(src(i, j));
                            const auto b = static_cast<double>(src(j, i));
                            if (a < 0.0)
                            {
                                return GprError::invalid_distance(
                                    slot_idx, dim_idx, std::pair{i, j}, "distance is negative"
                                );
                            }
                            if (b < 0.0)
                            {
                                return GprError::invalid_distance(
                                    slot_idx, dim_idx, std::pair{j, i}, "distance is negative"
                                );
                            }
                            if (a != b)
                            {
                                return GprError::invalid_distance(
                                    slot_idx, dim_idx, std::pair{i, j}, "square distance matrix is not symmetric"
                                );
                            }
                            return std::nullopt;
                        }
                    );
                    err.has_value())
                {
                    return std::move(*err);
                }
            }
            else
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    for (std::size_t row = 0U; row < n; ++row)
                    {
                        if (static_cast<double>(src(row, col)) < -tol)
                        {
                            return GprError::invalid_distance(
                                slot_idx, dim_idx, std::pair{row, col}, "negative distance exceeds tidy tolerance"
                            );
                        }
                    }
                    if (std::abs(static_cast<double>(src(col, col))) > tol)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{col, col}, "nonzero diagonal exceeds tidy tolerance"
                        );
                    }
                }
                if (auto err = find_tiled_pair_error(
                        n,
                        [&](std::size_t i, std::size_t j) -> std::optional<GprError>
                        {
                            const auto a = static_cast<double>(src(i, j));
                            const auto b = static_cast<double>(src(j, i));
                            if (std::abs(a - b) > tol)
                            {
                                return GprError::invalid_distance(
                                    slot_idx, dim_idx, std::pair{i, j}, "asymmetry exceeds tidy tolerance"
                                );
                            }
                            return std::nullopt;
                        }
                    );
                    err.has_value())
                {
                    return std::move(*err);
                }
            }
            for (std::size_t j = 0U; j < n; ++j)
            {
                for (std::size_t i = j + 1U; i < n; ++i)
                {
                    const double repaired =
                        safe_tidy_mean(static_cast<double>(src(i, j)), static_cast<double>(src(j, i)));
                    if (auto cast = checked_cast<DstT>(repaired, slot_idx, dim_idx, i, j); !cast.has_value())
                    {
                        return std::move(cast).error();
                    }
                }
            }
            return GprError::invalid_distance(slot_idx, dim_idx, std::pair{0U, 0U}, "invalid squared distance");
        }

        /// @brief Computes tidy tolerance from @p src when @p tidy_tol is engaged, returning 0.0 otherwise.
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<double, GprError> prepare_tidy_tol(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool is_square
        )
        {
            if (!tidy_tol.has_value())
            {
                return 0.0;
            }
            double max_abs = 0.0;
            if (!scan_max_abs_and_finite<SrcT>(src, max_abs))
            {
                return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, is_square));
            }
            return compute_tidy_tol(tidy_tol, max_abs, slot_idx, dim_idx);
        }

        /// @brief Validates a square squared-distance block and optionally writes it (packed or dense) into @p dst.
        /// @details Uses fused SIMD/OpenMP validation and tile blocking, supports skipping value scans under
        /// @c assume_valid, and omits destination writes when zero-copy borrowing is active.
        /// @tparam SrcT Source input scalar type (@c double or @c float).
        /// @tparam DstT Target storage scalar type (@c double or @c float).
        /// @param[in] src Input square squared-distance matrix view.
        /// @param[in] tidy_tol Optional relative tolerance enabling small negative/diagonal/asymmetry repair.
        /// @param[in] slot_idx Packed slot index for error diagnostics.
        /// @param[in] dim_idx Optional ARD dimension index for error diagnostics.
        /// @param[in] pack_lower If @c true, append packed lower triangle; otherwise resize and mirror full @c n x n.
        /// @param[in] skip_value_checks If @c true, omit element validation scans (`assume_valid`).
        /// @param[in,out] dst Destination packed lower-triangular storage vector.
        /// @return Empty expected value on success, or @c GprError describing the invalid entry or overflow.
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<void, GprError> validate_and_pack_square_block(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool skip_value_checks,
            std::vector<DstT>& dst
        )
        {
            const std::size_t n = src.rows();
            const auto per_dim_exp = packed_len(n);
            if (!per_dim_exp.has_value())
            {
                return std::unexpected(std::move(per_dim_exp).error());
            }
            const std::size_t base_offset = dst.size();
            dst.resize(base_offset + *per_dim_exp);

            if (skip_value_checks)
            {
                auto copy_cols = [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t j = col_begin; j < col_end; ++j)
                    {
                        const std::size_t diag_p = base_offset + detail::packed_lower_index(n, j, j);
                        dst[diag_p] = DstT{0};
                        for (std::size_t i = j + 1U; i < n; ++i)
                        {
                            dst[diag_p + (i - j)] = static_cast<DstT>(src(i, j));
                        }
                    }
                };
                if (n >= 128U)
                {
                    linalg::parallel_for_lower_blocks(n, 0U, copy_cols);
                }
                else
                {
                    copy_cols(0U, n);
                }
                return {};
            }

            const auto tol_exp = prepare_tidy_tol<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, true);
            if (!tol_exp.has_value())
            {
                return std::unexpected(tol_exp.error());
            }
            const double tol = *tol_exp;
            std::atomic<bool> failed{false};

            auto process_cols = [&](std::size_t col_begin, std::size_t col_end)
            {
                if (failed.load(std::memory_order_relaxed))
                {
                    return;
                }
                for (std::size_t j0 = col_begin; j0 < col_end; j0 += k_pair_tile)
                {
                    const std::size_t j1 = std::min(j0 + k_pair_tile, col_end);
                    for (std::size_t j = j0; j < j1; ++j)
                    {
                        const auto diag = static_cast<double>(src(j, j));
                        const bool diag_ok =
                            tidy_tol.has_value() ? (std::abs(diag) <= tol) : (std::isfinite(diag) && diag == 0.0);
                        if (!diag_ok)
                        {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        dst[base_offset + detail::packed_lower_index(n, j, j)] = DstT{0};
                    }
                    for (std::size_t i0 = j0; i0 < n; i0 += k_pair_tile)
                    {
                        const std::size_t i1 = std::min(i0 + k_pair_tile, n);
                        for (std::size_t j = j0; j < j1; ++j)
                        {
                            const std::size_t diag_p = base_offset + detail::packed_lower_index(n, j, j);
                            for (std::size_t i = std::max(i0, j + 1U); i < i1; ++i)
                            {
                                const auto a = static_cast<double>(src(i, j));
                                const auto b = static_cast<double>(src(j, i));
                                DstT val{0};
                                if (!tidy_tol.has_value())
                                {
                                    if (!std::isfinite(a) || !std::isfinite(b) || a < 0.0 || b < 0.0 || a != b)
                                    {
                                        failed.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                    val = (a == 0.0) ? DstT{0} : static_cast<DstT>(a);
                                }
                                else
                                {
                                    if (a < -tol || b < -tol || std::abs(a - b) > tol)
                                    {
                                        failed.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                    const double repaired = safe_tidy_mean(a, b);
                                    val = (repaired == 0.0) ? DstT{0} : static_cast<DstT>(repaired);
                                }
                                if constexpr (!std::same_as<DstT, double>)
                                {
                                    if (!std::isfinite(val))
                                    {
                                        failed.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                }
                                dst[diag_p + (i - j)] = val;
                            }
                        }
                    }
                }
            };

            if (n >= 128U)
            {
                linalg::parallel_for_lower_blocks(n, 0U, process_cols);
            }
            else
            {
                process_cols(0U, n);
            }

            if (failed.load(std::memory_order_relaxed))
            {
                return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, true));
            }
            return {};
        }

        /// @brief Validates a rectangular cross squared-distance block and optionally appends entries to @p dst.
        /// @details Runs SIMD finiteness validation and OpenMP column-parallel checking/conversion (or skips
        /// element scans under @c assume_valid), omitting destination writes when zero-copy borrowing is active.
        /// @tparam SrcT Source input scalar type (@c double or @c float).
        /// @tparam DstT Target storage scalar type (@c double or @c float).
        /// @param[in] src Input rectangular squared-distance matrix view.
        /// @param[in] tidy_tol Optional relative tolerance permitting clamping of tiny negative entries.
        /// @param[in] slot_idx Packed slot index for error diagnostics.
        /// @param[in] dim_idx Optional ARD dimension index for error diagnostics.
        /// @param[in] skip_value_checks If @c true, omit element validation scans (`assume_valid`).
        /// @param[in,out] dst Destination column-major buffer.
        /// @return Empty expected value on success, or @c GprError describing invalid entries or overflow.
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<void, GprError> validate_and_copy_rect_block(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool skip_value_checks,
            std::vector<DstT>& dst
        )
        {
            const std::size_t n_rows = src.rows();
            const std::size_t n_cols = src.cols();
            const auto len_exp = column_major_len(n_rows, n_cols);
            if (!len_exp.has_value())
            {
                return std::unexpected(std::move(len_exp).error());
            }
            const std::size_t base_offset = dst.size();
            dst.resize(base_offset + *len_exp);

            if (skip_value_checks)
            {
                const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (*len_exp >= 65536U)
#endif
                for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                {
                    const auto col = static_cast<std::size_t>(col_s);
                    const SrcT* const src_col = &src(0U, col);
                    DstT* const dst_col = &dst[base_offset + (col * n_rows)];
                    for (std::size_t row = 0U; row < n_rows; ++row)
                    {
                        dst_col[row] = static_cast<DstT>(src_col[row]);
                    }
                }
                return {};
            }

            const auto tol_exp = prepare_tidy_tol<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, false);
            if (!tol_exp.has_value())
            {
                return std::unexpected(tol_exp.error());
            }
            const double tol = *tol_exp;

            std::atomic<bool> failed{false};
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (*len_exp >= 65536U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                if (failed.load(std::memory_order_relaxed))
                {
                    continue;
                }
                const auto col = static_cast<std::size_t>(col_s);
                const SrcT* const src_col = &src(0U, col);
                if (!tidy_tol.has_value() && !detail::all_finite_simd(src_col, n_rows))
                {
                    failed.store(true, std::memory_order_relaxed);
                    continue;
                }
                DstT* const dst_col = &dst[base_offset + (col * n_rows)];
                const double min_val = tidy_tol.has_value() ? -tol : 0.0;
                bool col_bad = false;
                for (std::size_t row = 0U; row < n_rows; ++row)
                {
                    const auto v = static_cast<double>(src_col[row]);
                    if (!(v >= min_val))
                    {
                        col_bad = true;
                        break;
                    }
                    const double repaired = std::max(0.0, v);
                    const DstT val = (repaired == 0.0) ? DstT{0} : static_cast<DstT>(repaired);
                    if constexpr (!std::same_as<DstT, double>)
                    {
                        if (!std::isfinite(val))
                        {
                            col_bad = true;
                            break;
                        }
                    }
                    dst_col[row] = val;
                }
                if (col_bad)
                {
                    failed.store(true, std::memory_order_relaxed);
                }
            }
            if (failed.load(std::memory_order_relaxed))
            {
                return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, false));
            }
            return {};
        }

        /// @brief Returns the slot descriptor of @p kernel carrying @p id, or nullptr for a foreign slot.
        /// @param[in] kslots Slot descriptors of the compiled kernel.
        /// @param[in] id Slot identifier supplied by the caller.
        /// @return Pointer into @p kslots, or nullptr when no slot carries @p id.
        [[nodiscard]] const SlotDescriptor* find_desc(const std::vector<SlotDescriptor>& kslots, SlotId id)
        {
            for (const auto& d : kslots)
            {
                if (d.id == id)
                {
                    return &d;
                }
            }
            return nullptr;
        }

    }  // namespace

    /// @brief Counts how many supplied scalar and ARD entries of @p source bind slot @p id.
    /// @param[in] source Unchecked supply.
    /// @param[in] id Slot identifier.
    /// @return Number of entries binding @p id (scalar and ARD entries together).
    [[nodiscard]] std::size_t DistanceStoreBuilder::count_bindings(const DistanceSource& source, SlotId id) noexcept
    {
        std::size_t count = 0;
        for (const auto& e : source.scalars_)
        {
            count += (e.slot == id) ? 1U : 0U;
        }
        for (const auto& e : source.ards_)
        {
            count += (e.slot == id) ? 1U : 0U;
        }
        return count;
    }

    /// @brief Checks the structure of @p source against @p kernel without reading any table value.
    /// @details Applies, in this order: the @c tidy tolerance (InvalidConfig); for every scalar entry and then
    /// every ARD entry, a slot of another kernel (UnsupportedKernelOperation), a slot of the other kind
    /// (DistanceSlot NotRead) and a duplicate binding (DistanceSlot Duplicate); a missing slot (DistanceSlot
    /// Missing); a kernel without slots (UnsupportedKernelOperation); an empty table (EmptyInput); a size product
    /// that overflows (SizeOverflow); and tables of different shapes or a non-square training table
    /// (LengthMismatch). The number of per-dimension ARD tables is checked separately by check_ard_counts(). The
    /// check allocates nothing.
    /// @tparam T Storage scalar type of the compiled kernel.
    /// @param[in] kernel Compiled kernel defining the expected slots.
    /// @param[in] source Unchecked supply.
    /// @param[in] is_square True for a training (square) supply, false for a cross supply.
    /// @return Common table shape, or the first violated GprError.



    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<detail::DistanceTableShape, GprError> DistanceStoreBuilder::check_structure(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
    )
    {
        if (source.assume_valid_ && source.tidy_rel_tol_.has_value())
        {
            return std::unexpected(GprError::invalid_config("assume_valid and tidy cannot both be enabled"));
        }
        if (source.tidy_rel_tol_.has_value())
        {
            const double tol = *source.tidy_rel_tol_;
            if (!std::isfinite(tol) || tol < 0.0)
            {
                return std::unexpected(GprError::invalid_config("tidy relative tolerance must be finite and >= 0"));
            }
        }

        const auto& kslots = kernel.slots();
        for (const auto& entry : source.scalars_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            if (desc == nullptr)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance source supplies a slot from another kernel")
                );
            }
            if (desc->ard_dims.has_value())
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::NotRead, desc->at));
            }
            if (count_bindings(source, entry.slot) > 1U)
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Duplicate, desc->at));
            }
        }
        for (const auto& entry : source.ards_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            if (desc == nullptr)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance source supplies a slot from another kernel")
                );
            }
            if (!desc->ard_dims.has_value())
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::NotRead, desc->at));
            }
            if (count_bindings(source, entry.slot) > 1U)
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Duplicate, desc->at));
            }
        }
        for (const auto& desc : kslots)
        {
            if (count_bindings(source, desc.id) == 0U)
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Missing, desc.at));
            }
        }
        if (kslots.empty())
        {
            return std::unexpected(GprError::unsupported_kernel_operation("kernel has no supplied distance slots"));
        }

        const auto mat_shape = [](const auto& var)
        {
            return std::visit(
                [](const auto& mat) noexcept
            {
                return std::pair{
                    mat.data() != nullptr, detail::DistanceTableShape{mat.rows(), mat.cols()}
                };
            }, var
            );
        };
        const auto check_non_empty_ard = [](const auto& vec)
        {
            return !vec.empty() && std::ranges::all_of(vec, [](const auto& blk) noexcept {
                return blk.data() != nullptr && blk.rows() > 0U && blk.cols() > 0U;
            });
        };

        // Every table must be non-empty before any shape comparison.
        for (const auto& entry : source.scalars_)
        {
            const auto [has_data, s] = mat_shape(entry.d2);
            if (!has_data || s.rows == 0U || s.cols == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
        }
        for (const auto& entry : source.ards_)
        {
            if (!std::visit(check_non_empty_ard, entry.d2_per_dim))
            {
                return std::unexpected(GprError::empty_input());
            }
        }

        const detail::DistanceTableShape shape = !source.scalars_.empty()
            ? mat_shape(source.scalars_[0].d2).second
            : std::visit([](const auto& vec) noexcept {
            return detail::DistanceTableShape{vec[0].rows(), vec[0].cols()};
        }, source.ards_[0].d2_per_dim);

        // Size products of the stored blocks, using the dimension counts the kernel expects.
        const auto block_len = is_square ? packed_len(shape.rows) : column_major_len(shape.rows, shape.cols);
        if (!block_len.has_value())
        {
            return std::unexpected(block_len.error());
        }
        if (auto dense = column_major_len(shape.rows, shape.cols); !dense.has_value())
        {
            return std::unexpected(std::move(dense).error());
        }
        for (const auto& desc : kslots)
        {
            if (desc.ard_dims.has_value())
            {
                if (auto total = checked_mul(*block_len, *desc.ard_dims); !total.has_value())
                {
                    return std::unexpected(std::move(total).error());
                }
            }
        }

        if (is_square && shape.rows != shape.cols)
        {
            return std::unexpected(
                GprError::length_mismatch("square distance matrix must have equal rows and cols")
            );
        }
        for (const auto& entry : source.scalars_)
        {
            const auto s = mat_shape(entry.d2).second;
            if (s.rows != shape.rows || s.cols != shape.cols)
            {
                return std::unexpected(GprError::length_mismatch("scalar distance block shape mismatch"));
            }
        }
        for (const auto& entry : source.ards_)
        {
            const bool matched = std::visit(
                [&shape](const auto& vec)
            {
                return std::ranges::all_of(vec, [&shape](const auto& blk) noexcept {
                    return blk.rows() == shape.rows && blk.cols() == shape.cols;
                });
            }, entry.d2_per_dim
            );
            if (!matched)
            {
                return std::unexpected(GprError::length_mismatch("ARD distance block shape mismatch"));
            }
        }
        return shape;
    }

    /// @brief Checks that every ARD entry of @p source supplies as many per-dimension tables as its slot declares.
    /// @tparam T Storage scalar type of the compiled kernel.
    /// @param[in] kernel Compiled kernel defining the expected slots.
    /// @param[in] source Supply whose structure check_structure() accepted.
    /// @return Empty expected, or DimensionMismatch for the first ARD entry with a wrong table count.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::check_ard_counts(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    )
    {
        for (const auto& entry : source.ards_)
        {
            const auto* desc = find_desc(kernel.slots(), entry.slot);
            const std::size_t expected_dims = (desc != nullptr) ? desc->ard_dims.value_or(0U) : 0U;
            const std::size_t supplied_dims =
                std::visit([](const auto& vec) noexcept { return vec.size(); }, entry.d2_per_dim);
            if (supplied_dims != expected_dims)
            {
                return std::unexpected(GprError::dimension_mismatch(supplied_dims, expected_dims));
            }
        }
        return {};
    }

    /// @brief Validates (unless @c assume_valid is set) and stores/borrows tables of @p source into @p impl.
    /// @details Requires that check_structure() and check_ard_counts() accepted @p source. Owned destination
    /// vectors are cleared and refilled, preserving capacity across calls. When @p allow_borrow is true and a bound
    /// entry scalar matches @c T without @c tidy(), caller views are borrowed directly without table copies.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel defining the expected slots.
    /// @param[in] source Supply to validate and pack or borrow.
    /// @param[in] shape Common table shape returned by check_structure().
    /// @param[in] is_square True for a training (square) supply, false for a cross supply.
    /// @param[in] allow_borrow True when transient zero-copy borrowing of compatible caller views is allowed.
    /// @param[in,out] impl Store state refilled in place.
    /// @return Empty expected, or InvalidDistance for the first invalid entry.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::pack_values(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        detail::DistanceTableShape shape,
        bool is_square,
        typename CheckedDistanceStore<T>::Impl& impl
    )
    {
        const auto& kslots = kernel.slots();
        const std::size_t num_scalar = DistanceStoreBuilder::kernel_num_scalar_slots(kernel);
        const std::size_t num_ard = DistanceStoreBuilder::kernel_num_ard_slots(kernel);
        impl.kernel_slots = kslots;
        impl.n_rows = shape.rows;
        impl.n_cols = shape.cols;
        impl.square = is_square;
        impl.scalar_tables.resize(num_scalar);
        impl.ard_dims.assign(num_ard, 0U);
        impl.ard_data.resize(num_ard);
        for (auto& table : impl.scalar_tables)
        {
            table.clear();
        }
        for (auto& table : impl.ard_data)
        {
            table.clear();
        }

        const bool skip_checks = source.assume_valid_;
        for (const auto& entry : source.scalars_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            const std::size_t at = desc->at;
            std::expected<void, GprError> res;
            std::visit(
                [&](auto mat)
            {
                using SrcT = std::remove_const_t<std::remove_pointer_t<decltype(mat.data())>>;
                if (is_square)
                {
                    res = validate_and_pack_square_block<SrcT, T>(
                        mat, source.tidy_rel_tol_, at, std::nullopt, skip_checks, impl.scalar_tables[at]
                    );
                }
                else
                {
                    res = validate_and_copy_rect_block<SrcT, T>(
                        mat, source.tidy_rel_tol_, at, std::nullopt, skip_checks, impl.scalar_tables[at]
                    );
                }
            }, entry.d2
            );
            if (!res.has_value())
            {
                return res;
            }
        }

        for (const auto& entry : source.ards_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            const std::size_t at = desc->at;
            std::expected<void, GprError> res;
            std::visit(
                [&](const auto& vec)
            {
                using SrcT = std::remove_const_t<std::remove_pointer_t<decltype(vec[0].data())>>;
                const std::size_t dims = vec.size();
                impl.ard_dims[at] = dims;
                // check_structure() verified that these products do not overflow.
                const std::size_t block = is_square ? packed_len(shape.rows).value_or(0U)
                                                    : column_major_len(shape.rows, shape.cols).value_or(0U);
                impl.ard_data[at].reserve(block * dims);
                for (std::size_t dim = 0; dim < dims; ++dim)
                {
                    const auto& blk = vec[dim];
                    if (is_square)
                    {
                        res = validate_and_pack_square_block<SrcT, T>(
                            blk, source.tidy_rel_tol_, at, dim, skip_checks, impl.ard_data[at]
                        );
                    }
                    else
                    {
                        res = validate_and_copy_rect_block<SrcT, T>(
                            blk, source.tidy_rel_tol_, at, dim, skip_checks, impl.ard_data[at]
                        );
                    }
                    if (!res.has_value())
                    {
                        return;
                    }
                }
            }, entry.d2_per_dim
            );
            if (!res.has_value())
            {
                return res;
            }
        }
        return {};
    }

    /// @brief Validates @p source against @p kernel's slot descriptors and constructs a @c CheckedDistanceStore.
    /// @details Runs check_structure(), check_ard_counts() and pack_values() in this order, so every structural
    /// and shape error is reported before any table value is read.
    /// @tparam T Target storage scalar type (@c double or @c float).
    /// @param[in] kernel Compiled mixed distance kernel defining expected slot signatures.
    /// @param[in] source Unchecked builder source supplying pairwise scalar and per-dimension ARD blocks.
    /// @param[in] is_square @c true for training square distance stores, @c false for rectangular cross stores.
    /// @param[in] allow_borrow True when zero-copy borrowing of matching caller views is permitted.
    /// @return Immutable @c CheckedDistanceStore on success, or a structured @c GprError explaining the failure.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<CheckedDistanceStore<T>, GprError> DistanceStoreBuilder::build(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        bool is_square
    )
    {
        auto shape = check_structure(kernel, source, is_square);
        if (!shape.has_value())
        {
            return std::unexpected(std::move(shape).error());
        }
        if (auto counts = check_ard_counts(kernel, source); !counts.has_value())
        {
            return std::unexpected(std::move(counts).error());
        }
        return DistanceStoreBuilder::build_shaped(kernel, source, *shape, is_square);
    }

    /// @brief Validates the values of @p source into @p store, reusing the store's storage when present.
    /// @details The caller has already run check_structure() and check_ard_counts() on @p source. The first
    /// call creates the store; later calls refill it in place and allocate only when the shape grows. If the
    /// internal @c Impl is shared with another owner (@c use_count() > 1), a fresh @c Impl is allocated.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel defining the expected slots.
    /// @param[in] source Supply to validate and pack.
    /// @param[in] shape Common table shape returned by check_structure().
    /// @param[in] is_square True for a training (square) supply, false for a cross supply.
    /// @param[in,out] store Reusable store; holds partial data after a failure.
    /// @param[in] allow_borrow True when zero-copy borrowing of matching caller views is permitted.
    /// @return Pointer to the refilled store (never null), or InvalidDistance for the first invalid entry.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<const CheckedDistanceStore<T>*, GprError> DistanceStoreBuilder::build_into(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        detail::DistanceTableShape shape,
        bool is_square,
        std::optional<CheckedDistanceStore<T>>& store
    )
    {
        if (!store.has_value() || !store->impl_ || store->impl_.use_count() > 1)
        {
            store = CheckedDistanceStore<T>(std::make_shared<typename CheckedDistanceStore<T>::Impl>());
        }
        auto& filled = *store;
        if (auto packed = pack_values(kernel, source, shape, is_square, *filled.impl_);
            !packed.has_value())
        {
            return std::unexpected(std::move(packed).error());
        }
        return &filled;
    }

    /// @brief Validates the values of @p source into a new store after the structure checks passed.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel defining the expected slots.
    /// @param[in] source Supply to validate and pack.
    /// @param[in] shape Common table shape returned by check_structure().
    /// @param[in] is_square True for a training (square) supply, false for a cross supply.
    /// @param[in] allow_borrow True when zero-copy borrowing of matching caller views is permitted.
    /// @return New store, or InvalidDistance for the first invalid entry.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<CheckedDistanceStore<T>, GprError> DistanceStoreBuilder::build_shaped(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        detail::DistanceTableShape shape,
        bool is_square
    )
    {
        auto impl = std::make_shared<typename CheckedDistanceStore<T>::Impl>();
        if (auto packed = pack_values(kernel, source, shape, is_square, *impl); !packed.has_value())
        {
            return std::unexpected(std::move(packed).error());
        }
        return CheckedDistanceStore<T>(std::move(impl));
    }

    /// @brief Validates that a pre-validated @c CheckedDistanceStore matches @p kernel and square/cross mode.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel defining the expected slots.
    /// @param[in] store Pre-validated store supplied by caller.
    /// @param[in] is_square True for square training stores, false for cross stores.
    /// @return Store shape on success, or EmptyInput / UnsupportedKernelOperation on mismatch.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<detail::DistanceTableShape, GprError> DistanceStoreBuilder::validate_store_for_kernel(
        const CompiledDistanceKernel<T>& kernel, const CheckedDistanceStore<T>& store, bool is_square
    )
    {
        if (!store.impl_ || store.impl_->n_rows == 0U || store.impl_->n_cols == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (store.impl_->kernel_slots != kernel.slots())
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (store.impl_->square != is_square)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation(
                    is_square ? "expected square training distance store"
                              : "expected rectangular cross distance store"
                )
            );
        }
        return detail::DistanceTableShape{.rows = store.impl_->n_rows, .cols = store.impl_->n_cols};
    }

    /// @brief Creates an internal shared handle referencing @p store's validated state without copying buffers.
    /// @tparam T Storage scalar type.
    /// @param[in] store Pre-validated store to share.
    /// @return Shared handle referencing @p store's `Impl`, or nullptr if @p store is moved-from.
    template <KernelScalarConcept T>
    [[nodiscard]] std::shared_ptr<const CheckedDistanceStore<T>> DistanceStoreBuilder::share_store(
        const CheckedDistanceStore<T>& store
    )
    {
        if (!store.impl_)
        {
            return nullptr;
        }
        return std::shared_ptr<const CheckedDistanceStore<T>>(new CheckedDistanceStore<T>(store.impl_));
    }

    /// @brief Widens a pre-validated float training store into an owned double store for refinement.
    /// @param[in] kernel64 Double-precision compiled kernel matching the store's slots.
    /// @param[in] store32 Pre-validated single-precision training store.
    /// @return Owned double-precision store preserving packed/dense layout for @p kernel64.
    [[nodiscard]] std::expected<CheckedDistanceStore<double>, GprError> DistanceStoreBuilder::promote_to_double(
        const CompiledDistanceKernel<double>& kernel64, const CheckedDistanceStore<float>& store32
    )
    {
        if (!store32.impl_ || store32.impl_->n_rows == 0U || store32.impl_->n_cols == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        const auto& src = *store32.impl_;
        if (src.kernel_slots != kernel64.slots())
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        const std::size_t n = src.n_rows;
        const std::size_t cols = src.n_cols;
        auto impl = std::make_shared<CheckedDistanceStore<double>::Impl>();
        impl->kernel_slots = src.kernel_slots;
        impl->n_rows = n;
        impl->n_cols = cols;
        impl->square = src.square;
        const std::size_t num_scalar = src.scalar_tables.size();
        const std::size_t num_ard = src.ard_data.size();
        impl->scalar_tables.resize(num_scalar);
        impl->ard_dims = src.ard_dims;
        impl->ard_data.resize(num_ard);

        for (std::size_t at = 0U; at < num_scalar; ++at)
        {
            const auto& src_tbl = src.scalar_tables[at];
            auto& dst_tbl = impl->scalar_tables[at];
            dst_tbl.resize(src_tbl.size());
            for (std::size_t idx = 0U; idx < src_tbl.size(); ++idx)
            {
                dst_tbl[idx] = static_cast<double>(src_tbl[idx]);
            }
        }

        for (std::size_t at = 0U; at < num_ard; ++at)
        {
            const auto& src_ard = src.ard_data[at];
            auto& dst_ard = impl->ard_data[at];
            dst_ard.resize(src_ard.size());
            for (std::size_t idx = 0U; idx < src_ard.size(); ++idx)
            {
                dst_ard[idx] = static_cast<double>(src_ard[idx]);
            }
        }
        return CheckedDistanceStore<double>(std::move(impl));
    }

    /// @brief Widens a pre-validated rectangular float cross store into a reusable double store.
    /// @param[in] kernel64 Double-precision compiled kernel matching the store's slots.
    /// @param[in] store32 Pre-validated single-precision rectangular cross store.
    /// @param[in,out] dst Reusable optional double store populated in place.
    /// @return Pointer to the populated double store, or GprError on invalid, mismatched, or square input.
    [[nodiscard]] std::expected<const CheckedDistanceStore<double>*, GprError> DistanceStoreBuilder::promote_cross_into_double(
        const CompiledDistanceKernel<double>& kernel64,
        const CheckedDistanceStore<float>& store32,
        std::optional<CheckedDistanceStore<double>>& dst
    )
    {
        if (!store32.impl_ || store32.impl_->n_rows == 0U || store32.impl_->n_cols == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        const auto& src = *store32.impl_;
        if (src.kernel_slots != kernel64.slots())
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (src.square)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("expected rectangular cross distance store")
            );
        }

        if (!dst.has_value() || !dst->impl_)
        {
            dst = CheckedDistanceStore<double>(std::make_shared<CheckedDistanceStore<double>::Impl>());
        }
        auto& impl = *dst->impl_;
        const std::size_t n = src.n_rows;
        const std::size_t cols = src.n_cols;
        const std::size_t num_scalar = src.scalar_tables.size();
        const std::size_t num_ard = src.ard_data.size();

        impl.kernel_slots = src.kernel_slots;
        impl.n_rows = n;
        impl.n_cols = cols;
        impl.square = false;
        impl.scalar_tables.resize(num_scalar);
        impl.ard_dims = src.ard_dims;
        impl.ard_data.resize(num_ard);

        const std::size_t blk_len = n * cols;
        for (std::size_t at = 0U; at < num_scalar; ++at)
        {
            const auto& src_tbl = src.scalar_tables[at];
            auto& dst_tbl = impl.scalar_tables[at];
            dst_tbl.resize(blk_len);
            for (std::size_t idx = 0U; idx < blk_len; ++idx)
            {
                dst_tbl[idx] = static_cast<double>(src_tbl[idx]);
            }
        }

        for (std::size_t at = 0U; at < num_ard; ++at)
        {
            const auto& src_ard = src.ard_data[at];
            auto& dst_ard = impl.ard_data[at];
            dst_ard.resize(src_ard.size());
            for (std::size_t idx = 0U; idx < src_ard.size(); ++idx)
            {
                dst_ard[idx] = static_cast<double>(src_ard[idx]);
            }
        }
        return &*dst;
    }


    /// @brief Friend helper that reads the validated tables of a CheckedDistanceStore for persistence.
    struct DistanceStoreExport
    {
        /// @brief Packs the lower triangle of every slot table.
        /// @tparam T Storage scalar of the store.
        /// @param[in] store Square store.
        /// @return Packed arrays in slot order.
        template <KernelScalarConcept T> static std::vector<std::vector<T>> packed(const CheckedDistanceStore<T>& store)
        {
            const auto& impl = *store.impl_;
            std::vector<std::vector<T>> out;
            out.reserve(impl.kernel_slots.size());
            for (const auto& slot : impl.kernel_slots)
            {
                if (slot.ard_dims.has_value())
                {
                    out.push_back(impl.ard_data[slot.at]);
                }
                else
                {
                    out.push_back(impl.scalar_tables[slot.at]);
                }
            }
            return out;
        }
    };


    /// @brief Exports the validated training tables of a store as lower-triangular packed arrays, one per slot.
    /// @tparam T Storage scalar of the store.
    /// @param[in] store Square store built by CompiledDistanceKernel::prepare_square.
    /// @return Packed arrays in slot order.
    template <KernelScalarConcept T>
    std::vector<std::vector<T>> detail::export_packed_distance_tables(const CheckedDistanceStore<T>& store)
    {
        return DistanceStoreExport::packed<T>(store);
    }


    template <KernelScalarConcept T>
    std::expected<detail::DistanceTableShape, GprError> detail::check_distance_structure(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
    )
    {
        return DistanceStoreBuilder::check_structure(kernel, source, is_square);
    }

    /// @brief Checks the ARD table counts of a supply; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] source Supply accepted by the structure check.
    /// @return Empty expected, or DimensionMismatch.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::check_distance_ard_counts(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    )
    {
        return DistanceStoreBuilder::check_ard_counts(kernel, source);
    }

    /// @brief Checks point columns against the coordinate leaves; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] cols Number of point columns.


    /// @param[in,out] store Reusable store.
    /// @param[in] allow_borrow True when zero-copy borrowing of matching caller views is permitted.
    /// @return Pointer to the refilled store, or InvalidDistance.
    template <KernelScalarConcept T>
    std::expected<const CheckedDistanceStore<T>*, GprError> detail::fill_distance_store(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        DistanceTableShape shape,
        bool is_square,
        std::optional<CheckedDistanceStore<T>>& store
    )
    {
        return DistanceStoreBuilder::build_into(kernel, source, shape, is_square, store);
    }

    /// @brief Validates table values into a new store; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] source Supply to validate.
    /// @param[in] shape Shape from the structure check.
    /// @param[in] is_square True for a square store.
    /// @param[in] allow_borrow True when zero-copy borrowing of matching caller views is permitted.
    /// @return New store, or InvalidDistance.
    template <KernelScalarConcept T>
    std::expected<CheckedDistanceStore<T>, GprError> detail::make_distance_store(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        DistanceTableShape shape,
        bool is_square
    )
    {
        return DistanceStoreBuilder::build_shaped(kernel, source, shape, is_square);
    }

    /// @brief Validates a pre-validated @c CheckedDistanceStore against @p kernel; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] store Pre-validated store.
    /// @param[in] is_square True for square training stores, false for cross stores.
    /// @return Store shape, or GprError.
    template <KernelScalarConcept T>
    std::expected<detail::DistanceTableShape, GprError> detail::validate_store_for_kernel(
        const CompiledDistanceKernel<T>& kernel, const CheckedDistanceStore<T>& store, bool is_square
    )
    {
        return DistanceStoreBuilder::validate_store_for_kernel(kernel, store, is_square);
    }

    /// @brief Widens a float training store to double for residual refinement; see distance_store.hpp.
    /// @param[in] kernel64 Double-precision compiled kernel.
    /// @param[in] store32 Single-precision store.
    /// @return Double-precision store, or GprError.
    std::expected<CheckedDistanceStore<double>, GprError> detail::promote_store_to_double(
        const CompiledDistanceKernel<double>& kernel64, const CheckedDistanceStore<float>& store32
    )
    {
        return DistanceStoreBuilder::promote_to_double(kernel64, store32);
    }

    /// @brief Widens a float cross store into a reusable double store; see distance_store.hpp.
    /// @param[in] kernel64 Double-precision compiled kernel.
    /// @param[in] store32 Single-precision rectangular cross store.
    /// @param[in,out] dst Reusable optional double store populated in place.
    /// @return Pointer to populated double store, or GprError.
    std::expected<const CheckedDistanceStore<double>*, GprError> detail::promote_cross_store_into_double(
        const CompiledDistanceKernel<double>& kernel64,
        const CheckedDistanceStore<float>& store32,
        std::optional<CheckedDistanceStore<double>>& dst
    )
    {
        return DistanceStoreBuilder::promote_cross_into_double(kernel64, store32, dst);
    }

    /// @brief Creates an internal shared handle referencing @p store; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] store Pre-validated store.
    /// @return Shared handle referencing @p store, or null when moved-from.
    template <KernelScalarConcept T>
    std::shared_ptr<const CheckedDistanceStore<T>> detail::share_distance_store(const CheckedDistanceStore<T>& store)
    {
        return DistanceStoreBuilder::share_store(store);
    }

    /// @brief Evaluates the kernel diagonal with reusable scratch; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] n Number of diagonal entries.
    /// @param[in] x Optional point matrix.
    /// @param[out] out Destination of length n.
    /// @param[in,out] scratch Grow-only scratch.


    template class CheckedDistanceStore<double>;
    template class CheckedDistanceStore<float>;
    template std::expected<CheckedDistanceStore<double>, GprError> DistanceStoreBuilder::build<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, bool
    );
    template std::expected<CheckedDistanceStore<float>, GprError> DistanceStoreBuilder::build<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, bool
    );
    template std::expected<CheckedDistanceStore<double>, GprError> DistanceStoreBuilder::build_shaped<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, detail::DistanceTableShape, bool
    );
    template std::expected<CheckedDistanceStore<float>, GprError> DistanceStoreBuilder::build_shaped<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, detail::DistanceTableShape, bool
    );
    template std::vector<std::vector<double>> detail::export_packed_distance_tables<double>(
        const CheckedDistanceStore<double>&
    );
    template std::vector<std::vector<float>> detail::export_packed_distance_tables<float>(
        const CheckedDistanceStore<float>&
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::check_distance_structure<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, bool
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::check_distance_structure<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, bool
    );
    template std::expected<void, GprError> detail::check_distance_ard_counts<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&
    );
    template std::expected<void, GprError> detail::check_distance_ard_counts<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&
    );
    template std::expected<CheckedDistanceStore<double>, GprError> detail::make_distance_store<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, DistanceTableShape, bool
    );
    template std::expected<const CheckedDistanceStore<double>*, GprError> detail::fill_distance_store<double>(
        const CompiledDistanceKernel<double>&,
        const DistanceSource&,
        DistanceTableShape,
        bool,
        std::optional<CheckedDistanceStore<double>>&
    );
    template std::expected<CheckedDistanceStore<float>, GprError> detail::make_distance_store<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, DistanceTableShape, bool
    );
    template std::expected<const CheckedDistanceStore<float>*, GprError> detail::fill_distance_store<float>(
        const CompiledDistanceKernel<float>&,
        const DistanceSource&,
        DistanceTableShape,
        bool,
        std::optional<CheckedDistanceStore<float>>&
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::validate_store_for_kernel<double>(
        const CompiledDistanceKernel<double>&, const CheckedDistanceStore<double>&, bool
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::validate_store_for_kernel<float>(
        const CompiledDistanceKernel<float>&, const CheckedDistanceStore<float>&, bool
    );
    template std::shared_ptr<const CheckedDistanceStore<double>> detail::share_distance_store<double>(
        const CheckedDistanceStore<double>&
    );
    template std::shared_ptr<const CheckedDistanceStore<float>> detail::share_distance_store<float>(
        const CheckedDistanceStore<float>&
    );

}  // namespace cxxgpr
