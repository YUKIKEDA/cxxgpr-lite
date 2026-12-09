// SPDX-License-Identifier: Apache-2.0
/// @file compiled.cpp
/// @brief Execution-layer compiled kernel tree evaluation, differentiation, and adjoint walks.
/// @details Implements `NestedBuffers`, associative sum/product flattening inside `CompiledKernel::Impl`, cached and
/// uncached kernel Gram evaluation, analytical first and second log-hyperparameter derivatives, `keep_plan` factor Gram
/// retention, and single-pass `weighted_grads` reverse contraction walks.

#include "cxxgpr/kernel/compiled.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <variant>

#include "core/noinline.hpp"
#include "kernel/exp_simd.hpp"
#include "kernel/leaf_eval.hpp"
#include "kernel/rfp_ops.hpp"
#include "linalg/rfp.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief Root namespace for the cxxgpr library.
namespace cxxgpr
{

    namespace
    {

        /// @brief Returns true if evaluating `leaf` can consume a shared scalar squared-distance cache.
        /// @details Isotropic distance leaves and `CustomKernel` read scalar squared distances; coordinate-only and
        /// constant/white leaves do not.
        /// @param[in] leaf Kernel leaf variant.
        /// @return True when `leaf` consumes scalar squared distances.
        [[nodiscard]] bool leaf_reads_distances(const KernelLeaf& leaf) noexcept
        {
            return std::holds_alternative<RbfKernel>(leaf) || std::holds_alternative<MaternKernel>(leaf)
                || std::holds_alternative<PeriodicKernel>(leaf) || std::holds_alternative<RationalQuadraticKernel>(leaf)
;
        }

        /// @brief Returns true if evaluating `leaf` can consume packed per-dimension ARD squared differences.
        /// @details Matches `RbfArdKernel`, `MaternArdKernel`, and `RationalQuadraticArdKernel`.
        /// @param[in] leaf Kernel leaf variant.
        /// @return True when `leaf` consumes packed ARD squared differences.
        [[nodiscard]] bool leaf_needs_ard(const KernelLeaf& leaf) noexcept
        {
            return std::holds_alternative<RbfArdKernel>(leaf) || std::holds_alternative<MaternArdKernel>(leaf)
                || std::holds_alternative<RationalQuadraticArdKernel>(leaf);
        }

        /// @brief Combines two leaf or subtree `CoordMode` values across composition operators.
        /// @details `Either` acts as an identity element, matching modes preserve themselves, and conflicting
        /// `Dist` and `Points` requirements promote to `CoordMode::Mixed`.
        /// @param[in] a First child coordinate mode.
        /// @param[in] b Second child coordinate mode.
        /// @return Combined `CoordMode` for the parent node.
        [[nodiscard]] CoordMode combine_coord_mode(CoordMode a, CoordMode b) noexcept
        {
            // Either is neutral under + and *; distinct Dist and Points modes combine into Mixed.
            if (a == b)
            {
                return a;
            }
            if (a == CoordMode::Either)
            {
                return b;
            }
            if (b == CoordMode::Either)
            {
                return a;
            }
            return CoordMode::Mixed;
        }

        /// @brief Populates a full symmetric squared Euclidean distance matrix from training points `x`.
        /// @details Sets diagonal entries to zero and computes each strictly lower-triangular pair once before
        /// mirroring to the upper triangle.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[out] dist Target square squared-distance matrix of shape `(n, n)`.
        template <KernelScalarConcept T> void fill_square_sq_dist(MatrixRef<T> x, MatrixMut<T> dist) noexcept
        {
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            if (n == 0U || d == 0U)
            {
                return;
            }
            auto run_lower = [&](std::size_t col_begin, std::size_t col_end)
            {
                for (std::size_t col = col_begin; col < col_end; ++col)
                {
                    const std::size_t len = n - col;
                    T* col_ptr = &dist(col, col);
                    detail::set_scaled_sq_diff_slice(col_ptr, x.col(0U).data() + col, x(col, 0U), T{1}, len);
                    for (std::size_t k = 1U; k < d; ++k)
                    {
                        detail::add_scaled_sq_diff_slice(col_ptr, x.col(k).data() + col, x(col, k), T{1}, len);
                    }
                    dist(col, col) = T{0};
                }
            };
            if (n >= 256U)
            {
                linalg::parallel_for_lower_blocks(n, 0U, run_lower);
            }
            else
            {
                run_lower(0U, n);
            }
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    const std::size_t r1 = row;
                    const std::size_t r2 = col;
                    dist(r2, r1) = dist(r1, r2);
                }
            }
        }

        /// @brief Populates a rectangular cross squared Euclidean distance matrix between `x1` and `x2`.
        /// @details Vectorizes each column slice along feature dimensions using `set_scaled_sq_diff_slice` and
        /// `add_scaled_sq_diff_slice`, parallelizing across columns when `(x1.rows() * x2.rows()) >= 65536U`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x1 First point matrix of shape `(n1, d)`.
        /// @param[in] x2 Second point matrix of shape `(n2, d)`.
        /// @param[out] dist Target rectangular squared-distance matrix of shape `(n1, n2)`.
        template <KernelScalarConcept T>
        void fill_cross_sq_dist(MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> dist) noexcept
        {
            const std::size_t n1 = x1.rows();
            const std::size_t n2 = x2.rows();
            const std::size_t d = x1.cols();
            if (n1 == 0U || n2 == 0U || d == 0U)
            {
                return;
            }
            const auto n2_s = static_cast<std::ptrdiff_t>(n2);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n1 * n2) >= 65536U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n2_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                T* col_ptr = &dist(0U, col);
                detail::set_scaled_sq_diff_slice(col_ptr, x1.col(0U).data(), x2(col, 0U), T{1}, n1);
                for (std::size_t k = 1U; k < d; ++k)
                {
                    detail::add_scaled_sq_diff_slice(col_ptr, x1.col(k).data(), x2(col, k), T{1}, n1);
                }
            }
        }

        /// @brief Validates that every entry of a column-major matrix view is finite using branchless SSE2 scans.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] mat Matrix view whose entries are inspected in column-major order.
        /// @return Empty expected when all entries are finite, or `GprErrorCode::NonFiniteInput`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> require_matrix_finite_simd(MatrixRef<T> mat)
        {
            if (mat.is_contiguous())
            {
                if (!detail::all_finite_slice(mat.data(), mat.rows() * mat.cols()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < mat.cols(); ++col)
            {
                if (!detail::all_finite_slice(mat.col(col).data(), mat.rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates that a scratch matrix matches `out` shape and does not alias `out`.
        /// @details Returns `WorkspaceTooSmall` if dimensions differ and `InvalidConfig` on pointer aliasing.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] out Reference output matrix view whose dimensions must be matched.
        /// @param[in] scratch Mutable scratch matrix view to check.
        /// @return Empty expected on success, or workspace/aliasing error.
        /// @retval GprErrorCode::WorkspaceTooSmall If `scratch` rows or columns differ from `out`.
        /// @retval GprErrorCode::InvalidConfig If `scratch.data() == out.data()`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError>
            require_scratch(MatrixRef<T> out, MatrixMut<T> scratch, std::string_view /*label*/)
        {
            if (scratch.rows() != out.rows() || scratch.cols() != out.cols())
            {
                return std::unexpected(GprError::workspace_too_small());
            }
            if (scratch.data() == out.data())
            {
                return std::unexpected(GprError::invalid_config("scratch buffer must not alias output"));
            }
            return {};
        }

        /// @brief Applies an element-wise binary mutation `op(dst(row, col), src(row, col))` over `uplo`.
        /// @details Uses area-balanced `linalg::parallel_for_lower_blocks` (`n_cols >= 384U`) for square `Lower`
        /// matrices and column-parallel OpenMP (`n_cols >= 384U`) for `Upper` or `Full`.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam Op Callable mutating `T& dst_elem` using `T src_elem`.
        /// @param[in,out] dst Destination matrix updated in place.
        /// @param[in] src Source matrix read over the active region.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        /// @param[in] op Element-wise update functor.
        template <KernelScalarConcept T, typename Op>
        void apply_binary_op(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo, Op&& op) noexcept
        {
            const std::size_t n_rows = dst.rows();
            const std::size_t n_cols = dst.cols();
            // Restrict updates to the active triangle on square outputs and parallelize disjoint columns.
            if (uplo == Triangle::Lower && n_rows == n_cols)
            {
                auto run_lower = [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t col = col_begin; col < col_end; ++col)
                    {
                        for (std::size_t row = col; row < n_rows; ++row)
                        {
                            op(dst(row, col), src(row, col));
                        }
                    }
                };
                if (n_cols >= 384U)
                {
                    linalg::parallel_for_lower_blocks(n_cols, 0U, run_lower);
                }
                else
                {
                    run_lower(0U, n_cols);
                }
                return;
            }
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
            if (uplo == Triangle::Upper && n_rows == n_cols)
            {
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
                for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                {
                    const auto col = static_cast<std::size_t>(col_s);
                    for (std::size_t row = 0; row <= col; ++row)
                    {
                        op(dst(row, col), src(row, col));
                    }
                }
                return;
            }
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                for (std::size_t row = 0; row < n_rows; ++row)
                {
                    op(dst(row, col), src(row, col));
                }
            }
        }

        /// @brief Copies `src` into `dst` over the specified matrix region `uplo`.
        /// @details Delegates column-parallel assignment to `apply_binary_op`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[out] dst Destination matrix.
        /// @param[in] src Source matrix.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void copy_into(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo) noexcept
        {
            apply_binary_op(dst, src, uplo, [](T& d, T s) { d = s; });
        }

        /// @brief Accumulates `dst += src` over the specified matrix region `uplo`.
        /// @details Delegates column-parallel addition to `apply_binary_op`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Destination matrix accumulated in place.
        /// @param[in] src Summand matrix.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void add_into(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo) noexcept
        {
            apply_binary_op(dst, src, uplo, [](T& d, T s) { d += s; });
        }

        /// @brief Accumulates Hadamard product `dst *= src` over the specified matrix region `uplo`.
        /// @details Delegates column-parallel element-wise multiplication to `apply_binary_op`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Destination matrix scaled in place.
        /// @param[in] src Multiplier matrix.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void mul_into(MatrixMut<T> dst, MatrixRef<T> src, Triangle uplo) noexcept
        {
            apply_binary_op(dst, src, uplo, [](T& d, T s) { d *= s; });
        }

        /// @brief Multiplies the lower triangle (including diagonal) of `dst` by scalar `scale`.
        /// @details Uses vectorized `scale_set_slice` per contiguous column slice and area-balanced OpenMP (`n >=
        /// 384U`).
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Square matrix whose lower triangle is scaled in place.
        /// @param[in] scale Scalar multiplier.
        template <KernelScalarConcept T> void scale_lower(MatrixMut<T> dst, T scale) noexcept
        {
            const std::size_t n = dst.rows();
            auto run_range = [&](std::size_t col_begin, std::size_t col_end)
            {
                for (std::size_t col = col_begin; col < col_end; ++col)
                {
                    T* const col_ptr = &dst(col, col);
                    detail::scale_set_slice(col_ptr, col_ptr, scale, n - col);
                }
            };
            if (n >= 384U)
            {
                linalg::parallel_for_lower_blocks(n, 0U, run_range);
            }
            else
            {
                run_range(0U, n);
            }
        }

        /// @brief Scales all active entries in `dst` over `uplo` by scalar `scale` in place.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] dst Target matrix view scaled in place.
        /// @param[in] scale Scalar multiplier (returns immediately when `scale == 1`).
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void scale_region(MatrixMut<T> dst, T scale, Triangle uplo) noexcept
        {
            if (scale == T{1})
            {
                return;
            }
            const std::size_t n_rows = dst.rows();
            const std::size_t n_cols = dst.cols();
            if (uplo == Triangle::Lower && n_rows == n_cols)
            {
                scale_lower(dst, scale);
                return;
            }
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const std::size_t len = (uplo == Triangle::Upper && n_rows == n_cols) ? (col + 1U) : n_rows;
                T* const col_ptr = &dst(0U, col);
                detail::scale_set_slice(col_ptr, col_ptr, scale, len);
            }
        }

        /// @brief Populates all active entries in `dst` over `uplo` with scalar constant `val`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[out] dst Destination matrix view populated in place.
        /// @param[in] val Constant fill scalar.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        template <KernelScalarConcept T> void fill_region(MatrixMut<T> dst, T val, Triangle uplo) noexcept
        {
            const std::size_t n_rows = dst.rows();
            const std::size_t n_cols = dst.cols();
            if (uplo == Triangle::Lower && n_rows == n_cols)
            {
                auto run_range = [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t col = col_begin; col < col_end; ++col)
                    {
                        std::fill_n(&dst(col, col), n_rows - col, val);
                    }
                };
                if (n_cols >= 384U)
                {
                    linalg::parallel_for_lower_blocks(n_cols, 0U, run_range);
                }
                else
                {
                    run_range(0U, n_cols);
                }
                return;
            }
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n_cols >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const std::size_t len = (uplo == Triangle::Upper && n_rows == n_cols) ? (col + 1U) : n_rows;
                std::fill_n(&dst(0U, col), len, val);
            }
        }

        /// @brief Computes the symmetric Frobenius inner product $\langle A, B \rangle_F$ from lower triangles.
        /// @details Evaluates each column's `diag + 2 * strictly_lower` inner product in `double` across OpenMP
        /// workers (`n >= 384U`) into `col_partials`, then reduces `col_partials` serially in ascending column index
        /// order so the floating-point result is bit-for-bit independent of thread count.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] a First symmetric matrix (only lower triangle read).
        /// @param[in] b Second symmetric matrix (only lower triangle read).
        /// @param[in,out] col_partials Pre-allocated per-column partial sum buffer of length at least `a.rows()`.
        /// @return Full symmetric Frobenius inner product in `double`.
        template <KernelScalarConcept T>
        [[nodiscard]] double lower_frobenius(MatrixRef<T> a, MatrixRef<T> b, std::span<double> col_partials) noexcept
        {
            const std::size_t n = a.rows();
            const auto n_cols = static_cast<std::ptrdiff_t>(n);
            // Compute column-wise symmetric contributions (diag + 2 * strictly lower) in parallel.
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n_cols; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const double diag = static_cast<double>(a(col, col)) * static_cast<double>(b(col, col));
                double off = 0.0;
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    off += static_cast<double>(a(row, col)) * static_cast<double>(b(row, col));
                }
                col_partials[col] = diag + (2.0 * off);
            }
            // Reduce column partials serially in ascending column order for bit-identical OpenMP determinism.
            double total = 0.0;
            for (std::size_t col = 0; col < n; ++col)
            {
                total += col_partials[col];
            }
            return total;
        }

        /// @brief Computes the sum of all entries $\sum_{i,j} W_{ij}$ of a symmetric matrix from its lower triangle.
        /// @details Used to contract against constant matrices (`ConstantKernel`). Computes column-wise partials in
        /// parallel (`n >= 384U`) and sums them serially in ascending column order for deterministic OpenMP reductions.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] w Symmetric matrix whose lower triangle is summed.
        /// @param[in,out] col_partials Pre-allocated per-column partial sum buffer of length at least `w.rows()`.
        /// @return Sum of all $n^2$ symmetric entries in `double`.
        template <KernelScalarConcept T>
        [[nodiscard]] double lower_sum(MatrixRef<T> w, std::span<double> col_partials) noexcept
        {
            const std::size_t n = w.rows();
            const auto n_cols = static_cast<std::ptrdiff_t>(n);
            // Accumulate diag + 2 * strictly lower per column in parallel.
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n >= 384U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n_cols; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const auto diag = static_cast<double>(w(col, col));
                double off = 0.0;
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    off += static_cast<double>(w(row, col));
                }
                col_partials[col] = diag + (2.0 * off);
            }
            // Reduce column partials serially in ascending column order for bit-identical results.
            double total = 0.0;
            for (std::size_t col = 0; col < n; ++col)
            {
                total += col_partials[col];
            }
            return total;
        }

        /// @brief Computes the trace $\sum_i W_{ii}$ from the diagonal of `w`.
        /// @details Used to contract against `WhiteKernel`, whose derivative is nonzero only on the diagonal.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] w Symmetric square matrix.
        /// @return Sum of diagonal entries in `double`.
        template <KernelScalarConcept T> [[nodiscard]] double lower_diag_sum(MatrixRef<T> w) noexcept
        {
            const std::size_t n = w.rows();
            double total = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                total += static_cast<double>(w(i, i));
            }
            return total;
        }

    }  // namespace

    // --- NestedBuffers ---

    /// @brief Constructs `depth` contiguous intermediate matrix buffers of shape `rows x cols`.
    /// @details Delegates capacity allocation to `resize`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] depth Number of nested buffer levels to allocate.
    /// @param[in] rows Row capacity per buffer level.
    /// @param[in] cols Column capacity per buffer level.
    template <KernelScalarConcept T>
    NestedBuffers<T>::NestedBuffers(std::size_t depth, std::size_t rows, std::size_t cols)
    {
        resize(depth, rows, cols);
    }

    /// @brief Reconfigures nested buffer dimensions and grows backing storage monotonically if needed.
    /// @details Never shrinks existing capacity so repeated resize calls for smaller subproblems avoid reallocations.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] depth Number of nested buffer levels.
    /// @param[in] rows Row dimension per level.
    /// @param[in] cols Column dimension per level.
    template <KernelScalarConcept T>
    void NestedBuffers<T>::resize(std::size_t depth, std::size_t rows, std::size_t cols)
    {
        depth_ = depth;
        rows_ = rows;
        cols_ = cols;
        // Grow storage monotonically so smaller sub-problems reuse already allocated capacity.
        const std::size_t needed = depth * rows * cols;
        if (storage_.size() < needed)
        {
            storage_.resize(needed);
        }
    }

    /// @brief Returns a mutable column-major view into buffer level `index`.
    /// @details Indexes into the contiguous slab at `index * rows_ * cols_` with shape `(rows, cols)` and stride
    /// `rows`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] index Zero-based buffer level index (`< depth()`).
    /// @param[in] rows Active view row count (`<= rows()`).
    /// @param[in] cols Active view column count (`<= cols()`).
    /// @return Mutable matrix view backed by level `index`.
    template <KernelScalarConcept T>
    MatrixMut<T> NestedBuffers<T>::level(std::size_t index, std::size_t rows, std::size_t cols)
    {
        T* ptr = storage_.data() + (index * rows_ * cols_);
        return {ptr, rows, cols, rows};
    }

    /// @brief Allocates or resizes packed RFP nested scratch buffers for the specified depth and matrix order.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] depth Number of nested RFP levels required by composite terms.
    /// @param[in] order Matrix order `n` determining per-level packed length `rfp_size(n)`.
    template <KernelScalarConcept T> void NestedBuffers<T>::resize_rfp(std::size_t depth, std::size_t order)
    {
        rfp_depth_ = depth;
        rfp_stride_ = rfp_size(order);
        const std::size_t needed = rfp_depth_ * rfp_stride_;
        if (rfp_storage_.size() < needed)
        {
            rfp_storage_.resize(needed);
        }
    }

    /// @brief Returns a mutable normal lower RFP view for nested buffer `index`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] index Zero-based nested RFP slot index.
    /// @param[in] order Matrix order `n` of the RFP view.
    /// @return Mutable `RfpMut<T>` backed by level `index`.
    template <KernelScalarConcept T> RfpMut<T> NestedBuffers<T>::rfp_level(std::size_t index, std::size_t order)
    {
        T* ptr = rfp_storage_.data() + (index * rfp_stride_);
        return {ptr, order};
    }

    /// @brief Internal flattened tree representation and evaluation engine for `CompiledKernel<T>`.
    /// @details Compiles nested `KernelSpec` sum/product trees into associatively flattened `SumTerm` and
    /// `ProductTerm` nodes, binds hyperparameters in depth-first left-to-right order, caches ARD lengthscales for
    /// zero-allocation evaluation, and implements value, gradient, Hessian, `keep_plan`, and `weighted_grads` passes.
    /// @tparam T Storage floating-point scalar type.
    template <KernelScalarConcept T> struct CompiledKernel<T>::Impl
    {
        /// @brief Flattened reference to a single compiled kernel leaf and its parameter slice.
        /// @details Maps a leaf slot into the contiguous `leaves` vector and the global parameter vector range.
        struct LeafRef
        {
            /// @brief Zero-based index into `Impl::leaves`.
            std::size_t leaf_idx = 0;
            /// @brief Starting index of this leaf's hyperparameters in the global parameter vector.
            std::size_t param_begin = 0;
            /// @brief Number of hyperparameters owned by this leaf.
            std::size_t param_count = 0;
        };

        /// @brief Forward declaration of a flattened additive composite node.
        struct SumTerm;
        /// @brief Forward declaration of a flattened multiplicative composite node.
        struct ProductTerm;
        /// @brief Variant representing a compiled kernel AST node (`LeafRef`, `SumTerm`, or `ProductTerm`).
        using Term = std::variant<LeafRef, SumTerm, ProductTerm>;

        /// @brief Associatively flattened additive composite kernel term.
        /// @details Holds non-sum summands collected in left-to-right order along with the half-open global parameter
        /// range `[param_begin, param_end)` covered by all summands.
        struct SumTerm
        {
            /// @brief Child terms to be summed element-wise.
            std::vector<Term> terms;
            /// @brief Inclusive start index of hyperparameters owned by this subtree.
            std::size_t param_begin = 0;
            /// @brief Exclusive end index of hyperparameters owned by this subtree.
            std::size_t param_end = 0;
        };

        /// @brief Associatively flattened multiplicative composite kernel term.
        /// @details Holds non-product factors collected in left-to-right order along with the half-open global
        /// parameter range `[param_begin, param_end)` covered by all factors.
        struct ProductTerm
        {
            /// @brief Child terms to be multiplied element-wise.
            std::vector<Term> terms;
            /// @brief Inclusive start index of hyperparameters owned by this subtree.
            std::size_t param_begin = 0;
            /// @brief Exclusive end index of hyperparameters owned by this subtree.
            std::size_t param_end = 0;
        };

        /// @brief Sentinel slot index denoting a non-ARD kernel leaf.
        static constexpr std::size_t k_no_ard_slot = ~std::size_t{0};

        /// @brief Compiled leaf kernels stored in depth-first left-to-right evaluation order.
        std::vector<KernelLeaf> leaves;
        /// @brief Pre-extracted ARD lengthscale vectors per leaf to avoid heap allocations in hot loops.
        std::vector<std::vector<double>> cached_ls;
        /// @brief ARD leaf slot mapping in [0, ard_leaf_count) per leaf, or k_no_ard_slot if non-ARD.
        std::vector<std::size_t> leaf_ard_slots;
        /// @brief Feature dimension count per leaf for ARD leaves, or 0 for non-ARD leaves.
        std::vector<std::size_t> leaf_dims;
        /// @brief Number of ARD kernel leaves in `leaves`.
        std::size_t ard_leaf_count = 0;
        /// @brief Global-to-leaf hyperparameter bindings in depth-first left-to-right order.
        std::vector<ParameterBinding> bindings;
        /// @brief Root compiled AST node.
        Term root;
        /// @brief Input coordinate requirement inferred across all leaves.
        CoordMode coord_mode = CoordMode::Either;
        /// @brief Minimum number of nested `n x n` (or `n1 x n2`) buffers needed for tree evaluation.
        std::size_t nested_depth = 0;
        /// @brief Exponential evaluation backend used by built-in leaves.
        /// @brief True if at least one leaf can consume scalar squared-distance caches.
        bool reads_dist = false;
        /// @brief True if at least one leaf can consume packed per-dimension ARD squared differences.
        bool needs_ard = false;

        /// @brief Default-constructs an empty compiled implementation.
        Impl() = default;

        /// @brief Copy-constructs a compiled implementation iteratively so deep ASTs do not overflow the stack.
        /// @param[in] other Source compiled implementation.
        Impl(const Impl& other) :
            leaves(other.leaves),
            cached_ls(other.cached_ls),
            leaf_ard_slots(other.leaf_ard_slots),
            leaf_dims(other.leaf_dims),
            ard_leaf_count(other.ard_leaf_count),
            bindings(other.bindings),
            root(clone_term_iterative(other.root)),
            coord_mode(other.coord_mode),
            nested_depth(other.nested_depth),
            reads_dist(other.reads_dist),
            needs_ard(other.needs_ard)
        {
        }

        /// @brief Move-constructs a compiled implementation.
        Impl(Impl&&) noexcept = default;

        /// @brief Copy-assigns a compiled implementation iteratively.
        /// @param[in] other Source compiled implementation.
        /// @return Reference to *this.
        Impl& operator=(const Impl& other)
        {
            if (this == &other)
            {
                return *this;
            }
            Impl copy(other);
            *this = std::move(copy);
            return *this;
        }

        /// @brief Move-assigns a compiled implementation.
        /// @return Reference to *this.
        Impl& operator=(Impl&&) noexcept = default;

        /// @brief Destroys the compiled AST iteratively to keep stack depth O(1) on deep trees.
        ~Impl() noexcept { destroy_term_iterative(root); }

        /// @brief Iteratively deep-copies a compiled Term tree without recursive calls.
        /// @param[in] src Root compiled term to clone.
        /// @return Cloned compiled term.
        [[nodiscard]] static Term clone_term_iterative(const Term& src)
        {
            if (const auto* leaf = std::get_if<LeafRef>(&src))
            {
                return *leaf;
            }

            struct Frame
            {
                const std::vector<Term>* src_terms;
                std::size_t idx;
                bool is_sum;
                std::size_t param_begin;
                std::size_t param_end;
                std::vector<Term> dst_terms;
            };

            std::vector<Frame> stack;
            auto push_composite = [&stack](const Term& t)
            {
                if (const auto* s = std::get_if<SumTerm>(&t))
                {
                    stack.push_back(
                        Frame{
                            .src_terms = &s->terms,
                            .idx = 0U,
                            .is_sum = true,
                            .param_begin = s->param_begin,
                            .param_end = s->param_end,
                            .dst_terms = {},
                        }
                    );
                    stack.back().dst_terms.reserve(s->terms.size());
                }
                else
                {
                    const auto& p = std::get<ProductTerm>(t);
                    stack.push_back(
                        Frame{
                            .src_terms = &p.terms,
                            .idx = 0U,
                            .is_sum = false,
                            .param_begin = p.param_begin,
                            .param_end = p.param_end,
                            .dst_terms = {},
                        }
                    );
                    stack.back().dst_terms.reserve(p.terms.size());
                }
            };
            push_composite(src);
            while (true)
            {
                auto& top = stack.back();
                if (top.idx >= top.src_terms->size())
                {
                    Term finished = top.is_sum ? Term(
                                                     SumTerm{
                                                         .terms = std::move(top.dst_terms),
                                                         .param_begin = top.param_begin,
                                                         .param_end = top.param_end,
                                                     }
                                                 )
                                               : Term(
                                                     ProductTerm{
                                                         .terms = std::move(top.dst_terms),
                                                         .param_begin = top.param_begin,
                                                         .param_end = top.param_end,
                                                     }
                                                 );
                    stack.pop_back();
                    if (stack.empty())
                    {
                        return finished;
                    }
                    stack.back().dst_terms.push_back(std::move(finished));
                    continue;
                }
                const Term& child = (*top.src_terms)[top.idx++];
                if (const auto* leaf = std::get_if<LeafRef>(&child))
                {
                    top.dst_terms.push_back(*leaf);
                }
                else
                {
                    push_composite(child);
                }
            }
        }

        /// @brief Iteratively destroys nested SumTerm/ProductTerm subtrees without recursive calls.
        /// @param[in,out] target Root compiled term to drain.
        static void destroy_term_iterative(Term& target) noexcept
        {
            std::vector<Term> pending;
            try
            {
                pending.push_back(std::move(target));
                while (!pending.empty())
                {
                    Term cur = std::move(pending.back());
                    pending.pop_back();
                    if (auto* s = std::get_if<SumTerm>(&cur))
                    {
                        for (auto& child : s->terms)
                        {
                            pending.push_back(std::move(child));
                        }
                        s->terms.clear();
                    }
                    else if (auto* p = std::get_if<ProductTerm>(&cur))
                    {
                        for (auto& child : p->terms)
                        {
                            pending.push_back(std::move(child));
                        }
                        p->terms.clear();
                    }
                }
            }
            catch (...)
            {
                // Fallback to bounded cleanup if OOM occurs while draining; noexcept boundary must not throw.
                return;
            }
        }

        /// @brief Refreshes `cached_ls` snapshots from current ARD leaf hyperparameters.
        /// @details Populates per-leaf vectors for ARD leaves and clears non-ARD entries so hot-path evaluation reads
        /// contiguous spans without calling `lengthscales()` allocations.
        void refresh_cached_ls() { detail::refresh_cached_ls_entries(leaves, cached_ls); }

        /// @brief Validates that populated distance and ARD caches match the shape of point matrix `x`.
        /// @details Checks square distance cache dimensions `(n, n)`, ARD point count `n`, ARD feature count `d`, and
        /// packed triangular length `d * n * (n + 1) / 2`.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @param[in] cache Precomputed distance and ARD cache to validate.
        /// @return Empty expected on compatibility, or length/dimension mismatch error.
        /// @retval GprErrorCode::LengthMismatch If cached distance or ARD packed lengths disagree with `x.rows()`.
        /// @retval GprErrorCode::DimensionMismatch If `cache.num_dims() != x.cols()`.
        [[nodiscard]] std::expected<void, GprError> validate_cache_shape(
            MatrixRef<T> x, const DistanceCache<T>& cache
        ) const
        {
            if (cache.has_dist())
            {
                const auto dist = cache.dist_view();
                if (dist.rows() != x.rows() || dist.cols() != x.rows())
                {
                    return std::unexpected(GprError::length_mismatch("distance cache shape mismatch"));
                }
            }
            if (cache.has_ard())
            {
                if (cache.num_points() != x.rows())
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache row count mismatch"));
                }
                if (cache.num_dims() != x.cols())
                {
                    return std::unexpected(GprError::dimension_mismatch(cache.num_dims(), x.cols()));
                }
                const std::size_t per_dim = (x.rows() * (x.rows() + 1U)) / 2U;
                if (cache.ard_packed().size() != cache.num_dims() * per_dim)
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache length mismatch"));
                }
            }
            return {};
        }

        /// @brief Returns the half-open global parameter range `[begin, end)` owned by `term`.
        /// @details Inspects `LeafRef`, `SumTerm`, or `ProductTerm` variant fields.
        /// @param[in] term Compiled AST node.
        /// @return Pair `(begin, end)` of global parameter indices.
        static std::pair<std::size_t, std::size_t> param_range(const Term& term) noexcept
        {
            if (const auto* leaf = std::get_if<LeafRef>(&term))
            {
                return {leaf->param_begin, leaf->param_begin + leaf->param_count};
            }
            if (const auto* s = std::get_if<SumTerm>(&term))
            {
                return {s->param_begin, s->param_end};
            }
            if (const auto* p = std::get_if<ProductTerm>(&term))
            {
                return {p->param_begin, p->param_end};
            }
            return {0, 0};
        }

        /// @brief Checks whether global hyperparameter index `param_idx` lies inside `term`'s subtree.
        /// @details Evaluates `param_idx >= begin && param_idx < end` using `param_range`.
        /// @param[in] term Compiled AST node.
        /// @param[in] param_idx Global hyperparameter index to query.
        /// @return True if `term` owns `param_idx`.
        static bool contains_param(const Term& term, std::size_t param_idx) noexcept
        {
            const auto [begin, end] = param_range(term);
            return param_idx >= begin && param_idx < end;
        }

        /// @brief Computes the nested intermediate buffer depth required to evaluate `term` without allocation.
        /// @details Leaf terms require depth 0 (they evaluate directly into caller-provided `out` or `scratch`); each
        /// non-leaf child adds one nested level above its own required depth.
        /// @param[in] term Compiled AST node.
        /// @return Maximum nested buffer depth required across all subtrees of `term`.
        static std::size_t compute_nested_depth(const Term& term) noexcept
        {
            struct DepthFrame
            {
                const Term* node;
                std::size_t depth;
            };

            std::vector<DepthFrame> work;
            std::size_t max_depth = 0U;
            try
            {
                work.push_back(DepthFrame{.node = &term, .depth = 0U});
                while (!work.empty())
                {
                    const DepthFrame cur = work.back();
                    work.pop_back();
                    const std::vector<Term>* children = nullptr;
                    if (const auto* s = std::get_if<SumTerm>(cur.node))
                    {
                        children = &s->terms;
                    }
                    else if (const auto* p = std::get_if<ProductTerm>(cur.node))
                    {
                        children = &p->terms;
                    }
                    else
                    {
                        continue;
                    }
                    for (const auto& child : *children)
                    {
                        if (!std::holds_alternative<LeafRef>(child))
                        {
                            const std::size_t child_depth = cur.depth + 1U;
                            max_depth = std::max(max_depth, child_depth);
                            work.push_back(DepthFrame{.node = &child, .depth = child_depth});
                        }
                    }
                }
            }
            catch (...)
            {
                return max_depth;
            }
            return max_depth;
        }

        /// @brief Iteratively compiles a `KernelSpec` AST into a flattened `Term` tree.
        /// @details Uses explicit work and flatten stacks so deep alternating sum/product trees do not overflow
        /// small thread stacks, while preserving strict depth-first left-to-right leaf and parameter ordering.
        /// @param[in] spec Root kernel specification node.
        /// @param[in,out] out_leaves Destination vector of compiled leaf objects.
        /// @param[in,out] out_bindings Destination vector of global hyperparameter bindings.
        /// @param[in,out] next_param_idx Running global parameter counter.
        /// @return Compiled `Term` tree.
        static Term compile_node(
            const KernelSpec& spec,
            std::vector<KernelLeaf>& out_leaves,
            std::vector<ParameterBinding>& out_bindings,
            std::size_t& next_param_idx
        )
        {
            enum class FrameKind : std::uint8_t
            {
                Sum,
                Product,
            };

            struct CompileFrame
            {
                FrameKind kind;
                std::vector<Term> terms;
                std::size_t param_begin;
            };

            struct WorkItem
            {
                const KernelSpec* node{nullptr};
                bool close_frame{false};
            };

            std::vector<CompileFrame> frames;
            std::vector<WorkItem> work;
            std::vector<const KernelSpec*> flatten;
            Term root;

            auto emit_term = [&frames, &root](Term&& t)
            {
                if (frames.empty())
                {
                    root = std::move(t);
                }
                else
                {
                    frames.back().terms.push_back(std::move(t));
                }
            };

            work.push_back(WorkItem{.node = &spec, .close_frame = false});
            while (!work.empty())
            {
                const WorkItem item = work.back();
                work.pop_back();

                if (item.close_frame)
                {
                    CompileFrame done = std::move(frames.back());
                    frames.pop_back();
                    if (done.kind == FrameKind::Sum)
                    {
                        emit_term(
                            SumTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx,
                            }
                        );
                    }
                    else
                    {
                        emit_term(
                            ProductTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx,
                            }
                        );
                    }
                    continue;
                }

                const KernelSpec& cur = *item.node;
                if (const auto* leaf = std::get_if<KernelLeaf>(&cur.node_))
                {
                    const std::size_t leaf_idx = out_leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(*leaf);
                    out_leaves.push_back(*leaf);
                    // Bind all hyperparameters of this leaf consecutively in depth-first left-to-right order.
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out_bindings.push_back(
                            ParameterBinding{
                                .index = next_param_idx++,
                                .leaf_id = leaf_idx,
                                .local_index = local,
                            }
                        );
                    }
                    emit_term(LeafRef{.leaf_idx = leaf_idx, .param_begin = p_begin, .param_count = p_count});
                    continue;
                }

                const bool is_sum = std::holds_alternative<KernelSpec::SumNode>(cur.node_);
                frames.push_back(
                    CompileFrame{
                        .kind = is_sum ? FrameKind::Sum : FrameKind::Product,
                        .terms = {},
                        .param_begin = next_param_idx,
                    }
                );
                work.push_back(WorkItem{.node = nullptr, .close_frame = true});

                // Flatten nested binary sums/products into work in reverse order so popping visits left-to-right.
                flatten.push_back(&cur);
                while (!flatten.empty())
                {
                    const KernelSpec* f = flatten.back();
                    flatten.pop_back();
                    if (is_sum)
                    {
                        if (const auto* s = std::get_if<KernelSpec::SumNode>(&f->node_))
                        {
                            flatten.push_back(s->lhs.get());
                            flatten.push_back(s->rhs.get());
                            continue;
                        }
                    }
                    else
                    {
                        if (const auto* p = std::get_if<KernelSpec::ProductNode>(&f->node_))
                        {
                            flatten.push_back(p->lhs.get());
                            flatten.push_back(p->rhs.get());
                            continue;
                        }
                    }
                    work.push_back(WorkItem{.node = f, .close_frame = false});
                }
            }
            return root;
        }

        /// @brief Verifies that every ARD leaf in `leaves` expects `x_dim` input features.
        /// @details Checks `RbfArdKernel`, `MaternArdKernel`, and `RationalQuadraticArdKernel` lengthscale counts.
        /// @param[in] x_dim Feature dimensionality of the point coordinate matrix.
        /// @return Empty expected on match, or dimension-mismatch error.
        /// @retval GprErrorCode::DimensionMismatch If any ARD leaf expects a different feature count.
        [[nodiscard]] std::expected<void, GprError> validate_ard_dims(std::size_t x_dim) const
        {
            for (const auto& leaf : leaves)
            {
                std::size_t expected_dim = 0;
                if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
                {
                    expected_dim = k->num_params();
                }
                else if (const auto* k_m = std::get_if<MaternArdKernel>(&leaf))
                {
                    expected_dim = k_m->num_params();
                }
                else if (const auto* k_rq = std::get_if<RationalQuadraticArdKernel>(&leaf))
                {
                    // Subtract the scalar alpha parameter without allocating lengthscales() on the hot path.
                    expected_dim = k_rq->num_params() - 1U;
                }
                if (expected_dim > 0 && x_dim != expected_dim)
                {
                    return std::unexpected(GprError::dimension_mismatch(x_dim, expected_dim));
                }
            }
            return {};
        }

        /// @brief Validates kernel mode compatibility, dimensions, and finiteness for squared-distance calls.
        /// @details Rejects kernels with coordinate-only leaves (`Points` or `Mixed`), enforces non-empty and optional
        /// squareness constraints on `dist`, verifies matching `out` shape, and scans the active region of `dist` for
        /// finite values.
        /// @param[in] dist Input squared-distance matrix view.
        /// @param[in] out Reference output matrix view.
        /// @param[in] uplo Active matrix triangle when `square == true`.
        /// @param[in] square True for square self-covariance/derivative calls, false for cross-covariance calls.
        /// @return Empty expected on success, or mode/empty/shape/finiteness error.
        /// @retval GprErrorCode::UnsupportedKernelOperation If the compiled tree depends on raw coordinates.
        /// @retval GprErrorCode::EmptyInput If `dist` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `square && dist.rows() != dist.cols()` or `out` shape mismatches.
        /// @retval GprErrorCode::NonFiniteInput If any accessed entry of `dist` is non-finite.
        [[nodiscard]] std::expected<void, GprError> validate_dist_call(
            MatrixRef<T> dist, MatrixRef<T> out, Triangle uplo, bool square
        ) const
        {
            // Reject distance-only evaluation when any leaf requires coordinate vectors.
            if (coord_mode == CoordMode::Points || coord_mode == CoordMode::Mixed)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "coordinate-dependent kernel cannot be evaluated from squared distances"
                    )
                );
            }
            if (dist.rows() == 0 || dist.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (square && dist.rows() != dist.cols())
            {
                return std::unexpected(
                    GprError::length_mismatch("distance matrix for square evaluation must be square")
                );
            }
            if (out.rows() != dist.rows() || out.cols() != dist.cols())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            const std::size_t n_rows = dist.rows();
            const std::size_t n_cols = dist.cols();
            if (!square && dist.is_contiguous())
            {
                if (!detail::all_finite_slice(dist.data(), n_rows * n_cols))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < n_cols; ++col)
            {
                const std::size_t row_begin = (square && uplo == Triangle::Lower) ? col : 0U;
                const std::size_t row_end = (square && uplo == Triangle::Upper) ? (col + 1U) : n_rows;
                if (!detail::all_finite_slice(&dist(row_begin, col), row_end - row_begin))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates point matrix emptiness, square output shape, and ARD feature dimensionality.
        /// @details Checks structural preconditions without scanning coordinate values; callers performing full-matrix
        /// evaluation follow up with `require_matrix_finite_simd(x)`.
        /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
        /// @param[in] out Reference square output matrix of shape `(n, n)`.
        /// @return Empty expected on success, or shape/dimension validation error.
        /// @retval GprErrorCode::EmptyInput If `x` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` is not `(x.rows(), x.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If `x.cols()` mismatches an ARD leaf's dimensionality.
        [[nodiscard]] std::expected<void, GprError> validate_points_shape(MatrixRef<T> x, MatrixRef<T> out) const
        {
            if (x.rows() == 0 || x.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != x.rows() || out.cols() != x.rows())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            return validate_ard_dims(x.cols());
        }

        /// @brief Validates point matrix shape, square output shape, ARD dimensions, and coordinate finiteness.
        /// @details Enforces empty -> shape -> ARD dimension -> finite scan order before point-based tree evaluation.
        /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
        /// @param[in] out Reference square output matrix of shape `(n, n)`.
        /// @return Empty expected on success, or validation error.
        /// @retval GprErrorCode::EmptyInput If `x` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` is not `(x.rows(), x.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If `x.cols()` mismatches an ARD leaf's dimensionality.
        /// @retval GprErrorCode::NonFiniteInput If any entry in `x` is non-finite.
        [[nodiscard]] std::expected<void, GprError> validate_points_call(MatrixRef<T> x, MatrixRef<T> out) const
        {
            if (auto shape = validate_points_shape(x, out); !shape.has_value())
            {
                return shape;
            }
            return require_matrix_finite_simd(x);
        }

        /// @brief Validates point matrices `x1` and `x2` and rectangular output `out` for cross-covariance evaluation.
        /// @details Enforces empty -> output shape -> matching feature dimension -> ARD dimension -> finiteness checks.
        /// @param[in] x1 First point matrix of shape `(n1, d)`.
        /// @param[in] x2 Second point matrix of shape `(n2, d)`.
        /// @param[in] out Reference output matrix of shape `(n1, n2)`.
        /// @return Empty expected on success, or validation error.
        /// @retval GprErrorCode::EmptyInput If `x1` or `x2` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` is not `(x1.rows(), x2.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If `x1.cols() != x2.cols()` or ARD leaf dimension mismatches.
        /// @retval GprErrorCode::NonFiniteInput If any entry in `x1` or `x2` is non-finite.
        [[nodiscard]] std::expected<void, GprError> validate_cross_points_call(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixRef<T> out
        ) const
        {
            if (x1.rows() == 0 || x1.cols() == 0 || x2.rows() == 0 || x2.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != x1.rows() || out.cols() != x2.rows())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            if (x1.cols() != x2.cols())
            {
                return std::unexpected(GprError::dimension_mismatch(x2.cols(), x1.cols()));
            }
            if (auto ard = validate_ard_dims(x1.cols()); !ard.has_value())
            {
                return ard;
            }
            if (auto f1 = require_matrix_finite_simd(x1); !f1.has_value())
            {
                return f1;
            }
            return require_matrix_finite_simd(x2);
        }

        // --- Evaluation helpers ---

        /// @brief Verifies that `nested` has enough buffer depth and element capacity for `level_idx`.
        /// @details Returns `GprErrorCode::WorkspaceTooSmall` without allocating if capacity is insufficient.
        /// @param[in,out] nested Caller-supplied nested buffer pool.
        /// @param[in] level_idx Required zero-based buffer level index.
        /// @param[in] rows Required row capacity.
        /// @param[in] cols Required column capacity.
        /// @return Empty expected when `nested` suffices, or workspace error.
        /// @retval GprErrorCode::WorkspaceTooSmall If depth or matrix dimensions are too small.
        [[nodiscard]] std::expected<void, GprError> ensure_nested(
            NestedBuffers<T>& nested, std::size_t level_idx, std::size_t rows, std::size_t cols
        ) const
        {
            if (nested.depth() <= level_idx || nested.rows() < rows || nested.cols() < cols)
            {
                return std::unexpected(GprError::workspace_too_small());
            }
            return {};
        }

        /// @brief Writes WorkspaceTooSmall into `err` out-of-line so recursive frames construct no `GprError`.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_workspace_too_small(std::optional<GprError>& err) noexcept
        {
            err = GprError::workspace_too_small();
            return false;
        }

        /// @brief Writes UnsupportedKernelOperation for an empty composite into `err` out-of-line.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_empty_composite(std::optional<GprError>& err)
        {
            err = GprError::unsupported_kernel_operation("composite kernel has no terms");
            return false;
        }

        /// @brief Writes IndexOutOfRange for a parameter index into `err` out-of-line.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_param_out_of_range(std::optional<GprError>& err)
        {
            err = GprError::index_out_of_range("kernel parameter index out of range");
            return false;
        }

        /// @brief Verifies that `nested` has enough buffer depth and element capacity without constructing expected.
        /// @param[in,out] nested Caller-supplied nested buffer pool.
        /// @param[in] level_idx Required zero-based buffer level index.
        /// @param[in] rows Required row capacity.
        /// @param[in] cols Required column capacity.
        /// @param[out] err Populated with WorkspaceTooSmall on failure.
        /// @return True when `nested` suffices, false otherwise.
        [[nodiscard]] bool ensure_nested_ok(
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::size_t rows,
            std::size_t cols,
            std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.depth() <= level_idx || nested.rows() < rows || nested.cols() < cols)
            {
                return fail_workspace_too_small(err);
            }
            return true;
        }

        /// @brief Assigns an error into `err` from a failed `std::expected` in an out-of-line helper.
        /// @param[in] res Failed expected result.
        /// @param[out] err Destination error slot.
        /// @return True if `res` succeeded, false after writing `err`.
        [[nodiscard]] static CXXGPR_NOINLINE bool capture_expected(
            std::expected<void, GprError>&& res, std::optional<GprError>& err
        ) noexcept
        {
            if (res.has_value())
            {
                return true;
            }
            err = std::move(res).error();
            return false;
        }

        /// @brief Invariant context passed by single reference across `eval_term_rec` calls.
        /// @tparam LeafEval Callable evaluating a single leaf term.
        template <typename LeafEval> struct TermEvalCtx
        {
            /// @brief Active matrix region (`Lower`, `Upper`, or `Full`).
            Triangle uplo;
            /// @brief Pre-allocated intermediate buffer pool for nested subtrees.
            NestedBuffers<T>& nested;
            /// @brief Out-of-line error slot populated on failure.
            std::optional<GprError>& err;
            /// @brief Leaf evaluator invoked out-of-line at leaves.
            const LeafEval& eval_leaf;
        };

        /// @brief Shared iterative AST evaluator parameterized by a leaf evaluation callback.
        /// @details Uses a compact inline frame stack (falling back to heap storage only beyond 16 levels) so deep
        /// alternating kernel trees stay well within tight thread stack budgets in Debug builds while keeping zero
        /// heap allocations on normal hot paths (including MSVC Debug).
        /// @tparam LeafEval Callable invoked as `eval_leaf(std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t
        /// depth, std::optional<GprError>& err)`.
        /// @param[in] root_term Root AST node to evaluate.
        /// @param[out] root_out Destination matrix view receiving the evaluation.
        /// @param[in,out] root_scratch Reusable matrix view for sibling leaf evaluation.
        /// @param[in] root_level_idx Initial nesting depth inside `ctx.nested`.
        /// @param[in] ctx Invariant evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        template <typename LeafEval>
        [[nodiscard]] bool eval_term_rec(
            const Term& root_term,
            const MatrixMut<T>& root_out,
            const MatrixMut<T>& root_scratch,
            std::size_t root_level_idx,
            const TermEvalCtx<LeafEval>& ctx
        ) const
        {
            struct EvalTermFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                std::size_t out_stride{0U};
                T* scratch_data{nullptr};
                std::size_t scratch_stride{0U};
                T* pending_rhs_data{nullptr};
                std::size_t pending_rhs_stride{0U};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                T scale{T{1}};
                bool is_sum{false};
                bool has_varying{false};
            };

            const std::size_t rows = root_out.rows();
            const std::size_t cols = root_out.cols();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<EvalTermFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<EvalTermFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const EvalTermFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> EvalTermFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out_data = root_out.data();
            std::size_t cur_out_stride = root_out.col_stride();
            T* cur_scratch_data = root_scratch.data();
            std::size_t cur_scratch_stride = root_scratch.col_stride();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;

                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    if (!ctx.eval_leaf(
                            leaf->leaf_idx, MatrixMut<T>(cur_out_data, rows, cols, cur_out_stride), cur_level, ctx.err
                        ))
                    {
                        return false;
                    }
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    EvalTermFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out_data;
                    frame.out_stride = cur_out_stride;
                    frame.scratch_data = cur_scratch_data;
                    frame.scratch_stride = cur_scratch_stride;
                    frame.level_idx = cur_level;
                    frame.is_sum = is_sum;
                    if (is_sum)
                    {
                        frame.child_idx = 1U;
                        push_frame(frame);
                        cur_term = &terms[0];
                        continue;
                    }
                    frame.scale = constant_scale(terms);
                    frame.child_idx = 0U;
                    frame.has_varying = false;
                    push_frame(frame);
                    has_completed = true;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    EvalTermFrame& top = top_frame();
                    const MatrixMut<T> out_mat(top.out_data, rows, cols, top.out_stride);
                    if (top.pending_rhs_data != nullptr)
                    {
                        const MatrixRef<T> rhs_ref(top.pending_rhs_data, rows, cols, top.pending_rhs_stride);
                        if (top.is_sum)
                        {
                            add_into(out_mat, rhs_ref, ctx.uplo);
                        }
                        else
                        {
                            mul_into(out_mat, rhs_ref, ctx.uplo);
                        }
                        top.pending_rhs_data = nullptr;
                    }

                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;

                    if (top.is_sum)
                    {
                        if (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs_data = top.scratch_data;
                                top.pending_rhs_stride = top.scratch_stride;
                                cur_term = &child;
                                cur_out_data = top.scratch_data;
                                cur_out_stride = top.scratch_stride;
                                cur_scratch_data = top.out_data;
                                cur_scratch_stride = top.out_stride;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_nested_ok(ctx.nested, top.level_idx, rows, cols, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.level(top.level_idx, rows, cols);
                                top.pending_rhs_data = buf.data();
                                top.pending_rhs_stride = buf.col_stride();
                                cur_term = &child;
                                cur_out_data = buf.data();
                                cur_out_stride = buf.col_stride();
                                cur_scratch_data = top.scratch_data;
                                cur_scratch_stride = top.scratch_stride;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                        }
                        else
                        {
                            pop_frame();
                        }
                    }
                    else
                    {
                        while (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (is_constant_term(child))
                            {
                                continue;
                            }
                            if (!top.has_varying)
                            {
                                top.has_varying = true;
                                top.pending_rhs_data = nullptr;
                                cur_term = &child;
                                cur_out_data = top.out_data;
                                cur_out_stride = top.out_stride;
                                cur_scratch_data = top.scratch_data;
                                cur_scratch_stride = top.scratch_stride;
                                cur_level = top.level_idx;
                            }
                            else if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs_data = top.scratch_data;
                                top.pending_rhs_stride = top.scratch_stride;
                                cur_term = &child;
                                cur_out_data = top.scratch_data;
                                cur_out_stride = top.scratch_stride;
                                cur_scratch_data = top.out_data;
                                cur_scratch_stride = top.out_stride;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_nested_ok(ctx.nested, top.level_idx, rows, cols, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.level(top.level_idx, rows, cols);
                                top.pending_rhs_data = buf.data();
                                top.pending_rhs_stride = buf.col_stride();
                                cur_term = &child;
                                cur_out_data = buf.data();
                                cur_out_stride = buf.col_stride();
                                cur_scratch_data = top.scratch_data;
                                cur_scratch_stride = top.scratch_stride;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                            break;
                        }
                        if (has_completed)
                        {
                            if (!top.has_varying)
                            {
                                fill_region(out_mat, top.scale, ctx.uplo);
                            }
                            else if (top.scale != T{1})
                            {
                                scale_region(out_mat, top.scale, ctx.uplo);
                            }
                            pop_frame();
                        }
                    }
                }
            }
        }

        /// @brief Evaluates one cross-distance leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] dist Rectangular squared-distance matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_cross_dist_step(
            std::size_t leaf_idx, MatrixRef<T> dist, MatrixMut<T> out, std::optional<GprError>& err
        ) const
        {
            return capture_expected(detail::leaf_apply_cross_dist(leaves[leaf_idx], dist, out), err);
        }

        /// @brief Recursive body of `eval_term_cross_dist` using `bool` + out-of-line error slot.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] dist Rectangular squared-distance matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] bool eval_term_cross_dist_rec(
            const Term& term,
            const MatrixRef<T>& dist,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &dist](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_cross_dist_step(leaf_idx, dist, dst, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .uplo = Triangle::Full,
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Recursively evaluates a compiled `Term` cross-covariance from rectangular squared distances.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] dist Rectangular squared-distance matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_dist(
            const Term& term,
            MatrixRef<T> dist,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_cross_dist_rec(term, dist, out, scratch, nested, level_idx, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one cross-points leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] x1 First point matrix.
        /// @param[in] x2 Second point matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_cross_points_step(
            std::size_t leaf_idx,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            NestedBuffers<T>& /*nested*/,
            std::size_t /*level_idx*/,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            return capture_expected(
                detail::leaf_apply_cross_points(kl, x1, x2, out, cached_ls[leaf_idx], true), err
            );
        }

        /// @brief Recursive body of `eval_term_cross_points` using `bool` + out-of-line error slot.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] x1 First point matrix.
        /// @param[in] x2 Second point matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] bool eval_term_cross_points_rec(
            const Term& term,
            const MatrixRef<T>& x1,
            const MatrixRef<T>& x2,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &x1, &x2, &nested](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t depth, std::optional<GprError>& e
                )
            {
                return eval_leaf_cross_points_step(leaf_idx, x1, x2, dst, nested, depth, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .uplo = Triangle::Full,
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Recursively evaluates a compiled `Term` cross-covariance from two point coordinate matrices.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] x1 First point matrix.
        /// @param[in] x2 Second point matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Reusable scratch matrix.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in] level_idx Current nesting depth inside `nested`.
        /// @return Empty expected on success, or workspace/evaluation error.
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_points(
            const Term& term,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_cross_points_rec(term, x1, x2, out, scratch, nested, level_idx, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Writes LengthMismatch for an undersized diagonal scratch buffer out-of-line.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_diag_scratch_too_small(std::optional<GprError>& err)
        {
            err = GprError::length_mismatch("diagonal evaluation scratch buffer is too small");
            return false;
        }

        /// @brief Evaluates one diagonal leaf out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] leaf_idx Leaf index into `leaves`.
        /// @param[in] x Input point coordinate matrix.
        /// @param[out] out Output diagonal span.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing `err`.
        [[nodiscard]] CXXGPR_NOINLINE bool fill_diag_leaf_step(
            std::size_t leaf_idx, const MatrixRef<T>& x, std::span<T> out, std::optional<GprError>& err
        ) const
        {
            return capture_expected(detail::leaf_fill_diag(leaves[leaf_idx], x, out, cached_ls[leaf_idx]), err);
        }

        /// @brief Invariant context for `eval_fill_diag_rec` to keep recursive stack frames minimal.
        struct FillDiagCtx
        {
            /// @brief Input point coordinate matrix.
            MatrixRef<T> x;
            /// @brief Caller-supplied scratch vector sliced by recursion level.
            std::span<T> scratch_vec;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Iterative body of `eval_fill_diag` with bounded stack usage on deep kernel trees.
        /// @param[in] root_term Root compiled AST node.
        /// @param[out] root_out Output diagonal span of length `n`.
        /// @param[in] root_level_idx Initial nesting depth into `ctx.scratch_vec`.
        /// @param[in] ctx Invariant diagonal evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_fill_diag_rec(
            const Term& root_term, std::span<T> root_out, std::size_t root_level_idx, const FillDiagCtx& ctx
        ) const
        {
            struct DiagFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                T* pending_sub{nullptr};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                bool is_sum{false};
            };

            const std::size_t n = root_out.size();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<DiagFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<DiagFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const DiagFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> DiagFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out = root_out.data();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;
                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    if (!fill_diag_leaf_step(leaf->leaf_idx, ctx.x, std::span<T>(cur_out, n), ctx.err))
                    {
                        return false;
                    }
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    DiagFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out;
                    frame.level_idx = cur_level;
                    frame.child_idx = 1U;
                    frame.is_sum = is_sum;
                    push_frame(frame);
                    cur_term = &terms[0];
                    continue;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    DiagFrame& top = top_frame();
                    if (top.pending_sub != nullptr)
                    {
                        for (std::size_t idx = 0U; idx < n; ++idx)
                        {
                            if (top.is_sum)
                            {
                                top.out_data[idx] += top.pending_sub[idx];
                            }
                            else
                            {
                                top.out_data[idx] *= top.pending_sub[idx];
                            }
                        }
                        top.pending_sub = nullptr;
                    }
                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;
                    if (top.child_idx < terms.size())
                    {
                        const std::size_t slice_offset = top.level_idx * n;
                        if (ctx.scratch_vec.size() < slice_offset + n)
                        {
                            return fail_diag_scratch_too_small(ctx.err);
                        }
                        T* sub_ptr = ctx.scratch_vec.data() + slice_offset;
                        top.pending_sub = sub_ptr;
                        cur_term = &terms[top.child_idx++];
                        cur_out = sub_ptr;
                        cur_level = top.level_idx + 1U;
                        has_completed = false;
                    }
                    else
                    {
                        pop_frame();
                    }
                }
            }
        }

        /// @brief Recursively evaluates the self-covariance diagonal $k(x_i, x_i)$ of a compiled `Term`.
        /// @param[in] term Compiled AST node.
        /// @param[in] x Input point coordinate matrix of shape `(n, d)`.
        /// @param[out] out Output diagonal span of length `n`.
        /// @param[in,out] scratch_vec Caller-supplied scratch vector sliced by recursion level.
        /// @param[in] level_idx Current nesting depth into `scratch_vec`.
        /// @return Empty expected on success, or workspace/evaluation error.
        /// @retval GprErrorCode::LengthMismatch If `scratch_vec` is shorter than `(level_idx + 1) * out.size()`.
        [[nodiscard]] std::expected<void, GprError> eval_fill_diag(
            const Term& term, MatrixRef<T> x, std::span<T> out, std::span<T> scratch_vec, std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const FillDiagCtx ctx{
                .x = x,
                .scratch_vec = scratch_vec,
                .err = err,
            };
            if (!eval_fill_diag_rec(term, out, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Validates squared-distance matrix and destination RFP view before distance-only evaluation.
        /// @param[in] dist Symmetric n x n lower-triangular squared-distance matrix.
        /// @param[in] out Destination normal lower RFP view of order n.
        /// @return Empty expected on success, or GprError on mode, shape, or finiteness failure.
        [[nodiscard]] bool is_constant_term(const Term& term) const noexcept
        {
            const auto* ref = std::get_if<LeafRef>(&term);
            return ref != nullptr && std::holds_alternative<ConstantKernel>(leaves[ref->leaf_idx]);
        }

        [[nodiscard]] T constant_scale(std::span<const Term> terms) const noexcept
        {
            T scale = T{1};
            for (const auto& child : terms)
            {
                if (const auto* ref = std::get_if<LeafRef>(&child))
                {
                    if (const auto* ck = std::get_if<ConstantKernel>(&leaves[ref->leaf_idx]))
                    {
                        scale *= static_cast<T>(ck->constant());
                    }
                }
            }
            return scale;
        }

        [[nodiscard]] std::expected<void, GprError> validate_rfp_dist_call(MatrixRef<T> dist, RfpRef<T> out) const
        {
            if (coord_mode == CoordMode::Points || coord_mode == CoordMode::Mixed)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "coordinate-dependent kernel cannot be evaluated from squared distances"
                    )
                );
            }
            if (dist.rows() == 0U || dist.cols() == 0U || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (dist.rows() != dist.cols())
            {
                return std::unexpected(
                    GprError::length_mismatch("distance matrix for square evaluation must be square")
                );
            }
            if (out.order() != dist.rows())
            {
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            const std::size_t n = dist.rows();
            for (std::size_t col = 0U; col < n; ++col)
            {
                if (!detail::all_finite_slice(&dist(col, col), n - col))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates coordinate matrix shape, RFP output order, and ARD dimensions without scanning entries.
        /// @param[in] x Column-major n x d coordinate matrix.
        /// @param[in] out Destination normal lower RFP view of order n.
        /// @return Empty expected on success, or GprError on empty, order, or ARD dimension mismatch.
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points_shape(MatrixRef<T> x, RfpRef<T> out) const
        {
            if (x.rows() == 0U || x.cols() == 0U || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.order() != x.rows())
            {
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            return validate_ard_dims(x.cols());
        }

        /// @brief Validates coordinate matrix shape, ARD dimensions, and elementwise finiteness for RFP calls.
        /// @param[in] x Column-major n x d coordinate matrix.
        /// @param[in] out Destination normal lower RFP view of order n.
        /// @return Empty expected on success, or GprError on shape or finiteness failure.
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points_call(MatrixRef<T> x, RfpRef<T> out) const
        {
            if (auto shape = validate_rfp_points_shape(x, out); !shape.has_value())
            {
                return shape;
            }
            return require_matrix_finite_simd(x);
        }

        /// @brief Checks that nested RFP buffer pool covers `level_idx` for matrix order `order`.
        /// @param[in] nested Nested buffer pool to verify.
        /// @param[in] level_idx Required nested slot index.
        /// @param[in] order Matrix order `n`.
        /// @param[out] err Error slot populated on insufficient capacity.
        /// @return True when capacity suffices, false after setting `err`.
        [[nodiscard]] bool ensure_rfp_nested_ok(
            NestedBuffers<T>& nested, std::size_t level_idx, std::size_t order, std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.rfp_depth() <= level_idx || nested.rfp_stride() < rfp_size(order))
            {
                return fail_workspace_too_small(err);
            }
            return true;
        }

        /// @brief Context bundle passed across recursive RFP kernel evaluation calls.
        /// @tparam LeafEval Callable evaluating a single leaf into an RFP destination view.
        template <typename LeafEval> struct RfpEvalCtx
        {
            /// @brief Pre-allocated nested buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Shared optional error slot capturing the first failure.
            std::optional<GprError>& err;
            /// @brief Leaf evaluation callback invoked for LeafRef nodes.
            const LeafEval& eval_leaf;
        };

        /// @brief Iteratively evaluates a kernel term tree into normal lower RFP storage.
        /// @details Uses a compact inline frame stack (falling back to heap storage only beyond 16 levels) so deep
        /// alternating kernel trees stay well within tight thread stack budgets in Debug builds while keeping zero
        /// heap allocations on normal hot paths (including MSVC Debug).
        /// @tparam LeafEval Callable evaluating a leaf node into `out`.
        /// @param[in] root_term Root AST term node.
        /// @param[out] root_out Normal lower RFP destination buffer.
        /// @param[in,out] root_scratch Temporary non-aliasing RFP buffer.
        /// @param[in] root_level_idx Initial nested recursion depth.
        /// @param[in] ctx Shared evaluation context.
        /// @return True on success, false if `ctx.err` captured a failure.
        template <typename LeafEval>
        [[nodiscard]] bool eval_term_rfp_rec(
            const Term& root_term,
            const RfpMut<T>& root_out,
            const RfpMut<T>& root_scratch,
            std::size_t root_level_idx,
            const RfpEvalCtx<LeafEval>& ctx
        ) const
        {
            struct EvalRfpFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                T* scratch_data{nullptr};
                T* pending_rhs{nullptr};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                T scale{T{1}};
                bool is_sum{false};
                bool has_varying{false};
            };

            const std::size_t n = root_out.order();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<EvalRfpFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<EvalRfpFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const EvalRfpFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> EvalRfpFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out = root_out.data();
            T* cur_scratch = root_scratch.data();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;

                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    if (!ctx.eval_leaf(leaf->leaf_idx, RfpMut<T>(cur_out, n), cur_level, ctx.err))
                    {
                        return false;
                    }
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    EvalRfpFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out;
                    frame.scratch_data = cur_scratch;
                    frame.level_idx = cur_level;
                    frame.is_sum = is_sum;
                    if (is_sum)
                    {
                        frame.child_idx = 1U;
                        frame.pending_rhs = nullptr;
                        push_frame(frame);
                        cur_term = &terms[0];
                        continue;
                    }
                    frame.scale = constant_scale(terms);
                    frame.child_idx = 0U;
                    frame.has_varying = false;
                    frame.pending_rhs = nullptr;
                    push_frame(frame);
                    has_completed = true;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    EvalRfpFrame& top = top_frame();
                    const RfpMut<T> out_rfp(top.out_data, n);
                    if (top.pending_rhs != nullptr)
                    {
                        if (top.is_sum)
                        {
                            detail::add_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        else
                        {
                            detail::mul_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        top.pending_rhs = nullptr;
                    }

                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;

                    if (top.is_sum)
                    {
                        if (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs = top.scratch_data;
                                cur_term = &child;
                                cur_out = top.scratch_data;
                                cur_scratch = top.out_data;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_rfp_nested_ok(ctx.nested, top.level_idx, n, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.rfp_level(top.level_idx, n);
                                top.pending_rhs = buf.data();
                                cur_term = &child;
                                cur_out = buf.data();
                                cur_scratch = top.scratch_data;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                        }
                        else
                        {
                            pop_frame();
                        }
                    }
                    else
                    {
                        while (top.child_idx < terms.size())
                        {
                            const Term& child = terms[top.child_idx++];
                            if (is_constant_term(child))
                            {
                                continue;
                            }
                            if (!top.has_varying)
                            {
                                top.has_varying = true;
                                top.pending_rhs = nullptr;
                                cur_term = &child;
                                cur_out = top.out_data;
                                cur_scratch = top.scratch_data;
                                cur_level = top.level_idx;
                            }
                            else if (std::holds_alternative<LeafRef>(child))
                            {
                                top.pending_rhs = top.scratch_data;
                                cur_term = &child;
                                cur_out = top.scratch_data;
                                cur_scratch = top.out_data;
                                cur_level = top.level_idx;
                            }
                            else
                            {
                                if (!ensure_rfp_nested_ok(ctx.nested, top.level_idx, n, ctx.err))
                                {
                                    return false;
                                }
                                const auto buf = ctx.nested.rfp_level(top.level_idx, n);
                                top.pending_rhs = buf.data();
                                cur_term = &child;
                                cur_out = buf.data();
                                cur_scratch = top.scratch_data;
                                cur_level = top.level_idx + 1U;
                            }
                            has_completed = false;
                            break;
                        }
                        if (has_completed)
                        {
                            if (!top.has_varying)
                            {
                                detail::fill_rfp(out_rfp, top.scale);
                            }
                            else if (top.scale != T{1})
                            {
                                detail::scale_rfp(out_rfp, top.scale);
                            }
                            pop_frame();
                        }
                    }
                }
            }
        }

        /// @brief Evaluates one kernel leaf from squared distances into RFP storage.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] dist n x n squared-distance matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense scratch pool used if the leaf is custom.
        /// @param[out] err Shared error slot.
        /// @return True on success, false when `err` records a failure.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_dist_rfp_step(
            std::size_t leaf_idx,
            MatrixRef<T> dist,
            RfpMut<T> out,
            NestedBuffers<T>& /*nested*/,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            return capture_expected(detail::leaf_apply_dist_rfp(kl, dist, out), err);
        }

        /// @brief Evaluates one coordinate kernel leaf into RFP storage while optionally capturing ARD $s^2$.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] x Column-major n x d coordinate matrix.
        /// @param[in] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense nested buffer pool used for custom leaves.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] ard_s2_buf Optional buffer capturing RFP-ordered ARD $s^2$.
        /// @param[in,out] ard_s2_ready Readiness byte flags updated when ARD $s^2$ is captured.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_leaf_at_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            RfpMut<T> out,
            NestedBuffers<T>& /*nested*/,
            const DistanceCache<T>* cache = nullptr,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (cache != nullptr && cache->has_dist() && leaf_reads_distances(kl))
            {
                const MatrixRef<T> dv = cache->dist_view();
                    return detail::leaf_apply_dist_rfp(kl, dv, out);
            }
            if (leaf_needs_ard(kl))
            {
                std::span<T> out_ard_s2{};
                const std::size_t slot = leaf_ard_slots[leaf_idx];
                const std::size_t per_dim = rfp_size(x.rows());
                if (slot < ard_s2_ready.size() && per_dim > 0U && (ard_s2_buf.size() / per_dim) > slot)
                {
                    out_ard_s2 = ard_s2_buf.subspan(slot * per_dim, per_dim);
                }
                std::expected<void, GprError> res;
                if (cache != nullptr && cache->has_ard())
                {
                    res = detail::leaf_apply_ard_packed_rfp(
                        kl, cached_ls[leaf_idx], cache->ard_packed(), x.rows(), out, out_ard_s2
                    );
                }
                else
                {
                    res = detail::leaf_apply_points_rfp(kl, x, out, cached_ls[leaf_idx], out_ard_s2);
                }
                if (res.has_value() && !out_ard_s2.empty())
                {
                    ard_s2_ready[slot] = 1U;
                }
                return res;
            }
            return detail::leaf_apply_points_rfp(kl, x, out, cached_ls[leaf_idx]);
        }

        /// @brief Evaluates one coordinate leaf in RFP mode and captures any error into `err`.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] x Coordinate matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense nested scratch pool.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] ard_s2_buf Optional captured ARD $s^2$ buffer.
        /// @param[in,out] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @param[out] err Error slot.
        /// @return True on success, false on error.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_points_rfp_step(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            const DistanceCache<T>* cache,
            std::span<T> ard_s2_buf,
            std::span<std::uint8_t> ard_s2_ready,
            std::optional<GprError>& err
        ) const
        {
            return capture_expected(eval_leaf_at_rfp(leaf_idx, x, out, nested, cache, ard_s2_buf, ard_s2_ready), err);
        }

        /// @brief Recursively evaluates a coordinate kernel AST term into RFP storage.
        /// @param[in] term AST term node.
        /// @param[in] x Coordinate matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] scratch Non-aliasing RFP scratch view.
        /// @param[in,out] nested Nested buffer pool.
        /// @param[in] level_idx Recursion depth index.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] err Shared error slot.
        /// @param[out] ard_s2_buf Optional captured ARD $s^2$ buffer.
        /// @param[in,out] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @return True on success, false when `err` records a failure.
        [[nodiscard]] bool eval_term_points_rfp_rec(
            const Term& term,
            const MatrixRef<T>& x,
            const RfpMut<T>& out,
            const RfpMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache,
            std::optional<GprError>& err,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            const auto leaf_eval =
                [this, &x, &nested, cache, ard_s2_buf, ard_s2_ready](
                    std::size_t leaf_idx, const RfpMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_points_rfp_step(leaf_idx, x, dst, nested, cache, ard_s2_buf, ard_s2_ready, e);
            };
            const RfpEvalCtx<decltype(leaf_eval)> ctx{
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rfp_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief Evaluates a squared-distance kernel AST term into RFP storage.
        /// @param[in] term Root AST term.
        /// @param[in] dist Squared-distance matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] scratch Non-aliasing RFP scratch view.
        /// @param[in,out] nested Nested buffer pool.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_term_dist_rfp(
            const Term& term, MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const
        {
            std::optional<GprError> err;
            const auto leaf_eval =
                [this, &dist, &nested](
                    std::size_t leaf_idx, const RfpMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_dist_rfp_step(leaf_idx, dist, dst, nested, e);
            };
            const RfpEvalCtx<decltype(leaf_eval)> ctx{.nested = nested, .err = err, .eval_leaf = leaf_eval};
            if (!eval_term_rfp_rec(term, out, scratch, 0U, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates a coordinate kernel AST term into RFP storage.
        /// @param[in] term Root AST term.
        /// @param[in] x Coordinate matrix.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] scratch Non-aliasing RFP scratch view.
        /// @param[in,out] nested Nested buffer pool.
        /// @param[in] level_idx Initial nested level index.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] ard_s2_buf Optional captured ARD $s^2$ buffer.
        /// @param[in,out] ard_s2_ready Captured ARD $s^2$ readiness flags.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_term_points_rfp(
            const Term& term,
            MatrixRef<T> x,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache = nullptr,
            std::span<T> ard_s2_buf = {},
            std::span<std::uint8_t> ard_s2_ready = {}
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_points_rfp_rec(
                    term, x, out, scratch, nested, level_idx, cache, err, ard_s2_buf, ard_s2_ready
                ))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one coordinate leaf into RFP storage, incrementally updating ARD $s^2$ when enabled.
        /// @param[in] leaf_idx Leaf index.
        /// @param[in] x Coordinate matrix.
        /// @param[in] cache Optional precomputed distance/ARD cache.
        /// @param[out] out Normal lower RFP destination view.
        /// @param[in,out] nested Dense nested buffer pool.
        /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered ARD $s^2$ buffer.
        /// @param[in,out] prev_ls Baseline lengthscales matching `ard_s2_cache`.
        /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in,out] inc_steps Consecutive incremental delta updates applied.
        /// @param[in] commit_s2 True to commit accepted baseline updates into `ard_s2_cache`.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> eval_leaf_ard_incremental_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (leaf_needs_ard(kl))
            {
                const std::span<const T> ard_packed =
                    (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
                return detail::leaf_apply_ard_incremental_rfp(
                    kl, cached_ls[leaf_idx], x, ard_packed, x.rows(), out, ard_s2_cache, prev_ls, s2_valid,
                    inc_steps, commit_s2
                );
            }
            return eval_leaf_at_rfp(leaf_idx, x, out, nested, cache);
        }

        /// @brief Context passed when combining precomputed per-leaf RFP Gram matrices.
        struct CombineRfpCtx
        {
            /// @brief Span of immutable per-leaf RFP Gram views.
            std::span<const RfpRef<T>> leaf_grams;
            /// @brief Pre-allocated nested RFP buffer pool.
            NestedBuffers<T>& nested;
            /// @brief Error slot capturing the first composite combination failure.
            std::optional<GprError>& err;
        };

        /// @brief Iteratively combines precomputed leaf RFP Gram matrices according to sum/product AST nodes.
        /// @param[in] root_term Root AST node to combine.
        /// @param[out] root_out Normal lower RFP destination view.
        /// @param[in] root_level_idx Initial nested recursion depth.
        /// @param[in] ctx Combination context.
        /// @return True on success, false if `ctx.err` records an error.
        [[nodiscard]] bool eval_combine_rfp_rec(
            const Term& root_term, const RfpMut<T>& root_out, std::size_t root_level_idx, const CombineRfpCtx& ctx
        ) const
        {
            struct CombineFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                T* pending_rhs{nullptr};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                bool is_sum{false};
            };

            const std::size_t n = root_out.order();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<CombineFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<CombineFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const CombineFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> CombineFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out = root_out.data();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;
                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    detail::copy_rfp(RfpMut<T>(cur_out, n), ctx.leaf_grams[leaf->leaf_idx]);
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    CombineFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out;
                    frame.level_idx = cur_level;
                    frame.child_idx = 1U;
                    frame.is_sum = is_sum;
                    push_frame(frame);
                    cur_term = &terms[0];
                    continue;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    CombineFrame& top = top_frame();
                    const RfpMut<T> out_rfp(top.out_data, n);
                    if (top.pending_rhs != nullptr)
                    {
                        if (top.is_sum)
                        {
                            detail::add_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        else
                        {
                            detail::mul_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        top.pending_rhs = nullptr;
                    }
                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;
                    while (top.child_idx < terms.size())
                    {
                        const Term& child = terms[top.child_idx++];
                        if (const auto* leaf = std::get_if<LeafRef>(&child))
                        {
                            if (top.is_sum)
                            {
                                detail::add_rfp(out_rfp, ctx.leaf_grams[leaf->leaf_idx]);
                            }
                            else
                            {
                                detail::mul_rfp(out_rfp, ctx.leaf_grams[leaf->leaf_idx]);
                            }
                            continue;
                        }
                        if (!ensure_rfp_nested_ok(ctx.nested, top.level_idx, n, ctx.err))
                        {
                            return false;
                        }
                        const auto buf = ctx.nested.rfp_level(top.level_idx, n);
                        top.pending_rhs = buf.data();
                        cur_term = &child;
                        cur_out = buf.data();
                        cur_level = top.level_idx + 1U;
                        has_completed = false;
                        break;
                    }
                    if (has_completed)
                    {
                        pop_frame();
                    }
                }
            }
        }


    };

    // --- CompiledKernel<T> public methods ---

    /// @brief Constructs a compiled kernel from its private `Impl` state.
    /// @details Internal constructor invoked by `CompiledKernel::from_spec`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] impl Owning pointer to compiled AST state.
    template <KernelScalarConcept T>
    CompiledKernel<T>::CompiledKernel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief Move-constructs a `CompiledKernel<T>`.
    /// @details Transfers ownership of the internal `Impl` pointer without copying leaves or bindings.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Source compiled kernel moved from.
    template <KernelScalarConcept T> CompiledKernel<T>::CompiledKernel(CompiledKernel&& other) noexcept = default;

    /// @brief Move-assigns a `CompiledKernel<T>`.
    /// @details Transfers ownership of the internal `Impl` pointer without copying leaves or bindings.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Source compiled kernel moved from.
    /// @return Reference to `*this`.
    template <KernelScalarConcept T>
    CompiledKernel<T>& CompiledKernel<T>::operator=(CompiledKernel&& other) noexcept = default;

    /// @brief Destroys the `CompiledKernel<T>` and its private `Impl`.
    /// @details Defined out-of-line where `CompiledKernel<T>::Impl` is a complete type.
    /// @tparam T Storage floating-point scalar type.
    template <KernelScalarConcept T> CompiledKernel<T>::~CompiledKernel() = default;

    /// @brief Copy-constructs a `CompiledKernel<T>` with independent mutable leaf state.
    /// @details Deep-copies the compiled `Impl` AST, leaves, bindings, and cached lengthscales.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Compiled kernel instance to clone.
    template <KernelScalarConcept T>
    CompiledKernel<T>::CompiledKernel(const CompiledKernel& other) : impl_(std::make_unique<Impl>(*other.impl_))
    {
    }

    /// @brief Copy-assigns a `CompiledKernel<T>` with independent mutable leaf state.
    /// @details Deep-copies `other`'s `Impl` state while guarding against self-assignment.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Compiled kernel instance to clone.
    /// @return Reference to `*this`.
    template <KernelScalarConcept T> CompiledKernel<T>& CompiledKernel<T>::operator=(const CompiledKernel& other)
    {
        if (this != &other)
        {
            impl_ = std::make_unique<Impl>(*other.impl_);
        }
        return *this;
    }

    /// @brief Compiles a `KernelSpec` expression tree into a flattened `CompiledKernel<T>`.
    /// @details Flattens associative sums and products, derives `CoordMode`, `reads_distances`, `needs_ard_sq_diff`,
    /// `nested_depth` (adding one level when `CustomKernel` requires a temporary squared-distance matrix), and
    /// populates cached ARD lengthscale vectors.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] spec Declaration-layer kernel expression tree.
    /// @return Compiled execution-layer kernel instance.
    template <KernelScalarConcept T> CompiledKernel<T> CompiledKernel<T>::from_spec(const KernelSpec& spec)
    {
        auto impl = std::make_unique<Impl>();
        std::size_t next_param_idx = 0;
        impl->root = Impl::compile_node(spec, impl->leaves, impl->bindings, next_param_idx);
        // Infer tree-wide coordinate mode and cache compatibility flags across all compiled leaves.
        CoordMode mode = CoordMode::Either;
        bool has_custom_leaf = false;
        bool reads_dist = false;
        bool needs_ard = false;
        for (const auto& leaf : impl->leaves)
        {
            mode = combine_coord_mode(mode, detail::leaf_coord_mode(leaf));
            if (leaf_reads_distances(leaf))
            {
                reads_dist = true;
            }
            if (leaf_needs_ard(leaf))
            {
                needs_ard = true;
            }
        }
        impl->coord_mode = mode;
        impl->reads_dist = reads_dist;
        impl->needs_ard = needs_ard;
        // Reserve one extra nested buffer level when any leaf is CustomKernel so point paths can materialize dist.
        impl->nested_depth = Impl::compute_nested_depth(impl->root) + (has_custom_leaf ? 1U : 0U);
        impl->refresh_cached_ls();
        impl->leaf_dims.assign(impl->leaves.size(), 0U);
        impl->leaf_ard_slots.assign(impl->leaves.size(), Impl::k_no_ard_slot);
        std::size_t next_ard_slot = 0U;
        for (std::size_t i = 0U; i < impl->leaves.size(); ++i)
        {
            if (leaf_needs_ard(impl->leaves[i]))
            {
                impl->leaf_dims[i] = impl->cached_ls[i].size();
                impl->leaf_ard_slots[i] = next_ard_slot++;
            }
        }
        impl->ard_leaf_count = next_ard_slot;
        return CompiledKernel<T>(std::move(impl));
    }



    /// @brief Returns the total number of log-space hyperparameters in the compiled kernel.
    /// @details Equals `parameter_bindings().size()`.
    /// @tparam T Storage floating-point scalar type.
    /// @return Total hyperparameter count.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::num_params() const noexcept
    {
        return impl_->bindings.size();
    }

    /// @brief Returns the number of compiled kernel leaves in depth-first left-to-right order.
    /// @details Counts every leaf occurrence in the flattened AST.
    /// @tparam T Storage floating-point scalar type.
    /// @return Number of leaf nodes.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::num_leaves() const noexcept
    {
        return impl_->leaves.size();
    }

    /// @brief Returns the input coordinate mode required by the compiled kernel tree.
    /// @details Reflects the combined requirements across all leaf kernels (`Dist`, `Points`, `Either`, or `Mixed`).
    /// @tparam T Storage floating-point scalar type.
    /// @return Combined `CoordMode`.
    template <KernelScalarConcept T> CoordMode CompiledKernel<T>::coord_mode() const noexcept
    {
        return impl_->coord_mode;
    }

    /// @brief Returns the minimum number of `NestedBuffers<T>` levels required for tree evaluation.
    /// @details Callers allocating workspace ahead of time use this depth to guarantee zero hot-path allocations.
    /// @tparam T Storage floating-point scalar type.
    /// @return Required nested buffer count.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::nested_depth() const noexcept
    {
        return impl_->nested_depth;
    }

    /// @brief Returns true if any leaf in the tree can consume a scalar squared-distance cache.
    /// @details Used by `DistanceCache` construction to skip allocating unused scalar distance buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @return True when scalar squared distances are read by at least one leaf.
    template <KernelScalarConcept T> bool CompiledKernel<T>::reads_distances() const noexcept
    {
        return impl_->reads_dist;
    }

    /// @brief Returns true if any leaf in the tree can consume packed ARD squared-difference caches.
    /// @details Used by `DistanceCache` construction to skip allocating unused ARD packed buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @return True when packed ARD squared differences are read by at least one leaf.
    template <KernelScalarConcept T> bool CompiledKernel<T>::needs_ard_sq_diff() const noexcept
    {
        return impl_->needs_ard;
    }

    /// @brief Returns the number of ARD kernel leaves in the compiled tree.
    /// @tparam T Storage floating-point scalar type.
    /// @return Count of ARD leaves.
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::ard_leaf_count() const noexcept
    {
        return impl_->ard_leaf_count;
    }

    /// @brief Returns per-leaf ARD dimension counts in depth-first leaf order (`0` for non-ARD leaves).
    /// @tparam T Storage floating-point scalar type.
    /// @return Immutable span of length `num_leaves()`.
    template <KernelScalarConcept T> std::span<const std::size_t> CompiledKernel<T>::ard_dims_per_leaf() const noexcept
    {
        return impl_->leaf_dims;
    }

    /// @brief Allocates a `NestedBuffers<T>` workspace sized for this compiled kernel and matrix shape `(rows, cols)`.
    /// @details Pre-allocates `nested_depth()` contiguous matrices.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] rows Matrix row capacity.
    /// @param[in] cols Matrix column capacity.
    /// @return Pre-sized `NestedBuffers<T>` instance.
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledKernel<T>::make_nested_buffers(std::size_t rows, std::size_t cols) const
    {
        return NestedBuffers<T>(impl_->nested_depth, rows, cols);
    }


    /// @brief Allocates packed RFP nested buffers (plus dense scratch only when a `CustomKernel` leaf is present).
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] order Matrix order `n`.
    /// @return Pre-sized `NestedBuffers<T>` configured for RFP evaluation.
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledKernel<T>::make_rfp_nested_buffers(std::size_t order) const
    {
        NestedBuffers<T> nested;
        nested.resize_rfp(impl_->nested_depth, order);
        return nested;
    }

    /// @brief Writes all flattened log-space hyperparameters into `out`.
    /// @details Collects parameter slices across `leaves` in depth-first left-to-right order.
    /// @tparam T Storage floating-point scalar type.
    /// @param[out] out Destination span of length `num_params()`.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size() != num_params()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_get_params(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief Atomically updates all leaf hyperparameters from log-space `params`.
    /// @details Validates and updates a staged copy of `leaves` first, committing `impl_->leaves` and refreshing
    /// `cached_ls` only if every leaf accepts its parameter slice.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] params Log-space hyperparameter span of length `num_params()`.
    /// @return Empty expected on success, or length/bounds error leaving state unchanged.
    /// @retval GprErrorCode::LengthMismatch If `params.size() != num_params()`.
    /// @retval GprErrorCode::InvalidHyperparameter If any value violates its open parameter interval.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::set_params(std::span<const double> params)
    {
        if (auto res = detail::set_leaves_params_atomic(impl_->leaves, params, impl_->bindings.size());
            !res.has_value())
        {
            return res;
        }
        impl_->refresh_cached_ls();
        return {};
    }

    /// @brief Writes open hyperparameter intervals for all bound parameters into `out`.
    /// @details Iterates over `leaves` in depth-first left-to-right order.
    /// @tparam T Storage floating-point scalar type.
    /// @param[out] out Destination span of length `num_params()`.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size() != num_params()`.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_bounds_into(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief Returns the flat list of parameter-to-leaf bindings for this compiled kernel.
    /// @details Entries are ordered consecutively by global index `[0, num_params())`.
    /// @tparam T Storage floating-point scalar type.
    /// @return Const reference to the parameter binding vector.
    template <KernelScalarConcept T>
    const std::vector<ParameterBinding>& CompiledKernel<T>::parameter_bindings() const noexcept
    {
        return impl_->bindings;
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from squared distances using caller buffers.
    /// @details Checks scratch non-aliasing, validates distance compatibility and finiteness, and evaluates `root`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input rectangular squared-distance matrix of shape `(n1, n2)`.
    /// @param[out] out Destination cross-covariance matrix of shape `(n1, n2)`.
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n1, n2)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross(
        MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_dist_call(dist, out.as_ref(), Triangle::Full, false); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_cross_dist(impl_->root, dist, out, scratch, nested, 0);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from squared distances using temporary nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(out.rows(), out.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Input rectangular squared-distance matrix.
    /// @param[out] out Destination cross-covariance matrix view.
    /// @param[in,out] scratch Non-aliasing scratch matrix matching `out` shape.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross(
        MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross(dist, out, scratch, nested);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from point matrices `x1` and `x2`.
    /// @details Uses caller-supplied `scratch` and `nested` buffers with zero heap allocations.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x1 First point matrix of shape `(n1, d)`.
    /// @param[in] x2 Second point matrix of shape `(n2, d)`.
    /// @param[out] out Destination cross-covariance matrix of shape `(n1, n2)`.
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n1, n2)`.
    /// @param[in,out] nested Pre-allocated nested buffer pool.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross_points(
        MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_cross_points_call(x1, x2, out.as_ref()); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_cross_points(impl_->root, x1, x2, out, scratch, nested, 0);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix from point matrices using temporary nested buffers.
    /// @details Convenience overload allocating `make_nested_buffers(out.rows(), out.cols())`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x1 First point matrix of shape `(n1, d)`.
    /// @param[in] x2 Second point matrix of shape `(n2, d)`.
    /// @param[out] out Destination cross-covariance matrix of shape `(n1, n2)`.
    /// @param[in,out] scratch Non-aliasing scratch matrix of shape `(n1, n2)`.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross_points(
        MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross_points(x1, x2, out, scratch, nested);
    }

    /// @brief Fills the diagonal $k(x_i, x_i)$ for query points `x` using caller-provided scratch.
    /// @details Validates empty inputs, output span length, ARD feature count, scratch length `(nested_depth + 1) * n`,
    /// and coordinate finiteness before running `eval_fill_diag` with zero heap allocations.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] out Output diagonal span of length `n`.
    /// @param[in,out] scratch Scratch vector span of length at least `(nested_depth() + 1) * n`.
    /// @return Empty expected on success, or validation/length/evaluation error.
    /// @retval GprErrorCode::EmptyInput If `x` has zero rows or columns.
    /// @retval GprErrorCode::LengthMismatch If `out` or `scratch` is improperly sized.
    /// @retval GprErrorCode::DimensionMismatch If `x.cols()` mismatches an ARD leaf's dimension.
    /// @retval GprErrorCode::NonFiniteInput If any entry of `x` is non-finite.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::fill_diag(
        MatrixRef<T> x, std::span<T> out, std::span<T> scratch
    ) const
    {
        // Enforce deterministic input checks: empty -> out length -> ARD dim -> scratch size -> finiteness.
        if (x.rows() == 0 || x.cols() == 0)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto cnt = require_count(out.size(), x.rows(), "out"); !cnt.has_value())
        {
            return cnt;
        }
        if (auto ard = impl_->validate_ard_dims(x.cols()); !ard.has_value())
        {
            return ard;
        }
        const std::size_t min_scratch = (impl_->nested_depth + 1U) * out.size();
        if (scratch.size() < min_scratch)
        {
            return std::unexpected(GprError::length_mismatch("diagonal evaluation scratch buffer is too small"));
        }
        if (auto fin = require_matrix_finite_simd(x); !fin.has_value())
        {
            return fin;
        }
        return impl_->eval_fill_diag(impl_->root, x, out, scratch, 0);
    }

    /// @brief Fills the diagonal $k(x_i, x_i)$ for query points `x` using a temporary scratch buffer.
    /// @details Allocates `(nested_depth() + 1) * out.size()` elements and forwards to the zero-alloc `fill_diag`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] out Output diagonal span of length `n`.
    /// @return Empty expected on success, or validation/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::fill_diag(MatrixRef<T> x, std::span<T> out) const
    {
        const std::size_t min_scratch = (impl_->nested_depth + 1U) * out.size();
        std::vector<T> scratch_vec(min_scratch);
        return fill_diag(x, out, scratch_vec);
    }

    /// @brief Returns the compiled leaf index owning flattened global parameter `param_idx`.
    /// @details Used by incremental leaf-cache evaluators to map changed parameter indices to dirty leaves.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] param_idx Global hyperparameter index.
    /// @return Zero-based leaf index in `[0, num_leaves())`, or `GprErrorCode::IndexOutOfRange`.
    /// @retval GprErrorCode::IndexOutOfRange If `param_idx >= num_params()`.
    template <KernelScalarConcept T>
    std::expected<std::size_t, GprError> CompiledKernel<T>::leaf_index_for_param(std::size_t param_idx) const
    {
        if (param_idx >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->bindings[param_idx].leaf_id;
    }

    /// @brief Evaluates the distance-based kernel matrix directly into normal lower RFP storage.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Symmetric n x n lower-triangular squared-distance matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(
        MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_dist_call(dist, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        return impl_->eval_term_dist_rfp(impl_->root, dist, out, scratch, nested);
    }

    /// @brief Evaluates the distance-based kernel matrix directly into RFP storage with local nested buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] dist Symmetric n x n lower-triangular squared-distance matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply(dist, out, scratch, nested);
    }

    /// @brief Evaluates the coordinate kernel matrix directly into normal lower RFP storage.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        return impl_->eval_term_points_rfp(impl_->root, x, out, scratch, nested, 0);
    }

    /// @brief Evaluates the coordinate kernel matrix directly into RFP storage with local nested buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply_points(x, out, scratch, nested);
    }

    /// @brief Evaluates the coordinate kernel matrix directly into RFP storage reusing a DistanceCache.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Precomputed distance and ARD squared-difference cache.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        return impl_->eval_term_points_rfp(impl_->root, x, out, scratch, nested, 0, &cache);
    }

    /// @brief Evaluates the coordinate kernel matrix into RFP storage using a DistanceCache and local nested buffers.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] x Column-major n x d training coordinate matrix.
    /// @param[in] cache Precomputed distance and ARD squared-difference cache.
    /// @param[out] out Normal lower RFP destination matrix of order n.
    /// @param[in,out] scratch Non-aliasing RFP scratch view of order n.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply_cached(x, cache, out, scratch, nested);
    }

    /// @brief Evaluates a single leaf into RFP storage, using incremental ARD delta updates when valid.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Leaf index.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @param[in] cache Optional precomputed distance/ARD cache.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] nested Reusable nested workspace pool.
    /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered ARD $s^2$ buffer.
    /// @param[in,out] prev_ls Baseline lengthscales matching `ard_s2_cache`.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental delta updates applied.
    /// @param[in] commit_s2 True to commit updates into `ard_s2_cache` and `prev_ls`.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_leaf_incremental(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto v = impl_->validate_rfp_points_shape(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        return impl_->eval_leaf_ard_incremental_rfp(
            leaf_idx, x, cache, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief Commits accepted lengthscales of `leaf_idx` to its RFP-ordered `ard_s2_cache` baseline.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_idx Leaf index.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @param[in] cache Optional precomputed distance/ARD cache.
    /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered ARD $s^2$ buffer.
    /// @param[in,out] prev_ls Baseline lengthscales updated upon commit.
    /// @param[in,out] s2_valid Set true when the baseline cache is valid.
    /// @param[in,out] inc_steps Reset incremental delta counter on commit.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::commit_leaf_ard_s2_rfp(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (x.is_empty() || x.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        const KernelLeaf& kl = impl_->leaves[leaf_idx];
        if (!leaf_needs_ard(kl))
        {
            return {};
        }
        const std::span<const T> ard_packed =
            (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
        return detail::leaf_commit_ard_s2_rfp(
            kl, impl_->cached_ls[leaf_idx], x, ard_packed, x.rows(), ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief Reconstructs the composite RFP Gram matrix by combining precomputed per-leaf RFP views.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf_grams Span of immutable per-leaf RFP Gram views matching kernel leaves.
    /// @param[out] out Normal lower RFP destination view.
    /// @param[in,out] scratch Non-aliasing RFP scratch view.
    /// @param[in,out] nested Nested RFP buffer pool.
    /// @return Empty expected on success, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::combine_from_leaf_grams(
        std::span<const RfpRef<T>> leaf_grams, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (leaf_grams.size() != impl_->leaves.size())
        {
            return std::unexpected(GprError::length_mismatch("leaf Gram count does not match compiled kernel leaves"));
        }
        for (const auto& gram : leaf_grams)
        {
            if (gram.order() != out.order() || gram.data() == nullptr)
            {
                return std::unexpected(GprError::length_mismatch("leaf Gram matrix order mismatch"));
            }
        }
        std::optional<GprError> err;
        const typename Impl::CombineRfpCtx ctx{
            .leaf_grams = leaf_grams,
            .nested = nested,
            .err = err,
        };
        if (!impl_->eval_combine_rfp_rec(impl_->root, out, 0U, ctx))
        {
            return std::unexpected(
                err.has_value() ? std::move(*err) : GprError::unsupported_kernel_operation("kernel evaluation failed")
            );
        }
        return {};
    }

    template class NestedBuffers<double>;
    template class NestedBuffers<float>;
    template class CompiledKernel<double>;
    template class CompiledKernel<float>;

}  // namespace cxxgpr
