// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval.cpp
/// @brief Leaf-level kernel evaluation, first derivatives, and analytical Hessians.
/// @details Implements Gram evaluation, diagonal evaluation, log-hyperparameter gradients, and second-order Hessians
/// for all built-in and custom kernel leaves over squared Euclidean distances, point coordinates, and packed ARD
/// squared differences.

#include "kernel/leaf_eval.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>

#include "kernel/exp_simd.hpp"
#include "kernel/rfp_ops.hpp"
#include "linalg/rfp.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief Internal kernel leaf evaluation and differentiation utilities.
namespace cxxgpr::detail
{

    namespace
    {

        /// @brief Visits elements of a square matrix triangle in column-parallel order.
        /// @details Uses area-balanced `linalg::parallel_for_lower_blocks` for compute-bound kernel loops
        /// (`n >= 128U`) on `Lower` and `Full` triangles, and OpenMP column splitting on `Upper`.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam Fn Callable invoked as `fn(row, col)` for each selected coordinate.
        /// @param[in] n Matrix side length.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        /// @param[in] fn Element visitor callback.
        template <KernelScalarConcept T, typename Fn> void visit_triangle(std::size_t n, Triangle uplo, Fn&& fn)
        {
            if (uplo == Triangle::Lower)
            {
                auto run_range = [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t col = col_begin; col < col_end; ++col)
                    {
                        for (std::size_t row = col; row < n; ++row)
                        {
                            fn(row, col);
                        }
                    }
                };
                if (n >= 128U)
                {
                    linalg::parallel_for_lower_blocks(n, 0U, run_range);
                }
                else
                {
                    run_range(0U, n);
                }
                return;
            }
            const auto n_cols = static_cast<std::ptrdiff_t>(n);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n >= 128U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n_cols; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                const std::size_t row_end = (uplo == Triangle::Upper) ? (col + 1U) : n;
                for (std::size_t row = 0U; row < row_end; ++row)
                {
                    fn(row, col);
                }
            }
        }

        /// @brief Executes a column-slice callback over an active square matrix triangle in parallel when beneficial.
        /// @details Processes `(row_begin, row_end)` per column so callers operate on unit-stride column-major slices,
        /// using area-balanced OpenMP blocks for `Lower` and `Full` triangles (`n >= 128U`).
        /// @tparam ColFn Callable invoked as `col_fn(col, row_begin, row_end)`.
        /// @param[in] n Square matrix side length.
        /// @param[in] uplo Active matrix region (`Lower`, `Upper`, or `Full`).
        /// @param[in] col_fn Column-slice callback.
        template <typename ColFn> void for_each_triangle_col(std::size_t n, Triangle uplo, ColFn&& col_fn)
        {
            if (uplo == Triangle::Lower || uplo == Triangle::Full)
            {
                auto run_range = [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t col = col_begin; col < col_end; ++col)
                    {
                        col_fn(col, col, n);
                    }
                };
                if (n >= 128U)
                {
                    linalg::parallel_for_lower_blocks(n, 0U, run_range);
                }
                else
                {
                    run_range(0U, n);
                }
                return;
            }
            // Triangle::Upper iterates contiguous upper column slices [0, col + 1).
            const auto n_cols = static_cast<std::ptrdiff_t>(n);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (n >= 128U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < n_cols; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                col_fn(col, 0U, col + 1U);
            }
        }

        /// @brief Mirrors strictly lower entries of a square column-major matrix into its upper triangle when `Full`.
        /// @details No-op for `Triangle::Lower` and `Triangle::Upper`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] out Target square matrix view.
        /// @param[in] uplo Requested triangle mode (`Full` triggers mirroring).
        template <KernelScalarConcept T> void mirror_lower_if_full(MatrixMut<T> out, Triangle uplo) noexcept
        {
            if (uplo != Triangle::Full)
            {
                return;
            }
            const std::size_t n = out.rows();
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = col + 1U; row < n; ++row)
                {
                    const std::size_t r1 = row;
                    const std::size_t r2 = col;
                    out(r2, r1) = out(r1, r2);
                }
            }
        }

        /// @brief Allocation-free view of per-dimension `extra_scale / (ls[k]^2)` ARD weights.
        /// @details Reads from a stack-allocated precomputed buffer for common dimensions (`d <= 256`) and falls back
        /// to on-the-fly evaluation for arbitrarily large `d`, guaranteeing zero heap allocations for every dimension.
        /// @tparam T Storage floating-point scalar type.
        template <KernelScalarConcept T> struct ArdWeightView
        {
            /// @brief Stack-backed precomputed weights when `d <= 256`, empty otherwise.
            std::span<const T> precomputed;
            /// @brief Source lengthscales used for on-the-fly fallback when `precomputed` is empty.
            std::span<const double> ls;
            /// @brief Additional scalar factor folded into each inverse-squared weight.
            T extra_scale{T{1}};

            /// @brief Reports whether this view represents unweighted (isotropic) evaluation.
            /// @return True when neither precomputed weights nor source lengthscales are set.
            [[nodiscard]] bool empty() const noexcept { return precomputed.empty() && ls.empty(); }

            /// @brief Returns the number of per-dimension weights.
            /// @return Dimension count.
            [[nodiscard]] std::size_t size() const noexcept
            {
                return !precomputed.empty() ? precomputed.size() : ls.size();
            }

            /// @brief Returns the inverse-squared weight for dimension `dim`.
            /// @param[in] dim Feature dimension index.
            /// @return `extra_scale / static_cast<T>(ls[dim] * ls[dim])`.
            [[nodiscard]] T operator[](std::size_t dim) const noexcept
            {
                return !precomputed.empty() ? precomputed[dim] : (extra_scale / static_cast<T>(ls[dim] * ls[dim]));
            }
        };

        /// @brief Invokes `fn(ArdWeightView<T> weights)` with `extra_scale / (ls[k]^2)` weights without heap
        /// allocation.
        /// @details Precomputes into a stack array for `d <= 256` and evaluates on the fly for `d > 256`, keeping
        /// every ARD dimension strictly allocation-free.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam Fn Callable accepting `ArdWeightView<T>` and returning `std::expected<void, GprError>`.
        /// @param[in] ls Per-dimension lengthscale span.
        /// @param[in] extra_scale Additional scalar factor folded into each inverse-squared weight.
        /// @param[in] fn Callback consuming the inverse-squared lengthscale weight view.
        /// @return Result returned by `fn`.
        template <KernelScalarConcept T, typename Fn>
        [[nodiscard]] std::expected<void, GprError> with_ard_inv_ell2(
            std::span<const double> ls, T extra_scale, Fn&& fn
        )
        {
            constexpr std::size_t k_stack_cap = 256U;
            if (ls.size() <= k_stack_cap)
            {
                std::array<T, k_stack_cap> buf{};
                for (std::size_t d = 0U; d < ls.size(); ++d)
                {
                    buf[d] = extra_scale / static_cast<T>(ls[d] * ls[d]);
                }
                return fn(
                    ArdWeightView<T>{
                        .precomputed = std::span<const T>(buf.data(), ls.size()),
                        .ls = {},
                        .extra_scale = T{1},
                    }
                );
            }
            return fn(ArdWeightView<T>{.precomputed = {}, .ls = ls, .extra_scale = extra_scale});
        }

        /// @brief Fills rectangular cross squared coordinate differences column-by-column via SSE2 and applies
        /// `slice_fn`.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam SliceFn Callable accepting `(T* col_ptr, std::size_t len)`.
        /// @param[in] x1 First point matrix `(n1, d)`.
        /// @param[in] x2 Second point matrix `(n2, d)`.
        /// @param[out] out Target cross matrix `(n1, n2)`.
        /// @param[in] weights Per-dimension inverse-squared weights, or empty for unweighted squared distances.
        /// @param[in] slice_fn In-place kernel transform applied to each column slice.
        template <KernelScalarConcept T, typename SliceFn>
        void eval_cross_points_sq_dist_cols(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, ArdWeightView<T> weights, SliceFn&& slice_fn
        )
        {
            const std::size_t n1 = x1.rows();
            const std::size_t n2 = x2.rows();
            const std::size_t d = x1.cols();
            const bool has_weights = !weights.empty();
            // Split tall, feature-heavy columns into SIMD-aligned slices even for a single query.
            const std::size_t block = (d >= 8U && n2 <= 8U) ? 256U : n1;
            const std::size_t blocks = 1U + ((n1 - 1U) / block);
            const auto jobs = static_cast<std::ptrdiff_t>(n2 * blocks);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (jobs > 1 \
            && (n1 * n2 >= 65536U || (blocks > 1U && n1 * n2 >= 131072U / d)))
#endif
            for (std::ptrdiff_t job = 0; job < jobs; ++job)
            {
                const auto col = static_cast<std::size_t>(job) / blocks;
                const auto begin = (static_cast<std::size_t>(job) % blocks) * block;
                const auto len = std::min(block, n1 - begin);
                T* col_ptr = &out(begin, col);
                const T w0 = has_weights ? weights[0U] : T{1};
                detail::set_scaled_sq_diff_slice(col_ptr, x1.col(0U).data() + begin, x2(col, 0U), w0, len);
                for (std::size_t dim = 1U; dim < d; ++dim)
                {
                    const T wd = has_weights ? weights[dim] : T{1};
                    detail::add_scaled_sq_diff_slice(col_ptr, x1.col(dim).data() + begin, x2.col(dim)[col], wd, len);
                }
                slice_fn(col_ptr, len);
            }
        }





        /// @brief Validates dimensions and optional finiteness of a rectangular cross squared-distance matrix and
        /// output view.
        /// @details Checks non-emptiness, exact shape agreement with `out`, and optional finiteness of all entries in
        /// `dist`.
        /// @tparam DistT Distance scalar type (`double` or `float`).
        /// @tparam OutT Target matrix floating-point scalar type (`double` or `float`).
        /// @param[in] dist Input rectangular squared-distance matrix.
        /// @param[in] out Target cross-covariance output matrix view.
        /// @param[in] validate_entries When true, verifies all entries of `dist` are finite.
        /// @return Empty expected on success, or an input/shape validation error.
        /// @retval GprErrorCode::EmptyInput If `dist` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` shape differs from `dist`.
        /// @retval GprErrorCode::NonFiniteInput If `validate_entries` is true and any entry of `dist` is non-finite.
        template <typename DistT, KernelScalarConcept OutT>
        [[nodiscard]] std::expected<void, GprError> validate_cross_dist(
            MatrixRef<DistT> dist, MatrixMut<OutT> out, bool validate_entries = true
        )
        {
            // Check empty input and shape match before scanning every matrix entry for finiteness.
            if (dist.rows() == 0 || dist.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != dist.rows() || out.cols() != dist.cols())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            if (!validate_entries)
            {
                return {};
            }
            if (dist.is_contiguous())
            {
                if (!detail::all_finite_slice(dist.data(), dist.rows() * dist.cols()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < dist.cols(); ++col)
            {
                if (!detail::all_finite_slice(dist.col(col).data(), dist.rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates that a point-coordinate matrix is non-empty and finite.
        /// @details Iterates in column-major order for contiguous memory access.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x Input point matrix of shape `(n_points, n_dims)`.
        /// @return Empty expected on success, or an input validation error.
        /// @retval GprErrorCode::EmptyInput If `x` has zero rows or columns.
        /// @retval GprErrorCode::NonFiniteInput If any coordinate in `x` is NaN or infinite.
        template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> validate_points(MatrixRef<T> x)
        {
            if (x.rows() == 0 || x.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (x.is_contiguous())
            {
                if (!detail::all_finite_slice(x.data(), x.rows() * x.cols()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            // Scan in column-major order matching MatrixRef storage layout.
            for (std::size_t col = 0; col < x.cols(); ++col)
            {
                if (!detail::all_finite_slice(x.col(col).data(), x.rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }


        /// @brief Validates two point matrices and a cross-covariance output matrix.
        /// @details Enforces empty checks, `(x1.rows(), x2.rows())` output shape check, feature-dimension match, and
        /// finiteness of both coordinate matrices.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x1 First point matrix of shape `(n1, d)`.
        /// @param[in] x2 Second point matrix of shape `(n2, d)`.
        /// @param[in] out Target cross-covariance matrix view of shape `(n1, n2)`.
        /// @param[in] coordinates_validated True when the caller already checked all coordinates for finiteness.
        /// @return Empty expected on success, or an input/dimension/shape validation error.
        /// @retval GprErrorCode::EmptyInput If `x1` or `x2` has zero rows or columns.
        /// @retval GprErrorCode::LengthMismatch If `out` shape differs from `(x1.rows(), x2.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If `x1.cols() != x2.cols()`.
        /// @retval GprErrorCode::NonFiniteInput If any coordinate in `x1` or `x2` is non-finite.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_cross_points(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, bool coordinates_validated
        )
        {
            // Validate empty inputs, output shape, and feature count before scanning matrix entries.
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
            if (coordinates_validated)
            {
                return {};
            }
            if (auto v = validate_points(x1); !v.has_value())
            {
                return v;
            }
            return validate_points(x2);
        }

        /// @brief Computes the squared Euclidean distance between two point rows.
        /// @details Accumulates $\sum_d (x_1[\text{row1}, d] - x_2[\text{row2}, d])^2$ in scalar `T`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x1 First point coordinate matrix.
        /// @param[in] row1 Row index in `x1`.
        /// @param[in] x2 Second point coordinate matrix.
        /// @param[in] row2 Row index in `x2`.
        /// @return Squared Euclidean distance between the two points.
        template <KernelScalarConcept T>
        [[nodiscard]] T sq_dist_points(MatrixRef<T> x1, std::size_t row1, MatrixRef<T> x2, std::size_t row2) noexcept
        {
            // Sum squared per-coordinate differences across all feature dimensions.
            T acc = T{0};
            for (std::size_t d = 0; d < x1.cols(); ++d)
            {
                const T diff = x1(row1, d) - x2(row2, d);
                acc += diff * diff;
            }
            return acc;
        }

        /// @brief Materializes a full column-major square squared-distance buffer from points.
        /// @details Used as a fallback when evaluating a `CustomKernel` leaf directly from raw coordinates.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x Input point matrix of shape `(n, d)`.
        /// @return Dense column-major `n x n` buffer of pairwise squared Euclidean distances.
        template <KernelScalarConcept T> [[nodiscard]] std::vector<T> make_square_dist_buf(MatrixRef<T> x)
        {
            // Build a dense n x n column-major squared-distance matrix for CustomKernel fallback evaluation.
            const std::size_t n = x.rows();
            std::vector<T> buf(n * n, T{0});
            for (std::size_t col = 0; col < n; ++col)
            {
                for (std::size_t row = 0; row < n; ++row)
                {
                    buf[(col * n) + row] = sq_dist_points(x, row, x, col);
                }
            }
            return buf;
        }


        /// @brief Computes the Euclidean dot product between two point rows.
        /// @details Evaluates $\sum_d x_1[\text{row1}, d] \cdot x_2[\text{row2}, d]$ for linear kernels.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x1 First point coordinate matrix.
        /// @param[in] row1 Row index in `x1`.
        /// @param[in] x2 Second point coordinate matrix.
        /// @param[in] row2 Row index in `x2`.
        /// @return Dot product of the two feature vectors.
        template <KernelScalarConcept T>
        [[nodiscard]] T dot_points(MatrixRef<T> x1, std::size_t row1, MatrixRef<T> x2, std::size_t row2) noexcept
        {
            // Accumulate inner product across all input dimensions.
            T acc = T{0};
            for (std::size_t d = 0; d < x1.cols(); ++d)
            {
                acc += x1(row1, d) * x2(row2, d);
            }
            return acc;
        }

        /// @brief Computes the ARD-scaled squared distance between two point rows.
        /// @details Evaluates $s^2 = \sum_d ((x_1[\text{row1}, d] - x_2[\text{row2}, d]) / \ell_d)^2$.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x1 First point coordinate matrix.
        /// @param[in] row1 Row index in `x1`.
        /// @param[in] x2 Second point coordinate matrix.
        /// @param[in] row2 Row index in `x2`.
        /// @param[in] ls Per-dimension lengthscale vector in user units.
        /// @return ARD-scaled squared distance $s^2$.
        template <KernelScalarConcept T>
        [[nodiscard]] T ard_scaled_sq(
            MatrixRef<T> x1, std::size_t row1, MatrixRef<T> x2, std::size_t row2, std::span<const double> ls
        ) noexcept
        {
            // Normalize each coordinate difference by its dimension-specific lengthscale before squaring.
            T acc = T{0};
            for (std::size_t d = 0; d < ls.size(); ++d)
            {
                const T ell = static_cast<T>(ls[d]);
                const T diff = (x1(row1, d) - x2(row2, d)) / ell;
                acc += diff * diff;
            }
            return acc;
        }

        /// @brief Computes ARD-scaled squared distance $s^2$ using precomputed inverse-squared lengthscales.
        /// @details Multiplies each squared coordinate difference by `inv_ell2[d] = 1 / ell_d^2` to avoid inner-loop
        /// floating-point divisions across `(n, n)` evaluations.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x1 First point coordinate matrix.
        /// @param[in] row1 Row index in `x1`.
        /// @param[in] x2 Second point coordinate matrix.
        /// @param[in] row2 Row index in `x2`.
        /// @param[in] inv_ell2 Precomputed per-dimension inverse-squared lengthscales.
        /// @return ARD-scaled squared distance $s^2$.
        template <KernelScalarConcept T>
        [[nodiscard]] T ard_scaled_sq_weights(
            MatrixRef<T> x1, std::size_t row1, MatrixRef<T> x2, std::size_t row2, ArdWeightView<T> inv_ell2
        ) noexcept
        {
            T acc = T{0};
            for (std::size_t d = 0; d < inv_ell2.size(); ++d)
            {
                const T diff = x1(row1, d) - x2(row2, d);
                acc += (diff * diff) * inv_ell2[d];
            }
            return acc;
        }

        /// @brief Invokes a callback with per-dimension lengthscales without heap allocation when cached.
        /// @details Uses `cached_ls` directly when non-empty (hot path) and falls back to `k.lengthscales()` only for
        /// standalone uncached calls.
        /// @tparam KernelT ARD kernel leaf type exposing `.lengthscales()`.
        /// @tparam Fn Callable accepting `std::span<const double>` and returning `std::expected<void, GprError>`.
        /// @param[in] k ARD kernel leaf instance.
        /// @param[in] cached_ls Pre-cached lengthscale span (empty if uncached).
        /// @param[in] fn Callback consuming the lengthscale span.
        /// @return Result returned by `fn`.
        template <typename KernelT, typename Fn>
        [[nodiscard]] std::expected<void, GprError> with_ard_ls(
            const KernelT& k, std::span<const double> cached_ls, Fn&& fn
        )
        {
            // Avoid heap allocation on compiled hot paths by reading pre-cached lengthscales when provided.
            if (!cached_ls.empty())
            {
                return fn(cached_ls);
            }
            const auto fallback = k.lengthscales();
            return fn(std::span<const double>(fallback));
        }

        /// @brief Returns the Matern radial scaling factor $\sqrt{2\nu}$.
        /// @details Maps `OneHalf -> 1`, `ThreeHalves -> sqrt(3)`, and `FiveHalves -> sqrt(5)`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] nu Matern smoothness parameter.
        /// @return Radial multiplier $\sqrt{2\nu}$.
        template <KernelScalarConcept T> [[nodiscard]] constexpr T matern_scale(MaternNu nu) noexcept
        {
            switch (nu)
            {
                case MaternNu::OneHalf:
                    return T{1};
                case MaternNu::ThreeHalves:
                    return std::numbers::sqrt3_v<T>;
                case MaternNu::FiveHalves:
                    return static_cast<T>(2.23606797749978969641);
            }
            return T{1};
        }

        /// @brief Returns the squared Matern radial scaling factor $2\nu$.
        /// @details Maps `OneHalf -> 1`, `ThreeHalves -> 3`, and `FiveHalves -> 5`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] nu Matern smoothness parameter.
        /// @return Squared radial factor $2\nu$.
        template <KernelScalarConcept T> [[nodiscard]] constexpr T matern_scale_sq(MaternNu nu) noexcept
        {
            switch (nu)
            {
                case MaternNu::OneHalf:
                    return T{1};
                case MaternNu::ThreeHalves:
                    return T{3};
                case MaternNu::FiveHalves:
                    return T{5};
            }
            return T{1};
        }

        /// @brief Evaluates an isotropic RBF kernel from squared distance $d^2$ and $1/(2\ell^2)$.
        /// @details Clamps negative `d2` (from numerical rounding or slight repair artifacts) to zero before applying
        /// `eval_kernel_exp`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] d2 Squared Euclidean distance.
        /// @param[in] inv_two_ell2 Precomputed factor $1 / (2 \ell^2)$.
        /// @param[in] exp_mode Exponential evaluation backend.
        /// @return Kernel value $\exp(-\max(d^2, 0) / (2 \ell^2))$.
        template <KernelScalarConcept T> [[nodiscard]] T eval_rbf_d2(T d2, T inv_two_ell2) noexcept
        {
            // Clamp negative rounding noise so the exponent stays non-positive and kernel values stay <= 1.
            const T clamped = d2 < T{0} ? T{0} : d2;
            return eval_kernel_exp(-clamped * inv_two_ell2);
        }

        /// @brief Radial Matern value and log-lengthscale derivative coefficients at scaled radius $u$.
        /// @details Packages $k(u)$ alongside radial first- and second-order log-hyperparameter factors so both
        /// isotropic and ARD Matern formulas reuse consistent exact and `FastApprox` derivatives.
        /// @tparam T Storage floating-point scalar type.
        template <KernelScalarConcept T> struct MaternJetVals
        {
            /// @brief Kernel value $k(u)$.
            T val = T{0};
            /// @brief First-order log-lengthscale radial coefficient $-u k'(u)$.
            T g1 = T{0};
            /// @brief Isotropic second derivative wrt $\log \ell$, equal to $u k'(u) + u^2 k''(u)$.
            T iso_hess = T{0};
            /// @brief ARD second-order radial cross factor $u^2 k''(u) - u k'(u)$.
            T ard_cross = T{0};
        };


        /// @brief Evaluates the scalar Matern kernel value at scaled radius $u$.
        /// @details Returns 1 for $u \le 0$ and evaluates the order-specific polynomial times $\exp(-u)$ otherwise.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] u Scaled radius $u \ge 0$.
        /// @param[in] nu Matern smoothness parameter.
        /// @param[in] exp_mode Exponential evaluation backend.
        /// @return Matern kernel value.
        template <KernelScalarConcept T> [[nodiscard]] T eval_matern_u(T u, MaternNu nu) noexcept
        {
            if (u <= T{0})
            {
                return T{1};
            }
            const T e = eval_kernel_exp(-u);
            switch (nu)
            {
                case MaternNu::OneHalf:
                    return e;
                case MaternNu::ThreeHalves:
                    return (T{1} + u) * e;
                case MaternNu::FiveHalves:
                    return (T{1} + u + ((u * u) / T{3})) * e;
            }
            return e;
        }




        /// @brief Evaluates the isotropic periodic kernel from squared distance $d^2$.
        /// @details Computes $k = \exp(-2 \sin^2(\pi r / p) / \ell^2)$ with $r = \sqrt{\max(d^2, 0)}$.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] d2 Squared Euclidean distance.
        /// @param[in] ell Lengthscale parameter $\ell > 0$.
        /// @param[in] period Period parameter $p > 0$.
        /// @param[in] exp_mode Exponential evaluation backend.
        /// @return Periodic kernel value.
        template <KernelScalarConcept T>
        [[nodiscard]] T eval_periodic_d2(T d2, T ell, T period) noexcept
        {
            // Guard sqrt against negative rounding noise before computing phase angle phi = pi * r / period.
            const T r = d2 > T{0} ? std::sqrt(d2) : T{0};
            const T phi = (std::numbers::pi_v<T> * r) / period;
            const T s = std::sin(phi);
            const T z = (T{2} * s * s) / (ell * ell);
            return eval_kernel_exp(-z);
        }

        /// @brief Evaluates the isotropic rational-quadratic kernel from squared distance $d^2$.
        /// @details Computes $(1 + w)^{-\alpha} = \exp(-\alpha \operatorname{log1p}(w))$ where
        /// $w = \max(d^2, 0) / (2 \alpha \ell^2)$.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] d2 Squared Euclidean distance.
        /// @param[in] ell Lengthscale parameter $\ell > 0$.
        /// @param[in] alpha Scale-mixture shape parameter $\alpha > 0$.
        /// @param[in] exp_mode Exponential evaluation backend.
        /// @return Rational-quadratic kernel value.
        template <KernelScalarConcept T> [[nodiscard]] T eval_rq_d2(T d2, T ell, T alpha) noexcept
        {
            // Use log1p(w) for numerical stability when w = d^2 / (2 * alpha * ell^2) is small.
            const T clamped = d2 < T{0} ? T{0} : d2;
            const T w = clamped / (T{2} * alpha * ell * ell);
            return eval_kernel_exp(-alpha * std::log1p(w));
        }



        /// @brief Populates a rectangular cross output matrix from a distance matrix using `elem_fn`.
        /// @details Parallelizes across columns with OpenMP when column count or total element count crosses threshold.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam ElemFn Callable invoked as `elem_fn(dist(row, col), row, col)`.
        /// @param[in] dist Input rectangular squared-distance matrix.
        /// @param[out] out Target rectangular output matrix.
        /// @param[in] elem_fn Element evaluation functor.
        template <KernelScalarConcept T, typename ElemFn>
        void write_cross_dist(MatrixRef<T> dist, MatrixMut<T> out, ElemFn&& elem_fn)
        {
            const std::size_t n_rows = dist.rows();
            const std::size_t n_cols = dist.cols();
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
            // Parallelize across disjoint columns only when matrix area outweighs OpenMP fork/join overhead.
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                for (std::size_t row = 0; row < n_rows; ++row)
                {
                    out(row, col) = elem_fn(dist(row, col), row, col);
                }
            }
        }


        /// @brief Populates a rectangular cross output matrix from two point matrices via `elem_fn`.
        /// @details Parallelizes across columns with OpenMP when matrix area crosses threshold.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam ElemFn Callable invoked as `elem_fn(row, col)`.
        /// @param[in] x1 First point matrix of shape `(n1, d)`.
        /// @param[in] x2 Second point matrix of shape `(n2, d)`.
        /// @param[out] out Target rectangular output matrix of shape `(n1, n2)`.
        /// @param[in] elem_fn Element evaluation functor.
        template <KernelScalarConcept T, typename ElemFn>
        void write_cross_points(MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, ElemFn&& elem_fn)
        {
            const std::size_t n_rows = x1.rows();
            const std::size_t n_cols = x2.rows();
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
            // Parallelize over columns so each thread writes contiguous column-major memory.
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                for (std::size_t row = 0; row < n_rows; ++row)
                {
                    out(row, col) = elem_fn(row, col);
                }
            }
        }

        /// @brief Applies `periodic` radial transformation in place over contiguous column slice `col_ptr[0..len)`.
        /// @details Converts squared distance `col_ptr[k] = d^2` into `-2 * sin^2(pi * sqrt(d^2) / period) / ell^2`
        /// and evaluates vectorized exponentials via `exp_scaled_nonpos_in_place`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] col_ptr Contiguous column slice holding non-negative squared distances.
        /// @param[in] len Number of elements in the column slice.
        /// @param[in] inv_two_ell2_coeff Precomputed negative multiplier `-2 / ell^2`.
        /// @param[in] pi_over_period Precomputed constant `pi / period`.
        /// @param[in] exp_mode Exponential evaluation backend.
        template <KernelScalarConcept T>
        void transform_periodic_d2_slice_in_place(
            T* col_ptr, std::size_t len, T inv_two_ell2_coeff, T pi_over_period
        ) noexcept
        {
            for (std::size_t k = 0U; k < len; ++k)
            {
                const T d2 = col_ptr[k];
                const T r = d2 > T{0} ? std::sqrt(d2) : T{0};
                const T s = std::sin(pi_over_period * r);
                col_ptr[k] = s * s;
            }
            detail::exp_scaled_nonpos_in_place(col_ptr, len, inv_two_ell2_coeff);
        }

        /// @brief Applies `rational_quadratic` radial transformation in place over contiguous slice `col_ptr[0..len)`.
        /// @details Assumes `col_ptr[k]` initially holds scaled variable `w = s^2 / (2 * alpha)` (for ARD) or
        /// `d^2 * w_scale` (for isotropic) and overwrites with `(1 + w)^(-alpha) = exp(-alpha * log1p(w))`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] col_ptr Contiguous column slice holding `w >= 0` (or unscaled `d^2` multiplied by `w_scale`).
        /// @param[in] len Number of elements in the column slice.
        /// @param[in] w_scale Scale factor converting raw `d^2` to `w` (pass `T{1}` when already scaled).
        /// @param[in] alpha Rational quadratic shape parameter `alpha > 0`.
        /// @param[in] exp_mode Exponential evaluation backend.
        template <KernelScalarConcept T>
        void transform_rq_slice_in_place(T* col_ptr, std::size_t len, T w_scale, T alpha) noexcept
        {
            for (std::size_t k = 0U; k < len; ++k)
            {
                const T d2 = col_ptr[k] < T{0} ? T{0} : col_ptr[k];
                col_ptr[k] = std::log1p(d2 * w_scale);
            }
            detail::exp_scaled_nonpos_in_place(col_ptr, len, -alpha);
        }


        /// @brief Verifies that point matrix feature dimensionality matches an ARD kernel leaf.
        /// @details Returns `GprErrorCode::DimensionMismatch` when `x_dim != expected`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x_dim Column count of the input point matrix.
        /// @param[in] expected Lengthscale count expected by the ARD leaf.
        /// @return Empty expected on match, or dimension-mismatch error.
        /// @retval GprErrorCode::DimensionMismatch If `x_dim != expected`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> check_ard_dim(std::size_t x_dim, std::size_t expected)
        {
            if (x_dim != expected)
            {
                return std::unexpected(GprError::dimension_mismatch(x_dim, expected));
            }
            return {};
        }

        // --- Dispatch helpers for each operation ---



        /// @brief Evaluates a single kernel leaf over a rectangular cross squared-distance matrix.
        /// @details Writes zero everywhere for `WhiteKernel` cross-covariances and rejects coordinate-only leaves.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] leaf Kernel leaf variant to evaluate.
        /// @param[in] dist Rectangular squared-distance matrix of shape `(n1, n2)`.
        /// @param[out] out Target cross-covariance matrix of shape `(n1, n2)`.
        /// @param[in] exp_mode Exponential evaluation backend.
        /// @param[in] validate_entries When true, verifies all entries of `dist` are finite before evaluation.
        /// @param[in] dist_f64 Optional borrowed double squared-distance matrix narrowed on the fly when `T` is float.
        /// @return Empty expected on success, or validation/operation error.
        /// @retval GprErrorCode::UnsupportedKernelOperation If `leaf` requires point coordinates.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> eval_leaf_cross_dist(
            const KernelLeaf& leaf,
            MatrixRef<T> dist,
            MatrixMut<T> out,
            bool validate_entries,
            MatrixRef<double> dist_f64 = {}
        )
        {
            const bool use_f64 = !dist_f64.is_empty();
            // Validate rectangular cross distance matrix and output shape.
            if (use_f64)
            {
                if (auto v = validate_cross_dist(dist_f64, out, validate_entries); !v.has_value())
                {
                    return v;
                }
            }
            else if (auto v = validate_cross_dist(dist, out, validate_entries); !v.has_value())
            {
                return v;
            }
            const std::size_t n_rows = use_f64 ? dist_f64.rows() : dist.rows();
            const std::size_t n_cols = use_f64 ? dist_f64.cols() : dist.cols();
            auto copy_cross_col = [&](std::size_t col) noexcept
            {
                T* const dst = &out(0U, col);
                if (use_f64)
                {
                    const double* const src = &dist_f64(0U, col);
                    for (std::size_t r = 0U; r < n_rows; ++r)
                    {
                        dst[r] = static_cast<T>(src[r]);
                    }
                    return;
                }
                std::copy_n(&dist(0U, col), n_rows, dst);
            };
            return std::visit(
                [&](const auto& k) -> std::expected<void, GprError>
            {
                using LeafT = std::decay_t<decltype(k)>;
                if constexpr (std::is_same_v<LeafT, RbfKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        copy_cross_col(col);
                        detail::exp_scaled_nonpos_in_place(&out(0U, col), n_rows, neg_inv_2l2);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, MaternKernel>)
                {
                    const T scale_sq = matern_scale_sq<T>(k.nu()) / static_cast<T>(k.lengthscale() * k.lengthscale());
                    const MaternNu nu = k.nu();
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        copy_cross_col(col);
                        detail::matern_s2_in_place(&out(0U, col), n_rows, scale_sq, nu);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, PeriodicKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T period = static_cast<T>(k.period());
                    const T neg_coeff = -T{2} / (ell * ell);
                    const T pi_p = std::numbers::pi_v<T> / period;
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        copy_cross_col(col);
                        transform_periodic_d2_slice_in_place(&out(0U, col), n_rows, neg_coeff, pi_p);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RationalQuadraticKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T alpha = static_cast<T>(k.alpha());
                    const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        copy_cross_col(col);
                        transform_rq_slice_in_place(&out(0U, col), n_rows, w_scale, alpha);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
                {
                    const T c = static_cast<T>(k.constant());
                    const MatrixRef<T> shape_ref = use_f64 ? out.as_ref() : dist;
                    write_cross_dist(shape_ref, out, [c](T, std::size_t, std::size_t) { return c; });
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, WhiteKernel>)
                {
                    // Cross-covariance between distinct training and query observations has zero white noise.
                    const MatrixRef<T> shape_ref = use_f64 ? out.as_ref() : dist;
                    write_cross_dist(shape_ref, out, [](T, std::size_t, std::size_t) { return T{0}; });
                    return {};
                }
                else
                {
                    return std::unexpected(
                        GprError::unsupported_kernel_operation(
                            "coordinate-dependent leaf cannot be evaluated from squared distances"
                        )
                    );
                }
            }, leaf
            );
        }

        /// @brief Evaluates a single kernel leaf cross-covariance directly from two point matrices.
        /// @details Evaluates `k(x1, x2)` across all built-in and custom leaves; `WhiteKernel` evaluates to zero.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] leaf Kernel leaf variant to evaluate.
        /// @param[in] x1 First point matrix of shape `(n1, d)`.
        /// @param[in] x2 Second point matrix of shape `(n2, d)`.
        /// @param[out] out Target cross-covariance matrix of shape `(n1, n2)`.
        /// @param[in] exp_mode Exponential evaluation backend.
        /// @param[in] cached_ls Pre-cached ARD lengthscales, or empty to read from `leaf`.
        /// @param[in] coordinates_validated True when the caller already checked all coordinates for finiteness.
        /// @return Empty expected on success, or validation/dimension/evaluation error.
        /// @retval GprErrorCode::EmptyInput If either point matrix is empty.
        /// @retval GprErrorCode::LengthMismatch If `out` shape differs from `(x1.rows(), x2.rows())`.
        /// @retval GprErrorCode::DimensionMismatch If feature counts do not match across `x1`, `x2`, and ARD leaves.
        /// @retval GprErrorCode::NonFiniteInput If any coordinate in `x1` or `x2` is non-finite.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> eval_leaf_cross_points(
            const KernelLeaf& leaf,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            std::span<const double> cached_ls,
            bool coordinates_validated
        )
        {
            // Validate point shapes, matching feature count, and finite entries before dispatching.
            if (auto v = validate_cross_points(x1, x2, out, coordinates_validated); !v.has_value())
            {
                return v;
            }
            return std::visit(
                [&](const auto& k) -> std::expected<void, GprError>
            {
                using LeafT = std::decay_t<decltype(k)>;
                if constexpr (std::is_same_v<LeafT, RbfKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [neg_inv_2l2](T* col_ptr, std::size_t len)
                    { detail::exp_scaled_nonpos_in_place(col_ptr, len, neg_inv_2l2); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RbfArdKernel>)
                {
                    return with_ard_ls(
                        k, cached_ls, [&](std::span<const double> ls)
                    {
                        if (auto d = check_ard_dim<T>(x1.cols(), ls.size()); !d.has_value())
                        {
                            return d;
                        }
                        return with_ard_inv_ell2<T>(
                            ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                        {
                            eval_cross_points_sq_dist_cols(
                                x1, x2, out, weights, [](T* col_ptr, std::size_t len)
                            { detail::exp_scaled_nonpos_in_place(col_ptr, len, T{-0.5}); }
                            );
                            return {};
                        }
                        );
                    }
                    );
                }
                else if constexpr (std::is_same_v<LeafT, MaternKernel>)
                {
                    const T scale_sq = matern_scale_sq<T>(k.nu()) / static_cast<T>(k.lengthscale() * k.lengthscale());
                    const MaternNu nu = k.nu();
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [scale_sq, nu](T* col_ptr, std::size_t len)
                    { detail::matern_s2_in_place(col_ptr, len, scale_sq, nu); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, MaternArdKernel>)
                {
                    return with_ard_ls(
                        k, cached_ls, [&](std::span<const double> ls)
                    {
                        if (auto d = check_ard_dim<T>(x1.cols(), ls.size()); !d.has_value())
                        {
                            return d;
                        }
                        const T c = matern_scale_sq<T>(k.nu());
                        const MaternNu nu = k.nu();
                        return with_ard_inv_ell2<T>(
                            ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                        {
                            eval_cross_points_sq_dist_cols(
                                x1, x2, out, weights, [c, nu](T* col_ptr, std::size_t len)
                            { detail::matern_s2_in_place(col_ptr, len, c, nu); }
                            );
                            return {};
                        }
                        );
                    }
                    );
                }
                else if constexpr (std::is_same_v<LeafT, PeriodicKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T period = static_cast<T>(k.period());
                    const T neg_coeff = -T{2} / (ell * ell);
                    const T pi_p = std::numbers::pi_v<T> / period;
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [neg_coeff, pi_p](T* col_ptr, std::size_t len)
                    { transform_periodic_d2_slice_in_place(col_ptr, len, neg_coeff, pi_p); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RationalQuadraticKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T alpha = static_cast<T>(k.alpha());
                    const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [w_scale, alpha](T* col_ptr, std::size_t len)
                    { transform_rq_slice_in_place(col_ptr, len, w_scale, alpha); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RationalQuadraticArdKernel>)
                {
                    return with_ard_ls(
                        k, cached_ls, [&](std::span<const double> ls)
                    {
                        if (auto d = check_ard_dim<T>(x1.cols(), ls.size()); !d.has_value())
                        {
                            return d;
                        }
                        const T alpha = static_cast<T>(k.alpha());
                        const T inv_2alpha = T{1} / (T{2} * alpha);
                        return with_ard_inv_ell2<T>(
                            ls, inv_2alpha, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                        {
                            eval_cross_points_sq_dist_cols(
                                x1, x2, out, weights, [alpha](T* col_ptr, std::size_t len)
                            { transform_rq_slice_in_place(col_ptr, len, T{1}, alpha); }
                            );
                            return {};
                        }
                        );
                    }
                    );
                }
                else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
                {
                    const T c = static_cast<T>(k.constant());
                    write_cross_points(x1, x2, out, [c](std::size_t, std::size_t) { return c; });
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, LinearKernel>)
                {
                    const T var = static_cast<T>(k.variance());
                    const std::size_t n1 = x1.rows();
                    const std::size_t n2 = x2.rows();
                    const std::size_t d = x1.cols();
                    const auto cols_s = static_cast<std::ptrdiff_t>(n2);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n1 * n2) >= 65536U)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        T* col_ptr = &out(0U, col);
                        detail::set_dot_slice(col_ptr, x1.col(0U).data(), x2(col, 0U), n1);
                        for (std::size_t dim = 1U; dim < d; ++dim)
                        {
                            detail::add_dot_slice(col_ptr, x1.col(dim).data(), x2.col(dim)[col], n1);
                        }
                        detail::scale_set_slice(col_ptr, col_ptr, var, n1);
                    }
                    return {};
                }
                else
                {
                    // Cross-covariance entries of WhiteKernel are identically zero.
                    write_cross_points(x1, x2, out, [](std::size_t, std::size_t) { return T{0}; });
                    return {};
                }
            }, leaf
            );
        }
    }  // namespace

    /// @brief Classifies the input coordinate mode required by a single kernel leaf.
    /// @details Returns `Either` for `ConstantKernel`/`WhiteKernel`, `Points` for ARD and `LinearKernel` leaves, and
    /// `Dist` for isotropic distance-dependent and `CustomKernel` leaves.
    /// @param[in] leaf Kernel leaf variant.
    /// @return `CoordMode` classifying the leaf's input dependency.
    CoordMode leaf_coord_mode(const KernelLeaf& leaf) noexcept
    {
        if (std::holds_alternative<ConstantKernel>(leaf) || std::holds_alternative<WhiteKernel>(leaf))
        {
            return CoordMode::Either;
        }
        if (std::holds_alternative<RbfArdKernel>(leaf) || std::holds_alternative<MaternArdKernel>(leaf)
            || std::holds_alternative<RationalQuadraticArdKernel>(leaf) || std::holds_alternative<LinearKernel>(leaf))
        {
            return CoordMode::Points;
        }
        return CoordMode::Dist;
    }

    /// @brief Returns the number of log-space hyperparameters owned by a kernel leaf.
    /// @details Returns `dims` for RBF/Matern ARD, `dims + 1` for RQ ARD, `2` for Periodic and isotropic RQ,
    /// `k.num_params()` for `CustomKernel`, and `1` for remaining built-in scalar leaves.
    /// @param[in] leaf Kernel leaf variant.
    /// @return Hyperparameter count for `leaf`.
    std::size_t leaf_num_params(const KernelLeaf& leaf) noexcept
    {
        if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
        {
            return k->num_params();
        }
        if (const auto* k = std::get_if<MaternArdKernel>(&leaf))
        {
            return k->num_params();
        }
        if (std::holds_alternative<PeriodicKernel>(leaf))
        {
            return PeriodicKernel::num_params();
        }
        if (std::holds_alternative<RationalQuadraticKernel>(leaf))
        {
            return RationalQuadraticKernel::num_params();
        }
        if (const auto* k = std::get_if<RationalQuadraticArdKernel>(&leaf))
        {
            return k->num_params();
        }
        return 1U;
    }

    /// @brief Copies a leaf's log-space hyperparameters into `out`.
    /// @details Dispatches to `get_params` of the underlying leaf variant.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[out] out Destination span of length `leaf_num_params(leaf)`.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size()` differs from `leaf_num_params(leaf)`.
    std::expected<void, GprError> leaf_get_params(const KernelLeaf& leaf, std::span<double> out)
    {
        return std::visit([out](const auto& k) { return k.get_params(out); }, leaf);
    }

    /// @brief Updates a leaf's hyperparameters from log-space `params`.
    /// @details Dispatches to `set_params` of the underlying leaf variant; leaves `leaf` unchanged on error.
    /// @param[in,out] leaf Kernel leaf variant to update.
    /// @param[in] params Log-space parameter span of length `leaf_num_params(leaf)`.
    /// @return Empty expected on success, or length/finitedness/bounds error.
    /// @retval GprErrorCode::LengthMismatch If `params.size()` differs from `leaf_num_params(leaf)`.
    /// @retval GprErrorCode::InvalidHyperparameter If any value lies outside its open parameter interval.
    std::expected<void, GprError> leaf_set_params(KernelLeaf& leaf, std::span<const double> params)
    {
        return std::visit([params](auto& k) { return k.set_params(params); }, leaf);
    }

    /// @brief Internal friend accessor reading ARD leaf lengthscales into preallocated buffers without allocating.
    struct ArdLengthscaleAccess
    {
        /// @brief Copies bounded lengthscale values from an ARD leaf into out while reusing its capacity.
        /// @tparam ArdLeaf RbfArdKernel, MaternArdKernel, or RationalQuadraticArdKernel.
        /// @param[in] leaf ARD kernel leaf.
        /// @param[out] out Destination vector resized to the number of dimensions.
        template <typename ArdLeaf> static void fill(const ArdLeaf& leaf, std::vector<double>& out)
        {
            const std::size_t dims = leaf.lengthscales_.size();
            out.resize(dims);
            for (std::size_t i = 0; i < dims; ++i)
            {
                out[i] = leaf.lengthscales_[i].value();
            }
        }

        /// @brief Validates log-space lengthscale parameters against an ARD leaf's bounds without allocating.
        /// @tparam ArdLeaf RbfArdKernel, MaternArdKernel, or RationalQuadraticArdKernel.
        /// @param[in] leaf ARD kernel leaf.
        /// @param[in] params Leading dims log-space lengthscale parameters.
        /// @return Empty expected if valid, or NonFiniteInput / InvalidInterval.
        template <typename ArdLeaf>
        [[nodiscard]] static std::expected<void, GprError> validate_lengthscales(
            const ArdLeaf& leaf, std::span<const double> params
        )
        {
            for (std::size_t i = 0; i < leaf.lengthscales_.size(); ++i)
            {
                const double p = params[i];
                if (!std::isfinite(p))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                if (auto bp = BoundedParam::create(std::exp(p), leaf.lengthscales_[i].interval()); !bp.has_value())
                {
                    return std::unexpected(std::move(bp).error());
                }
            }
            return {};
        }
    };

    namespace
    {
        /// @brief Validates a single unconstrained log-space parameter against an open interval.
        /// @param[in] log_val Unconstrained log-space parameter value.
        /// @param[in] iv Open bounding interval in user units.
        /// @return Empty expected if finite and inside iv after exponentiation, or GprError.
        [[nodiscard]] std::expected<void, GprError> validate_log_param(double log_val, const Interval& iv)
        {
            if (!std::isfinite(log_val))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            if (auto bp = BoundedParam::create(std::exp(log_val), iv); !bp.has_value())
            {
                return std::unexpected(std::move(bp).error());
            }
            return {};
        }

        /// @brief Validates all log-space parameters of a built-in kernel leaf without mutating or allocating.
        /// @param[in] leaf Kernel leaf variant to validate against.
        /// @param[in] params Log-space parameter slice for leaf.
        /// @return Empty expected if all parameters are valid, or GprError.
        [[nodiscard]] std::expected<void, GprError> validate_builtin_leaf_params(
            const KernelLeaf& leaf, std::span<const double> params
        )
        {
            return std::visit(
                [params]<typename LeafT>(const LeafT& k) -> std::expected<void, GprError>
            {
                if constexpr (std::same_as<LeafT, RbfKernel> || std::same_as<LeafT, MaternKernel>
                    || std::same_as<LeafT, ConstantKernel> || std::same_as<LeafT, LinearKernel>
                    || std::same_as<LeafT, WhiteKernel>)
                {
                    return validate_log_param(params[0], k.interval());
                }
                else if constexpr (std::same_as<LeafT, PeriodicKernel>)
                {
                    if (auto r = validate_log_param(params[0], k.lengthscale_interval()); !r.has_value())
                    {
                        return r;
                    }
                    return validate_log_param(params[1], k.period_interval());
                }
                else if constexpr (std::same_as<LeafT, RationalQuadraticKernel>)
                {
                    if (auto r = validate_log_param(params[0], k.lengthscale_interval()); !r.has_value())
                    {
                        return r;
                    }
                    return validate_log_param(params[1], k.alpha_interval());
                }
                else if constexpr (std::same_as<LeafT, RbfArdKernel> || std::same_as<LeafT, MaternArdKernel>)
                {
                    return ArdLengthscaleAccess::validate_lengthscales(k, params);
                }
                else if constexpr (std::same_as<LeafT, RationalQuadraticArdKernel>)
                {
                    const std::size_t dims = k.num_params() - 1U;
                    if (auto r = ArdLengthscaleAccess::validate_lengthscales(k, params.subspan(0, dims));
                        !r.has_value())
                    {
                        return r;
                    }
                    return validate_log_param(params[dims], k.alpha_interval());
                }
                else
                {
                    return {};
                }
            }, leaf
            );
        }
    }  // namespace

    /// @brief Populates per-leaf cached ARD lengthscale vectors in place without reallocating existing capacities.
    /// @param[in] leaves Compiled kernel leaf vector.
    /// @param[in,out] cached_ls Per-leaf lengthscale snapshot vectors resized to leaves.size().
    void refresh_cached_ls_entries(std::span<const KernelLeaf> leaves, std::vector<std::vector<double>>& cached_ls)
    {
        cached_ls.resize(leaves.size());
        for (std::size_t idx = 0; idx < leaves.size(); ++idx)
        {
            if (const auto* k = std::get_if<RbfArdKernel>(&leaves[idx]))
            {
                ArdLengthscaleAccess::fill(*k, cached_ls[idx]);
            }
            else if (const auto* km = std::get_if<MaternArdKernel>(&leaves[idx]))
            {
                ArdLengthscaleAccess::fill(*km, cached_ls[idx]);
            }
            else if (const auto* krq = std::get_if<RationalQuadraticArdKernel>(&leaves[idx]))
            {
                ArdLengthscaleAccess::fill(*krq, cached_ls[idx]);
            }
            else
            {
                cached_ls[idx].clear();
            }
        }
    }

    /// @brief Atomically updates all leaf hyperparameters in leaves from log-space params without hot-path allocations.
    /// @param[in,out] leaves Compiled kernel leaf vector to update.
    /// @param[in] params Log-space parameter span of length expected_params.
    /// @param[in] expected_params Expected flattened parameter count across leaves.
    /// @return Empty expected on success, or GprError leaving leaves unchanged.
    std::expected<void, GprError> set_leaves_params_atomic(
        std::vector<KernelLeaf>& leaves, std::span<const double> params, std::size_t expected_params
    )
    {
        if (auto cnt = require_count(params.size(), expected_params, "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }

        // Validate all built-in leaves first so errors preserve all leaves without allocating a staging vector.
        std::size_t offset = 0;
        for (const auto& leaf : leaves)
        {
            const std::size_t count = leaf_num_params(leaf);
            if (auto res = validate_builtin_leaf_params(leaf, params.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        offset = 0;
        for (auto& leaf : leaves)
        {
            const std::size_t count = leaf_num_params(leaf);
            if (auto res = leaf_set_params(leaf, params.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief Copies a leaf's open hyperparameter intervals into `out`.
    /// @details Dispatches to `bounds_into` of the underlying leaf variant.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[out] out Destination span of intervals of length `leaf_num_params(leaf)`.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size()` differs from `leaf_num_params(leaf)`.
    std::expected<void, GprError> leaf_bounds_into(const KernelLeaf& leaf, std::span<Interval> out)
    {
        return std::visit([out](const auto& k) { return k.bounds_into(out); }, leaf);
    }




    /// @brief Evaluates a rectangular cross-covariance matrix for `leaf` from squared distances.
    /// @details Public wrapper around `eval_leaf_cross_dist`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] dist Input rectangular squared-distance matrix.
    /// @param[out] out Output cross-covariance matrix.
    /// @param[in] exp_mode Exponential evaluation backend.
    /// @param[in] validate_entries When true, checks that all entries of `dist` are finite.
    /// @param[in] dist_f64 Optional borrowed double squared-distance matrix narrowed on the fly when `T` is float.
    /// @return Empty expected on success, or validation/operation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_cross_dist(
        const KernelLeaf& leaf,
        MatrixRef<T> dist,
        MatrixMut<T> out,
        bool validate_entries,
        MatrixRef<double> dist_f64
    )
    {
        return eval_leaf_cross_dist(leaf, dist, out, validate_entries, dist_f64);
    }

    /// @brief Evaluates a rectangular cross-covariance matrix for `leaf` from point coordinates.
    /// @details Public wrapper around `eval_leaf_cross_points`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] x1 First point matrix of shape `(n1, d)`.
    /// @param[in] x2 Second point matrix of shape `(n2, d)`.
    /// @param[out] out Output cross-covariance matrix of shape `(n1, n2)`.
    /// @param[in] exp_mode Exponential evaluation backend.
    /// @param[in] cached_ls Pre-cached ARD lengthscales, or empty to query `leaf`.
    /// @param[in] coordinates_validated True when the caller already checked all coordinates for finiteness.
    /// @return Empty expected on success, or validation/dimension/operation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_cross_points(
        const KernelLeaf& leaf,
        MatrixRef<T> x1,
        MatrixRef<T> x2,
        MatrixMut<T> out,
        std::span<const double> cached_ls,
        bool coordinates_validated
    )
    {
        return eval_leaf_cross_points(leaf, x1, x2, out, cached_ls, coordinates_validated);
    }

    /// @brief Fills the diagonal $k(x_i, x_i)$ of a kernel leaf over point matrix `x`.
    /// @details Stationary isotropic/ARD leaves evaluate to `1`, `ConstantKernel` fills `constant()`, `WhiteKernel`
    /// fills `variance()`, `LinearKernel` evaluates $\sigma^2 \|x_i\|_2^2$, and `CustomKernel` delegates to
    /// `fill_diag`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] x Input point matrix of shape `(n, d)`.
    /// @param[out] out Output diagonal span of length `n`.
    /// @param[in] cached_ls Pre-cached ARD lengthscales, or empty to inspect `leaf`.
    /// @return Empty expected on success, or validation/dimension/evaluation error.
    /// @retval GprErrorCode::EmptyInput If `x` is empty.
    /// @retval GprErrorCode::LengthMismatch If `out.size() != x.rows()`.
    /// @retval GprErrorCode::DimensionMismatch If `x.cols()` differs from an ARD leaf's lengthscale count.
    /// @retval GprErrorCode::NonFiniteInput If `x` contains non-finite coordinates.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_fill_diag(
        const KernelLeaf& leaf, MatrixRef<T> x, std::span<T> out, std::span<const double> cached_ls
    )
    {
        // Validate input coordinates and diagonal vector length before dispatching.
        if (auto v = validate_points(x); !v.has_value())
        {
            return v;
        }
        if (auto cnt = require_count(out.size(), x.rows(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        return std::visit(
            [&](const auto& k) -> std::expected<void, GprError>
        {
            using LeafT = std::decay_t<decltype(k)>;
            if constexpr (std::is_same_v<LeafT, RbfArdKernel> || std::is_same_v<LeafT, MaternArdKernel>
                || std::is_same_v<LeafT, RationalQuadraticArdKernel>)
            {
                const std::size_t ls_dim = !cached_ls.empty() ? cached_ls.size() : k.lengthscales().size();
                if (auto d = check_ard_dim<T>(x.cols(), ls_dim); !d.has_value())
                {
                    return d;
                }
                std::fill(out.begin(), out.end(), T{1});
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
            {
                std::fill(out.begin(), out.end(), static_cast<T>(k.constant()));
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, WhiteKernel>)
            {
                std::fill(out.begin(), out.end(), static_cast<T>(k.variance()));
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, LinearKernel>)
            {
                // Diagonal of LinearKernel equals variance * ||x_row||_2^2.
                const T var = static_cast<T>(k.variance());
                for (std::size_t row = 0; row < x.rows(); ++row)
                {
                    out[row] = var * dot_points(x, row, x, row);
                }
                return {};
            }
            else
            {
                // Stationary unit-amplitude isotropic leaves always equal 1 at zero distance.
                std::fill(out.begin(), out.end(), T{1});
                return {};
            }
        }, leaf
        );
    }

    namespace
    {

    }  // namespace




    namespace
    {

    }  // namespace




    template std::expected<void, GprError> leaf_apply_cross_dist<double>(
        const KernelLeaf&, MatrixRef<double>, MatrixMut<double>, bool, MatrixRef<double>
    );
    template std::expected<void, GprError> leaf_apply_cross_dist<float>(
        const KernelLeaf&, MatrixRef<float>, MatrixMut<float>, bool, MatrixRef<double>
    );
    template std::expected<void, GprError> leaf_apply_cross_points<double>(
        const KernelLeaf&,
        MatrixRef<double>,
        MatrixRef<double>,
        MatrixMut<double>,
        std::span<const double>,
        bool
    );
    template std::expected<void, GprError> leaf_apply_cross_points<float>(
        const KernelLeaf&,
        MatrixRef<float>,
        MatrixRef<float>,
        MatrixMut<float>,
        std::span<const double>,
        bool
    );
    template std::expected<void, GprError> leaf_fill_diag<double>(
        const KernelLeaf&, MatrixRef<double>, std::span<double>, std::span<const double>
    );
    template std::expected<void, GprError> leaf_fill_diag<float>(
        const KernelLeaf&, MatrixRef<float>, std::span<float>, std::span<const double>
    );

    namespace
    {

        /// @brief Computes the column-major packed lower-triangular index for symmetric entry `(row, col)`.
        /// @details Maps `(row, col)` with $r = \max(\text{row}, \text{col})$ and $c = \min(\text{row}, \text{col})$
        /// to $c(2n - c - 1)/2 + r$.
        /// @param[in] n Square matrix side length.
        /// @param[in] row Row coordinate.
        /// @param[in] col Column coordinate.
        /// @return Linear offset into a packed lower-triangular block of length $n(n + 1)/2$.
        [[nodiscard]] inline std::size_t packed_lower_index(std::size_t n, std::size_t row, std::size_t col) noexcept
        {
            const std::size_t r = row >= col ? row : col;
            const std::size_t c = row >= col ? col : row;
            return ((c * ((2U * n) - c - 1U)) / 2U) + r;
        }

        /// @brief Computes ARD-scaled squared distance $s^2$ from packed differences using precomputed inverse-squared
        /// weights.
        /// @details Multiplies each dimension's packed entry by `weights[dim] = 1 / ell_dim^2` instead of dividing in
        /// the inner loop.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] packed Packed lower-triangular squared differences laid out as `dims x per_dim`.
        /// @param[in] n Number of points.
        /// @param[in] per_dim Stride between consecutive feature dimension blocks, equal to $n(n + 1)/2$.
        /// @param[in] weights Precomputed inverse-squared lengthscales.
        /// @param[in] row Row point index.
        /// @param[in] col Column point index.
        /// @return ARD-scaled squared distance $s^2$.
        /// @brief Lightweight non-owning adapter over packed or borrowed square ARD squared differences.
        /// @tparam T Storage floating-point scalar type.
        template <KernelScalarConcept T> struct ArdSquareView
        {
            /// @brief Packed lower-triangular `(dx_d)^2` buffer when non-empty.
            std::span<const T> packed;
            /// @brief Borrowed per-dimension column-major `(n, n)` views when non-empty.
            std::span<const MatrixRef<T>> borrowed;
            /// @brief Borrowed double per-dimension `(n, n)` views narrowed on the fly when non-empty.
            std::span<const MatrixRef<double>> borrowed_f64;
            /// @brief Square matrix order `n`.
            std::size_t n{0U};
            /// @brief Lower-triangle entry count per dimension `n * (n + 1) / 2`.
            std::size_t per_dim{0U};

            /// @brief Reports whether the view reads borrowed caller matrices directly.
            /// @return True when @c borrowed or @c borrowed_f64 is non-empty.
            [[nodiscard]] bool is_borrowed() const noexcept { return !borrowed.empty() || !borrowed_f64.empty(); }

            /// @brief Reports whether any ARD table supply is bound.
            /// @return True when neither @c packed nor borrowed views are populated.
            [[nodiscard]] bool empty() const noexcept
            {
                return packed.empty() && borrowed.empty() && borrowed_f64.empty();
            }

            /// @brief Reads symmetric squared difference for dimension `dim` and pair `(row, col)`.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] row Zero-based row index.
            /// @param[in] col Zero-based column index.
            /// @return Stored `(x_{row, dim} - x_{col, dim})^2` entry.
            [[nodiscard]] T at(std::size_t dim, std::size_t row, std::size_t col) const noexcept
            {
                if (!borrowed.empty())
                {
                    if (row < col)
                    {
                        std::swap(row, col);
                    }
                    return borrowed[dim](row, col);
                }
                if (!borrowed_f64.empty())
                {
                    if (row < col)
                    {
                        std::swap(row, col);
                    }
                    return static_cast<T>(borrowed_f64[dim](row, col));
                }
                return packed[(dim * per_dim) + packed_lower_index(n, row, col)];
            }

            /// @brief Returns contiguous pointer to lower-triangular column slice starting at `(row_begin, col)`.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @return Pointer to contiguous column entries `[row_begin .. n - 1]`.
            [[nodiscard]] const T* lower_col_ptr(std::size_t dim, std::size_t col, std::size_t row_begin) const noexcept
            {
                if (!borrowed.empty())
                {
                    return &borrowed[dim](row_begin, col);
                }
                const std::size_t col_packed_base = ((col * ((2U * n) - col - 1U)) / 2U) + row_begin;
                return &packed[(dim * per_dim) + col_packed_base];
            }

            /// @brief Accumulates weighted lower-triangular column slice `[row_begin .. row_begin + len)` into `dst`.
            /// @param[out] dst Destination slice receiving weighted squared distances.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @param[in] weights Precomputed per-dimension inverse lengthscale squared weights.
            /// @param[in] len Number of contiguous elements in the slice.
            void accum_lower_col(
                T* dst, std::size_t col, std::size_t row_begin, ArdWeightView<T> weights, std::size_t len
            ) const noexcept
            {
                if (!borrowed_f64.empty())
                {
                    detail::scale_set_slice_from_f64(dst, &borrowed_f64[0U](row_begin, col), weights[0U], len);
                    for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                    {
                        detail::axpy_slice_from_f64(dst, &borrowed_f64[dim](row_begin, col), weights[dim], len);
                    }
                    return;
                }
                detail::scale_set_slice(dst, lower_col_ptr(0U, col, row_begin), weights[0U], len);
                for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                {
                    detail::axpy_slice(dst, lower_col_ptr(dim, col, row_begin), weights[dim], len);
                }
            }

            /// @brief Adds scaled lower-triangular slice for dimension `dim` into `dst`.
            /// @param[in,out] dst Destination slice updated in place.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @param[in] delta_w Incremental weight change applied to dimension `dim`.
            /// @param[in] len Number of contiguous elements in the slice.
            void axpy_lower_col(
                T* dst, std::size_t dim, std::size_t col, std::size_t row_begin, T delta_w, std::size_t len
            ) const noexcept
            {
                if (!borrowed_f64.empty())
                {
                    detail::axpy_slice_from_f64(dst, &borrowed_f64[dim](row_begin, col), delta_w, len);
                    return;
                }
                detail::axpy_slice(dst, lower_col_ptr(dim, col, row_begin), delta_w, len);
            }

            /// @brief Contracts radial weights `rad_ptr` against dimension `dim` lower slice `[row_begin .. row_begin
            /// + len)`.
            /// @param[in] rad_ptr Radial derivative weight slice pointer.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @param[in] len Number of contiguous elements in the slice.
            /// @param[in] inv_l2 Inverse squared lengthscale `1 / l_{dim}^2`.
            /// @return Dot product of radial weights and scaled squared distance slice.
            [[nodiscard]] double dot_lower_col(
                const T* rad_ptr, std::size_t dim, std::size_t col, std::size_t row_begin, std::size_t len, T inv_l2
            ) const noexcept
            {
                double acc = 0.0;
                if (!borrowed_f64.empty())
                {
                    const double* dm = &borrowed_f64[dim](row_begin, col);
                    for (std::size_t k = 0U; k < len; ++k)
                    {
                        acc += static_cast<double>(rad_ptr[k]) * static_cast<double>(static_cast<T>(dm[k]) * inv_l2);
                    }
                    return acc;
                }
                const T* const dim_col = lower_col_ptr(dim, col, row_begin);
                for (std::size_t k = 0U; k < len; ++k)
                {
                    acc += static_cast<double>(rad_ptr[k]) * static_cast<double>(dim_col[k] * inv_l2);
                }
                return acc;
            }
        };






        /// @brief Single changed-dimension weight delta descriptor for stack-local ARD updates.
        struct ArdDeltaDim
        {
            /// @brief Changed coordinate dimension index.
            std::size_t dim = 0U;
            /// @brief Inverse-squared lengthscale delta `(1 / ell_new^2) - (1 / ell_old^2)`.
            double delta_w = 0.0;
        };

        /// @brief Stack-buffered capacity for fast enumeration of changed ARD dimensions without heap allocation.
        constexpr std::size_t k_inline_ard_delta_cap = 32U;

        /// @brief Analyzed plan describing whether an incremental ARD update is numerically safe.
        struct ArdDeltaPlan
        {
            /// @brief True when delta AXPY/coordinate updates are numerically safe and within the dim/step budget.
            bool can_increment = false;
            /// @brief Total number of dimensions whose bit patterns differ from `prev_ls`.
            std::size_t changed_dims = 0U;
            /// @brief Count of entries captured in `inline_deltas` (`<= k_inline_ard_delta_cap`).
            std::size_t inline_count = 0U;
            /// @brief Stack array of changed dimension descriptors used when `changed_dims <= k_inline_ard_delta_cap`.
            std::array<ArdDeltaDim, k_inline_ard_delta_cap> inline_deltas{};
        };

        /// @brief Validates inputs shared by incremental ARD evaluation and cache commit helpers.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] leaf ARD kernel leaf variant.
        /// @param[in] ls Current per-dimension lengthscale span.
        /// @param[in] x Training coordinate matrix (required when `ard_packed` is empty).
        /// @param[in] ard_packed Precomputed lower-packed per-dimension `(dx_d)^2` buffer, or empty.
        /// @brief Input mode resolved for ARD square kernel evaluation.
        struct ArdInputMode
        {
            /// @brief True when reading packed or borrowed supplied ARD differences instead of coordinate `x`.
            bool use_supplied{false};
            /// @brief True when reading borrowed column-major views directly rather than packed storage.
            bool use_borrowed{false};
        };

        /// @brief Validates borrowed per-dimension square matrices against dimension count and order `n`.
        /// @tparam SrcT Element scalar type of the borrowed per-dimension matrices (`double` or `float`).
        /// @param[in] ard_borrowed Borrowed per-dimension views.
        /// @param[in] expected_dims Expected feature dimension count.
        /// @param[in] n Expected square matrix order.
        /// @return Empty expected on success, or EmptyInput / LengthMismatch.
        template <typename SrcT>
        [[nodiscard]] std::expected<void, GprError> validate_ard_borrowed_views(
            std::span<const MatrixRef<SrcT>> ard_borrowed, std::size_t expected_dims, std::size_t n
        )
        {
            if (ard_borrowed.size() != expected_dims)
            {
                return std::unexpected(GprError::length_mismatch("ARD cache size mismatch"));
            }
            for (const auto& blk : ard_borrowed)
            {
                if (blk.is_empty() || blk.data() == nullptr)
                {
                    return std::unexpected(GprError::empty_input());
                }
                if (blk.rows() != n || blk.cols() != n)
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache size mismatch"));
                }
            }
            return {};
        }

        /// @brief Validates supplied packed/borrowed ARD inputs or fallback coordinate matrix `x`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] leaf ARD leaf variant.
        /// @param[in] ls Lengthscale vector.
        /// @param[in] x Coordinate matrix used when neither @p ard_packed nor @p ard_borrowed is supplied.
        /// @param[in] ard_packed Packed lower-triangular differences.
        /// @param[in] ard_borrowed Borrowed per-dimension square views.
        /// @param[in] ard_borrowed_f64 Optional borrowed double per-dimension square views narrowed on the fly.
        /// @param[in] n Expected point count.
        /// @return Resolved `ArdInputMode`, or `GprError`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<ArdInputMode, GprError> validate_ard_incremental_inputs(
            const KernelLeaf& leaf,
            std::span<const double> ls,
            MatrixRef<T> x,
            std::span<const T> ard_packed,
            std::span<const MatrixRef<T>> ard_borrowed,
            std::span<const MatrixRef<double>> ard_borrowed_f64,
            std::size_t n
        )
        {
            if (n == 0U || ls.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            if (!std::holds_alternative<RbfArdKernel>(leaf) && !std::holds_alternative<MaternArdKernel>(leaf)
                && !std::holds_alternative<RationalQuadraticArdKernel>(leaf))
            {
                return std::unexpected(GprError::unsupported_kernel_operation("leaf is not an ARD kernel"));
            }
            if (!ard_borrowed.empty())
            {
                if (auto ok = validate_ard_borrowed_views(ard_borrowed, ls.size(), n); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                return ArdInputMode{.use_supplied = true, .use_borrowed = true};
            }
            if (!ard_borrowed_f64.empty())
            {
                if (auto ok = validate_ard_borrowed_views(ard_borrowed_f64, ls.size(), n); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                return ArdInputMode{.use_supplied = true, .use_borrowed = true};
            }
            const std::size_t per_dim = (n * (n + 1U)) / 2U;
            if (!ard_packed.empty())
            {
                if (ard_packed.size() != ls.size() * per_dim)
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache size mismatch"));
                }
                return ArdInputMode{.use_supplied = true, .use_borrowed = false};
            }
            if (x.is_empty() || x.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (x.rows() != n)
            {
                return std::unexpected(GprError::length_mismatch("point matrix row count mismatch"));
            }
            if (auto d_ok = check_ard_dim<T>(x.cols(), ls.size()); !d_ok.has_value())
            {
                return std::unexpected(d_ok.error());
            }
            return ArdInputMode{.use_supplied = false, .use_borrowed = false};
        }

        /// @brief Inspects lengthscale deltas against `prev_ls` to decide whether $O(n^2)$ incremental updates apply.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] ls Current per-dimension lengthscale span.
        /// @param[in] prev_ls Previously cached lengthscale baseline.
        /// @param[in] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in] inc_steps Consecutive incremental steps applied since last rebuild.
        /// @param[in] max_inc_steps Upper exclusive bound on allowed `inc_steps`.
        /// @return Populated `ArdDeltaPlan`.
        template <KernelScalarConcept T>
        [[nodiscard]] ArdDeltaPlan analyze_ard_delta(
            std::span<const double> ls,
            std::span<const double> prev_ls,
            bool s2_valid,
            std::size_t inc_steps,
            std::size_t max_inc_steps
        ) noexcept
        {
            constexpr double k_min_w_ratio = std::same_as<T, float> ? 0.25 : 1e-2;
            constexpr double k_max_w_ratio = std::same_as<T, float> ? 4.0 : 1e2;
            ArdDeltaPlan plan{};
            plan.can_increment = s2_valid && (inc_steps < max_inc_steps);
            if (!plan.can_increment)
            {
                return plan;
            }
            const std::size_t d = ls.size();
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                if (std::bit_cast<std::uint64_t>(prev_ls[dim]) == std::bit_cast<std::uint64_t>(ls[dim]))
                {
                    continue;
                }
                ++plan.changed_dims;
                const double old_ell = prev_ls[dim];
                const double new_ell = ls[dim];
                if (!(old_ell > 0.0) || !(new_ell > 0.0))
                {
                    plan.can_increment = false;
                    return plan;
                }
                const double old_w = 1.0 / (old_ell * old_ell);
                const double new_w = 1.0 / (new_ell * new_ell);
                const double ratio = new_w / old_w;
                // Guard against underflowed weights or catastrophic cancellation on large jumps.
                if (!std::isfinite(old_w) || !std::isfinite(new_w)
                    || !(ratio >= k_min_w_ratio && ratio <= k_max_w_ratio))
                {
                    plan.can_increment = false;
                    return plan;
                }
                if (plan.inline_count < k_inline_ard_delta_cap)
                {
                    plan.inline_deltas[plan.inline_count++] = ArdDeltaDim{.dim = dim, .delta_w = new_w - old_w};
                }
            }
            if ((plan.changed_dims * 2U) > d)
            {
                plan.can_increment = false;
            }
            return plan;
        }

        /// @brief Verifies finiteness of uncached coordinate columns touched by `plan`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x Coordinate matrix `(n, d)`.
        /// @param[in] ls Current lengthscales.
        /// @param[in] prev_ls Baseline lengthscales.
        /// @param[in] plan Analyzed delta plan.
        /// @return Empty expected if all touched columns are finite, or `NonFiniteInput`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_uncached_changed_cols(
            MatrixRef<T> x, std::span<const double> ls, std::span<const double> prev_ls, const ArdDeltaPlan& plan
        )
        {
            const std::size_t n = x.rows();
            if (plan.changed_dims <= k_inline_ard_delta_cap)
            {
                for (std::size_t idx = 0U; idx < plan.inline_count; ++idx)
                {
                    if (!detail::all_finite_slice(x.col(plan.inline_deltas[idx].dim).data(), n))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                }
                return {};
            }
            for (std::size_t dim = 0U; dim < ls.size(); ++dim)
            {
                if (std::bit_cast<std::uint64_t>(prev_ls[dim]) == std::bit_cast<std::uint64_t>(ls[dim]))
                {
                    continue;
                }
                if (!detail::all_finite_slice(x.col(dim).data(), n))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }



    }  // namespace











    namespace
    {

        /// @brief Transforms cached ARD weighted squared distances on one RFP slice into kernel values.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf ARD kernel leaf variant (RBF, Matern, or RationalQuadratic).
        /// @param[in] s2_ptr Input pointer to ARD weighted squared distances on the slice.
        /// @param[out] out_ptr Output pointer receiving kernel slice values (may alias @p s2_ptr).
        /// @param[in] len Number of elements in the RFP slice.
        /// @param[in] diag_pos Index of the diagonal entry within the slice.
        /// @param[in] exp_mode Exponential backend mode.
        template <KernelScalarConcept T>
        void transform_ard_rfp_slice_from_s2(
            const KernelLeaf& leaf,
            const T* s2_ptr,
            T* out_ptr,
            std::size_t len,
            std::size_t diag_pos
        ) noexcept
        {
            if (out_ptr != s2_ptr)
            {
                std::copy_n(s2_ptr, len, out_ptr);
            }
            out_ptr[diag_pos] = T{0};
            if (std::holds_alternative<RbfArdKernel>(leaf))
            {
                detail::exp_scaled_nonpos_in_place(out_ptr, len, T{-0.5});
                return;
            }
            if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
            {
                detail::matern_s2_in_place(out_ptr, len, matern_scale_sq<T>(mat->nu()), mat->nu());
                return;
            }
            if (const auto* rq = std::get_if<RationalQuadraticArdKernel>(&leaf))
            {
                const T alpha = static_cast<T>(rq->alpha());
                const T rq_scale = T{1} / (T{2} * alpha);
                transform_rq_slice_in_place(out_ptr, len, rq_scale, alpha);
            }
        }

        /// @brief Validates coordinate matrix dimensions, finiteness, and RFP buffer order.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] x Input point coordinate matrix.
        /// @param[in] out Destination square RFP buffer.
        /// @return Empty expected value on success, or @c GprError on empty, mismatched, or non-finite input.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points(MatrixRef<T> x, RfpMut<T> out)
        {
            if (x.is_empty() || x.data() == nullptr || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.order() != x.rows())
            {
                return std::unexpected(GprError::length_mismatch("RFP output order does not match x.rows()"));
            }
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            if (x.is_contiguous())
            {
                if (!detail::all_finite_slice(x.data(), n * d))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0U; col < d; ++col)
            {
                if (!detail::all_finite_slice(x.col(col).data(), n))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates a dense symmetric squared-distance matrix against an RFP output buffer.
        /// @tparam DistT Distance scalar type (`double` or `float`).
        /// @tparam OutT RFP output scalar type (`double` or `float`).
        /// @param[in] dist Dense square matrix whose lower triangle holds squared distances.
        /// @param[in] out Destination square RFP buffer.
        /// @param[in] validate_entries If true, verifies lower-triangle elements are finite.
        /// @return Empty expected value on success, or @c GprError on invalid shape or non-finite input.
        template <typename DistT, KernelScalarConcept OutT>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_dist(
            MatrixRef<DistT> dist, RfpMut<OutT> out, bool validate_entries
        )
        {
            if (dist.is_empty() || dist.data() == nullptr || out.is_empty() || out.data() == nullptr)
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
                return std::unexpected(GprError::length_mismatch("RFP output order does not match dist order"));
            }
            if (validate_entries)
            {
                const std::size_t n = dist.rows();
                for (std::size_t col = 0U; col < n; ++col)
                {
                    if (!detail::all_finite_slice(&dist(col, col), n - col))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                }
            }
            return {};
        }

        /// @brief Validates a packed column-major lower-triangle squared-distance span against an RFP buffer.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] packed_lower Packed lower-triangle squared-distance span of length @c n*(n+1)/2.
        /// @param[in] n Matrix order n.
        /// @param[in] out Destination square RFP buffer.
        /// @param[in] validate_entries If true, verifies all packed entries are finite.
        /// @return Empty expected value on success, or @c GprError on invalid length, shape, or non-finite input.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_packed_dist(
            std::span<const T> packed_lower, std::size_t n, RfpMut<T> out, bool validate_entries
        )
        {
            if (n == 0U || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.order() != n)
            {
                return std::unexpected(GprError::length_mismatch("RFP output order does not match n"));
            }
            if (packed_lower.size() != (n * (n + 1U)) / 2U)
            {
                return std::unexpected(GprError::length_mismatch("packed distance span length mismatch"));
            }
            if (validate_entries && !detail::all_finite_slice(packed_lower.data(), packed_lower.size()))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return {};
        }

        /// @brief Abstraction unifying dense and packed column-major lower-triangular squared-distance sources.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        template <KernelScalarConcept T> struct SquareDistRfpSource
        {
            /// @brief Non-empty dense view when reading from a square storage-precision matrix.
            MatrixRef<T> dense;
            /// @brief Packed column-major lower-triangle span when @ref dense and @ref dense_f64 are empty.
            std::span<const T> packed;
            /// @brief Borrowed double square matrix narrowed on the fly when non-empty.
            MatrixRef<double> dense_f64;
            /// @brief Square matrix order n.
            std::size_t n = 0;

            /// @brief Reads entry (row, col) from the active lower-triangular source.
            /// @param[in] row Row index with @c row >= col.
            /// @param[in] col Column index.
            /// @return Squared distance value at (row, col).
            [[nodiscard]] T at_lower(std::size_t row, std::size_t col) const noexcept
            {
                if (!dense.is_empty())
                {
                    return dense(row, col);
                }
                if (!dense_f64.is_empty())
                {
                    return static_cast<T>(dense_f64(row, col));
                }
                return packed[rfp_packed_lower_index(n, row, col)];
            }

            /// @brief Returns a pointer to diagonal element (col, col) along contiguous column @p col.
            /// @param[in] col Column index.
            /// @return Pointer to entry (col, col) followed by column lower entries.
            [[nodiscard]] const T* lower_col_ptr(std::size_t col) const noexcept
            {
                if (!dense.is_empty())
                {
                    return &dense(col, col);
                }
                return &packed[rfp_packed_lower_index(n, col, col)];
            }

            /// @brief Copies `[col .. col + len)` lower-triangular slice into `dst`, narrowing from `dense_f64` if
            /// active.
            /// @param[in] col Zero-based column index.
            /// @param[out] dst Destination slice buffer of length at least `len`.
            /// @param[in] len Number of contiguous elements to copy.
            void copy_lower_col(std::size_t col, T* dst, std::size_t len) const noexcept
            {
                if (!dense_f64.is_empty())
                {
                    const double* src = &dense_f64(col, col);
                    for (std::size_t k = 0U; k < len; ++k)
                    {
                        dst[k] = static_cast<T>(src[k]);
                    }
                    return;
                }
                std::copy_n(lower_col_ptr(col), len, dst);
            }
        };

        /// @brief Copies squared distances into RFP slices in parallel and applies @p slice_fn to each slice.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @tparam SliceFn Callable invoked as @c slice_fn(ptr, len) on each populated RFP slice.
        /// @param[in] src Unified dense or packed lower-triangular squared-distance source.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] slice_fn In-place kernel transform applied to each RFP slice.
        template <KernelScalarConcept T, typename SliceFn>
        void eval_sq_dist_rfp_slices(const SquareDistRfpSource<T>& src, RfpMut<T> out, SliceFn&& slice_fn) noexcept
        {
            const std::size_t n = src.n;
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    if (sl.is_col_slice)
                    {
                        src.copy_lower_col(sl.anchor, sl.ptr, sl.len);
                    }
                    else
                    {
                        for (std::size_t k = 0U; k < sl.len; ++k)
                        {
                            sl.ptr[k] = src.at_lower(sl.anchor, sl.partner_begin + k);
                        }
                    }
                    slice_fn(sl.ptr, sl.len);
                }
            }
            );
        }

        /// @brief Evaluates an isotropic or distance-supplied leaf kernel from @p src into RFP storage.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf Kernel leaf variant to evaluate.
        /// @param[in] src Pre-validated dense or packed lower-triangular squared-distance source.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] exp_mode Exponential backend mode.
        /// @return Empty expected value on success, or @c GprError if the leaf requires coordinates.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> eval_leaf_dist_source_rfp(
            const KernelLeaf& leaf, const SquareDistRfpSource<T>& src, RfpMut<T> out
        )
        {
            const std::size_t n = src.n;
            if (const auto* rbf = std::get_if<RbfKernel>(&leaf))
            {
                const T ell = static_cast<T>(rbf->lengthscale());
                const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                eval_sq_dist_rfp_slices(src, out, [neg_inv_2l2](T* ptr, std::size_t len) noexcept {
                    detail::exp_scaled_nonpos_in_place(ptr, len, neg_inv_2l2);
                });
                return {};
            }
            if (const auto* mat = std::get_if<MaternKernel>(&leaf))
            {
                const T scale_sq =
                    matern_scale_sq<T>(mat->nu()) / static_cast<T>(mat->lengthscale() * mat->lengthscale());
                const MaternNu nu = mat->nu();
                eval_sq_dist_rfp_slices(src, out, [scale_sq, nu](T* ptr, std::size_t len) noexcept {
                    detail::matern_s2_in_place(ptr, len, scale_sq, nu);
                });
                return {};
            }
            if (const auto* per = std::get_if<PeriodicKernel>(&leaf))
            {
                const T ell = static_cast<T>(per->lengthscale());
                const T period = static_cast<T>(per->period());
                const T neg_coeff = -T{2} / (ell * ell);
                const T pi_p = std::numbers::pi_v<T> / period;
                eval_sq_dist_rfp_slices(src, out, [neg_coeff, pi_p](T* ptr, std::size_t len) noexcept {
                    transform_periodic_d2_slice_in_place(ptr, len, neg_coeff, pi_p);
                });
                return {};
            }
            if (const auto* rq = std::get_if<RationalQuadraticKernel>(&leaf))
            {
                const T ell = static_cast<T>(rq->lengthscale());
                const T alpha = static_cast<T>(rq->alpha());
                const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                eval_sq_dist_rfp_slices(src, out, [w_scale, alpha](T* ptr, std::size_t len) noexcept {
                    transform_rq_slice_in_place(ptr, len, w_scale, alpha);
                });
                return {};
            }
            if (const auto* ck = std::get_if<ConstantKernel>(&leaf))
            {
                fill_rfp(out, static_cast<T>(ck->constant()));
                return {};
            }
            if (const auto* wk = std::get_if<WhiteKernel>(&leaf))
            {
                fill_rfp(out, T{0});
                const T var = static_cast<T>(wk->variance());
                for (std::size_t s = 0U; s < n; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    sl.ptr[sl.diag_pos] = var;
                }
                return {};
            }
            return std::unexpected(
                GprError::unsupported_kernel_operation("coordinate-dependent leaf cannot use squared distances")
            );
        }

        /// @brief Computes weighted squared distances from coordinates directly into RFP slices.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @tparam SliceFn Callable invoked as @c slice_fn(ptr, len) after optional s^2 capture.
        /// @param[in] x Coordinate matrix (n x d).
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] weights Optional per-dimension weights @c 1/l_j^2; empty implies unit weights.
        /// @param[in] slice_fn In-place kernel transform applied to each slice after computing squared distances.
        /// @param[out] out_ard_s2_rfp Optional RFP buffer capturing un-transformed weighted squared distances.
        template <KernelScalarConcept T, typename SliceFn>
        void eval_points_sq_dist_rfp_slices(
            MatrixRef<T> x,
            RfpMut<T> out,
            ArdWeightView<T> weights,
            SliceFn&& slice_fn,
            std::span<T> out_ard_s2_rfp = {}
        ) noexcept
        {
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            const bool use_weights = !weights.empty();
            const T w0 = use_weights ? weights[0U] : T{1};
            const bool capture_s2 = (out_ard_s2_rfp.size() == rfp_size(n));
            RfpMut<T> s2_rfp = capture_s2 ? RfpMut<T>(out_ard_s2_rfp.data(), n) : RfpMut<T>{};
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    detail::set_scaled_sq_diff_slice(
                        sl.ptr, x.col(0U).data() + sl.partner_begin, x(sl.anchor, 0U), w0, sl.len
                    );
                    for (std::size_t dim = 1U; dim < d; ++dim)
                    {
                        const auto col_vec = x.col(dim);
                        const T w_d = use_weights ? weights[dim] : T{1};
                        detail::add_scaled_sq_diff_slice(
                            sl.ptr, col_vec.data() + sl.partner_begin, col_vec[sl.anchor], w_d, sl.len
                        );
                    }
                    sl.ptr[sl.diag_pos] = T{0};
                    if (capture_s2)
                    {
                        const auto s2_sl = rfp_slice(s2_rfp, s);
                        std::copy_n(sl.ptr, sl.len, s2_sl.ptr);
                    }
                    slice_fn(sl.ptr, sl.len);
                }
            }
            );
        }

        /// @brief Combines supplied per-dimension ARD squared distances directly into RFP slices.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @tparam SliceFn Callable invoked as @c slice_fn(ptr, len) after optional s^2 capture.
        /// @param[in] ard View over supplied packed or borrowed per-dimension lower-triangle distances.
        /// @param[in] weights Per-dimension inverse squared lengthscales.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] slice_fn In-place kernel transform applied to each combined RFP slice.
        /// @param[out] out_ard_s2_rfp Optional RFP buffer capturing combined ARD weighted squared distances.
        template <KernelScalarConcept T, typename SliceFn>
        void eval_packed_ard_rfp_slices(
            const ArdSquareView<T>& ard,
            ArdWeightView<T> weights,
            RfpMut<T> out,
            SliceFn&& slice_fn,
            std::span<T> out_ard_s2_rfp = {}
        ) noexcept
        {
            const std::size_t n = ard.n;
            const std::size_t per_dim = ard.per_dim;
            const bool capture_s2 = (out_ard_s2_rfp.size() == per_dim);
            RfpMut<T> s2_rfp = capture_s2 ? RfpMut<T>(out_ard_s2_rfp.data(), n) : RfpMut<T>{};
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    if (sl.is_col_slice)
                    {
                        ard.accum_lower_col(sl.ptr, sl.anchor, sl.anchor, weights, sl.len);
                    }
                    else
                    {
                        const T w0 = weights[0U];
                        for (std::size_t k = 0U; k < sl.diag_pos; ++k)
                        {
                            sl.ptr[k] = ard.at(0U, sl.anchor, sl.partner_begin + k) * w0;
                        }
                        for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                        {
                            const T wd = weights[dim];
                            for (std::size_t k = 0U; k < sl.diag_pos; ++k)
                            {
                                sl.ptr[k] += ard.at(dim, sl.anchor, sl.partner_begin + k) * wd;
                            }
                        }
                    }
                    sl.ptr[sl.diag_pos] = T{0};
                    if (capture_s2)
                    {
                        const auto s2_sl = rfp_slice(s2_rfp, s);
                        std::copy_n(sl.ptr, sl.len, s2_sl.ptr);
                    }
                    slice_fn(sl.ptr, sl.len);
                }
            }
            );
        }

        /// @brief Transforms a precomputed ARD s^2 RFP buffer into kernel values in parallel.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf ARD kernel leaf variant.
        /// @param[in] s2_rfp_span Precomputed ARD weighted squared distances stored in RFP layout.
        /// @param[in] n Matrix order n.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] exp_mode Exponential backend mode.
        template <KernelScalarConcept T>
        void eval_ard_from_s2_rfp(
            const KernelLeaf& leaf, std::span<const T> s2_rfp_span, std::size_t n, RfpMut<T> out
        ) noexcept
        {
            const RfpRef<T> s2_rfp(s2_rfp_span.data(), n);
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto src_sl = rfp_slice(s2_rfp, s);
                    const auto dst_sl = rfp_slice(out, s);
                    transform_ard_rfp_slice_from_s2(
                        leaf, src_sl.ptr, dst_sl.ptr, dst_sl.len, dst_sl.diag_pos
                    );
                }
            }
            );
        }

        /// @brief Applies sparse ARD lengthscale delta updates to one RFP s^2 slice.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in,out] dst_ptr Pointer to cached s^2 entries for slice @p sl.
        /// @param[in] sl Geometry descriptor for the current RFP slice.
        /// @param[in] use_supplied True when reading per-dimension supplied distances rather than coordinates @p x.
        /// @param[in] x Coordinate matrix used when @p use_supplied is false.
        /// @param[in] ard Supplied per-dimension distance view used when @p use_supplied is true.
        /// @param[in] ls Current ARD lengthscale vector.
        /// @param[in] prev_ls Previously committed ARD lengthscale vector.
        /// @param[in] plan Analyzed delta plan listing changed dimensions.
        template <KernelScalarConcept T>
        void apply_ard_delta_rfp_slice(
            T* dst_ptr,
            const RfpSlice<T>& sl,
            bool use_supplied,
            MatrixRef<T> x,
            const ArdSquareView<T>& ard,
            std::span<const double> ls,
            std::span<const double> prev_ls,
            const ArdDeltaPlan& plan
        ) noexcept
        {
            auto add_dim_delta = [&](std::size_t dim, double delta_w_d) noexcept
            {
                const T delta_w = static_cast<T>(delta_w_d);
                if (delta_w == T{0})
                {
                    return;
                }
                if (use_supplied)
                {
                    if (sl.is_col_slice)
                    {
                        ard.axpy_lower_col(dst_ptr, dim, sl.anchor, sl.anchor, delta_w, sl.len);
                    }
                    else
                    {
                        for (std::size_t k = 0U; k < sl.diag_pos; ++k)
                        {
                            dst_ptr[k] += ard.at(dim, sl.anchor, sl.partner_begin + k) * delta_w;
                        }
                    }
                }
                else
                {
                    const auto col_vec = x.col(dim);
                    detail::add_scaled_sq_diff_slice(
                        dst_ptr, col_vec.data() + sl.partner_begin, col_vec[sl.anchor], delta_w, sl.len
                    );
                }
            };
            if (plan.changed_dims <= k_inline_ard_delta_cap)
            {
                for (std::size_t idx = 0U; idx < plan.inline_count; ++idx)
                {
                    add_dim_delta(plan.inline_deltas[idx].dim, plan.inline_deltas[idx].delta_w);
                }
                return;
            }
            for (std::size_t dim = 0U; dim < ls.size(); ++dim)
            {
                if (std::bit_cast<std::uint64_t>(prev_ls[dim]) == std::bit_cast<std::uint64_t>(ls[dim]))
                {
                    continue;
                }
                const double old_w = 1.0 / (prev_ls[dim] * prev_ls[dim]);
                const double new_w = 1.0 / (ls[dim] * ls[dim]);
                add_dim_delta(dim, new_w - old_w);
            }
        }

        /// @brief Fully recomputes the ARD s^2 RFP cache from inputs and optionally evaluates the kernel output.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf ARD kernel leaf variant.
        /// @param[in] ls Current ARD lengthscale vector.
        /// @param[in] x Coordinate matrix when using coordinate inputs.
        /// @param[in] ard Supplied per-dimension distance view when using supplied inputs.
        /// @param[in] use_supplied True to consume @p ard instead of @p x.
        /// @param[in] n Square matrix order n.
        /// @param[out] ard_s2_cache Destination span storing recomputed s^2 entries in RFP layout.
        /// @param[in,out] eval_out Optional RFP output receiving evaluated kernel values when non-null.
        /// @param[in] exp_mode Exponential backend mode.
        /// @return Empty expected value on success, or @c GprError on invalid weights.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> rebuild_ard_s2_rfp(
            const KernelLeaf& leaf,
            std::span<const double> ls,
            MatrixRef<T> x,
            const ArdSquareView<T>& ard,
            bool use_supplied,
            std::size_t n,
            std::span<T> ard_s2_cache,
            RfpMut<T>* eval_out
        )
        {
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                parallel_for_rfp_slices(
                    n, 128U, [&](std::size_t s_begin, std::size_t s_end)
                {
                    for (std::size_t s = s_begin; s < s_end; ++s)
                    {
                        const auto s2_sl = rfp_slice(s2_rfp, s);
                        if (use_supplied)
                        {
                            if (s2_sl.is_col_slice)
                            {
                                ard.accum_lower_col(s2_sl.ptr, s2_sl.anchor, s2_sl.anchor, weights, s2_sl.len);
                            }
                            else
                            {
                                const T w0 = weights[0U];
                                for (std::size_t k = 0U; k < s2_sl.diag_pos; ++k)
                                {
                                    s2_sl.ptr[k] = ard.at(0U, s2_sl.anchor, s2_sl.partner_begin + k) * w0;
                                }
                                for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                                {
                                    const T wd = weights[dim];
                                    for (std::size_t k = 0U; k < s2_sl.diag_pos; ++k)
                                    {
                                        s2_sl.ptr[k] += ard.at(dim, s2_sl.anchor, s2_sl.partner_begin + k) * wd;
                                    }
                                }
                            }
                        }
                        else
                        {
                            detail::set_scaled_sq_diff_slice(
                                s2_sl.ptr, x.col(0U).data() + s2_sl.partner_begin, x(s2_sl.anchor, 0U), weights[0U],
                                s2_sl.len
                            );
                            for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                            {
                                const auto col_vec = x.col(dim);
                                detail::add_scaled_sq_diff_slice(
                                    s2_sl.ptr, col_vec.data() + s2_sl.partner_begin, col_vec[s2_sl.anchor],
                                    weights[dim], s2_sl.len
                                );
                            }
                        }
                        s2_sl.ptr[s2_sl.diag_pos] = T{0};
                        if (eval_out != nullptr)
                        {
                            const auto out_sl = rfp_slice(*eval_out, s);
                            transform_ard_rfp_slice_from_s2(
                                leaf, s2_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos
                            );
                        }
                    }
                }
                );
                return {};
            }
            );
        }

    }  // namespace

    /// @brief Evaluates an isotropic or distance leaf from a dense lower-triangle distance matrix into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] dist Square matrix whose lower triangle holds pairwise squared distances.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] exp_mode Exponential backend mode.
    /// @param[in] validate_entries If true, validates finiteness of lower-triangle entries.
    /// @param[in] dist_f64 Optional borrowed double squared-distance matrix narrowed on the fly when `T` is float.
    /// @return Empty expected value on success, or @c GprError on validation or leaf failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_dist_rfp(
        const KernelLeaf& leaf,
        MatrixRef<T> dist,
        RfpMut<T> out,
        bool validate_entries,
        MatrixRef<double> dist_f64
    )
    {
        if (!dist_f64.is_empty())
        {
            if (auto v = validate_rfp_dist(dist_f64, out, validate_entries); !v.has_value())
            {
                return v;
            }
            return eval_leaf_dist_source_rfp(
                leaf, SquareDistRfpSource<T>{.dense = {}, .packed = {}, .dense_f64 = dist_f64, .n = dist_f64.rows()},
                out
            );
        }
        if (auto v = validate_rfp_dist(dist, out, validate_entries); !v.has_value())
        {
            return v;
        }
        return eval_leaf_dist_source_rfp(
            leaf, SquareDistRfpSource<T>{.dense = dist, .packed = {}, .dense_f64 = {}, .n = dist.rows()}, out
        );
    }

    /// @brief Evaluates an isotropic or distance leaf from packed lower-triangle squared distances into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] packed_lower Packed column-major lower-triangle squared distances.
    /// @param[in] n Square matrix order n.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] exp_mode Exponential backend mode.
    /// @param[in] validate_entries If true, validates finiteness of packed entries.
    /// @return Empty expected value on success, or @c GprError on validation or leaf failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_dist_packed_rfp(
        const KernelLeaf& leaf,
        std::span<const T> packed_lower,
        std::size_t n,
        RfpMut<T> out,
        bool validate_entries
    )
    {
        if (auto v = validate_rfp_packed_dist<T>(packed_lower, n, out, validate_entries); !v.has_value())
        {
            return v;
        }
        return eval_leaf_dist_source_rfp(
            leaf, SquareDistRfpSource<T>{.dense = {}, .packed = packed_lower, .dense_f64 = {}, .n = n}, out
        );
    }

    /// @brief Evaluates any built-in leaf kernel from training coordinates directly into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] x Coordinate matrix (n x d).
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] exp_mode Exponential backend mode.
    /// @param[in] cached_ls Optional cached ARD lengthscales matching dimension d.
    /// @param[out] out_ard_s2_rfp Optional RFP buffer capturing ARD weighted squared distances.
    /// @return Empty expected value on success, or @c GprError on invalid input or evaluation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_points_rfp(
        const KernelLeaf& leaf,
        MatrixRef<T> x,
        RfpMut<T> out,
        std::span<const double> cached_ls,
        std::span<T> out_ard_s2_rfp
    )
    {
        if (auto v = validate_rfp_points(x, out); !v.has_value())
        {
            return v;
        }
        const std::size_t n = x.rows();
        const std::size_t per_dim = rfp_size(n);
        if (!out_ard_s2_rfp.empty() && out_ard_s2_rfp.size() != per_dim)
        {
            return std::unexpected(GprError::length_mismatch("ARD s^2 output buffer size mismatch"));
        }
        return std::visit(
            [&](const auto& k) -> std::expected<void, GprError>
        {
            using LeafT = std::decay_t<decltype(k)>;
            if constexpr (std::is_same_v<LeafT, RbfKernel>)
            {
                const T ell = static_cast<T>(k.lengthscale());
                const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [neg_inv_2l2](T* ptr, std::size_t len) noexcept
                { detail::exp_scaled_nonpos_in_place(ptr, len, neg_inv_2l2); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, RbfArdKernel>)
            {
                return with_ard_ls(
                    k, cached_ls, [&](std::span<const double> ls)
                {
                    if (auto d = check_ard_dim<T>(x.cols(), ls.size()); !d.has_value())
                    {
                        return d;
                    }
                    return with_ard_inv_ell2<T>(
                        ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                    {
                        eval_points_sq_dist_rfp_slices(x, out, weights, [](T* ptr, std::size_t len) noexcept {
                            detail::exp_scaled_nonpos_in_place(ptr, len, T{-0.5});
                        }, out_ard_s2_rfp);
                        return {};
                    }
                    );
                }
                );
            }
            else if constexpr (std::is_same_v<LeafT, MaternKernel>)
            {
                const T scale_sq = matern_scale_sq<T>(k.nu()) / static_cast<T>(k.lengthscale() * k.lengthscale());
                const MaternNu nu = k.nu();
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [scale_sq, nu](T* ptr, std::size_t len) noexcept
                { detail::matern_s2_in_place(ptr, len, scale_sq, nu); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, MaternArdKernel>)
            {
                return with_ard_ls(
                    k, cached_ls, [&](std::span<const double> ls)
                {
                    if (auto d = check_ard_dim<T>(x.cols(), ls.size()); !d.has_value())
                    {
                        return d;
                    }
                    const T c = matern_scale_sq<T>(k.nu());
                    const MaternNu nu = k.nu();
                    return with_ard_inv_ell2<T>(
                        ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                    {
                        eval_points_sq_dist_rfp_slices(
                            x, out, weights, [c, nu](T* ptr, std::size_t len) noexcept
                        { detail::matern_s2_in_place(ptr, len, c, nu); }, out_ard_s2_rfp
                        );
                        return {};
                    }
                    );
                }
                );
            }
            else if constexpr (std::is_same_v<LeafT, PeriodicKernel>)
            {
                const T ell = static_cast<T>(k.lengthscale());
                const T period = static_cast<T>(k.period());
                const T neg_coeff = -T{2} / (ell * ell);
                const T pi_p = std::numbers::pi_v<T> / period;
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [neg_coeff, pi_p](T* ptr, std::size_t len) noexcept
                { transform_periodic_d2_slice_in_place(ptr, len, neg_coeff, pi_p); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, RationalQuadraticKernel>)
            {
                const T ell = static_cast<T>(k.lengthscale());
                const T alpha = static_cast<T>(k.alpha());
                const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [w_scale, alpha](T* ptr, std::size_t len) noexcept
                { transform_rq_slice_in_place(ptr, len, w_scale, alpha); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, RationalQuadraticArdKernel>)
            {
                return with_ard_ls(
                    k, cached_ls, [&](std::span<const double> ls)
                {
                    if (auto d = check_ard_dim<T>(x.cols(), ls.size()); !d.has_value())
                    {
                        return d;
                    }
                    const T alpha = static_cast<T>(k.alpha());
                    const T rq_scale = T{1} / (T{2} * alpha);
                    return with_ard_inv_ell2<T>(
                        ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                    {
                        eval_points_sq_dist_rfp_slices(
                            x, out, weights, [rq_scale, alpha](T* ptr, std::size_t len) noexcept
                        { transform_rq_slice_in_place(ptr, len, rq_scale, alpha); }, out_ard_s2_rfp
                        );
                        return {};
                    }
                    );
                }
                );
            }
            else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
            {
                fill_rfp(out, static_cast<T>(k.constant()));
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, LinearKernel>)
            {
                const T var = static_cast<T>(k.variance());
                const std::size_t d = x.cols();
                parallel_for_rfp_slices(
                    n, 128U, [&](std::size_t s_begin, std::size_t s_end)
                {
                    for (std::size_t s = s_begin; s < s_end; ++s)
                    {
                        const auto sl = rfp_slice(out, s);
                        detail::set_dot_slice(sl.ptr, x.col(0U).data() + sl.partner_begin, x(sl.anchor, 0U), sl.len);
                        for (std::size_t dim = 1U; dim < d; ++dim)
                        {
                            const auto col_vec = x.col(dim);
                            detail::add_dot_slice(
                                sl.ptr, col_vec.data() + sl.partner_begin, col_vec[sl.anchor], sl.len
                            );
                        }
                        detail::scale_set_slice(sl.ptr, sl.ptr, var, sl.len);
                    }
                }
                );
                return {};
            }
            else
            {
                fill_rfp(out, T{0});
                const T var = static_cast<T>(k.variance());
                for (std::size_t s = 0U; s < n; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    sl.ptr[sl.diag_pos] = var;
                }
                return {};
            }
        }, leaf
        );
    }

    /// @brief Evaluates an ARD leaf kernel from supplied packed or borrowed per-dimension distances into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls ARD lengthscale vector of length d.
    /// @param[in] ard_packed Flattened per-dimension packed lower-triangle distances.
    /// @param[in] n Square matrix order n.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] exp_mode Exponential backend mode.
    /// @param[out] out_ard_s2_rfp Optional RFP buffer capturing combined ARD weighted squared distances.
    /// @param[in] ard_borrowed Optional span of per-dimension dense distance views overriding `ard_packed`.
    /// @param[in] ard_borrowed_f64 Optional borrowed double per-dimension `(n, n)` views narrowed on the fly.
    /// @return Empty expected value on success, or @c GprError on invalid shape, lengthscales, or leaf kind.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_ard_packed_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        std::span<const T> ard_packed,
        std::size_t n,
        RfpMut<T> out,
        std::span<T> out_ard_s2_rfp,
        std::span<const MatrixRef<T>> ard_borrowed,
        std::span<const MatrixRef<double>> ard_borrowed_f64
    )
    {
        if (n == 0U || ls.empty() || out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (out.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP output matrix order mismatch"));
        }
        const std::size_t per_dim = rfp_size(n);
        if (!ard_borrowed.empty())
        {
            if (auto ok = validate_ard_borrowed_views(ard_borrowed, ls.size(), n); !ok.has_value())
            {
                return std::unexpected(std::move(ok).error());
            }
        }
        else if (!ard_borrowed_f64.empty())
        {
            if (auto ok = validate_ard_borrowed_views(ard_borrowed_f64, ls.size(), n); !ok.has_value())
            {
                return std::unexpected(std::move(ok).error());
            }
        }
        else if (ard_packed.size() != ls.size() * per_dim)
        {
            return std::unexpected(GprError::length_mismatch("ARD cache size mismatch"));
        }
        if (!out_ard_s2_rfp.empty() && out_ard_s2_rfp.size() != per_dim)
        {
            return std::unexpected(GprError::length_mismatch("ARD s^2 output buffer size mismatch"));
        }
        const ArdSquareView<T> ard{
            .packed = ard_packed,
            .borrowed = ard_borrowed,
            .borrowed_f64 = ard_borrowed_f64,
            .n = n,
            .per_dim = per_dim,
        };
        if (std::holds_alternative<RbfArdKernel>(leaf))
        {
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                eval_packed_ard_rfp_slices(ard, weights, out, [](T* ptr, std::size_t len) noexcept {
                    detail::exp_scaled_nonpos_in_place(ptr, len, T{-0.5});
                }, out_ard_s2_rfp);
                return {};
            }
            );
        }
        if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
        {
            const T c = matern_scale_sq<T>(mat->nu());
            const MaternNu nu = mat->nu();
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                eval_packed_ard_rfp_slices(ard, weights, out, [c, nu](T* ptr, std::size_t len) noexcept {
                    detail::matern_s2_in_place(ptr, len, c, nu);
                }, out_ard_s2_rfp);
                return {};
            }
            );
        }
        if (const auto* rq = std::get_if<RationalQuadraticArdKernel>(&leaf))
        {
            const T alpha = static_cast<T>(rq->alpha());
            const T rq_scale = T{1} / (T{2} * alpha);
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                eval_packed_ard_rfp_slices(
                    ard, weights, out, [rq_scale, alpha](T* ptr, std::size_t len) noexcept
                { transform_rq_slice_in_place(ptr, len, rq_scale, alpha); }, out_ard_s2_rfp
                );
                return {};
            }
            );
        }
        return std::unexpected(GprError::unsupported_kernel_operation("leaf does not consume packed ARD distances"));
    }

    /// @brief Evaluates an ARD leaf kernel in RFP storage using incremental delta updates from cached s^2.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls Current ARD lengthscale vector.
    /// @param[in] x Coordinate matrix when evaluating from coordinates.
    /// @param[in] ard_packed Supplied per-dimension packed distances when @p ard_borrowed is empty.
    /// @param[in] n Square matrix order n.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] exp_mode Exponential backend mode.
    /// @param[in,out] ard_s2_cache Cached ARD weighted squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscale vector matching @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Sequential incremental update step counter.
    /// @param[in] commit_s2 If true, commits updated s^2 and lengthscales into cache buffers.
    /// @param[in] ard_borrowed Optional per-dimension dense views overriding `ard_packed`.
    /// @param[in] ard_borrowed_f64 Optional borrowed double per-dimension `(n, n)` views narrowed on the fly.
    /// @return Empty expected value on success, or @c GprError on validation or evaluation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_ard_incremental_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        MatrixRef<T> x,
        std::span<const T> ard_packed,
        std::size_t n,
        RfpMut<T> out,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2,
        std::span<const MatrixRef<T>> ard_borrowed,
        std::span<const MatrixRef<double>> ard_borrowed_f64
    )
    {
        if (out.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP output matrix order mismatch"));
        }
        auto mode_res = validate_ard_incremental_inputs(leaf, ls, x, ard_packed, ard_borrowed, ard_borrowed_f64, n);
        if (!mode_res.has_value())
        {
            return std::unexpected(std::move(mode_res).error());
        }
        const ArdInputMode mode = *mode_res;
        const std::size_t per_dim = rfp_size(n);
        const ArdSquareView<T> ard{
            .packed = ard_packed,
            .borrowed = ard_borrowed,
            .borrowed_f64 = ard_borrowed_f64,
            .n = n,
            .per_dim = per_dim,
        };

        if (ard_s2_cache.size() != per_dim || prev_ls.size() < ls.size())
        {
            if (commit_s2)
            {
                s2_valid = false;
                inc_steps = 0U;
            }
            return mode.use_supplied
                ? leaf_apply_ard_packed_rfp(leaf, ls, ard_packed, n, out, {}, ard_borrowed, ard_borrowed_f64)
                : leaf_apply_points_rfp(leaf, x, out, ls);
        }

        constexpr std::size_t k_max_inc_steps = std::same_as<T, float> ? 16U : 64U;
        const ArdDeltaPlan plan = analyze_ard_delta<T>(ls, prev_ls, s2_valid, inc_steps, k_max_inc_steps);

        if (plan.can_increment)
        {
            if (plan.changed_dims == 0U)
            {
                if (commit_s2)
                {
                    std::ranges::copy(ls, prev_ls.begin());
                }
                eval_ard_from_s2_rfp<T>(leaf, ard_s2_cache, n, out);
                return {};
            }
            if (!mode.use_supplied)
            {
                if (auto fin = validate_uncached_changed_cols(x, ls, prev_ls, plan); !fin.has_value())
                {
                    return fin;
                }
            }
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto s2_sl = rfp_slice(s2_rfp, s);
                    const auto out_sl = rfp_slice(out, s);
                    if (commit_s2)
                    {
                        apply_ard_delta_rfp_slice(s2_sl.ptr, s2_sl, mode.use_supplied, x, ard, ls, prev_ls, plan);
                        transform_ard_rfp_slice_from_s2(
                            leaf, s2_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos
                        );
                    }
                    else
                    {
                        std::copy_n(s2_sl.ptr, s2_sl.len, out_sl.ptr);
                        apply_ard_delta_rfp_slice(out_sl.ptr, out_sl, mode.use_supplied, x, ard, ls, prev_ls, plan);
                        transform_ard_rfp_slice_from_s2(
                            leaf, out_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos
                        );
                    }
                }
            }
            );
            if (commit_s2)
            {
                ++inc_steps;
                std::ranges::copy(ls, prev_ls.begin());
            }
            return {};
        }

        if (!commit_s2)
        {
            return mode.use_supplied
                ? leaf_apply_ard_packed_rfp(leaf, ls, ard_packed, n, out, {}, ard_borrowed, ard_borrowed_f64)
                : leaf_apply_points_rfp(leaf, x, out, ls);
        }

        if (!mode.use_supplied)
        {
            if (auto v = validate_rfp_points(x, out); !v.has_value())
            {
                return v;
            }
        }
        if (auto res = rebuild_ard_s2_rfp(leaf, ls, x, ard, mode.use_supplied, n, ard_s2_cache, &out);
            !res.has_value())
        {
            return res;
        }
        s2_valid = true;
        inc_steps = 0U;
        std::ranges::copy(ls, prev_ls.begin());
        return {};
    }

    /// @brief Commits or rebuilds the cached ARD s^2 RFP baseline for a leaf without producing kernel values.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls Target ARD lengthscale vector to commit.
    /// @param[in] x Coordinate matrix when evaluating from coordinates.
    /// @param[in] ard_packed Supplied per-dimension packed distances.
    /// @param[in] n Square matrix order n.
    /// @param[in,out] ard_s2_cache Cached ARD weighted squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscale vector synchronized with @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Sequential incremental update step counter.
    /// @param[in] ard_borrowed Optional per-dimension dense views overriding `ard_packed`.
    /// @param[in] ard_borrowed_f64 Optional borrowed double per-dimension `(n, n)` views narrowed on the fly.
    /// @return Empty expected value on success, or @c GprError on validation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_commit_ard_s2_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        MatrixRef<T> x,
        std::span<const T> ard_packed,
        std::size_t n,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        std::span<const MatrixRef<T>> ard_borrowed,
        std::span<const MatrixRef<double>> ard_borrowed_f64
    )
    {
        auto mode_res = validate_ard_incremental_inputs(leaf, ls, x, ard_packed, ard_borrowed, ard_borrowed_f64, n);
        if (!mode_res.has_value())
        {
            return std::unexpected(std::move(mode_res).error());
        }
        const ArdInputMode mode = *mode_res;
        const std::size_t per_dim = rfp_size(n);
        const ArdSquareView<T> ard{
            .packed = ard_packed,
            .borrowed = ard_borrowed,
            .borrowed_f64 = ard_borrowed_f64,
            .n = n,
            .per_dim = per_dim,
        };
        if (ard_s2_cache.size() != per_dim || prev_ls.size() < ls.size())
        {
            return std::unexpected(GprError::length_mismatch("ARD s^2 baseline buffer size mismatch"));
        }

        constexpr std::size_t k_max_inc_steps = std::same_as<T, float> ? 16U : 64U;
        const ArdDeltaPlan plan = analyze_ard_delta<T>(ls, prev_ls, s2_valid, inc_steps, k_max_inc_steps - 1U);

        if (plan.can_increment)
        {
            if (plan.changed_dims == 0U)
            {
                return {};
            }
            if (!mode.use_supplied)
            {
                if (auto fin = validate_uncached_changed_cols(x, ls, prev_ls, plan); !fin.has_value())
                {
                    return fin;
                }
            }
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto s2_sl = rfp_slice(s2_rfp, s);
                    apply_ard_delta_rfp_slice(s2_sl.ptr, s2_sl, mode.use_supplied, x, ard, ls, prev_ls, plan);
                    s2_sl.ptr[s2_sl.diag_pos] = T{0};
                }
            }
            );
            ++inc_steps;
            std::ranges::copy(ls, prev_ls.begin());
            return {};
        }

        if (!mode.use_supplied)
        {
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            if (auto v = validate_rfp_points(x, s2_rfp); !v.has_value())
            {
                return v;
            }
        }
        if (auto res = rebuild_ard_s2_rfp<T>(
                leaf, ls, x, ard, mode.use_supplied, n, ard_s2_cache, nullptr
            );
            !res.has_value())
        {
            return res;
        }
        s2_valid = true;
        inc_steps = 0U;
        std::ranges::copy(ls, prev_ls.begin());
        return {};
    }



    template std::expected<void, GprError> leaf_apply_dist_rfp<double>(
        const KernelLeaf&, MatrixRef<double>, RfpMut<double>, bool, MatrixRef<double>
    );
    template std::expected<void, GprError> leaf_apply_dist_rfp<float>(
        const KernelLeaf&, MatrixRef<float>, RfpMut<float>, bool, MatrixRef<double>
    );
    template std::expected<void, GprError> leaf_apply_dist_packed_rfp<double>(
        const KernelLeaf&, std::span<const double>, std::size_t, RfpMut<double>, bool
    );
    template std::expected<void, GprError> leaf_apply_dist_packed_rfp<float>(
        const KernelLeaf&, std::span<const float>, std::size_t, RfpMut<float>, bool
    );
    template std::expected<void, GprError> leaf_apply_points_rfp<double>(
        const KernelLeaf&, MatrixRef<double>, RfpMut<double>, std::span<const double>, std::span<double>
    );
    template std::expected<void, GprError> leaf_apply_points_rfp<float>(
        const KernelLeaf&, MatrixRef<float>, RfpMut<float>, std::span<const double>, std::span<float>
    );
    template std::expected<void, GprError> leaf_apply_ard_packed_rfp<double>(
        const KernelLeaf&,
        std::span<const double>,
        std::span<const double>,
        std::size_t,
        RfpMut<double>,
        std::span<double>,
        std::span<const MatrixRef<double>>,
        std::span<const MatrixRef<double>>
    );
    template std::expected<void, GprError> leaf_apply_ard_packed_rfp<float>(
        const KernelLeaf&,
        std::span<const double>,
        std::span<const float>,
        std::size_t,
        RfpMut<float>,
        std::span<float>,
        std::span<const MatrixRef<float>>,
        std::span<const MatrixRef<double>>
    );
    template std::expected<void, GprError> leaf_apply_ard_incremental_rfp<double>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<double>,
        std::span<const double>,
        std::size_t,
        RfpMut<double>,
        std::span<double>,
        std::span<double>,
        bool&,
        std::size_t&,
        bool,
        std::span<const MatrixRef<double>>,
        std::span<const MatrixRef<double>>
    );
    template std::expected<void, GprError> leaf_apply_ard_incremental_rfp<float>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<float>,
        std::span<const float>,
        std::size_t,
        RfpMut<float>,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&,
        bool,
        std::span<const MatrixRef<float>>,
        std::span<const MatrixRef<double>>
    );
    template std::expected<void, GprError> leaf_commit_ard_s2_rfp<double>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<double>,
        std::span<const double>,
        std::size_t,
        std::span<double>,
        std::span<double>,
        bool&,
        std::size_t&,
        std::span<const MatrixRef<double>>,
        std::span<const MatrixRef<double>>
    );
    template std::expected<void, GprError> leaf_commit_ard_s2_rfp<float>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<float>,
        std::span<const float>,
        std::size_t,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&,
        std::span<const MatrixRef<float>>,
        std::span<const MatrixRef<double>>
    );

}  // namespace cxxgpr::detail
