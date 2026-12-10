// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval_cross.cpp
/// @brief Rectangular cross-covariance evaluation for kernel leaves over distance tables and point matrices.

#include "kernel/leaf_eval_common.hpp"

namespace cxxgpr::detail
{
    using namespace leaf_eval_internal;

    namespace
    {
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


        /// @brief Evaluates a single kernel leaf over a rectangular cross squared-distance matrix.
        /// @details Writes zero everywhere for `WhiteKernel` cross-covariances and rejects coordinate-only leaves.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] leaf Kernel leaf variant to evaluate.
        /// @param[in] dist Rectangular squared-distance matrix of shape `(n1, n2)`.
        /// @param[out] out Target cross-covariance matrix of shape `(n1, n2)`.
        /// @param[in] validate_entries When true, verifies all entries of `dist` are finite before evaluation.
        /// @return Empty expected on success, or validation/operation error.
        /// @retval GprErrorCode::UnsupportedKernelOperation If `leaf` requires point coordinates.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> eval_leaf_cross_dist(
            const KernelLeaf& leaf,
            MatrixRef<T> dist,
            MatrixMut<T> out,
            bool validate_entries
        )
        {
            // Validate rectangular cross distance matrix and output shape.
            if (auto v = validate_cross_dist(dist, out, validate_entries); !v.has_value())
            {
                return v;
            }
            const std::size_t n_rows = dist.rows();
            const std::size_t n_cols = dist.cols();
            auto copy_cross_col = [&](std::size_t col) noexcept
            {
                std::copy_n(&dist(0U, col), n_rows, &out(0U, col));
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
                    const MatrixRef<T> shape_ref = dist;
                    write_cross_dist(shape_ref, out, [c](T, std::size_t, std::size_t) { return c; });
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, WhiteKernel>)
                {
                    // Cross-covariance between distinct training and query observations has zero white noise.
                    const MatrixRef<T> shape_ref = dist;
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

    /// @return Empty expected on success, or validation/operation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_cross_dist(
        const KernelLeaf& leaf,
        MatrixRef<T> dist,
        MatrixMut<T> out,
        bool validate_entries
    )
    {
        return eval_leaf_cross_dist(leaf, dist, out, validate_entries);
    }

    /// @brief Evaluates a rectangular cross-covariance matrix for `leaf` from point coordinates.
    /// @details Public wrapper around `eval_leaf_cross_points`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] x1 First point matrix of shape `(n1, d)`.
    /// @param[in] x2 Second point matrix of shape `(n2, d)`.
    /// @param[out] out Output cross-covariance matrix of shape `(n1, n2)`.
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
    /// fills `variance()`, and `LinearKernel` evaluates $\sigma^2 \|x_i\|_2^2$.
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

    template std::expected<void, GprError> leaf_apply_cross_dist<double>(
        const KernelLeaf&, MatrixRef<double>, MatrixMut<double>, bool
    );
    template std::expected<void, GprError> leaf_apply_cross_dist<float>(
        const KernelLeaf&, MatrixRef<float>, MatrixMut<float>, bool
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

}  // namespace cxxgpr::detail
