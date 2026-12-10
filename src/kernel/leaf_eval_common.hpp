// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval_common.hpp
/// @brief Shared internal inline helpers for leaf parameter management, cross evaluation, and RFP evaluation.

#pragma once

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



namespace cxxgpr::detail::leaf_eval_internal
{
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


    /// @brief Applies `periodic` radial transformation in place over contiguous column slice `col_ptr[0..len)`.
    /// @details Converts squared distance `col_ptr[k] = d^2` into `-2 * sin^2(pi * sqrt(d^2) / period) / ell^2`
    /// and evaluates vectorized exponentials via `exp_scaled_nonpos_in_place`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in,out] col_ptr Contiguous column slice holding non-negative squared distances.
    /// @param[in] len Number of elements in the column slice.
    /// @param[in] inv_two_ell2_coeff Precomputed negative multiplier `-2 / ell^2`.
    /// @param[in] pi_over_period Precomputed constant `pi / period`.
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




}  // namespace cxxgpr::detail::leaf_eval_internal
