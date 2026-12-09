// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval.hpp
/// @brief Internal kernel leaf evaluation, gradient, Hessian, and packed ARD dispatch declarations.
/// @details Declares low-level leaf operations shared by KernelSpec, CompiledKernel, and
/// CompiledDistanceKernel across squared-distance, coordinate, and packed lower-triangular ARD inputs.
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/spec.hpp"
#include "cxxgpr/precision/policy.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

/// @brief Internal implementation helpers for kernel leaf evaluation and parameter dispatch.
namespace cxxgpr::detail
{

    /// @brief Populates per-leaf cached ARD lengthscale vectors in place without reallocating existing capacities.
    /// @details Writes each ARD leaf's lengthscales into cached_ls[idx] and clears non-ARD entries while retaining
    /// vector capacity.
    /// @param[in] leaves Compiled kernel leaf vector.
    /// @param[in,out] cached_ls Per-leaf lengthscale snapshot vectors resized to leaves.size().
    void refresh_cached_ls_entries(std::span<const KernelLeaf> leaves, std::vector<std::vector<double>>& cached_ls);

    /// @brief Atomically updates all leaf hyperparameters in leaves from log-space params without hot-path allocations
    /// for built-in leaves.
    /// @details When leaves contains only built-in leaf types, validates every parameter against its leaf bounds before
    /// updating leaves in place so neither validation nor update allocates. When a CustomKernel is present, stages a
    /// copy of leaves so any custom set_params() error rolls back all leaves atomically.
    /// @param[in,out] leaves Compiled kernel leaf vector to update.
    /// @param[in] params Log-space parameter span of length expected_params.
    /// @param[in] expected_params Expected flattened parameter count across leaves.
    /// @return Empty expected on success, or GprError leaving leaves unchanged.
    /// @retval GprErrorCode::LengthMismatch When params.size() != expected_params.
    /// @retval GprErrorCode::NonFiniteInput When any parameter is NaN or infinite.
    /// @retval GprErrorCode::InvalidInterval When any exponentiated value exits its leaf interval.
    [[nodiscard]] std::expected<void, GprError> set_leaves_params_atomic(
        std::vector<KernelLeaf>& leaves, std::span<const double> params, std::size_t expected_params
    );

    /// @brief Returns the coordinate representation mode required by a single kernel leaf.
    /// @details Maps isotropic leaves and CustomKernel to Dist, ARD and Linear leaves to Points,
    /// and ConstantKernel/WhiteKernel to Either.
    /// @param[in] leaf Kernel leaf variant to inspect.
    /// @return Required CoordMode for leaf.
    [[nodiscard]] CoordMode leaf_coord_mode(const KernelLeaf& leaf) noexcept;

    /// @brief Returns the number of log-space hyperparameters owned by a single kernel leaf.
    /// @details Delegates to the active variant member's num_params().
    /// @param[in] leaf Kernel leaf variant to inspect.
    /// @return Number of log-space hyperparameters.
    [[nodiscard]] std::size_t leaf_num_params(const KernelLeaf& leaf) noexcept;

    /// @brief Writes a kernel leaf's unconstrained log-space hyperparameters into out.
    /// @details Delegates to the active variant member's get_params(out).
    /// @param[in] leaf Kernel leaf variant to query.
    /// @param[out] out Destination span sized to leaf_num_params(leaf).
    /// @return Empty expected on success or GprError on span length mismatch.
    /// @retval GprErrorCode::LengthMismatch When out.size() != leaf_num_params(leaf).
    [[nodiscard]] std::expected<void, GprError> leaf_get_params(const KernelLeaf& leaf, std::span<double> out);

    /// @brief Atomically updates a kernel leaf's parameters from unconstrained log-space values.
    /// @details Delegates to the active variant member's set_params(params).
    /// @param[in,out] leaf Kernel leaf variant to update.
    /// @param[in] params Input span of log-space parameters sized to leaf_num_params(leaf).
    /// @return Empty expected on success or GprError on count mismatch, non-finite value, or bound error.
    /// @retval GprErrorCode::LengthMismatch When params.size() != leaf_num_params(leaf).
    /// @retval GprErrorCode::NonFiniteInput When any parameter is NaN or infinite.
    /// @retval GprErrorCode::InvalidInterval When any exponentiated value exits its leaf interval.
    [[nodiscard]] std::expected<void, GprError> leaf_set_params(KernelLeaf& leaf, std::span<const double> params);

    /// @brief Writes a kernel leaf's open parameter intervals in user units into out.
    /// @details Delegates to the active variant member's bounds_into(out).
    /// @param[in] leaf Kernel leaf variant to query.
    /// @param[out] out Destination span sized to leaf_num_params(leaf).
    /// @return Empty expected on success or GprError on span length mismatch.
    /// @retval GprErrorCode::LengthMismatch When out.size() != leaf_num_params(leaf).
    [[nodiscard]] std::expected<void, GprError> leaf_bounds_into(const KernelLeaf& leaf, std::span<Interval> out);




    /// @brief Evaluates a rectangular cross-covariance matrix for a leaf from squared distances.
    /// @details Supports isotropic distance leaves, ConstantKernel, WhiteKernel (writes 0), and CustomKernel.
    /// @tparam T Kernel evaluation scalar type (double or float).
    /// @param[in] leaf Kernel leaf variant to evaluate.
    /// @param[in] dist Column-major n1 x n2 squared-distance matrix.
    /// @param[out] out Column-major n1 x n2 destination cross-covariance matrix.
    /// @param[in] exp_mode Exponential evaluation backend (Accurate or FastApprox).
    /// @param[in] validate_entries When true, verifies all entries of `dist` are finite before evaluation.
    /// @param[in] dist_f64 Optional borrowed double squared-distance matrix narrowed on the fly when `T` is float.
    /// @return Empty expected on success or GprError on invalid inputs or coordinate-only leaf.
    /// @retval GprErrorCode::EmptyInput When dist is empty.
    /// @retval GprErrorCode::LengthMismatch When out shape differs from dist.
    /// @retval GprErrorCode::NonFiniteInput When `validate_entries` is true and any entry of dist is non-finite.
    /// @retval GprErrorCode::UnsupportedKernelOperation When leaf requires point coordinates.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_cross_dist(
        const KernelLeaf& leaf,
        MatrixRef<T> dist,
        MatrixMut<T> out,
        bool validate_entries = true,
        MatrixRef<double> dist_f64 = {}
    );

    /// @brief Evaluates a rectangular cross-covariance matrix for a leaf from coordinate matrices x1, x2.
    /// @details Computes k(x1_i, x2_j) across all pairs for any built-in leaf; rejects CustomKernel.
    /// @tparam T Kernel evaluation scalar type (double or float).
    /// @param[in] leaf Kernel leaf variant to evaluate.
    /// @param[in] x1 First point matrix of shape n1 x d in column-major order.
    /// @param[in] x2 Second point matrix of shape n2 x d in column-major order.
    /// @param[out] out Column-major n1 x n2 destination cross-covariance matrix.
    /// @param[in] exp_mode Exponential evaluation backend (Accurate or FastApprox).
    /// @param[in] cached_ls Pre-cached ARD lengthscales in double, or empty to read from leaf.
    /// @param[in] coordinates_validated True when the caller already checked all coordinates for finiteness.
    /// @return Empty expected on success or GprError on invalid inputs, shape/dim mismatch, or CustomKernel.
    /// @retval GprErrorCode::EmptyInput When x1 or x2 is empty.
    /// @retval GprErrorCode::LengthMismatch When out shape is not n1 x n2.
    /// @retval GprErrorCode::DimensionMismatch When x1.cols() != x2.cols() or disagrees with ARD dims.
    /// @retval GprErrorCode::NonFiniteInput When any entry of x1 or x2 is non-finite.
    /// @retval GprErrorCode::UnsupportedKernelOperation When leaf is CustomKernel.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_cross_points(
        const KernelLeaf& leaf,
        MatrixRef<T> x1,
        MatrixRef<T> x2,
        MatrixMut<T> out,
        std::span<const double> cached_ls = {},
        bool coordinates_validated = false
    );

    /// @brief Fills the training diagonal k(x_i, x_i) for a single kernel leaf over points x.
    /// @details Evaluates stationary leaves to 1, ConstantKernel to constant(), WhiteKernel to variance(),
    /// LinearKernel to variance * ||x_i||_2^2, and delegates CustomKernel to KernelTerm::fill_diag().
    /// @tparam T Kernel evaluation scalar type (double or float).
    /// @param[in] leaf Kernel leaf variant to evaluate.
    /// @param[in] x Column-major n x d input coordinate matrix.
    /// @param[out] out Destination span of length n receiving diagonal entries.
    /// @param[in] cached_ls Pre-cached ARD lengthscales in double, or empty to read from leaf.
    /// @return Empty expected on success or GprError on invalid input, length mismatch, or ARD mismatch.
    /// @retval GprErrorCode::EmptyInput When x is empty.
    /// @retval GprErrorCode::LengthMismatch When out.size() != x.rows().
    /// @retval GprErrorCode::DimensionMismatch When x.cols() disagrees with an ARD leaf's dimensions.
    /// @retval GprErrorCode::NonFiniteInput When any entry of x is non-finite.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_fill_diag(
        const KernelLeaf& leaf, MatrixRef<T> x, std::span<T> out, std::span<const double> cached_ls = {}
    );














    /// @brief Evaluates a square Gram matrix directly into normal lower RFP storage from squared distances.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] dist Column-major n x n squared-distance matrix.
    /// @param[out] out Normal lower RFP destination matrix view of order `n`.
    /// @param[in] exp_mode Exponential evaluation backend.
    /// @param[in] validate_entries When true, verifies active `dist` entries are finite.
    /// @param[in] dist_f64 Optional borrowed double squared-distance matrix narrowed on the fly when `T` is float.
    /// @return Empty expected on success, or validation/operation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_dist_rfp(
        const KernelLeaf& leaf,
        MatrixRef<T> dist,
        RfpMut<T> out,
        bool validate_entries = true,
        MatrixRef<double> dist_f64 = {}
    );

    /// @brief Evaluates a square Gram matrix directly into normal lower RFP storage from packed lower squared
    /// distances.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] packed_lower Column-major packed lower triangle of length `n * (n + 1) / 2`.
    /// @param[in] n Matrix order.
    /// @param[out] out Normal lower RFP destination matrix view of order `n`.
    /// @param[in] exp_mode Exponential evaluation backend.
    /// @param[in] validate_entries When true, checks packed entries are finite.
    /// @return Empty expected on success, or validation/operation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_dist_packed_rfp(
        const KernelLeaf& leaf,
        std::span<const T> packed_lower,
        std::size_t n,
        RfpMut<T> out,
        bool validate_entries = false
    );

    /// @brief Evaluates a square Gram matrix directly into normal lower RFP storage from point coordinates.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] x Column-major n x d coordinate matrix.
    /// @param[out] out Normal lower RFP destination matrix view of order `n`.
    /// @param[in] exp_mode Exponential evaluation backend.
    /// @param[in] cached_ls Optional cached ARD lengthscales.
    /// @param[out] out_ard_s2_rfp Optional RFP-ordered $s^2$ destination buffer of length `rfp_size(n)`.
    /// @return Empty expected on success, or validation/dimension/operation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_points_rfp(
        const KernelLeaf& leaf,
        MatrixRef<T> x,
        RfpMut<T> out,
        std::span<const double> cached_ls = {},
        std::span<T> out_ard_s2_rfp = {}
    );

    /// @brief Evaluates an ARD kernel leaf directly into normal lower RFP storage from packed or borrowed
    /// squared differences.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls Per-dimension lengthscale values.
    /// @param[in] ard_packed Lower-packed `(dx_d)^2` buffer, or empty when `ard_borrowed` is supplied.
    /// @param[in] n Matrix order.
    /// @param[out] out Normal lower RFP destination matrix view of order `n`.
    /// @param[in] exp_mode Exponential evaluation backend.
    /// @param[out] out_ard_s2_rfp Optional RFP-ordered $s^2$ buffer of length `rfp_size(n)`.
    /// @param[in] ard_borrowed Optional borrowed per-dimension `(n, n)` views when `ard_packed` is empty.
    /// @param[in] ard_borrowed_f64 Optional borrowed double per-dimension `(n, n)` views narrowed on the fly.
    /// @return Empty expected on success, or validation/shape/operation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_ard_packed_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        std::span<const T> ard_packed,
        std::size_t n,
        RfpMut<T> out,
        std::span<T> out_ard_s2_rfp = {},
        std::span<const MatrixRef<T>> ard_borrowed = {},
        std::span<const MatrixRef<double>> ard_borrowed_f64 = {}
    );

    /// @brief Evaluates an ARD kernel leaf incrementally directly into normal lower RFP storage.
    /// @details Maintains `ard_s2_cache` in normal lower RFP order of length `rfp_size(n)`.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls Current per-dimension lengthscales.
    /// @param[in] x Coordinate matrix `(n, d)` when `ard_packed` and `ard_borrowed` are empty.
    /// @param[in] ard_packed Lower-packed `(dx_d)^2` buffer, or empty.
    /// @param[in] n Matrix order.
    /// @param[out] out Normal lower RFP destination matrix view of order `n`.
    /// @param[in] exp_mode Exponential evaluation backend.
    /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered $s^2$ cache of length `rfp_size(n)`.
    /// @param[in,out] prev_ls Caller-owned lengthscale baseline buffer.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
    /// @param[in] commit_s2 True to mutate `ard_s2_cache` / `prev_ls`; false for non-destructive trials.
    /// @param[in] ard_borrowed Optional borrowed per-dimension `(n, n)` views.
    /// @param[in] ard_borrowed_f64 Optional borrowed double per-dimension `(n, n)` views narrowed on the fly.
    /// @return Empty expected on success, or validation/shape/operation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_ard_incremental_rfp(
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
        bool commit_s2 = true,
        std::span<const MatrixRef<T>> ard_borrowed = {},
        std::span<const MatrixRef<double>> ard_borrowed_f64 = {}
    );

    /// @brief Commits accepted ARD lengthscales to an RFP-ordered `ard_s2_cache` baseline.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls Accepted per-dimension lengthscales.
    /// @param[in] x Coordinate matrix `(n, d)` when `ard_packed` and `ard_borrowed` are empty.
    /// @param[in] ard_packed Lower-packed `(dx_d)^2` buffer, or empty.
    /// @param[in] n Matrix order.
    /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered $s^2$ cache of length `rfp_size(n)`.
    /// @param[in,out] prev_ls Caller-owned lengthscale baseline buffer.
    /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
    /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
    /// @param[in] ard_borrowed Optional borrowed per-dimension `(n, n)` views.
    /// @param[in] ard_borrowed_f64 Optional borrowed double per-dimension `(n, n)` views narrowed on the fly.
    /// @return Empty expected on success, or validation/shape/operation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_commit_ard_s2_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        MatrixRef<T> x,
        std::span<const T> ard_packed,
        std::size_t n,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        std::span<const MatrixRef<T>> ard_borrowed = {},
        std::span<const MatrixRef<double>> ard_borrowed_f64 = {}
    );



}  // namespace cxxgpr::detail
