// SPDX-License-Identifier: Apache-2.0
/// @file inference.hpp
/// @brief Workspace-backed posterior prediction, covariance, sampling, and LOO evaluation routines.
/// @details Declares precision-parameterized Exact GPR inference functions over pre-factored lower
/// Cholesky factors L, pre-solved weights alpha, and reusable QueryWorkspace<P> buffers.
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/precision/policy.hpp"
#include "cxxgpr/workspace/buffers.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

/// @brief Root namespace of the cxxgpr Gaussian Process Regression library.
namespace cxxgpr
{

    /// @brief Computes posterior mean and diagonal predictive variance into out using pre-allocated buffers.
    /// @details Evaluates cross-covariance K_* = k(X, X_*), forms posterior mean mu_* = K_*^T * alpha,
    /// solves V = L^-1 * K_* in place, and evaluates diagonal variance max(0, k(x_*, x_*) - ||v||_2^2)
    /// (+ sigma_n^2 when options.variance_kind == VarianceKind::Observation) with zero heap allocation
    /// after workspace and output buffers are warmed up.
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] kernel Compiled execution-layer kernel tree in storage precision.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] x_train Column-major n x d training feature matrix in storage precision.
    /// @param[in] l_factor Normal lower RFP Cholesky factor L of A = K + sigma_n^2 I (order n).
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] x_query Column-major m x d query feature matrix in storage precision.
    /// @param[in] options Prediction configuration selecting latent or observation variance.
    /// @param[in,out] workspace Reusable query-time prediction workspace grown on demand.
    /// @param[out] out Destination Prediction structure populated with length-m mean and variance vectors.
    /// @return Empty expected on success, or GprError on invalid inputs, dimensions, or triangular solve failure.
    /// @retval GprErrorCode::EmptyInput When x_train, x_query, l_factor, or alpha is empty.
    /// @retval GprErrorCode::LengthMismatch When l_factor.order() != n or alpha.size() != n.
    /// @retval GprErrorCode::DimensionMismatch When x_query.cols() != x_train.cols() or disagrees with ARD dims.
    /// @retval GprErrorCode::NonFiniteInput When alpha or coordinates contain NaN or +/-Inf.
    /// @retval GprErrorCode::SizeOverflow When workspace sizing overflows std::size_t.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor has a non-positive diagonal pivot.
    /// @retval GprErrorCode::NonFiniteKernelValue When a latent predictive variance is NaN or +/-Inf.
    template <PrecisionPolicyConcept P>
    [[nodiscard]] std::expected<void, GprError> predict_into(
        const CompiledKernel<typename P::Storage>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<typename P::Storage> x_train,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        MatrixRef<typename P::Storage> x_query,
        const PredictOptions& options,
        QueryWorkspace<P>& workspace,
        Prediction<typename P::Refine>& out
    );

    /// @brief Computes posterior mean and diagonal predictive variance for query points x_query.
    /// @details Allocates a fresh Prediction<P::Refine> result and delegates to predict_into().
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] kernel Compiled execution-layer kernel tree in storage precision.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] x_train Column-major n x d training feature matrix in storage precision.
    /// @param[in] l_factor Normal lower RFP Cholesky factor L of A = K + sigma_n^2 I (order n).
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] x_query Column-major m x d query feature matrix in storage precision.
    /// @param[in] options Prediction configuration selecting latent or observation variance.
    /// @param[in,out] workspace Reusable query-time prediction workspace grown on demand.
    /// @return Populated Prediction<P::Refine>, or GprError if predict_into() fails.
    /// @retval GprErrorCode::EmptyInput When x_train, x_query, l_factor, or alpha is empty.
    /// @retval GprErrorCode::LengthMismatch When l_factor.order() != n or alpha.size() != n.
    /// @retval GprErrorCode::DimensionMismatch When x_query.cols() != x_train.cols() or disagrees with ARD dims.
    /// @retval GprErrorCode::NonFiniteInput When alpha or coordinates contain NaN or +/-Inf.
    /// @retval GprErrorCode::SizeOverflow When workspace sizing overflows std::size_t.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor has a non-positive diagonal pivot.
    /// @retval GprErrorCode::NonFiniteKernelValue When a latent predictive variance is NaN or +/-Inf.
    template <PrecisionPolicyConcept P>
    [[nodiscard]] std::expected<Prediction<typename P::Refine>, GprError> predict(
        const CompiledKernel<typename P::Storage>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<typename P::Storage> x_train,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        MatrixRef<typename P::Storage> x_query,
        const PredictOptions& options,
        QueryWorkspace<P>& workspace
    );

    /// @brief Computes closed-form Leave-One-Out predictive mean and variance (GPML §5.4.2) into out.
    /// @details Computes diagonal precision entries q_ii = [A^-1]_ii = ||L^-1 e_i||_2^2 in double precision
    /// over RFP storage, then evaluates mu_LOO,i = y_i - alpha_i / q_ii and
    /// sigma^2_LOO,i = 1 / q_ii (subtracting sigma_n^2 and clamping at 0 for VarianceKind::Latent),
    /// performing zero heap allocations when out already has capacity >= n.
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] l_factor Normal lower RFP Cholesky factor L of A = K + sigma_n^2 I (order n).
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] y_train Transformed training target vector y in refine precision (length n).
    /// @param[in] options Prediction configuration selecting latent or observation LOO variance.
    /// @param[in,out] scratch_rfp Caller-provided order-n mutable RFP workspace for L^-1 computation.
    /// @param[in,out] scratch_diag Caller-provided length-n double span receiving [A^-1]_ii.
    /// @param[out] out Destination Prediction structure populated with LOO means and variances.
    /// @return Empty expected on success, or GprError on invalid inputs, buffers, or non-positive q_ii.
    /// @retval GprErrorCode::EmptyInput When l_factor, alpha, or y_train is empty.
    /// @retval GprErrorCode::LengthMismatch When alpha/y_train/scratch sizes disagree with l_factor.order().
    /// @retval GprErrorCode::NonFiniteInput When alpha or y_train contains NaN or +/-Inf.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor is singular or yields q_ii <= 0.
    /// @retval GprErrorCode::NonFiniteKernelValue When 1 / q_ii, the LOO mean, or the LOO variance overflows to
    /// non-finite.
    template <PrecisionPolicyConcept P>
    [[nodiscard]] std::expected<void, GprError> loo_predict_into(
        const GaussianLikelihood& likelihood,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        std::span<const typename P::Refine> y_train,
        const PredictOptions& options,
        RfpMut<typename P::Storage> scratch_rfp,
        std::span<double> scratch_diag,
        Prediction<typename P::Refine>& out
    );

    /// @brief Computes closed-form Leave-One-Out predictive mean and variance (GPML §5.4.2).
    /// @details Allocates temporary order-n RFP and length-n double scratch buffers and delegates to
    /// loo_predict_into().
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] l_factor Normal lower RFP Cholesky factor L of A = K + sigma_n^2 I (order n).
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] y_train Transformed training target vector y in refine precision (length n).
    /// @param[in] options Prediction configuration selecting latent or observation LOO variance.
    /// @return Populated LOO Prediction<P::Refine>, or GprError on failure.
    /// @retval GprErrorCode::EmptyInput When l_factor, alpha, or y_train is empty.
    /// @retval GprErrorCode::SizeOverflow When rfp_size(n) overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When alpha/y_train lengths disagree with l_factor.order().
    /// @retval GprErrorCode::NonFiniteInput When alpha or y_train contains NaN or +/-Inf.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor is singular or yields q_ii <= 0.
    /// @retval GprErrorCode::NonFiniteKernelValue When 1 / q_ii, the LOO mean, or the LOO variance overflows to
    /// non-finite.
    template <PrecisionPolicyConcept P>
    [[nodiscard]] std::expected<Prediction<typename P::Refine>, GprError> loo_predict(
        const GaussianLikelihood& likelihood,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        std::span<const typename P::Refine> y_train,
        const PredictOptions& options
    );

    /// @brief Computes closed-form Leave-One-Out predictive mean and variance using a double-precision RFP factor.
    /// @param[in] likelihood Observation Gaussian noise likelihood.
    /// @param[in] l_factor Lower-triangular double-precision RFP Cholesky factor.
    /// @param[in] alpha Solution weight vector alpha = A^-1 * y in double precision.
    /// @param[in] y_train Training target vector in double precision.
    /// @param[in] options Prediction options selecting Latent or Observation variance.
    /// @return Leave-one-out Prediction<double>, or GprError on invalid input.
    [[nodiscard]] std::expected<Prediction<double>, GprError> loo_predict_f64(
        const GaussianLikelihood& likelihood,
        RfpRef<double> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options
    );

    extern template std::expected<void, GprError> predict_into<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<float>&,
        const GaussianLikelihood&,
        MatrixRef<float>,
        RfpRef<float>,
        std::span<const double>,
        MatrixRef<float>,
        const PredictOptions&,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>&,
        Prediction<double>&
    );

    extern template std::expected<Prediction<double>, GprError> predict<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<float>&,
        const GaussianLikelihood&,
        MatrixRef<float>,
        RfpRef<float>,
        std::span<const double>,
        MatrixRef<float>,
        const PredictOptions&,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>&
    );

    extern template std::expected<void, GprError> loo_predict_into<MixedPrecision<ReevaluateKernel>>(
        const GaussianLikelihood&,
        RfpRef<float>,
        std::span<const double>,
        std::span<const double>,
        const PredictOptions&,
        RfpMut<float>,
        std::span<double>,
        Prediction<double>&
    );

    extern template std::expected<Prediction<double>, GprError> loo_predict<MixedPrecision<ReevaluateKernel>>(
        const GaussianLikelihood&,
        RfpRef<float>,
        std::span<const double>,
        std::span<const double>,
        const PredictOptions&
    );

}  // namespace cxxgpr
