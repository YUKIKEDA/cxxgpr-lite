// SPDX-License-Identifier: Apache-2.0
/// @file mll.hpp
/// @brief Negative marginal log-likelihood evaluation over pre-allocated RFP FitBuffers.
/// @details Assembles A = K + sigma_n^2 * I in RFP format, factors A = L * L^T via MKL,
/// solves alpha = A^-1 * y, and evaluates 0.5 * (y^T * alpha + log|A| + n * log(2*pi)).

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/precision/policy.hpp"
#include "cxxgpr/workspace/buffers.hpp"

#include <expected>
#include <span>

/// @brief Top-level namespace for the cxxgpr Gaussian process regression library.
namespace cxxgpr
{

    /// @brief Assembles A = K + sigma_n^2 I in RFP, factors L, solves alpha, and returns the negative MLL.
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] kernel Compiled execution-layer kernel tree in storage precision.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] x Column-major n x d training coordinate matrix in storage precision.
    /// @param[in] y Training target vector in storage precision (length n).
    /// @param[in,out] buffers Pre-allocated FitBuffers receiving L and alpha.
    /// @return Negative marginal log-likelihood, or GprError on invalid input or factorization failure.
    template <PrecisionPolicyConcept P>
    [[nodiscard]] std::expected<double, GprError> factor_and_mll(
        const CompiledKernel<typename P::Storage>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<typename P::Storage> x,
        std::span<const typename P::Storage> y,
        FitBuffers<P>& buffers
    );

    extern template std::expected<double, GprError> factor_and_mll<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<float>&,
        const GaussianLikelihood&,
        MatrixRef<float>,
        std::span<const float>,
        FitBuffers<MixedPrecision<ReevaluateKernel>>&
    );

}  // namespace cxxgpr
