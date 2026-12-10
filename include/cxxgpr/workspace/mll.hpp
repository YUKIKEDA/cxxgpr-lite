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
#include "cxxgpr/workspace/buffers.hpp"

#include <expected>
#include <span>

/// @brief Top-level namespace for the cxxgpr Gaussian process regression library.
namespace cxxgpr
{

    /// @brief Assembles A = K + sigma_n^2 I in RFP, factors L, solves alpha, and returns the negative MLL.
    /// @param[in] kernel Compiled execution-layer kernel tree in storage precision.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] x Column-major n x d training coordinate matrix in storage precision.
    /// @param[in] y Training target vector in storage precision (length n).
    /// @param[in,out] buffers Pre-allocated FitBuffers receiving L and alpha.
    /// @return Negative marginal log-likelihood, or GprError on invalid input or factorization failure.
        [[nodiscard]] std::expected<double, GprError> factor_and_mll(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x,
        std::span<const float> y,
        FitBuffers& buffers
    );


}  // namespace cxxgpr
