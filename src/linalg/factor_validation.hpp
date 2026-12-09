// SPDX-License-Identifier: Apache-2.0
/// @file factor_validation.hpp
/// @brief Factor provenance tag indicating whether a Cholesky factor was already validated.
#pragma once

namespace cxxgpr::linalg::detail
{
    /// @brief Determines whether a factor needs its public input checks.
    enum class FactorValidation
    {
        /// @brief Check caller-supplied storage.
        Check,
        /// @brief The immutable model owns a finite factor with positive diagonal.
        AlreadyValidated
    };
}  // namespace cxxgpr::linalg::detail
