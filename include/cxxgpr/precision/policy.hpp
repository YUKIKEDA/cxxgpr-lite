// SPDX-License-Identifier: Apache-2.0
/// @file policy.hpp
/// @brief Mixed-precision (ReevaluateKernel) policy and storage/refine conversion helpers.
/// @details Defines MixedPrecision<ReevaluateKernel> (float Cholesky/storage with double iterative
/// refinement via kernel re-evaluation) and zero-allocation mixed-precision helper routines.

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <utility>

/// @brief Top-level namespace for the cxxgpr Gaussian process regression library.
namespace cxxgpr
{

    /// @brief Residual formula tag that recomputes kernel blocks in double precision during refinement.
    struct ReevaluateKernel
    {
        /// @brief Indicates that refinement recomputes the kernel matrix instead of reading stored float storage.
        static constexpr bool reads_storage = false;

        /// @brief Returns the canonical persistence identifier for this residual formula.
        [[nodiscard]] static constexpr std::string_view name() noexcept { return "reevaluate_kernel"; }

        [[nodiscard]] friend constexpr bool operator==(ReevaluateKernel lhs, ReevaluateKernel rhs) noexcept = default;
    };

    /// @brief Constrains types to the supported mixed-precision residual formula tag (ReevaluateKernel).
    template <typename R>
    concept ResidualFormulaConcept = std::same_as<R, ReevaluateKernel>;

    /// @brief Constrains floating-point scalar types supported for kernel storage and evaluation.
    template <typename T>
    concept KernelScalarConcept = std::same_as<T, float> || std::same_as<T, double>;

    /// @brief Enumerates serialized precision modes stored in model configuration files.
    enum class PersistPrecisionKind : std::uint8_t
    {
        /// @brief Float Cholesky factorization with double iterative refinement re-evaluating the kernel in double.
        MixedReevaluate,
    };

    /// @brief Returns the canonical precision string ("mixed") for persistence.
    [[nodiscard]] constexpr std::string_view to_precision_string(PersistPrecisionKind /*kind*/) noexcept
    {
        return "mixed";
    }

    /// @brief Returns the canonical residual formula string ("reevaluate_kernel") for persistence.
    [[nodiscard]] constexpr std::string_view to_residual_string(PersistPrecisionKind /*kind*/) noexcept
    {
        return "reevaluate_kernel";
    }

    /// @brief Precision policy factoring in float and refining prediction weights in double precision
    /// by re-evaluating kernel blocks in double precision.
    template <ResidualFormulaConcept ResidualFormula = ReevaluateKernel> struct MixedPrecision
    {
        /// @brief Scalar type used for kernel matrices and Cholesky factors during training.
        using Storage = float;
        /// @brief Scalar type used for refined prediction weights and prediction outputs.
        using Refine = double;
        /// @brief Residual evaluation strategy used by the iterative refinement loop.
        using Residual = ResidualFormula;

        /// @brief True because prediction weights are iteratively refined in double precision.
        static constexpr bool refines_in_f64 = true;

        /// @brief Returns the persistence tag corresponding to this mixed-precision configuration.
        [[nodiscard]] static constexpr PersistPrecisionKind persist_kind() noexcept
        {
            return PersistPrecisionKind::MixedReevaluate;
        }

        [[nodiscard]] friend constexpr bool operator==(MixedPrecision lhs, MixedPrecision rhs) noexcept = default;
    };

    /// @brief Constrains types to the supported precision policy (MixedPrecision<ReevaluateKernel>).
    template <typename P>
    concept PrecisionPolicyConcept = std::same_as<P, MixedPrecision<ReevaluateKernel>>;

    /// @brief Alias concept matching model scalar policy template parameters.
    template <typename P>
    concept GpScalarConcept = PrecisionPolicyConcept<P>;

    /// @brief Copies storage-scalar weights into refine-scalar output storage without dynamic allocation.
    template <PrecisionPolicyConcept P>
    [[nodiscard]] inline std::expected<void, GprError> copy_storage_to_refine(
        std::span<const typename P::Storage> src, std::span<typename P::Refine> dst
    )
    {
        if (src.empty() || dst.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (dst.size() != src.size())
        {
            return std::unexpected(detail::make_count_mismatch_error(dst.size(), src.size(), "refine_alpha"));
        }
        using Refine = typename P::Refine;
        const std::size_t n = std::min(src.size(), dst.size());
        for (std::size_t i = 0; i < n; ++i)
        {
            dst[i] = static_cast<Refine>(static_cast<double>(src[i]));
        }
        return {};
    }

    /// @brief Computes k_storage^T * alpha in double accumulation into preallocated refine-scalar storage.
    template <PrecisionPolicyConcept P>
    [[nodiscard]] inline std::expected<void, GprError> compute_storage_means(
        MatrixRef<typename P::Storage> k_storage,
        std::span<const typename P::Refine> alpha,
        std::span<typename P::Refine> out
    )
    {
        if (k_storage.is_empty() || k_storage.data() == nullptr || alpha.empty() || out.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (alpha.size() != k_storage.rows())
        {
            return std::unexpected(detail::make_count_mismatch_error(alpha.size(), k_storage.rows(), "alpha"));
        }
        if (out.size() != k_storage.cols())
        {
            return std::unexpected(detail::make_count_mismatch_error(out.size(), k_storage.cols(), "out"));
        }

        using Refine = typename P::Refine;
        const std::size_t n_rows = std::min(k_storage.rows(), alpha.size());
        const std::size_t n_cols = std::min(k_storage.cols(), out.size());
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            const auto column = k_storage.col(col);
            double sum = 0.0;
            for (std::size_t row = 0; row < n_rows; ++row)
            {
                sum += static_cast<double>(column[row]) * static_cast<double>(alpha[row]);
            }
            out[col] = static_cast<Refine>(sum);
        }
        return {};
    }

}  // namespace cxxgpr
