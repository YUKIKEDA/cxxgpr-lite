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
        /// @return Canonical string identifier "reevaluate_kernel".
        [[nodiscard]] static constexpr std::string_view name() noexcept { return "reevaluate_kernel"; }

        /// @brief Compares two ReevaluateKernel tag instances for equality.
        /// @param[in] lhs Left-hand operand.
        /// @param[in] rhs Right-hand operand.
        /// @return Always true for two ReevaluateKernel tags.
        [[nodiscard]] friend constexpr bool operator==(ReevaluateKernel lhs, ReevaluateKernel rhs) noexcept = default;
    };

    /// @brief Constrains types to the supported mixed-precision residual formula tag (ReevaluateKernel).
    /// @tparam R Candidate residual formula tag type.
    template <typename R>
    concept ResidualFormulaConcept = std::same_as<R, ReevaluateKernel>;

    /// @brief Constrains floating-point scalar types supported for kernel storage and evaluation.
    /// @tparam T Candidate scalar type.
    template <typename T>
    concept KernelScalarConcept = std::same_as<T, float> || std::same_as<T, double>;

    /// @brief Enumerates serialized precision modes stored in model configuration files.
    enum class PersistPrecisionKind : std::uint8_t
    {
        /// @brief Float Cholesky factorization with double iterative refinement re-evaluating the kernel in double.
        MixedReevaluate,
    };

    /// @brief Returns the canonical precision string ("mixed") for persistence.
    /// @return Canonical precision string "mixed".
    [[nodiscard]] constexpr std::string_view to_precision_string(PersistPrecisionKind /*kind*/) noexcept
    {
        return "mixed";
    }

    /// @brief Returns the canonical residual formula string ("reevaluate_kernel") for persistence.
    /// @return Canonical residual string "reevaluate_kernel".
    [[nodiscard]] constexpr std::string_view to_residual_string(PersistPrecisionKind /*kind*/) noexcept
    {
        return "reevaluate_kernel";
    }

    /// @brief Precision policy factoring in float and refining prediction weights in double precision
    /// by re-evaluating kernel blocks in double precision.
    /// @tparam ResidualFormula Residual evaluation tag (ReevaluateKernel).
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
        /// @return PersistPrecisionKind::MixedReevaluate.
        [[nodiscard]] static constexpr PersistPrecisionKind persist_kind() noexcept
        {
            return PersistPrecisionKind::MixedReevaluate;
        }

        /// @brief Compares two MixedPrecision policy tags for equality.
        /// @param[in] lhs Left-hand operand.
        /// @param[in] rhs Right-hand operand.
        /// @return Always true for matching policy types.
        [[nodiscard]] friend constexpr bool operator==(MixedPrecision lhs, MixedPrecision rhs) noexcept = default;
    };

    /// @brief Constrains types to the supported precision policy (MixedPrecision<ReevaluateKernel>).
    /// @tparam P Candidate precision policy type.
    template <typename P>
    concept PrecisionPolicyConcept = std::same_as<P, MixedPrecision<ReevaluateKernel>>;

    /// @brief Alias concept matching model scalar policy template parameters.
    /// @tparam P Candidate precision policy type.
    template <typename P>
    concept GpScalarConcept = PrecisionPolicyConcept<P>;

    /// @brief Copies storage-scalar weights into refine-scalar output storage without dynamic allocation.
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] src Source weight vector in storage precision.
    /// @param[out] dst Destination weight vector in refine precision.
    /// @return Empty expected on success, or GprError on empty/mismatched spans.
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
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] k_storage Cross-covariance matrix in storage precision (n_train x n_query).
    /// @param[in] alpha Refined solution weight vector of length n_train.
    /// @param[out] out Output predictive mean vector of length n_query.
    /// @return Empty expected on success, or GprError on invalid dimensions.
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
