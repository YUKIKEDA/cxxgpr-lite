// SPDX-License-Identifier: Apache-2.0
/// @file policy_test.cpp
/// @brief Unit and compile-time tests for MixedPrecision<ReevaluateKernel> policy and storage helpers.

#include "cxxgpr/precision/policy.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    struct BogusResidual
    {
    };

    struct BogusPolicy
    {
    };

    static_assert(cxxgpr::ResidualFormulaConcept<cxxgpr::ReevaluateKernel>);
    static_assert(!cxxgpr::ResidualFormulaConcept<BogusResidual>);
    static_assert(!cxxgpr::ResidualFormulaConcept<int>);

    static_assert(cxxgpr::KernelScalarConcept<float>);
    static_assert(cxxgpr::KernelScalarConcept<double>);
    static_assert(!cxxgpr::KernelScalarConcept<long double>);
    static_assert(!cxxgpr::KernelScalarConcept<int>);

    static_assert(cxxgpr::PrecisionPolicyConcept<cxxgpr::MixedPrecision<>>);
    static_assert(cxxgpr::PrecisionPolicyConcept<cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>>);
    static_assert(!cxxgpr::PrecisionPolicyConcept<BogusPolicy>);
    static_assert(!cxxgpr::PrecisionPolicyConcept<cxxgpr::ReevaluateKernel>);
    static_assert(!cxxgpr::PrecisionPolicyConcept<double>);
    static_assert(cxxgpr::GpScalarConcept<cxxgpr::MixedPrecision<>>);
    static_assert(!cxxgpr::GpScalarConcept<BogusPolicy>);

    static_assert(std::same_as<cxxgpr::MixedPrecision<>::Storage, float>);
    static_assert(std::same_as<cxxgpr::MixedPrecision<>::Refine, double>);
    static_assert(std::same_as<cxxgpr::MixedPrecision<>::Residual, cxxgpr::ReevaluateKernel>);
    static_assert(std::same_as<cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>::Residual, cxxgpr::ReevaluateKernel>);

    TEST(PrecisionPolicyTest, PolicyMetadataAndPersistenceTagsMatchSpec)
    {
        EXPECT_FALSE(cxxgpr::ReevaluateKernel::reads_storage);
        EXPECT_EQ(cxxgpr::ReevaluateKernel::name(), "reevaluate_kernel");
        EXPECT_EQ(cxxgpr::ReevaluateKernel{}, cxxgpr::ReevaluateKernel{});

        EXPECT_TRUE(cxxgpr::MixedPrecision<>::refines_in_f64);
        EXPECT_TRUE(cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>::refines_in_f64);

        EXPECT_EQ(
            cxxgpr::MixedPrecision<>::persist_kind(),
            cxxgpr::PersistPrecisionKind::MixedReevaluate
        );
        EXPECT_EQ(
            cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>::persist_kind(),
            cxxgpr::PersistPrecisionKind::MixedReevaluate
        );

        EXPECT_EQ(cxxgpr::to_precision_string(cxxgpr::PersistPrecisionKind::MixedReevaluate), "mixed");
        EXPECT_EQ(cxxgpr::to_residual_string(cxxgpr::PersistPrecisionKind::MixedReevaluate), "reevaluate_kernel");
    }

    TEST(PrecisionPolicyTest, CopyStorageToRefinePreservesValuesAndChecksLengthsZeroAlloc)
    {
        const std::array<float, 4> src_f32{1.5F, -2.25F, 0.125F, 3.75F};
        std::array<double, 4> dst_f64{};

        {
            const cxxgpr::test_support::NoAllocationScope scope;
            ASSERT_TRUE(cxxgpr::copy_storage_to_refine<cxxgpr::MixedPrecision<>>(src_f32, dst_f64).has_value());
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }

        for (std::size_t i = 0; i < src_f32.size(); ++i)
        {
            EXPECT_EQ(
                std::bit_cast<std::uint64_t>(dst_f64[i]), std::bit_cast<std::uint64_t>(static_cast<double>(src_f32[i]))
            );
        }

        std::array<double, 2> short_dst{};
        const auto err = cxxgpr::copy_storage_to_refine<cxxgpr::MixedPrecision<>>(src_f32, short_dst);
        ASSERT_FALSE(err.has_value());
        EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::LengthMismatch);

        const std::span<const float> empty_src{};
        const std::span<double> empty_dst{};
        EXPECT_EQ(
            cxxgpr::copy_storage_to_refine<cxxgpr::MixedPrecision<>>(empty_src, short_dst).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
        EXPECT_EQ(
            cxxgpr::copy_storage_to_refine<cxxgpr::MixedPrecision<>>(src_f32, empty_dst).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
        EXPECT_EQ(
            cxxgpr::copy_storage_to_refine<cxxgpr::MixedPrecision<>>(empty_src, empty_dst).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
    }

    TEST(PrecisionPolicyTest, ComputeStorageMeansAccumulatesInDoubleAndHandlesStridesZeroAlloc)
    {
        const std::array<float, 8> storage_raw{
            16777216.0F,
            0.25F,
            -16777216.0F,
            999.0F,
            1.5F,
            -0.5F,
            2.25F,
            999.0F,
        };
        const cxxgpr::MatrixRef<float> k_f32{storage_raw.data(), 3U, 2U, 4U};
        const std::array<double, 3> alpha_f64{1.0, 1.0, 1.0};
        std::array<double, 2> out_f64{};

        {
            const cxxgpr::test_support::NoAllocationScope scope;
            ASSERT_TRUE(cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(k_f32, alpha_f64, out_f64).has_value());
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }

        EXPECT_DOUBLE_EQ(out_f64[0], 0.25);
        EXPECT_DOUBLE_EQ(out_f64[1], 3.25);
    }

    TEST(PrecisionPolicyTest, ComputeStorageMeansRejectsInvalidShapesAndNullBuffer)
    {
        const std::array<float, 6> data{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
        const cxxgpr::MatrixRef<float> k_f32{data.data(), 3U, 2U};
        const std::array<double, 2> bad_alpha{1.0, 2.0};
        const std::array<double, 3> ok_alpha{1.0, 2.0, 3.0};
        std::array<double, 2> ok_out{};
        std::array<double, 1> bad_out{};

        EXPECT_EQ(
            cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(k_f32, bad_alpha, ok_out).error().code(),
            cxxgpr::GprErrorCode::LengthMismatch
        );
        EXPECT_EQ(
            cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(k_f32, ok_alpha, bad_out).error().code(),
            cxxgpr::GprErrorCode::LengthMismatch
        );

        const cxxgpr::MatrixRef<float> null_k{nullptr, 3U, 2U};
        EXPECT_EQ(
            cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(null_k, ok_alpha, ok_out).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
        EXPECT_EQ(
            cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(null_k, bad_alpha, ok_out).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );

        const cxxgpr::MatrixRef<float> zero_rows_k{data.data(), 0U, 2U};
        EXPECT_EQ(
            cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(zero_rows_k, bad_alpha, ok_out).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );

        const std::span<const double> empty_alpha{};
        EXPECT_EQ(
            cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(k_f32, empty_alpha, bad_out).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );

        const std::span<double> empty_out{};
        EXPECT_EQ(
            cxxgpr::compute_storage_means<cxxgpr::MixedPrecision<>>(k_f32, bad_alpha, empty_out).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
    }

}  // namespace
