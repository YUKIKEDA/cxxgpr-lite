// SPDX-License-Identifier: Apache-2.0
/// @file mll_test.cpp
/// @brief Unit and property tests for RFP value-only MLL evaluation and FitBuffers policies.

#include "cxxgpr/workspace/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

#include "allocation_audit.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

namespace
{

    using RkPolicy = cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>;

    TEST(WorkspaceMllTest, BufferSizingAndQueryWorkspaceReuse)
    {
        EXPECT_EQ(cxxgpr::WorkspaceCore<RkPolicy>::create(0U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::FitBuffers<RkPolicy>::create(0U).error().code(), cxxgpr::GprErrorCode::EmptyInput);

        auto retain = cxxgpr::FitBuffers<RkPolicy>::create(
            4U, cxxgpr::DistanceCachePolicy::Cached, cxxgpr::CholeskyBuffer::Retain
        );
        ASSERT_TRUE(retain.has_value());
        EXPECT_FALSE(retain->overwrites_cholesky());
        EXPECT_TRUE(retain->dist.has_value());
        EXPECT_EQ(retain->w_matrix.size(), 10U);

        auto reuse = cxxgpr::FitBuffers<RkPolicy>::create(
            4U, cxxgpr::DistanceCachePolicy::Uncached, cxxgpr::CholeskyBuffer::Reuse
        );
        ASSERT_TRUE(reuse.has_value());
        EXPECT_TRUE(reuse->overwrites_cholesky());
        EXPECT_FALSE(reuse->dist.has_value());
        EXPECT_TRUE(reuse->w_matrix.empty());

        cxxgpr::QueryWorkspace<RkPolicy> qws;
        ASSERT_TRUE(qws.ensure(4U, 3U, 2U, 1U).has_value());
        EXPECT_EQ(qws.query_k_star.size(), 12U);
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            ASSERT_TRUE(qws.ensure(4U, 3U, 2U, 1U).has_value());
            ASSERT_TRUE(qws.ensure(4U, 2U, 2U, 1U).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    TEST(WorkspaceMllTest, FactorAndMllCachedVsUncachedZeroAllocAndFormulaParity)
    {
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;
        const std::vector<float> x_data{
            0.0F, 0.4F, 0.9F, 1.4F, -0.3F, 0.7F,
            0.2F, 0.8F, 1.5F, -0.6F, 0.1F, -0.2F
        };
        const std::vector<float> y{0.5F, 1.1F, 0.8F, -0.2F, 0.3F, 0.9F};
        const cxxgpr::MatrixRef<float> x(x_data.data(), n, d, n);

        const auto spec =
            (cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.4).value())
                * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.1).value()))
            + cxxgpr::KernelSpec(
                cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.9, 1.3}, cxxgpr::MaternNu::ThreeHalves).value()
            )
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.05).value());

        const auto compiled = spec.compile<float>();
        const auto lik = cxxgpr::GaussianLikelihood::create(0.1).value();

        auto bufs_cached = cxxgpr::FitBuffers<RkPolicy>::create(n, cxxgpr::FitPolicy::prefer_speed());
        auto bufs_uncached = cxxgpr::FitBuffers<RkPolicy>::create(n, cxxgpr::FitPolicy::prefer_memory());
        ASSERT_TRUE(bufs_cached.has_value());
        ASSERT_TRUE(bufs_uncached.has_value());

        const auto mll_cached = cxxgpr::factor_and_mll(compiled, lik, x, y, *bufs_cached);
        const auto mll_uncached = cxxgpr::factor_and_mll(compiled, lik, x, y, *bufs_uncached);
        ASSERT_TRUE(mll_cached.has_value());
        ASSERT_TRUE(mll_uncached.has_value());
        EXPECT_NEAR(*mll_cached, *mll_uncached, 1e-5);

        // Repeat call must allocate zero heap memory and return identical value.
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            const auto mll_again = cxxgpr::factor_and_mll(compiled, lik, x, y, *bufs_cached);
            ASSERT_TRUE(mll_again.has_value());
            EXPECT_DOUBLE_EQ(*mll_again, *mll_cached);
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // Verify formula: 0.5 * (y^T * alpha + 2 * sum(log(L_ii)) + n * log(2 * pi)).
        const auto l_ref = bufs_cached->core.k_ref();
        double log_det = 0.0;
        double y_dot_alpha = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            ASSERT_GT(l_ref(i, i), 0.0F);
            log_det += 2.0 * std::log(static_cast<double>(l_ref(i, i)));
            y_dot_alpha += static_cast<double>(y[i]) * static_cast<double>(bufs_cached->core.rhs[i]);
        }
        const double expected_mll =
            0.5 * (y_dot_alpha + log_det + static_cast<double>(n) * std::log(2.0 * std::numbers::pi));
        EXPECT_NEAR(*mll_cached, expected_mll, 1e-5);
    }

    TEST(WorkspaceMllTest, FactorAndMllDeterministicAcrossThreadsAndRejectsInvalidInputs)
    {
        constexpr std::size_t n = 48U;
        constexpr std::size_t d = 2U;
        std::vector<float> x_data(n * d);
        std::vector<float> y(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = 0.1 * static_cast<double>(i);
            x_data[i] = static_cast<float>(t);
            x_data[n + i] = static_cast<float>(std::cos(t));
            y[i] = static_cast<float>(std::sin(t));
        }
        const cxxgpr::MatrixRef<float> x(x_data.data(), n, d, n);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto compiled = spec.compile<float>();
        const auto lik = cxxgpr::GaussianLikelihood::create(0.15).value();

        auto run_threads = [&](int threads)
        {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#else
            (void)threads;
#endif
            auto bufs = cxxgpr::FitBuffers<RkPolicy>::create(n, cxxgpr::FitPolicy::prefer_speed());
            EXPECT_TRUE(bufs.has_value());
            const auto res = cxxgpr::factor_and_mll(compiled, lik, x, y, *bufs);
            EXPECT_TRUE(res.has_value());
            return *res;
        };

#ifdef _OPENMP
        const int saved = omp_get_max_threads();
#endif
        const double m1 = run_threads(1);
        const double m4 = run_threads(4);
        const double m4_rep = run_threads(4);
#ifdef _OPENMP
        omp_set_num_threads(saved);
#endif
        EXPECT_EQ(std::bit_cast<std::uint64_t>(m4), std::bit_cast<std::uint64_t>(m4_rep));
        EXPECT_NEAR(m1, m4, 1e-4 * std::max(1.0, std::abs(m1)));

        // Negative controls.
        auto bufs = cxxgpr::FitBuffers<RkPolicy>::create(n, cxxgpr::FitPolicy::prefer_speed()).value();
        std::vector<float> bad_y(n - 1U, 0.0F);
        EXPECT_EQ(cxxgpr::factor_and_mll(compiled, lik, x, bad_y, bufs).error().code(), cxxgpr::GprErrorCode::LengthMismatch);

        std::vector<float> nan_y = y;
        nan_y[0] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(cxxgpr::factor_and_mll(compiled, lik, x, nan_y, bufs).error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
    }

}  // namespace
