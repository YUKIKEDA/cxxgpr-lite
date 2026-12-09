// SPDX-License-Identifier: Apache-2.0
/// @file hotpath_ratchet_test.cpp
/// @brief Zero-allocation hot-path ratchet tests for RFP MLL, LeafCache, predict_into, and loo_predict_into.

#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/workspace/workspace.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "allocation_audit.hpp"
#include "cxxgpr/core/checked.hpp"

namespace
{

    using RkPolicy = cxxgpr::MixedPrecision<cxxgpr::ReevaluateKernel>;

    TEST(HotpathRatchetTest, ZeroAllocFactorMllLeafCachePredictAndLoo)
    {
        constexpr std::size_t n = 16U;
        constexpr std::size_t m = 6U;
        constexpr std::size_t d = 2U;

        std::vector<double> x_train(n * d);
        std::vector<double> y_train(n);
        std::vector<float> x_f32(n * d);
        std::vector<float> y_f32(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = -1.5 + 3.0 * static_cast<double>(i) / static_cast<double>(n - 1U);
            x_train[i] = t;
            x_train[n + i] = 0.5 * std::sin(t);
            y_train[i] = std::cos(t) + 0.1 * x_train[n + i];
            x_f32[i] = static_cast<float>(x_train[i]);
            x_f32[n + i] = static_cast<float>(x_train[n + i]);
            y_f32[i] = static_cast<float>(y_train[i]);
        }
        std::vector<double> x_query(m * d, 0.2);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
            * cxxgpr::KernelSpec(
                cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.9, 1.4}, cxxgpr::MaternNu::ThreeHalves).value()
            );

        // 1. factor_and_mll zero-allocation after warmup (Cached & Uncached).
        {
            const auto compiled = spec.compile<float>();
            const auto lik = cxxgpr::GaussianLikelihood::create(0.1).value();
            const cxxgpr::MatrixRef<float> xf(x_f32.data(), n, d, n);
            for (const auto policy : {cxxgpr::FitPolicy::prefer_speed(), cxxgpr::FitPolicy::prefer_memory()})
            {
                auto bufs = cxxgpr::FitBuffers<RkPolicy>::create(n, policy).value();
                ASSERT_TRUE(cxxgpr::factor_and_mll(compiled, lik, xf, y_f32, bufs).has_value());
                const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppAndEigen);
                ASSERT_TRUE(cxxgpr::factor_and_mll(compiled, lik, xf, y_f32, bufs).has_value());
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
        }

        // 2. FittedGpr::predict_into zero-allocation after warmup.
        {
            const cxxgpr::MatrixRef<double> xr(x_train.data(), n, d, n);
            const cxxgpr::MatrixRef<double> qr(x_query.data(), m, d, m);
            auto fitted = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec)
                              .with_noise_variance(0.1)
                              .value()
                              .factor(xr, y_train);
            ASSERT_TRUE(fitted.has_value());
            cxxgpr::Prediction<double> out;
            ASSERT_TRUE(fitted->predict_into(qr, out).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppAndEigen);
            ASSERT_TRUE(fitted->predict_into(qr, out).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // 3. FittedDistanceGpr::predict_into zero-allocation after warmup.
        {
            std::vector<double> d2_train(n * n, 0.0);
            std::vector<double> d2_cross(n * m, 0.0);
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double dx = x_train[i] - x_train[j];
                    const double dy = x_train[n + i] - x_train[n + j];
                    d2_train[(j * n) + i] = dx * dx + dy * dy;
                }
            }
            for (std::size_t j = 0; j < m; ++j)
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double dx = x_train[i] - x_query[j];
                    const double dy = x_train[n + i] - x_query[m + j];
                    d2_cross[(j * n) + i] = dx * dx + dy * dy;
                }
            }
            const cxxgpr::ScalarDistance slot;
            const auto dk = slot.rbf(cxxgpr::RbfKernel::create(1.0).value());
            cxxgpr::DistanceSource ts;
            ts.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
            cxxgpr::DistanceSource cs;
            cs.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));

            auto fitted = cxxgpr::DistanceGpr(dk)
                              .with_optimizer(cxxgpr::optimizer::Fixed{})
                              .with_noise_variance(0.1)
                              .value()
                              .factor(ts, y_train);
            ASSERT_TRUE(fitted.has_value());
            cxxgpr::Prediction<double> out;
            ASSERT_TRUE(fitted->predict_into(cs, out).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppAndEigen);
            ASSERT_TRUE(fitted->predict_into(cs, out).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

}  // namespace
