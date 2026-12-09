// SPDX-License-Identifier: Apache-2.0
/// @file path_matrix_test.cpp
/// @brief End-to-end integration matrix across optimizers, FitPolicies, transforms, and persistence.

#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/persist/persist.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <vector>

namespace
{

    TEST(PathMatrixTest, GprMatrixAcrossOptimizersPoliciesAndTransforms)
    {
        constexpr std::size_t n = 10U;
        constexpr std::size_t d = 2U;
        std::vector<double> x_train(n * d);
        std::vector<double> y_train(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = -1.2 + 2.4 * static_cast<double>(i) / static_cast<double>(n - 1U);
            x_train[i] = t;
            x_train[n + i] = 0.4 * std::cos(t);
            y_train[i] = std::sin(t) + 0.2 * x_train[n + i];
        }
        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, d, n);
        const std::vector<double> x_query{-0.5, 0.5, 0.3, 0.2};
        const cxxgpr::MatrixRef<double> xq_ref(x_query.data(), 2U, d, 2U);

        const auto spec =
            (cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.1).value())
                * cxxgpr::KernelSpec(
                    cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.8, 1.2}, cxxgpr::MaternNu::ThreeHalves)
                        .value()
                ))
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.05).value());

        for (const bool mem_mode : {false, true})
        {
            // Fixed
            {
                auto fitted = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec)
                                  .with_distance_cache_policy(mem_mode ? cxxgpr::DistanceCachePolicy::Uncached : cxxgpr::DistanceCachePolicy::Cached)
                                  .with_noise_variance(0.08)
                                  .value()
                                  .factor(x_ref, y_train);
                ASSERT_TRUE(fitted.has_value());
                auto p = fitted->predict(xq_ref);
                auto l = fitted->loo_predict();
                ASSERT_TRUE(p.has_value() && l.has_value());
            }
            // NelderMead + transforms
            {
                auto fitted = cxxgpr::Gpr(spec)
                                  .with_optimizer(cxxgpr::optimizer::NelderMead{}.with_max_iterations(80U))
                                  .with_distance_cache_policy(mem_mode ? cxxgpr::DistanceCachePolicy::Uncached : cxxgpr::DistanceCachePolicy::Cached)
                                  .with_input_transform(cxxgpr::transform::StandardizeInput{})
                                  .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                                  .with_noise_variance(0.08)
                                  .value()
                                  .fit(x_ref, y_train);
                ASSERT_TRUE(fitted.has_value());
                auto p = fitted->predict(xq_ref);
                ASSERT_TRUE(p.has_value());
                for (double v : p->variance)
                {
                    EXPECT_GT(v, 0.0);
                }
            }
            // FastSimulatedAnnealing
            {
                auto fitted =
                    cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(spec)
                        .with_optimizer(
                            cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(5ULL).with_max_iterations(80U)
                        )
                        .with_distance_cache_policy(mem_mode ? cxxgpr::DistanceCachePolicy::Uncached : cxxgpr::DistanceCachePolicy::Cached)
                        .with_noise_variance(0.08)
                        .value()
                        .fit(x_ref, y_train);
                ASSERT_TRUE(fitted.has_value());
                auto p = fitted->predict(xq_ref);
                ASSERT_TRUE(p.has_value());
            }
        }
    }

}  // namespace
