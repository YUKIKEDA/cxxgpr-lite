// SPDX-License-Identifier: Apache-2.0
/// @file gpr_test.cpp
/// @brief End-to-end tests for Gpr / FittedGpr with MixedPrecision<ReevaluateKernel> and derivative-free optimizers.

#include "cxxgpr/gpr/gpr.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    TEST(GprTest, FitWithNelderMeadAndFsaReducesMllAndPredictsAccurately)
    {
        constexpr std::size_t n = 16U;
        std::vector<double> x_train(n);
        std::vector<double> y_train(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = -3.0 + (6.0 * static_cast<double>(i) / static_cast<double>(n - 1U));
            x_train[i] = t;
            y_train[i] = std::sin(t) + 0.1 * std::cos(2.0 * t);
        }
        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, 1U, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(0.5).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.4).value());

        // Factor at initial parameters (no optimization).
        auto fixed_trainer = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.1).value();
        auto fixed_fitted = fixed_trainer.factor(x_ref, y_train);
        ASSERT_TRUE(fixed_fitted.has_value()) << fixed_fitted.error().message();
        const double init_nmll = fixed_fitted->neg_log_marginal_likelihood();
        EXPECT_TRUE(fixed_fitted->refinement_summary().has_value());

        // Optimize with NelderMead.
        auto nm_trainer = cxxgpr::Gpr(spec)
                              .with_optimizer(
                                  cxxgpr::optimizer::NelderMead{}.with_restarts(2U, 42ULL).with_max_iterations(300U)
                              )
                              .with_noise_variance(0.1)
                              .value();
        const auto mem_est = nm_trainer.estimate_fit_memory(n, 1U);
        ASSERT_TRUE(mem_est.has_value());
        EXPECT_GT(mem_est->peak_bytes, 0U);
        EXPECT_GE(mem_est->fallback_peak_bytes, mem_est->peak_bytes);

        auto nm_fitted = nm_trainer.fit(x_ref, y_train);
        ASSERT_TRUE(nm_fitted.has_value()) << nm_fitted.error().message();
        EXPECT_LT(nm_fitted->neg_log_marginal_likelihood(), init_nmll);

        // Optimize with FastSimulatedAnnealing (exercises incremental LeafCache path).
        auto fsa_trainer =
            cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(spec)
                .with_optimizer(
                    cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(123ULL).with_max_iterations(300U)
                )
                .with_noise_variance(0.1)
                .value();
        auto fsa_fitted = fsa_trainer.fit(x_ref, y_train);
        ASSERT_TRUE(fsa_fitted.has_value()) << fsa_fitted.error().message();
        EXPECT_LT(fsa_fitted->neg_log_marginal_likelihood(), init_nmll);

        // Predict at training & test points.
        const std::vector<double> x_query{-2.5, -1.0, 0.0, 1.0, 2.5};
        const cxxgpr::MatrixRef<double> xq_ref(x_query.data(), x_query.size(), 1U, x_query.size());
        auto pred_obs = nm_fitted->predict(xq_ref, cxxgpr::PredictOptions{cxxgpr::VarianceKind::Observation});
        auto pred_lat = nm_fitted->predict(xq_ref, cxxgpr::PredictOptions{cxxgpr::VarianceKind::Latent});
        ASSERT_TRUE(pred_obs.has_value());
        ASSERT_TRUE(pred_lat.has_value());
        ASSERT_EQ(pred_obs->mean.size(), x_query.size());

        const double sigma2 = nm_fitted->likelihood().noise_variance();
        for (std::size_t j = 0; j < x_query.size(); ++j)
        {
            const double truth = std::sin(x_query[j]) + 0.1 * std::cos(2.0 * x_query[j]);
            EXPECT_NEAR(pred_obs->mean[j], truth, 0.25);
            EXPECT_DOUBLE_EQ(pred_obs->mean[j], pred_lat->mean[j]);
            EXPECT_NEAR(pred_obs->variance[j] - pred_lat->variance[j], sigma2, 1e-10);
            EXPECT_GE(pred_lat->variance[j], 0.0);
        }

        // Zero-allocation predict_into after warmup.
        cxxgpr::Prediction<double> out_buf;
        ASSERT_TRUE(nm_fitted->predict_into(xq_ref, out_buf).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            ASSERT_TRUE(nm_fitted->predict_into(xq_ref, out_buf).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    TEST(GprTest, TransformsLooRefitAndIntoTrainer)
    {
        constexpr std::size_t n = 10U;
        constexpr std::size_t d = 2U;
        std::vector<double> x_train(n * d);
        std::vector<double> y_train(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double x0 = 100.0 + 10.0 * static_cast<double>(i);
            const double x1 = -5.0 + 0.5 * static_cast<double>(i);
            x_train[i] = x0;
            x_train[n + i] = x1;
            y_train[i] = 500.0 + 25.0 * std::sin(0.2 * static_cast<double>(i)) + 3.0 * x1;
        }
        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, d, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
            * cxxgpr::KernelSpec(
                cxxgpr::MaternArdKernel::create(std::array<double, 2>{1.0, 1.0}, cxxgpr::MaternNu::ThreeHalves).value()
            );

        auto trainer = cxxgpr::Gpr(spec)
                           .with_input_transform(cxxgpr::transform::StandardizeInput{})
                           .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                           .with_noise_variance(0.05)
                           .value();

        auto fitted = trainer.factor(x_ref, y_train);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();

        auto loo = fitted->loo_predict(cxxgpr::PredictOptions{cxxgpr::VarianceKind::Observation});
        ASSERT_TRUE(loo.has_value()) << loo.error().message();
        ASSERT_EQ(loo->mean.size(), n);
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_TRUE(std::isfinite(loo->mean[i]));
            EXPECT_GT(loo->variance[i], 0.0);
        }

        // Refit on slightly perturbed targets.
        std::vector<double> y_train2 = y_train;
        y_train2[0] += 1.0;
        auto refitted = fitted->refit(x_ref, y_train2);
        ASSERT_TRUE(refitted.has_value()) << refitted.error().message();

        // Convert back into trainer and factor again.
        auto recovered = refitted->into_trainer();
        auto factored_again = recovered.factor(x_ref, y_train2);
        ASSERT_TRUE(factored_again.has_value());
        EXPECT_NEAR(factored_again->neg_log_marginal_likelihood(), refitted->neg_log_marginal_likelihood(), 1e-6);
    }

    TEST(GprTest, DoublePrecisionRfpFallbackOnIllConditionedMatrixAndNegativeControls)
    {
        const std::vector<double> x_ill{0.0, 1e-6, 1.0, 2.0};
        const std::vector<double> y_ill{1.0, 1.0 + 1e-6, 0.5, -0.5};
        const cxxgpr::MatrixRef<double> x_ref(x_ill.data(), 4U, 1U, 4U);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto tight_lik = cxxgpr::GaussianLikelihood::create(1e-10, cxxgpr::Interval::positive(1e-12, 10.0).value()).value();
        auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_likelihood(tight_lik);
        auto fitted = trainer.factor(x_ref, y_ill);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();

        auto pred = fitted->predict(x_ref);
        ASSERT_TRUE(pred.has_value());
        EXPECT_NEAR(pred->mean[0], y_ill[0], 1e-3);
        EXPECT_NEAR(pred->mean[2], y_ill[2], 1e-3);

        auto loo = fitted->loo_predict();
        ASSERT_TRUE(loo.has_value());
        EXPECT_EQ(loo->mean.size(), 4U);

        // Negative controls.
        const std::vector<double> bad_y{1.0, 2.0};
        EXPECT_EQ(trainer.factor(x_ref, bad_y).error().code(), cxxgpr::GprErrorCode::LengthMismatch);

        const std::vector<double> nan_y{1.0, std::numeric_limits<double>::quiet_NaN(), 0.5, -0.5};
        EXPECT_EQ(trainer.factor(x_ref, nan_y).error().code(), cxxgpr::GprErrorCode::NonFiniteInput);

        const std::vector<double> bad_q{0.0, 1.0, 2.0, 3.0};
        const cxxgpr::MatrixRef<double> bad_q_ref(bad_q.data(), 2U, 2U, 2U);
        EXPECT_EQ(fitted->predict(bad_q_ref).error().code(), cxxgpr::GprErrorCode::DimensionMismatch);
    }

}  // namespace
