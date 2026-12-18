// SPDX-License-Identifier: Apache-2.0
/// @file distance_gpr_test.cpp
/// @brief RK および勾配不要最適化器を用いた DistanceGpr / FittedDistanceGpr（DistanceOnly および WithPoints）のテスト。

#include "cxxgpr/gpr/distance_gpr.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief `pairwise_sq_dist` を実行する。
    /// @param[in] a `a` パラメータ。
    /// @param[in] na `na` パラメータ。
    /// @param[in] b `b` パラメータ。
    /// @param[in] nb `nb` パラメータ。
    /// @param[in] d 特徴量次元数。
    /// @return `pairwise_sq_dist` の計算結果。
    std::vector<double> pairwise_sq_dist(
        const std::vector<double>& a, std::size_t na, const std::vector<double>& b, std::size_t nb, std::size_t d
    )
    {
        std::vector<double> d2(na * nb, 0.0);
        for (std::size_t j = 0; j < nb; ++j)
        {
            for (std::size_t i = 0; i < na; ++i)
            {
                double s = 0.0;
                for (std::size_t c = 0; c < d; ++c)
                {
                    const double diff = a[(c * na) + i] - b[(c * nb) + j];
                    s += diff * diff;
                }
                d2[(j * na) + i] = s;
            }
        }
        return d2;
    }

    /// @brief `DistanceGprTest.DistanceOnlyMatchesPointGprAndOptimizesWithNelderMeadAndFsa`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceGprTest, DistanceOnlyMatchesPointGprAndOptimizesWithNelderMeadAndFsa)
    {
        constexpr std::size_t n = 10U;
        constexpr std::size_t m = 4U;
        constexpr std::size_t d = 2U;
        std::vector<double> x_train(n * d);
        std::vector<double> y_train(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = -1.5 + ((3.0 * static_cast<double>(i)) / static_cast<double>(n - 1U));
            x_train[i] = t;
            x_train[n + i] = 0.5 * std::cos(t);
            y_train[i] = std::sin(t) + (0.3 * x_train[n + i]);
        }
        const std::vector<double> x_query{-1.1, -0.2, 0.6, 1.3, 0.2, 0.4, 0.3, 0.1};

        const auto d2_train = pairwise_sq_dist(x_train, n, x_train, n, d);
        const auto d2_cross = pairwise_sq_dist(x_train, n, x_query, m, d);

        const cxxgpr::ScalarDistance slot;
        const auto dkernel = cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::ConstantKernel::create(1.3).value())
            * slot.rbf(cxxgpr::RbfKernel::create(0.9).value());

        cxxgpr::DistanceSource train_src;
        train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
        cxxgpr::DistanceSource cross_src;
        cross_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));

        // 同一のユークリッド距離上で DistanceGpr::factor と座標版 Gpr::factor を比較する。
        auto dgpr_fixed =
            cxxgpr::DistanceGpr(dkernel).with_optimizer(cxxgpr::optimizer::Fixed{}).with_noise_variance(0.1).value();
        auto dfitted_fixed = dgpr_fixed.factor(train_src, y_train);
        ASSERT_TRUE(dfitted_fixed.has_value()) << dfitted_fixed.error().message();

        const auto pspec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.3).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.9).value());
        auto pgpr_fixed = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(pspec).with_noise_variance(0.1).value();
        auto pfitted_fixed = pgpr_fixed.factor(cxxgpr::MatrixRef<double>(x_train.data(), n, d, n), y_train);
        ASSERT_TRUE(pfitted_fixed.has_value());

        EXPECT_NEAR(dfitted_fixed->neg_log_marginal_likelihood(), pfitted_fixed->neg_log_marginal_likelihood(), 1e-4);

        auto dpred = dfitted_fixed->predict(cross_src);
        auto ppred = pfitted_fixed->predict(cxxgpr::MatrixRef<double>(x_query.data(), m, d, m));
        ASSERT_TRUE(dpred.has_value() && ppred.has_value());
        for (std::size_t j = 0; j < m; ++j)
        {
            EXPECT_NEAR(dpred->mean[j], ppred->mean[j], 1e-4);
            EXPECT_NEAR(dpred->variance[j], ppred->variance[j], 1e-4);
        }

        // LOO の一致検証。
        auto dloo = dfitted_fixed->loo_predict();
        auto ploo = pfitted_fixed->loo_predict();
        ASSERT_TRUE(dloo.has_value() && ploo.has_value());
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(dloo->mean[i], ploo->mean[i], 1e-4);
            EXPECT_NEAR(dloo->variance[i], ploo->variance[i], 1e-4);
        }

        // ウォームアップ後の predict_into のゼロアロケーション検証。
        cxxgpr::Prediction<double> out_buf;
        ASSERT_TRUE(dfitted_fixed->predict_into(cross_src, out_buf).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            ASSERT_TRUE(dfitted_fixed->predict_into(cross_src, out_buf).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // NelderMead および FSA による最適化。
        auto dgpr_nm =
            cxxgpr::DistanceGpr(dkernel)
                .with_optimizer(cxxgpr::optimizer::NelderMead{}.with_restarts(2U, 7ULL).with_max_iterations(200U))
                .with_noise_variance(0.1)
                .value();
        auto dfitted_nm = dgpr_nm.fit(train_src, y_train);
        ASSERT_TRUE(dfitted_nm.has_value()) << dfitted_nm.error().message();
        EXPECT_LE(dfitted_nm->neg_log_marginal_likelihood(), dfitted_fixed->neg_log_marginal_likelihood() + 1e-6);

        auto dgpr_fsa =
            cxxgpr::DistanceGpr(dkernel)
                .with_optimizer(cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(99ULL).with_max_iterations(200U))
                .with_noise_variance(0.1)
                .value();
        auto dfitted_fsa = dgpr_fsa.fit(train_src, y_train);
        ASSERT_TRUE(dfitted_fsa.has_value()) << dfitted_fsa.error().message();
        EXPECT_LE(dfitted_fsa->neg_log_marginal_likelihood(), dfitted_fixed->neg_log_marginal_likelihood() + 1e-6);
    }

    /// @brief `DistanceGprTest.WithPointsTransformsAndNegativeControls` の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceGprTest, WithPointsTransformsAndNegativeControls)
    {
        constexpr std::size_t n = 8U;
        constexpr std::size_t m = 3U;
        const std::vector<double> x_train{0.0, 0.3, 0.7, 1.1, 1.5, 2.0, 2.5, 3.0};
        const std::vector<double> x_query{0.5, 1.3, 2.2};
        const std::vector<double> y_train{1.0, 1.4, 1.9, 1.6, 0.9, 0.2, -0.3, -0.1};

        const auto d2_train = pairwise_sq_dist(x_train, n, x_train, n, 1U);
        const auto d2_cross = pairwise_sq_dist(x_train, n, x_query, m, 1U);

        const cxxgpr::ScalarDistance slot;
        const auto dkernel = slot.matern(cxxgpr::MaternKernel::create(1.0, cxxgpr::MaternNu::ThreeHalves).value())
            + cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.8).value());

        cxxgpr::DistanceSource train_src;
        train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
        cxxgpr::DistanceSource cross_src;
        cross_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));

        auto trainer = cxxgpr::DistanceGpr(dkernel)
                           .with_input_transform(cxxgpr::transform::StandardizeInput{})
                           .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                           .with_noise_variance(0.05)
                           .value();

        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, 1U, n);
        const cxxgpr::MatrixRef<double> xq_ref(x_query.data(), m, 1U, m);
        auto fitted = trainer.fit(train_src, x_ref, y_train);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();

        auto pred = fitted->predict(cross_src, xq_ref);
        ASSERT_TRUE(pred.has_value());
        ASSERT_EQ(pred->mean.size(), m);
        for (std::size_t j = 0; j < m; ++j)
        {
            EXPECT_TRUE(std::isfinite(pred->mean[j]));
            EXPECT_GT(pred->variance[j], 0.0);
        }

        // 負の対照: 空の距離ソース（スロット欠落）および負の距離。
        cxxgpr::DistanceSource empty_src;
        EXPECT_EQ(trainer.factor(empty_src, x_ref, y_train).error().code(), cxxgpr::GprErrorCode::DistanceSlot);

        auto bad_d2 = d2_train;
        bad_d2[1] = -0.5;
        cxxgpr::DistanceSource neg_src;
        neg_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(bad_d2.data(), n, n, n));
        EXPECT_EQ(trainer.factor(neg_src, x_ref, y_train).error().code(), cxxgpr::GprErrorCode::InvalidDistance);
    }

    /// @brief `DistanceGprTest.FitOptimizationLoopFallsBackToDoubleOnIllConditionedDistances`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceGprTest, FitOptimizationLoopFallsBackToDoubleOnIllConditionedDistances)
    {
        const std::vector<double> x_ill{0.0, 1e-6, 0.5, 1.0, 1.5, 2.0};
        const std::vector<double> y_ill{1.0, 1.0 + 1e-6, 0.85, 0.5, 0.0, -0.5};
        constexpr std::size_t n = 6U;
        const auto d2_train = pairwise_sq_dist(x_ill, n, x_ill, n, 1U);

        const cxxgpr::ScalarDistance slot;
        const auto dkernel = slot.rbf(cxxgpr::RbfKernel::create(1.0).value());
        cxxgpr::DistanceSource train_src;
        train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));

        const auto tight_lik =
            cxxgpr::GaussianLikelihood::create(1e-10, cxxgpr::Interval::positive(1e-12, 1e-9).value()).value();

        // DistanceOnly + NelderMead (DistanceSource 渡し、enable_leaf_cache == false 経路)。
        auto nm_trainer = cxxgpr::DistanceGpr(dkernel).with_likelihood(tight_lik).with_optimizer(
            cxxgpr::optimizer::NelderMead{}.with_max_iterations(80U)
        );
        auto nm_fitted = nm_trainer.fit(train_src, y_ill);
        ASSERT_TRUE(nm_fitted.has_value()) << nm_fitted.error().message();
        EXPECT_TRUE(nm_fitted->uses_f64_factor());
        EXPECT_TRUE(std::isfinite(nm_fitted->neg_log_marginal_likelihood()));

        auto nm_pred = nm_fitted->predict(train_src);
        ASSERT_TRUE(nm_pred.has_value()) << nm_pred.error().message();
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(nm_pred->mean[i], y_ill[i], 1e-3);
            EXPECT_TRUE(std::isfinite(nm_pred->variance[i]));
        }
        auto nm_loo = nm_fitted->loo_predict();
        ASSERT_TRUE(nm_loo.has_value()) << nm_loo.error().message();
        ASSERT_EQ(nm_loo->mean.size(), n);

        // DistanceOnly + FastSimulatedAnnealing (LeafCache + value_at_changes 経路)。
        auto fsa_trainer = cxxgpr::DistanceGpr(dkernel).with_likelihood(tight_lik).with_optimizer(
            cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(23ULL).with_max_iterations(60U)
        );
        auto fsa_fitted = fsa_trainer.fit(train_src, y_ill);
        ASSERT_TRUE(fsa_fitted.has_value()) << fsa_fitted.error().message();
        EXPECT_TRUE(fsa_fitted->uses_f64_factor());
        EXPECT_TRUE(std::isfinite(fsa_fitted->neg_log_marginal_likelihood()));

        // 事前準備済み CheckedDistanceStore 渡し (promote_store_to_double 経路)。
        auto prepared_store = dkernel.compile<float>().prepare_square(train_src);
        ASSERT_TRUE(prepared_store.has_value()) << prepared_store.error().message();
        auto store_fitted = nm_trainer.fit(*prepared_store, y_ill);
        ASSERT_TRUE(store_fitted.has_value()) << store_fitted.error().message();
        EXPECT_TRUE(store_fitted->uses_f64_factor());
        auto prepared_cross = dkernel.compile<float>().prepare_cross(train_src);
        ASSERT_TRUE(prepared_cross.has_value()) << prepared_cross.error().message();
        auto store_pred = store_fitted->predict(*prepared_cross);
        ASSERT_TRUE(store_pred.has_value()) << store_pred.error().message();
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(store_pred->mean[i], y_ill[i], 1e-3);
        }

        // WithPoints + NelderMead 経路。
        const auto wp_kernel = slot.rbf(cxxgpr::RbfKernel::create(1.0).value())
            + cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.2).value());
        const cxxgpr::MatrixRef<double> x_ref(x_ill.data(), n, 1U, n);
        auto wp_trainer = cxxgpr::DistanceGpr(wp_kernel).with_likelihood(tight_lik).with_optimizer(
            cxxgpr::optimizer::NelderMead{}.with_max_iterations(60U)
        );
        auto wp_fitted = wp_trainer.fit(train_src, x_ref, y_ill);
        ASSERT_TRUE(wp_fitted.has_value()) << wp_fitted.error().message();
        EXPECT_TRUE(wp_fitted->uses_f64_factor());
        auto wp_pred = wp_fitted->predict(train_src, x_ref);
        ASSERT_TRUE(wp_pred.has_value()) << wp_pred.error().message();
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(wp_pred->mean[i], y_ill[i], 1e-3);
        }
    }

    /// @brief `DistanceGprTest.FitIllConditionedArdFsaHysteresisAndFactorReuseMatchesExactFactor`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceGprTest, FitIllConditionedArdFsaHysteresisAndFactorReuseMatchesExactFactor)
    {
        constexpr std::size_t n = 12U;
        constexpr std::size_t d = 4U;
        std::vector<double> x_ill(n * d);
        std::vector<double> y_ill(n);
        for (std::size_t col = 0U; col < d; ++col)
        {
            for (std::size_t row = 0U; row < n; ++row)
            {
                x_ill[(col * n) + row] = std::sin(static_cast<double>((row * 7U) + (col * 5U) + 1U) * 0.31)
                    + (0.2 * static_cast<double>(row));
            }
        }
        for (std::size_t col = 0U; col < d; ++col)
        {
            x_ill[(col * n) + (n - 1U)] = x_ill[(col * n) + (n - 2U)] + ((col == 0U) ? 1e-6 : 0.0);
        }
        for (std::size_t row = 0U; row < n; ++row)
        {
            y_ill[row] = std::sin(x_ill[row]) + (0.5 * std::cos(x_ill[n + row]));
        }

        std::vector<std::vector<double>> d2_dims(d, std::vector<double>(n * n));
        std::vector<cxxgpr::MatrixRef<double>> dim_refs;
        for (std::size_t col = 0U; col < d; ++col)
        {
            for (std::size_t j = 0U; j < n; ++j)
            {
                for (std::size_t i = 0U; i < n; ++i)
                {
                    const double diff = x_ill[(col * n) + i] - x_ill[(col * n) + j];
                    d2_dims[col][(j * n) + i] = diff * diff;
                }
            }
            dim_refs.emplace_back(d2_dims[col].data(), n, n, n);
        }

        const auto slot = cxxgpr::ArdDistance::create(d).value();
        const auto dkernel = slot.rbf_ard(cxxgpr::RbfArdKernel::create(std::vector<double>(d, 1.0)).value()).value();
        cxxgpr::DistanceSource train_src;
        train_src.bind_ard(slot.slot(), dim_refs);

        const auto tight_lik =
            cxxgpr::GaussianLikelihood::create(1e-10, cxxgpr::Interval::positive(1e-12, 1e-9).value()).value();

        auto fsa_trainer = cxxgpr::DistanceGpr(dkernel).with_likelihood(tight_lik).with_optimizer(
            cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(42ULL).with_max_iterations(80U)
        );
        auto fitted = fsa_trainer.fit(train_src, y_ill);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();
        EXPECT_TRUE(fitted->uses_f64_factor());
        EXPECT_TRUE(std::isfinite(fitted->neg_log_marginal_likelihood()));

        auto exact = fitted->into_trainer().factor(train_src, y_ill);
        ASSERT_TRUE(exact.has_value()) << exact.error().message();
        EXPECT_NEAR(fitted->neg_log_marginal_likelihood(), exact->neg_log_marginal_likelihood(), 1e-8);

        auto pred = fitted->predict(train_src);
        ASSERT_TRUE(pred.has_value()) << pred.error().message();
        for (std::size_t i = 0U; i < n; ++i)
        {
            EXPECT_NEAR(pred->mean[i], y_ill[i], 1e-3);
        }
    }

    /// @brief 奇数・偶数サンプル数で DistanceGpr の ConstantKernel・WhiteKernel 畳み込み LeafCache 結合が座標版 Gpr
    /// と厳密一致することを検証する。
    TEST(DistanceGprTest, ConstantAndWhiteLeafCacheCombineMatchesCoordGprForOddAndEvenN)
    {
        for (const std::size_t n : {std::size_t{15U}, std::size_t{16U}})
        {
            std::vector<double> x(n);
            std::vector<double> y(n);
            for (std::size_t i = 0U; i < n; ++i)
            {
                const double t = static_cast<double>(i) / static_cast<double>(n - 1U);
                x[i] = t;
                y[i] = std::sin(4.0 * t) + (0.25 * std::cos(9.0 * t));
            }
            const cxxgpr::MatrixRef<double> x_ref(x.data(), n, 1U, n);
            const auto d2 = pairwise_sq_dist(x, n, x, n, 1U);

            const cxxgpr::ScalarDistance slot;
            const auto dkernel =
                (cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::ConstantKernel::create(1.4).value())
                    * slot.rbf(cxxgpr::RbfKernel::create(0.35).value()))
                + cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::WhiteKernel::create(0.02).value());
            const auto cspec = (cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.4).value())
                                   * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.35).value()))
                + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.02).value());

            cxxgpr::DistanceSource train_src;
            train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));

            const auto opt = cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(19ULL).with_max_iterations(45U);
            auto d_fit =
                cxxgpr::DistanceGpr(dkernel).with_optimizer(opt).with_noise_variance(1e-2).value().fit(train_src, y);
            auto c_fit = cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(cspec, opt)
                             .with_noise_variance(1e-2)
                             .value()
                             .fit(x_ref, y);
            ASSERT_TRUE(d_fit.has_value()) << d_fit.error().message();
            ASSERT_TRUE(c_fit.has_value()) << c_fit.error().message();
            auto d_exact = d_fit->into_trainer().factor(train_src, y);
            ASSERT_TRUE(d_exact.has_value()) << d_exact.error().message();
            EXPECT_NEAR(d_fit->neg_log_marginal_likelihood(), d_exact->neg_log_marginal_likelihood(), 1e-12);
            EXPECT_NEAR(d_fit->neg_log_marginal_likelihood(), c_fit->neg_log_marginal_likelihood(), 5e-5);

            auto d_pred = d_fit->predict(train_src);
            auto c_pred = c_fit->predict(x_ref);
            ASSERT_TRUE(d_pred.has_value() && c_pred.has_value());
            for (std::size_t i = 0U; i < n; ++i)
            {
                EXPECT_NEAR(d_pred->mean[i], c_pred->mean[i], 1e-10);
                EXPECT_NEAR(d_pred->variance[i], c_pred->variance[i], 1e-6);
            }
        }
    }

}  // namespace
