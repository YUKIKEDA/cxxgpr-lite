// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-03, REQ-05, REQ-07, REQ-09, REQ-11
// Spec: DES-02, DES-05, DES-10, DES-11, DES-16, DES-17, DES-20, DES-21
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

        const auto wp_est = trainer.estimate_fit_memory(n, 1U);
        ASSERT_TRUE(wp_est.has_value());
        const std::size_t expected_wp_fitted = (n * 1U * 2U * sizeof(double)) + (n * 3U * sizeof(double))
            + (cxxgpr::rfp_size(n) * sizeof(float)) + (cxxgpr::rfp_size(n) * sizeof(float));
        EXPECT_EQ(wp_est->fitted_bytes, expected_wp_fitted);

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

    /// @brief 直接 DistanceSource 交差予測での非有限・負値・単精度上限超過エラー契約、テーブル横断優先順位、
    /// および複数ブロック（m > 64）失敗時の出力不変性を検証する。
    TEST(DistanceGprTest, DirectCrossSourceValidationErrorContractAndOutputImmutability)
    {
        constexpr std::size_t n = 6U;
        constexpr std::size_t m = 70U;
        constexpr std::size_t d_ard = 2U;

        std::vector<double> x_f32{0.0, 0.25, 0.55, 0.9, 1.3, 1.8};
        std::vector<double> x_f64{0.0, 1e-7, 0.35, 0.75, 1.15, 1.65};
        std::vector<double> y{0.2, 0.200001, -0.4, 0.7, 0.1, -0.5};

        const cxxgpr::ScalarDistance s_slot;
        const auto a_slot = cxxgpr::ArdDistance::create(d_ard).value();
        const auto dkernel = s_slot.rbf(cxxgpr::RbfKernel::create(0.8).value())
            + a_slot.rbf_ard(cxxgpr::RbfArdKernel::create(std::array<double, 2>{0.9, 1.4}).value()).value();

        auto make_train_tables = [&](const std::vector<double>& xs)
        {
            std::vector<double> s_d2 = pairwise_sq_dist(xs, n, xs, n, 1U);
            std::vector<std::vector<double>> a_d2(d_ard, std::vector<double>(n * n, 0.0));
            for (std::size_t j = 0U; j < n; ++j)
            {
                for (std::size_t i = 0U; i < n; ++i)
                {
                    const double diff0 = xs[i] - xs[j];
                    const double diff1 = (0.5 * xs[i]) - (0.5 * xs[j]);
                    a_d2[0][(j * n) + i] = diff0 * diff0;
                    a_d2[1][(j * n) + i] = diff1 * diff1;
                }
            }
            return std::pair{std::move(s_d2), std::move(a_d2)};
        };

        auto [s_train32, a_train32] = make_train_tables(x_f32);
        cxxgpr::DistanceSource train_src32;
        train_src32.bind_scalar(s_slot.slot(), cxxgpr::MatrixRef<double>(s_train32.data(), n, n, n));
        std::array<cxxgpr::MatrixRef<double>, 2> a_refs32{
            cxxgpr::MatrixRef<double>(a_train32[0].data(), n, n, n),
            cxxgpr::MatrixRef<double>(a_train32[1].data(), n, n, n),
        };
        train_src32.bind_ard(a_slot.slot(), a_refs32);

        auto fitted_f32 = cxxgpr::DistanceGpr(dkernel)
                              .with_optimizer(cxxgpr::optimizer::Fixed{})
                              .with_noise_variance(1e-2)
                              .value()
                              .factor(train_src32, y);
        ASSERT_TRUE(fitted_f32.has_value()) << fitted_f32.error().message();
        EXPECT_FALSE(fitted_f32->uses_f64_factor());

        auto [s_train64, a_train64] = make_train_tables(x_f64);
        cxxgpr::DistanceSource train_src64;
        train_src64.bind_scalar(s_slot.slot(), cxxgpr::MatrixRef<double>(s_train64.data(), n, n, n));
        std::array<cxxgpr::MatrixRef<double>, 2> a_refs64{
            cxxgpr::MatrixRef<double>(a_train64[0].data(), n, n, n),
            cxxgpr::MatrixRef<double>(a_train64[1].data(), n, n, n),
        };
        train_src64.bind_ard(a_slot.slot(), a_refs64);

        const auto tight_lik =
            cxxgpr::GaussianLikelihood::create(1e-12, cxxgpr::Interval::positive(1e-14, 1e-9).value()).value();
        auto fitted_f64 = cxxgpr::DistanceGpr(dkernel)
                              .with_optimizer(cxxgpr::optimizer::Fixed{})
                              .with_likelihood(tight_lik)
                              .factor(train_src64, y);
        ASSERT_TRUE(fitted_f64.has_value()) << fitted_f64.error().message();
        EXPECT_TRUE(fitted_f64->uses_f64_factor());

        const auto compiled32 = dkernel.compile<float>();
        const auto compiled64 = dkernel.compile<double>();

        auto make_valid_cross = [&]()
        {
            std::vector<double> s_cross(n * m, 0.0);
            std::vector<std::vector<double>> a_cross(d_ard, std::vector<double>(n * m, 0.0));
            for (std::size_t col = 0U; col < m; ++col)
            {
                const double q = -0.3 + (0.03 * static_cast<double>(col));
                for (std::size_t row = 0U; row < n; ++row)
                {
                    const double diff0 = x_f32[row] - q;
                    const double diff1 = (0.5 * x_f32[row]) - (0.5 * q);
                    s_cross[(col * n) + row] = diff0 * diff0;
                    a_cross[0][(col * n) + row] = diff0 * diff0;
                    a_cross[1][(col * n) + row] = diff1 * diff1;
                }
            }
            return std::pair{std::move(s_cross), std::move(a_cross)};
        };

        auto bind_cross = [&](const std::vector<double>& s_cross, const std::vector<std::vector<double>>& a_cross)
        {
            cxxgpr::DistanceSource src;
            src.bind_scalar(s_slot.slot(), cxxgpr::MatrixRef<double>(s_cross.data(), n, m, n));
            std::array<cxxgpr::MatrixRef<double>, 2> refs{
                cxxgpr::MatrixRef<double>(a_cross[0].data(), n, m, n),
                cxxgpr::MatrixRef<double>(a_cross[1].data(), n, m, n),
            };
            src.bind_ard(a_slot.slot(), refs);
            return src;
        };

        // 1. 非有限値 (NaN / Inf) が NonFiniteInput ではなく InvalidDistance を返し、prepare_cross と完全一致する。
        {
            auto [s_cross, a_cross] = make_valid_cross();
            s_cross[(0U * n) + 1U] = std::numeric_limits<double>::quiet_NaN();
            const auto direct_src = bind_cross(s_cross, a_cross);
            auto tidy_src = direct_src;
            tidy_src.tidy(1e-12);

            const auto store_err = compiled32.prepare_cross(direct_src);
            ASSERT_FALSE(store_err.has_value());
            EXPECT_EQ(store_err.error().code(), cxxgpr::GprErrorCode::InvalidDistance);
            EXPECT_EQ(store_err.error().distance_slot(), std::optional<std::size_t>{0U});
            EXPECT_EQ(store_err.error().distance_dim(), std::nullopt);
            EXPECT_EQ(
                store_err.error().distance_pair(),
                (std::optional<std::pair<std::size_t, std::size_t>>{
                    {1U, 0U}
            })
            );

            const auto p32 = fitted_f32->predict(direct_src);
            const auto p32_tidy = fitted_f32->predict(tidy_src);
            const auto p64 = fitted_f64->predict(direct_src);
            ASSERT_FALSE(p32.has_value());
            ASSERT_FALSE(p32_tidy.has_value());
            ASSERT_FALSE(p64.has_value());
            EXPECT_EQ(p32.error(), store_err.error());
            EXPECT_EQ(p32.error(), p32_tidy.error());
            EXPECT_EQ(p64.error(), store_err.error());
        }

        // 2. ARD スロット第 2 ブロック (col = 65 >= 64) の +Inf でも出力 out が一切変更されない。
        {
            auto [s_cross, a_cross] = make_valid_cross();
            a_cross[1][(65U * n) + 2U] = std::numeric_limits<double>::infinity();
            const auto direct_src = bind_cross(s_cross, a_cross);
            const auto store_err = compiled32.prepare_cross(direct_src);
            ASSERT_FALSE(store_err.has_value());
            EXPECT_EQ(store_err.error().code(), cxxgpr::GprErrorCode::InvalidDistance);
            EXPECT_EQ(store_err.error().distance_slot(), std::optional<std::size_t>{0U});
            EXPECT_EQ(store_err.error().distance_dim(), std::optional<std::size_t>{1U});
            EXPECT_EQ(
                store_err.error().distance_pair(),
                (std::optional<std::pair<std::size_t, std::size_t>>{
                    {2U, 65U}
            })
            );

            for (const auto* model : {&(*fitted_f32), &(*fitted_f64)})
            {
                cxxgpr::Prediction<double> out{
                    .mean = {42.0, -7.0},
                    .variance = { 1.5,  2.5},
                    .variance_kind = cxxgpr::VarianceKind::Observation,
                };
                const auto snapshot_mean = out.mean;
                const auto snapshot_var = out.variance;
                const auto res = model->predict_into(
                    direct_src, out, cxxgpr::PredictOptions{.variance_kind = cxxgpr::VarianceKind::Latent}
                );
                ASSERT_FALSE(res.has_value());
                EXPECT_EQ(res.error(), store_err.error());
                EXPECT_EQ(out.mean, snapshot_mean);
                EXPECT_EQ(out.variance, snapshot_var);
                EXPECT_EQ(out.variance_kind, cxxgpr::VarianceKind::Observation);
            }
        }

        // 3. ブロック 0 (0, 0) の負値よりブロック 1 (2, 65) の NaN がテーブル全体の優先順位で勝つ。
        {
            auto [s_cross, a_cross] = make_valid_cross();
            s_cross[(0U * n) + 0U] = -1.0;
            s_cross[(65U * n) + 2U] = std::numeric_limits<double>::quiet_NaN();
            const auto direct_src = bind_cross(s_cross, a_cross);
            const auto store_err = compiled32.prepare_cross(direct_src);
            ASSERT_FALSE(store_err.has_value());
            EXPECT_EQ(
                store_err.error().distance_pair(),
                (std::optional<std::pair<std::size_t, std::size_t>>{
                    {2U, 65U}
            })
            );

            cxxgpr::Prediction<double> out{.mean = {9.0}, .variance = {3.0}};
            const auto res32 = fitted_f32->predict_into(direct_src, out);
            const auto res64 = fitted_f64->predict(direct_src);
            ASSERT_FALSE(res32.has_value());
            ASSERT_FALSE(res64.has_value());
            EXPECT_EQ(res32.error(), store_err.error());
            EXPECT_EQ(res64.error(), store_err.error());
            EXPECT_EQ(out.mean, std::vector<double>{9.0});
            EXPECT_EQ(out.variance, std::vector<double>{3.0});
        }

        // 4. 単精度上限超過 (1e40 > FLT_MAX) は f32 因子モデルでは出力不変のまま InvalidDistance で拒否され、
        //    f64 フォールバック因子モデルでは double 交差ストアと同様に受理される。
        {
            auto [s_cross, a_cross] = make_valid_cross();
            a_cross[0][(66U * n) + 3U] = 1e40;
            const auto direct_src = bind_cross(s_cross, a_cross);

            const auto store32_err = compiled32.prepare_cross(direct_src);
            ASSERT_FALSE(store32_err.has_value());
            EXPECT_EQ(store32_err.error().code(), cxxgpr::GprErrorCode::InvalidDistance);
            EXPECT_EQ(
                store32_err.error().distance_pair(),
                (std::optional<std::pair<std::size_t, std::size_t>>{
                    {3U, 66U}
            })
            );

            cxxgpr::Prediction<double> out32{
                .mean = {11.0, 22.0},
                  .variance = { 0.5, 0.75}
            };
            const auto res32 = fitted_f32->predict_into(direct_src, out32);
            ASSERT_FALSE(res32.has_value());
            EXPECT_EQ(res32.error(), store32_err.error());
            EXPECT_EQ(out32.mean, (std::vector<double>{11.0, 22.0}));
            EXPECT_EQ(out32.variance, (std::vector<double>{0.5, 0.75}));

            // 逆順（ArdDistance + ScalarDistance）の複合カーネルでも直接 DistanceSource の factor / fit / predict
            // が機能する。
            const auto rev_kernel =
                a_slot.rbf_ard(cxxgpr::RbfArdKernel::create(std::array<double, 2>{0.9, 1.4}).value()).value()
                + s_slot.rbf(cxxgpr::RbfKernel::create(0.8).value());
            const auto rev_fit = cxxgpr::DistanceGpr(rev_kernel)
                                     .with_likelihood(tight_lik)
                                     .with_optimizer(cxxgpr::optimizer::NelderMead{}.with_max_iterations(25U))
                                     .fit(train_src64, y);
            ASSERT_TRUE(rev_fit.has_value()) << rev_fit.error().message();
            const auto [s_valid_cross, a_valid_cross] = make_valid_cross();
            const auto valid_cross_src = bind_cross(s_valid_cross, a_valid_cross);
            ASSERT_TRUE(rev_fit->predict(valid_cross_src).has_value());

            ASSERT_TRUE(compiled64.prepare_cross(direct_src).has_value());
            auto tidy_src = direct_src;
            tidy_src.tidy(0.0);
            const auto res64_direct = fitted_f64->predict(direct_src);
            const auto res64_tidy = fitted_f64->predict(tidy_src);
            ASSERT_TRUE(res64_direct.has_value()) << res64_direct.error().message();
            ASSERT_TRUE(res64_tidy.has_value()) << res64_tidy.error().message();
            for (std::size_t j = 0U; j < m; ++j)
            {
                EXPECT_NEAR(res64_direct->mean[j], res64_tidy->mean[j], 1e-13);
                EXPECT_NEAR(res64_direct->variance[j], res64_tidy->variance[j], 1e-13);
            }
        }
    }

    /// @brief 直接 DistanceSource 交差予測で assume_valid(true) が要素走査を省略し、ウォームアップ後にゼロ確保で
    /// CheckedDistanceStore 経路と一致することを検証する。
    TEST(DistanceGprTest, DirectCrossSourceHonorsAssumeValidZeroAlloc)
    {
        constexpr std::size_t n = 8U;
        constexpr std::size_t m = 70U;
        std::vector<double> x_train(n);
        std::vector<double> y_train(n);
        for (std::size_t i = 0U; i < n; ++i)
        {
            x_train[i] = 0.25 * static_cast<double>(i);
            y_train[i] = std::sin(x_train[i]) + (0.1 * static_cast<double>(i));
        }
        const auto d2_train = pairwise_sq_dist(x_train, n, x_train, n, 1U);

        const cxxgpr::ScalarDistance s_slot;
        const auto a_slot = cxxgpr::ArdDistance::create(2U).value();
        const auto dkernel = s_slot.rbf(cxxgpr::RbfKernel::create(0.75).value())
            + a_slot
                  .matern_ard(
                      cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.8, 1.2}, cxxgpr::MaternNu::FiveHalves)
                          .value()
                  )
                  .value();

        cxxgpr::DistanceSource train_src;
        train_src.bind_scalar(s_slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
        std::array<cxxgpr::MatrixRef<double>, 2> train_ard{
            cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n),
            cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n),
        };
        train_src.bind_ard(a_slot.slot(), train_ard);

        auto fitted_f32 = cxxgpr::DistanceGpr(dkernel)
                              .with_optimizer(cxxgpr::optimizer::Fixed{})
                              .with_noise_variance(1e-2)
                              .value()
                              .factor(train_src, y_train);
        ASSERT_TRUE(fitted_f32.has_value()) << fitted_f32.error().message();

        std::vector<double> x_ill = x_train;
        x_ill[1] = x_ill[0] + 1e-7;
        const auto d2_ill = pairwise_sq_dist(x_ill, n, x_ill, n, 1U);
        cxxgpr::DistanceSource train_ill;
        train_ill.bind_scalar(s_slot.slot(), cxxgpr::MatrixRef<double>(d2_ill.data(), n, n, n));
        std::array<cxxgpr::MatrixRef<double>, 2> train_ill_ard{
            cxxgpr::MatrixRef<double>(d2_ill.data(), n, n, n),
            cxxgpr::MatrixRef<double>(d2_ill.data(), n, n, n),
        };
        train_ill.bind_ard(a_slot.slot(), train_ill_ard);
        const auto tight_lik =
            cxxgpr::GaussianLikelihood::create(1e-12, cxxgpr::Interval::positive(1e-14, 1e-9).value()).value();
        auto fitted_f64 = cxxgpr::DistanceGpr(dkernel)
                              .with_optimizer(cxxgpr::optimizer::Fixed{})
                              .with_likelihood(tight_lik)
                              .factor(train_ill, y_train);
        ASSERT_TRUE(fitted_f64.has_value()) << fitted_f64.error().message();
        EXPECT_TRUE(fitted_f64->uses_f64_factor());

        std::vector<double> d2_cross(n * m, 0.0);
        for (std::size_t col = 0U; col < m; ++col)
        {
            const double q = 0.03 * static_cast<double>(col);
            for (std::size_t row = 0U; row < n; ++row)
            {
                const double diff = x_train[row] - q;
                d2_cross[(col * n) + row] = diff * diff;
            }
        }
        // 丸め誤差相当の微小負値をブロック 0 とブロック 1 の両方に注入する。
        d2_cross[0U] = -1e-16;
        d2_cross[(67U * n) + 3U] = -1e-16;

        cxxgpr::DistanceSource strict_src;
        strict_src.bind_scalar(s_slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));
        std::array<cxxgpr::MatrixRef<double>, 2> cross_ard{
            cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n),
            cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n),
        };
        strict_src.bind_ard(a_slot.slot(), cross_ard);
        EXPECT_FALSE(fitted_f32->predict(strict_src).has_value());
        EXPECT_FALSE(fitted_f64->predict(strict_src).has_value());

        auto assumed_src = strict_src;
        assumed_src.assume_valid(true);

        const auto compiled32 = dkernel.compile<float>();
        const auto cross_store32 = compiled32.prepare_cross(assumed_src);
        ASSERT_TRUE(cross_store32.has_value()) << cross_store32.error().message();
        const auto ref_pred32 = fitted_f32->predict(*cross_store32);
        ASSERT_TRUE(ref_pred32.has_value()) << ref_pred32.error().message();

        cxxgpr::Prediction<double> out32;
        ASSERT_TRUE(fitted_f32->predict_into(assumed_src, out32).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            ASSERT_TRUE(fitted_f32->predict_into(assumed_src, out32).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
        for (std::size_t j = 0U; j < m; ++j)
        {
            EXPECT_NEAR(out32.mean[j], ref_pred32->mean[j], 1e-6);
            EXPECT_NEAR(out32.variance[j], ref_pred32->variance[j], 1e-6);
        }

        cxxgpr::Prediction<double> out64;
        ASSERT_TRUE(fitted_f64->predict_into(assumed_src, out64).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            ASSERT_TRUE(fitted_f64->predict_into(assumed_src, out64).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief RationalQuadraticArdKernel の直接 DistanceSource 評価（RFP・増分更新・交差ブロック）が
    /// CheckedDistanceStore<double> 経路と log1p + SIMD exp 精度で一致することを検証する。
    TEST(DistanceGprTest, RationalQuadraticArdDirectSourceMatchesCheckedStorePrecision)
    {
        constexpr std::size_t d = 3U;
        constexpr std::size_t m = 70U;
        for (const std::size_t n : {std::size_t{15U}, std::size_t{16U}})
        {
            std::vector<double> x_train(n * d);
            std::vector<double> y_train(n);
            const auto quant12 = [](double v) noexcept
            {
                return std::ldexp(std::round(v * 4096.0), -12);
            };
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t row = 0U; row < n; ++row)
                {
                    const double raw =
                        (0.05 * static_cast<double>(row)) + (0.03 * std::sin(static_cast<double>(row + col)));
                    x_train[(col * n) + row] = quant12(raw);
                }
            }
            // 2^-12 間隔ペアにより二乗差 2^-24 が binary32 で丸め誤差ゼロかつ f32 分解のみランク落ちし、f64
            // 直接経路へ入る。
            for (std::size_t col = 0U; col < d; ++col)
            {
                x_train[(col * n) + (n - 1U)] =
                    x_train[(col * n) + (n - 2U)] + ((col == 0U) ? std::ldexp(1.0, -12) : 0.0);
            }
            for (std::size_t row = 0U; row < n; ++row)
            {
                y_train[row] = std::sin(x_train[row]) + (0.3 * std::cos(x_train[n + row]));
            }

            std::vector<std::vector<double>> train_d2(d, std::vector<double>(n * n, 0.0));
            std::vector<cxxgpr::MatrixRef<double>> train_refs;
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t j = 0U; j < n; ++j)
                {
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        const double diff = x_train[(col * n) + i] - x_train[(col * n) + j];
                        train_d2[col][(j * n) + i] = diff * diff;
                    }
                }
                train_refs.emplace_back(train_d2[col].data(), n, n, n);
            }

            std::vector<std::vector<double>> cross_d2(d, std::vector<double>(n * m, 0.0));
            std::vector<cxxgpr::MatrixRef<double>> cross_refs;
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t q = 0U; q < m; ++q)
                {
                    const double xq =
                        quant12(-0.1 + (0.012 * static_cast<double>(q)) + (0.05 * static_cast<double>(col)));
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        const double diff = x_train[(col * n) + i] - xq;
                        cross_d2[col][(q * n) + i] = diff * diff;
                    }
                }
                cross_refs.emplace_back(cross_d2[col].data(), n, m, n);
            }

            const auto slot = cxxgpr::ArdDistance::create(d).value();
            const auto rq_leaf =
                cxxgpr::RationalQuadraticArdKernel::create(std::array<double, 3>{0.7, 1.3, 2.1}, 50.0).value();
            const auto dkernel = slot.rational_quadratic_ard(rq_leaf).value();

            cxxgpr::DistanceSource train_direct;
            train_direct.bind_ard(slot.slot(), train_refs);
            auto train_store_backed = train_direct;
            train_store_backed.tidy(0.0);

            cxxgpr::DistanceSource cross_direct;
            cross_direct.bind_ard(slot.slot(), cross_refs);
            auto cross_store_backed = cross_direct;
            cross_store_backed.tidy(0.0);

            // (1) f64 フォールバック経路（κ ≈ 10^14, alpha = 50）: std::log1p により 1 + w の桁落ちを防ぎ、
            //     apply_source_rfp と CheckedDistanceStore<double> が 1e-5 以内で一致し、同一モデルの cross predict
            //     （apply_source_cross_col_block vs eval_supplied_ard_cross_block, m=70 > 64 列ブロック境界跨ぎ）は
            //     0 ULP で一致すること。
            const auto f64_lik =
                cxxgpr::GaussianLikelihood::create(1e-14, cxxgpr::Interval::positive(1e-16, 1e-9).value()).value();
            const auto fac_f64_direct = cxxgpr::DistanceGpr(dkernel)
                                            .with_optimizer(cxxgpr::optimizer::Fixed{})
                                            .with_likelihood(f64_lik)
                                            .factor(train_direct, y_train);
            const auto fac_f64_store = cxxgpr::DistanceGpr(dkernel)
                                           .with_optimizer(cxxgpr::optimizer::Fixed{})
                                           .with_likelihood(f64_lik)
                                           .factor(train_store_backed, y_train);
            ASSERT_TRUE(fac_f64_direct.has_value()) << fac_f64_direct.error().message();
            ASSERT_TRUE(fac_f64_store.has_value()) << fac_f64_store.error().message();
            EXPECT_TRUE(fac_f64_direct->uses_f64_factor());
            EXPECT_TRUE(fac_f64_store->uses_f64_factor());
            EXPECT_NEAR(
                fac_f64_direct->neg_log_marginal_likelihood(), fac_f64_store->neg_log_marginal_likelihood(), 1e-5
            );

            const auto pred_f64_direct = fac_f64_direct->predict(cross_direct);
            const auto pred_f64_store = fac_f64_direct->predict(cross_store_backed);
            ASSERT_TRUE(pred_f64_direct.has_value()) << pred_f64_direct.error().message();
            ASSERT_TRUE(pred_f64_store.has_value()) << pred_f64_store.error().message();
            for (std::size_t q = 0U; q < m; ++q)
            {
                EXPECT_DOUBLE_EQ(pred_f64_direct->mean[q], pred_f64_store->mean[q]);
                EXPECT_DOUBLE_EQ(pred_f64_direct->variance[q], pred_f64_store->variance[q]);
            }

            // (2) 混合精度（f32 Cholesky + f64 反復改良）経路および FSA 増分評価経路
            //     （apply_source_leaf_incremental_rfp）でも CheckedDistanceStore と高精度に一致すること。
            const auto mp_lik =
                cxxgpr::GaussianLikelihood::create(1e-3, cxxgpr::Interval::positive(1e-6, 1.0).value()).value();
            const auto fac_mp_direct = cxxgpr::DistanceGpr(dkernel)
                                           .with_optimizer(cxxgpr::optimizer::Fixed{})
                                           .with_likelihood(mp_lik)
                                           .factor(train_direct, y_train);
            ASSERT_TRUE(fac_mp_direct.has_value()) << fac_mp_direct.error().message();
            EXPECT_FALSE(fac_mp_direct->uses_f64_factor());

            const auto pred_mp_direct = fac_mp_direct->predict(cross_direct);
            const auto pred_mp_store = fac_mp_direct->predict(cross_store_backed);
            ASSERT_TRUE(pred_mp_direct.has_value()) << pred_mp_direct.error().message();
            ASSERT_TRUE(pred_mp_store.has_value()) << pred_mp_store.error().message();
            for (std::size_t q = 0U; q < m; ++q)
            {
                EXPECT_DOUBLE_EQ(pred_mp_direct->mean[q], pred_mp_store->mean[q]);
                EXPECT_DOUBLE_EQ(pred_mp_direct->variance[q], pred_mp_store->variance[q]);
            }

            const auto fsa = cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(77ULL).with_max_iterations(30U);
            const auto fit_direct =
                cxxgpr::DistanceGpr(dkernel).with_likelihood(mp_lik).with_optimizer(fsa).fit(train_direct, y_train);
            const auto fit_store = cxxgpr::DistanceGpr(dkernel).with_likelihood(mp_lik).with_optimizer(fsa).fit(
                train_store_backed, y_train
            );
            ASSERT_TRUE(fit_direct.has_value()) << fit_direct.error().message();
            ASSERT_TRUE(fit_store.has_value()) << fit_store.error().message();
            EXPECT_NEAR(fit_direct->neg_log_marginal_likelihood(), fit_store->neg_log_marginal_likelihood(), 1e-12);
        }
    }

    /// @brief `FastSimulatedAnnealing` を設定した `DistanceGpr::factor()` が未使用の `LeafCache`
    /// を確保しないことを検証する。
    TEST(DistanceGprTest, FactorWithFsaSkipsUnusedLeafCacheAllocation)
    {
        constexpr std::size_t n = 16U;
        std::vector<double> d2_train(n * n, 0.0);
        std::vector<double> y_train(n, 0.0);
        for (std::size_t i = 0U; i < n; ++i)
        {
            const double xi = 0.2 * static_cast<double>(i);
            y_train[i] = std::sin(xi);
            for (std::size_t j = 0U; j < n; ++j)
            {
                const double diff = xi - (0.2 * static_cast<double>(j));
                d2_train[(j * n) + i] = diff * diff;
            }
        }
        const cxxgpr::ScalarDistance slot;
        const auto dkernel = cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::ConstantKernel::create(1.2).value())
            * slot.rbf(cxxgpr::RbfKernel::create(0.8).value());
        cxxgpr::DistanceSource train_src;
        train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));

        const auto fixed_trainer =
            cxxgpr::DistanceGpr(dkernel).with_optimizer(cxxgpr::optimizer::Fixed{}).with_noise_variance(0.05).value();
        const auto fsa_trainer = cxxgpr::DistanceGpr(dkernel)
                                     .with_optimizer(cxxgpr::optimizer::FastSimulatedAnnealing{})
                                     .with_noise_variance(0.05)
                                     .value();

        const auto fac_est = fsa_trainer.estimate_factor_memory(n);
        ASSERT_TRUE(fac_est.has_value());
        EXPECT_EQ(fac_est->leaf_cache_bytes, 0U);

        // ウォームアップ後、Fixed と FastSimulatedAnnealing の factor() 確保回数が一致することを確認する。
        ASSERT_TRUE(fixed_trainer.factor(train_src, y_train).has_value());
        std::size_t fixed_allocs = 0U;
        std::optional<cxxgpr::FittedDistanceGpr<cxxgpr::optimizer::Fixed, cxxgpr::DistanceOnly>> fixed_fitted;
        {
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditExpectation::Manual);
            auto res = fixed_trainer.factor(train_src, y_train);
            fixed_allocs = audit.delta_allocations();
            ASSERT_TRUE(res.has_value());
            fixed_fitted.emplace(std::move(*res));
        }

        std::size_t fsa_allocs = 0U;
        std::optional<cxxgpr::FittedDistanceGpr<cxxgpr::optimizer::FastSimulatedAnnealing, cxxgpr::DistanceOnly>>
            fsa_fitted;
        {
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditExpectation::Manual);
            auto res = fsa_trainer.factor(train_src, y_train);
            fsa_allocs = audit.delta_allocations();
            ASSERT_TRUE(res.has_value());
            fsa_fitted.emplace(std::move(*res));
        }

        EXPECT_LE(fsa_allocs, fixed_allocs);
        EXPECT_DOUBLE_EQ(fsa_fitted->neg_log_marginal_likelihood(), fixed_fitted->neg_log_marginal_likelihood());
    }

}  // namespace
