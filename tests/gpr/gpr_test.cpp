// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-03, REQ-07, REQ-08, REQ-09, REQ-10, REQ-11
// Spec: DES-01, DES-02, DES-04, DES-05, DES-11, DES-15, DES-16, DES-17, DES-19, DES-20
/// @file gpr_test.cpp
/// @brief MixedPrecision<ReevaluateKernel> および勾配不要最適化器を用いた Gpr / FittedGpr のエンドツーエンドテスト。

#include "cxxgpr/gpr/gpr.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"
#include "omp_guard.hpp"

namespace
{

    /// @brief `GprTest.FitWithNelderMeadAndFsaReducesMllAndPredictsAccurately`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(GprTest, FitWithNelderMeadAndFsaReducesMllAndPredictsAccurately)
    {
        constexpr std::size_t n = 16U;
        std::vector<double> x_train(n);
        std::vector<double> y_train(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = -3.0 + (6.0 * static_cast<double>(i) / static_cast<double>(n - 1U));
            x_train[i] = t;
            y_train[i] = std::sin(t) + (0.1 * std::cos(2.0 * t));
        }
        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, 1U, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(0.5).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.4).value());

        // 初期パラメータでの分解（最適化なし）。
        auto fixed_trainer = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.1).value();
        auto fixed_fitted = fixed_trainer.factor(x_ref, y_train);
        ASSERT_TRUE(fixed_fitted.has_value()) << fixed_fitted.error().message();
        const double init_nmll = fixed_fitted->neg_log_marginal_likelihood();
        EXPECT_TRUE(fixed_fitted->refinement_summary().has_value());

        // NelderMead による最適化。
        auto nm_trainer =
            cxxgpr::Gpr(spec)
                .with_optimizer(cxxgpr::optimizer::NelderMead{}.with_restarts(2U, 42ULL).with_max_iterations(300U))
                .with_noise_variance(0.1)
                .value();
        const auto mem_est = nm_trainer.estimate_fit_memory(n, 1U);
        ASSERT_TRUE(mem_est.has_value());
        EXPECT_GT(mem_est->peak_bytes, 0U);
        EXPECT_GE(mem_est->fallback_peak_bytes, mem_est->peak_bytes);
        const std::size_t expected_fitted_bytes =
            (n * 1U * 2U * sizeof(double)) + (n * 3U * sizeof(double)) + (cxxgpr::rfp_size(n) * sizeof(float));
        EXPECT_EQ(mem_est->fitted_bytes, expected_fitted_bytes);
        const auto fac_est = nm_trainer.estimate_factor_memory(n, 1U);
        ASSERT_TRUE(fac_est.has_value());
        EXPECT_EQ(fac_est->fitted_bytes, expected_fitted_bytes);

        auto nm_fitted = nm_trainer.fit(x_ref, y_train);
        ASSERT_TRUE(nm_fitted.has_value()) << nm_fitted.error().message();
        EXPECT_LT(nm_fitted->neg_log_marginal_likelihood(), init_nmll);

        // FastSimulatedAnnealing による最適化（増分 LeafCache 経路を実行）。
        auto fsa_trainer =
            cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(spec)
                .with_optimizer(cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(123ULL).with_max_iterations(300U))
                .with_noise_variance(0.1)
                .value();
        auto fsa_fitted = fsa_trainer.fit(x_ref, y_train);
        ASSERT_TRUE(fsa_fitted.has_value()) << fsa_fitted.error().message();
        EXPECT_LT(fsa_fitted->neg_log_marginal_likelihood(), init_nmll);

        // 学習点およびテスト点での予測。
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
            const double truth = std::sin(x_query[j]) + (0.1 * std::cos(2.0 * x_query[j]));
            EXPECT_NEAR(pred_obs->mean[j], truth, 0.25);
            EXPECT_DOUBLE_EQ(pred_obs->mean[j], pred_lat->mean[j]);
            EXPECT_NEAR(pred_obs->variance[j] - pred_lat->variance[j], sigma2, 1e-10);
            EXPECT_GE(pred_lat->variance[j], 0.0);
        }

        // ウォームアップ後の predict_into のゼロアロケーション検証。
        cxxgpr::Prediction<double> out_buf;
        ASSERT_TRUE(nm_fitted->predict_into(xq_ref, out_buf).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            ASSERT_TRUE(nm_fitted->predict_into(xq_ref, out_buf).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief `GprTest.TransformsLooRefitAndIntoTrainer` の動作・境界条件・契約を検証するテストケース。
    TEST(GprTest, TransformsLooRefitAndIntoTrainer)
    {
        constexpr std::size_t n = 10U;
        constexpr std::size_t d = 2U;
        std::vector<double> x_train(n * d);
        std::vector<double> y_train(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double x0 = 100.0 + (10.0 * static_cast<double>(i));
            const double x1 = -5.0 + (0.5 * static_cast<double>(i));
            x_train[i] = x0;
            x_train[n + i] = x1;
            y_train[i] = 500.0 + (25.0 * std::sin(0.2 * static_cast<double>(i))) + (3.0 * x1);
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

        // わずかに摂動した目的変数での再学習。
        std::vector<double> y_train2 = y_train;
        y_train2[0] += 1.0;
        auto refitted = fitted->refit(x_ref, y_train2);
        ASSERT_TRUE(refitted.has_value()) << refitted.error().message();

        // トレーナーへ戻して再度分解する。
        auto recovered = refitted->into_trainer();
        auto factored_again = recovered.factor(x_ref, y_train2);
        ASSERT_TRUE(factored_again.has_value());
        EXPECT_NEAR(factored_again->neg_log_marginal_likelihood(), refitted->neg_log_marginal_likelihood(), 1e-6);
    }

    /// @brief `GprTest.DoublePrecisionRfpFallbackOnIllConditionedMatrixAndNegativeControls`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(GprTest, DoublePrecisionRfpFallbackOnIllConditionedMatrixAndNegativeControls)
    {
        const std::vector<double> x_ill{0.0, 1e-6, 1.0, 2.0};
        const std::vector<double> y_ill{1.0, 1.0 + 1e-6, 0.5, -0.5};
        const cxxgpr::MatrixRef<double> x_ref(x_ill.data(), 4U, 1U, 4U);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const auto tight_lik =
            cxxgpr::GaussianLikelihood::create(1e-10, cxxgpr::Interval::positive(1e-12, 10.0).value()).value();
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

        // 負の対照。
        const std::vector<double> bad_y{1.0, 2.0};
        EXPECT_EQ(trainer.factor(x_ref, bad_y).error().code(), cxxgpr::GprErrorCode::LengthMismatch);

        const std::vector<double> nan_y{1.0, std::numeric_limits<double>::quiet_NaN(), 0.5, -0.5};
        EXPECT_EQ(trainer.factor(x_ref, nan_y).error().code(), cxxgpr::GprErrorCode::NonFiniteInput);

        const std::vector<double> bad_q{0.0, 1.0, 2.0, 3.0};
        const cxxgpr::MatrixRef<double> bad_q_ref(bad_q.data(), 2U, 2U, 2U);
        EXPECT_EQ(fitted->predict(bad_q_ref).error().code(), cxxgpr::GprErrorCode::DimensionMismatch);
    }

    /// @brief `GprTest.FitOptimizationLoopFallsBackToDoubleOnIllConditionedMatrix`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(GprTest, FitOptimizationLoopFallsBackToDoubleOnIllConditionedMatrix)
    {
        const std::vector<double> x_ill{0.0, 1e-6, 0.5, 1.0, 1.5, 2.0};
        const std::vector<double> y_ill{1.0, 1.0 + 1e-6, 0.85, 0.5, 0.0, -0.5};
        constexpr std::size_t n = 6U;
        const cxxgpr::MatrixRef<double> x_ref(x_ill.data(), n, 1U, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        // ノイズ分散の上限を float の丸め誤差より十分小さく固定し、最適化ループの全評価で
        // float RFP コレスキーが失敗して倍精度フォールバックが動作することを検証する。
        const auto tight_lik =
            cxxgpr::GaussianLikelihood::create(1e-10, cxxgpr::Interval::positive(1e-12, 1e-9).value()).value();

        auto fixed_fitted = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_likelihood(tight_lik).factor(x_ref, y_ill);
        ASSERT_TRUE(fixed_fitted.has_value()) << fixed_fitted.error().message();
        EXPECT_TRUE(fixed_fitted->uses_f64_factor());

        // NelderMead (enable_leaf_cache == false 経路) での最適化ループ内倍精度フォールバック。
        auto nm_trainer = cxxgpr::Gpr<cxxgpr::optimizer::NelderMead>(spec).with_likelihood(tight_lik).with_optimizer(
            cxxgpr::optimizer::NelderMead{}.with_max_iterations(80U)
        );
        auto nm_fitted = nm_trainer.fit(x_ref, y_ill);
        ASSERT_TRUE(nm_fitted.has_value()) << nm_fitted.error().message();
        EXPECT_TRUE(nm_fitted->uses_f64_factor());
        EXPECT_TRUE(std::isfinite(nm_fitted->neg_log_marginal_likelihood()));
        EXPECT_LE(nm_fitted->neg_log_marginal_likelihood(), fixed_fitted->neg_log_marginal_likelihood() + 1e-6);

        auto nm_pred = nm_fitted->predict(x_ref);
        ASSERT_TRUE(nm_pred.has_value()) << nm_pred.error().message();
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(nm_pred->mean[i], y_ill[i], 1e-3);
            EXPECT_TRUE(std::isfinite(nm_pred->variance[i]));
        }
        auto nm_loo = nm_fitted->loo_predict();
        ASSERT_TRUE(nm_loo.has_value()) << nm_loo.error().message();
        ASSERT_EQ(nm_loo->mean.size(), n);

        // FastSimulatedAnnealing (LeafCache + value_at_changes 経路) での最適化ループ内倍精度フォールバック。
        auto fsa_trainer =
            cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(spec).with_likelihood(tight_lik).with_optimizer(
                cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(17ULL).with_max_iterations(60U)
            );
        auto fsa_fitted = fsa_trainer.fit(x_ref, y_ill);
        ASSERT_TRUE(fsa_fitted.has_value()) << fsa_fitted.error().message();
        EXPECT_TRUE(fsa_fitted->uses_f64_factor());
        EXPECT_TRUE(std::isfinite(fsa_fitted->neg_log_marginal_likelihood()));

        auto fsa_pred = fsa_fitted->predict(x_ref);
        ASSERT_TRUE(fsa_pred.has_value()) << fsa_pred.error().message();
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(fsa_pred->mean[i], y_ill[i], 1e-3);
        }
    }

    /// @brief `GprTest.FitIllConditionedArdFsaHysteresisAndFactorReuseMatchesExactFactor`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(GprTest, FitIllConditionedArdFsaHysteresisAndFactorReuseMatchesExactFactor)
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
        // 末尾 2 点を 1e-6 だけ離して float Cholesky を確実に失敗させ、ヒステリシス + LeafCache<double> を駆動する。
        for (std::size_t col = 0U; col < d; ++col)
        {
            x_ill[(col * n) + (n - 1U)] = x_ill[(col * n) + (n - 2U)] + ((col == 0U) ? 1e-6 : 0.0);
        }
        for (std::size_t row = 0U; row < n; ++row)
        {
            y_ill[row] = std::sin(x_ill[row]) + (0.5 * std::cos(x_ill[n + row]));
        }

        const cxxgpr::MatrixRef<double> x_ref(x_ill.data(), n, d, n);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(std::vector<double>(d, 1.0)).value());
        const auto tight_lik =
            cxxgpr::GaussianLikelihood::create(1e-10, cxxgpr::Interval::positive(1e-12, 1e-9).value()).value();

        // 80 反復で 32 ステップ周期プローブを 2 回以上またぎ、LeafCache<double> 差分更新と最終因子再利用を検証する。
        auto fsa_trainer =
            cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(spec).with_likelihood(tight_lik).with_optimizer(
                cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(42ULL).with_max_iterations(80U)
            );
        auto fitted = fsa_trainer.fit(x_ref, y_ill);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();
        EXPECT_TRUE(fitted->uses_f64_factor());
        EXPECT_TRUE(std::isfinite(fitted->neg_log_marginal_likelihood()));

        // 学習済みハイパーパラメータで独立に factor() した厳密な倍精度 MLL・予測と一致することを確認する。
        auto exact = fitted->into_trainer().factor(x_ref, y_ill);
        ASSERT_TRUE(exact.has_value()) << exact.error().message();
        EXPECT_NEAR(fitted->neg_log_marginal_likelihood(), exact->neg_log_marginal_likelihood(), 1e-8);

        auto pred = fitted->predict(x_ref);
        ASSERT_TRUE(pred.has_value()) << pred.error().message();
        for (std::size_t i = 0U; i < n; ++i)
        {
            EXPECT_NEAR(pred->mean[i], y_ill[i], 1e-3);
        }
    }

    /// @brief QueryWorkspace::ensure がタイル並列ブロック幅を事前確保し、predict_f64_fallback_into
    /// の初回呼び出しゼロ確保および空・非有限入力契約を満たすことを検証する。
    TEST(GprTest, QueryWorkspaceEnsureZeroAllocFirstF64PredictAndFallbackInputContracts)
    {
        const cxxgpr::test_support::ScopedMaxThreadsGuard threads_guard(4U);
        constexpr std::size_t n = 260U;
        constexpr std::size_t m = 65U;
        constexpr std::size_t d = 2U;
        const auto spec = (cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
                              * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.8).value()))
            + cxxgpr::KernelSpec(
                cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.7, 1.1}, cxxgpr::MaternNu::ThreeHalves).value()
            );
        const auto kernel64 = spec.compile<double>();
        const auto lik = cxxgpr::GaussianLikelihood::create(1e-2).value();

        std::vector<double> x_train(n * d);
        std::vector<double> x_query(m * d);
        std::vector<double> alpha(n);
        for (std::size_t i = 0U; i < n; ++i)
        {
            x_train[i] = static_cast<double>(i) * 0.02;
            x_train[n + i] = std::cos(static_cast<double>(i) * 0.05);
            alpha[i] = 0.01 * std::sin(static_cast<double>(i) * 0.1);
        }
        for (std::size_t j = 0U; j < m; ++j)
        {
            x_query[j] = static_cast<double>(j) * 0.07;
            x_query[m + j] = std::sin(static_cast<double>(j) * 0.09);
        }
        const std::size_t rfp_len = cxxgpr::rfp_size(n);
        std::vector<double> l_buf(rfp_len, 0.0);
        cxxgpr::RfpMut<double> l_mut(l_buf.data(), n);
        for (std::size_t i = 0U; i < n; ++i)
        {
            l_mut(i, i) = 1.5;
        }

        const cxxgpr::MatrixRef<double> xt_ref(x_train.data(), n, d, n);
        const cxxgpr::MatrixRef<double> xq_ref(x_query.data(), m, d, m);
        const cxxgpr::RfpRef<double> l_ref = l_mut.as_ref();

        cxxgpr::QueryWorkspace qws;
        ASSERT_TRUE(qws.ensure(n, m, d, kernel64.nested_depth()).has_value());
        cxxgpr::Prediction<double> out;
        out.mean.resize(m);
        out.variance.resize(m);
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            const auto ok = cxxgpr::detail::predict_f64_fallback_into(
                kernel64, lik, xt_ref, l_ref, alpha, xq_ref, {}, qws, out, true
            );
            ASSERT_TRUE(ok.has_value()) << ok.error().message();
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        const cxxgpr::MatrixRef<double> empty_cols_q(x_query.data(), m, 0U, m);
        EXPECT_EQ(
            cxxgpr::detail::predict_f64_fallback_into(
                kernel64, lik, xt_ref, l_ref, alpha, empty_cols_q, {}, qws, out, false
            )
                .error()
                .code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
        EXPECT_EQ(
            cxxgpr::detail::predict_f64_fallback_into(
                kernel64, lik, xt_ref, cxxgpr::RfpRef<double>(nullptr, n), alpha, xq_ref, {}, qws, out, false
            )
                .error()
                .code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
        EXPECT_EQ(
            cxxgpr::detail::predict_f64_fallback_into(
                kernel64, lik, xt_ref, l_ref, std::span<const double>{}, xq_ref, {}, qws, out, false
            )
                .error()
                .code(),
            cxxgpr::GprErrorCode::EmptyInput
        );

        std::vector<double> bad_alpha = alpha;
        bad_alpha[3] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_EQ(
            cxxgpr::detail::predict_f64_fallback_into(
                kernel64, lik, xt_ref, l_ref, bad_alpha, xq_ref, {}, qws, out, false
            )
                .error()
                .code(),
            cxxgpr::GprErrorCode::NonFiniteInput
        );
    }

    /// @brief n > 2048 の列ブロック再評価反復改良経路（GprRefineAdapter / block_reeval_matvec）が
    /// 収束して正確な事後予測を返すことを検証する。
    TEST(GprTest, FactorLargeSampleBlockReevalRefinementConvergesAndPredicts)
    {
        constexpr std::size_t n = 2050U;
        constexpr std::size_t d = 2U;
        std::vector<double> x_data(n * d);
        std::vector<double> y_data(n);
        for (std::size_t i = 0U; i < n; ++i)
        {
            const double t = static_cast<double>(i) * 0.01;
            const double x0 = t;
            const double x1 = std::sin(t * 0.37) + (0.005 * static_cast<double>(i % 17U));
            x_data[i] = x0;
            x_data[n + i] = x1;
            y_data[i] = std::sin(x0 * 0.4) + (0.3 * std::cos(x1));
        }
        const cxxgpr::MatrixRef<double> x_ref(x_data.data(), n, d, n);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.35).value())
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(1e-4).value());
        auto fitted =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(1e-2).value().factor(x_ref, y_data);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();
        EXPECT_FALSE(fitted->uses_f64_factor());
        const auto summary = fitted->refinement_summary();
        ASSERT_TRUE(summary.has_value());
        if (summary.has_value())
        {
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::Converged);
        }
        EXPECT_TRUE(std::isfinite(fitted->neg_log_marginal_likelihood()));

        const std::array<double, 4> xq{x_data[10], x_data[1024], x_data[n + 10], x_data[n + 1024]};
        auto pred = fitted->predict(cxxgpr::MatrixRef<double>(xq.data(), 2U, d, 2U));
        ASSERT_TRUE(pred.has_value()) << pred.error().message();
        EXPECT_NEAR(pred->mean[0], y_data[10], 5e-2);
        EXPECT_NEAR(pred->mean[1], y_data[1024], 5e-2);
    }

    /// @brief n <= 2048 での factor()（FastSimulatedAnnealing / Fixed）と Fixed fit() が
    /// 同一の負の対数周辺尤度・重み alpha・事後予測（平均および分散）を返すことを検証する。
    TEST(GprTest, FactorAndFixedFitMatchExactly)
    {
        constexpr std::size_t n = 32U;
        constexpr std::size_t d = 2U;
        std::vector<double> x_data(n * d);
        std::vector<double> y_data(n);
        for (std::size_t i = 0U; i < n; ++i)
        {
            const double t = static_cast<double>(i) * 0.1;
            const double x0 = t;
            const double x1 = std::cos(t * 0.7);
            x_data[i] = x0;
            x_data[n + i] = x1;
            y_data[i] = std::sin(x0) + (0.25 * x1);
        }
        const cxxgpr::MatrixRef<double> x_ref(x_data.data(), n, d, n);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.8).value())
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(1e-3).value());

        auto f_fixed =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(1e-2).value().factor(x_ref, y_data);
        auto fit_fixed =
            cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(1e-2).value().fit(x_ref, y_data);
        auto f_fsa =
            cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(spec).with_noise_variance(1e-2).value().factor(
                x_ref, y_data
            );

        ASSERT_TRUE(f_fixed.has_value()) << f_fixed.error().message();
        ASSERT_TRUE(fit_fixed.has_value()) << fit_fixed.error().message();
        ASSERT_TRUE(f_fsa.has_value()) << f_fsa.error().message();

        EXPECT_DOUBLE_EQ(f_fixed->neg_log_marginal_likelihood(), fit_fixed->neg_log_marginal_likelihood());
        EXPECT_DOUBLE_EQ(f_fsa->neg_log_marginal_likelihood(), f_fixed->neg_log_marginal_likelihood());

        const auto alpha_fixed = f_fixed->alpha();
        const auto alpha_fit = fit_fixed->alpha();
        const auto alpha_fsa = f_fsa->alpha();
        ASSERT_EQ(alpha_fixed.size(), alpha_fit.size());
        ASSERT_EQ(alpha_fixed.size(), alpha_fsa.size());
        for (std::size_t i = 0U; i < alpha_fixed.size(); ++i)
        {
            EXPECT_DOUBLE_EQ(alpha_fixed[i], alpha_fit[i]);
            EXPECT_DOUBLE_EQ(alpha_fsa[i], alpha_fixed[i]);
        }

        const std::array<double, 6> xq{0.15, 1.25, 2.55, 0.9, 0.4, -0.3};
        const cxxgpr::MatrixRef<double> xq_ref(xq.data(), 3U, d, 3U);
        auto p_fixed = f_fixed->predict(xq_ref);
        auto p_fit = fit_fixed->predict(xq_ref);
        auto p_fsa = f_fsa->predict(xq_ref);
        ASSERT_TRUE(p_fixed.has_value()) << p_fixed.error().message();
        ASSERT_TRUE(p_fit.has_value()) << p_fit.error().message();
        ASSERT_TRUE(p_fsa.has_value()) << p_fsa.error().message();
        for (std::size_t i = 0U; i < p_fixed->mean.size(); ++i)
        {
            EXPECT_DOUBLE_EQ(p_fixed->mean[i], p_fit->mean[i]);
            EXPECT_DOUBLE_EQ(p_fixed->variance[i], p_fit->variance[i]);
            EXPECT_DOUBLE_EQ(p_fsa->mean[i], p_fixed->mean[i]);
            EXPECT_DOUBLE_EQ(p_fsa->variance[i], p_fixed->variance[i]);
        }
    }

}  // namespace
