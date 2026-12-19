// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-08, REQ-11, DES-02, DES-16, DES-17, DES-20
/// @file inference_test.cpp
/// @brief RK 専用事後平均／分散予測および LOO-CV の単体・性質テスト。

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/workspace/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"
#include "omp_guard.hpp"

namespace
{

    /// @brief `FittedFixture` の状態と補助操作を保持する内部型。
    struct FittedFixture
    {
        /// @brief `likelihood` を保持するメンバまたは定数。
        cxxgpr::GaussianLikelihood likelihood;
        /// @brief `x_train` を保持するメンバまたは定数。
        std::vector<float> x_train;
        /// @brief `y_storage` を保持するメンバまたは定数。
        std::vector<float> y_storage;
        /// @brief `y_refine` を保持するメンバまたは定数。
        std::vector<double> y_refine;
        /// @brief `l_factor` を保持するメンバまたは定数。
        std::vector<float> l_factor;
        /// @brief `alpha` を保持するメンバまたは定数。
        std::vector<double> alpha;
        /// @brief `n` を保持するメンバまたは定数。
        std::size_t n = 0;
        /// @brief `d` を保持するメンバまたは定数。
        std::size_t d = 0;

        /// @brief `x_ref` を実行する。
        /// @return `x_ref` の計算結果。
        [[nodiscard]] cxxgpr::MatrixRef<float> x_ref() const noexcept { return {x_train.data(), n, d, d == 0 ? 1 : n}; }

        /// @brief `l_ref` を実行する。
        /// @return `l_ref` の計算結果。
        [[nodiscard]] cxxgpr::RfpRef<float> l_ref() const noexcept { return {l_factor.data(), n}; }
    };

    /// @brief `make_fitted_fixture` を実行する。
    /// @param[in] compiled コンパイル済みカーネルインスタンス。
    /// @param[in] x_vals `x_vals` パラメータ。
    /// @param[in] y_vals `y_vals` パラメータ。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] d 特徴量次元数。
    /// @param[in] noise_sd `noise_sd` パラメータ。
    /// @return `make_fitted_fixture` の計算結果。
    FittedFixture make_fitted_fixture(
        const cxxgpr::CompiledKernel<float>& compiled,
        const std::vector<double>& x_vals,
        const std::vector<double>& y_vals,
        std::size_t n,
        std::size_t d,
        double noise_sd
    )
    {
        auto lik = cxxgpr::GaussianLikelihood::create(noise_sd).value();
        auto bufs = cxxgpr::FitBuffers::create(n);
        EXPECT_TRUE(bufs.has_value());

        std::vector<float> x_storage(x_vals.size());
        for (std::size_t i = 0; i < x_vals.size(); ++i)
        {
            x_storage[i] = static_cast<float>(x_vals[i]);
        }
        std::vector<float> y_storage(y_vals.size());
        std::vector<double> y_refine(y_vals.size());
        for (std::size_t i = 0; i < y_vals.size(); ++i)
        {
            y_storage[i] = static_cast<float>(y_vals[i]);
            y_refine[i] = y_vals[i];
        }

        const cxxgpr::MatrixRef<float> x_ref(x_storage.data(), n, d, n);
        auto mll = cxxgpr::factor_and_mll(compiled, lik, x_ref, y_storage, *bufs);
        EXPECT_TRUE(mll.has_value());

        std::vector<float> l_copy(bufs->core.k_matrix);
        std::vector<double> alpha_copy(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            alpha_copy[i] = static_cast<double>(bufs->core.rhs[i]);
        }

        return FittedFixture{
            .likelihood = lik,
            .x_train = std::move(x_storage),
            .y_storage = std::move(y_storage),
            .y_refine = std::move(y_refine),
            .l_factor = std::move(l_copy),
            .alpha = std::move(alpha_copy),
            .n = n,
            .d = d,
        };
    }

    /// @brief オラクル検証用の倍精度による素朴な下三角前進代入 L * v = b。
    /// @param[in] l_rfp `l_rfp` パラメータ。
    /// @param[in,out] v `v` パラメータ。
    void forward_solve_lower(cxxgpr::RfpRef<float> l_rfp, std::vector<double>& v)
    {
        const std::size_t n = l_rfp.order();
        for (std::size_t i = 0; i < n; ++i)
        {
            double sum = v[i];
            for (std::size_t j = 0; j < i; ++j)
            {
                sum -= static_cast<double>(l_rfp(i, j)) * v[j];
            }
            v[i] = sum / static_cast<double>(l_rfp(i, i));
        }
    }

    /// @brief `WorkspaceInferenceTest.PredictMatchesDirectReferenceAndZeroAllocatesAfterWarmup`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(WorkspaceInferenceTest, PredictMatchesDirectReferenceAndZeroAllocatesAfterWarmup)
    {
        const auto spec = (cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.85).value())
                              * cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.4).value()))
            + cxxgpr::KernelSpec(
                cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.7, 1.3}, cxxgpr::MaternNu::FiveHalves).value()
            );
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;
        constexpr std::size_t m = 4U;
        const std::vector<double> x_train_vals = {-1.2, -0.4, 0.1, 0.7, 1.3, 1.9, 0.5, -0.9, 0.3, 1.1, -0.2, 0.8};
        const std::vector<double> y_train_vals = {1.1, -0.3, 0.7, 1.8, 0.2, -0.9};
        const std::vector<float> x_query_vals = {-0.8F, 0.2F, 0.9F, 1.5F, 0.1F, -0.5F, 0.7F, -0.1F};

        const auto kernel = cxxgpr::CompiledKernel<float>::from_spec(spec);
        auto fix = make_fitted_fixture(kernel, x_train_vals, y_train_vals, n, d, 0.15);
        cxxgpr::QueryWorkspace qws;
        const cxxgpr::MatrixRef<float> xq_ref(x_query_vals.data(), m, d, m);
        cxxgpr::Prediction<double> pred_obs;

        auto r1 = cxxgpr::predict_into(
            kernel, fix.likelihood, fix.x_ref(), fix.l_ref(), fix.alpha, xq_ref,
            cxxgpr::PredictOptions{cxxgpr::VarianceKind::Observation}, qws, pred_obs
        );
        ASSERT_TRUE(r1.has_value());
        ASSERT_EQ(pred_obs.mean.size(), m);
        ASSERT_EQ(pred_obs.variance.size(), m);
        EXPECT_EQ(pred_obs.variance_kind, cxxgpr::VarianceKind::Observation);

        cxxgpr::Prediction<double> pred_lat;
        pred_lat.mean.reserve(m);
        pred_lat.variance.reserve(m);
        {
            const cxxgpr::test_support::NoAllocationScope no_alloc;
            auto r2 = cxxgpr::predict_into(
                kernel, fix.likelihood, fix.x_ref(), fix.l_ref(), fix.alpha, xq_ref,
                cxxgpr::PredictOptions{cxxgpr::VarianceKind::Latent}, qws, pred_lat
            );
            ASSERT_TRUE(r2.has_value());
            EXPECT_EQ(no_alloc.delta_allocations(), 0U);
        }
        EXPECT_EQ(pred_lat.variance_kind, cxxgpr::VarianceKind::Latent);
        for (std::size_t j = 0; j < m; ++j)
        {
            EXPECT_DOUBLE_EQ(pred_lat.mean[j], pred_obs.mean[j]);
            EXPECT_NEAR(pred_obs.variance[j] - pred_lat.variance[j], fix.likelihood.noise_variance(), 1e-12);
        }

        // 独立オラクル検証。
        std::vector<float> k_star(n * m, 0.0F);
        std::vector<float> k_star_scratch(n * m, 0.0F);
        ASSERT_TRUE(kernel
                .apply_cross_points(
                    fix.x_ref(), xq_ref, cxxgpr::MatrixMut<float>(k_star.data(), n, m, n),
                    cxxgpr::MatrixMut<float>(k_star_scratch.data(), n, m, n)
                )
                .has_value());
        std::vector<float> k_ss_diag(m, 0.0F);
        ASSERT_TRUE(kernel.fill_diag(xq_ref, k_ss_diag).has_value());

        for (std::size_t j = 0; j < m; ++j)
        {
            double ref_mean = 0.0;
            std::vector<double> v(n, 0.0);
            for (std::size_t i = 0; i < n; ++i)
            {
                const auto k_ij = static_cast<double>(k_star[(j * n) + i]);
                ref_mean += k_ij * fix.alpha[i];
                v[i] = k_ij;
            }
            forward_solve_lower(fix.l_ref(), v);
            double v_sq = 0.0;
            for (double vi : v)
            {
                v_sq += vi * vi;
            }
            const double ref_obs_var =
                std::max(0.0, static_cast<double>(k_ss_diag[j]) - v_sq) + fix.likelihood.noise_variance();
            EXPECT_NEAR(pred_obs.mean[j], ref_mean, 1e-5);
            EXPECT_NEAR(pred_obs.variance[j], ref_obs_var, 1e-5);
        }
    }

    /// @brief `WorkspaceInferenceTest.LooPredictMatchesExplicitLeaveOneOutReferenceAndZeroAlloc`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(WorkspaceInferenceTest, LooPredictMatchesExplicitLeaveOneOutReferenceAndZeroAlloc)
    {
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.9).value())
            * cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.5).value());
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;
        const std::vector<double> x_vals = {-1.3, -0.5, 0.0, 0.6, 1.1, 1.7, 0.2, -0.8, 0.5, -0.1, 1.0, -0.4};
        const std::vector<double> y_vals = {0.8, -0.4, 1.2, 0.3, 1.6, -0.7};

        const auto kernel = cxxgpr::CompiledKernel<float>::from_spec(spec);
        auto fix = make_fitted_fixture(kernel, x_vals, y_vals, n, d, 0.2);

        auto loo_obs = cxxgpr::loo_predict(
            fix.likelihood, fix.l_ref(), fix.alpha, fix.y_refine,
            cxxgpr::PredictOptions{cxxgpr::VarianceKind::Observation}
        );
        auto loo_lat = cxxgpr::loo_predict(
            fix.likelihood, fix.l_ref(), fix.alpha, fix.y_refine, cxxgpr::PredictOptions{cxxgpr::VarianceKind::Latent}
        );
        ASSERT_TRUE(loo_obs.has_value());
        ASSERT_TRUE(loo_lat.has_value());
        ASSERT_EQ(loo_obs->mean.size(), n);
        ASSERT_EQ(loo_obs->variance.size(), n);

        for (std::size_t held = 0; held < n; ++held)
        {
            std::vector<double> sub_x((n - 1U) * d);
            std::vector<double> sub_y(n - 1U);
            std::size_t dst = 0;
            for (std::size_t row = 0; row < n; ++row)
            {
                if (row == held)
                {
                    continue;
                }
                for (std::size_t col = 0; col < d; ++col)
                {
                    sub_x[(col * (n - 1U)) + dst] = x_vals[(col * n) + row];
                }
                sub_y[dst] = y_vals[row];
                ++dst;
            }
            auto sub_fix = make_fitted_fixture(kernel, sub_x, sub_y, n - 1U, d, 0.2);
            std::vector<float> qx(d);
            for (std::size_t col = 0; col < d; ++col)
            {
                qx[col] = static_cast<float>(x_vals[(col * n) + held]);
            }
            const cxxgpr::MatrixRef<float> qx_ref(qx.data(), 1U, d, 1U);
            cxxgpr::QueryWorkspace sub_qws;
            auto sub_obs = cxxgpr::predict(
                kernel, sub_fix.likelihood, sub_fix.x_ref(), sub_fix.l_ref(), sub_fix.alpha, qx_ref,
                cxxgpr::PredictOptions{cxxgpr::VarianceKind::Observation}, sub_qws
            );
            auto sub_lat = cxxgpr::predict(
                kernel, sub_fix.likelihood, sub_fix.x_ref(), sub_fix.l_ref(), sub_fix.alpha, qx_ref,
                cxxgpr::PredictOptions{cxxgpr::VarianceKind::Latent}, sub_qws
            );
            ASSERT_TRUE(sub_obs.has_value());
            ASSERT_TRUE(sub_lat.has_value());

            EXPECT_NEAR(loo_obs->mean[held], sub_obs->mean[0], 1e-4);
            EXPECT_NEAR(loo_obs->variance[held], sub_obs->variance[0], 1e-4);
            EXPECT_NEAR(loo_lat->mean[held], sub_lat->mean[0], 1e-4);
            EXPECT_NEAR(loo_lat->variance[held], sub_lat->variance[0], 1e-4);
        }

        // 事前確保済みバッファを用いた loo_predict_into のゼロアロケーション検証。
        std::vector<float> sc_rfp(cxxgpr::rfp_size(n));
        std::vector<double> sc_diag(n);
        cxxgpr::Prediction<double> loo_out;
        loo_out.mean.reserve(n);
        loo_out.variance.reserve(n);
        {
            const cxxgpr::test_support::NoAllocationScope no_alloc;
            auto res = cxxgpr::loo_predict_into(
                fix.likelihood, fix.l_ref(), fix.alpha, fix.y_refine,
                cxxgpr::PredictOptions{cxxgpr::VarianceKind::Observation}, cxxgpr::RfpMut<float>(sc_rfp.data(), n),
                sc_diag, loo_out
            );
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(no_alloc.delta_allocations(), 0U);
        }

        // 昇格済み倍精度 RFP 因子を用いた loo_predict_f64 もテストする。
        std::vector<double> l_f64(fix.l_factor.size());
        for (std::size_t i = 0; i < fix.l_factor.size(); ++i)
        {
            l_f64[i] = static_cast<double>(fix.l_factor[i]);
        }
        auto loo_f64 = cxxgpr::loo_predict_f64(
            fix.likelihood, cxxgpr::RfpRef<double>(l_f64.data(), n), fix.alpha, fix.y_refine,
            cxxgpr::PredictOptions{cxxgpr::VarianceKind::Observation}
        );
        ASSERT_TRUE(loo_f64.has_value());
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(loo_f64->mean[i], loo_obs->mean[i], 1e-5);
            EXPECT_NEAR(loo_f64->variance[i], loo_obs->variance[i], 1e-5);
        }
    }

    /// @brief `WorkspaceInferenceTest.OpenMpDeterminismAndNegativeControls`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(WorkspaceInferenceTest, OpenMpDeterminismAndNegativeControls)
    {
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.8).value());
        constexpr std::size_t n = 8U;
        constexpr std::size_t d = 2U;
        constexpr std::size_t m = 32U;
        std::vector<double> x_vals(n * d);
        std::vector<double> y_vals(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            x_vals[i] = -1.0 + (0.3 * static_cast<double>(i));
            x_vals[n + i] = 0.5 - (0.15 * static_cast<double>(i));
            y_vals[i] = std::sin(x_vals[i]) + (0.2 * x_vals[n + i]);
        }
        std::vector<float> xq_vals(m * d);
        for (std::size_t j = 0; j < m; ++j)
        {
            xq_vals[j] = static_cast<float>(-1.2 + (0.08 * static_cast<double>(j)));
            xq_vals[m + j] = static_cast<float>(0.4 - (0.03 * static_cast<double>(j)));
        }

        const auto kernel = cxxgpr::CompiledKernel<float>::from_spec(spec);
        auto fix = make_fitted_fixture(kernel, x_vals, y_vals, n, d, 0.1);
        const cxxgpr::MatrixRef<float> xq_ref(xq_vals.data(), m, d, m);
        cxxgpr::QueryWorkspace qws1;
        cxxgpr::QueryWorkspace qws4;
        cxxgpr::QueryWorkspace qws4_rep;

        auto p1 = [&]
        {
            const cxxgpr::test_support::ScopedMaxThreadsGuard guard(1U);
            return cxxgpr::predict(kernel, fix.likelihood, fix.x_ref(), fix.l_ref(), fix.alpha, xq_ref, {}, qws1);
        }();
        auto [p4, p4_rep] = [&]
        {
            const cxxgpr::test_support::ScopedMaxThreadsGuard guard(4U);
            return std::pair{
                cxxgpr::predict(kernel, fix.likelihood, fix.x_ref(), fix.l_ref(), fix.alpha, xq_ref, {}, qws4),
                cxxgpr::predict(kernel, fix.likelihood, fix.x_ref(), fix.l_ref(), fix.alpha, xq_ref, {}, qws4_rep),
            };
        }();
        ASSERT_TRUE(p1.has_value() && p4.has_value() && p4_rep.has_value());
        for (std::size_t j = 0; j < m; ++j)
        {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(p4->mean[j]), std::bit_cast<std::uint64_t>(p4_rep->mean[j]));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(p4->variance[j]), std::bit_cast<std::uint64_t>(p4_rep->variance[j]));
            EXPECT_NEAR(p1->mean[j], p4->mean[j], 1e-5);
            EXPECT_NEAR(p1->variance[j], p4->variance[j], 1e-5);
        }

        // 負の対照。
        const std::vector<float> bad_dim_q = {0.1F, 0.2F};
        EXPECT_EQ(
            cxxgpr::predict(
                kernel, fix.likelihood, fix.x_ref(), fix.l_ref(), fix.alpha,
                cxxgpr::MatrixRef<float>(bad_dim_q.data(), 2U, 1U, 2U), {}, qws1
            )
                .error()
                .code(),
            cxxgpr::GprErrorCode::DimensionMismatch
        );

        const std::vector<float> nan_q = {std::numeric_limits<float>::quiet_NaN(), 0.0F};
        EXPECT_EQ(
            cxxgpr::predict(
                kernel, fix.likelihood, fix.x_ref(), fix.l_ref(), fix.alpha,
                cxxgpr::MatrixRef<float>(nan_q.data(), 1U, 2U, 1U), {}, qws1
            )
                .error()
                .code(),
            cxxgpr::GprErrorCode::NonFiniteInput
        );

        // 非正規化数因子上の非有限な潜在分散はゼロに丸め込まずエラー報告する必要がある。
        const auto rbf_k = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value()).compile<float>();
        const std::vector<float> x1{0.0F};
        const std::vector<float> q1{0.0F, 2.0F};
        const std::vector<double> a1{0.0};
        const std::vector<float> overflowing{std::numeric_limits<float>::denorm_min()};
        cxxgpr::QueryWorkspace qws_sub;
        cxxgpr::Prediction<double> out_sub;
        const auto res = cxxgpr::predict_into(
            rbf_k, fix.likelihood, cxxgpr::MatrixRef<float>(x1.data(), 1U, 1U, 1U),
            cxxgpr::RfpRef<float>(overflowing.data(), 1U), a1, cxxgpr::MatrixRef<float>(q1.data(), 2U, 1U, 2U),
            cxxgpr::PredictOptions{cxxgpr::VarianceKind::Latent}, qws_sub, out_sub
        );
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code(), cxxgpr::GprErrorCode::NonFiniteKernelValue);
    }

}  // namespace
