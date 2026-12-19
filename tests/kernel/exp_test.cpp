// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-04, REQ-11, DES-12
/// @file exp_test.cpp
/// @brief FastApprox 指数評価、Matern オーバーフロー、SIMD 有限性の単体・性質テスト。

#include "cxxgpr/kernel/exp.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/distance.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace
{

    /// @brief `KernelExpTest.FastApproxDoubleAccuracyAndExtremes` の動作・境界条件・契約を検証するテストケース。
    TEST(KernelExpTest, FastApproxDoubleAccuracyAndExtremes)
    {
        for (int i = 0; i <= 500; ++i)
        {
            const double x = -0.1 * static_cast<double>(i);
            const double exact = std::exp(x);
            const double approx = cxxgpr::detail::fast_exp_f64(x);
            ASSERT_GT(exact, 0.0);
            const double rel = std::abs(approx - exact) / exact;
            EXPECT_LT(rel, 1.0e-14) << "x=" << x;
        }
        for (int i = 0; i <= 7000; ++i)
        {
            const double x = -0.1 * static_cast<double>(i);
            const double exact = std::exp(x);
            const double approx = cxxgpr::detail::fast_exp_f64(x);
            ASSERT_GT(exact, 0.0);
            const double rel = std::abs(approx - exact) / exact;
            EXPECT_LT(rel, 1.0e-14) << "x=" << x;
        }

        EXPECT_DOUBLE_EQ(cxxgpr::detail::fast_exp_f64(0.0), 1.0);
        EXPECT_DOUBLE_EQ(cxxgpr::detail::fast_exp_f64(-800.0), 0.0);
        EXPECT_TRUE(std::isinf(cxxgpr::detail::fast_exp_f64(800.0)));
        EXPECT_TRUE(std::isnan(cxxgpr::detail::fast_exp_f64(std::numeric_limits<double>::quiet_NaN())));
    }

    /// @brief `KernelExpTest.FastApproxFloatAccuracyAndExtremes` の動作・境界条件・契約を検証するテストケース。
    TEST(KernelExpTest, FastApproxFloatAccuracyAndExtremes)
    {
        for (int i = 0; i <= 500; ++i)
        {
            const float x = -0.1F * static_cast<float>(i);
            const float exact = std::exp(x);
            const float approx = cxxgpr::detail::fast_exp_f32(x);
            if (exact > 1e-35F)
            {
                const float rel = std::abs(approx - exact) / exact;
                EXPECT_LT(rel, 5.0e-7F) << "x=" << x;
            }
        }

        EXPECT_FLOAT_EQ(cxxgpr::detail::fast_exp_f32(0.0F), 1.0F);
        EXPECT_FLOAT_EQ(cxxgpr::detail::fast_exp_f32(-120.0F), 0.0F);
        EXPECT_TRUE(std::isinf(cxxgpr::detail::fast_exp_f32(120.0F)));
        EXPECT_TRUE(std::isnan(cxxgpr::detail::fast_exp_f32(std::numeric_limits<float>::quiet_NaN())));
    }

    /// @brief `KernelExpTest.MaternOverflowReturnsZeroNotNaN` の動作・境界条件・契約を検証するテストケース。
    TEST(KernelExpTest, MaternOverflowReturnsZeroNotNaN)
    {
        constexpr std::size_t n = 19U;
        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();

        for (const auto nu : {cxxgpr::MaternNu::OneHalf, cxxgpr::MaternNu::ThreeHalves, cxxgpr::MaternNu::FiveHalves})
        {
            // d^2 = 1e300 の DistanceKernel による倍精度評価。
            {
                cxxgpr::ScalarDistance sdist;
                auto dk = sdist.matern(cxxgpr::MaternKernel::create(1e-4, nu).value());
                auto compiled = dk.compile<double>();

                std::vector<double> d2(n * n, 1e300);
                for (std::size_t i = 0U; i < n; ++i)
                {
                    d2[(i * n) + i] = 0.0;
                }
                cxxgpr::DistanceSource src;
                src.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
                auto checked = compiled.prepare_square(src);
                ASSERT_TRUE(checked.has_value());

                std::vector<double> out(rfp_len, -1.0);
                std::vector<double> scratch(rfp_len, 0.0);
                ASSERT_TRUE(compiled
                        .apply(
                            *checked, std::nullopt, cxxgpr::RfpMut<double>(out.data(), n),
                            cxxgpr::RfpMut<double>(scratch.data(), n)
                        )
                        .has_value());
                const cxxgpr::RfpRef<double> view(out.data(), n);
                for (std::size_t c = 0U; c < n; ++c)
                {
                    for (std::size_t r = c; r < n; ++r)
                    {
                        const double v = view(r, c);
                        EXPECT_FALSE(std::isnan(v));
                        EXPECT_DOUBLE_EQ(v, (r == c) ? 1.0 : 0.0);
                    }
                }
            }

            // d^2 = 1e36 の DistanceKernel による単精度評価。
            {
                cxxgpr::ScalarDistance sdist;
                auto dk = sdist.matern(cxxgpr::MaternKernel::create(1e-4, nu).value());
                auto compiled = dk.compile<float>();

                std::vector<double> d2(n * n, 1e36);
                for (std::size_t i = 0U; i < n; ++i)
                {
                    d2[(i * n) + i] = 0.0;
                }
                cxxgpr::DistanceSource src;
                src.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
                auto checked = compiled.prepare_square(src);
                ASSERT_TRUE(checked.has_value());

                std::vector<float> out(rfp_len, -1.0F);
                std::vector<float> scratch(rfp_len, 0.0F);
                ASSERT_TRUE(compiled
                        .apply(
                            *checked, std::nullopt, cxxgpr::RfpMut<float>(out.data(), n),
                            cxxgpr::RfpMut<float>(scratch.data(), n)
                        )
                        .has_value());
                const cxxgpr::RfpRef<float> view(out.data(), n);
                for (std::size_t c = 0U; c < n; ++c)
                {
                    for (std::size_t r = c; r < n; ++r)
                    {
                        const float v = view(r, c);
                        EXPECT_FALSE(std::isnan(v));
                        EXPECT_FLOAT_EQ(v, (r == c) ? 1.0F : 0.0F);
                    }
                }
            }

            // 約 1e20F 離れた単精度点座標。
            {
                auto spec = cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1e-4, nu).value());
                auto compiled = spec.compile<float>();

                std::vector<float> x_data(n, 0.0F);
                x_data[1] = 1e20F;
                x_data[n - 1U] = -1e20F;
                std::vector<float> out(rfp_len, -1.0F);
                std::vector<float> scratch(rfp_len, 0.0F);
                ASSERT_TRUE(compiled
                        .apply_points(
                            cxxgpr::MatrixRef<float>(x_data.data(), n, 1U, n), cxxgpr::RfpMut<float>(out.data(), n),
                            cxxgpr::RfpMut<float>(scratch.data(), n)
                        )
                        .has_value());
                const cxxgpr::RfpRef<float> view(out.data(), n);
                for (const float v : out)
                {
                    EXPECT_FALSE(std::isnan(v));
                    EXPECT_TRUE(std::isfinite(v));
                }
                EXPECT_FLOAT_EQ(view(1U, 0U), 0.0F);
                EXPECT_FLOAT_EQ(view(0U, 0U), 1.0F);
            }
        }
    }

    /// @brief `KernelExpTest.SimdFinitenessBoundariesAndPositions` の動作・境界条件・契約を検証するテストケース。
    TEST(KernelExpTest, SimdFinitenessBoundariesAndPositions)
    {
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());

        for (const std::size_t n : {1U, 3U, 4U, 7U, 8U, 15U, 16U, 17U})
        {
            const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
            auto ck64 = spec.compile<double>();
            std::vector<double> x64(n, 0.0);
            for (std::size_t i = 0; i < n; ++i)
            {
                x64[i] = 0.25 * static_cast<double>(i);
            }
            std::vector<double> out64(rfp_len, 0.0);
            std::vector<double> scratch64(rfp_len, 0.0);
            ASSERT_TRUE(ck64
                    .apply_points(
                        cxxgpr::MatrixRef<double>(x64.data(), n, 1U, n), cxxgpr::RfpMut<double>(out64.data(), n),
                        cxxgpr::RfpMut<double>(scratch64.data(), n)
                    )
                    .has_value());
            x64[n - 1U] = std::numeric_limits<double>::quiet_NaN();
            const auto err64 = ck64.apply_points(
                cxxgpr::MatrixRef<double>(x64.data(), n, 1U, n), cxxgpr::RfpMut<double>(out64.data(), n),
                cxxgpr::RfpMut<double>(scratch64.data(), n)
            );
            ASSERT_FALSE(err64.has_value());
            EXPECT_EQ(err64.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);

            auto ck32 = spec.compile<float>();
            std::vector<float> x32(n, 0.0F);
            for (std::size_t i = 0; i < n; ++i)
            {
                x32[i] = 0.25F * static_cast<float>(i);
            }
            std::vector<float> out32(rfp_len, 0.0F);
            std::vector<float> scratch32(rfp_len, 0.0F);
            ASSERT_TRUE(ck32
                    .apply_points(
                        cxxgpr::MatrixRef<float>(x32.data(), n, 1U, n), cxxgpr::RfpMut<float>(out32.data(), n),
                        cxxgpr::RfpMut<float>(scratch32.data(), n)
                    )
                    .has_value());
            x32[n - 1U] = std::numeric_limits<float>::infinity();
            const auto err32 = ck32.apply_points(
                cxxgpr::MatrixRef<float>(x32.data(), n, 1U, n), cxxgpr::RfpMut<float>(out32.data(), n),
                cxxgpr::RfpMut<float>(scratch32.data(), n)
            );
            ASSERT_FALSE(err32.has_value());
            EXPECT_EQ(err32.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
        }
    }

}  // namespace
