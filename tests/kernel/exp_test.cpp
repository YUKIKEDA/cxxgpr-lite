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
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

namespace cxxgpr::detail
{
    /// @brief 単体テスト向けに実行時 AVX-512 ディスパッチモードを上書きする内部フック前方宣言。
    /// @param[in] mode `-1` で自動判定、`0` で AVX2 強制、`1` で（対応 CPU 上でのみ）AVX-512 強制。
    void set_avx512_dispatch_override_for_testing(int mode) noexcept;
}  // namespace cxxgpr::detail

namespace
{

    /// @brief テスト終了時に実行時 AVX-512 ディスパッチ設定を自動判定モードへ確実に戻す RAII ガード。
    class ScopedAvx512OverrideGuard final
    {
    public:
        /// @brief 指定したディスパッチ上書きモードを設定する。
        /// @param[in] mode 設定するモード値。
        explicit ScopedAvx512OverrideGuard(int mode) noexcept
        {
            cxxgpr::detail::set_avx512_dispatch_override_for_testing(mode);
        }

        /// @brief コピー構築を禁止する。
        ScopedAvx512OverrideGuard(const ScopedAvx512OverrideGuard&) = delete;

        /// @brief コピー代入を禁止する。
        /// @return 自身の参照。
        ScopedAvx512OverrideGuard& operator=(const ScopedAvx512OverrideGuard&) = delete;

        /// @brief スコープ退出時に自動 CPUID+XGETBV 判定 (`-1`) へ復元する。
        ~ScopedAvx512OverrideGuard() noexcept { cxxgpr::detail::set_avx512_dispatch_override_for_testing(-1); }
    };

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

    /// @brief 単一パス融合 SIMD `RationalQuadratic` および `Periodic` の高精度一致と極値安全性を検証する。
    TEST(KernelExpTest, FusedRationalQuadraticAndPeriodicAccuracyAndExtremes)
    {
        // 1. RationalQuadratic: w = sqrt(2)-1 境界、微小値、巨大距離オーバーフローを網羅する。
        for (const double alpha : {0.08, 0.75, 2.5, 64.0})
        {
            const double ell = 0.6;
            const double w_scale = 1.0 / (2.0 * alpha * ell * ell);
            const auto rq_spec = cxxgpr::KernelSpec(cxxgpr::RationalQuadraticKernel::create(ell, alpha).value());
            const auto rq64 = rq_spec.compile<double>();
            const auto rq32 = rq_spec.compile<float>();

            const std::array<double, 13> coords = {
                0.0,
                1.0e-9,
                0.05,
                0.35,
                std::sqrt((std::numbers::sqrt2 - 1.0) / w_scale),
                1.1,
                3.7,
                15.0,
                250.0,
                1.0e5,
                1.0e12,
                -4.2,
                1.0e150,
            };
            const std::size_t n = coords.size();
            const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
            std::vector<double> out64(rfp_len, -1.0);
            std::vector<double> sc64(rfp_len, 0.0);
            ASSERT_TRUE(rq64
                    .apply_points(
                        cxxgpr::MatrixRef<double>(coords.data(), n, 1U, n), cxxgpr::RfpMut<double>(out64.data(), n),
                        cxxgpr::RfpMut<double>(sc64.data(), n)
                    )
                    .has_value());
            const cxxgpr::RfpRef<double> view64(out64.data(), n);
            for (std::size_t c = 0U; c < n; ++c)
            {
                for (std::size_t r = c; r < n; ++r)
                {
                    const double diff = coords[r] - coords[c];
                    const double d2 = diff * diff;
                    const double exact = std::isfinite(d2) ? std::exp(-alpha * std::log1p(w_scale * d2)) : 0.0;
                    const double got = view64(r, c);
                    ASSERT_FALSE(std::isnan(got));
                    EXPECT_NEAR(got, exact, 2.0e-14) << "alpha=" << alpha << " r=" << r << " c=" << c;
                }
            }

            std::vector<float> coords32(n, 0.0F);
            for (std::size_t i = 0U; i < n - 1U; ++i)
            {
                coords32[i] = static_cast<float>(std::min(coords[i], 1.0e18));
            }
            coords32[n - 1U] = 1.0e20F;
            std::vector<float> out32(rfp_len, -1.0F);
            std::vector<float> sc32(rfp_len, 0.0F);
            ASSERT_TRUE(rq32
                    .apply_points(
                        cxxgpr::MatrixRef<float>(coords32.data(), n, 1U, n), cxxgpr::RfpMut<float>(out32.data(), n),
                        cxxgpr::RfpMut<float>(sc32.data(), n)
                    )
                    .has_value());
            const cxxgpr::RfpRef<float> view32(out32.data(), n);
            for (std::size_t c = 0U; c < n; ++c)
            {
                for (std::size_t r = c; r < n; ++r)
                {
                    const float got = view32(r, c);
                    ASSERT_FALSE(std::isnan(got));
                    ASSERT_GE(got, 0.0F);
                    ASSERT_LE(got, 1.000002F);
                }
            }
            EXPECT_FLOAT_EQ(view32(n - 1U, 0U), 0.0F);
        }

        // 2. Periodic: 8分円折り返し境界 (t = 0.25) および大距離フォールバック (x >= 2^26 / 2^16) を検証する。
        {
            constexpr double ell = 0.7;
            constexpr double period = 1.3;
            const auto per_spec = cxxgpr::KernelSpec(cxxgpr::PeriodicKernel::create(ell, period).value());
            const auto per64 = per_spec.compile<double>();
            const auto per32 = per_spec.compile<float>();

            const std::array<double, 11> q64 = {
                0.0,
                0.25 * period,
                0.5 * period,
                0.75 * period,
                1.0 * period,
                2.37 * period,
                15.125 * period,
                4096.3 * period,
                1.0e8 * period,
                -3.15 * period,
                0.123456789 * period,
            };
            const std::size_t n1 = q64.size();
            const std::size_t n2 = 7U;
            std::vector<double> out_cross64(n1 * n2, -1.0);
            std::vector<double> sc_cross64(n1 * n2, 0.0);
            ASSERT_TRUE(per64
                    .apply_cross_points(
                        cxxgpr::MatrixRef<double>(q64.data(), n1, 1U, n1),
                        cxxgpr::MatrixRef<double>(q64.data(), n2, 1U, n2),
                        cxxgpr::MatrixMut<double>(out_cross64.data(), n1, n2, n1),
                        cxxgpr::MatrixMut<double>(sc_cross64.data(), n1, n2, n1)
                    )
                    .has_value());
            for (std::size_t j = 0U; j < n2; ++j)
            {
                for (std::size_t i = 0U; i < n1; ++i)
                {
                    const double diff = q64[i] - q64[j];
                    const double r = std::sqrt(diff * diff);
                    const double x = r * (1.0 / period);
                    const double s = (x < 67108864.0) ? std::sin(std::numbers::pi * (x - std::rint(x)))
                                                      : std::sin((std::numbers::pi / period) * r);
                    const double exact = std::exp((-2.0 * s * s) / (ell * ell));
                    EXPECT_NEAR(out_cross64[(j * n1) + i], exact, 2.0e-14) << "i=" << i << " j=" << j;
                }
            }

            const std::array<float, 9> q32 = {
                0.0F,
                static_cast<float>(0.25 * period),
                static_cast<float>(0.5 * period),
                static_cast<float>(1.0 * period),
                static_cast<float>(3.4 * period),
                static_cast<float>(100000.25 * period),
                static_cast<float>(-1.7 * period),
                static_cast<float>(12.875 * period),
                static_cast<float>(0.33 * period),
            };
            const std::size_t m1 = q32.size();
            const std::size_t m2 = 6U;
            std::vector<float> out_cross32(m1 * m2, -1.0F);
            std::vector<float> sc_cross32(m1 * m2, 0.0F);
            ASSERT_TRUE(per32
                    .apply_cross_points(
                        cxxgpr::MatrixRef<float>(q32.data(), m1, 1U, m1),
                        cxxgpr::MatrixRef<float>(q32.data(), m2, 1U, m2),
                        cxxgpr::MatrixMut<float>(out_cross32.data(), m1, m2, m1),
                        cxxgpr::MatrixMut<float>(sc_cross32.data(), m1, m2, m1)
                    )
                    .has_value());
            for (std::size_t j = 0U; j < m2; ++j)
            {
                for (std::size_t i = 0U; i < m1; ++i)
                {
                    const float diff = q32[i] - q32[j];
                    const float r = std::sqrt(diff * diff);
                    const auto p32 = static_cast<float>(period);
                    const float x = r * (1.0F / p32);
                    const float s = (x < 65536.0F) ? std::sin(std::numbers::pi_v<float> * (x - std::rint(x)))
                                                   : std::sin((std::numbers::pi_v<float> / p32) * r);
                    const float exact = std::exp((-2.0F * s * s) / (static_cast<float>(ell) * static_cast<float>(ell)));
                    EXPECT_NEAR(out_cross32[(j * m1) + i], exact, 2.0e-5F) << "i=" << i << " j=" << j;
                }
            }
        }
    }

    /// @brief 実行時 AVX-512 ディスパッチと AVX2 パスの間で全カーネル・4列ブロッキングが 0-ULP 一致することを検証する。
    TEST(KernelExpTest, RuntimeAvx512AndAvx2BitExactParityAcrossAllKernels)
    {
        constexpr std::size_t n = 35U;
        constexpr std::size_t m = 11U;
        constexpr std::size_t d = 5U;
        const std::array<double, d> ls = {0.7, 1.1, 0.85, 1.4, 0.95};

        const auto composite_spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.3).value())
                * cxxgpr::KernelSpec(cxxgpr::RationalQuadraticArdKernel::create(ls, 1.4).value())
            + cxxgpr::KernelSpec(cxxgpr::MaternArdKernel::create(ls, cxxgpr::MaternNu::FiveHalves).value())
            + cxxgpr::KernelSpec(cxxgpr::PeriodicKernel::create(0.8, 1.5).value())
                * cxxgpr::KernelSpec(cxxgpr::LinearKernel::create(0.4).value());

        std::vector<double> x1_64(n * d);
        std::vector<double> x2_64(m * d);
        std::vector<float> x1_32(n * d);
        std::vector<float> x2_32(m * d);
        for (std::size_t col = 0U; col < d; ++col)
        {
            for (std::size_t r = 0U; r < n; ++r)
            {
                const double v = -1.3 + (0.07 * static_cast<double>(((r * 3U) + (col * 7U)) % 41U));
                x1_64[(col * n) + r] = v;
                x1_32[(col * n) + r] = static_cast<float>(v);
            }
            for (std::size_t r = 0U; r < m; ++r)
            {
                const double v = -0.9 + (0.11 * static_cast<double>(((r * 5U) + (col * 3U)) % 29U));
                x2_64[(col * m) + r] = v;
                x2_32[(col * m) + r] = static_cast<float>(v);
            }
        }

        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
        const auto ck64 = composite_spec.compile<double>();
        const auto ck32 = composite_spec.compile<float>();

        std::vector<double> rfp_avx2_64(rfp_len, 0.0);
        std::vector<double> rfp_avx512_64(rfp_len, 0.0);
        std::vector<double> cross_avx2_64(n * m, 0.0);
        std::vector<double> cross_avx512_64(n * m, 0.0);
        std::vector<float> rfp_avx2_32(rfp_len, 0.0F);
        std::vector<float> rfp_avx512_32(rfp_len, 0.0F);
        std::vector<float> cross_avx2_32(n * m, 0.0F);
        std::vector<float> cross_avx512_32(n * m, 0.0F);

        {
            const ScopedAvx512OverrideGuard force_avx2(0);
            std::vector<double> sc_rfp64(rfp_len, 0.0);
            std::vector<double> sc_cr64(n * m, 0.0);
            ASSERT_TRUE(ck64
                    .apply_points(
                        cxxgpr::MatrixRef<double>(x1_64.data(), n, d, n), cxxgpr::RfpMut<double>(rfp_avx2_64.data(), n),
                        cxxgpr::RfpMut<double>(sc_rfp64.data(), n)
                    )
                    .has_value());
            ASSERT_TRUE(ck64
                    .apply_cross_points(
                        cxxgpr::MatrixRef<double>(x1_64.data(), n, d, n),
                        cxxgpr::MatrixRef<double>(x2_64.data(), m, d, m),
                        cxxgpr::MatrixMut<double>(cross_avx2_64.data(), n, m, n),
                        cxxgpr::MatrixMut<double>(sc_cr64.data(), n, m, n)
                    )
                    .has_value());

            std::vector<float> sc_rfp32(rfp_len, 0.0F);
            std::vector<float> sc_cr32(n * m, 0.0F);
            ASSERT_TRUE(ck32
                    .apply_points(
                        cxxgpr::MatrixRef<float>(x1_32.data(), n, d, n), cxxgpr::RfpMut<float>(rfp_avx2_32.data(), n),
                        cxxgpr::RfpMut<float>(sc_rfp32.data(), n)
                    )
                    .has_value());
            ASSERT_TRUE(ck32
                    .apply_cross_points(
                        cxxgpr::MatrixRef<float>(x1_32.data(), n, d, n),
                        cxxgpr::MatrixRef<float>(x2_32.data(), m, d, m),
                        cxxgpr::MatrixMut<float>(cross_avx2_32.data(), n, m, n),
                        cxxgpr::MatrixMut<float>(sc_cr32.data(), n, m, n)
                    )
                    .has_value());
        }

        {
            const ScopedAvx512OverrideGuard force_avx512(1);
            std::vector<double> sc_rfp64(rfp_len, 0.0);
            std::vector<double> sc_cr64(n * m, 0.0);
            ASSERT_TRUE(ck64
                    .apply_points(
                        cxxgpr::MatrixRef<double>(x1_64.data(), n, d, n),
                        cxxgpr::RfpMut<double>(rfp_avx512_64.data(), n), cxxgpr::RfpMut<double>(sc_rfp64.data(), n)
                    )
                    .has_value());
            ASSERT_TRUE(ck64
                    .apply_cross_points(
                        cxxgpr::MatrixRef<double>(x1_64.data(), n, d, n),
                        cxxgpr::MatrixRef<double>(x2_64.data(), m, d, m),
                        cxxgpr::MatrixMut<double>(cross_avx512_64.data(), n, m, n),
                        cxxgpr::MatrixMut<double>(sc_cr64.data(), n, m, n)
                    )
                    .has_value());

            std::vector<float> sc_rfp32(rfp_len, 0.0F);
            std::vector<float> sc_cr32(n * m, 0.0F);
            ASSERT_TRUE(ck32
                    .apply_points(
                        cxxgpr::MatrixRef<float>(x1_32.data(), n, d, n), cxxgpr::RfpMut<float>(rfp_avx512_32.data(), n),
                        cxxgpr::RfpMut<float>(sc_rfp32.data(), n)
                    )
                    .has_value());
            ASSERT_TRUE(ck32
                    .apply_cross_points(
                        cxxgpr::MatrixRef<float>(x1_32.data(), n, d, n),
                        cxxgpr::MatrixRef<float>(x2_32.data(), m, d, m),
                        cxxgpr::MatrixMut<float>(cross_avx512_32.data(), n, m, n),
                        cxxgpr::MatrixMut<float>(sc_cr32.data(), n, m, n)
                    )
                    .has_value());
        }

        for (std::size_t i = 0U; i < rfp_len; ++i)
        {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(rfp_avx2_64[i]), std::bit_cast<std::uint64_t>(rfp_avx512_64[i]))
                << "rfp64 idx=" << i;
            EXPECT_EQ(std::bit_cast<std::uint32_t>(rfp_avx2_32[i]), std::bit_cast<std::uint32_t>(rfp_avx512_32[i]))
                << "rfp32 idx=" << i;
        }
        for (std::size_t i = 0U; i < n * m; ++i)
        {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(cross_avx2_64[i]), std::bit_cast<std::uint64_t>(cross_avx512_64[i]))
                << "cross64 idx=" << i;
            EXPECT_EQ(std::bit_cast<std::uint32_t>(cross_avx2_32[i]), std::bit_cast<std::uint32_t>(cross_avx512_32[i]))
                << "cross32 idx=" << i;
        }
    }

}  // namespace
