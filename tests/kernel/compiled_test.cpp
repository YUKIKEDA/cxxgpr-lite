// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-04, REQ-11, DES-06, DES-07
/// @file compiled_test.cpp
/// @brief RFP 専用 CompiledKernel<T> の単体・性質・ゼロアロケーション・負の対照テスト。

#include "cxxgpr/kernel/compiled.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"
#include "small_stack.hpp"

namespace
{

    /// @brief `sq_dist_matrix` を実行する。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @return `sq_dist_matrix` の計算結果。
    [[nodiscard]] std::vector<double> sq_dist_matrix(cxxgpr::MatrixRef<double> x)
    {
        const std::size_t n = x.rows();
        const std::size_t d = x.cols();
        std::vector<double> out(n * n, 0.0);
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                double s = 0.0;
                for (std::size_t j = 0; j < d; ++j)
                {
                    const double diff = x(r, j) - x(c, j);
                    s += diff * diff;
                }
                out[(c * n) + r] = s;
            }
        }
        return out;
    }

    /// @brief `CompiledKernelTest.RfpPointsAndDistanceParityAcrossCompositeTree`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(CompiledKernelTest, RfpPointsAndDistanceParityAcrossCompositeTree)
    {
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;
        const std::array<double, n * d> x_raw{
            0.0,
            0.3,
            0.7,
            1.1,
            1.5,
            2.0,
            0.2,
            0.8,
            0.1,
            0.9,
            0.4,
            1.3,
        };
        const cxxgpr::MatrixRef<double> x(x_raw.data(), n, d, n);
        const auto d2 = sq_dist_matrix(x);
        const cxxgpr::MatrixRef<double> d_ref(d2.data(), n, n, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.5).value())
                * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.8).value())
            + cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(1.2, cxxgpr::MaternNu::FiveHalves).value());
        const auto compiled = spec.compile<double>();

        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
        std::vector<double> out_dist(rfp_len, 0.0);
        std::vector<double> out_pts(rfp_len, 0.0);
        std::vector<double> scratch(rfp_len, 0.0);
        auto nested = compiled.make_rfp_nested_buffers(n);

        ASSERT_TRUE(compiled
                .apply(
                    d_ref, cxxgpr::RfpMut<double>(out_dist.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested
                )
                .has_value());
        ASSERT_TRUE(compiled
                .apply_points(
                    x, cxxgpr::RfpMut<double>(out_pts.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested
                )
                .has_value());

        const cxxgpr::RfpRef<double> vd(out_dist.data(), n);
        const cxxgpr::RfpRef<double> vp(out_pts.data(), n);
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = c; r < n; ++r)
            {
                EXPECT_NEAR(vd(r, c), vp(r, c), 1e-13);
            }
        }

        // 交差共分散と対角成分が正方グラム行列と一致することを検証
        std::vector<double> cross(n * n, 0.0);
        std::vector<double> cross_scratch(n * n, 0.0);
        auto nested_cross = compiled.make_nested_buffers(n, n);
        ASSERT_TRUE(compiled
                .apply_cross_points(
                    x, x, cxxgpr::MatrixMut<double>(cross.data(), n, n, n),
                    cxxgpr::MatrixMut<double>(cross_scratch.data(), n, n, n), nested_cross
                )
                .has_value());
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = c; r < n; ++r)
            {
                EXPECT_NEAR(cross[(c * n) + r], vp(r, c), 1e-13);
            }
        }

        std::vector<double> diag(n, 0.0);
        ASSERT_TRUE(compiled.fill_diag(x, diag).has_value());
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(diag[i], vp(i, i), 1e-13);
        }
    }

    /// @brief `CompiledKernelTest.FloatZeroAllocAndNegativeControls` の動作・境界条件・契約を検証するテストケース。
    TEST(CompiledKernelTest, FloatZeroAllocAndNegativeControls)
    {
        constexpr std::size_t n = 5U;
        const std::array<float, n * 2U> x_raw{0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 0.1F, 0.4F, 0.9F, 0.2F, 0.7F};
        const cxxgpr::MatrixRef<float> x(x_raw.data(), n, 2U, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(2.0).value())
                * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(std::array<double, 2>{0.7, 1.3}).value())
            + cxxgpr::KernelSpec(cxxgpr::LinearKernel::create(0.5).value());
        const auto compiled = spec.compile<float>();

        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
        std::vector<float> out(rfp_len, 0.0F);
        std::vector<float> scratch(rfp_len, 0.0F);
        auto nested = compiled.make_rfp_nested_buffers(n);

        {
            const cxxgpr::test_support::NoAllocationScope scope;
            ASSERT_TRUE(compiled
                    .apply_points(
                        x, cxxgpr::RfpMut<float>(out.data(), n), cxxgpr::RfpMut<float>(scratch.data(), n), nested
                    )
                    .has_value());
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }

        // ARD カーネルの次元不一致
        const cxxgpr::MatrixRef<float> wrong_dim(x_raw.data(), n, 1U, n);
        EXPECT_EQ(
            compiled
                .apply_points(
                    wrong_dim, cxxgpr::RfpMut<float>(out.data(), n), cxxgpr::RfpMut<float>(scratch.data(), n), nested
                )
                .error()
                .code(),
            cxxgpr::GprErrorCode::DimensionMismatch
        );
    }

    /// @brief `CompiledKernelTest.DeepTreeEvaluatesWithinSmallStack` の動作・境界条件・契約を検証するテストケース。
    TEST(CompiledKernelTest, DeepTreeEvaluatesWithinSmallStack)
    {
        EXPECT_TRUE(
            cxxgpr::test_support::run_with_stack_size(
                cxxgpr::test_support::deep_model_stack_bytes(), []()
        {
            auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
            for (int i = 1; i < 64; ++i)
            {
                const auto leaf = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.9).value());
                spec = (i % 2 == 0) ? (std::move(spec) + leaf) : (std::move(spec) * leaf);
            }
            const auto compiled = spec.compile<double>();
            constexpr std::size_t n = 3U;
            const std::array<double, 6> x_raw{0.0, 0.5, 1.0, 0.2, 0.4, 0.8};
            const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
            std::vector<double> out(rfp_len, 0.0);
            std::vector<double> scratch(rfp_len, 0.0);
            auto nested = compiled.make_rfp_nested_buffers(n);
            ASSERT_TRUE(compiled
                    .apply_points(
                        cxxgpr::MatrixRef<double>(x_raw.data(), n, 2U, n), cxxgpr::RfpMut<double>(out.data(), n),
                        cxxgpr::RfpMut<double>(scratch.data(), n), nested
                    )
                    .has_value());
        }
            )
        );
    }

}  // namespace
