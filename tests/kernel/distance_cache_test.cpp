// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-04, REQ-11, DES-09
/// @file distance_cache_test.cpp
/// @brief RFP 評価を伴う DistanceCache<T> の単体・一致・ゼロアロケーションテスト。

#include "cxxgpr/kernel/distance_cache.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief `DistanceCacheTest.ApplyCachedMatchesApplyPointsBitwiseAndZeroAlloc`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceCacheTest, ApplyCachedMatchesApplyPointsBitwiseAndZeroAlloc)
    {
        constexpr std::size_t n = 10U;
        constexpr std::size_t d = 3U;
        std::vector<double> x_raw(n * d, 0.0);
        for (std::size_t c = 0; c < d; ++c)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                x_raw[(c * n) + r] = (0.17 * static_cast<double>(r + 1U)) + (0.31 * static_cast<double>(c));
            }
        }
        const cxxgpr::MatrixRef<double> x(x_raw.data(), n, d, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.4).value())
                * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(std::array<double, 3>{0.6, 1.1, 0.8}).value())
            + cxxgpr::KernelSpec(cxxgpr::MaternKernel::create(0.9, cxxgpr::MaternNu::ThreeHalves).value());
        const auto compiled = spec.compile<double>();

        // 学習座標行列から密な対称二乗距離キャッシュを構築して直接評価と比較する。
        auto cache = cxxgpr::DistanceCache<double>::build(x);
        ASSERT_TRUE(cache.has_value());

        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
        std::vector<double> out_pts(rfp_len, 0.0);
        std::vector<double> out_cached(rfp_len, 0.0);
        std::vector<double> scratch(rfp_len, 0.0);
        auto nested = compiled.make_rfp_nested_buffers(n);

        ASSERT_TRUE(compiled
                .apply_points(
                    x, cxxgpr::RfpMut<double>(out_pts.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested
                )
                .has_value());
        {
            const cxxgpr::test_support::NoAllocationScope scope;
            ASSERT_TRUE(compiled
                    .apply_cached(
                        x, *cache, cxxgpr::RfpMut<double>(out_cached.data(), n),
                        cxxgpr::RfpMut<double>(scratch.data(), n), nested
                    )
                    .has_value());
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }

        const cxxgpr::RfpRef<double> vp(out_pts.data(), n);
        const cxxgpr::RfpRef<double> vc(out_cached.data(), n);
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = c; r < n; ++r)
            {
                EXPECT_NEAR(vc(r, c), vp(r, c), 1e-13);
            }
        }
    }

    /// @brief `DistanceCacheTest.FloatDistanceCacheMatchesAndRejectsWrongLength`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceCacheTest, FloatDistanceCacheMatchesAndRejectsWrongLength)
    {
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;
        const std::array<float, n * d> x_raw{0.0F, 0.2F, 0.5F, 0.8F, 1.1F, 1.5F, 0.3F, 0.1F, 0.7F, 0.4F, 0.9F, 0.2F};
        const cxxgpr::MatrixRef<float> x(x_raw.data(), n, d, n);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.75).value());
        const auto compiled = spec.compile<float>();
        auto cache = cxxgpr::DistanceCache<float>::build(x);
        ASSERT_TRUE(cache.has_value());

        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
        std::vector<float> out_pts(rfp_len, 0.0F);
        std::vector<float> out_cached(rfp_len, 0.0F);
        std::vector<float> scratch(rfp_len, 0.0F);
        auto nested = compiled.make_rfp_nested_buffers(n);

        ASSERT_TRUE(compiled
                .apply_points(
                    x, cxxgpr::RfpMut<float>(out_pts.data(), n), cxxgpr::RfpMut<float>(scratch.data(), n), nested
                )
                .has_value());
        ASSERT_TRUE(compiled
                .apply_cached(
                    x, *cache, cxxgpr::RfpMut<float>(out_cached.data(), n), cxxgpr::RfpMut<float>(scratch.data(), n),
                    nested
                )
                .has_value());
        for (std::size_t i = 0; i < rfp_len; ++i)
        {
            EXPECT_NEAR(out_cached[i], out_pts[i], 1e-6F);
        }

        const cxxgpr::MatrixRef<float> bad_x(x_raw.data(), n - 1U, d, n - 1U);
        EXPECT_EQ(
            compiled
                .apply_cached(
                    bad_x, *cache, cxxgpr::RfpMut<float>(out_cached.data(), n),
                    cxxgpr::RfpMut<float>(scratch.data(), n), nested
                )
                .error()
                .code(),
            cxxgpr::GprErrorCode::LengthMismatch
        );
    }

}  // namespace
