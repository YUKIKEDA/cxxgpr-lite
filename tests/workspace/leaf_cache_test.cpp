// SPDX-License-Identifier: Apache-2.0
/// @file leaf_cache_test.cpp
/// @brief Unit and property tests for RFP LeafCache incremental evaluation and OpenMP determinism.

#include "cxxgpr/workspace/workspace.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "allocation_audit.hpp"
#include "cxxgpr/core/checked.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

namespace
{

    struct DummyNormalOptimizer
    {
    };

    struct DummyFsaOptimizer
    {
        static constexpr bool uses_change_indices = true;
    };

    static_assert(!cxxgpr::optimizer_uses_change_indices_v<DummyNormalOptimizer>);
    static_assert(cxxgpr::optimizer_uses_change_indices_v<DummyFsaOptimizer>);

    TEST(LeafCacheTest, RequireChangeIndicesAndBitwiseChecksRejectInvalidSteps)
    {
        EXPECT_EQ(
            cxxgpr::require_change_indices(std::span<const std::size_t>{}, 3U).error().code(),
            cxxgpr::GprErrorCode::IndexOutOfRange
        );

        const std::array<std::size_t, 1> oob{3U};
        EXPECT_EQ(cxxgpr::require_change_indices(oob, 3U).error().code(), cxxgpr::GprErrorCode::IndexOutOfRange);

        const std::array<std::size_t, 2> dup{1U, 1U};
        EXPECT_EQ(cxxgpr::require_change_indices(dup, 3U).error().code(), cxxgpr::GprErrorCode::IndexOutOfRange);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value())
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.1).value());
        const auto compiled = spec.compile<double>();

        cxxgpr::LeafCache<double> cache;
        ASSERT_TRUE(cache.resize_rfp(compiled.num_leaves(), 3U).has_value());

        const std::array<std::size_t, 2> init_idx{0U, 1U};
        const std::array<double, 3> p0{0.0, -2.0, 0.5};
        ASSERT_TRUE(cache.prepare_step(p0, init_idx, compiled, 3U).has_value());
        ASSERT_TRUE(cache.record(p0).has_value());
        EXPECT_TRUE(cache.is_primed());

        const std::array<std::size_t, 1> only_0{0U};
        const std::array<double, 3> p_bad{0.2, -2.0 + 1e-12, 0.5};
        EXPECT_EQ(
            cache.prepare_step(p_bad, only_0, compiled, 3U).error().code(), cxxgpr::GprErrorCode::IndexOutOfRange
        );

        const std::array<std::size_t, 1> only_1{1U};
        const std::array<double, 3> p_neg_zero{-0.0, -1.5, 0.5};
        EXPECT_EQ(
            cache.prepare_step(p_neg_zero, only_1, compiled, 3U).error().code(), cxxgpr::GprErrorCode::IndexOutOfRange
        );

        const std::array<std::size_t, 1> only_2{2U};
        const std::array<double, 3> p_lik{0.0, -2.0, 0.9};
        ASSERT_TRUE(cache.prepare_step(p_lik, only_2, compiled, 3U).has_value());
        EXPECT_FALSE(cache.is_leaf_dirty(0U));
        EXPECT_FALSE(cache.is_leaf_dirty(1U));

        const std::array<double, 3> p_neg_zero_only0{-0.0, -2.0, 0.5};
        ASSERT_TRUE(cache.prepare_step(p_neg_zero_only0, only_0, compiled, 3U).has_value());
        EXPECT_TRUE(cache.is_leaf_dirty(0U));
        EXPECT_FALSE(cache.is_leaf_dirty(1U));
    }

    TEST(LeafCacheRfpTest, PrimeIncrementalAcceptRejectAndPoisonReuseZeroAlloc)
    {
        const cxxgpr::KernelSpec spec =
            (cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
                * cxxgpr::KernelSpec(
                    cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.7, 1.5}, cxxgpr::MaternNu::ThreeHalves)
                        .value()
                ))
            + cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.1).value());
        auto compiled = spec.compile<double>();
        const std::size_t total_params = compiled.num_params() + 1U;

        constexpr std::size_t d = 2U;
        for (std::size_t n : {std::size_t{7U}, std::size_t{8U}})
        {
            std::vector<double> x_buf(n * d, 0.0);
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t row = 0U; row < n; ++row)
                {
                    x_buf[(col * n) + row] = (0.2 * static_cast<double>(row + 1U)) + (0.1 * static_cast<double>(col));
                }
            }
            const cxxgpr::MatrixRef<double> x(x_buf.data(), n, d, n);
            const std::size_t rfp_n = cxxgpr::rfp_size(n);

            cxxgpr::LeafCache<double> cache;
            ASSERT_TRUE(cache.resize_rfp(compiled.num_leaves(), n, compiled.ard_dims_per_leaf()).has_value());
            auto nested = compiled.make_rfp_nested_buffers(n);

            std::vector<double> p0{std::log(1.2), std::log(0.7), std::log(1.5), std::log(1.1), std::log(0.1)};
            ASSERT_TRUE(compiled.set_params(std::span<const double>(p0.data(), compiled.num_params())).has_value());

            std::vector<double> out_rfp(rfp_n, 0.0);
            std::vector<double> scr_rfp(rfp_n, 0.0);
            ASSERT_TRUE(cache
                    .prime(
                        compiled, x, nullptr, p0, cxxgpr::RfpMut<double>(out_rfp.data(), n),
                        cxxgpr::RfpMut<double>(scr_rfp.data(), n), nested
                    )
                    .has_value());

            std::vector<double> p1 = p0;
            p1[2] = std::log(2.2);
            ASSERT_TRUE(compiled.set_params(std::span<const double>(p1.data(), compiled.num_params())).has_value());
            const std::array<std::size_t, 1> chg1{2U};
            {
                const cxxgpr::test_support::NoAllocationScope audit;
                ASSERT_TRUE(cache
                        .evaluate_incremental(
                            compiled, x, nullptr, p1, chg1, total_params, cxxgpr::RfpMut<double>(out_rfp.data(), n),
                            cxxgpr::RfpMut<double>(scr_rfp.data(), n), nested, false
                        )
                        .has_value());
                ASSERT_TRUE(cache.commit_candidate(true, compiled, x, nullptr).has_value());
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }

            std::vector<double> ref_rfp(rfp_n, 0.0);
            ASSERT_TRUE(compiled
                    .apply_points(
                        x, cxxgpr::RfpMut<double>(ref_rfp.data(), n), cxxgpr::RfpMut<double>(scr_rfp.data(), n), nested
                    )
                    .has_value());
            for (std::size_t i = 0U; i < rfp_n; ++i)
            {
                EXPECT_NEAR(out_rfp[i], ref_rfp[i], 1e-13);
            }

            // Reject trial mutation on leaf 2 and then revert back to p1.
            std::vector<double> p2 = p1;
            p2[3] = std::log(1.9);
            ASSERT_TRUE(compiled.set_params(std::span<const double>(p2.data(), compiled.num_params())).has_value());
            const std::array<std::size_t, 1> chg2{3U};
            ASSERT_TRUE(cache
                    .evaluate_incremental(
                        compiled, x, nullptr, p2, chg2, total_params, cxxgpr::RfpMut<double>(out_rfp.data(), n),
                        cxxgpr::RfpMut<double>(scr_rfp.data(), n), nested, false
                    )
                    .has_value());
            ASSERT_TRUE(cache.commit_candidate(false, compiled, x, nullptr).has_value());

            ASSERT_TRUE(compiled.set_params(std::span<const double>(p1.data(), compiled.num_params())).has_value());
            ASSERT_TRUE(cache
                    .evaluate_incremental(
                        compiled, x, nullptr, p1, chg2, total_params, cxxgpr::RfpMut<double>(out_rfp.data(), n),
                        cxxgpr::RfpMut<double>(scr_rfp.data(), n), nested, true
                    )
                    .has_value());
            for (std::size_t i = 0U; i < rfp_n; ++i)
            {
                EXPECT_NEAR(out_rfp[i], ref_rfp[i], 1e-13);
            }

            // Poison clean leaf 0 and update only likelihood parameter to prove clean leaves are reused.
            cache.leaf_gram_rfp_mut(0U)(0, 0) = 99.0;
            std::vector<double> p_lik = p1;
            p_lik.back() = std::log(0.2);
            const std::array<std::size_t, 1> lik_only{total_params - 1U};
            {
                const cxxgpr::test_support::NoAllocationScope audit;
                ASSERT_TRUE(cache
                        .evaluate_incremental(
                            compiled, x, nullptr, p_lik, lik_only, total_params,
                            cxxgpr::RfpMut<double>(out_rfp.data(), n), cxxgpr::RfpMut<double>(scr_rfp.data(), n),
                            nested, true
                        )
                        .has_value());
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
            const cxxgpr::RfpRef<double> out_view(out_rfp.data(), n);
            EXPECT_GT(out_view(0, 0), 50.0);
        }
    }

    TEST(LeafCacheRfpTest, OpenMpColumnParallelEvaluationIsBitwiseDeterministic)
    {
        constexpr std::size_t n = 72U;
        constexpr std::size_t d = 3U;
        std::vector<double> x_data(n * d);
        for (std::size_t col = 0; col < d; ++col)
        {
            for (std::size_t row = 0; row < n; ++row)
            {
                x_data[(col * n) + row] = (0.15 * static_cast<double>(row)) - (0.3 * static_cast<double>(col));
            }
        }
        const cxxgpr::MatrixRef<double> x(x_data.data(), n, d, n);

        const auto spec =
            (cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.2).value())
                * cxxgpr::KernelSpec(
                    cxxgpr::MaternArdKernel::create(std::array<double, 3>{0.8, 1.3, 1.7}, cxxgpr::MaternNu::FiveHalves)
                        .value()
                ))
            + cxxgpr::KernelSpec(cxxgpr::PeriodicKernel::create(0.9, 2.5).value());
        const auto compiled = spec.compile<double>();
        const std::size_t rfp_n = cxxgpr::rfp_size(n);

        auto run_all = [&](int threads)
        {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#else
            (void)threads;
#endif
            auto dcache = cxxgpr::DistanceCache<double>::build(
                x, compiled.reads_distances(), compiled.needs_ard_sq_diff(), cxxgpr::DistanceCachePolicy::Cached
            );
            EXPECT_TRUE(dcache.has_value());

            std::vector<double> k_pts(rfp_n, 0.0);
            std::vector<double> k_cached(rfp_n, 0.0);
            std::vector<double> k_cross(n * n, 0.0);
            std::vector<double> sc_rfp(rfp_n, 0.0);
            std::vector<double> sc_cross(n * n, 0.0);
            auto nested_rfp = compiled.make_rfp_nested_buffers(n);
            auto nested_cross = compiled.make_nested_buffers(n, n);

            EXPECT_TRUE(compiled
                    .apply_points(
                        x, cxxgpr::RfpMut<double>(k_pts.data(), n), cxxgpr::RfpMut<double>(sc_rfp.data(), n), nested_rfp
                    )
                    .has_value());
            EXPECT_TRUE(compiled
                    .apply_cached(
                        x, *dcache, cxxgpr::RfpMut<double>(k_cached.data(), n), cxxgpr::RfpMut<double>(sc_rfp.data(), n),
                        nested_rfp
                    )
                    .has_value());
            EXPECT_TRUE(compiled
                    .apply_cross_points(
                        x, x, cxxgpr::MatrixMut<double>(k_cross.data(), n, n, n),
                        cxxgpr::MatrixMut<double>(sc_cross.data(), n, n, n), nested_cross
                    )
                    .has_value());

            std::vector<double> combined;
            combined.insert(combined.end(), k_pts.begin(), k_pts.end());
            combined.insert(combined.end(), k_cached.begin(), k_cached.end());
            combined.insert(combined.end(), k_cross.begin(), k_cross.end());
            return combined;
        };

#ifdef _OPENMP
        const int saved_threads = omp_get_max_threads();
#endif
        const auto r1 = run_all(1);
        const auto r4 = run_all(4);
#ifdef _OPENMP
        omp_set_num_threads(saved_threads);
#endif

        ASSERT_EQ(r1.size(), r4.size());
        for (std::size_t idx = 0; idx < r1.size(); ++idx)
        {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(r1[idx]), std::bit_cast<std::uint64_t>(r4[idx])) << "idx=" << idx;
        }
    }

    TEST(LeafCacheRfpTest, HighDimIncrementalArdZeroAllocMatchesFull)
    {
        for (const std::size_t d : {std::size_t{65U}, std::size_t{257U}})
        {
            constexpr std::size_t n = 6U;
            const std::size_t rfp_n = cxxgpr::rfp_size(n);
            std::vector<double> x_data(n * d);
            for (std::size_t idx = 0U; idx < x_data.size(); ++idx)
            {
                x_data[idx] = 0.05 * static_cast<double>(idx % 17U);
            }
            const cxxgpr::MatrixRef<double> x(x_data.data(), n, d, n);
            const std::vector<double> ell(d, 1.5);
            const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(ell).value());
            auto compiled = spec.compile<double>();

            const std::size_t total_params = d + 1U;
            std::vector<double> theta(total_params, std::log(1.5));
            theta.back() = -1.0;

            cxxgpr::LeafCache<double> lcache;
            ASSERT_TRUE(lcache.resize_rfp(compiled.num_leaves(), n, compiled.ard_dims_per_leaf()).has_value());
            std::vector<double> out_inc(rfp_n, 0.0);
            std::vector<double> out_ref(rfp_n, 0.0);
            std::vector<double> scratch(rfp_n, 0.0);
            auto nested = compiled.make_rfp_nested_buffers(n);

            ASSERT_TRUE(lcache
                    .prime(
                        compiled, x, nullptr, theta, cxxgpr::RfpMut<double>(out_inc.data(), n),
                        cxxgpr::RfpMut<double>(scratch.data(), n), nested
                    )
                    .has_value());

            theta[0] = std::log(1.7);
            ASSERT_TRUE(compiled.set_params(std::span<const double>(theta.data(), d)).has_value());
            const std::array<std::size_t, 1> only_0{0U};
            {
                const cxxgpr::test_support::NoAllocationScope audit;
                ASSERT_TRUE(lcache
                        .evaluate_incremental(
                            compiled, x, nullptr, theta, only_0, total_params,
                            cxxgpr::RfpMut<double>(out_inc.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n),
                            nested
                        )
                        .has_value());
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
            ASSERT_TRUE(compiled
                    .apply_points(
                        x, cxxgpr::RfpMut<double>(out_ref.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested
                    )
                    .has_value());
            for (std::size_t i = 0U; i < rfp_n; ++i)
            {
                EXPECT_NEAR(out_inc[i], out_ref[i], 1e-13);
            }
        }
    }

}  // namespace
