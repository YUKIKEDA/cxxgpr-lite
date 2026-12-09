// SPDX-License-Identifier: Apache-2.0
/// @file distance_test.cpp
/// @brief Unit, parity, zero-allocation, and negative tests for RFP-only CompiledDistanceKernel<T>.

#include "cxxgpr/kernel/distance.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

#include "allocation_audit.hpp"
#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/kernel/spec.hpp"
#include "small_stack.hpp"

namespace
{

    [[nodiscard]] std::vector<double> make_sq_dist(cxxgpr::MatrixRef<double> x)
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

    [[nodiscard]] std::vector<double> make_dim_sq_diff(cxxgpr::MatrixRef<double> x, std::size_t dim)
    {
        const std::size_t n = x.rows();
        std::vector<double> out(n * n, 0.0);
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                const double diff = x(r, dim) - x(c, dim);
                out[(c * n) + r] = diff * diff;
            }
        }
        return out;
    }

    TEST(DistanceKernelTest, ScalarAndArdDistanceKernelMatchesCoordinateKernelRfp)
    {
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;
        const std::array<double, n * d> x_raw{
            0.0, 0.4, 0.8, 1.2, 1.6, 2.0,
            0.1, 0.9, 0.3, 0.7, 1.1, 0.5,
        };
        const cxxgpr::MatrixRef<double> x(x_raw.data(), n, d, n);
        const auto d2 = make_sq_dist(x);
        const auto d2_0 = make_dim_sq_diff(x, 0U);
        const auto d2_1 = make_dim_sq_diff(x, 1U);

        cxxgpr::ScalarDistance sdist;
        auto adist = cxxgpr::ArdDistance::create(d).value();
        const auto dk = sdist.rbf(cxxgpr::RbfKernel::create(0.9).value())
                * adist.matern_ard(cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.7, 1.2}, cxxgpr::MaternNu::ThreeHalves).value()).value()
            + cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(0.4).value());
        const auto coord_spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.9).value())
                * cxxgpr::KernelSpec(cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.7, 1.2}, cxxgpr::MaternNu::ThreeHalves).value())
            + cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(0.4).value());

        const auto dist_comp = dk.compile<double>();
        const auto coord_comp = coord_spec.compile<double>();

        cxxgpr::DistanceSource src;
        src.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
        const std::array<cxxgpr::MatrixRef<double>, 2> ard_refs{
            cxxgpr::MatrixRef<double>(d2_0.data(), n, n, n),
            cxxgpr::MatrixRef<double>(d2_1.data(), n, n, n),
        };
        src.bind_ard(adist.slot(), ard_refs);

        auto store = dist_comp.prepare_square(src);
        ASSERT_TRUE(store.has_value());

        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
        std::vector<double> out_d(rfp_len, 0.0);
        std::vector<double> out_c(rfp_len, 0.0);
        std::vector<double> scratch(rfp_len, 0.0);
        auto nested_d = dist_comp.make_rfp_nested_buffers(n);
        auto nested_c = coord_comp.make_rfp_nested_buffers(n);

        ASSERT_TRUE(
            dist_comp.apply(*store, std::nullopt, cxxgpr::RfpMut<double>(out_d.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested_d)
                .has_value()
        );
        ASSERT_TRUE(
            coord_comp.apply_points(x, cxxgpr::RfpMut<double>(out_c.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested_c)
                .has_value()
        );

        const cxxgpr::RfpRef<double> vd(out_d.data(), n);
        const cxxgpr::RfpRef<double> vc(out_c.data(), n);
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = c; r < n; ++r)
            {
                EXPECT_NEAR(vd(r, c), vc(r, c), 1e-13);
            }
        }

        // Zero-allocation evaluation after prepare_square
        {
            const cxxgpr::test_support::NoAllocationScope scope;
            ASSERT_TRUE(
                dist_comp.apply(*store, std::nullopt, cxxgpr::RfpMut<double>(out_d.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested_d)
                    .has_value()
            );
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }
    }

    TEST(DistanceKernelTest, WithPointsAndDeepTreeStackSafety)
    {
        EXPECT_TRUE(cxxgpr::test_support::run_with_stack_size(
            cxxgpr::test_support::deep_model_stack_bytes(), []()
        {
            const cxxgpr::ScalarDistance slot;
            auto tree = slot.rbf(cxxgpr::RbfKernel::create(1.1).value()).with_points();
            for (int depth = 1; depth < 64; ++depth)
            {
                const auto leaf = slot.rbf(cxxgpr::RbfKernel::create(0.9).value()).with_points();
                tree = (depth % 2 == 0) ? (std::move(tree) + leaf) : (std::move(tree) * leaf);
            }
            const auto compiled = tree.compile<double>();
            EXPECT_EQ(compiled.num_params(), 64U);
            constexpr std::size_t n = 3U;
            const std::array<double, 6> x_raw{0.0, 0.5, 1.0, 0.2, 0.4, 0.8};
            const cxxgpr::MatrixRef<double> x(x_raw.data(), n, 2U, n);
            const auto d2 = make_sq_dist(x);
            cxxgpr::DistanceSource src;
            src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
            auto store = compiled.prepare_square(src);
            ASSERT_TRUE(store.has_value());
            const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
            std::vector<double> out(rfp_len, 0.0);
            std::vector<double> scratch(rfp_len, 0.0);
            auto nested = compiled.make_rfp_nested_buffers(n);
            ASSERT_TRUE(
                compiled.apply(*store, x, cxxgpr::RfpMut<double>(out.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested)
                    .has_value()
            );
        }));
    }

}  // namespace
