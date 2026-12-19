// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-05, DES-10
/// @file distance_test.cpp
/// @brief RFP 専用 CompiledDistanceKernel<T> の単体・一致・ゼロアロケーション・負の対照テスト。

#include "cxxgpr/kernel/distance.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

#include "allocation_audit.hpp"
#include "small_stack.hpp"

namespace
{

    /// @brief `make_sq_dist` を実行する。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @return `make_sq_dist` の計算結果。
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

    /// @brief `make_dim_sq_diff` を実行する。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[in] dim `dim` パラメータ。
    /// @return `make_dim_sq_diff` の計算結果。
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

    /// @brief `DistanceKernelTest.ScalarAndArdDistanceKernelMatchesCoordinateKernelRfp`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceKernelTest, ScalarAndArdDistanceKernelMatchesCoordinateKernelRfp)
    {
        constexpr std::size_t n = 6U;
        constexpr std::size_t d = 2U;
        const std::array<double, n * d> x_raw{
            0.0,
            0.4,
            0.8,
            1.2,
            1.6,
            2.0,
            0.1,
            0.9,
            0.3,
            0.7,
            1.1,
            0.5,
        };
        const cxxgpr::MatrixRef<double> x(x_raw.data(), n, d, n);
        const auto d2 = make_sq_dist(x);
        const auto d2_0 = make_dim_sq_diff(x, 0U);
        const auto d2_1 = make_dim_sq_diff(x, 1U);

        cxxgpr::ScalarDistance sdist;
        auto adist = cxxgpr::ArdDistance::create(d).value();
        const auto dk = sdist.rbf(cxxgpr::RbfKernel::create(0.9).value())
                * adist
                      .matern_ard(
                          cxxgpr::MaternArdKernel::create(
                              std::array<double, 2>{0.7, 1.2}, cxxgpr::MaternNu::ThreeHalves
                          )
                              .value()
                      )
                      .value()
            + cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(0.4).value());
        const auto coord_spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.9).value())
                * cxxgpr::KernelSpec(
                    cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.7, 1.2}, cxxgpr::MaternNu::ThreeHalves)
                        .value()
                )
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

        ASSERT_TRUE(dist_comp
                .apply(
                    *store, std::nullopt, cxxgpr::RfpMut<double>(out_d.data(), n),
                    cxxgpr::RfpMut<double>(scratch.data(), n), nested_d
                )
                .has_value());
        ASSERT_TRUE(coord_comp
                .apply_points(
                    x, cxxgpr::RfpMut<double>(out_c.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n), nested_c
                )
                .has_value());

        const cxxgpr::RfpRef<double> vd(out_d.data(), n);
        const cxxgpr::RfpRef<double> vc(out_c.data(), n);
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t r = c; r < n; ++r)
            {
                EXPECT_NEAR(vd(r, c), vc(r, c), 1e-13);
            }
        }

        // prepare_square 後のゼロアロケーション評価
        {
            const cxxgpr::test_support::NoAllocationScope scope;
            ASSERT_TRUE(dist_comp
                    .apply(
                        *store, std::nullopt, cxxgpr::RfpMut<double>(out_d.data(), n),
                        cxxgpr::RfpMut<double>(scratch.data(), n), nested_d
                    )
                    .has_value());
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }
    }

    /// @brief `DistanceKernelTest.WithPointsAndDeepTreeStackSafety` の動作・境界条件・契約を検証するテストケース。
    TEST(DistanceKernelTest, WithPointsAndDeepTreeStackSafety)
    {
        EXPECT_TRUE(
            cxxgpr::test_support::run_with_stack_size(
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
            ASSERT_TRUE(compiled
                    .apply(
                        *store, x, cxxgpr::RfpMut<double>(out.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n),
                        nested
                    )
                    .has_value());
        }
            )
        );
    }

    /// @brief 高次元・大サイズ（奇数/偶数 n > 256, d = 37）で L1 タイル化・4 次元融合 SIMD・RFP
    /// 距離ストアの一致を検証する。
    TEST(DistanceKernelTest, HighDimOddEvenRfpAndCrossMatchReference)
    {
        constexpr std::size_t d = 37U;  // 4 次元アンロール (9 回) + 端数 1 次元
        std::vector<double> ls(d);
        for (std::size_t dim = 0U; dim < d; ++dim)
        {
            ls[dim] = 0.7 + (0.05 * static_cast<double>(dim % 11U));
        }

        for (const std::size_t n : {std::size_t{265U}, std::size_t{266U}})
        {
            std::vector<double> x_raw(n * d);
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                for (std::size_t i = 0U; i < n; ++i)
                {
                    x_raw[(dim * n) + i] = (0.03 * static_cast<double>(((i * 7U) + (dim * 13U)) % 53U)) - 0.8;
                }
            }
            const cxxgpr::MatrixRef<double> x(x_raw.data(), n, d, n);
            const auto d2 = make_sq_dist(x);
            std::vector<std::vector<double>> d2_dims(d);
            std::vector<cxxgpr::MatrixRef<double>> ard_refs;
            ard_refs.reserve(d);
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                d2_dims[dim] = make_dim_sq_diff(x, dim);
                ard_refs.emplace_back(d2_dims[dim].data(), n, n, n);
            }

            const cxxgpr::ScalarDistance sdist;
            const auto adist = cxxgpr::ArdDistance::create(d).value();
            const auto dk = sdist.rbf(cxxgpr::RbfKernel::create(1.3).value())
                + adist.rbf_ard(cxxgpr::RbfArdKernel::create(ls).value()).value();
            const auto coord_spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.3).value())
                + cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(ls).value())
                + cxxgpr::KernelSpec(cxxgpr::LinearKernel::create(0.25).value());

            const auto dist_comp = dk.compile<double>();
            const auto coord_no_lin =
                (cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.3).value())
                    + cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(ls).value()))
                    .compile<double>();
            const auto coord_full = coord_spec.compile<double>();

            cxxgpr::DistanceSource src_dist;
            src_dist.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
            src_dist.bind_ard(adist.slot(), ard_refs);
            const auto store = dist_comp.prepare_square(src_dist);
            ASSERT_TRUE(store.has_value());

            const auto dcache = cxxgpr::DistanceCache<double>::build(x);
            ASSERT_TRUE(dcache.has_value());

            const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
            std::vector<double> out_dist(rfp_len, 0.0);
            std::vector<double> out_pts(rfp_len, 0.0);
            std::vector<double> out_cached(rfp_len, 0.0);
            std::vector<double> out_lin(rfp_len, 0.0);
            std::vector<double> scratch(rfp_len, 0.0);
            auto nested_d = dist_comp.make_rfp_nested_buffers(n);
            auto nested_c = coord_no_lin.make_rfp_nested_buffers(n);
            auto nested_f = coord_full.make_rfp_nested_buffers(n);

            ASSERT_TRUE(dist_comp
                    .apply(
                        *store, std::nullopt, cxxgpr::RfpMut<double>(out_dist.data(), n),
                        cxxgpr::RfpMut<double>(scratch.data(), n), nested_d
                    )
                    .has_value());
            ASSERT_TRUE(coord_no_lin
                    .apply_points(
                        x, cxxgpr::RfpMut<double>(out_pts.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n),
                        nested_c
                    )
                    .has_value());
            ASSERT_TRUE(coord_no_lin
                    .apply_cached(
                        x, *dcache, cxxgpr::RfpMut<double>(out_cached.data(), n),
                        cxxgpr::RfpMut<double>(scratch.data(), n), nested_c
                    )
                    .has_value());
            ASSERT_TRUE(coord_full
                    .apply_points(
                        x, cxxgpr::RfpMut<double>(out_lin.data(), n), cxxgpr::RfpMut<double>(scratch.data(), n),
                        nested_f
                    )
                    .has_value());

            // RFP 全要素が 距離ストア / 座標直接 / DistanceCache で一致することを確認
            for (std::size_t i = 0U; i < rfp_len; ++i)
            {
                EXPECT_NEAR(out_dist[i], out_pts[i], 1e-11);
                EXPECT_NEAR(out_cached[i], out_pts[i], 1e-11);
            }

            // 代表サンプル点（タイル境界・転置境界含む）で LinearKernel 含む厳密参照値と一致確認
            const cxxgpr::RfpRef<double> vf(out_lin.data(), n);
            for (const std::size_t c :
                {std::size_t{0U}, std::size_t{131U}, std::size_t{132U}, std::size_t{255U}, std::size_t{256U}, n - 1U})
            {
                for (const std::size_t r : {c, std::min(c + 1U, n - 1U), std::max(c, std::size_t{256U}), n - 1U})
                {
                    double sq = 0.0;
                    double s2 = 0.0;
                    double dot = 0.0;
                    for (std::size_t dim = 0U; dim < d; ++dim)
                    {
                        const double xr = x(r, dim);
                        const double xc = x(c, dim);
                        const double diff = xr - xc;
                        sq += diff * diff;
                        s2 += (diff * diff) / (ls[dim] * ls[dim]);
                        dot += xr * xc;
                    }
                    const double ref = std::exp(-0.5 * sq / (1.3 * 1.3)) + std::exp(-0.5 * s2) + (0.25 * dot);
                    EXPECT_NEAR(vf(r, c), ref, 1e-11);
                }
            }

            // バッチクロス評価（n2 = 12, d = 37, n1 > 256）の L1 ブロック化経路も厳密参照値と一致確認
            constexpr std::size_t m = 12U;
            std::vector<double> q_raw(m * d);
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                for (std::size_t j = 0U; j < m; ++j)
                {
                    q_raw[(dim * m) + j] = (0.04 * static_cast<double>(((j * 11U) + (dim * 5U)) % 41U)) - 0.7;
                }
            }
            const cxxgpr::MatrixRef<double> q(q_raw.data(), m, d, m);
            std::vector<double> cross_out(n * m, 0.0);
            std::vector<double> cross_scratch(n * m, 0.0);
            auto nested_cross = coord_full.make_nested_buffers(n, m);
            ASSERT_TRUE(coord_full
                    .apply_cross_points(
                        x, q, cxxgpr::MatrixMut<double>(cross_out.data(), n, m, n),
                        cxxgpr::MatrixMut<double>(cross_scratch.data(), n, m, n), nested_cross
                    )
                    .has_value());

            // 距離行列渡し ARD クロス予測も検証
            std::vector<double> cross_d2(n * m, 0.0);
            std::vector<std::vector<double>> cross_ard_dims(d, std::vector<double>(n * m, 0.0));
            std::vector<cxxgpr::MatrixRef<double>> cross_ard_refs;
            cross_ard_refs.reserve(d);
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                for (std::size_t j = 0U; j < m; ++j)
                {
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        const double diff = x(i, dim) - q(j, dim);
                        const double v = diff * diff;
                        cross_ard_dims[dim][(j * n) + i] = v;
                        cross_d2[(j * n) + i] += v;
                    }
                }
                cross_ard_refs.emplace_back(cross_ard_dims[dim].data(), n, m, n);
            }
            cxxgpr::DistanceSource cross_src;
            cross_src.bind_scalar(sdist.slot(), cxxgpr::MatrixRef<double>(cross_d2.data(), n, m, n));
            cross_src.bind_ard(adist.slot(), cross_ard_refs);
            const auto cross_store = dist_comp.prepare_cross(cross_src);
            ASSERT_TRUE(cross_store.has_value());
            std::vector<double> cross_dist_out(n * m, 0.0);
            auto nested_dcross = dist_comp.make_nested_buffers(n, m);
            ASSERT_TRUE(dist_comp
                    .apply_cross(
                        *cross_store, std::nullopt, std::nullopt,
                        cxxgpr::MatrixMut<double>(cross_dist_out.data(), n, m, n),
                        cxxgpr::MatrixMut<double>(cross_scratch.data(), n, m, n), nested_dcross
                    )
                    .has_value());

            const cxxgpr::MatrixRef<double> vc(cross_out.data(), n, m, n);
            const cxxgpr::MatrixRef<double> vdc(cross_dist_out.data(), n, m, n);
            for (const std::size_t j : {std::size_t{0U}, std::size_t{5U}, m - 1U})
            {
                for (const std::size_t i : {std::size_t{0U}, std::size_t{255U}, std::size_t{256U}, n - 1U})
                {
                    double sq = 0.0;
                    double s2 = 0.0;
                    double dot = 0.0;
                    for (std::size_t dim = 0U; dim < d; ++dim)
                    {
                        const double xi = x(i, dim);
                        const double qj = q(j, dim);
                        const double diff = xi - qj;
                        sq += diff * diff;
                        s2 += (diff * diff) / (ls[dim] * ls[dim]);
                        dot += xi * qj;
                    }
                    const double ref_dist = std::exp(-0.5 * sq / (1.3 * 1.3)) + std::exp(-0.5 * s2);
                    EXPECT_NEAR(vdc(i, j), ref_dist, 1e-11);
                    EXPECT_NEAR(vc(i, j), ref_dist + (0.25 * dot), 1e-11);
                }
            }
        }
    }

}  // namespace
