// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-01, REQ-02, REQ-04, DES-07
/// @file leaves_test.cpp
/// @brief 10 種類の組込みカーネル葉、区間検証、および原子的パラメータ更新の単体テスト。
/// @details 10 種類のカーネル葉クラスの構築と既定正区間、非正／NaN パラメータ・不正区間・空 ARD ベクトルの拒否、
/// および対数パラメータの原子的取得／設定往復を検証する。
///

#include "cxxgpr/kernel/leaves.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief 10 種類の組込みカーネル葉の構築とパラメータ数を検証する。
    /// @details 等方性、ARD、Periodic、RationalQuadratic、Constant、Linear、White の各葉について
    /// 既定正境界、パラメータ数、長さスケール取得、Matern nu アクセサを確認する。
    TEST(KernelLeavesTest, ConstructsAllTenBuiltInLeavesWithDefaultPositiveBounds)
    {
        // 既定の正パラメータ区間を用いてすべての組込み葉ファミリを構築する。
        const auto rbf = cxxgpr::RbfKernel::create(1.5);
        const auto rbf_ard = cxxgpr::RbfArdKernel::create(std::array<double, 2>{1.0, 2.0});
        const auto matern = cxxgpr::MaternKernel::create(1.2, cxxgpr::MaternNu::ThreeHalves);
        const auto matern_ard =
            cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.8, 1.4}, cxxgpr::MaternNu::FiveHalves);
        const auto periodic = cxxgpr::PeriodicKernel::create(1.0, 2.5);
        const auto rq = cxxgpr::RationalQuadraticKernel::create(1.0, 1.5);
        const auto rq_ard = cxxgpr::RationalQuadraticArdKernel::create(std::array<double, 2>{1.0, 2.0}, 2.0);
        const auto constant = cxxgpr::ConstantKernel::create(3.0);
        const auto linear = cxxgpr::LinearKernel::create(0.5);
        const auto white = cxxgpr::WhiteKernel::create(0.01);

        ASSERT_TRUE(rbf.has_value());
        ASSERT_TRUE(rbf_ard.has_value());
        ASSERT_TRUE(matern.has_value());
        ASSERT_TRUE(matern_ard.has_value());
        ASSERT_TRUE(periodic.has_value());
        ASSERT_TRUE(rq.has_value());
        ASSERT_TRUE(rq_ard.has_value());
        ASSERT_TRUE(constant.has_value());
        ASSERT_TRUE(linear.has_value());
        ASSERT_TRUE(white.has_value());

        EXPECT_EQ(rbf->num_params(), 1U);
        EXPECT_EQ(rbf_ard->num_params(), 2U);
        EXPECT_EQ(matern->num_params(), 1U);
        EXPECT_EQ(matern_ard->num_params(), 2U);
        EXPECT_EQ(periodic->num_params(), 2U);
        EXPECT_EQ(rq->num_params(), 2U);
        EXPECT_EQ(rq_ard->num_params(), 3U);
        EXPECT_EQ(constant->num_params(), 1U);
        EXPECT_EQ(linear->num_params(), 1U);
        EXPECT_EQ(white->num_params(), 1U);

        EXPECT_EQ(rbf->interval(), cxxgpr::Interval::default_positive());
        EXPECT_DOUBLE_EQ(rbf->lengthscale(), 1.5);
        EXPECT_EQ(matern->nu(), cxxgpr::MaternNu::ThreeHalves);
        EXPECT_EQ(matern_ard->nu(), cxxgpr::MaternNu::FiveHalves);
    }

    /// @brief 葉コンストラクタが不正なスケール、区間、ARD スパンを拒否することを検証する負の対照テスト。
    /// @details ゼロ／負／NaN スカラーや非正境界に対する InvalidInterval、および
    /// 空の ARD 長さスケールスパンに対する EmptyInput を確認する。
    TEST(KernelLeavesTest, RejectsInvalidValuesIntervalsAndEmptyArd)
    {
        // 非正および非有限のスカラーハイパーパラメータを拒否する。
        EXPECT_EQ(cxxgpr::RbfKernel::create(0.0).error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        EXPECT_EQ(cxxgpr::RbfKernel::create(-1.0).error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        EXPECT_EQ(
            cxxgpr::RbfKernel::create(std::numeric_limits<double>::quiet_NaN()).error().code(),
            cxxgpr::GprErrorCode::InvalidInterval
        );

        const auto non_positive_iv = cxxgpr::Interval::create(-1.0, 5.0);
        ASSERT_TRUE(non_positive_iv.has_value());
        EXPECT_EQ(
            cxxgpr::ConstantKernel::create(1.0, *non_positive_iv).error().code(), cxxgpr::GprErrorCode::InvalidInterval
        );

        EXPECT_EQ(
            cxxgpr::RbfArdKernel::create(std::span<const double>{}).error().code(), cxxgpr::GprErrorCode::EmptyInput
        );
        EXPECT_EQ(
            cxxgpr::MaternArdKernel::create(std::span<const double>{}, cxxgpr::MaternNu::OneHalf).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
        EXPECT_EQ(
            cxxgpr::RationalQuadraticArdKernel::create(std::span<const double>{}, 1.0).error().code(),
            cxxgpr::GprErrorCode::EmptyInput
        );
    }

    /// @brief 対数パラメータの往復と部分的区間違反時の原子的ロールバックを検証する。
    /// @details RationalQuadraticArdKernel から対数パラメータを読み取り、第 3 パラメータの範囲外違反時に
    /// 最初の 2 つが不変に保たれることを表明し、有効な対数更新が正確に適用されることを確認する。
    TEST(KernelLeavesTest, SetParamsIsAtomicAndLogsRoundTrip)
    {
        auto rq_ard = cxxgpr::RationalQuadraticArdKernel::create(std::array<double, 2>{1.0, 2.0}, 1.5);
        ASSERT_TRUE(rq_ard.has_value());

        // 対数空間パラメータの直列化順序 [log(ls_0), log(ls_1), log(alpha)] を検証する。
        std::array<double, 3> theta{};
        ASSERT_TRUE(rq_ard->get_params(theta).has_value());
        EXPECT_DOUBLE_EQ(theta[0], std::log(1.0));
        EXPECT_DOUBLE_EQ(theta[1], std::log(2.0));
        EXPECT_DOUBLE_EQ(theta[2], std::log(1.5));

        // 第 3 パラメータが (1e-5, 1e5) の範囲外。最初の 2 つは未変更のまま残る必要がある。
        const std::array<double, 3> bad_theta{std::log(3.0), std::log(4.0), std::log(1e6)};
        const auto fail = rq_ard->set_params(bad_theta);
        ASSERT_FALSE(fail.has_value());
        EXPECT_EQ(fail.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        EXPECT_EQ(rq_ard->lengthscales(), (std::vector<double>{1.0, 2.0}));
        EXPECT_DOUBLE_EQ(rq_ard->alpha(), 1.5);

        const std::array<double, 3> good_theta{std::log(3.0), std::log(4.0), std::log(2.5)};
        ASSERT_TRUE(rq_ard->set_params(good_theta).has_value());
        EXPECT_NEAR(rq_ard->lengthscales()[0], 3.0, 1e-12);
        EXPECT_NEAR(rq_ard->lengthscales()[1], 4.0, 1e-12);
        EXPECT_NEAR(rq_ard->alpha(), 2.5, 1e-12);
    }

    /// @brief ARD 葉の set_params がスタック上限内外（d <= 256 および d > 256）の双方で
    /// ヒープ確保ゼロかつエラー時に完全ロールバックすることを検証する。
    TEST(KernelLeavesTest, ArdSetParamsZeroAllocationAndHighDimRollback)
    {
        for (const std::size_t d : {8U, 256U, 300U})
        {
            const std::vector<double> init_ls(d, 0.5);
            auto rbf_ard = cxxgpr::RbfArdKernel::create(init_ls);
            auto matern_ard = cxxgpr::MaternArdKernel::create(init_ls, cxxgpr::MaternNu::FiveHalves);
            auto rq_ard = cxxgpr::RationalQuadraticArdKernel::create(init_ls, 1.5);
            ASSERT_TRUE(rbf_ard.has_value());
            ASSERT_TRUE(matern_ard.has_value());
            ASSERT_TRUE(rq_ard.has_value());

            const std::vector<double> next_log(d, std::log(1.25));
            std::vector<double> next_rq_log(d + 1U, std::log(1.25));
            next_rq_log[d] = std::log(2.5);

            {
                const cxxgpr::test_support::NoAllocationScope audit;
                ASSERT_TRUE(rbf_ard->set_params(next_log).has_value());
                ASSERT_TRUE(matern_ard->set_params(next_log).has_value());
                ASSERT_TRUE(rq_ard->set_params(next_rq_log).has_value());
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }

            EXPECT_NEAR(rbf_ard->lengthscales().front(), 1.25, 1e-12);
            EXPECT_NEAR(rbf_ard->lengthscales().back(), 1.25, 1e-12);
            EXPECT_NEAR(rq_ard->alpha(), 2.5, 1e-12);

            std::vector<double> bad_tail = next_log;
            bad_tail.front() = std::log(3.0);
            bad_tail.back() = std::log(1e6);
            EXPECT_EQ(rbf_ard->set_params(bad_tail).error().code(), cxxgpr::GprErrorCode::InvalidInterval);
            EXPECT_NEAR(rbf_ard->lengthscales().front(), 1.25, 1e-12);
            EXPECT_NEAR(rbf_ard->lengthscales().back(), 1.25, 1e-12);

            std::vector<double> bad_rq_alpha(d + 1U, std::log(3.0));
            bad_rq_alpha[d] = std::log(1e6);
            EXPECT_EQ(rq_ard->set_params(bad_rq_alpha).error().code(), cxxgpr::GprErrorCode::InvalidInterval);
            EXPECT_NEAR(rq_ard->lengthscales().front(), 1.25, 1e-12);
            EXPECT_NEAR(rq_ard->alpha(), 2.5, 1e-12);
        }
    }

}  // namespace
