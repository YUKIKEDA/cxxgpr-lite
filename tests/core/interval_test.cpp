// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-02, DES-01, DES-02, DES-04
/// @file interval_test.cpp
/// @brief 開区間 Interval 境界と BoundedParam ハイパーパラメータラッパーの単体テスト。
/// @details 既定の正の境界、厳密な開区間包含判定、退化・反転・非正・非有限境界のファクトリ拒否、
/// および BoundedParam の対数空間更新を検証する。

#include "cxxgpr/core/interval.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace
{

    /// @brief Interval::default_positive() が (1e-5, 1e5) と開端点規則に一致することを検証する。
    /// @details lo/hi での厳密な端点除外を確認し、範囲外および非有限入力を拒否する。
    TEST(IntervalTest, DefaultPositiveMatchesSpecification)
    {
        const auto iv = cxxgpr::Interval::default_positive();
        EXPECT_DOUBLE_EQ(iv.lo(), 1e-5);
        EXPECT_DOUBLE_EQ(iv.hi(), 1e5);
        EXPECT_NEAR(iv.width(), 1e5 - 1e-5, 1e-10);

        // 開区間 (1e-5, 1e5) は内点を含み、端点と非有限値を除外する。
        EXPECT_TRUE(iv.contains(1.0));
        EXPECT_FALSE(iv.contains(iv.lo()));
        EXPECT_FALSE(iv.contains(iv.hi()));
        EXPECT_FALSE(iv.contains(1e-6));
        EXPECT_FALSE(iv.contains(1e6));
        EXPECT_FALSE(iv.contains(std::numeric_limits<double>::quiet_NaN()));
        EXPECT_FALSE(iv.contains(std::numeric_limits<double>::infinity()));
        EXPECT_FALSE(iv.contains(-std::numeric_limits<double>::infinity()));
    }

    /// @brief Interval::create() が一般の開区間を受理し不正な境界を拒否することを検証する。
    /// @details 負の下限を許容しつつ、反転（lo > hi）、退化（lo == hi）、
    /// NaN、Inf 境界を IntervalErrorKind::InvalidBounds で拒否する。
    TEST(IntervalTest, CreateAcceptsValidOpenIntervalsAndRejectsInvalidBounds)
    {
        const auto negative_lo = cxxgpr::Interval::create(-2.0, 3.0);
        ASSERT_TRUE(negative_lo.has_value());
        EXPECT_DOUBLE_EQ(negative_lo->lo(), -2.0);
        EXPECT_DOUBLE_EQ(negative_lo->hi(), 3.0);
        EXPECT_TRUE(negative_lo->contains(0.0));
        EXPECT_FALSE(negative_lo->contains(-2.0));
        EXPECT_FALSE(negative_lo->contains(3.0));

        // 負の対照: 反転境界は InvalidBounds として正確な lo/hi メタデータを記録する。
        const auto inverted = cxxgpr::Interval::create(1.0, 0.0);
        ASSERT_FALSE(inverted.has_value());
        EXPECT_EQ(inverted.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        EXPECT_EQ(inverted.error().interval_error_kind(), cxxgpr::IntervalErrorKind::InvalidBounds);
        EXPECT_EQ(inverted.error().interval_lo(), 1.0);
        EXPECT_EQ(inverted.error().interval_hi(), 0.0);

        // 負の対照: 幅ゼロ、NaN、無限大の区間は無効である。
        const auto degenerate = cxxgpr::Interval::create(1.0, 1.0);
        ASSERT_FALSE(degenerate.has_value());
        EXPECT_EQ(degenerate.error().code(), cxxgpr::GprErrorCode::InvalidInterval);

        const auto nan_lo = cxxgpr::Interval::create(std::numeric_limits<double>::quiet_NaN(), 1.0);
        ASSERT_FALSE(nan_lo.has_value());
        EXPECT_EQ(nan_lo.error().code(), cxxgpr::GprErrorCode::InvalidInterval);

        const auto inf_hi = cxxgpr::Interval::create(0.0, std::numeric_limits<double>::infinity());
        ASSERT_FALSE(inf_hi.has_value());
        EXPECT_EQ(inf_hi.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
    }

    /// @brief Interval::positive() が厳密に正の下限（lo > 0）を要求することを検証する。
    /// @details 正の有限区間を受理し、+0.0、-0.0、負の lo、および lo > hi を拒否する。
    TEST(IntervalTest, PositiveRequiresStrictlyPositiveLowerBound)
    {
        const auto valid = cxxgpr::Interval::positive(1e-3, 10.0);
        ASSERT_TRUE(valid.has_value());
        EXPECT_DOUBLE_EQ(valid->lo(), 1e-3);
        EXPECT_DOUBLE_EQ(valid->hi(), 10.0);

        // ゼロ（-0.0 を含む）および負の下限は厳密な正値性に違反する。
        for (const double bad_lo : {0.0, -0.0, -1e-6, -1.0})
        {
            const auto err = cxxgpr::Interval::positive(bad_lo, 1.0);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
            EXPECT_EQ(err.error().interval_error_kind(), cxxgpr::IntervalErrorKind::InvalidBounds);
        }

        const auto inverted = cxxgpr::Interval::positive(5.0, 2.0);
        ASSERT_FALSE(inverted.has_value());
        EXPECT_EQ(inverted.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
    }

    /// @brief BoundedParam が構築時および更新時に開区間包含を強制することを検証する。
    /// @details ln() による自然対数変換、with_value() / with_interval() による不変な値・区間更新、
    /// および境界・NaN 違反時の OutOfRange 診断を確認する。
    TEST(BoundedParamTest, EnforcesOpenIntervalOnCreationAndUpdates)
    {
        const auto iv = cxxgpr::Interval::create(1.0, 3.0);
        ASSERT_TRUE(iv.has_value());

        const auto param = cxxgpr::BoundedParam::default_positive(1.0);
        ASSERT_TRUE(param.has_value());
        EXPECT_DOUBLE_EQ(param->value(), 1.0);
        EXPECT_NEAR(param->ln(), 0.0, 1e-15);
        EXPECT_EQ(param->interval(), cxxgpr::Interval::default_positive());

        // 既定境界内で値を移動した後、2.0 を囲む区間を (1.0, 3.0) に狭める。
        const auto moved = param->with_value(2.0);
        ASSERT_TRUE(moved.has_value());
        EXPECT_DOUBLE_EQ(moved->value(), 2.0);
        EXPECT_NEAR(moved->ln(), std::log(2.0), 1e-15);

        const auto narrowed = moved->with_interval(*iv);
        ASSERT_TRUE(narrowed.has_value());
        EXPECT_DOUBLE_EQ(narrowed->interval().lo(), 1.0);
        EXPECT_DOUBLE_EQ(narrowed->interval().hi(), 3.0);

        // 開区間の上端 3.0 は OutOfRange と完全な区間メタデータで失敗する必要がある。
        const auto out_of_range = narrowed->with_value(3.0);
        ASSERT_FALSE(out_of_range.has_value());
        EXPECT_EQ(out_of_range.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        EXPECT_EQ(out_of_range.error().interval_error_kind(), cxxgpr::IntervalErrorKind::OutOfRange);
        EXPECT_EQ(out_of_range.error().interval_value(), 3.0);
        EXPECT_EQ(out_of_range.error().interval_lo(), 1.0);
        EXPECT_EQ(out_of_range.error().interval_hi(), 3.0);

        // 開区間の下端 1.0 および NaN 値も構築に失敗する必要がある。
        const auto outside_narrow = cxxgpr::BoundedParam::create(1.0, *iv);
        ASSERT_FALSE(outside_narrow.has_value());
        EXPECT_EQ(outside_narrow.error().code(), cxxgpr::GprErrorCode::InvalidInterval);

        const auto nan_param = cxxgpr::BoundedParam::default_positive(std::numeric_limits<double>::quiet_NaN());
        ASSERT_FALSE(nan_param.has_value());
        EXPECT_EQ(nan_param.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
    }

}  // namespace
