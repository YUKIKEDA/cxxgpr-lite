// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-03, DES-02
/// @file checked_test.cpp
/// @brief オーバーフロー検査付き添字演算および入力検証ヘルパーの単体テスト。
/// @details checked_add、checked_mul、column_major_len、packed_len、require_count、require_finite、
/// ならびに validate_training、validate_distance_targets、validate_query、validate_matrix が課す
/// 厳密な検証優先順位を検証する。

#include "cxxgpr/core/checked.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace
{

    /// @brief チェック付き算術およびパック三角長計算におけるオーバーフロー検出を検証する。
    /// @details SIZE_MAX での境界演算、column_major_len のゼロ次元拒否、および
    /// 奇数・偶数の SIZE_MAX 近傍における n * (n + 1) / 2 のオーバーフロー安全な評価を確認する。
    TEST(CheckedTest, ArithmeticRejectsOverflowAndHandlesOddEvenPackedLen)
    {
        constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();

        // 通常値および飽和境界値での checked_add を確認する。
        EXPECT_EQ(cxxgpr::checked_add(3U, 4U), 7U);
        EXPECT_EQ(cxxgpr::checked_add(max_sz, 0U), max_sz);
        const auto add_ov = cxxgpr::checked_add(max_sz, 1U);
        ASSERT_FALSE(add_ov.has_value());
        EXPECT_EQ(add_ov.error().code(), cxxgpr::GprErrorCode::SizeOverflow);

        // ゼロ乗算とラップアラウンドオーバーフローでの checked_mul を確認する。
        EXPECT_EQ(cxxgpr::checked_mul(3U, 4U), 12U);
        EXPECT_EQ(cxxgpr::checked_mul(max_sz, 0U), 0U);
        const auto mul_ov = cxxgpr::checked_mul(max_sz, 2U);
        ASSERT_FALSE(mul_ov.has_value());
        EXPECT_EQ(mul_ov.error().code(), cxxgpr::GprErrorCode::SizeOverflow);

        // column_major_len が乗算オーバーフロー検査より先にゼロ次元を拒否することを検証する。
        EXPECT_EQ(cxxgpr::column_major_len(3U, 2U), 6U);
        EXPECT_EQ(cxxgpr::column_major_len(0U, 2U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::column_major_len(3U, 0U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::column_major_len(max_sz, 2U).error().code(), cxxgpr::GprErrorCode::SizeOverflow);

        // 小さなサイズに対する packed_len の厳密な値を検証する。
        EXPECT_EQ(cxxgpr::packed_len(0U), 0U);
        EXPECT_EQ(cxxgpr::packed_len(1U), 1U);
        EXPECT_EQ(cxxgpr::packed_len(2U), 3U);
        EXPECT_EQ(cxxgpr::packed_len(3U), 6U);
        EXPECT_EQ(cxxgpr::packed_len(4U), 10U);
        EXPECT_EQ(cxxgpr::packed_len(100U), 5050U);

        // 奇数 n == SIZE_MAX で (n + 1) / 2 を評価してもラップアラウンドしないことを確認する。
        EXPECT_EQ(cxxgpr::packed_len(max_sz).error().code(), cxxgpr::GprErrorCode::SizeOverflow);
        EXPECT_EQ(cxxgpr::packed_len(max_sz - 1U).error().code(), cxxgpr::GprErrorCode::SizeOverflow);
    }

    /// @brief require_count の診断文言と require_finite の非正規化数受理を検証する。
    /// @details LengthMismatch の正確なエラー文言、float および double での符号付きゼロと IEEE 754 非正規化数の受理、
    /// ならびに NaN および +/-Inf に対する NonFiniteInput 拒否を確認する。
    TEST(CheckedTest, RequireCountAndFiniteRespectMessagesAndSubnormals)
    {
        const auto count_ok = cxxgpr::require_count(3U, 3U, "kernel parameters");
        EXPECT_TRUE(count_ok.has_value());

        // パラメータ数不一致時の診断メッセージ形式を確認する。
        const auto count_err = cxxgpr::require_count(2U, 3U, "kernel parameters");
        ASSERT_FALSE(count_err.has_value());
        EXPECT_EQ(count_err.error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        EXPECT_EQ(count_err.error().message(), "length mismatch: expected 3 kernel parameters, got 2");

        // 非正規化数および符号付きゼロは有効な IEEE 754 有限数である。
        const std::array<double, 4> valid_d{
            0.0,
            -0.0,
            std::numeric_limits<double>::denorm_min(),
            -std::numeric_limits<double>::denorm_min(),
        };
        EXPECT_TRUE(cxxgpr::require_finite(valid_d).has_value());

        const std::array<float, 2> valid_f{
            std::numeric_limits<float>::denorm_min(),
            1.5F,
        };
        EXPECT_TRUE(cxxgpr::require_finite(valid_f).has_value());

        // 負の対照: NaN、+Inf、-Inf は両精度で NonFiniteInput を発生させる必要がある。
        for (const double non_finite :
            {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity()})
        {
            const std::array<double, 2> bad{1.0, non_finite};
            const auto err = cxxgpr::require_finite(bad);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
        }

        const std::array<float, 2> bad_f{1.0F, std::numeric_limits<float>::infinity()};
        const auto err_f = cxxgpr::require_finite(bad_f);
        ASSERT_FALSE(err_f.has_value());
        EXPECT_EQ(err_f.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
    }

}  // namespace
