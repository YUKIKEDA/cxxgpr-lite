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

    /// @brief validate_training が厳密な全順序エラー優先順位を強制することを検証する。
    /// @details 各階層で複合的な不正入力を与え、高優先度エラーが低優先度エラーに優先することを確認する:
    /// EmptyInput > SizeOverflow > LengthMismatch > DimensionMismatch >
    /// NonFiniteInput > InsufficientData。
    TEST(CheckedTest, ValidateTrainingEnforcesStrictTotalValidationOrder)
    {
        constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        // 2^(bits/2) を選ぶことで n_rows * 2 は有効なまま n_rows * n_rows が size_t をオーバーフローする。
        constexpr std::size_t gram_overflow_n = std::size_t{1} << (sizeof(std::size_t) * 4U);
        const double nan_val = std::numeric_limits<double>::quiet_NaN();
        const std::array<double, 1> nan_one{nan_val};
        const std::array<double, 1> finite_one{1.0};
        const std::array<double, 3> wrong_len_x{nan_val, 1.0, 2.0};
        const std::array<double, 2> mismatched_dim_nan{nan_val, 1.0};

        // 1. EmptyInput は SizeOverflow、LengthMismatch、DimensionMismatch、NonFiniteInput、
        // InsufficientData に優先する。
        const std::array<double, 0> empty{};
        const auto e1 = cxxgpr::validate_training(empty, max_sz, 2U, nan_one, 1U, 10U);
        ASSERT_FALSE(e1.has_value());
        EXPECT_EQ(e1.error().code(), cxxgpr::GprErrorCode::EmptyInput);

        const auto e1_zero_rows = cxxgpr::validate_training(nan_one, 0U, 2U, nan_one, 1U, 10U);
        ASSERT_FALSE(e1_zero_rows.has_value());
        EXPECT_EQ(e1_zero_rows.error().code(), cxxgpr::GprErrorCode::EmptyInput);

        // 2a. n_rows * n_cols 由来の SizeOverflow は LengthMismatch、DimensionMismatch、
        // NonFiniteInput、InsufficientData に優先する。
        const auto e2a = cxxgpr::validate_training(wrong_len_x, max_sz, 2U, nan_one, 1U, 10U);
        ASSERT_FALSE(e2a.has_value());
        EXPECT_EQ(e2a.error().code(), cxxgpr::GprErrorCode::SizeOverflow);

        // 2b. グラム行列 n_rows * n_rows 由来の SizeOverflow は LengthMismatch および後続検査に優先する。
        const auto e2b = cxxgpr::validate_training(wrong_len_x, gram_overflow_n, 2U, nan_one, 1U, gram_overflow_n + 1U);
        ASSERT_FALSE(e2b.has_value());
        EXPECT_EQ(e2b.error().code(), cxxgpr::GprErrorCode::SizeOverflow);

        // 3. LengthMismatch は DimensionMismatch、NonFiniteInput、InsufficientData に優先する。
        const auto e3_x = cxxgpr::validate_training(wrong_len_x, 1U, 2U, nan_one, 1U, 10U);
        ASSERT_FALSE(e3_x.has_value());
        EXPECT_EQ(e3_x.error().code(), cxxgpr::GprErrorCode::LengthMismatch);

        const auto e3_y = cxxgpr::validate_training(mismatched_dim_nan, 1U, 2U, wrong_len_x, 1U, 10U);
        ASSERT_FALSE(e3_y.has_value());
        EXPECT_EQ(e3_y.error().code(), cxxgpr::GprErrorCode::LengthMismatch);

        // 4. DimensionMismatch は NonFiniteInput および InsufficientData に優先する。
        const auto e4 = cxxgpr::validate_training(mismatched_dim_nan, 1U, 2U, nan_one, 1U, 10U);
        ASSERT_FALSE(e4.has_value());
        EXPECT_EQ(e4.error().code(), cxxgpr::GprErrorCode::DimensionMismatch);
        EXPECT_EQ(e4.error().x_dim(), 2U);
        EXPECT_EQ(e4.error().expected_dim(), 1U);

        // 5. NonFiniteInput は InsufficientData に優先する。
        const auto e5_x = cxxgpr::validate_training(nan_one, 1U, 1U, finite_one, 1U, 2U);
        ASSERT_FALSE(e5_x.has_value());
        EXPECT_EQ(e5_x.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);

        const auto e5_y = cxxgpr::validate_training(finite_one, 1U, 1U, nan_one, 1U, 2U);
        ASSERT_FALSE(e5_y.has_value());
        EXPECT_EQ(e5_y.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);

        // 6. 先行検査をすべて通過しても n_rows < min_points であれば InsufficientData が発生する。
        const auto e6 = cxxgpr::validate_training(finite_one, 1U, 1U, finite_one, 1U, 2U);
        ASSERT_FALSE(e6.has_value());
        EXPECT_EQ(e6.error().code(), cxxgpr::GprErrorCode::InsufficientData);
        EXPECT_EQ(e6.error().n_points(), 1U);
        EXPECT_EQ(e6.error().min_points(), 2U);

        // 非正規化数を含む有効な呼び出しは成功する。
        const std::array<double, 2> valid_subnormals{
            std::numeric_limits<double>::denorm_min(),
            2.0,
        };
        EXPECT_TRUE(cxxgpr::validate_training(valid_subnormals, 1U, 2U, finite_one, 2U, 1U).has_value());
    }

    /// @brief validate_distance_targets、validate_query、validate_matrix のエラー順序を検証する。
    /// @details 距離モードの目的変数検査、クエリ特徴量検証、汎用列優先行列検証に対する複合違反と、
    /// 有効な非正規化数の正常受理をテストする。
    TEST(CheckedTest, ValidateDistanceTargetsAndQueryEnforceExactOrdering)
    {
        constexpr std::size_t gram_overflow_n = std::size_t{1} << (sizeof(std::size_t) * 4U);
        const double inf_val = std::numeric_limits<double>::infinity();
        const std::array<double, 1> inf_one{inf_val};
        const std::array<double, 2> two_vals{1.0, 2.0};
        const std::array<double, 1> one_val{1.0};

        // 距離目的変数の順序: EmptyInput -> SizeOverflow -> LengthMismatch -> NonFiniteInput ->
        // InsufficientData。
        const std::array<double, 0> empty{};
        EXPECT_EQ(cxxgpr::validate_distance_targets(0U, inf_one, 2U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::validate_distance_targets(2U, empty, 2U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(
            cxxgpr::validate_distance_targets(gram_overflow_n, two_vals, gram_overflow_n + 1U).error().code(),
            cxxgpr::GprErrorCode::SizeOverflow
        );
        EXPECT_EQ(
            cxxgpr::validate_distance_targets(1U, two_vals, 5U).error().code(), cxxgpr::GprErrorCode::LengthMismatch
        );
        EXPECT_EQ(
            cxxgpr::validate_distance_targets(1U, inf_one, 2U).error().code(), cxxgpr::GprErrorCode::NonFiniteInput
        );
        EXPECT_EQ(
            cxxgpr::validate_distance_targets(1U, one_val, 2U).error().code(), cxxgpr::GprErrorCode::InsufficientData
        );
        EXPECT_TRUE(cxxgpr::validate_distance_targets(2U, two_vals, 2U).has_value());

        // クエリの順序: EmptyInput -> SizeOverflow -> LengthMismatch -> DimensionMismatch ->
        // NonFiniteInput。
        constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        EXPECT_EQ(cxxgpr::validate_query(empty, max_sz, 2U, 1U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::validate_query(two_vals, max_sz, 2U, 1U).error().code(), cxxgpr::GprErrorCode::SizeOverflow);
        EXPECT_EQ(cxxgpr::validate_query(two_vals, 1U, 3U, 1U).error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        const std::array<double, 2> inf_two{inf_val, 1.0};
        EXPECT_EQ(cxxgpr::validate_query(inf_two, 1U, 2U, 1U).error().code(), cxxgpr::GprErrorCode::DimensionMismatch);
        EXPECT_EQ(cxxgpr::validate_query(inf_two, 1U, 2U, 2U).error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
        EXPECT_TRUE(cxxgpr::validate_query(two_vals, 1U, 2U, 2U).has_value());

        // validate_matrix の順序: EmptyInput -> SizeOverflow -> LengthMismatch -> NonFiniteInput。
        EXPECT_EQ(cxxgpr::validate_matrix(empty, max_sz, 2U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::validate_matrix(inf_two, 0U, 2U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::validate_matrix(inf_two, 2U, 0U).error().code(), cxxgpr::GprErrorCode::EmptyInput);
        EXPECT_EQ(cxxgpr::validate_matrix(inf_two, max_sz, 2U).error().code(), cxxgpr::GprErrorCode::SizeOverflow);
        EXPECT_EQ(cxxgpr::validate_matrix(inf_two, 1U, 3U).error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        EXPECT_EQ(cxxgpr::validate_matrix(inf_two, 1U, 2U).error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
        // すべての次元が一致していれば非正規化数の行列要素も有効である。
        const std::array<double, 2> valid_subnormal_mat{
            std::numeric_limits<double>::denorm_min(),
            2.0,
        };
        EXPECT_TRUE(cxxgpr::validate_matrix(valid_subnormal_mat, 2U, 1U).has_value());
    }

}  // namespace
