// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-11, REQ-12, DES-20
/// @file rng_test.cpp
/// @brief 決定論的 Xoshiro256++ 疑似乱数生成器の単体および性質テスト。
/// @details 生の 64 ビットワード、単位／開単位浮動小数点数、有界整数、Box-Muller 正規乱数について
/// 固定参照実装（rand_xoshiro 0.7）系列とのビット完全一致、定義域不変条件、および
/// サンプリング中のヒープ確保ゼロを検証する。

#include "cxxgpr/core/rng.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief 参照実装（rand_xoshiro 0.7）によるシード 0 の先頭 4 個の固定 64 ビット出力。
    constexpr std::array<std::uint64_t, 4> expected_seed_0{
        0x53175d61490b23dfULL,
        0x61da6f3dc380d507ULL,
        0x5c0fdf91ec9a7bfcULL,
        0x02eebf8c3bbe5e1aULL,
    };

    /// @brief 参照実装（rand_xoshiro 0.7）によるシード 42 の先頭 4 個の固定 64 ビット出力。
    constexpr std::array<std::uint64_t, 4> expected_seed_42{
        0xd0764d4f4476689fULL,
        0x519e4174576f3791ULL,
        0xfbe07cfb0c24ed8cULL,
        0xb37d9f600cd835b8ULL,
    };

    /// @brief シード 0 からの先頭 4 回の unit() / open_unit() 出力の IEEE 754 binary64 ビットパターン。
    constexpr std::array<std::uint64_t, 4> expected_unit_bits_seed_0{
        0x3fd4c5d7585242c8ULL,
        0x3fd8769bcf70e034ULL,
        0x3fd703f7e47b269eULL,
        0x3f8775fc61ddf2c0ULL,
    };

    /// @brief シード 42 からの先頭 4 回の unit() / open_unit() 出力の IEEE 754 binary64 ビットパターン。
    constexpr std::array<std::uint64_t, 4> expected_unit_bits_seed_42{
        0x3fea0ec9a9e88ecdULL,
        0x3fd467905d15dbccULL,
        0x3fef7c0f9f61849dULL,
        0x3fe66fb3ec019b06ULL,
    };

    /// @brief 参照の Lemire 方式有界整数生成によるシード 0 の up_to(9) ゴールデン系列。
    constexpr std::array<std::size_t, 4> expected_up_to_9_seed_0{3U, 3U, 3U, 0U};

    /// @brief 参照の有界整数生成によるシード 42 の up_to(99) ゴールデン系列。
    constexpr std::array<std::size_t, 4> expected_up_to_99_seed_42{81U, 31U, 98U, 70U};

    /// @brief 参照実装によるシード 0 の先頭 2 個の Box-Muller unit_normal() ゴールデン値。
    constexpr std::array<double, 2> expected_normal_seed_0{
        -1.1079085986338315,
        1.4264823081293447,
    };

    /// @brief 参照実装によるシード 42 の先頭 2 個の Box-Muller unit_normal() ゴールデン値。
    constexpr std::array<double, 2> expected_normal_seed_42{
        -0.26860736946209507,
        -0.054462170108151145,
    };

    /// @brief シード 0 および 42 における固定参照 RNG 系列とのビット完全一致を検証する。
    /// @details 生の 64 ビット出力、std::bit_cast による IEEE 754 unit/open-unit ビットパターン、
    /// up_to() 有界整数系列（0 および SIZE_MAX 境界を含む）、unit_normal()、等価性を確認する。
    TEST(RngTest, MatchesPinnedReferenceGoldenSequencesBitForBit)
    {
        // シード 0 および 42 の生 64 ビット Xoshiro256++ 出力を参照ゴールデンワードと照合する。
        cxxgpr::Xoshiro256PlusPlus rng0(0);
        for (std::size_t i = 0; i < expected_seed_0.size(); ++i)
        {
            EXPECT_EQ(rng0.next_u64(), expected_seed_0.at(i)) << "mismatch at index " << i;
        }

        cxxgpr::SeededRng rng42(42);
        for (std::size_t i = 0; i < expected_seed_42.size(); ++i)
        {
            EXPECT_EQ(rng42.next_u64(), expected_seed_42.at(i)) << "mismatch at index " << i;
        }

        // 派生の unit()、open_unit()、up_to()、unit_normal() が参照ゴールデン出力と一致することを
        // IEEE 754 uint64_t ビットキャストで検証し、1 ULP のズレも検出しつつ clang-tidy も満たす。
        cxxgpr::SeededRng unit_rng0(0);
        cxxgpr::SeededRng open_rng0(0);
        cxxgpr::SeededRng upto_rng0(0);
        for (std::size_t i = 0; i < expected_unit_bits_seed_0.size(); ++i)
        {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(unit_rng0.unit()), expected_unit_bits_seed_0.at(i));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(open_rng0.open_unit()), expected_unit_bits_seed_0.at(i));
            EXPECT_EQ(upto_rng0.up_to(9U), expected_up_to_9_seed_0.at(i));
        }

        cxxgpr::SeededRng unit_rng42(42);
        cxxgpr::SeededRng open_rng42(42);
        cxxgpr::SeededRng upto_rng42(42);
        for (std::size_t i = 0; i < expected_unit_bits_seed_42.size(); ++i)
        {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(unit_rng42.unit()), expected_unit_bits_seed_42.at(i));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(open_rng42.open_unit()), expected_unit_bits_seed_42.at(i));
            EXPECT_EQ(upto_rng42.up_to(99U), expected_up_to_99_seed_42.at(i));
        }

        cxxgpr::SeededRng norm_rng0(0);
        cxxgpr::SeededRng norm_rng42(42);
        for (std::size_t i = 0; i < expected_normal_seed_0.size(); ++i)
        {
            EXPECT_NEAR(norm_rng0.unit_normal(), expected_normal_seed_0.at(i), 1e-14);
            EXPECT_NEAR(norm_rng42.unit_normal(), expected_normal_seed_42.at(i), 1e-14);
        }

        // up_to(0) は 0 を返しつつ参照実装と同様に next_u64() ステップを 1 回消費する。
        cxxgpr::SeededRng zero_bound_rng(0);
        EXPECT_EQ(zero_bound_rng.up_to(0U), 0U);
        EXPECT_EQ(zero_bound_rng.next_u64(), expected_seed_0.at(1));

        if constexpr (sizeof(std::size_t) == sizeof(std::uint64_t))
        {
            cxxgpr::SeededRng max_bound_rng(0);
            EXPECT_EQ(
                max_bound_rng.up_to(std::numeric_limits<std::size_t>::max()),
                static_cast<std::size_t>(expected_seed_0.at(0))
            );
        }

        // 同じシードはビット同一の状態と乱数を再現し、異なるシードは分岐する。
        cxxgpr::SeededRng copy0(0);
        cxxgpr::SeededRng fresh0(0);
        for (std::size_t i = 0; i < expected_seed_0.size(); ++i)
        {
            EXPECT_EQ(copy0.next_u64(), fresh0.next_u64());
        }
        EXPECT_EQ(copy0, rng0);
        EXPECT_NE(rng0, rng42);
    }

    /// @brief unit()、open_unit()、up_to()、unit_normal() が契約定義域内にとどまることを検証する。
    /// @details up_to(bound) <= bound、unit() ∈ [0, 1)、open_unit() ∈ [2^-53, 1 - 2^-53]、
    /// および 10,000 回の Box-Muller 生成における標本平均・分散が 0 と 1 の近傍であることを確認する。
    TEST(RngTest, UnitOpenUnitUpToAndNormalStayInContractDomains)
    {
        cxxgpr::Xoshiro256PlusPlus rng(7);
        constexpr double eps = 1.0 / static_cast<double>(1ULL << 53U);

        // ゼロ、小さい範囲、大きい範囲の up_to() に対して閉上限を検証する。
        for (const std::size_t bound :
            {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{9}, std::size_t{1000}})
        {
            for (int i = 0; i < 200; ++i)
            {
                const std::size_t v = rng.up_to(bound);
                EXPECT_LE(v, bound);
            }
        }

        // unit() が 1.0 に到達しないこと、および open_unit() が 2^-53 の余裕で厳密に (0, 1) 内にあることを検証する。
        for (int i = 0; i < 2000; ++i)
        {
            const double u = rng.unit();
            EXPECT_GE(u, 0.0);
            EXPECT_LT(u, 1.0);

            const double ou = rng.open_unit();
            EXPECT_GE(ou, eps);
            EXPECT_LE(ou, 1.0 - eps);
            EXPECT_GT(ou, 0.0);
            EXPECT_LT(ou, 1.0);
        }

        // 決定論的 Box-Muller 正規乱数に対する統計的妥当性確認。
        constexpr int n_samples = 10000;
        cxxgpr::Xoshiro256PlusPlus norm_rng(12345);
        double sum = 0.0;
        double sum_sq = 0.0;
        for (int i = 0; i < n_samples; ++i)
        {
            const double z = norm_rng.unit_normal();
            ASSERT_TRUE(std::isfinite(z));
            sum += z;
            sum_sq += z * z;
        }
        const double mean = sum / static_cast<double>(n_samples);
        const double var = (sum_sq / static_cast<double>(n_samples)) - (mean * mean);
        EXPECT_NEAR(mean, 0.0, 0.05);
        EXPECT_NEAR(var, 1.0, 0.08);
    }

    /// @brief すべての RNG サンプリングメソッドがホットパスでヒープ確保を行わないことを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内で next_u64()、unit()、open_unit()、
    /// unit_normal()、up_to() を実行し、delta_allocations() == 0 を確認する。
    TEST(RngTest, GenerationAllocatesZero)
    {
        cxxgpr::Xoshiro256PlusPlus rng(99);
        std::uint64_t word = 0;
        double acc = 0.0;
        std::size_t idx = 0;
        std::size_t delta = 1;

        // RNG 生成が最適化で除去されないようスコープ退出前に累積出力を参照する。
        {
            cxxgpr::test_support::NoAllocationScope scope(cxxgpr::test_support::AuditMode::CppOnly);
            for (int i = 0; i < 64; ++i)
            {
                word ^= rng.next_u64();
                acc += rng.unit() + rng.open_unit() + rng.unit_normal();
                idx += rng.up_to(17);
            }
            cxxgpr::test_support::touch_for_test(&word);
            cxxgpr::test_support::touch_for_test(&acc);
            cxxgpr::test_support::touch_for_test(&idx);
            delta = scope.delta_allocations();
        }

        EXPECT_EQ(delta, 0U);
        EXPECT_TRUE(std::isfinite(acc));
    }

}  // namespace
