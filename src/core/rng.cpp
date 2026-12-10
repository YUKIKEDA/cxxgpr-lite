// SPDX-License-Identifier: Apache-2.0
/// @file rng.cpp
/// @brief Xoshiro256++ の浮動小数点・有界整数・正規分布サンプラの実装。
/// @details 53 ビット一様スケーリング、ポータブルな 128 ビット Lemire 棄却サンプリング、
/// 開区間クランプ、および Box-Muller 正規変換を実装する。

#include "cxxgpr/core/rng.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace cxxgpr
{

    namespace
    {

        /// @brief 53 ビット符号なし整数を [0, 1) に写像する正規化係数 2^-53。
        constexpr double unit_scale = 1.0 / static_cast<double>(1ULL << 53U);

        /// @brief 上位・下位 64 ビットワードで表現した符号なし 128 ビット整数。
        /// @details 非標準の __uint128_t を使わずにポータブルな 64x64->128 乗算を実現する。
        struct U128
        {
            /// @brief 128 ビット積の上位 64 ビット。
            std::uint64_t hi;
            /// @brief 128 ビット積の下位 64 ビット。
            std::uint64_t lo;
        };

        /// @brief 2 つの 64 ビット符号なし整数の厳密な 128 ビット積を計算する。
        /// @details 各オペランドを 32 ビットの上下半分に分割し、部分積間で桁上げを伝播させる。
        /// @param[in] a 第 1 の 64 ビット符号なし因数。
        /// @param[in] b 第 2 の 64 ビット符号なし因数。
        /// @return hi と lo の 64 ビットワードに分割された完全な 128 ビット符号なし積。
        constexpr U128 mul_u64_u64(std::uint64_t a, std::uint64_t b) noexcept
        {
            // すべての部分積が uint64_t に収まるよう、64 ビット入力を 32 ビットリムに分解する。
            const std::uint64_t a_lo = a & 0xffffffffULL;
            const std::uint64_t a_hi = a >> 32U;
            const std::uint64_t b_lo = b & 0xffffffffULL;
            const std::uint64_t b_hi = b >> 32U;

            const std::uint64_t p00 = a_lo * b_lo;
            const std::uint64_t p01 = a_lo * b_hi;
            const std::uint64_t p10 = a_hi * b_lo;
            const std::uint64_t p11 = a_hi * b_hi;

            // 中央の 32 ビット交差項と p00 の上位半分を結合し、桁上げを伝播させる。
            const std::uint64_t mid = (p00 >> 32U) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
            const std::uint64_t lo = (p00 & 0xffffffffULL) | (mid << 32U);
            const std::uint64_t hi = p11 + (p01 >> 32U) + (p10 >> 32U) + (mid >> 32U);
            return {.hi = hi, .lo = lo};
        }

    }  // namespace

    /// @brief 上位 53 ビットから [0, 1) 上の一様分布に従う double 値を返す。
    /// @details next_u64() の下位 11 ビットを破棄し、2^-53 を乗算する。
    /// @return [0, 1) 内の一様 double 値。
    double Xoshiro256PlusPlus::unit() noexcept
    {
        // IEEE-754 倍精度仮数部をきれいに埋めるため、上位 53 ビットを使用する。
        return static_cast<double>(next_u64() >> 11U) * unit_scale;
    }

    /// @brief 閉区間 [0, max] 上で一様分布に従う整数を返す。
    /// @details [0, max] 上で Lemire のほぼ除算なし棄却アルゴリズムを使用する。
    /// @param[in] max 整数範囲の包含的上界。
    /// @return [0, max] 内の偏りのない一様整数。
    std::size_t Xoshiro256PlusPlus::up_to(std::size_t max) noexcept
    {
        // リファレンス実装と一致する、0..=max 上の Lemire (2019) 偏りなし棄却サンプリング。
        const std::uint64_t range = static_cast<std::uint64_t>(max) + 1ULL;
        if (range == 0ULL)
        {
            // max == UINT64_MAX の場合、range は 0 にラップするため、任意の 64 ビット出力がそのまま有効となる。
            return static_cast<std::size_t>(next_u64());
        }
        // 偏りのある下位剰余を棄却するため、(2^64) mod range を (-range) mod range として計算する。
        const std::uint64_t threshold = ((~range) + 1ULL) % range;
        for (;;)
        {
            const U128 wide = mul_u64_u64(next_u64(), range);
            if (wide.lo >= threshold)
            {
                return static_cast<std::size_t>(wide.hi);
            }
        }
    }

    /// @brief 正確な端点 0 および 1 から離して開区間 (0, 1) 内に厳密クランプした double 値を返す。
    /// @details unit() を [unit_scale, 1 - unit_scale] にクランプする。
    /// @return (0, 1) 内に厳密に収まる double 値。
    double Xoshiro256PlusPlus::open_unit() noexcept
    {
        // 後段の対数計算が有限に保たれるよう、正確な 0.0 および 1.0 から 2^-53 だけ内側へクランプする。
        const double u = unit();
        constexpr double eps = unit_scale;
        if (u <= eps)
        {
            return eps;
        }
        if (u >= 1.0 - eps)
        {
            return 1.0 - eps;
        }
        return u;
    }

    /// @brief Box-Muller 変換により標準正規乱数を返す。
    /// @details 2 つの open_unit() サンプルから sqrt(-2 * log(u1)) * cos(2 * pi * u2) を評価する。
    /// @return N(0, 1) に従う標準正規乱数。
    double Xoshiro256PlusPlus::unit_normal() noexcept
    {
        // Box-Muller 変換で対数を取る前に、u1 の非正規化数/ゼロ下限をガードする。
        const double u1 = std::max(open_unit(), std::numeric_limits<double>::min());
        const double u2 = open_unit();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
    }

}  // namespace cxxgpr
