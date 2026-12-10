// SPDX-License-Identifier: Apache-2.0
/// @file exp.hpp
/// @brief 高速近似（1〜2 ULP）によるカーネル指数関数評価。
/// @details Cody-Waite 減算と IEEE-754 マジックバイアスを用いた 1〜2 ULP の範囲縮小 Estrin ミニマックス評価による
/// インライン eval_kernel_exp() を宣言する。

#pragma once

#include "cxxgpr/core/views.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief インライン高速指数近似のための内部実装ヘルパ。
    namespace detail
    {

        /// @brief binary64 の区間 `[-ln(2)/2, ln(2)/2]` 上でコンパイル時に固定された 11 次ミニマックス多項式係数。
        inline constexpr std::array<double, 12U> k_fast_exp_poly_f64{
            1.0,
            1.0,
            5.00000000000000111e-01,
            1.66666666666666713e-01,
            4.16666666666241567e-02,
            8.33333333332614105e-03,
            1.38888889171985878e-03,
            1.98412698748021734e-04,
            2.48015213198796721e-05,
            2.75572554238798413e-06,
            2.76200769161133283e-07,
            2.51052070646442396e-08,
        };

        /// @brief binary32 の区間 `[-ln(2)/2, ln(2)/2]` 上でコンパイル時に固定された 6 次ミニマックス多項式係数。
        inline constexpr std::array<float, 7U> k_fast_exp_poly_f32{
            1.0F,
            1.0F,
            5.000000000e-01F,
            1.666657627e-01F,
            4.166646674e-02F,
            8.363175206e-03F,
            1.393364393e-03F,
        };

        /// @brief `|n| < 2048` に対して `n * hi` が厳密になるよう下位 11 ビットの仮数部を 0 にした binary64 の `ln(2)` 上位部。
        /// 
        inline constexpr double k_fast_exp_ln2_hi_f64 = std::bit_cast<double>(0x3fe62e42fefa3800ULL);
        /// @brief `k_fast_exp_ln2_hi_f64` と対になる binary64 の `ln(2)` 下位補正部。
        inline constexpr double k_fast_exp_ln2_lo_f64 = std::bit_cast<double>(0x3d2ef35793c76730ULL);
        /// @brief 整数べき範囲縮小用の単精度 `1 / ln(2)` 乗数。
        inline constexpr float k_fast_exp_log2e_f32 = std::bit_cast<float>(0x3fb8aa3bU);
        /// @brief `|n| < 256` に対して `n * hi` が厳密になるよう下位 8 ビットの仮数部を 0 にした binary32 の `ln(2)` 上位部。
        /// 
        inline constexpr float k_fast_exp_ln2_hi_f32 = std::bit_cast<float>(0x3f317200U);
        /// @brief `k_fast_exp_ln2_hi_f32` と対になる binary32 の `ln(2)` 下位補正部。
        inline constexpr float k_fast_exp_ln2_lo_f32 = std::bit_cast<float>(0x35bfbe8eU);

        /// @brief binary64 において高精度（<= 2 ULP）の高速近似 `exp(x)` を評価する。
        /// @param[in] x 入力の指数値。
        /// @return 誤差 <= 2 ULP 以内の近似 exp(x)。
        [[nodiscard]] inline double fast_exp_f64(double x) noexcept
        {
            if (x >= -708.0 && x <= 709.0)
            {
                constexpr double k_magic = 6755399441055744.0;
                const double d = std::fma(x, std::numbers::log2e, k_magic);
                const double n = d - k_magic;
                const double g = std::fma(-n, k_fast_exp_ln2_lo_f64, std::fma(-n, k_fast_exp_ln2_hi_f64, x));

                const double g2 = g * g;
                const double g4 = g2 * g2;
                const double g8 = g4 * g4;

                const auto& c = k_fast_exp_poly_f64;
                const double p01 = 1.0 + g;
                const double p23 = std::fma(c[3], g, c[2]);
                const double p45 = std::fma(c[5], g, c[4]);
                const double p67 = std::fma(c[7], g, c[6]);
                const double p89 = std::fma(c[9], g, c[8]);
                const double p_ab = std::fma(c[11], g, c[10]);

                const double p03 = std::fma(p23, g2, p01);
                const double p47 = std::fma(p67, g2, p45);
                const double p8b = std::fma(p_ab, g2, p89);
                const double p07 = std::fma(p47, g4, p03);
                const double vp = std::fma(p8b, g8, p07);

                const std::uint64_t exp_bits = (std::bit_cast<std::uint64_t>(d) + 1023ULL) << 52U;
                return vp * std::bit_cast<double>(exp_bits);
            }
            if (std::isnan(x))
            {
                return x;
            }
            if (x < -746.0)
            {
                return 0.0;
            }
            if (x > 709.78271289338397)
            {
                return std::numeric_limits<double>::infinity();
            }
            return std::exp(x);
        }

        /// @brief binary32 において高精度（<= 2 ULP）の高速近似 `exp(x)` を評価する。
        /// @param[in] x 入力の指数値。
        /// @return 誤差 <= 2 ULP 以内の近似 exp(x)。
        [[nodiscard]] inline float fast_exp_f32(float x) noexcept
        {
            if (x >= -87.0F && x <= 88.0F)
            {
                constexpr float k_magic = 12582912.0F;
                const float d = std::fma(x, k_fast_exp_log2e_f32, k_magic);
                const float n = d - k_magic;
                const float g = std::fma(-n, k_fast_exp_ln2_lo_f32, std::fma(-n, k_fast_exp_ln2_hi_f32, x));

                const float g2 = g * g;
                const float g4 = g2 * g2;

                const auto& cf = k_fast_exp_poly_f32;
                const float p01 = 1.0F + g;
                const float p23 = std::fma(cf[3], g, cf[2]);
                const float p45 = std::fma(cf[5], g, cf[4]);

                const float p03 = std::fma(p23, g2, p01);
                const float p46 = std::fma(cf[6], g2, p45);
                const float vp = std::fma(p46, g4, p03);

                const std::uint32_t exp_bits = (std::bit_cast<std::uint32_t>(d) + 127U) << 23U;
                return vp * std::bit_cast<float>(exp_bits);
            }
            if (std::isnan(x))
            {
                return x;
            }
            if (x < -104.0F)
            {
                return 0.0F;
            }
            if (x > 88.722839F)
            {
                return std::numeric_limits<float>::infinity();
            }
            return std::exp(x);
        }

    }  // namespace detail

    /// @brief スカラ型 T において高速近似 exp(x)（1〜2 ULP）を評価する。
    /// @tparam T 格納用の浮動小数点スカラ型（`double` または `float`）。
    /// @param[in] x スカラの指数引数。
    /// @return 評価されたカーネル指数値 exp(x)。
    template <KernelScalarConcept T> [[nodiscard]] inline T eval_kernel_exp(T x) noexcept
    {
        if constexpr (std::same_as<T, double>)
        {
            return detail::fast_exp_f64(x);
        }
        else
        {
            return detail::fast_exp_f32(x);
        }
    }

}  // namespace cxxgpr
