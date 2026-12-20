// SPDX-License-Identifier: Apache-2.0
/// @file simd_math_constants.hpp
/// @brief STL テンプレート非依存の SIMD 初等関数（`exp`・`log1p`・`sin^2`）共通多項式・範囲縮小定数。
/// @details COMDAT 折り畳みによる AVX-512 EVEX 命令漏洩を防止するため、`<cstdint>` のみに依存する純粋な
/// `inline constexpr` スカラー定数として定義し、`exp_simd.hpp`（AVX2/SSE2/スカラー）と隔離翻訳単位
/// `simd_avx512.cpp`（AVX-512）の双方から単一の正本として参照する。

#pragma once

#include <cstdint>

/// @brief SIMD 初等関数評価で共有される内部数学定数名前空間。
namespace cxxgpr::detail::simd_math
{

    /// @brief binary64 `fast_exp` 用の `log2(e)` 定数（`0x3ff71547652b82fe`）。
    inline constexpr double k_exp_log2e_f64 = __builtin_bit_cast(double, std::uint64_t{0x3ff71547652b82feULL});
    /// @brief binary64 整数丸め用の IEEE-754 マジックバイアス `3 * 2^51`。
    inline constexpr double k_round_magic_f64 = 6755399441055744.0;
    /// @brief binary64 `fast_exp` 用の `ln(2)` 上位部（下位 11 ビットゼロ、`0x3fe62e42fefa3800`）。
    inline constexpr double k_exp_ln2_hi_f64 = __builtin_bit_cast(double, std::uint64_t{0x3fe62e42fefa3800ULL});
    /// @brief binary64 `fast_exp` 用の `ln(2)` 下位補正部（`0x3d2ef35793c76730`）。
    inline constexpr double k_exp_ln2_lo_f64 = __builtin_bit_cast(double, std::uint64_t{0x3d2ef35793c76730ULL});
    /// @brief binary64 `fast_exp` ミニマックス多項式の 0 次係数。
    inline constexpr double k_exp_c0_f64 = 1.0;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 2 次係数。
    inline constexpr double k_exp_c2_f64 = 5.00000000000000111e-01;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 3 次係数。
    inline constexpr double k_exp_c3_f64 = 1.66666666666666713e-01;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 4 次係数。
    inline constexpr double k_exp_c4_f64 = 4.16666666666241567e-02;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 5 次係数。
    inline constexpr double k_exp_c5_f64 = 8.33333333332614105e-03;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 6 次係数。
    inline constexpr double k_exp_c6_f64 = 1.38888889171985878e-03;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 7 次係数。
    inline constexpr double k_exp_c7_f64 = 1.98412698748021734e-04;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 8 次係数。
    inline constexpr double k_exp_c8_f64 = 2.48015213198796721e-05;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 9 次係数。
    inline constexpr double k_exp_c9_f64 = 2.75572554238798413e-06;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 10 次係数。
    inline constexpr double k_exp_c10_f64 = 2.76200769161133283e-07;
    /// @brief binary64 `fast_exp` ミニマックス多項式の 11 次係数。
    inline constexpr double k_exp_c11_f64 = 2.51052070646442396e-08;

    /// @brief binary32 `fast_exp` 用の `log2(e)` 定数（`0x3fb8aa3b`）。
    inline constexpr float k_exp_log2e_f32 = __builtin_bit_cast(float, std::uint32_t{0x3fb8aa3bU});
    /// @brief binary32 整数丸め用の IEEE-754 マジックバイアス `3 * 2^22`。
    inline constexpr float k_round_magic_f32 = 12582912.0F;
    /// @brief binary32 `fast_exp` 用の `ln(2)` 上位部（下位 8 ビットゼロ、`0x3f317200`）。
    inline constexpr float k_exp_ln2_hi_f32 = __builtin_bit_cast(float, std::uint32_t{0x3f317200U});
    /// @brief binary32 `fast_exp` 用の `ln(2)` 下位補正部（`0x35bfbe8e`）。
    inline constexpr float k_exp_ln2_lo_f32 = __builtin_bit_cast(float, std::uint32_t{0x35bfbe8eU});
    /// @brief binary32 `fast_exp` ミニマックス多項式の 0 次係数。
    inline constexpr float k_exp_c0_f32 = 1.0F;
    /// @brief binary32 `fast_exp` ミニマックス多項式の 2 次係数。
    inline constexpr float k_exp_c2_f32 = 5.000000000e-01F;
    /// @brief binary32 `fast_exp` ミニマックス多項式の 3 次係数。
    inline constexpr float k_exp_c3_f32 = 1.666657627e-01F;
    /// @brief binary32 `fast_exp` ミニマックス多項式の 4 次係数。
    inline constexpr float k_exp_c4_f32 = 4.166646674e-02F;
    /// @brief binary32 `fast_exp` ミニマックス多項式の 5 次係数。
    inline constexpr float k_exp_c5_f32 = 8.363175206e-03F;
    /// @brief binary32 `fast_exp` ミニマックス多項式の 6 次係数。
    inline constexpr float k_exp_c6_f32 = 1.393364393e-03F;

    /// @brief binary64 `log1p` 範囲縮小オフセット（`sqrt(2)/2` 境界、`0x00095F619980C433`）。
    inline constexpr std::int64_t k_log1p_offset_f64 = 0x00095F619980C433LL;
    /// @brief binary64 `log1p` 用の `ln(2)` 上位部（`0x3fe62e42fee00000`）。
    inline constexpr double k_log1p_ln2_hi_f64 = __builtin_bit_cast(double, std::uint64_t{0x3fe62e42fee00000ULL});
    /// @brief binary64 `log1p` 用の `ln(2)` 下位部。
    inline constexpr double k_log1p_ln2_lo_f64 = 1.90821492927058770002e-10;
    /// @brief binary64 `log1p` 有理近似の 1 次係数。
    inline constexpr double k_log1p_lg1_f64 = 6.666666666666735130e-01;
    /// @brief binary64 `log1p` 有理近似の 2 次係数。
    inline constexpr double k_log1p_lg2_f64 = 3.999999999940941908e-01;
    /// @brief binary64 `log1p` 有理近似の 3 次係数。
    inline constexpr double k_log1p_lg3_f64 = 2.857142874366239149e-01;
    /// @brief binary64 `log1p` 有理近似の 4 次係数。
    inline constexpr double k_log1p_lg4_f64 = 2.222219843214978396e-01;
    /// @brief binary64 `log1p` 有理近似の 5 次係数。
    inline constexpr double k_log1p_lg5_f64 = 1.818357216161805012e-01;
    /// @brief binary64 `log1p` 有理近似の 6 次係数。
    inline constexpr double k_log1p_lg6_f64 = 1.531383769920937332e-01;
    /// @brief binary64 `log1p` 有理近似の 7 次係数。
    inline constexpr double k_log1p_lg7_f64 = 1.479819860511658591e-01;

    /// @brief binary32 `log1p` 範囲縮小オフセット（`0x004AFB0D`）。
    inline constexpr std::int32_t k_log1p_offset_f32 = 0x004AFB0D;
    /// @brief binary32 `log1p` 用の `ln(2)` 上位部（`0x3f317200`）。
    inline constexpr float k_log1p_ln2_hi_f32 = __builtin_bit_cast(float, std::uint32_t{0x3f317200U});
    /// @brief binary32 `log1p` 用の `ln(2)` 下位部。
    inline constexpr float k_log1p_ln2_lo_f32 = 1.428606765330187e-06F;
    /// @brief binary32 `log1p` 有理近似の 1 次係数。
    inline constexpr float k_log1p_lg1_f32 = 0.6666666865348816F;
    /// @brief binary32 `log1p` 有理近似の 2 次係数。
    inline constexpr float k_log1p_lg2_f32 = 0.4000000059604645F;
    /// @brief binary32 `log1p` 有理近似の 3 次係数。
    inline constexpr float k_log1p_lg3_f32 = 0.2857142984867096F;
    /// @brief binary32 `log1p` 有理近似の 4 次係数。
    inline constexpr float k_log1p_lg4_f32 = 0.2222219854593277F;

    /// @brief binary64 `periodic_d2` 八分円 `sin(pi * b)` 用の `pi` 上位部（`0x400921fb54442d18`）。
    inline constexpr double k_sinpi_pi_hi_f64 = __builtin_bit_cast(double, std::uint64_t{0x400921fb54442d18ULL});
    /// @brief binary64 `periodic_d2` 八分円 `sin(pi * b)` 用の `pi` 下位部。
    inline constexpr double k_sinpi_pi_lo_f64 = 1.224646799147353207173764029458396604625692124678e-16;
    /// @brief binary64 `periodic_d2` 八分円多項式の $b^3$ 係数。
    inline constexpr double k_sinpi_c1_f64 = -5.1677127800499700292460525111835658670375e+00;
    /// @brief binary64 `periodic_d2` 八分円多項式の $b^5$ 係数。
    inline constexpr double k_sinpi_c2_f64 = 2.5501640398773454438561957236351854131279e+00;
    /// @brief binary64 `periodic_d2` 八分円多項式の $b^7$ 係数。
    inline constexpr double k_sinpi_c3_f64 = -5.9926452932079207671726659777637959571546e-01;
    /// @brief binary64 `periodic_d2` 八分円多項式の $b^9$ 係数。
    inline constexpr double k_sinpi_c4_f64 = 8.2145886611128226867461533881213807026207e-02;
    /// @brief binary64 `periodic_d2` 八分円多項式の $b^{11}$ 係数。
    inline constexpr double k_sinpi_c5_f64 = -7.3704309457143497885579480189958173437530e-03;
    /// @brief binary64 `periodic_d2` 八分円多項式の $b^{13}$ 係数。
    inline constexpr double k_sinpi_c6_f64 = 4.6630280576761252516608694265103463689505e-04;
    /// @brief binary64 `periodic_d2` 八分円多項式の $b^{15}$ 係数。
    inline constexpr double k_sinpi_c7_f64 = -2.1915353447830215882158565516244140417811e-05;

    /// @brief binary32 `periodic_d2` 八分円 `sin(pi * b)` 用の `pi` 上位部（`0x40490fdb`）。
    inline constexpr float k_sinpi_pi_hi_f32 = __builtin_bit_cast(float, std::uint32_t{0x40490fdbU});
    /// @brief binary32 `periodic_d2` 八分円 `sin(pi * b)` 用の `pi` 下位部。
    inline constexpr float k_sinpi_pi_lo_f32 = -8.742277657347586e-08F;
    /// @brief binary32 `periodic_d2` 八分円多項式の $b^3$ 係数。
    inline constexpr float k_sinpi_c1_f32 = -5.167712688446045F;
    /// @brief binary32 `periodic_d2` 八分円多項式の $b^5$ 係数。
    inline constexpr float k_sinpi_c2_f32 = 2.550163984298706F;
    /// @brief binary32 `periodic_d2` 八分円多項式の $b^7$ 係数。
    inline constexpr float k_sinpi_c3_f32 = -0.5992645025253296F;
    /// @brief binary32 `periodic_d2` 八分円多項式の $b^9$ 係数。
    inline constexpr float k_sinpi_c4_f32 = 0.08214588463306427F;

}  // namespace cxxgpr::detail::simd_math
