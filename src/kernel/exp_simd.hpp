// SPDX-License-Identifier: Apache-2.0
/// @file exp_simd.hpp
/// @brief カーネル評価向けの内部AVX-512、AVX2+FMA、SSE2およびポータブルSIMDバッチヘルパー。
/// @details AVX-512、AVX2+FMA、SSE2およびポータブルC++23スカラーフォールバックにわたり、`FastApprox`（1-2 ULP
/// Estrin）を用いた 連続列スライスプリミティブ（`scale_set_slice`、`axpy_slice`、`set_scaled_sq_diff_slice`、
/// `add_scaled_sq_diff_slice`、`set_dot_slice`、`add_dot_slice`、`exp_scaled_nonpos_in_place`、
/// および `matern_s2_in_place`）を提供します。
#pragma once

#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/leaves.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

/// @brief 内部SIMDおよびバッチカーネル評価ヘルパー。
namespace cxxgpr::detail
{

#if defined(__AVX512F__) && defined(__AVX512DQ__)

    /// @brief 有効時はFMAを用いて8本のbinary64レーンに対して `a * b + c` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 加数ベクトル。
    /// @return レーンごとの `a * b + c`。
    [[nodiscard]] inline __m512d simd_fmadd_pd(__m512d a, __m512d b, __m512d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fmadd_pd(a, b, c);
#    else
        return _mm512_add_pd(_mm512_mul_pd(a, b), c);
#    endif
    }

    /// @brief 有効時はFMAを用いて8本のbinary64レーンに対して `c - a * b` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 被減数ベクトル。
    /// @return レーンごとの `c - a * b`。
    [[nodiscard]] inline __m512d simd_fnmadd_pd(__m512d a, __m512d b, __m512d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fnmadd_pd(a, b, c);
#    else
        return _mm512_sub_pd(c, _mm512_mul_pd(a, b));
#    endif
    }

    /// @brief 有効時はFMAを用いて16本のbinary32レーンに対して `a * b + c` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 加数ベクトル。
    /// @return レーンごとの `a * b + c`。
    [[nodiscard]] inline __m512 simd_fmadd_ps(__m512 a, __m512 b, __m512 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fmadd_ps(a, b, c);
#    else
        return _mm512_add_ps(_mm512_mul_ps(a, b), c);
#    endif
    }

    /// @brief 有効時はFMAを用いて16本のbinary32レーンに対して `c - a * b` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 被減数ベクトル。
    /// @return レーンごとの `c - a * b`。
    [[nodiscard]] inline __m512 simd_fnmadd_ps(__m512 a, __m512 b, __m512 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm512_fnmadd_ps(a, b, c);
#    else
        return _mm512_sub_ps(c, _mm512_mul_ps(a, b));
#    endif
    }

    /// @brief AVX-512において8本の非正binary64レーン上で高精度11次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw パックされた8本の非正binary64指数。
    /// @return `fast_exp_f64` と一致するパックされた8本のbinary64指数値。
    [[nodiscard]] inline __m512d fast_exp_nonpos_avx512_f64(__m512d vx_raw) noexcept
    {
        const __m512d vmin_x = _mm512_set1_pd(-708.0);
        const __m512d vlog2e = _mm512_set1_pd(std::numbers::log2e);
        const __m512d vmagic = _mm512_set1_pd(6755399441055744.0);
        const __m512d vln2_hi = _mm512_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m512d vln2_lo = _mm512_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m512i v1023 = _mm512_set1_epi64(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __mmask8 vmask = _mm512_cmp_pd_mask(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m512d vx = _mm512_max_pd(vmin_x, vx_raw);
        const __m512d vd_int = simd_fmadd_pd(vx, vlog2e, vmagic);
        const __m512d vn = _mm512_sub_pd(vd_int, vmagic);
        const __m512d vg = simd_fnmadd_pd(vn, vln2_lo, simd_fnmadd_pd(vn, vln2_hi, vx));

        const __m512d vg2 = _mm512_mul_pd(vg, vg);
        const __m512d vg4 = _mm512_mul_pd(vg2, vg2);
        const __m512d vg8 = _mm512_mul_pd(vg4, vg4);

        const __m512d p01 = _mm512_add_pd(_mm512_set1_pd(c[0]), vg);
        const __m512d p23 = simd_fmadd_pd(_mm512_set1_pd(c[3]), vg, _mm512_set1_pd(c[2]));
        const __m512d p45 = simd_fmadd_pd(_mm512_set1_pd(c[5]), vg, _mm512_set1_pd(c[4]));
        const __m512d p67 = simd_fmadd_pd(_mm512_set1_pd(c[7]), vg, _mm512_set1_pd(c[6]));
        const __m512d p89 = simd_fmadd_pd(_mm512_set1_pd(c[9]), vg, _mm512_set1_pd(c[8]));
        const __m512d pab = simd_fmadd_pd(_mm512_set1_pd(c[11]), vg, _mm512_set1_pd(c[10]));

        const __m512d p03 = simd_fmadd_pd(p23, vg2, p01);
        const __m512d p47 = simd_fmadd_pd(p67, vg2, p45);
        const __m512d p8b = simd_fmadd_pd(pab, vg2, p89);
        const __m512d p07 = simd_fmadd_pd(p47, vg4, p03);
        const __m512d vp = simd_fmadd_pd(p8b, vg8, p07);

        const __m512i vexp_bits = _mm512_slli_epi64(_mm512_add_epi64(_mm512_castpd_si512(vd_int), v1023), 52);
        return _mm512_maskz_mul_pd(vmask, vp, _mm512_castsi512_pd(vexp_bits));
    }

    /// @brief AVX-512において16本の非正binary32レーン上で高精度6次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw パックされた16本の非正binary32指数。
    /// @return `fast_exp_f32` と一致するパックされた16本のbinary32指数値。
    [[nodiscard]] inline __m512 fast_exp_nonpos_avx512_f32(__m512 vx_raw) noexcept
    {
        const __m512 vmin_x = _mm512_set1_ps(-87.0F);
        const __m512 vlog2e = _mm512_set1_ps(k_fast_exp_log2e_f32);
        const __m512 vmagic = _mm512_set1_ps(12582912.0F);
        const __m512 vln2_hi = _mm512_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m512 vln2_lo = _mm512_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m512i v127 = _mm512_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __mmask16 vmask = _mm512_cmp_ps_mask(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m512 vx = _mm512_max_ps(vmin_x, vx_raw);
        const __m512 vd_int = simd_fmadd_ps(vx, vlog2e, vmagic);
        const __m512 vn = _mm512_sub_ps(vd_int, vmagic);
        const __m512 vg = simd_fnmadd_ps(vn, vln2_lo, simd_fnmadd_ps(vn, vln2_hi, vx));

        const __m512 vg2 = _mm512_mul_ps(vg, vg);
        const __m512 vg4 = _mm512_mul_ps(vg2, vg2);

        const __m512 p01 = _mm512_add_ps(_mm512_set1_ps(cf[0]), vg);
        const __m512 p23 = simd_fmadd_ps(_mm512_set1_ps(cf[3]), vg, _mm512_set1_ps(cf[2]));
        const __m512 p45 = simd_fmadd_ps(_mm512_set1_ps(cf[5]), vg, _mm512_set1_ps(cf[4]));

        const __m512 p03 = simd_fmadd_ps(p23, vg2, p01);
        const __m512 p46 = simd_fmadd_ps(_mm512_set1_ps(cf[6]), vg2, p45);
        const __m512 vp = simd_fmadd_ps(p46, vg4, p03);

        const __m512i vexp_bits = _mm512_slli_epi32(_mm512_add_epi32(_mm512_castps_si512(vd_int), v127), 23);
        return _mm512_maskz_mul_ps(vmask, vp, _mm512_castsi512_ps(vexp_bits));
    }

#endif

#ifdef __AVX2__

    /// @brief 有効時はFMA3を用いて4本のbinary64レーンに対して `a * b + c` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 加数ベクトル。
    /// @return レーンごとの `a * b + c`。
    [[nodiscard]] inline __m256d simd_fmadd_pd(__m256d a, __m256d b, __m256d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fmadd_pd(a, b, c);
#    else
        return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#    endif
    }

    /// @brief 有効時はFMA3を用いて4本のbinary64レーンに対して `c - a * b` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 被減数ベクトル。
    /// @return レーンごとの `c - a * b`。
    [[nodiscard]] inline __m256d simd_fnmadd_pd(__m256d a, __m256d b, __m256d c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fnmadd_pd(a, b, c);
#    else
        return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
#    endif
    }

    /// @brief 有効時はFMA3を用いて8本のbinary32レーンに対して `a * b + c` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 加数ベクトル。
    /// @return レーンごとの `a * b + c`。
    [[nodiscard]] inline __m256 simd_fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fmadd_ps(a, b, c);
#    else
        return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#    endif
    }

    /// @brief 有効時はFMA3を用いて8本のbinary32レーンに対して `c - a * b` を計算します。
    /// @param[in] a 第1乗数ベクトル。
    /// @param[in] b 第2乗数ベクトル。
    /// @param[in] c 被減数ベクトル。
    /// @return レーンごとの `c - a * b`。
    [[nodiscard]] inline __m256 simd_fnmadd_ps(__m256 a, __m256 b, __m256 c) noexcept
    {
#    if defined(__FMA__) || defined(_MSC_VER)
        return _mm256_fnmadd_ps(a, b, c);
#    else
        return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#    endif
    }

    /// @brief AVX2+FMAにおいて4本の非正binary64レーン上で高精度11次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw パックされた4本の非正binary64指数。
    /// @return `fast_exp_f64` と一致するパックされた4本のbinary64指数値。
    [[nodiscard]] inline __m256d fast_exp_nonpos_avx2_f64(__m256d vx_raw) noexcept
    {
        const __m256d vmin_x = _mm256_set1_pd(-708.0);
        const __m256d vlog2e = _mm256_set1_pd(std::numbers::log2e);
        const __m256d vmagic = _mm256_set1_pd(6755399441055744.0);
        const __m256d vln2_hi = _mm256_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m256d vln2_lo = _mm256_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m256i v1023 = _mm256_set1_epi64x(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __m256d vmask = _mm256_cmp_pd(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m256d vx = _mm256_max_pd(vmin_x, vx_raw);
        const __m256d vd_int = simd_fmadd_pd(vx, vlog2e, vmagic);
        const __m256d vn = _mm256_sub_pd(vd_int, vmagic);
        const __m256d vg = simd_fnmadd_pd(vn, vln2_lo, simd_fnmadd_pd(vn, vln2_hi, vx));

        const __m256d vg2 = _mm256_mul_pd(vg, vg);
        const __m256d vg4 = _mm256_mul_pd(vg2, vg2);
        const __m256d vg8 = _mm256_mul_pd(vg4, vg4);

        const __m256d p01 = _mm256_add_pd(_mm256_set1_pd(c[0]), vg);
        const __m256d p23 = simd_fmadd_pd(_mm256_set1_pd(c[3]), vg, _mm256_set1_pd(c[2]));
        const __m256d p45 = simd_fmadd_pd(_mm256_set1_pd(c[5]), vg, _mm256_set1_pd(c[4]));
        const __m256d p67 = simd_fmadd_pd(_mm256_set1_pd(c[7]), vg, _mm256_set1_pd(c[6]));
        const __m256d p89 = simd_fmadd_pd(_mm256_set1_pd(c[9]), vg, _mm256_set1_pd(c[8]));
        const __m256d pab = simd_fmadd_pd(_mm256_set1_pd(c[11]), vg, _mm256_set1_pd(c[10]));

        const __m256d p03 = simd_fmadd_pd(p23, vg2, p01);
        const __m256d p47 = simd_fmadd_pd(p67, vg2, p45);
        const __m256d p8b = simd_fmadd_pd(pab, vg2, p89);
        const __m256d p07 = simd_fmadd_pd(p47, vg4, p03);
        const __m256d vp = simd_fmadd_pd(p8b, vg8, p07);

        const __m256i vexp_bits = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(vd_int), v1023), 52);
        return _mm256_and_pd(_mm256_mul_pd(vp, _mm256_castsi256_pd(vexp_bits)), vmask);
    }

    /// @brief 2本のインターリーブされたAVX2 binary64ベクトル上で高精度11次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw0 第1のパックされた非正binary64指数ベクトル。
    /// @param[in] vx_raw1 第2のパックされた非正binary64指数ベクトル。
    /// @param[out] out0 `vx_raw0` に対応する指数値。
    /// @param[out] out1 `vx_raw1` に対応する指数値。
    inline void fast_exp_nonpos_avx2_f64_x2(__m256d vx_raw0, __m256d vx_raw1, __m256d& out0, __m256d& out1) noexcept
    {
        const __m256d vmin_x = _mm256_set1_pd(-708.0);
        const __m256d vlog2e = _mm256_set1_pd(std::numbers::log2e);
        const __m256d vmagic = _mm256_set1_pd(6755399441055744.0);
        const __m256d vln2_hi = _mm256_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m256d vln2_lo = _mm256_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m256i v1023 = _mm256_set1_epi64x(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __m256d vmask0 = _mm256_cmp_pd(vx_raw0, vmin_x, _CMP_NLT_UQ);
        const __m256d vmask1 = _mm256_cmp_pd(vx_raw1, vmin_x, _CMP_NLT_UQ);
        const __m256d vx0 = _mm256_max_pd(vmin_x, vx_raw0);
        const __m256d vx1 = _mm256_max_pd(vmin_x, vx_raw1);

        const __m256d vd0 = simd_fmadd_pd(vx0, vlog2e, vmagic);
        const __m256d vd1 = simd_fmadd_pd(vx1, vlog2e, vmagic);
        const __m256d vn0 = _mm256_sub_pd(vd0, vmagic);
        const __m256d vn1 = _mm256_sub_pd(vd1, vmagic);
        const __m256d vg0 = simd_fnmadd_pd(vn0, vln2_lo, simd_fnmadd_pd(vn0, vln2_hi, vx0));
        const __m256d vg1 = simd_fnmadd_pd(vn1, vln2_lo, simd_fnmadd_pd(vn1, vln2_hi, vx1));

        const __m256d vg2_0 = _mm256_mul_pd(vg0, vg0);
        const __m256d vg2_1 = _mm256_mul_pd(vg1, vg1);
        const __m256d vg4_0 = _mm256_mul_pd(vg2_0, vg2_0);
        const __m256d vg4_1 = _mm256_mul_pd(vg2_1, vg2_1);
        const __m256d vg8_0 = _mm256_mul_pd(vg4_0, vg4_0);
        const __m256d vg8_1 = _mm256_mul_pd(vg4_1, vg4_1);

        const __m256d vc0 = _mm256_set1_pd(c[0]);
        const __m256d p01_0 = _mm256_add_pd(vc0, vg0);
        const __m256d p01_1 = _mm256_add_pd(vc0, vg1);
        const __m256d vc2 = _mm256_set1_pd(c[2]);
        const __m256d vc3 = _mm256_set1_pd(c[3]);
        const __m256d p23_0 = simd_fmadd_pd(vc3, vg0, vc2);
        const __m256d p23_1 = simd_fmadd_pd(vc3, vg1, vc2);
        const __m256d vc4 = _mm256_set1_pd(c[4]);
        const __m256d vc5 = _mm256_set1_pd(c[5]);
        const __m256d p45_0 = simd_fmadd_pd(vc5, vg0, vc4);
        const __m256d p45_1 = simd_fmadd_pd(vc5, vg1, vc4);
        const __m256d vc6 = _mm256_set1_pd(c[6]);
        const __m256d vc7 = _mm256_set1_pd(c[7]);
        const __m256d p67_0 = simd_fmadd_pd(vc7, vg0, vc6);
        const __m256d p67_1 = simd_fmadd_pd(vc7, vg1, vc6);
        const __m256d vc8 = _mm256_set1_pd(c[8]);
        const __m256d vc9 = _mm256_set1_pd(c[9]);
        const __m256d p89_0 = simd_fmadd_pd(vc9, vg0, vc8);
        const __m256d p89_1 = simd_fmadd_pd(vc9, vg1, vc8);
        const __m256d vc10 = _mm256_set1_pd(c[10]);
        const __m256d vc11 = _mm256_set1_pd(c[11]);
        const __m256d pab_0 = simd_fmadd_pd(vc11, vg0, vc10);
        const __m256d pab_1 = simd_fmadd_pd(vc11, vg1, vc10);

        const __m256d p03_0 = simd_fmadd_pd(p23_0, vg2_0, p01_0);
        const __m256d p03_1 = simd_fmadd_pd(p23_1, vg2_1, p01_1);
        const __m256d p47_0 = simd_fmadd_pd(p67_0, vg2_0, p45_0);
        const __m256d p47_1 = simd_fmadd_pd(p67_1, vg2_1, p45_1);
        const __m256d p8b_0 = simd_fmadd_pd(pab_0, vg2_0, p89_0);
        const __m256d p8b_1 = simd_fmadd_pd(pab_1, vg2_1, p89_1);

        const __m256d p07_0 = simd_fmadd_pd(p47_0, vg4_0, p03_0);
        const __m256d p07_1 = simd_fmadd_pd(p47_1, vg4_1, p03_1);
        const __m256d vp0 = simd_fmadd_pd(p8b_0, vg8_0, p07_0);
        const __m256d vp1 = simd_fmadd_pd(p8b_1, vg8_1, p07_1);

        const __m256i vexp0 = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(vd0), v1023), 52);
        const __m256i vexp1 = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(vd1), v1023), 52);
        out0 = _mm256_and_pd(_mm256_mul_pd(vp0, _mm256_castsi256_pd(vexp0)), vmask0);
        out1 = _mm256_and_pd(_mm256_mul_pd(vp1, _mm256_castsi256_pd(vexp1)), vmask1);
    }

    /// @brief AVX2+FMAにおいて8本の非正binary32レーン上で高精度6次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw パックされた8本の非正binary32指数。
    /// @return `fast_exp_f32` と一致するパックされた8本のbinary32指数値。
    [[nodiscard]] inline __m256 fast_exp_nonpos_avx2_f32(__m256 vx_raw) noexcept
    {
        const __m256 vmin_x = _mm256_set1_ps(-87.0F);
        const __m256 vlog2e = _mm256_set1_ps(k_fast_exp_log2e_f32);
        const __m256 vmagic = _mm256_set1_ps(12582912.0F);
        const __m256 vln2_hi = _mm256_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m256 vln2_lo = _mm256_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m256i v127 = _mm256_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __m256 vmask = _mm256_cmp_ps(vx_raw, vmin_x, _CMP_NLT_UQ);
        const __m256 vx = _mm256_max_ps(vmin_x, vx_raw);
        const __m256 vd_int = simd_fmadd_ps(vx, vlog2e, vmagic);
        const __m256 vn = _mm256_sub_ps(vd_int, vmagic);
        const __m256 vg = simd_fnmadd_ps(vn, vln2_lo, simd_fnmadd_ps(vn, vln2_hi, vx));

        const __m256 vg2 = _mm256_mul_ps(vg, vg);
        const __m256 vg4 = _mm256_mul_ps(vg2, vg2);

        const __m256 p01 = _mm256_add_ps(_mm256_set1_ps(cf[0]), vg);
        const __m256 p23 = simd_fmadd_ps(_mm256_set1_ps(cf[3]), vg, _mm256_set1_ps(cf[2]));
        const __m256 p45 = simd_fmadd_ps(_mm256_set1_ps(cf[5]), vg, _mm256_set1_ps(cf[4]));

        const __m256 p03 = simd_fmadd_ps(p23, vg2, p01);
        const __m256 p46 = simd_fmadd_ps(_mm256_set1_ps(cf[6]), vg2, p45);
        const __m256 vp = simd_fmadd_ps(p46, vg4, p03);

        const __m256i vexp_bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(vd_int), v127), 23);
        return _mm256_and_ps(_mm256_mul_ps(vp, _mm256_castsi256_ps(vexp_bits)), vmask);
    }

    /// @brief 2本のインターリーブされたAVX2 binary32ベクトル上で高精度6次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw0 第1のパックされた非正binary32指数ベクトル。
    /// @param[in] vx_raw1 第2のパックされた非正binary32指数ベクトル。
    /// @param[out] out0 `vx_raw0` に対応する指数値。
    /// @param[out] out1 `vx_raw1` に対応する指数値。
    inline void fast_exp_nonpos_avx2_f32_x2(__m256 vx_raw0, __m256 vx_raw1, __m256& out0, __m256& out1) noexcept
    {
        const __m256 vmin_x = _mm256_set1_ps(-87.0F);
        const __m256 vlog2e = _mm256_set1_ps(k_fast_exp_log2e_f32);
        const __m256 vmagic = _mm256_set1_ps(12582912.0F);
        const __m256 vln2_hi = _mm256_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m256 vln2_lo = _mm256_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m256i v127 = _mm256_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __m256 vmask0 = _mm256_cmp_ps(vx_raw0, vmin_x, _CMP_NLT_UQ);
        const __m256 vmask1 = _mm256_cmp_ps(vx_raw1, vmin_x, _CMP_NLT_UQ);
        const __m256 vx0 = _mm256_max_ps(vmin_x, vx_raw0);
        const __m256 vx1 = _mm256_max_ps(vmin_x, vx_raw1);

        const __m256 vd0 = simd_fmadd_ps(vx0, vlog2e, vmagic);
        const __m256 vd1 = simd_fmadd_ps(vx1, vlog2e, vmagic);
        const __m256 vn0 = _mm256_sub_ps(vd0, vmagic);
        const __m256 vn1 = _mm256_sub_ps(vd1, vmagic);
        const __m256 vg0 = simd_fnmadd_ps(vn0, vln2_lo, simd_fnmadd_ps(vn0, vln2_hi, vx0));
        const __m256 vg1 = simd_fnmadd_ps(vn1, vln2_lo, simd_fnmadd_ps(vn1, vln2_hi, vx1));

        const __m256 vg2_0 = _mm256_mul_ps(vg0, vg0);
        const __m256 vg2_1 = _mm256_mul_ps(vg1, vg1);
        const __m256 vg4_0 = _mm256_mul_ps(vg2_0, vg2_0);
        const __m256 vg4_1 = _mm256_mul_ps(vg2_1, vg2_1);

        const __m256 vc0 = _mm256_set1_ps(cf[0]);
        const __m256 p01_0 = _mm256_add_ps(vc0, vg0);
        const __m256 p01_1 = _mm256_add_ps(vc0, vg1);
        const __m256 vc2 = _mm256_set1_ps(cf[2]);
        const __m256 vc3 = _mm256_set1_ps(cf[3]);
        const __m256 p23_0 = simd_fmadd_ps(vc3, vg0, vc2);
        const __m256 p23_1 = simd_fmadd_ps(vc3, vg1, vc2);
        const __m256 vc4 = _mm256_set1_ps(cf[4]);
        const __m256 vc5 = _mm256_set1_ps(cf[5]);
        const __m256 p45_0 = simd_fmadd_ps(vc5, vg0, vc4);
        const __m256 p45_1 = simd_fmadd_ps(vc5, vg1, vc4);
        const __m256 vc6 = _mm256_set1_ps(cf[6]);

        const __m256 p03_0 = simd_fmadd_ps(p23_0, vg2_0, p01_0);
        const __m256 p03_1 = simd_fmadd_ps(p23_1, vg2_1, p01_1);
        const __m256 p46_0 = simd_fmadd_ps(vc6, vg2_0, p45_0);
        const __m256 p46_1 = simd_fmadd_ps(vc6, vg2_1, p45_1);
        const __m256 vp0 = simd_fmadd_ps(p46_0, vg4_0, p03_0);
        const __m256 vp1 = simd_fmadd_ps(p46_1, vg4_1, p03_1);

        const __m256i vexp0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(vd0), v127), 23);
        const __m256i vexp1 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(vd1), v127), 23);
        out0 = _mm256_and_ps(_mm256_mul_ps(vp0, _mm256_castsi256_ps(vexp0)), vmask0);
        out1 = _mm256_and_ps(_mm256_mul_ps(vp1, _mm256_castsi256_ps(vexp1)), vmask1);
    }

#endif

#if defined(_M_X64) || defined(__x86_64__)

    /// @brief SSE2において2本の非正binary64レーン上で高精度11次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw パックされた2本の非正binary64指数。
    /// @return `fast_exp_f64` と一致するパックされた2本のbinary64指数値。
    [[nodiscard]] inline __m128d fast_exp_nonpos_sse2_f64(__m128d vx_raw) noexcept
    {
        const __m128d vmin_x = _mm_set1_pd(-708.0);
        const __m128d vlog2e = _mm_set1_pd(std::numbers::log2e);
        const __m128d vmagic = _mm_set1_pd(6755399441055744.0);
        const __m128d vln2_hi = _mm_set1_pd(k_fast_exp_ln2_hi_f64);
        const __m128d vln2_lo = _mm_set1_pd(k_fast_exp_ln2_lo_f64);
        const __m128i v1023 = _mm_set1_epi64x(1023LL);
        const auto& c = k_fast_exp_poly_f64;

        const __m128d vmask = _mm_cmpnlt_pd(vx_raw, vmin_x);
        const __m128d vx = _mm_max_pd(vmin_x, vx_raw);
        const __m128d vd_int = _mm_add_pd(_mm_mul_pd(vx, vlog2e), vmagic);
        const __m128d vn = _mm_sub_pd(vd_int, vmagic);
        const __m128d vg = _mm_sub_pd(_mm_sub_pd(vx, _mm_mul_pd(vn, vln2_hi)), _mm_mul_pd(vn, vln2_lo));

        const __m128d vg2 = _mm_mul_pd(vg, vg);
        const __m128d vg4 = _mm_mul_pd(vg2, vg2);
        const __m128d vg8 = _mm_mul_pd(vg4, vg4);

        const __m128d p01 = _mm_add_pd(_mm_set1_pd(c[0]), vg);
        const __m128d p23 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[3]), vg), _mm_set1_pd(c[2]));
        const __m128d p45 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[5]), vg), _mm_set1_pd(c[4]));
        const __m128d p67 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[7]), vg), _mm_set1_pd(c[6]));
        const __m128d p89 = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[9]), vg), _mm_set1_pd(c[8]));
        const __m128d pab = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c[11]), vg), _mm_set1_pd(c[10]));

        const __m128d p03 = _mm_add_pd(_mm_mul_pd(p23, vg2), p01);
        const __m128d p47 = _mm_add_pd(_mm_mul_pd(p67, vg2), p45);
        const __m128d p8b = _mm_add_pd(_mm_mul_pd(pab, vg2), p89);
        const __m128d p07 = _mm_add_pd(_mm_mul_pd(p47, vg4), p03);
        const __m128d vp = _mm_add_pd(_mm_mul_pd(p8b, vg8), p07);

        const __m128i vexp_bits = _mm_slli_epi64(_mm_add_epi64(_mm_castpd_si128(vd_int), v1023), 52);
        return _mm_and_pd(_mm_mul_pd(vp, _mm_castsi128_pd(vexp_bits)), vmask);
    }

    /// @brief SSE2において4本の非正binary32レーン上で高精度6次ミニマックス近似 `exp(x)` を評価します。
    /// @param[in] vx_raw パックされた4本の非正binary32指数。
    /// @return `fast_exp_f32` と一致するパックされた4本のbinary32指数値。
    [[nodiscard]] inline __m128 fast_exp_nonpos_sse2_f32(__m128 vx_raw) noexcept
    {
        const __m128 vmin_x = _mm_set1_ps(-87.0F);
        const __m128 vlog2e = _mm_set1_ps(k_fast_exp_log2e_f32);
        const __m128 vmagic = _mm_set1_ps(12582912.0F);
        const __m128 vln2_hi = _mm_set1_ps(k_fast_exp_ln2_hi_f32);
        const __m128 vln2_lo = _mm_set1_ps(k_fast_exp_ln2_lo_f32);
        const __m128i v127 = _mm_set1_epi32(127);
        const auto& cf = k_fast_exp_poly_f32;

        const __m128 vmask = _mm_cmpnlt_ps(vx_raw, vmin_x);
        const __m128 vx = _mm_max_ps(vmin_x, vx_raw);
        const __m128 vd_int = _mm_add_ps(_mm_mul_ps(vx, vlog2e), vmagic);
        const __m128 vn = _mm_sub_ps(vd_int, vmagic);
        const __m128 vg = _mm_sub_ps(_mm_sub_ps(vx, _mm_mul_ps(vn, vln2_hi)), _mm_mul_ps(vn, vln2_lo));

        const __m128 vg2 = _mm_mul_ps(vg, vg);
        const __m128 vg4 = _mm_mul_ps(vg2, vg2);

        const __m128 p01 = _mm_add_ps(_mm_set1_ps(cf[0]), vg);
        const __m128 p23 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(cf[3]), vg), _mm_set1_ps(cf[2]));
        const __m128 p45 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(cf[5]), vg), _mm_set1_ps(cf[4]));

        const __m128 p03 = _mm_add_ps(_mm_mul_ps(p23, vg2), p01);
        const __m128 p46 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(cf[6]), vg2), p45);
        const __m128 vp = _mm_add_ps(_mm_mul_ps(p46, vg4), p03);

        const __m128i vexp_bits = _mm_slli_epi32(_mm_add_epi32(_mm_castps_si128(vd_int), v127), 23);
        return _mm_and_ps(_mm_mul_ps(vp, _mm_castsi128_ps(vexp_bits)), vmask);
    }

#endif

    /// @brief 連続スライス `ptr[0..len)` の全binary64要素が有限値かを検証します。
    /// @details 4重展開ブランチレスSIMD指数マスク検証（AVX-512 / AVX2 / SSE2）とIEEE 754 `std::isfinite` の
    /// 末尾処理を用い、正規化数・ゼロ・非正規化数を通過させ、NaNおよび+/-Infでは `false` を返します。
    /// @param[in] ptr 連続binary64スライスの先頭ポインタ（`len == 0` の場合のみ `nullptr` を許容）。
    /// @param[in] len 検査する連続要素数。
    /// @return `ptr[0..len)` の全要素が有限である場合のみ `true`。
    [[nodiscard]] bool all_finite_slice(const double* ptr, std::size_t len) noexcept;

    /// @brief 連続スライス `ptr[0..len)` の全binary32要素が有限値かを検証します。
    /// @details 4重展開ブランチレスSIMD指数マスク検証（AVX-512 / AVX2 / SSE2）とIEEE 754 `std::isfinite` の
    /// 末尾処理を用い、正規化数・ゼロ・非正規化数を通過させ、NaNおよび+/-Infでは `false` を返します。
    /// @param[in] ptr 連続binary32スライスの先頭ポインタ（`len == 0` の場合のみ `nullptr` を許容）。
    /// @param[in] len 検査する連続要素数。
    /// @return `ptr[0..len)` の全要素が有限である場合のみ `true`。
    [[nodiscard]] bool all_finite_slice(const float* ptr, std::size_t len) noexcept;

    /// @brief 長さ `len` の連続スライスに対して `dst[k] = src[k] * weight` を代入します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[out] dst 長さ `len` 以上の出力バッファ。
    /// @param[in] src 長さ `len` 以上の入力バッファ。
    /// @param[in] weight 各要素に適用するスカラー乗数。
    /// @param[in] len 処理する連続要素数。
    template <KernelScalarConcept T>
    inline void scale_set_slice(T* dst, const T* src, T weight, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vw = _mm512_set1_pd(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    _mm512_storeu_pd(dst + k, _mm512_mul_pd(_mm512_loadu_pd(src + k), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vw = _mm256_set1_pd(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    _mm256_storeu_pd(dst + k, _mm256_mul_pd(_mm256_loadu_pd(src + k), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vw = _mm_set1_pd(weight);
                for (; k + 2U <= len; k += 2U)
                {
                    _mm_storeu_pd(dst + k, _mm_mul_pd(_mm_loadu_pd(src + k), vw));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vw = _mm512_set1_ps(weight);
                for (; k + 16U <= len; k += 16U)
                {
                    _mm512_storeu_ps(dst + k, _mm512_mul_ps(_mm512_loadu_ps(src + k), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vw = _mm256_set1_ps(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_loadu_ps(src + k), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vw = _mm_set1_ps(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    _mm_storeu_ps(dst + k, _mm_mul_ps(_mm_loadu_ps(src + k), vw));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            dst[k] = src[k] * weight;
        }
    }

    /// @brief 長さ `len` の連続スライスに対して `dst[k] += src[k] * weight` を累積加算します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] dst 長さ `len` 以上の累算バッファ。
    /// @param[in] src 長さ `len` 以上の加数バッファ。
    /// @param[in] weight `src` に適用するスカラー乗数。
    /// @param[in] len 累積する連続要素数。
    template <KernelScalarConcept T> inline void axpy_slice(T* dst, const T* src, T weight, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vw = _mm512_set1_pd(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vd = _mm512_loadu_pd(dst + k);
                    const __m512d vs = _mm512_loadu_pd(src + k);
                    _mm512_storeu_pd(dst + k, simd_fmadd_pd(vs, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vw = _mm256_set1_pd(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd = _mm256_loadu_pd(dst + k);
                    const __m256d vs = _mm256_loadu_pd(src + k);
                    _mm256_storeu_pd(dst + k, simd_fmadd_pd(vs, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vw = _mm_set1_pd(weight);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vd = _mm_loadu_pd(dst + k);
                    const __m128d vs = _mm_loadu_pd(src + k);
                    _mm_storeu_pd(dst + k, _mm_add_pd(vd, _mm_mul_pd(vs, vw)));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vw = _mm512_set1_ps(weight);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vd = _mm512_loadu_ps(dst + k);
                    const __m512 vs = _mm512_loadu_ps(src + k);
                    _mm512_storeu_ps(dst + k, simd_fmadd_ps(vs, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vw = _mm256_set1_ps(weight);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd = _mm256_loadu_ps(dst + k);
                    const __m256 vs = _mm256_loadu_ps(src + k);
                    _mm256_storeu_ps(dst + k, simd_fmadd_ps(vs, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vw = _mm_set1_ps(weight);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_loadu_ps(dst + k);
                    const __m128 vs = _mm_loadu_ps(src + k);
                    _mm_storeu_ps(dst + k, _mm_add_ps(vd, _mm_mul_ps(vs, vw)));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            dst[k] += src[k] * weight;
        }
    }

    /// @brief 1本の連続特徴列スライスに沿って `dst[k] = (x[k] - x_ref)^2 * inv_ell2` を代入します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[out] dst 長さ `len` 以上の出力バッファ。
    /// @param[in] x 特徴座標の連続列スライス。
    /// @param[in] x_ref `x` の各要素から減算する基準座標。
    /// @param[in] inv_ell2 非負のスカラー乗数 `1 / ell^2`（重みなし二乗距離の場合は `1`）。
    /// @param[in] len スライス内の要素数。
    template <KernelScalarConcept T>
    inline void set_scaled_sq_diff_slice(T* dst, const T* x, T x_ref, T inv_ell2, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vref = _mm512_set1_pd(x_ref);
                const __m512d vw = _mm512_set1_pd(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(x + k), vref);
                    _mm512_storeu_pd(dst + k, _mm512_mul_pd(_mm512_mul_pd(diff, diff), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vref = _mm256_set1_pd(x_ref);
                const __m256d vw = _mm256_set1_pd(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d diff = _mm256_sub_pd(_mm256_loadu_pd(x + k), vref);
                    _mm256_storeu_pd(dst + k, _mm256_mul_pd(_mm256_mul_pd(diff, diff), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vref = _mm_set1_pd(x_ref);
                const __m128d vw = _mm_set1_pd(inv_ell2);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d diff = _mm_sub_pd(_mm_loadu_pd(x + k), vref);
                    _mm_storeu_pd(dst + k, _mm_mul_pd(_mm_mul_pd(diff, diff), vw));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vref = _mm512_set1_ps(x_ref);
                const __m512 vw = _mm512_set1_ps(inv_ell2);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + k), vref);
                    _mm512_storeu_ps(dst + k, _mm512_mul_ps(_mm512_mul_ps(diff, diff), vw));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vref = _mm256_set1_ps(x_ref);
                const __m256 vw = _mm256_set1_ps(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + k), vref);
                    _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_mul_ps(diff, diff), vw));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vref = _mm_set1_ps(x_ref);
                const __m128 vw = _mm_set1_ps(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 diff = _mm_sub_ps(_mm_loadu_ps(x + k), vref);
                    _mm_storeu_ps(dst + k, _mm_mul_ps(_mm_mul_ps(diff, diff), vw));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            const T diff = x[k] - x_ref;
            dst[k] = (diff * diff) * inv_ell2;
        }
    }

    /// @brief 1本の連続特徴列スライスに沿って `dst[k] += (x[k] - x_ref)^2 * inv_ell2` を累積加算します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] dst 長さ `len` 以上の累算バッファ。
    /// @param[in] x 特徴座標の連続列スライス。
    /// @param[in] x_ref `x` の各要素から減算する基準座標。
    /// @param[in] inv_ell2 非負のスカラー乗数 `1 / ell^2`（重みなし二乗距離の場合は `1`）。
    /// @param[in] len スライス内の要素数。
    template <KernelScalarConcept T>
    inline void add_scaled_sq_diff_slice(T* dst, const T* x, T x_ref, T inv_ell2, std::size_t len) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vref = _mm512_set1_pd(x_ref);
                const __m512d vw = _mm512_set1_pd(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vd = _mm512_loadu_pd(dst + k);
                    const __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(x + k), vref);
                    const __m512d sq = _mm512_mul_pd(diff, diff);
                    _mm512_storeu_pd(dst + k, simd_fmadd_pd(sq, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vref = _mm256_set1_pd(x_ref);
                const __m256d vw = _mm256_set1_pd(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd = _mm256_loadu_pd(dst + k);
                    const __m256d diff = _mm256_sub_pd(_mm256_loadu_pd(x + k), vref);
                    const __m256d sq = _mm256_mul_pd(diff, diff);
                    _mm256_storeu_pd(dst + k, simd_fmadd_pd(sq, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vref = _mm_set1_pd(x_ref);
                const __m128d vw = _mm_set1_pd(inv_ell2);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vd = _mm_loadu_pd(dst + k);
                    const __m128d diff = _mm_sub_pd(_mm_loadu_pd(x + k), vref);
                    const __m128d sq = _mm_mul_pd(_mm_mul_pd(diff, diff), vw);
                    _mm_storeu_pd(dst + k, _mm_add_pd(vd, sq));
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vref = _mm512_set1_ps(x_ref);
                const __m512 vw = _mm512_set1_ps(inv_ell2);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vd = _mm512_loadu_ps(dst + k);
                    const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + k), vref);
                    const __m512 sq = _mm512_mul_ps(diff, diff);
                    _mm512_storeu_ps(dst + k, simd_fmadd_ps(sq, vw, vd));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vref = _mm256_set1_ps(x_ref);
                const __m256 vw = _mm256_set1_ps(inv_ell2);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd = _mm256_loadu_ps(dst + k);
                    const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + k), vref);
                    const __m256 sq = _mm256_mul_ps(diff, diff);
                    _mm256_storeu_ps(dst + k, simd_fmadd_ps(sq, vw, vd));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vref = _mm_set1_ps(x_ref);
                const __m128 vw = _mm_set1_ps(inv_ell2);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_loadu_ps(dst + k);
                    const __m128 diff = _mm_sub_ps(_mm_loadu_ps(x + k), vref);
                    const __m128 sq = _mm_mul_ps(_mm_mul_ps(diff, diff), vw);
                    _mm_storeu_ps(dst + k, _mm_add_ps(vd, sq));
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            const T diff = x[k] - x_ref;
            dst[k] += (diff * diff) * inv_ell2;
        }
    }

    /// @brief 内積スライスの初期特徴次元に対して `dst[k] = x[k] * x_ref` を代入します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[out] dst 長さ `len` 以上の出力バッファ。
    /// @param[in] x 特徴座標の連続列スライス。
    /// @param[in] x_ref `x` の各要素に乗算する基準座標。
    /// @param[in] len スライス内の要素数。
    template <KernelScalarConcept T> inline void set_dot_slice(T* dst, const T* x, T x_ref, std::size_t len) noexcept
    {
        scale_set_slice(dst, x, x_ref, len);
    }

    /// @brief 内積スライスの後続特徴次元に対して `dst[k] += x[k] * x_ref` を累積加算します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] dst 長さ `len` 以上の累算バッファ。
    /// @param[in] x 特徴座標の連続列スライス。
    /// @param[in] x_ref `x` の各要素に乗算する基準座標。
    /// @param[in] len スライス内の要素数。
    template <KernelScalarConcept T> inline void add_dot_slice(T* dst, const T* x, T x_ref, std::size_t len) noexcept
    {
        axpy_slice(dst, x, x_ref, len);
    }

    /// @brief 4本の連続スライスを一括で `dst[k] += s0[k]*w0 + s1[k]*w1 + s2[k]*w2 + s3[k]*w3` と累積加算します。
    /// @details 出力バッファ `dst` のロード/ストアを 4 次元あたり 1 回に集約し、高次元時の L1
    /// キャッシュ帯域消費を削減します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] dst 長さ `len` 以上の累積先バッファ。
    /// @param[in] s0 第1入力スライス。
    /// @param[in] w0 第1スライスのスカラー重み。
    /// @param[in] s1 第2入力スライス。
    /// @param[in] w1 第2スライスのスカラー重み。
    /// @param[in] s2 第3入力スライス。
    /// @param[in] w2 第3スライスのスカラー重み。
    /// @param[in] s3 第4入力スライス。
    /// @param[in] w3 第4スライスのスカラー重み。
    /// @param[in] len 処理する連続要素数。
    template <KernelScalarConcept T>
    inline void axpy_slice_4(
        T* dst, const T* s0, T w0, const T* s1, T w1, const T* s2, T w2, const T* s3, T w3, std::size_t len
    ) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vw0 = _mm512_set1_pd(w0);
                const __m512d vw1 = _mm512_set1_pd(w1);
                const __m512d vw2 = _mm512_set1_pd(w2);
                const __m512d vw3 = _mm512_set1_pd(w3);
                for (; k + 8U <= len; k += 8U)
                {
                    __m512d vd = _mm512_loadu_pd(dst + k);
                    vd = _mm512_fmadd_pd(_mm512_loadu_pd(s0 + k), vw0, vd);
                    vd = _mm512_fmadd_pd(_mm512_loadu_pd(s1 + k), vw1, vd);
                    vd = _mm512_fmadd_pd(_mm512_loadu_pd(s2 + k), vw2, vd);
                    vd = _mm512_fmadd_pd(_mm512_loadu_pd(s3 + k), vw3, vd);
                    _mm512_storeu_pd(dst + k, vd);
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vw0 = _mm256_set1_pd(w0);
                const __m256d vw1 = _mm256_set1_pd(w1);
                const __m256d vw2 = _mm256_set1_pd(w2);
                const __m256d vw3 = _mm256_set1_pd(w3);
                for (; k + 4U <= len; k += 4U)
                {
                    __m256d vd = _mm256_loadu_pd(dst + k);
                    vd = simd_fmadd_pd(_mm256_loadu_pd(s0 + k), vw0, vd);
                    vd = simd_fmadd_pd(_mm256_loadu_pd(s1 + k), vw1, vd);
                    vd = simd_fmadd_pd(_mm256_loadu_pd(s2 + k), vw2, vd);
                    vd = simd_fmadd_pd(_mm256_loadu_pd(s3 + k), vw3, vd);
                    _mm256_storeu_pd(dst + k, vd);
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vw0 = _mm_set1_pd(w0);
                const __m128d vw1 = _mm_set1_pd(w1);
                const __m128d vw2 = _mm_set1_pd(w2);
                const __m128d vw3 = _mm_set1_pd(w3);
                for (; k + 2U <= len; k += 2U)
                {
                    __m128d vd = _mm_loadu_pd(dst + k);
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_loadu_pd(s0 + k), vw0));
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_loadu_pd(s1 + k), vw1));
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_loadu_pd(s2 + k), vw2));
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_loadu_pd(s3 + k), vw3));
                    _mm_storeu_pd(dst + k, vd);
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vw0 = _mm512_set1_ps(w0);
                const __m512 vw1 = _mm512_set1_ps(w1);
                const __m512 vw2 = _mm512_set1_ps(w2);
                const __m512 vw3 = _mm512_set1_ps(w3);
                for (; k + 16U <= len; k += 16U)
                {
                    __m512 vd = _mm512_loadu_ps(dst + k);
                    vd = _mm512_fmadd_ps(_mm512_loadu_ps(s0 + k), vw0, vd);
                    vd = _mm512_fmadd_ps(_mm512_loadu_ps(s1 + k), vw1, vd);
                    vd = _mm512_fmadd_ps(_mm512_loadu_ps(s2 + k), vw2, vd);
                    vd = _mm512_fmadd_ps(_mm512_loadu_ps(s3 + k), vw3, vd);
                    _mm512_storeu_ps(dst + k, vd);
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vw0 = _mm256_set1_ps(w0);
                const __m256 vw1 = _mm256_set1_ps(w1);
                const __m256 vw2 = _mm256_set1_ps(w2);
                const __m256 vw3 = _mm256_set1_ps(w3);
                for (; k + 8U <= len; k += 8U)
                {
                    __m256 vd = _mm256_loadu_ps(dst + k);
                    vd = simd_fmadd_ps(_mm256_loadu_ps(s0 + k), vw0, vd);
                    vd = simd_fmadd_ps(_mm256_loadu_ps(s1 + k), vw1, vd);
                    vd = simd_fmadd_ps(_mm256_loadu_ps(s2 + k), vw2, vd);
                    vd = simd_fmadd_ps(_mm256_loadu_ps(s3 + k), vw3, vd);
                    _mm256_storeu_ps(dst + k, vd);
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vw0 = _mm_set1_ps(w0);
                const __m128 vw1 = _mm_set1_ps(w1);
                const __m128 vw2 = _mm_set1_ps(w2);
                const __m128 vw3 = _mm_set1_ps(w3);
                for (; k + 4U <= len; k += 4U)
                {
                    __m128 vd = _mm_loadu_ps(dst + k);
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_loadu_ps(s0 + k), vw0));
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_loadu_ps(s1 + k), vw1));
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_loadu_ps(s2 + k), vw2));
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_loadu_ps(s3 + k), vw3));
                    _mm_storeu_ps(dst + k, vd);
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            dst[k] += (s0[k] * w0) + (s1[k] * w1) + (s2[k] * w2) + (s3[k] * w3);
        }
    }

    /// @brief 4本の連続特徴列スライスを一括で `dst[k] += sum_{m=0..3} (x_m[k] - r_m)^2 * w_m` と累積加算します。
    /// @details 出力バッファ `dst` のロード/ストアを 4 次元あたり 1 回に集約します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] dst 長さ `len` 以上の累積先バッファ。
    /// @param[in] x0 第1特徴列スライス。
    /// @param[in] r0 第1特徴のアンカースカラー座標。
    /// @param[in] w0 第1特徴のスカラー重み。
    /// @param[in] x1 第2特徴列スライス。
    /// @param[in] r1 第2特徴のアンカースカラー座標。
    /// @param[in] w1 第2特徴のスカラー重み。
    /// @param[in] x2 第3特徴列スライス。
    /// @param[in] r2 第3特徴のアンカースカラー座標。
    /// @param[in] w2 第3特徴のスカラー重み。
    /// @param[in] x3 第4特徴列スライス。
    /// @param[in] r3 第4特徴のアンカースカラー座標。
    /// @param[in] w3 第4特徴のスカラー重み。
    /// @param[in] len 処理する連続要素数。
    template <KernelScalarConcept T>
    inline void add_scaled_sq_diff_slice_4(
        T* dst,
        const T* x0,
        T r0,
        T w0,
        const T* x1,
        T r1,
        T w1,
        const T* x2,
        T r2,
        T w2,
        const T* x3,
        T r3,
        T w3,
        std::size_t len
    ) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vr0 = _mm512_set1_pd(r0);
                const __m512d vr1 = _mm512_set1_pd(r1);
                const __m512d vr2 = _mm512_set1_pd(r2);
                const __m512d vr3 = _mm512_set1_pd(r3);
                const __m512d vw0 = _mm512_set1_pd(w0);
                const __m512d vw1 = _mm512_set1_pd(w1);
                const __m512d vw2 = _mm512_set1_pd(w2);
                const __m512d vw3 = _mm512_set1_pd(w3);
                for (; k + 8U <= len; k += 8U)
                {
                    __m512d vd = _mm512_loadu_pd(dst + k);
                    const __m512d d0 = _mm512_sub_pd(_mm512_loadu_pd(x0 + k), vr0);
                    const __m512d d1 = _mm512_sub_pd(_mm512_loadu_pd(x1 + k), vr1);
                    const __m512d d2 = _mm512_sub_pd(_mm512_loadu_pd(x2 + k), vr2);
                    const __m512d d3 = _mm512_sub_pd(_mm512_loadu_pd(x3 + k), vr3);
                    vd = _mm512_fmadd_pd(_mm512_mul_pd(d0, d0), vw0, vd);
                    vd = _mm512_fmadd_pd(_mm512_mul_pd(d1, d1), vw1, vd);
                    vd = _mm512_fmadd_pd(_mm512_mul_pd(d2, d2), vw2, vd);
                    vd = _mm512_fmadd_pd(_mm512_mul_pd(d3, d3), vw3, vd);
                    _mm512_storeu_pd(dst + k, vd);
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vr0 = _mm256_set1_pd(r0);
                const __m256d vr1 = _mm256_set1_pd(r1);
                const __m256d vr2 = _mm256_set1_pd(r2);
                const __m256d vr3 = _mm256_set1_pd(r3);
                const __m256d vw0 = _mm256_set1_pd(w0);
                const __m256d vw1 = _mm256_set1_pd(w1);
                const __m256d vw2 = _mm256_set1_pd(w2);
                const __m256d vw3 = _mm256_set1_pd(w3);
                for (; k + 4U <= len; k += 4U)
                {
                    __m256d vd = _mm256_loadu_pd(dst + k);
                    const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(x0 + k), vr0);
                    const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(x1 + k), vr1);
                    const __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(x2 + k), vr2);
                    const __m256d d3 = _mm256_sub_pd(_mm256_loadu_pd(x3 + k), vr3);
                    vd = simd_fmadd_pd(_mm256_mul_pd(d0, d0), vw0, vd);
                    vd = simd_fmadd_pd(_mm256_mul_pd(d1, d1), vw1, vd);
                    vd = simd_fmadd_pd(_mm256_mul_pd(d2, d2), vw2, vd);
                    vd = simd_fmadd_pd(_mm256_mul_pd(d3, d3), vw3, vd);
                    _mm256_storeu_pd(dst + k, vd);
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vr0 = _mm_set1_pd(r0);
                const __m128d vr1 = _mm_set1_pd(r1);
                const __m128d vr2 = _mm_set1_pd(r2);
                const __m128d vr3 = _mm_set1_pd(r3);
                const __m128d vw0 = _mm_set1_pd(w0);
                const __m128d vw1 = _mm_set1_pd(w1);
                const __m128d vw2 = _mm_set1_pd(w2);
                const __m128d vw3 = _mm_set1_pd(w3);
                for (; k + 2U <= len; k += 2U)
                {
                    __m128d vd = _mm_loadu_pd(dst + k);
                    const __m128d d0 = _mm_sub_pd(_mm_loadu_pd(x0 + k), vr0);
                    const __m128d d1 = _mm_sub_pd(_mm_loadu_pd(x1 + k), vr1);
                    const __m128d d2 = _mm_sub_pd(_mm_loadu_pd(x2 + k), vr2);
                    const __m128d d3 = _mm_sub_pd(_mm_loadu_pd(x3 + k), vr3);
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_mul_pd(d0, d0), vw0));
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_mul_pd(d1, d1), vw1));
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_mul_pd(d2, d2), vw2));
                    vd = _mm_add_pd(vd, _mm_mul_pd(_mm_mul_pd(d3, d3), vw3));
                    _mm_storeu_pd(dst + k, vd);
                }
            }
#endif
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vr0 = _mm512_set1_ps(r0);
                const __m512 vr1 = _mm512_set1_ps(r1);
                const __m512 vr2 = _mm512_set1_ps(r2);
                const __m512 vr3 = _mm512_set1_ps(r3);
                const __m512 vw0 = _mm512_set1_ps(w0);
                const __m512 vw1 = _mm512_set1_ps(w1);
                const __m512 vw2 = _mm512_set1_ps(w2);
                const __m512 vw3 = _mm512_set1_ps(w3);
                for (; k + 16U <= len; k += 16U)
                {
                    __m512 vd = _mm512_loadu_ps(dst + k);
                    const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(x0 + k), vr0);
                    const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(x1 + k), vr1);
                    const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(x2 + k), vr2);
                    const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(x3 + k), vr3);
                    vd = _mm512_fmadd_ps(_mm512_mul_ps(d0, d0), vw0, vd);
                    vd = _mm512_fmadd_ps(_mm512_mul_ps(d1, d1), vw1, vd);
                    vd = _mm512_fmadd_ps(_mm512_mul_ps(d2, d2), vw2, vd);
                    vd = _mm512_fmadd_ps(_mm512_mul_ps(d3, d3), vw3, vd);
                    _mm512_storeu_ps(dst + k, vd);
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vr0 = _mm256_set1_ps(r0);
                const __m256 vr1 = _mm256_set1_ps(r1);
                const __m256 vr2 = _mm256_set1_ps(r2);
                const __m256 vr3 = _mm256_set1_ps(r3);
                const __m256 vw0 = _mm256_set1_ps(w0);
                const __m256 vw1 = _mm256_set1_ps(w1);
                const __m256 vw2 = _mm256_set1_ps(w2);
                const __m256 vw3 = _mm256_set1_ps(w3);
                for (; k + 8U <= len; k += 8U)
                {
                    __m256 vd = _mm256_loadu_ps(dst + k);
                    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x0 + k), vr0);
                    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(x1 + k), vr1);
                    const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(x2 + k), vr2);
                    const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(x3 + k), vr3);
                    vd = simd_fmadd_ps(_mm256_mul_ps(d0, d0), vw0, vd);
                    vd = simd_fmadd_ps(_mm256_mul_ps(d1, d1), vw1, vd);
                    vd = simd_fmadd_ps(_mm256_mul_ps(d2, d2), vw2, vd);
                    vd = simd_fmadd_ps(_mm256_mul_ps(d3, d3), vw3, vd);
                    _mm256_storeu_ps(dst + k, vd);
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vr0 = _mm_set1_ps(r0);
                const __m128 vr1 = _mm_set1_ps(r1);
                const __m128 vr2 = _mm_set1_ps(r2);
                const __m128 vr3 = _mm_set1_ps(r3);
                const __m128 vw0 = _mm_set1_ps(w0);
                const __m128 vw1 = _mm_set1_ps(w1);
                const __m128 vw2 = _mm_set1_ps(w2);
                const __m128 vw3 = _mm_set1_ps(w3);
                for (; k + 4U <= len; k += 4U)
                {
                    __m128 vd = _mm_loadu_ps(dst + k);
                    const __m128 d0 = _mm_sub_ps(_mm_loadu_ps(x0 + k), vr0);
                    const __m128 d1 = _mm_sub_ps(_mm_loadu_ps(x1 + k), vr1);
                    const __m128 d2 = _mm_sub_ps(_mm_loadu_ps(x2 + k), vr2);
                    const __m128 d3 = _mm_sub_ps(_mm_loadu_ps(x3 + k), vr3);
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_mul_ps(d0, d0), vw0));
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_mul_ps(d1, d1), vw1));
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_mul_ps(d2, d2), vw2));
                    vd = _mm_add_ps(vd, _mm_mul_ps(_mm_mul_ps(d3, d3), vw3));
                    _mm_storeu_ps(dst + k, vd);
                }
            }
#endif
        }
        for (; k < len; ++k)
        {
            const T d0 = x0[k] - r0;
            const T d1 = x1[k] - r1;
            const T d2 = x2[k] - r2;
            const T d3 = x3[k] - r3;
            dst[k] += ((d0 * d0) * w0) + ((d1 * d1) * w1) + ((d2 * d2) * w2) + ((d3 * d3) * w3);
        }
    }

    /// @brief `dst[k] = exp(neg_scale * max(src[k], 0))` を単一パスで評価する共有SIMD＋スカラー指数カーネル。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in] src 非負二乗距離の入力バッファ（`dst` との同一ポインタエイリアス可）。
    /// @param[out] dst カーネル指数値が書き込まれる出力バッファ。
    /// @param[in] len 変換する連続要素数。
    /// @param[in] neg_scale 指数変換前に適用する非正の乗数（例: `-0.5 / ell^2`）。
    template <KernelScalarConcept T>
    inline void exp_scaled_nonpos(const T* src, T* dst, std::size_t len, T neg_scale) noexcept
    {
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 8U <= len)
            {
                const __m512d vzero = _mm512_setzero_pd();
                const __m512d vscale_in = _mm512_set1_pd(neg_scale);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vd = _mm512_max_pd(vzero, _mm512_loadu_pd(src + k));
                    const __m512d arg = _mm512_mul_pd(vd, vscale_in);
                    _mm512_storeu_pd(dst + k, fast_exp_nonpos_avx512_f64(arg));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vzero = _mm256_setzero_pd();
                const __m256d vscale_in = _mm256_set1_pd(neg_scale);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vd0 = _mm256_max_pd(vzero, _mm256_loadu_pd(src + k));
                    const __m256d vd1 = _mm256_max_pd(vzero, _mm256_loadu_pd(src + k + 4U));
                    __m256d vo0{};
                    __m256d vo1{};
                    fast_exp_nonpos_avx2_f64_x2(_mm256_mul_pd(vd0, vscale_in), _mm256_mul_pd(vd1, vscale_in), vo0, vo1);

                    _mm256_storeu_pd(dst + k, vo0);
                    _mm256_storeu_pd(dst + k + 4U, vo1);
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd = _mm256_max_pd(vzero, _mm256_loadu_pd(src + k));
                    const __m256d arg = _mm256_mul_pd(vd, vscale_in);
                    _mm256_storeu_pd(dst + k, fast_exp_nonpos_avx2_f64(arg));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 2U <= len)
            {
                const __m128d vzero = _mm_setzero_pd();
                const __m128d vscale_in = _mm_set1_pd(neg_scale);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vd = _mm_max_pd(vzero, _mm_loadu_pd(src + k));
                    const __m128d arg = _mm_mul_pd(vd, vscale_in);
                    _mm_storeu_pd(dst + k, fast_exp_nonpos_sse2_f64(arg));
                }
            }
#endif
            for (; k < len; ++k)
            {
                const double d = src[k] < 0.0 ? 0.0 : src[k];
                dst[k] = fast_exp_f64(d * neg_scale);
            }
        }
        else
        {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (k + 16U <= len)
            {
                const __m512 vzero = _mm512_setzero_ps();
                const __m512 vscale_in = _mm512_set1_ps(neg_scale);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vd = _mm512_max_ps(vzero, _mm512_loadu_ps(src + k));
                    const __m512 arg = _mm512_mul_ps(vd, vscale_in);
                    _mm512_storeu_ps(dst + k, fast_exp_nonpos_avx512_f32(arg));
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 vscale_in = _mm256_set1_ps(neg_scale);
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vd0 = _mm256_max_ps(vzero, _mm256_loadu_ps(src + k));
                    const __m256 vd1 = _mm256_max_ps(vzero, _mm256_loadu_ps(src + k + 8U));
                    __m256 vo0{};
                    __m256 vo1{};
                    fast_exp_nonpos_avx2_f32_x2(_mm256_mul_ps(vd0, vscale_in), _mm256_mul_ps(vd1, vscale_in), vo0, vo1);

                    _mm256_storeu_ps(dst + k, vo0);
                    _mm256_storeu_ps(dst + k + 8U, vo1);
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd = _mm256_max_ps(vzero, _mm256_loadu_ps(src + k));
                    const __m256 arg = _mm256_mul_ps(vd, vscale_in);
                    _mm256_storeu_ps(dst + k, fast_exp_nonpos_avx2_f32(arg));
                }
            }
#endif
#if defined(_M_X64) || defined(__x86_64__)
            if (k + 4U <= len)
            {
                const __m128 vzero = _mm_setzero_ps();
                const __m128 vscale_in = _mm_set1_ps(neg_scale);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_max_ps(vzero, _mm_loadu_ps(src + k));
                    const __m128 arg = _mm_mul_ps(vd, vscale_in);
                    _mm_storeu_ps(dst + k, fast_exp_nonpos_sse2_f32(arg));
                }
            }
#endif
            for (; k < len; ++k)
            {
                const float d = src[k] < 0.0F ? 0.0F : src[k];
                dst[k] = fast_exp_f32(d * neg_scale);
            }
        }
    }

    /// @brief `out[k] = exp(neg_scale * max(out[k], 0))` をインプレースで評価するラッパー。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] buf カーネル指数値で上書きされる非負値格納バッファ。
    /// @param[in] len 変換する連続要素数。
    /// @param[in] neg_scale 指数変換前に適用する非正の乗数。
    template <KernelScalarConcept T>
    inline void exp_scaled_nonpos_in_place(T* buf, std::size_t len, T neg_scale) noexcept
    {
        exp_scaled_nonpos(buf, buf, len, neg_scale);
    }

    /// @brief binary64で二乗距離スライスに対して動径Matern相関 `k(u)` を単一パス評価します。
    /// @details ハードウェア `sqrt`、2倍展開SIMD `exp(-u)`、および多項式乗算をレジスタ上で融合実行します。
    /// @param[in] src 非負の `s^2` 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst Maternカーネル値が書き込まれる出力バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] scale_sq 正のMatern係数 `2 * nu`（`1`、`3`、または `5`）。
    /// @param[in] nu Matern平滑度パラメータ（`OneHalf`、`ThreeHalves`、または `FiveHalves`）。
    inline void matern_s2_simd_f64(
        const double* src, double* dst, std::size_t len, double scale_sq, MaternNu nu
    ) noexcept
    {
        std::size_t k = 0U;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (k + 8U <= len)
        {
            const __m512d vzero = _mm512_setzero_pd();
            const __m512d vc = _mm512_set1_pd(scale_sq);
            const __m512d vone = _mm512_set1_pd(1.0);
            const __m512d vinv3 = _mm512_set1_pd(1.0 / 3.0);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vu =
                        _mm512_sqrt_pd(_mm512_mul_pd(_mm512_max_pd(vzero, _mm512_loadu_pd(src + k)), vc));
                    const __m512d neg_u = _mm512_sub_pd(vzero, vu);
                    const __m512d ve = fast_exp_nonpos_avx512_f64(neg_u);
                    _mm512_storeu_pd(dst + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vu =
                        _mm512_sqrt_pd(_mm512_mul_pd(_mm512_max_pd(vzero, _mm512_loadu_pd(src + k)), vc));
                    const __m512d neg_u = _mm512_sub_pd(vzero, vu);
                    const __m512d ve = fast_exp_nonpos_avx512_f64(neg_u);
                    const __mmask8 mask_nz = _mm512_cmp_pd_mask(ve, vzero, _CMP_NEQ_UQ);
                    _mm512_storeu_pd(dst + k, _mm512_maskz_mul_pd(mask_nz, _mm512_add_pd(vone, vu), ve));
                }
            }
            else
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m512d vu2 = _mm512_mul_pd(_mm512_max_pd(vzero, _mm512_loadu_pd(src + k)), vc);
                    const __m512d vu = _mm512_sqrt_pd(vu2);
                    const __m512d neg_u = _mm512_sub_pd(vzero, vu);
                    const __m512d ve = fast_exp_nonpos_avx512_f64(neg_u);
                    const __mmask8 mask_nz = _mm512_cmp_pd_mask(ve, vzero, _CMP_NEQ_UQ);
                    const __m512d vpoly = simd_fmadd_pd(vu2, vinv3, _mm512_add_pd(vone, vu));
                    _mm512_storeu_pd(dst + k, _mm512_maskz_mul_pd(mask_nz, vpoly, ve));
                }
            }
        }
#endif
#ifdef __AVX2__
        if (k + 4U <= len)
        {
            const __m256d vzero = _mm256_setzero_pd();
            const __m256d vc = _mm256_set1_pd(scale_sq);
            const __m256d vone = _mm256_set1_pd(1.0);
            const __m256d vinv3 = _mm256_set1_pd(1.0 / 3.0);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vu0 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc));
                    const __m256d vu1 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k + 4U)), vc));
                    __m256d ve0{};
                    __m256d ve1{};
                    fast_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);

                    _mm256_storeu_pd(dst + k, ve0);
                    _mm256_storeu_pd(dst + k + 4U, ve1);
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vu =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc));
                    const __m256d neg_u = _mm256_sub_pd(vzero, vu);
                    const __m256d ve = fast_exp_nonpos_avx2_f64(neg_u);
                    _mm256_storeu_pd(dst + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vu0 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc));
                    const __m256d vu1 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k + 4U)), vc));
                    __m256d ve0{};
                    __m256d ve1{};
                    fast_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);

                    const __m256d nz0 = _mm256_cmp_pd(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256d nz1 = _mm256_cmp_pd(ve1, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_pd(dst + k, _mm256_and_pd(_mm256_mul_pd(_mm256_add_pd(vone, vu0), ve0), nz0));
                    _mm256_storeu_pd(dst + k + 4U, _mm256_and_pd(_mm256_mul_pd(_mm256_add_pd(vone, vu1), ve1), nz1));
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vu =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc));
                    const __m256d neg_u = _mm256_sub_pd(vzero, vu);
                    const __m256d ve = fast_exp_nonpos_avx2_f64(neg_u);
                    const __m256d nz = _mm256_cmp_pd(ve, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_pd(dst + k, _mm256_and_pd(_mm256_mul_pd(_mm256_add_pd(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vu0 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc));
                    const __m256d vu1 =
                        _mm256_sqrt_pd(_mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k + 4U)), vc));
                    __m256d ve0{};
                    __m256d ve1{};
                    fast_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);

                    const __m256d nz0 = _mm256_cmp_pd(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256d nz1 = _mm256_cmp_pd(ve1, vzero, _CMP_NEQ_UQ);
                    const __m256d poly0 = simd_fmadd_pd(_mm256_mul_pd(vu0, vu0), vinv3, _mm256_add_pd(vone, vu0));
                    const __m256d poly1 = simd_fmadd_pd(_mm256_mul_pd(vu1, vu1), vinv3, _mm256_add_pd(vone, vu1));
                    _mm256_storeu_pd(dst + k, _mm256_and_pd(_mm256_mul_pd(poly0, ve0), nz0));
                    _mm256_storeu_pd(dst + k + 4U, _mm256_and_pd(_mm256_mul_pd(poly1, ve1), nz1));
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vu2 = _mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc);
                    const __m256d vu = _mm256_sqrt_pd(vu2);
                    const __m256d neg_u = _mm256_sub_pd(vzero, vu);
                    const __m256d ve = fast_exp_nonpos_avx2_f64(neg_u);
                    const __m256d nz = _mm256_cmp_pd(ve, vzero, _CMP_NEQ_UQ);
                    const __m256d vpoly = simd_fmadd_pd(vu2, vinv3, _mm256_add_pd(vone, vu));
                    _mm256_storeu_pd(dst + k, _mm256_and_pd(_mm256_mul_pd(vpoly, ve), nz));
                }
            }
        }
#endif
#if defined(_M_X64) || defined(__x86_64__)
        if (k + 2U <= len)
        {
            const __m128d vzero = _mm_setzero_pd();
            const __m128d vc = _mm_set1_pd(scale_sq);
            const __m128d vone = _mm_set1_pd(1.0);
            const __m128d vinv3 = _mm_set1_pd(1.0 / 3.0);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vu = _mm_sqrt_pd(_mm_mul_pd(_mm_max_pd(vzero, _mm_loadu_pd(src + k)), vc));
                    const __m128d neg_u = _mm_sub_pd(vzero, vu);
                    const __m128d ve = fast_exp_nonpos_sse2_f64(neg_u);
                    _mm_storeu_pd(dst + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vu = _mm_sqrt_pd(_mm_mul_pd(_mm_max_pd(vzero, _mm_loadu_pd(src + k)), vc));
                    const __m128d neg_u = _mm_sub_pd(vzero, vu);
                    const __m128d ve = fast_exp_nonpos_sse2_f64(neg_u);
                    const __m128d nz = _mm_cmpneq_pd(ve, vzero);
                    _mm_storeu_pd(dst + k, _mm_and_pd(_mm_mul_pd(_mm_add_pd(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vu2 = _mm_mul_pd(_mm_max_pd(vzero, _mm_loadu_pd(src + k)), vc);
                    const __m128d vu = _mm_sqrt_pd(vu2);
                    const __m128d neg_u = _mm_sub_pd(vzero, vu);
                    const __m128d ve = fast_exp_nonpos_sse2_f64(neg_u);
                    const __m128d nz = _mm_cmpneq_pd(ve, vzero);
                    const __m128d vpoly = _mm_add_pd(_mm_add_pd(vone, vu), _mm_mul_pd(vu2, vinv3));
                    _mm_storeu_pd(dst + k, _mm_and_pd(_mm_mul_pd(vpoly, ve), nz));
                }
            }
        }
#endif
        for (; k < len; ++k)
        {
            const double raw = src[k] < 0.0 ? 0.0 : src[k];
            const double u2 = raw * scale_sq;
            const double u = std::sqrt(u2);
            const double e = fast_exp_f64(-u);
            if (nu == MaternNu::OneHalf)
            {
                dst[k] = e;
            }
            else if (e == 0.0)
            {
                dst[k] = 0.0;
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                dst[k] = (1.0 + u) * e;
            }
            else
            {
                dst[k] = (1.0 + u + (u2 / 3.0)) * e;
            }
        }
    }

    /// @brief binary32で二乗距離スライスに対して動径Matern相関 `k(u)` を単一パス評価します。
    /// @details ハードウェア `sqrt`、2倍展開SIMD `exp(-u)`、および多項式乗算をレジスタ上で融合実行します。
    /// @param[in] src 非負の `s^2` 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst Maternカーネル値が書き込まれる出力バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] scale_sq 正のMatern係数 `2 * nu`（`1`、`3`、または `5`）。
    /// @param[in] nu Matern平滑度パラメータ（`OneHalf`、`ThreeHalves`、または `FiveHalves`）。
    inline void matern_s2_simd_f32(const float* src, float* dst, std::size_t len, float scale_sq, MaternNu nu) noexcept
    {
        std::size_t k = 0U;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (k + 16U <= len)
        {
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 vc = _mm512_set1_ps(scale_sq);
            const __m512 vone = _mm512_set1_ps(1.0F);
            const __m512 vinv3 = _mm512_set1_ps(1.0F / 3.0F);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vu = _mm512_sqrt_ps(_mm512_mul_ps(_mm512_max_ps(vzero, _mm512_loadu_ps(src + k)), vc));
                    const __m512 neg_u = _mm512_sub_ps(vzero, vu);
                    const __m512 ve = fast_exp_nonpos_avx512_f32(neg_u);
                    _mm512_storeu_ps(dst + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vu = _mm512_sqrt_ps(_mm512_mul_ps(_mm512_max_ps(vzero, _mm512_loadu_ps(src + k)), vc));
                    const __m512 neg_u = _mm512_sub_ps(vzero, vu);
                    const __m512 ve = fast_exp_nonpos_avx512_f32(neg_u);
                    const __mmask16 mask_nz = _mm512_cmp_ps_mask(ve, vzero, _CMP_NEQ_UQ);
                    _mm512_storeu_ps(dst + k, _mm512_maskz_mul_ps(mask_nz, _mm512_add_ps(vone, vu), ve));
                }
            }
            else
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m512 vu2 = _mm512_mul_ps(_mm512_max_ps(vzero, _mm512_loadu_ps(src + k)), vc);
                    const __m512 vu = _mm512_sqrt_ps(vu2);
                    const __m512 neg_u = _mm512_sub_ps(vzero, vu);
                    const __m512 ve = fast_exp_nonpos_avx512_f32(neg_u);
                    const __mmask16 mask_nz = _mm512_cmp_ps_mask(ve, vzero, _CMP_NEQ_UQ);
                    const __m512 vpoly = simd_fmadd_ps(vu2, vinv3, _mm512_add_ps(vone, vu));
                    _mm512_storeu_ps(dst + k, _mm512_maskz_mul_ps(mask_nz, vpoly, ve));
                }
            }
        }
#endif
#ifdef __AVX2__
        if (k + 8U <= len)
        {
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vc = _mm256_set1_ps(scale_sq);
            const __m256 vone = _mm256_set1_ps(1.0F);
            const __m256 vinv3 = _mm256_set1_ps(1.0F / 3.0F);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vu0 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc));
                    const __m256 vu1 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k + 8U)), vc));
                    __m256 ve0{};
                    __m256 ve1{};
                    fast_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);

                    _mm256_storeu_ps(dst + k, ve0);
                    _mm256_storeu_ps(dst + k + 8U, ve1);
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vu = _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc));
                    const __m256 neg_u = _mm256_sub_ps(vzero, vu);
                    const __m256 ve = fast_exp_nonpos_avx2_f32(neg_u);
                    _mm256_storeu_ps(dst + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vu0 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc));
                    const __m256 vu1 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k + 8U)), vc));
                    __m256 ve0{};
                    __m256 ve1{};
                    fast_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);

                    const __m256 nz0 = _mm256_cmp_ps(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256 nz1 = _mm256_cmp_ps(ve1, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_ps(dst + k, _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(vone, vu0), ve0), nz0));
                    _mm256_storeu_ps(dst + k + 8U, _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(vone, vu1), ve1), nz1));
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vu = _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc));
                    const __m256 neg_u = _mm256_sub_ps(vzero, vu);
                    const __m256 ve = fast_exp_nonpos_avx2_f32(neg_u);
                    const __m256 nz = _mm256_cmp_ps(ve, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_ps(dst + k, _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vu0 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc));
                    const __m256 vu1 =
                        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k + 8U)), vc));
                    __m256 ve0{};
                    __m256 ve1{};
                    fast_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);

                    const __m256 nz0 = _mm256_cmp_ps(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256 nz1 = _mm256_cmp_ps(ve1, vzero, _CMP_NEQ_UQ);
                    const __m256 poly0 = simd_fmadd_ps(_mm256_mul_ps(vu0, vu0), vinv3, _mm256_add_ps(vone, vu0));
                    const __m256 poly1 = simd_fmadd_ps(_mm256_mul_ps(vu1, vu1), vinv3, _mm256_add_ps(vone, vu1));
                    _mm256_storeu_ps(dst + k, _mm256_and_ps(_mm256_mul_ps(poly0, ve0), nz0));
                    _mm256_storeu_ps(dst + k + 8U, _mm256_and_ps(_mm256_mul_ps(poly1, ve1), nz1));
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vu2 = _mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc);
                    const __m256 vu = _mm256_sqrt_ps(vu2);
                    const __m256 neg_u = _mm256_sub_ps(vzero, vu);
                    const __m256 ve = fast_exp_nonpos_avx2_f32(neg_u);
                    const __m256 nz = _mm256_cmp_ps(ve, vzero, _CMP_NEQ_UQ);
                    const __m256 vpoly = simd_fmadd_ps(vu2, vinv3, _mm256_add_ps(vone, vu));
                    _mm256_storeu_ps(dst + k, _mm256_and_ps(_mm256_mul_ps(vpoly, ve), nz));
                }
            }
        }
#endif
#if defined(_M_X64) || defined(__x86_64__)
        if (k + 4U <= len)
        {
            const __m128 vzero = _mm_setzero_ps();
            const __m128 vc = _mm_set1_ps(scale_sq);
            const __m128 vone = _mm_set1_ps(1.0F);
            const __m128 vinv3 = _mm_set1_ps(1.0F / 3.0F);
            if (nu == MaternNu::OneHalf)
            {
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vu = _mm_sqrt_ps(_mm_mul_ps(_mm_max_ps(vzero, _mm_loadu_ps(src + k)), vc));
                    const __m128 neg_u = _mm_sub_ps(vzero, vu);
                    const __m128 ve = fast_exp_nonpos_sse2_f32(neg_u);
                    _mm_storeu_ps(dst + k, ve);
                }
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vu = _mm_sqrt_ps(_mm_mul_ps(_mm_max_ps(vzero, _mm_loadu_ps(src + k)), vc));
                    const __m128 neg_u = _mm_sub_ps(vzero, vu);
                    const __m128 ve = fast_exp_nonpos_sse2_f32(neg_u);
                    const __m128 nz = _mm_cmpneq_ps(ve, vzero);
                    _mm_storeu_ps(dst + k, _mm_and_ps(_mm_mul_ps(_mm_add_ps(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vu2 = _mm_mul_ps(_mm_max_ps(vzero, _mm_loadu_ps(src + k)), vc);
                    const __m128 vu = _mm_sqrt_ps(vu2);
                    const __m128 neg_u = _mm_sub_ps(vzero, vu);
                    const __m128 ve = fast_exp_nonpos_sse2_f32(neg_u);
                    const __m128 nz = _mm_cmpneq_ps(ve, vzero);
                    const __m128 vpoly = _mm_add_ps(_mm_add_ps(vone, vu), _mm_mul_ps(vu2, vinv3));
                    _mm_storeu_ps(dst + k, _mm_and_ps(_mm_mul_ps(vpoly, ve), nz));
                }
            }
        }
#endif
        for (; k < len; ++k)
        {
            const float raw = src[k] < 0.0F ? 0.0F : src[k];
            const float u2 = raw * scale_sq;
            const float u = std::sqrt(u2);
            const float e = fast_exp_f32(-u);
            if (nu == MaternNu::OneHalf)
            {
                dst[k] = e;
            }
            else if (e == 0.0F)
            {
                dst[k] = 0.0F;
            }
            else if (nu == MaternNu::ThreeHalves)
            {
                dst[k] = (1.0F + u) * e;
            }
            else
            {
                dst[k] = (1.0F + u + (u2 / 3.0F)) * e;
            }
        }
    }

    /// @brief 二乗距離バッファ `buf` に対して動径Matern相関 `k(u)` をインプレースで評価します。
    /// @details `s^2 >= 0` を保持する `buf[k]` を、1-2 ULP `FastApprox` 下の融合SIMDベクトル経路により
    /// `u = sqrt(scale_sq * s^2)` で評価したMatern `nu` 値で上書きします。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] buf Maternカーネル値で上書きされる非負の `s^2` 要素バッファ。
    /// @param[in] len `buf` 内の連続要素数。
    /// @param[in] scale_sq 正のMatern係数 `2 * nu`（`1`、`3`、または `5`）。
    /// @param[in] nu Matern平滑度パラメータ（`OneHalf`、`ThreeHalves`、または `FiveHalves`）。
    /// @brief 二乗距離バッファ `src` から動径Matern相関 `k(u)` を単一パスで `dst` へ評価します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in] src 非負の `s^2` 要素入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst Maternカーネル値が書き込まれる出力バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] scale_sq 正のMatern係数 `2 * nu`。
    /// @param[in] nu Matern平滑度パラメータ。
    template <KernelScalarConcept T>
    inline void matern_s2(const T* src, T* dst, std::size_t len, T scale_sq, MaternNu nu) noexcept
    {
        if constexpr (std::same_as<T, double>)
        {
            matern_s2_simd_f64(src, dst, len, scale_sq, nu);
        }
        else
        {
            matern_s2_simd_f32(src, dst, len, scale_sq, nu);
        }
    }

    /// @brief 二乗距離バッファ `buf` に対して動径Matern相関をインプレースで評価します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] buf 非負の `s^2` 入力を受け取りMaternカーネル値で上書きされる連続バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] scale_sq 正のMatern係数 `2 * nu`。
    /// @param[in] nu Matern平滑度パラメータ。
    template <KernelScalarConcept T>
    inline void matern_s2_in_place(T* buf, std::size_t len, T scale_sq, MaternNu nu) noexcept
    {
        matern_s2(buf, buf, len, scale_sq, nu);
    }

}  // namespace cxxgpr::detail
