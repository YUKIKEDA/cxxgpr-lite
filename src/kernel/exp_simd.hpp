// SPDX-License-Identifier: Apache-2.0
/// @file exp_simd.hpp
/// @brief カーネル評価向けの実行時AVX-512ディスパッチ、AVX2+FMA、SSE2およびポータブルSIMDバッチヘルパー。
/// @details 実行時CPUID+XGETBV判定による隔離AVX-512カーネルへのディスパッチに加え、AVX2+FMA、SSE2および
/// ポータブルC++23スカラーフォールバックにわたり、連続列スライスプリミティブ（`scale_set_slice`、`axpy_slice`、
/// `scale_set_f32_to_f64_slice`、`axpy_f32_to_f64_slice`、`eval_cross_sq_dist_4cols`、`eval_cross_dot_4cols`、
/// `exp_scaled_nonpos`、`matern_s2`、`rq_s2`、および `periodic_d2`）を提供します。
#pragma once

#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/leaves.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#include "kernel/simd_avx512.hpp"

/// @brief 内部SIMDおよびバッチカーネル評価ヘルパー。
namespace cxxgpr::detail
{

    /// @brief 実行時 AVX-512 ディスパッチ状態（`0 = 未初期化`, `1 = 有効`, `-1 = 無効`）。
    extern std::atomic<int> g_avx512_dispatch_state;

    /// @brief 実行中の CPU および OS が隔離 AVX-512 カーネル群を実行可能かを返します。
    /// @return `AVX512F + AVX512DQ + AVX512VL + FMA` および `XCR0[7:5,2:1]` が有効な場合 `true`。
    [[nodiscard]] bool cpu_supports_avx512_kernels() noexcept;

    /// @brief 未初期化時に `g_avx512_dispatch_state` を CPUID 判定結果で初期化します。
    /// @return 初期化後のディスパッチ状態（`1` または `-1`）。
    [[nodiscard]] int init_avx512_dispatch_slow() noexcept;

    /// @brief 単体テスト向けに実行時 AVX-512 ディスパッチを上書き設定します。
    /// @param[in] mode `-1` で自動 CPUID 判定、`0` で AVX2 強制、`1` で（ハードウェア対応時のみ）AVX-512 強制。
    void set_avx512_dispatch_override_for_testing(int mode) noexcept;

    /// @brief 隔離 AVX-512 カーネルへ実行時ディスパッチ可能かを高速判定します。
    /// @return AVX-512 ディスパッチが有効な場合 `true`。
    [[nodiscard]] inline bool use_avx512_dispatch() noexcept
    {
#if defined(_M_X64) || defined(__x86_64__)
        const int state = g_avx512_dispatch_state.load(std::memory_order_relaxed);
        if (state != 0)
        {
            return state > 0;
        }
        return init_avx512_dispatch_slow() > 0;
#else
        return false;
#endif
    }

    /// @brief コンパイル時に FMA 命令が利用可能な場合は `std::fma(a, b, c)`、それ以外は `a * b + c` を返します。
    /// @tparam T 浮動小数点スカラー型。
    /// @param[in] a 第1乗数。
    /// @param[in] b 第2乗数。
    /// @param[in] c 加数。
    /// @return `a * b + c`。
    template <KernelScalarConcept T> [[nodiscard]] inline T scalar_fmadd(T a, T b, T c) noexcept
    {
#if defined(__FMA__) || defined(_MSC_VER)
        return std::fma(a, b, c);
#else
        return (a * b) + c;
#endif
    }

    /// @brief `MaternNu` 列挙値を隔離 AVX-512 カーネル向けの整数コードへ変換します。
    /// @param[in] nu Matern 平滑度パラメータ。
    /// @return `OneHalf -> 0`, `ThreeHalves -> 1`, `FiveHalves -> 2`。
    [[nodiscard]] constexpr int matern_nu_code(MaternNu nu) noexcept
    {
        if (nu == MaternNu::OneHalf)
        {
            return 0;
        }
        if (nu == MaternNu::ThreeHalves)
        {
            return 1;
        }
        return 2;
    }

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

    /// @brief AVX2+FMAにおいて4本の非負有限binary64レーン上で1 ULP精度の `log1p(w)` を評価します。
    /// @param[in] vw_fin `[0, DBL_MAX]` にクランプ済みの入力ベクトル。
    /// @return `log(1 + w)` ベクトル。
    [[nodiscard]] inline __m256d log1p_nonneg_avx2_f64(__m256d vw_fin) noexcept
    {
        const __m256d vone = _mm256_set1_pd(1.0);
        const __m256d vtwo = _mm256_set1_pd(2.0);
        const __m256d vhalf = _mm256_set1_pd(0.5);
        const __m256i voffset = _mm256_set1_epi64x(0x00095F619980C433LL);
        const __m256i v1023 = _mm256_set1_epi64x(1023LL);

        const __m256d vu = _mm256_add_pd(vone, vw_fin);
        const __m256i vu_bits = _mm256_castpd_si256(vu);
        const __m256i vk = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(vu_bits, voffset), 52), v1023);
        const __m256d k_nonzero = _mm256_castsi256_pd(_mm256_cmpgt_epi64(vk, _mm256_setzero_si256()));

        const __m256d w_ge_1 = _mm256_cmp_pd(vw_fin, vone, _CMP_GE_OQ);
        const __m256d c_hi = _mm256_sub_pd(vone, _mm256_sub_pd(vu, vw_fin));
        const __m256d c_lo = _mm256_sub_pd(vw_fin, _mm256_sub_pd(vu, vone));
        const __m256d vc_raw = _mm256_blendv_pd(c_lo, c_hi, w_ge_1);

        const __m256i k_le_1022 = _mm256_cmpgt_epi64(v1023, vk);
        const __m256i vscale_bits = _mm256_and_si256(k_le_1022, _mm256_slli_epi64(_mm256_sub_epi64(v1023, vk), 52));
        const __m256d vc = _mm256_and_pd(k_nonzero, _mm256_mul_pd(vc_raw, _mm256_castsi256_pd(vscale_bits)));

        const __m256i vg_bits = _mm256_sub_epi64(vu_bits, _mm256_slli_epi64(vk, 52));
        const __m256d vf_reduced = _mm256_sub_pd(_mm256_castsi256_pd(vg_bits), vone);
        const __m256d vf = _mm256_blendv_pd(vw_fin, vf_reduced, k_nonzero);

        const __m256d vs = _mm256_div_pd(vf, _mm256_add_pd(vtwo, vf));
        const __m256d vz = _mm256_mul_pd(vs, vs);
        const __m256d vw2 = _mm256_mul_pd(vz, vz);

        const __m256d vlg1 = _mm256_set1_pd(6.666666666666735130e-01);
        const __m256d vlg2 = _mm256_set1_pd(3.999999999940941908e-01);
        const __m256d vlg3 = _mm256_set1_pd(2.857142874366239149e-01);
        const __m256d vlg4 = _mm256_set1_pd(2.222219843214978396e-01);
        const __m256d vlg5 = _mm256_set1_pd(1.818357216161805012e-01);
        const __m256d vlg6 = _mm256_set1_pd(1.531383769920937332e-01);
        const __m256d vlg7 = _mm256_set1_pd(1.479819860511658591e-01);

        const __m256d vt1 = _mm256_mul_pd(vw2, simd_fmadd_pd(vw2, simd_fmadd_pd(vw2, vlg6, vlg4), vlg2));
        const __m256d vt2 =
            _mm256_mul_pd(vz, simd_fmadd_pd(vw2, simd_fmadd_pd(vw2, simd_fmadd_pd(vw2, vlg7, vlg5), vlg3), vlg1));
        const __m256d vr = _mm256_add_pd(vt2, vt1);
        const __m256d vhfsq = _mm256_mul_pd(vhalf, _mm256_mul_pd(vf, vf));
        const __m256d vdk = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_or_si256(vk, _mm256_set1_epi64x(0x4330000000000000LL))),
            _mm256_set1_pd(4503599627370496.0)
        );

        const __m256d vln2_hi = _mm256_set1_pd(std::bit_cast<double>(std::uint64_t{0x3fe62e42fee00000ULL}));
        const __m256d vln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
        const __m256d vcorr = simd_fmadd_pd(vs, _mm256_add_pd(vhfsq, vr), simd_fmadd_pd(vdk, vln2_lo, vc));
        return simd_fnmadd_pd(vone, _mm256_sub_pd(_mm256_sub_pd(vhfsq, vcorr), vf), _mm256_mul_pd(vdk, vln2_hi));
    }

    /// @brief AVX2+FMAにおいて8本の非負有限binary32レーン上で1 ULP精度の `log1p(w)` を評価します。
    /// @param[in] vw_fin `[0, FLT_MAX]` にクランプ済みの入力ベクトル。
    /// @return `log(1 + w)` ベクトル。
    [[nodiscard]] inline __m256 log1p_nonneg_avx2_f32(__m256 vw_fin) noexcept
    {
        const __m256 vone = _mm256_set1_ps(1.0F);
        const __m256 vtwo = _mm256_set1_ps(2.0F);
        const __m256 vhalf = _mm256_set1_ps(0.5F);
        const __m256i voffset = _mm256_set1_epi32(0x004AFB0D);
        const __m256i v127 = _mm256_set1_epi32(127);

        const __m256 vu = _mm256_add_ps(vone, vw_fin);
        const __m256i vu_bits = _mm256_castps_si256(vu);
        const __m256i vk = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_add_epi32(vu_bits, voffset), 23), v127);
        const __m256 k_nonzero = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vk, _mm256_setzero_si256()));

        const __m256 w_ge_1 = _mm256_cmp_ps(vw_fin, vone, _CMP_GE_OQ);
        const __m256 c_hi = _mm256_sub_ps(vone, _mm256_sub_ps(vu, vw_fin));
        const __m256 c_lo = _mm256_sub_ps(vw_fin, _mm256_sub_ps(vu, vone));
        const __m256 vc_raw = _mm256_blendv_ps(c_lo, c_hi, w_ge_1);

        const __m256i k_le_126 = _mm256_cmpgt_epi32(v127, vk);
        const __m256i vscale_bits = _mm256_and_si256(k_le_126, _mm256_slli_epi32(_mm256_sub_epi32(v127, vk), 23));
        const __m256 vc = _mm256_and_ps(k_nonzero, _mm256_mul_ps(vc_raw, _mm256_castsi256_ps(vscale_bits)));

        const __m256i vg_bits = _mm256_sub_epi32(vu_bits, _mm256_slli_epi32(vk, 23));
        const __m256 vf_reduced = _mm256_sub_ps(_mm256_castsi256_ps(vg_bits), vone);
        const __m256 vf = _mm256_blendv_ps(vw_fin, vf_reduced, k_nonzero);

        const __m256 vs = _mm256_div_ps(vf, _mm256_add_ps(vtwo, vf));
        const __m256 vz = _mm256_mul_ps(vs, vs);

        const __m256 vlg1 = _mm256_set1_ps(0.6666666865348816F);
        const __m256 vlg2 = _mm256_set1_ps(0.4000000059604645F);
        const __m256 vlg3 = _mm256_set1_ps(0.2857142984867096F);
        const __m256 vlg4 = _mm256_set1_ps(0.2222219854593277F);

        const __m256 vr =
            _mm256_mul_ps(vz, simd_fmadd_ps(vz, simd_fmadd_ps(vz, simd_fmadd_ps(vz, vlg4, vlg3), vlg2), vlg1));
        const __m256 vhfsq = _mm256_mul_ps(vhalf, _mm256_mul_ps(vf, vf));
        const __m256 vdk = _mm256_cvtepi32_ps(vk);

        const __m256 vln2_hi = _mm256_set1_ps(std::bit_cast<float>(std::uint32_t{0x3f317200U}));
        const __m256 vln2_lo = _mm256_set1_ps(1.428606765330187e-06F);
        const __m256 vcorr = simd_fmadd_ps(vs, _mm256_add_ps(vhfsq, vr), simd_fmadd_ps(vdk, vln2_lo, vc));
        return simd_fnmadd_ps(vone, _mm256_sub_ps(_mm256_sub_ps(vhfsq, vcorr), vf), _mm256_mul_ps(vdk, vln2_hi));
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

    /// @brief SIMDレーンとビット完全一致するスカラー1 ULP `log1p(w)`（非負有限 binary64 用）。
    /// @param[in] w_fin `[0, DBL_MAX]` の非負有限値。
    /// @return `log(1 + w_fin)`。
    [[nodiscard]] inline double log1p_nonneg_scalar_f64(double w_fin) noexcept
    {
        const double u = 1.0 + w_fin;
        const auto u_bits = std::bit_cast<std::uint64_t>(u);
        const auto k = static_cast<std::int64_t>((u_bits + 0x00095F619980C433ULL) >> 52U) - 1023LL;
        double c = 0.0;
        double f = w_fin;
        if (k != 0LL)
        {
            const double c_raw = (w_fin >= 1.0) ? (1.0 - (u - w_fin)) : (w_fin - (u - 1.0));
            if (k <= 1022LL)
            {
                const auto scale = std::bit_cast<double>(static_cast<std::uint64_t>(1023LL - k) << 52U);
                c = c_raw * scale;
            }
            const auto g_bits = u_bits - (static_cast<std::uint64_t>(k) << 52U);
            f = std::bit_cast<double>(g_bits) - 1.0;
        }
        const double s = f / (2.0 + f);
        const double z = s * s;
        const double w2 = z * z;
        const double t1 = w2
            * scalar_fmadd(
                w2, scalar_fmadd(w2, 1.531383769920937332e-01, 2.222219843214978396e-01), 3.999999999940941908e-01
            );
        const double t2 = z
            * scalar_fmadd(
                w2,
                scalar_fmadd(
                    w2, scalar_fmadd(w2, 1.479819860511658591e-01, 1.818357216161805012e-01), 2.857142874366239149e-01
                ),
                6.666666666666735130e-01
            );
        const double r = t2 + t1;
        const double hfsq = 0.5 * (f * f);
        const auto dk = static_cast<double>(k);
        const double corr = scalar_fmadd(s, hfsq + r, scalar_fmadd(dk, 1.90821492927058770002e-10, c));
        return scalar_fmadd(-1.0, (hfsq - corr) - f, dk * std::bit_cast<double>(std::uint64_t{0x3fe62e42fee00000ULL}));
    }

    /// @brief SIMDレーンとビット完全一致するスカラー1 ULP `log1p(w)`（非負有限 binary32 用）。
    /// @param[in] w_fin `[0, FLT_MAX]` の非負有限値。
    /// @return `log(1 + w_fin)`。
    [[nodiscard]] inline float log1p_nonneg_scalar_f32(float w_fin) noexcept
    {
        const float u = 1.0F + w_fin;
        const auto u_bits = std::bit_cast<std::uint32_t>(u);
        const auto k = static_cast<std::int32_t>((u_bits + 0x004AFB0DU) >> 23U) - 127;
        float c = 0.0F;
        float f = w_fin;
        if (k != 0)
        {
            const float c_raw = (w_fin >= 1.0F) ? (1.0F - (u - w_fin)) : (w_fin - (u - 1.0F));
            if (k <= 126)
            {
                const auto scale = std::bit_cast<float>(static_cast<std::uint32_t>(127 - k) << 23U);
                c = c_raw * scale;
            }
            const auto g_bits = u_bits - (static_cast<std::uint32_t>(k) << 23U);
            f = std::bit_cast<float>(g_bits) - 1.0F;
        }
        const float s = f / (2.0F + f);
        const float z = s * s;
        const float r = z
            * scalar_fmadd(
                z, scalar_fmadd(z, scalar_fmadd(z, 0.2222219854593277F, 0.2857142984867096F), 0.4000000059604645F),
                0.6666666865348816F
            );
        const float hfsq = 0.5F * (f * f);
        const auto dk = static_cast<float>(k);
        const float corr = scalar_fmadd(s, hfsq + r, scalar_fmadd(dk, 1.428606765330187e-06F, c));
        return scalar_fmadd(-1.0F, (hfsq - corr) - f, dk * std::bit_cast<float>(std::uint32_t{0x3f317200U}));
    }

    /// @brief 連続スライス `ptr[0..len)` の全binary64要素が有限値かを検証します。
    /// @param[in] ptr 連続binary64スライスの先頭ポインタ（`len == 0` の場合のみ `nullptr` を許容）。
    /// @param[in] len 検査する連続要素数。
    /// @return `ptr[0..len)` の全要素が有限である場合のみ `true`。
    [[nodiscard]] bool all_finite_slice(const double* ptr, std::size_t len) noexcept;

    /// @brief 連続スライス `ptr[0..len)` の全binary32要素が有限値かを検証します。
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
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::scale_set_slice_f64(dst, src, weight, len);
            }
            else
            {
                avx512::scale_set_slice_f32(dst, src, weight, len);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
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
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::axpy_slice_f64(dst, src, weight, len);
            }
            else
            {
                avx512::axpy_slice_f32(dst, src, weight, len);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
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
#if defined(_M_X64) || defined(__x86_64__) && !defined(__AVX2__)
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
            dst[k] = scalar_fmadd(src[k], weight, dst[k]);
        }
    }

    /// @brief binary32 距離スライスを binary64 へ昇格させながら `dst[k] = static_cast<double>(src[k]) * weight`
    /// を代入します。
    /// @param[out] dst binary64 出力バッファ。
    /// @param[in] src binary32 入力バッファ。
    /// @param[in] weight binary64 スカラー乗数。
    /// @param[in] len 連続要素数。
    inline void scale_set_f32_to_f64_slice(double* dst, const float* src, double weight, std::size_t len) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            avx512::scale_set_f32_to_f64_slice(dst, src, weight, len);
            return;
        }
#endif
        std::size_t k = 0U;
#ifdef __AVX2__
        if (k + 4U <= len)
        {
            const __m256d vw = _mm256_set1_pd(weight);
            for (; k + 4U <= len; k += 4U)
            {
                const __m256d vs = _mm256_cvtps_pd(_mm_loadu_ps(src + k));
                _mm256_storeu_pd(dst + k, _mm256_mul_pd(vs, vw));
            }
        }
#endif
        for (; k < len; ++k)
        {
            dst[k] = static_cast<double>(src[k]) * weight;
        }
    }

    /// @brief binary32 距離スライスを binary64 へ昇格させながら `dst[k] += static_cast<double>(src[k]) * weight`
    /// を累積します。
    /// @param[in,out] dst binary64 累積先バッファ。
    /// @param[in] src binary32 入力バッファ。
    /// @param[in] weight binary64 スカラー乗数。
    /// @param[in] len 連続要素数。
    inline void axpy_f32_to_f64_slice(double* dst, const float* src, double weight, std::size_t len) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            avx512::axpy_f32_to_f64_slice(dst, src, weight, len);
            return;
        }
#endif
        std::size_t k = 0U;
#ifdef __AVX2__
        if (k + 4U <= len)
        {
            const __m256d vw = _mm256_set1_pd(weight);
            for (; k + 4U <= len; k += 4U)
            {
                const __m256d vd = _mm256_loadu_pd(dst + k);
                const __m256d vs = _mm256_cvtps_pd(_mm_loadu_ps(src + k));
                _mm256_storeu_pd(dst + k, simd_fmadd_pd(vs, vw, vd));
            }
        }
#endif
        for (; k < len; ++k)
        {
            dst[k] = scalar_fmadd(static_cast<double>(src[k]), weight, dst[k]);
        }
    }

    /// @brief 4本の binary32 スライスを binary64 に昇格しながら一括で `dst` に融合累積します。
    /// @param[in,out] dst binary64 累積先バッファ。
    /// @param[in] s0 第1 binary32 入力スライス。
    /// @param[in] w0 第1スライスの binary64 重み。
    /// @param[in] s1 第2 binary32 入力スライス。
    /// @param[in] w1 第2スライスの binary64 重み。
    /// @param[in] s2 第3 binary32 入力スライス。
    /// @param[in] w2 第3スライスの binary64 重み。
    /// @param[in] s3 第4 binary32 入力スライス。
    /// @param[in] w3 第4スライスの binary64 重み。
    /// @param[in] len 連続要素数。
    inline void axpy_f32_to_f64_slice_4(
        double* dst,
        const float* s0,
        double w0,
        const float* s1,
        double w1,
        const float* s2,
        double w2,
        const float* s3,
        double w3,
        std::size_t len
    ) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            avx512::axpy_f32_to_f64_slice_4(dst, s0, w0, s1, w1, s2, w2, s3, w3, len);
            return;
        }
#endif
        std::size_t k = 0U;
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
                vd = simd_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(s0 + k)), vw0, vd);
                vd = simd_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(s1 + k)), vw1, vd);
                vd = simd_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(s2 + k)), vw2, vd);
                vd = simd_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(s3 + k)), vw3, vd);
                _mm256_storeu_pd(dst + k, vd);
            }
        }
#endif
        for (; k < len; ++k)
        {
            double acc = dst[k];
            acc = scalar_fmadd(static_cast<double>(s0[k]), w0, acc);
            acc = scalar_fmadd(static_cast<double>(s1[k]), w1, acc);
            acc = scalar_fmadd(static_cast<double>(s2[k]), w2, acc);
            acc = scalar_fmadd(static_cast<double>(s3[k]), w3, acc);
            dst[k] = acc;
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
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::set_scaled_sq_diff_slice_f64(dst, x, x_ref, inv_ell2, len);
            }
            else
            {
                avx512::set_scaled_sq_diff_slice_f32(dst, x, x_ref, inv_ell2, len);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::add_scaled_sq_diff_slice_f64(dst, x, x_ref, inv_ell2, len);
            }
            else
            {
                avx512::add_scaled_sq_diff_slice_f32(dst, x, x_ref, inv_ell2, len);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
            dst[k] = scalar_fmadd(diff * diff, inv_ell2, dst[k]);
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
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::axpy_slice_4_f64(dst, s0, w0, s1, w1, s2, w2, s3, w3, len);
            }
            else
            {
                avx512::axpy_slice_4_f32(dst, s0, w0, s1, w1, s2, w2, s3, w3, len);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
            T acc = dst[k];
            acc = scalar_fmadd(s0[k], w0, acc);
            acc = scalar_fmadd(s1[k], w1, acc);
            acc = scalar_fmadd(s2[k], w2, acc);
            acc = scalar_fmadd(s3[k], w3, acc);
            dst[k] = acc;
        }
    }

    /// @brief 4本の連続特徴列スライスを一括で `dst[k] += sum_{m=0..3} (x_m[k] - r_m)^2 * w_m` と累積加算します。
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
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::add_scaled_sq_diff_slice_4_f64(dst, x0, r0, w0, x1, r1, w1, x2, r2, w2, x3, r3, w3, len);
            }
            else
            {
                avx512::add_scaled_sq_diff_slice_4_f32(dst, x0, r0, w0, x1, r1, w1, x2, r2, w2, x3, r3, w3, len);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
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
            T acc = dst[k];
            acc = scalar_fmadd(d0 * d0, w0, acc);
            acc = scalar_fmadd(d1 * d1, w1, acc);
            acc = scalar_fmadd(d2 * d2, w2, acc);
            acc = scalar_fmadd(d3 * d3, w3, acc);
            dst[k] = acc;
        }
    }

    /// @brief レジスタブロッキングにより4クエリ列分の重み付き二乗距離を全次元一括で評価します。
    /// @details `x1` のメモリ帯域を 1/4 に削減し、出力バッファへのストアを最終1回のみに集約します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in] x1_base 第1点行列の先頭ポインタ。
    /// @param[in] x1_stride `x1` の列ストライド。
    /// @param[in] x2_base 第2点行列の先頭ポインタ。
    /// @param[in] x2_stride `x2` の列ストライド。
    /// @param[in] row_begin `x1` の開始行インデックス。
    /// @param[in] len 処理する連続行数。
    /// @param[in] col0 `x2` の開始クエリ行インデックス（`col0 .. col0 + 3` を処理）。
    /// @param[out] out_col0 出力行列 `(row_begin, col0)` のポインタ。
    /// @param[in] out_stride 出力行列の列ストライド。
    /// @param[in] d 特徴次元数（`d >= 1`）。
    /// @param[in] weights 長さ `d` の連続重み配列（等方性の場合は `nullptr`）。
    template <KernelScalarConcept T>
    inline void eval_cross_sq_dist_4cols(
        const T* x1_base,
        std::size_t x1_stride,
        const T* x2_base,
        std::size_t x2_stride,
        std::size_t row_begin,
        std::size_t len,
        std::size_t col0,
        T* out_col0,
        std::size_t out_stride,
        std::size_t d,
        const T* weights
    ) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::eval_cross_sq_dist_4cols_f64(
                    x1_base, x1_stride, x2_base, x2_stride, row_begin, len, col0, out_col0, out_stride, d, weights
                );
            }
            else
            {
                avx512::eval_cross_sq_dist_4cols_f32(
                    x1_base, x1_stride, x2_base, x2_stride, row_begin, len, col0, out_col0, out_stride, d, weights
                );
            }
            return;
        }
#endif
        T* const out0 = out_col0;
        T* const out1 = out_col0 + out_stride;
        T* const out2 = out_col0 + (2U * out_stride);
        T* const out3 = out_col0 + (3U * out_stride);
        const bool weighted = (weights != nullptr);
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#ifdef __AVX2__
            for (; k + 8U <= len; k += 8U)
            {
                const std::size_t r = row_begin + k;
                const double* const x1_0 = x1_base + r;
                const double* const x2_0 = x2_base + col0;
                const __m256d vxa0 = _mm256_loadu_pd(x1_0);
                const __m256d vxb0 = _mm256_loadu_pd(x1_0 + 4U);
                const __m256d vw0 = _mm256_set1_pd(weighted ? weights[0U] : 1.0);

                const __m256d vr0 = _mm256_set1_pd(x2_0[0U]);
                const __m256d vr1 = _mm256_set1_pd(x2_0[1U]);
                const __m256d vr2 = _mm256_set1_pd(x2_0[2U]);
                const __m256d vr3 = _mm256_set1_pd(x2_0[3U]);

                const __m256d d0a = _mm256_sub_pd(vxa0, vr0);
                const __m256d d0b = _mm256_sub_pd(vxb0, vr0);
                const __m256d d1a = _mm256_sub_pd(vxa0, vr1);
                const __m256d d1b = _mm256_sub_pd(vxb0, vr1);
                const __m256d d2a = _mm256_sub_pd(vxa0, vr2);
                const __m256d d2b = _mm256_sub_pd(vxb0, vr2);
                const __m256d d3a = _mm256_sub_pd(vxa0, vr3);
                const __m256d d3b = _mm256_sub_pd(vxb0, vr3);

                __m256d acc0a = _mm256_mul_pd(_mm256_mul_pd(d0a, d0a), vw0);
                __m256d acc0b = _mm256_mul_pd(_mm256_mul_pd(d0b, d0b), vw0);
                __m256d acc1a = _mm256_mul_pd(_mm256_mul_pd(d1a, d1a), vw0);
                __m256d acc1b = _mm256_mul_pd(_mm256_mul_pd(d1b, d1b), vw0);
                __m256d acc2a = _mm256_mul_pd(_mm256_mul_pd(d2a, d2a), vw0);
                __m256d acc2b = _mm256_mul_pd(_mm256_mul_pd(d2b, d2b), vw0);
                __m256d acc3a = _mm256_mul_pd(_mm256_mul_pd(d3a, d3a), vw0);
                __m256d acc3b = _mm256_mul_pd(_mm256_mul_pd(d3b, d3b), vw0);

                for (std::size_t dim = 1U; dim < d; ++dim)
                {
                    const double* const x1_d = x1_base + (dim * x1_stride) + r;
                    const double* const x2_d = x2_base + (dim * x2_stride) + col0;
                    const __m256d vxa = _mm256_loadu_pd(x1_d);
                    const __m256d vxb = _mm256_loadu_pd(x1_d + 4U);
                    const __m256d vwd = _mm256_set1_pd(weighted ? weights[dim] : 1.0);

                    const __m256d vq0 = _mm256_set1_pd(x2_d[0U]);
                    const __m256d s0a = _mm256_sub_pd(vxa, vq0);
                    const __m256d s0b = _mm256_sub_pd(vxb, vq0);
                    acc0a = simd_fmadd_pd(_mm256_mul_pd(s0a, s0a), vwd, acc0a);
                    acc0b = simd_fmadd_pd(_mm256_mul_pd(s0b, s0b), vwd, acc0b);

                    const __m256d vq1 = _mm256_set1_pd(x2_d[1U]);
                    const __m256d s1a = _mm256_sub_pd(vxa, vq1);
                    const __m256d s1b = _mm256_sub_pd(vxb, vq1);
                    acc1a = simd_fmadd_pd(_mm256_mul_pd(s1a, s1a), vwd, acc1a);
                    acc1b = simd_fmadd_pd(_mm256_mul_pd(s1b, s1b), vwd, acc1b);

                    const __m256d vq2 = _mm256_set1_pd(x2_d[2U]);
                    const __m256d s2a = _mm256_sub_pd(vxa, vq2);
                    const __m256d s2b = _mm256_sub_pd(vxb, vq2);
                    acc2a = simd_fmadd_pd(_mm256_mul_pd(s2a, s2a), vwd, acc2a);
                    acc2b = simd_fmadd_pd(_mm256_mul_pd(s2b, s2b), vwd, acc2b);

                    const __m256d vq3 = _mm256_set1_pd(x2_d[3U]);
                    const __m256d s3a = _mm256_sub_pd(vxa, vq3);
                    const __m256d s3b = _mm256_sub_pd(vxb, vq3);
                    acc3a = simd_fmadd_pd(_mm256_mul_pd(s3a, s3a), vwd, acc3a);
                    acc3b = simd_fmadd_pd(_mm256_mul_pd(s3b, s3b), vwd, acc3b);
                }

                _mm256_storeu_pd(out0 + k, acc0a);
                _mm256_storeu_pd(out0 + k + 4U, acc0b);
                _mm256_storeu_pd(out1 + k, acc1a);
                _mm256_storeu_pd(out1 + k + 4U, acc1b);
                _mm256_storeu_pd(out2 + k, acc2a);
                _mm256_storeu_pd(out2 + k + 4U, acc2b);
                _mm256_storeu_pd(out3 + k, acc3a);
                _mm256_storeu_pd(out3 + k + 4U, acc3b);
            }
            for (; k + 4U <= len; k += 4U)
            {
                const std::size_t r = row_begin + k;
                const double* const x1_0 = x1_base + r;
                const double* const x2_0 = x2_base + col0;
                const __m256d vx1 = _mm256_loadu_pd(x1_0);
                const __m256d vw0 = _mm256_set1_pd(weighted ? weights[0U] : 1.0);
                const __m256d d0 = _mm256_sub_pd(vx1, _mm256_set1_pd(x2_0[0U]));
                const __m256d d1 = _mm256_sub_pd(vx1, _mm256_set1_pd(x2_0[1U]));
                const __m256d d2 = _mm256_sub_pd(vx1, _mm256_set1_pd(x2_0[2U]));
                const __m256d d3 = _mm256_sub_pd(vx1, _mm256_set1_pd(x2_0[3U]));

                __m256d acc0 = _mm256_mul_pd(_mm256_mul_pd(d0, d0), vw0);
                __m256d acc1 = _mm256_mul_pd(_mm256_mul_pd(d1, d1), vw0);
                __m256d acc2 = _mm256_mul_pd(_mm256_mul_pd(d2, d2), vw0);
                __m256d acc3 = _mm256_mul_pd(_mm256_mul_pd(d3, d3), vw0);

                for (std::size_t dim = 1U; dim < d; ++dim)
                {
                    const double* const x1_d = x1_base + (dim * x1_stride) + r;
                    const double* const x2_d = x2_base + (dim * x2_stride) + col0;
                    const __m256d vx = _mm256_loadu_pd(x1_d);
                    const __m256d vwd = _mm256_set1_pd(weighted ? weights[dim] : 1.0);
                    const __m256d s0 = _mm256_sub_pd(vx, _mm256_set1_pd(x2_d[0U]));
                    const __m256d s1 = _mm256_sub_pd(vx, _mm256_set1_pd(x2_d[1U]));
                    const __m256d s2 = _mm256_sub_pd(vx, _mm256_set1_pd(x2_d[2U]));
                    const __m256d s3 = _mm256_sub_pd(vx, _mm256_set1_pd(x2_d[3U]));
                    acc0 = simd_fmadd_pd(_mm256_mul_pd(s0, s0), vwd, acc0);
                    acc1 = simd_fmadd_pd(_mm256_mul_pd(s1, s1), vwd, acc1);
                    acc2 = simd_fmadd_pd(_mm256_mul_pd(s2, s2), vwd, acc2);
                    acc3 = simd_fmadd_pd(_mm256_mul_pd(s3, s3), vwd, acc3);
                }

                _mm256_storeu_pd(out0 + k, acc0);
                _mm256_storeu_pd(out1 + k, acc1);
                _mm256_storeu_pd(out2 + k, acc2);
                _mm256_storeu_pd(out3 + k, acc3);
            }
#endif
        }
        else
        {
#ifdef __AVX2__
            for (; k + 8U <= len; k += 8U)
            {
                const std::size_t r = row_begin + k;
                const float* const x1_0 = x1_base + r;
                const float* const x2_0 = x2_base + col0;
                const __m256 vx1 = _mm256_loadu_ps(x1_0);
                const __m256 vw0 = _mm256_set1_ps(weighted ? weights[0U] : 1.0F);
                const __m256 d0 = _mm256_sub_ps(vx1, _mm256_set1_ps(x2_0[0U]));
                const __m256 d1 = _mm256_sub_ps(vx1, _mm256_set1_ps(x2_0[1U]));
                const __m256 d2 = _mm256_sub_ps(vx1, _mm256_set1_ps(x2_0[2U]));
                const __m256 d3 = _mm256_sub_ps(vx1, _mm256_set1_ps(x2_0[3U]));

                __m256 acc0 = _mm256_mul_ps(_mm256_mul_ps(d0, d0), vw0);
                __m256 acc1 = _mm256_mul_ps(_mm256_mul_ps(d1, d1), vw0);
                __m256 acc2 = _mm256_mul_ps(_mm256_mul_ps(d2, d2), vw0);
                __m256 acc3 = _mm256_mul_ps(_mm256_mul_ps(d3, d3), vw0);

                for (std::size_t dim = 1U; dim < d; ++dim)
                {
                    const float* const x1_d = x1_base + (dim * x1_stride) + r;
                    const float* const x2_d = x2_base + (dim * x2_stride) + col0;
                    const __m256 vx = _mm256_loadu_ps(x1_d);
                    const __m256 vwd = _mm256_set1_ps(weighted ? weights[dim] : 1.0F);
                    const __m256 s0 = _mm256_sub_ps(vx, _mm256_set1_ps(x2_d[0U]));
                    const __m256 s1 = _mm256_sub_ps(vx, _mm256_set1_ps(x2_d[1U]));
                    const __m256 s2 = _mm256_sub_ps(vx, _mm256_set1_ps(x2_d[2U]));
                    const __m256 s3 = _mm256_sub_ps(vx, _mm256_set1_ps(x2_d[3U]));
                    acc0 = simd_fmadd_ps(_mm256_mul_ps(s0, s0), vwd, acc0);
                    acc1 = simd_fmadd_ps(_mm256_mul_ps(s1, s1), vwd, acc1);
                    acc2 = simd_fmadd_ps(_mm256_mul_ps(s2, s2), vwd, acc2);
                    acc3 = simd_fmadd_ps(_mm256_mul_ps(s3, s3), vwd, acc3);
                }

                _mm256_storeu_ps(out0 + k, acc0);
                _mm256_storeu_ps(out1 + k, acc1);
                _mm256_storeu_ps(out2 + k, acc2);
                _mm256_storeu_ps(out3 + k, acc3);
            }
#endif
        }
        for (; k < len; ++k)
        {
            const std::size_t r = row_begin + k;
            const T x0 = x1_base[r];
            const T* const q0 = x2_base + col0;
            const T w0 = weighted ? weights[0U] : T{1};
            const T d0 = x0 - q0[0U];
            const T d1 = x0 - q0[1U];
            const T d2 = x0 - q0[2U];
            const T d3 = x0 - q0[3U];
            T acc0 = (d0 * d0) * w0;
            T acc1 = (d1 * d1) * w0;
            T acc2 = (d2 * d2) * w0;
            T acc3 = (d3 * d3) * w0;
            for (std::size_t dim = 1U; dim < d; ++dim)
            {
                const T xd = x1_base[(dim * x1_stride) + r];
                const T* const qd = x2_base + (dim * x2_stride) + col0;
                const T wd = weighted ? weights[dim] : T{1};
                const T s0 = xd - qd[0U];
                const T s1 = xd - qd[1U];
                const T s2 = xd - qd[2U];
                const T s3 = xd - qd[3U];
                acc0 = scalar_fmadd(s0 * s0, wd, acc0);
                acc1 = scalar_fmadd(s1 * s1, wd, acc1);
                acc2 = scalar_fmadd(s2 * s2, wd, acc2);
                acc3 = scalar_fmadd(s3 * s3, wd, acc3);
            }
            out0[k] = acc0;
            out1[k] = acc1;
            out2[k] = acc2;
            out3[k] = acc3;
        }
    }

    /// @brief レジスタブロッキングにより4クエリ列分の線形内積 `var * (x1 * x2^T)` を全次元一括で評価します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in] x1_base 第1点行列の先頭ポインタ。
    /// @param[in] x1_stride `x1` の列ストライド。
    /// @param[in] x2_base 第2点行列の先頭ポインタ。
    /// @param[in] x2_stride `x2` の列ストライド。
    /// @param[in] row_begin `x1` の開始行インデックス。
    /// @param[in] len 処理する連続行数。
    /// @param[in] col0 `x2` の開始クエリ行インデックス（`col0 .. col0 + 3` を処理）。
    /// @param[out] out_col0 出力行列 `(row_begin, col0)` のポインタ。
    /// @param[in] out_stride 出力行列の列ストライド。
    /// @param[in] d 特徴次元数（`d >= 1`）。
    /// @param[in] var 線形カーネル分散係数。
    template <KernelScalarConcept T>
    inline void eval_cross_dot_4cols(
        const T* x1_base,
        std::size_t x1_stride,
        const T* x2_base,
        std::size_t x2_stride,
        std::size_t row_begin,
        std::size_t len,
        std::size_t col0,
        T* out_col0,
        std::size_t out_stride,
        std::size_t d,
        T var
    ) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::eval_cross_dot_4cols_f64(
                    x1_base, x1_stride, x2_base, x2_stride, row_begin, len, col0, out_col0, out_stride, d, var
                );
            }
            else
            {
                avx512::eval_cross_dot_4cols_f32(
                    x1_base, x1_stride, x2_base, x2_stride, row_begin, len, col0, out_col0, out_stride, d, var
                );
            }
            return;
        }
#endif
        T* const out0 = out_col0;
        T* const out1 = out_col0 + out_stride;
        T* const out2 = out_col0 + (2U * out_stride);
        T* const out3 = out_col0 + (3U * out_stride);
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#ifdef __AVX2__
            const __m256d vvar = _mm256_set1_pd(var);
            for (; k + 4U <= len; k += 4U)
            {
                const std::size_t r = row_begin + k;
                const double* const x1_0 = x1_base + r;
                const double* const x2_0 = x2_base + col0;
                const __m256d vx1 = _mm256_loadu_pd(x1_0);
                __m256d acc0 = _mm256_mul_pd(vx1, _mm256_set1_pd(x2_0[0U]));
                __m256d acc1 = _mm256_mul_pd(vx1, _mm256_set1_pd(x2_0[1U]));
                __m256d acc2 = _mm256_mul_pd(vx1, _mm256_set1_pd(x2_0[2U]));
                __m256d acc3 = _mm256_mul_pd(vx1, _mm256_set1_pd(x2_0[3U]));
                for (std::size_t dim = 1U; dim < d; ++dim)
                {
                    const double* const x1_d = x1_base + (dim * x1_stride) + r;
                    const double* const x2_d = x2_base + (dim * x2_stride) + col0;
                    const __m256d vx = _mm256_loadu_pd(x1_d);
                    acc0 = simd_fmadd_pd(vx, _mm256_set1_pd(x2_d[0U]), acc0);
                    acc1 = simd_fmadd_pd(vx, _mm256_set1_pd(x2_d[1U]), acc1);
                    acc2 = simd_fmadd_pd(vx, _mm256_set1_pd(x2_d[2U]), acc2);
                    acc3 = simd_fmadd_pd(vx, _mm256_set1_pd(x2_d[3U]), acc3);
                }
                _mm256_storeu_pd(out0 + k, _mm256_mul_pd(acc0, vvar));
                _mm256_storeu_pd(out1 + k, _mm256_mul_pd(acc1, vvar));
                _mm256_storeu_pd(out2 + k, _mm256_mul_pd(acc2, vvar));
                _mm256_storeu_pd(out3 + k, _mm256_mul_pd(acc3, vvar));
            }
#endif
        }
        else
        {
#ifdef __AVX2__
            const __m256 vvar = _mm256_set1_ps(var);
            for (; k + 8U <= len; k += 8U)
            {
                const std::size_t r = row_begin + k;
                const float* const x1_0 = x1_base + r;
                const float* const x2_0 = x2_base + col0;
                const __m256 vx1 = _mm256_loadu_ps(x1_0);
                __m256 acc0 = _mm256_mul_ps(vx1, _mm256_set1_ps(x2_0[0U]));
                __m256 acc1 = _mm256_mul_ps(vx1, _mm256_set1_ps(x2_0[1U]));
                __m256 acc2 = _mm256_mul_ps(vx1, _mm256_set1_ps(x2_0[2U]));
                __m256 acc3 = _mm256_mul_ps(vx1, _mm256_set1_ps(x2_0[3U]));
                for (std::size_t dim = 1U; dim < d; ++dim)
                {
                    const float* const x1_d = x1_base + (dim * x1_stride) + r;
                    const float* const x2_d = x2_base + (dim * x2_stride) + col0;
                    const __m256 vx = _mm256_loadu_ps(x1_d);
                    acc0 = simd_fmadd_ps(vx, _mm256_set1_ps(x2_d[0U]), acc0);
                    acc1 = simd_fmadd_ps(vx, _mm256_set1_ps(x2_d[1U]), acc1);
                    acc2 = simd_fmadd_ps(vx, _mm256_set1_ps(x2_d[2U]), acc2);
                    acc3 = simd_fmadd_ps(vx, _mm256_set1_ps(x2_d[3U]), acc3);
                }
                _mm256_storeu_ps(out0 + k, _mm256_mul_ps(acc0, vvar));
                _mm256_storeu_ps(out1 + k, _mm256_mul_ps(acc1, vvar));
                _mm256_storeu_ps(out2 + k, _mm256_mul_ps(acc2, vvar));
                _mm256_storeu_ps(out3 + k, _mm256_mul_ps(acc3, vvar));
            }
#endif
        }
        for (; k < len; ++k)
        {
            const std::size_t r = row_begin + k;
            const T x0 = x1_base[r];
            const T* const q0 = x2_base + col0;
            T acc0 = x0 * q0[0U];
            T acc1 = x0 * q0[1U];
            T acc2 = x0 * q0[2U];
            T acc3 = x0 * q0[3U];
            for (std::size_t dim = 1U; dim < d; ++dim)
            {
                const T xd = x1_base[(dim * x1_stride) + r];
                const T* const qd = x2_base + (dim * x2_stride) + col0;
                acc0 = scalar_fmadd(xd, qd[0U], acc0);
                acc1 = scalar_fmadd(xd, qd[1U], acc1);
                acc2 = scalar_fmadd(xd, qd[2U], acc2);
                acc3 = scalar_fmadd(xd, qd[3U], acc3);
            }
            out0[k] = acc0 * var;
            out1[k] = acc1 * var;
            out2[k] = acc2 * var;
            out3[k] = acc3 * var;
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
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::exp_scaled_nonpos_f64(src, dst, len, neg_scale);
            }
            else
            {
                avx512::exp_scaled_nonpos_f32(src, dst, len, neg_scale);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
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
                    _mm256_storeu_pd(dst + k, fast_exp_nonpos_avx2_f64(_mm256_mul_pd(vd, vscale_in)));
                }
            }
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
            if (k + 2U <= len)
            {
                const __m128d vzero = _mm_setzero_pd();
                const __m128d vscale_in = _mm_set1_pd(neg_scale);
                for (; k + 2U <= len; k += 2U)
                {
                    const __m128d vd = _mm_max_pd(vzero, _mm_loadu_pd(src + k));
                    _mm_storeu_pd(dst + k, fast_exp_nonpos_sse2_f64(_mm_mul_pd(vd, vscale_in)));
                }
            }
#endif
            for (; k < len; ++k)
            {
                const double d = src[k] < 0.0 ? 0.0 : src[k];
                const double arg = d * neg_scale;
                dst[k] = (arg < -708.0) ? 0.0 : fast_exp_f64(arg);
            }
        }
        else
        {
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
                    _mm256_storeu_ps(dst + k, fast_exp_nonpos_avx2_f32(_mm256_mul_ps(vd, vscale_in)));
                }
            }
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
            if (k + 4U <= len)
            {
                const __m128 vzero = _mm_setzero_ps();
                const __m128 vscale_in = _mm_set1_ps(neg_scale);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m128 vd = _mm_max_ps(vzero, _mm_loadu_ps(src + k));
                    _mm_storeu_ps(dst + k, fast_exp_nonpos_sse2_f32(_mm_mul_ps(vd, vscale_in)));
                }
            }
#endif
            for (; k < len; ++k)
            {
                const float d = src[k] < 0.0F ? 0.0F : src[k];
                const float arg = d * neg_scale;
                dst[k] = (arg < -87.0F) ? 0.0F : fast_exp_f32(arg);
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
    /// @param[in] src 非負の `s^2` 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst Maternカーネル値が書き込まれる出力バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] scale_sq 正のMatern係数 `2 * nu / ell^2` または `2 * nu`。
    /// @param[in] nu Matern平滑度パラメータ。
    inline void matern_s2_simd_f64(
        const double* src, double* dst, std::size_t len, double scale_sq, MaternNu nu
    ) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            avx512::matern_s2_f64(src, dst, len, scale_sq, matern_nu_code(nu));
            return;
        }
#endif
        std::size_t k = 0U;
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
                    _mm256_storeu_pd(dst + k, fast_exp_nonpos_avx2_f64(_mm256_sub_pd(vzero, vu)));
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
                    const __m256d ve = fast_exp_nonpos_avx2_f64(_mm256_sub_pd(vzero, vu));
                    const __m256d nz = _mm256_cmp_pd(ve, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_pd(dst + k, _mm256_and_pd(_mm256_mul_pd(_mm256_add_pd(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256d vu2_0 = _mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc);
                    const __m256d vu2_1 = _mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k + 4U)), vc);
                    const __m256d vu0 = _mm256_sqrt_pd(vu2_0);
                    const __m256d vu1 = _mm256_sqrt_pd(vu2_1);
                    __m256d ve0{};
                    __m256d ve1{};
                    fast_exp_nonpos_avx2_f64_x2(_mm256_sub_pd(vzero, vu0), _mm256_sub_pd(vzero, vu1), ve0, ve1);
                    const __m256d nz0 = _mm256_cmp_pd(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256d nz1 = _mm256_cmp_pd(ve1, vzero, _CMP_NEQ_UQ);
                    const __m256d poly0 = simd_fmadd_pd(vu2_0, vinv3, _mm256_add_pd(vone, vu0));
                    const __m256d poly1 = simd_fmadd_pd(vu2_1, vinv3, _mm256_add_pd(vone, vu1));
                    _mm256_storeu_pd(dst + k, _mm256_and_pd(_mm256_mul_pd(poly0, ve0), nz0));
                    _mm256_storeu_pd(dst + k + 4U, _mm256_and_pd(_mm256_mul_pd(poly1, ve1), nz1));
                }
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vu2 = _mm256_mul_pd(_mm256_max_pd(vzero, _mm256_loadu_pd(src + k)), vc);
                    const __m256d vu = _mm256_sqrt_pd(vu2);
                    const __m256d ve = fast_exp_nonpos_avx2_f64(_mm256_sub_pd(vzero, vu));
                    const __m256d nz = _mm256_cmp_pd(ve, vzero, _CMP_NEQ_UQ);
                    const __m256d vpoly = simd_fmadd_pd(vu2, vinv3, _mm256_add_pd(vone, vu));
                    _mm256_storeu_pd(dst + k, _mm256_and_pd(_mm256_mul_pd(vpoly, ve), nz));
                }
            }
        }
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
        if (k + 2U <= len)
        {
            const __m128d vzero = _mm_setzero_pd();
            const __m128d vc = _mm_set1_pd(scale_sq);
            const __m128d vone = _mm_set1_pd(1.0);
            const __m128d vinv3 = _mm_set1_pd(1.0 / 3.0);
            for (; k + 2U <= len; k += 2U)
            {
                const __m128d vu2 = _mm_mul_pd(_mm_max_pd(vzero, _mm_loadu_pd(src + k)), vc);
                const __m128d vu = _mm_sqrt_pd(vu2);
                const __m128d ve = fast_exp_nonpos_sse2_f64(_mm_sub_pd(vzero, vu));
                if (nu == MaternNu::OneHalf)
                {
                    _mm_storeu_pd(dst + k, ve);
                }
                else if (nu == MaternNu::ThreeHalves)
                {
                    const __m128d nz = _mm_cmpneq_pd(ve, vzero);
                    _mm_storeu_pd(dst + k, _mm_and_pd(_mm_mul_pd(_mm_add_pd(vone, vu), ve), nz));
                }
                else
                {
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
            const double neg_u = -u;
            const double e = (neg_u < -708.0) ? 0.0 : fast_exp_f64(neg_u);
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
                dst[k] = scalar_fmadd(u2, 1.0 / 3.0, 1.0 + u) * e;
            }
        }
    }

    /// @brief binary32で二乗距離スライスに対して動径Matern相関 `k(u)` を単一パス評価します。
    /// @param[in] src 非負の `s^2` 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst Maternカーネル値が書き込まれる出力バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] scale_sq 正のMatern係数 `2 * nu / ell^2` または `2 * nu`。
    /// @param[in] nu Matern平滑度パラメータ。
    inline void matern_s2_simd_f32(const float* src, float* dst, std::size_t len, float scale_sq, MaternNu nu) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            avx512::matern_s2_f32(src, dst, len, scale_sq, matern_nu_code(nu));
            return;
        }
#endif
        std::size_t k = 0U;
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
                    _mm256_storeu_ps(dst + k, fast_exp_nonpos_avx2_f32(_mm256_sub_ps(vzero, vu)));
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
                    const __m256 ve = fast_exp_nonpos_avx2_f32(_mm256_sub_ps(vzero, vu));
                    const __m256 nz = _mm256_cmp_ps(ve, vzero, _CMP_NEQ_UQ);
                    _mm256_storeu_ps(dst + k, _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(vone, vu), ve), nz));
                }
            }
            else
            {
                for (; k + 16U <= len; k += 16U)
                {
                    const __m256 vu2_0 = _mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc);
                    const __m256 vu2_1 = _mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k + 8U)), vc);
                    const __m256 vu0 = _mm256_sqrt_ps(vu2_0);
                    const __m256 vu1 = _mm256_sqrt_ps(vu2_1);
                    __m256 ve0{};
                    __m256 ve1{};
                    fast_exp_nonpos_avx2_f32_x2(_mm256_sub_ps(vzero, vu0), _mm256_sub_ps(vzero, vu1), ve0, ve1);
                    const __m256 nz0 = _mm256_cmp_ps(ve0, vzero, _CMP_NEQ_UQ);
                    const __m256 nz1 = _mm256_cmp_ps(ve1, vzero, _CMP_NEQ_UQ);
                    const __m256 poly0 = simd_fmadd_ps(vu2_0, vinv3, _mm256_add_ps(vone, vu0));
                    const __m256 poly1 = simd_fmadd_ps(vu2_1, vinv3, _mm256_add_ps(vone, vu1));
                    _mm256_storeu_ps(dst + k, _mm256_and_ps(_mm256_mul_ps(poly0, ve0), nz0));
                    _mm256_storeu_ps(dst + k + 8U, _mm256_and_ps(_mm256_mul_ps(poly1, ve1), nz1));
                }
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vu2 = _mm256_mul_ps(_mm256_max_ps(vzero, _mm256_loadu_ps(src + k)), vc);
                    const __m256 vu = _mm256_sqrt_ps(vu2);
                    const __m256 ve = fast_exp_nonpos_avx2_f32(_mm256_sub_ps(vzero, vu));
                    const __m256 nz = _mm256_cmp_ps(ve, vzero, _CMP_NEQ_UQ);
                    const __m256 vpoly = simd_fmadd_ps(vu2, vinv3, _mm256_add_ps(vone, vu));
                    _mm256_storeu_ps(dst + k, _mm256_and_ps(_mm256_mul_ps(vpoly, ve), nz));
                }
            }
        }
#endif
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__AVX2__)
        if (k + 4U <= len)
        {
            const __m128 vzero = _mm_setzero_ps();
            const __m128 vc = _mm_set1_ps(scale_sq);
            const __m128 vone = _mm_set1_ps(1.0F);
            const __m128 vinv3 = _mm_set1_ps(1.0F / 3.0F);
            for (; k + 4U <= len; k += 4U)
            {
                const __m128 vu2 = _mm_mul_ps(_mm_max_ps(vzero, _mm_loadu_ps(src + k)), vc);
                const __m128 vu = _mm_sqrt_ps(vu2);
                const __m128 ve = fast_exp_nonpos_sse2_f32(_mm_sub_ps(vzero, vu));
                if (nu == MaternNu::OneHalf)
                {
                    _mm_storeu_ps(dst + k, ve);
                }
                else if (nu == MaternNu::ThreeHalves)
                {
                    const __m128 nz = _mm_cmpneq_ps(ve, vzero);
                    _mm_storeu_ps(dst + k, _mm_and_ps(_mm_mul_ps(_mm_add_ps(vone, vu), ve), nz));
                }
                else
                {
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
            const float neg_u = -u;
            const float e = (neg_u < -87.0F) ? 0.0F : fast_exp_f32(neg_u);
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
                dst[k] = scalar_fmadd(u2, 1.0F / 3.0F, 1.0F + u) * e;
            }
        }
    }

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

    /// @brief Rational Quadratic `(1 + max(src[k], 0) * w_scale)^(-alpha)` を単一パス融合SIMDで評価します。
    /// @details 1 ULP 精度のレジスタ融合 `log1p + exp` により中間メモリ往復を除去します。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in] src 非負二乗距離または重み付き距離 `s^2` の入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst Rational Quadratic カーネル値が書き込まれる出力バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] w_scale `w = d^2 * w_scale` の正のスケール係数（既にスケーリング済みの場合は `T{1}`）。
    /// @param[in] alpha 形状パラメータ `alpha > 0`。
    template <KernelScalarConcept T>
    inline void rq_s2(const T* src, T* dst, std::size_t len, T w_scale, T alpha) noexcept
    {
        if (len == 0U)
        {
            return;
        }
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx512_dispatch())
        {
            if constexpr (std::same_as<T, double>)
            {
                avx512::rq_s2_f64(src, dst, len, w_scale, alpha);
            }
            else
            {
                avx512::rq_s2_f32(src, dst, len, w_scale, alpha);
            }
            return;
        }
#endif
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
            constexpr double k_max_fin = std::numeric_limits<double>::max();
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vzero = _mm256_setzero_pd();
                const __m256d vw_scale = _mm256_set1_pd(w_scale);
                const __m256d vneg_alpha = _mm256_set1_pd(-alpha);
                const __m256d vmax_fin = _mm256_set1_pd(k_max_fin);
                const __m256d vunderflow = _mm256_set1_pd(-750.0);
                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd2 = _mm256_max_pd(vzero, _mm256_loadu_pd(src + k));
                    const __m256d vw = _mm256_mul_pd(vd2, vw_scale);
                    const __m256d is_inf = _mm256_cmp_pd(vw, vmax_fin, _CMP_GT_OQ);
                    const __m256d vlog = log1p_nonneg_avx2_f64(_mm256_min_pd(vw, vmax_fin));
                    const __m256d varg = _mm256_blendv_pd(_mm256_mul_pd(vlog, vneg_alpha), vunderflow, is_inf);
                    _mm256_storeu_pd(dst + k, fast_exp_nonpos_avx2_f64(varg));
                }
            }
#endif
            for (; k < len; ++k)
            {
                const double d2 = src[k] < 0.0 ? 0.0 : src[k];
                const double w = d2 * w_scale;
                if (w > k_max_fin)
                {
                    dst[k] = 0.0;
                    continue;
                }
                const double arg = log1p_nonneg_scalar_f64(w) * (-alpha);
                dst[k] = (arg < -708.0) ? 0.0 : fast_exp_f64(arg);
            }
        }
        else
        {
            constexpr float k_max_fin = std::numeric_limits<float>::max();
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 vw_scale = _mm256_set1_ps(w_scale);
                const __m256 vneg_alpha = _mm256_set1_ps(-alpha);
                const __m256 vmax_fin = _mm256_set1_ps(k_max_fin);
                const __m256 vunderflow = _mm256_set1_ps(-105.0F);
                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd2 = _mm256_max_ps(vzero, _mm256_loadu_ps(src + k));
                    const __m256 vw = _mm256_mul_ps(vd2, vw_scale);
                    const __m256 is_inf = _mm256_cmp_ps(vw, vmax_fin, _CMP_GT_OQ);
                    const __m256 vlog = log1p_nonneg_avx2_f32(_mm256_min_ps(vw, vmax_fin));
                    const __m256 varg = _mm256_blendv_ps(_mm256_mul_ps(vlog, vneg_alpha), vunderflow, is_inf);
                    _mm256_storeu_ps(dst + k, fast_exp_nonpos_avx2_f32(varg));
                }
            }
#endif
            for (; k < len; ++k)
            {
                const float d2 = src[k] < 0.0F ? 0.0F : src[k];
                const float w = d2 * w_scale;
                if (w > k_max_fin)
                {
                    dst[k] = 0.0F;
                    continue;
                }
                const float arg = log1p_nonneg_scalar_f32(w) * (-alpha);
                dst[k] = (arg < -87.0F) ? 0.0F : fast_exp_f32(arg);
            }
        }
    }

    /// @brief Rational Quadratic `(1 + max(buf[k], 0) * w_scale)^(-alpha)` をインプレース評価するラッパー。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] buf 非負距離を受け取りカーネル値で上書きされる連続バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] w_scale `w = d^2 * w_scale` の正のスケール係数。
    /// @param[in] alpha 形状パラメータ `alpha > 0`。
    template <KernelScalarConcept T> inline void rq_s2_in_place(T* buf, std::size_t len, T w_scale, T alpha) noexcept
    {
        rq_s2(buf, buf, len, w_scale, alpha);
    }

    /// @brief Periodic `exp(neg_two_inv_ell2 * sin^2(pi * sqrt(max(src[k], 0)) / period))`
    /// を単一パス融合SIMDで評価します。
    /// @details `x = sqrt(max(0, d^2)) / period` に対して整数範囲縮小 `t = |x - round(x)|` と八分円折り返しを適用し、
    /// `x >= 2^26`（binary64）または `x >= 2^16`（binary32）の巨大距離のみ厳密な `std::sin` にフォールバックします。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in] src 非負二乗距離 `d^2` の入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst Periodic カーネル値が書き込まれる出力バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] neg_two_inv_ell2 負の係数 `-2 / ell^2`。
    /// @param[in] period 周期 `period > 0`。
    template <KernelScalarConcept T>
    inline void periodic_d2(const T* src, T* dst, std::size_t len, T neg_two_inv_ell2, T period) noexcept
    {
        if (len == 0U)
        {
            return;
        }
        const T inv_period = T{1} / period;
        std::size_t k = 0U;
        if constexpr (std::same_as<T, double>)
        {
#if defined(_M_X64) || defined(__x86_64__)
            if (use_avx512_dispatch())
            {
                k = avx512::periodic_d2_prefix_f64(src, dst, len, neg_two_inv_ell2, inv_period);
                if (k >= len)
                {
                    return;
                }
            }
#endif
#ifdef __AVX2__
            if (k + 4U <= len)
            {
                const __m256d vzero = _mm256_setzero_pd();
                const __m256d vone = _mm256_set1_pd(1.0);
                const __m256d vhalf = _mm256_set1_pd(0.5);
                const __m256d vquarter = _mm256_set1_pd(0.25);
                const __m256d vmax_x = _mm256_set1_pd(67108864.0);
                const __m256d vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
                const __m256d vinv_p = _mm256_set1_pd(inv_period);
                const __m256d vneg_c = _mm256_set1_pd(neg_two_inv_ell2);

                const __m256d vpi_hi = _mm256_set1_pd(std::numbers::pi);
                const __m256d vpi_lo = _mm256_set1_pd(1.224646799147353207173764029458396604625692124678e-16);
                const __m256d vc1 = _mm256_set1_pd(-5.1677127800499700292460525111835658670375e+00);
                const __m256d vc2 = _mm256_set1_pd(2.5501640398773454438561957236351854131279e+00);
                const __m256d vc3 = _mm256_set1_pd(-5.9926452932079207671726659777637959571546e-01);
                const __m256d vc4 = _mm256_set1_pd(8.2145886611128226867461533881213807026207e-02);
                const __m256d vc5 = _mm256_set1_pd(-7.3704309457143497885579480189958173437530e-03);
                const __m256d vc6 = _mm256_set1_pd(4.6630280576761252516608694265103463689505e-04);
                const __m256d vc7 = _mm256_set1_pd(-2.1915353447830215882158565516244140417811e-05);

                for (; k + 4U <= len; k += 4U)
                {
                    const __m256d vd2 = _mm256_max_pd(vzero, _mm256_loadu_pd(src + k));
                    const __m256d vx = _mm256_mul_pd(_mm256_sqrt_pd(vd2), vinv_p);
                    if (_mm256_movemask_pd(_mm256_cmp_pd(vx, vmax_x, _CMP_GE_OQ)) != 0)
                    {
                        break;
                    }
                    const __m256d vn = _mm256_round_pd(vx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    const __m256d vt = _mm256_and_pd(vabs_mask, _mm256_sub_pd(vx, vn));
                    const __m256d use_cos = _mm256_cmp_pd(vt, vquarter, _CMP_GT_OQ);
                    const __m256d vb = _mm256_blendv_pd(vt, _mm256_sub_pd(vhalf, vt), use_cos);
                    const __m256d vb2 = _mm256_mul_pd(vb, vb);

                    __m256d vp = vc7;
                    vp = simd_fmadd_pd(vp, vb2, vc6);
                    vp = simd_fmadd_pd(vp, vb2, vc5);
                    vp = simd_fmadd_pd(vp, vb2, vc4);
                    vp = simd_fmadd_pd(vp, vb2, vc3);
                    vp = simd_fmadd_pd(vp, vb2, vc2);
                    vp = simd_fmadd_pd(vp, vb2, vc1);

                    const __m256d vs =
                        simd_fmadd_pd(vpi_hi, vb, simd_fmadd_pd(vpi_lo, vb, _mm256_mul_pd(_mm256_mul_pd(vb, vb2), vp)));
                    const __m256d vs2_raw = _mm256_mul_pd(vs, vs);
                    const __m256d vs2 = _mm256_blendv_pd(vs2_raw, _mm256_sub_pd(vone, vs2_raw), use_cos);
                    _mm256_storeu_pd(dst + k, fast_exp_nonpos_avx2_f64(_mm256_mul_pd(vs2, vneg_c)));
                }
            }
#endif
            const double pi_over_period = std::numbers::pi_v<double> / period;
            for (; k < len; ++k)
            {
                const double d2 = src[k] > 0.0 ? src[k] : 0.0;
                const double r = std::sqrt(d2);
                const double x = r * inv_period;
                double s2 = 0.0;
                if (x < 67108864.0)
                {
                    constexpr double k_magic = 6755399441055744.0;
                    const double n_int = (x + k_magic) - k_magic;
                    const double t = std::abs(x - n_int);
                    const bool use_cos = (t > 0.25);
                    const double b = use_cos ? (0.5 - t) : t;
                    const double b2 = b * b;
                    double p = -2.1915353447830215882158565516244140417811e-05;
                    p = scalar_fmadd(p, b2, 4.6630280576761252516608694265103463689505e-04);
                    p = scalar_fmadd(p, b2, -7.3704309457143497885579480189958173437530e-03);
                    p = scalar_fmadd(p, b2, 8.2145886611128226867461533881213807026207e-02);
                    p = scalar_fmadd(p, b2, -5.9926452932079207671726659777637959571546e-01);
                    p = scalar_fmadd(p, b2, 2.5501640398773454438561957236351854131279e+00);
                    p = scalar_fmadd(p, b2, -5.1677127800499700292460525111835658670375e+00);
                    const double s = scalar_fmadd(
                        std::numbers::pi, b,
                        scalar_fmadd(1.224646799147353207173764029458396604625692124678e-16, b, (b * b2) * p)
                    );
                    const double s2_raw = s * s;
                    s2 = use_cos ? (1.0 - s2_raw) : s2_raw;
                }
                else
                {
                    const double s = std::sin(pi_over_period * r);
                    s2 = s * s;
                }
                const double arg = s2 * neg_two_inv_ell2;
                dst[k] = (arg < -708.0) ? 0.0 : fast_exp_f64(arg);
            }
        }
        else
        {
#if defined(_M_X64) || defined(__x86_64__)
            if (use_avx512_dispatch())
            {
                k = avx512::periodic_d2_prefix_f32(src, dst, len, neg_two_inv_ell2, inv_period);
                if (k >= len)
                {
                    return;
                }
            }
#endif
#ifdef __AVX2__
            if (k + 8U <= len)
            {
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 vone = _mm256_set1_ps(1.0F);
                const __m256 vhalf = _mm256_set1_ps(0.5F);
                const __m256 vquarter = _mm256_set1_ps(0.25F);
                const __m256 vmax_x = _mm256_set1_ps(65536.0F);
                const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                const __m256 vinv_p = _mm256_set1_ps(inv_period);
                const __m256 vneg_c = _mm256_set1_ps(neg_two_inv_ell2);

                const __m256 vpi_hi = _mm256_set1_ps(std::numbers::pi_v<float>);
                const __m256 vpi_lo = _mm256_set1_ps(-8.742277657347586e-08F);
                const __m256 vc1 = _mm256_set1_ps(-5.167712688446045F);
                const __m256 vc2 = _mm256_set1_ps(2.550163984298706F);
                const __m256 vc3 = _mm256_set1_ps(-0.5992645025253296F);
                const __m256 vc4 = _mm256_set1_ps(0.08214588463306427F);

                for (; k + 8U <= len; k += 8U)
                {
                    const __m256 vd2 = _mm256_max_ps(vzero, _mm256_loadu_ps(src + k));
                    const __m256 vx = _mm256_mul_ps(_mm256_sqrt_ps(vd2), vinv_p);
                    if (_mm256_movemask_ps(_mm256_cmp_ps(vx, vmax_x, _CMP_GE_OQ)) != 0)
                    {
                        break;
                    }
                    const __m256 vn = _mm256_round_ps(vx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    const __m256 vt = _mm256_and_ps(vabs_mask, _mm256_sub_ps(vx, vn));
                    const __m256 use_cos = _mm256_cmp_ps(vt, vquarter, _CMP_GT_OQ);
                    const __m256 vb = _mm256_blendv_ps(vt, _mm256_sub_ps(vhalf, vt), use_cos);
                    const __m256 vb2 = _mm256_mul_ps(vb, vb);

                    __m256 vp = vc4;
                    vp = simd_fmadd_ps(vp, vb2, vc3);
                    vp = simd_fmadd_ps(vp, vb2, vc2);
                    vp = simd_fmadd_ps(vp, vb2, vc1);

                    const __m256 vs =
                        simd_fmadd_ps(vpi_hi, vb, simd_fmadd_ps(vpi_lo, vb, _mm256_mul_ps(_mm256_mul_ps(vb, vb2), vp)));
                    const __m256 vs2_raw = _mm256_mul_ps(vs, vs);
                    const __m256 vs2 = _mm256_blendv_ps(vs2_raw, _mm256_sub_ps(vone, vs2_raw), use_cos);
                    _mm256_storeu_ps(dst + k, fast_exp_nonpos_avx2_f32(_mm256_mul_ps(vs2, vneg_c)));
                }
            }
#endif
            const float pi_over_period = std::numbers::pi_v<float> / period;
            for (; k < len; ++k)
            {
                const float d2 = src[k] > 0.0F ? src[k] : 0.0F;
                const float r = std::sqrt(d2);
                const float x = r * inv_period;
                float s2 = 0.0F;
                if (x < 65536.0F)
                {
                    constexpr float k_magic = 12582912.0F;
                    const float n_int = (x + k_magic) - k_magic;
                    const float t = std::abs(x - n_int);
                    const bool use_cos = (t > 0.25F);
                    const float b = use_cos ? (0.5F - t) : t;
                    const float b2 = b * b;
                    float p = 0.08214588463306427F;
                    p = scalar_fmadd(p, b2, -0.5992645025253296F);
                    p = scalar_fmadd(p, b2, 2.550163984298706F);
                    p = scalar_fmadd(p, b2, -5.167712688446045F);
                    const auto s = scalar_fmadd(
                        std::numbers::pi_v<float>, b, scalar_fmadd(-8.742277657347586e-08F, b, (b * b2) * p)
                    );
                    const float s2_raw = s * s;
                    s2 = use_cos ? (1.0F - s2_raw) : s2_raw;
                }
                else
                {
                    const float s = std::sin(pi_over_period * r);
                    s2 = s * s;
                }
                const float arg = s2 * neg_two_inv_ell2;
                dst[k] = (arg < -87.0F) ? 0.0F : fast_exp_f32(arg);
            }
        }
    }

    /// @brief Periodic カーネルをインプレース評価するラッパー。
    /// @tparam T 格納用浮動小数点スカラー型（`double` または `float`）。
    /// @param[in,out] buf 非負二乗距離 `d^2` を受け取りカーネル値で上書きされる連続バッファ。
    /// @param[in] len 連続要素数。
    /// @param[in] neg_two_inv_ell2 負の係数 `-2 / ell^2`。
    /// @param[in] period 周期 `period > 0`。
    template <KernelScalarConcept T>
    inline void periodic_d2_in_place(T* buf, std::size_t len, T neg_two_inv_ell2, T period) noexcept
    {
        periodic_d2(buf, buf, len, neg_two_inv_ell2, period);
    }

}  // namespace cxxgpr::detail
