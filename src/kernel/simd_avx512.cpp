// SPDX-License-Identifier: Apache-2.0
/// @file simd_avx512.cpp
/// @brief 実行時 CPUID+XGETBV ディスパッチ向けの隔離された x86-64 AVX-512 カーネル実装。
/// @details 標準ライブラリテンプレートや公開ヘッダを一切インクルードせず、純粋な AVX-512 イントリンシックと
/// 8 要素未満（binary64）／16 要素未満（binary32）のマスク末尾処理のみで構成することで、MSVC リンカの
/// COMDAT 折り畳みによる EVEX 命令漏洩を構造的に排除する。

#include "kernel/simd_avx512.hpp"

#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace cxxgpr::detail::avx512
{

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)

    namespace
    {

        /// @brief binary64 `fast_exp` 用の `log2(e)` 定数。
        constexpr double k_log2e_f64 = __builtin_bit_cast(double, std::uint64_t{0x3ff71547652b82feULL});
        /// @brief binary64 `fast_exp` 用の `ln(2)` 上位部（`0x3fe62e42fefa3800`）。
        constexpr double k_ln2_hi_f64 = __builtin_bit_cast(double, std::uint64_t{0x3fe62e42fefa3800ULL});
        /// @brief binary64 `fast_exp` 用の `ln(2)` 下位部（`0x3d2ef35793c76730`）。
        constexpr double k_ln2_lo_f64 = 0x1.ef35793c76730p-45;
        /// @brief binary64 `fast_exp` の 0 次係数。
        constexpr double k_exp_c0_f64 = 1.0;
        /// @brief binary64 `fast_exp` の 2 次係数。
        constexpr double k_exp_c2_f64 = 5.00000000000000111e-01;
        /// @brief binary64 `fast_exp` の 3 次係数。
        constexpr double k_exp_c3_f64 = 1.66666666666666713e-01;
        /// @brief binary64 `fast_exp` の 4 次係数。
        constexpr double k_exp_c4_f64 = 4.16666666666241567e-02;
        /// @brief binary64 `fast_exp` の 5 次係数。
        constexpr double k_exp_c5_f64 = 8.33333333332614105e-03;
        /// @brief binary64 `fast_exp` の 6 次係数。
        constexpr double k_exp_c6_f64 = 1.38888889171985878e-03;
        /// @brief binary64 `fast_exp` の 7 次係数。
        constexpr double k_exp_c7_f64 = 1.98412698748021734e-04;
        /// @brief binary64 `fast_exp` の 8 次係数。
        constexpr double k_exp_c8_f64 = 2.48015213198796721e-05;
        /// @brief binary64 `fast_exp` の 9 次係数。
        constexpr double k_exp_c9_f64 = 2.75572554238798413e-06;
        /// @brief binary64 `fast_exp` の 10 次係数。
        constexpr double k_exp_c10_f64 = 2.76200769161133283e-07;
        /// @brief binary64 `fast_exp` の 11 次係数。
        constexpr double k_exp_c11_f64 = 2.51052070646442396e-08;

        /// @brief binary32 `fast_exp` 用の `log2(e)` 定数（`0x3fb8aa3b`）。
        constexpr float k_log2e_f32 = __builtin_bit_cast(float, std::uint32_t{0x3fb8aa3bU});
        /// @brief binary32 `fast_exp` 用の `ln(2)` 上位部（`0x3f317200`）。
        constexpr float k_ln2_hi_f32 = __builtin_bit_cast(float, std::uint32_t{0x3f317200U});
        /// @brief binary32 `fast_exp` 用の `ln(2)` 下位部（`0x35bfbe8e`）。
        constexpr float k_ln2_lo_f32 = 0x1.7f7d1cp-20F;
        /// @brief binary32 `fast_exp` の 0 次係数。
        constexpr float k_exp_c0_f32 = 1.0F;
        /// @brief binary32 `fast_exp` の 2 次係数。
        constexpr float k_exp_c2_f32 = 5.000000000e-01F;
        /// @brief binary32 `fast_exp` の 3 次係数。
        constexpr float k_exp_c3_f32 = 1.666657627e-01F;
        /// @brief binary32 `fast_exp` の 4 次係数。
        constexpr float k_exp_c4_f32 = 4.166646674e-02F;
        /// @brief binary32 `fast_exp` の 5 次係数。
        constexpr float k_exp_c5_f32 = 8.363175206e-03F;
        /// @brief binary32 `fast_exp` の 6 次係数。
        constexpr float k_exp_c6_f32 = 1.393364393e-03F;

        /// @brief 8 レーン未満の端数要素に対する binary64 マスクを生成する。
        /// @param[in] rem 残り要素数（`1 <= rem < 8`）。
        /// @return 下位 `rem` ビットが 1 の `__mmask8`。
        [[nodiscard]] __mmask8 tail_mask8(std::size_t rem) noexcept
        {
            return static_cast<__mmask8>((1U << rem) - 1U);
        }

        /// @brief 16 レーン未満の端数要素に対する binary32 マスクを生成する。
        /// @param[in] rem 残り要素数（`1 <= rem < 16`）。
        /// @return 下位 `rem` ビットが 1 の `__mmask16`。
        [[nodiscard]] __mmask16 tail_mask16(std::size_t rem) noexcept
        {
            return static_cast<__mmask16>((1U << rem) - 1U);
        }

        /// @brief 8 本の非正 binary64 レーンに対して `exp(x)` を評価する。
        /// @param[in] vx_raw 非正の指数ベクトル。
        /// @return 評価された `exp(x)` ベクトル。
        [[nodiscard]] __m512d exp_nonpos_pd(__m512d vx_raw) noexcept
        {
            const __m512d vmin_x = _mm512_set1_pd(-708.0);
            const __m512d vlog2e = _mm512_set1_pd(k_log2e_f64);
            const __m512d vmagic = _mm512_set1_pd(6755399441055744.0);
            const __m512d vln2_hi = _mm512_set1_pd(k_ln2_hi_f64);
            const __m512d vln2_lo = _mm512_set1_pd(k_ln2_lo_f64);
            const __m512i v1023 = _mm512_set1_epi64(1023LL);

            const __mmask8 vmask = _mm512_cmp_pd_mask(vx_raw, vmin_x, _CMP_NLT_UQ);
            const __m512d vx = _mm512_max_pd(vmin_x, vx_raw);
            const __m512d vd_int = _mm512_fmadd_pd(vx, vlog2e, vmagic);
            const __m512d vn = _mm512_sub_pd(vd_int, vmagic);
            const __m512d vg = _mm512_fnmadd_pd(vn, vln2_lo, _mm512_fnmadd_pd(vn, vln2_hi, vx));

            const __m512d vg2 = _mm512_mul_pd(vg, vg);
            const __m512d vg4 = _mm512_mul_pd(vg2, vg2);
            const __m512d vg8 = _mm512_mul_pd(vg4, vg4);

            const __m512d p01 = _mm512_add_pd(_mm512_set1_pd(k_exp_c0_f64), vg);
            const __m512d p23 = _mm512_fmadd_pd(_mm512_set1_pd(k_exp_c3_f64), vg, _mm512_set1_pd(k_exp_c2_f64));
            const __m512d p45 = _mm512_fmadd_pd(_mm512_set1_pd(k_exp_c5_f64), vg, _mm512_set1_pd(k_exp_c4_f64));
            const __m512d p67 = _mm512_fmadd_pd(_mm512_set1_pd(k_exp_c7_f64), vg, _mm512_set1_pd(k_exp_c6_f64));
            const __m512d p89 = _mm512_fmadd_pd(_mm512_set1_pd(k_exp_c9_f64), vg, _mm512_set1_pd(k_exp_c8_f64));
            const __m512d pab = _mm512_fmadd_pd(_mm512_set1_pd(k_exp_c11_f64), vg, _mm512_set1_pd(k_exp_c10_f64));

            const __m512d p03 = _mm512_fmadd_pd(p23, vg2, p01);
            const __m512d p47 = _mm512_fmadd_pd(p67, vg2, p45);
            const __m512d p8b = _mm512_fmadd_pd(pab, vg2, p89);
            const __m512d p07 = _mm512_fmadd_pd(p47, vg4, p03);
            const __m512d vp = _mm512_fmadd_pd(p8b, vg8, p07);

            const __m512i vexp_bits = _mm512_slli_epi64(_mm512_add_epi64(_mm512_castpd_si512(vd_int), v1023), 52);
            return _mm512_maskz_mul_pd(vmask, vp, _mm512_castsi512_pd(vexp_bits));
        }

        /// @brief 16 本の非正 binary32 レーンに対して `exp(x)` を評価する。
        /// @param[in] vx_raw 非正の指数ベクトル。
        /// @return 評価された `exp(x)` ベクトル。
        [[nodiscard]] __m512 exp_nonpos_ps(__m512 vx_raw) noexcept
        {
            const __m512 vmin_x = _mm512_set1_ps(-87.0F);
            const __m512 vlog2e = _mm512_set1_ps(k_log2e_f32);
            const __m512 vmagic = _mm512_set1_ps(12582912.0F);
            const __m512 vln2_hi = _mm512_set1_ps(k_ln2_hi_f32);
            const __m512 vln2_lo = _mm512_set1_ps(k_ln2_lo_f32);
            const __m512i v127 = _mm512_set1_epi32(127);

            const __mmask16 vmask = _mm512_cmp_ps_mask(vx_raw, vmin_x, _CMP_NLT_UQ);
            const __m512 vx = _mm512_max_ps(vmin_x, vx_raw);
            const __m512 vd_int = _mm512_fmadd_ps(vx, vlog2e, vmagic);
            const __m512 vn = _mm512_sub_ps(vd_int, vmagic);
            const __m512 vg = _mm512_fnmadd_ps(vn, vln2_lo, _mm512_fnmadd_ps(vn, vln2_hi, vx));

            const __m512 vg2 = _mm512_mul_ps(vg, vg);
            const __m512 vg4 = _mm512_mul_ps(vg2, vg2);

            const __m512 p01 = _mm512_add_ps(_mm512_set1_ps(k_exp_c0_f32), vg);
            const __m512 p23 = _mm512_fmadd_ps(_mm512_set1_ps(k_exp_c3_f32), vg, _mm512_set1_ps(k_exp_c2_f32));
            const __m512 p45 = _mm512_fmadd_ps(_mm512_set1_ps(k_exp_c5_f32), vg, _mm512_set1_ps(k_exp_c4_f32));

            const __m512 p03 = _mm512_fmadd_ps(p23, vg2, p01);
            const __m512 p46 = _mm512_fmadd_ps(_mm512_set1_ps(k_exp_c6_f32), vg2, p45);
            const __m512 vp = _mm512_fmadd_ps(p46, vg4, p03);

            const __m512i vexp_bits = _mm512_slli_epi32(_mm512_add_epi32(_mm512_castps_si512(vd_int), v127), 23);
            return _mm512_maskz_mul_ps(vmask, vp, _mm512_castsi512_ps(vexp_bits));
        }

        /// @brief 8 本の非負有限 binary64 レーンに対して 1 ULP 精度の `log1p(w)` を評価する。
        /// @param[in] vw_fin `[0, DBL_MAX]` にクランプ済みの入力ベクトル。
        /// @return `log(1 + w)` ベクトル。
        [[nodiscard]] __m512d log1p_nonneg_pd(__m512d vw_fin) noexcept
        {
            const __m512d vone = _mm512_set1_pd(1.0);
            const __m512d vtwo = _mm512_set1_pd(2.0);
            const __m512d vhalf = _mm512_set1_pd(0.5);
            const __m512i voffset = _mm512_set1_epi64(0x00095F619980C433LL);
            const __m512i v1023 = _mm512_set1_epi64(1023LL);
            const __m512i v1022 = _mm512_set1_epi64(1022LL);

            const __m512d vu = _mm512_add_pd(vone, vw_fin);
            const __m512i vu_bits = _mm512_castpd_si512(vu);
            const __m512i vk = _mm512_sub_epi64(_mm512_srli_epi64(_mm512_add_epi64(vu_bits, voffset), 52), v1023);
            const __mmask8 k_nonzero = _mm512_cmpneq_epi64_mask(vk, _mm512_setzero_si512());

            const __mmask8 w_ge_1 = _mm512_cmp_pd_mask(vw_fin, vone, _CMP_GE_OQ);
            const __m512d c_hi = _mm512_sub_pd(vone, _mm512_sub_pd(vu, vw_fin));
            const __m512d c_lo = _mm512_sub_pd(vw_fin, _mm512_sub_pd(vu, vone));
            const __m512d vc_raw = _mm512_mask_blend_pd(w_ge_1, c_lo, c_hi);

            const __mmask8 k_le_1022 = _mm512_cmple_epi64_mask(vk, v1022);
            const __m512i vscale_bits = _mm512_slli_epi64(_mm512_sub_epi64(v1023, vk), 52);
            const __m512d vscale = _mm512_castsi512_pd(_mm512_maskz_mov_epi64(k_le_1022, vscale_bits));
            const __m512d vc = _mm512_maskz_mul_pd(k_nonzero, vc_raw, vscale);

            const __m512i vg_bits = _mm512_sub_epi64(vu_bits, _mm512_slli_epi64(vk, 52));
            const __m512d vf_reduced = _mm512_sub_pd(_mm512_castsi512_pd(vg_bits), vone);
            const __m512d vf = _mm512_mask_blend_pd(k_nonzero, vw_fin, vf_reduced);

            const __m512d vs = _mm512_div_pd(vf, _mm512_add_pd(vtwo, vf));
            const __m512d vz = _mm512_mul_pd(vs, vs);
            const __m512d vw2 = _mm512_mul_pd(vz, vz);

            const __m512d vlg1 = _mm512_set1_pd(6.666666666666735130e-01);
            const __m512d vlg2 = _mm512_set1_pd(3.999999999940941908e-01);
            const __m512d vlg3 = _mm512_set1_pd(2.857142874366239149e-01);
            const __m512d vlg4 = _mm512_set1_pd(2.222219843214978396e-01);
            const __m512d vlg5 = _mm512_set1_pd(1.818357216161805012e-01);
            const __m512d vlg6 = _mm512_set1_pd(1.531383769920937332e-01);
            const __m512d vlg7 = _mm512_set1_pd(1.479819860511658591e-01);

            const __m512d vt1 = _mm512_mul_pd(vw2, _mm512_fmadd_pd(vw2, _mm512_fmadd_pd(vw2, vlg6, vlg4), vlg2));
            const __m512d vt2 = _mm512_mul_pd(
                vz, _mm512_fmadd_pd(vw2, _mm512_fmadd_pd(vw2, _mm512_fmadd_pd(vw2, vlg7, vlg5), vlg3), vlg1)
            );
            const __m512d vr = _mm512_add_pd(vt2, vt1);
            const __m512d vhfsq = _mm512_mul_pd(vhalf, _mm512_mul_pd(vf, vf));
            const __m512d vdk = _mm512_cvtepi64_pd(vk);

            const __m512d vln2_hi = _mm512_set1_pd(__builtin_bit_cast(double, std::uint64_t{0x3fe62e42fee00000ULL}));
            const __m512d vln2_lo = _mm512_set1_pd(1.90821492927058770002e-10);
            const __m512d vcorr = _mm512_fmadd_pd(vs, _mm512_add_pd(vhfsq, vr), _mm512_fmadd_pd(vdk, vln2_lo, vc));
            return _mm512_fnmadd_pd(vone, _mm512_sub_pd(_mm512_sub_pd(vhfsq, vcorr), vf), _mm512_mul_pd(vdk, vln2_hi));
        }

        /// @brief 16 本の非負有限 binary32 レーンに対して 1 ULP 精度の `log1p(w)` を評価する。
        /// @param[in] vw_fin `[0, FLT_MAX]` にクランプ済みの入力ベクトル。
        /// @return `log(1 + w)` ベクトル。
        [[nodiscard]] __m512 log1p_nonneg_ps(__m512 vw_fin) noexcept
        {
            const __m512 vone = _mm512_set1_ps(1.0F);
            const __m512 vtwo = _mm512_set1_ps(2.0F);
            const __m512 vhalf = _mm512_set1_ps(0.5F);
            const __m512i voffset = _mm512_set1_epi32(0x004AFB0D);
            const __m512i v127 = _mm512_set1_epi32(127);
            const __m512i v126 = _mm512_set1_epi32(126);

            const __m512 vu = _mm512_add_ps(vone, vw_fin);
            const __m512i vu_bits = _mm512_castps_si512(vu);
            const __m512i vk = _mm512_sub_epi32(_mm512_srli_epi32(_mm512_add_epi32(vu_bits, voffset), 23), v127);
            const __mmask16 k_nonzero = _mm512_cmpneq_epi32_mask(vk, _mm512_setzero_si512());

            const __mmask16 w_ge_1 = _mm512_cmp_ps_mask(vw_fin, vone, _CMP_GE_OQ);
            const __m512 c_hi = _mm512_sub_ps(vone, _mm512_sub_ps(vu, vw_fin));
            const __m512 c_lo = _mm512_sub_ps(vw_fin, _mm512_sub_ps(vu, vone));
            const __m512 vc_raw = _mm512_mask_blend_ps(w_ge_1, c_lo, c_hi);

            const __mmask16 k_le_126 = _mm512_cmple_epi32_mask(vk, v126);
            const __m512i vscale_bits = _mm512_slli_epi32(_mm512_sub_epi32(v127, vk), 23);
            const __m512 vscale = _mm512_castsi512_ps(_mm512_maskz_mov_epi32(k_le_126, vscale_bits));
            const __m512 vc = _mm512_maskz_mul_ps(k_nonzero, vc_raw, vscale);

            const __m512i vg_bits = _mm512_sub_epi32(vu_bits, _mm512_slli_epi32(vk, 23));
            const __m512 vf_reduced = _mm512_sub_ps(_mm512_castsi512_ps(vg_bits), vone);
            const __m512 vf = _mm512_mask_blend_ps(k_nonzero, vw_fin, vf_reduced);

            const __m512 vs = _mm512_div_ps(vf, _mm512_add_ps(vtwo, vf));
            const __m512 vz = _mm512_mul_ps(vs, vs);

            const __m512 vlg1 = _mm512_set1_ps(0.6666666865348816F);
            const __m512 vlg2 = _mm512_set1_ps(0.4000000059604645F);
            const __m512 vlg3 = _mm512_set1_ps(0.2857142984867096F);
            const __m512 vlg4 = _mm512_set1_ps(0.2222219854593277F);

            const __m512 vr = _mm512_mul_ps(
                vz, _mm512_fmadd_ps(vz, _mm512_fmadd_ps(vz, _mm512_fmadd_ps(vz, vlg4, vlg3), vlg2), vlg1)
            );
            const __m512 vhfsq = _mm512_mul_ps(vhalf, _mm512_mul_ps(vf, vf));
            const __m512 vdk = _mm512_cvtepi32_ps(vk);

            const __m512 vln2_hi = _mm512_set1_ps(__builtin_bit_cast(float, std::uint32_t{0x3f317200U}));
            const __m512 vln2_lo = _mm512_set1_ps(1.428606765330187e-06F);
            const __m512 vcorr = _mm512_fmadd_ps(vs, _mm512_add_ps(vhfsq, vr), _mm512_fmadd_ps(vdk, vln2_lo, vc));
            return _mm512_fnmadd_ps(vone, _mm512_sub_ps(_mm512_sub_ps(vhfsq, vcorr), vf), _mm512_mul_ps(vdk, vln2_hi));
        }

    }  // namespace

    /// @brief AVX-512 で `dst[k] = src[k] * weight` を binary64 スライスに適用する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void scale_set_slice_f64(double* dst, const double* src, double weight, std::size_t len) noexcept
    {
        // 8 レーン単位の本体ループとマスク付き端数ストアで境界外アクセスなしに処理する。
        const __m512d vw = _mm512_set1_pd(weight);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            _mm512_storeu_pd(dst + k, _mm512_mul_pd(_mm512_loadu_pd(src + k), vw));
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            _mm512_mask_storeu_pd(dst + k, m, _mm512_mul_pd(_mm512_maskz_loadu_pd(m, src + k), vw));
        }
    }

    /// @brief AVX-512 で `dst[k] = src[k] * weight` を binary32 スライスに適用する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void scale_set_slice_f32(float* dst, const float* src, float weight, std::size_t len) noexcept
    {
        const __m512 vw = _mm512_set1_ps(weight);
        std::size_t k = 0U;
        for (; k + 16U <= len; k += 16U)
        {
            _mm512_storeu_ps(dst + k, _mm512_mul_ps(_mm512_loadu_ps(src + k), vw));
        }
        if (k < len)
        {
            const __mmask16 m = tail_mask16(len - k);
            _mm512_mask_storeu_ps(dst + k, m, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, src + k), vw));
        }
    }

    /// @brief AVX-512 で `dst[k] += src[k] * weight` を binary64 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void axpy_slice_f64(double* dst, const double* src, double weight, std::size_t len) noexcept
    {
        const __m512d vw = _mm512_set1_pd(weight);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            _mm512_storeu_pd(dst + k, _mm512_fmadd_pd(_mm512_loadu_pd(src + k), vw, _mm512_loadu_pd(dst + k)));
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            const __m512d vd = _mm512_maskz_loadu_pd(m, dst + k);
            const __m512d vs = _mm512_maskz_loadu_pd(m, src + k);
            _mm512_mask_storeu_pd(dst + k, m, _mm512_fmadd_pd(vs, vw, vd));
        }
    }

    /// @brief AVX-512 で `dst[k] += src[k] * weight` を binary32 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void axpy_slice_f32(float* dst, const float* src, float weight, std::size_t len) noexcept
    {
        const __m512 vw = _mm512_set1_ps(weight);
        std::size_t k = 0U;
        for (; k + 16U <= len; k += 16U)
        {
            _mm512_storeu_ps(dst + k, _mm512_fmadd_ps(_mm512_loadu_ps(src + k), vw, _mm512_loadu_ps(dst + k)));
        }
        if (k < len)
        {
            const __mmask16 m = tail_mask16(len - k);
            const __m512 vd = _mm512_maskz_loadu_ps(m, dst + k);
            const __m512 vs = _mm512_maskz_loadu_ps(m, src + k);
            _mm512_mask_storeu_ps(dst + k, m, _mm512_fmadd_ps(vs, vw, vd));
        }
    }

    /// @brief AVX-512 で 4 本の binary64 スライスを `dst` に融合累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] s0 第 1 入力スライス。
    /// @param[in] w0 第 1 スライスの重み。
    /// @param[in] s1 第 2 入力スライス。
    /// @param[in] w1 第 2 スライスの重み。
    /// @param[in] s2 第 3 入力スライス。
    /// @param[in] w2 第 3 スライスの重み。
    /// @param[in] s3 第 4 入力スライス。
    /// @param[in] w3 第 4 スライスの重み。
    /// @param[in] len 要素数。
    void axpy_slice_4_f64(
        double* dst,
        const double* s0,
        double w0,
        const double* s1,
        double w1,
        const double* s2,
        double w2,
        const double* s3,
        double w3,
        std::size_t len
    ) noexcept
    {
        const __m512d vw0 = _mm512_set1_pd(w0);
        const __m512d vw1 = _mm512_set1_pd(w1);
        const __m512d vw2 = _mm512_set1_pd(w2);
        const __m512d vw3 = _mm512_set1_pd(w3);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            __m512d vd = _mm512_loadu_pd(dst + k);
            vd = _mm512_fmadd_pd(_mm512_loadu_pd(s0 + k), vw0, vd);
            vd = _mm512_fmadd_pd(_mm512_loadu_pd(s1 + k), vw1, vd);
            vd = _mm512_fmadd_pd(_mm512_loadu_pd(s2 + k), vw2, vd);
            vd = _mm512_fmadd_pd(_mm512_loadu_pd(s3 + k), vw3, vd);
            _mm512_storeu_pd(dst + k, vd);
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            __m512d vd = _mm512_maskz_loadu_pd(m, dst + k);
            vd = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(m, s0 + k), vw0, vd);
            vd = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(m, s1 + k), vw1, vd);
            vd = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(m, s2 + k), vw2, vd);
            vd = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(m, s3 + k), vw3, vd);
            _mm512_mask_storeu_pd(dst + k, m, vd);
        }
    }

    /// @brief AVX-512 で 4 本の binary32 スライスを `dst` に融合累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] s0 第 1 入力スライス。
    /// @param[in] w0 第 1 スライスの重み。
    /// @param[in] s1 第 2 入力スライス。
    /// @param[in] w1 第 2 スライスの重み。
    /// @param[in] s2 第 3 入力スライス。
    /// @param[in] w2 第 3 スライスの重み。
    /// @param[in] s3 第 4 入力スライス。
    /// @param[in] w3 第 4 スライスの重み。
    /// @param[in] len 要素数。
    void axpy_slice_4_f32(
        float* dst,
        const float* s0,
        float w0,
        const float* s1,
        float w1,
        const float* s2,
        float w2,
        const float* s3,
        float w3,
        std::size_t len
    ) noexcept
    {
        const __m512 vw0 = _mm512_set1_ps(w0);
        const __m512 vw1 = _mm512_set1_ps(w1);
        const __m512 vw2 = _mm512_set1_ps(w2);
        const __m512 vw3 = _mm512_set1_ps(w3);
        std::size_t k = 0U;
        for (; k + 16U <= len; k += 16U)
        {
            __m512 vd = _mm512_loadu_ps(dst + k);
            vd = _mm512_fmadd_ps(_mm512_loadu_ps(s0 + k), vw0, vd);
            vd = _mm512_fmadd_ps(_mm512_loadu_ps(s1 + k), vw1, vd);
            vd = _mm512_fmadd_ps(_mm512_loadu_ps(s2 + k), vw2, vd);
            vd = _mm512_fmadd_ps(_mm512_loadu_ps(s3 + k), vw3, vd);
            _mm512_storeu_ps(dst + k, vd);
        }
        if (k < len)
        {
            const __mmask16 m = tail_mask16(len - k);
            __m512 vd = _mm512_maskz_loadu_ps(m, dst + k);
            vd = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, s0 + k), vw0, vd);
            vd = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, s1 + k), vw1, vd);
            vd = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, s2 + k), vw2, vd);
            vd = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, s3 + k), vw3, vd);
            _mm512_mask_storeu_ps(dst + k, m, vd);
        }
    }

    /// @brief AVX-512 で `dst[k] = static_cast<double>(src[k]) * weight` を評価する。
    /// @param[out] dst binary64 出力先スライスバッファ。
    /// @param[in] src binary32 入力スライスバッファ。
    /// @param[in] weight binary64 スカラー乗数。
    /// @param[in] len 要素数。
    void scale_set_f32_to_f64_slice(double* dst, const float* src, double weight, std::size_t len) noexcept
    {
        const __m512d vw = _mm512_set1_pd(weight);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            const __m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(src + k));
            _mm512_storeu_pd(dst + k, _mm512_mul_pd(vs, vw));
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            const __m512d vs = _mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, src + k));
            _mm512_mask_storeu_pd(dst + k, m, _mm512_mul_pd(vs, vw));
        }
    }

    /// @brief AVX-512 で `dst[k] += static_cast<double>(src[k]) * weight` を累積する。
    /// @param[in,out] dst binary64 累積先スライスバッファ。
    /// @param[in] src binary32 入力スライスバッファ。
    /// @param[in] weight binary64 スカラー乗数。
    /// @param[in] len 要素数。
    void axpy_f32_to_f64_slice(double* dst, const float* src, double weight, std::size_t len) noexcept
    {
        const __m512d vw = _mm512_set1_pd(weight);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            const __m512d vd = _mm512_loadu_pd(dst + k);
            const __m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(src + k));
            _mm512_storeu_pd(dst + k, _mm512_fmadd_pd(vs, vw, vd));
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            const __m512d vd = _mm512_maskz_loadu_pd(m, dst + k);
            const __m512d vs = _mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, src + k));
            _mm512_mask_storeu_pd(dst + k, m, _mm512_fmadd_pd(vs, vw, vd));
        }
    }

    /// @brief AVX-512 で 4 本の binary32 スライスを binary64 に昇格しながら `dst` へ融合累積する。
    /// @param[in,out] dst binary64 累積先スライスバッファ。
    /// @param[in] s0 第 1 binary32 入力スライス。
    /// @param[in] w0 第 1 スライスの binary64 重み。
    /// @param[in] s1 第 2 binary32 入力スライス。
    /// @param[in] w1 第 2 スライスの binary64 重み。
    /// @param[in] s2 第 3 binary32 入力スライス。
    /// @param[in] w2 第 3 スライスの binary64 重み。
    /// @param[in] s3 第 4 binary32 入力スライス。
    /// @param[in] w3 第 4 スライスの binary64 重み。
    /// @param[in] len 要素数。
    void axpy_f32_to_f64_slice_4(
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
        const __m512d vw0 = _mm512_set1_pd(w0);
        const __m512d vw1 = _mm512_set1_pd(w1);
        const __m512d vw2 = _mm512_set1_pd(w2);
        const __m512d vw3 = _mm512_set1_pd(w3);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            __m512d vd = _mm512_loadu_pd(dst + k);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(s0 + k)), vw0, vd);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(s1 + k)), vw1, vd);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(s2 + k)), vw2, vd);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(s3 + k)), vw3, vd);
            _mm512_storeu_pd(dst + k, vd);
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            __m512d vd = _mm512_maskz_loadu_pd(m, dst + k);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, s0 + k)), vw0, vd);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, s1 + k)), vw1, vd);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, s2 + k)), vw2, vd);
            vd = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, s3 + k)), vw3, vd);
            _mm512_mask_storeu_pd(dst + k, m, vd);
        }
    }

    /// @brief AVX-512 で `dst[k] = (x[k] - x_ref)^2 * inv_ell2` を binary64 スライスに代入する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void set_scaled_sq_diff_slice_f64(
        double* dst, const double* x, double x_ref, double inv_ell2, std::size_t len
    ) noexcept
    {
        const __m512d vref = _mm512_set1_pd(x_ref);
        const __m512d vw = _mm512_set1_pd(inv_ell2);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            const __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(x + k), vref);
            _mm512_storeu_pd(dst + k, _mm512_mul_pd(_mm512_mul_pd(diff, diff), vw));
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            const __m512d diff = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, x + k), vref);
            _mm512_mask_storeu_pd(dst + k, m, _mm512_mul_pd(_mm512_mul_pd(diff, diff), vw));
        }
    }

    /// @brief AVX-512 で `dst[k] = (x[k] - x_ref)^2 * inv_ell2` を binary32 スライスに代入する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void set_scaled_sq_diff_slice_f32(float* dst, const float* x, float x_ref, float inv_ell2, std::size_t len) noexcept
    {
        const __m512 vref = _mm512_set1_ps(x_ref);
        const __m512 vw = _mm512_set1_ps(inv_ell2);
        std::size_t k = 0U;
        for (; k + 16U <= len; k += 16U)
        {
            const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + k), vref);
            _mm512_storeu_ps(dst + k, _mm512_mul_ps(_mm512_mul_ps(diff, diff), vw));
        }
        if (k < len)
        {
            const __mmask16 m = tail_mask16(len - k);
            const __m512 diff = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + k), vref);
            _mm512_mask_storeu_ps(dst + k, m, _mm512_mul_ps(_mm512_mul_ps(diff, diff), vw));
        }
    }

    /// @brief AVX-512 で `dst[k] += (x[k] - x_ref)^2 * inv_ell2` を binary64 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void add_scaled_sq_diff_slice_f64(
        double* dst, const double* x, double x_ref, double inv_ell2, std::size_t len
    ) noexcept
    {
        const __m512d vref = _mm512_set1_pd(x_ref);
        const __m512d vw = _mm512_set1_pd(inv_ell2);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            const __m512d vd = _mm512_loadu_pd(dst + k);
            const __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(x + k), vref);
            _mm512_storeu_pd(dst + k, _mm512_fmadd_pd(_mm512_mul_pd(diff, diff), vw, vd));
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            const __m512d vd = _mm512_maskz_loadu_pd(m, dst + k);
            const __m512d diff = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, x + k), vref);
            _mm512_mask_storeu_pd(dst + k, m, _mm512_fmadd_pd(_mm512_mul_pd(diff, diff), vw, vd));
        }
    }

    /// @brief AVX-512 で `dst[k] += (x[k] - x_ref)^2 * inv_ell2` を binary32 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void add_scaled_sq_diff_slice_f32(float* dst, const float* x, float x_ref, float inv_ell2, std::size_t len) noexcept
    {
        const __m512 vref = _mm512_set1_ps(x_ref);
        const __m512 vw = _mm512_set1_ps(inv_ell2);
        std::size_t k = 0U;
        for (; k + 16U <= len; k += 16U)
        {
            const __m512 vd = _mm512_loadu_ps(dst + k);
            const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + k), vref);
            _mm512_storeu_ps(dst + k, _mm512_fmadd_ps(_mm512_mul_ps(diff, diff), vw, vd));
        }
        if (k < len)
        {
            const __mmask16 m = tail_mask16(len - k);
            const __m512 vd = _mm512_maskz_loadu_ps(m, dst + k);
            const __m512 diff = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + k), vref);
            _mm512_mask_storeu_ps(dst + k, m, _mm512_fmadd_ps(_mm512_mul_ps(diff, diff), vw, vd));
        }
    }

    /// @brief AVX-512 で 4 次元の重み付き二乗差分を binary64 スライスに一括累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] x0 第 1 特徴列スライス。
    /// @param[in] r0 第 1 基準座標。
    /// @param[in] w0 第 1 重み。
    /// @param[in] x1 第 2 特徴列スライス。
    /// @param[in] r1 第 2 基準座標。
    /// @param[in] w1 第 2 重み。
    /// @param[in] x2 第 3 特徴列スライス。
    /// @param[in] r2 第 3 基準座標。
    /// @param[in] w2 第 3 重み。
    /// @param[in] x3 第 4 特徴列スライス。
    /// @param[in] r3 第 4 基準座標。
    /// @param[in] w3 第 4 重み。
    /// @param[in] len 要素数。
    void add_scaled_sq_diff_slice_4_f64(
        double* dst,
        const double* x0,
        double r0,
        double w0,
        const double* x1,
        double r1,
        double w1,
        const double* x2,
        double r2,
        double w2,
        const double* x3,
        double r3,
        double w3,
        std::size_t len
    ) noexcept
    {
        const __m512d vr0 = _mm512_set1_pd(r0);
        const __m512d vr1 = _mm512_set1_pd(r1);
        const __m512d vr2 = _mm512_set1_pd(r2);
        const __m512d vr3 = _mm512_set1_pd(r3);
        const __m512d vw0 = _mm512_set1_pd(w0);
        const __m512d vw1 = _mm512_set1_pd(w1);
        const __m512d vw2 = _mm512_set1_pd(w2);
        const __m512d vw3 = _mm512_set1_pd(w3);
        std::size_t k = 0U;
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
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            __m512d vd = _mm512_maskz_loadu_pd(m, dst + k);
            const __m512d d0 = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, x0 + k), vr0);
            const __m512d d1 = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, x1 + k), vr1);
            const __m512d d2 = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, x2 + k), vr2);
            const __m512d d3 = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, x3 + k), vr3);
            vd = _mm512_fmadd_pd(_mm512_mul_pd(d0, d0), vw0, vd);
            vd = _mm512_fmadd_pd(_mm512_mul_pd(d1, d1), vw1, vd);
            vd = _mm512_fmadd_pd(_mm512_mul_pd(d2, d2), vw2, vd);
            vd = _mm512_fmadd_pd(_mm512_mul_pd(d3, d3), vw3, vd);
            _mm512_mask_storeu_pd(dst + k, m, vd);
        }
    }

    /// @brief AVX-512 で 4 次元の重み付き二乗差分を binary32 スライスに一括累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] x0 第 1 特徴列スライス。
    /// @param[in] r0 第 1 基準座標。
    /// @param[in] w0 第 1 重み。
    /// @param[in] x1 第 2 特徴列スライス。
    /// @param[in] r1 第 2 基準座標。
    /// @param[in] w1 第 2 重み。
    /// @param[in] x2 第 3 特徴列スライス。
    /// @param[in] r2 第 3 基準座標。
    /// @param[in] w2 第 3 重み。
    /// @param[in] x3 第 4 特徴列スライス。
    /// @param[in] r3 第 4 基準座標。
    /// @param[in] w3 第 4 重み。
    /// @param[in] len 要素数。
    void add_scaled_sq_diff_slice_4_f32(
        float* dst,
        const float* x0,
        float r0,
        float w0,
        const float* x1,
        float r1,
        float w1,
        const float* x2,
        float r2,
        float w2,
        const float* x3,
        float r3,
        float w3,
        std::size_t len
    ) noexcept
    {
        const __m512 vr0 = _mm512_set1_ps(r0);
        const __m512 vr1 = _mm512_set1_ps(r1);
        const __m512 vr2 = _mm512_set1_ps(r2);
        const __m512 vr3 = _mm512_set1_ps(r3);
        const __m512 vw0 = _mm512_set1_ps(w0);
        const __m512 vw1 = _mm512_set1_ps(w1);
        const __m512 vw2 = _mm512_set1_ps(w2);
        const __m512 vw3 = _mm512_set1_ps(w3);
        std::size_t k = 0U;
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
        if (k < len)
        {
            const __mmask16 m = tail_mask16(len - k);
            __m512 vd = _mm512_maskz_loadu_ps(m, dst + k);
            const __m512 d0 = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x0 + k), vr0);
            const __m512 d1 = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x1 + k), vr1);
            const __m512 d2 = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x2 + k), vr2);
            const __m512 d3 = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x3 + k), vr3);
            vd = _mm512_fmadd_ps(_mm512_mul_ps(d0, d0), vw0, vd);
            vd = _mm512_fmadd_ps(_mm512_mul_ps(d1, d1), vw1, vd);
            vd = _mm512_fmadd_ps(_mm512_mul_ps(d2, d2), vw2, vd);
            vd = _mm512_fmadd_ps(_mm512_mul_ps(d3, d3), vw3, vd);
            _mm512_mask_storeu_ps(dst + k, m, vd);
        }
    }

    /// @brief AVX-512 レジスタブロッキングにより 4 クエリ列分の binary64 重み付き二乗距離を一括評価する。
    /// @param[in] x1_base 第 1 点行列の先頭ポインタ。
    /// @param[in] x1_stride `x1` の列ストライド。
    /// @param[in] x2_base 第 2 点行列の先頭ポインタ。
    /// @param[in] x2_stride `x2` の列ストライド。
    /// @param[in] row_begin `x1` の開始行インデックス。
    /// @param[in] len 処理する連続行数。
    /// @param[in] col0 `x2` の開始クエリ行インデックス（`col0 .. col0 + 3` を処理）。
    /// @param[out] out_col0 出力行列 `(row_begin, col0)` のポインタ。
    /// @param[in] out_stride 出力行列の列ストライド。
    /// @param[in] d 特徴次元数。
    /// @param[in] weights 長さ `d` の重み配列（等方性の場合は `nullptr`）。
    void eval_cross_sq_dist_4cols_f64(
        const double* x1_base,
        std::size_t x1_stride,
        const double* x2_base,
        std::size_t x2_stride,
        std::size_t row_begin,
        std::size_t len,
        std::size_t col0,
        double* out_col0,
        std::size_t out_stride,
        std::size_t d,
        const double* weights
    ) noexcept
    {
        // 16 行 x 4 クエリ列タイルを ZMM レジスタ上に保持し、全 d 次元を走査後に 1 回だけ書き戻す。
        double* const out0 = out_col0;
        double* const out1 = out_col0 + out_stride;
        double* const out2 = out_col0 + (2U * out_stride);
        double* const out3 = out_col0 + (3U * out_stride);
        const bool weighted = (weights != nullptr);
        std::size_t k = 0U;
        for (; k + 16U <= len; k += 16U)
        {
            const std::size_t r = row_begin + k;
            const double* const x1_0 = x1_base + r;
            const double* const x2_0 = x2_base + col0;
            const __m512d vx1_a = _mm512_loadu_pd(x1_0);
            const __m512d vx1_b = _mm512_loadu_pd(x1_0 + 8U);
            const __m512d vr0 = _mm512_set1_pd(x2_0[0U]);
            const __m512d vr1 = _mm512_set1_pd(x2_0[1U]);
            const __m512d vr2 = _mm512_set1_pd(x2_0[2U]);
            const __m512d vr3 = _mm512_set1_pd(x2_0[3U]);
            const __m512d vw0 = _mm512_set1_pd(weighted ? weights[0U] : 1.0);

            const __m512d d0a = _mm512_sub_pd(vx1_a, vr0);
            const __m512d d0b = _mm512_sub_pd(vx1_b, vr0);
            const __m512d d1a = _mm512_sub_pd(vx1_a, vr1);
            const __m512d d1b = _mm512_sub_pd(vx1_b, vr1);
            const __m512d d2a = _mm512_sub_pd(vx1_a, vr2);
            const __m512d d2b = _mm512_sub_pd(vx1_b, vr2);
            const __m512d d3a = _mm512_sub_pd(vx1_a, vr3);
            const __m512d d3b = _mm512_sub_pd(vx1_b, vr3);

            __m512d acc0a = _mm512_mul_pd(_mm512_mul_pd(d0a, d0a), vw0);
            __m512d acc0b = _mm512_mul_pd(_mm512_mul_pd(d0b, d0b), vw0);
            __m512d acc1a = _mm512_mul_pd(_mm512_mul_pd(d1a, d1a), vw0);
            __m512d acc1b = _mm512_mul_pd(_mm512_mul_pd(d1b, d1b), vw0);
            __m512d acc2a = _mm512_mul_pd(_mm512_mul_pd(d2a, d2a), vw0);
            __m512d acc2b = _mm512_mul_pd(_mm512_mul_pd(d2b, d2b), vw0);
            __m512d acc3a = _mm512_mul_pd(_mm512_mul_pd(d3a, d3a), vw0);
            __m512d acc3b = _mm512_mul_pd(_mm512_mul_pd(d3b, d3b), vw0);

            for (std::size_t dim = 1U; dim < d; ++dim)
            {
                const double* const x1_d = x1_base + (dim * x1_stride) + r;
                const double* const x2_d = x2_base + (dim * x2_stride) + col0;
                const __m512d vxa = _mm512_loadu_pd(x1_d);
                const __m512d vxb = _mm512_loadu_pd(x1_d + 8U);
                const __m512d vq0 = _mm512_set1_pd(x2_d[0U]);
                const __m512d vq1 = _mm512_set1_pd(x2_d[1U]);
                const __m512d vq2 = _mm512_set1_pd(x2_d[2U]);
                const __m512d vq3 = _mm512_set1_pd(x2_d[3U]);
                const __m512d vwd = _mm512_set1_pd(weighted ? weights[dim] : 1.0);

                const __m512d s0a = _mm512_sub_pd(vxa, vq0);
                const __m512d s0b = _mm512_sub_pd(vxb, vq0);
                const __m512d s1a = _mm512_sub_pd(vxa, vq1);
                const __m512d s1b = _mm512_sub_pd(vxb, vq1);
                const __m512d s2a = _mm512_sub_pd(vxa, vq2);
                const __m512d s2b = _mm512_sub_pd(vxb, vq2);
                const __m512d s3a = _mm512_sub_pd(vxa, vq3);
                const __m512d s3b = _mm512_sub_pd(vxb, vq3);

                acc0a = _mm512_fmadd_pd(_mm512_mul_pd(s0a, s0a), vwd, acc0a);
                acc0b = _mm512_fmadd_pd(_mm512_mul_pd(s0b, s0b), vwd, acc0b);
                acc1a = _mm512_fmadd_pd(_mm512_mul_pd(s1a, s1a), vwd, acc1a);
                acc1b = _mm512_fmadd_pd(_mm512_mul_pd(s1b, s1b), vwd, acc1b);
                acc2a = _mm512_fmadd_pd(_mm512_mul_pd(s2a, s2a), vwd, acc2a);
                acc2b = _mm512_fmadd_pd(_mm512_mul_pd(s2b, s2b), vwd, acc2b);
                acc3a = _mm512_fmadd_pd(_mm512_mul_pd(s3a, s3a), vwd, acc3a);
                acc3b = _mm512_fmadd_pd(_mm512_mul_pd(s3b, s3b), vwd, acc3b);
            }

            _mm512_storeu_pd(out0 + k, acc0a);
            _mm512_storeu_pd(out0 + k + 8U, acc0b);
            _mm512_storeu_pd(out1 + k, acc1a);
            _mm512_storeu_pd(out1 + k + 8U, acc1b);
            _mm512_storeu_pd(out2 + k, acc2a);
            _mm512_storeu_pd(out2 + k + 8U, acc2b);
            _mm512_storeu_pd(out3 + k, acc3a);
            _mm512_storeu_pd(out3 + k + 8U, acc3b);
        }
        for (; k < len; k += 8U)
        {
            const std::size_t rem = len - k;
            const __mmask8 m = (rem >= 8U) ? static_cast<__mmask8>(0xFFU) : tail_mask8(rem);
            const std::size_t r = row_begin + k;
            const double* const x1_0 = x1_base + r;
            const double* const x2_0 = x2_base + col0;
            const __m512d vx1 = _mm512_maskz_loadu_pd(m, x1_0);
            const __m512d vw0 = _mm512_set1_pd(weighted ? weights[0U] : 1.0);
            const __m512d d0 = _mm512_sub_pd(vx1, _mm512_set1_pd(x2_0[0U]));
            const __m512d d1 = _mm512_sub_pd(vx1, _mm512_set1_pd(x2_0[1U]));
            const __m512d d2 = _mm512_sub_pd(vx1, _mm512_set1_pd(x2_0[2U]));
            const __m512d d3 = _mm512_sub_pd(vx1, _mm512_set1_pd(x2_0[3U]));

            __m512d acc0 = _mm512_mul_pd(_mm512_mul_pd(d0, d0), vw0);
            __m512d acc1 = _mm512_mul_pd(_mm512_mul_pd(d1, d1), vw0);
            __m512d acc2 = _mm512_mul_pd(_mm512_mul_pd(d2, d2), vw0);
            __m512d acc3 = _mm512_mul_pd(_mm512_mul_pd(d3, d3), vw0);

            for (std::size_t dim = 1U; dim < d; ++dim)
            {
                const double* const x1_d = x1_base + (dim * x1_stride) + r;
                const double* const x2_d = x2_base + (dim * x2_stride) + col0;
                const __m512d vx = _mm512_maskz_loadu_pd(m, x1_d);
                const __m512d vwd = _mm512_set1_pd(weighted ? weights[dim] : 1.0);
                const __m512d s0 = _mm512_sub_pd(vx, _mm512_set1_pd(x2_d[0U]));
                const __m512d s1 = _mm512_sub_pd(vx, _mm512_set1_pd(x2_d[1U]));
                const __m512d s2 = _mm512_sub_pd(vx, _mm512_set1_pd(x2_d[2U]));
                const __m512d s3 = _mm512_sub_pd(vx, _mm512_set1_pd(x2_d[3U]));
                acc0 = _mm512_fmadd_pd(_mm512_mul_pd(s0, s0), vwd, acc0);
                acc1 = _mm512_fmadd_pd(_mm512_mul_pd(s1, s1), vwd, acc1);
                acc2 = _mm512_fmadd_pd(_mm512_mul_pd(s2, s2), vwd, acc2);
                acc3 = _mm512_fmadd_pd(_mm512_mul_pd(s3, s3), vwd, acc3);
            }

            _mm512_mask_storeu_pd(out0 + k, m, acc0);
            _mm512_mask_storeu_pd(out1 + k, m, acc1);
            _mm512_mask_storeu_pd(out2 + k, m, acc2);
            _mm512_mask_storeu_pd(out3 + k, m, acc3);
            if (rem <= 8U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 レジスタブロッキングにより 4 クエリ列分の binary32 重み付き二乗距離を一括評価する。
    /// @param[in] x1_base 第 1 点行列の先頭ポインタ。
    /// @param[in] x1_stride `x1` の列ストライド。
    /// @param[in] x2_base 第 2 点行列の先頭ポインタ。
    /// @param[in] x2_stride `x2` の列ストライド。
    /// @param[in] row_begin `x1` の開始行インデックス。
    /// @param[in] len 処理する連続行数。
    /// @param[in] col0 `x2` の開始クエリ行インデックス（`col0 .. col0 + 3` を処理）。
    /// @param[out] out_col0 出力行列 `(row_begin, col0)` のポインタ。
    /// @param[in] out_stride 出力行列の列ストライド。
    /// @param[in] d 特徴次元数。
    /// @param[in] weights 長さ `d` の重み配列（等方性の場合は `nullptr`）。
    void eval_cross_sq_dist_4cols_f32(
        const float* x1_base,
        std::size_t x1_stride,
        const float* x2_base,
        std::size_t x2_stride,
        std::size_t row_begin,
        std::size_t len,
        std::size_t col0,
        float* out_col0,
        std::size_t out_stride,
        std::size_t d,
        const float* weights
    ) noexcept
    {
        // 16 行 x 4 クエリ列の単精度距離タイルをマスク付き ZMM ロードで一括累積する。
        float* const out0 = out_col0;
        float* const out1 = out_col0 + out_stride;
        float* const out2 = out_col0 + (2U * out_stride);
        float* const out3 = out_col0 + (3U * out_stride);
        const bool weighted = (weights != nullptr);
        for (std::size_t k = 0U; k < len; k += 16U)
        {
            const std::size_t rem = len - k;
            const __mmask16 m = (rem >= 16U) ? static_cast<__mmask16>(0xFFFFU) : tail_mask16(rem);
            const std::size_t r = row_begin + k;
            const float* const x1_0 = x1_base + r;
            const float* const x2_0 = x2_base + col0;
            const __m512 vx1 = _mm512_maskz_loadu_ps(m, x1_0);
            const __m512 vw0 = _mm512_set1_ps(weighted ? weights[0U] : 1.0F);
            const __m512 d0 = _mm512_sub_ps(vx1, _mm512_set1_ps(x2_0[0U]));
            const __m512 d1 = _mm512_sub_ps(vx1, _mm512_set1_ps(x2_0[1U]));
            const __m512 d2 = _mm512_sub_ps(vx1, _mm512_set1_ps(x2_0[2U]));
            const __m512 d3 = _mm512_sub_ps(vx1, _mm512_set1_ps(x2_0[3U]));

            __m512 acc0 = _mm512_mul_ps(_mm512_mul_ps(d0, d0), vw0);
            __m512 acc1 = _mm512_mul_ps(_mm512_mul_ps(d1, d1), vw0);
            __m512 acc2 = _mm512_mul_ps(_mm512_mul_ps(d2, d2), vw0);
            __m512 acc3 = _mm512_mul_ps(_mm512_mul_ps(d3, d3), vw0);

            for (std::size_t dim = 1U; dim < d; ++dim)
            {
                const float* const x1_d = x1_base + (dim * x1_stride) + r;
                const float* const x2_d = x2_base + (dim * x2_stride) + col0;
                const __m512 vx = _mm512_maskz_loadu_ps(m, x1_d);
                const __m512 vwd = _mm512_set1_ps(weighted ? weights[dim] : 1.0F);
                const __m512 s0 = _mm512_sub_ps(vx, _mm512_set1_ps(x2_d[0U]));
                const __m512 s1 = _mm512_sub_ps(vx, _mm512_set1_ps(x2_d[1U]));
                const __m512 s2 = _mm512_sub_ps(vx, _mm512_set1_ps(x2_d[2U]));
                const __m512 s3 = _mm512_sub_ps(vx, _mm512_set1_ps(x2_d[3U]));
                acc0 = _mm512_fmadd_ps(_mm512_mul_ps(s0, s0), vwd, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_mul_ps(s1, s1), vwd, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_mul_ps(s2, s2), vwd, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_mul_ps(s3, s3), vwd, acc3);
            }

            _mm512_mask_storeu_ps(out0 + k, m, acc0);
            _mm512_mask_storeu_ps(out1 + k, m, acc1);
            _mm512_mask_storeu_ps(out2 + k, m, acc2);
            _mm512_mask_storeu_ps(out3 + k, m, acc3);
            if (rem <= 16U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 レジスタブロッキングにより 4 クエリ列分の binary64 線形内積 `var * (x1 * x2^T)` を評価する。
    /// @param[in] x1_base 第 1 点行列の先頭ポインタ。
    /// @param[in] x1_stride `x1` の列ストライド。
    /// @param[in] x2_base 第 2 点行列の先頭ポインタ。
    /// @param[in] x2_stride `x2` の列ストライド。
    /// @param[in] row_begin `x1` の開始行インデックス。
    /// @param[in] len 処理する連続行数。
    /// @param[in] col0 `x2` の開始クエリ行インデックス（`col0 .. col0 + 3` を処理）。
    /// @param[out] out_col0 出力行列 `(row_begin, col0)` のポインタ。
    /// @param[in] out_stride 出力行列の列ストライド。
    /// @param[in] d 特徴次元数。
    /// @param[in] var 線形カーネル分散係数。
    void eval_cross_dot_4cols_f64(
        const double* x1_base,
        std::size_t x1_stride,
        const double* x2_base,
        std::size_t x2_stride,
        std::size_t row_begin,
        std::size_t len,
        std::size_t col0,
        double* out_col0,
        std::size_t out_stride,
        std::size_t d,
        double var
    ) noexcept
    {
        double* const out0 = out_col0;
        double* const out1 = out_col0 + out_stride;
        double* const out2 = out_col0 + (2U * out_stride);
        double* const out3 = out_col0 + (3U * out_stride);
        const __m512d vvar = _mm512_set1_pd(var);
        for (std::size_t k = 0U; k < len; k += 8U)
        {
            const std::size_t rem = len - k;
            const __mmask8 m = (rem >= 8U) ? static_cast<__mmask8>(0xFFU) : tail_mask8(rem);
            const std::size_t r = row_begin + k;
            const double* const x1_0 = x1_base + r;
            const double* const x2_0 = x2_base + col0;
            const __m512d vx1 = _mm512_maskz_loadu_pd(m, x1_0);
            __m512d acc0 = _mm512_mul_pd(vx1, _mm512_set1_pd(x2_0[0U]));
            __m512d acc1 = _mm512_mul_pd(vx1, _mm512_set1_pd(x2_0[1U]));
            __m512d acc2 = _mm512_mul_pd(vx1, _mm512_set1_pd(x2_0[2U]));
            __m512d acc3 = _mm512_mul_pd(vx1, _mm512_set1_pd(x2_0[3U]));
            for (std::size_t dim = 1U; dim < d; ++dim)
            {
                const double* const x1_d = x1_base + (dim * x1_stride) + r;
                const double* const x2_d = x2_base + (dim * x2_stride) + col0;
                const __m512d vx = _mm512_maskz_loadu_pd(m, x1_d);
                acc0 = _mm512_fmadd_pd(vx, _mm512_set1_pd(x2_d[0U]), acc0);
                acc1 = _mm512_fmadd_pd(vx, _mm512_set1_pd(x2_d[1U]), acc1);
                acc2 = _mm512_fmadd_pd(vx, _mm512_set1_pd(x2_d[2U]), acc2);
                acc3 = _mm512_fmadd_pd(vx, _mm512_set1_pd(x2_d[3U]), acc3);
            }
            _mm512_mask_storeu_pd(out0 + k, m, _mm512_mul_pd(acc0, vvar));
            _mm512_mask_storeu_pd(out1 + k, m, _mm512_mul_pd(acc1, vvar));
            _mm512_mask_storeu_pd(out2 + k, m, _mm512_mul_pd(acc2, vvar));
            _mm512_mask_storeu_pd(out3 + k, m, _mm512_mul_pd(acc3, vvar));
            if (rem <= 8U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 レジスタブロッキングにより 4 クエリ列分の binary32 線形内積 `var * (x1 * x2^T)` を評価する。
    /// @param[in] x1_base 第 1 点行列の先頭ポインタ。
    /// @param[in] x1_stride `x1` の列ストライド。
    /// @param[in] x2_base 第 2 点行列の先頭ポインタ。
    /// @param[in] x2_stride `x2` の列ストライド。
    /// @param[in] row_begin `x1` の開始行インデックス。
    /// @param[in] len 処理する連続行数。
    /// @param[in] col0 `x2` の開始クエリ行インデックス（`col0 .. col0 + 3` を処理）。
    /// @param[out] out_col0 出力行列 `(row_begin, col0)` のポインタ。
    /// @param[in] out_stride 出力行列の列ストライド。
    /// @param[in] d 特徴次元数。
    /// @param[in] var 線形カーネル分散係数。
    void eval_cross_dot_4cols_f32(
        const float* x1_base,
        std::size_t x1_stride,
        const float* x2_base,
        std::size_t x2_stride,
        std::size_t row_begin,
        std::size_t len,
        std::size_t col0,
        float* out_col0,
        std::size_t out_stride,
        std::size_t d,
        float var
    ) noexcept
    {
        float* const out0 = out_col0;
        float* const out1 = out_col0 + out_stride;
        float* const out2 = out_col0 + (2U * out_stride);
        float* const out3 = out_col0 + (3U * out_stride);
        const __m512 vvar = _mm512_set1_ps(var);
        for (std::size_t k = 0U; k < len; k += 16U)
        {
            const std::size_t rem = len - k;
            const __mmask16 m = (rem >= 16U) ? static_cast<__mmask16>(0xFFFFU) : tail_mask16(rem);
            const std::size_t r = row_begin + k;
            const float* const x1_0 = x1_base + r;
            const float* const x2_0 = x2_base + col0;
            const __m512 vx1 = _mm512_maskz_loadu_ps(m, x1_0);
            __m512 acc0 = _mm512_mul_ps(vx1, _mm512_set1_ps(x2_0[0U]));
            __m512 acc1 = _mm512_mul_ps(vx1, _mm512_set1_ps(x2_0[1U]));
            __m512 acc2 = _mm512_mul_ps(vx1, _mm512_set1_ps(x2_0[2U]));
            __m512 acc3 = _mm512_mul_ps(vx1, _mm512_set1_ps(x2_0[3U]));
            for (std::size_t dim = 1U; dim < d; ++dim)
            {
                const float* const x1_d = x1_base + (dim * x1_stride) + r;
                const float* const x2_d = x2_base + (dim * x2_stride) + col0;
                const __m512 vx = _mm512_maskz_loadu_ps(m, x1_d);
                acc0 = _mm512_fmadd_ps(vx, _mm512_set1_ps(x2_d[0U]), acc0);
                acc1 = _mm512_fmadd_ps(vx, _mm512_set1_ps(x2_d[1U]), acc1);
                acc2 = _mm512_fmadd_ps(vx, _mm512_set1_ps(x2_d[2U]), acc2);
                acc3 = _mm512_fmadd_ps(vx, _mm512_set1_ps(x2_d[3U]), acc3);
            }
            _mm512_mask_storeu_ps(out0 + k, m, _mm512_mul_ps(acc0, vvar));
            _mm512_mask_storeu_ps(out1 + k, m, _mm512_mul_ps(acc1, vvar));
            _mm512_mask_storeu_ps(out2 + k, m, _mm512_mul_ps(acc2, vvar));
            _mm512_mask_storeu_ps(out3 + k, m, _mm512_mul_ps(acc3, vvar));
            if (rem <= 16U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 で `dst[k] = exp(neg_scale * max(src[k], 0))` を binary64 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_scale 非正のスカラー乗数。
    void exp_scaled_nonpos_f64(const double* src, double* dst, std::size_t len, double neg_scale) noexcept
    {
        const __m512d vzero = _mm512_setzero_pd();
        const __m512d vscale = _mm512_set1_pd(neg_scale);
        std::size_t k = 0U;
        for (; k + 8U <= len; k += 8U)
        {
            const __m512d vd = _mm512_max_pd(vzero, _mm512_loadu_pd(src + k));
            _mm512_storeu_pd(dst + k, exp_nonpos_pd(_mm512_mul_pd(vd, vscale)));
        }
        if (k < len)
        {
            const __mmask8 m = tail_mask8(len - k);
            const __m512d vd = _mm512_max_pd(vzero, _mm512_maskz_loadu_pd(m, src + k));
            _mm512_mask_storeu_pd(dst + k, m, exp_nonpos_pd(_mm512_mul_pd(vd, vscale)));
        }
    }

    /// @brief AVX-512 で `dst[k] = exp(neg_scale * max(src[k], 0))` を binary32 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_scale 非正のスカラー乗数。
    void exp_scaled_nonpos_f32(const float* src, float* dst, std::size_t len, float neg_scale) noexcept
    {
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vscale = _mm512_set1_ps(neg_scale);
        std::size_t k = 0U;
        for (; k + 16U <= len; k += 16U)
        {
            const __m512 vd = _mm512_max_ps(vzero, _mm512_loadu_ps(src + k));
            _mm512_storeu_ps(dst + k, exp_nonpos_ps(_mm512_mul_ps(vd, vscale)));
        }
        if (k < len)
        {
            const __mmask16 m = tail_mask16(len - k);
            const __m512 vd = _mm512_max_ps(vzero, _mm512_maskz_loadu_ps(m, src + k));
            _mm512_mask_storeu_ps(dst + k, m, exp_nonpos_ps(_mm512_mul_ps(vd, vscale)));
        }
    }

    /// @brief AVX-512 で Matern 動径関数を binary64 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] scale_sq スケール係数 `2 * nu / ell^2` または `2 * nu`。
    /// @param[in] nu_code Matern 次数コード（`0 = 1/2`, `1 = 3/2`, `2 = 5/2`）。
    void matern_s2_f64(const double* src, double* dst, std::size_t len, double scale_sq, int nu_code) noexcept
    {
        const __m512d vzero = _mm512_setzero_pd();
        const __m512d vc = _mm512_set1_pd(scale_sq);
        const __m512d vone = _mm512_set1_pd(1.0);
        const __m512d vinv3 = _mm512_set1_pd(1.0 / 3.0);
        for (std::size_t k = 0U; k < len; k += 8U)
        {
            const std::size_t rem = len - k;
            const __mmask8 m = (rem >= 8U) ? static_cast<__mmask8>(0xFFU) : tail_mask8(rem);
            const __m512d vu2 = _mm512_mul_pd(_mm512_max_pd(vzero, _mm512_maskz_loadu_pd(m, src + k)), vc);
            const __m512d vu = _mm512_sqrt_pd(vu2);
            const __m512d ve = exp_nonpos_pd(_mm512_sub_pd(vzero, vu));
            __m512d vout = ve;
            if (nu_code == 1)
            {
                const __mmask8 nz = _mm512_cmp_pd_mask(ve, vzero, _CMP_NEQ_UQ);
                vout = _mm512_maskz_mul_pd(nz, _mm512_add_pd(vone, vu), ve);
            }
            else if (nu_code == 2)
            {
                const __mmask8 nz = _mm512_cmp_pd_mask(ve, vzero, _CMP_NEQ_UQ);
                const __m512d vpoly = _mm512_fmadd_pd(vu2, vinv3, _mm512_add_pd(vone, vu));
                vout = _mm512_maskz_mul_pd(nz, vpoly, ve);
            }
            _mm512_mask_storeu_pd(dst + k, m, vout);
            if (rem <= 8U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 で Matern 動径関数を binary32 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] scale_sq スケール係数 `2 * nu / ell^2` または `2 * nu`。
    /// @param[in] nu_code Matern 次数コード（`0 = 1/2`, `1 = 3/2`, `2 = 5/2`）。
    void matern_s2_f32(const float* src, float* dst, std::size_t len, float scale_sq, int nu_code) noexcept
    {
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vc = _mm512_set1_ps(scale_sq);
        const __m512 vone = _mm512_set1_ps(1.0F);
        const __m512 vinv3 = _mm512_set1_ps(1.0F / 3.0F);
        for (std::size_t k = 0U; k < len; k += 16U)
        {
            const std::size_t rem = len - k;
            const __mmask16 m = (rem >= 16U) ? static_cast<__mmask16>(0xFFFFU) : tail_mask16(rem);
            const __m512 vu2 = _mm512_mul_ps(_mm512_max_ps(vzero, _mm512_maskz_loadu_ps(m, src + k)), vc);
            const __m512 vu = _mm512_sqrt_ps(vu2);
            const __m512 ve = exp_nonpos_ps(_mm512_sub_ps(vzero, vu));
            __m512 vout = ve;
            if (nu_code == 1)
            {
                const __mmask16 nz = _mm512_cmp_ps_mask(ve, vzero, _CMP_NEQ_UQ);
                vout = _mm512_maskz_mul_ps(nz, _mm512_add_ps(vone, vu), ve);
            }
            else if (nu_code == 2)
            {
                const __mmask16 nz = _mm512_cmp_ps_mask(ve, vzero, _CMP_NEQ_UQ);
                const __m512 vpoly = _mm512_fmadd_ps(vu2, vinv3, _mm512_add_ps(vone, vu));
                vout = _mm512_maskz_mul_ps(nz, vpoly, ve);
            }
            _mm512_mask_storeu_ps(dst + k, m, vout);
            if (rem <= 16U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 で Rational Quadratic `(1 + max(src, 0) * w_scale)^(-alpha)` を binary64 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] w_scale `w = d^2 * w_scale` の正の乗数。
    /// @param[in] alpha 形状パラメータ `alpha > 0`。
    void rq_s2_f64(const double* src, double* dst, std::size_t len, double w_scale, double alpha) noexcept
    {
        const __m512d vzero = _mm512_setzero_pd();
        const __m512d vw_scale = _mm512_set1_pd(w_scale);
        const __m512d vneg_alpha = _mm512_set1_pd(-alpha);
        // log1p と exp をレジスタ内で融合し、+Inf 入力はアンダーフロー閾値へクランプして 0.0 を返す。
        const __m512d vmax_fin = _mm512_set1_pd(1.7976931348623157e308);
        const __m512d vunderflow = _mm512_set1_pd(-750.0);
        for (std::size_t k = 0U; k < len; k += 8U)
        {
            const std::size_t rem = len - k;
            const __mmask8 m = (rem >= 8U) ? static_cast<__mmask8>(0xFFU) : tail_mask8(rem);
            const __m512d vd2 = _mm512_max_pd(vzero, _mm512_maskz_loadu_pd(m, src + k));
            const __m512d vw = _mm512_mul_pd(vd2, vw_scale);
            const __mmask8 is_inf = _mm512_cmp_pd_mask(vw, vmax_fin, _CMP_GT_OQ);
            const __m512d vlog = log1p_nonneg_pd(_mm512_min_pd(vw, vmax_fin));
            const __m512d varg = _mm512_mask_blend_pd(is_inf, _mm512_mul_pd(vlog, vneg_alpha), vunderflow);
            _mm512_mask_storeu_pd(dst + k, m, exp_nonpos_pd(varg));
            if (rem <= 8U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 で Rational Quadratic `(1 + max(src, 0) * w_scale)^(-alpha)` を binary32 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] w_scale `w = d^2 * w_scale` の正の乗数。
    /// @param[in] alpha 形状パラメータ `alpha > 0`。
    void rq_s2_f32(const float* src, float* dst, std::size_t len, float w_scale, float alpha) noexcept
    {
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vw_scale = _mm512_set1_ps(w_scale);
        const __m512 vneg_alpha = _mm512_set1_ps(-alpha);
        const __m512 vmax_fin = _mm512_set1_ps(3.402823466e38F);
        const __m512 vunderflow = _mm512_set1_ps(-105.0F);
        for (std::size_t k = 0U; k < len; k += 16U)
        {
            const std::size_t rem = len - k;
            const __mmask16 m = (rem >= 16U) ? static_cast<__mmask16>(0xFFFFU) : tail_mask16(rem);
            const __m512 vd2 = _mm512_max_ps(vzero, _mm512_maskz_loadu_ps(m, src + k));
            const __m512 vw = _mm512_mul_ps(vd2, vw_scale);
            const __mmask16 is_inf = _mm512_cmp_ps_mask(vw, vmax_fin, _CMP_GT_OQ);
            const __m512 vlog = log1p_nonneg_ps(_mm512_min_ps(vw, vmax_fin));
            const __m512 varg = _mm512_mask_blend_ps(is_inf, _mm512_mul_ps(vlog, vneg_alpha), vunderflow);
            _mm512_mask_storeu_ps(dst + k, m, exp_nonpos_ps(varg));
            if (rem <= 16U)
            {
                break;
            }
        }
    }

    /// @brief AVX-512 で Periodic `exp(neg_two_inv_ell2 * sin^2(pi * sqrt(max(src, 0)) / period))` を binary64
    /// 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_two_inv_ell2 `-2 / ell^2`。
    /// @param[in] inv_period `1 / period`。
    /// @return SIMD で処理完了した先頭要素数（巨大距離フォールバック時はスカラー継続位置を返す）。
    std::size_t periodic_d2_prefix_f64(
        const double* src, double* dst, std::size_t len, double neg_two_inv_ell2, double inv_period
    ) noexcept
    {
        const __m512d vzero = _mm512_setzero_pd();
        const __m512d vone = _mm512_set1_pd(1.0);
        const __m512d vhalf = _mm512_set1_pd(0.5);
        const __m512d vquarter = _mm512_set1_pd(0.25);
        // x < 2^26 の通常領域を整数周期丸めと八分円折り返しで評価し、巨大距離は呼び出し側スカラーへ委譲する。
        const __m512d vmax_x = _mm512_set1_pd(67108864.0);
        const __m512d vmagic = _mm512_set1_pd(6755399441055744.0);
        const __m512d vinv_p = _mm512_set1_pd(inv_period);
        const __m512d vneg_c = _mm512_set1_pd(neg_two_inv_ell2);

        const __m512d vpi_hi = _mm512_set1_pd(__builtin_bit_cast(double, std::uint64_t{0x400921fb54442d18ULL}));
        const __m512d vpi_lo = _mm512_set1_pd(1.224646799147353207173764029458396604625692124678e-16);
        const __m512d vc1 = _mm512_set1_pd(-5.1677127800499700292460525111835658670375e+00);
        const __m512d vc2 = _mm512_set1_pd(2.5501640398773454438561957236351854131279e+00);
        const __m512d vc3 = _mm512_set1_pd(-5.9926452932079207671726659777637959571546e-01);
        const __m512d vc4 = _mm512_set1_pd(8.2145886611128226867461533881213807026207e-02);
        const __m512d vc5 = _mm512_set1_pd(-7.3704309457143497885579480189958173437530e-03);
        const __m512d vc6 = _mm512_set1_pd(4.6630280576761252516608694265103463689505e-04);
        const __m512d vc7 = _mm512_set1_pd(-2.1915353447830215882158565516244140417811e-05);

        std::size_t k = 0U;
        for (; k < len; k += 8U)
        {
            const std::size_t rem = len - k;
            const __mmask8 m = (rem >= 8U) ? static_cast<__mmask8>(0xFFU) : tail_mask8(rem);
            const __m512d vd2 = _mm512_max_pd(vzero, _mm512_maskz_loadu_pd(m, src + k));
            const __m512d vx = _mm512_mul_pd(_mm512_sqrt_pd(vd2), vinv_p);
            if (_mm512_mask_cmp_pd_mask(m, vx, vmax_x, _CMP_GE_OQ) != 0U)
            {
                return k;
            }
            const __m512d vn = _mm512_sub_pd(_mm512_add_pd(vx, vmagic), vmagic);
            const __m512d vt = _mm512_abs_pd(_mm512_sub_pd(vx, vn));
            const __mmask8 use_cos = _mm512_cmp_pd_mask(vt, vquarter, _CMP_GT_OQ);
            const __m512d vb = _mm512_mask_blend_pd(use_cos, vt, _mm512_sub_pd(vhalf, vt));
            const __m512d vb2 = _mm512_mul_pd(vb, vb);

            __m512d vp = vc7;
            vp = _mm512_fmadd_pd(vp, vb2, vc6);
            vp = _mm512_fmadd_pd(vp, vb2, vc5);
            vp = _mm512_fmadd_pd(vp, vb2, vc4);
            vp = _mm512_fmadd_pd(vp, vb2, vc3);
            vp = _mm512_fmadd_pd(vp, vb2, vc2);
            vp = _mm512_fmadd_pd(vp, vb2, vc1);

            const __m512d vs =
                _mm512_fmadd_pd(vpi_hi, vb, _mm512_fmadd_pd(vpi_lo, vb, _mm512_mul_pd(_mm512_mul_pd(vb, vb2), vp)));
            const __m512d vs2_raw = _mm512_mul_pd(vs, vs);
            const __m512d vs2 = _mm512_mask_blend_pd(use_cos, vs2_raw, _mm512_sub_pd(vone, vs2_raw));
            _mm512_mask_storeu_pd(dst + k, m, exp_nonpos_pd(_mm512_mul_pd(vs2, vneg_c)));
            if (rem <= 8U)
            {
                return len;
            }
        }
        return len;
    }

    /// @brief AVX-512 で Periodic `exp(neg_two_inv_ell2 * sin^2(pi * sqrt(max(src, 0)) / period))` を binary32
    /// 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_two_inv_ell2 `-2 / ell^2`。
    /// @param[in] inv_period `1 / period`。
    /// @return SIMD で処理完了した先頭要素数（巨大距離フォールバック時はスカラー継続位置を返す）。
    std::size_t periodic_d2_prefix_f32(
        const float* src, float* dst, std::size_t len, float neg_two_inv_ell2, float inv_period
    ) noexcept
    {
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vone = _mm512_set1_ps(1.0F);
        const __m512 vhalf = _mm512_set1_ps(0.5F);
        const __m512 vquarter = _mm512_set1_ps(0.25F);
        const __m512 vmax_x = _mm512_set1_ps(65536.0F);
        const __m512 vmagic = _mm512_set1_ps(12582912.0F);
        const __m512 vinv_p = _mm512_set1_ps(inv_period);
        const __m512 vneg_c = _mm512_set1_ps(neg_two_inv_ell2);

        const __m512 vpi_hi = _mm512_set1_ps(__builtin_bit_cast(float, std::uint32_t{0x40490fdbU}));
        const __m512 vpi_lo = _mm512_set1_ps(-8.742277657347586e-08F);
        const __m512 vc1 = _mm512_set1_ps(-5.167712688446045F);
        const __m512 vc2 = _mm512_set1_ps(2.550163984298706F);
        const __m512 vc3 = _mm512_set1_ps(-0.5992645025253296F);
        const __m512 vc4 = _mm512_set1_ps(0.08214588463306427F);

        std::size_t k = 0U;
        for (; k < len; k += 16U)
        {
            const std::size_t rem = len - k;
            const __mmask16 m = (rem >= 16U) ? static_cast<__mmask16>(0xFFFFU) : tail_mask16(rem);
            const __m512 vd2 = _mm512_max_ps(vzero, _mm512_maskz_loadu_ps(m, src + k));
            const __m512 vx = _mm512_mul_ps(_mm512_sqrt_ps(vd2), vinv_p);
            if (_mm512_mask_cmp_ps_mask(m, vx, vmax_x, _CMP_GE_OQ) != 0U)
            {
                return k;
            }
            const __m512 vn = _mm512_sub_ps(_mm512_add_ps(vx, vmagic), vmagic);
            const __m512 vt = _mm512_abs_ps(_mm512_sub_ps(vx, vn));
            const __mmask16 use_cos = _mm512_cmp_ps_mask(vt, vquarter, _CMP_GT_OQ);
            const __m512 vb = _mm512_mask_blend_ps(use_cos, vt, _mm512_sub_ps(vhalf, vt));
            const __m512 vb2 = _mm512_mul_ps(vb, vb);

            __m512 vp = vc4;
            vp = _mm512_fmadd_ps(vp, vb2, vc3);
            vp = _mm512_fmadd_ps(vp, vb2, vc2);
            vp = _mm512_fmadd_ps(vp, vb2, vc1);

            const __m512 vs =
                _mm512_fmadd_ps(vpi_hi, vb, _mm512_fmadd_ps(vpi_lo, vb, _mm512_mul_ps(_mm512_mul_ps(vb, vb2), vp)));
            const __m512 vs2_raw = _mm512_mul_ps(vs, vs);
            const __m512 vs2 = _mm512_mask_blend_ps(use_cos, vs2_raw, _mm512_sub_ps(vone, vs2_raw));
            _mm512_mask_storeu_ps(dst + k, m, exp_nonpos_ps(_mm512_mul_ps(vs2, vneg_c)));
            if (rem <= 16U)
            {
                return len;
            }
        }
        return len;
    }

#endif

}  // namespace cxxgpr::detail::avx512
