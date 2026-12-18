// SPDX-License-Identifier: Apache-2.0
/// @file mixed_refine.hpp
/// @brief スケール付き float RFP コレスキー求解、ブロック化倍精度対称行列ベクトル積、および Krylov 非使用 IR。
/// @details 座標ベースと提供距離ベースのエンジン間で共有される内部数値ヘルパー。float RFP コレスキー因子から
/// 倍精度反復解を改良し、分解失敗や残差収縮停滞時には即座に直接倍精度
/// RFP コレスキーへフォールバックする。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/precision/refine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"

/// @brief 内部 Krylov 非使用の混合精度反復改良ヘルパー。
namespace cxxgpr::detail
{

    /// @brief ReevaluateKernel IR が即座に倍精度 RFP フォールバックへ切り替える残差収縮比のしきい値。
    inline constexpr double refinement_slow_contraction_ratio = 0.25;

    /// @brief ブロック化下三角厳密行列ベクトル積に使用する対称列パネル幅を返す。
    /// @param[in] n 線形システムの次元。
    /// @return パネル確保量が完全な n x n 倍精度行列の 1/8 未満に収まるようクランプされたパネル列幅。
    [[nodiscard]] inline std::size_t refinement_sym_block_cols(std::size_t n) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        return std::min<std::size_t>(
            std::min<std::size_t>(128U, std::max<std::size_t>(refinement_column_block, n / 8U)), n
        );
    }

    /// @brief 決定的リダクションのため、有効な SIMD FMA 縮約に合わせて `a * b + c` を計算する。
    /// @param[in] a 第 1 乗数。
    /// @param[in] b 第 2 乗数。
    /// @param[in] c 加数。
    /// @return `a * b + c`。
    [[nodiscard]] inline double sym_scalar_fmadd(double a, double b, double c) noexcept
    {
#if ((defined(__AVX512F__) && defined(__AVX512DQ__)) || defined(__AVX2__)) && (defined(__FMA__) || defined(_MSC_VER))
        return std::fma(a, b, c);
#else
        return c + (a * b);
#endif
    }

    /// @brief 連続する 4 つの下パネル列を `lower_sum` と `lower_abs` へ決定的に累積する。
    /// @param[in] col0 サブパネル先頭 `r_begin` におけるローカル列 `c` へのポインタ。
    /// @param[in] col1 サブパネル先頭 `r_begin` におけるローカル列 `c + 1` へのポインタ。
    /// @param[in] col2 サブパネル先頭 `r_begin` におけるローカル列 `c + 2` へのポインタ。
    /// @param[in] col3 サブパネル先頭 `r_begin` におけるローカル列 `c + 3` へのポインタ。
    /// @param[in] v0 列 `c` のベクトル重み。
    /// @param[in] v1 列 `c + 1` のベクトル重み。
    /// @param[in] v2 列 `c + 2` のベクトル重み。
    /// @param[in] v3 列 `c + 3` のベクトル重み。
    /// @param[in,out] lsum グローバル行 `col_begin + r_begin`
    /// から始まる狭義下三角行列ベクトル積アキュムレータスライス。
    /// @param[in,out] labs `col_begin + r_begin` から始まる狭義下三角 l1 ノルムアキュムレータスライス。
    /// @param[in] len `[r_begin, r_end)` 内の連続行数。
    /// @param[in] compute_b_inf `labs` を更新する場合に true。
    inline void accumulate_sym_4cols_simd(
        const double* col0,
        const double* col1,
        const double* col2,
        const double* col3,
        double v0,
        double v1,
        double v2,
        double v3,
        double* lsum,
        double* labs,
        std::size_t len,
        bool compute_b_inf
    ) noexcept
    {
        std::size_t idx = 0U;
#ifdef __AVX2__
        const __m256d vv0 = _mm256_set1_pd(v0);
        const __m256d vv1 = _mm256_set1_pd(v1);
        const __m256d vv2 = _mm256_set1_pd(v2);
        const __m256d vv3 = _mm256_set1_pd(v3);
        const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 4U <= len; idx += 4U)
        {
            const __m256d x0 = _mm256_loadu_pd(col0 + idx);
            const __m256d x1 = _mm256_loadu_pd(col1 + idx);
            const __m256d x2 = _mm256_loadu_pd(col2 + idx);
            const __m256d x3 = _mm256_loadu_pd(col3 + idx);
            __m256d s = _mm256_loadu_pd(lsum + idx);
#    if defined(__FMA__) || defined(_MSC_VER)
            s = _mm256_fmadd_pd(x0, vv0, s);
            s = _mm256_fmadd_pd(x1, vv1, s);
            s = _mm256_fmadd_pd(x2, vv2, s);
            s = _mm256_fmadd_pd(x3, vv3, s);
#    else
            s = _mm256_add_pd(s, _mm256_mul_pd(x0, vv0));
            s = _mm256_add_pd(s, _mm256_mul_pd(x1, vv1));
            s = _mm256_add_pd(s, _mm256_mul_pd(x2, vv2));
            s = _mm256_add_pd(s, _mm256_mul_pd(x3, vv3));
#    endif
            _mm256_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                __m256d a = _mm256_loadu_pd(labs + idx);
                a = _mm256_add_pd(a, _mm256_and_pd(x0, abs_mask));
                a = _mm256_add_pd(a, _mm256_and_pd(x1, abs_mask));
                a = _mm256_add_pd(a, _mm256_and_pd(x2, abs_mask));
                a = _mm256_add_pd(a, _mm256_and_pd(x3, abs_mask));
                _mm256_storeu_pd(labs + idx, a);
            }
        }
#elif defined(_M_X64) || defined(__x86_64__)
        const __m128d vv0 = _mm_set1_pd(v0);
        const __m128d vv1 = _mm_set1_pd(v1);
        const __m128d vv2 = _mm_set1_pd(v2);
        const __m128d vv3 = _mm_set1_pd(v3);
        const __m128d abs_mask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 2U <= len; idx += 2U)
        {
            const __m128d x0 = _mm_loadu_pd(col0 + idx);
            const __m128d x1 = _mm_loadu_pd(col1 + idx);
            const __m128d x2 = _mm_loadu_pd(col2 + idx);
            const __m128d x3 = _mm_loadu_pd(col3 + idx);
            __m128d s = _mm_loadu_pd(lsum + idx);
            s = _mm_add_pd(s, _mm_mul_pd(x0, vv0));
            s = _mm_add_pd(s, _mm_mul_pd(x1, vv1));
            s = _mm_add_pd(s, _mm_mul_pd(x2, vv2));
            s = _mm_add_pd(s, _mm_mul_pd(x3, vv3));
            _mm_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                __m128d a = _mm_loadu_pd(labs + idx);
                a = _mm_add_pd(a, _mm_and_pd(x0, abs_mask));
                a = _mm_add_pd(a, _mm_and_pd(x1, abs_mask));
                a = _mm_add_pd(a, _mm_and_pd(x2, abs_mask));
                a = _mm_add_pd(a, _mm_and_pd(x3, abs_mask));
                _mm_storeu_pd(labs + idx, a);
            }
        }
#endif
        for (; idx < len; ++idx)
        {
            const double x0 = col0[idx];
            const double x1 = col1[idx];
            const double x2 = col2[idx];
            const double x3 = col3[idx];
            double s = sym_scalar_fmadd(x0, v0, lsum[idx]);
            s = sym_scalar_fmadd(x1, v1, s);
            s = sym_scalar_fmadd(x2, v2, s);
            s = sym_scalar_fmadd(x3, v3, s);
            lsum[idx] = s;
            if (compute_b_inf)
            {
                labs[idx] = ((labs[idx] + std::abs(x0)) + std::abs(x1)) + (std::abs(x2) + std::abs(x3));
            }
        }
    }

    /// @brief 1 つの下パネル列を行昇順で `lsum` と `labs` へ累積する。
    /// @param[in] col `r_begin` における列先頭ポインタ。
    /// @param[in] v_col この列のベクトル重み。
    /// @param[in,out] lsum 狭義下三角行列ベクトル積アキュムレータスライス。
    /// @param[in,out] labs 狭義下三角 l1 ノルムアキュムレータスライス。
    /// @param[in] len `[r_begin, r_end)` 内の行数。
    /// @param[in] compute_b_inf `labs` を更新する場合に true。
    inline void accumulate_sym_1col_simd(
        const double* col, double v_col, double* lsum, double* labs, std::size_t len, bool compute_b_inf
    ) noexcept
    {
        std::size_t idx = 0U;
#ifdef __AVX2__
        const __m256d vv = _mm256_set1_pd(v_col);
        const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 4U <= len; idx += 4U)
        {
            const __m256d x = _mm256_loadu_pd(col + idx);
            __m256d s = _mm256_loadu_pd(lsum + idx);
#    if defined(__FMA__) || defined(_MSC_VER)
            s = _mm256_fmadd_pd(x, vv, s);
#    else
            s = _mm256_add_pd(s, _mm256_mul_pd(x, vv));
#    endif
            _mm256_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                const __m256d a = _mm256_add_pd(_mm256_loadu_pd(labs + idx), _mm256_and_pd(x, abs_mask));
                _mm256_storeu_pd(labs + idx, a);
            }
        }
#elif defined(_M_X64) || defined(__x86_64__)
        const __m128d vv = _mm_set1_pd(v_col);
        const __m128d abs_mask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        for (; idx + 2U <= len; idx += 2U)
        {
            const __m128d x = _mm_loadu_pd(col + idx);
            const __m128d s = _mm_add_pd(_mm_loadu_pd(lsum + idx), _mm_mul_pd(x, vv));
            _mm_storeu_pd(lsum + idx, s);
            if (compute_b_inf)
            {
                const __m128d a = _mm_add_pd(_mm_loadu_pd(labs + idx), _mm_and_pd(x, abs_mask));
                _mm_storeu_pd(labs + idx, a);
            }
        }
#endif
        for (; idx < len; ++idx)
        {
            const double x = col[idx];
            lsum[idx] = sym_scalar_fmadd(x, v_col, lsum[idx]);
            if (compute_b_inf)
            {
                labs[idx] += std::abs(x);
            }
        }
    }

    /// @brief 矩形の狭義下三角サブパネルを 256 行チャンク単位で決定的に累積する。
    /// @param[in] k_panel 形状 `(rows_cur, cols_cur)` の列優先下台形パネル。
    /// @param[in] v_ptr 入力ベクトルデータポインタ。
    /// @param[in] col_begin このパネルのグローバル開始行・列インデックス。
    /// @param[in] rows_cur パネル高さ (`n - col_begin`)。
    /// @param[in] cols_cur パネル幅 (`min(block_cols, rows_cur)`)。
    /// @param[in] compute_b_inf `labs_ptr` を更新する場合に true。
    /// @param[in,out] lsum_ptr 長さ `n` の狭義下三角行和バッファ。
    /// @param[in,out] labs_ptr 長さ `n` の狭義下三角 l1 行和バッファ (`!compute_b_inf` のときは nullptr)。
    inline void accumulate_sym_lower_rect_panel(
        const double* k_panel,
        const double* v_ptr,
        std::size_t col_begin,
        std::size_t rows_cur,
        std::size_t cols_cur,
        bool compute_b_inf,
        double* lsum_ptr,
        double* labs_ptr
    ) noexcept
    {
        if (rows_cur <= cols_cur)
        {
            return;
        }
        constexpr std::size_t k_row_chunk = 256U;
        const std::size_t rem_rows = rows_cur - cols_cur;
        const std::size_t n_chunks = 1U + ((rem_rows - 1U) / k_row_chunk);
        const auto n_chunks_s = static_cast<std::ptrdiff_t>(n_chunks);
        [[maybe_unused]] const bool use_parallel = ((rem_rows * cols_cur) >= 16384U) && (n_chunks > 1U);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
        for (std::ptrdiff_t chunk_idx = 0; chunk_idx < n_chunks_s; ++chunk_idx)
        {
            const std::size_t r_begin = cols_cur + (static_cast<std::size_t>(chunk_idx) * k_row_chunk);
            const std::size_t len = std::min(k_row_chunk, rows_cur - r_begin);
            double* const dst_sum = lsum_ptr + col_begin + r_begin;
            double* const dst_abs = compute_b_inf ? (labs_ptr + col_begin + r_begin) : nullptr;
            std::size_t c = 0U;
            for (; c + 4U <= cols_cur; c += 4U)
            {
                accumulate_sym_4cols_simd(
                    k_panel + (c * rows_cur) + r_begin, k_panel + ((c + 1U) * rows_cur) + r_begin,
                    k_panel + ((c + 2U) * rows_cur) + r_begin, k_panel + ((c + 3U) * rows_cur) + r_begin,
                    v_ptr[col_begin + c], v_ptr[col_begin + c + 1U], v_ptr[col_begin + c + 2U],
                    v_ptr[col_begin + c + 3U], dst_sum, dst_abs, len, compute_b_inf
                );
            }
            for (; c < cols_cur; ++c)
            {
                accumulate_sym_1col_simd(
                    k_panel + (c * rows_cur) + r_begin, v_ptr[col_begin + c], dst_sum, dst_abs, len, compute_b_inf
                );
            }
        }
    }

    /// @brief 1 列の狭義下三角スライスを転置上三角和へ決定的に累積する。
    /// @param[in] col_ptr ローカル行 `c + 1` から始まる列要素。
    /// @param[in] v_sub グローバルインデックス `col_begin + c + 1` から始まるベクトル要素。
    /// @param[in] len 狭義下三角の行数 (`rows_cur - (c + 1)`)。
    /// @param[in] compute_b_inf 絶対値を `out_abs` に累積する場合に true。
    /// @param[out] out_sum 累積内積 `sum_k col_ptr[k] * v_sub[k]`。
    /// @param[out] out_abs 累積絶対値和 `sum_k |col_ptr[k]|` (`!compute_b_inf` のときはゼロ)。
    inline void accumulate_sym_upper_col(
        const double* col_ptr,
        const double* v_sub,
        std::size_t len,
        bool compute_b_inf,
        double& out_sum,
        double& out_abs
    ) noexcept
    {
        if (!compute_b_inf)
        {
            double s0 = 0.0;
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            std::size_t k = 0U;
            for (; k + 4U <= len; k += 4U)
            {
                s0 += col_ptr[k] * v_sub[k];
                s1 += col_ptr[k + 1U] * v_sub[k + 1U];
                s2 += col_ptr[k + 2U] * v_sub[k + 2U];
                s3 += col_ptr[k + 3U] * v_sub[k + 3U];
            }
            double tail = 0.0;
            for (; k < len; ++k)
            {
                tail += col_ptr[k] * v_sub[k];
            }
            out_sum = (s0 + s1) + (s2 + s3) + tail;
            out_abs = 0.0;
            return;
        }
        double s0 = 0.0;
        double s1 = 0.0;
        double s2 = 0.0;
        double s3 = 0.0;
        double a0 = 0.0;
        double a1 = 0.0;
        double a2 = 0.0;
        double a3 = 0.0;
        std::size_t k = 0U;
        for (; k + 4U <= len; k += 4U)
        {
            const double e0 = col_ptr[k];
            const double e1 = col_ptr[k + 1U];
            const double e2 = col_ptr[k + 2U];
            const double e3 = col_ptr[k + 3U];
            s0 += e0 * v_sub[k];
            s1 += e1 * v_sub[k + 1U];
            s2 += e2 * v_sub[k + 2U];
            s3 += e3 * v_sub[k + 3U];
            a0 += std::abs(e0);
            a1 += std::abs(e1);
            a2 += std::abs(e2);
            a3 += std::abs(e3);
        }
        double s_tail = 0.0;
        double a_tail = 0.0;
        for (; k < len; ++k)
        {
            const double e = col_ptr[k];
            s_tail += e * v_sub[k];
            a_tail += std::abs(e);
        }
        out_sum = (s0 + s1) + (s2 + s3) + s_tail;
        out_abs = (a0 + a1) + (a2 + a3) + a_tail;
    }

    /// @brief 1 パネル分の対角成分および転置狭義下三角 (上三角) 寄与を累積する。
    /// @param[in] k_panel 形状 `(rows_cur, cols_cur)` の列優先下台形パネル。
    /// @param[in] v_ptr 入力ベクトルデータポインタ。
    /// @param[in] diag_ov_ptr オプションの長さ `n` 対角カーネルベクトル (または nullptr)。
    /// @param[in] col_begin このパネルのグローバル開始行・列インデックス。
    /// @param[in] rows_cur パネル高さ (`n - col_begin`)。
    /// @param[in] cols_cur パネル幅 (`min(block_cols, rows_cur)`)。
    /// @param[in] diag_offset 対角に加算されるノイズ分散と因子ジッタの合計。
    /// @param[in] compute_b_inf `uabs_ptr` と `dabs_ptr` を更新する場合に true。
    /// @param[in,out] usum_ptr 長さ `n` の狭義上三角行和バッファ。
    /// @param[in,out] dterm_ptr 長さ `n` の対角積バッファ。
    /// @param[in,out] uabs_ptr 長さ `n` の狭義上三角 l1 行和バッファ (`!compute_b_inf` のときは nullptr)。
    /// @param[in,out] dabs_ptr 長さ `n` の対角絶対値バッファ (`!compute_b_inf` のときは nullptr)。
    inline void accumulate_sym_upper_diag_panel(
        const double* k_panel,
        const double* v_ptr,
        const double* diag_ov_ptr,
        std::size_t col_begin,
        std::size_t rows_cur,
        std::size_t cols_cur,
        double diag_offset,
        bool compute_b_inf,
        double* usum_ptr,
        double* dterm_ptr,
        double* uabs_ptr,
        double* dabs_ptr
    ) noexcept
    {
        const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
        [[maybe_unused]] const bool use_parallel = ((rows_cur * cols_cur) >= 16384U) && (cols_cur > 1U);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
        for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
        {
            const auto c = static_cast<std::size_t>(c_s);
            const std::size_t global_col = col_begin + c;
            const double* const col_ptr = k_panel + (c * rows_cur);
            const double diag_val = ((diag_ov_ptr != nullptr) ? diag_ov_ptr[global_col] : col_ptr[c]) + diag_offset;
            dterm_ptr[global_col] = diag_val * v_ptr[global_col];
            if (compute_b_inf)
            {
                dabs_ptr[global_col] = std::abs(diag_val);
            }
            double u_sum = 0.0;
            double u_abs = 0.0;
            accumulate_sym_upper_col(
                col_ptr + c + 1U, v_ptr + col_begin + c + 1U, rows_cur - (c + 1U), compute_b_inf, u_sum, u_abs
            );
            usum_ptr[global_col] = u_sum;
            if (compute_b_inf)
            {
                uabs_ptr[global_col] = u_abs;
            }
        }
    }

    /// @brief 1 パネルから対称下三角・対角・転置上三角の寄与を累積する。
    /// @details 狭義下三角要素を互いに素な行チャンクごとに `lower_sum` / `lower_abs` へ、
    /// 狭義上三角 (転置) と対角要素を互いに素な列ごとに `upper_sum` / `diag_term` へ処理することで、
    /// 任意の OpenMP スレッド数においてビット一致する和を保証する。
    /// @param[in] k_panel 形状 `(rows_cur, cols_cur)` の列優先下台形パネル。
    /// @param[in] col_begin このパネルのグローバル開始行・列インデックス (`rows_cur == n - col_begin`)。
    /// @param[in] rows_cur パネル高さ (`n - col_begin`)。
    /// @param[in] cols_cur パネル幅 (`min(block_cols, rows_cur)`)。
    /// @param[in] diag_offset 対角要素に加算される観測ノイズ分散と因子ジッタの合計。
    /// @param[in] diag_override オプションの長さ `n` 対角カーネルベクトル (`Gpr` で使用、`DistanceGpr` では空)。
    /// @param[in] v 長さ `n` の入力ベクトル。
    /// @param[in] compute_b_inf 行 l1 和を `lower_abs`、`diag_abs`、`upper_abs` に累積する場合に true。
    /// @param[in,out] lower_sum 決定的に更新される長さ `n` の狭義下三角行和。
    /// @param[in,out] upper_sum `[col_begin, col_begin + cols_cur)` に対して格納される長さ `n` の狭義上三角行和。
    /// @param[in,out] diag_term `[col_begin, col_begin + cols_cur)` に対して格納される長さ `n` の対角寄与。
    /// @param[in,out] lower_abs 長さ `n` の狭義下三角行 l1 和 (`!compute_b_inf` のときは未使用)。
    /// @param[in,out] upper_abs 長さ `n` の狭義上三角行 l1 和 (`!compute_b_inf` のときは未使用)。
    /// @param[in,out] diag_abs 長さ `n` の対角絶対値要素 (`!compute_b_inf` のときは未使用)。
    inline void accumulate_sym_lower_panel(
        const double* k_panel,
        std::size_t col_begin,
        std::size_t rows_cur,
        std::size_t cols_cur,
        double diag_offset,
        std::span<const double> diag_override,
        std::span<const double> v,
        bool compute_b_inf,
        std::span<double> lower_sum,
        std::span<double> upper_sum,
        std::span<double> diag_term,
        std::span<double> lower_abs,
        std::span<double> upper_abs,
        std::span<double> diag_abs
    ) noexcept
    {
        const std::size_t corner_rows = std::min(cols_cur, rows_cur);
        for (std::size_t c = 0U; c < cols_cur; ++c)
        {
            const double v_col = v[col_begin + c];
            const double* const col_ptr = k_panel + (c * rows_cur);
            for (std::size_t r = c + 1U; r < corner_rows; ++r)
            {
                const std::size_t g_row = col_begin + r;
                const double entry = col_ptr[r];
                lower_sum[g_row] = sym_scalar_fmadd(entry, v_col, lower_sum[g_row]);
                if (compute_b_inf)
                {
                    lower_abs[g_row] += std::abs(entry);
                }
            }
        }

        accumulate_sym_lower_rect_panel(
            k_panel, v.data(), col_begin, rows_cur, cols_cur, compute_b_inf, lower_sum.data(),
            compute_b_inf ? lower_abs.data() : nullptr
        );

        accumulate_sym_upper_diag_panel(
            k_panel, v.data(), diag_override.empty() ? nullptr : diag_override.data(), col_begin, rows_cur, cols_cur,
            diag_offset, compute_b_inf, upper_sum.data(), diag_term.data(), compute_b_inf ? upper_abs.data() : nullptr,
            compute_b_inf ? diag_abs.data() : nullptr
        );
    }

    /// @brief 下三角・対角・上三角アキュムレータを統合し、最終的な `out_bv` とオプションの `||B||_inf` を求める。
    /// @param[in] lower_sum 長さ `n` の狭義下三角行和。
    /// @param[in] diag_term 長さ `n` の対角積。
    /// @param[in] upper_sum 長さ `n` の狭義上三角行和。
    /// @param[in] lower_abs 長さ `n` の狭義下三角行 l1 和。
    /// @param[in] diag_abs 長さ `n` の対角絶対値要素。
    /// @param[in] upper_abs 長さ `n` の狭義上三角行 l1 和。
    /// @param[out] out_bv 長さ `n` の最終的な行列ベクトル積。
    /// @param[out] row_abs 最終的な行 l1 和 (`compute_b_inf` が true のときに格納)。
    /// @param[in] compute_b_inf `||B||_inf` を計算して返す場合に true。
    /// @return `compute_b_inf` が true の場合は `||B||_inf`、そうでなければ `0.0`。
    [[nodiscard]] inline double combine_sym_matvec(
        std::span<const double> lower_sum,
        std::span<const double> diag_term,
        std::span<const double> upper_sum,
        std::span<const double> lower_abs,
        std::span<const double> diag_abs,
        std::span<const double> upper_abs,
        std::span<double> out_bv,
        std::span<double> row_abs,
        bool compute_b_inf
    ) noexcept
    {
        const std::size_t n = out_bv.size();
        for (std::size_t i = 0U; i < n; ++i)
        {
            out_bv[i] = (lower_sum[i] + diag_term[i]) + upper_sum[i];
        }
        if (!compute_b_inf)
        {
            return 0.0;
        }
        for (std::size_t i = 0U; i < n; ++i)
        {
            row_abs[i] = (lower_abs[i] + diag_abs[i]) + upper_abs[i];
        }
        return inf_norm(row_abs);
    }

    /// @brief float オーバーフローを防ぐ無限大ノルムスケーリング付きで float RFP コレスキー前処理器
    /// L * L^T を適用する。
    /// @details float RFP 三角代入の前に出力入力 r を 1 / ||r||_inf でスケールし、out_z を
    /// ||r||_inf で再スケールする。
    /// @param[in] l_f32 次数 n の normal 下三角 RFP float コレスキー因子ビュー。
    /// @param[in] r 長さ n の倍精度入力残差ベクトル。
    /// @param[out] tmp_f32 事前確保された長さ n の float スクラッチスパン。
    /// @param[out] out_z 長さ n の倍精度出力解ベクトル。
    /// @return 成功時は空の expected、非有限入出力または求解失敗時は GprError。
    [[nodiscard]] inline std::expected<void, GprError> apply_scaled_f32_preconditioner(
        RfpRef<float> l_f32, std::span<const double> r, std::span<float> tmp_f32, std::span<double> out_z
    )
    {
        const std::size_t n = r.size();
        const double scale = inf_norm(r);
        if (!std::isfinite(scale))
        {
            return std::unexpected(GprError::non_finite_kernel_value());
        }
        if (scale == 0.0)
        {
            std::ranges::fill(out_z, 0.0);
            return {};
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            tmp_f32[i] = static_cast<float>(r[i] / scale);
        }
        if (auto sv =
                linalg::rfp::rfp_solve_llt_in_place(l_f32, tmp_f32, linalg::detail::FactorValidation::AlreadyValidated);
            !sv.has_value())
        {
            return sv;
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            const double val = static_cast<double>(tmp_f32[i]) * scale;
            if (!std::isfinite(val))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out_z[i] = val;
        }
        return {};
    }

    /// @brief 定常反復改良におけるスケール付き無限大ノルム収束判定の評価結果。
    struct StationaryResidualEvaluation
    {
        /// @brief スケール付き相対残差 ||r||_inf / (||B||_inf * ||w||_inf + ||b||_inf)、無効時は +Inf。
        double relative_residual = 0.0;
        /// @brief 全オペランドが有限、分母 > 0、かつ relative_residual < tol の場合に限り true。
        bool converged = false;
    };

    /// @brief 後退誤差収束判定 ||r||_inf / (b_inf * ||w||_inf + ||b||_inf) < tol を評価する。
    /// @param[in] b_inf 行列の無限大ノルム ||B||_inf。
    /// @param[in] r_inf 残差の無限大ノルム ||r||_inf。
    /// @param[in] w 候補解ベクトル。
    /// @param[in] b_norm_inf 右辺ベクトルの無限大ノルム ||b||_inf。
    /// @param[in] tol 狭義正の収束許容誤差。
    /// @return relative_residual と収束判定結果を含む評価値。
    [[nodiscard]] inline StationaryResidualEvaluation evaluate_stationary_residual(
        double b_inf, double r_inf, std::span<const double> w, double b_norm_inf, double tol
    ) noexcept
    {
        if (!std::isfinite(b_inf) || b_inf < 0.0 || !std::isfinite(tol) || tol <= 0.0 || !std::isfinite(r_inf)
            || !std::isfinite(b_norm_inf))
        {
            return {
                .relative_residual = (r_inf == 0.0) ? 0.0 : std::numeric_limits<double>::infinity(),
                .converged = false,
            };
        }
        const double denom = (b_inf * inf_norm(w)) + b_norm_inf;
        if (!std::isfinite(denom) || denom <= 0.0)
        {
            return {
                .relative_residual = (r_inf == 0.0) ? 0.0 : std::numeric_limits<double>::infinity(),
                .converged = false,
            };
        }
        const double rel = r_inf / denom;
        return {.relative_residual = rel, .converged = rel < tol};
    }

    /// @brief Krylov 非使用の定常 IR と早期脱出を用いて MixedPrecision<ReevaluateKernel> 下で alpha を改良する。
    /// @details 厳密なブロック化倍精度行列ベクトル積に対し、スケール付き float RFP 三角求解を用いて最大
    /// max_refinement_corrections 回の定常ステップを実行する。収縮が遅い (`r_inf / prev_r_inf > 0.25`)、非有限残差、
    /// 求解失敗、または max_refinement_corrections 超過時には即座に改良スクラッチを解放して
    /// ops.fallback(w) (直接倍精度 RFP コレスキー) を呼び出す。
    /// @tparam Ops rhs()、matvec_and_inf_norm()、apply_preconditioner()、fallback() を公開するアダプタ。
    /// @param[in,out] ops 倍精度および float RFP 精度の線形システムアダプタ。
    /// @param[in,out] w 改良済みまたは直接倍精度 RFP フォールバック重みでインプレース上書きされる初期反復解。
    /// @return status (Converged、Stagnated、または MaxCorrectionsReached) とステップ数を記録した RefinementSummary。
    template <typename Ops>
    [[nodiscard]] std::expected<RefinementSummary, GprError> refine_reevaluate_stationary(Ops& ops, std::span<double> w)
    {
        const std::span<const double> b = ops.rhs();
        const std::size_t n = b.size();
        if (w.empty() || b.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (w.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("refinement iterate length must match rhs length"));
        }

        const double tol = refinement_tolerance(n);
        const double b_norm_inf = inf_norm(b);

        std::vector<double> bv(n, 0.0);
        std::vector<double> resid(n, 0.0);
        std::vector<double> corr(n, 0.0);

        auto initial_norm = ops.matvec_and_inf_norm(w, bv, true);
        if (!initial_norm.has_value())
        {
            return std::unexpected(std::move(initial_norm).error());
        }
        const double b_inf = *initial_norm;
        for (std::size_t i = 0; i < n; ++i)
        {
            resid[i] = b[i] - bv[i];
        }

        double r_inf = inf_norm(resid);
        const StationaryResidualEvaluation init_eval = evaluate_stationary_residual(b_inf, r_inf, w, b_norm_inf, tol);
        double rel = init_eval.relative_residual;
        if (init_eval.converged)
        {
            return RefinementSummary{
                .status = RefinementStatus::Converged,
                .iterations = 0U,
                .final_relative_residual = rel,
            };
        }

        auto run_fallback = [&](RefinementStatus status,
                                std::size_t iters) -> std::expected<RefinementSummary, GprError>
        {
            std::vector<double>{}.swap(bv);
            std::vector<double>{}.swap(resid);
            std::vector<double>{}.swap(corr);
            if (auto fb = ops.fallback(w); !fb.has_value())
            {
                return std::unexpected(std::move(fb).error());
            }
            return RefinementSummary{
                .status = status,
                .iterations = iters,
                .final_relative_residual = rel,
            };
        };

        if (!std::isfinite(b_inf) || b_inf < 0.0 || !std::isfinite(b_norm_inf) || r_inf == 0.0)
        {
            return run_fallback(RefinementStatus::Stagnated, 0U);
        }

        std::size_t ir_iters = 0U;
        double prev_r_inf = r_inf;
        for (std::size_t step = 0; step < max_refinement_corrections; ++step)
        {
            if (auto pc = ops.apply_preconditioner(resid, corr); !pc.has_value())
            {
                return run_fallback(RefinementStatus::Stagnated, ir_iters);
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                w[i] += corr[i];
            }
            ++ir_iters;

            auto norm_res = ops.matvec_and_inf_norm(w, bv, false);
            if (!norm_res.has_value())
            {
                return std::unexpected(std::move(norm_res).error());
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                resid[i] = b[i] - bv[i];
            }
            r_inf = inf_norm(resid);
            const StationaryResidualEvaluation step_eval =
                evaluate_stationary_residual(b_inf, r_inf, w, b_norm_inf, tol);
            rel = step_eval.relative_residual;
            if (step_eval.converged)
            {
                return RefinementSummary{
                    .status = RefinementStatus::Converged,
                    .iterations = ir_iters,
                    .final_relative_residual = rel,
                };
            }

            const bool non_finite = !std::isfinite(r_inf) || !std::isfinite(prev_r_inf);
            const double ratio = (!non_finite && (prev_r_inf > 0.0)) ? (r_inf / prev_r_inf) : 0.0;
            if (non_finite || !std::isfinite(ratio) || ratio > refinement_slow_contraction_ratio || r_inf == 0.0)
            {
                return run_fallback(RefinementStatus::Stagnated, ir_iters);
            }
            prev_r_inf = r_inf;
        }

        return run_fallback(RefinementStatus::MaxCorrectionsReached, ir_iters);
    }

}  // namespace cxxgpr::detail
