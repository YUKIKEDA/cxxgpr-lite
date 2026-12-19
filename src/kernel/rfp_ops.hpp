// SPDX-License-Identifier: Apache-2.0
/// @file rfp_ops.hpp
/// @brief 通常下三角RFPビュー向けの内部連続スライス記述子、決定論的リダクション、
/// および1次元演算。
/// @details 通常下三角 Rectangular Full Packed (RFP) 行列向けの統一された `(row, col)` / `(partner, anchor)`
/// スライス記述子、 閉形式の負荷分散OpenMPスライス分割、`rfp_size(n)` 格納領域上の平坦な1次元要素ごと演算、
/// および決定論的なスライス順フロベニウスノルム／総和リダクションを提供します。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/kernel.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief cxxgpr カーネル評価の内部実装詳細。
namespace cxxgpr::detail
{

    /// @brief 通常下三角RFPバッファ内のストライド1連続スライス記述子。
    /// @tparam ElemT 要素値型（`T` または `const T`）。
    template <typename ElemT> struct RfpSlice
    {
        /// @brief スライスの先頭連続要素へのポインタ。
        ElemT* ptr = nullptr;
        /// @brief スライス内の連続要素数。
        std::size_t len = 0;
        /// @brief このスライス内の全要素で共有されるアンカー観測インデックス（`s`）。
        std::size_t anchor = 0;
        /// @brief `ptr[0]` に対応する開始パートナー観測インデックス。
        std::size_t partner_begin = 0;
        /// @brief 対角要素 `(anchor, anchor)` を保持する `ptr[0..len)` 内のオフセット。
        std::size_t diag_pos = 0;
        /// @brief `s < n1`（`(row = partner_begin + k, col = anchor)`）の場合は `true`、`T22` 行スライスの場合は
        /// `false`。
        bool is_col_slice = true;
    };

    /// @brief `row >= col` に対する列優先パック下三角の線形オフセットを返します。
    /// @param[in] n 行列の一辺の長さ。
    /// @param[in] row 0始まりの行インデックス（`row >= col`）。
    /// @param[in] col 0始まりの列インデックス（`col < n`）。
    /// @return 長さ `n * (n + 1) / 2` の列優先パック下三角格納領域における線形オフセット。
    [[nodiscard]] inline std::size_t rfp_packed_lower_index(std::size_t n, std::size_t row, std::size_t col) noexcept
    {
        return ((col * ((2U * n) - col - 1U)) / 2U) + row;
    }

    /// @brief `s` 番目の連続通常下三角RFPスライス（`s in [0, rfp.order())`）を変更可能な記述子として返します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] rfp 変更可能な通常下三角RFP行列ビュー。
    /// @param[in] s `[0, rfp.order())` 内のスライスインデックス。
    /// @return `0 <= k < len` の `(anchor, partner_begin + k)` を覆う変更可能な連続スライス記述子。
    template <KernelScalarConcept T> [[nodiscard]] inline RfpSlice<T> rfp_slice(RfpMut<T> rfp, std::size_t s) noexcept
    {
        const std::size_t n = rfp.order();
        const std::size_t n1 = (n + 1U) / 2U;
        const bool is_odd = (n & 1U) != 0U;
        const std::size_t lda = is_odd ? n : (n + 1U);
        T* const base = rfp.data();
        if (s < n1)
        {
            T* const a11 = is_odd ? base : (base + 1U);
            return RfpSlice<T>{
                .ptr = &a11[(s * lda) + s],
                .len = n - s,
                .anchor = s,
                .partner_begin = s,
                .diag_pos = 0U,
                .is_col_slice = true,
            };
        }
        const std::size_t r = s - n1;
        T* const t22 = is_odd ? (base + n) : base;
        return RfpSlice<T>{
            .ptr = &t22[r * lda],
            .len = r + 1U,
            .anchor = s,
            .partner_begin = n1,
            .diag_pos = r,
            .is_col_slice = false,
        };
    }

    /// @brief `s` 番目の連続通常下三角RFPスライス（`s in [0, rfp.order())`）を読み取り専用の記述子として返します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] rfp 読み取り専用の通常下三角RFP行列ビュー。
    /// @param[in] s `[0, rfp.order())` 内のスライスインデックス。
    /// @return `0 <= k < len` の `(anchor, partner_begin + k)` を覆う定数連続スライス記述子。
    template <KernelScalarConcept T>
    [[nodiscard]] inline RfpSlice<const T> rfp_slice(RfpRef<T> rfp, std::size_t s) noexcept
    {
        const std::size_t n = rfp.order();
        const std::size_t n1 = (n + 1U) / 2U;
        const bool is_odd = (n & 1U) != 0U;
        const std::size_t lda = is_odd ? n : (n + 1U);
        const T* const base = rfp.data();
        if (s < n1)
        {
            const T* const a11 = is_odd ? base : (base + 1U);
            return RfpSlice<const T>{
                .ptr = &a11[(s * lda) + s],
                .len = n - s,
                .anchor = s,
                .partner_begin = s,
                .diag_pos = 0U,
                .is_col_slice = true,
            };
        }
        const std::size_t r = s - n1;
        const T* const t22 = is_odd ? (base + n) : base;
        return RfpSlice<const T>{
            .ptr = &t22[r * lda],
            .len = r + 1U,
            .anchor = s,
            .partner_begin = n1,
            .diag_pos = r,
            .is_col_slice = false,
        };
    }

    /// @brief スライス `[0, s)` にわたる累積RFP要素数を返します。
    /// @param[in] n 行列の次数。
    /// @param[in] s `[0, n]` 内の排他的スライスインデックス。
    /// @return スライス `[0, s)` 内のスカラー要素総数。
    [[nodiscard]] inline std::size_t rfp_cum_work(std::size_t n, std::size_t s) noexcept
    {
        if (s >= n)
        {
            return (n * (n + 1U)) / 2U;
        }
        const std::size_t n1 = (n + 1U) / 2U;
        if (s <= n1)
        {
            return (s * ((2U * n) - s + 1U)) / 2U;
        }
        const std::size_t w_n1 = (n1 * ((2U * n) - n1 + 1U)) / 2U;
        const std::size_t r = s - n1;
        return w_n1 + ((r * (r + 1U)) / 2U);
    }

    /// @brief 均衡分割境界 `block_idx / n_blocks` を `[0, n]` 内のRFPスライスインデックスに写像します。
    /// @param[in] n 行列の次数。
    /// @param[in] block_idx `[0, n_blocks]` 内のパーティションインデックス。
    /// @param[in] n_blocks パーティション数（`>= 1`）。
    /// @return `[0, n]` 内の決定論的スライス境界。
    [[nodiscard]] inline std::size_t rfp_slice_block_start(
        std::size_t n, std::size_t block_idx, std::size_t n_blocks
    ) noexcept
    {
        if (n == 0U || block_idx == 0U)
        {
            return 0U;
        }
        if (block_idx >= n_blocks)
        {
            return n;
        }
        const std::size_t n1 = (n + 1U) / 2U;
        const std::size_t w_total = (n * (n + 1U)) / 2U;
        const std::size_t w_n1 = rfp_cum_work(n, n1);
        const std::size_t target = (block_idx * w_total) / n_blocks;
        std::size_t s = 0U;
        if (target <= w_n1)
        {
            const auto b = static_cast<double>((2U * n) + 1U);
            const double disc = std::max(0.0, (b * b) - (8.0 * static_cast<double>(target)));
            const double approx = 0.5 * (b - std::sqrt(disc));
            s = std::min(n1, static_cast<std::size_t>(std::max<long long>(0LL, std::llround(approx))));
        }
        else
        {
            const double rem = static_cast<double>(target - w_n1);
            const double approx = 0.5 * (-1.0 + std::sqrt(std::max(0.0, 1.0 + (8.0 * rem))));
            s = std::min(n, n1 + static_cast<std::size_t>(std::max<long long>(0LL, std::llround(approx))));
        }
        while (s < n && rfp_cum_work(n, s) < target)
        {
            ++s;
        }
        while (s > 0U && rfp_cum_work(n, s - 1U) >= target)
        {
            --s;
        }
        return s;
    }

    /// @brief `[0, n)` を覆う負荷分散された互いに素なRFPスライス範囲に対して `fn(s_begin, s_end)` を実行します。
    /// @tparam RangeFn `fn(std::size_t s_begin, std::size_t s_end)` として呼び出し可能なオブジェクト。
    /// @param[in] n 行列の次数（`[0, n)` スライス範囲）。
    /// @param[in] parallel_threshold OpenMPスレッドを生成するための最小 `n`。
    /// @param[in] fn 非空の各スライス範囲に対して実行される作業コールバック。
    template <typename RangeFn>
    void parallel_for_rfp_slices(std::size_t n, std::size_t parallel_threshold, RangeFn&& fn)
    {
        if (n == 0U)
        {
            return;
        }
        const std::size_t max_threads = linalg::openmp_max_threads();
        if (n < parallel_threshold || max_threads <= 1U)
        {
            fn(std::size_t{0}, n);
            return;
        }
#ifdef _OPENMP
        const std::size_t cap = (n < 384U) ? std::size_t{4U} : ((n < 768U) ? std::size_t{8U} : max_threads);
        const auto nt_req = static_cast<int>(std::min({max_threads, cap, n}));
#    pragma omp parallel num_threads(nt_req)
        {
            const auto tid = static_cast<std::size_t>(omp_get_thread_num());
            const auto n_threads = static_cast<std::size_t>(omp_get_num_threads());
            const std::size_t s_begin = rfp_slice_block_start(n, tid, n_threads);
            const std::size_t s_end = rfp_slice_block_start(n, tid + 1U, n_threads);
            if (s_begin < s_end)
            {
                fn(s_begin, s_end);
            }
        }
#else
        fn(std::size_t{0}, n);
#endif
    }

    /// @brief `scratch` が `out` のRFP次数と一致し、`out` とエイリアスしていないことを検証します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] out 基準となるRFP行列ビュー。
    /// @param[in] scratch 変更可能なRFPスクラッチ行列ビュー。
    /// @return 成功時は空の `expected`、ワークスペース不一致またはエイリアス時はエラー。
    template <KernelScalarConcept T>
    [[nodiscard]] inline std::expected<void, GprError> require_rfp_scratch(RfpRef<T> out, RfpMut<T> scratch)
    {
        if (scratch.order() != out.order())
        {
            return std::unexpected(GprError::workspace_too_small());
        }
        if (scratch.data() == out.data() && !out.is_empty())
        {
            return std::unexpected(GprError::invalid_config("scratch buffer must not alias output"));
        }
        return {};
    }

    /// @brief `src` から `dst` へ全 `rfp_size(n)` 要素をコピーします。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[out] dst コピー先RFP行列ビュー。
    /// @param[in] src 同一次数のコピー元RFP行列ビュー。
    template <KernelScalarConcept T> inline void copy_rfp(RfpMut<T> dst, RfpRef<T> src) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const T* const s = src.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] = s[i];
        }
    }

    /// @brief 全 `rfp_size(n)` 要素にわたって `dst += src` を累積加算します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in,out] dst インプレースで累積加算される出力先RFP行列。
    /// @param[in] src 同一次数の加数RFP行列。
    template <KernelScalarConcept T> inline void add_rfp(RfpMut<T> dst, RfpRef<T> src) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const T* const s = src.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] += s[i];
        }
    }

    /// @brief 全 `rfp_size(n)` 要素にわたって要素ごとに `dst *= src` を乗算します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in,out] dst インプレースで乗算される出力先RFP行列。
    /// @param[in] src 同一次数の乗数RFP行列。
    template <KernelScalarConcept T> inline void mul_rfp(RfpMut<T> dst, RfpRef<T> src) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const T* const s = src.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] *= s[i];
        }
    }

    /// @brief `dst` の全 `rfp_size(n)` 要素をスカラー `scale` でインプレースにスケーリングします。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in,out] dst インプレースでスケーリングされる出力先RFP行列。
    /// @param[in] scale スカラー乗数。
    template <KernelScalarConcept T> inline void scale_rfp(RfpMut<T> dst, T scale) noexcept
    {
        if (scale == T{1})
        {
            return;
        }
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] *= scale;
        }
    }

    /// @brief `dst` の全 `rfp_size(n)` 要素を定数スカラー `val` で埋めます。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[out] dst 出力先RFP行列ビュー。
    /// @param[in] val 埋め込み用の定数値。
    template <KernelScalarConcept T> inline void fill_rfp(RfpMut<T> dst, T val) noexcept
    {
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] = val;
        }
    }

    /// @brief `src` の全 `rfp_size(n)` 要素をスカラー `scale` 倍しながら `dst` へ単一パスでコピーします。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[out] dst 出力先RFP行列ビュー。
    /// @param[in] src 同一次数のコピー元RFP行列ビュー。
    /// @param[in] scale 乗算する定数スカラー。
    template <KernelScalarConcept T> inline void copy_scaled_rfp(RfpMut<T> dst, RfpRef<T> src, T scale) noexcept
    {
        if (scale == T{1})
        {
            copy_rfp(dst, src);
            return;
        }
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const T* const s = src.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] = s[i] * scale;
        }
    }

    /// @brief `dst` の全 `rfp_size(n)` 要素に定数スカラー `val` をインプレース加算します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in,out] dst 加算先RFP行列ビュー。
    /// @param[in] val 加算する定数スカラー。
    template <KernelScalarConcept T> inline void add_scalar_rfp(RfpMut<T> dst, T val) noexcept
    {
        if (val == T{0})
        {
            return;
        }
        const std::size_t m = rfp_size(dst.order());
        T* const d = dst.data();
        const auto m_s = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (m >= 262144U)
#endif
        for (std::ptrdiff_t i = 0; i < m_s; ++i)
        {
            d[i] += val;
        }
    }

    /// @brief `dst` の対角 `n` 要素のみに定数スカラー `diag_val` を $O(n)$ でインプレース加算します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in,out] dst 加算先RFP行列ビュー。
    /// @param[in] diag_val 対角に加算する定数スカラー。
    template <KernelScalarConcept T> inline void add_diag_rfp(RfpMut<T> dst, T diag_val) noexcept
    {
        if (diag_val == T{0})
        {
            return;
        }
        const std::size_t n = dst.order();
        for (std::size_t s = 0U; s < n; ++s)
        {
            const RfpSlice<T> sl = rfp_slice(dst, s);
            sl.ptr[sl.diag_pos] += diag_val;
        }
    }

    /// @brief 全要素に対してインプレースの要素ごと二項演算 `op(dst(r, c), src(r, c))` を適用します。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @tparam Op 要素単位の二項演算ファンクタ型。
    /// @param[out] dst 書き込み先の出力ビューまたは領域。
    /// @param[in] src 入力データまたは距離ソース。
    /// @param[in] op `op` パラメータ。
    template <KernelScalarConcept T, typename Op>
    inline void apply_binary_op(MatrixMut<T> dst, MatrixRef<T> src, Op&& op) noexcept
    {
        const std::size_t n_rows = dst.rows();
        const std::size_t n_cols = dst.cols();
        const auto n_cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U && n_cols >= 16U)
#endif
        for (std::ptrdiff_t col_s = 0; col_s < n_cols_s; ++col_s)
        {
            const auto col = static_cast<std::size_t>(col_s);
            T* dst_col = &dst(0U, col);
            const T* src_col = &src(0U, col);
            for (std::size_t row = 0U; row < n_rows; ++row)
            {
                op(dst_col[row], src_col[row]);
            }
        }
    }

    /// @brief 全要素にわたって要素ごとに `dst += src` を累積加算します。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[out] dst 書き込み先の出力ビューまたは領域。
    /// @param[in] src 入力データまたは距離ソース。
    template <KernelScalarConcept T> inline void add_into(MatrixMut<T> dst, MatrixRef<T> src) noexcept
    {
        apply_binary_op(dst, src, [](T& d, T s) { d += s; });
    }

    /// @brief 全要素にわたって要素ごとに `dst *= src` を乗算します。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[out] dst 書き込み先の出力ビューまたは領域。
    /// @param[in] src 入力データまたは距離ソース。
    template <KernelScalarConcept T> inline void mul_into(MatrixMut<T> dst, MatrixRef<T> src) noexcept
    {
        apply_binary_op(dst, src, [](T& d, T s) { d *= s; });
    }

    /// @brief `dst` の全要素をスカラー `scale` でインプレースにスケーリングします。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[out] dst 書き込み先の出力ビューまたは領域。
    /// @param[in] scale `scale` パラメータ。
    template <KernelScalarConcept T> inline void scale_region(MatrixMut<T> dst, T scale) noexcept
    {
        if (scale == T{1})
        {
            return;
        }
        const std::size_t n_rows = dst.rows();
        const std::size_t n_cols = dst.cols();
        for (std::size_t col = 0U; col < n_cols; ++col)
        {
            T* col_ptr = &dst(0U, col);
            for (std::size_t row = 0U; row < n_rows; ++row)
            {
                col_ptr[row] *= scale;
            }
        }
    }

    /// @brief `dst` の全要素を定数スカラー `val` で埋めます。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[out] dst 書き込み先の出力ビューまたは領域。
    /// @param[in] val `val` パラメータ。
    template <KernelScalarConcept T> inline void fill_region(MatrixMut<T> dst, T val) noexcept
    {
        const std::size_t n_rows = dst.rows();
        const std::size_t n_cols = dst.cols();
        for (std::size_t col = 0U; col < n_cols; ++col)
        {
            std::fill_n(&dst(0U, col), n_rows, val);
        }
    }

}  // namespace cxxgpr::detail
