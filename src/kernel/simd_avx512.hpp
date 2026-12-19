// SPDX-License-Identifier: Apache-2.0
/// @file simd_avx512.hpp
/// @brief 実行時 CPUID+XGETBV ディスパッチ向けの隔離された x86-64 AVX-512 カーネル宣言。
/// @details MSVC リンカの COMDAT 折り畳みにより EVEX 命令がベースライン AVX2 呼び出し元へ混入するのを防ぐため、
/// 本ヘッダおよび対応翻訳単位は標準ライブラリテンプレートやインライン関数を一切インスタンス化しない。
#pragma once

#include <cstddef>

/// @brief 実行時ディスパッチされる隔離 AVX-512 スライスプリミティブ群。
namespace cxxgpr::detail::avx512
{

#if defined(_M_X64) || defined(__x86_64__)

    /// @brief AVX-512 で `dst[k] = src[k] * weight` を binary64 スライスに適用する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void scale_set_slice_f64(double* dst, const double* src, double weight, std::size_t len) noexcept;

    /// @brief AVX-512 で `dst[k] = src[k] * weight` を binary32 スライスに適用する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void scale_set_slice_f32(float* dst, const float* src, float weight, std::size_t len) noexcept;

    /// @brief AVX-512 で `dst[k] += src[k] * weight` を binary64 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void axpy_slice_f64(double* dst, const double* src, double weight, std::size_t len) noexcept;

    /// @brief AVX-512 で `dst[k] += src[k] * weight` を binary32 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] src 入力スライスバッファ。
    /// @param[in] weight スカラー乗数。
    /// @param[in] len 要素数。
    void axpy_slice_f32(float* dst, const float* src, float weight, std::size_t len) noexcept;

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
    ) noexcept;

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
    ) noexcept;

    /// @brief AVX-512 で `dst[k] = static_cast<double>(src[k]) * weight` を評価する。
    /// @param[out] dst binary64 出力先スライスバッファ。
    /// @param[in] src binary32 入力スライスバッファ。
    /// @param[in] weight binary64 スカラー乗数。
    /// @param[in] len 要素数。
    void scale_set_f32_to_f64_slice(double* dst, const float* src, double weight, std::size_t len) noexcept;

    /// @brief AVX-512 で `dst[k] += static_cast<double>(src[k]) * weight` を累積する。
    /// @param[in,out] dst binary64 累積先スライスバッファ。
    /// @param[in] src binary32 入力スライスバッファ。
    /// @param[in] weight binary64 スカラー乗数。
    /// @param[in] len 要素数。
    void axpy_f32_to_f64_slice(double* dst, const float* src, double weight, std::size_t len) noexcept;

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
    ) noexcept;

    /// @brief AVX-512 で `dst[k] = (x[k] - x_ref)^2 * inv_ell2` を binary64 スライスに代入する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void set_scaled_sq_diff_slice_f64(
        double* dst, const double* x, double x_ref, double inv_ell2, std::size_t len
    ) noexcept;

    /// @brief AVX-512 で `dst[k] = (x[k] - x_ref)^2 * inv_ell2` を binary32 スライスに代入する。
    /// @param[out] dst 出力先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void set_scaled_sq_diff_slice_f32(
        float* dst, const float* x, float x_ref, float inv_ell2, std::size_t len
    ) noexcept;

    /// @brief AVX-512 で `dst[k] += (x[k] - x_ref)^2 * inv_ell2` を binary64 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void add_scaled_sq_diff_slice_f64(
        double* dst, const double* x, double x_ref, double inv_ell2, std::size_t len
    ) noexcept;

    /// @brief AVX-512 で `dst[k] += (x[k] - x_ref)^2 * inv_ell2` を binary32 スライスに累積する。
    /// @param[in,out] dst 累積先スライスバッファ。
    /// @param[in] x 入力座標スライス。
    /// @param[in] x_ref 基準スカラー座標。
    /// @param[in] inv_ell2 スカラー重み。
    /// @param[in] len 要素数。
    void add_scaled_sq_diff_slice_f32(
        float* dst, const float* x, float x_ref, float inv_ell2, std::size_t len
    ) noexcept;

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
    ) noexcept;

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
    ) noexcept;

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
    ) noexcept;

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
    ) noexcept;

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
    ) noexcept;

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
    ) noexcept;

    /// @brief AVX-512 で `dst[k] = exp(neg_scale * max(src[k], 0))` を binary64 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_scale 非正のスカラー乗数。
    void exp_scaled_nonpos_f64(const double* src, double* dst, std::size_t len, double neg_scale) noexcept;

    /// @brief AVX-512 で `dst[k] = exp(neg_scale * max(src[k], 0))` を binary32 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_scale 非正のスカラー乗数。
    void exp_scaled_nonpos_f32(const float* src, float* dst, std::size_t len, float neg_scale) noexcept;

    /// @brief AVX-512 で Matern 動径関数を binary64 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] scale_sq スケール係数 `2 * nu / ell^2` または `2 * nu`。
    /// @param[in] nu_code Matern 次数コード（`0 = 1/2`, `1 = 3/2`, `2 = 5/2`）。
    void matern_s2_f64(const double* src, double* dst, std::size_t len, double scale_sq, int nu_code) noexcept;

    /// @brief AVX-512 で Matern 動径関数を binary32 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] scale_sq スケール係数 `2 * nu / ell^2` または `2 * nu`。
    /// @param[in] nu_code Matern 次数コード（`0 = 1/2`, `1 = 3/2`, `2 = 5/2`）。
    void matern_s2_f32(const float* src, float* dst, std::size_t len, float scale_sq, int nu_code) noexcept;

    /// @brief AVX-512 で Rational Quadratic `(1 + max(src, 0) * w_scale)^(-alpha)` を binary64 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] w_scale `w = d^2 * w_scale` の正の乗数。
    /// @param[in] alpha 形状パラメータ `alpha > 0`。
    void rq_s2_f64(const double* src, double* dst, std::size_t len, double w_scale, double alpha) noexcept;

    /// @brief AVX-512 で Rational Quadratic `(1 + max(src, 0) * w_scale)^(-alpha)` を binary32 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] w_scale `w = d^2 * w_scale` の正の乗数。
    /// @param[in] alpha 形状パラメータ `alpha > 0`。
    void rq_s2_f32(const float* src, float* dst, std::size_t len, float w_scale, float alpha) noexcept;

    /// @brief AVX-512 で Periodic `exp(neg_two_inv_ell2 * sin^2(pi * sqrt(max(src, 0)) / period))` を binary64
    /// 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_two_inv_ell2 `-2 / ell^2`。
    /// @param[in] inv_period `1 / period`。
    /// @return SIMD で処理完了した先頭要素数（巨大距離フォールバック時はスカラー継続位置を返す）。
    [[nodiscard]] std::size_t periodic_d2_prefix_f64(
        const double* src, double* dst, std::size_t len, double neg_two_inv_ell2, double inv_period
    ) noexcept;

    /// @brief AVX-512 で Periodic `exp(neg_two_inv_ell2 * sin^2(pi * sqrt(max(src, 0)) / period))` を binary32
    /// 単一パス評価する。
    /// @param[in] src 入力バッファ（`dst` とのエイリアス可）。
    /// @param[out] dst 出力バッファ。
    /// @param[in] len 要素数。
    /// @param[in] neg_two_inv_ell2 `-2 / ell^2`。
    /// @param[in] inv_period `1 / period`。
    /// @return SIMD で処理完了した先頭要素数（巨大距離フォールバック時はスカラー継続位置を返す）。
    [[nodiscard]] std::size_t periodic_d2_prefix_f32(
        const float* src, float* dst, std::size_t len, float neg_two_inv_ell2, float inv_period
    ) noexcept;

#endif

}  // namespace cxxgpr::detail::avx512
