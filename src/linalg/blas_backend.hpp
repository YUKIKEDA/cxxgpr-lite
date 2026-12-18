// SPDX-License-Identifier: Apache-2.0
/// @file blas_backend.hpp
/// @brief サードパーティ製 BLAS/MKL ヘッダをコードベースから隔離する内部 CBLAS/LAPACKE ファサード。
/// @details blas_backend.cpp で Intel oneMKL に対して実装されるゼロアロケーション線形代数ラッパーと、
/// 決定的な昇格内積ヘルパーを宣言する。

#pragma once

#include <concepts>
#include <cstddef>

/// @brief 公開ヘッダから隔離された内部 CBLAS/LAPACKE 実装詳細。
namespace cxxgpr::detail
{

    /// @brief 列優先 double 行列に対して C = alpha * op(A) * op(B) + beta * C を計算する。
    /// @param[in] trans_a 行列 A の転置フラグ。
    /// @param[in] trans_b 行列 B の転置フラグ。
    /// @param[in] m op(A) および C の行数。
    /// @param[in] n op(B) および C の列数。
    /// @param[in] k 内側縮約次元。
    /// @param[in] alpha op(A) * op(B) のスカラー乗数。
    /// @param[in] a 列優先行列 A へのポインタ。
    /// @param[in] lda A のリーディング次元。
    /// @param[in] b 列優先行列 B へのポインタ。
    /// @param[in] ldb B のリーディング次元。
    /// @param[in] beta C のスカラー乗数。
    /// @param[in,out] c 列優先出力行列 C へのポインタ。
    /// @param[in] ldc C のリーディング次元。
    void blas_gemm(
        bool trans_a,
        bool trans_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        double alpha,
        const double* a,
        std::size_t lda,
        const double* b,
        std::size_t ldb,
        double beta,
        double* c,
        std::size_t ldc
    ) noexcept;

    /// @brief `blas_gemm` の単精度オーバーロード。
    /// @param[in] trans_a 行列 A の転置フラグ。
    /// @param[in] trans_b 行列 B の転置フラグ。
    /// @param[in] m op(A) および C の行数。
    /// @param[in] n op(B) および C の列数。
    /// @param[in] k 内側縮約次元。
    /// @param[in] alpha op(A) * op(B) のスカラー乗数。
    /// @param[in] a 列優先行列 A へのポインタ。
    /// @param[in] lda A のリーディング次元。
    /// @param[in] b 列優先行列 B へのポインタ。
    /// @param[in] ldb B のリーディング次元。
    /// @param[in] beta C のスカラー乗数。
    /// @param[in,out] c 列優先出力行列 C へのポインタ。
    /// @param[in] ldc C のリーディング次元。
    void blas_gemm(
        bool trans_a,
        bool trans_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        float alpha,
        const float* a,
        std::size_t lda,
        const float* b,
        std::size_t ldb,
        float beta,
        float* c,
        std::size_t ldc
    ) noexcept;

    /// @brief 下三角行列 L に対し、インプレースで B <- op(L)^{-1} B または B <- B op(L)^{-T} を解く。
    /// @param[in] right_side true のとき X * op(L) = alpha * B、false のとき op(L) * X = alpha * B を解く。
    /// @param[in] trans_a 三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 求解前に B に掛けるスカラー乗数。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] b 解で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trsm_lower(
        bool right_side,
        bool trans_a,
        bool unit_diag,
        std::size_t m,
        std::size_t n,
        double alpha,
        const double* a,
        std::size_t lda,
        double* b,
        std::size_t ldb
    ) noexcept;

    /// @brief `blas_trsm_lower` の単精度オーバーロード。
    /// @param[in] right_side true のとき X * op(L) = alpha * B、false のとき op(L) * X = alpha * B を解く。
    /// @param[in] trans_a 三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 求解前に B に掛けるスカラー乗数。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] b 解で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trsm_lower(
        bool right_side,
        bool trans_a,
        bool unit_diag,
        std::size_t m,
        std::size_t n,
        float alpha,
        const float* a,
        std::size_t lda,
        float* b,
        std::size_t ldb
    ) noexcept;

    /// @brief 下三角行列 L と連続ベクトル x に対し、インプレースで x <- op(L)^{-1} x を解く。
    /// @param[in] trans_a 下三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_lower(
        bool trans_a, bool unit_diag, std::size_t n, const double* a, std::size_t lda, double* x
    ) noexcept;

    /// @brief `blas_trsv_lower` の単精度オーバーロード。
    /// @param[in] trans_a 下三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_lower(
        bool trans_a, bool unit_diag, std::size_t n, const float* a, std::size_t lda, float* x
    ) noexcept;

    /// @brief 上三角行列 U に対し、インプレースで B <- op(U)^{-1} B または B <- B op(U)^{-T} を解く。
    /// @param[in] right_side true のとき X * op(U) = alpha * B、false のとき op(U) * X = alpha * B を解く。
    /// @param[in] trans_a 三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 求解前に B に掛けるスカラー乗数。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] b 解で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trsm_upper(
        bool right_side,
        bool trans_a,
        bool unit_diag,
        std::size_t m,
        std::size_t n,
        double alpha,
        const double* a,
        std::size_t lda,
        double* b,
        std::size_t ldb
    ) noexcept;

    /// @brief `blas_trsm_upper` の単精度オーバーロード。
    /// @param[in] right_side true のとき X * op(U) = alpha * B、false のとき op(U) * X = alpha * B を解く。
    /// @param[in] trans_a 三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 求解前に B に掛けるスカラー乗数。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] b 解で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trsm_upper(
        bool right_side,
        bool trans_a,
        bool unit_diag,
        std::size_t m,
        std::size_t n,
        float alpha,
        const float* a,
        std::size_t lda,
        float* b,
        std::size_t ldb
    ) noexcept;

    /// @brief 上三角行列 U と連続ベクトル x に対し、インプレースで x <- op(U)^{-1} x を解く。
    /// @param[in] trans_a 上三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_upper(
        bool trans_a, bool unit_diag, std::size_t n, const double* a, std::size_t lda, double* x
    ) noexcept;

    /// @brief `blas_trsv_upper` の単精度オーバーロード。
    /// @param[in] trans_a 上三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_upper(
        bool trans_a, bool unit_diag, std::size_t n, const float* a, std::size_t lda, float* x
    ) noexcept;

    /// @brief 列優先行列 A に対して y = alpha * op(A) * x + beta * y を計算する。
    /// @param[in] trans_a 行列 A の転置フラグ。
    /// @param[in] m 行列 A の行数。
    /// @param[in] n 行列 A の列数。
    /// @param[in] alpha op(A) * x のスカラー乗数。
    /// @param[in] a 列優先行列 A。
    /// @param[in] lda A のリーディング次元。
    /// @param[in] x 連続入力ベクトル。
    /// @param[in] beta y のスカラー乗数。
    /// @param[in,out] y 連続出力ベクトル。
    void blas_gemv(
        bool trans_a,
        std::size_t m,
        std::size_t n,
        double alpha,
        const double* a,
        std::size_t lda,
        const double* x,
        double beta,
        double* y
    ) noexcept;

    /// @brief `blas_gemv` の単精度オーバーロード。
    /// @param[in] trans_a 行列 A の転置フラグ。
    /// @param[in] m 行列 A の行数。
    /// @param[in] n 行列 A の列数。
    /// @param[in] alpha op(A) * x のスカラー乗数。
    /// @param[in] a 列優先行列 A。
    /// @param[in] lda A のリーディング次元。
    /// @param[in] x 連続入力ベクトル。
    /// @param[in] beta y のスカラー乗数。
    /// @param[in,out] y 連続出力ベクトル。
    void blas_gemv(
        bool trans_a,
        std::size_t m,
        std::size_t n,
        float alpha,
        const float* a,
        std::size_t lda,
        const float* x,
        float beta,
        float* y
    ) noexcept;

    /// @brief 列優先下三角 Rectangular Full Packed コレスキー因子の逆行列 `L <- L^{-1}` をインプレースで計算する。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf normal 下三角 RFP 配置の長さ `n * (n + 1) / 2` の連続バッファ。
    /// `L^{-1}` で上書きされる。
    /// @return 成功時は true、いずれかのサブブロック逆行列計算が失敗またはサイズがバックエンド整数上限を超過した場合は
    /// false。
    [[nodiscard]] bool blas_rfp_invert_in_place(std::size_t n, double* arf) noexcept;

    /// @brief `blas_rfp_invert_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf normal 下三角 RFP 配置の長さ `n * (n + 1) / 2` の連続バッファ。
    /// `L^{-1}` で上書きされる。
    /// @return 成功時は true、いずれかのサブブロック逆行列計算が失敗またはサイズがバックエンド整数上限を超過した場合は
    /// false。
    [[nodiscard]] bool blas_rfp_invert_in_place(std::size_t n, float* arf) noexcept;

    /// @brief normal 下三角 RFP コレスキー分解 `A = L L^T` をインプレースで計算する。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf normal 下三角 RFP 配置の長さ `n * (n + 1) / 2` の連続バッファ。
    /// `L` で上書きされる。
    /// @return 成功時は 0、非 SPD 時は 1 始まりの失敗ピボット列インデックス、引数/バックエンドオーバーフロー時は
    /// `std::numeric_limits<std::size_t>::max()`。
    [[nodiscard]] std::size_t blas_rfp_cholesky_in_place(std::size_t n, double* arf) noexcept;

    /// @brief `blas_rfp_cholesky_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf normal 下三角 RFP 配置の長さ `n * (n + 1) / 2` の連続バッファ。
    /// `L` で上書きされる。
    /// @return 成功時は 0、非 SPD 時は 1 始まりの失敗ピボット列インデックス、引数/バックエンドオーバーフロー時は
    /// `std::numeric_limits<std::size_t>::max()`。
    [[nodiscard]] std::size_t blas_rfp_cholesky_in_place(std::size_t n, float* arf) noexcept;

    /// @brief normal 下三角 RFP コレスキー因子 `L` を用いて `(L * L^T) * X = B` をインプレース求解する。
    /// @param[in] n 行列次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解 `X` で上書きされる列優先右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    /// @return 成功時は true、引数不正またはサイズ超過時は false。
    [[nodiscard]] bool blas_rfp_solve_llt_in_place(
        std::size_t n, std::size_t nrhs, const double* arf, double* b, std::size_t ldb
    ) noexcept;

    /// @brief `blas_rfp_solve_llt_in_place` の単精度オーバーロード。
    /// @param[in] n 行列次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解 `X` で上書きされる列優先右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    /// @return 成功時は true、引数不正またはサイズ超過時は false。
    [[nodiscard]] bool blas_rfp_solve_llt_in_place(
        std::size_t n, std::size_t nrhs, const float* arf, float* b, std::size_t ldb
    ) noexcept;

    /// @brief normal 下三角 RFP コレスキー因子 `L` を用いて前進代入 `L * X = B` をインプレース求解する。
    /// @param[in] n 行列次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解 `X` で上書きされる列優先右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    void blas_rfp_solve_lower_in_place(
        std::size_t n, std::size_t nrhs, const double* arf, double* b, std::size_t ldb
    ) noexcept;

    /// @brief `blas_rfp_solve_lower_in_place` の単精度オーバーロード。
    /// @param[in] n 行列次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解 `X` で上書きされる列優先右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    void blas_rfp_solve_lower_in_place(
        std::size_t n, std::size_t nrhs, const float* arf, float* b, std::size_t ldb
    ) noexcept;

    /// @brief 列優先下三角対称行列に対する `y = alpha * A * x + beta * y` を計算する。
    /// @param[in] n 対称行列 `A` の次数。
    /// @param[in] alpha スカラー乗数。
    /// @param[in] a 下三角を参照する対称行列ポインタ。
    /// @param[in] lda `a` のリーディング次元。
    /// @param[in] x 入力ベクトル（長さ `n`）。
    /// @param[in] beta 出力ベクトルの既存値乗数。
    /// @param[in,out] y 出力ベクトル（長さ `n`）。
    void blas_symv_lower(
        std::size_t n, double alpha, const double* a, std::size_t lda, const double* x, double beta, double* y
    ) noexcept;

    /// @brief 列優先上三角対称行列に対する `y = alpha * A * x + beta * y` を計算する。
    /// @param[in] n 対称行列 `A` の次数。
    /// @param[in] alpha スカラー乗数。
    /// @param[in] a 上三角を参照する対称行列ポインタ。
    /// @param[in] lda `a` のリーディング次元。
    /// @param[in] x 入力ベクトル（長さ `n`）。
    /// @param[in] beta 出力ベクトルの既存値乗数。
    /// @param[in,out] y 出力ベクトル（長さ `n`）。
    void blas_symv_upper(
        std::size_t n, double alpha, const double* a, std::size_t lda, const double* x, double beta, double* y
    ) noexcept;

    /// @brief 内積 sum_k static_cast<Accum>(a[k]) * static_cast<Accum>(b[k]) を累積計算する。
    /// @details OpenMP リージョン内で安全であり、固定インデックス順によりスレッド数に依存せずビット決定的。
    /// @tparam Accum 累積スカラー型。
    /// @tparam A 第 1 入力要素型。
    /// @tparam B 第 2 入力要素型。
    /// @param[in] a 第 1 連続入力配列へのポインタ。
    /// @param[in] b 第 2 連続入力配列へのポインタ。
    /// @param[in] len 両配列の要素数。
    /// @return `Accum` 型で累積された内積。
    template <typename Accum, typename A, typename B>
    [[nodiscard]] inline Accum dot_accum(const A* a, const B* b, std::size_t len) noexcept
    {
        Accum sum0{0};
        Accum sum1{0};
        Accum sum2{0};
        Accum sum3{0};
        std::size_t k = 0U;
        for (; k + 4U <= len; k += 4U)
        {
            sum0 += static_cast<Accum>(a[k]) * static_cast<Accum>(b[k]);
            sum1 += static_cast<Accum>(a[k + 1U]) * static_cast<Accum>(b[k + 1U]);
            sum2 += static_cast<Accum>(a[k + 2U]) * static_cast<Accum>(b[k + 2U]);
            sum3 += static_cast<Accum>(a[k + 3U]) * static_cast<Accum>(b[k + 3U]);
        }
        Accum tail{0};
        for (; k < len; ++k)
        {
            tail += static_cast<Accum>(a[k]) * static_cast<Accum>(b[k]);
        }
        return (sum0 + sum1) + (sum2 + sum3) + tail;
    }

    /// @brief 同一スカラー型の要素に対して倍精度で内積を累積計算する。
    /// @tparam T 格納要素型。
    /// @param[in] a 第 1 連続入力配列へのポインタ。
    /// @param[in] b 第 2 連続入力配列へのポインタ。
    /// @param[in] len 両配列の要素数。
    /// @return 倍精度内積。
    template <typename T> [[nodiscard]] inline double dot_promoted_f64(const T* a, const T* b, std::size_t len) noexcept
    {
        return dot_accum<double>(a, b, len);
    }

}  // namespace cxxgpr::detail
