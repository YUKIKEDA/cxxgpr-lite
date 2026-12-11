// SPDX-License-Identifier: Apache-2.0
/// @file blas_backend.cpp
/// @brief Intel oneMKL をバックエンドとする内部線形代数ラッパーの実装。

#include "linalg/blas_backend.hpp"

#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/parallel.hpp"


#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>

#ifdef _OPENMP
#    include <omp.h>
#endif
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#    include <pmmintrin.h>
#    include <xmmintrin.h>
#endif

#    include <mkl.h>
#    include <mkl_cblas.h>
#    include <mkl_lapacke.h>
#    include <mkl_service.h>


namespace cxxgpr::detail
{

    namespace
    {

        /// @brief Intel oneMKL の CBLAS シグネチャに一致するベンダー BLAS 整数型。
        using BlasInt = MKL_INT;

        /// @brief 単精度 RFP コレスキー分解中の非正規化数 (subnormal) ペナルティを防ぐスコープガード。
        /// @details x86_64 環境で MXCSR の FTZ/DAZ ビットを一時的に有効化し、スコープ終了時に全スレッドの
        /// MXCSR を元の状態へ厳密に復元する。倍精度経路には適用しない。
        class ScopedFloatFtzDaz
        {
        public:
            explicit ScopedFloatFtzDaz(std::size_t n) noexcept
            {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
                constexpr unsigned int k_ftz_daz = 0x8040U;
#    ifdef _OPENMP
                if (n >= 128U && !omp_in_parallel())
                {
                    const int max_t = omp_get_max_threads();
                    if (max_t > 1 && static_cast<std::size_t>(max_t) <= saved_omp_.size())
                    {
                        multi_thread_ = true;
                        num_threads_ = max_t;
#        pragma omp parallel num_threads(max_t)
                        {
                            const int tid = omp_get_thread_num();
                            const unsigned int csr = _mm_getcsr();
                            saved_omp_[static_cast<std::size_t>(tid)] = csr;
                            if ((csr & k_ftz_daz) != k_ftz_daz)
                            {
                                _mm_setcsr(csr | k_ftz_daz);
                            }
                        }
                        return;
                    }
                }
#    else
                (void)n;
#    endif
                saved_single_ = _mm_getcsr();
                if ((saved_single_ & k_ftz_daz) != k_ftz_daz)
                {
                    changed_single_ = true;
                    _mm_setcsr(saved_single_ | k_ftz_daz);
                }
#else
                (void)n;
#endif
            }

            ~ScopedFloatFtzDaz() noexcept
            {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#    ifdef _OPENMP
                if (multi_thread_)
                {
                    const int max_t = num_threads_;
#        pragma omp parallel num_threads(max_t)
                    {
                        const int tid = omp_get_thread_num();
                        _mm_setcsr(saved_omp_[static_cast<std::size_t>(tid)]);
                    }
                    return;
                }
#    endif
                if (changed_single_)
                {
                    _mm_setcsr(saved_single_);
                }
#endif
            }

            ScopedFloatFtzDaz(const ScopedFloatFtzDaz&) = delete;
            ScopedFloatFtzDaz& operator=(const ScopedFloatFtzDaz&) = delete;

        private:
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#    ifdef _OPENMP
            std::array<unsigned int, 128U> saved_omp_{};
            int num_threads_{0};
            bool multi_thread_{false};
#    endif
            unsigned int saved_single_{0U};
            bool changed_single_{false};
#endif
        };

        /// @brief 小規模行列向けのスレッドローカル MKL スレッド数リミッタ (スコープガード)。
        /// @details 外側の OpenMP リージョンや兄弟スレッドには影響を与えず、小規模な BLAS/LAPACK 呼び出しでの
        /// libiomp5md ワーカ同期オーバーヘッドを防ぐ。
        class MklLocalThreadsGuard
        {
        public:
            /// @brief ガードを構築し、オプションでスレッドローカルな MKL 実行を 1 スレッドに強制する。
            /// @param[in] force_single 呼び出し元スレッドの MKL 呼び出しを 1 スレッドに制限する場合に true。
            explicit MklLocalThreadsGuard(bool force_single) noexcept :
                active_(force_single),
                prev_(force_single ? mkl_set_num_threads_local(1) : 0)
            {
            }

            /// @brief スコープ終了時に以前のスレッドローカル MKL スレッド設定を復元する。
            ~MklLocalThreadsGuard() noexcept
            {
                if (active_)
                {
                    (void)mkl_set_num_threads_local(prev_);
                }
            }

            /// @brief スレッドローカル MKL ガードインスタンスのコピー構築は禁止されている。
            MklLocalThreadsGuard(const MklLocalThreadsGuard&) = delete;
            /// @brief スレッドローカル MKL ガードインスタンスのコピー代入は禁止されている。
            /// @return 削除されたコピー代入参照。
            MklLocalThreadsGuard& operator=(const MklLocalThreadsGuard&) = delete;

        private:
            /// @brief エントリ時にスレッドローカル MKL スレッド数を上書きした場合に true。
            bool active_{false};
            /// @brief デストラクタで復元される保存済みスレッドローカル MKL スレッド数。
            int prev_{0};
        };

        /// @brief 行列サイズが `lapack_int` に安全に収まる場合に true を返す。
        /// @param[in] value 非負の行列次元またはストライド。
        /// @return `value <= std::numeric_limits<lapack_int>::max()` の場合に true。
        [[nodiscard]] bool fits_lapack_int(std::size_t value) noexcept
        {
            return value <= static_cast<std::size_t>(std::numeric_limits<lapack_int>::max());
        }





    }  // namespace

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
        const bool trans_a,
        const bool trans_b,
        const std::size_t m,
        const std::size_t n,
        const std::size_t k,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const b,
        const std::size_t ldb,
        const double beta,
        double* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        if (k == 0U)
        {
            if (beta == 0.0)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    std::fill_n(c + (col * ldc), m, 0.0);
                }
            }
            else if (beta != 1.0)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    double* const col_ptr = c + (col * ldc);
                    for (std::size_t row = 0U; row < m; ++row)
                    {
                        col_ptr[row] *= beta;
                    }
                }
            }
            return;
        }
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && k <= 256U);
        cblas_dgemm(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
            static_cast<BlasInt>(m), static_cast<BlasInt>(n), static_cast<BlasInt>(k), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb), beta, c, static_cast<BlasInt>(ldc)
        );
    }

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
        const bool trans_a,
        const bool trans_b,
        const std::size_t m,
        const std::size_t n,
        const std::size_t k,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float* const b,
        const std::size_t ldb,
        const float beta,
        float* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        if (k == 0U)
        {
            if (beta == 0.0F)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    std::fill_n(c + (col * ldc), m, 0.0F);
                }
            }
            else if (beta != 1.0F)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    float* const col_ptr = c + (col * ldc);
                    for (std::size_t row = 0U; row < m; ++row)
                    {
                        col_ptr[row] *= beta;
                    }
                }
            }
            return;
        }
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && k <= 256U);
        cblas_sgemm(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
            static_cast<BlasInt>(m), static_cast<BlasInt>(n), static_cast<BlasInt>(k), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb), beta, c, static_cast<BlasInt>(ldc)
        );
    }







    /// @brief double 下三角行列 L に対し、インプレースで B <- op(L)^{-1} B または B <- B op(L)^{-T} を解く。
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
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_dtrsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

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
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_strsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

    /// @brief double 下三角行列 L と連続ベクトル x に対し、インプレースで x <- op(L)^{-1} x を解く。
    /// @param[in] trans_a 下三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_lower(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const double* const a,
        const std::size_t lda,
        double* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
        cblas_dtrsv(
            CblasColMajor, CblasLower, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
    }

    /// @brief `blas_trsv_lower` の単精度オーバーロード。
    /// @param[in] trans_a 下三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_lower(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const float* const a,
        const std::size_t lda,
        float* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
        cblas_strsv(
            CblasColMajor, CblasLower, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
    }

    /// @brief 列優先 double 行列 A に対して y = alpha * op(A) * x + beta * y を計算する。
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
        const bool trans_a,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const x,
        const double beta,
        double* const y
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(
            (m <= 512U && n <= 512U) || (m <= (262144U / std::max<std::size_t>(1U, n)))
        );
        cblas_dgemv(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha,
            a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
    }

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
        const bool trans_a,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float* const x,
        const float beta,
        float* const y
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(
            (m <= 512U && n <= 512U) || (m <= (262144U / std::max<std::size_t>(1U, n)))
        );
        cblas_sgemv(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha,
            a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
    }



    /// @brief 上三角を保持したまま、密な double 下三角コレスキー分解 A = L L^T を計算する。
    /// @param[in] n 対称行列 A の次数。
    /// @param[in,out] a 下三角が L で上書きされる列優先対称行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は 0、非 SPD 失敗時は 1 始まりの失敗ピボットインデックス、
    /// バックエンド引数/サイズエラー時は std::numeric_limits<std::size_t>::max()。
    std::size_t blas_cholesky_lower(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info =
            LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
    }

    /// @brief `blas_cholesky_lower` の単精度オーバーロード。
    /// @param[in] n 対称行列 A の次数。
    /// @param[in,out] a 下三角が L で上書きされる列優先対称行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は 0、非 SPD 失敗時は 1 始まりの失敗ピボットインデックス、
    /// バックエンド引数/サイズエラー時は std::numeric_limits<std::size_t>::max()。
    std::size_t blas_cholesky_lower(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n < 192U || (n <= 256U && linalg::openmp_max_threads() <= 1U));
        const lapack_int info =
            LAPACKE_spotrf(LAPACK_COL_MAJOR, 'L', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
    }






    /// @brief 列優先 double 行列に対して上三角 C = alpha * op(A) * op(A)^T + beta * C を更新する。
    /// @param[in] trans_a true のとき A^T * A、false のとき A * A^T を使用する。
    /// @param[in] n 対称行列 C の次数。
    /// @param[in] k ランク k 更新で和を取る列数 (転置時は行数)。
    /// @param[in] alpha ランク k 項のスカラー乗数。
    /// @param[in] a 因子行列 A へのポインタ。
    /// @param[in] lda A のリーディング次元。
    /// @param[in] beta C の既存要素に対するスカラー乗数。
    /// @param[in,out] c 上三角のみが更新される対称行列 C へのポインタ。
    /// @param[in] ldc C のリーディング次元。
    void blas_syrk_upper(
        const bool trans_a,
        const std::size_t n,
        const std::size_t k,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double beta,
        double* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U && k <= 256U);
        cblas_dsyrk(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(n),
            static_cast<BlasInt>(k), alpha, a, static_cast<BlasInt>(lda), beta, c, static_cast<BlasInt>(ldc)
        );
    }

    /// @brief `blas_syrk_upper` の単精度オーバーロード。
    /// @param[in] trans_a true のとき A^T * A、false のとき A * A^T を使用する。
    /// @param[in] n 対称行列 C の次数。
    /// @param[in] k ランク k 更新で和を取る列数 (転置時は行数)。
    /// @param[in] alpha ランク k 項のスカラー乗数。
    /// @param[in] a 因子行列 A へのポインタ。
    /// @param[in] lda A のリーディング次元。
    /// @param[in] beta C の既存要素に対するスカラー乗数。
    /// @param[in,out] c 上三角のみが更新される対称行列 C へのポインタ。
    /// @param[in] ldc C のリーディング次元。
    void blas_syrk_upper(
        const bool trans_a,
        const std::size_t n,
        const std::size_t k,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        const float beta,
        float* const c,
        const std::size_t ldc
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U && k <= 256U);
        cblas_ssyrk(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(n),
            static_cast<BlasInt>(k), alpha, a, static_cast<BlasInt>(lda), beta, c, static_cast<BlasInt>(ldc)
        );
    }



    /// @brief double 上三角行列 U に対し、インプレースで B <- op(U)^{-1} B または B <- B op(U)^{-T} を解く。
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
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_dtrsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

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
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_strsm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

    /// @brief double 上三角行列 U と連続ベクトル x に対し、インプレースで x <- op(U)^{-1} x を解く。
    /// @param[in] trans_a 上三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_upper(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const double* const a,
        const std::size_t lda,
        double* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
        cblas_dtrsv(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
    }

    /// @brief `blas_trsv_upper` の単精度オーバーロード。
    /// @param[in] trans_a 上三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列次数およびベクトル長。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] x 三角求解結果で上書きされる連続ベクトル。
    void blas_trsv_upper(
        const bool trans_a,
        const bool unit_diag,
        const std::size_t n,
        const float* const a,
        const std::size_t lda,
        float* const x
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 512U);
        cblas_strsv(
            CblasColMajor, CblasUpper, trans_a ? CblasTrans : CblasNoTrans, unit_diag ? CblasUnit : CblasNonUnit,
            static_cast<BlasInt>(n), a, static_cast<BlasInt>(lda), x, 1
        );
    }

    /// @brief double 下三角行列 L に対し、インプレースで B <- alpha * op(L) * B または alpha * B * op(L) を乗算する。
    /// @param[in] right_side true のとき alpha * B * op(L)、false のとき alpha * op(L) * B を計算する。
    /// @param[in] trans_a 下三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 積に掛けるスカラー乗数。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] b 積で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trmm_lower(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_dtrmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

    /// @brief `blas_trmm_lower` の単精度オーバーロード。
    /// @param[in] right_side true のとき alpha * B * op(L)、false のとき alpha * op(L) * B を計算する。
    /// @param[in] trans_a 下三角行列 L の転置フラグ。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 積に掛けるスカラー乗数。
    /// @param[in] a 列優先下三角行列 L へのポインタ。
    /// @param[in] lda L のリーディング次元。
    /// @param[in,out] b 積で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trmm_lower(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_strmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasLower, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

    /// @brief double 上三角行列 U に対し、インプレースで B <- alpha * op(U) * B または alpha * B * op(U) を乗算する。
    /// @param[in] right_side true のとき alpha * B * op(U)、false のとき alpha * op(U) * B を計算する。
    /// @param[in] trans_a 上三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 積に掛けるスカラー乗数。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] b 積で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trmm_upper(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        double* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_dtrmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

    /// @brief `blas_trmm_upper` の単精度オーバーロード。
    /// @param[in] right_side true のとき alpha * B * op(U)、false のとき alpha * op(U) * B を計算する。
    /// @param[in] trans_a 上三角行列 U の転置フラグ。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] m B の行数。
    /// @param[in] n B の列数。
    /// @param[in] alpha 積に掛けるスカラー乗数。
    /// @param[in] a 列優先上三角行列 U へのポインタ。
    /// @param[in] lda U のリーディング次元。
    /// @param[in,out] b 積で上書きされる列優先行列 B。
    /// @param[in] ldb B のリーディング次元。
    void blas_trmm_upper(
        const bool right_side,
        const bool trans_a,
        const bool unit_diag,
        const std::size_t m,
        const std::size_t n,
        const float alpha,
        const float* const a,
        const std::size_t lda,
        float* const b,
        const std::size_t ldb
    ) noexcept
    {
        if (m == 0U || n == 0U)
        {
            return;
        }
        const std::size_t dim_a = right_side ? n : m;
        const MklLocalThreadsGuard mkl_guard(m <= 256U && n <= 256U && dim_a <= 256U);
        cblas_strmm(
            CblasColMajor, right_side ? CblasRight : CblasLeft, CblasUpper, trans_a ? CblasTrans : CblasNoTrans,
            unit_diag ? CblasUnit : CblasNonUnit, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha, a,
            static_cast<BlasInt>(lda), b, static_cast<BlasInt>(ldb)
        );
    }

    /// @brief 下三角を保持したまま、密な double 上三角コレスキー分解 A = U^T U を計算する。
    /// @param[in] n 対称行列 A の次数。
    /// @param[in,out] a 上三角が U で上書きされる列優先対称行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は 0、非 SPD 失敗時は 1 始まりの失敗ピボットインデックス、
    /// バックエンド引数/サイズエラー時は std::numeric_limits<std::size_t>::max()。
    std::size_t blas_cholesky_upper(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info =
            LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
    }

    /// @brief `blas_cholesky_upper` の単精度オーバーロード。
    /// @param[in] n 対称行列 A の次数。
    /// @param[in,out] a 上三角が U で上書きされる列優先対称行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は 0、非 SPD 失敗時は 1 始まりの失敗ピボットインデックス、
    /// バックエンド引数/サイズエラー時は std::numeric_limits<std::size_t>::max()。
    std::size_t blas_cholesky_upper(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info =
            LAPACKE_spotrf(LAPACK_COL_MAJOR, 'U', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda));
        if (info != 0)
        {
            return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
        }
        return 0U;
    }

    /// @brief 列優先 double 下三角行列の逆行列 L <- L^{-1} をインプレースで計算する。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列の次数。
    /// @param[in,out] a 下三角逆行列で上書きされる下三角行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は true、特異またはバックエンドサイズがオーバーフローした場合は false。
    bool blas_trtri_lower(const bool unit_diag, const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_dtrtri(
            LAPACK_COL_MAJOR, 'L', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
    }

    /// @brief `blas_trtri_lower` の単精度オーバーロード。
    /// @param[in] unit_diag L の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列の次数。
    /// @param[in,out] a 下三角逆行列で上書きされる下三角行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は true、特異またはバックエンドサイズがオーバーフローした場合は false。
    bool blas_trtri_lower(const bool unit_diag, const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_strtri(
            LAPACK_COL_MAJOR, 'L', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
    }

    /// @brief 列優先 double 上三角行列の逆行列 U <- U^{-1} をインプレースで計算する。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列の次数。
    /// @param[in,out] a 上三角逆行列で上書きされる上三角行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は true、特異またはバックエンドサイズがオーバーフローした場合は false。
    bool blas_trtri_upper(const bool unit_diag, const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_dtrtri(
            LAPACK_COL_MAJOR, 'U', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
    }

    /// @brief `blas_trtri_upper` の単精度オーバーロード。
    /// @param[in] unit_diag U の対角成分をすべて 1 とみなす場合に true。
    /// @param[in] n 行列の次数。
    /// @param[in,out] a 上三角逆行列で上書きされる上三角行列。
    /// @param[in] lda A のリーディング次元。
    /// @return 成功時は true、特異またはバックエンドサイズがオーバーフローした場合は false。
    bool blas_trtri_upper(const bool unit_diag, const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(lda))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(n <= 256U);
        const lapack_int info = LAPACKE_strtri(
            LAPACK_COL_MAJOR, 'U', unit_diag ? 'U' : 'N', static_cast<lapack_int>(n), a, static_cast<lapack_int>(lda)
        );
        return info == 0;
    }





    namespace
    {

        /// @brief BuiltIn 融合チームまたは BLAS-3/LAPACKE 呼び出しへ振り分ける、バックエンド中立の RFP 逆行列計算 `L <- L^{-1}`。
        /// @tparam T 浮動小数点スカラー要素型 (`double` または `float`)。
        /// @param[in] n 行列の次数。
        /// @param[in,out] arf `L^{-1}` で上書きされる normal 下三角 RFP コレスキー因子。
        /// @return 成功時は true、三角逆行列計算に失敗した場合は false。
        template <typename T> [[nodiscard]] bool blas_rfp_invert_impl(const std::size_t n, T* const arf) noexcept
        {
            if (n == 0U)
            {
                return true;
            }
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k = n / 2U;
            const std::size_t lda = ((n & 1U) != 0U) ? n : (n + 1U);
            T* const a11 = ((n & 1U) != 0U) ? arf : (arf + 1U);
            T* const a21 = ((n & 1U) != 0U) ? (arf + n1) : (arf + k + 1U);
            T* const t22 = ((n & 1U) != 0U) ? (arf + n) : arf;
            if (!blas_trtri_lower(false, n1, a11, lda))
            {
                return false;
            }
            if (k == 0U)
            {
                return true;
            }
            if (!blas_trtri_upper(false, k, t22, lda))
            {
                return false;
            }
            blas_trmm_lower(true, false, false, k, n1, T{-1}, a11, lda, a21, lda);
            blas_trmm_upper(false, true, false, k, n1, T{1}, t22, lda, a21, lda);
            return true;
        }



        /// @brief バックエンド中立のインプレース normal 下三角 RFP コレスキー分解 `A = L L^T`。
        /// @tparam T 浮動小数点スカラー要素型 (`double` または `float`)。
        /// @param[in] n 行列の次数。
        /// @param[in,out] arf `L` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
        /// @return 成功時は 0、失敗時は 1 始まりの失敗列インデックス、オーバーフロー時は `size_t::max()`。
        template <typename T>
        [[nodiscard]] std::size_t blas_rfp_cholesky_impl(const std::size_t n, T* const arf) noexcept
        {
            if (n == 0U)
            {
                return 0U;
            }
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k = n / 2U;
            const std::size_t lda = ((n & 1U) != 0U) ? n : (n + 1U);
            T* const a11 = ((n & 1U) != 0U) ? arf : (arf + 1U);
            T* const a21 = ((n & 1U) != 0U) ? (arf + n1) : (arf + k + 1U);
            T* const t22 = ((n & 1U) != 0U) ? (arf + n) : arf;
            const std::size_t f1 = blas_cholesky_lower(n1, a11, lda);
            if (f1 != 0U || k == 0U)
            {
                return f1;
            }
            blas_trsm_lower(true, true, false, k, n1, T{1}, a11, lda, a21, lda);
            blas_syrk_upper(false, k, n1, T{-1}, a21, lda, T{1}, t22, lda);
            const std::size_t f2 = blas_cholesky_upper(k, t22, lda);
            return (f2 == 0U || f2 == std::numeric_limits<std::size_t>::max()) ? f2 : (n1 + f2);
        }

    }  // namespace

    /// @brief 倍精度 normal 下三角 RFP コレスキー因子の逆行列 `L <- L^{-1}` をインプレースで計算する。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L^{-1}` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は true、三角逆行列計算に失敗した場合は false。
    bool blas_rfp_invert_in_place(const std::size_t n, double* const arf) noexcept
    {
        return blas_rfp_invert_impl(n, arf);
    }

    /// @brief `blas_rfp_invert_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L^{-1}` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は true、三角逆行列計算に失敗した場合は false。
    bool blas_rfp_invert_in_place(const std::size_t n, float* const arf) noexcept
    {
        return blas_rfp_invert_impl(n, arf);
    }

    /// @brief normal 下三角 RFP コレスキー分解 `A = L L^T` をインプレースで計算する。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は 0、失敗時は 1 始まりの失敗列インデックス、オーバーフロー時は `size_t::max()`。
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, double* const arf) noexcept
    {
        return blas_rfp_cholesky_impl(n, arf);
    }

    /// @brief `blas_rfp_cholesky_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は 0、失敗時は 1 始まりの失敗列インデックス、オーバーフロー時は `size_t::max()`。
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, float* const arf) noexcept
    {
        const ScopedFloatFtzDaz ftz_guard(n);
        return blas_rfp_cholesky_impl(n, arf);
    }





}  // namespace cxxgpr::detail
