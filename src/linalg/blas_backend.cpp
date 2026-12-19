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

#include <mkl.h>
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#include <mkl_service.h>

namespace cxxgpr::detail
{

    namespace
    {

        /// @brief Intel oneMKL の CBLAS シグネチャに一致するベンダー BLAS 整数型。
        using BlasInt = MKL_INT;

        /// @brief 小規模行列または外側 OpenMP 並列領域向けのスレッドローカル MKL スレッド数リミッタ。
        /// @details 外側の OpenMP リージョンや兄弟スレッドには影響を与えず、小規模な BLAS/LAPACK 呼び出しや
        /// 外側タイル並列ループ内での MKL ネストスレッド起動オーバーヘッドを防ぐ。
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

        /// @brief 外側 OpenMP 並列領域内または最大スレッド数が 1 以下の場合に true を返す。
        /// @return MKL 呼び出しを必ず 1 スレッドに制限すべき実行コンテキストの場合に true。
        [[nodiscard]] bool in_omp_parallel_or_single_thread() noexcept
        {
#ifdef _OPENMP
            if (omp_in_parallel() != 0)
            {
                return true;
            }
#endif
            return linalg::openmp_max_threads() <= 1U;
        }

        /// @brief オーバーフロー時に `size_t::max()` へ飽和する安全なサイズ乗算ヘルパー。
        /// @param[in] a 第 1 オペランド。
        /// @param[in] b 第 2 オペランド。
        /// @return `a * b`、またはオーバーフロー時は `std::numeric_limits<std::size_t>::max()`。
        [[nodiscard]] constexpr std::size_t sat_mul_size(std::size_t a, std::size_t b) noexcept
        {
            if (a == 0U || b == 0U)
            {
                return 0U;
            }
            if (a > (std::numeric_limits<std::size_t>::max() / b))
            {
                return std::numeric_limits<std::size_t>::max();
            }
            return a * b;
        }

    }  // namespace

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
        const MklLocalThreadsGuard mkl_guard(in_omp_parallel_or_single_thread() || (sat_mul_size(m, n) <= 1048576U));
        cblas_dgemv(
            CblasColMajor, trans_a ? CblasTrans : CblasNoTrans, static_cast<BlasInt>(m), static_cast<BlasInt>(n), alpha,
            a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
    }

    /// @brief 倍精度 normal 下三角 RFP コレスキー因子の逆行列 `L <- L^{-1}` をインプレースで計算する。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L^{-1}` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は true、三角逆行列計算に失敗した場合は false。
    bool blas_rfp_invert_in_place(const std::size_t n, double* const arf) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n))
        {
            return false;
        }
        // ネイティブ LAPACKE_dtftri_work で単一スレッドガード下に L^{-1} を一括計算する。
        const MklLocalThreadsGuard mkl_guard(in_omp_parallel_or_single_thread() || (n < 384U));
        return LAPACKE_dtftri_work(LAPACK_COL_MAJOR, 'N', 'L', 'N', static_cast<lapack_int>(n), arf) == 0;
    }

    /// @brief `blas_rfp_invert_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L^{-1}` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は true、三角逆行列計算に失敗した場合は false。
    bool blas_rfp_invert_in_place(const std::size_t n, float* const arf) noexcept
    {
        if (n == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(in_omp_parallel_or_single_thread() || (n < 384U));
        return LAPACKE_stftri_work(LAPACK_COL_MAJOR, 'N', 'L', 'N', static_cast<lapack_int>(n), arf) == 0;
    }

    /// @brief normal 下三角 RFP コレスキー分解 `A = L L^T` をインプレースで計算する。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は 0、失敗時は 1 始まりの失敗列インデックス、オーバーフロー時は `size_t::max()`。
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, double* const arf) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        if (!fits_lapack_int(n))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        // NaN 再走査なしの LAPACKE_dpftrf_work により MKL 内部 RFP ブロッキングを直接呼び出す。
        const MklLocalThreadsGuard mkl_guard(in_omp_parallel_or_single_thread() || (n < 384U));
        const lapack_int info = LAPACKE_dpftrf_work(LAPACK_COL_MAJOR, 'N', 'L', static_cast<lapack_int>(n), arf);
        if (info == 0)
        {
            return 0U;
        }
        return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
    }

    /// @brief `blas_rfp_cholesky_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in,out] arf `L` で上書きされる長さ `n * (n + 1) / 2` の連続バッファ。
    /// @return 成功時は 0、失敗時は 1 始まりの失敗列インデックス、オーバーフロー時は `size_t::max()`。
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, float* const arf) noexcept
    {
        if (n == 0U)
        {
            return 0U;
        }
        if (!fits_lapack_int(n))
        {
            return std::numeric_limits<std::size_t>::max();
        }
        const MklLocalThreadsGuard mkl_guard(in_omp_parallel_or_single_thread() || (n < 384U));
        const lapack_int info = LAPACKE_spftrf_work(LAPACK_COL_MAJOR, 'N', 'L', static_cast<lapack_int>(n), arf);
        if (info == 0)
        {
            return 0U;
        }
        return info > 0 ? static_cast<std::size_t>(info) : std::numeric_limits<std::size_t>::max();
    }

    /// @brief normal 下三角 RFP コレスキー因子を用いて `(L * L^T) * X = B` をインプレース求解する。
    /// @param[in] n 行列の次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解で上書きされる右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    /// @return 成功時は true、引数エラー時は false。
    bool blas_rfp_solve_llt_in_place(
        const std::size_t n, const std::size_t nrhs, const double* const arf, double* const b, const std::size_t ldb
    ) noexcept
    {
        if (n == 0U || nrhs == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(nrhs) || !fits_lapack_int(ldb))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(
            in_omp_parallel_or_single_thread() || (nrhs == 1U && n <= 8192U)
            || (sat_mul_size(sat_mul_size(n, n), nrhs) < 33554432U)
        );
        return LAPACKE_dpftrs_work(
                   LAPACK_COL_MAJOR, 'N', 'L', static_cast<lapack_int>(n), static_cast<lapack_int>(nrhs), arf, b,
                   static_cast<lapack_int>(ldb)
               )
            == 0;
    }

    /// @brief `blas_rfp_solve_llt_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解で上書きされる右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    /// @return 成功時は true、引数エラー時は false。
    bool blas_rfp_solve_llt_in_place(
        const std::size_t n, const std::size_t nrhs, const float* const arf, float* const b, const std::size_t ldb
    ) noexcept
    {
        if (n == 0U || nrhs == 0U)
        {
            return true;
        }
        if (!fits_lapack_int(n) || !fits_lapack_int(nrhs) || !fits_lapack_int(ldb))
        {
            return false;
        }
        const MklLocalThreadsGuard mkl_guard(
            in_omp_parallel_or_single_thread() || (nrhs == 1U && n <= 8192U)
            || (sat_mul_size(sat_mul_size(n, n), nrhs) < 33554432U)
        );
        return LAPACKE_spftrs_work(
                   LAPACK_COL_MAJOR, 'N', 'L', static_cast<lapack_int>(n), static_cast<lapack_int>(nrhs), arf, b,
                   static_cast<lapack_int>(ldb)
               )
            == 0;
    }

    /// @brief normal 下三角 RFP コレスキー因子を用いて前進代入 `L * X = B` をインプレース求解する。
    /// @param[in] n 行列の次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解で上書きされる右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    void blas_rfp_solve_lower_in_place(
        const std::size_t n, const std::size_t nrhs, const double* const arf, double* const b, const std::size_t ldb
    ) noexcept
    {
        if (n == 0U || nrhs == 0U || !fits_lapack_int(n) || !fits_lapack_int(nrhs) || !fits_lapack_int(ldb))
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(
            in_omp_parallel_or_single_thread() || (nrhs == 1U && n <= 8192U)
            || (sat_mul_size(sat_mul_size(n, n), nrhs) < 33554432U)
        );
        (void)LAPACKE_dtfsm_work(
            LAPACK_COL_MAJOR, 'N', 'L', 'L', 'N', 'N', static_cast<lapack_int>(n), static_cast<lapack_int>(nrhs), 1.0,
            arf, b, static_cast<lapack_int>(ldb)
        );
    }

    /// @brief `blas_rfp_solve_lower_in_place` の単精度オーバーロード。
    /// @param[in] n 行列の次数。
    /// @param[in] nrhs 右辺列数。
    /// @param[in] arf 長さ `n * (n + 1) / 2` の normal 下三角 RFP コレスキー因子。
    /// @param[in,out] b 解で上書きされる右辺行列。
    /// @param[in] ldb `b` のリーディング次元。
    void blas_rfp_solve_lower_in_place(
        const std::size_t n, const std::size_t nrhs, const float* const arf, float* const b, const std::size_t ldb
    ) noexcept
    {
        if (n == 0U || nrhs == 0U || !fits_lapack_int(n) || !fits_lapack_int(nrhs) || !fits_lapack_int(ldb))
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(
            in_omp_parallel_or_single_thread() || (nrhs == 1U && n <= 8192U)
            || (sat_mul_size(sat_mul_size(n, n), nrhs) < 33554432U)
        );
        (void)LAPACKE_stfsm_work(
            LAPACK_COL_MAJOR, 'N', 'L', 'L', 'N', 'N', static_cast<lapack_int>(n), static_cast<lapack_int>(nrhs), 1.0F,
            arf, b, static_cast<lapack_int>(ldb)
        );
    }

    /// @brief 列優先下三角対称行列に対する `y = alpha * A * x + beta * y` を計算する。
    /// @param[in] n 対称行列 `A` の次数。
    /// @param[in] alpha スカラー乗数。
    /// @param[in] a 下三角対称行列ポインタ。
    /// @param[in] lda `a` のリーディング次元。
    /// @param[in] x 入力ベクトル。
    /// @param[in] beta `y` の既存値乗数。
    /// @param[in,out] y 出力ベクトル。
    void blas_symv_lower(
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const x,
        const double beta,
        double* const y
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(in_omp_parallel_or_single_thread() || (n <= 1448U));
        cblas_dsymv(
            CblasColMajor, CblasLower, static_cast<BlasInt>(n), alpha, a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
    }

    /// @brief 列優先上三角対称行列に対する `y = alpha * A * x + beta * y` を計算する。
    /// @param[in] n 対称行列 `A` の次数。
    /// @param[in] alpha スカラー乗数。
    /// @param[in] a 上三角対称行列ポインタ。
    /// @param[in] lda `a` のリーディング次元。
    /// @param[in] x 入力ベクトル。
    /// @param[in] beta `y` の既存値乗数。
    /// @param[in,out] y 出力ベクトル。
    void blas_symv_upper(
        const std::size_t n,
        const double alpha,
        const double* const a,
        const std::size_t lda,
        const double* const x,
        const double beta,
        double* const y
    ) noexcept
    {
        if (n == 0U)
        {
            return;
        }
        const MklLocalThreadsGuard mkl_guard(in_omp_parallel_or_single_thread() || (n <= 1448U));
        cblas_dsymv(
            CblasColMajor, CblasUpper, static_cast<BlasInt>(n), alpha, a, static_cast<BlasInt>(lda), x, 1, beta, y, 1
        );
    }

}  // namespace cxxgpr::detail
