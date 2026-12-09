// SPDX-License-Identifier: Apache-2.0
/// @file blas_backend.cpp
/// @brief Implementation of internal dense linear algebra wrappers across MKL, OpenBLAS, and BuiltIn SIMD backends.

#include "linalg/blas_backend.hpp"

#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>

#ifdef _OPENMP
#    include <omp.h>
#endif

#    include <mkl.h>
#    include <mkl_cblas.h>
#    include <mkl_lapacke.h>
#    include <mkl_service.h>


namespace cxxgpr::detail
{

    namespace
    {

        /// @brief Column-major mutable Eigen map with dynamic dimensions and runtime outer stride.
        /// @tparam T Scalar floating-point element type.
        template <typename T>
        using ColMap =
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, Eigen::OuterStride<>>;

        /// @brief Column-major immutable Eigen map with dynamic dimensions and runtime outer stride.
        /// @tparam T Scalar floating-point element type.
        template <typename T>
        using ConstColMap = Eigen::
            Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, Eigen::OuterStride<>>;

        /// @brief Vendor BLAS integer type matching Intel oneMKL CBLAS signatures.
        using BlasInt = MKL_INT;

        /// @brief Scoped thread-local MKL thread-count limiter for small matrices.
        /// @details Prevents libiomp5md worker synchronization overhead on small BLAS/LAPACK calls while keeping
        /// outer OpenMP regions and sibling threads untouched.
        class MklLocalThreadsGuard
        {
        public:
            /// @brief Constructs the guard and optionally forces thread-local MKL execution to one thread.
            /// @param[in] force_single True to restrict the calling thread's MKL calls to one thread.
            explicit MklLocalThreadsGuard(bool force_single) noexcept :
                active_(force_single),
                prev_(force_single ? mkl_set_num_threads_local(1) : 0)
            {
            }

            /// @brief Restores the previous thread-local MKL thread setting on scope exit.
            ~MklLocalThreadsGuard() noexcept
            {
                if (active_)
                {
                    (void)mkl_set_num_threads_local(prev_);
                }
            }

            /// @brief Copy construction is deleted for thread-local MKL guard instances.
            MklLocalThreadsGuard(const MklLocalThreadsGuard&) = delete;
            /// @brief Copy assignment is deleted for thread-local MKL guard instances.
            /// @return Deleted copy-assignment reference.
            MklLocalThreadsGuard& operator=(const MklLocalThreadsGuard&) = delete;

        private:
            /// @brief True when thread-local MKL thread count was overridden on entry.
            bool active_{false};
            /// @brief Saved thread-local MKL thread count restored on destruction.
            int prev_{0};
        };

        /// @brief Returns true when a matrix extent fits safely into `lapack_int`.
        /// @param[in] value Non-negative matrix dimension or stride.
        /// @return True when `value <= std::numeric_limits<lapack_int>::max()`.
        [[nodiscard]] bool fits_lapack_int(std::size_t value) noexcept
        {
            return value <= static_cast<std::size_t>(std::numeric_limits<lapack_int>::max());
        }





        /// @brief Initializes lower triangle of `cov_ptr` to `kss_ptr + noise_var * I`.
        /// @tparam Storage Input prior matrix scalar type (`double` or `float`).
        /// @tparam Refine Output covariance scalar type (`double` or `float`).
        /// @param[in] m Order of square matrices `kss_ptr` and `cov_ptr`.
        /// @param[in] kss_ptr Column-major `m x m` prior covariance matrix (stride `m`).
        /// @param[in] noise_var Diagonal observation noise variance added when `row == col`.
        /// @param[out] cov_ptr Column-major `m x m` output covariance matrix (stride `ldc`).
        /// @param[in] ldc Column stride of `cov_ptr`.
        template <typename Storage, typename Refine>
        void init_posterior_cov_lower(
            const std::size_t m,
            const Storage* const kss_ptr,
            const Refine noise_var,
            Refine* const cov_ptr,
            const std::size_t ldc
        ) noexcept
        {
            for (std::size_t col = 0U; col < m; ++col)
            {
                const Storage* const kss_col = kss_ptr + (col * m);
                Refine* const dst_col = cov_ptr + (col * ldc);
                for (std::size_t row = col; row < m; ++row)
                {
                    auto entry = static_cast<Refine>(kss_col[row]);
                    if (row == col)
                    {
                        entry += noise_var;
                    }
                    dst_col[row] = entry;
                }
            }
        }




    }  // namespace

    /// @brief Computes C = alpha * op(A) * op(B) + beta * C for column-major double matrices.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] trans_b Transpose flag for matrix B.
    /// @param[in] m Number of rows of op(A) and C.
    /// @param[in] n Number of columns of op(B) and C.
    /// @param[in] k Inner contraction dimension.
    /// @param[in] alpha Scalar multiplier for op(A) * op(B).
    /// @param[in] a Pointer to column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] b Pointer to column-major matrix B.
    /// @param[in] ldb Leading dimension of B.
    /// @param[in] beta Scalar multiplier for C.
    /// @param[in,out] c Pointer to column-major output matrix C.
    /// @param[in] ldc Leading dimension of C.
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
            ColMap<double> c_mat(
                c, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(ldc))
            );
            if (beta == 0.0)
            {
                c_mat.setZero();
            }
            else if (beta != 1.0)
            {
                c_mat *= beta;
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

    /// @brief Single-precision overload of `blas_gemm`.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] trans_b Transpose flag for matrix B.
    /// @param[in] m Number of rows of op(A) and C.
    /// @param[in] n Number of columns of op(B) and C.
    /// @param[in] k Inner contraction dimension.
    /// @param[in] alpha Scalar multiplier for op(A) * op(B).
    /// @param[in] a Pointer to column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] b Pointer to column-major matrix B.
    /// @param[in] ldb Leading dimension of B.
    /// @param[in] beta Scalar multiplier for C.
    /// @param[in,out] c Pointer to column-major output matrix C.
    /// @param[in] ldc Leading dimension of C.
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
            ColMap<float> c_mat(
                c, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n),
                Eigen::OuterStride<>(static_cast<Eigen::Index>(ldc))
            );
            if (beta == 0.0F)
            {
                c_mat.setZero();
            }
            else if (beta != 1.0F)
            {
                c_mat *= beta;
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







    /// @brief Solves B <- op(L)^{-1} B or B <- B op(L)^{-T} in place for double lower-triangular L.
    /// @param[in] right_side If true solves X * op(L) = alpha * B; else op(L) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Single-precision overload of `blas_trsm_lower`.
    /// @param[in] right_side If true solves X * op(L) = alpha * B; else op(L) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Solves x <- op(L)^{-1} x in place for double lower-triangular L and contiguous vector x.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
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

    /// @brief Single-precision overload of `blas_trsv_lower`.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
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

    /// @brief Computes y = alpha * op(A) * x + beta * y for column-major double matrix A.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] m Number of rows of matrix A.
    /// @param[in] n Number of columns of matrix A.
    /// @param[in] alpha Scalar multiplier for op(A) * x.
    /// @param[in] a Column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector.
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

    /// @brief Single-precision overload of `blas_gemv`.
    /// @param[in] trans_a Transpose flag for matrix A.
    /// @param[in] m Number of rows of matrix A.
    /// @param[in] n Number of columns of matrix A.
    /// @param[in] alpha Scalar multiplier for op(A) * x.
    /// @param[in] a Column-major matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] x Contiguous input vector.
    /// @param[in] beta Scalar multiplier for y.
    /// @param[in,out] y Contiguous output vector.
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



    /// @brief Computes dense double lower-triangular Cholesky factorization A = L L^T preserving upper triangle.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in lower triangle with L.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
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

    /// @brief Single-precision overload of `blas_cholesky_lower`.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in lower triangle with L.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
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






    /// @brief Mirrors the lower triangle into the strictly upper triangle of an n x n column-major double matrix.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Column-major square matrix buffer.
    /// @param[in] lda Leading dimension of `a`.
    void symmetrize_lower_to_upper(const std::size_t n, double* const a, const std::size_t lda) noexcept
    {
        for (std::size_t j = 0U; j < n; ++j)
        {
            for (std::size_t i = j + 1U; i < n; ++i)
            {
                a[(i * lda) + j] = a[(j * lda) + i];
            }
        }
    }

    /// @brief Single-precision overload of `symmetrize_lower_to_upper`.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Column-major square matrix buffer.
    /// @param[in] lda Leading dimension of `a`.
    void symmetrize_lower_to_upper(const std::size_t n, float* const a, const std::size_t lda) noexcept
    {
        for (std::size_t j = 0U; j < n; ++j)
        {
            for (std::size_t i = j + 1U; i < n; ++i)
            {
                a[(i * lda) + j] = a[(j * lda) + i];
            }
        }
    }

    /// @brief Reports whether Intel oneMKL is the active compiled BLAS/LAPACK backend.
    /// @return True when MKL is active, false otherwise.
    bool blas_backend_has_mkl() noexcept
    {
        return true;
    }

    /// @brief Updates upper triangle C = alpha * op(A) * op(A)^T + beta * C for column-major double matrices.
    /// @param[in] trans_a If true uses A^T * A, else A * A^T.
    /// @param[in] n Order of symmetric matrix C.
    /// @param[in] k Number of columns (or rows if transposed) summed in the rank-k update.
    /// @param[in] alpha Scalar multiplier for the rank-k term.
    /// @param[in] a Pointer to factor matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] beta Scalar multiplier for existing entries of C.
    /// @param[in,out] c Pointer to symmetric matrix C updated only in its upper triangle.
    /// @param[in] ldc Leading dimension of C.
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

    /// @brief Single-precision overload of `blas_syrk_upper`.
    /// @param[in] trans_a If true uses A^T * A, else A * A^T.
    /// @param[in] n Order of symmetric matrix C.
    /// @param[in] k Number of columns (or rows if transposed) summed in the rank-k update.
    /// @param[in] alpha Scalar multiplier for the rank-k term.
    /// @param[in] a Pointer to factor matrix A.
    /// @param[in] lda Leading dimension of A.
    /// @param[in] beta Scalar multiplier for existing entries of C.
    /// @param[in,out] c Pointer to symmetric matrix C updated only in its upper triangle.
    /// @param[in] ldc Leading dimension of C.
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



    /// @brief Solves B <- op(U)^{-1} B or B <- B op(U)^{-T} in place for double upper-triangular U.
    /// @param[in] right_side If true solves X * op(U) = alpha * B; else op(U) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Single-precision overload of `blas_trsm_upper`.
    /// @param[in] right_side If true solves X * op(U) = alpha * B; else op(U) * X = alpha * B.
    /// @param[in] trans_a Transpose flag for triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to B prior to solve.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the solution.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Solves x <- op(U)^{-1} x in place for double upper-triangular U and contiguous vector x.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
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

    /// @brief Single-precision overload of `blas_trsv_upper`.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order and vector length.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] x Contiguous vector overwritten with the triangular solve result.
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

    /// @brief Multiplies B <- alpha * op(L) * B or alpha * B * op(L) in place for double lower-triangular L.
    /// @param[in] right_side If true computes alpha * B * op(L); else alpha * op(L) * B.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Single-precision overload of `blas_trmm_lower`.
    /// @param[in] right_side If true computes alpha * B * op(L); else alpha * op(L) * B.
    /// @param[in] trans_a Transpose flag for lower-triangular matrix L.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major lower-triangular matrix L.
    /// @param[in] lda Leading dimension of L.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Multiplies B <- alpha * op(U) * B or alpha * B * op(U) in place for double upper-triangular U.
    /// @param[in] right_side If true computes alpha * B * op(U); else alpha * op(U) * B.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Single-precision overload of `blas_trmm_upper`.
    /// @param[in] right_side If true computes alpha * B * op(U); else alpha * op(U) * B.
    /// @param[in] trans_a Transpose flag for upper-triangular matrix U.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] m Number of rows of B.
    /// @param[in] n Number of columns of B.
    /// @param[in] alpha Scalar multiplier applied to product.
    /// @param[in] a Pointer to column-major upper-triangular matrix U.
    /// @param[in] lda Leading dimension of U.
    /// @param[in,out] b Column-major matrix B overwritten with the product.
    /// @param[in] ldb Leading dimension of B.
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

    /// @brief Computes dense double upper-triangular Cholesky factorization A = U^T U preserving lower triangle.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in upper triangle with U.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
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

    /// @brief Single-precision overload of `blas_cholesky_upper`.
    /// @param[in] n Order of symmetric matrix A.
    /// @param[in,out] a Column-major symmetric matrix overwritten in upper triangle with U.
    /// @param[in] lda Leading dimension of A.
    /// @return Zero on success, the 1-based failing pivot index on non-SPD failure, or
    /// std::numeric_limits<std::size_t>::max() on backend argument/size error.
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

    /// @brief Inverts a column-major double lower-triangular matrix L <- L^{-1} in place.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Lower-triangular matrix overwritten with its lower-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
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

    /// @brief Single-precision overload of `blas_trtri_lower`.
    /// @param[in] unit_diag True if diagonal of L is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Lower-triangular matrix overwritten with its lower-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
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

    /// @brief Inverts a column-major double upper-triangular matrix U <- U^{-1} in place.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Upper-triangular matrix overwritten with its upper-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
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

    /// @brief Single-precision overload of `blas_trtri_upper`.
    /// @param[in] unit_diag True if diagonal of U is assumed to be unit ones.
    /// @param[in] n Matrix order.
    /// @param[in,out] a Upper-triangular matrix overwritten with its upper-triangular inverse.
    /// @param[in] lda Leading dimension of A.
    /// @return True on success, false if singular or backend extents overflow.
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

        /// @brief Backend-neutral RFP inversion `L <- L^{-1}` dispatching BuiltIn fused team or BLAS-3/LAPACKE calls.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] arf Normal lower RFP Cholesky factor overwritten with `L^{-1}`.
        /// @return True on success, false if triangular inversion fails.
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



        /// @brief Backend-neutral in-place normal lower RFP Cholesky factorization `A = L L^T`.
        /// @tparam T Scalar floating-point element type (`double` or `float`).
        /// @param[in] n Matrix order.
        /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L`.
        /// @return Zero on success, 1-based failing column index, or `size_t::max()` on overflow.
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

    /// @brief Inverts a double-precision normal lower RFP Cholesky factor `L <- L^{-1}` in place.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L^{-1}`.
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_invert_in_place(const std::size_t n, double* const arf) noexcept
    {
        return blas_rfp_invert_impl(n, arf);
    }

    /// @brief Single-precision overload of `blas_rfp_invert_in_place`.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L^{-1}`.
    /// @return True on success, false if triangular inversion fails.
    bool blas_rfp_invert_in_place(const std::size_t n, float* const arf) noexcept
    {
        return blas_rfp_invert_impl(n, arf);
    }

    /// @brief Computes normal lower RFP Cholesky factorization `A = L L^T` in place.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L`.
    /// @return Zero on success, 1-based failing column index, or `size_t::max()` on overflow.
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, double* const arf) noexcept
    {
        return blas_rfp_cholesky_impl(n, arf);
    }

    /// @brief Single-precision overload of `blas_rfp_cholesky_in_place`.
    /// @param[in] n Matrix order.
    /// @param[in,out] arf Contiguous buffer of length `n * (n + 1) / 2` overwritten with `L`.
    /// @return Zero on success, 1-based failing column index, or `size_t::max()` on overflow.
    std::size_t blas_rfp_cholesky_in_place(const std::size_t n, float* const arf) noexcept
    {
        return blas_rfp_cholesky_impl(n, arf);
    }





}  // namespace cxxgpr::detail
