// SPDX-License-Identifier: Apache-2.0
/// @file rfp.cpp
/// @brief normal 下三角 RFP 線形代数ルーチンの実装および明示的実体化。
/// @details 密 <-> RFP 変換、コレスキー分解、三角求解、
/// LOO 対角逆行列計算、RFP SYMV、および float から double への昇格残差を実装する。

#include "linalg/rfp.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "linalg/blas_backend.hpp"
#include "core/finite_simd.hpp"

namespace cxxgpr::linalg::rfp
{

    namespace
    {
        template <typename MatView>
        [[nodiscard]] std::expected<void, GprError> validate_matrix_view(MatView mat, bool require_square)
        {
            if (mat.is_empty() || mat.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            const auto len_check = checked_mul(mat.col_stride(), mat.cols());
            if (!len_check.has_value())
            {
                return std::unexpected(len_check.error());
            }
            if (mat.col_stride() < mat.rows())
            {
                return std::unexpected(
                    GprError::length_mismatch("matrix column stride must be at least the number of rows")
                );
            }
            if (require_square && !mat.is_square())
            {
                return std::unexpected(GprError::length_mismatch("matrix must be square"));
            }
            return {};
        }

        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> require_matrix_finite(MatrixRef<T> mat)
        {
            const std::size_t rows = mat.rows();
            const std::size_t cols = mat.cols();
            if (mat.is_contiguous())
            {
                if (!cxxgpr::detail::all_finite_simd(mat.data(), rows * cols))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0U; col < cols; ++col)
            {
                if (!cxxgpr::detail::all_finite_simd(mat.col(col).data(), rows))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> require_span_finite(std::span<const T> values)
        {
            if (!cxxgpr::detail::all_finite_simd(values.data(), values.size()))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return {};
        }

        template <KernelScalarConcept T> [[nodiscard]] MatrixRef<T> as_ref(MatrixMut<T> mat) noexcept
        {
            return MatrixRef<T>(mat.data(), mat.rows(), mat.cols(), mat.col_stride());
        }

        /// @brief RFP ビューの非空性と RFP スカラー数オーバーフローを検証する。
        /// @tparam ViewT `RfpView<T>` または `RfpMut<T>`。
        /// @param[in] view 検証対象の RFP 行列ビュー。
        /// @return 成功時は `rfp_size(order)`、失敗時は `EmptyInput` / `SizeOverflow`。
        template <typename ViewT> [[nodiscard]] std::expected<std::size_t, GprError> validate_rfp_view(ViewT view)
        {
            if (view.is_empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return checked_rfp_size(view.order());
        }

        /// @brief RFP コレスキー因子の全対角要素 `L_ii` が有限かつ狭義正であることを検証する。
        /// @tparam T スカラー型 (`double` または `float`)。
        /// @param[in] l 非ゼロ次数の読み取り専用 RFP 因子ビュー。
        /// @return 成功時は空の expected、非正または非有限ピボット時は `NonPositiveDefiniteMatrix`。
        template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> require_positive_diag(RfpView<T> l)
        {
            const auto blk = rfp_blocks(l);
            for (std::size_t j = 0U; j < blk.n1; ++j)
            {
                const T d = blk.a11[(j * blk.lda) + j];
                if (!std::isfinite(d) || !(d > T{0}))
                {
                    return std::unexpected(GprError::non_positive_definite_matrix());
                }
            }
            for (std::size_t j = 0U; j < blk.k; ++j)
            {
                const T d = blk.t22[(j * blk.lda) + j];
                if (!std::isfinite(d) || !(d > T{0}))
                {
                    return std::unexpected(GprError::non_positive_definite_matrix());
                }
            }
            return {};
        }

        /// @brief RFP コレスキー因子ビューを検証する (`validate_rfp_view`、オプションの `rfp_require_finite`、および
        /// `require_positive_diag`)。
        /// @tparam T スカラー型 (`double` または `float`)。
        /// @param[in] l 読み取り専用 RFP 因子ビュー。
        /// @param[in] validation バッファ全体の有限性検査を要求するかどうか。
        /// @return 成功時は空の expected、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_factor(
            RfpView<T> l, linalg::detail::FactorValidation validation
        )
        {
            if (const auto sz = validate_rfp_view(l); !sz.has_value())
            {
                return std::unexpected(sz.error());
            }
            if (validation == linalg::detail::FactorValidation::Check)
            {
                if (const auto fin = rfp_require_finite(l); !fin.has_value())
                {
                    return fin;
                }
                return require_positive_diag(l);
            }
            return {};
        }

        /// @brief インプレース求解の前に RFP 因子 `l` と密右辺行列 `rhs` の双方を検証する。
        /// @tparam T スカラー型 (`double` または `float`)。
        /// @param[in] l 読み取り専用 RFP 因子ビュー。
        /// @param[in] rhs 可変の密右辺行列ビュー。
        /// @param[in] validation 因子の有限性走査が必要かどうか。
        /// @return 成功時は空の expected、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_solve_matrix(
            RfpView<T> l, MatrixMut<T> rhs, linalg::detail::FactorValidation validation
        )
        {
            if (const auto l_ok = validate_rfp_factor(l, validation); !l_ok.has_value())
            {
                return l_ok;
            }
            if (const auto rhs_ok = validate_matrix_view(rhs, false); !rhs_ok.has_value())
            {
                return rhs_ok;
            }
            if (rhs.rows() != l.order())
            {
                return std::unexpected(
                    GprError::length_mismatch("right-hand side row count must match factor dimension")
                );
            }
            return require_matrix_finite(as_ref(rhs));
        }

        /// @brief インプレース求解の前に RFP 因子 `l` と右辺ベクトル `rhs` の双方を検証する。
        /// @tparam T スカラー型 (`double` または `float`)。
        /// @param[in] l 読み取り専用 RFP 因子ビュー。
        /// @param[in] rhs 可変の右辺スパン。
        /// @param[in] validation 因子の有限性走査が必要かどうか。
        /// @return 成功時は空の expected、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_solve_vec(
            RfpView<T> l, std::span<T> rhs, linalg::detail::FactorValidation validation
        )
        {
            if (const auto l_ok = validate_rfp_factor(l, validation); !l_ok.has_value())
            {
                return l_ok;
            }
            if (rhs.empty() || rhs.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (rhs.size() != l.order())
            {
                return std::unexpected(GprError::length_mismatch("right-hand side length must match factor order"));
            }
            return require_span_finite(std::span<const T>(rhs));
        }

        /// @brief 生のインプレース RFP コレスキー分解 (`DPFTRF` / `SPFTRF` 相当) を実行する。
        /// @tparam T スカラー型 (`double` または `float`)。
        /// @param[in,out] a インプレースで `L` に上書きされる検証済み RFP 行列。
        /// @return 成功時は 0、非 SPD 失敗時は 1 始まりの失敗列インデックス、オーバーフロー時は `size_t::max()`。
        template <KernelScalarConcept T> [[nodiscard]] std::size_t run_rfp_cholesky_raw(RfpMut<T> a) noexcept
        {
            return cxxgpr::detail::blas_rfp_cholesky_in_place(a.order(), a.data());
        }

        /// @brief 検証済み RFP `L` と行列 `rhs` に対する生の前進代入 `L * rhs = b`。
        /// @tparam T スカラー型 (`double` または `float`)。
        /// @param[in] l 読み取り専用 RFP コレスキー因子。
        /// @param[in,out] rhs インプレースで更新される行列。
        template <KernelScalarConcept T> void run_rfp_solve_lower_matrix(RfpView<T> l, MatrixMut<T> rhs) noexcept
        {
            const auto blk = rfp_blocks(l);
            const std::size_t nrhs = rhs.cols();
            const std::size_t ldx = rhs.col_stride();
            T* const x1 = rhs.data();
            if (nrhs == 1U)
            {
                cxxgpr::detail::blas_trsv_lower(false, false, blk.n1, blk.a11, blk.lda, x1);
                if (blk.k > 0U)
                {
                    T* const x2 = x1 + blk.n1;
                    cxxgpr::detail::blas_gemv(false, blk.k, blk.n1, T{-1}, blk.a21, blk.lda, x1, T{1}, x2);
                    cxxgpr::detail::blas_trsv_upper(true, false, blk.k, blk.t22, blk.lda, x2);
                }
                return;
            }
            cxxgpr::detail::blas_trsm_lower(false, false, false, blk.n1, nrhs, T{1}, blk.a11, blk.lda, x1, ldx);
            if (blk.k > 0U)
            {
                T* const x2 = x1 + blk.n1;
                cxxgpr::detail::blas_gemm(
                    false, false, blk.k, nrhs, blk.n1, T{-1}, blk.a21, blk.lda, x1, ldx, T{1}, x2, ldx
                );
                cxxgpr::detail::blas_trsm_upper(false, true, false, blk.k, nrhs, T{1}, blk.t22, blk.lda, x2, ldx);
            }
        }

        /// @brief 検証済み RFP `L` と行列 `rhs` に対する生の後退代入 `L^T * rhs = b`。
        /// @tparam T スカラー型 (`double` または `float`)。
        /// @param[in] l 読み取り専用 RFP コレスキー因子。
        /// @param[in,out] rhs インプレースで更新される行列。
        template <KernelScalarConcept T>
        void run_rfp_solve_lower_transpose_matrix(RfpView<T> l, MatrixMut<T> rhs) noexcept
        {
            const auto blk = rfp_blocks(l);
            const std::size_t nrhs = rhs.cols();
            const std::size_t ldx = rhs.col_stride();
            T* const x1 = rhs.data();
            if (nrhs == 1U)
            {
                if (blk.k > 0U)
                {
                    T* const x2 = x1 + blk.n1;
                    cxxgpr::detail::blas_trsv_upper(false, false, blk.k, blk.t22, blk.lda, x2);
                    cxxgpr::detail::blas_gemv(true, blk.k, blk.n1, T{-1}, blk.a21, blk.lda, x2, T{1}, x1);
                }
                cxxgpr::detail::blas_trsv_lower(true, false, blk.n1, blk.a11, blk.lda, x1);
                return;
            }
            if (blk.k > 0U)
            {
                T* const x2 = x1 + blk.n1;
                cxxgpr::detail::blas_trsm_upper(false, false, false, blk.k, nrhs, T{1}, blk.t22, blk.lda, x2, ldx);
                cxxgpr::detail::blas_gemm(
                    true, false, blk.n1, nrhs, blk.k, T{-1}, blk.a21, blk.lda, x2, ldx, T{1}, x1, ldx
                );
            }
            cxxgpr::detail::blas_trsm_lower(false, true, false, blk.n1, nrhs, T{1}, blk.a11, blk.lda, x1, ldx);
        }





        /// @brief A11/A21 の行ブロック `[r0, min(r0 + 4, n1))` に対して昇格 `residual` と `row_abs_scratch` を計算する。
        /// @tparam BlocksT 分割 RFP ブロックポインタ構造体型。
        /// @param[in] blk `a_f32` 上の分割 RFP ブロックポインタ。
        /// @param[in] n 行列次数 (`n1 + k`)。
        /// @param[in] r0 `[0, n1)` 内の開始行インデックス。
        /// @param[in] alpha 長さ `n` の倍精度反復ベクトル。
        /// @param[in] y 長さ `n` の倍精度右辺目的変数ベクトル。
        /// @param[out] residual 長さ `n` の出力 binary64 残差ベクトル。
        /// @param[out] row_abs_scratch 長さ `n` の出力 binary64 行 l1 ノルムスクラッチ。

        /// @brief T22 の行ブロック `[r2_0, min(r2_0 + 4, k))` に対して昇格 `residual` と `row_abs_scratch` を計算する。
        /// @tparam BlocksT 分割 RFP ブロックポインタ構造体型。
        /// @param[in] blk `a_f32` 上の分割 RFP ブロックポインタ。
        /// @param[in] r2_0 `T22` 内の開始行オフセット (`[0, k)`)。
        /// @param[in] alpha 長さ `n` の倍精度反復ベクトル。
        /// @param[in] y 長さ `n` の倍精度右辺目的変数ベクトル。
        /// @param[out] residual 長さ `n` の出力 binary64 残差ベクトル。
        /// @param[out] row_abs_scratch 長さ `n` の出力 binary64 行 l1 ノルムスクラッチ。

    }  // namespace

    /// @brief RFP バッファ内のすべてのスカラーが有限 (`!isnan && !isinf`) であることを検証する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] a 読み取り専用 RFP ビュー。
    /// @return 成功時は空の expected、失敗時は `NonFiniteInput` / `EmptyInput` / `SizeOverflow`。
    template <KernelScalarConcept T> std::expected<void, GprError> rfp_require_finite(RfpView<T> a)
    {
        const auto sz = validate_rfp_view(a);
        if (!sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        const std::size_t total = *sz;
#ifdef _OPENMP
        if (total >= 262144U && cxxgpr::linalg::openmp_max_threads() > 1U)
        {
            std::atomic<bool> all_ok{true};
#    pragma omp parallel shared(a, total, all_ok)
            {
                const auto tid = static_cast<std::size_t>(omp_get_thread_num());
                const auto nthreads = static_cast<std::size_t>(omp_get_num_threads());
                const std::size_t begin = (total * tid) / nthreads;
                const std::size_t end = (total * (tid + 1U)) / nthreads;
                if (begin < end && all_ok.load(std::memory_order_relaxed))
                {
                    if (!cxxgpr::detail::all_finite_simd(a.data() + begin, end - begin))
                    {
                        all_ok.store(false, std::memory_order_relaxed);
                    }
                }
            }
            if (!all_ok.load(std::memory_order_relaxed))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return {};
        }
#endif
        if (!cxxgpr::detail::all_finite_simd(a.data(), total))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        return {};
    }

    /// @brief 次数が一致する 2 つの RFP ビュー間で全パックスカラーをコピーする (エイリアス時は無操作)。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] src コピー元 RFP ビュー。
    /// @param[out] dst コピー先 RFP ビュー。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T> std::expected<void, GprError> rfp_copy(RfpView<T> src, RfpMut<T> dst)
    {
        const auto s_ok = validate_rfp_view(src);
        if (!s_ok.has_value())
        {
            return std::unexpected(s_ok.error());
        }
        const auto d_ok = validate_rfp_view(dst);
        if (!d_ok.has_value())
        {
            return std::unexpected(d_ok.error());
        }
        if (src.order() != dst.order())
        {
            return std::unexpected(GprError::length_mismatch("RFP copy source and destination orders must match"));
        }
        if (src.data() == dst.data())
        {
            return {};
        }
        const std::size_t total = *s_ok;
#ifdef _OPENMP
        if (total >= 262144U && cxxgpr::linalg::openmp_max_threads() > 1U)
        {
#    pragma omp parallel shared(src, dst, total)
            {
                const auto tid = static_cast<std::size_t>(omp_get_thread_num());
                const auto nthreads = static_cast<std::size_t>(omp_get_num_threads());
                const std::size_t begin = (total * tid) / nthreads;
                const std::size_t end = (total * (tid + 1U)) / nthreads;
                if (begin < end)
                {
                    std::copy_n(src.data() + begin, end - begin, dst.data() + begin);
                }
            }
            return {};
        }
#endif
        std::copy_n(src.data(), total, dst.data());
        return {};
    }

    /// @brief RFP 行列の全対角要素に有限スカラーシフト `delta` をインプレースで加算する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in,out] a 可変 RFP 行列ビュー。
    /// @param[in] delta 対角要素に加算される有限スカラーシフト。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T> std::expected<void, GprError> rfp_add_to_diag(RfpMut<T> a, T delta)
    {
        if (const auto sz = validate_rfp_view(a); !sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        if (!std::isfinite(delta))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        const auto blk = rfp_blocks(a);
        for (std::size_t j = 0U; j < blk.n1; ++j)
        {
            blk.a11[(j * blk.lda) + j] += delta;
        }
        for (std::size_t j = 0U; j < blk.k; ++j)
        {
            blk.t22[(j * blk.lda) + j] += delta;
        }
        return {};
    }

    /// @brief Neumaier 総和を用いて RFP 因子から `log det(L L^T) = 2 * sum_i log(L_ii)` を計算する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in] validation バッファ全体の有限性検査が必要かどうか。
    /// @return 成功時は対数行列式値、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<double, GprError> rfp_log_det_from_l(RfpView<T> l, linalg::detail::FactorValidation validation)
    {
        if (const auto sz = validate_rfp_view(l); !sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        if (validation == linalg::detail::FactorValidation::Check)
        {
            if (const auto fin = rfp_require_finite(l); !fin.has_value())
            {
                return std::unexpected(fin.error());
            }
        }
        const auto blk = rfp_blocks(l);
        double sum = 0.0;
        double comp = 0.0;
        // 大規模な対数対角ベクトルの総和における丸め誤差損失を補償する。
        auto neumaier_add = [&](double term) noexcept
        {
            const double t = sum + term;
            if (std::abs(sum) >= std::abs(term))
            {
                comp += (sum - t) + term;
            }
            else
            {
                comp += (term - t) + sum;
            }
            sum = t;
        };
        for (std::size_t j = 0U; j < blk.n1; ++j)
        {
            const T d = blk.a11[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            neumaier_add(2.0 * std::log(static_cast<double>(d)));
        }
        for (std::size_t j = 0U; j < blk.k; ++j)
        {
            const T d = blk.t22[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            neumaier_add(2.0 * std::log(static_cast<double>(d)));
        }
        return sum + comp;
    }

    /// @brief 非 SPD 失敗時に `GprError` を生成せず、例外非送出のインプレース RFP コレスキー分解を試行する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in,out] a 成功時に `L` で上書きされる可変 RFP 行列。
    /// @return SPD で分解成功なら true、非 SPD または非正対角なら false、不正入力時は `GprError`。
    template <KernelScalarConcept T> std::expected<bool, GprError> rfp_try_cholesky_in_place(RfpMut<T> a)
    {
        if (const auto sz = validate_rfp_view(a); !sz.has_value())
        {
            return std::unexpected(sz.error());
        }
        if (const auto fin = rfp_require_finite(a.as_ref()); !fin.has_value())
        {
            return std::unexpected(fin.error());
        }
        const std::size_t fail = run_rfp_cholesky_raw(a);
        if (fail != 0U)
        {
            return false;
        }
        const auto blk = rfp_blocks(a);
        for (std::size_t j = 0U; j < blk.n1; ++j)
        {
            const T d = blk.a11[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return false;
            }
        }
        for (std::size_t j = 0U; j < blk.k; ++j)
        {
            const T d = blk.t22[(j * blk.lda) + j];
            if (!std::isfinite(d) || !(d > T{0}))
            {
                return false;
            }
        }
        return true;
    }

    /// @brief RFP 行列をインプレースで分解し、狭義正定値でない場合は `CholeskyFailed` で失敗する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in,out] a 成功時に `L` で上書きされる可変 RFP 行列。
    /// @param[in] stage エラー診断に付与されるコンテキストステージ。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_cholesky_in_place(RfpMut<T> a, CholeskyStage stage)
    {
        auto ok = rfp_try_cholesky_in_place(a);
        if (!ok.has_value())
        {
            return std::unexpected(std::move(ok).error());
        }
        if (!*ok)
        {
            return std::unexpected(GprError::cholesky_failed(a.order(), stage));
        }
        return {};
    }



    /// @brief 密右辺行列 `B` と RFP コレスキー因子 `L` に対してインプレースで `L * X = B` を解く。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs `L^{-1} * rhs` で上書きされる可変密行列。
    /// @param[in] validation 因子検証モード。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l, MatrixMut<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_matrix(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_matrix(l, rhs);
        return {};
    }

    /// @brief `rfp_solve_lower_in_place` のベクトルオーバーロード。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs `L^{-1} * rhs` で上書きされる連続ベクトル。
    /// @param[in] validation 因子検証モード。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l, std::span<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_vec(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_matrix(l, MatrixMut<T>(rhs.data(), l.order(), 1U, l.order()));
        return {};
    }

    /// @brief 密右辺行列 `B` と RFP コレスキー因子 `L` に対してインプレースで `(L L^T) * X = B` を解く。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs `(L L^T)^{-1} * rhs` で上書きされる可変密行列。
    /// @param[in] validation 因子検証モード。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l, MatrixMut<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_matrix(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        run_rfp_solve_lower_matrix(l, rhs);
        run_rfp_solve_lower_transpose_matrix(l, rhs);
        return {};
    }

    /// @brief `rfp_solve_llt_in_place` のベクトルオーバーロード。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs `(L L^T)^{-1} * rhs` で上書きされる連続ベクトル。
    /// @param[in] validation 因子検証モード。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l, std::span<T> rhs, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_solve_vec(l, rhs, validation); !ok.has_value())
        {
            return ok;
        }
        MatrixMut<T> mat(rhs.data(), l.order(), 1U, l.order());
        run_rfp_solve_lower_matrix(l, mat);
        run_rfp_solve_lower_transpose_matrix(l, mat);
        return {};
    }

    /// @brief `rfp_compute_w` オーバーロード間で共有される入力を検証し、行列次数 `n` を返す。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in] alpha 求解済み重みベクトル `A^{-1} y`。
    /// @param[out] w_out 対称行列 `W` を受け取る出力 RFP 行列ビュー。
    /// @param[in] validation 因子検証モード。
    /// @return 成功時は次数 `n`、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<std::size_t, GprError> validate_rfp_w_inputs(
        RfpView<T> l, std::span<const T> alpha, RfpMut<T> w_out, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_factor(l, validation); !ok.has_value())
        {
            return std::unexpected(ok.error());
        }
        if (const auto w_ok = validate_rfp_view(w_out); !w_ok.has_value())
        {
            return std::unexpected(w_ok.error());
        }
        const std::size_t n = l.order();
        if (w_out.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP output W order must match L order"));
        }
        if (alpha.empty() || alpha.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("alpha length must match factor order"));
        }
        if (const auto fin_a = require_span_finite(alpha); !fin_a.has_value())
        {
            return std::unexpected(fin_a.error());
        }
        return n;
    }



    /// @brief RFP スクラッチバッファのみを用い、binary64 で対角成分 `diag((L L^T)^{-1})` を計算する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[out] z_rfp_scratch `L^{-1}` で上書きされる同次数の RFP スクラッチバッファ。
    /// @param[out] out_diag 長さ `n` の `[(A^{-1})_ii]` を受け取る出力 binary64 スパン。
    /// @param[in] validation 因子検証モード。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<void, GprError> rfp_inv_diag_from_l(
        RfpView<T> l, RfpMut<T> z_rfp_scratch, std::span<double> out_diag, linalg::detail::FactorValidation validation
    )
    {
        if (const auto ok = validate_rfp_factor(l, validation); !ok.has_value())
        {
            return ok;
        }
        if (const auto z_ok = validate_rfp_view(z_rfp_scratch); !z_ok.has_value())
        {
            return std::unexpected(z_ok.error());
        }
        const std::size_t n = l.order();
        if (z_rfp_scratch.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP scratch order must match L order"));
        }
        if (out_diag.empty() || out_diag.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (out_diag.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("out_diag length must match L order"));
        }

        if (auto cp = rfp_copy(l, z_rfp_scratch); !cp.has_value())
        {
            return cp;
        }
        if (!cxxgpr::detail::blas_rfp_invert_in_place(n, z_rfp_scratch.data()))
        {
            return std::unexpected(GprError::non_positive_definite_matrix());
        }

        const auto blk = rfp_blocks(z_rfp_scratch);
        const auto n1_s = static_cast<std::ptrdiff_t>(blk.n1);
        const auto k_s = static_cast<std::ptrdiff_t>(blk.k);
#ifdef _OPENMP
        const std::size_t nt = (n >= 384U) ? cxxgpr::linalg::openmp_max_threads() : 1U;
#    pragma omp parallel if (nt > 1U) num_threads(static_cast<int>(nt))
        {
#    pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < n1_s; ++c)
            {
                const auto i = static_cast<std::size_t>(c);
                const T* const z_col = blk.a11 + (i * blk.lda) + i;
                out_diag[i] = cxxgpr::detail::dot_promoted_f64(z_col, z_col, n - i);
            }
#    pragma omp for schedule(static)
            for (std::ptrdiff_t c = 0; c < k_s; ++c)
            {
                const auto c2 = static_cast<std::size_t>(c);
                double sum = 0.0;
                for (std::size_t r2 = c2; r2 < blk.k; ++r2)
                {
                    const auto v = static_cast<double>(blk.t22[(r2 * blk.lda) + c2]);
                    sum += v * v;
                }
                out_diag[blk.n1 + c2] = sum;
            }
        }
#else
        (void)n1_s;
        (void)k_s;
        for (std::size_t i = 0U; i < blk.n1; ++i)
        {
            const T* const z_col = blk.a11 + (i * blk.lda) + i;
            out_diag[i] = cxxgpr::detail::dot_promoted_f64(z_col, z_col, n - i);
        }
        for (std::size_t c2 = 0U; c2 < blk.k; ++c2)
        {
            double sum = 0.0;
            for (std::size_t r2 = c2; r2 < blk.k; ++r2)
            {
                const auto v = static_cast<double>(blk.t22[(r2 * blk.lda) + c2]);
                sum += v * v;
            }
            out_diag[blk.n1 + c2] = sum;
        }
#endif
        return {};
    }

    template std::expected<void, GprError> rfp_require_finite<double>(RfpView<double>);
    template std::expected<void, GprError> rfp_require_finite<float>(RfpView<float>);

    template std::expected<void, GprError> rfp_copy<double>(RfpView<double>, RfpMut<double>);
    template std::expected<void, GprError> rfp_copy<float>(RfpView<float>, RfpMut<float>);

    template std::expected<void, GprError> rfp_add_to_diag<double>(RfpMut<double>, double);
    template std::expected<void, GprError> rfp_add_to_diag<float>(RfpMut<float>, float);

    template std::expected<double, GprError> rfp_log_det_from_l<double>(
        RfpView<double>, linalg::detail::FactorValidation
    );
    template std::expected<double, GprError> rfp_log_det_from_l<float>(
        RfpView<float>, linalg::detail::FactorValidation
    );


    template std::expected<bool, GprError> rfp_try_cholesky_in_place<double>(RfpMut<double>);
    template std::expected<bool, GprError> rfp_try_cholesky_in_place<float>(RfpMut<float>);

    template std::expected<void, GprError> rfp_cholesky_in_place<double>(RfpMut<double>, CholeskyStage);
    template std::expected<void, GprError> rfp_cholesky_in_place<float>(RfpMut<float>, CholeskyStage);



    template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );


    template std::expected<void, GprError> rfp_inv_diag_from_l<double>(
        RfpView<double>, RfpMut<double>, std::span<double>, linalg::detail::FactorValidation
    );
    template std::expected<void, GprError> rfp_inv_diag_from_l<float>(
        RfpView<float>, RfpMut<float>, std::span<double>, linalg::detail::FactorValidation
    );

}  // namespace cxxgpr::linalg::rfp
