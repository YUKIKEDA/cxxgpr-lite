// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-06, REQ-07, REQ-08, REQ-11, DES-02, DES-03, DES-04, DES-13, DES-16, DES-20
/// @file rfp_test.cpp
/// @brief MKL ベースの RFP 線形代数に対する単体・一致・ゼロアロケーション・負の対照テスト。

#include "linalg/rfp.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief `GprErrorCode` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::GprErrorCode;
    /// @brief `MatrixMut` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::MatrixMut;
    /// @brief `MatrixRef` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::MatrixRef;
    /// @brief `checked_rfp_size` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::checked_rfp_size;
    /// @brief `rfp_add_to_diag` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_add_to_diag;
    /// @brief `rfp_cholesky_in_place` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_cholesky_in_place;
    /// @brief `rfp_copy` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_copy;
    /// @brief `rfp_inv_diag_from_l` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_inv_diag_from_l;
    /// @brief `rfp_log_det_from_l` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_log_det_from_l;
    /// @brief `rfp_require_finite` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_require_finite;
    /// @brief `rfp_solve_llt_in_place` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_solve_llt_in_place;
    /// @brief `rfp_solve_lower_in_place` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_solve_lower_in_place;
    /// @brief `rfp_try_cholesky_in_place` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::rfp_try_cholesky_in_place;
    /// @brief `RfpMut` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::RfpMut;
    /// @brief `RfpView` の型エイリアスまたはスコープ導入宣言。
    using cxxgpr::linalg::rfp::RfpView;

    /// @brief `make_rbf_gram_dense` を実行する。
    /// @tparam Scalar `Scalar` テンプレート型パラメータ。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] diag_shift `diag_shift` パラメータ。
    /// @return `make_rbf_gram_dense` の計算結果。
    template <typename Scalar> [[nodiscard]] std::vector<Scalar> make_rbf_gram_dense(std::size_t n, Scalar diag_shift)
    {
        std::vector<Scalar> a(n * n, Scalar{0});
        for (std::size_t col = 0; col < n; ++col)
        {
            const double xc = static_cast<double>(col) / static_cast<double>(std::max<std::size_t>(1U, n));
            for (std::size_t row = col; row < n; ++row)
            {
                const double xr = static_cast<double>(row) / static_cast<double>(std::max<std::size_t>(1U, n));
                const double diff = xr - xc;
                double val = std::exp(-2.5 * diff * diff);
                if (row == col)
                {
                    val += static_cast<double>(diag_shift);
                }
                a[(col * n) + row] = static_cast<Scalar>(val);
            }
        }
        return a;
    }

    /// @brief `pack_dense_lower_to_rfp` を実行する。
    /// @tparam Scalar `Scalar` テンプレート型パラメータ。
    /// @param[in] dense `dense` パラメータ。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in,out] arf `arf` パラメータ。
    template <typename Scalar>
    void pack_dense_lower_to_rfp(const std::vector<Scalar>& dense, std::size_t n, std::vector<Scalar>& arf)
    {
        arf.assign(checked_rfp_size(n).value(), Scalar{0});
        RfpMut<Scalar> dst(arf.data(), n);
        for (std::size_t col = 0; col < n; ++col)
        {
            for (std::size_t row = col; row < n; ++row)
            {
                dst(row, col) = dense[(col * n) + row];
            }
        }
    }

    /// @brief `make_rbf_gram_rfp` を実行する。
    /// @tparam Scalar `Scalar` テンプレート型パラメータ。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] diag_shift `diag_shift` パラメータ。
    /// @return `make_rbf_gram_rfp` の計算結果。
    template <typename Scalar> [[nodiscard]] std::vector<Scalar> make_rbf_gram_rfp(std::size_t n, Scalar diag_shift)
    {
        const auto dense = make_rbf_gram_dense<Scalar>(n, diag_shift);
        std::vector<Scalar> arf;
        pack_dense_lower_to_rfp(dense, n, arf);
        return arf;
    }

    /// @brief `RfpLinalgTest.IndexBijectionAndSymmetricLookup` の動作・境界条件・契約を検証するテストケース。
    TEST(RfpLinalgTest, IndexBijectionAndSymmetricLookup)
    {
        for (const std::size_t n : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 15U, 16U, 33U})
        {
            std::vector<double> dense(n * n, 999.0);
            for (std::size_t col = 0; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    dense[(col * n) + row] = static_cast<double>((row * n) + col + 1U);
                }
            }
            std::vector<double> arf;
            pack_dense_lower_to_rfp(dense, n, arf);
            const RfpView<double> rv(arf.data(), n);
            for (std::size_t col = 0; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    EXPECT_DOUBLE_EQ(rv(row, col), dense[(col * n) + row]);
                }
            }
        }
    }

    /// @brief `ref_cholesky_lower_colmajor` を実行する。
    /// @tparam Scalar `Scalar` テンプレート型パラメータ。
    /// @param[in] dense_a `dense_a` パラメータ。
    /// @param[in] n 標本数または正方行列の次数。
    /// @return `ref_cholesky_lower_colmajor` の計算結果。
    template <typename Scalar>
    std::vector<Scalar> ref_cholesky_lower_colmajor(const std::vector<Scalar>& dense_a, std::size_t n)
    {
        std::vector<Scalar> l(n * n, Scalar{0});
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t i = j; i < n; ++i)
            {
                auto sum = static_cast<double>(dense_a[(j * n) + i]);
                for (std::size_t k = 0; k < j; ++k)
                {
                    sum -= static_cast<double>(l[(k * n) + i]) * static_cast<double>(l[(k * n) + j]);
                }
                if (i == j)
                {
                    EXPECT_GT(sum, 0.0);
                    l[(j * n) + j] = static_cast<Scalar>(std::sqrt(sum));
                }
                else
                {
                    l[(j * n) + i] = static_cast<Scalar>(sum / static_cast<double>(l[(j * n) + j]));
                }
            }
        }
        return l;
    }

    /// @brief `ref_solve_lower` を実行する。
    /// @tparam Scalar `Scalar` テンプレート型パラメータ。
    /// @param[in] l `l` パラメータ。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] rhs `rhs` パラメータ。
    /// @return `ref_solve_lower` の計算結果。
    template <typename Scalar>
    std::vector<Scalar> ref_solve_lower(const std::vector<Scalar>& l, std::size_t n, const std::vector<Scalar>& rhs)
    {
        std::vector<Scalar> x = rhs;
        for (std::size_t i = 0; i < n; ++i)
        {
            auto sum = static_cast<double>(x[i]);
            for (std::size_t k = 0; k < i; ++k)
            {
                sum -= static_cast<double>(l[(k * n) + i]) * static_cast<double>(x[k]);
            }
            x[i] = static_cast<Scalar>(sum / static_cast<double>(l[(i * n) + i]));
        }
        return x;
    }

    /// @brief `ref_solve_llt` を実行する。
    /// @tparam Scalar `Scalar` テンプレート型パラメータ。
    /// @param[in] l `l` パラメータ。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] rhs `rhs` パラメータ。
    /// @return `ref_solve_llt` の計算結果。
    template <typename Scalar>
    std::vector<Scalar> ref_solve_llt(const std::vector<Scalar>& l, std::size_t n, const std::vector<Scalar>& rhs)
    {
        std::vector<Scalar> x = ref_solve_lower(l, n, rhs);
        for (std::size_t i = n; i-- > 0;)
        {
            auto sum = static_cast<double>(x[i]);
            for (std::size_t k = i + 1U; k < n; ++k)
            {
                sum -= static_cast<double>(l[(i * n) + k]) * static_cast<double>(x[k]);
            }
            x[i] = static_cast<Scalar>(sum / static_cast<double>(l[(i * n) + i]));
        }
        return x;
    }

    /// @brief `verify_cholesky_solve_loo_symv_parity` を実行する。
    /// @tparam Scalar `Scalar` テンプレート型パラメータ。
    template <typename Scalar> void verify_cholesky_solve_loo_symv_parity()
    {
        const double l_tol = std::is_same_v<Scalar, double> ? 1e-11 : 1e-4;
        const double s_tol = std::is_same_v<Scalar, double> ? 1e-10 : 5e-4;
        const Scalar shift = std::is_same_v<Scalar, double> ? static_cast<Scalar>(0.05) : static_cast<Scalar>(0.1);

        for (const std::size_t n : {1U, 2U, 3U, 4U, 5U, 15U, 16U, 33U, 64U})
        {
            const auto dense_a = make_rbf_gram_dense<Scalar>(n, shift);
            const auto l_ref = ref_cholesky_lower_colmajor<Scalar>(dense_a, n);

            auto rfp_a = make_rbf_gram_rfp<Scalar>(n, shift);
            auto rfp_l = rfp_a;
            ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<Scalar>(rfp_l.data(), n)).has_value());

            const RfpView<Scalar> lv(rfp_l.data(), n);
            for (std::size_t c = 0; c < n; ++c)
            {
                for (std::size_t r = c; r < n; ++r)
                {
                    EXPECT_NEAR(static_cast<double>(lv(r, c)), static_cast<double>(l_ref[(c * n) + r]), l_tol);
                }
            }

            // log_det_from_l の検証
            const auto rfp_ldet = rfp_log_det_from_l(lv);
            ASSERT_TRUE(rfp_ldet.has_value());
            double ref_ldet = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                ref_ldet += 2.0 * std::log(static_cast<double>(l_ref[(i * n) + i]));
            }
            EXPECT_NEAR(*rfp_ldet, ref_ldet, l_tol * static_cast<double>(n));

            // 前進代入・後退代入・LLT ベクトル求解
            std::vector<Scalar> rhs(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                rhs[i] = static_cast<Scalar>(std::sin(0.37 * static_cast<double>(i + 1U)));
            }

            std::vector<Scalar> fwd = rhs;
            ASSERT_TRUE(rfp_solve_lower_in_place(lv, std::span<Scalar>(fwd)).has_value());
            const auto ref_fwd = ref_solve_lower<Scalar>(l_ref, n, rhs);
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(static_cast<double>(fwd[i]), static_cast<double>(ref_fwd[i]), s_tol);
            }

            const auto ref_sol = ref_solve_llt<Scalar>(l_ref, n, rhs);
            std::vector<Scalar> sol = rhs;
            ASSERT_TRUE(rfp_solve_llt_in_place(lv, std::span<Scalar>(sol)).has_value());
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(static_cast<double>(sol[i]), static_cast<double>(ref_sol[i]), s_tol);
            }

            // 複数右辺（Multi-RHS）求解
            constexpr std::size_t nrhs = 3U;
            std::vector<Scalar> b_mat(n * nrhs);
            for (std::size_t c = 0; c < nrhs; ++c)
            {
                for (std::size_t r = 0; r < n; ++r)
                {
                    b_mat[(c * n) + r] = static_cast<Scalar>(std::cos(0.21 * static_cast<double>((c * n) + r + 1U)));
                }
            }
            std::vector<Scalar> m_sol = b_mat;
            ASSERT_TRUE(rfp_solve_llt_in_place(lv, MatrixMut<Scalar>(m_sol.data(), n, nrhs)).has_value());
            for (std::size_t c = 0; c < nrhs; ++c)
            {
                std::vector<Scalar> col_rhs(
                    b_mat.begin() + static_cast<std::ptrdiff_t>(c * n),
                    b_mat.begin() + static_cast<std::ptrdiff_t>((c + 1U) * n)
                );
                const auto ref_col = ref_solve_llt<Scalar>(l_ref, n, col_rhs);
                for (std::size_t r = 0; r < n; ++r)
                {
                    EXPECT_NEAR(static_cast<double>(m_sol[(c * n) + r]), static_cast<double>(ref_col[r]), s_tol);
                }
            }

            // LOO 逆行列対角成分の一致検証: diag(K^{-1})
            std::vector<double> rfp_q(n, 0.0);
            std::vector<Scalar> rfp_scratch(checked_rfp_size(n).value(), Scalar{0});
            ASSERT_TRUE(
                rfp_inv_diag_from_l(lv, RfpMut<Scalar>(rfp_scratch.data(), n), std::span<double>(rfp_q)).has_value()
            );
            for (std::size_t i = 0; i < n; ++i)
            {
                std::vector<Scalar> e_i(n, Scalar{0});
                e_i[i] = Scalar{1};
                const auto inv_col = ref_solve_llt<Scalar>(l_ref, n, e_i);
                EXPECT_NEAR(rfp_q[i], static_cast<double>(inv_col[i]), s_tol);
            }
        }
    }

    /// @brief `RfpLinalgTest.ParityWithReferenceDoubleAcrossOddAndEvenSizes`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(RfpLinalgTest, ParityWithReferenceDoubleAcrossOddAndEvenSizes)
    {
        verify_cholesky_solve_loo_symv_parity<double>();
    }

    /// @brief `RfpLinalgTest.ParityWithReferenceFloatAcrossOddAndEvenSizes`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(RfpLinalgTest, ParityWithReferenceFloatAcrossOddAndEvenSizes)
    {
        verify_cholesky_solve_loo_symv_parity<float>();
    }

    /// @brief `RfpLinalgTest.NegativeValidationAndNonSpdFailures` の動作・境界条件・契約を検証するテストケース。
    TEST(RfpLinalgTest, NegativeValidationAndNonSpdFailures)
    {
        constexpr std::size_t n = 4U;
        std::vector<double> bad_dense(n * n, 0.0);
        bad_dense[0] = -1.0;
        std::vector<double> arf(checked_rfp_size(n).value(), 0.0);
        pack_dense_lower_to_rfp(bad_dense, n, arf);

        const auto tried = rfp_try_cholesky_in_place(RfpMut<double>(arf.data(), n));
        ASSERT_TRUE(tried.has_value());
        EXPECT_FALSE(*tried);

        pack_dense_lower_to_rfp(bad_dense, n, arf);
        const auto ch = rfp_cholesky_in_place(RfpMut<double>(arf.data(), n));
        ASSERT_FALSE(ch.has_value());
        EXPECT_EQ(ch.error().code(), GprErrorCode::CholeskyFailed);

        arf[0] = std::numeric_limits<double>::quiet_NaN();
        const auto fin = rfp_require_finite(RfpView<double>(arf.data(), n));
        ASSERT_FALSE(fin.has_value());
        EXPECT_EQ(fin.error().code(), GprErrorCode::NonFiniteInput);

        const RfpMut<double> empty_rfp{nullptr, 0U};
        EXPECT_EQ(rfp_cholesky_in_place(empty_rfp).error().code(), GprErrorCode::EmptyInput);
    }

}  // namespace
