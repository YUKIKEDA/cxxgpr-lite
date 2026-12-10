// SPDX-License-Identifier: Apache-2.0
/// @file rfp_test.cpp
/// @brief Unit, parity, zero-allocation, and negative tests for MKL-backed RFP linear algebra.

#include "linalg/rfp.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "allocation_audit.hpp"
#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/parallel.hpp"

namespace
{

    using cxxgpr::GprErrorCode;
    using cxxgpr::MatrixMut;
    using cxxgpr::MatrixRef;
    using cxxgpr::linalg::rfp::checked_rfp_size;
    using cxxgpr::linalg::rfp::dense_lower_to_rfp;
    using cxxgpr::linalg::rfp::rfp_add_to_diag;
    using cxxgpr::linalg::rfp::rfp_cholesky_in_place;
    using cxxgpr::linalg::rfp::rfp_copy;
    using cxxgpr::linalg::rfp::rfp_frobenius;
    using cxxgpr::linalg::rfp::rfp_inv_diag_from_l;
    using cxxgpr::linalg::rfp::rfp_log_det_from_l;
    using cxxgpr::linalg::rfp::rfp_require_finite;
    using cxxgpr::linalg::rfp::rfp_solve_llt_in_place;
    using cxxgpr::linalg::rfp::rfp_solve_lower_in_place;
    using cxxgpr::linalg::rfp::rfp_solve_lower_transpose_in_place;
    using cxxgpr::linalg::rfp::rfp_symv;
    using cxxgpr::linalg::rfp::rfp_to_dense_lower;
    using cxxgpr::linalg::rfp::rfp_try_cholesky_in_place;
    using cxxgpr::linalg::rfp::RfpMut;
    using cxxgpr::linalg::rfp::RfpView;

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

    template <typename Scalar> [[nodiscard]] std::vector<Scalar> make_rbf_gram_rfp(std::size_t n, Scalar diag_shift)
    {
        const auto dense = make_rbf_gram_dense<Scalar>(n, diag_shift);
        std::vector<Scalar> arf(checked_rfp_size(n).value(), Scalar{0});
        EXPECT_TRUE(
            dense_lower_to_rfp(MatrixRef<Scalar>(dense.data(), n, n), RfpMut<Scalar>(arf.data(), n)).has_value()
        );
        return arf;
    }

    TEST(RfpLinalgTest, IndexBijectionAndDenseRoundTrip)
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
            std::vector<double> arf(checked_rfp_size(n).value(), -1.0);
            ASSERT_TRUE(
                dense_lower_to_rfp(MatrixRef<double>(dense.data(), n, n), RfpMut<double>(arf.data(), n)).has_value()
            );
            const RfpView<double> rv(arf.data(), n);
            for (std::size_t col = 0; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    EXPECT_DOUBLE_EQ(rv(row, col), dense[(col * n) + row]);
                    EXPECT_DOUBLE_EQ(rv.at_symmetric(col, row), dense[(col * n) + row]);
                }
            }
            std::vector<double> restored(n * n, 0.0);
            ASSERT_TRUE(rfp_to_dense_lower(rv, MatrixMut<double>(restored.data(), n, n)).has_value());
            for (std::size_t col = 0; col < n; ++col)
            {
                for (std::size_t row = col; row < n; ++row)
                {
                    EXPECT_DOUBLE_EQ(restored[(col * n) + row], dense[(col * n) + row]);
                }
            }
        }
    }

    template <typename Scalar> void verify_cholesky_solve_loo_symv_parity()
    {
        using Mat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        using Vec = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
        const double l_tol = std::is_same_v<Scalar, double> ? 1e-11 : 1e-4;
        const double s_tol = std::is_same_v<Scalar, double> ? 1e-10 : 5e-4;
        const Scalar shift = std::is_same_v<Scalar, double> ? static_cast<Scalar>(0.05) : static_cast<Scalar>(0.1);

        for (const std::size_t n : {1U, 2U, 3U, 4U, 5U, 15U, 16U, 33U, 64U})
        {
            const auto dense_a = make_rbf_gram_dense<Scalar>(n, shift);
            Mat a_eig = Eigen::Map<const Mat>(dense_a.data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n))
                            .template selfadjointView<Eigen::Lower>();
            Eigen::LLT<Mat> llt(a_eig);
            ASSERT_EQ(llt.info(), Eigen::Success);
            const Mat l_ref = llt.matrixL();

            auto rfp_a = make_rbf_gram_rfp<Scalar>(n, shift);
            auto rfp_l = rfp_a;
            ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<Scalar>(rfp_l.data(), n)).has_value());

            const RfpView<Scalar> lv(rfp_l.data(), n);
            for (std::size_t c = 0; c < n; ++c)
            {
                for (std::size_t r = c; r < n; ++r)
                {
                    EXPECT_NEAR(
                        static_cast<double>(lv(r, c)),
                        static_cast<double>(l_ref(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c))),
                        l_tol
                    );
                }
            }

            // log_det_from_l
            const auto rfp_ldet = rfp_log_det_from_l(lv);
            ASSERT_TRUE(rfp_ldet.has_value());
            double ref_ldet = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                ref_ldet += 2.0 * std::log(static_cast<double>(l_ref(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i))));
            }
            EXPECT_NEAR(*rfp_ldet, ref_ldet, l_tol * static_cast<double>(n));

            // Forward / backward / LLT vector solves
            Vec rhs(static_cast<Eigen::Index>(n));
            for (std::size_t i = 0; i < n; ++i)
            {
                rhs(static_cast<Eigen::Index>(i)) = static_cast<Scalar>(std::sin(0.37 * static_cast<double>(i + 1U)));
            }

            std::vector<Scalar> fwd(rhs.data(), rhs.data() + n);
            ASSERT_TRUE(rfp_solve_lower_in_place(lv, std::span<Scalar>(fwd)).has_value());
            const Vec ref_fwd = l_ref.template triangularView<Eigen::Lower>().solve(rhs);
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(static_cast<double>(fwd[i]), static_cast<double>(ref_fwd(static_cast<Eigen::Index>(i))), s_tol);
            }

            std::vector<Scalar> bwd = fwd;
            ASSERT_TRUE(rfp_solve_lower_transpose_in_place(lv, std::span<Scalar>(bwd)).has_value());
            const Vec ref_sol = llt.solve(rhs);
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(static_cast<double>(bwd[i]), static_cast<double>(ref_sol(static_cast<Eigen::Index>(i))), s_tol);
            }

            std::vector<Scalar> sol(rhs.data(), rhs.data() + n);
            ASSERT_TRUE(rfp_solve_llt_in_place(lv, std::span<Scalar>(sol)).has_value());
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(static_cast<double>(sol[i]), static_cast<double>(ref_sol(static_cast<Eigen::Index>(i))), s_tol);
            }

            // Multi-RHS solve
            constexpr std::size_t nrhs = 3U;
            Mat b_mat(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(nrhs));
            for (std::size_t c = 0; c < nrhs; ++c)
            {
                for (std::size_t r = 0; r < n; ++r)
                {
                    b_mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                        static_cast<Scalar>(std::cos(0.21 * static_cast<double>((c * n) + r + 1U)));
                }
            }
            std::vector<Scalar> m_sol(b_mat.data(), b_mat.data() + (n * nrhs));
            ASSERT_TRUE(rfp_solve_llt_in_place(lv, MatrixMut<Scalar>(m_sol.data(), n, nrhs)).has_value());
            const Mat ref_m = llt.solve(b_mat);
            for (std::size_t c = 0; c < nrhs; ++c)
            {
                for (std::size_t r = 0; r < n; ++r)
                {
                    EXPECT_NEAR(
                        static_cast<double>(m_sol[(c * n) + r]),
                        static_cast<double>(ref_m(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c))),
                        s_tol
                    );
                }
            }

            // SYMV parity
            std::vector<Scalar> symv_out(n, Scalar{0});
            ASSERT_TRUE(
                rfp_symv(RfpView<Scalar>(rfp_a.data(), n), Scalar{1}, std::span<const Scalar>(rhs.data(), n), Scalar{0}, std::span<Scalar>(symv_out))
                    .has_value()
            );
            const Vec ref_symv = a_eig * rhs;
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(static_cast<double>(symv_out[i]), static_cast<double>(ref_symv(static_cast<Eigen::Index>(i))), s_tol);
            }

            // LOO inverse diagonal parity: diag(K^{-1})
            std::vector<double> rfp_q(n, 0.0);
            std::vector<Scalar> rfp_scratch(checked_rfp_size(n).value(), Scalar{0});
            ASSERT_TRUE(rfp_inv_diag_from_l(lv, RfpMut<Scalar>(rfp_scratch.data(), n), std::span<double>(rfp_q)).has_value());
            const Mat a_inv = llt.solve(Mat::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(
                    rfp_q[i],
                    static_cast<double>(a_inv(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i))),
                    s_tol
                );
            }
        }
    }

    TEST(RfpLinalgTest, ParityWithEigenDoubleAcrossOddAndEvenSizes)
    {
        verify_cholesky_solve_loo_symv_parity<double>();
    }

    TEST(RfpLinalgTest, ParityWithEigenFloatAcrossOddAndEvenSizes)
    {
        verify_cholesky_solve_loo_symv_parity<float>();
    }

    TEST(RfpLinalgTest, ZeroAllocationOnHotPathOperations)
    {
        constexpr std::size_t n = 33U;
        const auto a = make_rbf_gram_rfp<double>(n, 0.05);
        auto l = a;
        std::vector<double> rhs(n, 1.0);
        std::vector<double> out(n, 0.0);
        std::vector<double> inv_d(n, 0.0);
        std::vector<double> rfp_scratch(checked_rfp_size(n).value(), 0.0);
        std::vector<double> partials(n, 0.0);

        {
            const cxxgpr::test_support::NoAllocationScope scope;
            ASSERT_TRUE(rfp_copy(RfpView<double>(a.data(), n), RfpMut<double>(l.data(), n)).has_value());
            ASSERT_TRUE(rfp_add_to_diag(RfpMut<double>(l.data(), n), 1e-4).has_value());
            ASSERT_TRUE(rfp_cholesky_in_place(RfpMut<double>(l.data(), n)).has_value());
            const auto ld = rfp_log_det_from_l(RfpView<double>(l.data(), n));
            ASSERT_TRUE(ld.has_value());
            ASSERT_TRUE(rfp_solve_llt_in_place(RfpView<double>(l.data(), n), std::span<double>(rhs)).has_value());
            ASSERT_TRUE(rfp_symv(RfpView<double>(a.data(), n), 1.0, std::span<const double>(rhs), 0.0, std::span<double>(out)).has_value());
            ASSERT_TRUE(rfp_inv_diag_from_l(RfpView<double>(l.data(), n), RfpMut<double>(rfp_scratch.data(), n), std::span<double>(inv_d)).has_value());
            const double fr = rfp_frobenius(RfpView<double>(a.data(), n), RfpView<double>(a.data(), n), partials);
            EXPECT_GT(fr, 0.0);
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }
    }

    TEST(RfpLinalgTest, NegativeValidationAndNonSpdFailures)
    {
        constexpr std::size_t n = 4U;
        std::vector<double> bad_dense(n * n, 0.0);
        bad_dense[0] = -1.0;
        std::vector<double> arf(checked_rfp_size(n).value(), 0.0);
        ASSERT_TRUE(dense_lower_to_rfp(MatrixRef<double>(bad_dense.data(), n, n), RfpMut<double>(arf.data(), n)).has_value());

        const auto tried = rfp_try_cholesky_in_place(RfpMut<double>(arf.data(), n));
        ASSERT_TRUE(tried.has_value());
        EXPECT_FALSE(*tried);

        ASSERT_TRUE(dense_lower_to_rfp(MatrixRef<double>(bad_dense.data(), n, n), RfpMut<double>(arf.data(), n)).has_value());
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
