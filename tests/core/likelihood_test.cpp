// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-02, REQ-06, REQ-11, DES-01, DES-04
/// @file likelihood_test.cpp
/// @brief GaussianLikelihood のパラメータ境界、微分、およびゼロアロケーション呼び出しの単体テスト。
/// @details 線形・対数ノイズ分散からの構築、不正および範囲外ノイズパラメータの拒否、set_params() の
/// 原子的失敗保証、非正規化数の扱い、中心有限差分に対する解析的対数空間勾配、
/// およびゼロアロケーション実行を検証する。

#include "cxxgpr/core/likelihood.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>

#include "allocation_audit.hpp"

namespace
{

    /// @brief 線形ノイズ分散および対数ノイズ分散からの GaussianLikelihood 構築を検証する。
    /// @details noise_variance()、log_noise_variance()、default_positive() 境界、num_params() == 1、
    /// および from_log_noise_variance() との往復等価性を確認する。
    TEST(GaussianLikelihoodTest, ConstructAndInspectDefaultBounds)
    {
        const auto lik = cxxgpr::GaussianLikelihood::create(0.25);
        ASSERT_TRUE(lik.has_value());
        EXPECT_DOUBLE_EQ(lik->noise_variance(), 0.25);
        EXPECT_NEAR(lik->log_noise_variance(), std::log(0.25), 1e-12);
        EXPECT_EQ(lik->bounds(), cxxgpr::Interval::default_positive());
        EXPECT_EQ(lik->num_params(), 1U);

        // log(0.25) からの構築は同一のノイズ分散を復元する必要がある。
        const auto from_log = cxxgpr::GaussianLikelihood::from_log_noise_variance(std::log(0.25));
        ASSERT_TRUE(from_log.has_value());
        EXPECT_NEAR(from_log->noise_variance(), lik->noise_variance(), 1e-12);
    }

    /// @brief 不正値および範囲外ノイズが適切に失敗することを検証する負の対照テスト。
    /// @details 非正・非有限・exp オーバーフロー／アンダーフロー入力に対する InvalidNoiseVariance と、
    /// 既定境界 (1e-5, 1e5) 外の正の有限値に対する InvalidInterval を確認する。
    TEST(GaussianLikelihoodTest, RejectsInvalidValuesAndOutOfBoundsValues)
    {
        // ゼロ、負値、NaN、+/-Inf は区間境界より先に正値性・有限性検査で失敗する。
        for (const double bad :
            {0.0, -0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity()})
        {
            const auto err = cxxgpr::GaussianLikelihood::create(bad);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::InvalidNoiseVariance);
        }

        // 正かつ有限だが、既定の開区間 (1e-5, 1e5) の範囲外。
        for (const double out : {1e-5, 1e-6, 1e5, 1e6})
        {
            const auto err = cxxgpr::GaussianLikelihood::create(out);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        }

        // 非有限の対数分散、または exp() がアンダーフロー／オーバーフローする大きさの値は確実に失敗する必要がある。
        for (const double bad_log :
            {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity(), 800.0, -800.0})
        {
            const auto err = cxxgpr::GaussianLikelihood::from_log_noise_variance(bad_log);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::InvalidNoiseVariance);
        }

        const auto log_out = cxxgpr::GaussianLikelihood::from_log_noise_variance(std::log(1e-6));
        ASSERT_FALSE(log_out.has_value());
        EXPECT_EQ(log_out.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
    }

    /// @brief パラメータ取得・設定の往復、境界更新、および原子的失敗保持を検証する。
    /// @details with_bounds() が現在値を含まない区間を拒否すること、get_params() が LengthMismatch 時に
    /// 呼び出し側バッファを書き換えないこと、失敗した set_params() が状態を不変に保つことを確認する。
    TEST(GaussianLikelihoodTest, ParameterRoundtripAndAtomicFailure)
    {
        const auto bounded_iv = cxxgpr::Interval::create(1e-3, 1.0);
        ASSERT_TRUE(bounded_iv.has_value());
        const auto base = cxxgpr::GaussianLikelihood::create(0.5);
        ASSERT_TRUE(base.has_value());

        auto lik = base->with_bounds(*bounded_iv);
        ASSERT_TRUE(lik.has_value());
        EXPECT_EQ(lik->bounds(), *bounded_iv);

        // 現在値が新しい区間の外にある場合は確実に失敗する必要がある。
        const auto too_narrow = cxxgpr::Interval::create(1e-3, 0.25);
        ASSERT_TRUE(too_narrow.has_value());
        const auto bad_bounds = lik->with_bounds(*too_narrow);
        ASSERT_FALSE(bad_bounds.has_value());
        EXPECT_EQ(bad_bounds.error().code(), cxxgpr::GprErrorCode::InvalidInterval);

        std::array<double, 1> theta{0.0};
        ASSERT_TRUE(lik->get_params(theta).has_value());
        EXPECT_NEAR(theta[0], std::log(0.5), 1e-12);

        // 長さ不一致の出力バッファは呼び出し側の番兵値を上書きせずに失敗する必要がある。
        std::array<double, 2> wrong_out{42.0, 99.0};
        const auto get_err = lik->get_params(wrong_out);
        ASSERT_FALSE(get_err.has_value());
        EXPECT_EQ(get_err.error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        EXPECT_DOUBLE_EQ(wrong_out[0], 42.0);

        std::array<cxxgpr::Interval, 1> bounds_out{cxxgpr::Interval::default_positive()};
        ASSERT_TRUE(lik->bounds_into(bounds_out).has_value());
        EXPECT_EQ(bounds_out[0], *bounded_iv);

        // 成功する更新。
        const std::array<double, 1> next_theta{std::log(0.25)};
        ASSERT_TRUE(lik->set_params(next_theta).has_value());
        EXPECT_NEAR(lik->noise_variance(), 0.25, 1e-12);

        // 失敗した更新は *lik を変更せずに残す必要がある。
        const std::array<double, 2> bad_len{0.0, 0.0};
        const auto err_len = lik->set_params(bad_len);
        ASSERT_FALSE(err_len.has_value());
        EXPECT_EQ(err_len.error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        EXPECT_NEAR(lik->noise_variance(), 0.25, 1e-12);

        const std::array<double, 1> underflow{-800.0};
        const auto err_underflow = lik->set_params(underflow);
        ASSERT_FALSE(err_underflow.has_value());
        EXPECT_EQ(err_underflow.error().code(), cxxgpr::GprErrorCode::InvalidNoiseVariance);
        EXPECT_NEAR(lik->noise_variance(), 0.25, 1e-12);

        const std::array<double, 1> outside{std::numbers::ln2};
        const auto err_outside = lik->set_params(outside);
        ASSERT_FALSE(err_outside.has_value());
        EXPECT_EQ(err_outside.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        EXPECT_NEAR(lik->noise_variance(), 0.25, 1e-12);
    }

    /// @brief 拡張された境界内で正の IEEE 754 非正規化数ノイズ分散が許容されることを検証する。
    /// @details (0.0, 1.0) 内で log(sigma_n^2) = -740 を設定し、結果の分散が正・有限・非正規化数であることを
    /// 確認し、既定境界では引き続き範囲外として拒否されることも確認する。
    TEST(GaussianLikelihoodTest, KeepsSubnormalNoiseInsideWidenedBounds)
    {
        const auto wide = cxxgpr::Interval::create(0.0, 1.0);
        ASSERT_TRUE(wide.has_value());
        const auto base = cxxgpr::GaussianLikelihood::create(0.5);
        ASSERT_TRUE(base.has_value());
        auto lik = base->with_bounds(*wide);
        ASSERT_TRUE(lik.has_value());

        // exp(-740) は DBL_MIN（約 2.2e-308）を下回り、正の IEEE 754 非正規化数範囲に入る。
        const std::array<double, 1> subnormal_theta{-740.0};
        ASSERT_TRUE(lik->set_params(subnormal_theta).has_value());
        const double noise = lik->noise_variance();
        EXPECT_GT(noise, 0.0);
        EXPECT_TRUE(std::isfinite(noise));
        EXPECT_FALSE(std::isnormal(noise));

        // 既定境界 (1e-5, 1e5) は非正規化数ノイズを非有限ではなく範囲外として拒否する。
        const auto rejected_default = cxxgpr::GaussianLikelihood::create(noise);
        ASSERT_FALSE(rejected_default.has_value());
        EXPECT_EQ(rejected_default.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
    }

    /// @brief 対角ノイズ加算および有限差分に対する解析的対数分散微分を検証する。
    /// @details add_noise_diag()、d(sigma_n^2)/d(log(sigma_n^2)) == sigma_n^2（および非ゼロ添字の拒否）を
    /// 確認し、中心有限差分オラクルに対して検証する。
    TEST(GaussianLikelihoodTest, AddNoiseDiagAndGradientMatchExactDerivativeAndFiniteDiff)
    {
        const double variance = 0.25;
        const auto lik = cxxgpr::GaussianLikelihood::create(variance);
        ASSERT_TRUE(lik.has_value());

        std::array<double, 3> diag{1.0, 2.0, 3.0};
        lik->add_noise_diag(diag);
        EXPECT_NEAR(diag[0], 1.25, 1e-12);
        EXPECT_NEAR(diag[1], 2.25, 1e-12);
        EXPECT_NEAR(diag[2], 3.25, 1e-12);

        // theta = log(sigma_n^2) なので、dK/dtheta = sigma_n^2 I である（2 * sigma_n I ではない）。
        std::array<double, 2> grad{0.0, 0.0};
        ASSERT_TRUE(lik->noise_grad_diag(grad, 0).has_value());
        EXPECT_NEAR(grad[0], variance, 1e-12);
        EXPECT_NEAR(grad[1], variance, 1e-12);
        EXPECT_GT(std::abs(grad[0] - (2.0 * std::sqrt(variance))), 0.1);

        // 非ゼロのパラメータ添字は grad を変更せずに IndexOutOfRange を返す必要がある。
        const auto idx_err = lik->noise_grad_diag(grad, 1);
        ASSERT_FALSE(idx_err.has_value());
        EXPECT_EQ(idx_err.error().code(), cxxgpr::GprErrorCode::IndexOutOfRange);
        EXPECT_NEAR(grad[0], variance, 1e-12);

        // 対数空間での中心有限差分に対して検証する。
        const auto probe = cxxgpr::GaussianLikelihood::from_log_noise_variance(-1.5);
        ASSERT_TRUE(probe.has_value());
        const double theta = probe->log_noise_variance();
        const double step = 1e-6;
        const auto plus = cxxgpr::GaussianLikelihood::from_log_noise_variance(theta + step);
        const auto minus = cxxgpr::GaussianLikelihood::from_log_noise_variance(theta - step);
        ASSERT_TRUE(plus.has_value());
        ASSERT_TRUE(minus.has_value());
        const double fd = (plus->noise_variance() - minus->noise_variance()) / (2.0 * step);

        std::array<double, 1> fd_check{0.0};
        ASSERT_TRUE(probe->noise_grad_diag(fd_check, 0).has_value());
        EXPECT_NEAR(fd_check[0], fd, 1e-10);
        EXPECT_NEAR(fd_check[0], probe->noise_variance(), 1e-12);
    }

    /// @brief GaussianLikelihood のすべてのホットパス操作がヒープメモリを一切確保しないことを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内で get_params、set_params、bounds_into、
    /// add_noise_diag、noise_grad_diag を実行し、確保増分ゼロを表明する。
    TEST(GaussianLikelihoodTest, HotPathOperationsAllocateZero)
    {
        auto lik = cxxgpr::GaussianLikelihood::create(0.2);
        ASSERT_TRUE(lik.has_value());

        std::array<double, 1> params{0.0};
        const std::array<double, 1> updated{std::log(0.3)};
        std::array<cxxgpr::Interval, 1> ivs{cxxgpr::Interval::default_positive()};
        std::array<double, 4> diag{1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> grad{0.0, 0.0, 0.0, 0.0};

        std::size_t delta = 1;
        bool all_ok = false;
        // GTest のメモリ確保を起こさずに 1 つのスコープ内で全パラメータ・対角操作を監査する。
        {
            cxxgpr::test_support::NoAllocationScope scope(cxxgpr::test_support::AuditMode::CppOnly);
            const bool ok1 = lik->get_params(params).has_value();
            const bool ok2 = lik->set_params(updated).has_value();
            const bool ok3 = lik->bounds_into(ivs).has_value();
            lik->add_noise_diag(diag);
            const bool ok4 = lik->noise_grad_diag(grad, 0).has_value();
            cxxgpr::test_support::touch_for_test(diag.data());
            cxxgpr::test_support::touch_for_test(grad.data());
            all_ok = ok1 && ok2 && ok3 && ok4;
            delta = scope.delta_allocations();
        }
        EXPECT_TRUE(all_ok);
        EXPECT_EQ(delta, 0U);
        EXPECT_NEAR(grad[0], 0.3, 1e-12);
    }

    /// @brief 2 引数 GaussianLikelihood::create が既定と互いに素な境界内で構築できることを検証する。
    /// @details Interval::default_positive() 外のノイズ分散をカスタム正境界内で直接構築できることを保証し、
    /// 範囲外エラーと非正／非有限エラーの区別を検証する。
    TEST(GaussianLikelihoodTest, ConstructWithinCustomBoundsDisjointFromDefault)
    {
        // Spec: DES-01, FMT-03
        const auto disjoint = cxxgpr::Interval::create(1e-20, 1e-8);
        ASSERT_TRUE(disjoint.has_value());

        const auto lik = cxxgpr::GaussianLikelihood::create(1e-10, *disjoint);
        ASSERT_TRUE(lik.has_value()) << lik.error().message();
        EXPECT_DOUBLE_EQ(lik->noise_variance(), 1e-10);
        EXPECT_EQ(lik->bounds(), *disjoint);

        for (const double bad_range : {1e-20, 1e-8, 1e-5})
        {
            const auto out = cxxgpr::GaussianLikelihood::create(bad_range, *disjoint);
            ASSERT_FALSE(out.has_value());
            EXPECT_EQ(out.error().code(), cxxgpr::GprErrorCode::InvalidInterval);
        }

        for (const double bad_val :
            {0.0, -1e-10, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        {
            const auto bad = cxxgpr::GaussianLikelihood::create(bad_val, *disjoint);
            ASSERT_FALSE(bad.has_value());
            EXPECT_EQ(bad.error().code(), cxxgpr::GprErrorCode::InvalidNoiseVariance);
        }
    }

}  // namespace
