// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-05, REQ-11, DES-05, DES-10, DES-11, DES-13, DES-15, DES-16, DES-17
/// @file hotpath_ratchet_test.cpp
/// @brief RFP MLL、LeafCache、predict_into、loo_predict_into のゼロアロケーションホットパス・ラチェットテスト。

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/linalg/parallel.hpp"
#include "cxxgpr/workspace/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "allocation_audit.hpp"

namespace
{

    /// @brief `HotpathRatchetTest.ZeroAllocFactorMllLeafCachePredictAndLoo`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(HotpathRatchetTest, ZeroAllocFactorMllLeafCachePredictAndLoo)
    {
        constexpr std::size_t n = 16U;
        constexpr std::size_t m = 6U;
        constexpr std::size_t d = 2U;

        std::vector<double> x_train(n * d);
        std::vector<double> y_train(n);
        std::vector<float> x_f32(n * d);
        std::vector<float> y_f32(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = -1.5 + ((3.0 * static_cast<double>(i)) / static_cast<double>(n - 1U));
            x_train[i] = t;
            x_train[n + i] = 0.5 * std::sin(t);
            y_train[i] = std::cos(t) + (0.1 * x_train[n + i]);
            x_f32[i] = static_cast<float>(x_train[i]);
            x_f32[n + i] = static_cast<float>(x_train[n + i]);
            y_f32[i] = static_cast<float>(y_train[i]);
        }
        std::vector<double> x_query(m * d, 0.2);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
            * cxxgpr::KernelSpec(
                cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.9, 1.4}, cxxgpr::MaternNu::ThreeHalves).value()
            );

        // 1. ウォームアップ後の factor_and_mll のゼロアロケーション検証（Cached および Uncached）。
        {
            const auto compiled = spec.compile<float>();
            const auto lik = cxxgpr::GaussianLikelihood::create(0.1).value();
            const cxxgpr::MatrixRef<float> xf(x_f32.data(), n, d, n);
            for (const bool cache_dist : {true, false})
            {
                auto bufs = cxxgpr::FitBuffers::create(n, cache_dist).value();
                ASSERT_TRUE(cxxgpr::factor_and_mll(compiled, lik, xf, y_f32, bufs).has_value());
                const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
                ASSERT_TRUE(cxxgpr::factor_and_mll(compiled, lik, xf, y_f32, bufs).has_value());
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
        }

        // 2. ウォームアップ後の FittedGpr::predict_into のゼロアロケーション検証。
        {
            const cxxgpr::MatrixRef<double> xr(x_train.data(), n, d, n);
            const cxxgpr::MatrixRef<double> qr(x_query.data(), m, d, m);
            auto fitted =
                cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.1).value().factor(xr, y_train);
            ASSERT_TRUE(fitted.has_value());
            cxxgpr::Prediction<double> out;
            ASSERT_TRUE(fitted->predict_into(qr, out).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
            ASSERT_TRUE(fitted->predict_into(qr, out).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // 3. ウォームアップ後の FittedDistanceGpr::predict_into のゼロアロケーション検証。
        {
            std::vector<double> d2_train(n * n, 0.0);
            std::vector<double> d2_cross(n * m, 0.0);
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double dx = x_train[i] - x_train[j];
                    const double dy = x_train[n + i] - x_train[n + j];
                    d2_train[(j * n) + i] = (dx * dx) + (dy * dy);
                }
            }
            for (std::size_t j = 0; j < m; ++j)
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double dx = x_train[i] - x_query[j];
                    const double dy = x_train[n + i] - x_query[m + j];
                    d2_cross[(j * n) + i] = (dx * dx) + (dy * dy);
                }
            }
            const cxxgpr::ScalarDistance slot;
            const auto dk = slot.rbf(cxxgpr::RbfKernel::create(1.0).value());
            cxxgpr::DistanceSource ts;
            ts.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
            cxxgpr::DistanceSource cs;
            cs.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));

            auto fitted = cxxgpr::DistanceGpr(dk)
                              .with_optimizer(cxxgpr::optimizer::Fixed{})
                              .with_noise_variance(0.1)
                              .value()
                              .factor(ts, y_train);
            ASSERT_TRUE(fitted.has_value());
            cxxgpr::Prediction<double> out;
            ASSERT_TRUE(fitted->predict_into(cs, out).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
            ASSERT_TRUE(fitted->predict_into(cs, out).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // 4. ウォームアップ後の FittedDistanceGpr::predict_into (ARD DistanceSource) のゼロアロケーション検証。
        {
            std::vector<std::vector<double>> d2_tr(d, std::vector<double>(n * n, 0.0));
            std::vector<std::vector<double>> d2_cr(d, std::vector<double>(n * m, 0.0));
            std::vector<cxxgpr::MatrixRef<double>> tr_refs;
            std::vector<cxxgpr::MatrixRef<double>> cr_refs;
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                for (std::size_t j = 0U; j < n; ++j)
                {
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        const double diff = x_train[(dim * n) + i] - x_train[(dim * n) + j];
                        d2_tr[dim][(j * n) + i] = diff * diff;
                    }
                }
                for (std::size_t j = 0U; j < m; ++j)
                {
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        const double diff = x_train[(dim * n) + i] - x_query[(dim * m) + j];
                        d2_cr[dim][(j * n) + i] = diff * diff;
                    }
                }
                tr_refs.emplace_back(d2_tr[dim].data(), n, n, n);
                cr_refs.emplace_back(d2_cr[dim].data(), n, m, n);
            }
            const auto aslot = cxxgpr::ArdDistance::create(d).value();
            const auto adk =
                aslot.rbf_ard(cxxgpr::RbfArdKernel::create(std::array<double, 2>{0.9, 1.4}).value()).value();
            cxxgpr::DistanceSource ts;
            ts.bind_ard(aslot.slot(), tr_refs);
            cxxgpr::DistanceSource cs;
            cs.bind_ard(aslot.slot(), cr_refs);
            auto fitted = cxxgpr::DistanceGpr(adk)
                              .with_optimizer(cxxgpr::optimizer::Fixed{})
                              .with_noise_variance(0.1)
                              .value()
                              .factor(ts, y_train);
            ASSERT_TRUE(fitted.has_value());
            cxxgpr::Prediction<double> out;
            ASSERT_TRUE(fitted->predict_into(cs, out).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
            ASSERT_TRUE(fitted->predict_into(cs, out).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief 高次元（d = 40, n = 260）における座標・距離行列ホットパスのゼロアロケーションおよび増分更新ラチェット。
    TEST(HotpathRatchetTest, HighDimZeroAllocCoordDistanceAndIncrementalArd)
    {
        constexpr std::size_t n = 260U;  // L1 タイル境界 (256) を跨ぐサイズ
        constexpr std::size_t m = 12U;   // バッチ予測 (n2 > 8)
        constexpr std::size_t d = 40U;   // 32 < d <= 64（インライン ARD 差分バッファ拡張域）

        std::vector<double> x_f64(n * d);
        std::vector<double> y_f64(n);
        std::vector<float> x_f32(n * d);
        std::vector<float> y_f32(n);
        for (std::size_t dim = 0U; dim < d; ++dim)
        {
            for (std::size_t i = 0U; i < n; ++i)
            {
                const double v = (0.02 * static_cast<double>(((i * 5U) + (dim * 11U)) % 47U)) - 0.5;
                x_f64[(dim * n) + i] = v;
                x_f32[(dim * n) + i] = static_cast<float>(v);
            }
        }
        for (std::size_t i = 0U; i < n; ++i)
        {
            y_f64[i] = std::sin(0.1 * static_cast<double>(i));
            y_f32[i] = static_cast<float>(y_f64[i]);
        }
        std::vector<double> q_f64(m * d, 0.15);

        std::vector<double> ls(d, 1.2);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.1).value())
                * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(ls).value())
            + cxxgpr::KernelSpec(cxxgpr::LinearKernel::create(0.1).value());

        // 1. 高次元座標 ARD + Linear の factor_and_mll ゼロアロケーション検証
        {
            const auto compiled = spec.compile<float>();
            const auto lik = cxxgpr::GaussianLikelihood::create(0.1).value();
            const cxxgpr::MatrixRef<float> xf(x_f32.data(), n, d, n);
            auto bufs = cxxgpr::FitBuffers::create(n, false).value();
            ASSERT_TRUE(cxxgpr::factor_and_mll(compiled, lik, xf, y_f32, bufs).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
            ASSERT_TRUE(cxxgpr::factor_and_mll(compiled, lik, xf, y_f32, bufs).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // 2. 高次元座標 ARD の 40 次元同時変更 LeafCache 増分更新ゼロアロケーション検証（k_inline_ard_delta_cap = 64）
        {
            const auto ard_only = cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(ls).value()).compile<float>();
            const cxxgpr::MatrixRef<float> xf(x_f32.data(), n, d, n);
            auto bufs = cxxgpr::FitBuffers::create(n, false).value();
            bufs.core.nested.resize_rfp(ard_only.nested_depth(), n);
            cxxgpr::LeafCache<float> lcache;
            std::vector<double> params(d, 0.18);
            ASSERT_TRUE(lcache
                    .prime(ard_only, xf, nullptr, params, bufs.core.k_mut(), bufs.core.exp_mut(), bufs.core.nested)
                    .has_value());

            std::vector<double> params2(d, 0.25);
            std::vector<std::size_t> all_changed(d);
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                all_changed[dim] = dim;
            }
            auto ard_mod = ard_only;
            ASSERT_TRUE(ard_mod.set_params(params2).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
            ASSERT_TRUE(lcache
                    .evaluate_incremental(
                        ard_mod, xf, nullptr, params2, all_changed, d, bufs.core.k_mut(), bufs.core.exp_mut(),
                        bufs.core.nested, true
                    )
                    .has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // 3. 高次元バッチ予測 predict_into のゼロアロケーション検証
        {
            const cxxgpr::MatrixRef<double> xr(x_f64.data(), n, d, n);
            const cxxgpr::MatrixRef<double> qr(q_f64.data(), m, d, m);
            auto fitted =
                cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.1).value().factor(xr, y_f64);
            ASSERT_TRUE(fitted.has_value());
            cxxgpr::Prediction<double> out;
            ASSERT_TRUE(fitted->predict_into(qr, out).has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
            ASSERT_TRUE(fitted->predict_into(qr, out).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // 4. 距離行列渡し ARD（RFP 格納）のゼロアロケーション評価検証
        {
            constexpr std::size_t d_dist = 17U;
            std::vector<std::vector<float>> dmats(d_dist, std::vector<float>(n * n, 0.0F));
            std::vector<cxxgpr::MatrixRef<float>> refs;
            refs.reserve(d_dist);
            for (std::size_t dim = 0U; dim < d_dist; ++dim)
            {
                auto& mat = dmats[dim];
                for (std::size_t j = 0U; j < n; ++j)
                {
                    for (std::size_t i = j + 1U; i < n; ++i)
                    {
                        const float diff = x_f32[(dim * n) + i] - x_f32[(dim * n) + j];
                        const float v = diff * diff;
                        mat[(j * n) + i] = v;
                        mat[(i * n) + j] = v;
                    }
                }
                refs.emplace_back(mat.data(), n, n, n);
            }
            const auto adist = cxxgpr::ArdDistance::create(d_dist).value();
            const std::vector<double> ls_dist(d_dist, 1.3);
            const auto dk = adist.rbf_ard(cxxgpr::RbfArdKernel::create(ls_dist).value()).value();
            const auto compiled = dk.compile<float>();
            cxxgpr::DistanceSource src_dist;
            src_dist.bind_ard(adist.slot(), refs);
            const auto store = compiled.prepare_square(src_dist);
            ASSERT_TRUE(store.has_value());

            const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
            std::vector<float> out(rfp_len, 0.0F);
            std::vector<float> scratch(rfp_len, 0.0F);
            auto nested = compiled.make_rfp_nested_buffers(n);
            ASSERT_TRUE(compiled
                    .apply(
                        *store, std::nullopt, cxxgpr::RfpMut<float>(out.data(), n),
                        cxxgpr::RfpMut<float>(scratch.data(), n), nested
                    )
                    .has_value());
            const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
            ASSERT_TRUE(compiled
                    .apply(
                        *store, std::nullopt, cxxgpr::RfpMut<float>(out.data(), n),
                        cxxgpr::RfpMut<float>(scratch.data(), n), nested
                    )
                    .has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief テスト終了時に OpenMP 最大スレッド数を元の値へ復元する RAII ガード。
    class ScopedMaxThreadsGuard final
    {
    public:
        /// @brief 指定した最大スレッド数へ一時変更する。
        /// @param[in] threads 設定するスレッド数。
        explicit ScopedMaxThreadsGuard(std::size_t threads) noexcept
#ifdef _OPENMP
            :
            prev_(omp_get_max_threads())
#endif
        {
#ifdef _OPENMP
            omp_set_num_threads(static_cast<int>(threads));
#else
            (void)threads;
#endif
        }

        /// @brief コピー構築を禁止する。
        ScopedMaxThreadsGuard(const ScopedMaxThreadsGuard&) = delete;

        /// @brief コピー代入を禁止する。
        /// @return 自身の参照。
        ScopedMaxThreadsGuard& operator=(const ScopedMaxThreadsGuard&) = delete;

        /// @brief 退避していた最大スレッド数を復元する。
        ~ScopedMaxThreadsGuard() noexcept
        {
#ifdef _OPENMP
            omp_set_num_threads(prev_);
#endif
        }

    private:
#ifdef _OPENMP
        /// @brief 変更前の OpenMP 最大スレッド数。
        int prev_{1};
#endif
    };

    /// @brief 外側タイル並列 `predict_into` のスレッド数不変ビット決定性・ゼロ確保・事前組み立て改良・LOO `T22`
    /// タイル境界を検証する。
    TEST(HotpathRatchetTest, OuterTileParallelPredictDeterminismZeroAllocAndLooT22Tiles)
    {
        constexpr std::size_t m = 195U;  // 64列×3 + 端数3列（4列ブロック端数と外側4タイル並列を同時に通過）
        constexpr std::size_t d = 5U;
        const std::array<double, d> ls = {0.8, 1.1, 0.9, 1.3, 1.0};
        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
                * cxxgpr::KernelSpec(cxxgpr::RationalQuadraticArdKernel::create(ls, 1.5).value())
            + cxxgpr::KernelSpec(cxxgpr::PeriodicKernel::create(0.9, 1.6).value())
                * cxxgpr::KernelSpec(cxxgpr::LinearKernel::create(0.2).value())
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.02).value());

        for (const std::size_t n : {std::size_t{131U}, std::size_t{132U}})
        {
            std::vector<double> x_tr(n * d);
            std::vector<double> y_tr(n);
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t r = 0U; r < n; ++r)
                {
                    x_tr[(col * n) + r] =
                        -1.5 + ((3.0 * static_cast<double>(((r * 7U) + (col * 11U)) % n)) / static_cast<double>(n));
                }
            }
            for (std::size_t r = 0U; r < n; ++r)
            {
                y_tr[r] = std::sin(x_tr[r]) + (0.25 * std::cos(x_tr[n + r]));
            }

            std::vector<double> x_q(m * d);
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t r = 0U; r < m; ++r)
                {
                    x_q[(col * m) + r] =
                        -1.4 + ((2.8 * static_cast<double>(((r * 5U) + (col * 13U)) % m)) / static_cast<double>(m));
                }
            }
            const cxxgpr::MatrixRef<double> xr(x_tr.data(), n, d, n);
            const cxxgpr::MatrixRef<double> qr(x_q.data(), m, d, m);

            // 1. 通常混合精度モデル（事前組み立て RFP 反復改良 + 外側タイル並列予測 + LOO T22 64行タイル境界）
            auto fitted =
                cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.08).value().factor(xr, y_tr);
            ASSERT_TRUE(fitted.has_value()) << fitted.error().message();

            cxxgpr::Prediction<double> pred_1t;
            {
                const ScopedMaxThreadsGuard g1(1U);
                ASSERT_TRUE(fitted->predict_into(qr, pred_1t).has_value());
            }

            for (const std::size_t nt : {std::size_t{2U}, std::size_t{4U}})
            {
                const ScopedMaxThreadsGuard g_nt(nt);
                cxxgpr::Prediction<double> pred_nt;
                ASSERT_TRUE(fitted->predict_into(qr, pred_nt).has_value());
                {
                    const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
                    ASSERT_TRUE(fitted->predict_into(qr, pred_nt).has_value());
                    EXPECT_EQ(audit.delta_allocations(), 0U) << "n=" << n << " nt=" << nt;
                }
                for (std::size_t j = 0U; j < m; ++j)
                {
                    EXPECT_EQ(
                        std::bit_cast<std::uint64_t>(pred_1t.mean[j]), std::bit_cast<std::uint64_t>(pred_nt.mean[j])
                    ) << "mean j="
                      << j << " nt=" << nt;
                    EXPECT_EQ(
                        std::bit_cast<std::uint64_t>(pred_1t.variance[j]),
                        std::bit_cast<std::uint64_t>(pred_nt.variance[j])
                    ) << "var j="
                      << j << " nt=" << nt;
                }
            }

            // LOO の T22 タイル境界 (k = 65 / 66 > 64) 精度を末尾サンプルの厳密再学習と照合する。
            const auto loo = fitted->loo_predict();
            ASSERT_TRUE(loo.has_value());
            for (const std::size_t holdout : {std::size_t{0U}, n / 2U, n - 1U})
            {
                std::vector<double> x_sub((n - 1U) * d);
                std::vector<double> y_sub(n - 1U);
                std::vector<double> x_one(d);
                for (std::size_t col = 0U; col < d; ++col)
                {
                    x_one[col] = x_tr[(col * n) + holdout];
                    std::size_t dst_r = 0U;
                    for (std::size_t r = 0U; r < n; ++r)
                    {
                        if (r != holdout)
                        {
                            x_sub[(col * (n - 1U)) + dst_r] = x_tr[(col * n) + r];
                            ++dst_r;
                        }
                    }
                }
                std::size_t dst_y = 0U;
                for (std::size_t r = 0U; r < n; ++r)
                {
                    if (r != holdout)
                    {
                        y_sub[dst_y++] = y_tr[r];
                    }
                }
                const auto sub_fit =
                    cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.08).value().factor(
                        cxxgpr::MatrixRef<double>(x_sub.data(), n - 1U, d, n - 1U), y_sub
                    );
                ASSERT_TRUE(sub_fit.has_value());
                const auto sub_pred = sub_fit->predict(cxxgpr::MatrixRef<double>(x_one.data(), 1U, d, 1U));
                ASSERT_TRUE(sub_pred.has_value());
                EXPECT_NEAR(loo->mean[holdout], sub_pred->mean[0], 5.0e-4) << "n=" << n << " holdout=" << holdout;
                EXPECT_NEAR(loo->variance[holdout], sub_pred->variance[0], 5.0e-4)
                    << "n=" << n << " holdout=" << holdout;
            }
        }

        // 2. 悪条件グラム行列でのゼロコピー f64 フォールバック + 外側タイル並列 f64 フォールバック予測
        {
            constexpr std::size_t n_ill = 96U;
            std::vector<double> x_ill(n_ill * 1U);
            std::vector<double> y_ill(n_ill);
            for (std::size_t i = 0U; i < n_ill; ++i)
            {
                x_ill[i] = 1.0e-4 * static_cast<double>(i);
                y_ill[i] = std::sin(10.0 * x_ill[i]);
            }
            std::vector<double> q_ill(m * 1U);
            for (std::size_t j = 0U; j < m; ++j)
            {
                q_ill[j] = 5.0e-5 * static_cast<double>(j);
            }
            const auto rbf_wide = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(5.0).value());
            auto fb_fitted = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(rbf_wide).with_noise_variance(2.0e-5).value().factor(
                cxxgpr::MatrixRef<double>(x_ill.data(), n_ill, 1U, n_ill), y_ill
            );
            ASSERT_TRUE(fb_fitted.has_value());
            const cxxgpr::MatrixRef<double> q_ill_ref(q_ill.data(), m, 1U, m);

            cxxgpr::Prediction<double> fb_1t;
            {
                const ScopedMaxThreadsGuard g1(1U);
                ASSERT_TRUE(fb_fitted->predict_into(q_ill_ref, fb_1t).has_value());
            }
            {
                const ScopedMaxThreadsGuard g4(4U);
                cxxgpr::Prediction<double> fb_4t;
                ASSERT_TRUE(fb_fitted->predict_into(q_ill_ref, fb_4t).has_value());
                {
                    const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
                    ASSERT_TRUE(fb_fitted->predict_into(q_ill_ref, fb_4t).has_value());
                    EXPECT_EQ(audit.delta_allocations(), 0U);
                }
                for (std::size_t j = 0U; j < m; ++j)
                {
                    EXPECT_EQ(std::bit_cast<std::uint64_t>(fb_1t.mean[j]), std::bit_cast<std::uint64_t>(fb_4t.mean[j]));
                    EXPECT_EQ(
                        std::bit_cast<std::uint64_t>(fb_1t.variance[j]), std::bit_cast<std::uint64_t>(fb_4t.variance[j])
                    );
                }
            }
        }

        // 3. DistanceGpr (float ARD DistanceSource -> SIMD f64 昇格 + 外側タイル並列予測) の決定性とゼロ確保
        {
            constexpr std::size_t n = 131U;
            std::vector<float> x_tr(n * d);
            std::vector<float> x_q(m * d);
            std::vector<double> y_tr(n);
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t r = 0U; r < n; ++r)
                {
                    x_tr[(col * n) + r] = -1.0F + (0.015F * static_cast<float>(((r * 3U) + (col * 5U)) % n));
                }
                for (std::size_t r = 0U; r < m; ++r)
                {
                    x_q[(col * m) + r] = -0.9F + (0.01F * static_cast<float>(((r * 7U) + (col * 3U)) % m));
                }
            }
            for (std::size_t r = 0U; r < n; ++r)
            {
                y_tr[r] = std::cos(static_cast<double>(x_tr[r])) + (0.2 * static_cast<double>(x_tr[n + r]));
            }

            std::vector<std::vector<float>> d2_tr(d, std::vector<float>(n * n, 0.0F));
            std::vector<std::vector<float>> d2_cr(d, std::vector<float>(n * m, 0.0F));
            std::vector<cxxgpr::MatrixRef<float>> tr_refs;
            std::vector<cxxgpr::MatrixRef<float>> cr_refs;
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t j = 0U; j < n; ++j)
                {
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        const float diff = x_tr[(col * n) + i] - x_tr[(col * n) + j];
                        d2_tr[col][(j * n) + i] = diff * diff;
                    }
                }
                for (std::size_t j = 0U; j < m; ++j)
                {
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        const float diff = x_tr[(col * n) + i] - x_q[(col * m) + j];
                        d2_cr[col][(j * n) + i] = diff * diff;
                    }
                }
                tr_refs.emplace_back(d2_tr[col].data(), n, n, n);
                cr_refs.emplace_back(d2_cr[col].data(), n, m, n);
            }

            const auto aslot = cxxgpr::ArdDistance::create(d).value();
            const auto adk =
                aslot.rational_quadratic_ard(cxxgpr::RationalQuadraticArdKernel::create(ls, 1.3).value()).value();
            cxxgpr::DistanceSource ts;
            ts.bind_ard(aslot.slot(), tr_refs);
            cxxgpr::DistanceSource cs;
            cs.bind_ard(aslot.slot(), cr_refs);

            auto dfitted = cxxgpr::DistanceGpr(adk)
                               .with_optimizer(cxxgpr::optimizer::Fixed{})
                               .with_noise_variance(0.08)
                               .value()
                               .factor(ts, y_tr);
            ASSERT_TRUE(dfitted.has_value());

            cxxgpr::Prediction<double> dpred_1t;
            {
                const ScopedMaxThreadsGuard g1(1U);
                ASSERT_TRUE(dfitted->predict_into(cs, dpred_1t).has_value());
            }
            {
                const ScopedMaxThreadsGuard g4(4U);
                cxxgpr::Prediction<double> dpred_4t;
                ASSERT_TRUE(dfitted->predict_into(cs, dpred_4t).has_value());
                {
                    const cxxgpr::test_support::NoAllocationScope audit(cxxgpr::test_support::AuditMode::CppOnly);
                    ASSERT_TRUE(dfitted->predict_into(cs, dpred_4t).has_value());
                    EXPECT_EQ(audit.delta_allocations(), 0U);
                }
                for (std::size_t j = 0U; j < m; ++j)
                {
                    EXPECT_EQ(
                        std::bit_cast<std::uint64_t>(dpred_1t.mean[j]), std::bit_cast<std::uint64_t>(dpred_4t.mean[j])
                    ) << "dist mean j="
                      << j;
                    EXPECT_EQ(
                        std::bit_cast<std::uint64_t>(dpred_1t.variance[j]),
                        std::bit_cast<std::uint64_t>(dpred_4t.variance[j])
                    ) << "dist var j="
                      << j;
                }
            }
        }
    }

#ifdef NDEBUG
    /// @brief Release ビルドにおける高次元 ARD（座標渡し・距離行列渡し）の性能後退検知ラチェット。
    TEST(HotpathRatchetTest, HighDimArdPerformanceRatchet)
    {
        constexpr std::size_t n = 512U;
        constexpr std::size_t d = 32U;
        std::vector<float> x_f32(n * d);
        for (std::size_t dim = 0U; dim < d; ++dim)
        {
            for (std::size_t i = 0U; i < n; ++i)
            {
                x_f32[(dim * n) + i] = 0.02F * static_cast<float>(((i * 7U) + (dim * 13U)) % 53U);
            }
        }
        const cxxgpr::MatrixRef<float> xf(x_f32.data(), n, d, n);
        const std::vector<double> ls(d, 1.5);
        const std::size_t rfp_len = cxxgpr::checked_rfp_size(n).value();
        std::vector<float> out(rfp_len, 0.0F);
        std::vector<float> scratch(rfp_len, 0.0F);

        auto measure_median_ms = [](auto&& fn)
        {
            fn();  // warmup
            std::array<double, 5> samples{};
            for (double& s : samples)
            {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                const auto t1 = std::chrono::steady_clock::now();
                s = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            std::ranges::sort(samples);
            return samples[2U];
        };

        // 1. 座標渡し ARD (n=512, d=32): 実測 ~0.15 ms に対し 15 ms 上限で大幅な性能後退を検知
        {
            const auto ck = cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(ls).value()).compile<float>();
            auto nested = ck.make_rfp_nested_buffers(n);
            const double med_ms = measure_median_ms([&]()
            {
                ASSERT_TRUE(ck
                        .apply_points(
                            xf, cxxgpr::RfpMut<float>(out.data(), n), cxxgpr::RfpMut<float>(scratch.data(), n), nested
                        )
                        .has_value());
            });
            EXPECT_LT(med_ms, 15.0);
        }

        // 2. 距離行列渡し ARD (n=512, d=32, RFP 格納): 実測 ~0.25 ms に対し 15 ms 上限で gather 後退を検知
        {
            std::vector<std::vector<float>> dmats(d, std::vector<float>(n * n, 0.0F));
            std::vector<cxxgpr::MatrixRef<float>> refs;
            refs.reserve(d);
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                auto& mat = dmats[dim];
                for (std::size_t j = 0U; j < n; ++j)
                {
                    for (std::size_t i = j + 1U; i < n; ++i)
                    {
                        const float diff = x_f32[(dim * n) + i] - x_f32[(dim * n) + j];
                        const float v = diff * diff;
                        mat[(j * n) + i] = v;
                        mat[(i * n) + j] = v;
                    }
                }
                refs.emplace_back(mat.data(), n, n, n);
            }
            const auto adist = cxxgpr::ArdDistance::create(d).value();
            const auto dk = adist.rbf_ard(cxxgpr::RbfArdKernel::create(ls).value()).value();
            const auto ck = dk.compile<float>();
            cxxgpr::DistanceSource src_dist;
            src_dist.bind_ard(adist.slot(), refs);
            const auto store = ck.prepare_square(src_dist);
            ASSERT_TRUE(store.has_value());
            auto nested = ck.make_rfp_nested_buffers(n);
            const double med_ms = measure_median_ms([&]()
            {
                ASSERT_TRUE(ck
                        .apply(
                            *store, std::nullopt, cxxgpr::RfpMut<float>(out.data(), n),
                            cxxgpr::RfpMut<float>(scratch.data(), n), nested
                        )
                        .has_value());
            });
            EXPECT_LT(med_ms, 15.0);
        }
    }
#endif

}  // namespace
