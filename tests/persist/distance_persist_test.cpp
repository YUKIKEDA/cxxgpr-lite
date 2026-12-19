// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-05, REQ-12, DES-21, FMT-01, FMT-02, FMT-03, FMT-04, FMT-05, FMT-07, FMT-08, FMT-09
/// @file distance_persist_test.cpp
/// @brief FittedDistanceGpr / LoadedDistanceGpr の永続化往復、再学習、モード検証テスト。

#include "cxxgpr/persist/persist.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

    /// @brief `TempDir` の状態と補助操作を保持する内部型。
    struct TempDir
    {
        /// @brief `path` を保持するメンバまたは定数。
        std::filesystem::path path;

        /// @brief `TempDir` インスタンスを構築する。
        /// @param[in] name `name` パラメータ。
        explicit TempDir(const std::string& name) :
            path(std::filesystem::temp_directory_path() / ("cxxgpr_lite_" + name))
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
            std::filesystem::create_directories(path, ec);
        }

        /// @brief `TempDir` の管理リソースを破棄する。
        ~TempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

    /// @brief `pairwise_sq_dist_1d` を実行する。
    /// @param[in] a `a` パラメータ。
    /// @param[in] b `b` パラメータ。
    /// @return `pairwise_sq_dist_1d` の計算結果。
    std::vector<double> pairwise_sq_dist_1d(const std::vector<double>& a, const std::vector<double>& b)
    {
        std::vector<double> d2(a.size() * b.size(), 0.0);
        for (std::size_t j = 0; j < b.size(); ++j)
        {
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                const double diff = a[i] - b[j];
                d2[(j * a.size()) + i] = diff * diff;
            }
        }
        return d2;
    }

    /// @brief `DistancePersistTest.DistanceOnlyRoundTripRefitAndIntoFittedSaved`
    /// の動作・境界条件・契約を検証するテストケース。
    TEST(DistancePersistTest, DistanceOnlyRoundTripRefitAndIntoFittedSaved)
    {
        TempDir dir("dist_persist_only");

        const std::vector<double> x_train{0.0, 0.4, 0.9, 1.4, 2.0, 2.6, 3.1, 3.8};
        const std::vector<double> x_query{0.6, 1.7, 2.9};
        const std::vector<double> y_train{0.1, 0.5, 0.9, 1.0, 0.8, 0.3, -0.2, -0.6};
        const std::size_t n = x_train.size();
        const std::size_t m = x_query.size();

        const auto d2_train = pairwise_sq_dist_1d(x_train, x_train);
        const auto d2_cross = pairwise_sq_dist_1d(x_train, x_query);

        const cxxgpr::ScalarDistance slot;
        const auto dkernel = cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::ConstantKernel::create(1.1).value())
            * slot.rbf(cxxgpr::RbfKernel::create(0.9).value());

        cxxgpr::DistanceSource train_src;
        train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
        cxxgpr::DistanceSource cross_src;
        cross_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));

        auto fitted =
            cxxgpr::DistanceGpr(dkernel)
                .with_optimizer(cxxgpr::optimizer::FastSimulatedAnnealing{}.with_seed(7ULL).with_max_iterations(120U))
                .with_noise_variance(0.05)
                .value()
                .fit(train_src, y_train);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();

        ASSERT_TRUE(cxxgpr::persist::save(*fitted, dir.path).has_value());

        // モード不一致は確実に失敗する必要がある。
        EXPECT_FALSE(cxxgpr::persist::LoadedDistanceGpr<cxxgpr::WithPoints>::load(dir.path).has_value());

        auto loaded = cxxgpr::persist::LoadedDistanceGpr<cxxgpr::DistanceOnly>::load(dir.path);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message();

        const auto loaded_slot = loaded->kernel().slots().at(0).id;
        cxxgpr::DistanceSource loaded_cross_src;
        loaded_cross_src.bind_scalar(loaded_slot, cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));
        cxxgpr::DistanceSource loaded_train_src;
        loaded_train_src.bind_scalar(loaded_slot, cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
        auto orig_pred = fitted->predict(cross_src);
        auto load_pred = loaded->predict(loaded_cross_src);
        ASSERT_TRUE(orig_pred.has_value() && load_pred.has_value());
        for (std::size_t j = 0; j < m; ++j)
        {
            EXPECT_NEAR(load_pred->mean[j], orig_pred->mean[j], 1e-6);
            EXPECT_NEAR(load_pred->variance[j], orig_pred->variance[j], 1e-6);
        }

        auto orig_loo = fitted->loo_predict();
        auto load_loo = loaded->loo_predict();
        ASSERT_TRUE(orig_loo.has_value() && load_loo.has_value());
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(load_loo->mean[i], orig_loo->mean[i], 1e-6);
            EXPECT_NEAR(load_loo->variance[i], orig_loo->variance[i], 1e-6);
        }

        // 再学習して再保存する。
        auto y_train2 = y_train;
        y_train2[0] += 0.3;
        auto refitted = loaded->refit(loaded_train_src, y_train2);
        ASSERT_TRUE(refitted.has_value()) << refitted.error().message();
        TempDir dir2("dist_persist_only_resave");
        ASSERT_TRUE(cxxgpr::persist::save(*refitted, dir2.path).has_value());

        // 型付き FittedDistanceGpr を復元する。
        auto typed = loaded->into_fitted_saved<cxxgpr::optimizer::FastSimulatedAnnealing>();
        ASSERT_TRUE(typed.has_value()) << typed.error().message();
    }

    /// @brief `DistancePersistTest.WithPointsRoundTrip` の動作・境界条件・契約を検証するテストケース。
    TEST(DistancePersistTest, WithPointsRoundTrip)
    {
        TempDir dir("dist_persist_with_points");

        const std::vector<double> x_train{0.0, 0.5, 1.0, 1.5, 2.0, 2.5};
        const std::vector<double> x_query{0.25, 1.25};
        const std::vector<double> y_train{1.0, 1.5, 1.2, 0.6, 0.1, -0.3};
        const std::size_t n = x_train.size();
        const std::size_t m = x_query.size();

        const auto d2_train = pairwise_sq_dist_1d(x_train, x_train);
        const auto d2_cross = pairwise_sq_dist_1d(x_train, x_query);

        const cxxgpr::ScalarDistance slot;
        const auto dkernel = slot.matern(cxxgpr::MaternKernel::create(1.0, cxxgpr::MaternNu::ThreeHalves).value())
            + cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.8).value());

        cxxgpr::DistanceSource train_src;
        train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
        cxxgpr::DistanceSource cross_src;
        cross_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));

        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, 1U, n);
        const cxxgpr::MatrixRef<double> xq_ref(x_query.data(), m, 1U, m);

        auto fitted = cxxgpr::DistanceGpr(dkernel)
                          .with_input_transform(cxxgpr::transform::StandardizeInput{})
                          .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                          .with_noise_variance(0.05)
                          .value()
                          .factor(train_src, x_ref, y_train);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();

        ASSERT_TRUE(cxxgpr::persist::save(*fitted, dir.path).has_value());
        auto loaded = cxxgpr::persist::LoadedDistanceGpr<cxxgpr::WithPoints>::load(dir.path);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message();

        const auto loaded_slot = loaded->kernel().slots().at(0).id;
        cxxgpr::DistanceSource loaded_cross_src;
        loaded_cross_src.bind_scalar(loaded_slot, cxxgpr::MatrixRef<double>(d2_cross.data(), n, m, n));
        auto orig_pred = fitted->predict(cross_src, xq_ref);
        auto load_pred = loaded->predict(loaded_cross_src, xq_ref);
        ASSERT_TRUE(orig_pred.has_value() && load_pred.has_value());
        for (std::size_t j = 0; j < m; ++j)
        {
            EXPECT_NEAR(load_pred->mean[j], orig_pred->mean[j], 1e-6);
            EXPECT_NEAR(load_pred->variance[j], orig_pred->variance[j], 1e-6);
        }
    }

}  // namespace
