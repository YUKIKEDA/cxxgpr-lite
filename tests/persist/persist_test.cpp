// SPDX-License-Identifier: Apache-2.0
/// @file persist_test.cpp
/// @brief FittedGpr / LoadedGpr の永続化往復、再学習、into_fitted_saved、および負の対照テスト。

#include "cxxgpr/persist/persist.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "allocation_audit.hpp"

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

    /// @brief `PersistTest.SaveLoadPredictLooRefitAndIntoFittedSaved` の動作・境界条件・契約を検証するテストケース。
    TEST(PersistTest, SaveLoadPredictLooRefitAndIntoFittedSaved)
    {
        TempDir dir("persist_roundtrip");

        constexpr std::size_t n = 12U;
        constexpr std::size_t d = 2U;
        std::vector<double> x_train(n * d);
        std::vector<double> y_train(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = -1.5 + ((3.0 * static_cast<double>(i)) / static_cast<double>(n - 1U));
            x_train[i] = t;
            x_train[n + i] = 0.6 * std::cos(t);
            y_train[i] = 10.0 + (2.5 * std::sin(t)) - (0.8 * x_train[n + i]);
        }
        const cxxgpr::MatrixRef<double> x_ref(x_train.data(), n, d, n);
        const std::vector<double> x_query{-1.0, 0.0, 1.0, 0.3, 0.6, 0.2};
        const cxxgpr::MatrixRef<double> xq_ref(x_query.data(), 3U, d, 3U);

        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.2).value())
                * cxxgpr::KernelSpec(
                    cxxgpr::MaternArdKernel::create(std::array<double, 2>{0.9, 1.3}, cxxgpr::MaternNu::ThreeHalves)
                        .value()
                )
            + cxxgpr::KernelSpec(cxxgpr::WhiteKernel::create(0.05).value());

        auto trainer =
            cxxgpr::Gpr(spec)
                .with_optimizer(cxxgpr::optimizer::NelderMead{}.with_restarts(1U, 11ULL).with_max_iterations(100U))
                .with_input_transform(cxxgpr::transform::StandardizeInput{})
                .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                .with_noise_variance(0.08)
                .value();

        auto fitted = trainer.fit(x_ref, y_train);
        ASSERT_TRUE(fitted.has_value()) << fitted.error().message();

        const auto save_res = cxxgpr::persist::save(*fitted, dir.path);
        ASSERT_TRUE(save_res.has_value()) << save_res.error().message();

        auto loaded = cxxgpr::persist::LoadedGpr::load(dir.path);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message();

        auto orig_pred = fitted->predict(xq_ref);
        auto load_pred = loaded->predict(xq_ref);
        ASSERT_TRUE(orig_pred.has_value() && load_pred.has_value());
        ASSERT_EQ(orig_pred->mean.size(), load_pred->mean.size());
        for (std::size_t j = 0; j < orig_pred->mean.size(); ++j)
        {
            EXPECT_NEAR(load_pred->mean[j], orig_pred->mean[j], 1e-10);
            EXPECT_NEAR(load_pred->variance[j], orig_pred->variance[j], 1e-10);
        }

        // ウォームアップ後の predict_into のゼロアロケーション検証。
        cxxgpr::Prediction<double> out_buf;
        ASSERT_TRUE(loaded->predict_into(xq_ref, out_buf).has_value());
        {
            const cxxgpr::test_support::NoAllocationScope audit;
            ASSERT_TRUE(loaded->predict_into(xq_ref, out_buf).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // LOO の一致検証。
        auto orig_loo = fitted->loo_predict();
        auto load_loo = loaded->loo_predict();
        ASSERT_TRUE(orig_loo.has_value() && load_loo.has_value());
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(load_loo->mean[i], orig_loo->mean[i], 1e-10);
            EXPECT_NEAR(load_loo->variance[i], orig_loo->variance[i], 1e-10);
        }

        // 読み込んだモデルを再学習して再保存する。
        std::vector<double> y_train2 = y_train;
        y_train2[0] += 0.5;
        auto refitted = loaded->refit(x_ref, y_train2);
        ASSERT_TRUE(refitted.has_value()) << refitted.error().message();
        TempDir dir2("persist_resave");
        ASSERT_TRUE(cxxgpr::persist::save(*refitted, dir2.path).has_value());

        // into_fitted_saved で強く型付けされた FittedGpr を復元する。
        auto typed = loaded->into_fitted_saved<cxxgpr::optimizer::NelderMead>();
        ASSERT_TRUE(typed.has_value()) << typed.error().message();
        auto typed_pred = typed->predict(xq_ref);
        ASSERT_TRUE(typed_pred.has_value());
        for (std::size_t j = 0; j < orig_pred->mean.size(); ++j)
        {
            EXPECT_NEAR(typed_pred->mean[j], orig_pred->mean[j], 1e-10);
        }
    }

    /// @brief `PersistTest.RejectsMissingDirectoryAndInvalidFactorKind` の動作・境界条件・契約を検証するテストケース。
    TEST(PersistTest, RejectsMissingDirectoryAndInvalidFactorKind)
    {
        auto missing = cxxgpr::persist::LoadedGpr::load("/tmp/cxxgpr_lite_definitely_missing_dir_xyz");
        ASSERT_FALSE(missing.has_value());

        TempDir dir("persist_bad_precision");
        const auto spec = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
        const std::vector<double> x{0.0, 1.0, 2.0};
        const std::vector<double> y{0.0, 1.0, 0.5};
        auto fitted = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(0.1).value().factor(
            cxxgpr::MatrixRef<double>(x.data(), 3U, 1U, 3U), y
        );
        ASSERT_TRUE(fitted.has_value());
        ASSERT_TRUE(cxxgpr::persist::save(*fitted, dir.path).has_value());

        // config.json の factor_kind を未対応の値に破損させる。
        const auto cfg_path = dir.path / "config.json";
        std::string content;
        {
            std::ifstream in(cfg_path);
            content.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        const auto pos = content.find("llt");
        if (pos != std::string::npos)
        {
            content.replace(pos, std::string("llt").size(), "qr");
            std::ofstream out(cfg_path, std::ios::trunc);
            out << content;
        }
        auto bad_load = cxxgpr::persist::LoadedGpr::load(dir.path);
        ASSERT_FALSE(bad_load.has_value());
    }

}  // namespace
