// SPDX-License-Identifier: Apache-2.0
/// @file exact_bench.cpp
/// @brief Google Benchmark suite for cxxgpr-lite (MKL RFP MixedPrecision<ReevaluateKernel> & derivative-free
/// optimizers).

#include "cxxgpr/core/build_info.hpp"
#include "cxxgpr/core/rng.hpp"
#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/kernel/kernel.hpp"
#include "cxxgpr/persist/persist.hpp"

#include <benchmark/benchmark.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <vector>

namespace
{

    /// @brief `ForresterData` の状態と補助操作を保持する内部型。
    struct ForresterData
    {
        /// @brief `x` を保持するメンバまたは定数。
        std::vector<double> x;
        /// @brief `y` を保持するメンバまたは定数。
        std::vector<double> y;
        /// @brief `xq` を保持するメンバまたは定数。
        std::vector<double> xq;
    };

    /// @brief `make_forrester` を実行する。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] m クエリ点数または列数。
    /// @return `make_forrester` の計算結果。
    ForresterData make_forrester(std::size_t n, std::size_t m = 64)
    {
        ForresterData d;
        d.x.resize(n);
        d.y.resize(n);
        d.xq.resize(m);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = static_cast<double>(i) / static_cast<double>(n - 1);
            d.x[i] = t;
            const double v = (6.0 * t) - 2.0;
            d.y[i] = (v * v) * std::sin((12.0 * t) - 4.0);
        }
        for (std::size_t j = 0; j < m; ++j)
        {
            d.xq[j] = (static_cast<double>(j) + 0.5) / static_cast<double>(m);
        }
        return d;
    }

    /// @brief `make_sqdist_1d` を実行する。
    /// @param[in] a `a` パラメータ。
    /// @param[in] b `b` パラメータ。
    /// @return `make_sqdist_1d` の計算結果。
    std::vector<double> make_sqdist_1d(const std::vector<double>& a, const std::vector<double>& b)
    {
        std::vector<double> out(a.size() * b.size());
        for (std::size_t j = 0; j < b.size(); ++j)
        {
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                const double diff = a[i] - b[j];
                out[(j * a.size()) + i] = diff * diff;
            }
        }
        return out;
    }

    /// @brief `bm_build_info` のホットパス実行時間を計測するベンチマーク。
    /// @param[in,out] state `state` パラメータ。
    void bm_build_info(benchmark::State& state)
    {
        for (auto _ : state)
        {
            // ビルド構成メタデータの取得コストを計測する。
            auto info = cxxgpr::build_info();
            benchmark::DoNotOptimize(info);
        }
    }

    /// @brief `bm_forrester_factor` のホットパス実行時間を計測するベンチマーク。
    /// @param[in,out] state `state` パラメータ。
    void bm_forrester_factor(benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto data = make_forrester(n);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.25).value());
        const auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(1e-3).value();
        const cxxgpr::MatrixRef<double> x_ref(data.x.data(), n, 1U, n);

        for (auto _ : state)
        {
            auto fit = trainer.factor(x_ref, data.y);
            benchmark::DoNotOptimize(fit);
        }
    }

    /// @brief `bm_forrester_fit_nelder_mead` のホットパス実行時間を計測するベンチマーク。
    /// @param[in,out] state `state` パラメータ。
    void bm_forrester_fit_nelder_mead(benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto data = make_forrester(n);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.25).value());
        const auto opt = cxxgpr::optimizer::NelderMead{}.with_max_iterations(40U);
        const auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::NelderMead>(spec, opt).with_noise_variance(1e-3).value();
        const cxxgpr::MatrixRef<double> x_ref(data.x.data(), n, 1U, n);

        for (auto _ : state)
        {
            auto fit = trainer.fit(x_ref, data.y);
            benchmark::DoNotOptimize(fit);
        }
    }

    /// @brief `bm_forrester_predict_into` のホットパス実行時間を計測するベンチマーク。
    /// @param[in,out] state `state` パラメータ。
    void bm_forrester_predict_into(benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto data = make_forrester(n, 256U);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.25).value());
        const auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::Fixed>(spec).with_noise_variance(1e-3).value();
        const cxxgpr::MatrixRef<double> x_ref(data.x.data(), n, 1U, n);
        const cxxgpr::MatrixRef<double> xq_ref(data.xq.data(), data.xq.size(), 1U, data.xq.size());
        auto fit = trainer.factor(x_ref, data.y).value();
        cxxgpr::Prediction<double> pred;
        (void)fit.predict_into(xq_ref, pred);

        for (auto _ : state)
        {
            auto ok = fit.predict_into(xq_ref, pred);
            benchmark::DoNotOptimize(ok);
            benchmark::DoNotOptimize(pred.mean.data());
        }
    }

    /// @brief `bm_ard_sphere_fit_fsa_cached` のホットパス実行時間を計測するベンチマーク。
    /// @param[in,out] state `state` パラメータ。
    void bm_ard_sphere_fit_fsa_cached(benchmark::State& state)
    {
        constexpr std::size_t n = 128U;
        constexpr std::size_t d = 8U;
        cxxgpr::Xoshiro256PlusPlus rng(42U);
        std::vector<double> x(n * d);
        std::vector<double> y(n, 0.0);
        for (std::size_t col = 0; col < d; ++col)
        {
            for (std::size_t row = 0; row < n; ++row)
            {
                const double v = rng.unit() - 0.5;
                x[(col * n) + row] = v;
                y[row] += v * v;
            }
        }
        const std::vector<double> ls(d, 0.5);
        const auto spec = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(ls).value());
        const auto opt = cxxgpr::optimizer::FastSimulatedAnnealing{}.with_max_iterations(60U).with_seed(7U);
        const auto trainer =
            cxxgpr::Gpr<cxxgpr::optimizer::FastSimulatedAnnealing>(spec, opt).with_noise_variance(1e-3).value();
        const cxxgpr::MatrixRef<double> x_ref(x.data(), n, d, n);

        for (auto _ : state)
        {
            auto fit = trainer.fit(x_ref, y);
            benchmark::DoNotOptimize(fit);
        }
    }

    /// @brief `bm_distance_forrester_factor` のホットパス実行時間を計測するベンチマーク。
    /// @param[in,out] state `state` パラメータ。
    void bm_distance_forrester_factor(benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto data = make_forrester(n);
        const auto d2 = make_sqdist_1d(data.x, data.x);
        const cxxgpr::ScalarDistance slot;
        const auto kernel = cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::ConstantKernel::create(1.0).value())
            * slot.rbf(cxxgpr::RbfKernel::create(0.25).value());
        cxxgpr::DistanceSource src;
        src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2.data(), n, n, n));
        const auto trainer = cxxgpr::DistanceGpr<cxxgpr::optimizer::Fixed>(kernel).with_noise_variance(1e-3).value();

        for (auto _ : state)
        {
            auto fit = trainer.factor(src, data.y);
            benchmark::DoNotOptimize(fit);
        }
    }

    /// @brief `bm_distance_forrester_predict_into` のホットパス実行時間を計測するベンチマーク。
    /// @param[in,out] state `state` パラメータ。
    void bm_distance_forrester_predict_into(benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto data = make_forrester(n, 256U);
        const auto d2_train = make_sqdist_1d(data.x, data.x);
        const auto d2_cross = make_sqdist_1d(data.x, data.xq);
        const cxxgpr::ScalarDistance slot;
        const auto kernel = cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::ConstantKernel::create(1.0).value())
            * slot.rbf(cxxgpr::RbfKernel::create(0.25).value());
        cxxgpr::DistanceSource train_src;
        cxxgpr::DistanceSource cross_src;
        train_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_train.data(), n, n, n));
        cross_src.bind_scalar(slot.slot(), cxxgpr::MatrixRef<double>(d2_cross.data(), n, data.xq.size(), n));
        const auto trainer = cxxgpr::DistanceGpr<cxxgpr::optimizer::Fixed>(kernel).with_noise_variance(1e-3).value();
        auto fit = trainer.factor(train_src, data.y).value();
        cxxgpr::Prediction<double> pred;
        (void)fit.predict_into(cross_src, pred);

        for (auto _ : state)
        {
            auto ok = fit.predict_into(cross_src, pred);
            benchmark::DoNotOptimize(ok);
            benchmark::DoNotOptimize(pred.mean.data());
        }
    }

    BENCHMARK(bm_build_info);
    BENCHMARK(bm_forrester_factor)->Arg(256)->Arg(512)->Arg(1024)->UseRealTime();
    BENCHMARK(bm_forrester_fit_nelder_mead)->Arg(256)->UseRealTime();
    BENCHMARK(bm_forrester_predict_into)->Arg(256)->Arg(512)->UseRealTime();
    BENCHMARK(bm_ard_sphere_fit_fsa_cached)->UseRealTime();
    BENCHMARK(bm_distance_forrester_factor)->Arg(256)->Arg(1024)->UseRealTime();
    BENCHMARK(bm_distance_forrester_predict_into)->Arg(256)->UseRealTime();

}  // namespace
