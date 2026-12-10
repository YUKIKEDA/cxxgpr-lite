// SPDX-License-Identifier: Apache-2.0
// ハウツー: 平均と分散を予測し、予測バッファを再利用し、1 個抜き交差検証（LOO）を実行する。
#include <cxxgpr/core/rng.hpp>
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/optimizer/optimizer.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

namespace
{
    double sample_normal(cxxgpr::SeededRng& rng) noexcept
    {
        const double u1 = rng.open_unit();
        const double u2 = rng.open_unit();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
}  // namespace

int main()
{
    using namespace cxxgpr;
    std::cout << std::fixed << std::setprecision(4);
    bool ok = true;

    // 学習データ: [0, 6] 上の sin(x) のノイズ付きサンプル 25 点。
    Xoshiro256PlusPlus noise_rng(7U);
    std::vector<double> x_train;
    std::vector<double> y_train;
    for (std::size_t i = 0; i < 25U; ++i)
    {
        const double x = 6.0 * static_cast<double>(i) / 24.0;
        x_train.push_back(x);
        y_train.push_back(std::sin(x) + 0.1 * sample_normal(noise_rng));
    }
    const std::size_t n = x_train.size();

    const auto kernel = KernelSpec(ConstantKernel::create(1.0).value()) * KernelSpec(RbfKernel::create(1.0).value());
    const auto trainer = Gpr<optimizer::NelderMead>(kernel).with_noise_variance(0.05).value();
    const auto fitted = trainer.fit(x_train, n, 1U, y_train);
    if (!fitted)
    {
        std::cerr << fitted.error().message() << '\n';
        return 1;
    }
    std::cout << "fitted noise variance " << fitted->likelihood().noise_variance() << '\n';

    // [predict]
    const std::array<double, 4> x_query{0.5, 1.5, 3.0, 5.0};
    const auto pred = fitted->predict(x_query, 4U, 1U);  // span, 行数, 列数
    if (!pred)
    {
        std::cerr << pred.error().message() << '\n';
        return 1;
    }
    for (std::size_t i = 0; i < pred->mean.size(); ++i)
    {
        std::cout << "x = " << x_query[i] << "  mean = " << pred->mean[i] << "  sd = " << std::sqrt(pred->variance[i])
                  << "  sin(x) = " << std::sin(x_query[i]) << '\n';
    }
    // [end]
    for (std::size_t i = 0; i < 4U; ++i)
    {
        ok = ok && pred->variance[i] >= 0.0
            && std::abs(pred->mean[i] - std::sin(x_query[i])) < 3.0 * std::sqrt(pred->variance[i]);
    }

    // [variance-kind]
    const auto latent = fitted->predict(x_query, 4U, 1U, PredictOptions{.variance_kind = VarianceKind::Latent});
    std::cout << "observation - latent variance = " << pred->variance[0] - latent->variance[0]
              << " (noise variance " << fitted->likelihood().noise_variance() << ")\n";
    // [end]
    ok = ok && std::abs(pred->variance[0] - latent->variance[0] - fitted->likelihood().noise_variance()) < 1e-6;
    ok = ok && latent->variance_kind == VarianceKind::Latent && pred->variance_kind == VarianceKind::Observation;

    // [predict-into]
    Prediction<double> buffer;
    const MatrixRef<double> xq(x_query.data(), 4U, 1U, 4U);
    for (int round = 0; round < 3; ++round)  // 初回呼び出し以降はメモリ確保が発生しない
    {
        if (auto r = fitted->predict_into(xq, buffer); !r)
        {
            std::cerr << r.error().message() << '\n';
            return 1;
        }
    }
    const auto with = fitted->predict_with(xq, PredictOptions{.variance_kind = VarianceKind::Latent});
    if (auto r = fitted->predict_with_into(xq, PredictOptions{.variance_kind = VarianceKind::Latent}, buffer); !r)
    {
        return 1;
    }
    // [end]
    ok = ok && buffer == *with && buffer.mean == latent->mean;

    // [loo]
    const auto loo = fitted->loo_predict();
    if (!loo)
    {
        std::cerr << loo.error().message() << '\n';
        return 1;
    }
    std::cout << "LOO for training point 10: mean " << loo->mean[10] << ", sd " << std::sqrt(loo->variance[10])
              << ", observed " << y_train[10] << '\n';
    // [end]

    // クロスチェック: 同じハイパーパラメータで点 10 を除いて再学習し、その点を予測する。
    {
        std::vector<double> xs = x_train;
        std::vector<double> ys = y_train;
        xs.erase(xs.begin() + 10);
        ys.erase(ys.begin() + 10);
        const auto frozen = Gpr<optimizer::Fixed>(fitted->kernel_spec()).with_likelihood(fitted->likelihood());
        const auto held_out = frozen.factor(xs, n - 1U, 1U, ys);
        const std::array<double, 1> xq10{x_train[10]};
        const auto p = held_out->predict(xq10, 1U, 1U);
        std::cout << "explicit refit without point 10: mean " << p->mean[0] << ", sd " << std::sqrt(p->variance[0])
                  << '\n';
        ok = ok && std::abs(p->mean[0] - loo->mean[10]) < 1e-4 && std::abs(p->variance[0] - loo->variance[10]) < 1e-4;
    }

    // [errors]
    const std::array<double, 4> wrong{0.0, 1.0, 2.0, 3.0};
    const auto bad = fitted->predict(wrong, 2U, 2U);  // モデルは 1 特徴量で学習されている
    std::cout << "two-column query: " << bad.error().message() << " (x_dim " << *bad.error().x_dim()
              << ", expected " << *bad.error().expected_dim() << ")\n";
    // [end]
    ok = ok && !bad && bad.error().code() == GprErrorCode::DimensionMismatch;

    // [rng]
    Xoshiro256PlusPlus rng(42U);
    const double u = rng.unit();                  // [0, 1) 上の一様乱数
    const double o = rng.open_unit();             // (0, 1) の厳密に内部の一様乱数
    const std::uint64_t w = rng.next_u64();       // 生の 64 ビットワード
    SeededRng copy(42U);                          // SeededRng は Xoshiro256PlusPlus のエイリアス
    std::cout << "u = " << u << ", open = " << o << ", word = " << w
              << ", fresh generator equals advanced one: " << (copy == rng) << '\n';
    // [end]
    ok = ok && u >= 0.0 && u < 1.0 && o > 0.0 && o < 1.0 && !(copy == rng);

    std::cout << (ok ? "OK" : "FAILED") << '\n';
    return ok ? 0 : 1;
}
