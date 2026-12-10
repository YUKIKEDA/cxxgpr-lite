// SPDX-License-Identifier: Apache-2.0
// チュートリアル: 1 次元ガウス過程を sin(x) のノイズ付きサンプルに適合させ、
// 新しい入力に対する予測平均と標準偏差を計算する。
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/transform/transform.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>

int main()
{
    // [data]
    // 学習入力 8 点: 1 列なので、列優先バッファはそのまま値の並びになる。
    const std::array<double, 8> x_train{0.0, 0.9, 1.8, 2.7, 3.6, 4.5, 5.4, 6.3};
    // y = sin(x) に小さな手選のノイズ（標準偏差約 0.1）を加えたもの。
    const std::array<double, 8> y_train{0.08, 0.83, 1.01, 0.33, -0.52, -1.07, -0.67, 0.12};
    // クエリ入力 3 点。そのうち 1 点（3.15）は 2 つの学習点の間にある。
    const std::array<double, 3> x_query{1.35, 3.15, 5.85};
    // [end]

    // [model]
    // k(x, x') = c * exp(-(x - x')^2 / (2 l^2)): 信号分散 c と RBF カーネルの積。
    auto signal = cxxgpr::ConstantKernel::create(1.0);
    auto shape = cxxgpr::RbfKernel::create(1.0);
    if (!signal || !shape)
    {
        std::cerr << "kernel construction failed\n";
        return 1;
    }
    const cxxgpr::KernelSpec spec = cxxgpr::KernelSpec(*signal) * cxxgpr::KernelSpec(*shape);

    // 初期観測ノイズ分散は 0.01（これも最適化される）。目的変数は学習前に標準化される。
    auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::NelderMead>(spec).with_noise_variance(0.01);
    if (!trainer)
    {
        std::cerr << trainer.error().message() << '\n';
        return 1;
    }
    const auto configured = trainer->with_target_transform(cxxgpr::transform::StandardizeTarget{});
    // [end]

    // [fit]
    auto fitted = configured.fit(x_train, 8U, 1U, y_train);
    if (!fitted)
    {
        std::cerr << fitted.error().message() << '\n';
        return 1;
    }
    // [end]

    // [predict]
    auto pred = fitted->predict(x_query, 3U, 1U);
    if (!pred)
    {
        std::cerr << pred.error().message() << '\n';
        return 1;
    }
    // [end]

    // [report]
    // 学習されたハイパーパラメータは対数で格納される（信号分散 c と長さスケール l）。
    std::array<double, 2> log_params{};
    if (auto got = fitted->kernel_spec().get_params(log_params); !got)
    {
        std::cerr << got.error().message() << '\n';
        return 1;
    }
    std::cout << "signal variance = " << std::exp(log_params[0]) << ", lengthscale = " << std::exp(log_params[1])
              << '\n';
    std::cout << "noise variance = " << fitted->likelihood().noise_variance() << " (standardised scale)\n";
    std::cout << "negative log marginal likelihood = " << fitted->neg_log_marginal_likelihood() << '\n';
    // [end]
    bool ok = true;
    for (std::size_t i = 0; i < x_query.size(); ++i)
    {
        const double sd = std::sqrt(pred->variance[i]);
        const double truth = std::sin(x_query[i]);
        std::cout << "x = " << x_query[i] << "  mean = " << pred->mean[i] << "  std = " << sd
                  << "  sin(x) = " << truth << '\n';
        // 事後平均はノイズなしの真の関数から 3 標準偏差以内になければならない。
        ok = ok && std::abs(pred->mean[i] - truth) < 3.0 * sd;
    }
    return ok ? 0 : 1;
}
