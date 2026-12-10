// SPDX-License-Identifier: Apache-2.0
// ハウツー: 外部から与えた二乗距離（ここでは円周上の測地距離）でガウス過程を学習し、
// 不確実性付きで予測・交差検証を行い、不正な距離テーブルを処理する。
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cxxgpr/core/rng.hpp>
#include <cxxgpr/gpr/distance_gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/transform/transform.hpp>
#include <iostream>
#include <numbers>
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

namespace
{
    // 単位円上の 2 つの角度間の二乗測地（弧長）距離。
    double squared_arc(double a, double b)
    {
        const double two_pi = 2.0 * std::numbers::pi;
        double diff = std::fmod(std::abs(a - b), two_pi);
        diff = std::min(diff, two_pi - diff);
        return diff * diff;
    }

    // 二乗弧長の列優先テーブル: 要素 (i, j) は rows[i] と cols[j] の間の距離。
    std::vector<double> arc_table(const std::vector<double>& rows, const std::vector<double>& cols)
    {
        std::vector<double> table(rows.size() * cols.size());
        for (std::size_t j = 0; j < cols.size(); ++j)
        {
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                table[(j * rows.size()) + i] = squared_arc(rows[i], cols[j]);
            }
        }
        return table;
    }

    double truth(double angle)
    {
        return std::sin(angle) + (0.4 * std::cos(2.0 * angle));
    }
}  // namespace

int main()
{
    // [data]
    // 円周上に分布する角度での周期関数のノイズ付きサンプル 24 点と、クエリ角度 5 点。
    constexpr std::size_t n = 24;
    std::vector<double> angle(n);
    std::vector<double> y(n);
    cxxgpr::Xoshiro256PlusPlus rng(3);
    for (std::size_t i = 0; i < n; ++i)
    {
        angle[i] = 2.0 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n);
        y[i] = truth(angle[i]) + (0.05 * sample_normal(rng));
    }
    const std::vector<double> query_angle{0.3, 1.7, 3.1, 4.4, 6.0};
    const std::size_t m = query_angle.size();
    // [end]

    // [kernel]
    // k(a, b) = c * exp(-arc(a, b) / l): 座標の代わりに二乗距離テーブルを使う円周上の指数（Matern 1/2）カーネル。
    // スロットによってテーブルがこのカーネル葉に結び付けられる。
    const cxxgpr::ScalarDistance arc_slot;
    const auto kernel = cxxgpr::DistanceKernel<cxxgpr::DistanceOnly>(cxxgpr::ConstantKernel::create(1.0).value())
        * arc_slot.matern(cxxgpr::MaternKernel::create(1.0, cxxgpr::MaternNu::OneHalf).value());
    // [end]

    // [fit]
    // テーブルはスロットに紐付けられて一度だけ検証される（学習用 n x n、学習点からクエリ点への n x m）。
    const std::vector<double> train_table = arc_table(angle, angle);
    const std::vector<double> cross_table = arc_table(angle, query_angle);
    cxxgpr::DistanceSource train;
    cxxgpr::DistanceSource cross;
    train.bind_scalar(arc_slot.slot(), cxxgpr::MatrixRef<double>(train_table.data(), n, n));
    cross.bind_scalar(arc_slot.slot(), cxxgpr::MatrixRef<double>(cross_table.data(), n, m));

    auto trainer = cxxgpr::DistanceGpr<cxxgpr::optimizer::NelderMead>(kernel).with_noise_variance(0.01);
    if (!trainer)
    {
        std::cerr << trainer.error().message() << '\n';
        return 1;
    }
    auto model = trainer->fit(train, y);
    if (!model)
    {
        std::cerr << model.error().message() << '\n';
        return 1;
    }
    // [end]
    std::cout << "negative log marginal likelihood = " << model->neg_log_marginal_likelihood()
              << ", converged = " << model->optimizer_result().converged
              << ", noise variance = " << model->likelihood().noise_variance() << '\n';

    // [predict]
    auto pred = model->predict(cross);
    if (!pred)
    {
        std::cerr << pred.error().message() << '\n';
        return 1;
    }
    bool ok = true;
    for (std::size_t j = 0; j < m; ++j)
    {
        const double sd = std::sqrt(pred->variance[j]);
        std::cout << "angle " << query_angle[j] << ": mean = " << pred->mean[j] << ", std = " << sd
                  << ", truth = " << truth(query_angle[j]) << '\n';
        ok = ok && std::abs(pred->mean[j] - truth(query_angle[j])) < 4.0 * sd;
    }
    // [end]

    // [covariance]
    auto loo = model->loo_predict();
    if (!loo)
    {
        std::cerr << "leave-one-out failed: " << loo.error().message() << '\n';
        return 1;
    }
    // [end]
    double loo_rmse = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        loo_rmse += (loo->mean[i] - truth(angle[i])) * (loo->mean[i] - truth(angle[i]));
    }
    loo_rmse = std::sqrt(loo_rmse / static_cast<double>(n));
    std::cout << "leave-one-out RMSE = " << loo_rmse << '\n';

    // [errors]
    // 対称でないテーブルは、呼び出し側が明示的に修復を許可しない限り拒否される。
    std::vector<double> skewed = train_table;
    skewed[1] += 1e-6;
    cxxgpr::DistanceSource strict;
    strict.bind_scalar(arc_slot.slot(), cxxgpr::MatrixRef<double>(skewed.data(), n, n));
    const auto rejected = trainer->fit(strict, y);
    cxxgpr::DistanceSource lenient;
    lenient.bind_scalar(arc_slot.slot(), cxxgpr::MatrixRef<double>(skewed.data(), n, n)).tidy(1e-3);
    const auto repaired = trainer->fit(lenient, y);
    // [end]
    std::cout << "asymmetric table: " << (rejected ? "accepted" : "rejected")
              << ", with tidy(): " << (repaired ? "accepted" : "rejected") << '\n';
    ok = ok && !rejected && rejected.error().code() == cxxgpr::GprErrorCode::InvalidDistance && repaired.has_value();
    return ok ? 0 : 1;
}
