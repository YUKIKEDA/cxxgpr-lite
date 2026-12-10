// SPDX-License-Identifier: Apache-2.0
// ワークスペース層の構成要素: RFP 因子、周辺尤度、増分グラム更新、
// および事後推論をすべて呼び出し側所有バッファ上で実行する。
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/workspace/workspace.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <span>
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

    constexpr std::size_t n = 30;  // 学習点
    constexpr std::size_t m = 5;   // クエリ点
    constexpr std::size_t p = 3;   // ハイパーパラメータ: log c、log 長さスケール、log ノイズ分散

    int fail(const char* what, const cxxgpr::GprError& error)
    {
        std::cerr << what << ": " << error.message() << '\n';
        return 1;
    }

}  // namespace

int main()
{
    using namespace cxxgpr;
    std::cout << std::setprecision(6);

    // [0, 3] 上の sin(2x) のノイズ付きサンプル。乱数生成器は全プラットフォームで決定論的である。
    Xoshiro256PlusPlus rng(7);
    std::vector<double> x(n);
    std::vector<double> y(n);
    std::vector<float> xf(n);
    std::vector<float> yf(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        x[i] = 3.0 * static_cast<double>(i) / static_cast<double>(n - 1);
        y[i] = std::sin(2.0 * x[i]) + 0.1 * sample_normal(rng);
        xf[i] = static_cast<float>(x[i]);
        yf[i] = static_cast<float>(y[i]);
    }
    const MatrixRef<float> x_ref(xf.data(), n, 1, n);

    const auto spec = KernelSpec(ConstantKernel::create(1.0).value()) * KernelSpec(RbfKernel::create(0.8).value());
    auto kernel = spec.compile<float>();
    const auto likelihood = GaussianLikelihood::create(0.01).value();

    // [factor]
    auto buffers = FitBuffers::create(n, true);
    if (!buffers)
    {
        return fail("FitBuffers::create", buffers.error());
    }
    auto nll = factor_and_mll(kernel, likelihood, x_ref, std::span<const float>(yf), *buffers);
    if (!nll)
    {
        return fail("factor_and_mll", nll.error());
    }
    std::cout << "negative log marginal likelihood = " << *nll << '\n';

    // 呼び出しがバッファに残した RFP 因子と重みから同じ値を再計算する。
    const std::span<const float> alpha_f = std::span<const float>(buffers->core.rhs).first(n);
    double quad = 0.0;
    double half_logdet = 0.0;
    const RfpRef<float> l_ref = buffers->core.k_ref();
    for (std::size_t i = 0; i < n; ++i)
    {
        quad += static_cast<double>(yf[i]) * static_cast<double>(alpha_f[i]);
        half_logdet += std::log(static_cast<double>(l_ref(i, i)));
    }
    const double nll_check = 0.5 * quad + half_logdet + 0.5 * static_cast<double>(n) * std::log(2.0 * std::numbers::pi);
    std::cout << "recomputed from L and alpha      = " << nll_check << '\n';
    if (std::abs(nll_check - *nll) > 1e-4 * (1.0 + std::abs(*nll)))
    {
        return 1;
    }
    // [end]

    // [policies]
    auto lean = FitBuffers::create(n, false);
    if (!lean)
    {
        return 1;
    }
    auto nll_lean = factor_and_mll(kernel, likelihood, x_ref, std::span<const float>(yf), *lean);
    if (!nll_lean)
    {
        return 1;
    }
    std::cout << "cached  : distance cache " << buffers->dist.has_value() << '\n';
    std::cout << "uncached: distance cache " << lean->dist.has_value() << '\n';
    std::cout << "same value under both policies: " << (std::abs(*nll_lean - *nll) < 1e-5) << '\n';
    if (std::abs(*nll_lean - *nll) > 1e-5)
    {
        return 1;
    }
    // [end]

    // [leaf-cache]
    static_assert(optimizer_uses_change_indices_v<optimizer::FastSimulatedAnnealing>);
    static_assert(!optimizer_uses_change_indices_v<optimizer::NelderMead>);

    std::array<double, p> theta{};
    if (!kernel.get_params(std::span<double>(theta).first(2)))
    {
        return 1;
    }
    theta[2] = likelihood.log_noise_variance();

    LeafCache<float> cache;
    auto nested = kernel.make_nested_buffers(n, n);
    std::vector<float> k_inc(rfp_size(n), 0.0F);
    std::vector<float> k_ref(rfp_size(n), 0.0F);
    std::vector<float> scratch(rfp_size(n), 0.0F);
    const RfpMut<float> out(k_inc.data(), n);
    const RfpMut<float> scr(scratch.data(), n);

    const std::array<std::size_t, p> everything{0, 1, 2};
    if (auto r = cache.evaluate_incremental(kernel, x_ref, nullptr, theta, everything, p, out, scr, nested);
        !r)
    {
        return fail("evaluate_incremental", r.error());
    }
    std::cout << "leaves cached: " << cache.num_leaves() << ", order: " << cache.order() << '\n';

    // 長さスケール（パラメータ番号 1）のみを動かす。それを所有する葉だけが再計算される。
    theta[1] = std::log(1.2);
    if (!kernel.set_params(std::span<const double>(theta).first(2)))
    {
        return 1;
    }
    const std::array<std::size_t, 1> only_length_scale{1};
    if (auto r = cache.evaluate_incremental(
            kernel, x_ref, nullptr, theta, only_length_scale, p, out, scr, nested
        );
        !r)
    {
        return fail("evaluate_incremental", r.error());
    }
    if (!kernel.apply_points(x_ref, RfpMut<float>(k_ref.data(), n), scr, nested))
    {
        return 1;
    }
    float gram_diff = 0.0F;
    for (std::size_t i = 0; i < k_inc.size(); ++i)
    {
        gram_diff = std::max(gram_diff, std::abs(k_inc[i] - k_ref[i]));
    }
    std::cout << "incremental Gram vs full evaluation, max difference = " << gram_diff << '\n';

    // 未宣言の変更は拒否される: インデックス 1 のみを宣言しているのにパラメータ 0 が動いている。
    auto cheat = theta;
    cheat[0] += 0.5;
    const auto rejected = cache.prepare_step(cheat, only_length_scale, kernel, p);
    std::cout << "undeclared change rejected: " << (!rejected && rejected.error().code() == GprErrorCode::IndexOutOfRange)
              << '\n';
    if (gram_diff > 1e-5F || rejected)
    {
        return 1;
    }
    // 以下の予測のために元のハイパーパラメータを復元する。
    theta[1] = std::log(0.8);
    if (!kernel.set_params(std::span<const double>(theta).first(2)))
    {
        return 1;
    }
    // [end]

    // [predict]
    auto refactor = factor_and_mll(kernel, likelihood, x_ref, std::span<const float>(yf), *buffers);
    if (!refactor)
    {
        return 1;
    }
    std::vector<double> alpha_d(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        alpha_d[i] = static_cast<double>(buffers->core.rhs[i]);
    }
    const std::vector<double> xq{0.25, 0.75, 1.5, 2.25, 2.75};
    std::vector<float> xqf(m);
    for (std::size_t j = 0; j < m; ++j)
    {
        xqf[j] = static_cast<float>(xq[j]);
    }
    const MatrixRef<float> xq_ref(xqf.data(), m, 1, m);

    QueryWorkspace query;
    Prediction<double> pred;
    if (auto r = predict_into(
            kernel, likelihood, x_ref, buffers->core.k_ref(), std::span<const double>(alpha_d), xq_ref,
            PredictOptions{}, query, pred
        );
        !r)
    {
        return fail("predict_into", r.error());
    }
    std::cout << "query workspace capacity: n = " << query.train_n << ", m = " << query.query_m
              << ", d = " << query.dims << '\n';

    // 同じハイパーパラメータの高水準モデルからも同じ値が得られる。
    auto model = Gpr<optimizer::Fixed>(spec).with_noise_variance(0.01);
    if (!model)
    {
        return 1;
    }
    auto fitted = model->factor(std::span<const double>(x), n, 1, std::span<const double>(y));
    if (!fitted)
    {
        return fail("Gpr::factor", fitted.error());
    }
    auto reference = fitted->predict(std::span<const double>(xq), m, 1);
    if (!reference)
    {
        return 1;
    }
    double mean_diff = 0.0;
    for (std::size_t j = 0; j < m; ++j)
    {
        mean_diff = std::max(mean_diff, std::abs(pred.mean[j] - reference->mean[j]));
        std::cout << "  x* = " << std::setw(5) << xq[j] << "  mean = " << std::setw(10) << pred.mean[j]
                  << "  sd = " << std::setw(9) << std::sqrt(pred.variance[j]) << "  sin(2x*) = " << std::setw(9)
                  << std::sin(2.0 * xq[j]) << '\n';
    }
    std::cout << "low-level vs FittedGpr::predict, max mean difference = " << mean_diff << '\n';
    if (mean_diff > 1e-3)
    {
        return 1;
    }

    // 1 個抜き予測（LOO）には因子、重み、目的変数のみが必要である。
    const std::span<const double> y_span(y);
    auto loo = loo_predict(likelihood, buffers->core.k_ref(), std::span<const double>(alpha_d), y_span, PredictOptions{});
    if (!loo)
    {
        return fail("loo_predict", loo.error());
    }
    double loo_rmse = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        loo_rmse += (loo->mean[i] - y[i]) * (loo->mean[i] - y[i]);
    }
    std::cout << "leave-one-out RMSE against the noisy targets = " << std::sqrt(loo_rmse / static_cast<double>(n))
              << '\n';
    // [end]
    return 0;
}
