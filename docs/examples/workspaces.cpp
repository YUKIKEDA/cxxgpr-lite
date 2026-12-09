// SPDX-License-Identifier: Apache-2.0
// Workspace-level building blocks: RFP factor, marginal likelihood, incremental
// Gram updates and posterior inference, all on caller-owned buffers.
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

    constexpr std::size_t n = 30;  // training points
    constexpr std::size_t m = 5;   // query points
    constexpr std::size_t p = 3;   // hyperparameters: log c, log length-scale, log noise variance

    int fail(const char* what, const cxxgpr::GprError& error)
    {
        std::cerr << what << ": " << error.message() << '\n';
        return 1;
    }

}  // namespace

int main()
{
    using namespace cxxgpr;
    using Policy = MixedPrecision<ReevaluateKernel>;
    std::cout << std::setprecision(6);

    // Noisy samples of sin(2x) on [0, 3]; the generator is deterministic on every platform.
    Xoshiro256PlusPlus rng(7);
    std::vector<double> x(n);
    std::vector<double> y(n);
    std::vector<float> xf(n);
    std::vector<float> yf(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        x[i] = 3.0 * static_cast<double>(i) / static_cast<double>(n - 1);
        y[i] = std::sin(2.0 * x[i]) + 0.1 * rng.unit_normal();
        xf[i] = static_cast<float>(x[i]);
        yf[i] = static_cast<float>(y[i]);
    }
    const MatrixRef<float> x_ref(xf.data(), n, 1, n);

    const auto spec = KernelSpec(ConstantKernel::create(1.0).value()) * KernelSpec(RbfKernel::create(0.8).value());
    auto kernel = spec.compile<float>();
    const auto likelihood = GaussianLikelihood::create(0.01).value();

    // [factor]
    auto buffers = FitBuffers<Policy>::create(n, FitPolicy::prefer_speed());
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

    // Recompute the same number from the RFP factor and weights the call left in the buffers.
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
    auto lean = FitBuffers<Policy>::create(n, FitPolicy::prefer_memory());
    if (!lean)
    {
        return 1;
    }
    auto nll_lean = factor_and_mll(kernel, likelihood, x_ref, std::span<const float>(yf), *lean);
    if (!nll_lean)
    {
        return 1;
    }
    std::cout << "prefer_speed : distance cache " << buffers->dist.has_value() << '\n';
    std::cout << "prefer_memory: distance cache " << lean->dist.has_value() << '\n';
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
    std::cout << "leaves cached: " << cache.num_leaves() << ", primed: " << cache.is_primed() << '\n';

    // Move only the length-scale (parameter index 1). Only the leaf that owns it is recomputed.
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

    // An undeclared change is rejected: parameter 0 moves although only index 1 is announced.
    auto cheat = theta;
    cheat[0] += 0.5;
    const auto rejected = cache.prepare_step(cheat, only_length_scale, kernel, p);
    std::cout << "undeclared change rejected: " << (!rejected && rejected.error().code() == GprErrorCode::IndexOutOfRange)
              << '\n';
    if (gram_diff > 1e-5F || rejected)
    {
        return 1;
    }
    // Restore the original hyperparameters for the prediction below.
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

    QueryWorkspace<Policy> query;
    Prediction<double> pred;
    if (auto r = predict_into<Policy>(
            kernel, likelihood, x_ref, buffers->core.k_ref(), std::span<const double>(alpha_d), xq_ref,
            PredictOptions{}, query, pred
        );
        !r)
    {
        return fail("predict_into", r.error());
    }
    std::cout << "query workspace capacity: n = " << query.train_n << ", m = " << query.query_m
              << ", d = " << query.dims << '\n';

    // The same numbers come out of the high-level model with identical hyperparameters.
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

    // Leave-one-out predictions need only the factor, the weights and the targets.
    const std::span<const double> y_span(y);
    auto loo = loo_predict<Policy>(likelihood, buffers->core.k_ref(), std::span<const double>(alpha_d), y_span, PredictOptions{});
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
