// SPDX-License-Identifier: Apache-2.0
// ハウツー: ガウス過程の学習設定（ノイズ、精度、最適化器、バッファ）を構成する。
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cxxgpr/core/rng.hpp>
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/optimizer/optimizer.hpp>
#include <cxxgpr/transform/transform.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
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
    // [0, 6] 上の y = 5 + sin(x) のノイズ付きサンプル 30 点。オフセット 5 のため StandardizeTarget を使用する。
    struct Data
    {
        std::vector<double> x;
        std::vector<double> y;
    };

    Data make_data()
    {
        cxxgpr::Xoshiro256PlusPlus rng(2024U);
        Data d;
        for (std::size_t i = 0; i < 30U; ++i)
        {
            const double x = 6.0 * static_cast<double>(i) / 29.0;
            d.x.push_back(x);
            d.y.push_back(5.0 + std::sin(x) + 0.1 * sample_normal(rng));
        }
        return d;
    }
}  // namespace

int main()
{
    using namespace cxxgpr;
    std::cout << std::fixed << std::setprecision(4);
    const Data data = make_data();
    const MatrixRef<double> x(data.x.data(), data.x.size(), 1U, data.x.size());
    bool ok = true;

    // [kernel]
    const auto kernel = KernelSpec(ConstantKernel::create(1.0).value()) * KernelSpec(RbfKernel::create(1.0).value());
    // [end]

    // [builder]
    const auto base = Gpr<optimizer::NelderMead>(kernel, optimizer::NelderMead().with_max_iterations(400U))
                          .with_input_transform(transform::StandardizeInput())
                          .with_target_transform(transform::StandardizeTarget());
    // [end]

    // [noise]
    const auto with_noise = base.with_noise_variance(0.05);
    if (!with_noise)
    {
        std::cerr << with_noise.error().message() << '\n';
        return 1;
    }
    const auto bounded_noise = GaussianLikelihood::create(0.05).and_then([](const GaussianLikelihood& lik)
    { return lik.with_bounds(Interval::positive(1e-4, 1.0).value()); });
    if (!bounded_noise)
    {
        std::cerr << bounded_noise.error().message() << '\n';
        return 1;
    }
    const auto trainer = with_noise->with_likelihood(*bounded_noise);
    std::cout << "noise variance = " << trainer.likelihood().noise_variance() << " in ("
              << trainer.likelihood().bounds().lo() << ", " << trainer.likelihood().bounds().hi() << ")\n";
    // [end]

    // [reject]
    const auto bad_noise = base.with_noise_variance(-1.0);
    std::cout << "negative noise rejected: "
              << (!bad_noise && bad_noise.error().code() == GprErrorCode::InvalidNoiseVariance) << '\n';
    ok = ok && !bad_noise;
    // [end]

    // [defaults]
    std::cout << "default noise variance is " << base.likelihood().noise_variance() << '\n';
    // [end]

    // [fit-factor]
    const auto fitted = trainer.fit(x, data.y);
    const auto factored = trainer.factor(x, data.y);
    if (!fitted || !factored)
    {
        std::cerr << "fit or factor failed\n";
        return 1;
    }
    std::cout << "factor: neg-MLL " << factored->neg_log_marginal_likelihood() << ", noise "
              << factored->likelihood().noise_variance() << ", iterations " << factored->optimizer_result().iterations
              << '\n';
    std::cout << "fit:    neg-MLL " << fitted->neg_log_marginal_likelihood() << ", noise "
              << fitted->likelihood().noise_variance() << ", iterations " << fitted->optimizer_result().iterations
              << ", converged " << fitted->optimizer_result().converged << '\n';
    // [end]
    ok = ok && fitted->neg_log_marginal_likelihood() < factored->neg_log_marginal_likelihood();
    ok = ok && std::abs(factored->likelihood().noise_variance() - 0.05) < 1e-12;
    ok = ok && fitted->likelihood().noise_variance() < 0.05;

    // [precision]
    const auto mixed = Gpr<optimizer::NelderMead>(kernel)
                           .with_likelihood(*bounded_noise)
                           .with_input_transform(transform::StandardizeInput())
                           .with_target_transform(transform::StandardizeTarget());
    const auto mixed_fit = mixed.fit(x, data.y);
    if (!mixed_fit)
    {
        std::cerr << "precision fit failed\n";
        return 1;
    }
    std::cout << "mixed neg-MLL " << mixed_fit->neg_log_marginal_likelihood() << ", refinement iterations "
              << mixed_fit->refinement_summary()->iterations << '\n';
    // [end]
    ok = ok && std::abs(fitted->neg_log_marginal_likelihood() - mixed_fit->neg_log_marginal_likelihood()) < 1e-2;

    // [optimizer]
    const auto restarts =
        trainer.with_optimizer(optimizer::NelderMead().with_max_iterations(400U).with_restarts(3U, 42U));
    const auto restarted = restarts.fit(x, data.y);
    std::cout << "with 3 restarts: neg-MLL " << restarted->neg_log_marginal_likelihood() << '\n';
    // [end]
    ok = ok && restarted.has_value()
        && restarted->neg_log_marginal_likelihood() <= fitted->neg_log_marginal_likelihood() + 1e-2;

    // [policy]
    const auto lean = trainer;
    const auto custom_policy = trainer;
    const auto lean_fit = lean.fit(x, data.y);
    const auto custom_fit = custom_policy.fit(x, data.y);
    std::cout << "fit neg-MLL " << lean_fit->neg_log_marginal_likelihood() << ", custom policy neg-MLL "
              << custom_fit->neg_log_marginal_likelihood() << '\n';
    // [end]
    ok = ok && std::abs(lean_fit->neg_log_marginal_likelihood() - fitted->neg_log_marginal_likelihood()) < 1e-5;

    // [failure]
    std::vector<double> bad_y = data.y;
    bad_y[3] = std::numeric_limits<double>::quiet_NaN();
    const auto failed = trainer.fit(x, bad_y);
    std::cout << "bad targets: " << (failed ? "fitted" : std::string(failed.error().message())) << '\n';
    const auto again = trainer.fit(x, data.y);
    std::cout << "trainer still usable: " << again.has_value() << ", noise still "
              << trainer.likelihood().noise_variance() << '\n';
    // [end]
    ok = ok && !failed && failed.error().code() == GprErrorCode::NonFiniteInput && again.has_value();

    // [precision-helpers]
    static_assert(std::same_as<FittedGpr<optimizer::NelderMead>::Storage, float>);
    static_assert(std::same_as<FittedGpr<optimizer::NelderMead>::Refine, double>);
    static_assert(KernelScalarConcept<float> && KernelScalarConcept<double>);
    // [end]

    std::cout << (ok ? "OK" : "FAILED") << '\n';
    return ok ? 0 : 1;
}
