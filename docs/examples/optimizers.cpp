// SPDX-License-Identifier: Apache-2.0
// ハウツー: 組込み最適化器を比較し、独自の目的関数を直接最適化し、カスタム最適化器を作成する。
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cxxgpr/core/rng.hpp>
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/optimizer/optimizer.hpp>
#include <cxxgpr/transform/transform.hpp>
#include <expected>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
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
    constexpr std::size_t n_train = 30;

    double truth(double x)
    {
        return std::sin(6.0 * x) + 0.5 * x;
    }

    // [custom-optimizer]
    // カスタム最適化器は、この静的フラグとこの optimize() シグネチャを持つコピー可能な任意の型である。
    // 組込み最適化器が見るのと同じ勾配不要目的関数（dim() 個の対数空間パラメータと
    // value() としての負の対数周辺尤度）を受け取る。
    // これは (1+1) 進化戦略である: 最良点を摂動し、改善されれば候補を採用する。
    struct RandomSearch
    {
        static constexpr bool uses_change_indices = false;

        std::size_t steps = 300;
        double step_size = 0.3;  // 対数空間での摂動の標準偏差
        std::uint64_t seed = 1;

        [[nodiscard]] std::expected<cxxgpr::optimizer::OptimizerResult, cxxgpr::GprError> optimize(
            cxxgpr::optimizer::Objective& obj, std::span<const double> initial_params
        ) const
        {
            auto bounds = cxxgpr::optimizer::LogBounds::from_objective(obj);
            if (!bounds)
            {
                return std::unexpected(std::move(bounds).error());
            }
            auto start_value = obj.value(initial_params);
            if (!start_value)
            {
                return std::unexpected(std::move(start_value).error());
            }
            cxxgpr::optimizer::OptimizerResult best;
            best.params.assign(initial_params.begin(), initial_params.end());
            best.value = *start_value;

            cxxgpr::Xoshiro256PlusPlus rng(seed);
            std::vector<double> candidate(obj.dim());
            for (std::size_t i = 0; i < steps; ++i)
            {
                for (std::size_t k = 0; k < candidate.size(); ++k)
                {
                    candidate[k] = best.params[k] + step_size * sample_normal(rng);
                }
                if (!bounds->validate_log_params(candidate))
                {
                    continue;  // 開区間境界の外側: 提案をスキップする
                }
                auto value = obj.value(candidate);
                if (value && *value < best.value)
                {
                    best.value = *value;
                    best.params = candidate;
                }
                ++best.iterations;
            }
            best.converged = true;  // 固定バジェットは常に「完了」する
            return best;
        }
    };

    // [end]

    // [objective]
    // theta = log(パラメータ) 上の f(theta) = 0.5 * sum_i w_i * (theta_i - t_i)^2、パラメータは (0.01, 100)。
    class Quadratic final : public cxxgpr::optimizer::Objective
    {
    public:
        Quadratic(std::vector<double> target, std::vector<double> weights) :
            target_(std::move(target)),
            weights_(std::move(weights))
        {
        }

        std::size_t dim() const noexcept override { return target_.size(); }

        std::expected<double, cxxgpr::GprError> value(std::span<const double> p) override
        {
            double acc = 0.0;
            for (std::size_t i = 0; i < p.size(); ++i)
            {
                acc += 0.5 * weights_[i] * (p[i] - target_[i]) * (p[i] - target_[i]);
            }
            return acc;
        }

        std::expected<void, cxxgpr::GprError> fill_intervals(std::span<cxxgpr::Interval> out) const override
        {
            for (auto& interval : out)
            {
                interval = cxxgpr::Interval::create(0.01, 100.0).value();
            }
            return {};
        }

    private:
        std::vector<double> target_;
        std::vector<double> weights_;
    };

    // [end]

    template <typename Optimizer>
    bool run_on_gp(
        const std::string& name, const Optimizer& optimizer, std::span<const double> x, std::span<const double> y
    )
    {
        const std::array<double, 1> length_scale{0.3};
        const auto kernel = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
            * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(length_scale).value());
        auto trainer = cxxgpr::Gpr<Optimizer>(kernel, optimizer).with_noise_variance(1e-2);
        if (!trainer)
        {
            return false;
        }
        const auto configured = trainer->with_target_transform(cxxgpr::transform::StandardizeTarget{});
        auto model = configured.fit(x, x.size(), 1U, y);
        if (!model)
        {
            std::cerr << name << ": " << model.error().message() << '\n';
            return false;
        }
        const std::array<double, 1> query{0.35};
        auto pred = model->predict(query, 1U, 1U);
        if (!pred)
        {
            return false;
        }
        const auto& result = model->optimizer_result();
        std::cout << std::left << std::setw(26) << name << std::right << std::setw(7) << result.iterations
                  << std::setw(11) << (result.converged ? "yes" : "no") << std::setw(12)
                  << model->neg_log_marginal_likelihood() << std::setw(10) << pred->mean[0] << '\n';
        return std::abs(pred->mean[0] - truth(0.35)) < 0.15;
    }
}  // namespace

int main()
{
    bool ok = true;
    std::cout << std::fixed << std::setprecision(4);

    // ---- パート 1: 同じ回帰問題に対する組込み勾配不要最適化器の比較 -----------------------------------------
    std::vector<double> x(n_train);
    std::vector<double> y(n_train);
    cxxgpr::Xoshiro256PlusPlus rng(42);
    for (std::size_t i = 0; i < n_train; ++i)
    {
        x[i] = static_cast<double>(i) / static_cast<double>(n_train - 1);
        y[i] = truth(x[i]) + 0.05 * sample_normal(rng);
    }
    std::cout << "truth at 0.35 = " << truth(0.35) << '\n';
    std::cout << std::left << std::setw(26) << "optimizer" << std::right << std::setw(7) << "iters" << std::setw(11)
              << "converged" << std::setw(12) << "neg-log-ML" << std::setw(10) << "mean@0.35" << '\n';

    // [compare]
    using namespace cxxgpr::optimizer;
    ok = run_on_gp("NelderMead", NelderMead{}.with_max_iterations(400), x, y) && ok;
    ok =
        run_on_gp("FastSimulatedAnnealing", FastSimulatedAnnealing{}.with_max_iterations(400).with_seed(7), x, y) && ok;
    ok = run_on_gp("NelderMead + 3 restarts", NelderMead{}.with_max_iterations(400).with_restarts(3, 11), x, y) && ok;
    ok = run_on_gp("Fixed", Fixed{}, x, y) && ok;
    ok = run_on_gp("RandomSearch (custom)", RandomSearch{}, x, y) && ok;
    // [end]

    // ---- パート 2: 最適化器を直接駆動する -------------------------------------------------------------------
    std::cout << "\nDirect use on a quadratic objective (optimum at exp(t) = 2, 0.5, 10):\n";
    const std::vector<double> target{std::log(2.0), std::log(0.5), std::log(10.0)};
    const std::vector<double> weights{1.0, 4.0, 0.25};
    const std::vector<double> start{0.0, 0.0, 0.0};  // 各パラメータの log(1)

    // [direct]
    Quadratic objective(target, weights);
    auto result = NelderMead{}.with_max_iterations(500).optimize(objective, start);
    if (!result)
    {
        std::cerr << result.error().message() << '\n';
        return 1;
    }
    std::cout << "NelderMead: converged = " << std::boolalpha << result->converged
              << ", iterations = " << result->iterations << ", value = " << std::scientific << std::setprecision(2)
              << result->value << std::fixed << std::setprecision(4) << '\n';
    std::cout << "  parameters = ";
    for (const double theta : result->params)
    {
        std::cout << std::exp(theta) << ' ';  // パラメータは対数空間にある
    }
    std::cout << '\n';
    // [end]
    ok = ok && result->value < 1e-4;

    auto fsa = FastSimulatedAnnealing{}.with_max_iterations(3000).with_seed(3).optimize(objective, start);
    auto fixed = Fixed{}.optimize(objective, start);
    if (!fsa || !fixed)
    {
        return 1;
    }
    std::cout << std::scientific << std::setprecision(2);
    std::cout << "FSA   value = " << fsa->value << " (" << fsa->iterations << " iterations)\n";
    std::cout << "Fixed value = " << fixed->value << " (" << fixed->iterations << " iterations)\n";
    std::cout << std::fixed << std::setprecision(4);
    ok = ok && fsa->value < 0.5 && fixed->iterations == 0;

    // ---- パート 3: リスタートは決定論的である ---------------------------------------------------------------
    // [restarts]
    const auto multi = NelderMead{}.with_max_iterations(400).with_restarts(5, 2024);
    auto first = multi.optimize(objective, start);
    auto second = multi.optimize(objective, start);
    if (!first || !second)
    {
        return 1;
    }
    bool identical = first->params.size() == second->params.size();
    for (std::size_t i = 0; identical && i < first->params.size(); ++i)
    {
        identical = std::bit_cast<std::uint64_t>(first->params[i]) == std::bit_cast<std::uint64_t>(second->params[i]);
    }
    std::cout << "restarts with the same seed give bit-identical results: " << (identical ? "yes" : "no") << '\n';
    // [end]
    ok = ok && identical && first->params.size() == 3;

    // ---- パート 4: LogBounds --------------------------------------------------------------------------------
    // [log-bounds]
    auto bounds = LogBounds::from_objective(objective);
    if (!bounds)
    {
        return 1;
    }
    std::array<double, 3> theta{std::log(2.0), std::log(0.5), 0.0};  // (log 0.01, log 100) 内の対数空間値
    std::array<double, 3> z{};
    std::array<double, 3> theta_back{};
    if (!bounds->to_unconstrained(theta, z))
    {
        return 1;
    }
    bounds->to_constrained(z, theta_back);
    std::cout << "z = (" << z[0] << ", " << z[1] << ", " << z[2]
              << "); round trip error = " << std::abs(theta_back[0] - theta[0]) << '\n';
    // [end]
    ok = ok && std::abs(theta_back[0] - theta[0]) < 1e-12 && std::abs(z[2]) < 1e-12;

    return ok ? 0 : 1;
}
