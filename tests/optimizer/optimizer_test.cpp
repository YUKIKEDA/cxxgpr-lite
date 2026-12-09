// SPDX-License-Identifier: Apache-2.0
/// @file optimizer_test.cpp
/// @brief Unit, property, and negative tests for LogBounds, Fixed, NelderMead, and FastSimulatedAnnealing.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/optimizer/bounds.hpp"
#include "cxxgpr/optimizer/fixed.hpp"
#include "cxxgpr/optimizer/fsa.hpp"
#include "cxxgpr/optimizer/nelder_mead.hpp"
#include "cxxgpr/optimizer/objective.hpp"

namespace
{

    static_assert(!cxxgpr::optimizer_uses_change_indices_v<cxxgpr::optimizer::Fixed>);
    static_assert(!cxxgpr::optimizer_uses_change_indices_v<cxxgpr::optimizer::NelderMead>);
    static_assert(cxxgpr::optimizer_uses_change_indices_v<cxxgpr::optimizer::FastSimulatedAnnealing>);

    class QuadraticObjective final : public cxxgpr::optimizer::Objective
    {
    public:
        QuadraticObjective(std::vector<double> target, std::vector<cxxgpr::Interval> bounds) :
            target_(std::move(target)),
            bounds_(std::move(bounds))
        {
        }

        [[nodiscard]] std::size_t dim() const noexcept override { return target_.size(); }

        [[nodiscard]] std::expected<double, cxxgpr::GprError> value(std::span<const double> params) override
        {
            if (params.size() != target_.size())
            {
                return std::unexpected(cxxgpr::GprError::length_mismatch("params length mismatch"));
            }
            ++eval_count_;
            double sum = 0.0;
            for (std::size_t i = 0; i < target_.size(); ++i)
            {
                const double d = params[i] - target_[i];
                sum += 0.5 * d * d;
            }
            return sum;
        }

        [[nodiscard]] std::expected<double, cxxgpr::GprError> value_at_changes(
            std::span<const double> params, std::span<const std::size_t> changed_indices
        ) override
        {
            ++changed_eval_count_;
            last_changed_count_ = changed_indices.size();
            return value(params);
        }

        [[nodiscard]] std::expected<void, cxxgpr::GprError> fill_intervals(std::span<cxxgpr::Interval> out) const override
        {
            if (out.size() != bounds_.size())
            {
                return std::unexpected(cxxgpr::GprError::length_mismatch("intervals length mismatch"));
            }
            std::ranges::copy(bounds_, out.begin());
            return {};
        }

        [[nodiscard]] std::size_t eval_count() const noexcept { return eval_count_; }
        [[nodiscard]] std::size_t changed_eval_count() const noexcept { return changed_eval_count_; }
        [[nodiscard]] std::size_t last_changed_count() const noexcept { return last_changed_count_; }

    private:
        std::vector<double> target_;
        std::vector<cxxgpr::Interval> bounds_;
        std::size_t eval_count_{0};
        std::size_t changed_eval_count_{0};
        std::size_t last_changed_count_{0};
    };

    class MultiModalObjective final : public cxxgpr::optimizer::Objective
    {
    public:
        MultiModalObjective() :
            bounds_{cxxgpr::Interval::positive(0.1, 10.0).value()}
        {
        }

        [[nodiscard]] std::size_t dim() const noexcept override { return 1U; }

        [[nodiscard]] std::expected<double, cxxgpr::GprError> value(std::span<const double> p) override
        {
            const double x = std::exp(p[0]);
            const double local = -1.0 * std::exp(-8.0 * (x - 0.6) * (x - 0.6));
            const double global = -3.0 * std::exp(-2.0 * (x - 4.0) * (x - 4.0));
            return local + global + 0.02 * (x - 4.0) * (x - 4.0);
        }

        [[nodiscard]] std::expected<void, cxxgpr::GprError> fill_intervals(std::span<cxxgpr::Interval> out) const override
        {
            if (out.size() != bounds_.size())
            {
                return std::unexpected(cxxgpr::GprError::length_mismatch("intervals length mismatch"));
            }
            out[0] = bounds_[0];
            return {};
        }

    private:
        std::array<cxxgpr::Interval, 1> bounds_;
    };

    TEST(OptimizerTest, LogBoundsValidateAndRoundTrip)
    {
        const std::array<cxxgpr::Interval, 2> intervals{
            cxxgpr::Interval::positive(0.05, 10.0).value(),
            cxxgpr::Interval::positive(1e-4, 1.0).value(),
        };
        auto lb = cxxgpr::optimizer::LogBounds::from_intervals(intervals);
        ASSERT_TRUE(lb.has_value());
        EXPECT_EQ(lb->dim(), 2U);

        const std::array<double, 2> theta{std::log(0.5), std::log(0.02)};
        EXPECT_TRUE(lb->validate_log_params(theta).has_value());

        std::array<double, 2> u{};
        ASSERT_TRUE(lb->to_unconstrained(theta, u).has_value());
        EXPECT_TRUE(std::isfinite(u[0]));
        EXPECT_TRUE(std::isfinite(u[1]));
    }

    TEST(OptimizerTest, FixedNelderMeadAndFsaBehaveAsSpecified)
    {
        const std::vector<double> target{std::log(1.5), std::log(0.4)};
        const std::vector<cxxgpr::Interval> bounds{
            cxxgpr::Interval::positive(0.05, 10.0).value(),
            cxxgpr::Interval::positive(0.05, 10.0).value(),
        };
        const std::array<double, 2> init{std::log(0.3), std::log(2.2)};

        // Fixed
        {
            QuadraticObjective obj(target, bounds);
            const auto res = cxxgpr::optimizer::Fixed{}.optimize(obj, init);
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->params.size(), 2U);
            EXPECT_DOUBLE_EQ(res->params[0], init[0]);
            EXPECT_DOUBLE_EQ(res->params[1], init[1]);
            EXPECT_EQ(res->iterations, 0U);
            EXPECT_EQ(obj.eval_count(), 1U);
        }

        // Nelder-Mead
        {
            QuadraticObjective obj(target, bounds);
            const auto opt = cxxgpr::optimizer::NelderMead().with_max_iterations(400U).with_tolerance(1e-10);
            const auto res = opt.optimize(obj, init);
            ASSERT_TRUE(res.has_value());
            EXPECT_NEAR(res->params[0], target[0], 1e-3);
            EXPECT_NEAR(res->params[1], target[1], 1e-3);
            EXPECT_LT(res->value, 1e-6);
        }

        // FastSimulatedAnnealing (single-coordinate updates exercise value_at_changes)
        {
            QuadraticObjective obj(target, bounds);
            const auto opt = cxxgpr::optimizer::FastSimulatedAnnealing()
                                 .with_max_iterations(400U)
                                 .with_seed(42U);
            const auto res = opt.optimize(obj, init);
            ASSERT_TRUE(res.has_value());
            EXPECT_LT(res->value, 0.05);
            EXPECT_GT(obj.changed_eval_count(), 0U);
            EXPECT_EQ(obj.last_changed_count(), 1U);
        }
    }

    TEST(OptimizerTest, RestartsFindGlobalOptimumDeterministically)
    {
        MultiModalObjective obj1;
        MultiModalObjective obj2;
        const std::array<double, 1> init{std::log(0.6)};

        const auto opt = cxxgpr::optimizer::NelderMead()
                             .with_max_iterations(250U)
                             .with_restarts(8U, 12345U);
        const auto r1 = opt.optimize(obj1, init);
        const auto r2 = opt.optimize(obj2, init);
        ASSERT_TRUE(r1.has_value());
        ASSERT_TRUE(r2.has_value());
        EXPECT_DOUBLE_EQ(r1->value, r2->value);
        EXPECT_DOUBLE_EQ(r1->params[0], r2->params[0]);
        EXPECT_LT(r1->value, -1.0);
    }

    TEST(OptimizerTest, NegativeControlsRejectInvalidInputsAndConfigs)
    {
        const std::vector<double> target{0.0, 0.0};
        const std::vector<cxxgpr::Interval> bounds{
            cxxgpr::Interval::positive(0.1, 10.0).value(),
            cxxgpr::Interval::positive(0.1, 10.0).value(),
        };
        QuadraticObjective obj(target, bounds);

        const std::array<double, 1> bad_len{0.0};
        EXPECT_EQ(cxxgpr::optimizer::NelderMead{}.optimize(obj, bad_len).error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        EXPECT_EQ(cxxgpr::optimizer::FastSimulatedAnnealing{}.optimize(obj, bad_len).error().code(), cxxgpr::GprErrorCode::LengthMismatch);
        EXPECT_EQ(cxxgpr::optimizer::Fixed{}.optimize(obj, bad_len).error().code(), cxxgpr::GprErrorCode::LengthMismatch);

        const std::array<double, 2> bad_nan{std::numeric_limits<double>::quiet_NaN(), 0.0};
        EXPECT_EQ(cxxgpr::optimizer::NelderMead{}.optimize(obj, bad_nan).error().code(), cxxgpr::GprErrorCode::NonFiniteInput);

        const std::span<const double> empty{};
        EXPECT_EQ(cxxgpr::optimizer::NelderMead{}.optimize(obj, empty).error().code(), cxxgpr::GprErrorCode::EmptyInput);
    }

}  // namespace
