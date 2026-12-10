// SPDX-License-Identifier: Apache-2.0
/// @file bounds.cpp
/// @brief Implementations of LogBounds midpoint unit-Jacobian logit transforms and EvalCache.
/// @details Implements validated open log-space bounds, overflow-safe logit/sigmoid mappings,
/// first- and second-order chain rules, deterministic log-uniform sampling, and cached evaluation.

#include "cxxgpr/optimizer/bounds.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace cxxgpr::optimizer
{
    namespace
    {

        /// @brief Magnitude clamp applied to scaled logit inputs before exp() to avoid overflow.
        constexpr double k_logit_clamp = 36.0;

        /// @brief Evaluates the logistic sigmoid 1 / (1 + exp(-s)) safely without floating-point overflow.
        /// @details Clamps s to [-k_logit_clamp, k_logit_clamp] and branches on the sign of s so exp()
        /// always receives a non-positive argument.
        /// @param[in] s Input real value.
        /// @return Logistic sigmoid value strictly inside (0, 1).
        [[nodiscard]] double stable_sigmoid(double s) noexcept
        {
            // Clamp extreme arguments and choose the negative-exponent branch to prevent overflow.
            const double clamped = std::clamp(s, -k_logit_clamp, k_logit_clamp);
            if (clamped >= 0.0)
            {
                const double e = std::exp(-clamped);
                return 1.0 / (1.0 + e);
            }
            const double e = std::exp(clamped);
            return e / (1.0 + e);
        }

        /// @brief Clamps val strictly inside the open interval (lo, hi) using adjacent representable doubles.
        /// @details Prevents round-off in sigmoid scaling from touching endpoints lo or hi.
        /// @param[in] val Candidate scalar inside or near (lo, hi).
        /// @param[in] lo Exclusive lower bound.
        /// @param[in] hi Exclusive upper bound.
        /// @return Value clamped to [std::nextafter(lo, hi), std::nextafter(hi, lo)].
        [[nodiscard]] double clamp_strict_interior(double val, double lo, double hi) noexcept
        {
            // Step inward by 1 ULP from both endpoints so open-interval checks always hold.
            const double min_val = std::nextafter(lo, hi);
            const double max_val = std::nextafter(hi, lo);
            return std::clamp(val, min_val, max_val);
        }

    }  // namespace

    /// @brief Builds log-space bounds from Objective::fill_intervals(), requiring 0 < lo < hi.
    /// @details Queries obj.dim(), fills user-space intervals, and delegates to from_intervals().
    /// @param[in] obj Optimization objective providing open user-space parameter intervals.
    /// @return Validated LogBounds, or GprError if obj is zero-dimensional or has invalid bounds.
    /// @retval GprErrorCode::EmptyInput When obj.dim() == 0.
    /// @retval GprErrorCode::InvalidInterval When any interval violates 0 < lo < hi or finite logs.
    std::expected<LogBounds, GprError> LogBounds::from_objective(const Objective& obj)
    {
        const std::size_t d = obj.dim();
        if (d == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        std::vector<Interval> intervals(d, Interval::default_positive());
        if (auto res = obj.fill_intervals(intervals); !res.has_value())
        {
            return std::unexpected(std::move(res).error());
        }
        return from_intervals(intervals);
    }

    /// @brief Builds log-space bounds from explicit user-space open intervals (0 < lo < hi).
    /// @details Verifies non-emptiness, finiteness, strict positivity, and finite ordered log bounds.
    /// @param[in] intervals Span of open user-space intervals (lo, hi).
    /// @return Validated LogBounds, or GprError if intervals is empty or any bound is invalid.
    /// @retval GprErrorCode::EmptyInput When intervals is empty.
    /// @retval GprErrorCode::InvalidInterval When any interval violates 0 < lo < hi or finite logs.
    std::expected<LogBounds, GprError> LogBounds::from_intervals(std::span<const Interval> intervals)
    {
        if (intervals.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        std::vector<double> lo_log;
        std::vector<double> hi_log;
        lo_log.reserve(intervals.size());
        hi_log.reserve(intervals.size());
        // Convert positive user-space bounds (lo, hi) to ordered finite log-space bounds.
        for (const auto& iv : intervals)
        {
            if (!std::isfinite(iv.lo()) || !std::isfinite(iv.hi()) || iv.lo() <= 0.0 || iv.lo() >= iv.hi())
            {
                return std::unexpected(GprError::invalid_interval_bounds(iv.lo(), iv.hi()));
            }
            const double l = std::log(iv.lo());
            const double u = std::log(iv.hi());
            if (!std::isfinite(l) || !std::isfinite(u) || l >= u)
            {
                return std::unexpected(GprError::invalid_interval_bounds(iv.lo(), iv.hi()));
            }
            lo_log.push_back(l);
            hi_log.push_back(u);
        }
        return LogBounds(std::move(lo_log), std::move(hi_log));
    }

    /// @brief Validates that theta is finite, has length dim(), and lies strictly inside (lo_log, hi_log).
    /// @details Checks empty span, dimension mismatch, non-finite values, and strict open-interval containment.
    /// @param[in] theta Candidate log-space parameter vector.
    /// @return Empty expected on success, or GprError on invalid count, non-finite entry, or bound breach.
    /// @retval GprErrorCode::EmptyInput When theta is empty.
    /// @retval GprErrorCode::LengthMismatch When theta.size() != dim().
    /// @retval GprErrorCode::NonFiniteInput When any entry of theta is NaN or +/-Inf.
    /// @retval GprErrorCode::InvalidInterval When any theta[i] lies outside (lo_log_[i], hi_log_[i]).
    std::expected<void, GprError> LogBounds::validate_log_params(std::span<const double> theta) const
    {
        const std::size_t d = dim();
        if (theta.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (theta.size() != d)
        {
            return std::unexpected(
                GprError::length_mismatch("initial parameter length must match objective dimension")
            );
        }
        for (std::size_t i = 0; i < d; ++i)
        {
            if (!std::isfinite(theta[i]))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            if (theta[i] <= lo_log_[i] || theta[i] >= hi_log_[i])
            {
                return std::unexpected(GprError::invalid_interval_out_of_range(theta[i], lo_log_[i], hi_log_[i]));
            }
        }
        return {};
    }

    /// @brief Maps constrained log-space theta into unconstrained z with d(theta)/dz = 1 at the midpoint.
    /// @details Validates theta inside open bounds, checks out_z length, and applies
    /// z_i = 0.25 * width_i * log(p_i / (1 - p_i)) for normalized coordinate p_i in (0, 1).
    /// @param[in] theta Strictly interior constrained log-space vector of length dim().
    /// @param[out] out_z Destination span of length dim() receiving unconstrained logit coordinates.
    /// @return Empty expected on success, or GprError on invalid theta or out_z length mismatch.
    /// @retval GprErrorCode::EmptyInput When theta is empty.
    /// @retval GprErrorCode::LengthMismatch When theta.size() != dim() or out_z.size() != dim().
    /// @retval GprErrorCode::NonFiniteInput When theta contains NaN or +/-Inf.
    /// @retval GprErrorCode::InvalidInterval When any theta[i] lies outside (lo_log_[i], hi_log_[i]).
    std::expected<void, GprError> LogBounds::to_unconstrained(
        std::span<const double> theta, std::span<double> out_z
    ) const
    {
        if (auto valid = validate_log_params(theta); !valid.has_value())
        {
            return valid;
        }
        const std::size_t d = dim();
        if (out_z.size() != d)
        {
            return std::unexpected(GprError::length_mismatch("unconstrained buffer length must match dimension"));
        }
        // Apply midpoint unit-Jacobian logit: z = (w / 4) * log((theta - lo) / (hi - theta)).
        for (std::size_t i = 0; i < d; ++i)
        {
            const double width = hi_log_[i] - lo_log_[i];
            const double p = (theta[i] - lo_log_[i]) / width;
            out_z[i] = 0.25 * width * std::log(p / (1.0 - p));
        }
        return {};
    }

    /// @brief Maps unconstrained z back into strictly interior log-space theta.
    /// @details Evaluates lo_log_i + width_i * sigmoid(4 * z_i / width_i) clamped to strict interior.
    /// @param[in] z Unconstrained logit coordinate vector of length dim().
    /// @param[out] out_theta Destination span of length dim() receiving interior log-space theta.
    void LogBounds::to_constrained(std::span<const double> z, std::span<double> out_theta) const noexcept
    {
        const std::size_t d = dim();
        for (std::size_t i = 0; i < d; ++i)
        {
            const double width = hi_log_[i] - lo_log_[i];
            const double sig = stable_sigmoid((4.0 * z[i]) / width);
            out_theta[i] = clamp_strict_interior(lo_log_[i] + (width * sig), lo_log_[i], hi_log_[i]);
        }
    }

    /// @brief Samples a deterministic log-uniform point strictly inside (lo_log, hi_log).
    /// @details Uses rng.open_unit() in (0, 1) and clamps to strict interior of each log-space interval.
    /// @param[in,out] rng Deterministic Xoshiro256PlusPlus generator state.
    /// @param[out] out_theta Destination span of length dim() receiving sampled log-space parameters.
    void LogBounds::sample_log_uniform(Xoshiro256PlusPlus& rng, std::span<double> out_theta) const noexcept
    {
        const std::size_t d = dim();
        for (std::size_t i = 0; i < d; ++i)
        {
            const double u = rng.open_unit();
            const double width = hi_log_[i] - lo_log_[i];
            out_theta[i] = clamp_strict_interior(lo_log_[i] + (width * u), lo_log_[i], hi_log_[i]);
        }
    }

}  // namespace cxxgpr::optimizer
