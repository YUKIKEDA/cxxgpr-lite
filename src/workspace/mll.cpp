// SPDX-License-Identifier: Apache-2.0
/// @file mll.cpp
/// @brief Implementation and explicit instantiation of RFP negative marginal log-likelihood evaluation.

#include "cxxgpr/workspace/mll.hpp"

#include "cxxgpr/core/checked.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>

#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"

namespace cxxgpr
{

    namespace
    {

        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<const DistanceCache<typename P::Storage>*, GprError> prepare_fit_dist_cache(
            const CompiledKernel<typename P::Storage>& kernel, MatrixRef<typename P::Storage> x, FitBuffers<P>& buffers
        )
        {
            if (!buffers.dist.has_value())
            {
                return nullptr;
            }
            const bool need_dist = kernel.reads_distances();
            const bool need_ard = kernel.needs_ard_sq_diff();
            if (!need_dist && !need_ard)
            {
                return &(*buffers.dist);
            }
            const bool matches = buffers.dist->num_points() == x.rows() && buffers.dist->num_dims() == x.cols()
                && (!need_dist || buffers.dist->has_dist()) && (!need_ard || buffers.dist->has_ard());
            if (!matches)
            {
                if (auto ok = buffers.dist->ensure(x, need_dist, need_ard, DistanceCachePolicy::Cached);
                    !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
            }
            return &(*buffers.dist);
        }

    }  // namespace

    template <PrecisionPolicyConcept P>
    std::expected<double, GprError> factor_and_mll(
        const CompiledKernel<typename P::Storage>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<typename P::Storage> x,
        std::span<const typename P::Storage> y,
        FitBuffers<P>& buffers
    )
    {
        using Storage = typename P::Storage;
        if (x.is_empty() || x.data() == nullptr || y.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = buffers.core.order();
        if (x.rows() != n || y.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("training sample count mismatch"));
        }
        for (const Storage val : y)
        {
            if (!std::isfinite(val))
            {
                return std::unexpected(GprError::non_finite_input());
            }
        }

        auto dist_ptr = prepare_fit_dist_cache(kernel, x, buffers);
        if (!dist_ptr.has_value())
        {
            return std::unexpected(std::move(dist_ptr).error());
        }

        if (buffers.core.nested.rfp_depth() < kernel.nested_depth() || buffers.core.nested.rfp_stride() < rfp_size(n))
        {
            buffers.core.nested.resize_rfp(kernel.nested_depth(), n);
        }

        std::expected<void, GprError> eval_res;
        if (*dist_ptr != nullptr && ((*dist_ptr)->has_dist() || (*dist_ptr)->has_ard()))
        {
            eval_res = kernel.apply_cached(
                x, **dist_ptr, buffers.core.k_mut(), buffers.core.exp_mut(), buffers.core.nested
            );
        }
        else
        {
            eval_res = kernel.apply_points(
                x, buffers.core.k_mut(), buffers.core.exp_mut(), buffers.core.nested
            );
        }
        if (!eval_res.has_value())
        {
            return std::unexpected(std::move(eval_res).error());
        }
        if (auto diag_res = linalg::rfp::rfp_add_to_diag(
                buffers.core.k_mut(), static_cast<Storage>(likelihood.noise_variance())
            );
            !diag_res.has_value())
        {
            return std::unexpected(std::move(diag_res).error());
        }

        if (auto chol_res = linalg::rfp::rfp_cholesky_in_place(buffers.core.k_mut(), CholeskyStage::Fit);
            !chol_res.has_value())
        {
            return std::unexpected(std::move(chol_res).error());
        }

        std::ranges::copy(y, buffers.core.rhs.begin());
        if (auto sol_ok = linalg::rfp::rfp_solve_llt_in_place(
                buffers.core.k_ref(), std::span<Storage>(buffers.core.rhs),
                linalg::detail::FactorValidation::AlreadyValidated
            );
            !sol_ok.has_value())
        {
            return std::unexpected(std::move(sol_ok).error());
        }

        double dot_val = 0.0;
        for (std::size_t i = 0U; i < n; ++i)
        {
            dot_val += static_cast<double>(y[i]) * static_cast<double>(buffers.core.rhs[i]);
        }
        if (!std::isfinite(dot_val))
        {
            return std::unexpected(GprError::non_finite_input());
        }

        auto logdet_res =
            linalg::rfp::rfp_log_det_from_l(buffers.core.k_ref(), linalg::detail::FactorValidation::AlreadyValidated);
        if (!logdet_res.has_value())
        {
            return std::unexpected(std::move(logdet_res).error());
        }
        const auto n_dbl = static_cast<double>(n);
        return 0.5 * (dot_val + *logdet_res + (n_dbl * std::log(2.0 * std::numbers::pi)));
    }

    template std::expected<double, GprError> factor_and_mll<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<float>&,
        const GaussianLikelihood&,
        MatrixRef<float>,
        std::span<const float>,
        FitBuffers<MixedPrecision<ReevaluateKernel>>&
    );

}  // namespace cxxgpr
