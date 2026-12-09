// SPDX-License-Identifier: Apache-2.0
/// @file inference.cpp
/// @brief Implementations and explicit instantiations for posterior GPR prediction, covariance, sampling, and LOO.
/// @details Computes posterior means, diagonal/full predictive covariances, deterministic Cholesky
/// posterior draws, and closed-form Leave-One-Out predictions over pre-factored Cholesky models.

#include "cxxgpr/workspace/inference.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/rng.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "linalg/rfp.hpp"
#include "workspace/predict_diagonal.hpp"

namespace cxxgpr
{
    namespace detail
    {
        template <KernelScalarConcept AccumT, KernelScalarConcept T1, KernelScalarConcept T2>
        [[nodiscard]] inline AccumT dot_accum(const T1* a, const T2* b, std::size_t n) noexcept
        {
            double sum = 0.0;
            for (std::size_t i = 0U; i < n; ++i)
            {
                sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            }
            return static_cast<AccumT>(sum);
        }
    }  // namespace detail

    namespace
    {

        /// @brief Validates training features, Cholesky factor, weight vector alpha, and query features.
        /// @details Enforces non-emptiness, n x n factor shape, alpha length n, feature column parity,
        /// and finiteness of alpha before allocating or mutating workspace buffers.
        /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
        /// @param[in] x_train Column-major n x d training feature matrix view.
        /// @param[in] l_factor Square n x n lower Cholesky factor view.
        /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision.
        /// @param[in] x_query Column-major m x d query feature matrix view.
        /// @return Empty expected on success, or GprError if any check fails.
        /// @retval GprErrorCode::EmptyInput When any input view or alpha span is empty.
        /// @retval GprErrorCode::LengthMismatch When l_factor is not n x n or alpha.size() != n.
        /// @retval GprErrorCode::DimensionMismatch When x_query.cols() != x_train.cols().
        /// @retval GprErrorCode::NonFiniteInput When alpha contains NaN or +/-Inf.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<void, GprError> validate_predict_inputs(
            MatrixRef<typename P::Storage> x_train,
            RfpRef<typename P::Storage> l_factor,
            std::span<const typename P::Refine> alpha,
            MatrixRef<typename P::Storage> x_query
        )
        {
            // Enforce validation order: non-empty -> factor & alpha dimensions -> feature dim -> finiteness.
            if (x_train.is_empty() || x_query.is_empty() || l_factor.is_empty() || l_factor.data() == nullptr
                || alpha.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            const std::size_t n = x_train.rows();
            const std::size_t d = x_train.cols();
            if (l_factor.order() != n)
            {
                return std::unexpected(
                    GprError::length_mismatch("Cholesky factor dimension must match training samples")
                );
            }
            if (alpha.size() != n)
            {
                return std::unexpected(GprError::length_mismatch("alpha length must match training sample count"));
            }
            if (x_query.cols() != d)
            {
                return std::unexpected(GprError::dimension_mismatch(x_query.cols(), d));
            }
            for (const auto val : alpha)
            {
                if (!std::isfinite(val))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Evaluates K_* = k(X, X_*), forms posterior mean mu_* = K_*^T * alpha, and solves V = L^-1 * K_*.
        /// @details Grows workspace monotonically if needed, computes cross-covariance in Storage precision,
        /// accumulates K_*^T * alpha in Refine precision into out_mean, and overwrites workspace.query_k_star
        /// in place via linalg::solve_lower_in_place().
        /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
        /// @param[in] kernel Compiled execution-layer kernel tree.
        /// @param[in] x_train Column-major n x d training coordinate matrix.
        /// @param[in] l_factor Square n x n lower Cholesky factor L.
        /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision.
        /// @param[in] x_query Column-major m x d query coordinate matrix.
        /// @param[in,out] workspace Reusable query-time workspace storing K_* and then V = L^-1 * K_*.
        /// @param[in] validation Whether the model owns a verified factor.
        /// @param[out] out_mean Output vector resized to m receiving posterior mean mu_*.
        /// @return Empty expected on success, or GprError on invalid inputs, kernel error, or solve failure.
        /// @retval GprErrorCode::EmptyInput When inputs are empty.
        /// @retval GprErrorCode::LengthMismatch When l_factor or alpha sizes disagree with n.
        /// @retval GprErrorCode::DimensionMismatch When x_query.cols() != x_train.cols() or disagrees with ARD.
        /// @retval GprErrorCode::NonFiniteInput When alpha or coordinates contain NaN or +/-Inf.
        /// @retval GprErrorCode::SizeOverflow When workspace dimensions overflow std::size_t.
        /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor has a non-positive diagonal pivot.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<void, GprError> compute_mean_and_v_into(
            const CompiledKernel<typename P::Storage>& kernel,
            MatrixRef<typename P::Storage> x_train,
            RfpRef<typename P::Storage> l_factor,
            std::span<const typename P::Refine> alpha,
            MatrixRef<typename P::Storage> x_query,
            QueryWorkspace<P>& workspace,
            std::vector<typename P::Refine>& out_mean,
            linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
        )
        {
            using Storage = P::Storage;
            using Refine = P::Refine;

            if (auto valid = validate_predict_inputs<P>(x_train, l_factor, alpha, x_query); !valid.has_value())
            {
                return valid;
            }

            const std::size_t n = x_train.rows();
            const std::size_t m = x_query.rows();
            const std::size_t d = x_train.cols();

            // Grow query workspace once if dimensions exceed current capacity.
            if (auto ens = workspace.ensure(n, m, d, kernel.nested_depth()); !ens.has_value())
            {
                return ens;
            }

            // Evaluate cross-covariance matrix K_* = k(X_train, X_query) into query_k_star.
            MatrixMut<Storage> k_star_mut(workspace.query_k_star.data(), n, m, n);
            MatrixMut<Storage> scratch_mut(workspace.query_scratch.data(), n, m, n);
            if (auto cross =
                    kernel.apply_cross_points(x_train, x_query, k_star_mut, scratch_mut, workspace.query_nested);
                !cross.has_value())
            {
                return cross;
            }

            // Compute posterior mean mu_* = K_*^T * alpha in Refine precision before overwriting K_*.
            out_mean.resize(m);
            const std::size_t n_local = n;
            const std::size_t m_local = m;
            const Storage* k_star_ptr = workspace.query_k_star.data();
            const Refine* alpha_ptr = alpha.data();
            Refine* mean_ptr = out_mean.data();

            const auto m_signed = static_cast<std::ptrdiff_t>(m_local);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_local * m_local) >= 65536U)
#endif
            for (std::ptrdiff_t col_idx = 0; col_idx < m_signed; ++col_idx)
            {
                const auto j = static_cast<std::size_t>(col_idx);
                const Storage* col_ptr = k_star_ptr + (j * n_local);
                mean_ptr[j] = detail::dot_accum<Refine>(col_ptr, alpha_ptr, n_local);
            }

            // Overwrite K_* in place with V = L^-1 * K_* for subsequent variance/covariance projection.
            if (auto solve = linalg::rfp::rfp_solve_lower_in_place(l_factor, k_star_mut, validation);
                !solve.has_value())
            {
                return solve;
            }

            return {};
        }

    }  // namespace

    /// @brief Computes posterior mean and diagonal predictive variance into out using pre-allocated buffers.
    /// @details Calls compute_mean_and_v_into() to obtain mu_* and V = L^-1 * K_*, evaluates k(x*_j, x*_j)
    /// into workspace.query_kss without heap allocation, and forms max(0, k_** - ||v_j||_2^2) (+ sigma_n^2).
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] kernel Compiled execution-layer kernel tree in storage precision.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] x_train Column-major n x d training feature matrix in storage precision.
    /// @param[in] l_factor Square n x n lower Cholesky factor L of A = K + sigma_n^2 I.
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] x_query Column-major m x d query feature matrix in storage precision.
    /// @param[in] options Prediction configuration selecting latent or observation variance.
    /// @param[in,out] workspace Reusable query-time prediction workspace grown on demand.
    /// @param[in] validation Whether the model owns a verified factor.
    /// @param[out] out Destination Prediction structure populated with length-m mean and variance vectors.
    /// @return Empty expected on success, or GprError on invalid inputs, dimensions, or triangular solve failure.
    /// @retval GprErrorCode::EmptyInput When x_train, x_query, l_factor, or alpha is empty.
    /// @retval GprErrorCode::LengthMismatch When l_factor is not n x n or alpha.size() != n.
    /// @retval GprErrorCode::DimensionMismatch When x_query.cols() != x_train.cols() or disagrees with ARD dims.
    /// @retval GprErrorCode::NonFiniteInput When alpha or coordinates contain NaN or +/-Inf.
    /// @retval GprErrorCode::SizeOverflow When workspace sizing overflows std::size_t.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor has a non-positive diagonal pivot.
    /// @retval GprErrorCode::NonFiniteKernelValue When a latent predictive variance is NaN or +/-Inf.
    template <PrecisionPolicyConcept P>
    std::expected<void, GprError> detail::predict_diagonal_into(
        const CompiledKernel<typename P::Storage>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<typename P::Storage> x_train,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        MatrixRef<typename P::Storage> x_query,
        const PredictOptions& options,
        QueryWorkspace<P>& workspace,
        Prediction<typename P::Refine>& out,
        linalg::detail::FactorValidation validation
    )
    {
        using Storage = P::Storage;
        using Refine = P::Refine;

        if (auto mv =
                compute_mean_and_v_into<P>(kernel, x_train, l_factor, alpha, x_query, workspace, out.mean, validation);
            !mv.has_value())
        {
            return mv;
        }

        // Evaluate prior self-variances k(x*_j, x*_j) using pre-allocated diagonal scratch.
        const std::size_t n = x_train.rows();
        const std::size_t m = x_query.rows();
        std::span<Storage> kss_span(workspace.query_kss.data(), m);
        if (auto diag = kernel.fill_diag(x_query, kss_span, workspace.query_diag_scratch); !diag.has_value())
        {
            return diag;
        }

        out.variance.resize(m);
        out.variance_kind = options.variance_kind;

        // Add observation noise variance only when predicting noisy observations rather than latent f*.
        const Refine noise_var = (options.variance_kind == VarianceKind::Observation)
            ? static_cast<Refine>(likelihood.noise_variance())
            : Refine{0};
        const Storage* v_ptr = workspace.query_k_star.data();
        const Storage* kss_ptr = workspace.query_kss.data();
        Refine* var_ptr = out.variance.data();

        // Store the unclamped latent variance k(x*_j, x*_j) - ||V_:,j||_2^2 for every query column.
        const auto m_signed = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * m) >= 65536U)
#endif
        for (std::ptrdiff_t col_idx = 0; col_idx < m_signed; ++col_idx)
        {
            const auto j = static_cast<std::size_t>(col_idx);
            const Storage* v_col = v_ptr + (j * n);
            const auto sq_norm = detail::dot_accum<Refine>(v_col, v_col, n);
            const auto prior_var = static_cast<Refine>(kss_ptr[j]);
            var_ptr[j] = prior_var - sq_norm;
        }

        // Reject a non-finite latent variance before clamping: max(0, NaN) and max(0, -Inf) would both
        // silently become 0. Then clamp rounding-induced negatives to 0 and add the observation noise.
        for (std::size_t j = 0; j < m; ++j)
        {
            const Refine latent_var = var_ptr[j];
            if (!std::isfinite(latent_var))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            var_ptr[j] = std::max(Refine{0}, latent_var) + noise_var;
        }

        return {};
    }

    /// @brief Computes posterior mean and diagonal predictive variance into out using pre-allocated buffers.
    /// @details Calls compute_mean_and_v_into() to obtain mu_* and V = L^-1 * K_*, evaluates k(x*_j, x*_j)
    /// into workspace.query_kss without heap allocation, and forms max(0, k_** - ||v_j||_2^2) (+ sigma_n^2).
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] kernel Compiled execution-layer kernel tree in storage precision.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] x_train Column-major n x d training feature matrix in storage precision.
    /// @param[in] l_factor Square n x n lower Cholesky factor L of A = K + sigma_n^2 I.
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] x_query Column-major m x d query feature matrix in storage precision.
    /// @param[in] options Prediction configuration selecting latent or observation variance.
    /// @param[in,out] workspace Reusable query-time prediction workspace grown on demand.
    /// @param[out] out Destination Prediction structure populated with length-m mean and variance vectors.
    /// @return Empty expected on success, or GprError on invalid inputs, dimensions, or triangular solve failure.
    /// @retval GprErrorCode::EmptyInput When x_train, x_query, l_factor, or alpha is empty.
    /// @retval GprErrorCode::LengthMismatch When l_factor is not n x n or alpha.size() != n.
    /// @retval GprErrorCode::DimensionMismatch When x_query.cols() != x_train.cols() or disagrees with ARD dims.
    /// @retval GprErrorCode::NonFiniteInput When alpha or coordinates contain NaN or +/-Inf.
    /// @retval GprErrorCode::SizeOverflow When workspace sizing overflows std::size_t.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor has a non-positive diagonal pivot.
    /// @retval GprErrorCode::NonFiniteKernelValue When a latent predictive variance is NaN or +/-Inf.
    template <PrecisionPolicyConcept P>
    std::expected<void, GprError> predict_into(
        const CompiledKernel<typename P::Storage>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<typename P::Storage> x_train,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        MatrixRef<typename P::Storage> x_query,
        const PredictOptions& options,
        QueryWorkspace<P>& workspace,
        Prediction<typename P::Refine>& out
    )
    {
        return detail::predict_diagonal_into<P>(
            kernel, likelihood, x_train, l_factor, alpha, x_query, options, workspace, out,
            linalg::detail::FactorValidation::Check
        );
    }

    /// @brief Computes posterior mean and diagonal predictive variance for query points x_query.
    /// @details Allocates a Prediction<P::Refine> instance and delegates to predict_into().
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] kernel Compiled execution-layer kernel tree in storage precision.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] x_train Column-major n x d training feature matrix in storage precision.
    /// @param[in] l_factor Square n x n lower Cholesky factor L of A = K + sigma_n^2 I.
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] x_query Column-major m x d query feature matrix in storage precision.
    /// @param[in] options Prediction configuration selecting latent or observation variance.
    /// @param[in,out] workspace Reusable query-time prediction workspace grown on demand.
    /// @return Populated Prediction<P::Refine>, or GprError if predict_into() fails.
    /// @retval GprErrorCode::EmptyInput When x_train, x_query, l_factor, or alpha is empty.
    /// @retval GprErrorCode::LengthMismatch When l_factor is not n x n or alpha.size() != n.
    /// @retval GprErrorCode::DimensionMismatch When x_query.cols() != x_train.cols() or disagrees with ARD dims.
    /// @retval GprErrorCode::NonFiniteInput When alpha or coordinates contain NaN or +/-Inf.
    /// @retval GprErrorCode::SizeOverflow When workspace sizing overflows std::size_t.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor has a non-positive diagonal pivot.
    /// @retval GprErrorCode::NonFiniteKernelValue When a latent predictive variance is NaN or +/-Inf.
    template <PrecisionPolicyConcept P>
    std::expected<Prediction<typename P::Refine>, GprError> predict(
        const CompiledKernel<typename P::Storage>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<typename P::Storage> x_train,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        MatrixRef<typename P::Storage> x_query,
        const PredictOptions& options,
        QueryWorkspace<P>& workspace
    )
    {
        Prediction<typename P::Refine> result;
        if (auto res =
                predict_into<P>(kernel, likelihood, x_train, l_factor, alpha, x_query, options, workspace, result);
            !res.has_value())
        {
            return std::unexpected(std::move(res).error());
        }
        return result;
    }

    /// @brief Computes closed-form Leave-One-Out predictive mean and variance (GPML §5.4.2) into out.
    /// @details Evaluates q_ii = [A^-1]_ii via linalg::inv_diag_from_chol_l(), then computes
    /// mu_LOO,i = y_i - alpha_i / q_ii and sigma^2_LOO,i = 1 / q_ii (subtracting sigma_n^2 and
    /// clamping at zero when options.variance_kind == VarianceKind::Latent).
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] l_factor Square n x n lower Cholesky factor L of A = K + sigma_n^2 I.
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] y_train Transformed training target vector y in refine precision (length n).
    /// @param[in] options Prediction configuration selecting latent or observation LOO variance.
    /// @param[in,out] scratch_rfp Caller-provided order-n mutable RFP workspace for L^-1 computation.
    /// @param[in,out] scratch_diag Caller-provided length-n mutable span receiving [A^-1]_ii.
    /// @param[out] out Destination Prediction structure populated with LOO means and variances.
    /// @return Empty expected on success, or GprError on invalid inputs, buffers, or non-positive q_ii.
    /// @retval GprErrorCode::EmptyInput When l_factor, alpha, or y_train is empty.
    /// @retval GprErrorCode::LengthMismatch When l_factor is non-square or alpha/y_train/scratch sizes mismatch.
    /// @retval GprErrorCode::NonFiniteInput When alpha or y_train contains NaN or +/-Inf.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor is singular or yields q_ii <= 0.
    /// @retval GprErrorCode::NonFiniteKernelValue When 1 / q_ii, the LOO mean, or the LOO variance overflows to
    /// non-finite.
    template <PrecisionPolicyConcept P>
    std::expected<void, GprError> loo_predict_into(
        const GaussianLikelihood& likelihood,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        std::span<const typename P::Refine> y_train,
        const PredictOptions& options,
        RfpMut<typename P::Storage> scratch_rfp,
        std::span<double> scratch_diag,
        Prediction<typename P::Refine>& out
    )
    {
        using Refine = P::Refine;

        // Validate non-emptiness, factor geometry, vector lengths, and finiteness upfront.
        if (l_factor.is_empty() || l_factor.data() == nullptr || alpha.empty() || y_train.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = l_factor.order();
        if (alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("alpha length must match factor dimension"));
        }
        if (y_train.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("y_train length must match factor dimension"));
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(alpha[i]) || !std::isfinite(y_train[i]))
            {
                return std::unexpected(GprError::non_finite_input());
            }
        }

        // Compute diagonal of A^-1 = (L * L^T)^-1 in double precision without allocating heap buffers.
        if (auto inv_res = linalg::rfp::rfp_inv_diag_from_l(
                l_factor, scratch_rfp, scratch_diag, linalg::detail::FactorValidation::Check
            );
            !inv_res.has_value())
        {
            return inv_res;
        }

        out.mean.resize(n);
        out.variance.resize(n);
        out.variance_kind = options.variance_kind;

        // Evaluate GPML §5.4.2 closed-form LOO mean y_i - alpha_i / [A^-1]_ii and variance 1 / [A^-1]_ii.
        const auto noise_var = static_cast<Refine>(likelihood.noise_variance());
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto q_ii = static_cast<Refine>(scratch_diag[i]);
            if (!std::isfinite(q_ii) || q_ii <= Refine{0})
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            const Refine inv_q = Refine{1} / q_ii;
            const Refine mean_i = y_train[i] - (alpha[i] / q_ii);
            const Refine var_i =
                (options.variance_kind == VarianceKind::Observation) ? inv_q : std::max(Refine{0}, inv_q - noise_var);
            // Subnormal positive q_ii passes the > 0 check above, yet 1 / q_ii or alpha_i / q_ii can overflow to Inf.
            if (!std::isfinite(inv_q) || !std::isfinite(mean_i) || !std::isfinite(var_i))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out.mean[i] = mean_i;
            out.variance[i] = var_i;
        }

        return {};
    }

    /// @brief Computes closed-form Leave-One-Out predictive mean and variance (GPML §5.4.2).
    /// @details Allocates temporary n x n and length-n scratch buffers and delegates to loo_predict_into().
    /// @tparam P Precision policy type satisfying PrecisionPolicyConcept.
    /// @param[in] likelihood Observation Gaussian noise likelihood providing sigma_n^2.
    /// @param[in] l_factor Square n x n lower Cholesky factor L of A = K + sigma_n^2 I.
    /// @param[in] alpha Pre-solved weight vector A^-1 * y in refine precision (length n).
    /// @param[in] y_train Transformed training target vector y in refine precision (length n).
    /// @param[in] options Prediction configuration selecting latent or observation LOO variance.
    /// @return Populated LOO Prediction<P::Refine>, or GprError on failure.
    /// @retval GprErrorCode::EmptyInput When l_factor, alpha, or y_train is empty.
    /// @retval GprErrorCode::SizeOverflow When n * n overflows std::size_t.
    /// @retval GprErrorCode::LengthMismatch When l_factor is non-square or alpha/y_train lengths mismatch.
    /// @retval GprErrorCode::NonFiniteInput When alpha or y_train contains NaN or +/-Inf.
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix When l_factor is singular or yields q_ii <= 0.
    /// @retval GprErrorCode::NonFiniteKernelValue When 1 / q_ii, the LOO mean, or the LOO variance overflows to
    /// non-finite.
    template <PrecisionPolicyConcept P>
    std::expected<Prediction<typename P::Refine>, GprError> loo_predict(
        const GaussianLikelihood& likelihood,
        RfpRef<typename P::Storage> l_factor,
        std::span<const typename P::Refine> alpha,
        std::span<const typename P::Refine> y_train,
        const PredictOptions& options
    )
    {
        using Storage = P::Storage;

        if (l_factor.is_empty() || l_factor.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = l_factor.order();
        auto rfp_len = checked_rfp_size(n);
        if (!rfp_len.has_value())
        {
            return std::unexpected(std::move(rfp_len).error());
        }
        std::vector<Storage> scratch_rfp(*rfp_len);
        std::vector<double> scratch_diag(n);
        RfpMut<Storage> scratch_mut(scratch_rfp.data(), n);

        Prediction<typename P::Refine> result;
        if (auto res =
                loo_predict_into<P>(likelihood, l_factor, alpha, y_train, options, scratch_mut, scratch_diag, result);
            !res.has_value())
        {
            return std::unexpected(std::move(res).error());
        }
        return result;
    }

    std::expected<Prediction<double>, GprError> loo_predict_f64(
        const GaussianLikelihood& likelihood,
        RfpRef<double> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options
    )
    {
        if (l_factor.is_empty() || l_factor.data() == nullptr || alpha.empty() || y_train.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = l_factor.order();
        if (alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("alpha length must match factor dimension"));
        }
        if (y_train.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("y_train length must match factor dimension"));
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(alpha[i]) || !std::isfinite(y_train[i]))
            {
                return std::unexpected(GprError::non_finite_input());
            }
        }
        auto rfp_len = checked_rfp_size(n);
        if (!rfp_len.has_value())
        {
            return std::unexpected(std::move(rfp_len).error());
        }
        std::vector<double> scratch_rfp(*rfp_len);
        std::vector<double> scratch_diag(n);
        RfpMut<double> scratch_mut(scratch_rfp.data(), n);
        if (auto inv_res = linalg::rfp::rfp_inv_diag_from_l(
                l_factor, scratch_mut, scratch_diag, linalg::detail::FactorValidation::Check
            );
            !inv_res.has_value())
        {
            return std::unexpected(std::move(inv_res).error());
        }
        Prediction<double> out;
        out.mean.resize(n);
        out.variance.resize(n);
        out.variance_kind = options.variance_kind;
        const double noise_var = likelihood.noise_variance();
        for (std::size_t i = 0; i < n; ++i)
        {
            const double q_ii = scratch_diag[i];
            if (!std::isfinite(q_ii) || q_ii <= 0.0)
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            const double inv_q = 1.0 / q_ii;
            const double mean_i = y_train[i] - (alpha[i] / q_ii);
            const double var_i =
                (options.variance_kind == VarianceKind::Observation) ? inv_q : std::max(0.0, inv_q - noise_var);
            if (!std::isfinite(inv_q) || !std::isfinite(mean_i) || !std::isfinite(var_i))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out.mean[i] = mean_i;
            out.variance[i] = var_i;
        }
        return out;
    }

    template std::expected<void, GprError> detail::predict_diagonal_into<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<float>&,
        const GaussianLikelihood&,
        MatrixRef<float>,
        RfpRef<float>,
        std::span<const double>,
        MatrixRef<float>,
        const PredictOptions&,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>&,
        Prediction<double>&,
        linalg::detail::FactorValidation
    );

    template std::expected<void, GprError> predict_into<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<float>&,
        const GaussianLikelihood&,
        MatrixRef<float>,
        RfpRef<float>,
        std::span<const double>,
        MatrixRef<float>,
        const PredictOptions&,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>&,
        Prediction<double>&
    );

    template std::expected<Prediction<double>, GprError> predict<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<float>&,
        const GaussianLikelihood&,
        MatrixRef<float>,
        RfpRef<float>,
        std::span<const double>,
        MatrixRef<float>,
        const PredictOptions&,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>&
    );

    template std::expected<void, GprError> loo_predict_into<MixedPrecision<ReevaluateKernel>>(
        const GaussianLikelihood&,
        RfpRef<float>,
        std::span<const double>,
        std::span<const double>,
        const PredictOptions&,
        RfpMut<float>,
        std::span<double>,
        Prediction<double>&
    );

    template std::expected<Prediction<double>, GprError> loo_predict<MixedPrecision<ReevaluateKernel>>(
        const GaussianLikelihood&,
        RfpRef<float>,
        std::span<const double>,
        std::span<const double>,
        const PredictOptions&
    );

}  // namespace cxxgpr
