// SPDX-License-Identifier: Apache-2.0
/// @file gpr_engine.cpp
/// @brief Out-of-line training, optimization objective, mixed-precision refinement, and inference engine.
/// @details Implements GprObjective (with optional incremental LeafCache evaluation), column-blocked
/// mixed-precision kernel re-evaluation and refinement, train_or_factor_payload, and fitted inference
/// routines explicitly instantiated across all four supported precision policies.

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/workspace/inference.hpp"
#include "cxxgpr/workspace/mll.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "gpr/mixed_refine.hpp"
#include "gpr/refine_constants.hpp"
#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"
#include "workspace/predict_diagonal.hpp"

namespace cxxgpr::detail
{
    namespace
    {
        template <typename T>
        [[nodiscard]] double dot_f64(std::span<const T> a, std::span<const T> b) noexcept
        {
            double sum = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            }
            return sum;
        }


        /// @brief Twice-differentiable negative marginal log-likelihood objective for GPR hyperparameter optimization.
        /// @details Adapts CompiledKernel, GaussianLikelihood, and FitBuffers to the optimizer::TwiceDifferentiable
        /// interface, supporting optional incremental LeafCache evaluation on value_at_changes() calls.
        /// @tparam P Precision policy controlling storage scalar type and buffer allocation.
        template <PrecisionPolicyConcept P> class GprObjective final : public optimizer::Objective
        {
        public:
            /// @brief Storage scalar type used for kernel matrices and Cholesky factors.
            using Storage = P::Storage;

            /// @brief Constructs an optimization objective bound to borrowed training buffers and data.
            /// @details Enables incremental LeafCache evaluation only when requested by the optimizer and when
            /// buffers retain Cholesky workspace across iterations.
            /// @param[in,out] kernel Compiled kernel instance whose hyperparameters are updated per evaluation.
            /// @param[in,out] likelihood Gaussian observation noise likelihood updated per evaluation.
            /// @param[in] x_train Transformed training feature matrix (n x d) in Storage precision.
            /// @param[in] y_train Transformed training targets of length n in Storage precision.
            /// @param[in] jitter Cholesky stabilization jitter policy.
            /// @param[in,out] buffers Preallocated training workspace buffers.
            /// @param[in] enable_leaf_cache True if the optimizer supplies changed parameter indices.
            GprObjective(
                CompiledKernel<Storage>& kernel,
                GaussianLikelihood& likelihood,
                MatrixRef<Storage> x_train,
                std::span<const Storage> y_train,
                FitBuffers<P>& buffers,
                bool enable_leaf_cache
            ) :
                kernel_(kernel),
                likelihood_(likelihood),
                x_train_(x_train),
                y_train_(y_train),
                buffers_(buffers),
                enable_leaf_cache_(enable_leaf_cache),
                last_factored_params_(kernel.num_params() + likelihood.num_params(), 0.0)
            {
                // Preallocate per-leaf kernel caches only when incremental updates can retain matrices across steps.
                if (enable_leaf_cache_)
                {
                    (void)leaf_cache_.resize_rfp(kernel_.num_leaves(), x_train_.rows(), kernel_.ard_dims_per_leaf());
                    leaf_gram_views_.resize(kernel_.num_leaves(), RfpRef<Storage>{});
                }
            }

            /// @brief Returns total unconstrained hyperparameter dimension (kernel params + log noise variance).
            /// @return Combined parameter vector length.
            [[nodiscard]] std::size_t dim() const noexcept override
            {
                return kernel_.num_params() + likelihood_.num_params();
            }

            /// @brief Returns true when buffers_, kernel_, and likelihood_ already hold the state for params.
            /// @details Compares candidate parameters bitwise via std::bit_cast<std::uint64_t> against the last
            /// successful objective evaluation so train_or_factor_payload() can skip a duplicate factorization.
            /// @param[in] params Hyperparameter vector of length dim().
            /// @return True if buffers_ hold valid L, alpha, factor_jitter, and MLL matching params bitwise.
            [[nodiscard]] bool matches_last_factor(std::span<const double> params) const noexcept
            {
                if (!has_valid_factor_ || params.size() != last_factored_params_.size())
                {
                    return false;
                }
                for (std::size_t i = 0; i < params.size(); ++i)
                {
                    if (std::bit_cast<std::uint64_t>(params[i])
                        != std::bit_cast<std::uint64_t>(last_factored_params_[i]))
                    {
                        return false;
                    }
                }
                return true;
            }

            /// @brief Returns the negative MLL cached alongside the last valid factorization.
            /// @pre matches_last_factor() returned true for the active hyperparameter vector.
            /// @return Cached negative marginal log-likelihood scalar.
            [[nodiscard]] double last_factored_mll() const noexcept { return last_factored_mll_; }

            /// @brief Evaluates the negative marginal log-likelihood at params, invalidating any cached leaves.
            /// @details Updates kernel and likelihood parameters, clears LeafCache if enabled, and runs full
            /// Cholesky factorization and MLL evaluation.
            /// @param[in] params Unconstrained hyperparameter vector of length dim().
            /// @return Negative marginal log-likelihood scalar, or GprError on invalid params or Cholesky failure.
            /// @retval GprErrorCode::LengthMismatch When params.size() != dim().
            /// @retval GprErrorCode::CholeskyFailed When matrix factorization fails after jitter retries.
            [[nodiscard]] std::expected<double, GprError> value(std::span<const double> params) override
            {
                has_valid_factor_ = false;
                if (auto set = apply_params(params); !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }
                if (!enable_leaf_cache_)
                {
                    auto res = factor_and_mll(kernel_, likelihood_, x_train_, y_train_, buffers_);
                    if (res.has_value())
                    {
                        record_valid_factor(params, *res);
                    }
                    return res;
                }

                // Populate DistanceCache (when Cached) and prime LeafCache + ARD s^2 baseline in one pass.
                const std::size_t n = x_train_.rows();
                if (buffers_.core.nested.rfp_depth() < kernel_.nested_depth()
                    || buffers_.core.nested.rfp_stride() < rfp_size(n))
                {
                    buffers_.core.nested.resize_rfp(kernel_.nested_depth(), n);
                }
                if (buffers_.dist.has_value())
                {
                    const bool need_dist = kernel_.reads_distances();
                    const bool need_ard = kernel_.needs_ard_sq_diff();
                    if ((need_dist || need_ard)
                        && (buffers_.dist->num_points() != n || buffers_.dist->num_dims() != x_train_.cols()
                            || (need_dist && !buffers_.dist->has_dist()) || (need_ard && !buffers_.dist->has_ard())))
                    {
                        if (auto ok = buffers_.dist->ensure(x_train_, need_dist, need_ard, DistanceCachePolicy::Cached);
                            !ok.has_value())
                        {
                            leaf_cache_.invalidate();
                            return std::unexpected(std::move(ok).error());
                        }
                    }
                }
                const DistanceCache<Storage>* dist_ptr = buffers_.dist.has_value() ? &(*buffers_.dist) : nullptr;
                if (auto primed = leaf_cache_.prime(
                        kernel_, x_train_, dist_ptr, params, buffers_.core.k_mut(), buffers_.core.exp_mut(),
                        buffers_.core.nested
                    );
                    !primed.has_value())
                {
                    return std::unexpected(std::move(primed).error());
                }
                return factor_from_assembled_k_and_mll(params);
            }

            /// @brief Evaluates negative MLL incrementally when only changed_indices moved since the last step.
            /// @details Evaluates only dirty kernel leaves via LeafCache in non-destructive trial mode, adds noise
            /// variance to the diagonal, factors L with jitter, and computes MLL directly.
            /// @param[in] params Full hyperparameter vector of length dim().
            /// @param[in] changed_indices Parameter indices modified relative to the last evaluated step.
            /// @return Negative marginal log-likelihood scalar, or GprError on invalid params or factorization failure.
            /// @retval GprErrorCode::LengthMismatch When params.size() != dim().
            /// @retval GprErrorCode::NonFiniteKernelValue When evaluated MLL is non-finite.
            /// @retval GprErrorCode::CholeskyFailed When factorization fails after exhausting jitter retries.
            [[nodiscard]] std::expected<double, GprError> value_at_changes(
                std::span<const double> params, std::span<const std::size_t> changed_indices
            ) override
            {
                // Fall back to full evaluation when LeafCache is disabled (e.g., CholeskyBuffer::Reuse).
                if (!enable_leaf_cache_)
                {
                    return value(params);
                }
                has_valid_factor_ = false;
                if (auto set = apply_params(params); !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }

                // Recompute only affected kernel leaves as a non-destructive trial into buffers_.core.k_mut().
                const DistanceCache<Storage>* dist_ptr = buffers_.dist.has_value() ? &(*buffers_.dist) : nullptr;
                auto inc = leaf_cache_.evaluate_incremental(
                    kernel_, x_train_, dist_ptr, params, changed_indices, dim(), buffers_.core.k_mut(),
                    buffers_.core.exp_mut(), buffers_.core.nested, false
                );
                if (!inc.has_value())
                {
                    return std::unexpected(std::move(inc).error());
                }
                return factor_from_assembled_k_and_mll(params);
            }

            /// @brief Commits or discards the pending LeafCache trial based on optimizer acceptance.
            /// @param[in] accepted True if the immediately preceding proposal became the accepted state.
            void notify_candidate_accepted(bool accepted) noexcept override
            {
                if (!enable_leaf_cache_)
                {
                    return;
                }
                const DistanceCache<Storage>* dist_ptr = buffers_.dist.has_value() ? &(*buffers_.dist) : nullptr;
                if (auto res = leaf_cache_.commit_candidate(accepted, kernel_, x_train_, dist_ptr); !res.has_value())
                {
                    leaf_cache_.invalidate();
                }
            }

            /// @brief Writes open optimization bounds for kernel and likelihood hyperparameters into out.
            /// @param[out] out Destination span of length dim().
            /// @return Empty expected on success, or LengthMismatch when out size differs from dim().
            /// @retval GprErrorCode::LengthMismatch When out.size() != kernel_.num_params() + 1.
            [[nodiscard]] std::expected<void, GprError> fill_intervals(std::span<Interval> out) const override
            {
                const std::size_t nk = kernel_.num_params();
                if (out.size() != nk + 1U)
                {
                    return std::unexpected(
                        GprError::length_mismatch("interval buffer length must match parameter count")
                    );
                }
                // Place kernel parameter bounds first, followed by the single likelihood noise bound.
                if (auto kb = kernel_.bounds_into(out.subspan(0, nk)); !kb.has_value())
                {
                    return kb;
                }
                return likelihood_.bounds_into(out.subspan(nk, 1U));
            }

        private:
            [[nodiscard]] std::expected<double, GprError> factor_from_assembled_k_and_mll(
                std::span<const double> params
            )
            {
                const std::size_t n = x_train_.rows();
                const auto noise_var = static_cast<Storage>(likelihood_.noise_variance());
                if (auto diag = linalg::rfp::rfp_add_to_diag(buffers_.core.k_mut(), noise_var); !diag.has_value())
                {
                    return std::unexpected(std::move(diag).error());
                }
                auto chol = linalg::rfp::rfp_try_cholesky_in_place(buffers_.core.k_mut());
                if (!chol.has_value())
                {
                    return std::unexpected(std::move(chol).error());
                }
                if (!*chol)
                {
                    return std::unexpected(GprError::cholesky_failed(0.0, n, CholeskyStage::Fit));
                }
                buffers_.core.factor_jitter = 0.0;

                std::ranges::copy(y_train_, buffers_.core.rhs.begin());
                if (auto solve = linalg::rfp::rfp_solve_llt_in_place(
                        buffers_.core.k_ref(), std::span<Storage>(buffers_.core.rhs),
                        linalg::detail::FactorValidation::AlreadyValidated
                    );
                    !solve.has_value())
                {
                    return std::unexpected(std::move(solve).error());
                }
                auto logdet = linalg::rfp::rfp_log_det_from_l(
                    buffers_.core.k_ref(), linalg::detail::FactorValidation::AlreadyValidated
                );
                if (!logdet.has_value())
                {
                    return std::unexpected(std::move(logdet).error());
                }
                const double y_alpha = dot_f64(y_train_, std::span<const Storage>(buffers_.core.rhs));
                const double mll =
                    0.5 * (y_alpha + *logdet + (static_cast<double>(n) * std::log(2.0 * std::numbers::pi)));
                if (!std::isfinite(mll))
                {
                    return std::unexpected(GprError::non_finite_kernel_value());
                }
                record_valid_factor(params, mll);
                return mll;
            }

            /// @brief Records parameters and negative MLL paired with the valid live factor in buffers_.
            /// @param[in] params Evaluated hyperparameter vector of length dim().
            /// @param[in] mll Evaluated negative marginal log-likelihood matching params.
            void record_valid_factor(std::span<const double> params, double mll) noexcept
            {
                std::ranges::copy(params, last_factored_params_.begin());
                last_factored_mll_ = mll;
                has_valid_factor_ = true;
            }

            /// @brief Applies kernel and likelihood parameters after validating vector length.
            /// @param[in] params Combined parameter vector [kernel_params..., log_noise_var].
            /// @return Empty expected on success, or LengthMismatch / validation GprError.
            [[nodiscard]] std::expected<void, GprError> apply_params(std::span<const double> params)
            {
                const std::size_t nk = kernel_.num_params();
                if (params.size() != nk + 1U)
                {
                    return std::unexpected(
                        GprError::length_mismatch("parameter length must match kernel + noise params")
                    );
                }
                // Apply kernel parameters before updating the trailing observation noise parameter.
                if (auto kp = kernel_.set_params(params.subspan(0, nk)); !kp.has_value())
                {
                    return kp;
                }
                return likelihood_.set_params(params.subspan(nk, 1U));
            }

            /// @brief Compiled kernel evaluator mutated per optimizer step.
            CompiledKernel<Storage>& kernel_;
            /// @brief Observation noise likelihood mutated per optimizer step.
            GaussianLikelihood& likelihood_;
            /// @brief Transformed training feature matrix (n x d) in Storage precision.
            MatrixRef<Storage> x_train_;
            /// @brief Transformed training targets of length n in Storage precision.
            std::span<const Storage> y_train_;
            /// @brief Cholesky stabilization jitter policy.
            /// @brief Shared training workspace buffers.
            FitBuffers<P>& buffers_;
            /// @brief True when incremental LeafCache updates are enabled for value_at_changes().
            bool enable_leaf_cache_{false};
            /// @brief Per-leaf cached kernel blocks supporting incremental parameter evaluation.
            LeafCache<Storage> leaf_cache_;
            /// @brief Scratch span table mirroring leaf_cache_.leaf_gram_rfp(i) for zero-allocation rebuilds.
            std::vector<RfpRef<Storage>> leaf_gram_views_;
            /// @brief Pre-allocated parameter snapshot matching the last successful objective factorization.
            std::vector<double> last_factored_params_;
            /// @brief Cached negative marginal log-likelihood corresponding to last_factored_params_.
            double last_factored_mll_{0.0};
            /// @brief True when buffers_.core.k_ref() and rhs hold a valid factor matching last_factored_params_.
            bool has_valid_factor_{false};
        };

        /// @brief Computes double-precision B_f64 * v (and optionally ||B_f64||_inf) in lower-triangle symmetric
        /// column panels.
        /// @details Evaluates diagonal entries explicitly via fill_diag() once per solve and streams lower-triangle
        /// kernel panels of width detail::refinement_sym_block_cols(n) without materializing the full n x n matrix.
        /// @param[in] kernel_f64 Double-precision compiled kernel evaluator.
        /// @param[in] x_f64 Double-precision transformed training features (n x d).
        /// @param[in] diag_offset Combined observation noise variance and accepted jitter added to diagonal entries.
        /// @param[in] v Input vector of length n in double precision.
        /// @param[out] out_bv Output matrix-vector product B_f64 * v of length n.
        /// @param[in] compute_b_inf True to compute and return ||B_f64||_inf alongside B_f64 * v.
        /// @param[in,out] diag_k Cached kernel diagonal vector (populated on first call when empty).
        /// @param[in,out] diag_scratch Scratch buffer for fill_diag().
        /// @param[in,out] k_block Reusable n x block_cols cross-kernel panel buffer.
        /// @param[in,out] scratch_block Reusable n x block_cols kernel scratch buffer.
        /// @param[in,out] nested Reusable double-precision nested evaluation buffers.
        /// @param[in,out] lower_sum Reusable n-element buffer accumulating strictly lower matvec sums.
        /// @param[in,out] upper_sum Reusable n-element buffer accumulating strictly upper matvec sums.
        /// @param[in,out] diag_term Reusable n-element buffer holding diagonal matvec terms.
        /// @param[in,out] row_abs_sum Reusable n-element buffer accumulating row l1 sums when compute_b_inf is true.
        /// @param[in,out] upper_abs Reusable n-element buffer accumulating strictly upper l1 sums.
        /// @param[in,out] diag_abs Reusable n-element buffer holding diagonal absolute entries.
        /// @return ||B_f64||_inf when compute_b_inf is true, or 0.0 otherwise.
        [[nodiscard]] std::expected<double, GprError> block_reeval_matvec(
            const CompiledKernel<double>& kernel_f64,
            MatrixRef<double> x_f64,
            double diag_offset,
            std::span<const double> v,
            std::span<double> out_bv,
            bool compute_b_inf,
            std::vector<double>& diag_k,
            std::vector<double>& diag_scratch,
            std::vector<double>& k_block,
            std::vector<double>& scratch_block,
            NestedBuffers<double>& nested,
            std::vector<double>& lower_sum,
            std::vector<double>& upper_sum,
            std::vector<double>& diag_term,
            std::vector<double>& row_abs_sum,
            std::vector<double>& upper_abs,
            std::vector<double>& diag_abs
        )
        {
            const std::size_t n = x_f64.rows();
            const std::size_t d = x_f64.cols();
            const std::size_t block_cols = detail::refinement_sym_block_cols(n);

            // Evaluate main kernel diagonal once so diagonal-only leaves such as WhiteKernel are included.
            if (diag_k.size() < n)
            {
                diag_k.resize(n);
                diag_scratch.resize((kernel_f64.nested_depth() + 1U) * n);
                if (auto dg = kernel_f64.fill_diag(x_f64, diag_k, diag_scratch); !dg.has_value())
                {
                    return std::unexpected(std::move(dg).error());
                }
            }

            if (k_block.size() < n * block_cols)
            {
                k_block.resize(n * block_cols);
            }
            if (scratch_block.size() < n * block_cols)
            {
                scratch_block.resize(n * block_cols);
            }
            if (nested.depth() < kernel_f64.nested_depth() || nested.rows() < n || nested.cols() < block_cols)
            {
                nested.resize(kernel_f64.nested_depth(), n, block_cols);
            }

            lower_sum.assign(n, 0.0);
            upper_sum.assign(n, 0.0);
            diag_term.assign(n, 0.0);
            if (compute_b_inf)
            {
                row_abs_sum.assign(n, 0.0);
                upper_abs.assign(n, 0.0);
                diag_abs.assign(n, 0.0);
            }

            for (std::size_t col_begin = 0U; col_begin < n; col_begin += block_cols)
            {
                const std::size_t rows_cur = n - col_begin;
                const std::size_t cols_cur = std::min(block_cols, rows_cur);
                MatrixRef<double> x_rows_ref(&x_f64(col_begin, 0U), rows_cur, d, x_f64.col_stride());
                MatrixRef<double> x_cols_ref(&x_f64(col_begin, 0U), cols_cur, d, x_f64.col_stride());
                MatrixMut<double> kb_mut(k_block.data(), rows_cur, cols_cur, rows_cur);
                MatrixMut<double> sb_mut(scratch_block.data(), rows_cur, cols_cur, rows_cur);
                if (auto res = kernel_f64.apply_cross_points(x_rows_ref, x_cols_ref, kb_mut, sb_mut, nested);
                    !res.has_value())
                {
                    return std::unexpected(std::move(res).error());
                }
                detail::accumulate_sym_lower_panel(
                    k_block.data(), col_begin, rows_cur, cols_cur, diag_offset, diag_k, v, compute_b_inf, lower_sum,
                    upper_sum, diag_term, row_abs_sum, upper_abs, diag_abs
                );
            }

            return detail::combine_sym_matvec(
                lower_sum, diag_term, upper_sum, row_abs_sum, diag_abs, upper_abs, out_bv, row_abs_sum, compute_b_inf
            );
        }

        /// @brief Computes double-precision residual r = y_f64 - B_f64 * w and ||B_f64||_inf using lower-triangle
        /// symmetric panels without materializing the full n x n double matrix.
        /// @param[in] kernel_f64 Double-precision compiled kernel evaluator.
        /// @param[in] x_f64 Double-precision transformed training features (n x d).
        /// @param[in] y_f64 Double-precision transformed training targets of length n.
        /// @param[in] diag_offset Combined observation noise variance and accepted jitter added to diagonal entries.
        /// @param[in] w Current candidate solution vector of length n in double precision.
        /// @param[out] out_r Output double-precision residual vector of length n.
        /// @return Infinity norm ||B_f64||_inf for backward-error stopping checks, or GprError on evaluation failure.
        [[nodiscard]] std::expected<double, GprError> block_reeval_residual(
            const CompiledKernel<double>& kernel_f64,
            MatrixRef<double> x_f64,
            std::span<const double> y_f64,
            double diag_offset,
            std::span<const double> w,
            std::span<double> out_r
        )
        {
            const std::size_t n = x_f64.rows();
            std::vector<double> diag_k;
            std::vector<double> diag_scratch;
            std::vector<double> k_block;
            std::vector<double> scratch_block;
            NestedBuffers<double> nested;
            std::vector<double> lower_sum;
            std::vector<double> upper_sum;
            std::vector<double> diag_term;
            std::vector<double> matvec(n, 0.0);
            std::vector<double> row_abs_sum;
            std::vector<double> upper_abs;
            std::vector<double> diag_abs;

            auto b_inf = block_reeval_matvec(
                kernel_f64, x_f64, diag_offset, w, matvec, true, diag_k, diag_scratch, k_block, scratch_block, nested,
                lower_sum, upper_sum, diag_term, row_abs_sum, upper_abs, diag_abs
            );
            if (!b_inf.has_value())
            {
                return std::unexpected(std::move(b_inf).error());
            }
            for (std::size_t row = 0; row < n; ++row)
            {
                out_r[row] = y_f64[row] - matvec[row];
            }
            return *b_inf;
        }

        /// @brief Mixed-precision iterative refinement adapter implementing RefineSystem and Krylov operations.
        /// @details Bridges float Cholesky factor L_f32 (for fast preconditioning) with either promoted float
        /// matrix residuals (PromoteStorage) or column-blocked double kernel re-evaluation (ReevaluateKernel).
        /// @tparam P Mixed-precision policy specifying Residual formula (PromoteStorage or ReevaluateKernel).
        template <PrecisionPolicyConcept P> class GprRefineSystem final : public RefineSystem
        {
        public:
            /// @brief Constructs the refinement adapter from double data, mutable float Cholesky factor, and A_f32.
            /// @param[in] spec Fitted kernel specification compiled in double precision for re-evaluation/fallback.
            /// @param[in] kernel_exp Exponential backend mode matching the fitted model.
            /// @param[in] x_f64 Double-precision transformed training features (n x d).
            /// @param[in] y_f64 Double-precision transformed training targets of length n.
            /// @brief Constructs a system wrapper sharing caller double storage and mutable float factor vectors.
            /// @param[in] spec Kernel specification compiled in double precision for residuals and fallbacks.
            /// @param[in] kernel_exp Exponential backend mode matching the fitted model.
            /// @param[in] x_f64 Double-precision transformed training features (n x d).
            /// @param[in] y_f64 Double-precision transformed training targets of length n.
            /// @param[in,out] l_f32_vec Backing vector holding the float RFP factor L_f32 (released on fallback).
            /// @param[in,out] a_f32_vec Optional backing vector holding float RFP A_f32 (released on fallback).
            /// @param[in] diag_offset Combined observation noise variance and accepted jitter added to diagonal.
            GprRefineSystem(
                const KernelSpec& spec,
                MatrixRef<double> x_f64,
                std::span<const double> y_f64,
                std::vector<float>& l_f32_vec,
                double diag_offset
            ) :
                kernel_f64_(CompiledKernel<double>::from_spec(spec)),
                x_f64_(x_f64),
                y_f64_(y_f64),
                l_f32_vec_(&l_f32_vec),
                l_f32_(l_f32_vec.data(), x_f64.rows()),
                diag_offset_(diag_offset),
                r_f32_buf_(x_f64.rows(), 0.0F),
                row_abs_buf_(x_f64.rows(), 0.0),
                sum_buf_(x_f64.rows(), 0.0),
                lower_sum_(x_f64.rows(), 0.0),
                upper_sum_(x_f64.rows(), 0.0),
                diag_term_(x_f64.rows(), 0.0),
                upper_abs_(x_f64.rows(), 0.0),
                diag_abs_(x_f64.rows(), 0.0)
            {
            }

            /// @brief Returns the double-precision transformed target vector y_f64 as refinement RHS.
            /// @return Non-owning span over y_f64_.
            [[nodiscard]] std::span<const double> rhs() const noexcept override { return y_f64_; }

            /// @brief Computes residual r = y_f64 - A * w according to P::Residual and returns matrix norm.
            /// @param[in] w Current double-precision iterate of length n.
            /// @param[out] r Output double-precision residual buffer of length n.
            /// @return Infinity norm of the system matrix used for relative residual scaling, or GprError.
            [[nodiscard]] std::expected<double, GprError> residual(
                std::span<const double> w, std::span<double> r_out
            ) override
            {
                return block_reeval_residual(kernel_f64_, x_f64_, y_f64_, diag_offset_, w, r_out);
            }

            [[nodiscard]] std::expected<double, GprError> matvec_and_inf_norm(
                std::span<const double> v, std::span<double> av_out, bool compute_b_inf
            )
            {
                return block_reeval_matvec(
                    kernel_f64_, x_f64_, diag_offset_, v, av_out, compute_b_inf, diag_k_, diag_scratch_, k_block_,
                    scratch_block_, nested_, row_abs_buf_, lower_sum_, upper_sum_, diag_term_, upper_abs_, diag_abs_
                );
            }

            /// @brief Applies scaled float RFP Cholesky preconditioning z = (L_f32 L_f32^T)^{-1} r.
            /// @param[in] r Input residual vector of length n.
            /// @param[out] z Output preconditioned double vector of length n.
            /// @return Empty expected on success, or GprError on solve failure or non-finite values.
            [[nodiscard]] std::expected<void, GprError> apply_preconditioner(
                std::span<const double> r, std::span<double> z
            )
            {
                return apply_scaled_f32_preconditioner(l_f32_.as_ref(), r, std::span<float>(r_f32_buf_), z);
            }

            /// @brief Applies one iterative refinement update w += (L_f32 L_f32^T)^-1 r.
            /// @param[in] r Double-precision residual vector of length n.
            /// @param[in,out] w In-out double-precision solution vector updated in place.
            /// @return Empty expected on success, or GprError if triangular solve fails.
            [[nodiscard]] std::expected<void, GprError> correct(std::span<const double> r, std::span<double> w) override
            {
                const std::size_t n = r.size();
                for (std::size_t i = 0; i < n; ++i)
                {
                    r_f32_buf_[i] = static_cast<float>(r[i]);
                }
                if (auto solve = linalg::rfp::rfp_solve_llt_in_place(
                        l_f32_.as_ref(), std::span<float>(r_f32_buf_),
                        linalg::detail::FactorValidation::AlreadyValidated
                    );
                    !solve.has_value())
                {
                    return solve;
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    w[i] += static_cast<double>(r_f32_buf_[i]);
                }
                return {};
            }

            /// @brief Verifies whether iterate w satisfies relative residual tolerance against the true double system.
            /// @param[in] w Candidate double-precision iterate of length n.
            /// @param[in] tol Relative backward-error acceptance threshold.
            /// @return True if iterate is accepted; false triggers full double-precision fallback().
            [[nodiscard]] std::expected<bool, GprError> accept(std::span<const double> /*w*/, double /*tol*/) override
            {
                return true;
            }

            [[nodiscard]] std::expected<void, GprError> fallback(std::span<double> w) override
            {
                std::vector<double>{}.swap(diag_k_);
                std::vector<double>{}.swap(diag_scratch_);
                std::vector<double>{}.swap(k_block_);
                std::vector<double>{}.swap(scratch_block_);
                nested_ = NestedBuffers<double>{};
                std::vector<float>{}.swap(r_f32_buf_);
                std::vector<double>{}.swap(row_abs_buf_);
                std::vector<double>{}.swap(sum_buf_);
                std::vector<double>{}.swap(lower_sum_);
                std::vector<double>{}.swap(upper_sum_);
                std::vector<double>{}.swap(diag_term_);
                std::vector<double>{}.swap(upper_abs_);
                std::vector<double>{}.swap(diag_abs_);
                if (l_f32_vec_ != nullptr)
                {
                    std::vector<float>{}.swap(*l_f32_vec_);
                }
                l_f32_ = RfpMut<float>{};

                const std::size_t n = x_f64_.rows();
                auto rfp_len = checked_rfp_size(n);
                if (!rfp_len.has_value())
                {
                    return std::unexpected(std::move(rfp_len).error());
                }
                std::vector<double> a_f64(*rfp_len);
                std::vector<double> scratch_f64(*rfp_len);
                auto nested = kernel_f64_.make_rfp_nested_buffers(n);
                RfpMut<double> a_mut(a_f64.data(), n);
                RfpMut<double> sc_mut(scratch_f64.data(), n);

                if (auto ap = kernel_f64_.apply_points(x_f64_, a_mut, sc_mut, nested); !ap.has_value())
                {
                    return ap;
                }
                std::vector<double>{}.swap(scratch_f64);
                nested = NestedBuffers<double>{};
                if (auto dg = linalg::rfp::rfp_add_to_diag(a_mut, diag_offset_); !dg.has_value())
                {
                    return dg;
                }
                if (auto ch = linalg::rfp::rfp_cholesky_in_place(a_mut, CholeskyStage::Fit); !ch.has_value())
                {
                    return ch;
                }
                std::ranges::copy(y_f64_, w.begin());
                if (auto sv = linalg::rfp::rfp_solve_llt_in_place(
                        a_mut.as_ref(), w, linalg::detail::FactorValidation::AlreadyValidated
                    );
                    !sv.has_value())
                {
                    return sv;
                }
                auto logdet =
                    linalg::rfp::rfp_log_det_from_l(a_mut.as_ref(), linalg::detail::FactorValidation::AlreadyValidated);
                if (!logdet.has_value())
                {
                    return std::unexpected(std::move(logdet).error());
                }
                fallback_logdet_ = *logdet;
                fallback_l_f64_ = std::move(a_f64);
                used_f64_fallback_ = true;
                return {};
            }

            /// @brief Returns true when fallback() solved w and retained the double RFP factor L_f64.
            /// @return True iff fallback() completed during this refinement session.
            [[nodiscard]] bool used_f64_fallback() const noexcept { return used_f64_fallback_; }

            /// @brief Transfers ownership of the retained double RFP factor L_f64 produced by fallback().
            /// @return Owned RFP double factor vector (empty if fallback() did not run).
            [[nodiscard]] std::vector<double> take_fallback_l_f64() noexcept { return std::move(fallback_l_f64_); }

            /// @brief Returns the exact double log|A| computed inside fallback(), when available.
            /// @return Cached double-precision log-determinant or std::nullopt if fallback did not run.
            [[nodiscard]] const std::optional<double>& fallback_logdet() const noexcept { return fallback_logdet_; }

        private:
            /// @brief Double-precision compiled kernel for blocked residual evaluation and fallback solves.
            CompiledKernel<double> kernel_f64_;
            /// @brief Double-precision transformed training features (n x d).
            MatrixRef<double> x_f64_;
            /// @brief Double-precision transformed training targets of length n.
            std::span<const double> y_f64_;
            /// @brief Backing float RFP Cholesky factor vector released when double fallback runs.
            std::vector<float>* l_f32_vec_{nullptr};
            /// @brief Optional backing float system RFP vector released when double fallback runs.
            std::vector<float>* a_f32_vec_{nullptr};
            /// @brief Mutable single-precision RFP Cholesky factor L_f32 retained while float IR runs.
            RfpMut<float> l_f32_;
            /// @brief Combined noise variance and accepted jitter added along the diagonal.
            double diag_offset_{0.0};
            /// @brief Reusable single-precision residual buffer for triangular L_f32 solves.
            std::vector<float> r_f32_buf_;
            /// @brief Reusable row l1-norm scratch buffer.
            std::vector<double> row_abs_buf_;
            /// @brief Reusable double-precision matrix-vector accumulator buffer.
            std::vector<double> sum_buf_;
            /// @brief Reusable strictly lower symmetric matvec accumulator.
            std::vector<double> lower_sum_;
            /// @brief Reusable strictly upper symmetric matvec accumulator.
            std::vector<double> upper_sum_;
            /// @brief Reusable diagonal contribution accumulator for symmetric matvec.
            std::vector<double> diag_term_;
            /// @brief Reusable strictly upper row l1-norm accumulator.
            std::vector<double> upper_abs_;
            /// @brief Reusable diagonal absolute-value accumulator.
            std::vector<double> diag_abs_;
            /// @brief Cached double-precision kernel diagonal vector of length n.
            std::vector<double> diag_k_;
            /// @brief Scratch vector for double-precision fill_diag().
            std::vector<double> diag_scratch_;
            /// @brief Reusable cross-kernel block buffer for blocked matvecs.
            std::vector<double> k_block_;
            /// @brief Reusable kernel evaluation scratch block for blocked matvecs.
            std::vector<double> scratch_block_;
            /// @brief Reusable double-precision nested evaluation buffers for blocked matvecs.
            NestedBuffers<double> nested_;
            /// @brief Retained double-precision RFP factor produced by fallback().
            std::vector<double> fallback_l_f64_;
            /// @brief Set true once fallback() solved w and retained the double RFP factor.
            bool used_f64_fallback_{false};
            /// @brief Exact log|A| captured during double RFP fallback factorization.
            std::optional<double> fallback_logdet_;
        };

        /// @brief Computes negative MLL from an already evaluated log-determinant and solved alpha.
        /// @param[in] logdet Evaluated log-determinant log|A|.
        /// @param[in] y_f64 Transformed training targets in double precision.
        /// @param[in] alpha Solved weight vector A^{-1} y in double precision.
        /// @return Negative log marginal likelihood, or GprError if non-finite.
        [[nodiscard]] std::expected<double, GprError> compute_mll_from_logdet_and_alpha(
            double logdet, std::span<const double> y_f64, std::span<const double> alpha
        )
        {
            const double y_alpha = dot_f64(y_f64, alpha);
            const double mll =
                0.5 * (y_alpha + logdet + (static_cast<double>(y_f64.size()) * std::log(2.0 * std::numbers::pi)));
            if (!std::isfinite(mll))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            return mll;
        }

        /// @brief Computes negative log marginal likelihood from RFP factor L and weights alpha in double targets.
        /// @param[in] l_ref Normal lower RFP Cholesky factor view of order n.
        /// @param[in] y_f64 Transformed training targets in double precision.
        /// @param[in] alpha Solved weights vector of length n in double precision.
        /// @return Negative marginal log-likelihood scalar, or GprError if non-finite.
        [[nodiscard]] std::expected<double, GprError> compute_mll_from_factor_and_alpha(
            RfpRef<float> l_ref, std::span<const double> y_f64, std::span<const double> alpha
        )
        {
            auto logdet = linalg::rfp::rfp_log_det_from_l(l_ref);
            if (!logdet.has_value())
            {
                return std::unexpected(std::move(logdet).error());
            }
            return compute_mll_from_logdet_and_alpha(*logdet, y_f64, alpha);
        }

        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<void, GprError> solve_mixed_reevaluate_payload(
            const KernelSpec& spec,
            const CompiledKernel<float>& kernel_f32,
            const GaussianLikelihood& likelihood,
            MatrixRef<double> x_f64,
            MatrixRef<float> x_f32,
            std::span<const double> y_f64,
            FitBuffers<P>& buffers,
            bool existing_unshifted_factor_ready,
            std::vector<double>& out_alpha,
            std::vector<double>& out_l_factor_f64,
            std::optional<RefinementSummary>& out_summary,
            double& in_out_mll
        )
        {
            out_l_factor_f64.clear();
            const std::size_t n = x_f64.rows();
            auto rfp_len = checked_rfp_size(n);
            if (!rfp_len.has_value())
            {
                return std::unexpected(std::move(rfp_len).error());
            }
            out_alpha.assign(n, 0.0);

            buffers.dist.reset();
            std::vector<float>{}.swap(buffers.core.ard_s2_storage);
            std::vector<std::uint8_t>{}.swap(buffers.core.ard_s2_ready);
            std::vector<float>{}.swap(buffers.core.kernel_scratch);

            const double diag_offset = likelihood.noise_variance();

            if (existing_unshifted_factor_ready)
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    out_alpha[i] = static_cast<double>(buffers.core.rhs[i]);
                }
                std::vector<float>{}.swap(buffers.core.rhs);
                std::vector<float>{}.swap(buffers.core.exp_buf);
                buffers.core.nested = NestedBuffers<float>{};

                GprRefineSystem<P> sys(spec, x_f64, y_f64, buffers.core.k_matrix, diag_offset);
                auto summary = refine_reevaluate_stationary(sys, out_alpha);
                if (!summary.has_value())
                {
                    return std::unexpected(std::move(summary).error());
                }
                if (sys.used_f64_fallback())
                {
                    auto mll = sys.fallback_logdet().has_value()
                        ? compute_mll_from_logdet_and_alpha(*sys.fallback_logdet(), y_f64, out_alpha)
                        : compute_mll_from_factor_and_alpha(buffers.core.k_ref(), y_f64, out_alpha);
                    if (!mll.has_value())
                    {
                        return std::unexpected(std::move(mll).error());
                    }
                    in_out_mll = *mll;
                    out_l_factor_f64 = sys.take_fallback_l_f64();
                }
                buffers.core.factor_jitter = 0.0;
                out_summary = *summary;
                return {};
            }

            std::vector<float>{}.swap(buffers.core.rhs);
            if (buffers.core.k_matrix.size() < *rfp_len)
            {
                buffers.core.k_matrix.assign(*rfp_len, 0.0F);
            }
            if (buffers.core.exp_buf.size() < *rfp_len)
            {
                buffers.core.exp_buf.assign(*rfp_len, 0.0F);
            }
            buffers.core.nested.resize_rfp(kernel_f32.nested_depth(), n);

            if (auto ap = kernel_f32.apply_points(
                    x_f32, buffers.core.k_mut(), buffers.core.exp_mut(), buffers.core.nested
                );
                !ap.has_value())
            {
                return ap;
            }
            if (auto dg = linalg::rfp::rfp_add_to_diag(buffers.core.k_mut(), static_cast<float>(diag_offset));
                !dg.has_value())
            {
                return dg;
            }

            auto chol_try = linalg::rfp::rfp_try_cholesky_in_place(buffers.core.k_mut());
            if (!chol_try.has_value())
            {
                return std::unexpected(std::move(chol_try).error());
            }

            std::vector<float>{}.swap(buffers.core.exp_buf);
            buffers.core.nested = NestedBuffers<float>{};

            GprRefineSystem<P> sys(spec, x_f64, y_f64, buffers.core.k_matrix, diag_offset);

            if (*chol_try)
            {
                std::vector<float> init_tmp_f32(n, 0.0F);
                std::optional<double> float_solve_mll;
                {
                    std::vector<float> y_f32(n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        y_f32[i] = static_cast<float>(y_f64[i]);
                        init_tmp_f32[i] = y_f32[i];
                    }
                    if (auto sv = linalg::rfp::rfp_solve_llt_in_place(
                            buffers.core.k_ref(), std::span<float>(init_tmp_f32),
                            linalg::detail::FactorValidation::AlreadyValidated
                        );
                        sv.has_value())
                    {
                        auto logdet_f32 = linalg::rfp::rfp_log_det_from_l(
                            buffers.core.k_ref(), linalg::detail::FactorValidation::AlreadyValidated
                        );
                        const double y_alpha_f32 =
                            dot_f64(std::span<const float>(y_f32), std::span<const float>(init_tmp_f32));
                        if (logdet_f32.has_value() && std::isfinite(y_alpha_f32))
                        {
                            const double val = 0.5
                                * (y_alpha_f32 + *logdet_f32
                                    + (static_cast<double>(n) * std::log(2.0 * std::numbers::pi)));
                            if (std::isfinite(val))
                            {
                                float_solve_mll = val;
                            }
                        }
                    }
                }
                if (auto init_sv = apply_scaled_f32_preconditioner(
                        buffers.core.k_ref(), y_f64, std::span<float>(init_tmp_f32), out_alpha
                    );
                    !init_sv.has_value())
                {
                    std::ranges::fill(out_alpha, 0.0);
                }
                auto summary = refine_reevaluate_stationary(sys, out_alpha);
                if (!summary.has_value())
                {
                    return std::unexpected(std::move(summary).error());
                }
                if (!sys.used_f64_fallback() && float_solve_mll.has_value())
                {
                    in_out_mll = *float_solve_mll;
                }
                else
                {
                    auto mll = sys.fallback_logdet().has_value()
                        ? compute_mll_from_logdet_and_alpha(*sys.fallback_logdet(), y_f64, out_alpha)
                        : compute_mll_from_factor_and_alpha(buffers.core.k_ref(), y_f64, out_alpha);
                    if (!mll.has_value())
                    {
                        return std::unexpected(std::move(mll).error());
                    }
                    in_out_mll = *mll;
                }
                if (sys.used_f64_fallback())
                {
                    out_l_factor_f64 = sys.take_fallback_l_f64();
                }
                buffers.core.factor_jitter = 0.0;
                out_summary = *summary;
                return {};
            }

            auto fb = sys.fallback(out_alpha);
            if (!fb.has_value())
            {
                return fb;
            }
            auto mll = sys.fallback_logdet().has_value()
                ? compute_mll_from_logdet_and_alpha(*sys.fallback_logdet(), y_f64, out_alpha)
                : compute_mll_from_factor_and_alpha(buffers.core.k_ref(), y_f64, out_alpha);
            if (!mll.has_value())
            {
                return std::unexpected(std::move(mll).error());
            }
            buffers.core.factor_jitter = 0.0;
            in_out_mll = *mll;
            out_l_factor_f64 = sys.take_fallback_l_f64();
            out_summary = RefinementSummary{
                .status = RefinementStatus::FloatFactorFailed,
                .iterations = 0U,
                .final_relative_residual = 0.0,
            };
            return {};
        }

        /// @brief Copies a strided column-major double or float MatrixRef into a dense double vector while checking
        /// finiteness.
        /// @details Rejects empty or null inputs, guards rows * cols multiplication overflow, and checks every
        /// matrix element for NaN or Inf before widening into @p dst.
        /// @param[in] src_var Source double or float column-major matrix view.
        /// @param[out] dst Destination contiguous column-major double buffer resized to rows * cols.
        /// @return Empty expected on success, or EmptyInput, SizeOverflow, or NonFiniteInput on invalid data.
        [[nodiscard]] std::expected<void, GprError> copy_double_matrix_col_major(
            PointMatrixRef src_var, std::vector<double>& dst
        )
        {
            return std::visit(
                [&dst](auto src) -> std::expected<void, GprError>
            {
                if (src.is_empty() || src.data() == nullptr)
                {
                    return std::unexpected(GprError::empty_input());
                }
                auto nm = checked_mul(src.rows(), src.cols());
                if (!nm.has_value())
                {
                    return std::unexpected(std::move(nm).error());
                }
                dst.resize(*nm);
                const std::size_t rows = src.rows();
                const std::size_t cols = src.cols();
                for (std::size_t col = 0; col < cols; ++col)
                {
                    for (std::size_t row = 0; row < rows; ++row)
                    {
                        const auto val = static_cast<double>(src(row, col));
                        if (!std::isfinite(val))
                        {
                            return std::unexpected(GprError::non_finite_input());
                        }
                        dst[(col * rows) + row] = val;
                    }
                }
                return {};
            }, src_var
            );
        }

        /// @brief Validates and widens a double or float target span into a dense double vector.
        /// @param[in] y_var Source double or float target span.
        /// @param[out] dst Destination double vector.
        /// @return Empty expected on success, or NonFiniteInput if any element is non-finite.
        [[nodiscard]] std::expected<void, GprError> copy_double_targets(TargetSpanRef y_var, std::vector<double>& dst)
        {
            return std::visit(
                [&dst](auto y) -> std::expected<void, GprError>
            {
                dst.resize(y.size());
                for (std::size_t i = 0; i < y.size(); ++i)
                {
                    const auto val = static_cast<double>(y[i]);
                    if (!std::isfinite(val))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                    dst[i] = val;
                }
                return {};
            }, y_var
            );
        }

    }  // namespace

    /// @brief Validates training inputs, fits transforms, optimizes or factors hyperparameters, and assembles
    /// FittedPayload<P>.
    /// @tparam P Precision policy controlling Storage and Refine arithmetic.
    /// @param[in] cfg Borrowed trainer configuration and transform prototypes.
    /// @param[in] x Column-major training feature matrix (n x d) in double or float precision.
    /// @param[in] y Training target vector of length n in double or float precision.
    /// @param[in] optimize_cb Callback invoking the concrete optimizer when cfg.optimize is true.
    /// @param[in,out] optimize_ctx Opaque pointer forwarded to optimize_cb.
    /// @return Populated FittedPayload<P> on success, or GprError on any validation, optimization, or solve error.
    template <PrecisionPolicyConcept P>
    std::expected<FittedPayload<P>, GprError> train_or_factor_payload(
        const TrainConfig<P>& cfg, PointMatrixRef x, TargetSpanRef y, OptimizeCallback optimize_cb, void* optimize_ctx
    )
    {
        using Storage = P::Storage;
        using Refine = P::Refine;

        std::size_t n = 0U;
        std::size_t d = 0U;
        const bool x_empty = std::visit(
            [&n, &d](auto mat) noexcept
        {
            n = mat.rows();
            d = mat.cols();
            return mat.is_empty() || mat.data() == nullptr;
        }, x
        );
        const std::size_t y_size = std::visit([](auto sp) noexcept { return sp.size(); }, y);
        if (x_empty || y_size == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (y_size != n)
        {
            return std::unexpected(GprError::length_mismatch("target length must match training row count"));
        }
        std::vector<double> x_f64;
        if (auto cp = copy_double_matrix_col_major(x, x_f64); !cp.has_value())
        {
            return std::unexpected(std::move(cp).error());
        }
        std::vector<double> x_raw = x_f64;
        std::vector<double> y_raw;
        if (auto cy = copy_double_targets(y, y_raw); !cy.has_value())
        {
            return std::unexpected(std::move(cy).error());
        }

        // Fit and apply input and target transforms in double precision while retaining raw snapshots.
        auto fitted_in = cfg.input_transform.fit(x_f64, n, d);
        if (!fitted_in.has_value())
        {
            return std::unexpected(std::move(fitted_in).error());
        }
        if (auto ap = (*fitted_in)->apply(x_f64, n, d); !ap.has_value())
        {
            return std::unexpected(std::move(ap).error());
        }

        auto fitted_tgt = cfg.target_transform.fit(y_raw);
        if (!fitted_tgt.has_value())
        {
            return std::unexpected(std::move(fitted_tgt).error());
        }
        std::vector<double> y_f64 = y_raw;
        if (auto tf = (*fitted_tgt)->transform(y_f64); !tf.has_value())
        {
            return std::unexpected(std::move(tf).error());
        }

        // Downcast transformed training tensors to Storage and Refine scalar types for training.
        std::vector<Storage> x_storage(x_f64.size());
        for (std::size_t i = 0; i < x_f64.size(); ++i)
        {
            x_storage[i] = static_cast<Storage>(x_f64[i]);
        }
        std::vector<Storage> y_storage(n);
        std::vector<Refine> y_refine(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            y_storage[i] = static_cast<Storage>(y_f64[i]);
            y_refine[i] = static_cast<Refine>(y_f64[i]);
        }

        auto compiled = std::make_shared<CompiledKernel<Storage>>(CompiledKernel<Storage>::from_spec(cfg.kernel_spec));

        const FitPolicy effective_fit_policy = cfg.optimize ? cfg.fit_policy : FitPolicy::prefer_memory();
        // Value-only optimizers never construct W. Keep the requested distance and incremental leaf caches.
        const bool use_leaf_cache =
            cfg.use_change_indices && effective_fit_policy.cholesky_buffer == CholeskyBuffer::Retain;
        const auto buffer_policy = cfg.value_only ? CholeskyBuffer::Reuse : effective_fit_policy.cholesky_buffer;
        auto buffers = FitBuffers<P>::create(n, effective_fit_policy.distance_cache, buffer_policy);
        if (!buffers.has_value())
        {
            return std::unexpected(std::move(buffers).error());
        }

        const MatrixRef<Storage> x_train_ref(x_storage.data(), n, d, n);
        GaussianLikelihood likelihood = cfg.likelihood;
        const std::size_t nk = compiled->num_params();
        optimizer::OptimizerResult opt_res;
        double final_mll = 0.0;
        bool has_unshifted_opt_factor = false;
        constexpr bool is_mixed_reeval = std::same_as<P, MixedPrecision<ReevaluateKernel>>;
        {
            GprObjective<P> obj(*compiled, likelihood, x_train_ref, y_storage, *buffers, use_leaf_cache);

            const std::size_t total_params = obj.dim();
            std::vector<double> init_params(total_params);
            if (auto gp = compiled->get_params(std::span<double>(init_params.data(), nk)); !gp.has_value())
            {
                return std::unexpected(std::move(gp).error());
            }
            if (auto lp = likelihood.get_params(std::span<double>(init_params.data() + nk, 1U)); !lp.has_value())
            {
                return std::unexpected(std::move(lp).error());
            }

            // Run hyperparameter optimization or perform a single objective evaluation (deferring ReevaluateKernel
            // factor solves to the shifted-preconditioner / FGMRES-IR path below).
            if (cfg.optimize)
            {
                auto r = optimize_cb(optimize_ctx, obj, init_params);
                if (!r.has_value())
                {
                    return std::unexpected(std::move(r).error());
                }
                opt_res = std::move(*r);

                if (obj.matches_last_factor(opt_res.params))
                {
                    final_mll = obj.last_factored_mll();
                    has_unshifted_opt_factor = (buffers->core.factor_jitter == 0.0);
                }
                else
                {
                    if (auto sp = compiled->set_params(std::span<const double>(opt_res.params.data(), nk));
                        !sp.has_value())
                    {
                        return std::unexpected(std::move(sp).error());
                    }
                    if (auto lp = likelihood.set_params(std::span<const double>(opt_res.params.data() + nk, 1U));
                        !lp.has_value())
                    {
                        return std::unexpected(std::move(lp).error());
                    }
                    if constexpr (!is_mixed_reeval)
                    {
                        auto mll_res =
                            factor_and_mll(*compiled, likelihood, x_train_ref, y_storage, *buffers);
                        if (!mll_res.has_value())
                        {
                            return std::unexpected(std::move(mll_res).error());
                        }
                        final_mll = *mll_res;
                    }
                }
            }
            else if constexpr (is_mixed_reeval)
            {
                opt_res = optimizer::OptimizerResult{
                    .params = init_params,
                    .value = 0.0,
                    .iterations = 0U,
                    .converged = true,
                };
            }
            else
            {
                auto v = obj.value(init_params);
                if (!v.has_value())
                {
                    return std::unexpected(std::move(v).error());
                }
                opt_res = optimizer::OptimizerResult{
                    .params = init_params,
                    .value = *v,
                    .iterations = 0U,
                    .converged = true,
                };
                final_mll = *v;
            }
        }

        KernelSpec updated_spec = cfg.kernel_spec;
        if (auto sp = updated_spec.set_params(std::span<const double>(opt_res.params.data(), nk)); !sp.has_value())
        {
            return std::unexpected(std::move(sp).error());
        }

        std::vector<Refine> alpha_out(n);
        std::vector<double> l_factor_f64_out;
        std::optional<RefinementSummary> ref_summary;

        // Refine weights alpha in double precision under MixedPrecision policies, or cast directly otherwise.
        if constexpr (is_mixed_reeval)
        {
            const MatrixRef<double> x_f64_ref(x_f64.data(), n, d, n);
            if (auto ref_res = solve_mixed_reevaluate_payload<P>(
                    updated_spec, *compiled, likelihood, x_f64_ref, x_train_ref, y_f64,
                    *buffers, cfg.optimize && has_unshifted_opt_factor, alpha_out, l_factor_f64_out, ref_summary,
                    final_mll
                );
                !ref_res.has_value())
            {
                return std::unexpected(std::move(ref_res).error());
            }
            if (!cfg.optimize)
            {
                opt_res.value = final_mll;
            }
        }
        std::shared_ptr<const CompiledKernel<double>> compiled64;
        std::vector<double> x_train_f64_out;
        if (is_mixed_reeval || !l_factor_f64_out.empty())
        {
            auto ck64 = std::make_shared<CompiledKernel<double>>(CompiledKernel<double>::from_spec(updated_spec));
            compiled64 = std::move(ck64);
            x_train_f64_out = std::move(x_f64);
        }

        return FittedPayload<P>{
            .kernel_spec = std::move(updated_spec),
            .likelihood = likelihood,
            .compiled_kernel = std::move(compiled),
            .compiled_kernel_f64 = std::move(compiled64),
            .input_transform = std::move(*fitted_in),
            .target_transform = std::move(*fitted_tgt),
            .x_raw = std::move(x_raw),
            .y_raw = std::move(y_raw),
            .x_train = std::move(x_storage),
            .x_train_f64 = std::move(x_train_f64_out),
            .y_transformed = std::move(y_refine),
            .l_factor = std::move(buffers->core.k_matrix),
            .l_factor_f64 = std::move(l_factor_f64_out),
            .alpha = std::move(alpha_out),
            .n_train = n,
            .n_features = d,
            .factor_jitter = buffers->core.factor_jitter,
            .neg_log_marginal_likelihood = final_mll,
            .refinement_summary = ref_summary,
            .optimizer_result = std::move(opt_res),
        };
    }

    /// @brief Factors and refines a MixedPrecision<ReevaluateKernel> system directly from pre-transformed data.
    /// @details Preserves a positive checkpoint factor jitter when given or delegates to @p jitter otherwise,
    /// without re-fitting transforms on raw inputs.
    /// @param[in] spec Fitted kernel specification.
    /// @param[in] likelihood Observation noise likelihood.
    /// @param[in] jitter Jitter policy used when @p required_jitter is zero.
    /// @param[in] kernel_exp Exponential backend mode.
    /// @param[in] required_jitter Positive saved factor jitter to apply directly, or 0.0 to probe from zero.
    /// @param[in] x_f64 Transformed double-precision training features (n x d, column-major).
    /// @param[in] x_f32 Transformed single-precision training features (n x d, column-major).
    /// @param[in] y_f64 Transformed double-precision training targets of length n.
    /// @param[in] kernel_f32 Compiled single-precision kernel evaluator.
    /// @return Reconstructed factor, weights, MLL, and adopted jitter on success, or GprError on failure.
    std::expected<MixedReevaluateFactorResult, GprError> factor_mixed_reevaluate_transformed(
        const KernelSpec& spec,
        const GaussianLikelihood& likelihood,
        MatrixRef<double> x_f64,
        MatrixRef<float> x_f32,
        std::span<const double> y_f64,
        const CompiledKernel<float>& kernel_f32
    )
    {
        const std::size_t n = x_f64.rows();
        auto buffers = FitBuffers<MixedPrecision<ReevaluateKernel>>::create(n, FitPolicy::prefer_memory());
        if (!buffers.has_value())
        {
            return std::unexpected(std::move(buffers).error());
        }
        std::vector<double> alpha_out(n, 0.0);
        std::vector<double> l_factor_f64_out;
        std::optional<RefinementSummary> ref_summary;
        double mll_out = 0.0;
        if (auto res = solve_mixed_reevaluate_payload(
                spec, kernel_f32, likelihood, x_f64, x_f32, y_f64, *buffers, false, alpha_out, l_factor_f64_out,
                ref_summary, mll_out
            );
            !res.has_value())
        {
            return std::unexpected(std::move(res).error());
        }
        auto ck64 = std::make_shared<CompiledKernel<double>>(CompiledKernel<double>::from_spec(spec));
        return MixedReevaluateFactorResult{
            .compiled_kernel_f64 = std::move(ck64),
            .l_factor = std::move(buffers->core.k_matrix),
            .l_factor_f64 = std::move(l_factor_f64_out),
            .alpha = std::move(alpha_out),
            .neg_log_marginal_likelihood = mll_out,
            .factor_jitter = buffers->core.factor_jitter,
        };
    }

    namespace
    {

        /// @brief Validates, transforms, and casts query coordinates xs into workspace buffers.
        /// @details Ensures workspace capacity, verifies feature count and finiteness, applies the fitted
        /// input transform in double precision, and casts transformed features to Storage precision.
        /// @tparam P Precision policy defining Storage scalar type.
        /// @param[in] payload Fitted model payload supplying n_train, n_features, compiled_kernel, and input_transform.
        /// @param[in] xs_var Column-major query feature matrix (m x d), double or float.
        /// @param[in,out] workspace Mutable query workspace reused across calls.
        /// @return Column-major MatrixRef<Storage> backed by workspace.query_x, or GprError on invalid query.
        /// @retval GprErrorCode::EmptyInput When xs is empty or null.
        /// @retval GprErrorCode::DimensionMismatch When xs.cols() != payload.n_features.
        /// @retval GprErrorCode::NonFiniteInput When xs contains NaN or Inf.
        template <PrecisionPolicyConcept P>
        [[nodiscard]] std::expected<MatrixRef<typename P::Storage>, GprError> prepare_query_matrix(
            const FittedPayload<P>& payload, PointMatrixRef xs_var, QueryWorkspace<P>& workspace
        )
        {
            using Storage = P::Storage;

            return std::visit(
                [&](auto xs) -> std::expected<MatrixRef<Storage>, GprError>
            {
                if (xs.is_empty() || xs.data() == nullptr)
                {
                    return std::unexpected(GprError::empty_input());
                }
                const std::size_t m = xs.rows();
                const std::size_t d = xs.cols();
                if (d != payload.n_features)
                {
                    return std::unexpected(GprError::dimension_mismatch(d, payload.n_features));
                }
                // Grow reusable query workspace only when m, n, d, or nested depth exceeds current capacity.
                if (auto ens = workspace.ensure(payload.n_train, m, d, payload.compiled_kernel->nested_depth());
                    !ens.has_value())
                {
                    return std::unexpected(std::move(ens).error());
                }

                // Copy/widen query coordinates column-major into double staging buffer while checking finiteness.
                for (std::size_t col = 0; col < d; ++col)
                {
                    for (std::size_t row = 0; row < m; ++row)
                    {
                        const auto val = static_cast<double>(xs(row, col));
                        if (!std::isfinite(val))
                        {
                            return std::unexpected(GprError::non_finite_input());
                        }
                        workspace.query_xs[(col * m) + row] = val;
                    }
                }

                // Apply fitted input transform in double precision before casting down to Storage. The workspace
                // only grows, so restrict the span to exactly m * d values (a smaller batch may follow a larger one).
                const std::span<double> query_span(workspace.query_xs.data(), m * d);
                if (auto ap = payload.input_transform->apply(query_span, m, d); !ap.has_value())
                {
                    return std::unexpected(std::move(ap).error());
                }

                const std::size_t md = m * d;
                for (std::size_t i = 0; i < md; ++i)
                {
                    workspace.query_x[i] = static_cast<Storage>(workspace.query_xs[i]);
                }
                return MatrixRef<Storage>(workspace.query_x.data(), m, d, m);
            }, xs_var
            );
        }

        /// @brief Applies inverse target transforms to a Prediction<T> using a preallocated double scratch span.
        /// @details Converts float means/variances to double in buf, invokes target_tf inverse transforms,
        /// and casts the unscaled outputs back to T without heap allocations.
        /// @tparam T Prediction scalar type (typically float when using scratch conversion).
        /// @param[in] target_tf Fitted target transform applied in reverse.
        /// @param[in,out] pred In-out Prediction<T> scaled back to the original target units.
        /// @param[in,out] buf Preallocated double scratch span of length >= pred.mean.size().
        /// @return Empty expected on success, or GprError on inverse transform failure.
        template <typename T>
        [[nodiscard]] std::expected<void, GprError> apply_target_inverse_with_buf(
            const transform::FittedTargetTransform& target_tf, Prediction<T>& pred, std::span<double> buf
        )
        {
            const std::size_t m = pred.mean.size();
            for (std::size_t i = 0; i < m; ++i)
            {
                buf[i] = static_cast<double>(pred.mean[i]);
            }
            if (auto m_res = target_tf.inverse_transform_mean(buf); !m_res.has_value())
            {
                return m_res;
            }
            for (std::size_t i = 0; i < m; ++i)
            {
                pred.mean[i] = static_cast<T>(buf[i]);
                buf[i] = static_cast<double>(pred.variance[i]);
            }
            if (auto v_res = target_tf.inverse_transform_variance(buf); !v_res.has_value())
            {
                return v_res;
            }
            for (std::size_t i = 0; i < m; ++i)
            {
                pred.variance[i] = static_cast<T>(buf[i]);
            }
            return {};
        }

        /// @brief Applies inverse target transforms to Prediction<T> on the original target scale.
        /// @details Operates directly in-place for T = double, or via scratch_d (or a fallback vector if
        /// scratch_d is smaller than m) for single-precision predictions.
        /// @tparam T Prediction scalar type (double or float).
        /// @param[in] target_tf Fitted target transform applied in reverse.
        /// @param[in,out] pred In-out Prediction<T> scaled back to original units.
        /// @param[in,out] scratch_d Optional reusable double scratch buffer for zero-allocation float conversion.
        /// @return Empty expected on success, or GprError on inverse transform failure.
        template <typename T>
        [[nodiscard]] std::expected<void, GprError> apply_target_inverse_prediction(
            const transform::FittedTargetTransform& target_tf, Prediction<T>& pred, std::span<double> scratch_d = {}
        )
        {
            if constexpr (std::same_as<T, double>)
            {
                if (auto m_res = target_tf.inverse_transform_mean(pred.mean); !m_res.has_value())
                {
                    return m_res;
                }
                return target_tf.inverse_transform_variance(pred.variance);
            }
            else
            {
                // Reuse caller scratch buffer (workspace.query_xs) when large enough to avoid allocations.
                const std::size_t m = pred.mean.size();
                if (scratch_d.size() >= m)
                {
                    return apply_target_inverse_with_buf(target_tf, pred, scratch_d.subspan(0, m));
                }
                std::vector<double> owned(m);
                return apply_target_inverse_with_buf(target_tf, pred, owned);
            }
        }

    }  // namespace

    /// @brief Computes double-precision posterior mean contributions mu = K_*^T * alpha in width-32 blocks.
    /// @details Evaluates cross-covariance K(X_train_f64, X_query_f64) in double-precision column blocks of
    /// width at most refinement_column_block (32) using pre-sized workspace buffers and deterministic
    /// ascending-row dot products.
    /// @param[in] kernel_f64 Double-precision compiled kernel evaluator.
    /// @param[in] x_train_f64 Double-precision transformed training features (n x d, column-major).
    /// @param[in] x_query_f64 Double-precision transformed query features (m x d, column-major).
    /// @param[in] alpha Double-precision weights vector of length n.
    /// @param[in,out] ws Reusable query workspace holding double column-block scratch.
    /// @param[out] out_mean Destination transformed-scale posterior mean vector of length m.
    /// @return Empty expected on success, or GprError on empty, mismatched, or failing kernel evaluation.
    std::expected<void, GprError> compute_reeval_cross_mean_f64(
        const CompiledKernel<double>& kernel_f64,
        MatrixRef<double> x_train_f64,
        MatrixRef<double> x_query_f64,
        std::span<const double> alpha,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>& ws,
        std::span<double> out_mean
    )
    {
        const std::size_t n = x_train_f64.rows();
        const std::size_t d = x_train_f64.cols();
        const std::size_t m = x_query_f64.rows();
        if (n == 0U || m == 0U || d == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (x_query_f64.cols() != d)
        {
            return std::unexpected(GprError::dimension_mismatch(x_query_f64.cols(), d));
        }
        if (alpha.size() != n || out_mean.size() != m)
        {
            return std::unexpected(GprError::length_mismatch("alpha or mean size mismatch in f64 cross evaluation"));
        }

        const std::size_t block_cols = std::min(m, refinement_column_block);
        if (ws.query_x_block_f64.size() < block_cols * d)
        {
            ws.query_x_block_f64.resize(block_cols * d);
        }
        if (ws.query_k_block_f64.size() < n * block_cols)
        {
            ws.query_k_block_f64.resize(n * block_cols);
        }
        if (ws.query_scratch_block_f64.size() < n * block_cols)
        {
            ws.query_scratch_block_f64.resize(n * block_cols);
        }
        if (ws.query_nested_f64.depth() < kernel_f64.nested_depth() || ws.query_nested_f64.rows() < n
            || ws.query_nested_f64.cols() < block_cols)
        {
            ws.query_nested_f64.resize(
                std::max(ws.query_nested_f64.depth(), kernel_f64.nested_depth()),
                std::max(ws.query_nested_f64.rows(), n), std::max(ws.query_nested_f64.cols(), block_cols)
            );
        }

        for (std::size_t col_begin = 0U; col_begin < m; col_begin += block_cols)
        {
            const std::size_t cols_cur = std::min(block_cols, m - col_begin);
            for (std::size_t feat = 0U; feat < d; ++feat)
            {
                for (std::size_t c = 0U; c < cols_cur; ++c)
                {
                    ws.query_x_block_f64[(feat * cols_cur) + c] = x_query_f64(col_begin + c, feat);
                }
            }
            const MatrixRef<double> xqb_ref(ws.query_x_block_f64.data(), cols_cur, d, cols_cur);
            const MatrixMut<double> kb_mut(ws.query_k_block_f64.data(), n, cols_cur, n);
            const MatrixMut<double> sb_mut(ws.query_scratch_block_f64.data(), n, cols_cur, n);
            if (auto ap = kernel_f64.apply_cross_points(x_train_f64, xqb_ref, kb_mut, sb_mut, ws.query_nested_f64);
                !ap.has_value())
            {
                return ap;
            }
            const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * cols_cur) >= 65536U)
#endif
            for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
            {
                const auto c = static_cast<std::size_t>(c_s);
                const double* col_ptr = ws.query_k_block_f64.data() + (c * n);
                out_mean[col_begin + c] = dot_f64(std::span<const double>(col_ptr, n), alpha);
            }
        }
        return {};
    }

    /// @brief Computes exact double predictions using retained fallback RFP factor L_f64 without float factor copies.
    /// @tparam P Mixed precision policy (`MixedPrecision<...>`).
    /// @param[in] kernel_f64 Double-precision compiled kernel.
    /// @param[in] likelihood Fitted Gaussian likelihood.
    /// @param[in] x_train_f64 Double-precision training coordinates `(n x d)`.
    /// @param[in] l_f64 Retained double-precision RFP Cholesky factor of order `n`.
    /// @param[in] alpha Refined double-precision weights of length `n`.
    /// @param[in] x_query_f64 Double-precision query coordinates `(m x d)`.
    /// @param[in] options Prediction variance options.
    /// @param[in,out] ws Reusable query workspace buffers.
    /// @param[out] out Output prediction populated on the transformed target scale.
    /// @return Empty expected on success, or `GprError` on validation or numerical failure.
    template <PrecisionPolicyConcept P>
    std::expected<void, GprError> predict_f64_fallback_into(
        const CompiledKernel<double>& kernel_f64,
        const GaussianLikelihood& likelihood,
        MatrixRef<double> x_train_f64,
        RfpRef<double> l_f64,
        std::span<const double> alpha,
        MatrixRef<double> x_query_f64,
        const PredictOptions& options,
        QueryWorkspace<P>& ws,
        Prediction<double>& out
    )
    {
        const std::size_t n = x_train_f64.rows();
        const std::size_t d = x_train_f64.cols();
        const std::size_t m = x_query_f64.rows();
        if (n == 0U || m == 0U || d == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (x_query_f64.cols() != d)
        {
            return std::unexpected(GprError::dimension_mismatch(x_query_f64.cols(), d));
        }
        if (l_f64.order() != n || alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("factor or alpha size mismatch in f64 prediction"));
        }

        const std::size_t depth = kernel_f64.nested_depth();
        auto diag_scratch_len = checked_mul(depth + 1U, m);
        if (!diag_scratch_len.has_value())
        {
            return std::unexpected(std::move(diag_scratch_len).error());
        }
        const std::size_t block_cols = std::min(m, refinement_column_block);
        auto bxd = checked_mul(block_cols, d);
        if (!bxd.has_value())
        {
            return std::unexpected(std::move(bxd).error());
        }
        auto bnm = checked_mul(n, block_cols);
        if (!bnm.has_value())
        {
            return std::unexpected(std::move(bnm).error());
        }

        if (ws.query_x_block_f64.size() < *bxd)
        {
            ws.query_x_block_f64.resize(*bxd);
        }
        if (ws.query_k_block_f64.size() < *bnm)
        {
            ws.query_k_block_f64.resize(*bnm);
        }
        if (ws.query_scratch_block_f64.size() < *bnm)
        {
            ws.query_scratch_block_f64.resize(*bnm);
        }
        if (ws.query_nested_f64.depth() < depth || ws.query_nested_f64.rows() < n
            || ws.query_nested_f64.cols() < block_cols)
        {
            ws.query_nested_f64.resize(
                std::max(ws.query_nested_f64.depth(), depth), std::max(ws.query_nested_f64.rows(), n),
                std::max(ws.query_nested_f64.cols(), block_cols)
            );
        }
        if (ws.query_kss_f64.size() < m)
        {
            ws.query_kss_f64.resize(m);
        }
        if (ws.query_diag_scratch_f64.size() < *diag_scratch_len)
        {
            ws.query_diag_scratch_f64.resize(*diag_scratch_len);
        }

        if (auto diag = kernel_f64.fill_diag(
                x_query_f64, std::span<double>(ws.query_kss_f64.data(), m), ws.query_diag_scratch_f64
            );
            !diag.has_value())
        {
            return diag;
        }

        out.mean.resize(m);
        out.variance.resize(m);
        out.variance_kind = options.variance_kind;

        for (std::size_t col_begin = 0U; col_begin < m; col_begin += block_cols)
        {
            const std::size_t cols_cur = std::min(block_cols, m - col_begin);
            for (std::size_t feat = 0U; feat < d; ++feat)
            {
                for (std::size_t c = 0U; c < cols_cur; ++c)
                {
                    ws.query_x_block_f64[(feat * cols_cur) + c] = x_query_f64(col_begin + c, feat);
                }
            }
            const MatrixRef<double> xqb_ref(ws.query_x_block_f64.data(), cols_cur, d, cols_cur);
            const MatrixMut<double> kb_mut(ws.query_k_block_f64.data(), n, cols_cur, n);
            const MatrixMut<double> sb_mut(ws.query_scratch_block_f64.data(), n, cols_cur, n);
            if (auto ap = kernel_f64.apply_cross_points(x_train_f64, xqb_ref, kb_mut, sb_mut, ws.query_nested_f64);
                !ap.has_value())
            {
                return ap;
            }

            const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * cols_cur) >= 65536U)
#endif
            for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
            {
                const auto c = static_cast<std::size_t>(c_s);
                const double* col_ptr = ws.query_k_block_f64.data() + (c * n);
                out.mean[col_begin + c] = dot_f64(std::span<const double>(col_ptr, n), alpha);
            }

            if (auto sv = linalg::rfp::rfp_solve_lower_in_place(
                    l_f64, kb_mut, linalg::detail::FactorValidation::AlreadyValidated
                );
                !sv.has_value())
            {
                return sv;
            }

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * cols_cur) >= 65536U)
#endif
            for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
            {
                const auto c = static_cast<std::size_t>(c_s);
                const double* v_col = ws.query_k_block_f64.data() + (c * n);
                const double sq_norm = dot_f64(std::span<const double>(v_col, n), std::span<const double>(v_col, n));
                out.variance[col_begin + c] = ws.query_kss_f64[col_begin + c] - sq_norm;
            }
        }

        const double noise_var =
            (options.variance_kind == VarianceKind::Observation) ? likelihood.noise_variance() : 0.0;
        for (std::size_t j = 0U; j < m; ++j)
        {
            const double latent_var = out.variance[j];
            if (!std::isfinite(latent_var))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out.variance[j] = std::max(0.0, latent_var) + noise_var;
        }
        return {};
    }

    /// @brief Computes exact double full posterior covariance using retained fallback RFP factor L_f64.
    /// @param[in] kernel_f64 Double-precision compiled kernel.
    /// @param[in] likelihood Fitted Gaussian likelihood.
    /// @param[in] x_train_f64 Double-precision training coordinates `(n x d)`.
    /// @param[in] l_f64 Retained double-precision RFP Cholesky factor of order `n`.
    /// @param[in] alpha Refined double-precision weights of length `n`.
    /// @param[in] x_query_f64 Double-precision query coordinates `(m x d)`.
    /// @param[in] options Prediction covariance options.
    /// @return Double-precision posterior covariance on the transformed target scale, or `GprError`.
    template <PrecisionPolicyConcept P>
    std::expected<void, GprError> fitted_predict_into(
        const FittedPayload<P>& payload,
        PointMatrixRef xs,
        const PredictOptions& options,
        QueryWorkspace<P>& workspace,
        Prediction<typename P::Refine>& out
    )
    {
        using Storage = P::Storage;
        // Validate and transform xs into workspace.query_x, then run prediction and inverse scaling.
        auto xq_ref = prepare_query_matrix(payload, xs, workspace);
        if (!xq_ref.has_value())
        {
            return std::unexpected(std::move(xq_ref).error());
        }
        if constexpr (std::same_as<typename P::Refine, double>)
        {
            if (!payload.l_factor_f64.empty() && payload.compiled_kernel_f64
                && payload.x_train_f64.size() == payload.n_train * payload.n_features)
            {
                const std::size_t m = xq_ref->rows();
                const MatrixRef<double> x_train_f64_ref(
                    payload.x_train_f64.data(), payload.n_train, payload.n_features, payload.n_train
                );
                const MatrixRef<double> xq_f64_ref(workspace.query_xs.data(), m, payload.n_features, m);
                const RfpRef<double> l_f64_ref(payload.l_factor_f64.data(), payload.n_train);
                if (auto res = predict_f64_fallback_into(
                        *payload.compiled_kernel_f64, payload.likelihood, x_train_f64_ref, l_f64_ref, payload.alpha,
                        xq_f64_ref, options, workspace, out
                    );
                    !res.has_value())
                {
                    return res;
                }
                return apply_target_inverse_prediction(*payload.target_transform, out, workspace.query_xs);
            }
        }
        const MatrixRef<Storage> x_train_ref(
            payload.x_train.data(), payload.n_train, payload.n_features, payload.n_train
        );
        const RfpRef<Storage> l_ref(payload.l_factor.data(), payload.n_train);
        if (auto res = predict_diagonal_into<P>(
                *payload.compiled_kernel, payload.likelihood, x_train_ref, l_ref, payload.alpha, *xq_ref, options,
                workspace, out, linalg::detail::FactorValidation::AlreadyValidated
            );
            !res.has_value())
        {
            return res;
        }
        if constexpr (std::same_as<P, MixedPrecision<ReevaluateKernel>>)
        {
            const std::size_t m = xq_ref->rows();
            if (payload.compiled_kernel_f64 && payload.x_train_f64.size() == payload.n_train * payload.n_features)
            {
                const MatrixRef<double> x_train_f64_ref(
                    payload.x_train_f64.data(), payload.n_train, payload.n_features, payload.n_train
                );
                const MatrixRef<double> xq_f64_ref(workspace.query_xs.data(), m, payload.n_features, m);
                if (auto mr = compute_reeval_cross_mean_f64(
                        *payload.compiled_kernel_f64, x_train_f64_ref, xq_f64_ref, payload.alpha, workspace, out.mean
                    );
                    !mr.has_value())
                {
                    return mr;
                }
            }
        }
        return apply_target_inverse_prediction(*payload.target_transform, out, workspace.query_xs);
    }

    /// @brief Computes closed-form Leave-One-Out predictive moments on the original target scale.
    /// @brief Predicts posterior mean and variance into `out` from fitted model payload.
    /// @tparam P Precision policy matching payload.
    /// @param[in] payload Fitted model payload.
    /// @param[in] options Prediction variance options.
    /// @return Prediction<Refine> on the original target scale, or GprError on failure.
    /// @retval GprErrorCode::NonFiniteKernelValue When inverse scaling produces non-finite moments.
    template <PrecisionPolicyConcept P>
    std::expected<Prediction<typename P::Refine>, GprError> fitted_loo_predict(
        const FittedPayload<P>& payload, const PredictOptions& options
    )
    {
        using Storage = P::Storage;
        std::expected<Prediction<typename P::Refine>, GprError> loo = std::unexpected(GprError::empty_input());
        if constexpr (std::same_as<typename P::Refine, double>)
        {
            if (!payload.l_factor_f64.empty())
            {
                const RfpRef<double> l_f64_ref(payload.l_factor_f64.data(), payload.n_train);
                loo = loo_predict_f64(
                    payload.likelihood, l_f64_ref, payload.alpha, payload.y_transformed, options
                );
            }
            else
            {
                const RfpRef<Storage> l_ref(payload.l_factor.data(), payload.n_train);
                loo = loo_predict<P>(payload.likelihood, l_ref, payload.alpha, payload.y_transformed, options);
            }
        }
        else
        {
            const RfpRef<Storage> l_ref(payload.l_factor.data(), payload.n_train);
            // Evaluate LOO in transformed space, then map mean and variance back to the original scale.
            loo = loo_predict<P>(payload.likelihood, l_ref, payload.alpha, payload.y_transformed, options);
        }
        if (!loo.has_value())
        {
            return loo;
        }
        if (auto inv = apply_target_inverse_prediction(*payload.target_transform, *loo); !inv.has_value())
        {
            return std::unexpected(std::move(inv).error());
        }
        return loo;
    }

    template std::expected<FittedPayload<MixedPrecision<ReevaluateKernel>>, GprError>
        train_or_factor_payload<MixedPrecision<ReevaluateKernel>>(
            const TrainConfig<MixedPrecision<ReevaluateKernel>>&, PointMatrixRef, TargetSpanRef, OptimizeCallback, void*
        );

    template std::expected<void, GprError> fitted_predict_into<MixedPrecision<ReevaluateKernel>>(
        const FittedPayload<MixedPrecision<ReevaluateKernel>>&,
        PointMatrixRef,
        const PredictOptions&,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>&,
        Prediction<double>&
    );

    template std::expected<void, GprError> predict_f64_fallback_into<MixedPrecision<ReevaluateKernel>>(
        const CompiledKernel<double>&,
        const GaussianLikelihood&,
        MatrixRef<double>,
        RfpRef<double>,
        std::span<const double>,
        MatrixRef<double>,
        const PredictOptions&,
        QueryWorkspace<MixedPrecision<ReevaluateKernel>>&,
        Prediction<double>&
    );

    template std::expected<Prediction<double>, GprError> fitted_loo_predict<MixedPrecision<ReevaluateKernel>>(
        const FittedPayload<MixedPrecision<ReevaluateKernel>>&, const PredictOptions&
    );

    /// @brief Estimates peak, fallback-peak, fitted, and per-buffer heap bytes for Gpr::fit() or factor().
    /// @tparam P Precision policy controlling Storage and Refine scalar types.
    /// @param[in] cfg Trainer configuration flags and kernel specification.
    /// @param[in] n_samples Number of training rows n.
    /// @param[in] n_features Number of training feature columns d.
    /// @return Populated FitMemoryEstimate on success, or EmptyInput/SizeOverflow on invalid dimensions.
    template <PrecisionPolicyConcept P>
    std::expected<FitMemoryEstimate, GprError> estimate_gpr_memory(
        const EstimateConfig& cfg, std::size_t n_samples, std::size_t n_features
    )
    {
        if (n_samples == 0U || n_features == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        auto rfp_res = checked_rfp_size(n_samples);
        if (!rfp_res.has_value())
        {
            return std::unexpected(std::move(rfp_res).error());
        }
        auto nn_res = checked_mul(n_samples, n_samples);
        if (!nn_res.has_value())
        {
            return std::unexpected(std::move(nn_res).error());
        }
        auto nd_res = checked_mul(n_samples, n_features);
        if (!nd_res.has_value())
        {
            return std::unexpected(std::move(nd_res).error());
        }
        const std::size_t rfp_len = *rfp_res;
        const std::size_t nn = *nn_res;
        const std::size_t nd = *nd_res;

        using Storage = typename P::Storage;
        using Refine = typename P::Refine;
        constexpr std::size_t s_bytes = sizeof(Storage);
        constexpr std::size_t rf_bytes = sizeof(Refine);
        constexpr std::size_t f64_bytes = sizeof(double);
        constexpr std::size_t f32_bytes = sizeof(float);

        const auto compiled = CompiledKernel<Storage>::from_spec(cfg.kernel_spec);
        const std::size_t nk = compiled.num_params();
        auto np_res = checked_add(nk, 1U);
        if (!np_res.has_value())
        {
            return std::unexpected(std::move(np_res).error());
        }
        const std::size_t np = *np_res;

        const FitPolicy effective_policy = cfg.optimize ? cfg.fit_policy : FitPolicy::prefer_memory();
        const bool use_leaf_cache =
            cfg.optimize && cfg.use_change_indices && effective_policy.cholesky_buffer == CholeskyBuffer::Retain;
        const CholeskyBuffer buffer_policy =
            (cfg.optimize && !cfg.value_only) ? effective_policy.cholesky_buffer : CholeskyBuffer::Reuse;

        // 1. Training data copies: x_f64, x_raw, y_raw, y_f64, x_storage, y_storage, y_refine.
        auto x_copy_bytes = checked_mul(nd, (2U * f64_bytes) + s_bytes);
        auto y_copy_bytes = checked_mul(n_samples, (2U * f64_bytes) + s_bytes + rf_bytes);
        if (!x_copy_bytes.has_value() || !y_copy_bytes.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto training_data_bytes_res = checked_add(*x_copy_bytes, *y_copy_bytes);
        if (!training_data_bytes_res.has_value())
        {
            return std::unexpected(std::move(training_data_bytes_res).error());
        }
        const std::size_t training_data_bytes = *training_data_bytes_res;

        // 2. Distance cache bytes (when optimize && Cached).
        std::size_t distance_cache_bytes = 0U;
        if (cfg.optimize && effective_policy.distance_cache == DistanceCachePolicy::Cached)
        {
            if (compiled.reads_distances())
            {
                auto d_sq = checked_mul(nn, s_bytes);
                if (!d_sq.has_value())
                {
                    return std::unexpected(std::move(d_sq).error());
                }
                auto sum_d = checked_add(distance_cache_bytes, *d_sq);
                if (!sum_d.has_value())
                {
                    return std::unexpected(std::move(sum_d).error());
                }
                distance_cache_bytes = *sum_d;
            }
            if (compiled.needs_ard_sq_diff())
            {
                auto d_rfp = checked_mul(n_features, rfp_len);
                if (!d_rfp.has_value())
                {
                    return std::unexpected(std::move(d_rfp).error());
                }
                auto ard_b = checked_mul(*d_rfp, s_bytes);
                if (!ard_b.has_value())
                {
                    return std::unexpected(std::move(ard_b).error());
                }
                auto sum_d = checked_add(distance_cache_bytes, *ard_b);
                if (!sum_d.has_value())
                {
                    return std::unexpected(std::move(sum_d).error());
                }
                distance_cache_bytes = *sum_d;
            }
        }

        // 3. Core workspace & kernel matrix bytes.
        const std::size_t nested_depth = compiled.nested_depth();
        constexpr bool has_custom = false;
        const std::size_t rfp_buf_count = 2U + nested_depth + (buffer_policy == CholeskyBuffer::Retain ? 1U : 0U);
        auto core_rfp_elems = checked_mul(rfp_buf_count, rfp_len);
        auto core_rfp_bytes = core_rfp_elems.has_value() ? checked_mul(*core_rfp_elems, s_bytes)
                                                         : std::unexpected(core_rfp_elems.error());
        if (!core_rfp_bytes.has_value())
        {
            return std::unexpected(std::move(core_rfp_bytes).error());
        }

        const std::size_t custom_dense_depth = has_custom ? 2U : 0U;
        constexpr std::size_t hess_dense_depth = 0U;
        const std::size_t nested_dense_depth = std::max(custom_dense_depth, hess_dense_depth);
        const std::size_t scratch_dense_count =
            nested_dense_depth;
        auto core_dense_elems = checked_mul(scratch_dense_count, nn);
        auto core_dense_bytes = core_dense_elems.has_value() ? checked_mul(*core_dense_elems, s_bytes)
                                                             : std::unexpected(core_dense_elems.error());
        if (!core_dense_bytes.has_value())
        {
            return std::unexpected(std::move(core_dense_bytes).error());
        }

        const std::size_t core_vec_bytes = (n_samples * s_bytes) + (3U * n_samples * f64_bytes);
        auto km_1 = checked_add(*core_rfp_bytes, *core_dense_bytes);
        auto km_2 = km_1.has_value() ? checked_add(*km_1, core_vec_bytes) : std::unexpected(km_1.error());
        if (!km_2.has_value())
        {
            return std::unexpected(std::move(km_2).error());
        }
        const std::size_t kernel_matrix_bytes = *km_2;

        // 4. LeafCache / adjoint weighted & ARD s^2 buffers.
        std::size_t leaf_cache_bufs = 0U;
        if (use_leaf_cache)
        {
            leaf_cache_bufs = compiled.num_leaves() + compiled.ard_leaf_count();
        }
        auto lc_elems = checked_mul(leaf_cache_bufs, rfp_len);
        auto lc_bytes_res = lc_elems.has_value() ? checked_mul(*lc_elems, s_bytes) : std::unexpected(lc_elems.error());
        if (!lc_bytes_res.has_value())
        {
            return std::unexpected(std::move(lc_bytes_res).error());
        }
        const std::size_t leaf_cache_bytes = *lc_bytes_res;

        // 5. Optimizer scratch bytes (init_params + HessianScratch for 2nd-order optimizers).
        std::size_t optimizer_scratch_bytes = np * f64_bytes;
        if (false)
        {
            auto hs_mats = checked_mul(np + 2U, nn);
            auto hs_mat_bytes = hs_mats.has_value() ? checked_mul(*hs_mats, s_bytes) : std::unexpected(hs_mats.error());
            auto hs_vecs = checked_mul(np + 1U, n_samples * s_bytes);
            if (!hs_mat_bytes.has_value() || !hs_vecs.has_value())
            {
                return std::unexpected(GprError::size_overflow());
            }
            auto opt_1 = checked_add(optimizer_scratch_bytes, *hs_mat_bytes);
            auto opt_2 = opt_1.has_value() ? checked_add(*opt_1, *hs_vecs) : std::unexpected(opt_1.error());
            if (!opt_2.has_value())
            {
                return std::unexpected(std::move(opt_2).error());
            }
            optimizer_scratch_bytes = *opt_2;
        }

        // Sum training phase total.
        auto t1 = checked_add(training_data_bytes, distance_cache_bytes);
        auto t2 = t1.has_value() ? checked_add(*t1, kernel_matrix_bytes) : std::unexpected(t1.error());
        auto t3 = t2.has_value() ? checked_add(*t2, leaf_cache_bytes) : std::unexpected(t2.error());
        auto t4 = t3.has_value() ? checked_add(*t3, optimizer_scratch_bytes) : std::unexpected(t3.error());
        if (!t4.has_value())
        {
            return std::unexpected(std::move(t4).error());
        }
        const std::size_t train_phase_bytes = *t4;

        std::size_t peak_bytes = train_phase_bytes;
        std::size_t fallback_peak_bytes = train_phase_bytes;
        std::size_t refinement_bytes = 0U;

        const auto add_checked = [](auto... vals) -> std::expected<std::size_t, GprError>
        {
            std::expected<std::size_t, GprError> acc = 0U;
            ((acc = acc.has_value() ? checked_add(*acc, static_cast<std::size_t>(vals)) : acc), ...);
            return acc;
        };
        const auto mul_checked = [](auto... vals) -> std::expected<std::size_t, GprError>
        {
            std::expected<std::size_t, GprError> acc = 1U;
            ((acc = acc.has_value() ? checked_mul(*acc, static_cast<std::size_t>(vals)) : acc), ...);
            return acc;
        };

        if constexpr (P::refines_in_f64)
        {
            const auto compiled64 = CompiledKernel<double>::from_spec(cfg.kernel_spec);
            const std::size_t nested_depth64 = compiled64.nested_depth();
            constexpr bool has_custom64 = false;
            const std::size_t block_cols = detail::refinement_sym_block_cols(n_samples);

            // Live data retained across refinement: x_f64, x_raw, y_raw, y_f64, x_storage, y_storage, y_refine,
            // alpha_out, k_matrix (f32), col_partials.
            auto alpha_bytes = mul_checked(n_samples, rf_bytes);
            auto k_f32_bytes = mul_checked(rfp_len, f32_bytes);
            auto col_partials_bytes = mul_checked(3U, n_samples, f64_bytes);
            if (!alpha_bytes.has_value() || !k_f32_bytes.has_value() || !col_partials_bytes.has_value())
            {
                return std::unexpected(GprError::size_overflow());
            }
            auto live_base = add_checked(training_data_bytes, *alpha_bytes, *k_f32_bytes, *col_partials_bytes);
            if (!live_base.has_value())
            {
                return std::unexpected(std::move(live_base).error());
            }

            // Assembly / jitter-retry scratch in f32: exp_buf + apply_scratch/nested_f32.
            const std::size_t extra_rfp_f32 =
                (1U + nested_depth);
            auto asm_rfp_bytes = mul_checked(extra_rfp_f32, rfp_len, f32_bytes);
            auto asm_dense_bytes = mul_checked(has_custom ? 2U : 0U, nn, f32_bytes);
            auto asm_extra_bytes =
                mul_checked(std::same_as<typename P::Residual, ReevaluateKernel> ? 1U : 0U, n_samples, f32_bytes);
            if (!asm_rfp_bytes.has_value() || !asm_dense_bytes.has_value() || !asm_extra_bytes.has_value())
            {
                return std::unexpected(GprError::size_overflow());
            }
            auto asm_scratch = add_checked(*asm_rfp_bytes, *asm_dense_bytes, *asm_extra_bytes);
            if (!asm_scratch.has_value())
            {
                return std::unexpected(std::move(asm_scratch).error());
            }

            // Refinement solve scratch: blocked f64 panels + n-length vectors (+ exp_buf for PromoteStorage).
            auto panel_bytes = mul_checked(2U + nested_depth64, n_samples, block_cols, f64_bytes);
            if (!panel_bytes.has_value())
            {
                return std::unexpected(std::move(panel_bytes).error());
            }
            auto ir_vec_f32 = mul_checked(2U, n_samples, f32_bytes);
            auto ir_vec_f64 = mul_checked(nested_depth64 + 13U, n_samples, f64_bytes);
            if (!ir_vec_f32.has_value() || !ir_vec_f64.has_value())
            {
                return std::unexpected(GprError::size_overflow());
            }
            std::expected<std::size_t, GprError> ir_scratch = add_checked(*panel_bytes, *ir_vec_f32, *ir_vec_f64);
            if (!ir_scratch.has_value())
            {
                return std::unexpected(std::move(ir_scratch).error());
            }

            refinement_bytes = std::max(*asm_scratch, *ir_scratch);
            auto refine_phase_bytes = add_checked(*live_base, refinement_bytes);
            if (!refine_phase_bytes.has_value())
            {
                return std::unexpected(std::move(refine_phase_bytes).error());
            }
            peak_bytes = std::max(train_phase_bytes, *refine_phase_bytes);

            // Fallback phase: k_matrix and IR scratch are freed; allocates a_f64, scratch_f64, nested_f64.
            auto fb_rfp_bytes = mul_checked(2U + nested_depth64, rfp_len, f64_bytes);
            auto fb_dense_bytes = mul_checked(has_custom64 ? 2U : 0U, nn, f64_bytes);
            if (!fb_rfp_bytes.has_value() || !fb_dense_bytes.has_value())
            {
                return std::unexpected(GprError::size_overflow());
            }
            auto fallback_live_base = add_checked(training_data_bytes, *alpha_bytes, *col_partials_bytes);
            if (!fallback_live_base.has_value())
            {
                return std::unexpected(std::move(fallback_live_base).error());
            }
            auto fallback_phase_bytes = add_checked(*fallback_live_base, *fb_rfp_bytes, *fb_dense_bytes);
            if (!fallback_phase_bytes.has_value())
            {
                return std::unexpected(std::move(fallback_phase_bytes).error());
            }
            fallback_peak_bytes = std::max(peak_bytes, *fallback_phase_bytes);
        }

        // Fitted payload: x_raw, y_raw, x_train, y_transformed, l_factor, alpha (+ x_train_f64 for ReevaluateKernel).
        constexpr std::size_t reeval_x64 = std::same_as<P, MixedPrecision<ReevaluateKernel>> ? 1U : 0U;
        auto fitted_x = mul_checked(nd, ((1U + reeval_x64) * f64_bytes) + s_bytes);
        auto fitted_y = mul_checked(n_samples, f64_bytes + (2U * rf_bytes));
        auto fitted_l = mul_checked(rfp_len, s_bytes);
        if (!fitted_x.has_value() || !fitted_y.has_value() || !fitted_l.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto fitted_bytes_res = add_checked(*fitted_x, *fitted_y, *fitted_l);
        if (!fitted_bytes_res.has_value())
        {
            return std::unexpected(std::move(fitted_bytes_res).error());
        }
        const std::size_t fitted_bytes = *fitted_bytes_res;

        return FitMemoryEstimate{
            .peak_bytes = peak_bytes,
            .fallback_peak_bytes = fallback_peak_bytes,
            .fitted_bytes = fitted_bytes,
            .training_data_bytes = training_data_bytes,
            .distance_cache_bytes = distance_cache_bytes,
            .kernel_matrix_bytes = kernel_matrix_bytes,
            .leaf_cache_bytes = leaf_cache_bytes,
            .optimizer_scratch_bytes = optimizer_scratch_bytes,
            .refinement_bytes = refinement_bytes,
        };
    }

    template std::expected<FitMemoryEstimate, GprError> estimate_gpr_memory<MixedPrecision<ReevaluateKernel>>(
        const EstimateConfig&, std::size_t, std::size_t
    );

}  // namespace cxxgpr::detail
