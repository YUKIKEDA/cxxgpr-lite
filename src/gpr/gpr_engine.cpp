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

#include "gpr/engine_common.hpp"
#include "gpr/mixed_refine.hpp"
#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"
#include "workspace/predict_diagonal.hpp"

namespace cxxgpr::detail
{
    namespace
    {
        /// @brief Twice-differentiable negative marginal log-likelihood objective for GPR hyperparameter optimization.
        /// @details Adapts CompiledKernel, GaussianLikelihood, and FitBuffers to the optimizer::TwiceDifferentiable
        /// interface, supporting optional incremental LeafCache evaluation on value_at_changes() calls.
        class GprObjective final : public optimizer::Objective
        {
        public:
            /// @brief Storage scalar type used for kernel matrices and Cholesky factors.
            using Storage = float;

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
                FitBuffers& buffers,
                bool enable_leaf_cache
            ) :
                kernel_(kernel),
                likelihood_(likelihood),
                x_train_(x_train),
                y_train_(y_train),
                buffers_(buffers),
                enable_leaf_cache_(enable_leaf_cache),
                last_factor_(kernel.num_params() + likelihood.num_params())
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
            /// @return True if buffers_ hold valid L, alpha, and MLL matching params bitwise.
            [[nodiscard]] bool matches_last_factor(std::span<const double> params) const noexcept
            {
                return last_factor_.matches(params);
            }

            /// @brief Returns the negative MLL cached alongside the last valid factorization.
            /// @pre matches_last_factor() returned true for the active hyperparameter vector.
            /// @return Cached negative marginal log-likelihood scalar.
            [[nodiscard]] double last_factored_mll() const noexcept { return last_factor_.last_mll(); }

            /// @brief Evaluates the negative marginal log-likelihood at params, invalidating any cached leaves.
            /// @details Updates kernel and likelihood parameters, clears LeafCache if enabled, and runs full
            /// Cholesky factorization and MLL evaluation.
            /// @param[in] params Unconstrained hyperparameter vector of length dim().
            /// @return Negative marginal log-likelihood scalar, or GprError on invalid params or Cholesky failure.
            /// @retval GprErrorCode::LengthMismatch When params.size() != dim().
            /// @retval GprErrorCode::CholeskyFailed When matrix factorization fails after jitter retries.
            [[nodiscard]] std::expected<double, GprError> value(std::span<const double> params) override
            {
                last_factor_.invalidate();
                if (auto set = apply_kernel_and_likelihood_params(kernel_, likelihood_, params); !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }
                if (!enable_leaf_cache_)
                {
                    auto res = factor_and_mll(kernel_, likelihood_, x_train_, y_train_, buffers_);
                    if (res.has_value())
                    {
                        last_factor_.record(params, *res);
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
                        if (auto ok = buffers_.dist->ensure(x_train_, need_dist, need_ard);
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
                // Fall back to full evaluation when LeafCache is disabled.
                if (!enable_leaf_cache_)
                {
                    return value(params);
                }
                last_factor_.invalidate();
                if (auto set = apply_kernel_and_likelihood_params(kernel_, likelihood_, params); !set.has_value())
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
                return fill_kernel_and_likelihood_intervals(kernel_, likelihood_, out);
            }

        private:
            [[nodiscard]] std::expected<double, GprError> factor_from_assembled_k_and_mll(
                std::span<const double> params
            )
            {
                auto mll = factor_assembled_k_rfp_and_mll(likelihood_, y_train_, buffers_.core);
                if (mll.has_value())
                {
                    last_factor_.record(params, *mll);
                }
                return mll;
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
            FitBuffers& buffers_;
            /// @brief True when incremental LeafCache updates are enabled for value_at_changes().
            bool enable_leaf_cache_{false};
            /// @brief Per-leaf cached kernel blocks supporting incremental parameter evaluation.
            LeafCache<Storage> leaf_cache_;
            /// @brief Scratch span table mirroring leaf_cache_.leaf_gram_rfp(i) for zero-allocation rebuilds.
            std::vector<RfpRef<Storage>> leaf_gram_views_;
            /// @brief Snapshot of parameters and MLL matching the live factor in buffers_.core.
            LastFactorTracker last_factor_;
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

        /// @brief Mixed-precision iterative refinement adapter implementing RefineSystem and Krylov operations.
        /// @details Bridges float Cholesky factor L_f32 (for fast preconditioning) with either promoted float
        /// matrix residuals (PromoteStorage) or column-blocked double kernel re-evaluation (ReevaluateKernel).
        struct GprRefineAdapter
        {
            CompiledKernel<double> kernel_f64;
            MatrixRef<double> x_f64;
            std::vector<double> row_abs_buf;
            std::vector<double> lower_sum;
            std::vector<double> upper_sum;
            std::vector<double> diag_term;
            std::vector<double> upper_abs;
            std::vector<double> diag_abs;
            std::vector<double> diag_k;
            std::vector<double> diag_scratch;
            std::vector<double> k_block;
            std::vector<double> scratch_block;
            NestedBuffers<double> nested;

            GprRefineAdapter(const KernelSpec& spec, MatrixRef<double> x) :
                kernel_f64(CompiledKernel<double>::from_spec(spec)),
                x_f64(x),
                row_abs_buf(x.rows(), 0.0),
                lower_sum(x.rows(), 0.0),
                upper_sum(x.rows(), 0.0),
                diag_term(x.rows(), 0.0),
                upper_abs(x.rows(), 0.0),
                diag_abs(x.rows(), 0.0)
            {
            }

            [[nodiscard]] std::expected<double, GprError> matvec_and_inf_norm(
                std::span<const double> v, std::span<double> av_out, bool compute_b_inf, double diag_offset
            )
            {
                return block_reeval_matvec(
                    kernel_f64, x_f64, diag_offset, v, av_out, compute_b_inf, diag_k, diag_scratch, k_block,
                    scratch_block, nested, row_abs_buf, lower_sum, upper_sum, diag_term, upper_abs, diag_abs
                );
            }

            void release_scratch() noexcept
            {
                std::vector<double>{}.swap(diag_k);
                std::vector<double>{}.swap(diag_scratch);
                std::vector<double>{}.swap(k_block);
                std::vector<double>{}.swap(scratch_block);
                nested = NestedBuffers<double>{};
                std::vector<double>{}.swap(row_abs_buf);
                std::vector<double>{}.swap(lower_sum);
                std::vector<double>{}.swap(upper_sum);
                std::vector<double>{}.swap(diag_term);
                std::vector<double>{}.swap(upper_abs);
                std::vector<double>{}.swap(diag_abs);
            }

            [[nodiscard]] std::expected<void, GprError> eval_full_rfp(
                RfpMut<double> a_mut, RfpMut<double> sc_mut
            ) const
            {
                auto nst = kernel_f64.make_rfp_nested_buffers(x_f64.rows());
                return kernel_f64.apply_points(x_f64, a_mut, sc_mut, nst);
            }
        };

        using GprRefineSystem = MixedRefineSystem<GprRefineAdapter>;

                [[nodiscard]] std::expected<void, GprError> solve_mixed_reevaluate_payload(
            const KernelSpec& spec,
            const CompiledKernel<float>& kernel_f32,
            const GaussianLikelihood& likelihood,
            MatrixRef<double> x_f64,
            MatrixRef<float> x_f32,
            std::span<const double> y_f64,
            FitBuffers& buffers,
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

                GprRefineSystem sys(GprRefineAdapter(spec, x_f64), y_f64, buffers.core.k_matrix, diag_offset);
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

            GprRefineSystem sys(GprRefineAdapter(spec, x_f64), y_f64, buffers.core.k_matrix, diag_offset);
            return finish_mixed_refine_after_try_chol(
                *chol_try, buffers.core.k_ref(), y_f64, sys, out_alpha, out_l_factor_f64, out_summary, in_out_mll
            );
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
    /// FittedPayload.
    /// @param[in] cfg Borrowed trainer configuration and transform prototypes.
    /// @param[in] x Column-major training feature matrix (n x d) in double or float precision.
    /// @param[in] y Training target vector of length n in double or float precision.
    /// @param[in] optimize_cb Callback invoking the concrete optimizer when cfg.optimize is true.
    /// @param[in,out] optimize_ctx Opaque pointer forwarded to optimize_cb.
    /// @return Populated FittedPayload on success, or GprError on any validation, optimization, or solve error.
        std::expected<FittedPayload, GprError> train_or_factor_payload(
        const TrainConfig& cfg, PointMatrixRef x, TargetSpanRef y, OptimizeCallback optimize_cb, void* optimize_ctx
    )
    {
        using Storage = float;
        using Refine = double;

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

        // Enable distance and incremental leaf caches during optimization; skip them for single-shot factor().
        const bool use_leaf_cache = cfg.optimize && cfg.use_change_indices;
        auto buffers = FitBuffers::create(n, cfg.optimize);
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
        {
            GprObjective obj(*compiled, likelihood, x_train_ref, y_storage, *buffers, use_leaf_cache);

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
                    has_unshifted_opt_factor = true;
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
                }
            }
            else
            {
                opt_res = optimizer::OptimizerResult{
                    .params = init_params,
                    .value = 0.0,
                    .iterations = 0U,
                    .converged = true,
                };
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

        // Refine weights alpha in double precision.
        {
            const MatrixRef<double> x_f64_ref(x_f64.data(), n, d, n);
            if (auto ref_res = solve_mixed_reevaluate_payload(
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
        std::shared_ptr<const CompiledKernel<double>> compiled64 =
            std::make_shared<CompiledKernel<double>>(CompiledKernel<double>::from_spec(updated_spec));
        std::vector<double> x_train_f64_out = std::move(x_f64);

        return FittedPayload{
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
        auto buffers = FitBuffers::create(n, false);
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
        };
    }

    namespace
    {

        /// @brief Validates, transforms, and casts query coordinates xs into workspace buffers.
        /// @details Ensures workspace capacity, verifies feature count and finiteness, applies the fitted
        /// input transform in double precision, and casts transformed features to Storage precision.
        /// @param[in] payload Fitted model payload supplying n_train, n_features, compiled_kernel, and input_transform.
        /// @param[in] xs_var Column-major query feature matrix (m x d), double or float.
        /// @param[in,out] workspace Mutable query workspace reused across calls.
        /// @return Column-major MatrixRef<Storage> backed by workspace.query_x, or GprError on invalid query.
        /// @retval GprErrorCode::EmptyInput When xs is empty or null.
        /// @retval GprErrorCode::DimensionMismatch When xs.cols() != payload.n_features.
        /// @retval GprErrorCode::NonFiniteInput When xs contains NaN or Inf.
                [[nodiscard]] std::expected<MatrixRef<float>, GprError> prepare_query_matrix(
            const FittedPayload& payload, PointMatrixRef xs_var, QueryWorkspace& workspace
        )
        {
            using Storage = float;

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

        [[nodiscard]] std::expected<void, GprError> apply_target_inverse_prediction(
            const transform::FittedTargetTransform& target_tf, Prediction<double>& pred, std::span<double> = {}
        )
        {
            if (auto m_res = target_tf.inverse_transform_mean(pred.mean); !m_res.has_value())
            {
                return m_res;
            }
            return target_tf.inverse_transform_variance(pred.variance);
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
        QueryWorkspace& ws,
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
                out_mean[col_begin + c] = engine_dot_f64(std::span<const double>(col_ptr, n), alpha);
            }
        }
        return {};
    }

    /// @brief Computes exact double predictions using retained fallback RFP factor L_f64 without float factor copies.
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
        std::expected<void, GprError> predict_f64_fallback_into(
        const CompiledKernel<double>& kernel_f64,
        const GaussianLikelihood& likelihood,
        MatrixRef<double> x_train_f64,
        RfpRef<double> l_f64,
        std::span<const double> alpha,
        MatrixRef<double> x_query_f64,
        const PredictOptions& options,
        QueryWorkspace& ws,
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

        (void)bnm;
        if (ws.query_x_block_f64.size() < *bxd)
        {
            ws.query_x_block_f64.resize(*bxd);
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

        return run_f64_fallback_predict_blocks(
            n, m, block_cols, depth, l_f64, alpha, std::span<const double>(ws.query_kss_f64.data(), m), likelihood,
            options, ws.query_k_block_f64, ws.query_scratch_block_f64, ws.query_nested_f64, out,
            [&](std::size_t col_begin, std::size_t cols_cur, MatrixMut<double> kb_mut, MatrixMut<double> sb_mut)
            {
                for (std::size_t feat = 0U; feat < d; ++feat)
                {
                    for (std::size_t c = 0U; c < cols_cur; ++c)
                    {
                        ws.query_x_block_f64[(feat * cols_cur) + c] = x_query_f64(col_begin + c, feat);
                    }
                }
                const MatrixRef<double> xqb_ref(ws.query_x_block_f64.data(), cols_cur, d, cols_cur);
                return kernel_f64.apply_cross_points(x_train_f64, xqb_ref, kb_mut, sb_mut, ws.query_nested_f64);
            }
        );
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
        std::expected<void, GprError> fitted_predict_into(
        const FittedPayload& payload,
        PointMatrixRef xs,
        const PredictOptions& options,
        QueryWorkspace& workspace,
        Prediction<double>& out
    )
    {
        using Storage = float;
        // Validate and transform xs into workspace.query_x, then run prediction and inverse scaling.
        auto xq_ref = prepare_query_matrix(payload, xs, workspace);
        if (!xq_ref.has_value())
        {
            return std::unexpected(std::move(xq_ref).error());
        }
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
        const MatrixRef<Storage> x_train_ref(
            payload.x_train.data(), payload.n_train, payload.n_features, payload.n_train
        );
        const RfpRef<Storage> l_ref(payload.l_factor.data(), payload.n_train);
        if (auto res = predict_diagonal_into(
                *payload.compiled_kernel, payload.likelihood, x_train_ref, l_ref, payload.alpha, *xq_ref, options,
                workspace, out, linalg::detail::FactorValidation::AlreadyValidated
            );
            !res.has_value())
        {
            return res;
        }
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
    /// @param[in] payload Fitted model payload.
    /// @param[in] options Prediction variance options.
    /// @return Prediction<Refine> on the original target scale, or GprError on failure.
    /// @retval GprErrorCode::NonFiniteKernelValue When inverse scaling produces non-finite moments.
        std::expected<Prediction<double>, GprError> fitted_loo_predict(
        const FittedPayload& payload, const PredictOptions& options
    )
    {
        return loo_predict_with_target_transform(
            payload.likelihood, payload.n_train, payload.l_factor_f64, payload.l_factor, payload.alpha,
            payload.y_transformed, options, *payload.target_transform
        );
    }





    /// @brief Estimates peak, fallback-peak, fitted, and per-buffer heap bytes for Gpr::fit() or factor().
    /// @param[in] cfg Trainer configuration flags and kernel specification.
    /// @param[in] n_samples Number of training rows n.
    /// @param[in] n_features Number of training feature columns d.
    /// @return Populated FitMemoryEstimate on success, or EmptyInput/SizeOverflow on invalid dimensions.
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

        using Storage = float;
        using Refine = double;
        constexpr std::size_t s_bytes = sizeof(Storage);
        constexpr std::size_t rf_bytes = sizeof(Refine);
        constexpr std::size_t f64_bytes = sizeof(double);

        const auto compiled = CompiledKernel<Storage>::from_spec(cfg.kernel_spec);
        const std::size_t nk = compiled.num_params();
        auto np_res = checked_add(nk, 1U);
        if (!np_res.has_value())
        {
            return std::unexpected(std::move(np_res).error());
        }
        const std::size_t np = *np_res;

        const bool use_leaf_cache = cfg.optimize && cfg.use_change_indices;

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
        if (cfg.optimize)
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

        const auto compiled64 = CompiledKernel<double>::from_spec(cfg.kernel_spec);
        const std::size_t nested_depth = compiled.nested_depth();
        const std::size_t nested_depth64 = compiled64.nested_depth();
        const std::size_t leaf_cache_bufs =
            use_leaf_cache ? (compiled.num_leaves() + compiled.ard_leaf_count()) : 0U;
        auto alpha_bytes = checked_mul(n_samples, rf_bytes);
        if (!alpha_bytes.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto refine_live_base = checked_add(training_data_bytes, *alpha_bytes);
        if (!refine_live_base.has_value())
        {
            return std::unexpected(std::move(refine_live_base).error());
        }
        return finalize_fit_memory_estimate(FitMemoryCommonInputs{
            .n_samples = n_samples,
            .nd = nd,
            .rfp_len = rfp_len,
            .np = np,
            .nested_depth = nested_depth,
            .nested_depth64 = nested_depth64,
            .rfp_buf_count = 2U + nested_depth,
            .leaf_cache_bufs = leaf_cache_bufs,
            .training_data_bytes = training_data_bytes,
            .train_phase_distance_bytes = distance_cache_bytes,
            .reported_distance_cache_bytes = distance_cache_bytes,
            .refine_live_base_bytes = *refine_live_base,
            .panel_count = 2U + nested_depth64,
            .ir_vec_f64_count = nested_depth64 + 13U,
            .fitted_extra_bytes = 0U,
        });
    }

}  // namespace cxxgpr::detail
