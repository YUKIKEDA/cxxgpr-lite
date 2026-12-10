// SPDX-License-Identifier: Apache-2.0
/// @file distance_train.cpp
/// @brief Training and memory-estimation engine for Gaussian processes on caller-supplied squared distances.

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/workspace/inference.hpp"
#include "cxxgpr/workspace/leaf_cache.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <variant>

#include "core/finite_simd.hpp"
#include "gpr/engine_common.hpp"
#include "gpr/mixed_refine.hpp"
#include "kernel/distance_store.hpp"
#include "linalg/blas_backend.hpp"
#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"
#include "workspace/leaf_cache_ops.hpp"

#include "gpr/distance_engine_common.hpp"

namespace cxxgpr
{

    namespace
    {
        /// @brief Copies a double or float target span into a double vector, rejecting non-finite entries.
        /// @param[in] y_var Source double or float target span.
        /// @param[out] out Destination double vector.
        /// @return Empty expected on success, or EmptyInput / NonFiniteInput on error.
        [[nodiscard]] std::expected<void, GprError> copy_targets(detail::TargetSpanRef y_var, std::vector<double>& out)
        {
            return std::visit(
                [&](auto y) -> std::expected<void, GprError>
            {
                if (y.empty())
                {
                    return std::unexpected(GprError::empty_input());
                }
                if (!detail::all_finite_simd(y.data(), y.size()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                out.resize(y.size());
                for (std::size_t i = 0U; i < y.size(); ++i)
                {
                    out[i] = static_cast<double>(y[i]);
                }
                return {};
            }, y_var
            );
        }

        /// @brief Negative log marginal likelihood objective over supplied-distance tables.
        /// @details Holds the compiled kernel, the validated store, the training targets and the dense buffers, and
        /// implements value, gradient and Hessian in log-parameter space exactly like the coordinate objective.
        class DistanceObjective final : public optimizer::Objective
        {
        public:
            /// @brief Storage scalar type.
            using Storage = float;

            /// @brief Binds the borrowed training state; nothing is evaluated until a method is called.
            /// @param[in,out] kernel Compiled kernel whose parameters the objective sets.
            /// @param[in,out] likelihood Likelihood whose noise parameter the objective sets.
            /// @param[in] store Validated square training tables.
            /// @param[in] x Optional training coordinates for WithPoints kernels.
            /// @param[in] y Transformed training targets.
            /// @param[in] jitter Jitter policy.
            /// @param[in,out] buffers Dense buffers sized for n.
            /// @param[in] enable_leaf_cache True when optimizer supplies incremental change indices.
            DistanceObjective(
                CompiledDistanceKernel<Storage>& kernel,
                GaussianLikelihood& likelihood,
                const CheckedDistanceStore<Storage>& store,
                std::optional<MatrixRef<Storage>> x,
                std::span<const Storage> y,
                FitBuffers& buffers,
                bool enable_leaf_cache = false
            ) :
                kernel_(kernel),
                likelihood_(likelihood),
                store_(store),
                x_(x),
                y_(y),
                buffers_(buffers),
                enable_leaf_cache_(enable_leaf_cache),
                last_factor_(kernel.num_params() + likelihood.num_params())
            {
                if (enable_leaf_cache_)
                {
                    if (!init_leaf_cache().has_value())
                    {
                        enable_leaf_cache_ = false;
                    }
                }
            }

            /// @brief Returns the number of optimized parameters (kernel parameters plus log noise variance).
            /// @return Parameter count.
            [[nodiscard]] std::size_t dim() const noexcept override
            {
                return kernel_.num_params() + likelihood_.num_params();
            }

            /// @brief Returns true when the live factor was computed at exactly these parameters.
            /// @param[in] params Log-space parameters.
            /// @return True on a bitwise match.
            [[nodiscard]] bool matches_last_factor(std::span<const double> params) const noexcept
            {
                return last_factor_.matches(params);
            }

            /// @brief Returns the objective value of the live factor.
            /// @return Negative log marginal likelihood.
            [[nodiscard]] double last_mll() const noexcept { return last_factor_.last_mll(); }

            /// @brief Evaluates the negative log marginal likelihood.
            /// @param[in] params Log-space parameters.
            /// @return Objective value, or GprError.
            [[nodiscard]] std::expected<double, GprError> value(std::span<const double> params) override
            {
                last_factor_.invalidate();
                if (auto set = detail::apply_kernel_and_likelihood_params(kernel_, likelihood_, params); !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }
                if (!enable_leaf_cache_)
                {
                    auto mll = factor_and_mll();
                    if (mll.has_value())
                    {
                        last_factor_.record(params, *mll);
                    }
                    return mll;
                }
                if (auto ok = ensure_value_scratch(); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                if (auto pr = prime_leaf_cache(params); !pr.has_value())
                {
                    return std::unexpected(std::move(pr).error());
                }
                auto mll = detail::factor_assembled_k_rfp_and_mll(likelihood_, y_, buffers_.core);
                if (mll.has_value())
                {
                    last_factor_.record(params, *mll);
                }
                return mll;
            }

            /// @brief Evaluates the objective incrementally when only changed_indices moved since the last step.
            /// @param[in] params Log-space parameters.
            /// @param[in] changed_indices Indices modified relative to the last evaluated parameter vector.
            /// @return Objective value, or GprError.
            [[nodiscard]] std::expected<double, GprError> value_at_changes(
                std::span<const double> params, std::span<const std::size_t> changed_indices
            ) override
            {
                if (!enable_leaf_cache_)
                {
                    return value(params);
                }
                last_factor_.invalidate();
                if (auto set = detail::apply_kernel_and_likelihood_params(kernel_, likelihood_, params); !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }
                if (auto ok = ensure_value_scratch(); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                if (auto inc = evaluate_leaves_incremental(params, changed_indices); !inc.has_value())
                {
                    return std::unexpected(std::move(inc).error());
                }
                auto mll = detail::factor_assembled_k_rfp_and_mll(likelihood_, y_, buffers_.core);
                if (mll.has_value())
                {
                    last_factor_.record(params, *mll);
                }
                return mll;
            }

            /// @brief Commits or discards pending non-destructive leaf-cache ARD trials upon optimizer acceptance.
            /// @param[in] accepted True when the preceding trial step was accepted.
            void notify_candidate_accepted(bool accepted) noexcept override
            {
                if (!enable_leaf_cache_)
                {
                    return;
                }
                auto res = detail::LeafCacheOps::commit_candidate(
                    leaf_cache_, accepted,
                    [&](std::size_t leaf_idx, std::span<Storage> s2_buf, std::span<double> prev_ls, bool& s2_valid,
                        std::size_t& inc_steps) {
                        return detail::distance_commit_leaf_ard_s2_rfp(
                            kernel_, leaf_idx, store_, x_, s2_buf, prev_ls, s2_valid, inc_steps
                        );
                    }
                );
                if (!res.has_value())
                {
                    leaf_cache_.invalidate();
                }
            }

            /// @brief Writes the parameter intervals (kernel parameters then noise variance).
            /// @param[out] out Interval buffer of length dim().
            /// @return Empty expected on success, or GprError.
            [[nodiscard]] std::expected<void, GprError> fill_intervals(std::span<Interval> out) const override
            {
                return detail::fill_kernel_and_likelihood_intervals(kernel_, likelihood_, out);
            }

        private:

            /// @brief Grows only the scratch needed to evaluate the kernel Gram matrix (no gradient/ARD buffers).
            /// @return Success, or GprError when preparing nested workspace fails.
            [[nodiscard]] std::expected<void, GprError> ensure_value_scratch()
            {
                auto& core = buffers_.core;
                const std::size_t n = core.order();
                const std::size_t need_depth = kernel_.nested_depth();
                if (need_depth > 0U && (core.nested.rfp_depth() < need_depth || core.nested.rfp_stride() < rfp_size(n)))
                {
                    core.nested.resize_rfp(need_depth, n);
                }
                return {};
            }

            [[nodiscard]] std::expected<void, GprError> init_leaf_cache()
            {
                return leaf_cache_.resize_rfp(
                    detail::distance_num_leaves(kernel_), buffers_.core.order(),
                    detail::distance_ard_dims_per_leaf(kernel_)
                );
            }

            [[nodiscard]] std::expected<void, GprError> prime_leaf_cache(std::span<const double> params)
            {
                auto& core = buffers_.core;
                return detail::LeafCacheOps::prime(
                    leaf_cache_, detail::distance_num_leaves(kernel_), core.order(),
                    detail::distance_ard_dims_per_leaf(kernel_), params,
                    [&](std::size_t leaf_idx, RfpMut<Storage> slot, std::span<Storage> s2_buf,
                        std::span<double> prev_ls, bool& s2_valid, std::size_t& inc_steps, bool commit_s2) {
                        return detail::distance_apply_leaf_incremental(
                            kernel_, leaf_idx, store_, x_, slot, core.nested, s2_buf, prev_ls, s2_valid, inc_steps,
                            commit_s2
                        );
                    },
                    [&](std::span<const RfpRef<Storage>> views) {
                        return detail::distance_combine_from_leaf_grams(
                            kernel_, views, core.k_mut(), core.exp_mut(), core.nested
                        );
                    }
                );
            }

            [[nodiscard]] std::expected<void, GprError> evaluate_leaves_incremental(
                std::span<const double> params, std::span<const std::size_t> changed_indices
            )
            {
                auto& core = buffers_.core;
                return detail::LeafCacheOps::evaluate_incremental(
                    leaf_cache_, detail::distance_num_leaves(kernel_), core.order(),
                    detail::distance_ard_dims_per_leaf(kernel_), params, changed_indices, kernel_.num_params(),
                    [&](std::size_t param_idx) { return detail::distance_leaf_index_for_param(kernel_, param_idx); },
                    dim(), false,
                    [&](std::size_t leaf_idx, RfpMut<Storage> slot, std::span<Storage> s2_buf,
                        std::span<double> prev_ls, bool& s2_valid, std::size_t& inc_steps, bool commit_s2) {
                        return detail::distance_apply_leaf_incremental(
                            kernel_, leaf_idx, store_, x_, slot, core.nested, s2_buf, prev_ls, s2_valid, inc_steps,
                            commit_s2
                        );
                    },
                    [&](std::span<const RfpRef<Storage>> views) {
                        return detail::distance_combine_from_leaf_grams(
                            kernel_, views, core.k_mut(), core.exp_mut(), core.nested
                        );
                    }
                );
            }

            [[nodiscard]] std::expected<double, GprError> factor_and_mll()
            {
                auto& core = buffers_.core;
                if (auto ok = ensure_value_scratch(); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                if (auto k = kernel_.apply(
                        store_, x_, core.k_mut(), core.exp_mut(), core.nested
                    );
                    !k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return detail::factor_assembled_k_rfp_and_mll(likelihood_, y_, core);
            }

            CompiledDistanceKernel<Storage>& kernel_;
            /// @brief Likelihood holding the noise variance being optimized.
            GaussianLikelihood& likelihood_;
            /// @brief Checked supplied distance tables.
            const CheckedDistanceStore<Storage>& store_;
            /// @brief Optional training points (with-points mode).
            std::optional<MatrixRef<Storage>> x_;
            /// @brief Standardised training targets.
            std::span<const Storage> y_;
            /// @brief Jitter policy used when factoring.
            /// @brief Shared fit buffers.
            FitBuffers& buffers_;
            /// @brief True when incremental per-leaf Gram & ARD caching is enabled.
            bool enable_leaf_cache_{false};
            /// @brief Shared per-leaf Gram and ARD $s^2$ incremental cache.
            LeafCache<Storage> leaf_cache_;
            /// @brief Snapshot of parameters and MLL matching the live factor in buffers_.core.
            detail::LastFactorTracker last_factor_;
        };

        /// @brief Iterative-refinement linear system of a supplied-distance model under a mixed-precision policy.
        /// @details The float factor corrects double-precision residuals. PromoteStorage evaluates the residual from
        /// the stored float matrix; ReevaluateKernel from the exact double Gram matrix built from the double tables.
        /// The acceptance check and the fallback always use the exact double system.
        struct DistanceRefineAdapter
        {
            const CompiledDistanceKernel<double>& kernel64;
            const CheckedDistanceStore<double>& store64;
            std::optional<MatrixRef<double>> x64;
            std::size_t n_train;
            std::vector<double> row_abs;
            std::vector<double> sum;
            std::vector<double> upper_sum;
            std::vector<double> diag_term;
            std::vector<double> upper_abs;
            std::vector<double> diag_abs;
            std::vector<double> k_block;
            std::vector<double> scratch_block;
            std::vector<double> dist_block;
            NestedBuffers<double> nested64;

            DistanceRefineAdapter(
                const CompiledDistanceKernel<double>& k64,
                const CheckedDistanceStore<double>& s64,
                std::optional<MatrixRef<double>> x,
                std::size_t n
            ) :
                kernel64(k64),
                store64(s64),
                x64(x),
                n_train(n),
                row_abs(n, 0.0),
                sum(n, 0.0),
                upper_sum(n, 0.0),
                diag_term(n, 0.0),
                upper_abs(n, 0.0),
                diag_abs(n, 0.0)
            {
            }

            [[nodiscard]] std::expected<double, GprError> matvec_and_inf_norm(
                std::span<const double> v, std::span<double> out_bv, bool compute_b_inf, double diag_offset
            )
            {
                const std::size_t n = n_train;
                if (n == 0U)
                {
                    return std::unexpected(GprError::empty_input());
                }
                const std::size_t block_cols = detail::refinement_sym_block_cols(n);
                if (k_block.size() < n * block_cols)
                {
                    k_block.resize(n * block_cols);
                }
                if (scratch_block.size() < n * block_cols)
                {
                    scratch_block.resize(n * block_cols);
                }
                const std::size_t need_depth = kernel64.nested_depth();
                if (nested64.depth() < need_depth || nested64.rows() < n || nested64.cols() < block_cols)
                {
                    nested64.resize(need_depth, n, block_cols);
                }

                std::ranges::fill(sum, 0.0);
                std::ranges::fill(upper_sum, 0.0);
                std::ranges::fill(diag_term, 0.0);
                if (compute_b_inf)
                {
                    std::ranges::fill(row_abs, 0.0);
                    std::ranges::fill(upper_abs, 0.0);
                    std::ranges::fill(diag_abs, 0.0);
                }
                for (std::size_t col_begin = 0U; col_begin < n; col_begin += block_cols)
                {
                    const std::size_t rows_cur = n - col_begin;
                    const std::size_t cols_cur = std::min(block_cols, rows_cur);
                    MatrixMut<double> kb_mut(k_block.data(), rows_cur, cols_cur, rows_cur);
                    MatrixMut<double> sb_mut(scratch_block.data(), rows_cur, cols_cur, rows_cur);
                    if (auto res = detail::distance_apply_square_col_block(
                            kernel64, store64, x64, col_begin, col_begin + cols_cur, kb_mut, sb_mut, nested64,
                            dist_block
                        );
                        !res.has_value())
                    {
                        return std::unexpected(std::move(res).error());
                    }
                    detail::accumulate_sym_lower_panel(
                        k_block.data(), col_begin, rows_cur, cols_cur, diag_offset, {}, v, compute_b_inf, sum,
                        upper_sum, diag_term, row_abs, upper_abs, diag_abs
                    );
                }
                return detail::combine_sym_matvec(
                    sum, diag_term, upper_sum, row_abs, diag_abs, upper_abs, out_bv, row_abs, compute_b_inf
                );
            }

            void release_scratch() noexcept
            {
                std::vector<double>{}.swap(k_block);
                std::vector<double>{}.swap(scratch_block);
                std::vector<double>{}.swap(dist_block);
                nested64 = NestedBuffers<double>{};
                std::vector<double>{}.swap(row_abs);
                std::vector<double>{}.swap(sum);
                std::vector<double>{}.swap(upper_sum);
                std::vector<double>{}.swap(diag_term);
                std::vector<double>{}.swap(upper_abs);
                std::vector<double>{}.swap(diag_abs);
            }

            [[nodiscard]] std::expected<void, GprError> eval_full_rfp(
                RfpMut<double> gram_mut, RfpMut<double> scratch_mut
            ) const
            {
                auto nst = kernel64.make_rfp_nested_buffers(n_train);
                return kernel64.apply(store64, x64, gram_mut, scratch_mut, nst);
            }
        };

        using DistanceRefineSystem = detail::MixedRefineSystem<DistanceRefineAdapter>;


        /// @brief Validated inputs and active float distance store prepared for distance-based GPR training.
        struct PreparedDistanceInputs
        {
            std::size_t n = 0U;
            std::size_t d = 0U;
            std::shared_ptr<CompiledDistanceKernel<float>> compiled;
            detail::DistanceTableShape shape{};
            std::vector<double> y_raw_f64;
            std::vector<double> x_f64;
            std::optional<CheckedDistanceStore<float>> local_store;
        };

        /// @brief Validates training targets, optional coordinates, and distance tables in contract order.
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<PreparedDistanceInputs, GprError> prepare_distance_train_inputs(
            const detail::DistanceTrainConfig<C>& cfg,
            detail::DistanceTableRef<float> train,
            std::optional<detail::PointMatrixRef> x,
            detail::TargetSpanRef y
        )
        {
            using Storage = float;
            constexpr bool with_points = std::same_as<C, WithPoints>;

            // Validation order (each phase in the order of the error-code contract): empty arguments, structure of the
            // supplied tables (slots, emptiness, size products, shapes) without reading values, lengths against the
            // table order, dimensions, finiteness of the targets and points, and only then the table values.
            const std::size_t n = std::visit([](auto sp) noexcept { return sp.size(); }, y);
            if (n == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
            std::size_t x_rows = 0U;
            std::size_t x_cols = 0U;
            if constexpr (with_points)
            {
                if (!x.has_value())
                {
                    return std::unexpected(GprError::empty_input());
                }
                const bool empty_x = std::visit(
                    [&x_rows, &x_cols](auto mat) noexcept
                {
                    x_rows = mat.rows();
                    x_cols = mat.cols();
                    return mat.is_empty() || mat.data() == nullptr;
                }, *x
                );
                if (empty_x)
                {
                    return std::unexpected(GprError::empty_input());
                }
            }

            auto compiled = std::make_shared<CompiledDistanceKernel<Storage>>(cfg.kernel.template compile<Storage>());
            auto shape = std::visit(
                [&](auto ptr) -> std::expected<detail::DistanceTableShape, GprError>
            {
                using PtrT = std::decay_t<decltype(ptr)>;
                if constexpr (std::same_as<PtrT, const DistanceSource*>)
                {
                    return detail::check_distance_structure(*compiled, *ptr, true);
                }
                else
                {
                    return detail::validate_store_for_kernel(*compiled, *ptr, true);
                }
            }, train
            );
            if (!shape.has_value())
            {
                return std::unexpected(std::move(shape).error());
            }
            if (shape->rows != n)
            {
                return std::unexpected(GprError::length_mismatch("target length must match training table order"));
            }
            if constexpr (with_points)
            {
                if (x_rows != n)
                {
                    return std::unexpected(
                        GprError::length_mismatch("training point rows must match the table order")
                    );
                }
            }
            if (const auto* src_ptr = std::get_if<const DistanceSource*>(&train))
            {
                if (auto counts = detail::check_distance_ard_counts(*compiled, **src_ptr); !counts.has_value())
                {
                    return std::unexpected(std::move(counts).error());
                }
            }
            std::size_t d = 0U;
            if constexpr (with_points)
            {
                if (auto cols = detail::check_distance_point_cols(*compiled, x_cols); !cols.has_value())
                {
                    return std::unexpected(std::move(cols).error());
                }
                d = x_cols;
            }
            std::vector<double> y_raw_f64;
            if (auto cy = copy_targets(y, y_raw_f64); !cy.has_value())
            {
                return std::unexpected(std::move(cy).error());
            }
            std::vector<double> x_f64;
            if constexpr (with_points)
            {
                if (auto cp = detail::copy_distance_points(*x, x_f64); !cp.has_value())
                {
                    return std::unexpected(std::move(cp).error());
                }
            }

            PreparedDistanceInputs out{
                .n = n,
                .d = d,
                .compiled = std::move(compiled),
                .shape = *shape,
                .y_raw_f64 = std::move(y_raw_f64),
                .x_f64 = std::move(x_f64),
                .local_store = std::nullopt,
            };
            if (const auto* src_ptr = std::get_if<const DistanceSource*>(&train))
            {
                auto built = detail::make_distance_store(*out.compiled, **src_ptr, out.shape, true);
                if (!built.has_value())
                {
                    return std::unexpected(std::move(built).error());
                }
                out.local_store = std::move(*built);
            }
            return out;
        }

        /// @brief Fits input (when WithPoints) and target transforms and populates transformed training buffers.
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> fit_distance_transforms(
            const detail::DistanceTrainConfig<C>& cfg,
            std::vector<double>& x_f64,
            detail::DistanceFittedPayload<C>& payload,
            std::vector<double>& y_f64,
            std::vector<float>& y_storage
        )
        {
            using Storage = float;
            using Refine = double;
            constexpr bool with_points = std::same_as<C, WithPoints>;

            if constexpr (with_points)
            {
                payload.x_raw = x_f64;
                auto fitted_in = cfg.input_transform.fit(x_f64, payload.n_train, payload.n_features);
                if (!fitted_in.has_value())
                {
                    return std::unexpected(std::move(fitted_in).error());
                }
                if (auto ap = (*fitted_in)->apply(x_f64, payload.n_train, payload.n_features); !ap.has_value())
                {
                    return std::unexpected(std::move(ap).error());
                }
                payload.input_transform =
                    std::shared_ptr<const transform::FittedInputTransform>(std::move(*fitted_in));
                payload.x_train.resize(x_f64.size());
                for (std::size_t i = 0; i < x_f64.size(); ++i)
                {
                    payload.x_train[i] = static_cast<Storage>(x_f64[i]);
                }
            }

            auto fitted_tgt = cfg.target_transform.fit(payload.y_raw);
            if (!fitted_tgt.has_value())
            {
                return std::unexpected(std::move(fitted_tgt).error());
            }
            y_f64 = payload.y_raw;
            if (auto tf = (*fitted_tgt)->transform(y_f64); !tf.has_value())
            {
                return std::unexpected(std::move(tf).error());
            }
            payload.target_transform =
                std::shared_ptr<const transform::FittedTargetTransform>(std::move(*fitted_tgt));
            y_storage.resize(payload.n_train);
            payload.y_transformed.resize(payload.n_train);
            for (std::size_t i = 0; i < payload.n_train; ++i)
            {
                y_storage[i] = static_cast<Storage>(y_f64[i]);
                payload.y_transformed[i] = static_cast<Refine>(y_f64[i]);
            }
            return {};
        }

        /// @brief Outcome of hyperparameter optimization (or fixed-parameter initialization).
        struct DistanceOptOutcome
        {
            optimizer::OptimizerResult opt_res;
            double final_mll = 0.0;
            bool has_unshifted_opt_factor = false;
        };

        /// @brief Runs hyperparameter optimization over the float RFP objective and syncs kernel/likelihood params.
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<DistanceOptOutcome, GprError> optimize_distance_hyperparameters(
            const detail::DistanceTrainConfig<C>& cfg,
            CompiledDistanceKernel<float>& compiled,
            const CheckedDistanceStore<float>& active_store,
            std::optional<MatrixRef<float>> x_ref,
            std::span<const float> y_storage,
            FitBuffers& buffers,
            detail::DistanceFittedPayload<C>& payload,
            std::expected<optimizer::OptimizerResult, GprError> (*optimize_cb)(
                void*, optimizer::Objective&, std::span<const double>
            ),
            void* optimize_ctx
        )
        {
            GaussianLikelihood likelihood = cfg.likelihood;
            const std::size_t nk = compiled.num_params();
            DistanceOptOutcome outcome;
            {
                DistanceObjective obj(
                    compiled, likelihood, active_store, x_ref, y_storage, buffers, cfg.use_change_indices
                );

                std::vector<double> init_params(obj.dim());
                if (auto gp = compiled.get_params(std::span<double>(init_params.data(), nk)); !gp.has_value())
                {
                    return std::unexpected(std::move(gp).error());
                }
                if (auto lp = likelihood.get_params(std::span<double>(init_params.data() + nk, 1U)); !lp.has_value())
                {
                    return std::unexpected(std::move(lp).error());
                }

                if (cfg.optimize)
                {
                    auto r = optimize_cb(optimize_ctx, obj, init_params);
                    if (!r.has_value())
                    {
                        return std::unexpected(std::move(r).error());
                    }
                    outcome.opt_res = std::move(*r);

                    if (obj.matches_last_factor(outcome.opt_res.params))
                    {
                        outcome.final_mll = obj.last_mll();
                        outcome.has_unshifted_opt_factor = true;
                    }
                    else
                    {
                        if (auto sp = compiled.set_params(std::span<const double>(outcome.opt_res.params.data(), nk));
                            !sp.has_value())
                        {
                            return std::unexpected(std::move(sp).error());
                        }
                        if (auto lp =
                                likelihood.set_params(std::span<const double>(outcome.opt_res.params.data() + nk, 1U));
                            !lp.has_value())
                        {
                            return std::unexpected(std::move(lp).error());
                        }
                    }
                }
                else
                {
                    outcome.opt_res = optimizer::OptimizerResult{
                        .params = init_params, .value = 0.0, .iterations = 0U, .converged = true
                    };
                }
            }
            if (auto sp = payload.kernel.set_params(std::span<const double>(outcome.opt_res.params.data(), nk));
                !sp.has_value())
            {
                return std::unexpected(std::move(sp).error());
            }
            if (auto lp = payload.likelihood.set_params(std::span<const double>(outcome.opt_res.params.data() + nk, 1U));
                !lp.has_value())
            {
                return std::unexpected(std::move(lp).error());
            }
            return outcome;
        }

        /// @brief Runs double-precision kernel re-evaluation refinement (and automatic f64 RFP fallback if needed).
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> refine_and_finalize_distance_factor(
            const detail::DistanceTrainConfig<C>& cfg,
            detail::DistanceTableRef<float> train,
            const detail::DistanceTableShape& shape,
            CompiledDistanceKernel<float>& compiled,
            std::optional<CheckedDistanceStore<float>>& local_store,
            const CheckedDistanceStore<float>*& active_store,
            std::optional<MatrixRef<float>> x_ref,
            std::vector<double>& x_f64,
            std::span<const double> y_f64,
            std::vector<float>& y_storage,
            FitBuffers& buffers,
            DistanceOptOutcome& outcome,
            detail::DistanceFittedPayload<C>& payload
        )
        {
            using Storage = float;
            constexpr bool with_points = std::same_as<C, WithPoints>;
            const std::size_t n = payload.n_train;
            const std::size_t d = payload.n_features;
            const std::size_t nk = compiled.num_params();

            payload.alpha.resize(n);
            // Release training-only buffers before building the double refinement store and running refinement.
            std::vector<Storage>{}.swap(y_storage);

            auto compiled64 = std::make_shared<CompiledDistanceKernel<double>>(cfg.kernel.template compile<double>());
            if (auto sp = compiled64->set_params(std::span<const double>(outcome.opt_res.params.data(), nk));
                !sp.has_value())
            {
                return std::unexpected(std::move(sp).error());
            }
            std::optional<MatrixRef<double>> x64;
            if constexpr (with_points)
            {
                x64 = MatrixRef<double>(x_f64.data(), n, d, n);
            }

            std::optional<CheckedDistanceStore<double>> store64;
            auto ensure_store64 = [&]() -> std::expected<const CheckedDistanceStore<double>*, GprError>
            {
                if (store64.has_value())
                {
                    return &*store64;
                }
                std::expected<CheckedDistanceStore<double>, GprError> built = std::unexpected(GprError::empty_input());
                if (const auto* src_ptr = std::get_if<const DistanceSource*>(&train))
                {
                    built = detail::make_distance_store(*compiled64, **src_ptr, shape, true);
                }
                else
                {
                    built = detail::promote_store_to_double(
                        *compiled64, *std::get<const CheckedDistanceStore<Storage>*>(train)
                    );
                }
                if (!built.has_value())
                {
                    return std::unexpected(std::move(built).error());
                }
                store64 = std::move(*built);
                return &*store64;
            };

            std::vector<double> alpha64(n, 0.0);
            bool solved = false;
            const bool ran_fast_path = cfg.optimize && outcome.has_unshifted_opt_factor;
            GprError last_chol_err = GprError::cholesky_failed(n, CholeskyStage::Fit);

            if (ran_fast_path)
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    alpha64[i] = static_cast<double>(buffers.core.rhs[i]);
                }
                std::vector<Storage>{}.swap(buffers.core.rhs);
                std::vector<Storage>{}.swap(buffers.core.exp_buf);
                buffers.core.nested = NestedBuffers<Storage>{};
                if (!cfg.retain_distances && std::holds_alternative<const DistanceSource*>(train))
                {
                    local_store.reset();
                    active_store = nullptr;
                }

                auto s64 = ensure_store64();
                if (!s64.has_value())
                {
                    return std::unexpected(std::move(s64).error());
                }
                const double diag_offset = payload.likelihood.noise_variance();
                DistanceRefineSystem sys(
                    DistanceRefineAdapter(*compiled64, **s64, x64, n), y_f64, buffers.core.k_matrix, diag_offset
                );
                auto summary = detail::refine_reevaluate_stationary(sys, alpha64);
                if (summary.has_value())
                {
                    if (sys.used_f64_fallback())
                    {
                        auto mll = sys.fallback_logdet().has_value()
                            ? detail::compute_mll_from_logdet_and_alpha(*sys.fallback_logdet(), y_f64, alpha64)
                            : detail::compute_mll_from_factor_and_alpha(buffers.core.k_ref(), y_f64, alpha64);
                        if (!mll.has_value())
                        {
                            return std::unexpected(std::move(mll).error());
                        }
                        outcome.final_mll = *mll;
                        payload.l_factor_f64.owned = sys.take_fallback_l_f64();
                    }
                    payload.refinement_summary = *summary;
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        payload.alpha[i] = alpha64[i];
                    }
                    solved = true;
                }
                else if (summary.error().code() != GprErrorCode::CholeskyFailed)
                {
                    return std::unexpected(std::move(summary).error());
                }
                else
                {
                    last_chol_err = std::move(summary).error();
                }
            }
            else
            {
                std::vector<Storage>{}.swap(buffers.core.rhs);
            }

            if (!solved)
            {
                auto rfp_len = checked_rfp_size(n);
                if (!rfp_len.has_value())
                {
                    return std::unexpected(std::move(rfp_len).error());
                }
                if (!ran_fast_path)
                {
                    if (active_store == nullptr)
                    {
                        const auto* src_ptr = std::get_if<const DistanceSource*>(&train);
                        auto rebuilt = detail::make_distance_store(compiled, **src_ptr, shape, true);
                        if (!rebuilt.has_value())
                        {
                            return std::unexpected(std::move(rebuilt).error());
                        }
                        local_store = std::move(*rebuilt);
                        active_store = &*local_store;
                    }
                    if (buffers.core.k_matrix.size() < *rfp_len)
                    {
                        buffers.core.k_matrix.assign(*rfp_len, 0.0F);
                    }
                    if (buffers.core.exp_buf.size() < *rfp_len)
                    {
                        buffers.core.exp_buf.assign(*rfp_len, 0.0F);
                    }
                    if (buffers.core.nested.rfp_depth() < compiled.nested_depth()
                        || buffers.core.nested.rfp_stride() < *rfp_len)
                    {
                        buffers.core.nested.resize_rfp(compiled.nested_depth(), n);
                    }
                    if (auto ap = compiled.apply(
                            *active_store, x_ref, buffers.core.k_mut(), buffers.core.exp_mut(), buffers.core.nested
                        );
                        !ap.has_value())
                    {
                        return std::unexpected(std::move(ap).error());
                    }
                    const double diag_offset = payload.likelihood.noise_variance();
                    if (auto dg = linalg::rfp::rfp_add_to_diag(buffers.core.k_mut(), static_cast<float>(diag_offset));
                        !dg.has_value())
                    {
                        return std::unexpected(std::move(dg).error());
                    }

                    auto chol_try = linalg::rfp::rfp_try_cholesky_in_place(buffers.core.k_mut());
                    if (!chol_try.has_value())
                    {
                        return std::unexpected(std::move(chol_try).error());
                    }

                    // Release float evaluation scratch and unretained local table before building/using double store.
                    std::vector<Storage>{}.swap(buffers.core.exp_buf);
                    buffers.core.nested = NestedBuffers<Storage>{};
                    if (!cfg.retain_distances && std::holds_alternative<const DistanceSource*>(train))
                    {
                        local_store.reset();
                        active_store = nullptr;
                    }

                    auto s64 = ensure_store64();
                    if (!s64.has_value())
                    {
                        return std::unexpected(std::move(s64).error());
                    }

                    DistanceRefineSystem sys(
                        DistanceRefineAdapter(*compiled64, **s64, x64, n), y_f64, buffers.core.k_matrix, diag_offset
                    );

                    auto fin = detail::finish_mixed_refine_after_try_chol(
                        *chol_try, buffers.core.k_ref(), y_f64, sys, alpha64, payload.l_factor_f64.owned,
                        payload.refinement_summary, outcome.final_mll
                    );
                    if (fin.has_value())
                    {
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            payload.alpha[i] = alpha64[i];
                        }
                        solved = true;
                    }
                    else
                    {
                        if (fin.error().code() != GprErrorCode::CholeskyFailed)
                        {
                            return std::unexpected(std::move(fin).error());
                        }
                        last_chol_err = GprError::cholesky_failed(n, CholeskyStage::Fit);
                    }
                }
                if (!solved)
                {
                    return std::unexpected(std::move(last_chol_err));
                }
            }
            if (!cfg.optimize)
            {
                outcome.opt_res.value = outcome.final_mll;
            }
            payload.compiled64 = std::move(compiled64);
            if constexpr (with_points)
            {
                payload.x_train_f64 = std::move(x_f64);
            }
            return {};
        }
    }  // namespace

    /// @brief Trains a supplied-distance Gaussian process model and builds its fitted payload.
    /// @return Fitted payload, or GprError.
    template <DistanceModeConcept C>
    std::expected<detail::DistanceFittedPayload<C>, GprError> detail::train_distance_payload(
        const DistanceTrainConfig<C>& cfg,
        DistanceTableRef<float> train,
        std::optional<PointMatrixRef> x,
        TargetSpanRef y,
        std::expected<optimizer::OptimizerResult, GprError> (*optimize_cb)(
            void*, optimizer::Objective&, std::span<const double>
        ),
        void* optimize_ctx
    )
    {
        using Storage = float;
        constexpr bool with_points = std::same_as<C, WithPoints>;

        auto prepared = prepare_distance_train_inputs<C>(cfg, train, x, y);
        if (!prepared.has_value())
        {
            return std::unexpected(std::move(prepared).error());
        }

        DistanceFittedPayload<C> payload{
            .kernel = cfg.kernel,
            .likelihood = cfg.likelihood,
            .compiled = nullptr,
            .compiled64 = nullptr,
            .store = nullptr,
            .input_transform = nullptr,
            .target_transform = nullptr,
            .x_raw = {},
            .y_raw = std::move(prepared->y_raw_f64),
            .x_train = {},
            .x_train_f64 = {},
            .y_transformed = {},
            .l_factor = {},
            .l_factor_f64 = {},
            .alpha = {},
            .n_train = prepared->n,
            .n_features = prepared->d,
            .neg_log_marginal_likelihood = 0.0,
            .optimizer_result = {},
            .refinement_summary = std::nullopt,
        };

        std::vector<double> y_f64;
        std::vector<Storage> y_storage;
        if (auto ft = fit_distance_transforms<C>(cfg, prepared->x_f64, payload, y_f64, y_storage); !ft.has_value())
        {
            return std::unexpected(std::move(ft).error());
        }

        auto buffers = FitBuffers::create(prepared->n, false);
        if (!buffers.has_value())
        {
            return std::unexpected(std::move(buffers).error());
        }
        std::optional<MatrixRef<Storage>> x_ref;
        if constexpr (with_points)
        {
            x_ref = MatrixRef<Storage>(payload.x_train.data(), prepared->n, prepared->d, prepared->n);
        }

        const CheckedDistanceStore<Storage>* active_store = prepared->local_store.has_value()
            ? &*prepared->local_store
            : std::get<const CheckedDistanceStore<Storage>*>(train);
        auto outcome = optimize_distance_hyperparameters<C>(
            cfg, *prepared->compiled, *active_store, x_ref, y_storage, *buffers, payload, optimize_cb,
            optimize_ctx
        );
        if (!outcome.has_value())
        {
            return std::unexpected(std::move(outcome).error());
        }

        if (auto rf = refine_and_finalize_distance_factor<C>(
                cfg, train, prepared->shape, *prepared->compiled, prepared->local_store, active_store, x_ref,
                prepared->x_f64, y_f64, y_storage, *buffers, *outcome, payload
            );
            !rf.has_value())
        {
            return std::unexpected(std::move(rf).error());
        }

        payload.neg_log_marginal_likelihood = outcome->final_mll;
        payload.optimizer_result = std::move(outcome->opt_res);
        payload.l_factor.owned = std::move(buffers->core.k_matrix);
        payload.compiled = std::move(prepared->compiled);
        if (cfg.retain_distances)
        {
            if (prepared->local_store.has_value())
            {
                payload.store =
                    std::make_shared<const CheckedDistanceStore<Storage>>(std::move(*prepared->local_store));
            }
            else
            {
                payload.store = detail::share_distance_store(*std::get<const CheckedDistanceStore<Storage>*>(train));
            }
        }
        return payload;
    }

    template std::expected<detail::DistanceFittedPayload<DistanceOnly>, GprError>
        detail::train_distance_payload<DistanceOnly>(
            const DistanceTrainConfig<DistanceOnly>&,
            DistanceTableRef<float>,
            std::optional<PointMatrixRef>,
            TargetSpanRef,
            std::expected<optimizer::OptimizerResult, GprError> (*)(
                void*, optimizer::Objective&, std::span<const double>
            ),
            void*
        );


    template std::expected<detail::DistanceFittedPayload<WithPoints>, GprError>
        detail::train_distance_payload<WithPoints>(
            const DistanceTrainConfig<WithPoints>&,
            DistanceTableRef<float>,
            std::optional<PointMatrixRef>,
            TargetSpanRef,
            std::expected<optimizer::OptimizerResult, GprError> (*)(
                void*, optimizer::Objective&, std::span<const double>
            ),
            void*
        );


    template <DistanceModeConcept C>
    std::expected<FitMemoryEstimate, GprError> detail::estimate_distance_memory(
        const DistanceEstimateConfig<C>& cfg, std::size_t n_samples, std::size_t n_features
    )
    {
        constexpr bool with_points = std::same_as<C, WithPoints>;
        if (n_samples == 0U || (with_points && n_features == 0U))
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
        std::size_t nd = 0U;
        if constexpr (with_points)
        {
            auto nd_res = checked_mul(n_samples, n_features);
            if (!nd_res.has_value())
            {
                return std::unexpected(std::move(nd_res).error());
            }
            nd = *nd_res;
        }
        const std::size_t rfp_len = *rfp_res;

        using Storage = float;
        using Refine = double;
        constexpr std::size_t s_bytes = sizeof(Storage);
        constexpr std::size_t rf_bytes = sizeof(Refine);
        constexpr std::size_t f64_bytes = sizeof(double);

        const auto compiled = cfg.kernel.template compile<Storage>();
        const std::size_t nk = compiled.num_params();
        auto np_res = checked_add(nk, 1U);
        if (!np_res.has_value())
        {
            return std::unexpected(std::move(np_res).error());
        }
        const std::size_t np = *np_res;

        // Packed distance table element count across all scalar and ARD slots.
        std::size_t packed_dist_elems = 0U;
        for (const auto& slot : cfg.kernel.slots())
        {
            const std::size_t mult = slot.ard_dims.value_or(1U);
            auto slot_elems = checked_mul(mult, rfp_len);
            if (!slot_elems.has_value())
            {
                return std::unexpected(std::move(slot_elems).error());
            }
            auto sum_elems = checked_add(packed_dist_elems, *slot_elems);
            if (!sum_elems.has_value())
            {
                return std::unexpected(std::move(sum_elems).error());
            }
            packed_dist_elems = *sum_elems;
        }
        auto store_s_res = checked_mul(packed_dist_elems, s_bytes);
        if (!store_s_res.has_value())
        {
            return std::unexpected(std::move(store_s_res).error());
        }
        const std::size_t local_store_bytes = cfg.retain_distances ? *store_s_res : 0U;

        // 1. Training data copies: y_raw, y_f64, y_storage, y_transformed, alpha (+ x_f64, x_raw, x_train).
        auto x_copy_res = checked_mul(nd, (2U * f64_bytes) + s_bytes);
        auto y_copy_res = checked_mul(n_samples, (2U * f64_bytes) + s_bytes + (2U * rf_bytes));
        if (!x_copy_res.has_value() || !y_copy_res.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto td_res = checked_add(*x_copy_res, *y_copy_res);
        if (!td_res.has_value())
        {
            return std::unexpected(std::move(td_res).error());
        }
        const std::size_t training_data_bytes = *td_res;

        const std::size_t nested_depth = compiled.nested_depth();
        const bool need_scratch_b = cfg.optimize && cfg.use_change_indices;
        const std::size_t leaf_cache_bufs =
            need_scratch_b ? (detail::distance_num_leaves(compiled) + detail::distance_ard_leaf_count(compiled)) : 0U;
        auto store64_res = checked_mul(packed_dist_elems, f64_bytes);
        if (!store64_res.has_value())
        {
            return std::unexpected(std::move(store64_res).error());
        }
        auto dc_sum = checked_add(local_store_bytes, *store64_res);
        if (!dc_sum.has_value())
        {
            return std::unexpected(std::move(dc_sum).error());
        }
        const std::size_t distance_cache_bytes = *dc_sum;
        const std::size_t retained_td = training_data_bytes - (n_samples * s_bytes);
        auto refine_live_base = checked_add(retained_td, distance_cache_bytes);
        if (!refine_live_base.has_value())
        {
            return std::unexpected(std::move(refine_live_base).error());
        }
        const auto compiled64 = cfg.kernel.template compile<double>();
        const std::size_t nested_depth64 = compiled64.nested_depth();
        return detail::finalize_fit_memory_estimate(detail::FitMemoryCommonInputs{
            .n_samples = n_samples,
            .nd = nd,
            .rfp_len = rfp_len,
            .np = np,
            .nested_depth = nested_depth,
            .nested_depth64 = nested_depth64,
            .rfp_buf_count = 2U + nested_depth + (need_scratch_b ? 1U : 0U),
            .leaf_cache_bufs = leaf_cache_bufs,
            .training_data_bytes = training_data_bytes,
            .train_phase_distance_bytes = local_store_bytes,
            .reported_distance_cache_bytes = distance_cache_bytes,
            .refine_live_base_bytes = *refine_live_base,
            .panel_count = 3U + nested_depth64,
            .ir_vec_f64_count = 11U,
            .fitted_extra_bytes = local_store_bytes,
        });
    }

    template std::expected<FitMemoryEstimate, GprError> detail::
        estimate_distance_memory<DistanceOnly>(
            const DistanceEstimateConfig<DistanceOnly>&, std::size_t, std::size_t
        );
    template std::expected<FitMemoryEstimate, GprError> detail::
        estimate_distance_memory<WithPoints>(
            const DistanceEstimateConfig<WithPoints>&, std::size_t, std::size_t
        );

}  // namespace cxxgpr
