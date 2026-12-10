// SPDX-License-Identifier: Apache-2.0
/// @file distance_predict.cpp
/// @brief Prediction, LOO-CV, and persistence assembly for Gaussian processes on caller-supplied distances.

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

        /// @brief Shapes of the tables of a query whose structure, lengths and dimensions were checked.
        struct QueryShapes
        {
            /// @brief Shape of the cross tables (n_train x m).
            detail::DistanceTableShape cross;
            /// @brief Shape of the query-to-query tables (m x m), when the call takes them.
            detail::DistanceTableShape query;
        };

        /// @brief Runs the shape phases of query validation without reading any table value or coordinate.
        /// @details Order: EmptyInput for missing or empty query points (WithPoints); the structure of the cross
        /// tables and then of the query-to-query tables; LengthMismatch for cross rows against the training size,
        /// for query point rows and for the query-to-query order against the query count; DimensionMismatch for ARD
        /// table counts and for the query point columns against the training features.
        /// @tparam C Distance mode.
        /// @param[in] payload Fitted state.
        /// @param[in] cross Cross tables (n_train x m).
        /// @param[in] query Query-to-query tables (m x m), or nullptr for a call that does not take them.
        /// @param[in] xq Optional query coordinates (WithPoints).
        /// @return Table shapes, or the first violated GprError.
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<QueryShapes, GprError> check_query_shapes(
            const detail::DistanceFittedPayload<C>& payload,
            detail::DistanceTableRef<float> cross,
            std::optional<detail::DistanceTableRef<float>> query,
            std::optional<detail::PointMatrixRef> xq
        )
        {
            using Storage = float;
            std::size_t xq_rows = 0U;
            std::size_t xq_cols = 0U;
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (!xq.has_value())
                {
                    return std::unexpected(GprError::empty_input());
                }
                const bool empty_xq = std::visit(
                    [&xq_rows, &xq_cols](auto mat) noexcept
                {
                    xq_rows = mat.rows();
                    xq_cols = mat.cols();
                    return mat.is_empty() || mat.data() == nullptr;
                }, *xq
                );
                if (empty_xq)
                {
                    return std::unexpected(GprError::empty_input());
                }
            }
            auto check_table_struct = [&payload](
                                          detail::DistanceTableRef<Storage> tbl, bool is_square
                                      ) -> std::expected<detail::DistanceTableShape, GprError>
            {
                return std::visit(
                    [&payload, is_square](auto ptr) -> std::expected<detail::DistanceTableShape, GprError>
                {
                    using PtrT = std::decay_t<decltype(ptr)>;
                    if constexpr (std::same_as<PtrT, const DistanceSource*>)
                    {
                        return detail::check_distance_structure(*payload.compiled, *ptr, is_square);
                    }
                    else
                    {
                        return detail::validate_store_for_kernel(*payload.compiled, *ptr, is_square);
                    }
                }, tbl
                );
            };
            auto cross_shape = check_table_struct(cross, false);
            if (!cross_shape.has_value())
            {
                return std::unexpected(std::move(cross_shape).error());
            }
            QueryShapes shapes{.cross = *cross_shape, .query = {}};
            if (query.has_value())
            {
                auto query_shape = check_table_struct(*query, true);
                if (!query_shape.has_value())
                {
                    return std::unexpected(std::move(query_shape).error());
                }
                shapes.query = *query_shape;
            }
            if (shapes.cross.rows != payload.n_train)
            {
                return std::unexpected(GprError::length_mismatch("cross tables must have one row per training point"));
            }
            const std::size_t m = shapes.cross.cols;
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (xq_rows != m)
                {
                    return std::unexpected(GprError::length_mismatch("query coordinate rows must match the tables"));
                }
            }
            if (query.has_value() && shapes.query.rows != m)
            {
                return std::unexpected(GprError::length_mismatch("query tables must match the cross tables"));
            }
            if (const auto* cross_src = std::get_if<const DistanceSource*>(&cross))
            {
                if (auto counts = detail::check_distance_ard_counts(*payload.compiled, **cross_src);
                    !counts.has_value())
                {
                    return std::unexpected(std::move(counts).error());
                }
            }
            if (query.has_value())
            {
                if (const auto* query_src = std::get_if<const DistanceSource*>(&*query))
                {
                    if (auto counts = detail::check_distance_ard_counts(*payload.compiled, **query_src);
                        !counts.has_value())
                    {
                        return std::unexpected(std::move(counts).error());
                    }
                }
            }
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (xq_cols != payload.n_features)
                {
                    return std::unexpected(GprError::dimension_mismatch(xq_cols, payload.n_features));
                }
            }
            return shapes;
        }

        /// @brief Checks the finiteness of the query coordinates and stages them, transformed, in the scratch.
        /// @details Called after check_query_shapes(); reuses the grow-only coordinate buffers of @p scratch.
        /// @tparam C Distance mode.
        /// @param[in] payload Fitted state.
        /// @param[in,out] scratch Query buffers receiving the staged coordinates.
        /// @param[in] xq Query coordinates (required for WithPoints).
        /// @param[in] m Number of query points defined by the cross tables.
        /// @return Staged coordinates (std::nullopt for DistanceOnly), or GprError.
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<std::optional<MatrixRef<float>>, GprError> stage_queries(
            const detail::DistanceFittedPayload<C>& payload,
            detail::DistanceQueryScratch<float>& scratch,
            std::optional<detail::PointMatrixRef> xq,
            std::size_t m
        )
        {
            using Storage = float;
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (!xq.has_value())
                {
                    return std::unexpected(GprError::empty_input());
                }
                if (auto cp = detail::copy_distance_points(*xq, scratch.xq_double); !cp.has_value())
                {
                    return std::unexpected(std::move(cp).error());
                }
                if (auto ap = payload.input_transform->apply(scratch.xq_double, m, payload.n_features); !ap.has_value())
                {
                    return std::unexpected(std::move(ap).error());
                }
                scratch.xq.resize(scratch.xq_double.size());
                for (std::size_t i = 0; i < scratch.xq_double.size(); ++i)
                {
                    scratch.xq[i] = static_cast<float>(scratch.xq_double[i]);
                }
                return std::optional<MatrixRef<float>>(
                    MatrixRef<float>(scratch.xq.data(), m, payload.n_features, m)
                );
            }
            else
            {
                (void)payload;
                (void)scratch;
                (void)xq;
                (void)m;
                return std::optional<MatrixRef<Storage>>{};
            }
        }

        /// @brief Applies the inverse target transform to a mean vector through the double staging buffer.
        /// @tparam Refine Output scalar type.
        /// @param[in] tf Fitted target transform.
        /// @param[in,out] values Values transformed in place.
        /// @param[in,out] tmp Double staging buffer.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> inverse_mean(
            const transform::FittedTargetTransform& tf, std::span<double> values, std::vector<double>& tmp
        )
        {
            (void)tmp;
            return tf.inverse_transform_mean(values);
        }

        /// @brief Applies the inverse target transform to variances in place.
        /// @param[in] tf Fitted target transform.
        /// @param[in,out] values Variances transformed in place.
        /// @param[in,out] tmp Unused staging buffer retained for caller symmetry.
        /// @return Empty expected on success, or GprError.
        [[nodiscard]] std::expected<void, GprError> inverse_variance(
            const transform::FittedTargetTransform& tf, std::span<double> values, std::vector<double>& tmp
        )
        {
            (void)tmp;
            return tf.inverse_transform_variance(values);
        }

        /// @brief Builds or promotes the double-precision cross distance store into `scratch.cross_store64`.
        /// @tparam Storage Caller storage scalar type (`double` or `float`).
        /// @param[in] compiled64 Double-precision compiled distance kernel.
        /// @param[in] cross Caller cross distance table source or pre-validated store.
        /// @param[in] cross_shape Matrix shape `(n_train, m_query)` of the cross supply.
        /// @param[in,out] scratch Reusable query scratch buffers holding `cross_store64`.
        /// @return Pointer to active `CheckedDistanceStore<double>` on success, or `GprError`.
        template <typename Storage>
        [[nodiscard]] std::expected<const CheckedDistanceStore<double>*, GprError> build_cross_store64(
            const CompiledDistanceKernel<double>& compiled64,
            detail::DistanceTableRef<Storage> cross,
            detail::DistanceTableShape cross_shape,
            detail::DistanceQueryScratch<Storage>& scratch
        )
        {
            if (const auto* src_ptr = std::get_if<const DistanceSource*>(&cross))
            {
                return detail::fill_distance_store(
                    compiled64, **src_ptr, cross_shape, false, scratch.cross_store64
                );
            }
            return detail::promote_cross_store_into_double(
                compiled64, *std::get<const CheckedDistanceStore<float>*>(cross), scratch.cross_store64
            );
        }

        /// @brief Validates the cross table values, computes K(X, X*), the posterior mean and V = L^-1 K(X, X*).
        /// @details Called after check_query_shapes() and stage_queries(). The cross store and the dense buffers
        /// of @p scratch grow monotonically; only the active n x m views are passed to the size-checked routines.
        /// @tparam C Distance mode.
        /// @param[in] payload Fitted state.
        /// @param[in,out] scratch Query buffers; k_star holds V on success.
        /// @param[in] cross Rectangular n x m tables or pre-validated cross store.
        /// @param[in] cross_shape Shape returned by check_query_shapes().
        /// @param[in] xq_staged Staged query coordinates (WithPoints).
        /// @param[out] mean_t Posterior mean on the transformed scale, length m.
        /// @return Empty expected, or GprError.
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> cross_and_solve(
            const detail::DistanceFittedPayload<C>& payload,
            detail::DistanceQueryScratch<float>& scratch,
            detail::DistanceTableRef<float> cross,
            detail::DistanceTableShape cross_shape,
            std::optional<MatrixRef<float>> xq_staged,
            std::vector<double>& mean_t
        )
        {
            using Storage = float;
            using Refine = double;
            const std::size_t n = payload.n_train;
            const std::size_t m = cross_shape.cols;

            const CheckedDistanceStore<Storage>* active_cross = nullptr;
            if (const auto* src_ptr = std::get_if<const DistanceSource*>(&cross))
            {
                auto cross_store = detail::fill_distance_store(
                    *payload.compiled, **src_ptr, cross_shape, false, scratch.cross_store
                );
                if (!cross_store.has_value())
                {
                    return std::unexpected(std::move(cross_store).error());
                }
                active_cross = *cross_store;
            }
            else
            {
                active_cross = std::get<const CheckedDistanceStore<Storage>*>(cross);
            }
            auto nm = checked_mul(n, m);
            if (!nm.has_value())
            {
                return std::unexpected(std::move(nm).error());
            }
            if (scratch.k_star.size() < *nm)
            {
                scratch.k_star.resize(*nm);
            }
            if (scratch.scratch.size() < *nm)
            {
                scratch.scratch.resize(*nm);
            }
            if (scratch.nested.depth() < payload.compiled->nested_depth() || scratch.nested.rows() < n
                || scratch.nested.cols() < m)
            {
                scratch.nested.resize(
                    std::max(scratch.nested.depth(), payload.compiled->nested_depth()),
                    std::max(scratch.nested.rows(), n), std::max(scratch.nested.cols(), m)
                );
            }
            std::optional<MatrixRef<Storage>> x_train;
            if constexpr (std::same_as<C, WithPoints>)
            {
                x_train = MatrixRef<Storage>(payload.x_train.data(), n, payload.n_features, n);
            }
            MatrixMut<Storage> k_star(scratch.k_star.data(), n, m, n);
            MatrixMut<Storage> k_scratch(scratch.scratch.data(), n, m, n);
            if (auto ap =
                    payload.compiled->apply_cross(*active_cross, x_train, xq_staged, k_star, k_scratch, scratch.nested);
                !ap.has_value())
            {
                return std::unexpected(std::move(ap).error());
            }

            // Mean on the transformed scale: K*^T alpha in double precision (width-32 blocked K*).
            mean_t.resize(m);
            {
                if (payload.compiled64)
                {
                    auto active_cross64_res =
                        build_cross_store64<Storage>(*payload.compiled64, cross, cross_shape, scratch);
                    if (!active_cross64_res.has_value())
                    {
                        return std::unexpected(std::move(active_cross64_res).error());
                    }
                    const CheckedDistanceStore<double>* active_cross64 = *active_cross64_res;

                    std::optional<MatrixRef<double>> x_train64;
                    const std::size_t d_feat = payload.n_features;
                    if constexpr (std::same_as<C, WithPoints>)
                    {
                        x_train64 = MatrixRef<double>(payload.x_train_f64.data(), n, d_feat, n);
                    }
                    const std::size_t block_cols = std::min(m, refinement_column_block);
                    if (scratch.k_block64.size() < n * block_cols)
                    {
                        scratch.k_block64.resize(n * block_cols);
                    }
                    if (scratch.scratch_block64.size() < n * block_cols)
                    {
                        scratch.scratch_block64.resize(n * block_cols);
                    }
                    const std::size_t need_depth64 = payload.compiled64->nested_depth();
                    if (scratch.nested64.depth() < need_depth64 || scratch.nested64.rows() < n
                        || scratch.nested64.cols() < block_cols)
                    {
                        scratch.nested64.resize(
                            std::max(scratch.nested64.depth(), need_depth64), std::max(scratch.nested64.rows(), n),
                            std::max(scratch.nested64.cols(), block_cols)
                        );
                    }
                    if constexpr (std::same_as<C, WithPoints>)
                    {
                        if (scratch.xq_block64.size() < block_cols * d_feat)
                        {
                            scratch.xq_block64.resize(block_cols * d_feat);
                        }
                    }

                    for (std::size_t col_begin = 0U; col_begin < m; col_begin += block_cols)
                    {
                        const std::size_t cols_cur = std::min(block_cols, m - col_begin);
                        std::optional<MatrixRef<double>> xq_block_f64;
                        if constexpr (std::same_as<C, WithPoints>)
                        {
                            for (std::size_t feat = 0U; feat < d_feat; ++feat)
                            {
                                for (std::size_t c = 0U; c < cols_cur; ++c)
                                {
                                    scratch.xq_block64[(feat * cols_cur) + c] =
                                        scratch.xq_double[(feat * m) + col_begin + c];
                                }
                            }
                            xq_block_f64 = MatrixRef<double>(scratch.xq_block64.data(), cols_cur, d_feat, cols_cur);
                        }
                        MatrixMut<double> kb64(scratch.k_block64.data(), n, cols_cur, n);
                        MatrixMut<double> sb64(scratch.scratch_block64.data(), n, cols_cur, n);
                        if (auto ap64 = detail::distance_apply_cross_col_block<double>(
                                *payload.compiled64, *active_cross64, x_train64, xq_block_f64, col_begin,
                                col_begin + cols_cur, kb64, sb64, scratch.nested64
                            );
                            !ap64.has_value())
                        {
                            return std::unexpected(std::move(ap64).error());
                        }
                        const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * cols_cur) >= 65536U)
#endif
                        for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
                        {
                            const auto c = static_cast<std::size_t>(c_s);
                            const double* k_col = scratch.k_block64.data() + (c * n);
                            mean_t[col_begin + c] = detail::dot_accum<double>(k_col, payload.alpha.data(), n);
                        }
                    }
                }
                else
                {
                    const auto m_signed = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * m) >= 65536U)
#endif
                    for (std::ptrdiff_t col = 0; col < m_signed; ++col)
                    {
                        const Storage* k_col = scratch.k_star.data() + (static_cast<std::size_t>(col) * n);
                        mean_t[static_cast<std::size_t>(col)] =
                            detail::dot_accum<Refine>(k_col, payload.alpha.data(), n);
                    }
                }
            }

            const RfpRef<Storage> l_ref(payload.l_factor.data(), n);
            if (auto sv = linalg::rfp::rfp_solve_lower_in_place(
                    l_ref, k_star, linalg::detail::FactorValidation::AlreadyValidated
                );
                !sv.has_value())
            {
                return std::unexpected(std::move(sv).error());
            }
            return {};
        }

        /// @brief Computes exact double prediction using retained L_f64 RFP without building float cross stores.
        /// @tparam C Distance mode (`DistanceOnly` or `WithPoints`).
        /// @param[in] payload Fitted distance model payload carrying retained `l_factor_f64`.
        /// @param[in,out] scratch Query scratch buffers reused across calls.
        /// @param[in] cross Cross distance source or pre-validated store.
        /// @param[in] cross_shape Matrix shape `(n_train, m_query)` of the cross supply.
        /// @param[in] options Optional prediction variance controls.
        /// @param[out] out Destination prediction struct populated on the original target scale.
        /// @return Empty expected on success, or `GprError` on failure.
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> predict_distance_f64_fallback_into(
            const detail::DistanceFittedPayload<C>& payload,
            detail::DistanceQueryScratch<float>& scratch,
            detail::DistanceTableRef<float> cross,
            detail::DistanceTableShape cross_shape,
            const PredictOptions& options,
            Prediction<double>& out
        )
        {
            using Storage = float;
            const std::size_t n = payload.n_train;
            const std::size_t m = cross_shape.cols;
            const std::size_t d_feat = payload.n_features;

            auto active_cross64_res = build_cross_store64<Storage>(*payload.compiled64, cross, cross_shape, scratch);
            if (!active_cross64_res.has_value())
            {
                return std::unexpected(std::move(active_cross64_res).error());
            }
            const CheckedDistanceStore<double>& active_cross64 = **active_cross64_res;

            std::optional<MatrixRef<double>> x_train64;
            std::optional<MatrixRef<double>> xq_f64;
            if constexpr (std::same_as<C, WithPoints>)
            {
                x_train64 = MatrixRef<double>(payload.x_train_f64.data(), n, d_feat, n);
                xq_f64 = MatrixRef<double>(scratch.xq_double.data(), m, d_feat, m);
            }

            const std::size_t block_cols = std::min(m, refinement_column_block);
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (scratch.xq_block64.size() < block_cols * d_feat)
                {
                    scratch.xq_block64.resize(block_cols * d_feat);
                }
            }
            if (scratch.k_ss64.size() < m)
            {
                scratch.k_ss64.resize(m);
            }
            if (auto diag = detail::fill_distance_diag<double>(
                    *payload.compiled64, m, xq_f64, std::span<double>(scratch.k_ss64.data(), m), scratch.diag_scratch64
                );
                !diag.has_value())
            {
                return diag;
            }

            const RfpRef<double> l_f64_ref(payload.l_factor_f64.view().data(), n);
            if (auto res = detail::run_f64_fallback_predict_blocks(
                    n, m, block_cols, payload.compiled64->nested_depth(), l_f64_ref, payload.alpha,
                    std::span<const double>(scratch.k_ss64.data(), m), payload.likelihood, options,
                    scratch.k_block64, scratch.scratch_block64, scratch.nested64, out,
                    [&](std::size_t col_begin, std::size_t cols_cur, MatrixMut<double> kb64, MatrixMut<double> sb64)
                    {
                        std::optional<MatrixRef<double>> xq_block_f64;
                        if constexpr (std::same_as<C, WithPoints>)
                        {
                            for (std::size_t feat = 0U; feat < d_feat; ++feat)
                            {
                                for (std::size_t c = 0U; c < cols_cur; ++c)
                                {
                                    scratch.xq_block64[(feat * cols_cur) + c] =
                                        scratch.xq_double[(feat * m) + col_begin + c];
                                }
                            }
                            xq_block_f64 = MatrixRef<double>(scratch.xq_block64.data(), cols_cur, d_feat, cols_cur);
                        }
                        return detail::distance_apply_cross_col_block<double>(
                            *payload.compiled64, active_cross64, x_train64, xq_block_f64, col_begin,
                            col_begin + cols_cur, kb64, sb64, scratch.nested64
                        );
                    }
                );
                !res.has_value())
            {
                return res;
            }
            if (auto r = inverse_mean(*payload.target_transform, std::span<double>(out.mean), scratch.mean_tmp);
                !r.has_value())
            {
                return r;
            }
            return inverse_variance(
                *payload.target_transform, std::span<double>(out.variance), scratch.var_tmp
            );
        }

        /// @brief Computes exact double posterior covariance using retained L_f64 RFP without target inverse scaling.
        /// @tparam C Distance mode (`DistanceOnly` or `WithPoints`).
        /// @param[in] payload Fitted distance model payload carrying retained `l_factor_f64`.
        /// @param[in,out] scratch Query scratch buffers reused across calls.
        /// @param[in] cross Cross distance source or pre-validated store.
        /// @param[in] query Query-to-query distance source or pre-validated store.
        /// @param[in] shapes Validated query shapes.
        /// @param[in] options Optional prediction controls.
        /// @return Posterior covariance in transformed target units, or `GprError`.
    }  // namespace

    template <DistanceModeConcept C>
    std::expected<void, GprError> detail::predict_distance_into(
        const DistanceFittedPayload<C>& payload,
        DistanceQueryScratch<float>& scratch,
        DistanceTableRef<float> cross,
        std::optional<PointMatrixRef> xq,
        const PredictOptions& options,
        Prediction<double>& out
    )
    {
        using Storage = float;
        using Refine = double;
        const std::size_t n = payload.n_train;

        // Shapes of every input first, then the coordinates, then the table values (see check_query_shapes()).
        auto shapes = check_query_shapes<C>(payload, cross, std::nullopt, xq);
        if (!shapes.has_value())
        {
            return std::unexpected(std::move(shapes).error());
        }
        const std::size_t m = shapes->cross.cols;
        auto xq_staged = stage_queries<C>(payload, scratch, xq, m);
        if (!xq_staged.has_value())
        {
            return std::unexpected(std::move(xq_staged).error());
        }
        if (!payload.l_factor_f64.view().empty() && payload.compiled64)
        {
            return predict_distance_f64_fallback_into<C>(payload, scratch, cross, shapes->cross, options, out);
        }
        if (auto solved = cross_and_solve<C>(payload, scratch, cross, shapes->cross, *xq_staged, out.mean);
            !solved.has_value())
        {
            return solved;
        }

        // Prior variances k(x*, x*) at zero distance, with grow-only scratch.
        if (scratch.k_ss.size() < m)
        {
            scratch.k_ss.resize(m);
        }
        if (auto diag = fill_distance_diag(
                *payload.compiled, m, *xq_staged, std::span<Storage>(scratch.k_ss.data(), m), scratch.diag_scratch
            );
            !diag.has_value())
        {
            return diag;
        }
        out.variance.resize(m);
        out.variance_kind = options.variance_kind;
        const Refine noise = (options.variance_kind == VarianceKind::Observation)
            ? static_cast<Refine>(payload.likelihood.noise_variance())
            : Refine{0};
        const auto m_signed = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * m) >= 65536U)
#endif
        for (std::ptrdiff_t col = 0; col < m_signed; ++col)
        {
            const auto j = static_cast<std::size_t>(col);
            const Storage* v_col = scratch.k_star.data() + (j * n);
            const auto sq = detail::dot_accum<Refine>(v_col, v_col, n);
            // Store the unclamped latent variance; it is checked and clamped below.
            out.variance[j] = static_cast<Refine>(scratch.k_ss[j]) - sq;
        }
        // Reject a non-finite latent variance before clamping: max(0, NaN) and max(0, -Inf) would both silently
        // become 0. Then clamp rounding-induced negatives to 0 and add the observation noise.
        for (std::size_t j = 0; j < m; ++j)
        {
            const Refine latent = out.variance[j];
            if (!std::isfinite(latent))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out.variance[j] = std::max(Refine{0}, latent) + noise;
        }

        if (auto r = inverse_mean(*payload.target_transform, std::span<Refine>(out.mean), scratch.mean_tmp);
            !r.has_value())
        {
            return r;
        }
        return inverse_variance(*payload.target_transform, std::span<Refine>(out.variance), scratch.var_tmp);
    }

    /// @brief Predicts the full posterior covariance at query points from supplied distances.
    /// @tparam C Distance mode.
    /// @param[in] payload Fitted state.
    /// @param[in,out] scratch Reusable query buffers.
    /// @param[in] cross Cross squared distances between training and query points.
    /// @param[in] query Squared distances among the query points.
    /// @param[in] xq Optional query points (with-points mode).
    /// @param[in] options Prediction options.
    /// @return Predictive covariance, or GprError.
    template <DistanceModeConcept C>
    std::expected<Prediction<double>, GprError> detail::loo_distance(
        const DistanceFittedPayload<C>& payload, const PredictOptions& options
    )
    {
        return loo_predict_with_target_transform(
            payload.likelihood, payload.n_train, payload.l_factor_f64.view(), payload.l_factor.view(), payload.alpha,
            payload.y_transformed, options, *payload.target_transform
        );
    }

    /// @brief Assembles the fitted payload of a supplied-distance model from stored parts, without optimizing.
    /// @details Checks the stored factor and weights, validates the distance tables once, applies the fitted
    /// transforms, and derives the marginal likelihood and the trivial optimizer trajectory from the stored parts.
    /// @tparam C Distance mode.
    /// @param[in] kernel Kernel carrying the fitted hyperparameters.
    /// @param[in] likelihood Likelihood carrying the fitted noise variance.
    /// @param[in] kernel_exp Exponential mode of the kernel evaluation.
    /// @param[in] train Square training distance tables bound to the kernel slots.
    /// @param[in] x_raw Raw training coordinates, column-major n x n_features (WithPoints only).
    /// @param[in] n_features Coordinate dimension (0 for DistanceOnly).
    /// @param[in] y_raw Raw training targets.
    /// @param[in] input_transform Fitted coordinate transform (WithPoints only).
    /// @param[in] target_transform Fitted target transform.
    /// @param[in] l_factor Lower Cholesky factor in normal lower RFP storage (rfp_size(n) scalars).
    /// @param[in] alpha Weights in the transformed target space.
    /// @param[in] l_keepalive Owner of a read-only mapping behind l_factor; non-null makes a double factor a view.
    /// @return Fitted payload, or GprError describing the first failing check.
    /// @retval GprErrorCode::PersistFailed When the factor or the weights are not usable.
    /// @retval GprErrorCode::InvalidDistance When the tables are invalid.
    template <DistanceModeConcept C>
    std::expected<detail::DistanceFittedPayload<C>, GprError> detail::assemble_distance_payload(
        const DistanceKernel<C>& kernel,
        const GaussianLikelihood& likelihood,
        const DistanceSource& train,
        std::span<const double> x_raw,
        std::size_t n_features,
        std::span<const double> y_raw,
        const std::shared_ptr<const transform::FittedInputTransform>& input_transform,
        const std::shared_ptr<const transform::FittedTargetTransform>& target_transform,
        std::variant<std::span<const float>, std::span<const double>> l_factor,
        std::span<const double> alpha,
        std::shared_ptr<const void> l_keepalive
    )
    {
        using Storage = float;
        using Refine = double;
        constexpr bool with_points = std::same_as<C, WithPoints>;
        const std::size_t n = y_raw.size();
        if (n == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        auto rfp_len = checked_rfp_size(n);
        if (!rfp_len.has_value())
        {
            return std::unexpected(std::move(rfp_len).error());
        }
        auto tensor_error = [](std::string_view message)
        {
            return GprError::persist_failed(PersistErrorKind::Tensor, std::string(message));
        };
        if (alpha.size() != n)
        {
            return std::unexpected(tensor_error("factor tensor has the wrong size"));
        }
        bool holds_f64_factor = false;
        double log_det_half = 0.0;
        if (auto l_err = std::visit(
                [&](auto l_span) -> std::expected<void, GprError>
        {
            using Elem = decltype(l_span)::value_type;
            if (l_span.size() != *rfp_len)
            {
                return std::unexpected(tensor_error("factor tensor has the wrong size"));
            }
            const RfpRef<Elem> l_rfp(l_span.data(), n);
            for (const Elem val : l_span)
            {
                if (!std::isfinite(val))
                {
                    return std::unexpected(tensor_error("factor contains a non-finite value"));
                }
            }
            for (std::size_t j = 0; j < n; ++j)
            {
                const Elem diag = l_rfp(j, j);
                if (!std::isfinite(diag) || diag <= Elem{0})
                {
                    return std::unexpected(tensor_error("factor diagonal must be finite and positive"));
                }
                log_det_half += std::log(static_cast<double>(diag));
            }
            holds_f64_factor = std::same_as<Elem, double>;
            return {};
        }, l_factor
            );
            !l_err.has_value())
        {
            return std::unexpected(std::move(l_err).error());
        }
        for (const auto a : alpha)
        {
            if (!std::isfinite(a))
            {
                return std::unexpected(tensor_error("weights contain a non-finite value"));
            }
        }

        auto compiled = std::make_shared<CompiledDistanceKernel<Storage>>(kernel.template compile<Storage>());
        auto store = compiled->prepare_square(train);
        if (!store.has_value())
        {
            return std::unexpected(std::move(store).error());
        }
        if (store->rows() != n)
        {
            return std::unexpected(GprError::length_mismatch("target length must match training table order"));
        }

        DistanceFittedPayload<C> payload{
            .kernel = kernel,
            .likelihood = likelihood,
            .compiled = nullptr,
            .compiled64 = nullptr,
            .store = nullptr,
            .input_transform = nullptr,
            .target_transform = target_transform,
            .x_raw = {},
            .y_raw = std::vector<double>(y_raw.begin(), y_raw.end()),
            .x_train = {},
            .x_train_f64 = {},
            .y_transformed = {},
            .l_factor = {},
            .l_factor_f64 = {},
            .alpha = std::vector<Refine>(alpha.begin(), alpha.end()),
            .n_train = n,
            .n_features = n_features,
            .neg_log_marginal_likelihood = 0.0,
            .optimizer_result = {},
            .refinement_summary = std::nullopt,
        };
        std::visit(
            [&](auto l_span)
        {
            using Elem = decltype(l_span)::value_type;
            if constexpr (std::same_as<Elem, double>)
            {
                if (l_keepalive != nullptr)
                {
                    payload.l_factor_f64.mapped = l_span;
                    payload.l_factor_f64.keepalive = std::move(l_keepalive);
                }
                else
                {
                    payload.l_factor_f64.owned.assign(l_span.begin(), l_span.end());
                }
            }
            else
            {
                payload.l_factor.owned.assign(l_span.begin(), l_span.end());
            }
        }, l_factor
        );
        (void)holds_f64_factor;
        if constexpr (with_points)
        {
            if (!input_transform || x_raw.size() != n * n_features)
            {
                return std::unexpected(GprError::empty_input());
            }
            payload.x_raw.assign(x_raw.begin(), x_raw.end());
            std::vector<double> x_t(x_raw.begin(), x_raw.end());
            if (auto ap = input_transform->apply(x_t, n, n_features); !ap.has_value())
            {
                return std::unexpected(std::move(ap).error());
            }
            payload.x_train.resize(x_t.size());
            for (std::size_t i = 0; i < x_t.size(); ++i)
            {
                if (!std::isfinite(x_t[i]))
                {
                    return std::unexpected(tensor_error("non-finite value after applying the input transform"));
                }
                payload.x_train[i] = static_cast<Storage>(x_t[i]);
            }
            payload.x_train_f64 = std::move(x_t);
            payload.input_transform = input_transform;
        }
        payload.compiled64 = std::make_shared<CompiledDistanceKernel<double>>(kernel.template compile<double>());
        std::vector<double> y_t(y_raw.begin(), y_raw.end());
        if (auto tf = payload.target_transform->transform(y_t); !tf.has_value())
        {
            return std::unexpected(std::move(tf).error());
        }
        payload.y_transformed.resize(n);
        double quad = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(y_t[i]))
            {
                return std::unexpected(tensor_error("non-finite value after applying the target transform"));
            }
            payload.y_transformed[i] = static_cast<Refine>(y_t[i]);
            quad += y_t[i] * static_cast<double>(alpha[i]);
        }
        constexpr double log_two_pi = 1.8378770664093454835606594728112;
        payload.neg_log_marginal_likelihood = (0.5 * quad) + log_det_half + (0.5 * static_cast<double>(n) * log_two_pi);

        const std::size_t nk = kernel.num_params();
        std::vector<double> params(nk + 1U);
        if (auto gp = kernel.get_params(std::span<double>(params.data(), nk)); !gp.has_value())
        {
            return std::unexpected(std::move(gp).error());
        }
        if (auto lp = likelihood.get_params(std::span<double>(params.data() + nk, 1U)); !lp.has_value())
        {
            return std::unexpected(std::move(lp).error());
        }
        payload.optimizer_result = optimizer::OptimizerResult{
            .params = std::move(params),
            .value = payload.neg_log_marginal_likelihood,
            .iterations = 0U,
            .converged = true,
        };
        payload.compiled = std::move(compiled);
        payload.store = std::make_shared<const CheckedDistanceStore<Storage>>(std::move(*store));
        return payload;
    }

    // Explicit instantiations of the supplied-distance engine for every precision policy and kernel mode.


    template std::expected<void, GprError> detail::
        predict_distance_into<DistanceOnly>(
            const DistanceFittedPayload<DistanceOnly>&,
            DistanceQueryScratch<float>&,
            DistanceTableRef<float>,
            std::optional<PointMatrixRef>,
            const PredictOptions&,
            Prediction<double>&
        );

    template std::expected<Prediction<double>, GprError> detail::
        loo_distance<DistanceOnly>(
            const DistanceFittedPayload<DistanceOnly>&, const PredictOptions&
        );


    template std::expected<void, GprError> detail::
        predict_distance_into<WithPoints>(
            const DistanceFittedPayload<WithPoints>&,
            DistanceQueryScratch<float>&,
            DistanceTableRef<float>,
            std::optional<PointMatrixRef>,
            const PredictOptions&,
            Prediction<double>&
        );

    template std::expected<Prediction<double>, GprError> detail::
        loo_distance<WithPoints>(
            const DistanceFittedPayload<WithPoints>&, const PredictOptions&
        );

    template std::expected<detail::DistanceFittedPayload<DistanceOnly>, GprError>
        detail::assemble_distance_payload<DistanceOnly>(
            const DistanceKernel<DistanceOnly>&,
            const GaussianLikelihood&,
            const DistanceSource&,
            std::span<const double>,
            std::size_t,
            std::span<const double>,
            const std::shared_ptr<const transform::FittedInputTransform>&,
            const std::shared_ptr<const transform::FittedTargetTransform>&,
            std::variant<std::span<const float>, std::span<const double>>,
            std::span<const double>,
            std::shared_ptr<const void>
        );

    template std::expected<detail::DistanceFittedPayload<WithPoints>, GprError>
        detail::assemble_distance_payload<WithPoints>(
            const DistanceKernel<WithPoints>&,
            const GaussianLikelihood&,
            const DistanceSource&,
            std::span<const double>,
            std::size_t,
            std::span<const double>,
            const std::shared_ptr<const transform::FittedInputTransform>&,
            const std::shared_ptr<const transform::FittedTargetTransform>&,
            std::variant<std::span<const float>, std::span<const double>>,
            std::span<const double>,
            std::shared_ptr<const void>
        );


}  // namespace cxxgpr
