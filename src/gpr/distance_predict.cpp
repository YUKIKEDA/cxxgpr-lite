// SPDX-License-Identifier: Apache-2.0
/// @file distance_predict.cpp
/// @brief 呼び出し元提供距離に対するガウス過程の予測、LOO-CV、および永続化復元処理。

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/workspace/inference.hpp"
#include "cxxgpr/workspace/leaf_cache.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <variant>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "core/finite_simd.hpp"
#include "gpr/distance_engine_common.hpp"
#include "gpr/engine_common.hpp"
#include "gpr/mixed_refine.hpp"
#include "kernel/cross_level.hpp"
#include "kernel/distance_store.hpp"
#include "linalg/blas_backend.hpp"
#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"
#include "workspace/leaf_cache_ops.hpp"

namespace cxxgpr
{

    namespace
    {

        /// @brief 構造・長さ・次元が検証済みのクエリにおける各テーブルの形状。
        struct QueryShapes
        {
            /// @brief 交差テーブルの形状 (n_train x m)。
            detail::DistanceTableShape cross;
            /// @brief クエリ間テーブルの形状 (m x m、呼び出しがこれらを受け取る場合)。
            detail::DistanceTableShape query;
        };

        /// @brief テーブル値や座標を読み取らずに、クエリ検証の形状フェーズを実行する。
        /// @details 順序: 未指定または空のクエリ点に対する EmptyInput (WithPoints)、交差テーブルと
        /// クエリ間テーブルの構造チェック、学習サイズに対する交差行数・クエリ点数に対するクエリ点行数および
        /// クエリ間次数の LengthMismatch、ARD テーブル数および学習特徴量に対するクエリ点列数の
        /// DimensionMismatch。
        /// @tparam C 距離モード。
        /// @param[in] payload 学習済み状態。
        /// @param[in] cross 交差テーブル (n_train x m)。
        /// @param[in] query クエリ間テーブル (m x m)、受け取らない呼び出しでは nullptr。
        /// @param[in] xq オプションのクエリ座標 (WithPoints)。
        /// @return テーブル形状、または最初に違反した GprError。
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

        /// @brief クエリ座標の有限性を検証し、変換後の値をスクラッチ領域にステージングする。
        /// @details check_query_shapes() の後に呼び出され、@p scratch の拡張専用座標バッファを再利用する。
        /// @tparam C 距離モード。
        /// @param[in] payload 学習済み状態。
        /// @param[in,out] scratch 変換済み倍精度クエリ座標 `xq_double` を受け取るクエリバッファ。
        /// @param[in] xq クエリ座標 (`WithPoints` では必須)。
        /// @param[in] m 交差テーブルによって定まるクエリ点数。
        /// @return 成功時は空の expected、失敗時は `GprError`。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> stage_queries_f64(
            [[maybe_unused]] const detail::DistanceFittedPayload<C>& payload,
            [[maybe_unused]] detail::DistanceQueryScratch<float>& scratch,
            [[maybe_unused]] std::optional<detail::PointMatrixRef> xq,
            [[maybe_unused]] std::size_t m
        )
        {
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
                return payload.input_transform->apply(scratch.xq_double, m, payload.n_features);
            }
            else
            {
                return {};
            }
        }

        /// @brief 倍精度交差距離ストアを構築または昇格して `scratch.cross_store64` に格納する。
        /// @tparam Storage 呼び出し元の格納スカラー型 (`double` または `float`)。
        /// @param[in] compiled64 倍精度コンパイル済み距離カーネル。
        /// @param[in] cross 呼び出し元の交差距離テーブルソースまたは事前検証済みストア。
        /// @param[in] cross_shape 交差供給の行列形状 `(n_train, m_query)`。
        /// @param[in,out] scratch `cross_store64` を保持する再利用可能なクエリ用スクラッチバッファ。
        /// @return 成功時は有効な `CheckedDistanceStore<double>` へのポインタ、失敗時は `GprError`。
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
                return detail::fill_distance_store(compiled64, **src_ptr, cross_shape, false, scratch.cross_store64);
            }
            return detail::promote_cross_store_into_double(
                compiled64, *std::get<const CheckedDistanceStore<float>*>(cross), scratch.cross_store64
            );
        }

        /// @brief float 交差ストアを構築せず、保持された L_f64 RFP を用いて厳密な倍精度予測を計算する。
        /// @tparam C 距離モード (`DistanceOnly` または `WithPoints`)。
        /// @param[in] payload 保持された `l_factor_f64` を持つ学習済み距離モデルペイロード。
        /// @param[in,out] scratch 呼び出し間で再利用されるクエリ用スクラッチバッファ。
        /// @param[in] cross 交差距離ソースまたは事前検証済みストア。
        /// @param[in] cross_shape 交差供給の行列形状 `(n_train, m_query)`。
        /// @param[in] options オプションの予測分散制御。
        /// @param[out] out 元の目的変数スケールで格納される出力先予測構造体。
        /// @return 成功時は空の expected、失敗時は `GprError`。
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

            const auto* src_ptr = std::get_if<const DistanceSource*>(&cross);
            const bool direct_source = (src_ptr != nullptr && !(*src_ptr)->tidy_tolerance().has_value());
            const CheckedDistanceStore<double>* active_cross64 = nullptr;
            if (direct_source)
            {
                if (auto val = detail::validate_cross_distance_source_values<double>(*payload.compiled64, **src_ptr);
                    !val.has_value())
                {
                    return val;
                }
            }
            else
            {
                auto active_cross64_res =
                    build_cross_store64<Storage>(*payload.compiled64, cross, cross_shape, scratch);
                if (!active_cross64_res.has_value())
                {
                    return std::unexpected(std::move(active_cross64_res).error());
                }
                active_cross64 = *active_cross64_res;
            }

            std::optional<MatrixRef<double>> x_train64;
            std::optional<MatrixRef<double>> xq_f64;
            if constexpr (std::same_as<C, WithPoints>)
            {
                x_train64 = MatrixRef<double>(payload.x_train_f64.data(), n, d_feat, n);
                xq_f64 = MatrixRef<double>(scratch.xq_double.data(), m, d_feat, m);
            }

            constexpr std::size_t k_stream_block = 64U;
            const std::size_t block_cols = std::min(m, k_stream_block);
            const std::size_t num_tiles = (m + block_cols - 1U) / block_cols;
            const std::size_t n_slots = detail::select_predict_tile_slots(n, m, num_tiles);
            const std::size_t need_depth64 = payload.compiled64->nested_depth();
            if constexpr (std::same_as<C, WithPoints>)
            {
                auto total_bxd = detail::checked_mul_all(n_slots, block_cols, d_feat);
                if (!total_bxd.has_value())
                {
                    return std::unexpected(std::move(total_bxd).error());
                }
                if (scratch.xq_block64.size() < *total_bxd)
                {
                    scratch.xq_block64.resize(*total_bxd);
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
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (!detail::all_finite_simd(payload.x_train_f64.data(), payload.x_train_f64.size()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }

            const RfpRef<double> l_f64_ref(payload.l_factor_f64.view().data(), n);
            if (auto res = detail::run_f64_fallback_predict_blocks(
                    n, m, block_cols, need_depth64, l_f64_ref, payload.alpha,
                    std::span<const double>(scratch.k_ss64.data(), m), payload.likelihood, options, scratch.k_block64,
                    scratch.scratch_block64, scratch.nested64, out, n_slots,
                    [&](std::size_t col_begin, std::size_t cols_cur, std::size_t slot_idx, MatrixMut<double> kb64,
                        MatrixMut<double> sb64)
            {
                std::optional<MatrixRef<double>> xq_block_f64;
                if constexpr (std::same_as<C, WithPoints>)
                {
                    double* const xq_slot = scratch.xq_block64.data() + (slot_idx * block_cols * d_feat);
                    for (std::size_t feat = 0U; feat < d_feat; ++feat)
                    {
                        std::copy_n(
                            scratch.xq_double.data() + (feat * m) + col_begin, cols_cur, xq_slot + (feat * cols_cur)
                        );
                    }
                    xq_block_f64 = MatrixRef<double>(xq_slot, cols_cur, d_feat, cols_cur);
                }
                const detail::ScopedCrossEvalHint cross_hint(slot_idx * need_depth64, true);
                if (direct_source)
                {
                    return detail::distance_apply_source_cross_col_block(
                        *payload.compiled64, **src_ptr, x_train64, xq_block_f64, col_begin, col_begin + cols_cur, kb64,
                        sb64, scratch.nested64
                    );
                }
                return detail::distance_apply_cross_col_block<double>(
                    *payload.compiled64, *active_cross64, x_train64, xq_block_f64, col_begin, col_begin + cols_cur,
                    kb64, sb64, scratch.nested64
                );
            }
                );
                !res.has_value())
            {
                return res;
            }
            if (auto r = payload.target_transform->inverse_transform_mean(out.mean); !r.has_value())
            {
                return r;
            }
            return payload.target_transform->inverse_transform_variance(out.variance);
        }

        /// @brief 単精度 L 因子と倍精度ブロック交差評価を融合し、二重コピーと二重カーネル評価を省く。
        /// @tparam C 距離モード (`DistanceOnly` または `WithPoints`)。
        /// @param[in] payload 学習済み距離モデルペイロード。
        /// @param[in,out] scratch 再利用可能なクエリ用スクラッチバッファ。
        /// @param[in] cross 交差距離ソースまたは事前検証済みストア。
        /// @param[in] cross_shape 検証済みの交差形状 `(n_train, m_query)`。
        /// @param[in] options 予測分散オプション。
        /// @param[out] out 出力予測構造体。
        /// @return 成功時は空の expected、失敗時は `GprError`。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> predict_distance_mixed_streamed_into(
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

            const auto* src_ptr = std::get_if<const DistanceSource*>(&cross);
            const bool direct_source = (src_ptr != nullptr && !(*src_ptr)->tidy_tolerance().has_value());
            const CheckedDistanceStore<double>* active_cross64 = nullptr;
            if (direct_source)
            {
                if (auto val = detail::validate_cross_distance_source_values<Storage>(*payload.compiled, **src_ptr);
                    !val.has_value())
                {
                    return val;
                }
            }
            else
            {
                // tidy 有効時は単精度オーバーフロー検証も満たすため cross_store を経由して倍精度へ昇格する。
                if (src_ptr != nullptr)
                {
                    auto c32 = detail::fill_distance_store(
                        *payload.compiled, **src_ptr, cross_shape, false, scratch.cross_store
                    );
                    if (!c32.has_value())
                    {
                        return std::unexpected(std::move(c32).error());
                    }
                    auto c64 =
                        detail::promote_cross_store_into_double(*payload.compiled64, **c32, scratch.cross_store64);
                    if (!c64.has_value())
                    {
                        return std::unexpected(std::move(c64).error());
                    }
                    active_cross64 = *c64;
                }
                else
                {
                    auto c64 = detail::promote_cross_store_into_double(
                        *payload.compiled64, *std::get<const CheckedDistanceStore<Storage>*>(cross),
                        scratch.cross_store64
                    );
                    if (!c64.has_value())
                    {
                        return std::unexpected(std::move(c64).error());
                    }
                    active_cross64 = *c64;
                }
            }

            std::optional<MatrixRef<double>> x_train64;
            std::optional<MatrixRef<double>> xq_f64;
            if constexpr (std::same_as<C, WithPoints>)
            {
                x_train64 = MatrixRef<double>(payload.x_train_f64.data(), n, d_feat, n);
                xq_f64 = MatrixRef<double>(scratch.xq_double.data(), m, d_feat, m);
            }

            constexpr std::size_t k_stream_block = 64U;
            const std::size_t block_cols = std::min(m, k_stream_block);
            const std::size_t num_tiles = (m + block_cols - 1U) / block_cols;
            const std::size_t n_slots = detail::select_predict_tile_slots(n, m, num_tiles);
            const std::size_t need_depth64 = payload.compiled64->nested_depth();
            auto per_slot_bnm = checked_mul(n, block_cols);
            auto total_bnm = detail::checked_mul_all(n_slots, n, block_cols);
            auto total_depth = checked_mul(n_slots, need_depth64);
            if (!per_slot_bnm.has_value() || !total_bnm.has_value() || !total_depth.has_value())
            {
                return std::unexpected(GprError::size_overflow());
            }
            if constexpr (std::same_as<C, WithPoints>)
            {
                auto total_bxd = detail::checked_mul_all(n_slots, block_cols, d_feat);
                if (!total_bxd.has_value())
                {
                    return std::unexpected(std::move(total_bxd).error());
                }
                if (scratch.xq_block64.size() < *total_bxd)
                {
                    scratch.xq_block64.resize(*total_bxd);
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
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (!detail::all_finite_simd(payload.x_train_f64.data(), payload.x_train_f64.size()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }

            if (scratch.k_block64.size() < *total_bnm)
            {
                scratch.k_block64.resize(*total_bnm);
            }
            if (scratch.scratch_block64.size() < *total_bnm)
            {
                scratch.scratch_block64.resize(*total_bnm);
            }
            if (scratch.k_star.size() < *total_bnm)
            {
                scratch.k_star.resize(*total_bnm);
            }
            if (scratch.nested64.depth() < *total_depth || scratch.nested64.rows() < n
                || scratch.nested64.cols() < block_cols)
            {
                scratch.nested64.resize(
                    std::max(scratch.nested64.depth(), *total_depth), std::max(scratch.nested64.rows(), n),
                    std::max(scratch.nested64.cols(), block_cols)
                );
            }

            out.mean.resize(m);
            out.variance.resize(m);
            out.variance_kind = options.variance_kind;
            const RfpRef<Storage> l_ref(payload.l_factor.data(), n);

            auto eval_tile = [&](std::size_t tile_idx, std::size_t slot_idx) -> std::optional<GprError>
            {
                const std::size_t col_begin = tile_idx * block_cols;
                const std::size_t cols_cur = std::min(block_cols, m - col_begin);
                const std::size_t slot_off = slot_idx * (*per_slot_bnm);
                double* const kb64_ptr = scratch.k_block64.data() + slot_off;
                double* const sb64_ptr = scratch.scratch_block64.data() + slot_off;
                Storage* const kb32_ptr = scratch.k_star.data() + slot_off;

                std::optional<MatrixRef<double>> xq_block_f64;
                if constexpr (std::same_as<C, WithPoints>)
                {
                    double* const xq_slot = scratch.xq_block64.data() + (slot_idx * block_cols * d_feat);
                    for (std::size_t feat = 0U; feat < d_feat; ++feat)
                    {
                        std::copy_n(
                            scratch.xq_double.data() + (feat * m) + col_begin, cols_cur, xq_slot + (feat * cols_cur)
                        );
                    }
                    xq_block_f64 = MatrixRef<double>(xq_slot, cols_cur, d_feat, cols_cur);
                }
                MatrixMut<double> kb64(kb64_ptr, n, cols_cur, n);
                MatrixMut<double> sb64(sb64_ptr, n, cols_cur, n);
                {
                    const detail::ScopedCrossEvalHint cross_hint(slot_idx * need_depth64, true);
                    auto ap64 = direct_source ? detail::distance_apply_source_cross_col_block(
                                                    *payload.compiled64, **src_ptr, x_train64, xq_block_f64, col_begin,
                                                    col_begin + cols_cur, kb64, sb64, scratch.nested64
                                                )
                                              : detail::distance_apply_cross_col_block<double>(
                                                    *payload.compiled64, *active_cross64, x_train64, xq_block_f64,
                                                    col_begin, col_begin + cols_cur, kb64, sb64, scratch.nested64
                                                );
                    if (!ap64.has_value())
                    {
                        return std::move(ap64).error();
                    }
                }

                [[maybe_unused]] const std::size_t block_elems = n * cols_cur;
                const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (block_elems >= 65536U && omp_in_parallel() == 0)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    const double* const col64 = kb64_ptr + (c * n);
                    Storage* const col32 = kb32_ptr + (c * n);
                    out.mean[col_begin + c] = detail::dot_accum<double>(col64, payload.alpha.data(), n);
                    std::size_t r = 0U;
#ifdef __AVX2__
                    for (; r + 4U <= n; r += 4U)
                    {
                        _mm_storeu_ps(col32 + r, _mm256_cvtpd_ps(_mm256_loadu_pd(col64 + r)));
                    }
#endif
                    for (; r < n; ++r)
                    {
                        col32[r] = static_cast<Storage>(col64[r]);
                    }
                }

                MatrixMut<Storage> kb32_mut(kb32_ptr, n, cols_cur, n);
                if (auto sv = linalg::rfp::rfp_solve_lower_in_place(
                        l_ref, kb32_mut, linalg::detail::FactorValidation::AlreadyValidated
                    );
                    !sv.has_value())
                {
                    return std::move(sv).error();
                }

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (block_elems >= 65536U && omp_in_parallel() == 0)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    const Storage* const v_col = kb32_ptr + (c * n);
                    out.variance[col_begin + c] =
                        scratch.k_ss64[col_begin + c] - detail::dot_accum<double>(v_col, v_col, n);
                }
                return std::nullopt;
            };

#ifdef _OPENMP
            if (n_slots >= 2U)
            {
                std::optional<GprError> first_err;
                std::size_t first_err_tile = num_tiles;
                std::atomic<bool> failed{false};
                const auto num_tiles_s = static_cast<std::ptrdiff_t>(num_tiles);
#    pragma omp parallel num_threads(static_cast<int>(n_slots))
                {
                    const auto slot_idx = static_cast<std::size_t>(omp_get_thread_num());
#    pragma omp for schedule(static)
                    for (std::ptrdiff_t t_s = 0; t_s < num_tiles_s; ++t_s)
                    {
                        if (failed.load(std::memory_order_relaxed))
                        {
                            continue;
                        }
                        const auto t = static_cast<std::size_t>(t_s);
                        if (auto tile_err = eval_tile(t, slot_idx); tile_err.has_value())
                        {
                            failed.store(true, std::memory_order_relaxed);
#    pragma omp critical(cxxgpr_dist_predict_stream_tile_err)
                            {
                                if (t < first_err_tile)
                                {
                                    first_err_tile = t;
                                    first_err = std::move(*tile_err);
                                }
                            }
                        }
                    }
                }
                if (first_err.has_value())
                {
                    return std::unexpected(std::move(*first_err));
                }
            }
            else
#endif
            {
                for (std::size_t t = 0U; t < num_tiles; ++t)
                {
                    if (auto tile_err = eval_tile(t, 0U); tile_err.has_value())
                    {
                        return std::unexpected(std::move(*tile_err));
                    }
                }
            }

            if (auto fin = detail::finalize_predict_variances(payload.likelihood, options.variance_kind, out.variance);
                !fin.has_value())
            {
                return fin;
            }
            if (auto r = payload.target_transform->inverse_transform_mean(out.mean); !r.has_value())
            {
                return r;
            }
            return payload.target_transform->inverse_transform_variance(out.variance);
        }

    }  // namespace

    /// @brief 提供距離からクエリ点における事後平均および対角分散を `out` へ予測する。
    /// @tparam C 距離モード (`DistanceOnly` または `WithPoints`)。
    /// @param[in] payload 学習済みモデルペイロード。
    /// @param[in,out] scratch 再利用可能なクエリ用スクラッチバッファ。
    /// @param[in] cross 交差距離テーブルまたはストア。
    /// @param[in] xq クエリ座標（`WithPoints` 時は必須）。
    /// @param[in] options 予測オプション。
    /// @param[out] out 出力予測構造体。
    /// @return 成功時は空の expected、失敗時は `GprError`。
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
        auto shapes = check_query_shapes<C>(payload, cross, std::nullopt, xq);
        if (!shapes.has_value())
        {
            return std::unexpected(std::move(shapes).error());
        }
        if (auto staged = stage_queries_f64<C>(payload, scratch, xq, shapes->cross.cols); !staged.has_value())
        {
            return staged;
        }
        if (!payload.l_factor_f64.view().empty())
        {
            return predict_distance_f64_fallback_into<C>(payload, scratch, cross, shapes->cross, options, out);
        }
        return predict_distance_mixed_streamed_into<C>(payload, scratch, cross, shapes->cross, options, out);
    }

    /// @brief 提供距離モデル上で元の目的変数スケールの閉形式 Leave-One-Out 予測を計算する。
    /// @tparam C 距離モード。
    /// @param[in] payload 学習済み状態。
    /// @param[in] options 予測オプション。
    /// @return LOO 予測モーメント、または GprError。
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

    /// @brief 最適化を行わず、保存済みパーツから提供距離モデルの学習済みペイロードを組み立てる。
    /// @details 保存された因子と重みを検査し、距離テーブルを一度検証して学習済み変換を適用した上で、
    /// 保存済みパーツから周辺尤度と自明な最適化軌跡を導出する。
    /// @tparam C 距離モード。
    /// @param[in] kernel 学習済みハイパーパラメータを保持するカーネル。
    /// @param[in] likelihood 学習済みノイズ分散を保持する尤度。
    /// @param[in] train カーネルスロットに束縛された正方学習距離テーブル。
    /// @param[in] x_raw 生の学習座標、列優先 n x n_features (WithPoints のみ)。
    /// @param[in] n_features 座標次元 (DistanceOnly では 0)。
    /// @param[in] y_raw 生の学習目的変数。
    /// @param[in] input_transform 学習済み座標変換 (WithPoints のみ)。
    /// @param[in] target_transform 学習済み目的変数変換。
    /// @param[in] l_factor normal 下三角 RFP 格納形式での下三角コレスキー因子 (rfp_size(n) スカラー)。
    /// @param[in] alpha 変換後目的変数空間での重み。
    /// @param[in] l_keepalive l_factor 背後の読み取り専用マッピングの所有者。非 null の場合 double 因子をビューにする。
    /// @return 学習済みペイロード、または最初に失敗した検査を表す GprError。
    /// @retval GprErrorCode::PersistFailed 因子または重みが使用不可能な場合。
    /// @retval GprErrorCode::InvalidDistance テーブルが無効な場合。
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
            for (const double v : x_t)
            {
                if (!std::isfinite(v))
                {
                    return std::unexpected(tensor_error("non-finite value after applying the input transform"));
                }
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

    // すべての精度ポリシーおよびカーネルモードに対する提供距離エンジンの明示的実体化。

    template std::expected<void, GprError> detail::predict_distance_into<DistanceOnly>(
        const DistanceFittedPayload<DistanceOnly>&,
        DistanceQueryScratch<float>&,
        DistanceTableRef<float>,
        std::optional<PointMatrixRef>,
        const PredictOptions&,
        Prediction<double>&
    );

    template std::expected<Prediction<double>, GprError> detail::loo_distance<DistanceOnly>(
        const DistanceFittedPayload<DistanceOnly>&, const PredictOptions&
    );

    template std::expected<void, GprError> detail::predict_distance_into<WithPoints>(
        const DistanceFittedPayload<WithPoints>&,
        DistanceQueryScratch<float>&,
        DistanceTableRef<float>,
        std::optional<PointMatrixRef>,
        const PredictOptions&,
        Prediction<double>&
    );

    template std::expected<Prediction<double>, GprError> detail::loo_distance<WithPoints>(
        const DistanceFittedPayload<WithPoints>&, const PredictOptions&
    );

    template std::expected<detail::DistanceFittedPayload<DistanceOnly>, GprError> detail::assemble_distance_payload<
        DistanceOnly>(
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

    template std::expected<detail::DistanceFittedPayload<WithPoints>, GprError> detail::assemble_distance_payload<
        WithPoints>(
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
