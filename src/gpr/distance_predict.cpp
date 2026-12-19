// SPDX-License-Identifier: Apache-2.0
/// @file distance_predict.cpp
/// @brief 呼び出し元提供距離に対するガウス過程の予測、LOO-CV、および永続化復元処理。

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/workspace/inference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/finite_simd.hpp"
#include "gpr/distance_engine_common.hpp"
#include "gpr/engine_common.hpp"
#include "kernel/cross_level.hpp"
#include "kernel/distance_store.hpp"

namespace cxxgpr
{

    namespace
    {

        /// @brief テーブル値や座標を読み取らずに、交差距離テーブルおよびクエリ座標の形状フェーズを検証する。
        /// @details 順序: 未指定または空のクエリ点に対する EmptyInput (`WithPoints`)、交差テーブル構造チェック、
        /// 学習サイズに対する交差行数およびクエリ点数に対するクエリ座標行数の LengthMismatch、
        /// ARD テーブル数および学習特徴量に対するクエリ座標列数の DimensionMismatch。
        /// @tparam C 距離モード。
        /// @param[in] payload 学習済み状態。
        /// @param[in] cross 交差テーブル (`n_train x m`)。
        /// @param[in] xq オプションのクエリ座標 (`WithPoints`)。
        /// @return 検証済みの交差テーブル形状、または最初に違反した `GprError`。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<detail::DistanceTableShape, GprError> check_query_shapes(
            const detail::DistanceFittedPayload<C>& payload,
            detail::DistanceTableRef<float> cross,
            std::optional<detail::PointMatrixRef> xq
        )
        {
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
            auto cross_shape = std::visit(
                [&payload](auto ptr) -> std::expected<detail::DistanceTableShape, GprError>
            {
                using PtrT = std::decay_t<decltype(ptr)>;
                if constexpr (std::same_as<PtrT, const DistanceSource*>)
                {
                    return detail::check_distance_structure(*payload.compiled, *ptr, false);
                }
                else
                {
                    return detail::validate_store_for_kernel(*payload.compiled, *ptr, false);
                }
            }, cross
            );
            if (!cross_shape.has_value())
            {
                return std::unexpected(std::move(cross_shape).error());
            }
            if (cross_shape->rows != payload.n_train)
            {
                return std::unexpected(GprError::length_mismatch("cross tables must have one row per training point"));
            }
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (xq_rows != cross_shape->cols)
                {
                    return std::unexpected(GprError::length_mismatch("query coordinate rows must match the tables"));
                }
            }
            if (const auto* cross_src = std::get_if<const DistanceSource*>(&cross))
            {
                if (auto counts = detail::check_distance_ard_counts(*payload.compiled, **cross_src);
                    !counts.has_value())
                {
                    return std::unexpected(std::move(counts).error());
                }
            }
            if constexpr (std::same_as<C, WithPoints>)
            {
                if (xq_cols != payload.n_features)
                {
                    return std::unexpected(GprError::dimension_mismatch(xq_cols, payload.n_features));
                }
            }
            return *cross_shape;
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

            const std::size_t block_cols = std::min(m, detail::k_predict_stream_block_cols);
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
            return detail::apply_target_inverse_prediction(*payload.target_transform, out);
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

            const std::size_t block_cols = std::min(m, detail::k_predict_stream_block_cols);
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

            const RfpRef<Storage> l_ref(payload.l_factor.data(), n);
            if (auto res = detail::run_mixed_streamed_predict_blocks(
                    n, m, block_cols, need_depth64, l_ref, payload.alpha,
                    std::span<const double>(scratch.k_ss64.data(), m), payload.likelihood, options, scratch.k_block64,
                    scratch.scratch_block64, scratch.k_star, scratch.nested64, out, n_slots,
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
            return detail::apply_target_inverse_prediction(*payload.target_transform, out);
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
        auto cross_shape = check_query_shapes<C>(payload, cross, xq);
        if (!cross_shape.has_value())
        {
            return std::unexpected(std::move(cross_shape).error());
        }
        if (auto staged = stage_queries_f64<C>(payload, scratch, xq, cross_shape->cols); !staged.has_value())
        {
            return staged;
        }
        if (!payload.l_factor_f64.view().empty())
        {
            return predict_distance_f64_fallback_into<C>(payload, scratch, cross, *cross_shape, options, out);
        }
        return predict_distance_mixed_streamed_into<C>(payload, scratch, cross, *cross_shape, options, out);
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
            if (!detail::all_finite_simd(l_span.data(), l_span.size()))
            {
                return std::unexpected(tensor_error("factor contains a non-finite value"));
            }
            const RfpRef<Elem> l_rfp(l_span.data(), n);
            for (std::size_t j = 0; j < n; ++j)
            {
                const Elem diag = l_rfp(j, j);
                if (!(diag > Elem{0}))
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
        if (!detail::all_finite_simd(alpha.data(), alpha.size()))
        {
            return std::unexpected(tensor_error("weights contain a non-finite value"));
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
            if (!detail::all_finite_simd(x_t.data(), x_t.size()))
            {
                return std::unexpected(tensor_error("non-finite value after applying the input transform"));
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
        if (!detail::all_finite_simd(y_t.data(), y_t.size()))
        {
            return std::unexpected(tensor_error("non-finite value after applying the target transform"));
        }
        payload.y_transformed = std::move(y_t);
        const double quad = detail::engine_dot_f64(std::span<const double>(payload.y_transformed), alpha);
        const double log_two_pi = std::log(2.0 * std::numbers::pi);
        payload.neg_log_marginal_likelihood = (0.5 * quad) + log_det_half + (0.5 * static_cast<double>(n) * log_two_pi);
        if (!std::isfinite(payload.neg_log_marginal_likelihood))
        {
            return std::unexpected(tensor_error("non-finite marginal likelihood from loaded factor"));
        }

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
