// SPDX-License-Identifier: Apache-2.0
/// @file distance_train.cpp
/// @brief 呼び出し元提供の二乗距離に対するガウス過程の学習およびメモリ見積もりエンジン。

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
#include "gpr/distance_engine_common.hpp"
#include "gpr/engine_common.hpp"
#include "gpr/mixed_refine.hpp"
#include "kernel/distance_store.hpp"
#include "kernel/rfp_ops.hpp"
#include "linalg/blas_backend.hpp"
#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"
#include "workspace/leaf_cache_ops.hpp"

namespace cxxgpr
{

    namespace
    {
        /// @brief double または float の目的変数スパンを double ベクトルへコピーし、非有限要素を拒否する。
        /// @param[in] y_var 元の double または float 目的変数スパン。
        /// @param[out] out 出力先の double ベクトル。
        /// @return 成功時は空の expected、エラー時は EmptyInput / NonFiniteInput。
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

        /// @brief 提供距離テーブルに対する負の対数周辺尤度目的関数。
        /// @details コンパイル済みカーネル・検証済みストア・学習目的変数・密バッファを保持し、
        /// 座標ベースの目的関数とまったく同様に、対数パラメータ空間で値・勾配・ヘッセ行列を実装する。
        /// @tparam C 距離カーネルの座標有無タグ型。
        template <DistanceModeConcept C> class DistanceObjective final : public optimizer::Objective
        {
        public:
            /// @brief 格納スカラー型。
            using Storage = float;

            /// @brief 借用した学習状態を束縛する。メソッドが呼ばれるまで評価は行われない。
            /// @param[in,out] kernel 目的関数がパラメータを設定するコンパイル済みカーネル。
            /// @param[in,out] likelihood 目的関数がノイズパラメータを設定する尤度。
            /// @param[in] kernel_spec 倍精度フォールバック用の距離カーネル仕様。
            /// @param[in] train_ref 倍精度ストア遅延構築用の学習距離テーブル参照。
            /// @param[in] shape 検証済み距離テーブル形状。
            /// @param[in] store 検証済みの正方学習テーブル。
            /// @param[in] x WithPoints カーネル用のオプション学習座標。
            /// @param[in] y 変換済み学習目的変数。
            /// @param[in] x_f64 倍精度フォールバック用のオプション学習座標。
            /// @param[in] y_f64 倍精度フォールバック用の変換済み学習目的変数。
            /// @param[in,out] compiled64 遅延構築・再利用される倍精度コンパイル済み距離カーネル。
            /// @param[in,out] store64 遅延構築・再利用される倍精度検証済み距離ストア。
            /// @param[in,out] buffers n に合わせてサイズ確保された密バッファ。
            /// @param[in] enable_leaf_cache 最適化器が差分変更インデックスを供給する場合に true。
            DistanceObjective(
                CompiledDistanceKernel<Storage>& kernel,
                GaussianLikelihood& likelihood,
                const DistanceKernel<C>& kernel_spec,
                detail::DistanceTableRef<Storage> train_ref,
                const detail::DistanceTableShape& shape,
                const CheckedDistanceStore<Storage>& store,
                std::optional<MatrixRef<Storage>> x,
                std::span<const Storage> y,
                std::optional<MatrixRef<double>> x_f64,
                std::span<const double> y_f64,
                std::shared_ptr<CompiledDistanceKernel<double>>& compiled64,
                std::optional<CheckedDistanceStore<double>>& store64,
                FitBuffers& buffers,
                bool enable_leaf_cache = false
            ) :
                kernel_(kernel),
                likelihood_(likelihood),
                kernel_spec_(kernel_spec),
                train_ref_(train_ref),
                shape_(shape),
                store_(store),
                x_(x),
                y_(y),
                x_f64_(x_f64),
                y_f64_(y_f64),
                compiled64_(compiled64),
                store64_(store64),
                buffers_(buffers),
                enable_leaf_cache_(enable_leaf_cache),
                leaf_cache_f32_active_(enable_leaf_cache),
                last_factor_(kernel.num_params() + likelihood.num_params()),
                last_f64_factor_(kernel.num_params() + likelihood.num_params())
            {
                if (enable_leaf_cache_)
                {
                    if (!init_leaf_cache().has_value())
                    {
                        enable_leaf_cache_ = false;
                        leaf_cache_f32_active_ = false;
                    }
                }
            }

            /// @brief 最適化対象パラメータ数 (カーネルパラメータ数 + 対数ノイズ分散) を返す。
            /// @return パラメータ数。
            [[nodiscard]] std::size_t dim() const noexcept override
            {
                return kernel_.num_params() + likelihood_.num_params();
            }

            /// @brief 現在の因子が厳密にこれらのパラメータで計算された場合に true を返す。
            /// @param[in] params 対数空間パラメータ。
            /// @return ビット単位で一致すれば true。
            [[nodiscard]] bool matches_last_factor(std::span<const double> params) const noexcept
            {
                return last_factor_.matches(params);
            }

            /// @brief 現在の因子に対応する目的関数値を返す。
            /// @return 負の対数周辺尤度。
            [[nodiscard]] double last_mll() const noexcept { return last_factor_.last_mll(); }

            /// @brief fallback_f64_ が params とビット一致する有効な倍精度 L・alpha・MLL を保持していれば true。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
            [[nodiscard]] bool matches_last_f64_factor(std::span<const double> params) const noexcept
            {
                return last_f64_factor_.matches(params) && fallback_f64_.has_value();
            }

            /// @brief 直前の倍精度フォールバック分解と併せてキャッシュされた負の MLL を返す。
            /// @return `last_f64_mll` の計算結果。
            [[nodiscard]] double last_f64_mll() const noexcept { return last_f64_factor_.last_mll(); }

            /// @brief 直前の倍精度フォールバック分解の RFP コレスキー因子 L_f64 をムーブして取り出す。
            /// @return `take_fallback_l_f64` の計算結果。
            [[nodiscard]] std::vector<double> take_fallback_l_f64() noexcept
            {
                return fallback_f64_.has_value() ? std::move(fallback_f64_->k_matrix) : std::vector<double>{};
            }

            /// @brief 直前の倍精度フォールバック分解の重みベクトル alpha をムーブして取り出す。
            /// @return `take_fallback_alpha` の計算結果。
            [[nodiscard]] std::vector<double> take_fallback_alpha() noexcept
            {
                return fallback_f64_.has_value() ? std::move(fallback_f64_->rhs) : std::vector<double>{};
            }

            /// @brief 負の対数周辺尤度を評価する。
            /// @param[in] params 対数空間パラメータ。
            /// @return 目的関数値、または GprError。
            [[nodiscard]] std::expected<double, GprError> value(std::span<const double> params) override
            {
                last_factor_.invalidate();
                last_f64_factor_.invalidate();
                last_eval_used_f64_leaf_cache_ = false;
                if (auto set = detail::apply_kernel_and_likelihood_params(kernel_, likelihood_, params);
                    !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }
                if (hysteresis_.should_skip_f32())
                {
                    return evaluate_f64_fallback(params, false, {});
                }
                if (!enable_leaf_cache_ || !leaf_cache_f32_active_)
                {
                    return evaluate_f32_direct_with_fallback(params, false, {});
                }
                if (auto ok = ensure_value_scratch(); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                if (auto pr = prime_leaf_cache(params); !pr.has_value())
                {
                    return std::unexpected(std::move(pr).error());
                }
                return factor_assembled_or_f64_fallback(params, false, {});
            }

            /// @brief 前ステップから changed_indices のみが変化した場合に目的関数を差分評価する。
            /// @param[in] params 対数空間パラメータ。
            /// @param[in] changed_indices 直前の評価パラメータベクトルから変更されたインデックス。
            /// @return 目的関数値、または GprError。
            [[nodiscard]] std::expected<double, GprError> value_at_changes(
                std::span<const double> params, std::span<const std::size_t> changed_indices
            ) override
            {
                if (!enable_leaf_cache_)
                {
                    return value(params);
                }
                last_factor_.invalidate();
                last_f64_factor_.invalidate();
                last_eval_used_f64_leaf_cache_ = false;
                if (auto set = detail::apply_kernel_and_likelihood_params(kernel_, likelihood_, params);
                    !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }
                if (hysteresis_.should_skip_f32())
                {
                    return evaluate_f64_fallback(params, true, changed_indices);
                }
                if (!leaf_cache_f32_active_)
                {
                    return evaluate_f32_direct_with_fallback(params, true, changed_indices);
                }
                if (auto ok = ensure_value_scratch(); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                if (auto inc = evaluate_leaves_incremental(params, changed_indices); !inc.has_value())
                {
                    return std::unexpected(std::move(inc).error());
                }
                return factor_assembled_or_f64_fallback(params, true, changed_indices);
            }

            /// @brief 最適化器の採択結果に応じて、保留中の非破壊リーフキャッシュ ARD 試行を確定または破棄する。
            /// @param[in] accepted 直前の試行ステップが採択された場合に true。
            void notify_candidate_accepted(bool accepted) noexcept override
            {
                if (!enable_leaf_cache_)
                {
                    return;
                }
                try
                {
                    if (last_eval_used_f64_leaf_cache_)
                    {
                        const auto* src_ptr = std::get_if<const DistanceSource*>(&train_ref_);
                        const bool use_direct_src =
                            (src_ptr != nullptr && !(*src_ptr)->tidy_tolerance().has_value() && !store64_.has_value());
                        if (leaf_cache_f64_.has_value() && compiled64_ && (use_direct_src || store64_.has_value()))
                        {
                            auto res = detail::LeafCacheOps::commit_candidate(
                                *leaf_cache_f64_, accepted,
                                [&](std::size_t leaf_idx, std::span<double> s2_buf, std::span<double> prev_ls,
                                    bool& s2_valid, std::size_t& inc_steps) -> std::expected<void, GprError>
                            {
                                if (use_direct_src && src_ptr != nullptr)
                                {
                                    return detail::distance_commit_source_leaf_ard_s2_rfp(
                                        *compiled64_, leaf_idx, **src_ptr, y_f64_.size(), x_f64_, s2_buf, prev_ls,
                                        s2_valid, inc_steps
                                    );
                                }
                                if (!store64_.has_value())
                                {
                                    return std::unexpected(GprError::empty_input());
                                }
                                return detail::distance_commit_leaf_ard_s2_rfp(
                                    *compiled64_, leaf_idx, *store64_, x_f64_, s2_buf, prev_ls, s2_valid, inc_steps
                                );
                            }
                            );
                            if (!res.has_value())
                            {
                                leaf_cache_f64_->invalidate();
                            }
                        }
                        return;
                    }
                    if (!leaf_cache_f32_active_)
                    {
                        return;
                    }
                    auto res = detail::LeafCacheOps::commit_candidate(
                        leaf_cache_, accepted,
                        [&](std::size_t leaf_idx, std::span<Storage> s2_buf, std::span<double> prev_ls, bool& s2_valid,
                            std::size_t& inc_steps)
                    {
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
                catch (...)
                {
                    if (leaf_cache_f64_.has_value())
                    {
                        leaf_cache_f64_->invalidate();
                    }
                    leaf_cache_.invalidate();
                }
            }

            /// @brief パラメータ区間 (カーネルパラメータ、続いてノイズ分散) を書き込む。
            /// @param[out] out 長さ dim() の区間バッファ。
            /// @return 成功時は空の expected、失敗時は GprError。
            [[nodiscard]] std::expected<void, GprError> fill_intervals(std::span<Interval> out) const override
            {
                return detail::fill_kernel_and_likelihood_intervals(kernel_, likelihood_, out);
            }

        private:
            /// @brief カーネルグラム行列の評価に必要なスクラッチのみを拡張する (勾配/ARD バッファは含まない)。
            /// @return 成功、またはネストワークスペースの準備失敗時は GprError。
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

            /// @brief `init_leaf_cache` を実行する。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
            [[nodiscard]] std::expected<void, GprError> init_leaf_cache()
            {
                return leaf_cache_.resize_rfp(
                    detail::distance_num_leaves(kernel_), buffers_.core.order(),
                    detail::distance_ard_dims_per_leaf(kernel_)
                );
            }

            /// @brief `prime_leaf_cache` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
            [[nodiscard]] std::expected<void, GprError> prime_leaf_cache(std::span<const double> params)
            {
                auto& core = buffers_.core;
                return detail::LeafCacheOps::prime(
                    leaf_cache_, detail::distance_num_leaves(kernel_), core.order(),
                    detail::distance_ard_dims_per_leaf(kernel_), params,
                    [&](std::size_t leaf_idx, RfpMut<Storage> slot, std::span<Storage> s2_buf,
                        std::span<double> prev_ls, bool& s2_valid, std::size_t& inc_steps, bool commit_s2)
                {
                    return detail::distance_apply_leaf_incremental(
                        kernel_, leaf_idx, store_, x_, slot, core.nested, s2_buf, prev_ls, s2_valid, inc_steps,
                        commit_s2
                    );
                },
                    [&](std::span<const RfpRef<Storage>> views)
                {
                    return detail::distance_combine_from_leaf_grams(
                        kernel_, views, core.k_mut(), core.exp_mut(), core.nested
                    );
                }
                );
            }

            /// @brief `evaluate_leaves_incremental` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @param[in] changed_indices `changed_indices` パラメータ。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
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
                        std::span<double> prev_ls, bool& s2_valid, std::size_t& inc_steps, bool commit_s2)
                {
                    return detail::distance_apply_leaf_incremental(
                        kernel_, leaf_idx, store_, x_, slot, core.nested, s2_buf, prev_ls, s2_valid, inc_steps,
                        commit_s2
                    );
                },
                    [&](std::span<const RfpRef<Storage>> views)
                {
                    return detail::distance_combine_from_leaf_grams(
                        kernel_, views, core.k_mut(), core.exp_mut(), core.nested
                    );
                }
                );
            }

            /// @brief `can_use_direct_source_f64` を実行する。
            /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
            [[nodiscard]] bool can_use_direct_source_f64() const noexcept
            {
                const auto* src_ptr = std::get_if<const DistanceSource*>(&train_ref_);
                return (src_ptr != nullptr && !(*src_ptr)->tidy_tolerance().has_value() && !store64_.has_value());
            }

            /// @brief `prime_leaf_cache_f64` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
            [[nodiscard]] std::expected<void, GprError> prime_leaf_cache_f64(std::span<const double> params)
            {
                if (!fallback_f64_.has_value() || !leaf_cache_f64_.has_value() || !compiled64_)
                {
                    return std::unexpected(GprError::empty_input());
                }
                auto& fb = *fallback_f64_;
                auto& lc = *leaf_cache_f64_;
                const bool use_direct = can_use_direct_source_f64();
                const auto* src_holder = use_direct ? std::get_if<const DistanceSource*>(&train_ref_) : nullptr;
                const DistanceSource* src_raw = (src_holder != nullptr) ? *src_holder : nullptr;
                return detail::LeafCacheOps::prime(
                    lc, detail::distance_num_leaves(*compiled64_), fb.n,
                    detail::distance_ard_dims_per_leaf(*compiled64_), params,
                    [&](std::size_t leaf_idx, RfpMut<double> slot, std::span<double> s2_buf, std::span<double> prev_ls,
                        bool& s2_valid, std::size_t& inc_steps, bool commit_s2) -> std::expected<void, GprError>
                {
                    if (use_direct && src_raw != nullptr)
                    {
                        return detail::distance_apply_source_leaf_incremental(
                            *compiled64_, leaf_idx, *src_raw, x_f64_, slot, fb.nested, s2_buf, prev_ls, s2_valid,
                            inc_steps, commit_s2
                        );
                    }
                    if (!store64_.has_value())
                    {
                        return std::unexpected(GprError::empty_input());
                    }
                    return detail::distance_apply_leaf_incremental(
                        *compiled64_, leaf_idx, *store64_, x_f64_, slot, fb.nested, s2_buf, prev_ls, s2_valid,
                        inc_steps, commit_s2
                    );
                },
                    [&](std::span<const RfpRef<double>> views)
                {
                    return detail::distance_combine_from_leaf_grams(
                        *compiled64_, views, fb.k_mut(), fb.exp_mut(), fb.nested
                    );
                }
                );
            }

            /// @brief `evaluate_leaves_incremental_f64` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @param[in] changed_indices `changed_indices` パラメータ。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
            [[nodiscard]] std::expected<void, GprError> evaluate_leaves_incremental_f64(
                std::span<const double> params, std::span<const std::size_t> changed_indices
            )
            {
                if (!fallback_f64_.has_value() || !leaf_cache_f64_.has_value() || !compiled64_)
                {
                    return std::unexpected(GprError::empty_input());
                }
                auto& fb = *fallback_f64_;
                auto& lc = *leaf_cache_f64_;
                const bool use_direct = can_use_direct_source_f64();
                const auto* src_holder = use_direct ? std::get_if<const DistanceSource*>(&train_ref_) : nullptr;
                const DistanceSource* src_raw = (src_holder != nullptr) ? *src_holder : nullptr;
                return detail::LeafCacheOps::evaluate_incremental(
                    lc, detail::distance_num_leaves(*compiled64_), fb.n,
                    detail::distance_ard_dims_per_leaf(*compiled64_), params, changed_indices,
                    compiled64_->num_params(), [&](std::size_t param_idx)
                { return detail::distance_leaf_index_for_param(*compiled64_, param_idx); }, dim(), false,
                    [&](std::size_t leaf_idx, RfpMut<double> slot, std::span<double> s2_buf, std::span<double> prev_ls,
                        bool& s2_valid, std::size_t& inc_steps, bool commit_s2) -> std::expected<void, GprError>
                {
                    if (use_direct && src_raw != nullptr)
                    {
                        return detail::distance_apply_source_leaf_incremental(
                            *compiled64_, leaf_idx, *src_raw, x_f64_, slot, fb.nested, s2_buf, prev_ls, s2_valid,
                            inc_steps, commit_s2
                        );
                    }
                    if (!store64_.has_value())
                    {
                        return std::unexpected(GprError::empty_input());
                    }
                    return detail::distance_apply_leaf_incremental(
                        *compiled64_, leaf_idx, *store64_, x_f64_, slot, fb.nested, s2_buf, prev_ls, s2_valid,
                        inc_steps, commit_s2
                    );
                },
                    [&](std::span<const RfpRef<double>> views)
                {
                    return detail::distance_combine_from_leaf_grams(
                        *compiled64_, views, fb.k_mut(), fb.exp_mut(), fb.nested
                    );
                }
                );
            }

            /// @brief `evaluate_f32_direct_with_fallback` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @param[in] use_incremental `use_incremental` パラメータ。
            /// @param[in] changed_indices `changed_indices` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> evaluate_f32_direct_with_fallback(
                std::span<const double> params, bool use_incremental, std::span<const std::size_t> changed_indices
            )
            {
                auto mll = factor_and_mll();
                if (mll.has_value())
                {
                    hysteresis_.record_f32_success();
                    if (enable_leaf_cache_ && !leaf_cache_f32_active_)
                    {
                        leaf_cache_f64_.reset();
                        if (init_leaf_cache().has_value())
                        {
                            leaf_cache_f32_active_ = true;
                        }
                    }
                    last_factor_.record(params, *mll);
                    return mll;
                }
                if (mll.error().code() == GprErrorCode::CholeskyFailed)
                {
                    hysteresis_.record_f32_cholesky_failure();
                    return evaluate_f64_fallback(params, use_incremental, changed_indices);
                }
                return mll;
            }

            /// @brief `evaluate_f64_fallback` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @param[in] use_incremental `use_incremental` パラメータ。
            /// @param[in] changed_indices `changed_indices` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> evaluate_f64_fallback(
                std::span<const double> params, bool use_incremental, std::span<const std::size_t> changed_indices
            )
            {
                if (!compiled64_)
                {
                    compiled64_ =
                        std::make_shared<CompiledDistanceKernel<double>>(kernel_spec_.template compile<double>());
                }
                const bool use_direct = can_use_direct_source_f64();
                if (!use_direct && !store64_.has_value())
                {
                    std::expected<CheckedDistanceStore<double>, GprError> built =
                        std::unexpected(GprError::empty_input());
                    if (const auto* src_ptr = std::get_if<const DistanceSource*>(&train_ref_))
                    {
                        built = detail::make_distance_store(*compiled64_, **src_ptr, shape_, true);
                    }
                    else
                    {
                        built = detail::promote_store_to_double(
                            *compiled64_, *std::get<const CheckedDistanceStore<Storage>*>(train_ref_)
                        );
                    }
                    if (!built.has_value())
                    {
                        return std::unexpected(std::move(built).error());
                    }
                    store64_ = std::move(*built);
                }
                if (!fallback_f64_.has_value())
                {
                    fallback_f64_.emplace();
                }
                if (auto ens = fallback_f64_->ensure(y_f64_.size(), compiled64_->nested_depth()); !ens.has_value())
                {
                    return std::unexpected(std::move(ens).error());
                }
                if (auto set = detail::apply_kernel_and_likelihood_params(*compiled64_, likelihood_, params);
                    !set.has_value())
                {
                    return std::unexpected(std::move(set).error());
                }

                if (enable_leaf_cache_ && hysteresis_.prefer_f64)
                {
                    if (!leaf_cache_f64_.has_value())
                    {
                        // ピークメモリを抑えるため float 側 LeafCache を解放してから倍精度 LeafCache を遅延確保する。
                        leaf_cache_ = LeafCache<Storage>{};
                        leaf_cache_f32_active_ = false;
                        leaf_cache_f64_.emplace();
                        if (auto rs = leaf_cache_f64_->resize_rfp(
                                detail::distance_num_leaves(*compiled64_), fallback_f64_->n,
                                detail::distance_ard_dims_per_leaf(*compiled64_)
                            );
                            !rs.has_value())
                        {
                            leaf_cache_f64_.reset();
                        }
                    }
                    if (leaf_cache_f64_.has_value())
                    {
                        auto eval_res = use_incremental ? evaluate_leaves_incremental_f64(params, changed_indices)
                                                        : prime_leaf_cache_f64(params);
                        if (!eval_res.has_value())
                        {
                            return std::unexpected(std::move(eval_res).error());
                        }
                        if (!fallback_f64_.has_value() || !leaf_cache_f64_.has_value())
                        {
                            return std::unexpected(GprError::empty_input());
                        }
                        last_eval_used_f64_leaf_cache_ = true;
                        auto mll = detail::factor_assembled_k_rfp_and_mll<double>(likelihood_, y_f64_, *fallback_f64_);
                        if (mll.has_value() && !detail::LeafCacheOps::has_ard_incremental_drift(*leaf_cache_f64_))
                        {
                            last_f64_factor_.record(params, *mll);
                        }
                        else
                        {
                            last_f64_factor_.invalidate();
                        }
                        return mll;
                    }
                }

                auto k = use_direct
                    ? detail::distance_apply_source_rfp(
                          *compiled64_, **std::get_if<const DistanceSource*>(&train_ref_), x_f64_,
                          fallback_f64_->k_mut(), fallback_f64_->exp_mut(), fallback_f64_->nested
                      )
                    : compiled64_->apply(
                          *store64_, x_f64_, fallback_f64_->k_mut(), fallback_f64_->exp_mut(), fallback_f64_->nested
                      );
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                // buffers_.core.k_matrix には有効な float 因子が入らないため last_factor_ は更新しない。
                auto mll = detail::factor_assembled_k_rfp_and_mll<double>(likelihood_, y_f64_, *fallback_f64_);
                if (mll.has_value())
                {
                    last_f64_factor_.record(params, *mll);
                }
                return mll;
            }

            /// @brief `factor_assembled_or_f64_fallback` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @param[in] use_incremental `use_incremental` パラメータ。
            /// @param[in] changed_indices `changed_indices` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> factor_assembled_or_f64_fallback(
                std::span<const double> params, bool use_incremental, std::span<const std::size_t> changed_indices
            )
            {
                auto mll = detail::factor_assembled_k_rfp_and_mll<float>(likelihood_, y_, buffers_.core);
                if (mll.has_value())
                {
                    hysteresis_.record_f32_success();
                    last_factor_.record(params, *mll);
                    return mll;
                }
                if (mll.error().code() == GprErrorCode::CholeskyFailed)
                {
                    hysteresis_.record_f32_cholesky_failure();
                    return evaluate_f64_fallback(params, use_incremental, changed_indices);
                }
                return mll;
            }

            /// @brief `factor_and_mll` を実行する。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> factor_and_mll()
            {
                auto& core = buffers_.core;
                if (auto ok = ensure_value_scratch(); !ok.has_value())
                {
                    return std::unexpected(std::move(ok).error());
                }
                if (auto k = kernel_.apply(store_, x_, core.k_mut(), core.exp_mut(), core.nested); !k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return detail::factor_assembled_k_rfp_and_mll<float>(likelihood_, y_, core);
            }

            /// @brief `kernel_` を保持するメンバまたは定数。
            CompiledDistanceKernel<Storage>& kernel_;
            /// @brief 最適化対象のノイズ分散を保持する尤度。
            GaussianLikelihood& likelihood_;
            /// @brief 倍精度フォールバック用の距離カーネル仕様。
            const DistanceKernel<C>& kernel_spec_;
            /// @brief 倍精度ストア遅延構築用の学習距離テーブル参照。
            detail::DistanceTableRef<Storage> train_ref_;
            /// @brief 検証済み距離テーブル形状。
            const detail::DistanceTableShape& shape_;
            /// @brief 検証済みの提供距離テーブル。
            const CheckedDistanceStore<Storage>& store_;
            /// @brief オプションの学習点 (with-points モード)。
            std::optional<MatrixRef<Storage>> x_;
            /// @brief 標準化済みの学習目的変数。
            std::span<const Storage> y_;
            /// @brief 倍精度フォールバック用のオプション学習点。
            std::optional<MatrixRef<double>> x_f64_;
            /// @brief 倍精度フォールバック用の変換済み学習目的変数。
            std::span<const double> y_f64_;
            /// @brief 遅延構築・再利用される倍精度コンパイル済み距離カーネル。
            std::shared_ptr<CompiledDistanceKernel<double>>& compiled64_;
            /// @brief 遅延構築・再利用される倍精度検証済み距離ストア。
            std::optional<CheckedDistanceStore<double>>& store64_;
            /// @brief 共有学習バッファ。
            FitBuffers& buffers_;
            /// @brief リーフ単位のグラム行列および ARD 差分キャッシュが有効な場合に true。
            bool enable_leaf_cache_{false};
            /// @brief float 側 LeafCache が現在確保・有効な場合に true。
            bool leaf_cache_f32_active_{false};
            /// @brief 直前の評価が倍精度 LeafCache を使用した場合に true。
            bool last_eval_used_f64_leaf_cache_{false};
            /// @brief 共有のリーフ単位グラム行列および ARD $s^2$ 差分キャッシュ。
            LeafCache<Storage> leaf_cache_;
            /// @brief 倍精度フォールバック連続時に遅延確保される倍精度リーフキャッシュ。
            std::optional<LeafCache<double>> leaf_cache_f64_;
            /// @brief buffers_.core 内の現在の因子に対応するパラメータおよび MLL のスナップショット。
            detail::LastFactorTracker last_factor_;
            /// @brief fallback_f64_ 内の現在の倍精度因子に対応するパラメータおよび MLL のスナップショット。
            detail::LastFactorTracker last_f64_factor_;
            /// @brief float 試行スキップと周期プローブ復帰のヒステリシス制御。
            detail::FloatFallbackHysteresis hysteresis_;
            /// @brief float 分解失敗時にのみ遅延確保される倍精度 RFP ワークスペース。
            std::optional<detail::DoubleFallbackWorkspace> fallback_f64_;
        };

        /// @brief 混合精度ポリシー下での提供距離モデル向け反復改良線形システム。
        /// @details float 因子で倍精度残差を補正する。PromoteStorage は格納された float 行列から残差を評価し、
        /// ReevaluateKernel は倍精度テーブルから構築された厳密な倍精度グラム行列から残差を評価する。
        /// 採択判定とフォールバックは常に厳密な倍精度システムを使用する。
        struct DistanceRefineAdapter
        {
            /// @brief `kernel64` を保持するメンバまたは定数。
            const CompiledDistanceKernel<double>& kernel64;
            /// @brief `store64` を保持するメンバまたは定数。
            const CheckedDistanceStore<double>& store64;
            /// @brief `x64` を保持するメンバまたは定数。
            std::optional<MatrixRef<double>> x64;
            /// @brief `n_train` を保持するメンバまたは定数。
            std::size_t n_train;
            /// @brief `row_abs` を保持するメンバまたは定数。
            std::vector<double> row_abs;
            /// @brief `sum` を保持するメンバまたは定数。
            std::vector<double> sum;
            /// @brief `upper_sum` を保持するメンバまたは定数。
            std::vector<double> upper_sum;
            /// @brief `diag_term` を保持するメンバまたは定数。
            std::vector<double> diag_term;
            /// @brief `upper_abs` を保持するメンバまたは定数。
            std::vector<double> upper_abs;
            /// @brief `diag_abs` を保持するメンバまたは定数。
            std::vector<double> diag_abs;
            /// @brief `k_block` を保持するメンバまたは定数。
            std::vector<double> k_block;
            /// @brief `scratch_block` を保持するメンバまたは定数。
            std::vector<double> scratch_block;
            /// @brief `dist_block` を保持するメンバまたは定数。
            std::vector<double> dist_block;
            /// @brief `nested64` を保持するメンバまたは定数。
            NestedBuffers<double> nested64;

            /// @brief `DistanceRefineAdapter` インスタンスを構築する。
            /// @param[in] k64 `k64` パラメータ。
            /// @param[in] s64 `s64` パラメータ。
            /// @param[in] x 入力特徴量座標ビュー。
            /// @param[in] n 標本数または正方行列の次数。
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

            /// @brief `matvec_and_inf_norm` を実行する。
            /// @param[in] v `v` パラメータ。
            /// @param[in,out] out_bv `out_bv` パラメータ。
            /// @param[in] compute_b_inf `compute_b_inf` パラメータ。
            /// @param[in] diag_offset `diag_offset` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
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

            /// @brief `release_scratch` を実行する。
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

            /// @brief `eval_full_rfp` を実行する。
            /// @param[in,out] gram_mut `gram_mut` パラメータ。
            /// @param[in,out] scratch_mut `scratch_mut` パラメータ。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
            [[nodiscard]] std::expected<void, GprError> eval_full_rfp(
                RfpMut<double> gram_mut, RfpMut<double> scratch_mut
            ) const
            {
                auto nst = kernel64.make_rfp_nested_buffers(n_train);
                return kernel64.apply(store64, x64, gram_mut, scratch_mut, nst);
            }
        };

        /// @brief `DistanceRefineSystem` の型エイリアスまたはスコープ導入宣言。
        using DistanceRefineSystem = detail::MixedRefineSystem<DistanceRefineAdapter>;

        /// @brief 事前組み立て済み倍精度 RFP グラム行列を用いる高速反復改良アダプタ。
        /// @details CheckedDistanceStore<double>（d 次元分の全コピー）を構築せず、DistanceSource から
        /// 1 パスで組み立てた単一の倍精度 RFP グラム行列上で対称行列ベクトル積を実行する。
        struct PreassembledRfpRefineAdapter
        {
            /// @brief `k64_rfp` を保持するメンバまたは定数。
            std::vector<double> k64_rfp;
            /// @brief `n_train` を保持するメンバまたは定数。
            std::size_t n_train;
            /// @brief `row_abs` を保持するメンバまたは定数。
            std::vector<double> row_abs;

            /// @brief `PreassembledRfpRefineAdapter` インスタンスを構築する。
            /// @param[in] gram_rfp `gram_rfp` パラメータ。
            /// @param[in] n 標本数または正方行列の次数。
            PreassembledRfpRefineAdapter(std::vector<double>&& gram_rfp, std::size_t n) :
                k64_rfp(std::move(gram_rfp)),
                n_train(n),
                row_abs(n, 0.0)
            {
            }

            /// @brief `matvec_and_inf_norm` を実行する。
            /// @param[in] v `v` パラメータ。
            /// @param[in,out] out_bv `out_bv` パラメータ。
            /// @param[in] compute_b_inf `compute_b_inf` パラメータ。
            /// @param[in] diag_offset `diag_offset` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> matvec_and_inf_norm(
                std::span<const double> v, std::span<double> out_bv, bool compute_b_inf, double diag_offset
            )
            {
                const std::size_t n = n_train;
                if (n == 0U || k64_rfp.size() < rfp_size(n))
                {
                    return std::unexpected(GprError::empty_input());
                }
                // 通常下三角 RFP の 3 ブロック (T11 下三角対称・A21 矩形・T22 上三角対称) 上で MKL BLAS-2
                // を直接適用する。
                const std::size_t n1 = (n + 1U) / 2U;
                const std::size_t k_half = n / 2U;
                const bool is_odd = (n & 1U) != 0U;
                const std::size_t lda = is_odd ? n : (n + 1U);
                const double* const base = k64_rfp.data();
                const double* const a11 = is_odd ? base : (base + 1U);
                const double* const a21 = is_odd ? (base + n1) : (base + k_half + 1U);
                const double* const t22 = is_odd ? (base + n) : base;

                for (std::size_t i = 0U; i < n; ++i)
                {
                    out_bv[i] = diag_offset * v[i];
                }
                detail::blas_symv_lower(n1, 1.0, a11, lda, v.data(), 1.0, out_bv.data());
                if (k_half > 0U)
                {
                    detail::blas_symv_upper(k_half, 1.0, t22, lda, v.data() + n1, 1.0, out_bv.data() + n1);
                    detail::blas_gemv(false, k_half, n1, 1.0, a21, lda, v.data(), 1.0, out_bv.data() + n1);
                    detail::blas_gemv(true, k_half, n1, 1.0, a21, lda, v.data() + n1, 1.0, out_bv.data());
                }

                double b_inf = 0.0;
                if (compute_b_inf)
                {
                    if (row_abs.size() < n)
                    {
                        row_abs.resize(n);
                    }
                    std::ranges::fill(row_abs, 0.0);
                    const RfpRef<double> k_ref(k64_rfp.data(), n);
                    for (std::size_t s = 0U; s < n; ++s)
                    {
                        const auto sl = detail::rfp_slice(k_ref, s);
                        const std::size_t a = sl.anchor;
                        const std::size_t p0 = sl.partner_begin;
                        double abs_a = 0.0;
                        for (std::size_t idx = 0U; idx < sl.len; ++idx)
                        {
                            if (idx == sl.diag_pos)
                            {
                                abs_a += std::abs(sl.ptr[idx] + diag_offset);
                            }
                            else
                            {
                                const double av = std::abs(sl.ptr[idx]);
                                abs_a += av;
                                row_abs[p0 + idx] += av;
                            }
                        }
                        row_abs[a] += abs_a;
                    }
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        b_inf = std::max(b_inf, row_abs[i]);
                    }
                }
                return b_inf;
            }

            /// @brief `release_scratch` を実行する。
            void release_scratch() noexcept { std::vector<double>{}.swap(row_abs); }

            /// @brief `eval_full_rfp` を実行する。
            /// @param[in,out] gram_mut `gram_mut` パラメータ。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
            [[nodiscard]] std::expected<void, GprError> eval_full_rfp(
                RfpMut<double> gram_mut, RfpMut<double> /*scratch_mut*/
            ) const
            {
                const std::size_t rlen = rfp_size(n_train);
                if (gram_mut.order() != n_train || k64_rfp.size() < rlen)
                {
                    return std::unexpected(GprError::length_mismatch("RFP buffer size mismatch"));
                }
                std::copy_n(k64_rfp.data(), rlen, gram_mut.data());
                return {};
            }
        };

        /// @brief `PreassembledDistanceRefineSystem` の型エイリアスまたはスコープ導入宣言。
        using PreassembledDistanceRefineSystem = detail::MixedRefineSystem<PreassembledRfpRefineAdapter>;

        /// @brief 距離ベース GPR 学習向けに準備された検証済み入力および有効な float 距離ストア。
        struct PreparedDistanceInputs
        {
            /// @brief `n` を保持するメンバまたは定数。
            std::size_t n = 0U;
            /// @brief `d` を保持するメンバまたは定数。
            std::size_t d = 0U;
            /// @brief `compiled` を保持するメンバまたは定数。
            std::shared_ptr<CompiledDistanceKernel<float>> compiled;
            /// @brief `shape` を保持するメンバまたは定数。
            detail::DistanceTableShape shape{};
            /// @brief `y_raw_f64` を保持するメンバまたは定数。
            std::vector<double> y_raw_f64;
            /// @brief `x_f64` を保持するメンバまたは定数。
            std::vector<double> x_f64;
            /// @brief `local_store` を保持するメンバまたは定数。
            std::optional<CheckedDistanceStore<float>> local_store;
        };

        /// @brief 学習目的変数・オプション座標・距離テーブルを契約順序で検証する。
        /// @tparam C 距離カーネルの座標有無タグ型。
        /// @param[in] cfg トレーナー構成パラメータ。
        /// @param[in] train 学習用の距離入力指定。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[in] y 目的変数ベクトル。
        /// @return 成功時は計算結果、失敗時は `GprError`。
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

            // 検証順序 (各フェーズはエラーコード契約の順): 空引数、値を読み取らない提供テーブルの構造
            // (スロット・空性・サイズ積・形状)、テーブル次数に対する長さ、次元、目的変数と座標の
            // 有限性、そして最後にテーブル値。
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
                    return std::unexpected(GprError::length_mismatch("training point rows must match the table order"));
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

        /// @brief 入力変換 (WithPoints 時) および目的変数変換を学習し、変換済み学習バッファを構築する。
        /// @tparam C 距離カーネルの座標有無タグ型。
        /// @param[in] cfg トレーナー構成パラメータ。
        /// @param[in,out] x_f64 倍精度に昇格された入力特徴量データ。
        /// @param[in,out] payload 学習済みモデル状態を保持するペイロード。
        /// @param[in,out] y_f64 倍精度の目的変数スパン。
        /// @param[in,out] y_storage ストレージ精度に変換された目的変数バッファ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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
                payload.input_transform = std::shared_ptr<const transform::FittedInputTransform>(std::move(*fitted_in));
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
            payload.target_transform = std::shared_ptr<const transform::FittedTargetTransform>(std::move(*fitted_tgt));
            y_storage.resize(payload.n_train);
            payload.y_transformed.resize(payload.n_train);
            for (std::size_t i = 0; i < payload.n_train; ++i)
            {
                y_storage[i] = static_cast<Storage>(y_f64[i]);
                payload.y_transformed[i] = static_cast<Refine>(y_f64[i]);
            }
            return {};
        }

        /// @brief ハイパーパラメータ最適化 (または固定パラメータ初期化) の結果。
        struct DistanceOptOutcome
        {
            /// @brief `opt_res` を保持するメンバまたは定数。
            optimizer::OptimizerResult opt_res;
            /// @brief `final_mll` を保持するメンバまたは定数。
            double final_mll = 0.0;
            /// @brief `has_unshifted_opt_factor` を保持するメンバまたは定数。
            bool has_unshifted_opt_factor = false;
            /// @brief `has_f64_opt_factor` を保持するメンバまたは定数。
            bool has_f64_opt_factor = false;
            /// @brief `f64_l_factor` を保持するメンバまたは定数。
            std::vector<double> f64_l_factor;
            /// @brief `f64_alpha` を保持するメンバまたは定数。
            std::vector<double> f64_alpha;
        };

        /// @brief float RFP 目的関数 (分解失敗時は倍精度へ自動フォールバック)
        /// に対してハイパーパラメータ最適化を実行し、 カーネル/尤度パラメータを同期する。
        /// @tparam C 距離カーネルの座標有無タグ型。
        /// @param[in] cfg トレーナー構成パラメータ。
        /// @param[in] train 学習用の距離入力指定。
        /// @param[in] shape 距離テーブルの行列形状メタデータ。
        /// @param[in,out] compiled コンパイル済みカーネルインスタンス。
        /// @param[in] active_store 評価に使用する有効な距離ストア。
        /// @param[in] x_ref 入力特徴量座標の参照ビュー。
        /// @param[in] y_storage ストレージ精度に変換された目的変数バッファ。
        /// @param[in] x_f64_ref 倍精度入力特徴量座標の参照ビュー。
        /// @param[in] y_f64 倍精度の目的変数スパン。
        /// @param[in,out] compiled64 倍精度フォールバック用のコンパイル済みカーネル。
        /// @param[in,out] store64 倍精度の検証済み距離ストア。
        /// @param[in,out] buffers 学習および分解用のワークスペースバッファ。
        /// @param[in,out] payload 学習済みモデル状態を保持するペイロード。
        /// @param[in] optimize_cb `optimize_cb` パラメータ。
        /// @param[in,out] optimize_ctx `optimize_ctx` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<DistanceOptOutcome, GprError> optimize_distance_hyperparameters(
            const detail::DistanceTrainConfig<C>& cfg,
            detail::DistanceTableRef<float> train,
            const detail::DistanceTableShape& shape,
            CompiledDistanceKernel<float>& compiled,
            const CheckedDistanceStore<float>& active_store,
            std::optional<MatrixRef<float>> x_ref,
            std::span<const float> y_storage,
            std::optional<MatrixRef<double>> x_f64_ref,
            std::span<const double> y_f64,
            std::shared_ptr<CompiledDistanceKernel<double>>& compiled64,
            std::optional<CheckedDistanceStore<double>>& store64,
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
                DistanceObjective<C> obj(
                    compiled, likelihood, cfg.kernel, train, shape, active_store, x_ref, y_storage, x_f64_ref, y_f64,
                    compiled64, store64, buffers, cfg.use_change_indices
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
                    else if (obj.matches_last_f64_factor(outcome.opt_res.params))
                    {
                        outcome.final_mll = obj.last_f64_mll();
                        outcome.f64_l_factor = obj.take_fallback_l_f64();
                        outcome.f64_alpha = obj.take_fallback_alpha();
                        outcome.has_f64_opt_factor = true;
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
            if (auto lp =
                    payload.likelihood.set_params(std::span<const double>(outcome.opt_res.params.data() + nk, 1U));
                !lp.has_value())
            {
                return std::unexpected(std::move(lp).error());
            }
            return outcome;
        }

        /// @brief 倍精度カーネル再評価による反復改良 (および必要に応じた自動 f64 RFP フォールバック) を実行する。
        /// @tparam C 距離カーネルの座標有無タグ型。
        /// @param[in] cfg トレーナー構成パラメータ。
        /// @param[in] train 学習用の距離入力指定。
        /// @param[in] shape 距離テーブルの行列形状メタデータ。
        /// @param[in,out] compiled コンパイル済みカーネルインスタンス。
        /// @param[in,out] local_store ローカルに構築された距離ストア。
        /// @param[in] active_store 評価に使用する有効な距離ストア。
        /// @param[in] x_ref 入力特徴量座標の参照ビュー。
        /// @param[in,out] x_f64 倍精度に昇格された入力特徴量データ。
        /// @param[in] y_f64 倍精度の目的変数スパン。
        /// @param[in,out] y_storage ストレージ精度に変換された目的変数バッファ。
        /// @param[in,out] compiled64 倍精度フォールバック用のコンパイル済みカーネル。
        /// @param[in,out] store64 倍精度の検証済み距離ストア。
        /// @param[in,out] buffers 学習および分解用のワークスペースバッファ。
        /// @param[in,out] outcome `outcome` パラメータ。
        /// @param[in,out] payload 学習済みモデル状態を保持するペイロード。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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
            std::shared_ptr<CompiledDistanceKernel<double>>& compiled64,
            std::optional<CheckedDistanceStore<double>>& store64,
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
            // 倍精度改良ストアの構築および反復改良の実行前に、学習専用バッファを解放する。
            std::vector<Storage>{}.swap(y_storage);

            if (!compiled64)
            {
                compiled64 = std::make_shared<CompiledDistanceKernel<double>>(cfg.kernel.template compile<double>());
            }
            if (auto sp = compiled64->set_params(std::span<const double>(outcome.opt_res.params.data(), nk));
                !sp.has_value())
            {
                return std::unexpected(std::move(sp).error());
            }

            if (cfg.optimize && outcome.has_f64_opt_factor)
            {
                std::vector<Storage>{}.swap(buffers.core.k_matrix);
                std::vector<Storage>{}.swap(buffers.core.rhs);
                std::vector<Storage>{}.swap(buffers.core.exp_buf);
                buffers.core.nested = NestedBuffers<Storage>{};
                payload.l_factor_f64.owned = std::move(outcome.f64_l_factor);
                payload.alpha = std::move(outcome.f64_alpha);
                payload.refinement_summary = RefinementSummary{
                    .status = RefinementStatus::FloatFactorFailed,
                    .iterations = 0U,
                    .final_relative_residual = 0.0,
                };
                payload.compiled64 = std::move(compiled64);
                if constexpr (with_points)
                {
                    payload.x_train_f64 = std::move(x_f64);
                }
                return {};
            }

            std::optional<MatrixRef<double>> x64;
            if constexpr (with_points)
            {
                x64 = MatrixRef<double>(x_f64.data(), n, d, n);
            }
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

                const double diag_offset = payload.likelihood.noise_variance();
                auto run_fast_refine = [&](auto& sys) -> std::expected<void, GprError>
                {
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
                        return {};
                    }
                    if (summary.error().code() != GprErrorCode::CholeskyFailed)
                    {
                        return std::unexpected(std::move(summary).error());
                    }
                    last_chol_err = std::move(summary).error();
                    return {};
                };

                const auto* src_ptr = std::get_if<const DistanceSource*>(&train);
                if (src_ptr != nullptr && !store64.has_value() && !(*src_ptr)->tidy_tolerance().has_value())
                {
                    auto rlen = checked_rfp_size(n);
                    if (!rlen.has_value())
                    {
                        return std::unexpected(std::move(rlen).error());
                    }
                    std::vector<double> k64_rfp(*rlen, 0.0);
                    std::vector<double> scratch_rfp(*rlen, 0.0);
                    auto nst = compiled64->make_rfp_nested_buffers(n);
                    if (auto ap = detail::distance_apply_source_rfp(
                            *compiled64, **src_ptr, x64, RfpMut<double>(k64_rfp.data(), n),
                            RfpMut<double>(scratch_rfp.data(), n), nst
                        );
                        !ap.has_value())
                    {
                        return std::unexpected(std::move(ap).error());
                    }
                    std::vector<double>{}.swap(scratch_rfp);
                    nst = NestedBuffers<double>{};
                    PreassembledDistanceRefineSystem sys(
                        PreassembledRfpRefineAdapter(std::move(k64_rfp), n), y_f64, buffers.core.k_matrix, diag_offset
                    );
                    if (auto rr = run_fast_refine(sys); !rr.has_value())
                    {
                        return std::unexpected(std::move(rr).error());
                    }
                }
                else
                {
                    auto s64 = ensure_store64();
                    if (!s64.has_value())
                    {
                        return std::unexpected(std::move(s64).error());
                    }
                    DistanceRefineSystem sys(
                        DistanceRefineAdapter(*compiled64, **s64, x64, n), y_f64, buffers.core.k_matrix, diag_offset
                    );
                    if (auto rr = run_fast_refine(sys); !rr.has_value())
                    {
                        return std::unexpected(std::move(rr).error());
                    }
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

                    auto chol_try = linalg::rfp::rfp_try_cholesky_in_place(
                        buffers.core.k_mut(), linalg::detail::FactorValidation::AlreadyValidated
                    );
                    if (!chol_try.has_value())
                    {
                        return std::unexpected(std::move(chol_try).error());
                    }

                    // 倍精度ストアの構築・使用前に、float 評価スクラッチおよび未保持のローカルテーブルを解放する。
                    std::vector<Storage>{}.swap(buffers.core.exp_buf);
                    buffers.core.nested = NestedBuffers<Storage>{};
                    if (!cfg.retain_distances && std::holds_alternative<const DistanceSource*>(train))
                    {
                        local_store.reset();
                        active_store = nullptr;
                    }

                    auto run_nonfast_refine = [&](auto& sys) -> std::expected<void, GprError>
                    {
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
                            return {};
                        }
                        if (fin.error().code() != GprErrorCode::CholeskyFailed)
                        {
                            return std::unexpected(std::move(fin).error());
                        }
                        last_chol_err = GprError::cholesky_failed(n, CholeskyStage::Fit);
                        return {};
                    };

                    const auto* src_ptr = std::get_if<const DistanceSource*>(&train);
                    if (src_ptr != nullptr && !store64.has_value() && !(*src_ptr)->tidy_tolerance().has_value())
                    {
                        std::vector<double> k64_rfp(*rfp_len, 0.0);
                        std::vector<double> scratch_rfp(*rfp_len, 0.0);
                        auto nst = compiled64->make_rfp_nested_buffers(n);
                        if (auto ap = detail::distance_apply_source_rfp(
                                *compiled64, **src_ptr, x64, RfpMut<double>(k64_rfp.data(), n),
                                RfpMut<double>(scratch_rfp.data(), n), nst
                            );
                            !ap.has_value())
                        {
                            return std::unexpected(std::move(ap).error());
                        }
                        std::vector<double>{}.swap(scratch_rfp);
                        nst = NestedBuffers<double>{};
                        PreassembledDistanceRefineSystem sys(
                            PreassembledRfpRefineAdapter(std::move(k64_rfp), n), y_f64, buffers.core.k_matrix,
                            diag_offset
                        );
                        if (auto rr = run_nonfast_refine(sys); !rr.has_value())
                        {
                            return std::unexpected(std::move(rr).error());
                        }
                    }
                    else
                    {
                        auto s64 = ensure_store64();
                        if (!s64.has_value())
                        {
                            return std::unexpected(std::move(s64).error());
                        }
                        DistanceRefineSystem sys(
                            DistanceRefineAdapter(*compiled64, **s64, x64, n), y_f64, buffers.core.k_matrix, diag_offset
                        );
                        if (auto rr = run_nonfast_refine(sys); !rr.has_value())
                        {
                            return std::unexpected(std::move(rr).error());
                        }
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

    /// @brief 提供距離ガウス過程モデルを学習し、その学習済みペイロードを構築する。
    /// @return 学習済みペイロード、または GprError。
    /// @tparam C 距離カーネルの座標有無タグ型。
    /// @param[in] cfg トレーナー構成パラメータ。
    /// @param[in] train 学習用の距離入力指定。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[in] y 目的変数ベクトル。
    /// @param[in] optimize_cb `optimize_cb` パラメータ。
    /// @param[in,out] optimize_ctx `optimize_ctx` パラメータ。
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

        std::optional<MatrixRef<double>> x_f64_ref;
        if constexpr (with_points)
        {
            x_f64_ref = MatrixRef<double>(prepared->x_f64.data(), prepared->n, prepared->d, prepared->n);
        }
        std::shared_ptr<CompiledDistanceKernel<double>> compiled64;
        std::optional<CheckedDistanceStore<double>> store64;

        const CheckedDistanceStore<Storage>* active_store = prepared->local_store.has_value()
            ? &*prepared->local_store
            : std::get<const CheckedDistanceStore<Storage>*>(train);
        auto outcome = optimize_distance_hyperparameters<C>(
            cfg, train, prepared->shape, *prepared->compiled, *active_store, x_ref, y_storage, x_f64_ref, y_f64,
            compiled64, store64, *buffers, payload, optimize_cb, optimize_ctx
        );
        if (!outcome.has_value())
        {
            return std::unexpected(std::move(outcome).error());
        }

        if (auto rf = refine_and_finalize_distance_factor<C>(
                cfg, train, prepared->shape, *prepared->compiled, prepared->local_store, active_store, x_ref,
                prepared->x_f64, y_f64, y_storage, compiled64, store64, *buffers, *outcome, payload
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

    template std::expected<detail::DistanceFittedPayload<DistanceOnly>, GprError> detail::train_distance_payload<
        DistanceOnly>(
        const DistanceTrainConfig<DistanceOnly>&,
        DistanceTableRef<float>,
        std::optional<PointMatrixRef>,
        TargetSpanRef,
        std::expected<optimizer::OptimizerResult, GprError> (*)(void*, optimizer::Objective&, std::span<const double>),
        void*
    );

    template std::expected<detail::DistanceFittedPayload<WithPoints>, GprError> detail::train_distance_payload<
        WithPoints>(
        const DistanceTrainConfig<WithPoints>&,
        DistanceTableRef<float>,
        std::optional<PointMatrixRef>,
        TargetSpanRef,
        std::expected<optimizer::OptimizerResult, GprError> (*)(void*, optimizer::Objective&, std::span<const double>),
        void*
    );

    /// @brief `estimate_distance_memory` を実行する。
    /// @tparam C 距離カーネルの座標有無タグ型。
    /// @param[in] cfg トレーナー構成パラメータ。
    /// @param[in] n_samples `n_samples` パラメータ。
    /// @param[in] n_features `n_features` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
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

        // すべてのスカラーおよび ARD スロットにわたるパック距離テーブル要素数。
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

        // 1. 学習データコピー: y_raw、y_f64、y_storage、y_transformed、alpha (+ x_f64、x_raw、x_train)。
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
        return detail::finalize_fit_memory_estimate(
            detail::FitMemoryCommonInputs{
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
            }
        );
    }

    template std::expected<FitMemoryEstimate, GprError> detail::estimate_distance_memory<DistanceOnly>(
        const DistanceEstimateConfig<DistanceOnly>&, std::size_t, std::size_t
    );
    template std::expected<FitMemoryEstimate, GprError> detail::estimate_distance_memory<WithPoints>(
        const DistanceEstimateConfig<WithPoints>&, std::size_t, std::size_t
    );

}  // namespace cxxgpr
