// SPDX-License-Identifier: Apache-2.0
/// @file gpr_engine.cpp
/// @brief アウトオブラインの学習、最適化目的関数、混合精度反復改良、および推論エンジン。
/// @details GprObjective (オプションの差分 LeafCache 評価付き)、列ブロック化混合精度カーネル
/// 再評価・反復改良、train_or_factor_payload、および対応する 4 種すべての精度ポリシーに対して
/// 明示的実体化される学習済み推論ルーチンを実装する。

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
#include "workspace/leaf_cache_ops.hpp"
#include "workspace/predict_diagonal.hpp"

namespace cxxgpr::detail
{
    namespace
    {
        /// @brief GPR ハイパーパラメータ最適化向けの 2 階微分可能な負の対数周辺尤度目的関数。
        /// @details CompiledKernel、GaussianLikelihood、および FitBuffers を optimizer::TwiceDifferentiable
        /// インタフェースに適合させ、value_at_changes() 呼び出し時のオプション差分 LeafCache 評価をサポートする。
        class GprObjective final : public optimizer::Objective
        {
        public:
            /// @brief カーネル行列およびコレスキー因子に使用する格納スカラー型。
            using Storage = float;

            /// @brief 借用した学習バッファおよびデータに束縛された最適化目的関数を構築する。
            /// @details 最適化器から要求され、かつバッファが反復間でコレスキーワークスペースを保持できる場合にのみ
            /// 差分 LeafCache 評価を有効化する。
            /// @param[in,out] kernel 評価ごとにハイパーパラメータが更新されるコンパイル済みカーネルインスタンス。
            /// @param[in,out] likelihood 評価ごとに更新されるガウス観測ノイズ尤度。
            /// @param[in] kernel_spec 倍精度フォールバック用のカーネル仕様。
            /// @param[in] x_train Storage 精度での変換済み学習特徴量行列 (n x d)。
            /// @param[in] y_train Storage 精度での長さ n の変換済み学習目的変数。
            /// @param[in] x_train_f64 倍精度フォールバック用の変換済み学習特徴量行列 (n x d)。
            /// @param[in] y_train_f64 倍精度フォールバック用の長さ n の変換済み学習目的変数。
            /// @param[in,out] buffers 事前確保済みの学習用ワークスペースバッファ。
            /// @param[in] enable_leaf_cache 最適化器が変更パラメータインデックスを供給する場合に true。
            GprObjective(
                CompiledKernel<Storage>& kernel,
                GaussianLikelihood& likelihood,
                const KernelSpec& kernel_spec,
                MatrixRef<Storage> x_train,
                std::span<const Storage> y_train,
                MatrixRef<double> x_train_f64,
                std::span<const double> y_train_f64,
                FitBuffers& buffers,
                bool enable_leaf_cache
            ) :
                kernel_(kernel),
                likelihood_(likelihood),
                kernel_spec_(kernel_spec),
                x_train_(x_train),
                y_train_(y_train),
                x_train_f64_(x_train_f64),
                y_train_f64_(y_train_f64),
                buffers_(buffers),
                enable_leaf_cache_(enable_leaf_cache),
                leaf_cache_f32_active_(enable_leaf_cache),
                last_factor_(kernel.num_params() + likelihood.num_params()),
                last_f64_factor_(kernel.num_params() + likelihood.num_params())
            {
                // 差分更新がステップ間で行列を保持できる場合にのみ、リーフ単位のカーネルキャッシュを事前確保する。
                if (enable_leaf_cache_)
                {
                    if (!leaf_cache_.resize_rfp(kernel_.num_leaves(), x_train_.rows(), kernel_.ard_dims_per_leaf())
                            .has_value())
                    {
                        enable_leaf_cache_ = false;
                        leaf_cache_f32_active_ = false;
                    }
                }
            }

            /// @brief 無制約ハイパーパラメータの総次元数 (カーネルパラメータ数 + 対数ノイズ分散) を返す。
            /// @return 結合パラメータベクトルの長さ。
            [[nodiscard]] std::size_t dim() const noexcept override
            {
                return kernel_.num_params() + likelihood_.num_params();
            }

            /// @brief buffers_、kernel_、および likelihood_ がすでに params に対応する状態を保持している場合に true
            /// を返す。
            /// @details train_or_factor_payload() が重複分解をスキップできるよう、直前の成功した目的関数評価と
            /// 候補パラメータを std::bit_cast<std::uint64_t> でビット単位比較する。
            /// @param[in] params 長さ dim() のハイパーパラメータベクトル。
            /// @return buffers_ が params とビット一致する有効な L・alpha・MLL を保持していれば true。
            [[nodiscard]] bool matches_last_factor(std::span<const double> params) const noexcept
            {
                return last_factor_.matches(params);
            }

            /// @brief 最後の有効な分解と併せてキャッシュされた負の MLL を返す。
            /// @pre 現在のハイパーパラメータベクトルに対して matches_last_factor() が true を返していること。
            /// @return キャッシュされた負の対数周辺尤度スカラー。
            [[nodiscard]] double last_factored_mll() const noexcept { return last_factor_.last_mll(); }

            /// @brief fallback_f64_ がすでに params とビット一致する有効な倍精度 L・alpha・MLL を保持していれば true。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
            [[nodiscard]] bool matches_last_f64_factor(std::span<const double> params) const noexcept
            {
                return last_f64_factor_.matches(params) && fallback_f64_.has_value();
            }

            /// @brief 直前の倍精度フォールバック分解と併せてキャッシュされた負の MLL を返す。
            /// @return `last_f64_factored_mll` の計算結果。
            [[nodiscard]] double last_f64_factored_mll() const noexcept { return last_f64_factor_.last_mll(); }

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

            /// @brief キャッシュ済みリーフを無効化した上で、params における負の対数周辺尤度を評価する。
            /// @details カーネルおよび尤度パラメータを更新し、LeafCache が有効ならクリアして、完全な
            /// コレスキー分解と MLL 評価を実行する。
            /// @param[in] params 長さ dim() の無制約ハイパーパラメータベクトル。
            /// @return 負の対数周辺尤度スカラー、またはパラメータ不正・コレスキー失敗時は GprError。
            /// @retval GprErrorCode::LengthMismatch params.size() != dim() の場合。
            /// @retval GprErrorCode::CholeskyFailed 倍精度フォールバック後も行列分解に失敗した場合。
            [[nodiscard]] std::expected<double, GprError> value(std::span<const double> params) override
            {
                last_factor_.invalidate();
                last_f64_factor_.invalidate();
                last_eval_used_f64_leaf_cache_ = false;
                if (auto set = apply_kernel_and_likelihood_params(kernel_, likelihood_, params); !set.has_value())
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

                // 1 パスで DistanceCache を構築し、LeafCache と ARD s^2 ベースラインを初期化する。
                const std::size_t n = x_train_.rows();
                if (buffers_.core.nested.rfp_depth() < kernel_.nested_depth()
                    || buffers_.core.nested.rfp_stride() < rfp_size(n))
                {
                    buffers_.core.nested.resize_rfp(kernel_.nested_depth(), n);
                }
                if (buffers_.dist.has_value() && kernel_.reads_distances())
                {
                    if (buffers_.dist->num_points() != n || buffers_.dist->num_dims() != x_train_.cols()
                        || !buffers_.dist->has_dist())
                    {
                        if (auto ok = buffers_.dist->ensure(x_train_); !ok.has_value())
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
                return factor_from_assembled_k_and_mll(params, false, {});
            }

            /// @brief 前ステップから changed_indices のみが変化した場合に負の MLL を差分評価する。
            /// @details 変更されたカーネルリーフのみを非破壊試行モードで LeafCache 経由評価し、対角にノイズ分散を
            /// 加算して L を分解し、MLL を直接計算する（float 失敗時は倍精度へ自動フォールバックする）。
            /// @param[in] params 長さ dim() の全ハイパーパラメータベクトル。
            /// @param[in] changed_indices 直前の評価ステップから変更されたパラメータインデックス。
            /// @return 負の対数周辺尤度スカラー、またはパラメータ不正・分解失敗時は GprError。
            /// @retval GprErrorCode::LengthMismatch params.size() != dim() の場合。
            /// @retval GprErrorCode::NonFiniteKernelValue 評価された MLL が非有限の場合。
            /// @retval GprErrorCode::CholeskyFailed 倍精度フォールバック後も分解に失敗した場合。
            [[nodiscard]] std::expected<double, GprError> value_at_changes(
                std::span<const double> params, std::span<const std::size_t> changed_indices
            ) override
            {
                // LeafCache が無効な場合は完全評価へフォールバックする。
                if (!enable_leaf_cache_)
                {
                    return value(params);
                }
                last_factor_.invalidate();
                last_f64_factor_.invalidate();
                last_eval_used_f64_leaf_cache_ = false;
                if (auto set = apply_kernel_and_likelihood_params(kernel_, likelihood_, params); !set.has_value())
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

                // 影響を受けたカーネルリーフのみを非破壊試行として buffers_.core.k_mut() へ再計算する。
                const DistanceCache<Storage>* dist_ptr = buffers_.dist.has_value() ? &(*buffers_.dist) : nullptr;
                auto inc = leaf_cache_.evaluate_incremental(
                    kernel_, x_train_, dist_ptr, params, changed_indices, dim(), buffers_.core.k_mut(),
                    buffers_.core.exp_mut(), buffers_.core.nested, false
                );
                if (!inc.has_value())
                {
                    return std::unexpected(std::move(inc).error());
                }
                return factor_from_assembled_k_and_mll(params, true, changed_indices);
            }

            /// @brief 最適化器の採択結果に基づき、保留中の LeafCache 試行を確定または破棄する。
            /// @param[in] accepted 直前の提案が採択状態になった場合に true。
            void notify_candidate_accepted(bool accepted) noexcept override
            {
                if (!enable_leaf_cache_)
                {
                    return;
                }
                if (last_eval_used_f64_leaf_cache_)
                {
                    if (leaf_cache_f64_.has_value() && kernel_f64_.has_value())
                    {
                        if (auto res = leaf_cache_f64_->commit_candidate(accepted, *kernel_f64_, x_train_f64_, nullptr);
                            !res.has_value())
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
                const DistanceCache<Storage>* dist_ptr = buffers_.dist.has_value() ? &(*buffers_.dist) : nullptr;
                if (auto res = leaf_cache_.commit_candidate(accepted, kernel_, x_train_, dist_ptr); !res.has_value())
                {
                    leaf_cache_.invalidate();
                }
            }

            /// @brief カーネルおよび尤度ハイパーパラメータの最適化開区間境界を out へ書き込む。
            /// @param[out] out 長さ dim() の出力先スパン。
            /// @return 成功時は空の expected、out サイズが dim() と異なる場合は LengthMismatch。
            /// @retval GprErrorCode::LengthMismatch out.size() != kernel_.num_params() + 1 の場合。
            [[nodiscard]] std::expected<void, GprError> fill_intervals(std::span<Interval> out) const override
            {
                return fill_kernel_and_likelihood_intervals(kernel_, likelihood_, out);
            }

        private:
            /// @brief `evaluate_f32_direct_with_fallback` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @param[in] use_incremental `use_incremental` パラメータ。
            /// @param[in] changed_indices `changed_indices` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> evaluate_f32_direct_with_fallback(
                std::span<const double> params, bool use_incremental, std::span<const std::size_t> changed_indices
            )
            {
                auto res = factor_and_mll(kernel_, likelihood_, x_train_, y_train_, buffers_);
                if (res.has_value())
                {
                    hysteresis_.record_f32_success();
                    if (enable_leaf_cache_ && !leaf_cache_f32_active_)
                    {
                        leaf_cache_f64_.reset();
                        if (leaf_cache_.resize_rfp(kernel_.num_leaves(), x_train_.rows(), kernel_.ard_dims_per_leaf())
                                .has_value())
                        {
                            leaf_cache_f32_active_ = true;
                        }
                    }
                    last_factor_.record(params, *res);
                    return res;
                }
                if (res.error().code() == GprErrorCode::CholeskyFailed)
                {
                    hysteresis_.record_f32_cholesky_failure();
                    return evaluate_f64_fallback(params, use_incremental, changed_indices);
                }
                return res;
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
                if (!kernel_f64_.has_value())
                {
                    kernel_f64_.emplace(CompiledKernel<double>::from_spec(kernel_spec_));
                }
                if (!fallback_f64_.has_value())
                {
                    fallback_f64_.emplace();
                }
                if (auto ens = fallback_f64_->ensure(x_train_f64_.rows(), kernel_f64_->nested_depth());
                    !ens.has_value())
                {
                    return std::unexpected(std::move(ens).error());
                }
                if (auto set = apply_kernel_and_likelihood_params(*kernel_f64_, likelihood_, params); !set.has_value())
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
                                kernel_f64_->num_leaves(), x_train_f64_.rows(), kernel_f64_->ard_dims_per_leaf()
                            );
                            !rs.has_value())
                        {
                            leaf_cache_f64_.reset();
                        }
                    }
                    if (leaf_cache_f64_.has_value())
                    {
                        std::expected<void, GprError> eval_res;
                        if (use_incremental)
                        {
                            eval_res = leaf_cache_f64_->evaluate_incremental(
                                *kernel_f64_, x_train_f64_, nullptr, params, changed_indices, dim(),
                                fallback_f64_->k_mut(), fallback_f64_->exp_mut(), fallback_f64_->nested, false
                            );
                        }
                        else
                        {
                            eval_res = leaf_cache_f64_->prime(
                                *kernel_f64_, x_train_f64_, nullptr, params, fallback_f64_->k_mut(),
                                fallback_f64_->exp_mut(), fallback_f64_->nested
                            );
                        }
                        if (!eval_res.has_value())
                        {
                            return std::unexpected(std::move(eval_res).error());
                        }
                        last_eval_used_f64_leaf_cache_ = true;
                        auto mll = factor_assembled_k_rfp_and_mll<double>(likelihood_, y_train_f64_, *fallback_f64_);
                        if (mll.has_value() && !LeafCacheOps::has_ard_incremental_drift(*leaf_cache_f64_))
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

                if (auto ap = kernel_f64_->apply_points(
                        x_train_f64_, fallback_f64_->k_mut(), fallback_f64_->exp_mut(), fallback_f64_->nested
                    );
                    !ap.has_value())
                {
                    return std::unexpected(std::move(ap).error());
                }
                // buffers_.core.k_matrix には有効な float 因子が入らないため last_factor_ は更新しない。
                auto mll = factor_assembled_k_rfp_and_mll<double>(likelihood_, y_train_f64_, *fallback_f64_);
                if (mll.has_value())
                {
                    last_f64_factor_.record(params, *mll);
                }
                return mll;
            }

            /// @brief `factor_from_assembled_k_and_mll` を実行する。
            /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
            /// @param[in] use_incremental `use_incremental` パラメータ。
            /// @param[in] changed_indices `changed_indices` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> factor_from_assembled_k_and_mll(
                std::span<const double> params, bool use_incremental, std::span<const std::size_t> changed_indices
            )
            {
                auto mll = factor_assembled_k_rfp_and_mll<float>(likelihood_, y_train_, buffers_.core);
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

            /// @brief 最適化ステップごとに変更されるコンパイル済みカーネル評価器。
            CompiledKernel<Storage>& kernel_;
            /// @brief 最適化ステップごとに変更される観測ノイズ尤度。
            GaussianLikelihood& likelihood_;
            /// @brief 倍精度フォールバック用のカーネル仕様。
            const KernelSpec& kernel_spec_;
            /// @brief Storage 精度での変換済み学習特徴量行列 (n x d)。
            MatrixRef<Storage> x_train_;
            /// @brief Storage 精度での長さ n の変換済み学習目的変数。
            std::span<const Storage> y_train_;
            /// @brief 倍精度フォールバック用の変換済み学習特徴量行列 (n x d)。
            MatrixRef<double> x_train_f64_;
            /// @brief 倍精度フォールバック用の長さ n の変換済み学習目的変数。
            std::span<const double> y_train_f64_;
            /// @brief 共有学習用ワークスペースバッファ。
            FitBuffers& buffers_;
            /// @brief value_at_changes() 向けの差分 LeafCache 更新が有効な場合に true。
            bool enable_leaf_cache_{false};
            /// @brief float 側 LeafCache が現在確保・有効な場合に true。
            bool leaf_cache_f32_active_{false};
            /// @brief 直前の評価が倍精度 LeafCache を使用した場合に true。
            bool last_eval_used_f64_leaf_cache_{false};
            /// @brief 差分パラメータ評価を支えるリーフ単位のキャッシュ済みカーネルブロック。
            LeafCache<Storage> leaf_cache_;
            /// @brief 倍精度フォールバック連続時に遅延確保される倍精度リーフキャッシュ。
            std::optional<LeafCache<double>> leaf_cache_f64_;
            /// @brief buffers_.core 内の現在の因子に対応するパラメータおよび MLL のスナップショット。
            LastFactorTracker last_factor_;
            /// @brief fallback_f64_ 内の現在の倍精度因子に対応するパラメータおよび MLL のスナップショット。
            LastFactorTracker last_f64_factor_;
            /// @brief float 試行スキップと周期プローブ復帰のヒステリシス制御。
            FloatFallbackHysteresis hysteresis_;
            /// @brief float 分解失敗時にのみ遅延構築される倍精度コンパイル済みカーネル。
            std::optional<CompiledKernel<double>> kernel_f64_;
            /// @brief float 分解失敗時にのみ遅延確保される倍精度 RFP ワークスペース。
            std::optional<DoubleFallbackWorkspace> fallback_f64_;
        };

        /// @brief 下三角対称列パネルにより倍精度 B_f64 * v (およびオプションで ||B_f64||_inf) を
        /// 計算する。
        /// @details 1 回の求解につき fill_diag() で対角要素を明示評価し、完全な n x n 行列を実体化せずに
        /// 幅 detail::refinement_sym_block_cols(n) の下三角カーネルパネルをストリーミング処理する。
        /// @param[in] kernel_f64 倍精度コンパイル済みカーネル評価器。
        /// @param[in] x_f64 倍精度の変換済み学習特徴量 (n x d)。
        /// @param[in] diag_offset 対角要素に加算される観測ノイズ分散と採択済みジッタの合計。
        /// @param[in] v 長さ n の倍精度入力ベクトル。
        /// @param[out] out_bv 長さ n の出力行列ベクトル積 B_f64 * v。
        /// @param[in] compute_b_inf B_f64 * v と併せて ||B_f64||_inf を計算して返す場合に true。
        /// @param[in,out] diag_k キャッシュ済みカーネル対角ベクトル (空の場合は初回呼び出し時に格納)。
        /// @param[in,out] diag_scratch fill_diag() 用スクラッチバッファ。
        /// @param[in,out] k_block 再利用可能な n x block_cols 交差カーネルパネルバッファ。
        /// @param[in,out] scratch_block 再利用可能な n x block_cols カーネルスクラッチバッファ。
        /// @param[in,out] nested 再利用可能な倍精度ネスト評価バッファ。
        /// @param[in,out] lower_sum 狭義下三角の行列ベクトル積和を累積する再利用可能な長さ n バッファ。
        /// @param[in,out] upper_sum 狭義上三角の行列ベクトル積和を累積する再利用可能な長さ n バッファ。
        /// @param[in,out] diag_term 対角の行列ベクトル積項を保持する再利用可能な長さ n バッファ。
        /// @param[in,out] row_abs_sum compute_b_inf が true のとき行 l1 和を累積する再利用可能な長さ n バッファ。
        /// @param[in,out] upper_abs 狭義上三角の l1 和を累積する再利用可能な長さ n バッファ。
        /// @param[in,out] diag_abs 対角絶対値要素を保持する再利用可能な長さ n バッファ。
        /// @return compute_b_inf が true の場合は ||B_f64||_inf、そうでなければ 0.0。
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

            // WhiteKernel のような対角専用リーフも含まれるよう、主カーネル対角を 1 回評価する。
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

        /// @brief RefineSystem および Krylov 操作を実装する混合精度反復改良アダプタ。
        /// @details 高速前処理用の float コレスキー因子 L_f32 と、昇格 float 行列残差 (PromoteStorage)
        /// または列ブロック化倍精度カーネル再評価 (ReevaluateKernel) とを橋渡しする。
        struct GprRefineAdapter
        {
            /// @brief `kernel_f64` を保持するメンバまたは定数。
            CompiledKernel<double> kernel_f64;
            /// @brief `x_f64` を保持するメンバまたは定数。
            MatrixRef<double> x_f64;
            /// @brief `row_abs_buf` を保持するメンバまたは定数。
            std::vector<double> row_abs_buf;
            /// @brief `lower_sum` を保持するメンバまたは定数。
            std::vector<double> lower_sum;
            /// @brief `upper_sum` を保持するメンバまたは定数。
            std::vector<double> upper_sum;
            /// @brief `diag_term` を保持するメンバまたは定数。
            std::vector<double> diag_term;
            /// @brief `upper_abs` を保持するメンバまたは定数。
            std::vector<double> upper_abs;
            /// @brief `diag_abs` を保持するメンバまたは定数。
            std::vector<double> diag_abs;
            /// @brief `diag_k` を保持するメンバまたは定数。
            std::vector<double> diag_k;
            /// @brief `diag_scratch` を保持するメンバまたは定数。
            std::vector<double> diag_scratch;
            /// @brief `k_block` を保持するメンバまたは定数。
            std::vector<double> k_block;
            /// @brief `scratch_block` を保持するメンバまたは定数。
            std::vector<double> scratch_block;
            /// @brief `nested` を保持するメンバまたは定数。
            NestedBuffers<double> nested;

            /// @brief `GprRefineAdapter` インスタンスを構築する。
            /// @param[in] spec `spec` パラメータ。
            /// @param[in] x 入力特徴量座標ビュー。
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

            /// @brief `matvec_and_inf_norm` を実行する。
            /// @param[in] v `v` パラメータ。
            /// @param[in] av_out `av_out` パラメータ。
            /// @param[in] compute_b_inf `compute_b_inf` パラメータ。
            /// @param[in] diag_offset `diag_offset` パラメータ。
            /// @return 成功時は計算結果、失敗時は `GprError`。
            [[nodiscard]] std::expected<double, GprError> matvec_and_inf_norm(
                std::span<const double> v, std::span<double> av_out, bool compute_b_inf, double diag_offset
            )
            {
                return block_reeval_matvec(
                    kernel_f64, x_f64, diag_offset, v, av_out, compute_b_inf, diag_k, diag_scratch, k_block,
                    scratch_block, nested, row_abs_buf, lower_sum, upper_sum, diag_term, upper_abs, diag_abs
                );
            }

            /// @brief `release_scratch` を実行する。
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

            /// @brief `eval_full_rfp` を実行する。
            /// @param[in,out] a_mut `a_mut` パラメータ。
            /// @param[in,out] sc_mut `sc_mut` パラメータ。
            /// @return 成功時は空の `expected`、失敗時は `GprError`。
            [[nodiscard]] std::expected<void, GprError> eval_full_rfp(RfpMut<double> a_mut, RfpMut<double> sc_mut) const
            {
                auto nst = kernel_f64.make_rfp_nested_buffers(x_f64.rows());
                return kernel_f64.apply_points(x_f64, a_mut, sc_mut, nst);
            }
        };

        /// @brief `GprRefineSystem` の型エイリアスまたはスコープ導入宣言。
        using GprRefineSystem = MixedRefineSystem<GprRefineAdapter>;

        /// @brief `solve_mixed_reevaluate_payload` を実行する。
        /// @param[in] spec `spec` パラメータ。
        /// @param[in] kernel_f32 `kernel_f32` パラメータ。
        /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
        /// @param[in] x_f64 倍精度に昇格された入力特徴量データ。
        /// @param[in] x_f32 `x_f32` パラメータ。
        /// @param[in] y_f64 倍精度の目的変数スパン。
        /// @param[in,out] buffers 学習および分解用のワークスペースバッファ。
        /// @param[in] existing_unshifted_factor_ready `existing_unshifted_factor_ready` パラメータ。
        /// @param[out] out_alpha `out_alpha` パラメータ。
        /// @param[out] out_l_factor_f64 `out_l_factor_f64` パラメータ。
        /// @param[out] out_summary `out_summary` パラメータ。
        /// @param[in,out] in_out_mll `in_out_mll` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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

            if (auto ap =
                    kernel_f32.apply_points(x_f32, buffers.core.k_mut(), buffers.core.exp_mut(), buffers.core.nested);
                !ap.has_value())
            {
                return ap;
            }
            if (auto dg = linalg::rfp::rfp_add_to_diag(buffers.core.k_mut(), static_cast<float>(diag_offset));
                !dg.has_value())
            {
                return dg;
            }

            auto chol_try = linalg::rfp::rfp_try_cholesky_in_place(
                buffers.core.k_mut(), linalg::detail::FactorValidation::AlreadyValidated
            );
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

        /// @brief 有限性を検査しながら、ストライド付き列優先 double/float MatrixRef を密な double ベクトルへ
        /// コピーする。
        /// @details 空または null 入力を拒否し、rows * cols 乗算オーバーフローを防ぎ、@p dst へ拡張する前に
        /// すべての行列要素について NaN または Inf を検査する。
        /// @param[in] src_var 元の double または float 列優先行列ビュー。
        /// @param[out] dst rows * cols にリサイズされる連続列優先 double バッファ。
        /// @return 成功時は空の expected、不正データ時は EmptyInput・SizeOverflow・NonFiniteInput。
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

        /// @brief double または float の目的変数スパンを検証し、密な double ベクトルへ拡張コピーする。
        /// @param[in] y_var 元の double または float 目的変数スパン。
        /// @param[out] dst 出力先の double ベクトル。
        /// @return 成功時は空の expected、非有限要素があれば NonFiniteInput。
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

    /// @brief 学習入力を検証し、変換を学習し、ハイパーパラメータを最適化または分解して
    /// FittedPayload を組み立てる。
    /// @param[in] cfg 借用したトレーナー設定および変換プロトタイプ。
    /// @param[in] x double または float 精度の列優先学習特徴量行列 (n x d)。
    /// @param[in] y double または float 精度の長さ n の学習目的変数ベクトル。
    /// @param[in] optimize_cb cfg.optimize が true のときに具体的な最適化器を呼び出すコールバック。
    /// @param[in,out] optimize_ctx optimize_cb に転送される不透明ポインタ。
    /// @return 成功時は設定済みの FittedPayload、検証・最適化・求解エラー時は GprError。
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

        // 生のスナップショットを保持しつつ、倍精度で入力変換および目的変数変換を学習・適用する。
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

        // 学習向けに、変換済み学習テンソルを Storage および Refine スカラー型へダウンキャストする。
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

        // 最適化時は距離キャッシュと差分リーフキャッシュを有効化し、単発 factor() ではスキップする。
        const bool use_leaf_cache = cfg.optimize && cfg.use_change_indices;
        auto buffers = FitBuffers::create(n, cfg.optimize);
        if (!buffers.has_value())
        {
            return std::unexpected(std::move(buffers).error());
        }

        const MatrixRef<Storage> x_train_ref(x_storage.data(), n, d, n);
        const MatrixRef<double> x_f64_ref(x_f64.data(), n, d, n);
        GaussianLikelihood likelihood = cfg.likelihood;
        const std::size_t nk = compiled->num_params();
        optimizer::OptimizerResult opt_res;
        double final_mll = 0.0;
        bool has_unshifted_opt_factor = false;
        bool has_f64_opt_factor = false;
        std::vector<Refine> alpha_out(n);
        std::vector<double> l_factor_f64_out;
        std::optional<RefinementSummary> ref_summary;
        {
            GprObjective obj(
                *compiled, likelihood, cfg.kernel_spec, x_train_ref, y_storage, x_f64_ref, y_f64, *buffers,
                use_leaf_cache
            );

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

            // ハイパーパラメータ最適化または単発の目的関数評価を実行する (ReevaluateKernel の因子求解は
            // 下のシフト前処理器 / FGMRES-IR パスへ遅延する)。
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
                else if (obj.matches_last_f64_factor(opt_res.params))
                {
                    final_mll = obj.last_f64_factored_mll();
                    l_factor_f64_out = obj.take_fallback_l_f64();
                    alpha_out = obj.take_fallback_alpha();
                    has_f64_opt_factor = true;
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

        // 重み alpha を倍精度で反復改良する（最適化最終評価の倍精度因子が一致していればそのまま再利用する）。
        if (has_f64_opt_factor)
        {
            buffers->dist.reset();
            std::vector<float>{}.swap(buffers->core.k_matrix);
            std::vector<float>{}.swap(buffers->core.rhs);
            std::vector<float>{}.swap(buffers->core.exp_buf);
            buffers->core.nested = NestedBuffers<float>{};
            ref_summary = RefinementSummary{
                .status = RefinementStatus::FloatFactorFailed,
                .iterations = 0U,
                .final_relative_residual = 0.0,
            };
        }
        else
        {
            if (auto ref_res = solve_mixed_reevaluate_payload(
                    updated_spec, *compiled, likelihood, x_f64_ref, x_train_ref, y_f64, *buffers,
                    cfg.optimize && has_unshifted_opt_factor, alpha_out, l_factor_f64_out, ref_summary, final_mll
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

    /// @brief 変換済みデータから直接混合精度システムを分解および反復改良する。
    /// @details 生入力に対する変換の再学習は行わず、float 分解失敗・停滞時は倍精度 RFP へ自動フォールバックする。
    /// @param[in] spec 学習済みカーネル仕様。
    /// @param[in] likelihood 観測ノイズ尤度。
    /// @param[in] x_f64 変換済みの倍精度学習特徴量 (n x d、列優先)。
    /// @param[in] x_f32 変換済みの単精度学習特徴量 (n x d、列優先)。
    /// @param[in] y_f64 長さ n の変換済み倍精度学習目的変数。
    /// @param[in] kernel_f32 コンパイル済み単精度カーネル評価器。
    /// @return 成功時は再構築された因子・重み・MLL、失敗時は GprError。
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

        /// @brief クエリ座標 xs を検証・変換・キャストしてワークスペースバッファへ格納する。
        /// @details ワークスペース容量を確保し、特徴量数と有限性を検証し、学習済み入力変換を倍精度で適用した後、
        /// 変換済み特徴量を Storage 精度へキャストする。
        /// @param[in] payload n_train・n_features・compiled_kernel・input_transform
        /// を提供する学習済みモデルペイロード。
        /// @param[in] xs_var 列優先クエリ特徴量行列 (m x d)、double または float。
        /// @param[in,out] workspace 呼び出し間で再利用される可変クエリワークスペース。
        /// @return workspace.query_x を参照する列優先 MatrixRef<Storage>、または不正クエリ時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != payload.n_features の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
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
                // m、n、d、またはネスト深度が現在容量を超えた場合にのみ再利用可能クエリワークスペースを拡張する。
                if (auto ens = workspace.ensure(payload.n_train, m, d, payload.compiled_kernel->nested_depth());
                    !ens.has_value())
                {
                    return std::unexpected(std::move(ens).error());
                }

                // 有限性を検査しながら、クエリ座標を列優先で倍精度ステージングバッファへコピー/拡張する。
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

                // Storage
                // へダウンキャストする前に、学習済み入力変換を倍精度で適用する。ワークスペースは拡張専用のため、
                // スパンを厳密に m * d 要素に制限する (大きいバッチの後に小さいバッチが続く場合がある)。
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

        /// @brief `apply_target_inverse_prediction` を実行する。
        /// @param[in] target_tf `target_tf` パラメータ。
        /// @param[in,out] pred `pred` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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

    /// @brief 幅 32 ブロックにより倍精度事後平均の寄与 mu = K_*^T * alpha を計算する。
    /// @details 事前サイズ確保済みのワークスペースバッファと決定的な行昇順内積を用い、幅最大
    /// refinement_column_block (32) の倍精度列ブロックで交差共分散 K(X_train_f64, X_query_f64) を
    /// 評価する。
    /// @param[in] kernel_f64 倍精度コンパイル済みカーネル評価器。
    /// @param[in] x_train_f64 変換済みの倍精度学習特徴量 (n x d、列優先)。
    /// @param[in] x_query_f64 変換済みの倍精度クエリ特徴量 (m x d、列優先)。
    /// @param[in] alpha 長さ n の倍精度重みベクトル。
    /// @param[in,out] ws 倍精度列ブロックスクラッチを保持する再利用可能クエリワークスペース。
    /// @param[out] out_mean 長さ m の出力先変換後スケール事後平均ベクトル。
    /// @return 成功時は空の expected、空・不一致・カーネル評価失敗時は GprError。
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

    /// @brief float 因子コピーなしで、保持されたフォールバック RFP 因子 L_f64 を用いて厳密な倍精度予測を計算する。
    /// @param[in] kernel_f64 倍精度コンパイル済みカーネル。
    /// @param[in] likelihood 学習済みガウス尤度。
    /// @param[in] x_train_f64 倍精度学習座標 `(n x d)`。
    /// @param[in] l_f64 次数 `n` の保持された倍精度 RFP コレスキー因子。
    /// @param[in] alpha 長さ `n` の改良済み倍精度重み。
    /// @param[in] x_query_f64 倍精度クエリ座標 `(m x d)`。
    /// @param[in] options 予測分散オプション。
    /// @param[in,out] ws 再利用可能なクエリワークスペースバッファ。
    /// @param[out] out 変換後目的変数スケールで格納される出力予測。
    /// @return 成功時は空の expected、検証または数値失敗時は `GprError`。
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

    /// @brief 保持されたフォールバック RFP 因子 L_f64 を用いて厳密な倍精度完全事後共分散を計算する。
    /// @param[in] kernel_f64 倍精度コンパイル済みカーネル。
    /// @param[in] likelihood 学習済みガウス尤度。
    /// @param[in] x_train_f64 倍精度学習座標 `(n x d)`。
    /// @param[in] l_f64 次数 `n` の保持された倍精度 RFP コレスキー因子。
    /// @param[in] alpha 長さ `n` の改良済み倍精度重み。
    /// @param[in] x_query_f64 倍精度クエリ座標 `(m x d)`。
    /// @param[in] options 予測共分散オプション。
    /// @return 変換後目的変数スケールでの倍精度事後共分散、または `GprError`。
    /// @brief O(nm) の単精度ワークスペースを確保せずにクエリ座標を検証し `workspace.query_xs` に倍精度変換する。
    /// @param[in] payload 学習済みモデルペイロード。
    /// @param[in] xs_var 入力クエリ座標ビュー（`double` または `float`）。
    /// @param[in,out] workspace `query_xs` を保持する再利用可能ワークスペース。
    /// @return 変換済み倍精度クエリ行列ビュー、または検証エラー。
    [[nodiscard]] std::expected<MatrixRef<double>, GprError> prepare_query_matrix_f64_only(
        const FittedPayload& payload, PointMatrixRef xs_var, QueryWorkspace& workspace
    )
    {
        return std::visit(
            [&](auto xs) -> std::expected<MatrixRef<double>, GprError>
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
            auto md = checked_mul(m, d);
            if (!md.has_value())
            {
                return std::unexpected(std::move(md).error());
            }
            if (workspace.query_xs.size() < *md)
            {
                workspace.query_xs.resize(*md);
            }
            for (std::size_t col = 0U; col < d; ++col)
            {
                for (std::size_t row = 0U; row < m; ++row)
                {
                    const auto val = static_cast<double>(xs(row, col));
                    if (!std::isfinite(val))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                    workspace.query_xs[(col * m) + row] = val;
                }
            }
            const std::span<double> query_span(workspace.query_xs.data(), *md);
            if (auto ap = payload.input_transform->apply(query_span, m, d); !ap.has_value())
            {
                return std::unexpected(std::move(ap).error());
            }
            return MatrixRef<double>(workspace.query_xs.data(), m, d, m);
        }, xs_var
        );
    }

    /// @brief 学習済みモデルペイロードからクエリ点の事後平均と分散を予測し逆変換を適用する。
    /// @param[in] payload 学習済みモデルペイロード。
    /// @param[in] xs クエリ特徴量行列ビュー。
    /// @param[in] options 予測オプション。
    /// @param[in,out] workspace 再利用可能クエリワークスペース。
    /// @param[out] out 出力予測モーメント。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    std::expected<void, GprError> fitted_predict_into(
        const FittedPayload& payload,
        PointMatrixRef xs,
        const PredictOptions& options,
        QueryWorkspace& workspace,
        Prediction<double>& out
    )
    {
        using Storage = float;
        if (payload.compiled_kernel_f64 && payload.x_train_f64.size() == payload.n_train * payload.n_features)
        {
            auto xq_f64_ref = prepare_query_matrix_f64_only(payload, xs, workspace);
            if (!xq_f64_ref.has_value())
            {
                return std::unexpected(std::move(xq_f64_ref).error());
            }
            const MatrixRef<double> x_train_f64_ref(
                payload.x_train_f64.data(), payload.n_train, payload.n_features, payload.n_train
            );
            if (!payload.l_factor_f64.empty())
            {
                const RfpRef<double> l_f64_ref(payload.l_factor_f64.data(), payload.n_train);
                if (auto res = predict_f64_fallback_into(
                        *payload.compiled_kernel_f64, payload.likelihood, x_train_f64_ref, l_f64_ref, payload.alpha,
                        *xq_f64_ref, options, workspace, out
                    );
                    !res.has_value())
                {
                    return res;
                }
                return apply_target_inverse_prediction(*payload.target_transform, out, workspace.query_xs);
            }
            const RfpRef<Storage> l_ref(payload.l_factor.data(), payload.n_train);
            if (auto res = predict_mixed_streamed_into(
                    *payload.compiled_kernel_f64, payload.likelihood, x_train_f64_ref, l_ref, payload.alpha,
                    *xq_f64_ref, options, workspace, out
                );
                !res.has_value())
            {
                return res;
            }
            return apply_target_inverse_prediction(*payload.target_transform, out, workspace.query_xs);
        }

        auto xq_ref = prepare_query_matrix(payload, xs, workspace);
        if (!xq_ref.has_value())
        {
            return std::unexpected(std::move(xq_ref).error());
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
        return apply_target_inverse_prediction(*payload.target_transform, out, workspace.query_xs);
    }

    /// @brief 元の目的変数スケールで閉形式 Leave-One-Out 予測モーメントを計算する。
    /// @brief 学習済みモデルペイロードから事後平均および分散を `out` へ予測する。
    /// @param[in] payload 学習済みモデルペイロード。
    /// @param[in] options 予測分散オプション。
    /// @return 元の目的変数スケールでの Prediction<Refine>、失敗時は GprError。
    /// @retval GprErrorCode::NonFiniteKernelValue 逆スケーリングが非有限モーメントを生成した場合。
    std::expected<Prediction<double>, GprError> fitted_loo_predict(
        const FittedPayload& payload, const PredictOptions& options
    )
    {
        return loo_predict_with_target_transform(
            payload.likelihood, payload.n_train, payload.l_factor_f64, payload.l_factor, payload.alpha,
            payload.y_transformed, options, *payload.target_transform
        );
    }

    /// @brief Gpr::fit() または factor() のピーク・フォールバックピーク・学習済み・バッファ別ヒープバイト数を見積もる。
    /// @param[in] cfg トレーナー設定フラグおよびカーネル仕様。
    /// @param[in] n_samples 学習行数 n。
    /// @param[in] n_features 学習特徴量列数 d。
    /// @return 成功時は設定済みの FitMemoryEstimate、不正次元時は EmptyInput/SizeOverflow。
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

        // 1. 学習データコピー: x_f64、x_raw、y_raw、y_f64、x_storage、y_storage、y_refine。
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

        // 2. 距離キャッシュバイト数（最適化時のみ確保）。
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
        }

        const auto compiled64 = CompiledKernel<double>::from_spec(cfg.kernel_spec);
        const std::size_t nested_depth = compiled.nested_depth();
        const std::size_t nested_depth64 = compiled64.nested_depth();
        const std::size_t leaf_cache_bufs = use_leaf_cache ? (compiled.num_leaves() + compiled.ard_leaf_count()) : 0U;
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
        return finalize_fit_memory_estimate(
            FitMemoryCommonInputs{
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
            }
        );
    }

}  // namespace cxxgpr::detail
