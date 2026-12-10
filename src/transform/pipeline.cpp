// SPDX-License-Identifier: Apache-2.0
/// @file pipeline.cpp
/// @brief 逐次的な入力およびターゲット変換パイプラインの実装。
/// @details Pipeline、FittedPipeline、TargetPipeline、および FittedTargetPipeline を実装し、順方向の逐次適用、
/// 逆順の逆変換、アウトオブプレースのゼロアロケーション実行、および段階的学習を提供する。

#include "cxxgpr/transform/pipeline.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <memory>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "transform/detail.hpp"

namespace cxxgpr::transform
{

    /// @brief 反復的なパイプライン走査、平坦化、および破棄を行うための内部 friend アクセサ。
    struct PipelineAccess
    {
        /// @brief パイプライン内部のステップベクタへの可変参照を返す。
        /// @tparam PipeT 具象パイプライン型。
        /// @param[in,out] pipe 対象のパイプラインインスタンス。
        /// @return `pipe.steps_` への参照。
        template <typename PipeT> static auto& steps(PipeT& pipe) noexcept { return pipe.steps_; }

        /// @brief パイプライン内部のステップベクタへの読み取り専用参照を返す。
        /// @tparam PipeT 具象パイプライン型。
        /// @param[in] pipe 対象のパイプラインインスタンス。
        /// @return `pipe.steps_` への const 参照。
        template <typename PipeT> static const auto& steps(const PipeT& pipe) noexcept { return pipe.steps_; }

        /// @brief スタック再帰を使わずにネストされたパイプラインステップを反復的に破棄する。
        /// @tparam PipeT 具象パイプラインクラス。
        /// @tparam BaseT `root_steps` に格納されている基底変換インターフェース。
        /// @param[in,out] root_steps 排出・破棄するトップレベルのステップベクタ。
        template <typename PipeT, typename BaseT>
        static void destroy_steps(std::vector<std::unique_ptr<BaseT>>& root_steps) noexcept
        {
            if (root_steps.empty())
            {
                return;
            }
            try
            {
                std::vector<std::unique_ptr<BaseT>> work;
                auto drain = [&work](std::vector<std::unique_ptr<BaseT>>& vec)
                {
                    for (auto& s : vec)
                    {
                        if (s != nullptr)
                        {
                            work.push_back(std::move(s));
                        }
                    }
                    vec.clear();
                };
                drain(root_steps);
                while (!work.empty())
                {
                    auto cur = std::move(work.back());
                    work.pop_back();
                    if (auto* sub = dynamic_cast<PipeT*>(cur.get()))
                    {
                        drain(sub->steps_);
                    }
                }
            }
            catch (...)
            {
                // ベストエフォートの反復破棄。残存リンクは通常のベクタ破棄へフォールバックする。
                return;
            }
        }
    };

    namespace
    {

        /// @brief 多相変換 unique_ptr のベクタをディープクローンする。
        /// @details 各変換ステップを事前予約済みベクタへクローンする際、ヌルポインタはスキップする。
        /// @tparam Ptr clone() を公開するスマートポインタ型。
        /// @param[in] src 多相変換ポインタのコピー元ベクタ。
        /// @return src 内の非ヌル要素すべてのディープコピーを保持するベクタ。
        template <typename Ptr> std::vector<Ptr> clone_ptr_vec(const std::vector<Ptr>& src)
        {
            std::vector<Ptr> out;
            out.reserve(src.size());
            for (const auto& item : src)
            {
                if (item != nullptr)
                {
                    out.push_back(item->clone());
                }
            }
            return out;
        }

        /// @brief ネストされた学習済みパイプラインをリーフステップと検証境界へ反復的に平坦化する。
        /// @tparam PipeT 具象学習済みパイプラインクラス（`FittedPipeline` または `FittedTargetPipeline`）。
        /// @tparam BaseT 基底学習済み変換インターフェース（`FittedInputTransform` または `FittedTargetTransform`）。
        /// @tparam FlatStepT `step` ポインタと `is_boundary` フラグを保持する平坦化エントリ構造体。
        /// @param[in] root_steps トップレベルの学習済みステップベクタ。
        /// @param[out] out 平坦化されたリーフエントリと統合されたネスト境界を受け取る出力先ベクタ。
        /// @return 成功時は true、平坦ステップ列の構築中にメモリ確保に失敗した場合は false。
        template <typename PipeT, typename BaseT, typename FlatStepT>
        [[nodiscard]] bool rebuild_flat_steps_impl(
            const std::vector<std::unique_ptr<BaseT>>& root_steps, std::vector<FlatStepT>& out
        ) noexcept
        {
            try
            {
                out.clear();

                auto push_boundary = [&out]()
                {
                    if (out.empty() || !out.back().is_boundary)
                    {
                        out.push_back(FlatStepT{.step = nullptr, .is_boundary = true});
                    }
                };

                struct Frame
                {
                    const std::vector<std::unique_ptr<BaseT>>* steps;
                    std::size_t idx;
                    bool is_nested;
                };

                std::vector<Frame> stack;
                stack.push_back(Frame{.steps = &root_steps, .idx = 0U, .is_nested = false});
                while (!stack.empty())
                {
                    auto& top = stack.back();
                    if (top.idx >= top.steps->size())
                    {
                        const bool emit_exit = top.is_nested;
                        stack.pop_back();
                        if (emit_exit)
                        {
                            push_boundary();
                        }
                        continue;
                    }
                    const BaseT* step = (*top.steps)[top.idx++].get();
                    if (const auto* sub = dynamic_cast<const PipeT*>(step))
                    {
                        push_boundary();
                        stack.push_back(Frame{.steps = &PipelineAccess::steps(*sub), .idx = 0U, .is_nested = true});
                    }
                    else
                    {
                        out.push_back(FlatStepT{.step = step, .is_boundary = false});
                    }
                }
                return true;
            }
            catch (...)
            {
                out.clear();
                return false;
            }
        }

    }  // namespace

    // --- FittedPipeline ---

    /// @brief steps_ から flat_steps_ を反復的に再構築する。
    void FittedPipeline::rebuild_flat_steps() noexcept
    {
        flat_steps_ready_ = rebuild_flat_steps_impl<FittedPipeline>(steps_, flat_steps_);
    }

    /// @brief 学習済みステップの順序付きリストから学習済み入力パイプラインを構築する。
    /// @details 順方向適用順に steps の所有権を受け取る。
    /// @param[in] steps 学習済み入力変換ステップの順序付きベクタ。
    FittedPipeline::FittedPipeline(std::vector<std::unique_ptr<FittedInputTransform>> steps) noexcept :
        steps_(std::move(steps))
    {
        rebuild_flat_steps();
    }

    /// @brief 学習済み入力パイプラインをディープコピーする。
    /// @details 順方向順序を保ったまま各非ヌルステップをクローンする。
    /// @param[in] other コピー元の FittedPipeline。
    FittedPipeline::FittedPipeline(const FittedPipeline& other) : steps_(clone_ptr_vec(other.steps_))
    {
        rebuild_flat_steps();
    }

    /// @brief 学習済み入力パイプラインをディープコピー代入する。
    /// @details &other != this のとき、所有するステップを other のステップのディープクローンで置き換える。
    /// @param[in] other コピー元の FittedPipeline。
    /// @return *this への参照。
    FittedPipeline& FittedPipeline::operator=(const FittedPipeline& other)
    {
        if (this != &other)
        {
            steps_ = clone_ptr_vec(other.steps_);
            rebuild_flat_steps();
        }
        return *this;
    }

    /// @brief コールスタック再帰を使わずにネストされた学習済みパイプラインステップを反復的に破棄する。
    FittedPipeline::~FittedPipeline()
    {
        PipelineAccess::destroy_steps<FittedPipeline>(steps_);
    }

    /// @brief 全ステップを順方向に x へインプレース適用する。
    /// @details 空のパイプラインは検証動作を恒等変換と一致させるため FittedIdentityInput へ委譲する。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は空の expected、検証・ヌルステップ・ステップ実行失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedPipeline::apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        // 検証セマンティクスを一貫させるため、空のパイプラインは恒等変換へ委譲する。
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityInput{}.apply(x, n_rows, n_cols);
        }
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
        {
            return check;
        }
        for (const FlatStep& entry : flat_steps_)
        {
            if (entry.is_boundary)
            {
                if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
                {
                    return check;
                }
                continue;
            }
            if (entry.step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("pipeline contains null step"));
            }
            if (auto res = entry.step->apply(x, n_rows, n_cols); !res)
            {
                return res;
            }
        }
        return {};
    }

    /// @brief メモリ確保を行わずに全ステップを順方向に x から out へ適用する。
    /// @details ステップ 0 を out へアウトオブプレース実行し、続くステップ 1..k-1 を out 上でインプレース実行する。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証・ヌルステップ・ステップ実行失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedPipeline::apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityInput{}.apply_into(x, n_rows, n_cols, out);
        }
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, std::nullopt, out.size()); !check)
        {
            return check;
        }
        // 最初のリーフを `out` へアウトオブプレース実行し、後続のリーフは `out` をインプレース更新する（ゼロ
        // アロケーション）。各ネストパイプライン境界では `out` を検証する。
        bool wrote_out = false;
        for (const FlatStep& entry : flat_steps_)
        {
            if (entry.is_boundary)
            {
                if (wrote_out)
                {
                    if (auto check = detail::validate_input_matrix(out, n_rows, n_cols); !check)
                    {
                        return check;
                    }
                }
                continue;
            }
            if (entry.step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("pipeline contains null step"));
            }
            if (!wrote_out)
            {
                if (auto res = entry.step->apply_into(x, n_rows, n_cols, out); !res)
                {
                    return res;
                }
                wrote_out = true;
            }
            else if (auto res = entry.step->apply(out, n_rows, n_cols); !res)
            {
                return res;
            }
        }
        if (!wrote_out)
        {
            std::ranges::copy(x, out.begin());
        }
        return {};
    }

    /// @brief 全ステップを逆順に適用して変換をインプレース逆変換する。
    /// @details 空のパイプラインは FittedIdentityInput へ委譲し、非空のパイプラインは steps_ を逆順に走査する。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先変換済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は空の expected、検証・ヌルステップ・ステップ実行失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedPipeline::inverse_apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityInput{}.inverse_apply(x, n_rows, n_cols);
        }
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
        {
            return check;
        }
        // 合成の逆順に逆変換を適用する: (T_k o ... o T_1)^-1 = T_1^-1 o ... o T_k^-1。
        for (const FlatStep& entry : std::ranges::reverse_view(flat_steps_))
        {
            if (entry.is_boundary)
            {
                if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
                {
                    return check;
                }
                continue;
            }
            if (entry.step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("pipeline contains null step"));
            }
            if (auto res = entry.step->inverse_apply(x, n_rows, n_cols); !res)
            {
                return res;
            }
        }
        return {};
    }

    /// @brief メモリ確保を行わずに全ステップを逆順に x から out へ適用する。
    /// @details 最後のステップを inverse_apply_into で out へアウトオブプレース実行し、先行ステップを out 上で
    /// インプレース実行する。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先変換済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証・ヌルステップ・ステップ実行失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedPipeline::inverse_apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityInput{}.inverse_apply_into(x, n_rows, n_cols, out);
        }
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, std::nullopt, out.size()); !check)
        {
            return check;
        }
        // 最後のリーフからアウトオブプレースで逆変換チェーンを開始し、残りのリーフは `out` 上でインプレース逆変換する。
        // 各ネストパイプライン境界では `out` を検証する。
        bool wrote_out = false;
        for (const FlatStep& entry : std::ranges::reverse_view(flat_steps_))
        {
            if (entry.is_boundary)
            {
                if (wrote_out)
                {
                    if (auto check = detail::validate_input_matrix(out, n_rows, n_cols); !check)
                    {
                        return check;
                    }
                }
                continue;
            }
            if (entry.step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("pipeline contains null step"));
            }
            if (!wrote_out)
            {
                if (auto res = entry.step->inverse_apply_into(x, n_rows, n_cols, out); !res)
                {
                    return res;
                }
                wrote_out = true;
            }
            else if (auto res = entry.step->inverse_apply(out, n_rows, n_cols); !res)
            {
                return res;
            }
        }
        if (!wrote_out)
        {
            std::ranges::copy(x, out.begin());
        }
        return {};
    }

    /// @brief この学習済み入力パイプラインの多相ディープコピーを返す。
    /// @details 新しい FittedPipeline のコピーを確保する。
    /// @return *this のディープコピーを所有する unique_ptr。
    std::unique_ptr<FittedInputTransform> FittedPipeline::clone() const
    {
        return std::make_unique<FittedPipeline>(*this);
    }

    // --- Pipeline ---

    /// @brief 未学習ステップの順序付きリストから入力パイプラインを構築する。
    /// @details 順方向適用順に steps の所有権を受け取る。
    /// @param[in] steps 未学習入力変換ステップの順序付きベクタ。
    Pipeline::Pipeline(std::vector<std::unique_ptr<UnfittedInputTransform>> steps) noexcept : steps_(std::move(steps))
    {
    }

    /// @brief 未学習入力パイプラインをディープコピーする。
    /// @details 順方向順序を保ったまま各非ヌルステップをクローンする。
    /// @param[in] other コピー元の Pipeline。
    Pipeline::Pipeline(const Pipeline& other) : steps_(clone_ptr_vec(other.steps_)) {}

    /// @brief 未学習入力パイプラインをディープコピー代入する。
    /// @details &other != this のとき、所有するステップを other のステップのディープクローンで置き換える。
    /// @param[in] other コピー元の Pipeline。
    /// @return *this への参照。
    Pipeline& Pipeline::operator=(const Pipeline& other)
    {
        if (this != &other)
        {
            steps_ = clone_ptr_vec(other.steps_);
        }
        return *this;
    }

    /// @brief コールスタック再帰を使わずにネストされた未学習パイプラインステップを反復的に破棄する。
    Pipeline::~Pipeline()
    {
        PipelineAccess::destroy_steps<Pipeline>(steps_);
    }

    /// @brief ステップをクローンしてこのパイプラインの末尾に追加する。
    /// @details step をクローンして steps_ へ追加する左辺値オーバーロード。
    /// @param[in] step クローンして追加する未学習入力変換。
    /// @return *this への参照。
    Pipeline& Pipeline::then(const UnfittedInputTransform& step) &
    {
        steps_.push_back(step.clone());
        return *this;
    }

    /// @brief ステップをクローンしてこの右辺値パイプラインの末尾に追加する。
    /// @details step をクローンして steps_ へ追加し *this を転送する右辺値オーバーロード。
    /// @param[in] step クローンして追加する未学習入力変換。
    /// @return *this への右辺値参照。
    Pipeline&& Pipeline::then(const UnfittedInputTransform& step) &&
    {
        steps_.push_back(step.clone());
        return std::move(*this);
    }

    /// @brief 所有ステップをこのパイプラインの末尾に追加する。
    /// @details 非ヌルの step を steps_ へムーブし、ヌルポインタは無視する。
    /// @param[in] step 追加する所有未学習入力変換。
    /// @return *this への参照。
    Pipeline& Pipeline::then(std::unique_ptr<UnfittedInputTransform> step) &
    {
        if (step != nullptr)
        {
            steps_.push_back(std::move(step));
        }
        return *this;
    }

    /// @brief 所有ステップをこの右辺値パイプラインの末尾に追加する。
    /// @details 非ヌルの step を steps_ へムーブし *this を転送する。
    /// @param[in] step 追加する所有未学習入力変換。
    /// @return *this への右辺値参照。
    Pipeline&& Pipeline::then(std::unique_ptr<UnfittedInputTransform> step) &&
    {
        if (step != nullptr)
        {
            steps_.push_back(std::move(step));
        }
        return std::move(*this);
    }

    /// @brief 各ステップを前段ステップの出力に対して逐次学習する。
    /// @details 学習特徴量を最初に一度検証した後、x を可変作業バッファへコピーし、各ステップを学習するたびに
    /// 段階的に変換する。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は FittedPipeline、検証失敗・ヌルステップ・ステップ学習エラー時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
    /// @retval GprErrorCode::NonFiniteInput x または中間出力のいずれかの要素が非有限の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<FittedPipeline, GprError> Pipeline::fit_typed(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        if (steps_.empty())
        {
            return FittedPipeline{};
        }
        // ネストされたパイプラインが再帰しないよう、単一の可変作業バッファと明示的なフレームスタックを維持する。
        std::vector<double> buf(x.begin(), x.end());

        struct FitFrame
        {
            const std::vector<std::unique_ptr<UnfittedInputTransform>>* steps;
            std::size_t idx;
            std::vector<std::unique_ptr<FittedInputTransform>> fitted;
        };

        std::vector<FitFrame> stack;
        stack.push_back(FitFrame{.steps = &steps_, .idx = 0U, .fitted = {}});
        stack.back().fitted.reserve(steps_.size());

        while (true)
        {
            auto& top = stack.back();
            if (top.idx >= top.steps->size())
            {
                auto finished = std::move(top.fitted);
                stack.pop_back();
                if (stack.empty())
                {
                    return FittedPipeline(std::move(finished));
                }
                stack.back().fitted.push_back(std::make_unique<FittedPipeline>(std::move(finished)));
                continue;
            }
            const auto& step = (*top.steps)[top.idx++];
            if (step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("pipeline contains null step"));
            }
            if (const auto* sub_pipe = dynamic_cast<const Pipeline*>(step.get()))
            {
                if (auto check = detail::validate_input_matrix(buf, n_rows, n_cols); !check)
                {
                    return std::unexpected(std::move(check).error());
                }
                const auto& sub_steps = PipelineAccess::steps(*sub_pipe);
                stack.push_back(FitFrame{.steps = &sub_steps, .idx = 0U, .fitted = {}});
                stack.back().fitted.reserve(sub_steps.size());
                continue;
            }
            auto fitted_step = step->fit(buf, n_rows, n_cols);
            if (!fitted_step)
            {
                return std::unexpected(std::move(fitted_step).error());
            }
            if (auto res = (*fitted_step)->apply(buf, n_rows, n_cols); !res)
            {
                return std::unexpected(std::move(res).error());
            }
            top.fitted.push_back(std::move(*fitted_step));
        }
    }

    /// @brief 各ステップを逐次学習し、ボックス化された学習済みパイプラインを返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時はボックス化された FittedPipeline、検証失敗・ヌルステップ・ステップ学習エラー時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
    /// @retval GprErrorCode::NonFiniteInput x または中間出力のいずれかの要素が非有限の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<std::unique_ptr<FittedInputTransform>, GprError> Pipeline::fit(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        auto typed = fit_typed(x, n_rows, n_cols);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedPipeline>(std::move(*typed));
    }

    /// @brief この未学習入力パイプラインの多相ディープコピーを返す。
    /// @details 新しい Pipeline のコピーを確保する。
    /// @return *this のディープコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedInputTransform> Pipeline::clone() const
    {
        return std::make_unique<Pipeline>(*this);
    }

    // --- FittedTargetPipeline ---

    /// @brief steps_ から flat_steps_ を反復的に再構築する。
    void FittedTargetPipeline::rebuild_flat_steps() noexcept
    {
        flat_steps_ready_ = rebuild_flat_steps_impl<FittedTargetPipeline>(steps_, flat_steps_);
    }

    /// @brief 学習済みステップの順序付きリストから学習済みターゲットパイプラインを構築する。
    /// @details 順方向適用順に steps の所有権を受け取る。
    /// @param[in] steps 学習済みターゲット変換ステップの順序付きベクタ。
    FittedTargetPipeline::FittedTargetPipeline(std::vector<std::unique_ptr<FittedTargetTransform>> steps) noexcept :
        steps_(std::move(steps))
    {
        rebuild_flat_steps();
    }

    /// @brief 学習済みターゲットパイプラインをディープコピーする。
    /// @details 順方向順序を保ったまま各非ヌルステップをクローンする。
    /// @param[in] other コピー元の FittedTargetPipeline。
    FittedTargetPipeline::FittedTargetPipeline(const FittedTargetPipeline& other) : steps_(clone_ptr_vec(other.steps_))
    {
        rebuild_flat_steps();
    }

    /// @brief 学習済みターゲットパイプラインをディープコピー代入する。
    /// @details &other != this のとき、所有するステップを other のステップのディープクローンで置き換える。
    /// @param[in] other コピー元の FittedTargetPipeline。
    /// @return *this への参照。
    FittedTargetPipeline& FittedTargetPipeline::operator=(const FittedTargetPipeline& other)
    {
        if (this != &other)
        {
            steps_ = clone_ptr_vec(other.steps_);
            rebuild_flat_steps();
        }
        return *this;
    }

    /// @brief コールスタック再帰を使わずにネストされた学習済みターゲットパイプラインステップを反復的に破棄する。
    FittedTargetPipeline::~FittedTargetPipeline()
    {
        PipelineAccess::destroy_steps<FittedTargetPipeline>(steps_);
    }

    /// @brief 全ステップを順方向に y へインプレース適用する。
    /// @details 空のパイプラインは FittedIdentityTarget へ委譲し、非空のパイプラインは steps_[0..k-1] を
    /// 逐次適用する。
    /// @param[in,out] y インプレース更新されるターゲット値の可変スパン。
    /// @return 成功時は空の expected、空／非有限入力またはヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::transform(std::span<double> y) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.transform(y);
        }
        if (auto check = detail::validate_target_vector(y); !check)
        {
            return check;
        }
        for (const FlatStep& entry : flat_steps_)
        {
            if (entry.is_boundary)
            {
                if (auto check = detail::validate_target_vector(y); !check)
                {
                    return check;
                }
                continue;
            }
            if (entry.step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("target pipeline contains null step"));
            }
            if (auto res = entry.step->transform(y); !res)
            {
                return res;
            }
        }
        return {};
    }

    /// @brief メモリ確保を行わずに全ステップを順方向に y から out へ適用する。
    /// @details ステップ 0 を transform_into で out へアウトオブプレース実行し、ステップ 1..k-1 を out 上でインプレース実行する。
    /// @param[in] y ターゲット値の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、不正入力・長さ不一致・ヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::transform_into(
        std::span<const double> y, std::span<double> out
    ) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.transform_into(y, out);
        }
        if (auto check = detail::validate_target_vector(y, out.size()); !check)
        {
            return check;
        }
        // 最初のリーフが `out` へ書き込み、残りのリーフは追加バッファなしで `out` をインプレース更新する。
        // 各ネストパイプライン境界では `out` を検証する。
        bool wrote_out = false;
        for (const FlatStep& entry : flat_steps_)
        {
            if (entry.is_boundary)
            {
                if (wrote_out)
                {
                    if (auto check = detail::validate_target_vector(out); !check)
                    {
                        return check;
                    }
                }
                continue;
            }
            if (entry.step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("target pipeline contains null step"));
            }
            if (!wrote_out)
            {
                if (auto res = entry.step->transform_into(y, out); !res)
                {
                    return res;
                }
                wrote_out = true;
            }
            else if (auto res = entry.step->transform(out); !res)
            {
                return res;
            }
        }
        if (!wrote_out)
        {
            std::ranges::copy(y, out.begin());
        }
        return {};
    }

    namespace
    {

        /// @brief 非空ステップ列に対してターゲット逆演算を逆順にインプレース適用する。
        /// @details 連鎖したアフィン／ヤコビアンスケーリングが正しく合成されるよう、values を検証したうえで
        /// 最終ステップからステップ 0 へ向かって fn(*step, values) を実行する。
        /// @tparam FlatStepT `step` ポインタと `is_boundary` フラグを保持する平坦化エントリ構造体。
        /// @tparam InPlaceFn fn(const FittedTargetTransform&, std::span<double>) として呼び出し可能な型。
        /// @param[in] steps 平坦化されたターゲットパイプラインステップおよび境界の非空ベクタ。
        /// @param[in,out] values インプレース更新される予測または共分散の可変スパン。
        /// @param[in] fn ステップごとの逆演算コールバック。
        /// @return 成功時は空の expected、不正値・ヌルステップ・ステップ失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput values が空の場合。
        /// @retval GprErrorCode::NonFiniteInput values のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig steps のいずれかのステップポインタがヌルの場合。
        template <typename FlatStepT, typename InPlaceFn>
        std::expected<void, GprError> reverse_target_in_place(
            const std::vector<FlatStepT>& steps, std::span<double> values, InPlaceFn&& fn
        )
        {
            if (auto check = detail::validate_target_vector(values); !check)
            {
                return check;
            }
            // 最外ステップから生ターゲット空間へ向かって平均／分散／共分散の逆写像を適用する。
            for (const FlatStepT& entry : std::ranges::reverse_view(steps))
            {
                if (entry.is_boundary)
                {
                    if (auto check = detail::validate_target_vector(values); !check)
                    {
                        return check;
                    }
                    continue;
                }
                if (entry.step == nullptr)
                {
                    return std::unexpected(GprError::invalid_config("target pipeline contains null step"));
                }
                if (auto res = fn(*entry.step, values); !res)
                {
                    return res;
                }
            }
            return {};
        }

        /// @brief メモリ確保を行わずにターゲット逆演算を逆順に values から out へ適用する。
        /// @details 最後のステップを into_fn でアウトオブプレース実行し、先行ステップを逆順に inplace_fn で
        /// out 上へインプレース実行する。
        /// @tparam FlatStepT `step` ポインタと `is_boundary` フラグを保持する平坦化エントリ構造体。
        /// @tparam IntoFn into_fn(const FittedTargetTransform&, std::span<const double>, std::span<double>) として
        /// 呼び出し可能な型。
        /// @tparam InPlaceFn inplace_fn(const FittedTargetTransform&, std::span<double>) として呼び出し可能な型。
        /// @param[in] steps 平坦化されたターゲットパイプラインステップおよび境界の非空ベクタ。
        /// @param[in] values 予測または共分散の読み取り専用スパン。
        /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
        /// @param[in] into_fn 最後のステップ用のアウトオブプレース逆演算コールバック。
        /// @param[in] inplace_fn 先行ステップ用のインプレース逆演算コールバック。
        /// @return 成功時は空の expected、不正値・長さ不一致・ヌルステップ・ステップ失敗時は
        /// GprError。
        /// @retval GprErrorCode::EmptyInput values が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != values.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput values のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig steps のいずれかのステップポインタがヌルの場合。
        template <typename FlatStepT, typename IntoFn, typename InPlaceFn>
        std::expected<void, GprError> reverse_target_into(
            const std::vector<FlatStepT>& steps,
            std::span<const double> values,
            std::span<double> out,
            IntoFn&& into_fn,
            InPlaceFn&& inplace_fn
        )
        {
            if (auto check = detail::validate_target_vector(values, out.size()); !check)
            {
                return check;
            }
            // 最後のリーフからアウトオブプレースで逆変換チェーンを開始し、先行の逆変換リーフを `out` 上で
            // インプレース合成する。各ネストパイプライン境界では `out` を検証する。
            bool wrote_out = false;
            for (const FlatStepT& entry : std::ranges::reverse_view(steps))
            {
                if (entry.is_boundary)
                {
                    if (wrote_out)
                    {
                        if (auto check = detail::validate_target_vector(out); !check)
                        {
                            return check;
                        }
                    }
                    continue;
                }
                if (entry.step == nullptr)
                {
                    return std::unexpected(GprError::invalid_config("target pipeline contains null step"));
                }
                if (!wrote_out)
                {
                    if (auto res = into_fn(*entry.step, values, out); !res)
                    {
                        return res;
                    }
                    wrote_out = true;
                }
                else if (auto res = inplace_fn(*entry.step, out); !res)
                {
                    return res;
                }
            }
            if (!wrote_out)
            {
                std::ranges::copy(values, out.begin());
            }
            return {};
        }

    }  // namespace

    /// @brief 平均逆変換を逆順にインプレース適用する。
    /// @details 空のパイプラインは FittedIdentityTarget へ委譲する。
    /// @param[in,out] mean インプレース更新される変換済み予測平均の可変スパン。
    /// @return 成功時は空の expected、空／非有限入力またはヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::inverse_transform_mean(std::span<double> mean) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.inverse_transform_mean(mean);
        }
        return reverse_target_in_place(flat_steps_, mean, [](const FittedTargetTransform& step, std::span<double> buf) {
            return step.inverse_transform_mean(buf);
        });
    }

    /// @brief メモリ確保を行わずに平均逆変換を逆順に mean から out へ適用する。
    /// @details 空のパイプラインは FittedIdentityTarget へ委譲する。
    /// @param[in] mean 変換済み予測平均の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、不正入力・長さ不一致・ヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::inverse_transform_mean_into(
        std::span<const double> mean, std::span<double> out
    ) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.inverse_transform_mean_into(mean, out);
        }
        return reverse_target_into(
            flat_steps_, mean,
            out, [](const FittedTargetTransform& step, std::span<const double> src, std::span<double> dst) {
            return step.inverse_transform_mean_into(src, dst);
        }, [](const FittedTargetTransform& step, std::span<double> buf) { return step.inverse_transform_mean(buf); }
        );
    }

    /// @brief 分散逆変換を逆順にインプレース適用する。
    /// @details ステップ k-1 から 0 へ向かって全ステップの二乗微分スケーリングを合成する。
    /// @param[in,out] var インプレース更新される変換済み予測分散の可変スパン。
    /// @return 成功時は空の expected、空／非有限入力またはヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::inverse_transform_variance(std::span<double> var) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.inverse_transform_variance(var);
        }
        return reverse_target_in_place(flat_steps_, var, [](const FittedTargetTransform& step, std::span<double> buf) {
            return step.inverse_transform_variance(buf);
        });
    }

    /// @brief メモリ確保を行わずに分散逆変換を逆順に var から out へ適用する。
    /// @details 空のパイプラインは FittedIdentityTarget へ委譲する。
    /// @param[in] var 変換済み予測分散の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、不正入力・長さ不一致・ヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::inverse_transform_variance_into(
        std::span<const double> var, std::span<double> out
    ) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.inverse_transform_variance_into(var, out);
        }
        return reverse_target_into(
            flat_steps_, var,
            out, [](const FittedTargetTransform& step, std::span<const double> src, std::span<double> dst) {
            return step.inverse_transform_variance_into(src, dst);
        }, [](const FittedTargetTransform& step, std::span<double> buf) { return step.inverse_transform_variance(buf); }
        );
    }

    /// @brief 共分散逆変換を逆順にインプレース適用する。
    /// @details 空のパイプラインは FittedIdentityTarget へ委譲する。
    /// @param[in,out] cov インプレース更新される平坦化済み m x m 共分散バッファ。
    /// @return 成功時は空の expected、空／非有限入力またはヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput cov が空の場合。
    /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::inverse_transform_covariance(std::span<double> cov) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.inverse_transform_covariance(cov);
        }
        return reverse_target_in_place(flat_steps_, cov, [](const FittedTargetTransform& step, std::span<double> buf) {
            return step.inverse_transform_covariance(buf);
        });
    }

    /// @brief メモリ確保を行わずに共分散逆変換を逆順に cov から out へ適用する。
    /// @details 空のパイプラインは FittedIdentityTarget へ委譲する。
    /// @param[in] cov 読み取り専用の平坦化済み m x m 変換後共分散バッファ。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、不正入力・長さ不一致・ヌルステップ時は GprError。
    /// @retval GprErrorCode::EmptyInput cov が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != cov.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<void, GprError> FittedTargetPipeline::inverse_transform_covariance_into(
        std::span<const double> cov, std::span<double> out
    ) const
    {
        if (!flat_steps_ready_)
        {
            return std::unexpected(GprError::invalid_config("flattened pipeline cache unavailable"));
        }
        if (flat_steps_.empty())
        {
            return FittedIdentityTarget{}.inverse_transform_covariance_into(cov, out);
        }
        return reverse_target_into(
            flat_steps_, cov, out,
            [](const FittedTargetTransform& step, std::span<const double> src, std::span<double> dst)
        { return step.inverse_transform_covariance_into(src, dst); },
            [](const FittedTargetTransform& step, std::span<double> buf)
        { return step.inverse_transform_covariance(buf); }
        );
    }

    /// @brief この学習済みターゲットパイプラインの多相ディープコピーを返す。
    /// @details 新しい FittedTargetPipeline のコピーを確保する。
    /// @return *this のディープコピーを所有する unique_ptr。
    std::unique_ptr<FittedTargetTransform> FittedTargetPipeline::clone() const
    {
        return std::make_unique<FittedTargetPipeline>(*this);
    }

    // --- TargetPipeline ---

    /// @brief 未学習ステップの順序付きリストからターゲットパイプラインを構築する。
    /// @details 順方向適用順に steps の所有権を受け取る。
    /// @param[in] steps 未学習ターゲット変換ステップの順序付きベクタ。
    TargetPipeline::TargetPipeline(std::vector<std::unique_ptr<UnfittedTargetTransform>> steps) noexcept :
        steps_(std::move(steps))
    {
    }

    /// @brief 未学習ターゲットパイプラインをディープコピーする。
    /// @details 順方向順序を保ったまま各非ヌルステップをクローンする。
    /// @param[in] other コピー元の TargetPipeline。
    TargetPipeline::TargetPipeline(const TargetPipeline& other) : steps_(clone_ptr_vec(other.steps_)) {}

    /// @brief 未学習ターゲットパイプラインをディープコピー代入する。
    /// @details &other != this のとき、所有するステップを other のステップのディープクローンで置き換える。
    /// @param[in] other コピー元の TargetPipeline。
    /// @return *this への参照。
    TargetPipeline& TargetPipeline::operator=(const TargetPipeline& other)
    {
        if (this != &other)
        {
            steps_ = clone_ptr_vec(other.steps_);
        }
        return *this;
    }

    /// @brief コールスタック再帰を使わずにネストされた未学習ターゲットパイプラインステップを反復的に破棄する。
    TargetPipeline::~TargetPipeline()
    {
        PipelineAccess::destroy_steps<TargetPipeline>(steps_);
    }

    /// @brief ステップをクローンしてこのターゲットパイプラインの末尾に追加する。
    /// @details step をクローンして steps_ へ追加する左辺値オーバーロード。
    /// @param[in] step クローンして追加する未学習ターゲット変換。
    /// @return *this への参照。
    TargetPipeline& TargetPipeline::then(const UnfittedTargetTransform& step) &
    {
        steps_.push_back(step.clone());
        return *this;
    }

    /// @brief ステップをクローンしてこの右辺値ターゲットパイプラインの末尾に追加する。
    /// @details step をクローンして steps_ へ追加し *this を転送する右辺値オーバーロード。
    /// @param[in] step クローンして追加する未学習ターゲット変換。
    /// @return *this への右辺値参照。
    TargetPipeline&& TargetPipeline::then(const UnfittedTargetTransform& step) &&
    {
        steps_.push_back(step.clone());
        return std::move(*this);
    }

    /// @brief 所有ステップをこのターゲットパイプラインの末尾に追加する。
    /// @details 非ヌルの step を steps_ へムーブし、ヌルポインタは無視する。
    /// @param[in] step 追加する所有未学習ターゲット変換。
    /// @return *this への参照。
    TargetPipeline& TargetPipeline::then(std::unique_ptr<UnfittedTargetTransform> step) &
    {
        if (step != nullptr)
        {
            steps_.push_back(std::move(step));
        }
        return *this;
    }

    /// @brief 所有ステップをこの右辺値ターゲットパイプラインの末尾に追加する。
    /// @details 非ヌルの step を steps_ へムーブし *this を転送する。
    /// @param[in] step 追加する所有未学習ターゲット変換。
    /// @return *this への右辺値参照。
    TargetPipeline&& TargetPipeline::then(std::unique_ptr<UnfittedTargetTransform> step) &&
    {
        if (step != nullptr)
        {
            steps_.push_back(std::move(step));
        }
        return std::move(*this);
    }

    /// @brief 各ステップを前段ステップの出力に対して逐次学習する。
    /// @details 学習ターゲットを最初に検証した後、y を可変作業バッファへコピーし、各ステップを学習するたびに
    /// 段階的に変換する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時は FittedTargetPipeline、不正ターゲット・ヌルステップ・ステップ学習失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y または中間出力のいずれかの要素が非有限の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<FittedTargetPipeline, GprError> TargetPipeline::fit_typed(std::span<const double> y) const
    {
        if (auto check = detail::validate_target_vector(y); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        if (steps_.empty())
        {
            return FittedTargetPipeline{};
        }
        // ネストされたパイプラインが再帰しないよう、単一の可変作業バッファと明示的なフレームスタックを維持する。
        std::vector<double> buf(y.begin(), y.end());

        struct FitFrame
        {
            const std::vector<std::unique_ptr<UnfittedTargetTransform>>* steps;
            std::size_t idx;
            std::vector<std::unique_ptr<FittedTargetTransform>> fitted;
        };

        std::vector<FitFrame> stack;
        stack.push_back(FitFrame{.steps = &steps_, .idx = 0U, .fitted = {}});
        stack.back().fitted.reserve(steps_.size());

        while (true)
        {
            auto& top = stack.back();
            if (top.idx >= top.steps->size())
            {
                auto finished = std::move(top.fitted);
                stack.pop_back();
                if (stack.empty())
                {
                    return FittedTargetPipeline(std::move(finished));
                }
                stack.back().fitted.push_back(std::make_unique<FittedTargetPipeline>(std::move(finished)));
                continue;
            }
            const auto& step = (*top.steps)[top.idx++];
            if (step == nullptr)
            {
                return std::unexpected(GprError::invalid_config("target pipeline contains null step"));
            }
            if (const auto* sub_pipe = dynamic_cast<const TargetPipeline*>(step.get()))
            {
                if (auto check = detail::validate_target_vector(buf); !check)
                {
                    return std::unexpected(std::move(check).error());
                }
                const auto& sub_steps = PipelineAccess::steps(*sub_pipe);
                stack.push_back(FitFrame{.steps = &sub_steps, .idx = 0U, .fitted = {}});
                stack.back().fitted.reserve(sub_steps.size());
                continue;
            }
            auto fitted_step = step->fit(buf);
            if (!fitted_step)
            {
                return std::unexpected(std::move(fitted_step).error());
            }
            if (auto res = (*fitted_step)->transform(buf); !res)
            {
                return std::unexpected(std::move(res).error());
            }
            top.fitted.push_back(std::move(*fitted_step));
        }
    }

    /// @brief 各ステップを逐次学習し、ボックス化された学習済みターゲットパイプラインを返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時はボックス化された FittedTargetPipeline、不正ターゲット・ヌルステップ・ステップ学習失敗時は
    /// GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y または中間出力のいずれかの要素が非有限の場合。
    /// @retval GprErrorCode::InvalidConfig パイプラインのいずれかのステップポインタがヌルの場合。
    std::expected<std::unique_ptr<FittedTargetTransform>, GprError> TargetPipeline::fit(std::span<const double> y) const
    {
        auto typed = fit_typed(y);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedTargetPipeline>(std::move(*typed));
    }

    /// @brief この未学習ターゲットパイプラインの多相ディープコピーを返す。
    /// @details 新しい TargetPipeline のコピーを確保する。
    /// @return *this のディープコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedTargetTransform> TargetPipeline::clone() const
    {
        return std::make_unique<TargetPipeline>(*this);
    }

}  // namespace cxxgpr::transform
