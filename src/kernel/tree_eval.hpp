// SPDX-License-Identifier: Apache-2.0
/// @file tree_eval.hpp
/// @brief 共有スタック安全な反復型和・積カーネル式木評価器。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "core/noinline.hpp"
#include "kernel/rfp_ops.hpp"

/// @brief 内部実装名前空間 `cxxgpr::detail`。
namespace cxxgpr::detail
{

    /// @brief 平坦化された和・積カーネル式木を深いコールスタック再帰なしで反復的に評価します。
    /// @details 任意のネスト深度に対応するヒープオーバーフロー付きのインライン16フレームスタックを使用し、
    /// 座標カーネルおよび距離カーネル双方の評価順序、定数畳み込み、ネストされたスクラッチバッファ配置と完全に一致します。
    /// @tparam Term ASTノード型。
    /// @tparam BufMut 変更可能な出力／スクラッチビュー型（例: `RfpMut<T>` または `MatrixMut<T>`）。
    /// @tparam T スカラー型（`double` または `float`）。
    /// @tparam Ops `is_leaf`, `is_sum`, `children`, `is_constant`, `constant_scale`,
    /// `eval_leaf`, `ensure_nested`, `nested_level`, `add_buf`, `mul_buf`, `fill`, `scale`, `fail_empty`
    /// を提供するポリシー構造体。
    /// @param[in] root_term `root_term` パラメータ。
    /// @param[in,out] root_out `root_out` パラメータ。
    /// @param[in] root_scratch `root_scratch` パラメータ。
    /// @param[in] root_level_idx `root_level_idx` パラメータ。
    /// @param[in] ops `ops` パラメータ。
    /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
    template <typename Term, typename BufMut, typename T, typename Ops>
    [[nodiscard]] inline bool eval_kernel_tree(
        const Term& root_term, BufMut root_out, BufMut root_scratch, std::size_t root_level_idx, const Ops& ops
    )
    {
        struct Frame
        {
            const Term* term{nullptr};
            BufMut out{};
            BufMut scratch{};
            BufMut pending_rhs{};
            std::size_t level_idx{0U};
            std::size_t child_idx{0U};
            T scale{T{1}};
            bool is_sum{false};
            bool has_pending_rhs{false};
        };

        constexpr std::size_t k_inline_depth = 16U;
        std::array<Frame, k_inline_depth> inline_frames{};
        std::optional<std::vector<Frame>> overflow_frames;
        std::size_t depth = 0U;

        auto push_frame = [&](const Frame& frame)
        {
            if (depth < k_inline_depth)
            {
                inline_frames[depth] = frame;
            }
            else
            {
                if (!overflow_frames.has_value())
                {
                    overflow_frames.emplace();
                }
                overflow_frames->push_back(frame);
            }
            ++depth;
        };
        auto top_frame = [&]() noexcept -> Frame&
        {
            return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
        };
        auto pop_frame = [&]() noexcept
        {
            if (depth > k_inline_depth)
            {
                overflow_frames->pop_back();
            }
            --depth;
        };

        const Term* cur_term = &root_term;
        BufMut cur_out = root_out;
        BufMut cur_scratch = root_scratch;
        std::size_t cur_level = root_level_idx;

        for (;;)
        {
            bool has_completed = false;

            if (ops.is_leaf(*cur_term))
            {
                if (!ops.eval_leaf(*cur_term, cur_out, cur_level))
                {
                    return false;
                }
                has_completed = true;
            }
            else
            {
                const bool is_sum = ops.is_sum(*cur_term);
                const auto& terms = ops.children(*cur_term);
                if (terms.empty())
                {
                    return ops.fail_empty();
                }
                if (!is_sum)
                {
                    const T scale = ops.constant_scale(terms);
                    std::size_t first_idx = 0U;
                    while (first_idx < terms.size() && ops.is_constant(terms[first_idx]))
                    {
                        ++first_idx;
                    }
                    if (first_idx == terms.size())
                    {
                        ops.fill(cur_out, scale);
                        has_completed = true;
                    }
                    else
                    {
                        push_frame(
                            Frame{
                                .term = cur_term,
                                .out = cur_out,
                                .scratch = cur_scratch,
                                .pending_rhs = {},
                                .level_idx = cur_level,
                                .child_idx = first_idx + 1U,
                                .scale = scale,
                                .is_sum = false,
                                .has_pending_rhs = false,
                            }
                        );
                        cur_term = &terms[first_idx];
                    }
                }
                else
                {
                    push_frame(
                        Frame{
                            .term = cur_term,
                            .out = cur_out,
                            .scratch = cur_scratch,
                            .pending_rhs = {},
                            .level_idx = cur_level,
                            .child_idx = 1U,
                            .scale = T{1},
                            .is_sum = true,
                            .has_pending_rhs = false,
                        }
                    );
                    cur_term = &terms[0U];
                }
            }

            while (has_completed)
            {
                if (depth == 0U)
                {
                    return true;
                }
                Frame& frame = top_frame();
                if (frame.has_pending_rhs)
                {
                    if (frame.is_sum)
                    {
                        ops.add_buf(frame.out, frame.pending_rhs);
                    }
                    else
                    {
                        ops.mul_buf(frame.out, frame.pending_rhs);
                    }
                    frame.has_pending_rhs = false;
                }

                const auto& terms = ops.children(*frame.term);
                if (!frame.is_sum)
                {
                    while (frame.child_idx < terms.size() && ops.is_constant(terms[frame.child_idx]))
                    {
                        ++frame.child_idx;
                    }
                }

                if (frame.child_idx >= terms.size())
                {
                    if (!frame.is_sum && frame.scale != T{1})
                    {
                        ops.scale(frame.out, frame.scale);
                    }
                    pop_frame();
                    continue;
                }

                const Term& next_child = terms[frame.child_idx++];
                if (ops.is_leaf(next_child))
                {
                    frame.pending_rhs = frame.scratch;
                    frame.has_pending_rhs = true;
                    cur_term = &next_child;
                    cur_out = frame.scratch;
                    cur_scratch = frame.out;
                    cur_level = frame.level_idx;
                }
                else
                {
                    if (!ops.ensure_nested(frame.level_idx))
                    {
                        return false;
                    }
                    BufMut buf = ops.nested_level(frame.level_idx);
                    frame.pending_rhs = buf;
                    frame.has_pending_rhs = true;
                    cur_term = &next_child;
                    cur_out = buf;
                    cur_scratch = frame.scratch;
                    cur_level = frame.level_idx + 1U;
                }
                has_completed = false;
            }
        }
    }

    /// @brief 和・積カーネル木の自己共分散対角成分を深い再帰なしで反復的に評価します。
    /// @details フレーム間で生ポインタではなく論理スライスレベルを保持するため、走査中に基底スクラッチベクタが
    /// 安全にリサイズされても親フレームの参照が無効化されません。
    /// @tparam Term ASTノード型。
    /// @tparam T スカラー型（`double` または `float`）。
    /// @tparam Ops `is_leaf`, `is_sum`, `children`, `eval_leaf`, `scratch_slice` および
    /// `fail_empty` を提供するポリシー構造体。
    /// @param[in] root_term `root_term` パラメータ。
    /// @param[in,out] root_out `root_out` パラメータ。
    /// @param[in] root_level_idx `root_level_idx` パラメータ。
    /// @param[in] ops `ops` パラメータ。
    /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
    template <typename Term, typename T, typename Ops>
    [[nodiscard]] inline bool eval_kernel_diag_tree(
        const Term& root_term, std::span<T> root_out, std::size_t root_level_idx, const Ops& ops
    )
    {
        struct DiagFrame
        {
            const Term* term{nullptr};
            std::size_t out_slice_level{0U};
            std::size_t level_idx{0U};
            std::size_t child_idx{0U};
            bool out_is_root{false};
            bool is_sum{false};
            bool has_pending_sub{false};
        };

        const std::size_t n = root_out.size();
        constexpr std::size_t k_inline_depth = 16U;
        std::array<DiagFrame, k_inline_depth> inline_frames{};
        std::optional<std::vector<DiagFrame>> overflow_frames;
        std::size_t depth = 0U;

        auto push_frame = [&](const DiagFrame& frame)
        {
            if (depth < k_inline_depth)
            {
                inline_frames[depth] = frame;
            }
            else
            {
                if (!overflow_frames.has_value())
                {
                    overflow_frames.emplace();
                }
                overflow_frames->push_back(frame);
            }
            ++depth;
        };
        auto top_frame = [&]() noexcept -> DiagFrame&
        {
            return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
        };
        auto pop_frame = [&]() noexcept
        {
            if (depth > k_inline_depth)
            {
                overflow_frames->pop_back();
            }
            --depth;
        };

        const Term* cur_term = &root_term;
        bool cur_out_is_root = true;
        std::size_t cur_out_slice_level = 0U;
        std::size_t cur_level = root_level_idx;

        for (;;)
        {
            bool has_completed = false;
            if (ops.is_leaf(*cur_term))
            {
                T* out_ptr = cur_out_is_root ? root_out.data() : ops.scratch_slice(cur_out_slice_level, n);
                if (out_ptr == nullptr)
                {
                    return false;
                }
                if (!ops.eval_leaf(*cur_term, std::span<T>(out_ptr, n)))
                {
                    return false;
                }
                has_completed = true;
            }
            else
            {
                const bool is_sum = ops.is_sum(*cur_term);
                const auto& terms = ops.children(*cur_term);
                if (terms.empty())
                {
                    return ops.fail_empty();
                }
                push_frame(
                    DiagFrame{
                        .term = cur_term,
                        .out_slice_level = cur_out_slice_level,
                        .level_idx = cur_level,
                        .child_idx = 1U,
                        .out_is_root = cur_out_is_root,
                        .is_sum = is_sum,
                        .has_pending_sub = false,
                    }
                );
                cur_term = &terms[0U];
                continue;
            }

            while (has_completed)
            {
                if (depth == 0U)
                {
                    return true;
                }
                DiagFrame& top = top_frame();
                if (top.has_pending_sub)
                {
                    T* out_ptr = top.out_is_root ? root_out.data() : ops.scratch_slice(top.out_slice_level, n);
                    T* sub_ptr = ops.scratch_slice(top.level_idx, n);
                    if (out_ptr == nullptr || sub_ptr == nullptr)
                    {
                        return false;
                    }
                    for (std::size_t idx = 0U; idx < n; ++idx)
                    {
                        if (top.is_sum)
                        {
                            out_ptr[idx] += sub_ptr[idx];
                        }
                        else
                        {
                            out_ptr[idx] *= sub_ptr[idx];
                        }
                    }
                    top.has_pending_sub = false;
                }
                const auto& terms = ops.children(*top.term);
                if (top.child_idx < terms.size())
                {
                    if (ops.scratch_slice(top.level_idx, n) == nullptr)
                    {
                        return false;
                    }
                    top.has_pending_sub = true;
                    cur_term = &terms[top.child_idx++];
                    cur_out_is_root = false;
                    cur_out_slice_level = top.level_idx;
                    cur_level = top.level_idx + 1U;
                    has_completed = false;
                }
                else
                {
                    pop_frame();
                }
            }
        }
    }

    /// @brief スクラッチコピーなしで事前計算済みリーフRFPグラム行列を反復結合し、定数・白色雑音葉を畳み込みます。
    /// @tparam Term ASTノード型。
    /// @tparam T スカラー型（`double` または `float`）。
    /// @tparam Ops `is_leaf`, `is_sum`, `children`, `is_constant`, `is_white`, `leaf_gram`, `ensure_nested`,
    /// `nested_level`, `fail_empty` を提供するポリシー型。
    /// @param[in] root_term 結合対象のルートASTノード。
    /// @param[out] root_out 通常下三角RFP出力先ビュー。
    /// @param[in] root_level_idx 初期ネスト再帰深さインデックス。
    /// @param[in] ops リーフ種別・グラム参照・ネストバッファ操作ポリシー。
    /// @return 成功時は true、エラー記録時は false。
    template <typename Term, KernelScalarConcept T, typename Ops>
    [[nodiscard]] inline bool eval_combine_rfp_tree(
        const Term& root_term, RfpMut<T> root_out, std::size_t root_level_idx, const Ops& ops
    )
    {
        const std::size_t n = root_out.order();
        if (n == 0U)
        {
            return true;
        }

        struct CombineFrame
        {
            const Term* term{nullptr};
            T* out_data{nullptr};
            T* pending_rhs{nullptr};
            std::size_t level_idx{0U};
            std::size_t child_idx{0U};
            T scale{T{1}};
            bool is_sum{false};
        };

        constexpr std::size_t k_inline_depth = 16U;
        std::array<CombineFrame, k_inline_depth> inline_frames{};
        std::optional<std::vector<CombineFrame>> overflow_frames;
        std::size_t depth = 0U;

        auto push_frame = [&](const CombineFrame& frame)
        {
            if (depth < k_inline_depth)
            {
                inline_frames[depth] = frame;
            }
            else
            {
                if (!overflow_frames.has_value())
                {
                    overflow_frames.emplace();
                }
                overflow_frames->push_back(frame);
            }
            ++depth;
        };
        auto top_frame = [&]() noexcept -> CombineFrame&
        {
            return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
        };
        auto pop_frame = [&]() noexcept
        {
            if (depth > k_inline_depth)
            {
                overflow_frames->pop_back();
            }
            --depth;
        };

        const Term* cur_term = &root_term;
        T* cur_out = root_out.data();
        std::size_t cur_level = root_level_idx;

        for (;;)
        {
            bool has_completed = false;
            const RfpMut<T> cur_rfp(cur_out, n);
            if (ops.is_leaf(*cur_term))
            {
                copy_rfp(cur_rfp, ops.leaf_gram(*cur_term));
                has_completed = true;
            }
            else if (!ops.is_sum(*cur_term))
            {
                const auto& terms = ops.children(*cur_term);
                if (terms.empty())
                {
                    return ops.fail_empty();
                }
                T scale = T{1};
                for (const auto& ch : terms)
                {
                    if (ops.is_constant(ch))
                    {
                        scale *= ops.leaf_gram(ch)(0U, 0U);
                    }
                }
                std::size_t first_idx = 0U;
                while (first_idx < terms.size() && ops.is_constant(terms[first_idx]))
                {
                    ++first_idx;
                }
                if (first_idx == terms.size())
                {
                    fill_rfp(cur_rfp, scale);
                    has_completed = true;
                }
                else
                {
                    std::size_t next_idx = first_idx + 1U;
                    while (next_idx < terms.size() && ops.is_constant(terms[next_idx]))
                    {
                        ++next_idx;
                    }
                    if (ops.is_leaf(terms[first_idx]) && next_idx == terms.size())
                    {
                        copy_scaled_rfp(cur_rfp, ops.leaf_gram(terms[first_idx]), scale);
                        has_completed = true;
                    }
                    else
                    {
                        push_frame(
                            CombineFrame{
                                .term = cur_term,
                                .out_data = cur_out,
                                .pending_rhs = nullptr,
                                .level_idx = cur_level,
                                .child_idx = first_idx + 1U,
                                .scale = scale,
                                .is_sum = false,
                            }
                        );
                        cur_term = &terms[first_idx];
                        continue;
                    }
                }
            }
            else
            {
                const auto& terms = ops.children(*cur_term);
                if (terms.empty())
                {
                    return ops.fail_empty();
                }
                push_frame(
                    CombineFrame{
                        .term = cur_term,
                        .out_data = cur_out,
                        .pending_rhs = nullptr,
                        .level_idx = cur_level,
                        .child_idx = 1U,
                        .scale = T{1},
                        .is_sum = true,
                    }
                );
                cur_term = &terms[0U];
                continue;
            }

            while (has_completed)
            {
                if (depth == 0U)
                {
                    return true;
                }
                CombineFrame& top = top_frame();
                const RfpMut<T> out_rfp(top.out_data, n);
                if (top.pending_rhs != nullptr)
                {
                    if (top.is_sum)
                    {
                        add_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                    }
                    else
                    {
                        mul_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                    }
                    top.pending_rhs = nullptr;
                }
                const auto& terms = ops.children(*top.term);
                while (top.child_idx < terms.size())
                {
                    const Term& child = terms[top.child_idx++];
                    if (!top.is_sum && ops.is_constant(child))
                    {
                        continue;
                    }
                    if (ops.is_leaf(child))
                    {
                        if (top.is_sum)
                        {
                            if (ops.is_white(child))
                            {
                                add_diag_rfp(out_rfp, ops.leaf_gram(child)(0U, 0U));
                            }
                            else if (ops.is_constant(child))
                            {
                                add_scalar_rfp(out_rfp, ops.leaf_gram(child)(0U, 0U));
                            }
                            else
                            {
                                add_rfp(out_rfp, ops.leaf_gram(child));
                            }
                        }
                        else
                        {
                            mul_rfp(out_rfp, ops.leaf_gram(child));
                        }
                        continue;
                    }
                    if (!ops.ensure_nested(top.level_idx))
                    {
                        return false;
                    }
                    const RfpMut<T> buf = ops.nested_level(top.level_idx);
                    top.pending_rhs = buf.data();
                    cur_term = &child;
                    cur_out = buf.data();
                    cur_level = top.level_idx + 1U;
                    has_completed = false;
                    break;
                }
                if (has_completed)
                {
                    if (!top.is_sum && top.scale != T{1})
                    {
                        scale_rfp(out_rfp, top.scale);
                    }
                    pop_frame();
                }
            }
        }
    }

    /// @brief 再帰呼び出しなしでコンパイル済み和・積 AST 木を反復的にディープコピーする。
    /// @tparam Term コンパイル済み AST ノード型。
    /// @tparam SumTerm 和ノード型。
    /// @tparam ProductTerm 積ノード型。
    /// @tparam IsLeafFn `bool(const Term&)` を返すリーフ判定関数型。
    /// @param[in] src 複製元のルートコンパイル済み項。
    /// @param[in] is_leaf リーフノード判定述語。
    /// @return 複製されたコンパイル済み項。
    template <typename Term, typename SumTerm, typename ProductTerm, typename IsLeafFn>
    [[nodiscard]] inline Term clone_compiled_term_iterative(const Term& src, IsLeafFn&& is_leaf)
    {
        if (is_leaf(src))
        {
            return src;
        }

        struct Frame
        {
            const std::vector<Term>* src_terms;
            std::size_t idx;
            bool is_sum;
            std::size_t param_begin;
            std::size_t param_end;
            std::vector<Term> dst_terms;
        };

        std::vector<Frame> stack;
        auto push_composite = [&stack](const Term& t)
        {
            if (const auto* s = std::get_if<SumTerm>(&t))
            {
                stack.push_back(
                    Frame{
                        .src_terms = &s->terms,
                        .idx = 0U,
                        .is_sum = true,
                        .param_begin = s->param_begin,
                        .param_end = s->param_end,
                        .dst_terms = {},
                    }
                );
                stack.back().dst_terms.reserve(s->terms.size());
            }
            else
            {
                const auto& p = std::get<ProductTerm>(t);
                stack.push_back(
                    Frame{
                        .src_terms = &p.terms,
                        .idx = 0U,
                        .is_sum = false,
                        .param_begin = p.param_begin,
                        .param_end = p.param_end,
                        .dst_terms = {},
                    }
                );
                stack.back().dst_terms.reserve(p.terms.size());
            }
        };
        push_composite(src);
        while (true)
        {
            auto& top = stack.back();
            if (top.idx >= top.src_terms->size())
            {
                Term finished = top.is_sum ? Term(
                                                 SumTerm{
                                                     .terms = std::move(top.dst_terms),
                                                     .param_begin = top.param_begin,
                                                     .param_end = top.param_end,
                                                 }
                                             )
                                           : Term(
                                                 ProductTerm{
                                                     .terms = std::move(top.dst_terms),
                                                     .param_begin = top.param_begin,
                                                     .param_end = top.param_end,
                                                 }
                                             );
                stack.pop_back();
                if (stack.empty())
                {
                    return finished;
                }
                stack.back().dst_terms.push_back(std::move(finished));
                continue;
            }
            const Term& child = (*top.src_terms)[top.idx++];
            if (is_leaf(child))
            {
                top.dst_terms.push_back(child);
            }
            else
            {
                push_composite(child);
            }
        }
    }

    /// @brief 再帰呼び出しなしでネストされた和・積部分木を反復的に破棄する。
    /// @tparam Term コンパイル済み AST ノード型。
    /// @tparam SumTerm 和ノード型。
    /// @tparam ProductTerm 積ノード型。
    /// @param[in,out] target 破棄対象のルートコンパイル済み項。
    template <typename Term, typename SumTerm, typename ProductTerm>
    inline void destroy_compiled_term_iterative(Term& target) noexcept
    {
        std::vector<Term> pending;
        try
        {
            pending.push_back(std::move(target));
            while (!pending.empty())
            {
                Term cur = std::move(pending.back());
                pending.pop_back();
                if (auto* s = std::get_if<SumTerm>(&cur))
                {
                    for (auto& child : s->terms)
                    {
                        pending.push_back(std::move(child));
                    }
                    s->terms.clear();
                }
                else if (auto* p = std::get_if<ProductTerm>(&cur))
                {
                    for (auto& child : p->terms)
                    {
                        pending.push_back(std::move(child));
                    }
                    p->terms.clear();
                }
            }
        }
        catch (...)
        {
            // 破棄中に OOM が発生した場合は有界クリーンアップにフォールバックする（noexcept 境界は送出不可）。
            return;
        }
    }

    /// @brief コンパイル済み AST 項の評価に必要なネスト中間バッファ深さを反復計算する。
    /// @tparam Term コンパイル済み AST ノード型。
    /// @tparam SumTerm 和ノード型。
    /// @tparam ProductTerm 積ノード型。
    /// @tparam IsLeafFn `bool(const Term&)` を返すリーフ判定関数型。
    /// @param[in] term 解析対象のコンパイル済み AST ノード。
    /// @param[in] is_leaf リーフノード判定述語。
    /// @return 全部分木にわたって必要なネストバッファ深さの最大値。
    template <typename Term, typename SumTerm, typename ProductTerm, typename IsLeafFn>
    [[nodiscard]] inline std::size_t compute_compiled_nested_depth(const Term& term, IsLeafFn&& is_leaf) noexcept
    {
        struct DepthFrame
        {
            const Term* node;
            std::size_t depth;
        };

        std::vector<DepthFrame> work;
        std::size_t max_depth = 0U;
        try
        {
            work.push_back(DepthFrame{.node = &term, .depth = 0U});
            while (!work.empty())
            {
                const DepthFrame cur = work.back();
                work.pop_back();
                const std::vector<Term>* children = nullptr;
                if (const auto* s = std::get_if<SumTerm>(cur.node))
                {
                    children = &s->terms;
                }
                else if (const auto* p = std::get_if<ProductTerm>(cur.node))
                {
                    children = &p->terms;
                }
                else
                {
                    continue;
                }
                for (const auto& child : *children)
                {
                    if (!is_leaf(child))
                    {
                        const std::size_t child_depth = cur.depth + 1U;
                        max_depth = std::max(max_depth, child_depth);
                        work.push_back(DepthFrame{.node = &child, .depth = child_depth});
                    }
                }
            }
        }
        catch (...)
        {
            return max_depth;
        }
        return max_depth;
    }

    /// @brief アウトオブラインで `err` に `WorkspaceTooSmall` を設定する。
    /// @param[out] err 出力先エラースロット。
    /// @return 常に `false`。
    [[nodiscard]] inline CXXGPR_NOINLINE bool fail_tree_workspace_too_small(std::optional<GprError>& err) noexcept
    {
        err = GprError::workspace_too_small();
        return false;
    }

    /// @brief 空の合成ノードに対する `UnsupportedKernelOperation` をアウトオブラインで `err` に設定する。
    /// @param[out] err 出力先エラースロット。
    /// @return 常に `false`。
    [[nodiscard]] inline CXXGPR_NOINLINE bool fail_tree_empty_composite(std::optional<GprError>& err)
    {
        err = GprError::unsupported_kernel_operation("composite kernel has no terms");
        return false;
    }

    /// @brief アウトオブラインで `std::expected<void, GprError>` の失敗エラーを `err` に捕捉する。
    /// @param[in] res 検査対象の expected 結果。
    /// @param[out] err 出力先エラースロット。
    /// @return 成功時は `true`、エラー捕捉時は `false`。
    [[nodiscard]] inline CXXGPR_NOINLINE bool capture_tree_expected(
        std::expected<void, GprError>&& res, std::optional<GprError>& err
    ) noexcept
    {
        if (res.has_value())
        {
            return true;
        }
        err = std::move(res).error();
        return false;
    }

    /// @brief ネストバッファプールが指定階層および行列サイズを収容できるか検証する。
    /// @tparam NestedT ネストバッファプール型。
    /// @param[in] nested 検査対象のネストバッファプール。
    /// @param[in] level_idx 必要な 0 始まり階層インデックス。
    /// @param[in] rows 必要な行容量。
    /// @param[in] cols 必要な列容量。
    /// @param[out] err 容量不足時に `WorkspaceTooSmall` が書き込まれるスロット。
    /// @return 十分な容量があれば `true`、不足時は `false`。
    template <typename NestedT>
    [[nodiscard]] inline bool ensure_tree_nested_ok(
        const NestedT& nested, std::size_t level_idx, std::size_t rows, std::size_t cols, std::optional<GprError>& err
    ) noexcept
    {
        if (nested.depth() <= level_idx || nested.rows() < rows || nested.cols() < cols)
        {
            return fail_tree_workspace_too_small(err);
        }
        return true;
    }

}  // namespace cxxgpr::detail
