// SPDX-License-Identifier: Apache-2.0
/// @file tree_eval.hpp
/// @brief Shared stack-safe iterative Sum/Product kernel expression tree evaluators.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace cxxgpr::detail
{

    /// @brief Evaluates a flattened Sum/Product kernel expression tree iteratively without deep call-stack recursion.
    /// @details Uses an inline 16-frame stack with heap overflow for arbitrary nesting depth, matching the exact
    /// evaluation order, constant-folding, and nested scratch buffer layout of both coordinate and distance kernels.
    /// @tparam Term AST node type.
    /// @tparam BufMut Mutable output/scratch view type (e.g. `RfpMut<T>` or `MatrixMut<T>`).
    /// @tparam T Scalar type (`double` or `float`).
    /// @tparam Ops Policy struct providing `is_leaf`, `is_sum`, `children`, `is_constant`, `constant_scale`,
    /// `eval_leaf`, `ensure_nested`, `nested_level`, `add_buf`, `mul_buf`, `fill`, `scale`, and `fail_empty`.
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
                        push_frame(Frame{
                            .term = cur_term,
                            .out = cur_out,
                            .scratch = cur_scratch,
                            .pending_rhs = {},
                            .level_idx = cur_level,
                            .child_idx = first_idx + 1U,
                            .scale = scale,
                            .is_sum = false,
                            .has_pending_rhs = false,
                        });
                        cur_term = &terms[first_idx];
                    }
                }
                else
                {
                    push_frame(Frame{
                        .term = cur_term,
                        .out = cur_out,
                        .scratch = cur_scratch,
                        .pending_rhs = {},
                        .level_idx = cur_level,
                        .child_idx = 1U,
                        .scale = T{1},
                        .is_sum = true,
                        .has_pending_rhs = false,
                    });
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

    /// @brief Evaluates the self-covariance diagonal of a Sum/Product kernel tree iteratively without deep recursion.
    /// @details Stores logical slice levels rather than raw pointers across frames, so backing scratch vectors may
    /// safely resize during traversal without invalidating parent frame references.
    /// @tparam Term AST node type.
    /// @tparam T Scalar type (`double` or `float`).
    /// @tparam Ops Policy struct providing `is_leaf`, `is_sum`, `children`, `eval_leaf`, `scratch_slice`, and
    /// `fail_empty`.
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
                push_frame(DiagFrame{
                    .term = cur_term,
                    .out_slice_level = cur_out_slice_level,
                    .level_idx = cur_level,
                    .child_idx = 1U,
                    .out_is_root = cur_out_is_root,
                    .is_sum = is_sum,
                    .has_pending_sub = false,
                });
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

}  // namespace cxxgpr::detail
