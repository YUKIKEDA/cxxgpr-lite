// SPDX-License-Identifier: Apache-2.0
/// @file distance_spec.cpp
/// @brief Distance-kernel AST, DSL slots, DistanceSource binding, and persistence description/rebuild bridge.

#include "kernel/distance_internal.hpp"

#include "cxxgpr/core/checked.hpp"

#include <atomic>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "core/noinline.hpp"
#include "kernel/distance_desc.hpp"
#include "kernel/leaf_eval.hpp"

namespace cxxgpr
{
    namespace
    {

        /// @brief Process-wide atomic counter generating unique non-zero `SlotId` identifiers.
        /// @details Incremented with relaxed memory order because slot IDs only need uniqueness across slots, not
        /// cross-thread memory synchronization.
        std::atomic<std::uint64_t> g_next_slot_id{1};



        /// @brief Writes the log-space parameters of one leaf at offset, in a stack frame of its own.
        /// @details Keeps the std::expected temporary of the leaf query out of the frames of the recursive walk.
        /// @param[in] leaf Kernel leaf to query.
        /// @param[out] out Full flattened output parameter span.
        /// @param[in] offset Index in out of the first parameter of leaf.
        /// @param[out] status Set to the error of the leaf query when it fails.
        /// @return Offset immediately following the parameters of leaf.
        CXXGPR_NOINLINE std::size_t fill_leaf_params(
            const KernelLeaf& leaf, std::span<double> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            status = detail::leaf_get_params(leaf, out.subspan(offset, count));
            return offset + count;
        }

        /// @brief Writes the open intervals of one leaf at offset, in a stack frame of its own.
        /// @details Keeps the std::expected temporary of the leaf query out of the frames of the recursive walk.
        /// @param[in] leaf Kernel leaf to query.
        /// @param[out] out Full flattened output interval span.
        /// @param[in] offset Index in out of the first interval of leaf.
        /// @param[out] status Set to the error of the leaf query when it fails.
        /// @return Offset immediately following the intervals of leaf.
        CXXGPR_NOINLINE std::size_t fill_leaf_bounds(
            const KernelLeaf& leaf, std::span<Interval> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            status = detail::leaf_bounds_into(leaf, out.subspan(offset, count));
            return offset + count;
        }

    }  // namespace


    /// @brief Destroys composite subtrees iteratively so deep distance kernel trees do not overflow the stack.
    /// @tparam Mode Distance kernel mode tag (`DistanceOnly` or `WithPoints`).
    template <DistanceModeConcept Mode> DistanceKernel<Mode>::~DistanceKernel() noexcept
    {
        if (!root_ || root_.use_count() != 1L)
        {
            return;
        }
        try
        {
            std::vector<std::shared_ptr<const InternalNode>> work;
            work.push_back(std::move(root_));
            auto push_unique = [&work](std::shared_ptr<const InternalNode>& child)
            {
                if (child && child.use_count() == 1L)
                {
                    work.push_back(std::move(child));
                }
                else
                {
                    child.reset();
                }
            };
            while (!work.empty())
            {
                auto cur = std::move(work.back());
                work.pop_back();
                if (const auto* s = std::get_if<typename InternalNode::Sum>(&cur->data))
                {
                    push_unique(s->lhs);
                    push_unique(s->rhs);
                }
                else if (const auto* p = std::get_if<typename InternalNode::Product>(&cur->data))
                {
                    push_unique(p->lhs);
                    push_unique(p->rhs);
                }
            }
        }
        catch (...)
        {
            // Best-effort iterative teardown; remaining links fall back to default member destruction.
            return;
        }
    }

    /// @brief Friend helper encapsulating recursive `DistanceKernel<Mode>` AST inspection and transformation.
    /// @details Isolates internal tree manipulation (`promote_node`, `from_coord_spec`, parameter/bound/slot walks, and
    /// operator builders) from public header exposure.
    struct DistanceKernelAccess
    {
        /// @brief Shorthand alias for `DistanceKernel<Mode>::InternalNode`.
        /// @tparam Mode Distance kernel mode tag (`DistanceOnly` or `WithPoints`).
        template <DistanceModeConcept Mode> using Node = DistanceKernel<Mode>::InternalNode;

        /// @brief Converts a `DistanceOnly` AST node into a `Node<Mode>` tree.
        /// @details Copies directly when `Mode` is `DistanceOnly` and recursively reconstructs
        /// `InternalNode<WithPoints>` nodes when promoting to `WithPoints`.
        /// @tparam Mode Target distance kernel mode tag.
        /// @param[in] src Source `DistanceOnly` AST node.
        /// @return Shared immutable pointer to the promoted `Node<Mode>`.
        template <DistanceModeConcept Mode>
        static std::shared_ptr<const Node<Mode>> promote_node(const DistanceKernel<DistanceOnly>::InternalNode& src)
        {
            if constexpr (std::same_as<Mode, DistanceOnly>)
            {
                return std::make_shared<const Node<Mode>>(src);
            }
            else
            {
                if (const auto* s = std::get_if<SuppliedScalarNode>(&src.data))
                {
                    return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = *s});
                }
                if (const auto* a = std::get_if<SuppliedArdNode>(&src.data))
                {
                    return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = *a});
                }
                if (const auto* c = std::get_if<CoordLeafNode>(&src.data))
                {
                    return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = *c});
                }
                if (const auto* sum = std::get_if<DistanceKernel<DistanceOnly>::InternalNode::Sum>(&src.data))
                {
                    auto lhs_ptr = promote_node<WithPoints>(*sum->lhs);
                    auto rhs_ptr = promote_node<WithPoints>(*sum->rhs);
                    Node<WithPoints>::Sum snode{.lhs = std::move(lhs_ptr), .rhs = std::move(rhs_ptr)};
                    return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = std::move(snode)});
                }
                const auto& prod = std::get<DistanceKernel<DistanceOnly>::InternalNode::Product>(src.data);
                auto lhs_ptr = promote_node<WithPoints>(*prod.lhs);
                auto rhs_ptr = promote_node<WithPoints>(*prod.rhs);
                Node<WithPoints>::Product pnode{.lhs = std::move(lhs_ptr), .rhs = std::move(rhs_ptr)};
                return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = std::move(pnode)});
            }
        }

        /// @brief Converts a coordinate `KernelSpec` tree into `Node<WithPoints>` coordinate-leaf nodes.
        /// @details Preserves binary `Sum` and `Product` topology and depth-first left-to-right ordering.
        /// @param[in] spec Source coordinate-based `KernelSpec`.
        /// @return Shared immutable pointer to the equivalent `Node<WithPoints>` subtree.
        static std::shared_ptr<const Node<WithPoints>> from_coord_spec(const KernelSpec& spec)
        {
            if (const auto* leaf = std::get_if<KernelLeaf>(&spec.node_))
            {
                return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = CoordLeafNode{.leaf = *leaf}});
            }
            if (const auto* sum = std::get_if<KernelSpec::SumNode>(&spec.node_))
            {
                auto lhs_ptr = from_coord_spec(*sum->lhs);
                auto rhs_ptr = from_coord_spec(*sum->rhs);
                Node<WithPoints>::Sum snode{.lhs = std::move(lhs_ptr), .rhs = std::move(rhs_ptr)};
                return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = std::move(snode)});
            }
            const auto& prod = std::get<KernelSpec::ProductNode>(spec.node_);
            auto lhs_ptr = from_coord_spec(*prod.lhs);
            auto rhs_ptr = from_coord_spec(*prod.rhs);
            Node<WithPoints>::Product pnode{.lhs = std::move(lhs_ptr), .rhs = std::move(rhs_ptr)};
            return std::make_shared<const Node<WithPoints>>(Node<WithPoints>{.data = std::move(pnode)});
        }

        /// @brief Recursively counts total log-space hyperparameters under `node`.
        /// @details Sums leaf parameter counts in depth-first left-to-right order.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node AST node to inspect.
        /// @return Total hyperparameter count under `node`.
        template <DistanceModeConcept Mode> static std::size_t count_params(const Node<Mode>& node) noexcept
        {
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                return detail::leaf_num_params(s->leaf);
            }
            if (const auto* a = std::get_if<SuppliedArdNode>(&node.data))
            {
                return detail::leaf_num_params(a->leaf);
            }
            if (const auto* c = std::get_if<CoordLeafNode>(&node.data))
            {
                return detail::leaf_num_params(c->leaf);
            }
            if (const auto* sum = std::get_if<typename Node<Mode>::Sum>(&node.data))
            {
                return count_params<Mode>(*sum->lhs) + count_params<Mode>(*sum->rhs);
            }
            if (const auto* prod = std::get_if<typename Node<Mode>::Product>(&node.data))
            {
                return count_params<Mode>(*prod->lhs) + count_params<Mode>(*prod->rhs);
            }
            return 0;
        }

        /// @brief Recursively writes flattened log-space hyperparameters under `node` into `out`.
        /// @details Traverses leaves depth-first left-to-right, short-circuiting if `status` records an error.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node AST node to inspect.
        /// @param[out] out Destination span of log-space hyperparameters.
        /// @param[in] offset Starting element offset inside `out`.
        /// @param[in,out] status Cumulative validation status updated on leaf read errors.
        /// @return Updated offset after consuming `node`'s hyperparameters.
        template <DistanceModeConcept Mode>
        static std::size_t fill_params(
            const Node<Mode>& node, std::span<double> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            if (!status.has_value())
            {
                return offset;
            }
            const KernelLeaf* leaf = nullptr;
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                leaf = &s->leaf;
            }
            else if (const auto* a = std::get_if<SuppliedArdNode>(&node.data))
            {
                leaf = &a->leaf;
            }
            else if (const auto* c = std::get_if<CoordLeafNode>(&node.data))
            {
                leaf = &c->leaf;
            }
            if (leaf != nullptr)
            {
                return fill_leaf_params(*leaf, out, offset, status);
            }
            if (const auto* sum = std::get_if<typename Node<Mode>::Sum>(&node.data))
            {
                offset = fill_params<Mode>(*sum->lhs, out, offset, status);
                return fill_params<Mode>(*sum->rhs, out, offset, status);
            }
            if (const auto* prod = std::get_if<typename Node<Mode>::Product>(&node.data))
            {
                offset = fill_params<Mode>(*prod->lhs, out, offset, status);
                return fill_params<Mode>(*prod->rhs, out, offset, status);
            }
            return offset;
        }

        /// @brief Recursively writes flattened open hyperparameter intervals under `node` into `out`.
        /// @details Traverses leaves depth-first left-to-right, short-circuiting if `status` records an error.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node AST node to inspect.
        /// @param[out] out Destination span of `Interval` bounds.
        /// @param[in] offset Starting element offset inside `out`.
        /// @param[in,out] status Cumulative validation status updated on leaf read errors.
        /// @return Updated offset after consuming `node`'s intervals.
        template <DistanceModeConcept Mode>
        static std::size_t fill_bounds(
            const Node<Mode>& node, std::span<Interval> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            if (!status.has_value())
            {
                return offset;
            }
            const KernelLeaf* leaf = nullptr;
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                leaf = &s->leaf;
            }
            else if (const auto* a = std::get_if<SuppliedArdNode>(&node.data))
            {
                leaf = &a->leaf;
            }
            else if (const auto* c = std::get_if<CoordLeafNode>(&node.data))
            {
                leaf = &c->leaf;
            }
            if (leaf != nullptr)
            {
                return fill_leaf_bounds(*leaf, out, offset, status);
            }
            if (const auto* sum = std::get_if<typename Node<Mode>::Sum>(&node.data))
            {
                offset = fill_bounds<Mode>(*sum->lhs, out, offset, status);
                return fill_bounds<Mode>(*sum->rhs, out, offset, status);
            }
            if (const auto* prod = std::get_if<typename Node<Mode>::Product>(&node.data))
            {
                offset = fill_bounds<Mode>(*prod->lhs, out, offset, status);
                return fill_bounds<Mode>(*prod->rhs, out, offset, status);
            }
            return offset;
        }

        /// @brief Persistently constructs a new `Node<Mode>` tree with updated log-space parameters.
        /// @details Clones modified leaf nodes without mutating the existing AST so parameter validation failures leave
        /// the source kernel untouched.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node Source AST node to rebuild.
        /// @param[in] params Log-space parameter span for the entire kernel.
        /// @param[in,out] offset Running offset advanced across leaves in depth-first left-to-right order.
        /// @return Newly allocated AST root on success, or bounds/parameter error.
        template <DistanceModeConcept Mode>
        static std::expected<std::shared_ptr<const Node<Mode>>, GprError> with_updated_params(
            const Node<Mode>& node, std::span<const double> params, std::size_t& offset
        )
        {
            std::expected<void, GprError> status;
            auto updated = update_params_node<Mode>(node, params, offset, status);
            if (updated == nullptr)
            {
                return std::unexpected(std::move(status).error());
            }
            return updated;
        }

        /// @brief Copies one leaf node with its log-space parameters replaced, in a stack frame of its own.
        /// @details Clones the leaf before mutating it, so that a rejected slice leaves the source tree untouched.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node Source leaf node: a supplied scalar, supplied ARD, or coordinate leaf.
        /// @param[in] params Log-space parameter span for the entire kernel.
        /// @param[in,out] offset Index in params of the first parameter of the leaf; advanced past them on success.
        /// @param[out] status Set to the error of the leaf when it rejects its slice.
        /// @return Newly allocated leaf node, or a null pointer when status holds the error.
        template <DistanceModeConcept Mode>
        CXXGPR_NOINLINE static std::shared_ptr<const Node<Mode>> update_leaf_node(
            const Node<Mode>& node,
            std::span<const double> params,
            std::size_t& offset,
            std::expected<void, GprError>& status
        )
        {
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                KernelLeaf copy = s->leaf;
                const std::size_t count = detail::leaf_num_params(copy);
                if (auto res = detail::leaf_set_params(copy, params.subspan(offset, count)); !res.has_value())
                {
                    status = std::unexpected(std::move(res).error());
                    return nullptr;
                }
                offset += count;
                return std::make_shared<const Node<Mode>>(Node<Mode>{
                    .data = SuppliedScalarNode{.slot = s->slot, .leaf = std::move(copy)}
                });
            }
            if (const auto* a = std::get_if<SuppliedArdNode>(&node.data))
            {
                KernelLeaf copy = a->leaf;
                const std::size_t count = detail::leaf_num_params(copy);
                if (auto res = detail::leaf_set_params(copy, params.subspan(offset, count)); !res.has_value())
                {
                    status = std::unexpected(std::move(res).error());
                    return nullptr;
                }
                offset += count;
                return std::make_shared<const Node<Mode>>(Node<Mode>{
                    .data = SuppliedArdNode{.slot = a->slot, .dims = a->dims, .leaf = std::move(copy)}
                });
            }
            // The caller passes only leaves, so the remaining alternative is a coordinate leaf.
            KernelLeaf copy = std::get<CoordLeafNode>(node.data).leaf;
            const std::size_t count = detail::leaf_num_params(copy);
            if (auto res = detail::leaf_set_params(copy, params.subspan(offset, count)); !res.has_value())
            {
                status = std::unexpected(std::move(res).error());
                return nullptr;
            }
            offset += count;
            return std::make_shared<const Node<Mode>>(Node<Mode>{.data = CoordLeafNode{.leaf = std::move(copy)}});
        }

        /// @brief Joins two updated subtrees into a sum or product node, in a stack frame of its own.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] sum True for a sum node, false for a product node.
        /// @param[in] lhs Updated left subtree.
        /// @param[in] rhs Updated right subtree.
        /// @return Newly allocated composite node.
        template <DistanceModeConcept Mode>
        CXXGPR_NOINLINE static std::shared_ptr<const Node<Mode>> join_updated_nodes(
            bool sum, std::shared_ptr<const Node<Mode>> lhs, std::shared_ptr<const Node<Mode>> rhs
        )
        {
            if (sum)
            {
                return std::make_shared<const Node<Mode>>(Node<Mode>{
                    .data = typename Node<Mode>::Sum{.lhs = std::move(lhs), .rhs = std::move(rhs)}
                });
            }
            return std::make_shared<const Node<Mode>>(Node<Mode>{
                .data = typename Node<Mode>::Product{.lhs = std::move(lhs), .rhs = std::move(rhs)}
            });
        }

        /// @brief Recursively constructs a new `Node<Mode>` tree with updated log-space parameters.
        /// @details A nesting level keeps only its two updated subtrees on the stack: the leaf update, the join, and
        /// the error run in frames of their own.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node Source AST node to rebuild.
        /// @param[in] params Log-space parameter span for the entire kernel.
        /// @param[in,out] offset Running offset advanced across leaves in depth-first left-to-right order.
        /// @param[out] status Set to the error of the first leaf that rejects its slice.
        /// @return Newly allocated subtree, or a null pointer exactly when status holds the error.
        template <DistanceModeConcept Mode>
        static std::shared_ptr<const Node<Mode>> update_params_node(
            const Node<Mode>& node,
            std::span<const double> params,
            std::size_t& offset,
            std::expected<void, GprError>& status
        )
        {
            const auto* sum = std::get_if<typename Node<Mode>::Sum>(&node.data);
            const auto* prod = std::get_if<typename Node<Mode>::Product>(&node.data);
            if (sum == nullptr && prod == nullptr)
            {
                return update_leaf_node<Mode>(node, params, offset, status);
            }
            const Node<Mode>& lhs_node = (sum != nullptr) ? *sum->lhs : *prod->lhs;
            const Node<Mode>& rhs_node = (sum != nullptr) ? *sum->rhs : *prod->rhs;
            auto lhs = update_params_node<Mode>(lhs_node, params, offset, status);
            if (lhs == nullptr)
            {
                return nullptr;
            }
            auto rhs = update_params_node<Mode>(rhs_node, params, offset, status);
            if (rhs == nullptr)
            {
                return nullptr;
            }
            return join_updated_nodes<Mode>(sum != nullptr, std::move(lhs), std::move(rhs));
        }

        /// @brief Collects depth-first left-to-right `ParameterBinding` descriptors across `node`.
        /// @details Assigns monotonically increasing `leaf_id` and global parameter `index` values.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node AST node to traverse.
        /// @param[in,out] next_leaf_id Running leaf counter incremented at each leaf.
        /// @param[in,out] next_param_idx Running global parameter index counter.
        /// @param[in,out] out Output vector receiving `ParameterBinding` entries.
        template <DistanceModeConcept Mode>
        static void collect_bindings(
            const Node<Mode>& node,
            std::size_t& next_leaf_id,
            std::size_t& next_param_idx,
            std::vector<ParameterBinding>& out
        )
        {
            const KernelLeaf* leaf = nullptr;
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                leaf = &s->leaf;
            }
            else if (const auto* a = std::get_if<SuppliedArdNode>(&node.data))
            {
                leaf = &a->leaf;
            }
            else if (const auto* c = std::get_if<CoordLeafNode>(&node.data))
            {
                leaf = &c->leaf;
            }
            if (leaf != nullptr)
            {
                const std::size_t count = detail::leaf_num_params(*leaf);
                const std::size_t leaf_id = next_leaf_id++;
                for (std::size_t local = 0; local < count; ++local)
                {
                    out.push_back(
                        ParameterBinding{
                            .index = next_param_idx++,
                            .leaf_id = leaf_id,
                            .local_index = local,
                        }
                    );
                }
                return;
            }
            if (const auto* sum = std::get_if<typename Node<Mode>::Sum>(&node.data))
            {
                collect_bindings<Mode>(*sum->lhs, next_leaf_id, next_param_idx, out);
                collect_bindings<Mode>(*sum->rhs, next_leaf_id, next_param_idx, out);
                return;
            }
            if (const auto* prod = std::get_if<typename Node<Mode>::Product>(&node.data))
            {
                collect_bindings<Mode>(*prod->lhs, next_leaf_id, next_param_idx, out);
                collect_bindings<Mode>(*prod->rhs, next_leaf_id, next_param_idx, out);
            }
        }

        /// @brief Collects unique supplied distance slots in depth-first first-appearance order.
        /// @details Deduplicates shared `SlotId` references and assigns consecutive per-kind `at` indices separately
        /// for scalar and ARD slots.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node AST node to traverse.
        /// @param[in,out] out Output list of unique `SlotDescriptor` entries.
        /// @param[in,out] next_scalar Running scalar slot index incremented on first appearance of a scalar slot.
        /// @param[in,out] next_ard Running ARD slot index incremented on first appearance of an ARD slot.
        template <DistanceModeConcept Mode>
        static void collect_slots(
            const Node<Mode>& node, std::vector<SlotDescriptor>& out, std::size_t& next_scalar, std::size_t& next_ard
        )
        {
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                // Deduplicate repeated bindings of the same slot so one table serves multiple leaves.
                for (const auto& existing : out)
                {
                    if (existing.id == s->slot)
                    {
                        return;
                    }
                }
                out.push_back(SlotDescriptor{.id = s->slot, .ard_dims = std::nullopt, .at = next_scalar++});
                return;
            }
            if (const auto* a = std::get_if<SuppliedArdNode>(&node.data))
            {
                for (const auto& existing : out)
                {
                    if (existing.id == a->slot)
                    {
                        return;
                    }
                }
                out.push_back(SlotDescriptor{.id = a->slot, .ard_dims = a->dims, .at = next_ard++});
                return;
            }
            if (const auto* sum = std::get_if<typename Node<Mode>::Sum>(&node.data))
            {
                collect_slots<Mode>(*sum->lhs, out, next_scalar, next_ard);
                collect_slots<Mode>(*sum->rhs, out, next_scalar, next_ard);
                return;
            }
            if (const auto* prod = std::get_if<typename Node<Mode>::Product>(&node.data))
            {
                collect_slots<Mode>(*prod->lhs, out, next_scalar, next_ard);
                collect_slots<Mode>(*prod->rhs, out, next_scalar, next_ard);
            }
        }

        /// @brief Constructs an additive `DistanceKernel<Mode>` combining `lhs + rhs`.
        /// @details Wraps `lhs.root_` and `rhs.root_` in an immutable `Sum` node.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] lhs Left-hand distance kernel summand.
        /// @param[in] rhs Right-hand distance kernel summand.
        /// @return Composite additive `DistanceKernel<Mode>`.
        template <DistanceModeConcept Mode>
        static DistanceKernel<Mode> make_sum(DistanceKernel<Mode> lhs, DistanceKernel<Mode> rhs)
        {
            return DistanceKernel<Mode>(std::make_shared<const Node<Mode>>(Node<Mode>{
                .data = typename Node<Mode>::Sum{.lhs = std::move(lhs.root_), .rhs = std::move(rhs.root_)}
            }));
        }

        /// @brief Constructs a multiplicative `DistanceKernel<Mode>` combining `lhs * rhs`.
        /// @details Wraps `lhs.root_` and `rhs.root_` in an immutable `Product` node.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] lhs Left-hand distance kernel factor.
        /// @param[in] rhs Right-hand distance kernel factor.
        /// @return Composite multiplicative `DistanceKernel<Mode>`.
        template <DistanceModeConcept Mode>
        static DistanceKernel<Mode> make_product(DistanceKernel<Mode> lhs, DistanceKernel<Mode> rhs)
        {
            return DistanceKernel<Mode>(std::make_shared<const Node<Mode>>(Node<Mode>{
                .data = typename Node<Mode>::Product{.lhs = std::move(lhs.root_), .rhs = std::move(rhs.root_)}
            }));
        }

        /// @brief Recursively describes one AST node for persistence.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] node AST node to describe.
        /// @param[in] slots Slots of the whole kernel, used to turn slot identifiers into ordinals.
        /// @return Description of the subtree.
        template <DistanceModeConcept Mode>
        static std::shared_ptr<const detail::DistanceNodeDesc> describe_node(
            const Node<Mode>& node, const std::vector<SlotDescriptor>& slots
        )
        {
            auto out = std::make_shared<detail::DistanceNodeDesc>();
            auto ordinal = [&slots](SlotId id) -> std::size_t
            {
                for (std::size_t i = 0; i < slots.size(); ++i)
                {
                    if (slots[i].id == id)
                    {
                        return i;
                    }
                }
                return 0;
            };
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                out->kind = detail::DistanceNodeDesc::Kind::Supplied;
                out->slot = ordinal(s->slot);
                out->leaf = s->leaf;
            }
            else if (const auto* a = std::get_if<SuppliedArdNode>(&node.data))
            {
                out->kind = detail::DistanceNodeDesc::Kind::Supplied;
                out->slot = ordinal(a->slot);
                out->leaf = a->leaf;
            }
            else if (const auto* c = std::get_if<CoordLeafNode>(&node.data))
            {
                out->kind = detail::DistanceNodeDesc::Kind::Coord;
                out->leaf = c->leaf;
            }
            else if (const auto* sum = std::get_if<typename Node<Mode>::Sum>(&node.data))
            {
                out->kind = detail::DistanceNodeDesc::Kind::Sum;
                out->lhs = describe_node<Mode>(*sum->lhs, slots);
                out->rhs = describe_node<Mode>(*sum->rhs, slots);
            }
            else
            {
                const auto& prod = std::get<typename Node<Mode>::Product>(node.data);
                out->kind = detail::DistanceNodeDesc::Kind::Product;
                out->lhs = describe_node<Mode>(*prod.lhs, slots);
                out->rhs = describe_node<Mode>(*prod.rhs, slots);
            }
            return out;
        }

        /// @brief Describes a whole kernel for persistence.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] kernel Kernel to describe.
        /// @return Description of the tree and of its slots.
        template <DistanceModeConcept Mode>
        static detail::DistanceKernelDesc describe(const DistanceKernel<Mode>& kernel)
        {
            const auto slots = kernel.slots();
            detail::DistanceKernelDesc desc;
            desc.root = describe_node<Mode>(*kernel.root_, slots);
            for (const auto& s : slots)
            {
                desc.slots.push_back(detail::DistanceSlotDesc{.ard_dims = s.ard_dims});
            }
            return desc;
        }
    };

    // --- ScalarDistance & ArdDistance ---

    /// @brief Creates a new `ScalarDistance` slot with a process-unique identifier.
    /// @details Atomically increments `g_next_slot_id`.
    ScalarDistance::ScalarDistance() : id_(SlotId(g_next_slot_id.fetch_add(1U, std::memory_order_relaxed))) {}

    /// @brief Binds an isotropic `RbfKernel` leaf to this scalar squared-distance slot.
    /// @details Produces a `DistanceOnly` kernel expression reading scalar slot `id_`.
    /// @param[in] leaf Isotropic RBF kernel definition.
    /// @return `DistanceKernel<DistanceOnly>` node bound to this slot.
    DistanceKernel<DistanceOnly> ScalarDistance::rbf(RbfKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief Binds an isotropic `MaternKernel` leaf to this scalar squared-distance slot.
    /// @details Produces a `DistanceOnly` kernel expression reading scalar slot `id_`.
    /// @param[in] leaf Isotropic Matern kernel definition.
    /// @return `DistanceKernel<DistanceOnly>` node bound to this slot.
    DistanceKernel<DistanceOnly> ScalarDistance::matern(MaternKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief Binds an isotropic `PeriodicKernel` leaf to this scalar squared-distance slot.
    /// @details Produces a `DistanceOnly` kernel expression reading scalar slot `id_`.
    /// @param[in] leaf Isotropic periodic kernel definition.
    /// @return `DistanceKernel<DistanceOnly>` node bound to this slot.
    DistanceKernel<DistanceOnly> ScalarDistance::periodic(PeriodicKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief Binds an isotropic `RationalQuadraticKernel` leaf to this scalar squared-distance slot.
    /// @details Produces a `DistanceOnly` kernel expression reading scalar slot `id_`.
    /// @param[in] leaf Isotropic rational-quadratic kernel definition.
    /// @return `DistanceKernel<DistanceOnly>` node bound to this slot.
    DistanceKernel<DistanceOnly> ScalarDistance::rational_quadratic(RationalQuadraticKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief Creates an `ArdDistance` slot expecting `dims` per-dimension distance blocks.
    /// @details Rejects `dims == 0` with `GprErrorCode::EmptyInput`.
    /// @param[in] dims Number of ARD distance dimensions (`>= 1`).
    /// @return Constructed `ArdDistance` slot or `GprErrorCode::EmptyInput`.
    /// @retval GprErrorCode::EmptyInput If `dims == 0`.
    std::expected<ArdDistance, GprError> ArdDistance::create(std::size_t dims)
    {
        if (dims == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        return ArdDistance(SlotId(g_next_slot_id.fetch_add(1U, std::memory_order_relaxed)), dims);
    }

    /// @brief Binds an `RbfArdKernel` leaf whose lengthscale count matches `dims()`.
    /// @details Returns `GprErrorCode::DimensionMismatch` if `leaf.num_params() != dims_`.
    /// @param[in] leaf ARD RBF kernel leaf definition.
    /// @return `DistanceKernel<DistanceOnly>` bound to this ARD slot, or dimension mismatch error.
    /// @retval GprErrorCode::DimensionMismatch If `leaf.num_params() != dims()`.
    std::expected<DistanceKernel<DistanceOnly>, GprError> ArdDistance::rbf_ard(RbfArdKernel leaf) const
    {
        if (leaf.num_params() != dims_)
        {
            return std::unexpected(GprError::dimension_mismatch(leaf.num_params(), dims_));
        }
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedArdNode{.slot = id_, .dims = dims_, .leaf = std::move(leaf)}
        }
        ));
    }

    /// @brief Binds a `MaternArdKernel` leaf whose lengthscale count matches `dims()`.
    /// @details Returns `GprErrorCode::DimensionMismatch` if `leaf.num_params() != dims_`.
    /// @param[in] leaf ARD Matern kernel leaf definition.
    /// @return `DistanceKernel<DistanceOnly>` bound to this ARD slot, or dimension mismatch error.
    /// @retval GprErrorCode::DimensionMismatch If `leaf.num_params() != dims()`.
    std::expected<DistanceKernel<DistanceOnly>, GprError> ArdDistance::matern_ard(MaternArdKernel leaf) const
    {
        if (leaf.num_params() != dims_)
        {
            return std::unexpected(GprError::dimension_mismatch(leaf.num_params(), dims_));
        }
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedArdNode{.slot = id_, .dims = dims_, .leaf = std::move(leaf)}
        }
        ));
    }

    /// @brief Binds a `RationalQuadraticArdKernel` leaf whose lengthscale count matches `dims()`.
    /// @details Returns `GprErrorCode::DimensionMismatch` if `leaf.lengthscales().size() != dims_`.
    /// @param[in] leaf ARD rational-quadratic kernel leaf definition.
    /// @return `DistanceKernel<DistanceOnly>` bound to this ARD slot, or dimension mismatch error.
    /// @retval GprErrorCode::DimensionMismatch If `leaf.lengthscales().size() != dims()`.
    std::expected<DistanceKernel<DistanceOnly>, GprError> ArdDistance::rational_quadratic_ard(
        RationalQuadraticArdKernel leaf
    ) const
    {
        const std::size_t leaf_dims = leaf.lengthscales().size();
        if (leaf_dims != dims_)
        {
            return std::unexpected(GprError::dimension_mismatch(leaf_dims, dims_));
        }
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedArdNode{.slot = id_, .dims = dims_, .leaf = std::move(leaf)}
        }
        ));
    }

    // --- DistanceKernel<Mode> ---

    /// @brief Constructs a `DistanceKernel<Mode>` wrapping a `ConstantKernel` leaf.
    /// @details Constant leaves read neither supplied distances nor coordinates.
    /// @tparam Mode Distance kernel mode tag.
    /// @param[in] leaf Constant kernel amplitude leaf.
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(ConstantKernel leaf) :
        root_(std::make_shared<const InternalNode>(InternalNode{.data = CoordLeafNode{.leaf = leaf}}))
    {
    }

    /// @brief Constructs a `DistanceKernel<Mode>` wrapping a `WhiteKernel` leaf.
    /// @details White-noise leaves contribute only to square training Gram diagonals.
    /// @tparam Mode Distance kernel mode tag.
    /// @param[in] leaf White-noise kernel leaf.
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(WhiteKernel leaf) :
        root_(std::make_shared<const InternalNode>(InternalNode{.data = CoordLeafNode{.leaf = leaf}}))
    {
    }

    /// @brief Promotes a `DistanceKernel<DistanceOnly>` into a `DistanceKernel<WithPoints>` tree.
    /// @details Recursively rebuilds the shared AST using `WithPoints` nodes.
    /// @tparam Mode Target mode tag (constrained to `WithPoints`).
    /// @param[in] other Source `DistanceOnly` kernel expression.
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(const DistanceKernel<DistanceOnly>& other)
        requires std::same_as<Mode, WithPoints>
        : root_(DistanceKernelAccess::promote_node<WithPoints>(*other.root_))
    {
    }

    /// @brief Constructs a `DistanceKernel<WithPoints>` from a coordinate-based `KernelSpec`.
    /// @details Converts all leaves into `CoordLeafNode` entries evaluated from point coordinates.
    /// @tparam Mode Target mode tag (constrained to `WithPoints`).
    /// @param[in] coord_spec Source coordinate `KernelSpec` expression tree.
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(const KernelSpec& coord_spec)
        requires std::same_as<Mode, WithPoints>
        : root_(DistanceKernelAccess::from_coord_spec(coord_spec))
    {
    }

    /// @brief Returns a `DistanceKernel<WithPoints>` view or promotion of `*this`.
    /// @details Copies directly when already `WithPoints`, or invokes the promotion constructor when `DistanceOnly`.
    /// @tparam Mode Distance kernel mode tag.
    /// @return Equivalent `DistanceKernel<WithPoints>`.
    template <DistanceModeConcept Mode> DistanceKernel<WithPoints> DistanceKernel<Mode>::with_points() const
    {
        if constexpr (std::same_as<Mode, WithPoints>)
        {
            return *this;
        }
        else
        {
            return DistanceKernel<WithPoints>(*this);
        }
    }

    /// @brief Returns the total number of log-space hyperparameters in the expression tree.
    /// @details Sums leaf parameter counts via `DistanceKernelAccess::count_params`.
    /// @tparam Mode Distance kernel mode tag.
    /// @return Total hyperparameter count.
    template <DistanceModeConcept Mode> std::size_t DistanceKernel<Mode>::num_params() const noexcept
    {
        return DistanceKernelAccess::count_params<Mode>(*root_);
    }

    /// @brief Writes flattened log-space hyperparameters in depth-first left-to-right order into `out`.
    /// @details Validates `out.size() == num_params()` before walking the tree.
    /// @tparam Mode Distance kernel mode tag.
    /// @param[out] out Destination hyperparameter span.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size() != num_params()`.
    template <DistanceModeConcept Mode>
    std::expected<void, GprError> DistanceKernel<Mode>::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), num_params(), "out"); !cnt.has_value())
        {
            return cnt;
        }
        std::expected<void, GprError> status{};
        DistanceKernelAccess::fill_params<Mode>(*root_, out, 0, status);
        return status;
    }

    /// @brief Atomically updates all leaf parameters from log-space `params`.
    /// @details Constructs an updated persistent AST first and commits `root_` only when every leaf validates.
    /// @tparam Mode Distance kernel mode tag.
    /// @param[in] params Log-space hyperparameter span of length `num_params()`.
    /// @return Empty expected on success, or length/bounds error leaving `*this` unchanged.
    /// @retval GprErrorCode::LengthMismatch If `params.size() != num_params()`.
    /// @retval GprErrorCode::InvalidHyperparameter If any value lies outside its open parameter interval.
    template <DistanceModeConcept Mode>
    std::expected<void, GprError> DistanceKernel<Mode>::set_params(std::span<const double> params)
    {
        if (auto cnt = require_count(params.size(), num_params(), "params"); !cnt.has_value())
        {
            return cnt;
        }
        std::size_t offset = 0;
        auto next = DistanceKernelAccess::with_updated_params<Mode>(*root_, params, offset);
        if (!next.has_value())
        {
            return std::unexpected(std::move(next).error());
        }
        root_ = std::move(*next);
        return {};
    }

    /// @brief Writes open hyperparameter intervals in depth-first left-to-right order into `out`.
    /// @details Validates `out.size() == num_params()` before collecting intervals.
    /// @tparam Mode Distance kernel mode tag.
    /// @param[out] out Destination span of `Interval` bounds.
    /// @return Empty expected on success, or length mismatch error.
    /// @retval GprErrorCode::LengthMismatch If `out.size() != num_params()`.
    template <DistanceModeConcept Mode>
    std::expected<void, GprError> DistanceKernel<Mode>::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), num_params(), "out"); !cnt.has_value())
        {
            return cnt;
        }
        std::expected<void, GprError> status{};
        DistanceKernelAccess::fill_bounds<Mode>(*root_, out, 0, status);
        return status;
    }

    /// @brief Returns flattened parameter-to-leaf bindings in depth-first left-to-right order.
    /// @details Walks the immutable AST via `DistanceKernelAccess::collect_bindings`.
    /// @tparam Mode Distance kernel mode tag.
    /// @return Vector of `ParameterBinding` descriptors.
    template <DistanceModeConcept Mode> std::vector<ParameterBinding> DistanceKernel<Mode>::parameter_bindings() const
    {
        std::vector<ParameterBinding> out;
        out.reserve(num_params());
        std::size_t next_leaf = 0;
        std::size_t next_param = 0;
        DistanceKernelAccess::collect_bindings<Mode>(*root_, next_leaf, next_param, out);
        return out;
    }

    /// @brief Returns unique distance slot descriptors referenced by this tree in depth-first first-appearance order.
    /// @details Assigns separate sequential `at` indices for scalar and ARD slots.
    /// @tparam Mode Distance kernel mode tag.
    /// @return Vector of unique `SlotDescriptor` records.
    template <DistanceModeConcept Mode> std::vector<SlotDescriptor> DistanceKernel<Mode>::slots() const
    {
        std::vector<SlotDescriptor> out;
        std::size_t next_scalar = 0;
        std::size_t next_ard = 0;
        DistanceKernelAccess::collect_slots<Mode>(*root_, out, next_scalar, next_ard);
        return out;
    }

    /// @brief Returns the count of unique `ScalarDistance` slots referenced by this tree.
    /// @details Filters `slots()` entries with `!ard_dims.has_value()`.
    /// @tparam Mode Distance kernel mode tag.
    /// @return Number of scalar distance slots.
    template <DistanceModeConcept Mode> std::size_t DistanceKernel<Mode>::num_scalar_slots() const
    {
        std::size_t count = 0;
        for (const auto& s : slots())
        {
            if (!s.ard_dims.has_value())
            {
                ++count;
            }
        }
        return count;
    }

    /// @brief Returns the count of unique `ArdDistance` slots referenced by this tree.
    /// @details Filters `slots()` entries with `ard_dims.has_value()`.
    /// @tparam Mode Distance kernel mode tag.
    /// @return Number of ARD distance slots.
    template <DistanceModeConcept Mode> std::size_t DistanceKernel<Mode>::num_ard_slots() const
    {
        std::size_t count = 0;
        for (const auto& s : slots())
        {
            if (s.ard_dims.has_value())
            {
                ++count;
            }
        }
        return count;
    }

    /// @brief Combines two `DistanceOnly` kernels by addition.
    /// @details Builds a composite `Sum` node in `DistanceOnly` mode.
    /// @param[in] lhs Left-hand summand kernel.
    /// @param[in] rhs Right-hand summand kernel.
    /// @return Additive `DistanceKernel<DistanceOnly>`.
    DistanceKernel<DistanceOnly> operator+(DistanceKernel<DistanceOnly> lhs, DistanceKernel<DistanceOnly> rhs)
    {
        return DistanceKernelAccess::make_sum<DistanceOnly>(std::move(lhs), std::move(rhs));
    }

    /// @brief Combines two `DistanceOnly` kernels by multiplication.
    /// @details Builds a composite `Product` node in `DistanceOnly` mode.
    /// @param[in] lhs Left-hand factor kernel.
    /// @param[in] rhs Right-hand factor kernel.
    /// @return Multiplicative `DistanceKernel<DistanceOnly>`.
    DistanceKernel<DistanceOnly> operator*(DistanceKernel<DistanceOnly> lhs, DistanceKernel<DistanceOnly> rhs)
    {
        return DistanceKernelAccess::make_product<DistanceOnly>(std::move(lhs), std::move(rhs));
    }

    /// @brief Combines two `WithPoints` kernels by addition.
    /// @details Builds a composite `Sum` node in `WithPoints` mode.
    /// @param[in] lhs Left-hand summand kernel.
    /// @param[in] rhs Right-hand summand kernel.
    /// @return Additive `DistanceKernel<WithPoints>`.
    DistanceKernel<WithPoints> operator+(DistanceKernel<WithPoints> lhs, DistanceKernel<WithPoints> rhs)
    {
        return DistanceKernelAccess::make_sum<WithPoints>(std::move(lhs), std::move(rhs));
    }

    /// @brief Combines two `WithPoints` kernels by multiplication.
    /// @details Builds a composite `Product` node in `WithPoints` mode.
    /// @param[in] lhs Left-hand factor kernel.
    /// @param[in] rhs Right-hand factor kernel.
    /// @return Multiplicative `DistanceKernel<WithPoints>`.
    DistanceKernel<WithPoints> operator*(DistanceKernel<WithPoints> lhs, DistanceKernel<WithPoints> rhs)
    {
        return DistanceKernelAccess::make_product<WithPoints>(std::move(lhs), std::move(rhs));
    }

    /// @brief Combines a `DistanceOnly` kernel and a coordinate `KernelSpec` by addition in `WithPoints` mode.
    /// @details Promotes `lhs` and wraps `rhs` before summing.
    /// @param[in] lhs Supplied-distance summand kernel.
    /// @param[in] rhs Coordinate-based summand specification.
    /// @return Composite `DistanceKernel<WithPoints>`.
    DistanceKernel<WithPoints> operator+(const DistanceKernel<DistanceOnly>& lhs, const KernelSpec& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) + DistanceKernel<WithPoints>(rhs);
    }

    /// @brief Combines a coordinate `KernelSpec` and a `DistanceOnly` kernel by addition in `WithPoints` mode.
    /// @details Wraps `lhs` and promotes `rhs` before summing.
    /// @param[in] lhs Coordinate-based summand specification.
    /// @param[in] rhs Supplied-distance summand kernel.
    /// @return Composite `DistanceKernel<WithPoints>`.
    DistanceKernel<WithPoints> operator+(const KernelSpec& lhs, const DistanceKernel<DistanceOnly>& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) + DistanceKernel<WithPoints>(rhs);
    }

    /// @brief Combines a `DistanceOnly` kernel and a coordinate `KernelSpec` by multiplication in `WithPoints` mode.
    /// @details Promotes `lhs` and wraps `rhs` before multiplying.
    /// @param[in] lhs Supplied-distance factor kernel.
    /// @param[in] rhs Coordinate-based factor specification.
    /// @return Composite `DistanceKernel<WithPoints>`.
    DistanceKernel<WithPoints> operator*(const DistanceKernel<DistanceOnly>& lhs, const KernelSpec& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) * DistanceKernel<WithPoints>(rhs);
    }

    /// @brief Combines a coordinate `KernelSpec` and a `DistanceOnly` kernel by multiplication in `WithPoints` mode.
    /// @details Wraps `lhs` and promotes `rhs` before multiplying.
    /// @param[in] lhs Coordinate-based factor specification.
    /// @param[in] rhs Supplied-distance factor kernel.
    /// @return Composite `DistanceKernel<WithPoints>`.
    DistanceKernel<WithPoints> operator*(const KernelSpec& lhs, const DistanceKernel<DistanceOnly>& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) * DistanceKernel<WithPoints>(rhs);
    }

    // --- DistanceSource ---

    /// @brief Appends a double-precision scalar squared-distance table binding for `slot`.
    /// @details Validation of slot compatibility, duplicates, shapes, and values occurs during `prepare_square` or
    /// `prepare_cross`.
    /// @param[in] slot Scalar slot identifier.
    /// @param[in] d2 Supplied squared-distance matrix view (`n x n` for square, `n x m` for cross) in double.
    /// @return Reference to `*this` for fluent chaining.
    DistanceSource& DistanceSource::bind_scalar(SlotId slot, MatrixRef<double> d2)
    {
        scalars_.push_back(ScalarEntry{.slot = slot, .d2 = d2});
        return *this;
    }

    /// @brief Appends a single-precision scalar squared-distance table binding for `slot`.
    /// @details Used without conversion on `SinglePrecision` models and widened on `DoublePrecision` or
    /// `MixedPrecision` models.
    /// @param[in] slot Scalar slot identifier.
    /// @param[in] d2 Supplied squared-distance matrix view (`n x n` for square, `n x m` for cross) in float.
    /// @return Reference to `*this` for fluent chaining.
    DistanceSource& DistanceSource::bind_scalar(SlotId slot, MatrixRef<float> d2)
    {
        scalars_.push_back(ScalarEntry{.slot = slot, .d2 = d2});
        return *this;
    }

    /// @brief Appends per-dimension double-precision ARD squared-distance tables for `slot`.
    /// @details Copies the span of `MatrixRef<double>` views; validation and packing occur during `prepare_*`.
    /// @param[in] slot ARD slot identifier.
    /// @param[in] d2_per_dim Span of per-dimension squared-distance matrix views in double precision.
    /// @return Reference to `*this` for fluent chaining.
    DistanceSource& DistanceSource::bind_ard(SlotId slot, std::span<const MatrixRef<double>> d2_per_dim)
    {
        ards_.push_back(
            ArdEntry{.slot = slot, .d2_per_dim = std::vector<MatrixRef<double>>(d2_per_dim.begin(), d2_per_dim.end())}
        );
        return *this;
    }

    /// @brief Appends per-dimension float-precision ARD squared-distance tables for `slot`.
    /// @details Used without conversion on `SinglePrecision` models and widened on `DoublePrecision` or
    /// `MixedPrecision` models.
    /// @param[in] slot ARD slot identifier.
    /// @param[in] d2_per_dim Span of per-dimension squared-distance matrix views in float precision.
    /// @return Reference to `*this` for fluent chaining.
    DistanceSource& DistanceSource::bind_ard(SlotId slot, std::span<const MatrixRef<float>> d2_per_dim)
    {
        ards_.push_back(
            ArdEntry{.slot = slot, .d2_per_dim = std::vector<MatrixRef<float>>(d2_per_dim.begin(), d2_per_dim.end())}
        );
        return *this;
    }

    /// @brief Enables repair of minor negative, non-zero diagonal, and asymmetry violations within `rel_tol`.
    /// @details Stores `rel_tol` for scaling against `max_abs` in `DistanceStoreBuilder`; negative or non-finite values
    /// are rejected when building a `CheckedDistanceStore`.
    /// @param[in] rel_tol Non-negative relative tolerance threshold.
    /// @return Reference to `*this` for fluent chaining.
    DistanceSource& DistanceSource::tidy(double rel_tol)
    {
        tidy_rel_tol_ = rel_tol;
        return *this;
    }

    /// @brief Opts in to skipping element-level value checks when caller guarantees table validity.
    /// @details Keeps all structural, slot, shape, and dimension checks active.
    /// @param[in] skip True to skip element validation, false to run full element validation.
    /// @return Reference to `*this` for fluent chaining.
    DistanceSource& DistanceSource::assume_valid(bool skip) noexcept
    {
        assume_valid_ = skip;
        return *this;
    }

    // --- CheckedDistanceStore<T> ---

    /// @brief Internal storage backing a validated (and optionally repaired) `CheckedDistanceStore<T>`.
    /// @details Holds slot metadata, shape flags, packed lower-triangular or dense scalar squared-distance tables (or
    /// lower-triangular or column-major cross blocks, and packed lower-triangular or dense per-dimension ARD blocks.
    /// @tparam T Storage floating-point scalar type.


    /// @brief Describes the tree and the slots of a DistanceKernel.
    /// @tparam C Distance mode.
    /// @param[in] kernel Kernel to describe.
    /// @return Structural description.
    template <DistanceModeConcept C>
    detail::DistanceKernelDesc detail::describe_distance_kernel(const DistanceKernel<C>& kernel)
    {
        return DistanceKernelAccess::describe<C>(kernel);
    }



    namespace
    {

        /// @brief Builds a persistence configuration error.
        /// @param[in] message Description of the problem.
        /// @return GprError of kind PersistFailed(Config).
        GprError distance_config_error(std::string_view message)
        {
            return GprError::persist_failed(PersistErrorKind::Config, std::string(message));
        }

        /// @brief Slot handles issued for one rebuilt kernel.
        struct IssuedSlots
        {
            /// @brief Scalar handles by slot ordinal (engaged where the slot is scalar).
            std::vector<std::optional<ScalarDistance>> scalar;
            /// @brief ARD handles by slot ordinal (engaged where the slot is ARD).
            std::vector<std::optional<ArdDistance>> ard;
        };

        /// @brief Maps an ARD binding failure to a configuration error.
        /// @param[in] result Result of binding an ARD leaf.
        /// @return The kernel, or a configuration error.
        std::expected<DistanceKernel<DistanceOnly>, GprError> ard_bound(
            std::expected<DistanceKernel<DistanceOnly>, GprError> result
        )
        {
            if (!result.has_value())
            {
                return std::unexpected(distance_config_error("ARD leaf does not match the slot dimensions"));
            }
            return result;
        }

        /// @brief Binds a supplied leaf to its freshly issued slot.
        /// @param[in] node Described supplied leaf.
        /// @param[in] slots Issued slot handles.
        /// @return Single-leaf DistanceOnly kernel, or GprError when the leaf does not fit the slot kind.
        std::expected<DistanceKernel<DistanceOnly>, GprError> bind_supplied(
            const detail::DistanceNodeDesc& node, const IssuedSlots& slots
        )
        {
            if (!node.leaf.has_value() || node.slot >= slots.scalar.size())
            {
                return std::unexpected(distance_config_error("distance leaf refers to a missing slot"));
            }
            const KernelLeaf& leaf = *node.leaf;
            if (const auto& sc = slots.scalar[node.slot]; sc.has_value())
            {
                if (const auto* k = std::get_if<RbfKernel>(&leaf))
                {
                    return sc->rbf(*k);
                }
                if (const auto* k = std::get_if<MaternKernel>(&leaf))
                {
                    return sc->matern(*k);
                }
                if (const auto* k = std::get_if<PeriodicKernel>(&leaf))
                {
                    return sc->periodic(*k);
                }
                if (const auto* k = std::get_if<RationalQuadraticKernel>(&leaf))
                {
                    return sc->rational_quadratic(*k);
                }
                return std::unexpected(distance_config_error("leaf kind does not fit a scalar distance slot"));
            }
            const auto& ar = slots.ard[node.slot];
            if (!ar.has_value())
            {
                return std::unexpected(distance_config_error("distance leaf refers to a missing slot"));
            }
            if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
            {
                return ard_bound(ar->rbf_ard(*k));
            }
            if (const auto* k = std::get_if<MaternArdKernel>(&leaf))
            {
                return ard_bound(ar->matern_ard(*k));
            }
            if (const auto* k = std::get_if<RationalQuadraticArdKernel>(&leaf))
            {
                return ard_bound(ar->rational_quadratic_ard(*k));
            }
            return std::unexpected(distance_config_error("leaf kind does not fit an ARD distance slot"));
        }

        /// @brief Rebuilds one described leaf: a supplied leaf or a coordinate leaf.
        /// @tparam C Distance mode.
        /// @param[in] node Described leaf node.
        /// @param[in] slots Issued slot handles.
        /// @return Rebuilt single-leaf kernel, or GprError when the leaf does not fit the mode or its slot.
        template <DistanceModeConcept C>
        std::expected<DistanceKernel<C>, GprError> build_leaf(
            const detail::DistanceNodeDesc& node, const IssuedSlots& slots
        )
        {
            using Kind = detail::DistanceNodeDesc::Kind;
            if (node.kind == Kind::Supplied)
            {
                auto leaf = bind_supplied(node, slots);
                if (!leaf.has_value())
                {
                    return std::unexpected(std::move(leaf).error());
                }
                if constexpr (std::same_as<C, WithPoints>)
                {
                    return DistanceKernel<WithPoints>(*leaf);
                }
                else
                {
                    return std::move(*leaf);
                }
            }
            // The caller passes only leaves, so the remaining kind is a coordinate leaf.
            if (!node.leaf.has_value())
            {
                return std::unexpected(distance_config_error("coordinate leaf is missing"));
            }
            if constexpr (std::same_as<C, WithPoints>)
            {
                return DistanceKernel<WithPoints>(KernelSpec(*node.leaf));
            }
            else
            {
                if (const auto* c = std::get_if<ConstantKernel>(&*node.leaf))
                {
                    return DistanceKernel<DistanceOnly>(*c);
                }
                if (const auto* w = std::get_if<WhiteKernel>(&*node.leaf))
                {
                    return DistanceKernel<DistanceOnly>(*w);
                }
                return std::unexpected(
                    distance_config_error("a distance-only model cannot contain a coordinate-dependent leaf")
                );
            }
        }

        /// @brief Rebuilds one described leaf into out, in a stack frame of its own.
        /// @tparam C Distance mode.
        /// @param[in] node Described leaf node.
        /// @param[in] slots Issued slot handles.
        /// @param[out] out Destination of the rebuilt kernel.
        /// @param[out] status Set to the error when the leaf does not fit the mode or its slot.
        template <DistanceModeConcept C>
        CXXGPR_NOINLINE void build_leaf_into(
            const detail::DistanceNodeDesc& node,
            const IssuedSlots& slots,
            std::optional<DistanceKernel<C>>& out,
            std::expected<void, GprError>& status
        )
        {
            auto leaf = build_leaf<C>(node, slots);
            if (!leaf.has_value())
            {
                status = std::unexpected(std::move(leaf).error());
                return;
            }
            out.emplace(std::move(*leaf));
        }

        /// @brief Records that a described composite node lacks an operand, in a stack frame of its own.
        /// @param[out] status Set to the configuration error.
        CXXGPR_NOINLINE void fail_missing_operand(std::expected<void, GprError>& status)
        {
            status = std::unexpected(distance_config_error("composite node is missing an operand"));
        }

        /// @brief Replaces the rebuilt left subtree in lhs with its sum or product with rhs, in a stack frame of its
        /// own.
        /// @tparam C Distance mode.
        /// @param[in] sum True for a sum node, false for a product node.
        /// @param[in,out] lhs Rebuilt left subtree on entry, the composite kernel on return.
        /// @param[in] rhs Rebuilt right subtree, moved from.
        template <DistanceModeConcept C>
        CXXGPR_NOINLINE void join_built(
            bool sum, std::optional<DistanceKernel<C>>& lhs, std::optional<DistanceKernel<C>>&& rhs
        )
        {
            // The caller joins only after both subtrees were rebuilt, so both hold a value here.
            if (lhs.has_value() && rhs.has_value())
            {
                lhs = sum ? (std::move(*lhs) + std::move(*rhs)) : (std::move(*lhs) * std::move(*rhs));
            }
        }

        /// @brief Recursively rebuilds one described subtree into out.
        /// @details A nesting level keeps only the rebuilt right subtree on the stack, the left one being rebuilt
        /// straight into out: leaf binding, joining, and error construction run in frames of their own.
        /// @tparam C Distance mode.
        /// @param[in] node Described subtree.
        /// @param[in] slots Issued slot handles.
        /// @param[out] out Destination of the rebuilt kernel.
        /// @param[out] status Set to the first error: a leaf that does not fit the mode or its slot, or a composite
        /// without an operand.
        template <DistanceModeConcept C>
        void build_node_into(
            const detail::DistanceNodeDesc& node,
            const IssuedSlots& slots,
            std::optional<DistanceKernel<C>>& out,
            std::expected<void, GprError>& status
        )
        {
            using Kind = detail::DistanceNodeDesc::Kind;
            if (node.kind == Kind::Supplied || node.kind == Kind::Coord)
            {
                build_leaf_into<C>(node, slots, out, status);
                return;
            }
            if (!node.lhs || !node.rhs)
            {
                fail_missing_operand(status);
                return;
            }
            build_node_into<C>(*node.lhs, slots, out, status);
            if (!status.has_value())
            {
                return;
            }
            std::optional<DistanceKernel<C>> rhs;
            build_node_into<C>(*node.rhs, slots, rhs, status);
            if (!status.has_value())
            {
                return;
            }
            join_built<C>(node.kind == Kind::Sum, out, std::move(rhs));
        }

        /// @brief Rebuilds one described subtree.
        /// @tparam C Distance mode.
        /// @param[in] node Described subtree.
        /// @param[in] slots Issued slot handles.
        /// @return Rebuilt kernel, or GprError when a leaf does not fit the mode or its slot.
        template <DistanceModeConcept C>
        std::expected<DistanceKernel<C>, GprError> build_node(
            const detail::DistanceNodeDesc& node, const IssuedSlots& slots
        )
        {
            std::optional<DistanceKernel<C>> out;
            std::expected<void, GprError> status;
            build_node_into<C>(node, slots, out, status);
            if (out.has_value())
            {
                return std::move(*out);
            }
            return std::unexpected(std::move(status).error());
        }

    }  // namespace

    /// @brief Rebuilds a DistanceKernel from its description, issuing a fresh slot for every described slot.
    /// @tparam C Distance mode.
    /// @param[in] desc Structural description.
    /// @return The kernel, or GprError when the description is inconsistent with the mode or the slots.
    /// @retval GprErrorCode::PersistFailed When a leaf does not fit its slot or the mode.
    template <DistanceModeConcept C>
    std::expected<DistanceKernel<C>, GprError> detail::build_distance_kernel(const DistanceKernelDesc& desc)
    {
        if (!desc.root)
        {
            return std::unexpected(distance_config_error("distance kernel has no root"));
        }
        IssuedSlots slots;
        slots.scalar.resize(desc.slots.size());
        slots.ard.resize(desc.slots.size());
        for (std::size_t i = 0; i < desc.slots.size(); ++i)
        {
            if (const auto ard_dims = desc.slots[i].ard_dims; ard_dims.has_value())
            {
                auto ard = ArdDistance::create(*ard_dims);
                if (!ard.has_value())
                {
                    return std::unexpected(distance_config_error("ARD slot needs at least one dimension"));
                }
                slots.ard[i] = *ard;
            }
            else
            {
                slots.scalar[i] = ScalarDistance();
            }
        }
        auto kernel = build_node<C>(*desc.root, slots);
        if (!kernel.has_value())
        {
            return kernel;
        }
        // The rebuilt kernel must expose exactly the slots that were described, in the same order.
        const auto rebuilt = kernel->slots();
        if (rebuilt.size() != desc.slots.size())
        {
            return std::unexpected(distance_config_error("distance slots do not match the kernel tree"));
        }
        for (std::size_t i = 0; i < rebuilt.size(); ++i)
        {
            if (rebuilt[i].ard_dims != desc.slots[i].ard_dims)
            {
                return std::unexpected(distance_config_error("distance slots do not match the kernel tree"));
            }
            // The tables d2.<i> are bound to slots()[i], the i-th slot in depth-first first-appearance order, so the
            // slot numbers of the tree must appear in that canonical order; a permuted numbering would silently pair
            // each table with another leaf.
            std::optional<SlotId> issued;
            if (const auto& ar = slots.ard[i]; ar.has_value())
            {
                issued = ar->slot();
            }
            else if (const auto& sc = slots.scalar[i]; sc.has_value())
            {
                issued = sc->slot();
            }
            if (!issued.has_value() || rebuilt[i].id != *issued)
            {
                return std::unexpected(
                    distance_config_error("distance slot numbers are not in depth-first first-appearance order")
                );
            }
        }
        return kernel;
    }

    /// @brief Checks the structure of a supply; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] source Unchecked supply.
    /// @param[in] is_square True for a training supply.
    /// @return Common table shape, or GprError.


    template class DistanceKernel<DistanceOnly>;
    template class DistanceKernel<WithPoints>;
    template detail::DistanceKernelDesc detail::describe_distance_kernel<DistanceOnly>(
        const DistanceKernel<DistanceOnly>&
    );
    template detail::DistanceKernelDesc detail::describe_distance_kernel<WithPoints>(
        const DistanceKernel<WithPoints>&
    );
    template std::expected<DistanceKernel<DistanceOnly>, GprError> detail::build_distance_kernel<DistanceOnly>(
        const detail::DistanceKernelDesc&
    );
    template std::expected<DistanceKernel<WithPoints>, GprError> detail::build_distance_kernel<WithPoints>(
        const detail::DistanceKernelDesc&
    );

}  // namespace cxxgpr
