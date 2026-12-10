// SPDX-License-Identifier: Apache-2.0
/// @file distance_compiled.cpp
/// @brief CompiledDistanceKernel implementation: compilation, RFP/cross/block evaluation, and ARD incremental cache.

#include "kernel/distance_internal.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "core/finite_simd.hpp"
#include "core/noinline.hpp"
#include "kernel/exp_simd.hpp"
#include "kernel/leaf_eval.hpp"
#include "kernel/rfp_ops.hpp"
#include "kernel/tree_eval.hpp"
#include "linalg/rfp.hpp"

namespace cxxgpr
{
    namespace
    {
        using detail::add_into;
        using detail::fill_region;
        using detail::mul_into;
        using detail::scale_region;

        /// @brief Allocation-free view of per-dimension `extra_scale / (ls[k]^2)` ARD weights.
        /// @details Reads from a stack-allocated precomputed buffer for common dimensions (`d <= 256`) and falls back
        /// to on-the-fly evaluation for arbitrarily large `d`, guaranteeing zero heap allocations for every dimension.
        /// @tparam T Storage floating-point scalar type.
        template <KernelScalarConcept T> struct ArdWeightView
        {
            /// @brief Stack-backed precomputed weights when `d <= 256`, empty otherwise.
            std::span<const T> precomputed;
            /// @brief Source lengthscales used for on-the-fly fallback when `precomputed` is empty.
            std::span<const double> ls;
            /// @brief Additional scalar factor folded into each inverse-squared weight.
            T extra_scale{T{1}};

            /// @brief Reports whether this view is empty.
            /// @return True when neither precomputed weights nor source lengthscales are set.
            [[nodiscard]] bool empty() const noexcept { return precomputed.empty() && ls.empty(); }

            /// @brief Returns the number of per-dimension weights.
            /// @return Dimension count.
            [[nodiscard]] std::size_t size() const noexcept
            {
                return !precomputed.empty() ? precomputed.size() : ls.size();
            }

            /// @brief Returns the inverse-squared weight for dimension `dim`.
            /// @param[in] dim Feature dimension index.
            /// @return `extra_scale / static_cast<T>(ls[dim] * ls[dim])`.
            [[nodiscard]] T operator[](std::size_t dim) const noexcept
            {
                return !precomputed.empty() ? precomputed[dim] : (extra_scale / static_cast<T>(ls[dim] * ls[dim]));
            }
        };

        /// @brief Invokes `fn(ArdWeightView<T> weights)` with `extra_scale / (ls[k]^2)` weights without heap
        /// allocation.
        /// @details Precomputes into a stack array for `d <= 256` and evaluates on the fly for `d > 256`, keeping
        /// every ARD dimension strictly allocation-free.
        /// @tparam T Storage floating-point scalar type.
        /// @tparam Fn Callable accepting `ArdWeightView<T>`.
        /// @param[in] ls Per-dimension lengthscale span.
        /// @param[in] extra_scale Additional scalar factor folded into each inverse-squared weight.
        /// @param[in] fn Callback consuming the inverse-squared lengthscale weight view.
        /// @return Result returned by `fn`.
        template <KernelScalarConcept T, typename Fn>
        decltype(auto) with_ard_inv_ell2(std::span<const double> ls, T extra_scale, Fn&& fn)
        {
            constexpr std::size_t k_stack_cap = 256U;
            if (ls.size() <= k_stack_cap)
            {
                std::array<T, k_stack_cap> buf{};
                for (std::size_t d = 0U; d < ls.size(); ++d)
                {
                    buf[d] = extra_scale / static_cast<T>(ls[d] * ls[d]);
                }
                return fn(
                    ArdWeightView<T>{
                        .precomputed = std::span<const T>(buf.data(), ls.size()),
                        .ls = {},
                        .extra_scale = T{1},
                    }
                );
            }
            return fn(ArdWeightView<T>{.precomputed = {}, .ls = ls, .extra_scale = extra_scale});
        }

        /// @brief Applies the Rational Quadratic radial transform $\exp(-\alpha \log(1 + w))$ in place along a slice.
        /// @details Expects `col_ptr[k]` to hold $w_k \ge 0$, clamps negative rounding noise to 0, evaluates `log1p`,
        /// and dispatches exponential evaluation to `detail::exp_scaled_nonpos_in_place`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in,out] col_ptr Contiguous column slice storing scaled squared distances `w`.
        /// @param[in] len Number of elements in the column slice.
        /// @param[in] alpha Rational quadratic shape parameter $\alpha > 0$.
        template <KernelScalarConcept T>
        void transform_rq_slice_in_place(T* col_ptr, std::size_t len, T alpha) noexcept
        {
            for (std::size_t k = 0U; k < len; ++k)
            {
                const T w = col_ptr[k] < T{0} ? T{0} : col_ptr[k];
                col_ptr[k] = std::log1p(w);
            }
            detail::exp_scaled_nonpos_in_place(col_ptr, len, -alpha);
        }

        /// @brief Validates that `scratch` matches `out` shape and does not alias `out`.
        /// @details Returns `WorkspaceTooSmall` on dimension mismatch and `InvalidConfig` on pointer aliasing.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] out Reference output matrix view.
        /// @param[in] scratch Mutable scratch buffer view.
        /// @return Empty expected on success, or workspace/aliasing error.
        /// @retval GprErrorCode::WorkspaceTooSmall If `scratch` shape differs from `out`.
        /// @retval GprErrorCode::InvalidConfig If `scratch.data() == out.data()`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> require_scratch(MatrixRef<T> out, MatrixMut<T> scratch)
        {
            if (scratch.rows() != out.rows() || scratch.cols() != out.cols())
            {
                return std::unexpected(GprError::workspace_too_small());
            }
            if (scratch.data() == out.data())
            {
                return std::unexpected(GprError::invalid_config("scratch buffer must not alias output"));
            }
            return {};
        }

        /// @brief Returns the squared Matern radial scaling factor $2\nu$ in `double`.
        /// @details Maps `OneHalf -> 1.0`, `ThreeHalves -> 3.0`, and `FiveHalves -> 5.0`.
        /// @param[in] nu Matern smoothness parameter.
        /// @return Squared radial factor $2\nu$.
        [[nodiscard]] constexpr double matern_scale_sq_d(MaternNu nu) noexcept
        {
            switch (nu)
            {
                case MaternNu::OneHalf:
                    return 1.0;
                case MaternNu::ThreeHalves:
                    return 3.0;
                case MaternNu::FiveHalves:
                    return 5.0;
            }
            return 1.0;
        }

    }  // namespace

    template <KernelScalarConcept T> struct CompiledDistanceKernel<T>::Impl
    {
        /// @brief Compiled reference to a scalar supplied-distance leaf.
        struct SuppliedScalarRef
        {
            /// @brief Index of this leaf in @c Impl::leaves and @c Impl::cached_ls.
            std::size_t leaf_idx = 0;
            /// @brief Packed slot index inside a @c CheckedDistanceStore scalar slab array.
            std::size_t slot_at = 0;
            /// @brief Inclusive start index in the flattened hyperparameter vector.
            std::size_t param_begin = 0;
            /// @brief Number of hyperparameters owned by this leaf.
            std::size_t param_count = 0;
        };

        /// @brief Compiled reference to a per-dimension supplied-ARD-distance leaf.
        struct SuppliedArdRef
        {
            /// @brief Index of this leaf in @c Impl::leaves and @c Impl::cached_ls.
            std::size_t leaf_idx = 0;
            /// @brief Packed slot index inside a @c CheckedDistanceStore ARD slab array.
            std::size_t slot_at = 0;
            /// @brief Number of ARD dimensions required by this slot and leaf.
            std::size_t dims = 0;
            /// @brief Inclusive start index in the flattened hyperparameter vector.
            std::size_t param_begin = 0;
            /// @brief Number of hyperparameters owned by this leaf.
            std::size_t param_count = 0;
        };

        /// @brief Compiled reference to a coordinate-only kernel leaf.
        struct CoordLeafRef
        {
            /// @brief Index of this leaf in @c Impl::leaves and @c Impl::cached_ls.
            std::size_t leaf_idx = 0;
            /// @brief Inclusive start index in the flattened hyperparameter vector.
            std::size_t param_begin = 0;
            /// @brief Number of hyperparameters owned by this leaf.
            std::size_t param_count = 0;
        };

        /// @brief Forward declaration of a compiled additive term node.
        struct SumTerm;
        /// @brief Forward declaration of a compiled multiplicative term node.
        struct ProductTerm;
        /// @brief Recursive variant representing any leaf reference or composite sum/product term.
        using Term = std::variant<SuppliedScalarRef, SuppliedArdRef, CoordLeafRef, SumTerm, ProductTerm>;

        /// @brief Flattened additive node summing its child terms.
        struct SumTerm
        {
            /// @brief Child subterms summed together.
            std::vector<Term> terms;
            /// @brief Inclusive start index of parameters contained anywhere inside this sum subtree.
            std::size_t param_begin = 0;
            /// @brief Exclusive end index of parameters contained anywhere inside this sum subtree.
            std::size_t param_end = 0;
        };

        /// @brief Flattened multiplicative node multiplying its child terms.
        struct ProductTerm
        {
            /// @brief Child subterms multiplied together.
            std::vector<Term> terms;
            /// @brief Inclusive start index of parameters contained anywhere inside this product subtree.
            std::size_t param_begin = 0;
            /// @brief Exclusive end index of parameters contained anywhere inside this product subtree.
            std::size_t param_end = 0;
        };

        /// @brief Sentinel slot index indicating a non-ARD kernel leaf.
        static constexpr std::size_t k_no_ard_slot = ~std::size_t{0};

        /// @brief Source classification for flattened distance-kernel leaves.
        enum class LeafKind : std::uint8_t
        {
            /// @brief Leaf reading a scalar distance table from `CheckedDistanceStore`.
            SuppliedScalar,
            /// @brief Leaf reading a per-dimension packed ARD table from `CheckedDistanceStore`.
            SuppliedArd,
            /// @brief Coordinate or constant/white leaf evaluated without a store table.
            Coord,
        };

        /// @brief Compact per-leaf metadata indexed directly by `leaf_idx`.
        struct LeafMeta
        {
            /// @brief Distance source kind.
            LeafKind kind = LeafKind::Coord;
            /// @brief Slot index inside `CheckedDistanceStore` scalar or ARD slab vectors.
            std::size_t slot_at = 0U;
            /// @brief First global parameter index owned by this leaf.
            std::size_t param_begin = 0U;
            /// @brief Number of hyperparameters owned by this leaf.
            std::size_t param_count = 0U;
            /// @brief Dense ARD slot index in `[0, ard_leaf_count)`, or `k_no_ard_slot`.
            std::size_t ard_slot = k_no_ard_slot;
            /// @brief Feature dimension count for ARD leaves, or `0` otherwise.
            std::size_t ard_dims = 0U;
        };

        /// @brief Flattened leaf kernel instances ordered by pre-order AST traversal.
        std::vector<KernelLeaf> leaves;
        /// @brief Per-leaf cached ARD lengthscale vectors (empty for non-ARD leaves) to avoid allocation in loops.
        std::vector<std::vector<double>> cached_ls;
        /// @brief Compact per-leaf metadata ordered identically to `leaves`.
        std::vector<LeafMeta> leaf_meta;
        /// @brief Feature dimension count per leaf (`0` for non-ARD leaves), indexed by `leaf_idx`.
        std::vector<std::size_t> leaf_dims;
        /// @brief Total number of ARD leaves (both supplied-ARD and coordinate ARD).
        std::size_t ard_leaf_count = 0U;
        /// @brief Mapping from flattened hyperparameter indices to leaf index and local parameter offset.
        std::vector<ParameterBinding> bindings;
        /// @brief Deduplicated supplied-distance slot descriptors required by this compiled kernel.
        std::vector<SlotDescriptor> slots;
        /// @brief Count of distinct scalar distance slots referenced by the kernel.
        std::size_t num_scalar_slots = 0;
        /// @brief Count of distinct ARD distance slots referenced by the kernel.
        std::size_t num_ard_slots = 0;
        /// @brief Root term of the compiled and associatively flattened kernel expression tree.
        Term root;
        /// @brief True when at least one coordinate-dependent leaf requires non-null input point matrices.
        bool has_coord_points = false;
        /// @brief Maximum scratch nesting depth required when evaluating nested sums and products.
        std::size_t nested_depth = 0;
        /// @brief Exponential evaluation precision mode shared by @c Rbf, @c Matern52, and @c Matern32 terms.

        /// @brief Default-constructs an empty compiled distance implementation.
        Impl() = default;

        /// @brief Copy-constructs a compiled distance implementation iteratively so deep ASTs stay stack-bounded.
        /// @param[in] other Source compiled distance implementation.
        Impl(const Impl& other) :
            leaves(other.leaves),
            cached_ls(other.cached_ls),
            leaf_meta(other.leaf_meta),
            leaf_dims(other.leaf_dims),
            ard_leaf_count(other.ard_leaf_count),
            bindings(other.bindings),
            slots(other.slots),
            num_scalar_slots(other.num_scalar_slots),
            num_ard_slots(other.num_ard_slots),
            root(clone_term_iterative(other.root)),
            has_coord_points(other.has_coord_points),
            nested_depth(other.nested_depth)
        {
        }

        /// @brief Move-constructs a compiled distance implementation.
        Impl(Impl&&) noexcept = default;

        /// @brief Copy-assigns a compiled distance implementation iteratively.
        /// @param[in] other Source compiled distance implementation.
        /// @return Reference to *this.
        Impl& operator=(const Impl& other)
        {
            if (this == &other)
            {
                return *this;
            }
            Impl copy(other);
            *this = std::move(copy);
            return *this;
        }

        /// @brief Move-assigns a compiled distance implementation.
        /// @return Reference to *this.
        Impl& operator=(Impl&&) noexcept = default;

        /// @brief Destroys the compiled distance AST iteratively to keep stack depth O(1) on deep trees.
        ~Impl() noexcept { destroy_term_iterative(root); }

        /// @brief Iteratively deep-copies a compiled distance Term tree without recursive calls.
        /// @param[in] src Root compiled term to clone.
        /// @return Cloned compiled term.
        [[nodiscard]] static Term clone_term_iterative(const Term& src)
        {
            if (is_leaf_term(src))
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
                if (is_leaf_term(child))
                {
                    top.dst_terms.push_back(child);
                }
                else
                {
                    push_composite(child);
                }
            }
        }

        /// @brief Iteratively destroys nested SumTerm/ProductTerm subtrees without recursive calls.
        /// @param[in,out] target Root compiled term to drain.
        static void destroy_term_iterative(Term& target) noexcept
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
                // Fallback to bounded cleanup if OOM occurs while draining; noexcept boundary must not throw.
                return;
            }
        }

        /// @brief Synchronizes @c cached_ls with the current ARD lengthscale vectors stored in @c leaves.
        void refresh_cached_ls() { detail::refresh_cached_ls_entries(leaves, cached_ls); }

        /// @brief Reports whether @p term represents a leaf node rather than a composite sum or product.
        /// @param[in] term Compiled AST term to test.
        /// @return @c true if @p term is a supplied-scalar, supplied-ARD, or coordinate leaf reference.
        static bool is_leaf_term(const Term& term) noexcept
        {
            return std::holds_alternative<SuppliedScalarRef>(term) || std::holds_alternative<SuppliedArdRef>(term)
                || std::holds_alternative<CoordLeafRef>(term);
        }

        /// @brief Computes the nested temporary-buffer stack depth needed to evaluate @p term.
        /// @details Leaf terms evaluate directly into the destination buffer and require zero nested depth.
        /// @param[in] term Compiled AST term to analyze.
        /// @return Minimum scratch buffer depth required for nested evaluation of @p term.
        static std::size_t compute_nested_depth(const Term& term) noexcept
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
                        if (!is_leaf_term(child))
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

        /// @brief Looks up the packed @c at index assigned to supplied-distance slot @p id.
        /// @param[in] slot_list Kernel slot descriptors sorted by scalar/ARD packing order.
        /// @param[in] id Slot identifier to locate.
        /// @return Packed slab offset @c desc.at, or zero if not found.
        static std::size_t find_slot_at(const std::vector<SlotDescriptor>& slot_list, SlotId id) noexcept
        {
            for (const auto& desc : slot_list)
            {
                if (desc.id == id)
                {
                    return desc.at;
                }
            }
            return 0;
        }

        /// @brief Iteratively compiles a distance-kernel AST node into a flattened @c Term tree.
        /// @tparam Mode Distance kernel mode tag.
        /// @param[in] root_node Root AST node to compile.
        /// @param[in,out] out Target @c Impl receiving leaf state, bindings, and coordinate flags.
        /// @param[in,out] next_param_idx Running global parameter counter incremented as leaves are visited.
        /// @return Compiled @c Term corresponding to @p root_node.
        template <DistanceModeConcept Mode>
        static Term compile_node(
            const DistanceKernel<Mode>::InternalNode& root_node, Impl& out, std::size_t& next_param_idx
        )
        {
            using Node = DistanceKernel<Mode>::InternalNode;
            enum class FrameKind : std::uint8_t
            {
                Sum,
                Product,
            };

            struct CompileFrame
            {
                FrameKind kind;
                std::vector<Term> terms;
                std::size_t param_begin;
            };

            struct WorkItem
            {
                const Node* node{nullptr};
                bool close_frame{false};
            };

            std::vector<CompileFrame> frames;
            std::vector<WorkItem> work;
            std::vector<const Node*> flatten;
            Term compiled_root;

            auto emit_term = [&frames, &compiled_root](Term&& t)
            {
                if (frames.empty())
                {
                    compiled_root = std::move(t);
                }
                else
                {
                    frames.back().terms.push_back(std::move(t));
                }
            };

            work.push_back(WorkItem{.node = &root_node, .close_frame = false});
            while (!work.empty())
            {
                const WorkItem item = work.back();
                work.pop_back();

                if (item.close_frame)
                {
                    CompileFrame done = std::move(frames.back());
                    frames.pop_back();
                    if (done.kind == FrameKind::Sum)
                    {
                        emit_term(
                            SumTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx
                            }
                        );
                    }
                    else
                    {
                        emit_term(
                            ProductTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx
                            }
                        );
                    }
                    continue;
                }

                const Node& cur = *item.node;
                if (const auto* s = std::get_if<SuppliedScalarNode>(&cur.data))
                {
                    const std::size_t leaf_idx = out.leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(s->leaf);
                    out.leaves.push_back(s->leaf);
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out.bindings.push_back(
                            ParameterBinding{.index = next_param_idx++, .leaf_id = leaf_idx, .local_index = local}
                        );
                    }
                    const std::size_t slot_at = find_slot_at(out.slots, s->slot);
                    emit_term(
                        SuppliedScalarRef{
                            .leaf_idx = leaf_idx, .slot_at = slot_at, .param_begin = p_begin, .param_count = p_count
                        }
                    );
                    continue;
                }
                if (const auto* a = std::get_if<SuppliedArdNode>(&cur.data))
                {
                    const std::size_t leaf_idx = out.leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(a->leaf);
                    out.leaves.push_back(a->leaf);
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out.bindings.push_back(
                            ParameterBinding{.index = next_param_idx++, .leaf_id = leaf_idx, .local_index = local}
                        );
                    }
                    emit_term(
                        SuppliedArdRef{
                            .leaf_idx = leaf_idx,
                            .slot_at = find_slot_at(out.slots, a->slot),
                            .dims = a->dims,
                            .param_begin = p_begin,
                            .param_count = p_count
                        }
                    );
                    continue;
                }
                if (const auto* c = std::get_if<CoordLeafNode>(&cur.data))
                {
                    const std::size_t leaf_idx = out.leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(c->leaf);
                    out.leaves.push_back(c->leaf);
                    // Constant/White leaves do not access coordinates even in WithPoints trees;
                    // only point-reading coordinate leaves require non-null X matrices at runtime.
                    const CoordMode leaf_mode = detail::leaf_coord_mode(c->leaf);
                    if (leaf_mode != CoordMode::Either)
                    {
                        out.has_coord_points = true;
                    }
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out.bindings.push_back(
                            ParameterBinding{.index = next_param_idx++, .leaf_id = leaf_idx, .local_index = local}
                        );
                    }
                    emit_term(CoordLeafRef{.leaf_idx = leaf_idx, .param_begin = p_begin, .param_count = p_count});
                    continue;
                }

                const bool is_sum = std::holds_alternative<typename Node::Sum>(cur.data);
                frames.push_back(
                    CompileFrame{
                        .kind = is_sum ? FrameKind::Sum : FrameKind::Product,
                        .terms = {},
                        .param_begin = next_param_idx,
                    }
                );
                work.push_back(WorkItem{.node = nullptr, .close_frame = true});

                // Flatten nested binary sums/products into work in reverse order so popping visits left-to-right.
                flatten.push_back(&cur);
                while (!flatten.empty())
                {
                    const Node* f = flatten.back();
                    flatten.pop_back();
                    if (is_sum)
                    {
                        if (const auto* sum = std::get_if<typename Node::Sum>(&f->data))
                        {
                            flatten.push_back(sum->lhs.get());
                            flatten.push_back(sum->rhs.get());
                            continue;
                        }
                    }
                    else
                    {
                        if (const auto* prod = std::get_if<typename Node::Product>(&f->data))
                        {
                            flatten.push_back(prod->lhs.get());
                            flatten.push_back(prod->rhs.get());
                            continue;
                        }
                    }
                    work.push_back(WorkItem{.node = f, .close_frame = false});
                }
            }
            return compiled_root;
        }

        // --- Validation helpers for evaluation ---

        /// @brief Validates that @p store matches this kernel's slot descriptors, square/cross mode, and output shape.
        /// @param[in] store Pre-validated supplied-distance store.
        /// @param[in] expect_square @c true when requiring a square training store, @c false for a cross store.
        /// @param[in] out Output matrix whose row and column counts must match @p store.
        /// @return Empty expected value on success, or a structured @c GprError describing the mismatch.
        [[nodiscard]] std::expected<void, GprError> validate_store(
            const CheckedDistanceStore<T>& store, bool expect_square, MatrixRef<T> out
        ) const
        {
            if (!store.impl_ || store.rows() == 0 || store.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (store.impl_->kernel_slots != slots)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
                );
            }
            if (store.impl_->square != expect_square)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        expect_square ? "expected square training distance store"
                                      : "expected rectangular cross distance store"
                    )
                );
            }
            if (out.rows() != store.rows() || out.cols() != store.cols())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            return {};
        }

        /// @brief Returns the packed lower-triangular buffer for one scalar slot of a square distance store.
        /// @param[in] slot_at Zero-based scalar slot index.
        /// @param[in] store Validated square `CheckedDistanceStore`.
        /// @return Packed lower-triangular span of length `n * (n + 1) / 2`.
        [[nodiscard]] static std::span<const T> scalar_square_packed(
            std::size_t slot_at, const CheckedDistanceStore<T>& store
        ) noexcept
        {
            return std::span<const T>(store.impl_->scalar_tables[slot_at]);
        }

        /// @brief Returns a column-major matrix view for one scalar slot of a rectangular cross distance store.
        /// @param[in] slot_at Zero-based scalar slot index.
        /// @param[in] store Validated cross `CheckedDistanceStore`.
        /// @return Column-major `MatrixRef<T>` over the cross distance block.
        [[nodiscard]] static MatrixRef<T> scalar_cross_view(
            std::size_t slot_at, const CheckedDistanceStore<T>& store
        ) noexcept
        {
            return MatrixRef<T>(store.impl_->scalar_tables[slot_at].data(), store.rows(), store.cols());
        }

        /// @brief Checks that coordinate ARD leaves match the feature dimension @p x_dim.
        /// @details Supplied-ARD leaves are intentionally skipped because their dimension counts correspond to their
        /// dedicated @c CheckedDistanceStore slot rather than coordinate columns.
        /// @param[in] x_dim Number of columns in the supplied coordinate matrix.
        /// @return Empty expected value on success, or @c GprError::dimension_mismatch on mismatch.
        [[nodiscard]] std::expected<void, GprError> validate_ard_coord_dims(std::size_t x_dim) const
        {
            for (std::size_t idx = 0; idx < leaves.size(); ++idx)
            {
                // Check coordinate ARD leaves only (SuppliedArd leaves read their own distance slot).
                if (is_coord_leaf_idx(root, idx))
                {
                    const auto& leaf = leaves[idx];
                    std::size_t expected_dim = 0;
                    if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
                    {
                        expected_dim = k->num_params();
                    }
                    else if (const auto* km = std::get_if<MaternArdKernel>(&leaf))
                    {
                        expected_dim = km->num_params();
                    }
                    else if (const auto* krq = std::get_if<RationalQuadraticArdKernel>(&leaf))
                    {
                        // Subtract the scalar alpha parameter without allocating lengthscales() on the hot path.
                        expected_dim = krq->num_params() - 1U;
                    }
                    if (expected_dim > 0 && x_dim != expected_dim)
                    {
                        return std::unexpected(GprError::dimension_mismatch(x_dim, expected_dim));
                    }
                }
            }
            return {};
        }

        /// @brief Reports whether leaf index @p target_idx is bound to a coordinate leaf node in @p term.
        /// @param[in] term Compiled AST subtree to search.
        /// @param[in] target_idx Leaf index inside @c Impl::leaves.
        /// @return @c true if @p target_idx appears as a @c CoordLeafRef inside @p term.
        static bool is_coord_leaf_idx(const Term& term, std::size_t target_idx) noexcept
        {
            if (const auto* c = std::get_if<CoordLeafRef>(&term))
            {
                return c->leaf_idx == target_idx;
            }
            if (const auto* s = std::get_if<SumTerm>(&term))
            {
                for (const auto& child : s->terms)
                {
                    if (is_coord_leaf_idx(child, target_idx))
                    {
                        return true;
                    }
                }
            }
            else if (const auto* p = std::get_if<ProductTerm>(&term))
            {
                for (const auto& child : p->terms)
                {
                    if (is_coord_leaf_idx(child, target_idx))
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        /// @brief Validates optional coordinate matrix @p x against kernel requirements and @p expected_rows.
        /// @details When @c has_coord_points is false, @p x may be omitted; if provided, its shape is still checked.
        /// When @c has_coord_points is true, @p x is mandatory, non-empty, row-matched, ARD-dimension checked, and
        /// finite.
        /// @param[in] x Optional coordinate matrix passed to evaluation/differentiation.
        /// @param[in] expected_rows Row (or column) count dictated by the paired distance store.
        /// @return Empty expected value on success, or an error describing missing, mismatched, or non-finite input.
        [[nodiscard]] std::expected<void, GprError> validate_optional_points(
            std::optional<MatrixRef<T>> x, std::size_t expected_rows
        ) const
        {
            if (!has_coord_points)
            {
                if (x.has_value())
                {
                    if (x->rows() == 0 || x->cols() == 0)
                    {
                        return std::unexpected(GprError::empty_input());
                    }
                    if (x->rows() != expected_rows)
                    {
                        return std::unexpected(GprError::length_mismatch("point row count mismatch"));
                    }
                }
                return {};
            }
            if (!x.has_value())
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "WithPoints distance kernel with coordinate leaves requires point matrix"
                    )
                );
            }
            if (x->rows() == 0 || x->cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (x->rows() != expected_rows)
            {
                return std::unexpected(GprError::length_mismatch("point row count mismatch"));
            }
            if (auto ard = validate_ard_coord_dims(x->cols()); !ard.has_value())
            {
                return ard;
            }
            for (std::size_t col = 0; col < x->cols(); ++col)
            {
                if (!detail::all_finite_simd(&(*x)(0U, col), x->rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        // --- ARD supplied evaluation / grad / hess ---

        /// @brief Computes ARD-scaled squared distance $s^2$ for entry @c (row, col) using precomputed inverse-squared
        /// weights.
        /// @details Avoids inner-loop floating-point divisions across `(n, n)` packed lower-triangular slabs.
        /// @param[in] packed Packed lower-triangular per-dimension squared distance buffer.
        /// @param[in] n Square matrix order.
        /// @brief Lightweight non-owning adapter over packed square ARD squared differences.
        struct ArdSquareView
        {
            /// @brief Packed lower-triangular `(dx_d)^2` buffer.
            std::span<const T> packed{};
            /// @brief Square matrix order `n`.
            std::size_t n{0U};
            /// @brief Packed entry count per dimension `n * (n + 1) / 2`.
            std::size_t per_dim{0U};

            /// @brief Reads symmetric squared difference for dimension @p dim and pair `(row, col)`.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] row Zero-based row index.
            /// @param[in] col Zero-based column index.
            /// @return Stored `(x_{row, dim} - x_{col, dim})^2` entry.
            [[nodiscard]] T at(std::size_t dim, std::size_t row, std::size_t col) const noexcept
            {
                return packed[(dim * per_dim) + detail::packed_lower_index(n, row, col)];
            }

            /// @brief Returns contiguous pointer to lower-triangular column slice starting at `(row_begin, col)`.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @return Pointer to contiguous column entries `[row_begin .. n - 1]`.
            [[nodiscard]] const T* lower_col_ptr(std::size_t dim, std::size_t col, std::size_t row_begin) const noexcept
            {
                const std::size_t col_packed_base = ((col * ((2U * n) - col - 1U)) / 2U) + row_begin;
                return &packed[(dim * per_dim) + col_packed_base];
            }
        };

        /// @brief Constructs an `ArdSquareView` for ARD slot @p slot_at from @p store.
        /// @param[in] store Pre-validated square supplied-distance store.
        /// @param[in] slot_at Zero-based ARD slot index.
        /// @return Adapter reading packed storage.
        [[nodiscard]] static ArdSquareView make_ard_square_view(
            const CheckedDistanceStore<T>& store, std::size_t slot_at
        ) noexcept
        {
            const std::size_t n = store.rows();
            const std::size_t per_dim = (n * (n + 1U)) / 2U;
            return ArdSquareView{
                .packed = std::span<const T>(store.impl_->ard_data[slot_at]),
                .n = n,
                .per_dim = per_dim,
            };
        }

        /// @brief Evaluates a supplied-ARD leaf over columns `[col_begin, col_end)` of a cross store.
        /// @param[in] ref Compiled supplied-ARD leaf reference.
        /// @param[in] store Pre-validated cross supplied-distance store containing per-dimension blocks.
        /// @param[in] col_begin Inclusive starting cross column index.
        /// @param[in] col_end Exclusive ending cross column index.
        /// @param[out] out Output matrix receiving cross-covariance block (`n_rows x (col_end - col_begin)`).
        void eval_supplied_ard_cross_block(
            const SuppliedArdRef& ref,
            const CheckedDistanceStore<T>& store,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out
        ) const
        {
            const std::size_t n_rows = store.rows();
            const std::size_t n_cols = store.cols();
            const std::size_t cols_cur = col_end - col_begin;
            if (n_rows == 0U || cols_cur == 0U)
            {
                return;
            }
            const std::size_t block_len = n_rows * n_cols;
            const std::span<const T> blocks(store.impl_->ard_data[ref.slot_at]);
            const std::span<const double> ls(cached_ls[ref.leaf_idx]);
            const auto& leaf = leaves[ref.leaf_idx];
            auto run_cross = [&](ArdWeightView<T> weights, auto&& slice_fn)
            {
                const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * cols_cur) >= 65536U)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    const std::size_t src_col = col_begin + c;
                    const std::size_t col_offset = src_col * n_rows;
                    T* col_ptr = &out(0U, c);
                    detail::scale_set_slice(col_ptr, &blocks[col_offset], weights[0U], n_rows);
                    for (std::size_t m = 1U; m < weights.size(); ++m)
                    {
                        detail::axpy_slice(col_ptr, &blocks[(m * block_len) + col_offset], weights[m], n_rows);
                    }
                    slice_fn(col_ptr, n_rows);
                }
            };
            if (std::holds_alternative<RbfArdKernel>(leaf))
            {
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_cross(weights, [](T* col_ptr, std::size_t len) noexcept {
                        detail::exp_scaled_nonpos_in_place(col_ptr, len, T{-0.5});
                    });
                }
                );
                return;
            }
            if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
            {
                const T c = static_cast<T>(matern_scale_sq_d(mat->nu()));
                const MaternNu nu = mat->nu();
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_cross(weights, [c, nu](T* col_ptr, std::size_t len) noexcept {
                        detail::matern_s2_in_place(col_ptr, len, c, nu);
                    });
                }
                );
                return;
            }
            const auto& rq = std::get<RationalQuadraticArdKernel>(leaf);
            const T alpha = static_cast<T>(rq.alpha());
            const T rq_scale = T{1} / (T{2} * alpha);
            with_ard_inv_ell2<T>(
                ls, rq_scale, [&](ArdWeightView<T> weights)
            {
                run_cross(weights, [alpha](T* col_ptr, std::size_t len) noexcept {
                    transform_rq_slice_in_place(col_ptr, len, alpha);
                });
            }
            );
        }

        /// @brief Writes WorkspaceTooSmall into @p err out-of-line so recursive frames construct no @c GprError.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_workspace_too_small(std::optional<GprError>& err) noexcept
        {
            err = GprError::workspace_too_small();
            return false;
        }

        /// @brief Writes UnsupportedKernelOperation for an empty composite into @p err out-of-line.
        /// @param[out] err Destination error slot.
        /// @return Always false.
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_empty_composite(std::optional<GprError>& err)
        {
            err = GprError::unsupported_kernel_operation("composite kernel has no terms");
            return false;
        }

        /// @brief Checks whether @p nested can serve @p level_idx without constructing @c std::expected.
        /// @param[in,out] nested Caller-supplied nested buffer pool.
        /// @param[in] level_idx Required zero-based buffer level index.
        /// @param[in] rows Required row capacity.
        /// @param[in] cols Required column capacity.
        /// @param[out] err Populated with WorkspaceTooSmall on failure.
        /// @return True when @p nested suffices, false otherwise.
        [[nodiscard]] bool ensure_nested_ok(
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::size_t rows,
            std::size_t cols,
            std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.depth() <= level_idx || nested.rows() < rows || nested.cols() < cols)
            {
                return fail_workspace_too_small(err);
            }
            return true;
        }

        /// @brief Captures a `std::expected<void, GprError>` into @p err out-of-line.
        /// @param[in] res Expected result to inspect.
        /// @param[out] err Populated with error on failure.
        /// @return True on success, false after writing @p err.
        [[nodiscard]] static CXXGPR_NOINLINE bool capture_expected(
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

        /// @brief Returns true if `term` is a `CoordLeafRef` wrapping a `ConstantKernel`.
        /// @param[in] term Compiled distance AST node.
        /// @return True when `term` is a constant amplitude leaf.
        [[nodiscard]] bool is_constant_term(const Term& term) const noexcept
        {
            if (const auto* c = std::get_if<CoordLeafRef>(&term))
            {
                return std::holds_alternative<ConstantKernel>(leaves[c->leaf_idx]);
            }
            return false;
        }

        /// @brief Computes the scalar product of all `ConstantKernel` direct child factors in `terms`.
        /// @param[in] terms Child factors of a `ProductTerm`.
        /// @return Combined constant multiplier cast to `T`.
        [[nodiscard]] T constant_scale(std::span<const Term> terms) const noexcept
        {
            T scale = T{1};
            for (const Term& t : terms)
            {
                if (const auto* c = std::get_if<CoordLeafRef>(&t))
                {
                    if (const auto* ck = std::get_if<ConstantKernel>(&leaves[c->leaf_idx]))
                    {
                        scale *= static_cast<T>(ck->constant());
                    }
                }
            }
            return scale;
        }

        /// @brief Populates `leaf_meta`, `leaf_dims`, and `ard_leaf_count` after `compile_node`.
        void build_leaf_metadata()
        {
            leaf_meta.assign(leaves.size(), LeafMeta{});
            leaf_dims.assign(leaves.size(), 0U);
            ard_leaf_count = 0U;

            std::vector<const Term*> stack;
            stack.push_back(&root);
            while (!stack.empty())
            {
                const Term* t = stack.back();
                stack.pop_back();
                if (const auto* s = std::get_if<SuppliedScalarRef>(t))
                {
                    leaf_meta[s->leaf_idx] = LeafMeta{
                        .kind = LeafKind::SuppliedScalar,
                        .slot_at = s->slot_at,
                        .param_begin = s->param_begin,
                        .param_count = s->param_count,
                        .ard_slot = k_no_ard_slot,
                        .ard_dims = 0U,
                    };
                }
                else if (const auto* a = std::get_if<SuppliedArdRef>(t))
                {
                    const std::size_t slot = ard_leaf_count++;
                    leaf_meta[a->leaf_idx] = LeafMeta{
                        .kind = LeafKind::SuppliedArd,
                        .slot_at = a->slot_at,
                        .param_begin = a->param_begin,
                        .param_count = a->param_count,
                        .ard_slot = slot,
                        .ard_dims = a->dims,
                    };
                    leaf_dims[a->leaf_idx] = a->dims;
                }
                else if (const auto* c = std::get_if<CoordLeafRef>(t))
                {
                    std::size_t slot = k_no_ard_slot;
                    std::size_t dims = 0U;
                    if (!cached_ls[c->leaf_idx].empty())
                    {
                        slot = ard_leaf_count++;
                        dims = cached_ls[c->leaf_idx].size();
                    }
                    leaf_meta[c->leaf_idx] = LeafMeta{
                        .kind = LeafKind::Coord,
                        .slot_at = 0U,
                        .param_begin = c->param_begin,
                        .param_count = c->param_count,
                        .ard_slot = slot,
                        .ard_dims = dims,
                    };
                    leaf_dims[c->leaf_idx] = dims;
                }
                else if (const auto* sum = std::get_if<SumTerm>(t))
                {
                    for (const auto& child : sum->terms)
                    {
                        stack.push_back(&child);
                    }
                }
                else if (const auto* prod = std::get_if<ProductTerm>(t))
                {
                    for (const auto& child : prod->terms)
                    {
                        stack.push_back(&child);
                    }
                }
            }
        }

        /// @brief Validates that a square distance store matches the RFP output order and slots.
        /// @param[in] store Pre-validated square CheckedDistanceStore.
        /// @param[in] order Expected matrix order n.
        /// @return Empty expected value on success, or GprError on shape/slot mismatch.
        [[nodiscard]] std::expected<void, GprError> validate_store_rfp(
            const CheckedDistanceStore<T>& store, std::size_t order
        ) const
        {
            if (!store.impl_ || store.rows() == 0U || store.cols() == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (store.impl_->kernel_slots != slots)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
                );
            }
            if (!store.impl_->square)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("expected square training distance store")
                );
            }
            if (order != store.rows())
            {
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            return {};
        }

        /// @brief Evaluates one scalar supplied-distance slot leaf into a square RFP buffer.
        /// @param[in] kl Kernel leaf variant to evaluate.
        /// @param[in] slot_at Supplied scalar distance slot index.
        /// @param[in] store Checked square distance store.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in,out] nested Caller-owned nested scratch buffers.
        /// @return Empty expected value on success, or GprError on evaluation failure.
        [[nodiscard]] std::expected<void, GprError> apply_scalar_square_slot_rfp(
            const KernelLeaf& kl,
            std::size_t slot_at,
            const CheckedDistanceStore<T>& store,
            RfpMut<T> out,
            NestedBuffers<T>& /*nested*/
        ) const
        {
            return detail::leaf_apply_dist_packed_rfp(
                kl, scalar_square_packed(slot_at, store), store.rows(), out, false
            );
        }

        /// @brief Ensures nested RFP scratch depth and stride suffice for level @p level_idx.
        /// @param[in,out] nested Caller-owned nested buffer pool.
        /// @param[in] level_idx Recursion depth index required.
        /// @param[in] order Square matrix order n.
        /// @param[out] err Receives workspace_too_small when capacity is insufficient.
        /// @return True when sufficient buffer capacity is present; false otherwise.
        [[nodiscard]] bool ensure_rfp_nested_ok(
            NestedBuffers<T>& nested, std::size_t level_idx, std::size_t order, std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.rfp_depth() <= level_idx || nested.rfp_stride() < rfp_size(order))
            {
                err = GprError::workspace_too_small();
                return false;
            }
            return true;
        }

        /// @brief Evaluates a single distance-kernel leaf or constant into a square RFP buffer.
        /// @param[in] term Leaf or constant term node.
        /// @param[in] store Pre-validated square CheckedDistanceStore.
        /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in,out] nested Caller-owned nested scratch buffers.
        /// @param[out] err Populated with the first encountered error on failure.
        /// @return True on success; false when @p err is populated.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_square_leaf_rfp_step(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::optional<GprError>& err
        ) const
        {
            if (const auto* s = std::get_if<SuppliedScalarRef>(&term))
            {
                return capture_expected(
                    apply_scalar_square_slot_rfp(leaves[s->leaf_idx], s->slot_at, store, out, nested), err
                );
            }
            if (const auto* a = std::get_if<SuppliedArdRef>(&term))
            {
                const ArdSquareView ard = make_ard_square_view(store, a->slot_at);
                return capture_expected(
                    detail::leaf_apply_ard_packed_rfp(
                        leaves[a->leaf_idx], cached_ls[a->leaf_idx], ard.packed, store.rows(), out
                    ),
                    err
                );
            }
            const auto& c = std::get<CoordLeafRef>(term);
            if (x.has_value())
            {
                return capture_expected(
                    detail::leaf_apply_points_rfp(leaves[c.leaf_idx], *x, out, cached_ls[c.leaf_idx]), err
                );
            }
            if (const auto* ck = std::get_if<ConstantKernel>(&leaves[c.leaf_idx]))
            {
                detail::fill_rfp(out, static_cast<T>(ck->constant()));
                return true;
            }
            const auto& wk = std::get<WhiteKernel>(leaves[c.leaf_idx]);
            const T var = static_cast<T>(wk.variance());
            detail::fill_rfp(out, T{0});
            for (std::size_t s = 0U; s < store.rows(); ++s)
            {
                const auto sl = detail::rfp_slice(out, s);
                sl.ptr[sl.diag_pos] = var;
            }
            return true;
        }

        /// @brief Recursive evaluation context for supplied-distance RFP kernel expressions.
        struct SquareRfpEvalCtx
        {
            /// @brief Pre-validated square distance store.
            const CheckedDistanceStore<T>& store;
            /// @brief Optional training coordinate matrix.
            std::optional<MatrixRef<T>> x;
            /// @brief Caller-owned nested RFP and dense scratch pool.
            NestedBuffers<T>& nested;
            /// @brief First error recorded during recursive evaluation.
            std::optional<GprError>& err;
        };

        /// @brief Recursively evaluates a distance-kernel expression subtree into a square RFP buffer.
        /// @param[in] term Subtree root node to evaluate.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in,out] scratch Non-aliasing temporary RFP buffer matching @p out order.
        /// @param[in] level_idx Current nested buffer recursion depth.
        /// @param[in] ctx Shared evaluation context.
        /// @return True on success; false when @c ctx.err records an error.
        /// @brief Shared tree-evaluation adapter unifying RFP and Matrix buffer operations across distance evaluators.
        template <typename BufT, typename LeafFn>
        [[nodiscard]] bool eval_tree_buf(
            const Term& term,
            const BufT& out,
            const BufT& scratch,
            std::size_t level_idx,
            NestedBuffers<T>& nested,
            std::optional<GprError>& err,
            std::size_t rows,
            std::size_t cols,
            LeafFn&& leaf_fn
        ) const
        {
            struct Ops
            {
                const Impl* self;
                NestedBuffers<T>& nested;
                std::optional<GprError>& err;
                std::size_t rows;
                std::size_t cols;
                LeafFn& leaf_fn;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return is_leaf_term(t); }
                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }
                [[nodiscard]] const std::vector<Term>& children(const Term& t) const noexcept
                {
                    return std::holds_alternative<SumTerm>(t) ? std::get<SumTerm>(t).terms
                                                              : std::get<ProductTerm>(t).terms;
                }
                [[nodiscard]] bool is_constant(const Term& t) const noexcept { return self->is_constant_term(t); }
                [[nodiscard]] T constant_scale(const std::vector<Term>& ts) const noexcept
                {
                    return self->constant_scale(ts);
                }
                [[nodiscard]] bool eval_leaf(const Term& t, BufT dst, std::size_t lvl) const
                {
                    return leaf_fn(t, dst, lvl);
                }
                [[nodiscard]] bool ensure_nested(std::size_t lvl) const
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        return self->ensure_rfp_nested_ok(nested, lvl, rows, err);
                    }
                    else
                    {
                        return self->ensure_nested_ok(nested, lvl, rows, cols, err);
                    }
                }
                [[nodiscard]] BufT nested_level(std::size_t lvl) const
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        return nested.rfp_level(lvl, rows);
                    }
                    else
                    {
                        return nested.level(lvl, rows, cols);
                    }
                }
                void add_buf(BufT dst, BufT src) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::add_rfp(dst, src.as_ref());
                    }
                    else
                    {
                        add_into(dst, src.as_ref());
                    }
                }
                void mul_buf(BufT dst, BufT src) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::mul_rfp(dst, src.as_ref());
                    }
                    else
                    {
                        mul_into(dst, src.as_ref());
                    }
                }
                void fill(BufT dst, T val) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::fill_rfp(dst, val);
                    }
                    else
                    {
                        fill_region(dst, val);
                    }
                }
                void scale(BufT dst, T val) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::scale_rfp(dst, val);
                    }
                    else
                    {
                        scale_region(dst, val);
                    }
                }
                [[nodiscard]] bool fail_empty() const { return fail_empty_composite(err); }
            };
            return detail::eval_kernel_tree<Term, BufT, T>(
                term, out, scratch, level_idx, Ops{this, nested, err, rows, cols, leaf_fn}
            );
        }

        [[nodiscard]] bool eval_term_square_rfp_rec(
            const Term& term,
            const RfpMut<T>& out,
            const RfpMut<T>& scratch,
            std::size_t level_idx,
            const SquareRfpEvalCtx& ctx
        ) const
        {
            return eval_tree_buf<RfpMut<T>>(
                term, out, scratch, level_idx, ctx.nested, ctx.err, out.order(), out.order(),
                [this, &ctx](const Term& t, RfpMut<T> dst, std::size_t)
                { return eval_square_leaf_rfp_step(t, ctx.store, ctx.x, dst, ctx.nested, ctx.err); }
            );
        }

        /// @brief Evaluates a distance-kernel term tree into a square RFP buffer with optional ARD s^2 capture.
        /// @param[in] term Kernel expression root term.
        /// @param[in] store Pre-validated square distance store.
        /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in,out] scratch Non-aliasing temporary RFP buffer matching @p out order.
        /// @param[in,out] nested Caller-owned nested scratch buffers.
        /// @return Empty expected value on success, or GprError on evaluation failure.
        [[nodiscard]] std::expected<void, GprError> eval_term_square_rfp(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested
        ) const
        {
            std::optional<GprError> err;
            const SquareRfpEvalCtx ctx{
                .store = store,
                .x = x,
                .nested = nested,
                .err = err,
            };
            if (!eval_term_square_rfp_rec(term, out, scratch, 0U, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("distance kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one distance-kernel leaf into an RFP buffer using incremental ARD s^2 updates.
        /// @param[in] leaf_idx Leaf index within the compiled kernel.
        /// @param[in] store Pre-validated square distance store.
        /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in,out] nested Caller-owned nested scratch buffers.
        /// @param[in,out] ard_s2_cache Cached ARD scaled squared distances in RFP storage.
        /// @param[in,out] prev_ls Previously cached ARD lengthscales matching @p ard_s2_cache.
        /// @param[in,out] s2_valid Whether @p ard_s2_cache holds valid cached values.
        /// @param[in,out] inc_steps Count of sequential incremental delta updates applied.
        /// @param[in] commit_s2 If true, commits updated lengthscales and baseline s^2 cache.
        /// @return Empty expected value on success, or GprError on evaluation failure.
        [[nodiscard]] std::expected<void, GprError> eval_leaf_incremental_rfp(
            std::size_t leaf_idx,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2
        ) const
        {
            const LeafMeta& meta = leaf_meta[leaf_idx];
            const KernelLeaf& kl = leaves[leaf_idx];
            if (meta.kind == LeafKind::SuppliedArd)
            {
                const ArdSquareView ard = make_ard_square_view(store, meta.slot_at);
                return detail::leaf_apply_ard_incremental_rfp(
                    kl, cached_ls[leaf_idx], MatrixRef<T>{}, ard.packed, store.rows(), out, ard_s2_cache,
                    prev_ls, s2_valid, inc_steps, commit_s2
                );
            }
            if (meta.kind == LeafKind::Coord && meta.ard_dims > 0U)
            {
                if (!x.has_value())
                {
                    return std::unexpected(GprError::unsupported_kernel_operation("coordinate matrix required"));
                }
                return detail::leaf_apply_ard_incremental_rfp(
                    kl, cached_ls[leaf_idx], *x, {}, store.rows(), out, ard_s2_cache, prev_ls, s2_valid,
                    inc_steps, commit_s2
                );
            }
            if (meta.kind == LeafKind::SuppliedScalar)
            {
                return apply_scalar_square_slot_rfp(kl, meta.slot_at, store, out, nested);
            }
            std::optional<GprError> err;
            const CoordLeafRef ref{
                .leaf_idx = leaf_idx, .param_begin = meta.param_begin, .param_count = meta.param_count
            };
            if (!eval_square_leaf_rfp_step(Term(ref), store, x, out, nested, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err) : GprError::unsupported_kernel_operation("leaf evaluation failed")
                );
            }
            return {};
        }

        /// @brief Commits or rebuilds cached ARD s^2 baseline in RFP storage for one leaf after an accepted step.
        /// @param[in] leaf_idx Leaf index within the compiled kernel.
        /// @param[in] store Pre-validated square distance store.
        /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
        /// @param[in,out] ard_s2_cache Cached ARD scaled squared distances in RFP storage.
        /// @param[in,out] prev_ls Lengthscales aligned with @p ard_s2_cache.
        /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
        /// @param[in,out] inc_steps Incremental update counter reset on full rebuild.
        /// @return Empty expected value on success, or GprError on failure.
        [[nodiscard]] std::expected<void, GprError> commit_leaf_ard_s2_rfp_impl(
            std::size_t leaf_idx,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps
        ) const
        {
            const LeafMeta& meta = leaf_meta[leaf_idx];
            const KernelLeaf& kl = leaves[leaf_idx];
            if (meta.kind == LeafKind::SuppliedArd)
            {
                const ArdSquareView ard = make_ard_square_view(store, meta.slot_at);
                return detail::leaf_commit_ard_s2_rfp(
                    kl, cached_ls[leaf_idx], MatrixRef<T>{}, ard.packed, store.rows(), ard_s2_cache, prev_ls, s2_valid,
                    inc_steps
                );
            }
            if (meta.kind == LeafKind::Coord && meta.ard_dims > 0U)
            {
                if (!x.has_value())
                {
                    return std::unexpected(GprError::unsupported_kernel_operation("coordinate matrix required"));
                }
                return detail::leaf_commit_ard_s2_rfp(
                    kl, cached_ls[leaf_idx], *x, {}, store.rows(), ard_s2_cache, prev_ls, s2_valid, inc_steps
                );
            }
            return {};
        }

        /// @brief Combines pre-evaluated per-leaf RFP Gram matrices according to the kernel expression tree.
        /// @param[in] term Current expression node to combine.
        /// @param[in] leaf_grams Pre-evaluated RFP Gram views indexed by leaf index.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in,out] scratch Non-aliasing temporary RFP buffer matching @p out order.
        /// @param[in,out] nested Caller-owned nested RFP buffer pool.
        /// @param[in] level_idx Current recursion depth index into @p nested.
        /// @param[out] err Populated with GprError on failure.
        /// @return True on success; false when @p err is set.
        [[nodiscard]] bool eval_combine_term_rfp_rec(
            const Term& term,
            std::span<const RfpRef<T>> leaf_grams,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            return eval_tree_buf<RfpMut<T>>(
                term, out, scratch, level_idx, nested, err, out.order(), out.order(),
                [leaf_grams](const Term& t, RfpMut<T> dst, std::size_t) noexcept
                {
                    const std::size_t idx = std::visit(
                        [](const auto& node) -> std::size_t
                        {
                            using NodeT = std::decay_t<decltype(node)>;
                            if constexpr (std::is_same_v<NodeT, SumTerm> || std::is_same_v<NodeT, ProductTerm>)
                            {
                                return 0U;
                            }
                            else
                            {
                                return node.leaf_idx;
                            }
                        },
                        t
                    );
                    detail::copy_rfp(dst, leaf_grams[idx]);
                    return true;
                }
            );
        }

        /// @brief Evaluates one cross leaf term out-of-line so recursive frames stay free of `std::expected`.
        /// @param[in] term Leaf AST node.
        /// @param[in] store Pre-validated cross supplied-distance store.
        /// @param[in] x1 Optional left coordinate matrix.
        /// @param[in] x2 Optional right coordinate matrix.
        /// @param[in] col_begin Inclusive starting cross column index inside @p store.
        /// @param[in] col_end Exclusive ending cross column index inside @p store.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] nested Multi-level scratch workspace for nested subexpressions.
        /// @param[in] level_idx Current recursion depth into @p nested.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing @p err.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_cross_leaf_step(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            NestedBuffers<T>& /*nested*/,
            std::size_t /*level_idx*/,
            std::optional<GprError>& err
        ) const
        {
            if (const auto* s = std::get_if<SuppliedScalarRef>(&term))
            {
                const MatrixRef<T> view = scalar_cross_view(s->slot_at, store);
                const MatrixRef<T> slice(
                    &view(0U, col_begin), store.rows(), col_end - col_begin, view.col_stride()
                );
                return capture_expected(
                    detail::leaf_apply_cross_dist(leaves[s->leaf_idx], slice, out, false), err
                );
            }
            if (const auto* a = std::get_if<SuppliedArdRef>(&term))
            {
                eval_supplied_ard_cross_block(*a, store, col_begin, col_end, out);
                return true;
            }
            const auto& c = std::get<CoordLeafRef>(term);
            if (x1.has_value() && x2.has_value())
            {
                const KernelLeaf& kl = leaves[c.leaf_idx];
                    return capture_expected(
                    detail::leaf_apply_cross_points(kl, *x1, *x2, out, cached_ls[c.leaf_idx]), err
                );
            }
            const T val = std::holds_alternative<ConstantKernel>(leaves[c.leaf_idx])
                ? static_cast<T>(std::get<ConstantKernel>(leaves[c.leaf_idx]).constant())
                : T{0};
            for (std::size_t col = 0; col < out.cols(); ++col)
            {
                for (std::size_t row = 0; row < out.rows(); ++row)
                {
                    out(row, col) = val;
                }
            }
            return true;
        }

        /// @brief Invariant context for `eval_term_cross_rec` to keep recursive stack frames minimal.
        struct CrossEvalCtx
        {
            /// @brief Pre-validated cross supplied-distance store.
            const CheckedDistanceStore<T>& store;
            /// @brief Optional left coordinate matrix.
            std::optional<MatrixRef<T>> x1;
            /// @brief Optional right coordinate matrix (full or sliced for the column range).
            std::optional<MatrixRef<T>> x2;
            /// @brief Inclusive starting column index inside @p store.
            std::size_t col_begin;
            /// @brief Exclusive ending column index inside @p store.
            std::size_t col_end;
            /// @brief Multi-level workspace for nested composite nodes.
            NestedBuffers<T>& nested;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Recursive body of `eval_term_cross` with minimal per-level stack frame size.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Leaf scratch matrix.
        /// @param[in] level_idx Current recursion depth into @p ctx.nested.
        /// @param[in] ctx Invariant cross evaluation context.
        /// @return True on success, false after writing @p ctx.err.
        [[nodiscard]] bool eval_term_cross_rec(
            const Term& term,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            std::size_t level_idx,
            const CrossEvalCtx& ctx
        ) const
        {
            return eval_tree_buf<MatrixMut<T>>(
                term, out, scratch, level_idx, ctx.nested, ctx.err, out.rows(), out.cols(),
                [this, &ctx](const Term& t, MatrixMut<T> dst, std::size_t lvl)
                {
                    return eval_cross_leaf_step(
                        t, ctx.store, ctx.x1, ctx.x2, ctx.col_begin, ctx.col_end, dst, ctx.nested, lvl, ctx.err
                    );
                }
            );
        }

        /// @brief Evaluates compiled term @p term on columns `[col_begin, col_end)` of a cross store.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] store Pre-validated cross supplied-distance store.
        /// @param[in] x1 Optional left coordinate matrix.
        /// @param[in] x2 Optional right coordinate slice for `[col_begin, col_end)`.
        /// @param[in] col_begin Inclusive starting column index inside @p store.
        /// @param[in] col_end Exclusive ending column index inside @p store.
        /// @param[out] out Destination cross-covariance block view.
        /// @param[in,out] scratch Leaf scratch matrix.
        /// @param[in,out] nested Multi-level workspace.
        /// @param[in] level_idx Current recursion depth into @p nested.
        /// @return Empty expected value on success, or a structured @c GprError on evaluation failure.
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_block(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const CrossEvalCtx ctx{
                .store = store,
                .x1 = x1,
                .x2 = x2,
                .col_begin = col_begin,
                .col_end = col_end,
                .nested = nested,
                .err = err,
            };
            if (!eval_term_cross_rec(term, out, scratch, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Recursively evaluates compiled term @p term on a rectangular cross @c CheckedDistanceStore.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[in] store Pre-validated cross supplied-distance store.
        /// @param[in] x1 Optional left coordinate matrix.
        /// @param[in] x2 Optional right coordinate matrix.
        /// @param[out] out Destination cross-covariance matrix view.
        /// @param[in,out] scratch Leaf scratch matrix.
        /// @param[in,out] nested Multi-level workspace.
        /// @param[in] level_idx Current recursion depth into @p nested.
        /// @return Empty expected value on success, or a structured @c GprError on evaluation failure.
        [[nodiscard]] std::expected<void, GprError> eval_term_cross(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            return eval_term_cross_block(term, store, x1, x2, 0U, store.cols(), out, scratch, nested, level_idx);
        }

        /// @brief Evaluates a supplied-ARD leaf on lower-triangle square panel `[col_begin, col_end)` over rows
        /// `[col_begin, n)` into @p out.
        /// @details Reads only the lower triangle of @p store symmetrically and transforms each column in-place.
        /// @param[in] ref Compiled supplied-ARD leaf reference.
        /// @param[in] store Pre-validated square supplied-distance store.
        /// @param[in] col_begin Inclusive starting row and column index.
        /// @param[in] cols_cur Number of columns in `[col_begin, col_end)`.
        /// @param[out] out Destination `(n - col_begin) x cols_cur` panel view.
        void eval_supplied_ard_square_block(
            const SuppliedArdRef& ref,
            const CheckedDistanceStore<T>& store,
            std::size_t col_begin,
            std::size_t cols_cur,
            MatrixMut<T> out
        ) const
        {
            const std::size_t n = store.rows();
            const std::size_t rows_cur = n - col_begin;
            if (n == 0U || cols_cur == 0U)
            {
                return;
            }
            const ArdSquareView ard = make_ard_square_view(store, ref.slot_at);
            const std::span<const double> ls(cached_ls[ref.leaf_idx]);
            const auto& leaf = leaves[ref.leaf_idx];
            const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
            const bool use_parallel = ((rows_cur * cols_cur) >= 65536U) && (cols_cur > 1U);
            auto run_block = [&ard, col_begin, n, cols_s, out, use_parallel](ArdWeightView<T> weights, auto&& slice_fn)
            {
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#else
                (void)use_parallel;
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    const std::size_t j = col_begin + c;
                    T* col_ptr = &out(0U, c);
                    std::fill_n(col_ptr, c, T{0});
                    const std::size_t len = n - j;
                    detail::scale_set_slice(col_ptr + c, ard.lower_col_ptr(0U, j, j), weights[0U], len);
                    for (std::size_t m = 1U; m < weights.size(); ++m)
                    {
                        detail::axpy_slice(col_ptr + c, ard.lower_col_ptr(m, j, j), weights[m], len);
                    }
                    col_ptr[c] = T{0};
                    slice_fn(col_ptr + c, len);
                }
            };
            if (std::holds_alternative<RbfArdKernel>(leaf))
            {
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_block(weights, [](T* col_ptr, std::size_t len) noexcept {
                        detail::exp_scaled_nonpos_in_place(col_ptr, len, T{-0.5});
                    });
                }
                );
                return;
            }
            if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
            {
                const T c = static_cast<T>(matern_scale_sq_d(mat->nu()));
                const MaternNu nu = mat->nu();
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_block(weights, [c, nu](T* col_ptr, std::size_t len) noexcept {
                        detail::matern_s2_in_place(col_ptr, len, c, nu);
                    });
                }
                );
                return;
            }
            const auto& rq = std::get<RationalQuadraticArdKernel>(leaf);
            const T alpha = static_cast<T>(rq.alpha());
            const T rq_scale = T{1} / (T{2} * alpha);
            with_ard_inv_ell2<T>(
                ls, rq_scale, [&](ArdWeightView<T> weights)
            {
                run_block(weights, [alpha](T* col_ptr, std::size_t len) noexcept {
                    transform_rq_slice_in_place(col_ptr, len, alpha);
                });
            }
            );
        }

        /// @brief Copies one lower-triangle squared-distance column into `dst_col` and zeros upper corner entries.
        /// @param[in] packed Packed lower-triangular squared-distance span.
        /// @param[in] n Matrix side length.
        /// @param[in] col_begin Starting column index of the active panel.
        /// @param[in] c Local column offset inside `[col_begin, col_end)`.
        /// @param[out] dst_col Column buffer pointer of height `n - col_begin`.
        /// @return Number of valid lower-triangle entries starting at `dst_col + c`.
        [[nodiscard]] static std::size_t copy_scalar_lower_panel_col(
            std::span<const T> packed,
            std::size_t n,
            std::size_t col_begin,
            std::size_t c,
            T* dst_col
        ) noexcept
        {
            const std::size_t j = col_begin + c;
            std::fill_n(dst_col, c, T{0});
            const std::size_t lower_len = n - j;
            const std::size_t diag_p = detail::packed_lower_index(n, j, j);
            std::copy_n(packed.data() + diag_p, lower_len, dst_col + c);
            return lower_len;
        }

        /// @brief Evaluates a supplied-scalar RBF or Matern leaf in a single lower-triangle pass directly into @p out.
        /// @param[in] leaf Compiled kernel leaf variant.
        /// @param[in] packed Packed lower-triangular squared-distance span.
        /// @param[in] col_begin Inclusive starting row and column index.
        /// @param[in] cols_cur Number of columns in `[col_begin, col_end)`.
        /// @param[out] out Destination `(n - col_begin) x cols_cur` panel view.
        /// @return True when handled directly; false for leaves routed through `leaf_apply_cross_dist`.
        [[nodiscard]] bool eval_supplied_scalar_square_fast(
            const KernelLeaf& leaf,
            std::span<const T> packed,
            std::size_t col_begin,
            std::size_t cols_cur,
            MatrixMut<T> out
        ) const noexcept
        {
            const std::size_t rows_cur = out.rows();
            const std::size_t n = col_begin + rows_cur;
            const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
            [[maybe_unused]] const bool use_parallel = ((rows_cur * cols_cur) >= 65536U) && (cols_cur > 1U);

            if (const auto* rbf = std::get_if<RbfKernel>(&leaf))
            {
                const T ell = static_cast<T>(rbf->lengthscale());
                const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    T* const out_col = &out(0U, c);
                    const std::size_t lower_len =
                        copy_scalar_lower_panel_col(packed, n, col_begin, c, out_col);
                    detail::exp_scaled_nonpos_in_place(out_col + c, lower_len, neg_inv_2l2);
                }
                return true;
            }
            if (const auto* mat = std::get_if<MaternKernel>(&leaf))
            {
                const T scale_sq = static_cast<T>(matern_scale_sq_d(mat->nu()))
                    / static_cast<T>(mat->lengthscale() * mat->lengthscale());
                const MaternNu nu = mat->nu();
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    T* const out_col = &out(0U, c);
                    const std::size_t lower_len =
                        copy_scalar_lower_panel_col(packed, n, col_begin, c, out_col);
                    detail::matern_s2_in_place(out_col + c, lower_len, scale_sq, nu);
                }
                return true;
            }
            return false;
        }

        /// @brief Invariant context for `eval_term_square_block_rec` to keep recursive stack frames minimal.
        struct SquareBlockEvalCtx
        {
            /// @brief Pre-validated square supplied-distance store.
            const CheckedDistanceStore<T>& store;
            /// @brief Optional coordinate view `(rows_cur, d)` starting at row `col_begin`.
            std::optional<MatrixRef<T>> x_rows;
            /// @brief Optional coordinate view `(cols_cur, d)` for columns `[col_begin, col_end)`.
            std::optional<MatrixRef<T>> x_cols;
            /// @brief Inclusive starting global row and column index.
            std::size_t col_begin;
            /// @brief Number of rows (`n - col_begin`) in the active lower-triangle panel.
            std::size_t rows_cur;
            /// @brief Number of columns in the active panel.
            std::size_t cols_cur;
            /// @brief Multi-level workspace for nested composite and custom nodes.
            NestedBuffers<T>& nested;
            /// @brief Grow-only scratch vector for contiguous squared-distance panel blocks.
            std::vector<T>& dist_block;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Evaluates one square lower-triangle panel leaf term out-of-line so recursive frames stay minimal.
        /// @param[in] term Leaf AST node.
        /// @param[out] out Destination `rows_cur x cols_cur` panel view.
        /// @param[in] level_idx Current recursion depth into `ctx.nested`.
        /// @param[in] ctx Invariant square lower-triangle panel evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] CXXGPR_NOINLINE bool eval_square_block_leaf_step(
            const Term& term, MatrixMut<T> out, std::size_t /*level_idx*/, const SquareBlockEvalCtx& ctx
        ) const
        {
            const std::size_t n = ctx.store.rows();
            const std::size_t rows_cur = ctx.rows_cur;
            const std::size_t cols_cur = ctx.cols_cur;
            if (const auto* s = std::get_if<SuppliedScalarRef>(&term))
            {
                const std::span<const T> packed = scalar_square_packed(s->slot_at, ctx.store);
                if (eval_supplied_scalar_square_fast(leaves[s->leaf_idx], packed, ctx.col_begin, cols_cur, out))
                {
                    return true;
                }
                const std::size_t block_elems = rows_cur * cols_cur;
                if (ctx.dist_block.size() < block_elems)
                {
                    ctx.dist_block.resize(block_elems);
                }
                const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
                [[maybe_unused]] const bool use_parallel = (block_elems >= 65536U) && (cols_cur > 1U);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    (void)copy_scalar_lower_panel_col(
                        packed, n, ctx.col_begin, c, ctx.dist_block.data() + (c * rows_cur)
                    );
                }
                const MatrixRef<T> dist_ref(ctx.dist_block.data(), rows_cur, cols_cur, rows_cur);
                return capture_expected(
                    detail::leaf_apply_cross_dist(leaves[s->leaf_idx], dist_ref, out, false), ctx.err
                );
            }
            if (const auto* a = std::get_if<SuppliedArdRef>(&term))
            {
                eval_supplied_ard_square_block(*a, ctx.store, ctx.col_begin, cols_cur, out);
                return true;
            }
            const auto& c = std::get<CoordLeafRef>(term);
            const KernelLeaf& kl = leaves[c.leaf_idx];
            if (const auto* ck = std::get_if<ConstantKernel>(&kl))
            {
                fill_region(out, static_cast<T>(ck->constant()));
                return true;
            }
            if (const auto* wk = std::get_if<WhiteKernel>(&kl))
            {
                fill_region(out, T{0});
                const T var = static_cast<T>(wk->variance());
                for (std::size_t col = 0U; col < cols_cur; ++col)
                {
                    out(col, col) = var;
                }
                return true;
            }
            if (ctx.x_rows.has_value() && ctx.x_cols.has_value())
            {
                    return capture_expected(
                    detail::leaf_apply_cross_points(
                        kl, *ctx.x_rows, *ctx.x_cols, out, cached_ls[c.leaf_idx], true
                    ),
                    ctx.err
                );
            }
            fill_region(out, T{0});
            return true;
        }

        /// @brief Recursive body of `eval_term_square_block` with minimal per-level stack frame size.
        /// @param[in] term Compiled AST node to evaluate.
        /// @param[out] out Destination `n x cols_cur` block view.
        /// @param[in,out] scratch Leaf scratch view of shape `n x cols_cur`.
        /// @param[in] level_idx Current recursion depth into `ctx.nested`.
        /// @param[in] ctx Invariant square column-block evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_term_square_block_rec(
            const Term& term,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            std::size_t level_idx,
            const SquareBlockEvalCtx& ctx
        ) const
        {
            return eval_tree_buf<MatrixMut<T>>(
                term, out, scratch, level_idx, ctx.nested, ctx.err, out.rows(), out.cols(),
                [this, &ctx](const Term& t, MatrixMut<T> dst, std::size_t lvl)
                { return eval_square_block_leaf_step(t, dst, lvl, ctx); }
            );
        }

        /// @brief Evaluates lower-triangle square columns `[col_begin, col_end)` over `[col_begin, n)` into @p out.
        /// @param[in] term Compiled root AST node.
        /// @param[in] store Pre-validated square supplied-distance store.
        /// @param[in] x Optional coordinate matrix `(n, d)`.
        /// @param[in] col_begin Inclusive starting row and column index.
        /// @param[in] col_end Exclusive ending column index.
        /// @param[out] out Destination `(n - col_begin) x (col_end - col_begin)` panel view.
        /// @param[in,out] scratch Non-aliasing scratch view of matching shape.
        /// @param[in,out] nested Pre-allocated intermediate buffer pool.
        /// @param[in,out] dist_block Grow-only squared-distance block scratch vector.
        /// @return Empty expected on success, or `GprError` on failure.
        [[nodiscard]] std::expected<void, GprError> eval_term_square_block(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::vector<T>& dist_block
        ) const
        {
            const std::size_t n = store.rows();
            const std::size_t rows_cur = n - col_begin;
            const std::size_t cols_cur = col_end - col_begin;
            std::optional<MatrixRef<T>> x_rows_ref;
            std::optional<MatrixRef<T>> x_cols_ref;
            if (x.has_value())
            {
                const std::size_t d = x->cols();
                x_rows_ref = MatrixRef<T>(&(*x)(col_begin, 0U), rows_cur, d, x->col_stride());
                x_cols_ref = MatrixRef<T>(&(*x)(col_begin, 0U), cols_cur, d, x->col_stride());
            }
            std::optional<GprError> err;
            const SquareBlockEvalCtx ctx{
                .store = store,
                .x_rows = x_rows_ref,
                .x_cols = x_cols_ref,
                .col_begin = col_begin,
                .rows_cur = rows_cur,
                .cols_cur = cols_cur,
                .nested = nested,
                .dist_block = dist_block,
                .err = err,
            };
            if (!eval_term_square_block_rec(term, out, scratch, 0U, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief Evaluates one distance-kernel diagonal leaf out-of-line so recursive frames stay minimal.
        /// @param[in] term Leaf AST node.
        /// @param[in] x Optional coordinate matrix.
        /// @param[out] out Output diagonal span.
        /// @param[out] err Populated with the error on failure.
        /// @return True on success, false after writing @p err.
        [[nodiscard]] CXXGPR_NOINLINE bool fill_diag_leaf_step(
            const Term& term, const std::optional<MatrixRef<T>>& x, std::span<T> out, std::optional<GprError>& err
        ) const
        {
            if (std::holds_alternative<SuppliedScalarRef>(term) || std::holds_alternative<SuppliedArdRef>(term))
            {
                std::fill(out.begin(), out.end(), T{1});
                return true;
            }
            const auto& c = std::get<CoordLeafRef>(term);
            if (x.has_value())
            {
                return capture_expected(
                    detail::leaf_fill_diag(leaves[c.leaf_idx], *x, out, cached_ls[c.leaf_idx]), err
                );
            }
            if (const auto* ck = std::get_if<ConstantKernel>(&leaves[c.leaf_idx]))
            {
                std::fill(out.begin(), out.end(), static_cast<T>(ck->constant()));
                return true;
            }
            const auto& wk = std::get<WhiteKernel>(leaves[c.leaf_idx]);
            std::fill(out.begin(), out.end(), static_cast<T>(wk.variance()));
            return true;
        }

        /// @brief Invariant context for `eval_fill_diag_rec` to keep recursive stack frames minimal.
        struct FillDiagCtx
        {
            /// @brief Optional coordinate matrix for coordinate-based leaves.
            std::optional<MatrixRef<T>> x;
            /// @brief Flat scratch vector partitioned by `level_idx * out.size()`.
            std::vector<T>& scratch_vec;
            /// @brief Out-of-line error slot.
            std::optional<GprError>& err;
        };

        /// @brief Recursive body of `eval_fill_diag` with minimal per-level stack frame size.
        /// @param[in] term Compiled AST node to evaluate along the diagonal.
        /// @param[out] out Output diagonal span of length `n`.
        /// @param[in] level_idx Current recursion depth into `ctx.scratch_vec`.
        /// @param[in] ctx Invariant diagonal evaluation context.
        /// @return True on success, false after writing `ctx.err`.
        [[nodiscard]] bool eval_fill_diag_rec(
            const Term& term, std::span<T> out, std::size_t level_idx, const FillDiagCtx& ctx
        ) const
        {
            struct Ops
            {
                const Impl* self;
                const FillDiagCtx* ctx;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return is_leaf_term(t); }
                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }
                [[nodiscard]] const std::vector<Term>& children(const Term& t) const noexcept
                {
                    return is_sum(t) ? std::get<SumTerm>(t).terms : std::get<ProductTerm>(t).terms;
                }
                [[nodiscard]] bool eval_leaf(const Term& t, std::span<T> dst) const
                {
                    return self->fill_diag_leaf_step(t, ctx->x, dst, ctx->err);
                }
                [[nodiscard]] T* scratch_slice(std::size_t lvl, std::size_t n) const
                {
                    const std::size_t slice_offset = lvl * n;
                    if (ctx->scratch_vec.size() < slice_offset + n)
                    {
                        ctx->scratch_vec.resize(slice_offset + n);
                    }
                    return ctx->scratch_vec.data() + slice_offset;
                }
                [[nodiscard]] bool fail_empty() const noexcept { return fail_empty_composite(ctx->err); }
            };
            return detail::eval_kernel_diag_tree(term, out, level_idx, Ops{this, &ctx});
        }

        /// @brief Recursively evaluates the diagonal $k(x_i, x_i)$ of compiled term @p term into @p out.
        /// @param[in] term Compiled AST node.
        /// @param[in] n Number of diagonal entries.
        /// @param[in] x Optional coordinate matrix for coordinate-based leaves.
        /// @param[out] out Output diagonal span of length @p n.
        /// @param[in,out] scratch_vec Flat scratch vector partitioned by @p level_idx * @p out.size().
        /// @param[in] level_idx Current recursion depth into @p scratch_vec.
        /// @return Empty expected value on success, or a structured @c GprError on evaluation failure.
        [[nodiscard]] std::expected<void, GprError> eval_fill_diag(
            const Term& term,
            std::size_t /*n*/,
            std::optional<MatrixRef<T>> x,
            std::span<T> out,
            std::vector<T>& scratch_vec,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const FillDiagCtx ctx{
                .x = x,
                .scratch_vec = scratch_vec,
                .err = err,
            };
            if (!eval_fill_diag_rec(term, out, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

    /// @brief Internal helper aggregating validation, tidy repair, and packed allocation for @c CheckedDistanceStore.
    /// @details Enforces slot correspondence, finiteness, strict or @c tidy_rel_tol_-bounded non-negativity and
    /// symmetry, overflow-checked scalar narrowing to @c T, and cache-friendly packing.
    };



    template <KernelScalarConcept T>
    std::size_t DistanceStoreBuilder::kernel_num_scalar_slots(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->num_scalar_slots;
    }

    template <KernelScalarConcept T>
    std::size_t DistanceStoreBuilder::kernel_num_ard_slots(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->num_ard_slots;
    }

    /// @brief Checks the column count of a point matrix against the coordinate leaves of @p kernel.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] cols Number of point columns.
    /// @return Empty expected, or DimensionMismatch when an ARD coordinate leaf needs another dimension.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::check_point_cols(
        const CompiledDistanceKernel<T>& kernel, std::size_t cols
    )
    {
        if (!kernel.impl_->has_coord_points)
        {
            return {};
        }
        return kernel.impl_->validate_ard_coord_dims(cols);
    }

    /// @brief Evaluates the kernel diagonal into @p out using the caller's grow-only scratch vector.
    /// @details Same contract as CompiledDistanceKernel::fill_diag(); @p scratch grows to the nested size and is
    /// reused, so repeated calls of the same or a smaller @p n allocate nothing.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] n Number of diagonal entries.
    /// @param[in] x Optional point matrix of @p n rows.
    /// @param[out] out Destination of length @p n.
    /// @param[in,out] scratch Grow-only scratch storage.
    /// @return Empty expected, or GprError.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::fill_diag_into(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t n,
        std::optional<MatrixRef<T>> x,
        std::span<T> out,
        std::vector<T>& scratch
    )
    {
        if (n == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto cnt = require_count(out.size(), n, "out"); !cnt.has_value())
        {
            return cnt;
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, n); !vp.has_value())
        {
            return vp;
        }
        const auto needed = checked_mul(kernel.impl_->nested_depth + 1U, n);
        if (!needed.has_value())
        {
            return std::unexpected(needed.error());
        }
        if (scratch.size() < *needed)
        {
            scratch.resize(*needed);
        }
        return kernel.impl_->eval_fill_diag(kernel.impl_->root, n, x, out, scratch, 0);
    }

    /// @brief Returns the number of flattened kernel leaves in @p kernel.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @return Flattened leaf count.
    template <KernelScalarConcept T>
    [[nodiscard]] std::size_t DistanceStoreBuilder::num_leaves(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->leaves.size();
    }

    /// @brief Returns the number of ARD kernel leaves in @p kernel.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @return Count of ARD kernel leaves.
    template <KernelScalarConcept T>
    [[nodiscard]] std::size_t DistanceStoreBuilder::ard_leaf_count(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->ard_leaf_count;
    }

    /// @brief Returns per-leaf ARD dimension counts (`0` for non-ARD leaves).
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @return Span of per-leaf ARD coordinate/slot counts indexed by leaf index.
    template <KernelScalarConcept T>
    [[nodiscard]] std::span<const std::size_t> DistanceStoreBuilder::ard_dims_per_leaf(
        const CompiledDistanceKernel<T>& kernel
    ) noexcept
    {
        return kernel.impl_->leaf_dims;
    }

    /// @brief Maps global hyperparameter index @p param_idx to its owning leaf index.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @param[in] param_idx Zero-based global hyperparameter index.
    /// @return Zero-based owning leaf index, or index-out-of-range error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<std::size_t, GprError> DistanceStoreBuilder::leaf_index_for_param(
        const CompiledDistanceKernel<T>& kernel, std::size_t param_idx
    )
    {
        if (param_idx >= kernel.impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return kernel.impl_->bindings[param_idx].leaf_id;
    }

    /// @brief Evaluates lower-triangle square training Gram columns `[col_begin, col_end)` over `[col_begin, n)`
    /// into @p out.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @param[in] store Pre-validated square supplied-distance store.
    /// @param[in] x Optional training coordinates `(n, d)` for `WithPoints` leaves.
    /// @param[in] col_begin Inclusive starting row and column index in `[0, store.rows())`.
    /// @param[in] col_end Exclusive ending column index in `(col_begin, store.rows()]`.
    /// @param[out] out Destination `(n - col_begin) x (col_end - col_begin)` panel view.
    /// @param[in,out] scratch Non-aliasing `(n - col_begin) x (col_end - col_begin)` scratch view.
    /// @param[in,out] nested Pre-allocated intermediate buffer pool.
    /// @param[in,out] dist_block Grow-only squared-distance block scratch vector.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_square_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested,
        std::vector<T>& dist_block
    )
    {
        if (!store.impl_ || store.rows() == 0U || store.cols() == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (store.impl_->kernel_slots != kernel.impl_->slots)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (!store.impl_->square)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("expected square training distance store")
            );
        }
        if (col_begin >= col_end || col_end > store.rows())
        {
            return std::unexpected(GprError::index_out_of_range("square column block range out of bounds"));
        }
        const std::size_t rows_cur = store.rows() - col_begin;
        const std::size_t cols_cur = col_end - col_begin;
        if (out.rows() != rows_cur || out.cols() != cols_cur)
        {
            return std::unexpected(GprError::length_mismatch("output block shape mismatch"));
        }
        if (auto sc = require_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return kernel.impl_->eval_term_square_block(
            kernel.impl_->root, store, x, col_begin, col_end, out, scratch, nested, dist_block
        );
    }

    /// @brief Evaluates one kernel leaf in RFP storage with optional incremental ARD s^2 caching.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] kernel Compiled distance kernel owning the leaf.
    /// @param[in] leaf_idx Leaf index within @p kernel.
    /// @param[in] store Pre-validated square CheckedDistanceStore.
    /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in,out] nested Caller-owned nested scratch buffers.
    /// @param[in,out] ard_s2_cache Cached ARD scaled squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscale vector associated with @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Incremental delta step counter.
    /// @param[in] commit_s2 Whether to commit updated baseline s^2 and lengthscales in place.
    /// @return Empty expected value on success, or GprError on invalid index or evaluation failure.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_leaf_incremental_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    )
    {
        if (leaf_idx >= kernel.impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto vs = kernel.impl_->validate_store_rfp(store, out.order()); !vs.has_value())
        {
            return vs;
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return kernel.impl_->eval_leaf_incremental_rfp(
            leaf_idx, store, x, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief Commits or rebuilds the ARD s^2 RFP baseline for one leaf after an accepted parameter step.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] kernel Compiled distance kernel owning the leaf.
    /// @param[in] leaf_idx Leaf index within @p kernel.
    /// @param[in] store Pre-validated square CheckedDistanceStore.
    /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
    /// @param[in,out] ard_s2_cache Cached ARD scaled squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscale vector associated with @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Incremental delta step counter.
    /// @return Empty expected value on success, or GprError on invalid index or input mismatch.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::commit_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    )
    {
        if (leaf_idx >= kernel.impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (store.rows() == 0U || store.cols() == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return kernel.impl_->commit_leaf_ard_s2_rfp_impl(
            leaf_idx, store, x, ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief Combines pre-evaluated leaf Gram matrices in RFP storage into the composite kernel matrix.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] kernel Compiled distance kernel defining the composition expression.
    /// @param[in] leaf_grams Span of pre-evaluated RFP leaf Gram views matching leaf order.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in,out] scratch Non-aliasing temporary RFP buffer matching @p out order.
    /// @param[in,out] nested Caller-owned nested RFP buffer pool.
    /// @return Empty expected value on success, or GprError on shape mismatch or workspace error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::combine_from_leaf_grams_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::span<const RfpRef<T>> leaf_grams,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        if (out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (leaf_grams.size() != kernel.impl_->leaves.size())
        {
            return std::unexpected(GprError::length_mismatch("leaf gram combine shape mismatch"));
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        for (const auto& g : leaf_grams)
        {
            if (g.order() != out.order() || g.data() == nullptr)
            {
                return std::unexpected(GprError::length_mismatch("leaf gram order mismatch"));
            }
        }
        std::optional<GprError> err;
        if (!kernel.impl_->eval_combine_term_rfp_rec(kernel.impl_->root, leaf_grams, out, scratch, nested, 0U, err))
        {
            return std::unexpected(
                err.has_value() ? std::move(*err)
                                : GprError::unsupported_kernel_operation("leaf gram combine failed")
            );
        }
        return {};
    }


    /// @brief Evaluates columns `[col_begin, col_end)` of a rectangular cross Gram matrix into @p out.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled distance kernel.
    /// @param[in] store Pre-validated rectangular cross store.
    /// @param[in] x1 Optional training coordinate matrix `n x d`.
    /// @param[in] x2_block Optional query coordinate block `(col_end - col_begin) x d`.
    /// @param[in] col_begin Inclusive starting column index in `[0, store.cols())`.
    /// @param[in] col_end Exclusive ending column index in `(col_begin, store.cols()]`.
    /// @param[out] out Destination `n x (col_end - col_begin)` block view.
    /// @param[in,out] scratch Non-aliasing `n x (col_end - col_begin)` scratch view.
    /// @param[in,out] nested Pre-allocated intermediate buffer pool.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_cross_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        if (!store.impl_ || store.rows() == 0U || store.cols() == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (store.impl_->kernel_slots != kernel.impl_->slots)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (store.impl_->square)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("expected rectangular cross distance store")
            );
        }
        if (col_begin >= col_end || col_end > store.cols())
        {
            return std::unexpected(GprError::index_out_of_range("cross column block range out of bounds"));
        }
        const std::size_t cols_cur = col_end - col_begin;
        if (out.rows() != store.rows() || out.cols() != cols_cur)
        {
            return std::unexpected(GprError::length_mismatch("output block shape mismatch"));
        }
        if (auto sc = require_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vp1 = kernel.impl_->validate_optional_points(x1, store.rows()); !vp1.has_value())
        {
            return vp1;
        }
        if (auto vp2 = kernel.impl_->validate_optional_points(x2_block, cols_cur); !vp2.has_value())
        {
            return vp2;
        }
        if (x1.has_value() && x2_block.has_value() && x1->cols() != x2_block->cols())
        {
            return std::unexpected(GprError::dimension_mismatch(x2_block->cols(), x1->cols()));
        }
        return kernel.impl_->eval_term_cross_block(
            kernel.impl_->root, store, x1, x2_block, col_begin, col_end, out, scratch, nested, 0U
        );
    }

// --- CompiledDistanceKernel<T> ---

/// @brief Constructs a @c CompiledDistanceKernel from its compiled PIMPL state.
/// @tparam T Scalar evaluation type (@c double or @c float).


    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>::CompiledDistanceKernel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief Destroys the @c CompiledDistanceKernel instance.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    template <KernelScalarConcept T> CompiledDistanceKernel<T>::~CompiledDistanceKernel() = default;

    /// @brief Move-constructs a `CompiledDistanceKernel<T>`.
    /// @details Transfers ownership of the internal `Impl` pointer without copying leaves or slot descriptors.
    /// Defined out-of-line where `CompiledDistanceKernel<T>::Impl` is complete so the defaulted move can
    /// destroy and relocate the owning pointer.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Source compiled distance kernel moved from.
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>::CompiledDistanceKernel(CompiledDistanceKernel&& other) noexcept = default;

    /// @brief Move-assigns a `CompiledDistanceKernel<T>`.
    /// @details Transfers ownership of the internal `Impl` pointer; defined out-of-line where
    /// `CompiledDistanceKernel<T>::Impl` is complete.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] other Source compiled distance kernel moved from.
    /// @return Reference to `*this`.
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>& CompiledDistanceKernel<T>::operator=(CompiledDistanceKernel&& other) noexcept = default;

    /// @brief Deep-copies a @c CompiledDistanceKernel by cloning its compiled PIMPL state.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] other Compiled kernel instance to copy.
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>::CompiledDistanceKernel(const CompiledDistanceKernel& other) :
        impl_(std::make_unique<Impl>(*other.impl_))
    {
    }

    /// @brief Assigns this compiled kernel by deep-copying @p other's PIMPL state.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] other Compiled kernel instance to copy from.
    /// @return Reference to @c *this.
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>& CompiledDistanceKernel<T>::operator=(const CompiledDistanceKernel& other)
    {
        if (this != &other)
        {
            impl_ = std::make_unique<Impl>(*other.impl_);
        }
        return *this;
    }

    /// @brief Compiles this symbolic distance-kernel expression into flattened evaluation IR.
    /// @details Collects slot descriptors, assigns contiguous leaf hyperparameter bindings via pre-order traversal,
    /// computes required nested scratch depth, and caches ARD lengthscale vectors.
    /// @tparam Mode Distance mode tag (@c DistanceOnly or @c WithPoints).
    /// @tparam T Target scalar evaluation precision (@c double or @c float).
    /// @return Immutable-topology @c CompiledDistanceKernel ready for workspace-reusing evaluation.
    template <DistanceModeConcept Mode>
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T> DistanceKernel<Mode>::compile() const
    {
        auto impl = std::make_unique<typename CompiledDistanceKernel<T>::Impl>();
        impl->slots = slots();
        impl->num_scalar_slots = num_scalar_slots();
        impl->num_ard_slots = num_ard_slots();
        std::size_t next_param = 0;
        impl->root = CompiledDistanceKernel<T>::Impl::template compile_node<Mode>(*root_, *impl, next_param);
        impl->nested_depth = CompiledDistanceKernel<T>::Impl::compute_nested_depth(impl->root);
        impl->refresh_cached_ls();
        impl->build_leaf_metadata();
        return CompiledDistanceKernel<T>(std::move(impl));
    }

    /// @brief Returns the total number of flattened hyperparameters across all kernel leaves.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @return Total hyperparameter count.
    template <KernelScalarConcept T> std::size_t CompiledDistanceKernel<T>::num_params() const noexcept
    {
        return impl_->bindings.size();
    }

    /// @brief Returns the number of flattened leaf kernels in this compiled expression.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @return Total leaf count.
    template <KernelScalarConcept T> std::size_t CompiledDistanceKernel<T>::num_leaves() const noexcept
    {
        return impl_->leaves.size();
    }

    /// @brief Reports whether evaluation requires non-null point coordinate matrices.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @return @c true when coordinate-dependent leaves are present (excluding @c Constant and @c White).
    template <KernelScalarConcept T> bool CompiledDistanceKernel<T>::requires_points() const noexcept
    {
        return impl_->has_coord_points;
    }

    /// @brief Returns the minimum @c NestedBuffers depth needed for allocation-free evaluation.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @return Required nested scratch matrix count.
    template <KernelScalarConcept T> std::size_t CompiledDistanceKernel<T>::nested_depth() const noexcept
    {
        return impl_->nested_depth;
    }

    /// @brief Allocates a reusable @c NestedBuffers scratch pool sized for matrices up to @p rows by @p cols.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] rows Maximum row capacity needed per scratch buffer.
    /// @param[in] cols Maximum column capacity needed per scratch buffer.
    /// @return Pre-sized @c NestedBuffers workspace matching @c nested_depth().
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledDistanceKernel<T>::make_nested_buffers(std::size_t rows, std::size_t cols) const
    {
        return NestedBuffers<T>(impl_->nested_depth, rows, cols);
    }

    /// @brief Allocates nested RFP (and dense Custom fallback if needed) scratch buffers for order @p order.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] order Square Gram matrix order n.
    /// @return Sized @c NestedBuffers<T> instance ready for RFP @c apply calls.
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledDistanceKernel<T>::make_rfp_nested_buffers(std::size_t order) const
    {
        NestedBuffers<T> nested;
        nested.resize_rfp(impl_->nested_depth, order);
        return nested;
    }

    /// @brief Copies all flattened leaf hyperparameters in @c parameter_bindings() order into @p out.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[out] out Destination span of length equal to @c num_params().
    /// @return Empty expected value on success, or @c GprError on length mismatch.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return cnt;
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_get_params(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief Atomically validates and updates all leaf hyperparameters from @p params.
    /// @details Applies updates to a temporary leaf vector before committing so invalid values leave @c *this
    /// unchanged, then refreshes cached ARD lengthscales.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] params Input parameter span of length equal to @c num_params().
    /// @return Empty expected value on success, or @c GprError on length mismatch or out-of-domain parameters.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::set_params(std::span<const double> params)
    {
        if (auto res = detail::set_leaves_params_atomic(impl_->leaves, params, impl_->bindings.size());
            !res.has_value())
        {
            return res;
        }
        impl_->refresh_cached_ls();
        return {};
    }

    /// @brief Writes per-parameter optimization interval bounds in @c parameter_bindings() order into @p out.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[out] out Destination span of @c Interval bounds of length @c num_params().
    /// @return Empty expected value on success, or @c GprError on span length mismatch.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return cnt;
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_bounds_into(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief Returns metadata binding each global hyperparameter index to its leaf and local index.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @return Const reference to the ordered parameter binding vector.
    template <KernelScalarConcept T>
    const std::vector<ParameterBinding>& CompiledDistanceKernel<T>::parameter_bindings() const noexcept
    {
        return impl_->bindings;
    }

    /// @brief Returns the supplied-distance slot descriptors required by this compiled kernel.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @return Const reference to the kernel's slot descriptors.
    template <KernelScalarConcept T>
    const std::vector<SlotDescriptor>& CompiledDistanceKernel<T>::slots() const noexcept
    {
        return impl_->slots;
    }

    /// @brief Validates and packs square training distance matrices in @p source into a @c CheckedDistanceStore.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] source Unchecked supplied-distance matrices matching this kernel's slots.
    /// @return Validated square @c CheckedDistanceStore on success, or @c GprError on validation failure.
    template <KernelScalarConcept T>
    std::expected<CheckedDistanceStore<T>, GprError> CompiledDistanceKernel<T>::prepare_square(
        const DistanceSource& source
    ) const
    {
        return DistanceStoreBuilder::build<T>(*this, source, true);
    }

    /// @brief Validates and copies rectangular cross distance matrices in @p source into a @c CheckedDistanceStore.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] source Unchecked cross supplied-distance matrices matching this kernel's slots.
    /// @return Validated rectangular @c CheckedDistanceStore on success, or @c GprError on validation failure.
    template <KernelScalarConcept T>
    std::expected<CheckedDistanceStore<T>, GprError> CompiledDistanceKernel<T>::prepare_cross(
        const DistanceSource& source
    ) const
    {
        return DistanceStoreBuilder::build<T>(*this, source, false);
    }

    /// @brief Evaluates the square symmetric kernel matrix in RFP storage using caller-supplied workspace buffers.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] store Pre-validated square @c CheckedDistanceStore matching this kernel's slots.
    /// @param[in] x Optional coordinate matrix of row count matching @c store.rows().
    /// @param[out] out Destination square RFP buffer receiving symmetric kernel entries.
    /// @param[in,out] scratch Non-aliasing temporary RFP buffer matching @p out order.
    /// @param[in,out] nested Caller-owned nested scratch buffer pool.
    /// @return Empty expected value on success, or @c GprError on validation or workspace mismatch.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply(
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto vs = impl_->validate_store_rfp(store, out.order()); !vs.has_value())
        {
            return vs;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vp = impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return impl_->eval_term_square_rfp(impl_->root, store, x, out, scratch, nested);
    }

    /// @brief Evaluates the square symmetric kernel matrix in RFP storage using a temporary nested workspace.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] store Pre-validated square @c CheckedDistanceStore matching this kernel's slots.
    /// @param[in] x Optional coordinate matrix of row count matching @c store.rows().
    /// @param[out] out Destination square RFP buffer receiving symmetric kernel entries.
    /// @param[in,out] scratch Non-aliasing temporary RFP buffer matching @p out order.
    /// @return Empty expected value on success, or @c GprError on validation mismatch.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply(
        const CheckedDistanceStore<T>& store, std::optional<MatrixRef<T>> x, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply(store, x, out, scratch, nested);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix using caller-supplied workspace buffers.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] store Pre-validated rectangular cross @c CheckedDistanceStore matching this kernel's slots.
    /// @param[in] x1 Optional left coordinate matrix of row count @c store.rows().
    /// @param[in] x2 Optional right coordinate matrix of row count @c store.cols().
    /// @param[out] out Output @c store.rows() x @c store.cols() matrix view receiving kernel entries.
    /// @param[in,out] scratch Non-aliasing temporary matrix matching @p out shape.
    /// @param[in,out] nested Caller-owned nested evaluation scratch pool.
    /// @return Empty expected value on success, or @c GprError on dimension, shape, or workspace mismatch.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply_cross(
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vs = impl_->validate_store(store, false, out.as_ref()); !vs.has_value())
        {
            return vs;
        }
        if (auto vp1 = impl_->validate_optional_points(x1, store.rows()); !vp1.has_value())
        {
            return vp1;
        }
        if (auto vp2 = impl_->validate_optional_points(x2, store.cols()); !vp2.has_value())
        {
            return vp2;
        }
        if (x1.has_value() && x2.has_value() && x1->cols() != x2->cols())
        {
            return std::unexpected(GprError::dimension_mismatch(x2->cols(), x1->cols()));
        }
        return impl_->eval_term_cross(impl_->root, store, x1, x2, out, scratch, nested, 0);
    }

    /// @brief Evaluates the rectangular cross-covariance matrix using an internally allocated @c NestedBuffers pool.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] store Pre-validated rectangular cross @c CheckedDistanceStore matching this kernel's slots.
    /// @param[in] x1 Optional left coordinate matrix of row count @c store.rows().
    /// @param[in] x2 Optional right coordinate matrix of row count @c store.cols().
    /// @param[out] out Output @c store.rows() x @c store.cols() matrix view receiving kernel entries.
    /// @param[in,out] scratch Non-aliasing temporary matrix matching @p out shape.
    /// @return Empty expected value on success, or @c GprError on validation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply_cross(
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2,
        MatrixMut<T> out,
        MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross(store, x1, x2, out, scratch, nested);
    }

    /// @brief Evaluates the kernel diagonal vector $\mathrm{diag}(K(X, X))$ for @p n points.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] n Number of diagonal entries to compute (must be non-zero).
    /// @param[in] x Optional point coordinate matrix of @p n rows when coordinate leaves require it.
    /// @param[out] out Destination span of length @p n receiving self-kernel variances.
    /// @return Empty expected value on success, or @c GprError on empty input, shape mismatch, or missing points.
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::fill_diag(
        std::size_t n, std::optional<MatrixRef<T>> x, std::span<T> out
    ) const
    {
        std::vector<T> scratch_vec;
        return DistanceStoreBuilder::fill_diag_into(*this, n, x, out, scratch_vec);
    }



    /// @return Empty expected, or DimensionMismatch.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::check_distance_point_cols(
        const CompiledDistanceKernel<T>& kernel, std::size_t cols
    )
    {
        return DistanceStoreBuilder::check_point_cols(kernel, cols);
    }

    /// @brief Validates table values into a reusable store; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled kernel.
    /// @param[in] source Supply to validate.
    /// @param[in] shape Shape from the structure check.
    /// @param[in] is_square True for a square store.


    /// @return Empty expected, or GprError.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::fill_distance_diag(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t n,
        std::optional<MatrixRef<T>> x,
        std::span<T> out,
        std::vector<T>& scratch
    )
    {
        return DistanceStoreBuilder::fill_diag_into(kernel, n, x, out, scratch);
    }

    /// @brief Returns compiled leaf count; see distance_store.hpp.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @return Number of flattened leaves in `kernel`.
    template <KernelScalarConcept T>
    std::size_t detail::distance_num_leaves(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return DistanceStoreBuilder::num_leaves(kernel);
    }

    /// @brief Returns compiled ARD leaf count; see distance_store.hpp.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @return Number of ARD leaves in `kernel`.
    template <KernelScalarConcept T>
    std::size_t detail::distance_ard_leaf_count(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return DistanceStoreBuilder::ard_leaf_count(kernel);
    }

    /// @brief Returns per-leaf ARD dim counts; see distance_store.hpp.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @return Per-leaf ARD dimension counts (`0` for non-ARD leaves).
    template <KernelScalarConcept T>
    std::span<const std::size_t> detail::distance_ard_dims_per_leaf(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return DistanceStoreBuilder::ard_dims_per_leaf(kernel);
    }

    /// @brief Maps global hyperparameter index to owning leaf index; see distance_store.hpp.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @param[in] param_idx Zero-based global hyperparameter index.
    /// @return Zero-based owning leaf index, or index-out-of-range error.
    template <KernelScalarConcept T>
    std::expected<std::size_t, GprError> detail::distance_leaf_index_for_param(
        const CompiledDistanceKernel<T>& kernel, std::size_t param_idx
    )
    {
        return DistanceStoreBuilder::leaf_index_for_param(kernel, param_idx);
    }

    /// @brief Evaluates lower-triangle square Gram columns `[col_begin, col_end)` over `[col_begin, n)`; see
    /// distance_store.hpp.
    /// @tparam T Storage floating-point scalar type.
    /// @param[in] kernel Compiled distance kernel tree.
    /// @param[in] store Pre-validated square supplied-distance store.
    /// @param[in] x Optional training coordinates `(n, d)` for `WithPoints` leaves.
    /// @param[in] col_begin Inclusive starting row and column index in `[0, store.rows())`.
    /// @param[in] col_end Exclusive ending column index in `(col_begin, store.rows()]`.
    /// @param[out] out Destination `(n - col_begin) x (col_end - col_begin)` panel view.
    /// @param[in,out] scratch Non-aliasing `(n - col_begin) x (col_end - col_begin)` scratch view.
    /// @param[in,out] nested Pre-allocated intermediate buffer pool.
    /// @param[in,out] dist_block Grow-only squared-distance block scratch vector.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_apply_square_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested,
        std::vector<T>& dist_block
    )
    {
        return DistanceStoreBuilder::apply_square_col_block(
            kernel, store, x, col_begin, col_end, out, scratch, nested, dist_block
        );
    }

    /// @brief Evaluates columns `[col_begin, col_end)` of a rectangular cross Gram matrix; see distance_store.hpp.
    /// @tparam T Storage scalar type.
    /// @param[in] kernel Compiled distance kernel.
    /// @param[in] store Pre-validated rectangular cross store.
    /// @param[in] x1 Optional training coordinates `n x d`.
    /// @param[in] x2_block Optional query coordinate slice `(col_end - col_begin) x d`.
    /// @param[in] col_begin Inclusive starting column index in `[0, store.cols())`.
    /// @param[in] col_end Exclusive ending column index in `(col_begin, store.cols()]`.
    /// @param[out] out Destination `n x (col_end - col_begin)` block view.
    /// @param[in,out] scratch Non-aliasing `n x (col_end - col_begin)` scratch view.
    /// @param[in,out] nested Pre-allocated intermediate buffer pool.
    /// @return Empty expected on success, or validation/workspace/evaluation error.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_apply_cross_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        return DistanceStoreBuilder::apply_cross_col_block(
            kernel, store, x1, x2_block, col_begin, col_end, out, scratch, nested
        );
    }


    template CompiledDistanceKernel<double> DistanceKernel<DistanceOnly>::compile<double>() const;
    template CompiledDistanceKernel<float> DistanceKernel<DistanceOnly>::compile<float>() const;
    template CompiledDistanceKernel<double> DistanceKernel<WithPoints>::compile<double>() const;
    template CompiledDistanceKernel<float> DistanceKernel<WithPoints>::compile<float>() const;
    template class CompiledDistanceKernel<double>;
    template class CompiledDistanceKernel<float>;
    template std::size_t DistanceStoreBuilder::kernel_num_scalar_slots<double>(
        const CompiledDistanceKernel<double>&
    ) noexcept;
    template std::size_t DistanceStoreBuilder::kernel_num_scalar_slots<float>(
        const CompiledDistanceKernel<float>&
    ) noexcept;
    template std::size_t DistanceStoreBuilder::kernel_num_ard_slots<double>(
        const CompiledDistanceKernel<double>&
    ) noexcept;
    template std::size_t DistanceStoreBuilder::kernel_num_ard_slots<float>(
        const CompiledDistanceKernel<float>&
    ) noexcept;
    template std::expected<void, GprError> detail::check_distance_point_cols<double>(
        const CompiledDistanceKernel<double>&, std::size_t
    );
    template std::expected<void, GprError> detail::check_distance_point_cols<float>(
        const CompiledDistanceKernel<float>&, std::size_t
    );
    template std::expected<void, GprError> detail::fill_distance_diag<double>(
        const CompiledDistanceKernel<double>&,
        std::size_t,
        std::optional<MatrixRef<double>>,
        std::span<double>,
        std::vector<double>&
    );
    template std::expected<void, GprError> detail::fill_distance_diag<float>(
        const CompiledDistanceKernel<float>&,
        std::size_t,
        std::optional<MatrixRef<float>>,
        std::span<float>,
        std::vector<float>&
    );
    template std::size_t detail::distance_num_leaves<double>(const CompiledDistanceKernel<double>&) noexcept;
    template std::size_t detail::distance_num_leaves<float>(const CompiledDistanceKernel<float>&) noexcept;
    template std::size_t detail::distance_ard_leaf_count<float>(const CompiledDistanceKernel<float>&) noexcept;
    template std::span<const std::size_t> detail::distance_ard_dims_per_leaf<float>(
        const CompiledDistanceKernel<float>&
    ) noexcept;
    template std::expected<std::size_t, GprError> detail::distance_leaf_index_for_param<float>(
        const CompiledDistanceKernel<float>&, std::size_t
    );
    template std::expected<void, GprError> detail::distance_apply_square_col_block<double>(
        const CompiledDistanceKernel<double>&,
        const CheckedDistanceStore<double>&,
        std::optional<MatrixRef<double>>,
        std::size_t,
        std::size_t,
        MatrixMut<double>,
        MatrixMut<double>,
        NestedBuffers<double>&,
        std::vector<double>&
    );
    template std::expected<void, GprError> detail::distance_apply_square_col_block<float>(
        const CompiledDistanceKernel<float>&,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        std::size_t,
        std::size_t,
        MatrixMut<float>,
        MatrixMut<float>,
        NestedBuffers<float>&,
        std::vector<float>&
    );
    template std::expected<void, GprError> detail::distance_apply_cross_col_block<double>(
        const CompiledDistanceKernel<double>&,
        const CheckedDistanceStore<double>&,
        std::optional<MatrixRef<double>>,
        std::optional<MatrixRef<double>>,
        std::size_t,
        std::size_t,
        MatrixMut<double>,
        MatrixMut<double>,
        NestedBuffers<double>&
    );
    template std::expected<void, GprError> detail::distance_apply_cross_col_block<float>(
        const CompiledDistanceKernel<float>&,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        std::optional<MatrixRef<float>>,
        std::size_t,
        std::size_t,
        MatrixMut<float>,
        MatrixMut<float>,
        NestedBuffers<float>&
    );

    /// @brief Evaluates one leaf of a distance kernel in RFP storage with incremental ARD s^2 reuse.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] kernel Compiled distance kernel owning the leaf.
    /// @param[in] leaf_idx Target leaf index.
    /// @param[in] store Pre-validated square @c CheckedDistanceStore.
    /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in,out] nested Caller-owned nested scratch buffers.
    /// @param[in,out] ard_s2_cache Cached ARD scaled squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscales associated with @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Incremental update step counter.
    /// @param[in] commit_s2 If true, commits updated s^2 cache and lengthscales.
    /// @return Empty expected value on success, or @c GprError on validation or evaluation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_apply_leaf_incremental(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    )
    {
        return DistanceStoreBuilder::apply_leaf_incremental_rfp(
            kernel, leaf_idx, store, x, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief Commits or rebuilds one leaf's ARD s^2 RFP cache after an accepted optimizer step.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] kernel Compiled distance kernel owning the leaf.
    /// @param[in] leaf_idx Target leaf index.
    /// @param[in] store Pre-validated square @c CheckedDistanceStore.
    /// @param[in] x Optional coordinate matrix for coordinate-backed leaves.
    /// @param[in,out] ard_s2_cache Cached ARD scaled squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscales associated with @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Incremental update step counter.
    /// @return Empty expected value on success, or @c GprError on validation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_commit_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    )
    {
        return DistanceStoreBuilder::commit_leaf_ard_s2_rfp(
            kernel, leaf_idx, store, x, ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief Combines pre-evaluated RFP leaf Gram matrices according to a distance kernel's expression tree.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] kernel Compiled distance kernel defining the expression tree.
    /// @param[in] leaf_grams Pre-evaluated RFP leaf Gram views indexed by leaf.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in,out] scratch Non-aliasing temporary RFP buffer matching @p out order.
    /// @param[in,out] nested Caller-owned nested RFP buffer pool.
    /// @return Empty expected value on success, or @c GprError on mismatch or failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_combine_from_leaf_grams(
        const CompiledDistanceKernel<T>& kernel,
        std::span<const RfpRef<T>> leaf_grams,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        return DistanceStoreBuilder::combine_from_leaf_grams_rfp(kernel, leaf_grams, out, scratch, nested);
    }

    template std::expected<void, GprError> detail::distance_apply_leaf_incremental<float>(
        const CompiledDistanceKernel<float>&,
        std::size_t,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        RfpMut<float>,
        NestedBuffers<float>&,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&,
        bool
    );
    template std::expected<void, GprError> detail::distance_commit_leaf_ard_s2_rfp<float>(
        const CompiledDistanceKernel<float>&,
        std::size_t,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&
    );
    template std::expected<void, GprError> detail::distance_combine_from_leaf_grams<float>(
        const CompiledDistanceKernel<float>&,
        std::span<const RfpRef<float>>,
        RfpMut<float>,
        RfpMut<float>,
        NestedBuffers<float>&
    );

}  // namespace cxxgpr

