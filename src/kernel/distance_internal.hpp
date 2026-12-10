// SPDX-License-Identifier: Apache-2.0
/// @file distance_internal.hpp
/// @brief Shared internal AST node definitions, store state, and friend builder declarations for distance kernels.

#pragma once

#include "cxxgpr/kernel/distance.hpp"
#include "kernel/distance_store.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace cxxgpr
{
    namespace detail
    {
        /// @brief Computes the column-major packed lower-triangular index for symmetric entry `(row, col)`.
        [[nodiscard]] inline constexpr std::size_t packed_lower_index(
            std::size_t n, std::size_t row, std::size_t col
        ) noexcept
        {
            const std::size_t i = row >= col ? row : col;
            const std::size_t j = row >= col ? col : row;
            return (j * ((2U * n) - j + 1U) / 2U) + (i - j);
        }
    }  // namespace detail

    /// @brief Distance-kernel AST leaf bound to a `ScalarDistance` slot.
    /// @details Couples an isotropic or custom `KernelLeaf` to the `SlotId` providing its scalar squared distances.
    struct SuppliedScalarNode
    {
        /// @brief Identifier of the bound `ScalarDistance` slot.
        SlotId slot;
        /// @brief Built-in isotropic or custom kernel leaf definition.
        KernelLeaf leaf;
    };

    /// @brief Distance-kernel AST leaf bound to an `ArdDistance` slot.
    /// @details Couples an ARD `KernelLeaf` to its `SlotId` and validated feature dimensionality `dims`.
    struct SuppliedArdNode
    {
        /// @brief Identifier of the bound `ArdDistance` slot.
        SlotId slot;
        /// @brief Expected feature dimensionality of the supplied per-dimension distance blocks.
        std::size_t dims = 0;
        /// @brief ARD kernel leaf definition (`RbfArdKernel`, `MaternArdKernel`, or `RationalQuadraticArdKernel`).
        KernelLeaf leaf;
    };

    /// @brief Distance-kernel AST leaf evaluated from point coordinates (or parameter-free `Constant`/`White`).
    /// @details Appears directly in `DistanceOnly` for `ConstantKernel`/`WhiteKernel` and in `WithPoints` for any leaf
    /// promoted from `KernelSpec`.
    struct CoordLeafNode
    {
        /// @brief Kernel leaf definition.
        KernelLeaf leaf;
    };

    /// @brief Internal persistent AST node shared immutably by `DistanceKernel<Mode>`.
    /// @details Holds either a supplied scalar/ARD leaf, a coordinate leaf, or a binary `Sum`/`Product` node.
    /// @tparam Mode Distance kernel mode tag (`DistanceOnly` or `WithPoints`).
    template <DistanceModeConcept Mode> struct DistanceKernel<Mode>::InternalNode
    {
        /// @brief Binary addition node combining `lhs + rhs`.
        struct Sum
        {
            /// @brief Left-hand summand subtree.
            mutable std::shared_ptr<const InternalNode> lhs;
            /// @brief Right-hand summand subtree.
            mutable std::shared_ptr<const InternalNode> rhs;
        };

        /// @brief Binary multiplication node combining `lhs * rhs`.
        struct Product
        {
            /// @brief Left-hand factor subtree.
            mutable std::shared_ptr<const InternalNode> lhs;
            /// @brief Right-hand factor subtree.
            mutable std::shared_ptr<const InternalNode> rhs;
        };

        /// @brief Node payload variant holding a leaf or binary operator.
        std::variant<SuppliedScalarNode, SuppliedArdNode, CoordLeafNode, Sum, Product> data;
    };



    template <KernelScalarConcept T> struct CheckedDistanceStore<T>::Impl
    {
        /// @brief Ordered slot descriptors of the `CompiledDistanceKernel` that built this store.
        std::vector<SlotDescriptor> kernel_slots;
        /// @brief Row count of every stored distance block.
        std::size_t n_rows = 0;
        /// @brief Column count of every stored distance block.
        std::size_t n_cols = 0;
        /// @brief True for square training distance stores, false for rectangular cross stores.
        bool square = true;
        // Per scalar slot: packed lower triangle n*(n+1)/2 when square, or dense n_rows*n_cols when cross.
        /// @brief Packed lower-triangular (square) or dense (cross) scalar squared-distance storage indexed by `at`.
        std::vector<std::vector<T>> scalar_tables;
        // Per ARD slot (when square): packed lower triangles m * per_dim + p.
        // Per ARD slot (when cross): dims * n_rows * n_cols dense blocks.
        /// @brief Feature dimensionality stored per ARD slot indexed by ARD slot `at`.
        std::vector<std::size_t> ard_dims;
        /// @brief Packed lower-triangular (square) or dense block (cross) ARD squared-distance arrays.
        std::vector<std::vector<T>> ard_data;
    };



    /// @brief Internal friend coordinator bridging CheckedDistanceStore construction and CompiledDistanceKernel dispatch.
    /// @details Store validation/packing methods are defined in distance_store.cpp; compiled-kernel dispatch methods
    /// are defined in distance_compiled.cpp.
    struct DistanceStoreBuilder
    {
        // --- Accessors into CompiledDistanceKernel<T>::Impl (defined in distance_compiled.cpp) ---
        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t kernel_num_scalar_slots(const CompiledDistanceKernel<T>& kernel) noexcept;

        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t kernel_num_ard_slots(const CompiledDistanceKernel<T>& kernel) noexcept;

        // --- Store construction, validation, and promotion (defined in distance_store.cpp) ---
        [[nodiscard]] static std::size_t count_bindings(const DistanceSource& source, SlotId id) noexcept;

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<detail::DistanceTableShape, GprError> check_structure(
            const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> check_ard_counts(
            const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> pack_values(
            const CompiledDistanceKernel<T>& kernel,
            const DistanceSource& source,
            detail::DistanceTableShape shape,
            bool is_square,
            typename CheckedDistanceStore<T>::Impl& impl
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<CheckedDistanceStore<T>, GprError> build(
            const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<const CheckedDistanceStore<T>*, GprError> build_into(
            const CompiledDistanceKernel<T>& kernel,
            const DistanceSource& source,
            detail::DistanceTableShape shape,
            bool is_square,
            std::optional<CheckedDistanceStore<T>>& store
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<CheckedDistanceStore<T>, GprError> build_shaped(
            const CompiledDistanceKernel<T>& kernel,
            const DistanceSource& source,
            detail::DistanceTableShape shape,
            bool is_square
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<detail::DistanceTableShape, GprError> validate_store_for_kernel(
            const CompiledDistanceKernel<T>& kernel, const CheckedDistanceStore<T>& store, bool is_square
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::shared_ptr<const CheckedDistanceStore<T>> share_store(
            const CheckedDistanceStore<T>& store
        );

        [[nodiscard]] static std::expected<CheckedDistanceStore<double>, GprError> promote_to_double(
            const CompiledDistanceKernel<double>& kernel64, const CheckedDistanceStore<float>& store32
        );

        [[nodiscard]] static std::expected<const CheckedDistanceStore<double>*, GprError> promote_cross_into_double(
            const CompiledDistanceKernel<double>& kernel64,
            const CheckedDistanceStore<float>& store32,
            std::optional<CheckedDistanceStore<double>>& dst
        );

        // --- CompiledDistanceKernel dispatch (defined in distance_compiled.cpp) ---
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> check_point_cols(
            const CompiledDistanceKernel<T>& kernel, std::size_t cols
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> fill_diag_into(
            const CompiledDistanceKernel<T>& kernel,
            std::size_t n,
            std::optional<MatrixRef<T>> x,
            std::span<T> out,
            std::vector<T>& scratch
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t num_leaves(const CompiledDistanceKernel<T>& kernel) noexcept;

        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t ard_leaf_count(const CompiledDistanceKernel<T>& kernel) noexcept;

        template <KernelScalarConcept T>
        [[nodiscard]] static std::span<const std::size_t> ard_dims_per_leaf(
            const CompiledDistanceKernel<T>& kernel
        ) noexcept;

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<std::size_t, GprError> leaf_index_for_param(
            const CompiledDistanceKernel<T>& kernel, std::size_t param_idx
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> apply_square_col_block(
            const CompiledDistanceKernel<T>& kernel,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::vector<T>& col_buf
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> apply_leaf_incremental_rfp(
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
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> commit_leaf_ard_s2_rfp(
            const CompiledDistanceKernel<T>& kernel,
            std::size_t leaf_idx,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> combine_from_leaf_grams_rfp(
            const CompiledDistanceKernel<T>& kernel,
            std::span<const RfpRef<T>> leaf_grams,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested
        );

        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> apply_cross_col_block(
            const CompiledDistanceKernel<T>& kernel,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2_block,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested
        );
    };

}  // namespace cxxgpr
