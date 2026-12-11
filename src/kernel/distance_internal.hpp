// SPDX-License-Identifier: Apache-2.0
/// @file distance_internal.hpp
/// @brief 距離カーネル用の共有内部 AST ノード定義、ストア状態、およびフレンドビルダー宣言。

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
        /// @brief 対称要素 `(row, col)` に対する列優先パック下三角インデックスを計算する。
        [[nodiscard]] inline constexpr std::size_t packed_lower_index(
            std::size_t n, std::size_t row, std::size_t col
        ) noexcept
        {
            const std::size_t i = row >= col ? row : col;
            const std::size_t j = row >= col ? col : row;
            return (j * ((2U * n) - j + 1U) / 2U) + (i - j);
        }

        /// @brief resize() 時の不要なシングルスレッドゼロ初期化を省くデフォルト初期化アロケータ。
        template <typename T>
        struct DefaultInitAllocator : std::allocator<T>
        {
            using std::allocator<T>::allocator;
            template <typename U>
            struct rebind
            {
                using other = DefaultInitAllocator<U>;
            };
            template <typename U>
            void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>)
            {
                ::new (static_cast<void*>(ptr)) U;
            }
            template <typename U, typename... Args>
            void construct(U* ptr, Args&&... args)
            {
                ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
            }
        };

        template <typename T>
        using UninitVector = std::vector<T, DefaultInitAllocator<T>>;
    }  // namespace detail

    /// @brief `ScalarDistance` スロットに束縛された距離カーネル AST リーフ。
    /// @details 等方性またはカスタムの `KernelLeaf` を、スカラー二乗距離を提供する `SlotId` に紐付ける。
    struct SuppliedScalarNode
    {
        /// @brief 束縛された `ScalarDistance` スロットの識別子。
        SlotId slot;
        /// @brief 組み込み等方性またはカスタムのカーネルリーフ定義。
        KernelLeaf leaf;
    };

    /// @brief `ArdDistance` スロットに束縛された距離カーネル AST リーフ。
    /// @details ARD `KernelLeaf` をその `SlotId` および検証済み特徴次元数 `dims` に紐付ける。
    struct SuppliedArdNode
    {
        /// @brief 束縛された `ArdDistance` スロットの識別子。
        SlotId slot;
        /// @brief 提供される次元ごとの距離ブロックに期待される特徴次元数。
        std::size_t dims = 0;
        /// @brief ARD カーネルリーフ定義（`RbfArdKernel`、`MaternArdKernel`、または `RationalQuadraticArdKernel`）。
        KernelLeaf leaf;
    };

    /// @brief 点座標から評価される距離カーネル AST リーフ（またはパラメータなしの `Constant`/`White`）。
    /// @details `DistanceOnly` では `ConstantKernel`/`WhiteKernel` として直接現れ、`WithPoints` では
    /// `KernelSpec` から昇格された任意のリーフとして現れる。
    struct CoordLeafNode
    {
        /// @brief カーネルリーフ定義。
        KernelLeaf leaf;
    };

    /// @brief `DistanceKernel<Mode>` により不変共有される内部永続 AST ノード。
    /// @details 外部提供スカラー/ARD リーフ、座標リーフ、または二項 `Sum`/`Product` ノードのいずれかを保持する。
    /// @tparam Mode 距離カーネルモードタグ（`DistanceOnly` または `WithPoints`）。
    template <DistanceModeConcept Mode> struct DistanceKernel<Mode>::InternalNode
    {
        /// @brief `lhs + rhs` を結合する二項加算ノード。
        struct Sum
        {
            /// @brief 左辺の被加数部分木。
            mutable std::shared_ptr<const InternalNode> lhs;
            /// @brief 右辺の被加数部分木。
            mutable std::shared_ptr<const InternalNode> rhs;
        };

        /// @brief `lhs * rhs` を結合する二項乗算ノード。
        struct Product
        {
            /// @brief 左辺の因数部分木。
            mutable std::shared_ptr<const InternalNode> lhs;
            /// @brief 右辺の因数部分木。
            mutable std::shared_ptr<const InternalNode> rhs;
        };

        /// @brief リーフまたは二項演算子を保持するノードペイロード variant。
        std::variant<SuppliedScalarNode, SuppliedArdNode, CoordLeafNode, Sum, Product> data;
    };



    template <KernelScalarConcept T> struct CheckedDistanceStore<T>::Impl
    {
        /// @brief このストアを構築した `CompiledDistanceKernel` の順序付きスロット記述子。
        std::vector<SlotDescriptor> kernel_slots;
        /// @brief 格納されている全距離ブロックの行数。
        std::size_t n_rows = 0;
        /// @brief 格納されている全距離ブロックの列数。
        std::size_t n_cols = 0;
        /// @brief 正方の訓練距離ストアなら true、矩形クロスストアなら false。
        bool square = true;
        // スカラースロットごと：正方時は下三角パック n*(n+1)/2、クロス時は密配列 n_rows*n_cols。
        /// @brief `at` で添字付けされた、下三角パック（正方）または密（クロス）のスカラー二乗距離ストレージ。
        std::vector<detail::UninitVector<T>> scalar_tables;
        // ARD スロットごと（正方時）：下三角パック m * per_dim + p。
        // ARD スロットごと（クロス時）：dims * n_rows * n_cols の密ブロック。
        /// @brief ARD スロット `at` ごとに格納された特徴次元数。
        std::vector<std::size_t> ard_dims;
        /// @brief 下三角パック（正方）または密ブロック（クロス）の ARD 二乗距離配列。
        std::vector<detail::UninitVector<T>> ard_data;
    };



    /// @brief CheckedDistanceStore の構築と CompiledDistanceKernel のディスパッチを橋渡しする内部フレンド調整クラス。
    /// @details ストアの検証・パッキング手法は distance_store.cpp で、コンパイル済みカーネルのディスパッチ手法は
    /// distance_compiled.cpp で定義される。
    struct DistanceStoreBuilder
    {
        // --- CompiledDistanceKernel<T>::Impl へのアクセサ（distance_compiled.cpp で定義） ---
        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t kernel_num_scalar_slots(const CompiledDistanceKernel<T>& kernel) noexcept;

        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t kernel_num_ard_slots(const CompiledDistanceKernel<T>& kernel) noexcept;

        // --- ストアの構築・検証・昇格（distance_store.cpp で定義） ---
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

        // --- CompiledDistanceKernel ディスパッチ（distance_compiled.cpp で定義） ---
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

        [[nodiscard]] static std::expected<void, GprError> apply_source_rfp(
            const CompiledDistanceKernel<double>& kernel,
            const DistanceSource& source,
            std::optional<MatrixRef<double>> x,
            RfpMut<double> out,
            RfpMut<double> scratch,
            NestedBuffers<double>& nested
        );

        [[nodiscard]] static std::expected<void, GprError> apply_source_leaf_incremental_rfp(
            const CompiledDistanceKernel<double>& kernel,
            std::size_t leaf_idx,
            const DistanceSource& source,
            std::optional<MatrixRef<double>> x,
            RfpMut<double> out,
            NestedBuffers<double>& nested,
            std::span<double> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2
        );

        [[nodiscard]] static std::expected<void, GprError> commit_source_leaf_ard_s2_rfp(
            const CompiledDistanceKernel<double>& kernel,
            std::size_t leaf_idx,
            const DistanceSource& source,
            std::size_t n,
            std::optional<MatrixRef<double>> x,
            std::span<double> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps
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
