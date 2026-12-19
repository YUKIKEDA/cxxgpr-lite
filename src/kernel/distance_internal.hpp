// SPDX-License-Identifier: Apache-2.0
/// @file distance_internal.hpp
/// @brief 距離カーネル用の共有内部 AST ノード定義、ストア状態、およびフレンドビルダー宣言。

#pragma once

#include "cxxgpr/kernel/distance.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "kernel/distance_store.hpp"

/// @brief 内部実装名前空間 `cxxgpr`。
namespace cxxgpr
{
    /// @brief 内部実装名前空間 `detail`。
    namespace detail
    {
        /// @brief 対称要素 `(row, col)` に対する列優先パック下三角インデックスを計算する。
        /// @param[in] n 標本数または正方行列の次数。
        /// @param[in] row `row` パラメータ。
        /// @param[in] col `col` パラメータ。
        /// @return `packed_lower_index` の計算結果。
        [[nodiscard]] inline constexpr std::size_t packed_lower_index(
            std::size_t n, std::size_t row, std::size_t col
        ) noexcept
        {
            const std::size_t i = row >= col ? row : col;
            const std::size_t j = row >= col ? col : row;
            return (j * ((2U * n) - j + 1U) / 2U) + (i - j);
        }

        /// @brief resize() 時の不要なシングルスレッドゼロ初期化を省くデフォルト初期化アロケータ。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        template <typename T> struct DefaultInitAllocator : std::allocator<T>
        {
            /// @brief `allocator` の型エイリアスまたはスコープ導入宣言。
            using std::allocator<T>::allocator;

            /// @brief `rebind` の状態と補助操作を保持する内部型。
            /// @tparam U `U` テンプレート型パラメータ。
            template <typename U> struct rebind
            {
                /// @brief `other` の型エイリアスまたはスコープ導入宣言。
                using other = DefaultInitAllocator<U>;
            };

            /// @brief `construct` を実行する。
            /// @tparam U `U` テンプレート型パラメータ。
            /// @param[in,out] ptr `ptr` パラメータ。
            template <typename U> void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>)
            {
                ::new (static_cast<void*>(ptr)) U;
            }

            /// @brief `construct` を実行する。
            /// @tparam U `U` テンプレート型パラメータ。
            /// @tparam Args 可変長数値引数型パック。
            /// @param[in,out] ptr `ptr` パラメータ。
            /// @param[in] args `args` パラメータ。
            template <typename U, typename... Args> void construct(U* ptr, Args&&... args)
            {
                ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
            }
        };

        /// @brief `UninitVector` の型エイリアスまたはスコープ導入宣言。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        template <typename T> using UninitVector = std::vector<T, DefaultInitAllocator<T>>;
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

    /// @brief `Impl` の状態と補助操作を保持する内部型。
    /// @tparam T 評価スカラー型（`double` または `float`）。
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
        /// @brief `kernel_num_scalar_slots` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @return `kernel_num_scalar_slots` の計算結果。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t kernel_num_scalar_slots(const CompiledDistanceKernel<T>& kernel) noexcept;

        /// @brief `kernel_num_ard_slots` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @return `kernel_num_ard_slots` の計算結果。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t kernel_num_ard_slots(const CompiledDistanceKernel<T>& kernel) noexcept;

        // --- ストアの構築・検証・昇格（distance_store.cpp で定義） ---
        /// @brief `count_bindings` を実行する。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] id `id` パラメータ。
        /// @return `count_bindings` の計算結果。
        [[nodiscard]] static std::size_t count_bindings(const DistanceSource& source, SlotId id) noexcept;

        /// @brief `check_structure` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] is_square `is_square` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<detail::DistanceTableShape, GprError> check_structure(
            const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
        );

        /// @brief `check_ard_counts` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> check_ard_counts(
            const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
        );

        /// @brief 矩形クロス供給データのテーブル値をストア確保なしで検証する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された矩形クロス距離ソース。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> validate_cross_values(
            const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
        );

        /// @brief `pack_values` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] shape 距離テーブルの行列形状メタデータ。
        /// @param[in] is_square `is_square` パラメータ。
        /// @param[in,out] impl `impl` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> pack_values(
            const CompiledDistanceKernel<T>& kernel,
            const DistanceSource& source,
            detail::DistanceTableShape shape,
            bool is_square,
            typename CheckedDistanceStore<T>::Impl& impl
        );

        /// @brief `build` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] is_square `is_square` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<CheckedDistanceStore<T>, GprError> build(
            const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
        );

        /// @brief `build_into` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] shape 距離テーブルの行列形状メタデータ。
        /// @param[in] is_square `is_square` パラメータ。
        /// @param[in,out] store 検証済みの距離ストア。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<const CheckedDistanceStore<T>*, GprError> build_into(
            const CompiledDistanceKernel<T>& kernel,
            const DistanceSource& source,
            detail::DistanceTableShape shape,
            bool is_square,
            std::optional<CheckedDistanceStore<T>>& store
        );

        /// @brief `build_shaped` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] shape 距離テーブルの行列形状メタデータ。
        /// @param[in] is_square `is_square` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<CheckedDistanceStore<T>, GprError> build_shaped(
            const CompiledDistanceKernel<T>& kernel,
            const DistanceSource& source,
            detail::DistanceTableShape shape,
            bool is_square
        );

        /// @brief `validate_store_for_kernel` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] store 検証済みの距離ストア。
        /// @param[in] is_square `is_square` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<detail::DistanceTableShape, GprError> validate_store_for_kernel(
            const CompiledDistanceKernel<T>& kernel, const CheckedDistanceStore<T>& store, bool is_square
        );

        /// @brief `share_store` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] store 検証済みの距離ストア。
        /// @return `share_store` の計算結果。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::shared_ptr<const CheckedDistanceStore<T>> share_store(
            const CheckedDistanceStore<T>& store
        );

        /// @brief `promote_to_double` を実行する。
        /// @param[in] kernel64 `kernel64` パラメータ。
        /// @param[in] store32 `store32` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        [[nodiscard]] static std::expected<CheckedDistanceStore<double>, GprError> promote_to_double(
            const CompiledDistanceKernel<double>& kernel64, const CheckedDistanceStore<float>& store32
        );

        /// @brief `promote_cross_into_double` を実行する。
        /// @param[in] kernel64 `kernel64` パラメータ。
        /// @param[in] store32 `store32` パラメータ。
        /// @param[out] dst 書き込み先の出力ビューまたは領域。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        [[nodiscard]] static std::expected<const CheckedDistanceStore<double>*, GprError> promote_cross_into_double(
            const CompiledDistanceKernel<double>& kernel64,
            const CheckedDistanceStore<float>& store32,
            std::optional<CheckedDistanceStore<double>>& dst
        );

        // --- CompiledDistanceKernel ディスパッチ（distance_compiled.cpp で定義） ---
        /// @brief `check_point_cols` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] cols 対象行列の列数。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> check_point_cols(
            const CompiledDistanceKernel<T>& kernel, std::size_t cols
        );

        /// @brief `fill_diag_into` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] n 標本数または正方行列の次数。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[in,out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> fill_diag_into(
            const CompiledDistanceKernel<T>& kernel,
            std::size_t n,
            std::optional<MatrixRef<T>> x,
            std::span<T> out,
            std::vector<T>& scratch
        );

        /// @brief `num_leaves` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @return `num_leaves` の計算結果。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t num_leaves(const CompiledDistanceKernel<T>& kernel) noexcept;

        /// @brief `ard_leaf_count` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @return `ard_leaf_count` の計算結果。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::size_t ard_leaf_count(const CompiledDistanceKernel<T>& kernel) noexcept;

        /// @brief `ard_dims_per_leaf` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @return `ard_dims_per_leaf` の計算結果。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::span<const std::size_t> ard_dims_per_leaf(
            const CompiledDistanceKernel<T>& kernel
        ) noexcept;

        /// @brief `leaf_index_for_param` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] param_idx `param_idx` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<std::size_t, GprError> leaf_index_for_param(
            const CompiledDistanceKernel<T>& kernel, std::size_t param_idx
        );

        /// @brief `apply_square_col_block` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] store 検証済みの距離ストア。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[in] col_begin 処理対象列ブロックの開始インデックス。
        /// @param[in] col_end 処理対象列ブロックの終了インデックス（排他）。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
        /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
        /// @param[in,out] dist_block `dist_block` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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
            std::vector<T>& dist_block
        );

        /// @brief `apply_leaf_incremental_rfp` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
        /// @param[in] store 検証済みの距離ストア。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
        /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
        /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
        /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
        /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
        /// @param[in] commit_s2 評価結果の二乗距離キャッシュを即座に確定するかどうか。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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

        /// @brief `commit_leaf_ard_s2_rfp` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
        /// @param[in] store 検証済みの距離ストア。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
        /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
        /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
        /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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

        /// @brief `combine_from_leaf_grams_rfp` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] leaf_grams `leaf_grams` パラメータ。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
        /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <KernelScalarConcept T>
        [[nodiscard]] static std::expected<void, GprError> combine_from_leaf_grams_rfp(
            const CompiledDistanceKernel<T>& kernel,
            std::span<const RfpRef<T>> leaf_grams,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested
        );

        /// @brief `apply_source_rfp` を実行する。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
        /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        [[nodiscard]] static std::expected<void, GprError> apply_source_rfp(
            const CompiledDistanceKernel<double>& kernel,
            const DistanceSource& source,
            std::optional<MatrixRef<double>> x,
            RfpMut<double> out,
            RfpMut<double> scratch,
            NestedBuffers<double>& nested
        );

        /// @brief `apply_source_leaf_incremental_rfp` を実行する。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
        /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
        /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
        /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
        /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
        /// @param[in] commit_s2 評価結果の二乗距離キャッシュを即座に確定するかどうか。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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

        /// @brief `commit_source_leaf_ard_s2_rfp` を実行する。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
        /// @param[in] source 呼び出し元から供給された距離ソース。
        /// @param[in] n 標本数または正方行列の次数。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
        /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
        /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
        /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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

        /// @brief 値検証済みの矩形 DistanceSource から列ブロック `[col_begin, col_end)` をゼロコピー評価する。
        /// @param[in] kernel コンパイル済み倍精度距離カーネル。
        /// @param[in] source 呼び出し元提供の矩形クロス距離ソース。
        /// @param[in] x1 任意の学習点座標ビュー。
        /// @param[in] x2_block クエリ列ブロック座標ビュー。
        /// @param[in] col_begin 開始列インデックス。
        /// @param[in] col_end 終了列インデックス（排他）。
        /// @param[out] out 出力クロス共分散ブロック。
        /// @param[in,out] scratch スクラッチ行列。
        /// @param[in,out] nested ネストバッファプール。
        /// @return 成功時は空の expected、失敗時は `GprError`。
        [[nodiscard]] static std::expected<void, GprError> apply_source_cross_col_block(
            const CompiledDistanceKernel<double>& kernel,
            const DistanceSource& source,
            std::optional<MatrixRef<double>> x1,
            std::optional<MatrixRef<double>> x2_block,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<double> out,
            MatrixMut<double> scratch,
            NestedBuffers<double>& nested
        );

        /// @brief `apply_cross_col_block` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[in] kernel 評価対象のコンパイル済みカーネル。
        /// @param[in] store 検証済みの距離ストア。
        /// @param[in] x1 第 1 入力特徴量座標ビュー。
        /// @param[in] x2_block `x2_block` パラメータ。
        /// @param[in] col_begin 処理対象列ブロックの開始インデックス。
        /// @param[in] col_end 処理対象列ブロックの終了インデックス（排他）。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
        /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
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
