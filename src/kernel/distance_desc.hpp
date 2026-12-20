// SPDX-License-Identifier: Apache-2.0

/// @file distance_desc.hpp
/// @brief DistanceKernel および検証済み距離テーブルのライブラリ内部向け構造記述。
/// @details カーネルの内部木構造を公開ヘッダに露出させることなく、永続化層が DistanceKernel を
/// シリアライズし、新規発行スロットを用いて再構築できるようにする。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/kernel/distance.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <vector>

/// @brief cxxgpr ライブラリの内部ヘルパー。
namespace cxxgpr::detail
{

    /// @brief DistanceKernel 木の構造記述における 1 ノード。
    struct DistanceNodeDesc
    {
        /// @brief ノード種別。
        enum class Kind
        {
            /// @brief 外部提供された距離スロットを参照するリーフ。
            Supplied,
            /// @brief 座標から評価されるリーフ、またはパラメータなしの定数・ホワイトノイズリーフ。
            Coord,
            /// @brief 2 つの部分木の和。
            Sum,
            /// @brief 2 つの部分木の積。
            Product
        };

        /// @brief ノード種別。
        Kind kind{Kind::Coord};
        /// @brief Supplied リーフのスロット序数（DistanceKernel::slots() 内での位置）。
        std::size_t slot{0};
        /// @brief Supplied または Coord ノードのカーネルリーフ。
        std::optional<KernelLeaf> leaf;
        /// @brief Sum または Product ノードの左部分木。
        std::shared_ptr<const DistanceNodeDesc> lhs;
        /// @brief Sum または Product ノードの右部分木。
        std::shared_ptr<const DistanceNodeDesc> rhs;
    };

    /// @brief 記述されたカーネルにおける 1 つの距離スロットの種別。
    struct DistanceSlotDesc
    {
        /// @brief ARD 次元数。スカラースロットの場合は std::nullopt。
        std::optional<std::size_t> ard_dims;
    };

    /// @brief DistanceKernel の構造記述：木構造と DistanceKernel::slots() 順のスロット一覧。
    struct DistanceKernelDesc
    {
        /// @brief 木のルートノード。
        std::shared_ptr<const DistanceNodeDesc> root;
        /// @brief 深さ優先探索での初出順に並んだスロット一覧。
        std::vector<DistanceSlotDesc> slots;
    };

    /// @brief DistanceKernel の木構造とスロットを構造記述に変換する。
    /// @tparam C 距離モード。
    /// @param[in] kernel 記述対象のカーネル。
    /// @return 構造記述。
    template <DistanceModeConcept C>
    [[nodiscard]] DistanceKernelDesc describe_distance_kernel(const DistanceKernel<C>& kernel);

    /// @brief 構造記述から DistanceKernel を再構築し、各記述スロットに対して新規スロットを発行する。
    /// @tparam C 距離モード。
    /// @param[in] desc 構造記述。
    /// @return 再構築されたカーネル。モードまたはスロットと矛盾する場合は GprError。
    /// @retval GprErrorCode::PersistFailed リーフがスロットまたはモードに適合しない場合。
    template <DistanceModeConcept C>
    [[nodiscard]] std::expected<DistanceKernel<C>, GprError> build_distance_kernel(const DistanceKernelDesc& desc);

    /// @brief ストアの検証済み訓練テーブルを、スロットごとに下三角パック配列としてエクスポートする。
    /// @details 結果のスロット k はストアを構築したカーネルのスロット順に従う。スカラースロットは
    /// パック位置 j*n - j(j-1)/2 + (i-j) に n(n+1)/2 個の値を保持し、ARD スロットはその長さのブロックを dims
    /// 個保持する。
    /// @tparam T ストアの格納スカラー型。
    /// @param[in] store CompiledDistanceKernel::prepare_square で構築された正方ストア。
    /// @return スロット順のパック配列。
    template <KernelScalarConcept T>
    [[nodiscard]] std::vector<std::vector<T>> export_packed_distance_tables(const CheckedDistanceStore<T>& store);

}  // namespace cxxgpr::detail
