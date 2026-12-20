// SPDX-License-Identifier: Apache-2.0
/// @file spec_tree_common.hpp
/// @brief 座標版 KernelSpec と距離指定版 DistanceKernel で共有する AST パラメータ走査ヘルパー。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "core/noinline.hpp"
#include "kernel/leaf_eval.hpp"

/// @brief 内部実装名前空間 `cxxgpr::detail`。
namespace cxxgpr::detail
{

    /// @brief 独立したスタックフレーム内で 1 つのリーフの対数空間パラメータを `offset` 位置に書き込む。
    /// @param[in] leaf 照会対象のカーネルリーフバリアント。
    /// @param[out] out 平坦化された全出力パラメータスパン。
    /// @param[in] offset `out` における `leaf` 先頭パラメータのインデックス。
    /// @param[out] status リーフ照会が失敗した際にエラーが設定される。
    /// @return `leaf` のパラメータ直後のオフセット。
    inline CXXGPR_NOINLINE std::size_t fill_leaf_params_step(
        const KernelLeaf& leaf, std::span<double> out, std::size_t offset, std::expected<void, GprError>& status
    )
    {
        const std::size_t count = leaf_num_params(leaf);
        status = leaf_get_params(leaf, out.subspan(offset, count));
        return offset + count;
    }

    /// @brief 独立したスタックフレーム内で 1 つのリーフの開区間を `offset` 位置に書き込む。
    /// @param[in] leaf 照会対象のカーネルリーフバリアント。
    /// @param[out] out 平坦化された全出力区間スパン。
    /// @param[in] offset `out` における `leaf` 先頭区間のインデックス。
    /// @param[out] status リーフ照会が失敗した際にエラーが設定される。
    /// @return `leaf` の区間直後のオフセット。
    inline CXXGPR_NOINLINE std::size_t fill_leaf_bounds_step(
        const KernelLeaf& leaf, std::span<Interval> out, std::size_t offset, std::expected<void, GprError>& status
    )
    {
        const std::size_t count = leaf_num_params(leaf);
        status = leaf_bounds_into(leaf, out.subspan(offset, count));
        return offset + count;
    }

    /// @brief 1 つのリーフに対する正規の深さ優先 `ParameterBinding` 記述子を `out` に追記する。
    /// @param[in] leaf 照会対象のカーネルリーフバリアント。
    /// @param[in,out] next_leaf_id リーフごとにインクリメントされるリーフカウンタ。
    /// @param[in,out] next_param_idx パラメータごとにインクリメントされるグローバルインデックスカウンタ。
    /// @param[in,out] out `ParameterBinding` 記述子の出力先ベクタ。
    inline void append_leaf_bindings(
        const KernelLeaf& leaf,
        std::size_t& next_leaf_id,
        std::size_t& next_param_idx,
        std::vector<ParameterBinding>& out
    )
    {
        const std::size_t count = leaf_num_params(leaf);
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
    }

    /// @brief 唯一の所有権を持つ共有 AST 子ノードをキューへ退避し、共有中は参照のみ解放する。
    /// @tparam NodeT 共有ポインタが指す不変 AST ノード型。
    /// @param[in,out] work 反復破棄用の作業スタック。
    /// @param[in,out] child 検査・リセット対象の子ノード共有ポインタ。
    template <typename NodeT>
    inline void push_unique_spec_child(
        std::vector<std::shared_ptr<const NodeT>>& work, std::shared_ptr<const NodeT>& child
    )
    {
        if (child && child.use_count() == 1L)
        {
            work.push_back(std::move(child));
        }
        else
        {
            child.reset();
        }
    }

}  // namespace cxxgpr::detail
