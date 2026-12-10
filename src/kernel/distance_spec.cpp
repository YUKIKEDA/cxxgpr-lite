// SPDX-License-Identifier: Apache-2.0
/// @file distance_spec.cpp
/// @brief 距離カーネル AST、DSL スロット、DistanceSource 束縛、および永続化向け記述・再構築ブリッジ。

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

        /// @brief 非ゼロで一意な `SlotId` 識別子を生成するプロセス全体のアトミックカウンタ。
        /// @details スロット ID に必要なのはスロット間の一意性のみでありスレッド間メモリ同期は不要なため、
        /// relaxed メモリ順序でインクリメントする。
        std::atomic<std::uint64_t> g_next_slot_id{1};



        /// @brief 1 つのリーフの対数空間パラメータを、独立したスタックフレームで offset 位置に書き込む。
        /// @details リーフ問い合わせ時の std::expected 一時オブジェクトを再帰走査のフレーム外に保つ。
        /// @param[in] leaf 問い合わせ対象のカーネルリーフ。
        /// @param[out] out 平坦化された出力パラメータスパン全体。
        /// @param[in] offset leaf の先頭パラメータに対応する out 内のインデックス。
        /// @param[out] status リーフ問い合わせが失敗した場合にエラーを設定する。
        /// @return leaf のパラメータ直後のオフセット。
        CXXGPR_NOINLINE std::size_t fill_leaf_params(
            const KernelLeaf& leaf, std::span<double> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            status = detail::leaf_get_params(leaf, out.subspan(offset, count));
            return offset + count;
        }

        /// @brief 1 つのリーフの開区間を、独立したスタックフレームで offset 位置に書き込む。
        /// @details リーフ問い合わせ時の std::expected 一時オブジェクトを再帰走査のフレーム外に保つ。
        /// @param[in] leaf 問い合わせ対象のカーネルリーフ。
        /// @param[out] out 平坦化された出力区間スパン全体。
        /// @param[in] offset leaf の先頭区間に対応する out 内のインデックス。
        /// @param[out] status リーフ問い合わせが失敗した場合にエラーを設定する。
        /// @return leaf の区間直後のオフセット。
        CXXGPR_NOINLINE std::size_t fill_leaf_bounds(
            const KernelLeaf& leaf, std::span<Interval> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            status = detail::leaf_bounds_into(leaf, out.subspan(offset, count));
            return offset + count;
        }

    }  // namespace


    /// @brief 深い距離カーネル木でスタックオーバーフローを起こさないよう、合成部分木を反復的に破棄する。
    /// @tparam Mode 距離カーネルモードタグ（`DistanceOnly` または `WithPoints`）。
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
            // ベストエフォートの反復的破棄。残ったリンクはデフォルトのメンバ破棄にフォールバックする。
            return;
        }
    }

    /// @brief 再帰的な `DistanceKernel<Mode>` AST の検査および変換をカプセル化するフレンドヘルパー。
    /// @details 内部木操作（`promote_node`、`from_coord_spec`、パラメータ・境界・スロット走査、および
    /// 演算子ビルダー）を公開ヘッダへの露出から隔離する。
    struct DistanceKernelAccess
    {
        /// @brief `DistanceKernel<Mode>::InternalNode` の短縮エイリアス。
        /// @tparam Mode 距離カーネルモードタグ（`DistanceOnly` または `WithPoints`）。
        template <DistanceModeConcept Mode> using Node = DistanceKernel<Mode>::InternalNode;

        /// @brief `DistanceOnly` AST ノードを `Node<Mode>` 木へ変換する。
        /// @details `Mode` が `DistanceOnly` のときは直接コピーし、`WithPoints` へ昇格するときは
        /// `InternalNode<WithPoints>` ノードを再帰的に再構築する。
        /// @tparam Mode 変換先の距離カーネルモードタグ。
        /// @param[in] src 変換元の `DistanceOnly` AST ノード。
        /// @return 昇格された `Node<Mode>` への共有不変ポインタ。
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

        /// @brief 座標ベースの `KernelSpec` 木を `Node<WithPoints>` 座標リーフノード群へ変換する。
        /// @details 二項 `Sum` および `Product` のトポロジと、深さ優先・左から右の順序を保持する。
        /// @param[in] spec 変換元の座標ベース `KernelSpec`。
        /// @return 等価な `Node<WithPoints>` 部分木への共有不変ポインタ。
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

        /// @brief `node` 配下の対数空間ハイパーパラメータ総数を再帰的に数える。
        /// @details 深さ優先・左から右の順序でリーフのパラメータ数を合算する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 検査対象の AST ノード。
        /// @return `node` 配下のハイパーパラメータ総数。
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

        /// @brief `node` 配下の平坦化された対数空間ハイパーパラメータを `out` に再帰的に書き込む。
        /// @details 深さ優先・左から右の順序でリーフを走査し、`status` にエラーが記録された時点で短絡終了する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 検査対象の AST ノード。
        /// @param[out] out 対数空間ハイパーパラメータの出力先スパン。
        /// @param[in] offset `out` 内の開始要素オフセット。
        /// @param[in,out] status リーフ読み取りエラー時に更新される累積検証ステータス。
        /// @return `node` のハイパーパラメータを消費した後の更新済みオフセット。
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

        /// @brief `node` 配下の平坦化された開ハイパーパラメータ区間を `out` に再帰的に書き込む。
        /// @details 深さ優先・左から右の順序でリーフを走査し、`status` にエラーが記録された時点で短絡終了する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 検査対象の AST ノード。
        /// @param[out] out `Interval` 境界の出力先スパン。
        /// @param[in] offset `out` 内の開始要素オフセット。
        /// @param[in,out] status リーフ読み取りエラー時に更新される累積検証ステータス。
        /// @return `node` の区間を消費した後の更新済みオフセット。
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

        /// @brief 更新された対数空間パラメータを用いて新しい `Node<Mode>` 木を永続的に構築する。
        /// @details パラメータ検証が失敗しても元のカーネルが変更されないよう、既存 AST を書き換えずに
        /// 変更されたリーフノードを複製する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 再構築元の AST ノード。
        /// @param[in] params カーネル全体の対数空間パラメータスパン。
        /// @param[in,out] offset 深さ優先・左から右の順序で各リーフをまたいで進める現在オフセット。
        /// @return 成功時は新規確保された AST ルート、失敗時は境界またはパラメータエラー。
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

        /// @brief 1 つのリーフノードを対数空間パラメータ置換済みでコピーする（独立したスタックフレームで実行）。
        /// @details スライスが拒否されても元の木を変更しないよう、変更前にリーフを複製する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 元のリーフノード（外部提供スカラー、外部提供 ARD、または座標リーフ）。
        /// @param[in] params カーネル全体の対数空間パラメータスパン。
        /// @param[in,out] offset リーフの先頭パラメータの params 内インデックス。成功時はその直後まで進める。
        /// @param[out] status リーフがスライスを拒否した場合にそのエラーを設定する。
        /// @return 新規確保されたリーフノード。status がエラーを保持する場合は null ポインタ。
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
            // 呼び出し側はリーフのみを渡すため、残りの選択肢は座標リーフである。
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

        /// @brief 更新済みの 2 つの部分木を独立したスタックフレームで和または積ノードに結合する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] sum 和ノードなら true、積ノードなら false。
        /// @param[in] lhs 更新済みの左部分木。
        /// @param[in] rhs 更新済みの右部分木。
        /// @return 新規確保された合成ノード。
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

        /// @brief 更新された対数空間パラメータを用いて新しい `Node<Mode>` 木を再帰的に構築する。
        /// @details 各ネスト階層がスタック上に保持するのは更新済み 2 部分木のみであり、リーフ更新・結合・
        /// エラー処理はそれぞれ独立したフレームで実行される。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 再構築元の AST ノード。
        /// @param[in] params カーネル全体の対数空間パラメータスパン。
        /// @param[in,out] offset 深さ優先・左から右の順序で各リーフをまたいで進める現在オフセット。
        /// @param[out] status スライスを拒否した最初のリーフのエラーを設定する。
        /// @return 新規確保された部分木。status がエラーを保持する場合に限り null ポインタ。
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

        /// @brief `node` 全体から深さ優先・左から右の順序で `ParameterBinding` 記述子を収集する。
        /// @details 単調増加する `leaf_id` およびグローバルパラメータ `index` を割り当てる。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 走査対象の AST ノード。
        /// @param[in,out] next_leaf_id 各リーフでインクリメントされるリーフカウンタ。
        /// @param[in,out] next_param_idx グローバルパラメータインデックスカウンタ。
        /// @param[in,out] out `ParameterBinding` エントリを受け取る出力ベクタ。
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

        /// @brief 一意な外部提供距離スロットを深さ優先の初出順に収集する。
        /// @details 共有 `SlotId` 参照を重複排除し、スカラーおよび ARD スロットそれぞれに連続する
        /// 種別ごとの `at` インデックスを割り当てる。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 走査対象の AST ノード。
        /// @param[in,out] out 一意な `SlotDescriptor` エントリの出力リスト。
        /// @param[in,out] next_scalar スカラースロット初出時にインクリメントされるスカラースロットインデックス。
        /// @param[in,out] next_ard ARD スロット初出時にインクリメントされる ARD スロットインデックス。
        template <DistanceModeConcept Mode>
        static void collect_slots(
            const Node<Mode>& node, std::vector<SlotDescriptor>& out, std::size_t& next_scalar, std::size_t& next_ard
        )
        {
            if (const auto* s = std::get_if<SuppliedScalarNode>(&node.data))
            {
                // 1 つのテーブルを複数リーフで共有できるよう、同一スロットの重複束縛を排除する。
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

        /// @brief `lhs + rhs` を結合する加算 `DistanceKernel<Mode>` を構築する。
        /// @details `lhs.root_` と `rhs.root_` を不変の `Sum` ノードでラップする。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] lhs 左辺の被加数距離カーネル。
        /// @param[in] rhs 右辺の被加数距離カーネル。
        /// @return 合成加算 `DistanceKernel<Mode>`。
        template <DistanceModeConcept Mode>
        static DistanceKernel<Mode> make_sum(DistanceKernel<Mode> lhs, DistanceKernel<Mode> rhs)
        {
            return DistanceKernel<Mode>(std::make_shared<const Node<Mode>>(Node<Mode>{
                .data = typename Node<Mode>::Sum{.lhs = std::move(lhs.root_), .rhs = std::move(rhs.root_)}
            }));
        }

        /// @brief `lhs * rhs` を結合する乗算 `DistanceKernel<Mode>` を構築する。
        /// @details `lhs.root_` と `rhs.root_` を不変の `Product` ノードでラップする。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] lhs 左辺の因数距離カーネル。
        /// @param[in] rhs 右辺の因数距離カーネル。
        /// @return 合成乗算 `DistanceKernel<Mode>`。
        template <DistanceModeConcept Mode>
        static DistanceKernel<Mode> make_product(DistanceKernel<Mode> lhs, DistanceKernel<Mode> rhs)
        {
            return DistanceKernel<Mode>(std::make_shared<const Node<Mode>>(Node<Mode>{
                .data = typename Node<Mode>::Product{.lhs = std::move(lhs.root_), .rhs = std::move(rhs.root_)}
            }));
        }

        /// @brief 永続化のために 1 つの AST ノードを再帰的に記述する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] node 記述対象の AST ノード。
        /// @param[in] slots スロット識別子を序数へ変換するために用いるカーネル全体のスロット一覧。
        /// @return 部分木の記述。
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

        /// @brief 永続化のためにカーネル全体を記述する。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] kernel 記述対象のカーネル。
        /// @return 木構造とそのスロット一覧の記述。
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

    /// @brief プロセス内で一意な識別子を持つ新しい `ScalarDistance` スロットを作成する。
    /// @details `g_next_slot_id` をアトミックにインクリメントする。
    ScalarDistance::ScalarDistance() : id_(SlotId(g_next_slot_id.fetch_add(1U, std::memory_order_relaxed))) {}

    /// @brief 等方性 `RbfKernel` リーフをこのスカラー二乗距離スロットに束縛する。
    /// @details スカラースロット `id_` を参照する `DistanceOnly` カーネル式を生成する。
    /// @param[in] leaf 等方性 RBF カーネル定義。
    /// @return このスロットに束縛された `DistanceKernel<DistanceOnly>` ノード。
    DistanceKernel<DistanceOnly> ScalarDistance::rbf(RbfKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief 等方性 `MaternKernel` リーフをこのスカラー二乗距離スロットに束縛する。
    /// @details スカラースロット `id_` を参照する `DistanceOnly` カーネル式を生成する。
    /// @param[in] leaf 等方性 Matern カーネル定義。
    /// @return このスロットに束縛された `DistanceKernel<DistanceOnly>` ノード。
    DistanceKernel<DistanceOnly> ScalarDistance::matern(MaternKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief 等方性 `PeriodicKernel` リーフをこのスカラー二乗距離スロットに束縛する。
    /// @details スカラースロット `id_` を参照する `DistanceOnly` カーネル式を生成する。
    /// @param[in] leaf 等方性周期カーネル定義。
    /// @return このスロットに束縛された `DistanceKernel<DistanceOnly>` ノード。
    DistanceKernel<DistanceOnly> ScalarDistance::periodic(PeriodicKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief 等方性 `RationalQuadraticKernel` リーフをこのスカラー二乗距離スロットに束縛する。
    /// @details スカラースロット `id_` を参照する `DistanceOnly` カーネル式を生成する。
    /// @param[in] leaf 等方性有理二次カーネル定義。
    /// @return このスロットに束縛された `DistanceKernel<DistanceOnly>` ノード。
    DistanceKernel<DistanceOnly> ScalarDistance::rational_quadratic(RationalQuadraticKernel leaf) const
    {
        return DistanceKernel<DistanceOnly>(std::make_shared<const DistanceKernel<DistanceOnly>::InternalNode>(
            DistanceKernel<DistanceOnly>::InternalNode{
                .data = SuppliedScalarNode{.slot = id_, .leaf = leaf}
        }
        ));
    }

    /// @brief `dims` 個の次元別距離ブロックを期待する `ArdDistance` スロットを作成する。
    /// @details `dims == 0` は `GprErrorCode::EmptyInput` で拒否する。
    /// @param[in] dims ARD 距離次元数（`>= 1`）。
    /// @return 構築された `ArdDistance` スロット、または `GprErrorCode::EmptyInput`。
    /// @retval GprErrorCode::EmptyInput `dims == 0` の場合。
    std::expected<ArdDistance, GprError> ArdDistance::create(std::size_t dims)
    {
        if (dims == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        return ArdDistance(SlotId(g_next_slot_id.fetch_add(1U, std::memory_order_relaxed)), dims);
    }

    /// @brief 長さスケール数が `dims()` と一致する `RbfArdKernel` リーフを束縛する。
    /// @details `leaf.num_params() != dims_` の場合は `GprErrorCode::DimensionMismatch` を返す。
    /// @param[in] leaf ARD RBF カーネルリーフ定義。
    /// @return この ARD スロットに束縛された `DistanceKernel<DistanceOnly>`、または次元不一致エラー。
    /// @retval GprErrorCode::DimensionMismatch `leaf.num_params() != dims()` の場合。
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

    /// @brief 長さスケール数が `dims()` と一致する `MaternArdKernel` リーフを束縛する。
    /// @details `leaf.num_params() != dims_` の場合は `GprErrorCode::DimensionMismatch` を返す。
    /// @param[in] leaf ARD Matern カーネルリーフ定義。
    /// @return この ARD スロットに束縛された `DistanceKernel<DistanceOnly>`、または次元不一致エラー。
    /// @retval GprErrorCode::DimensionMismatch `leaf.num_params() != dims()` の場合。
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

    /// @brief 長さスケール数が `dims()` と一致する `RationalQuadraticArdKernel` リーフを束縛する。
    /// @details `leaf.lengthscales().size() != dims_` の場合は `GprErrorCode::DimensionMismatch` を返す。
    /// @param[in] leaf ARD 有理二次カーネルリーフ定義。
    /// @return この ARD スロットに束縛された `DistanceKernel<DistanceOnly>`、または次元不一致エラー。
    /// @retval GprErrorCode::DimensionMismatch `leaf.lengthscales().size() != dims()` の場合。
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

    /// @brief `ConstantKernel` リーフをラップする `DistanceKernel<Mode>` を構築する。
    /// @details 定数リーフは外部提供距離も座標も参照しない。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @param[in] leaf 定数カーネル振幅リーフ。
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(ConstantKernel leaf) :
        root_(std::make_shared<const InternalNode>(InternalNode{.data = CoordLeafNode{.leaf = leaf}}))
    {
    }

    /// @brief `WhiteKernel` リーフをラップする `DistanceKernel<Mode>` を構築する。
    /// @details ホワイトノイズリーフは正方訓練グラム行列の対角成分のみに寄与する。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @param[in] leaf ホワイトノイズカーネルリーフ。
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(WhiteKernel leaf) :
        root_(std::make_shared<const InternalNode>(InternalNode{.data = CoordLeafNode{.leaf = leaf}}))
    {
    }

    /// @brief `DistanceKernel<DistanceOnly>` を `DistanceKernel<WithPoints>` 木へ昇格する。
    /// @details `WithPoints` ノードを用いて共有 AST を再帰的に再構築する。
    /// @tparam Mode 変換先モードタグ（`WithPoints` に制約）。
    /// @param[in] other 変換元の `DistanceOnly` カーネル式。
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(const DistanceKernel<DistanceOnly>& other)
        requires std::same_as<Mode, WithPoints>
        : root_(DistanceKernelAccess::promote_node<WithPoints>(*other.root_))
    {
    }

    /// @brief 座標ベースの `KernelSpec` から `DistanceKernel<WithPoints>` を構築する。
    /// @details 全リーフを点座標から評価される `CoordLeafNode` エントリへ変換する。
    /// @tparam Mode 変換先モードタグ（`WithPoints` に制約）。
    /// @param[in] coord_spec 変換元の座標ベース `KernelSpec` 式木。
    template <DistanceModeConcept Mode>
    DistanceKernel<Mode>::DistanceKernel(const KernelSpec& coord_spec)
        requires std::same_as<Mode, WithPoints>
        : root_(DistanceKernelAccess::from_coord_spec(coord_spec))
    {
    }

    /// @brief `*this` の `DistanceKernel<WithPoints>` ビューまたは昇格結果を返す。
    /// @details すでに `WithPoints` の場合は直接コピーし、`DistanceOnly` の場合は昇格コンストラクタを呼び出す。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @return 等価な `DistanceKernel<WithPoints>`。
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

    /// @brief 式木内の対数空間ハイパーパラメータ総数を返す。
    /// @details `DistanceKernelAccess::count_params` 経由でリーフのパラメータ数を合算する。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @return ハイパーパラメータ総数。
    template <DistanceModeConcept Mode> std::size_t DistanceKernel<Mode>::num_params() const noexcept
    {
        return DistanceKernelAccess::count_params<Mode>(*root_);
    }

    /// @brief 平坦化された対数空間ハイパーパラメータを深さ優先・左から右の順序で `out` に書き込む。
    /// @details 木を走査する前に `out.size() == num_params()` を検証する。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @param[out] out 出力先ハイパーパラメータスパン。
    /// @return 成功時は空の expected、失敗時は長さ不一致エラー。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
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

    /// @brief 対数空間の `params` から全リーフパラメータをアトミックに更新する。
    /// @details まず更新後の永続 AST を構築し、全リーフの検証が通った場合のみ `root_` をコミットする。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @param[in] params 長さ `num_params()` の対数空間ハイパーパラメータスパン。
    /// @return 成功時は空の expected、失敗時は `*this` を変更せず長さまたは境界エラー。
    /// @retval GprErrorCode::LengthMismatch `params.size() != num_params()` の場合。
    /// @retval GprErrorCode::InvalidHyperparameter いずれかの値が対応する開パラメータ区間外にある場合。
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

    /// @brief 開ハイパーパラメータ区間を深さ優先・左から右の順序で `out` に書き込む。
    /// @details 区間収集の前に `out.size() == num_params()` を検証する。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @param[out] out `Interval` 境界の出力先スパン。
    /// @return 成功時は空の expected、失敗時は長さ不一致エラー。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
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

    /// @brief 平坦化されたパラメータ対リーフ束縛を深さ優先・左から右の順序で返す。
    /// @details `DistanceKernelAccess::collect_bindings` 経由で不変 AST を走査する。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @return `ParameterBinding` 記述子のベクタ。
    template <DistanceModeConcept Mode> std::vector<ParameterBinding> DistanceKernel<Mode>::parameter_bindings() const
    {
        std::vector<ParameterBinding> out;
        out.reserve(num_params());
        std::size_t next_leaf = 0;
        std::size_t next_param = 0;
        DistanceKernelAccess::collect_bindings<Mode>(*root_, next_leaf, next_param, out);
        return out;
    }

    /// @brief この木が参照する一意な距離スロット記述子を深さ優先の初出順で返す。
    /// @details スカラーと ARD スロットにそれぞれ別の連番 `at` インデックスを割り当てる。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @return 一意な `SlotDescriptor` レコードのベクタ。
    template <DistanceModeConcept Mode> std::vector<SlotDescriptor> DistanceKernel<Mode>::slots() const
    {
        std::vector<SlotDescriptor> out;
        std::size_t next_scalar = 0;
        std::size_t next_ard = 0;
        DistanceKernelAccess::collect_slots<Mode>(*root_, out, next_scalar, next_ard);
        return out;
    }

    /// @brief この木が参照する一意な `ScalarDistance` スロット数を返す。
    /// @details `!ard_dims.has_value()` を満たす `slots()` エントリを数える。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @return スカラー距離スロット数。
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

    /// @brief この木が参照する一意な `ArdDistance` スロット数を返す。
    /// @details `ard_dims.has_value()` を満たす `slots()` エントリを数える。
    /// @tparam Mode 距離カーネルモードタグ。
    /// @return ARD 距離スロット数。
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

    /// @brief 2 つの `DistanceOnly` カーネルを加算で結合する。
    /// @details `DistanceOnly` モードの合成 `Sum` ノードを構築する。
    /// @param[in] lhs 左辺の被加数カーネル。
    /// @param[in] rhs 右辺の被加数カーネル。
    /// @return 加算 `DistanceKernel<DistanceOnly>`。
    DistanceKernel<DistanceOnly> operator+(DistanceKernel<DistanceOnly> lhs, DistanceKernel<DistanceOnly> rhs)
    {
        return DistanceKernelAccess::make_sum<DistanceOnly>(std::move(lhs), std::move(rhs));
    }

    /// @brief 2 つの `DistanceOnly` カーネルを乗算で結合する。
    /// @details `DistanceOnly` モードの合成 `Product` ノードを構築する。
    /// @param[in] lhs 左辺の因数カーネル。
    /// @param[in] rhs 右辺の因数カーネル。
    /// @return 乗算 `DistanceKernel<DistanceOnly>`。
    DistanceKernel<DistanceOnly> operator*(DistanceKernel<DistanceOnly> lhs, DistanceKernel<DistanceOnly> rhs)
    {
        return DistanceKernelAccess::make_product<DistanceOnly>(std::move(lhs), std::move(rhs));
    }

    /// @brief 2 つの `WithPoints` カーネルを加算で結合する。
    /// @details `WithPoints` モードの合成 `Sum` ノードを構築する。
    /// @param[in] lhs 左辺の被加数カーネル。
    /// @param[in] rhs 右辺の被加数カーネル。
    /// @return 加算 `DistanceKernel<WithPoints>`。
    DistanceKernel<WithPoints> operator+(DistanceKernel<WithPoints> lhs, DistanceKernel<WithPoints> rhs)
    {
        return DistanceKernelAccess::make_sum<WithPoints>(std::move(lhs), std::move(rhs));
    }

    /// @brief 2 つの `WithPoints` カーネルを乗算で結合する。
    /// @details `WithPoints` モードの合成 `Product` ノードを構築する。
    /// @param[in] lhs 左辺の因数カーネル。
    /// @param[in] rhs 右辺の因数カーネル。
    /// @return 乗算 `DistanceKernel<WithPoints>`。
    DistanceKernel<WithPoints> operator*(DistanceKernel<WithPoints> lhs, DistanceKernel<WithPoints> rhs)
    {
        return DistanceKernelAccess::make_product<WithPoints>(std::move(lhs), std::move(rhs));
    }

    /// @brief `DistanceOnly` カーネルと座標 `KernelSpec` を `WithPoints` モードで加算結合する。
    /// @details 加算前に `lhs` を昇格し `rhs` をラップする。
    /// @param[in] lhs 外部提供距離の被加数カーネル。
    /// @param[in] rhs 座標ベースの被加数仕様。
    /// @return 合成 `DistanceKernel<WithPoints>`。
    DistanceKernel<WithPoints> operator+(const DistanceKernel<DistanceOnly>& lhs, const KernelSpec& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) + DistanceKernel<WithPoints>(rhs);
    }

    /// @brief 座標 `KernelSpec` と `DistanceOnly` カーネルを `WithPoints` モードで加算結合する。
    /// @details 加算前に `lhs` をラップし `rhs` を昇格する。
    /// @param[in] lhs 座標ベースの被加数仕様。
    /// @param[in] rhs 外部提供距離の被加数カーネル。
    /// @return 合成 `DistanceKernel<WithPoints>`。
    DistanceKernel<WithPoints> operator+(const KernelSpec& lhs, const DistanceKernel<DistanceOnly>& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) + DistanceKernel<WithPoints>(rhs);
    }

    /// @brief `DistanceOnly` カーネルと座標 `KernelSpec` を `WithPoints` モードで乗算結合する。
    /// @details 乗算前に `lhs` を昇格し `rhs` をラップする。
    /// @param[in] lhs 外部提供距離の因数カーネル。
    /// @param[in] rhs 座標ベースの因数仕様。
    /// @return 合成 `DistanceKernel<WithPoints>`。
    DistanceKernel<WithPoints> operator*(const DistanceKernel<DistanceOnly>& lhs, const KernelSpec& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) * DistanceKernel<WithPoints>(rhs);
    }

    /// @brief 座標 `KernelSpec` と `DistanceOnly` カーネルを `WithPoints` モードで乗算結合する。
    /// @details 乗算前に `lhs` をラップし `rhs` を昇格する。
    /// @param[in] lhs 座標ベースの因数仕様。
    /// @param[in] rhs 外部提供距離の因数カーネル。
    /// @return 合成 `DistanceKernel<WithPoints>`。
    DistanceKernel<WithPoints> operator*(const KernelSpec& lhs, const DistanceKernel<DistanceOnly>& rhs)
    {
        return DistanceKernel<WithPoints>(lhs) * DistanceKernel<WithPoints>(rhs);
    }

    // --- DistanceSource ---

    /// @brief `slot` に対する倍精度スカラー二乗距離テーブル束縛を追加する。
    /// @details スロット互換性・重複・形状・値の検証は `prepare_square` または
    /// `prepare_cross` の実行時に行われる。
    /// @param[in] slot スカラースロット識別子。
    /// @param[in] d2 倍精度の外部提供二乗距離行列ビュー（正方は `n x n`、クロスは `n x m`）。
    /// @return メソッドチェーン用の `*this` への参照。
    DistanceSource& DistanceSource::bind_scalar(SlotId slot, MatrixRef<double> d2)
    {
        scalars_.push_back(ScalarEntry{.slot = slot, .d2 = d2});
        return *this;
    }

    /// @brief `slot` に対する単精度スカラー二乗距離テーブル束縛を追加する。
    /// @details `SinglePrecision` モデルでは変換なしで使用され、`DoublePrecision` または
    /// `MixedPrecision` モデルでは倍精度へ拡幅される。
    /// @param[in] slot スカラースロット識別子。
    /// @param[in] d2 単精度の外部提供二乗距離行列ビュー（正方は `n x n`、クロスは `n x m`）。
    /// @return メソッドチェーン用の `*this` への参照。
    DistanceSource& DistanceSource::bind_scalar(SlotId slot, MatrixRef<float> d2)
    {
        scalars_.push_back(ScalarEntry{.slot = slot, .d2 = d2});
        return *this;
    }

    /// @brief `slot` に対する次元別の倍精度 ARD 二乗距離テーブル群を追加する。
    /// @details `MatrixRef<double>` ビューのスパンをコピーする。検証とパッキングは `prepare_*` で行われる。
    /// @param[in] slot ARD スロット識別子。
    /// @param[in] d2_per_dim 倍精度の次元別二乗距離行列ビュースパン。
    /// @return メソッドチェーン用の `*this` への参照。
    DistanceSource& DistanceSource::bind_ard(SlotId slot, std::span<const MatrixRef<double>> d2_per_dim)
    {
        ards_.push_back(
            ArdEntry{.slot = slot, .d2_per_dim = std::vector<MatrixRef<double>>(d2_per_dim.begin(), d2_per_dim.end())}
        );
        return *this;
    }

    /// @brief `slot` に対する次元別の単精度 ARD 二乗距離テーブル群を追加する。
    /// @details `SinglePrecision` モデルでは変換なしで使用され、`DoublePrecision` または
    /// `MixedPrecision` モデルでは倍精度へ拡幅される。
    /// @param[in] slot ARD スロット識別子。
    /// @param[in] d2_per_dim 単精度の次元別二乗距離行列ビュースパン。
    /// @return メソッドチェーン用の `*this` への参照。
    DistanceSource& DistanceSource::bind_ard(SlotId slot, std::span<const MatrixRef<float>> d2_per_dim)
    {
        ards_.push_back(
            ArdEntry{.slot = slot, .d2_per_dim = std::vector<MatrixRef<float>>(d2_per_dim.begin(), d2_per_dim.end())}
        );
        return *this;
    }

    /// @brief `rel_tol` 内の微小な負値・非ゼロ対角・非対称違反の修復を有効にする。
    /// @details `DistanceStoreBuilder` で `max_abs` に応じてスケーリングするため `rel_tol` を保存する。
    /// 負または非有限の値は `CheckedDistanceStore` 構築時に拒否される。
    /// @param[in] rel_tol 非負の相対許容誤差しきい値。
    /// @return メソッドチェーン用の `*this` への参照。
    DistanceSource& DistanceSource::tidy(double rel_tol)
    {
        tidy_rel_tol_ = rel_tol;
        return *this;
    }

    /// @brief 呼び出し側がテーブルの妥当性を保証する場合に、要素レベルの値検査のスキップを有効にする。
    /// @details 構造・スロット・形状・次元に関するすべての検査は引き続き有効。
    /// @param[in] skip 要素検証をスキップするなら true、完全な要素検証を行うなら false。
    /// @return メソッドチェーン用の `*this` への参照。
    DistanceSource& DistanceSource::assume_valid(bool skip) noexcept
    {
        assume_valid_ = skip;
        return *this;
    }

    // --- CheckedDistanceStore<T> ---

    /// @brief 検証済み（および必要に応じ修復済み）の `CheckedDistanceStore<T>` を支える内部ストレージ。
    /// @details スロットメタデータ、形状フラグ、下三角パックまたは密形式のスカラー二乗距離テーブル
    /// （または列優先クロスブロック）、および下三角パックまたは密形式の次元別 ARD ブロックを保持する。
    /// @tparam T 格納浮動小数点スカラー型。


    /// @brief DistanceKernel の木構造とスロットを構造記述に変換する。
    /// @tparam C 距離モード。
    /// @param[in] kernel 記述対象のカーネル。
    /// @return 構造記述。
    template <DistanceModeConcept C>
    detail::DistanceKernelDesc detail::describe_distance_kernel(const DistanceKernel<C>& kernel)
    {
        return DistanceKernelAccess::describe<C>(kernel);
    }



    namespace
    {

        /// @brief 永続化設定エラーを構築する。
        /// @param[in] message 問題の説明。
        /// @return 種別 PersistFailed(Config) の GprError。
        GprError distance_config_error(std::string_view message)
        {
            return GprError::persist_failed(PersistErrorKind::Config, std::string(message));
        }

        /// @brief 再構築中の 1 つのカーネル向けに発行されたスロットハンドル群。
        struct IssuedSlots
        {
            /// @brief スロット序数別のスカラーハンドル（スカラースロットの位置に値を保持）。
            std::vector<std::optional<ScalarDistance>> scalar;
            /// @brief スロット序数別の ARD ハンドル（ARD スロットの位置に値を保持）。
            std::vector<std::optional<ArdDistance>> ard;
        };

        /// @brief ARD 束縛の失敗を設定エラーへ写像する。
        /// @param[in] result ARD リーフ束縛の結果。
        /// @return カーネル、または設定エラー。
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

        /// @brief 外部提供リーフを新規発行スロットに束縛する。
        /// @param[in] node 記述された外部提供リーフ。
        /// @param[in] slots 発行済みスロットハンドル群。
        /// @return 単一リーフの DistanceOnly カーネル。リーフがスロット種別に適合しない場合は GprError。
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

        /// @brief 記述された 1 つのリーフ（外部提供リーフまたは座標リーフ）を再構築する。
        /// @tparam C 距離モード。
        /// @param[in] node 記述されたリーフノード。
        /// @param[in] slots 発行済みスロットハンドル群。
        /// @return 再構築された単一リーフカーネル。モードやスロットに適合しない場合は GprError。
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
            // 呼び出し側はリーフのみを渡すため、残りの種別は座標リーフである。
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

        /// @brief 記述された 1 つのリーフを独立したスタックフレームで out に再構築する。
        /// @tparam C 距離モード。
        /// @param[in] node 記述されたリーフノード。
        /// @param[in] slots 発行済みスロットハンドル群。
        /// @param[out] out 再構築されたカーネルの出力先。
        /// @param[out] status リーフがモードやスロットに適合しない場合にエラーを設定する。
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

        /// @brief 記述された合成ノードにオペランドが欠落していることを独立したスタックフレームで記録する。
        /// @param[out] status 設定エラーを設定する。
        CXXGPR_NOINLINE void fail_missing_operand(std::expected<void, GprError>& status)
        {
            status = std::unexpected(distance_config_error("composite node is missing an operand"));
        }

        /// @brief lhs 内の再構築済み左部分木を、rhs との和または積で置き換える（独立したスタックフレームで
        /// 実行）。
        /// @tparam C 距離モード。
        /// @param[in] sum 和ノードなら true、積ノードなら false。
        /// @param[in,out] lhs 入力時は再構築済み左部分木、出力時は合成カーネル。
        /// @param[in] rhs ムーブされる再構築済み右部分木。
        template <DistanceModeConcept C>
        CXXGPR_NOINLINE void join_built(
            bool sum, std::optional<DistanceKernel<C>>& lhs, std::optional<DistanceKernel<C>>&& rhs
        )
        {
            // 呼び出し側は両部分木の再構築後にのみ結合するため、ここでは両方とも値を保持している。
            if (lhs.has_value() && rhs.has_value())
            {
                lhs = sum ? (std::move(*lhs) + std::move(*rhs)) : (std::move(*lhs) * std::move(*rhs));
            }
        }

        /// @brief 記述された 1 つの部分木を out に再帰的に再構築する。
        /// @details 各ネスト階層がスタック上に保持するのは再構築済み右部分木のみであり、左部分木は
        /// out に直接再構築される。リーフ束縛・結合・エラー構築はそれぞれ独立したフレームで実行される。
        /// @tparam C 距離モード。
        /// @param[in] node 記述された部分木。
        /// @param[in] slots 発行済みスロットハンドル群。
        /// @param[out] out 再構築されたカーネルの出力先。
        /// @param[out] status 最初のエラー（モードやスロットに適合しないリーフ、またはオペランド欠落の
        /// 合成ノード）を設定する。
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

        /// @brief 記述された 1 つの部分木を再構築する。
        /// @tparam C 距離モード。
        /// @param[in] node 記述された部分木。
        /// @param[in] slots 発行済みスロットハンドル群。
        /// @return 再構築されたカーネル。リーフがモードやスロットに適合しない場合は GprError。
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

    /// @brief 構造記述から DistanceKernel を再構築し、各記述スロットに対して新規スロットを発行する。
    /// @tparam C 距離モード。
    /// @param[in] desc 構造記述。
    /// @return 再構築されたカーネル。モードまたはスロットと矛盾する場合は GprError。
    /// @retval GprErrorCode::PersistFailed リーフがスロットまたはモードに適合しない場合。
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
        // 再構築されたカーネルは、記述されたものとまったく同じスロットを同じ順序で公開しなければならない。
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
            // テーブル d2.<i> は深さ優先初出順で i 番目のスロット slots()[i] に束縛されるため、
            // 木のスロット番号はその正規順で出現しなければならない。並べ替えられた番号付けは
            // 各テーブルを誤って別のリーフに対応付けてしまう。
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

    /// @brief 供給データの構造を検証する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] source 未検証の供給データ。
    /// @param[in] is_square 訓練用供給データなら true。
    /// @return 共通のテーブル形状、または GprError。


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
