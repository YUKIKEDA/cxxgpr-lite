// SPDX-License-Identifier: Apache-2.0
/// @file spec.cpp
/// @brief KernelSpec 式木の合成およびパラメータ走査の実装。
/// @details 深さ優先のパラメータ平坦化、コピーオンライトによるアトミックなパラメータ更新、
/// 開区間の集約、CoordMode 束の合成、およびコンパイルディスパッチを実装します。
#include "cxxgpr/kernel/spec.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/kernel/compiled.hpp"

#include <optional>
#include <utility>

#include "core/noinline.hpp"
#include "kernel/leaf_eval.hpp"

namespace cxxgpr
{

// ~KernelSpec() をユーザー宣言にした後、呼び出し元のネストされた std::variant::_M_index で発生する
// GCC 14 -O3 -Wmaybe-uninitialized の誤検知を避けるため、default コピー／ムーブメンバをアウトオブライン定義します。
#if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    /// @brief 子部分木を共有してカーネル仕様をコピー構築します。
    /// @param[in] other コピー元のカーネル仕様。
    KernelSpec::KernelSpec(const KernelSpec& other) = default;

    /// @brief カーネル仕様をムーブ構築します。
    /// @param[in,out] other ムーブ元のカーネル仕様。
    KernelSpec::KernelSpec(KernelSpec&& other) noexcept = default;

    /// @brief カーネル仕様をコピー代入します。
    /// @param[in] other コピー元のカーネル仕様。
    /// @return `*this` への参照。
    KernelSpec& KernelSpec::operator=(const KernelSpec& other) = default;

    /// @brief カーネル仕様をムーブ代入します。
    /// @param[in,out] other ムーブ元のカーネル仕様。
    /// @return `*this` への参照。
    KernelSpec& KernelSpec::operator=(KernelSpec&& other) noexcept = default;
#if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic pop
#endif

    /// @brief 深い木でスタックオーバーフローを起こさないよう、明示的なキューを用いて合成部分木を反復的に破棄します。
    KernelSpec::~KernelSpec() noexcept
    {
        if (!std::holds_alternative<SumNode>(node_) && !std::holds_alternative<ProductNode>(node_))
        {
            return;
        }
        try
        {
            std::vector<std::shared_ptr<const KernelSpec>> work;
            auto push_unique = [&work](std::shared_ptr<const KernelSpec>& child)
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
            if (auto* s = std::get_if<SumNode>(&node_))
            {
                push_unique(s->lhs);
                push_unique(s->rhs);
            }
            else if (auto* p = std::get_if<ProductNode>(&node_))
            {
                push_unique(p->lhs);
                push_unique(p->rhs);
            }
            while (!work.empty())
            {
                auto cur = std::move(work.back());
                work.pop_back();
                if (const auto* s = std::get_if<SumNode>(&cur->node_))
                {
                    push_unique(s->lhs);
                    push_unique(s->rhs);
                }
                else if (const auto* p = std::get_if<ProductNode>(&cur->node_))
                {
                    push_unique(p->lhs);
                    push_unique(p->rhs);
                }
            }
        }
        catch (...)
        {
            // ベストエフォートの反復破棄。残存リンクはデフォルトのメンバ破棄にフォールバックします。
            return;
        }
    }

    namespace
    {

        /// @brief 2つの子ノードの CoordMode 要件を合成ノードの要件へ結合します。
        /// @details CoordMode::Either が単位元として機能し、Dist と Points を結合すると
        /// CoordMode::Mixed になります。
        /// @param[in] a 左の子部分木の座標モード。
        /// @param[in] b 右の子部分木の座標モード。
        /// @return 両部分木をカバーする結合後の CoordMode。
        [[nodiscard]] CoordMode combine_coord_mode(CoordMode a, CoordMode b) noexcept
        {
            // Either（Constant/White）は独自の入力表現制約を課しません。
            if (a == b)
            {
                return a;
            }
            if (a == CoordMode::Either)
            {
                return b;
            }
            if (b == CoordMode::Either)
            {
                return a;
            }
            return CoordMode::Mixed;
        }

        /// @brief リーフの対数空間パラメータ取得を detail::leaf_get_params に委譲します。
        /// @details KernelSpecAccess に対する一貫したバリアントディスパッチを維持します。
        /// @param[in] leaf 照会対象のカーネルリーフバリアント。
        /// @param[out] out サイズ detail::leaf_num_params(leaf) の出力先スパン。
        /// @return 成功時は空の `expected`、失敗時はリーフからの `GprError`。
        /// @retval GprErrorCode::LengthMismatch `out.size()` がリーフのパラメータ数と一致しない場合。
        [[nodiscard]] std::expected<void, GprError> leaf_get_params(const KernelLeaf& leaf, std::span<double> out)
        {
            return detail::leaf_get_params(leaf, out);
        }

        /// @brief リーフの開区間取得を detail::leaf_bounds_into に委譲します。
        /// @details KernelSpecAccess に対する一貫したバリアントディスパッチを維持します。
        /// @param[in] leaf 照会対象のカーネルリーフバリアント。
        /// @param[out] out サイズ detail::leaf_num_params(leaf) の出力先スパン。
        /// @return 成功時は空の `expected`、失敗時はリーフからの `GprError`。
        /// @retval GprErrorCode::LengthMismatch `out.size()` がリーフのパラメータ数と一致しない場合。
        [[nodiscard]] std::expected<void, GprError> leaf_bounds_into(const KernelLeaf& leaf, std::span<Interval> out)
        {
            return detail::leaf_bounds_into(leaf, out);
        }

        /// @brief 独立したスタックフレーム内で1つのリーフの対数空間パラメータを `offset` 位置に書き込みます。
        /// @details リーフ照会の一時オブジェクト std::expected を再帰走査のスタックフレーム外に分離します。
        /// @param[in] leaf 照会対象のカーネルリーフバリアント。
        /// @param[out] out 平坦化された全出力パラメータスパン。
        /// @param[in] offset `out` における `leaf` 先頭パラメータのインデックス。
        /// @param[out] status リーフ照会が失敗した際にエラーが設定されます。
        /// @return `leaf` のパラメータ直後のオフセット。
        CXXGPR_NOINLINE std::size_t fill_leaf_params(
            const KernelLeaf& leaf, std::span<double> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            status = leaf_get_params(leaf, out.subspan(offset, count));
            return offset + count;
        }

        /// @brief 独立したスタックフレーム内で1つのリーフの開区間を `offset` 位置に書き込みます。
        /// @details リーフ照会の一時オブジェクト std::expected を再帰走査のスタックフレーム外に分離します。
        /// @param[in] leaf 照会対象のカーネルリーフバリアント。
        /// @param[out] out 平坦化された全出力区間スパン。
        /// @param[in] offset `out` における `leaf` 先頭区間のインデックス。
        /// @param[out] status リーフ照会が失敗した際にエラーが設定されます。
        /// @return `leaf` の区間直後のオフセット。
        CXXGPR_NOINLINE std::size_t fill_leaf_bounds(
            const KernelLeaf& leaf, std::span<Interval> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            status = leaf_bounds_into(leaf, out.subspan(offset, count));
            return offset + count;
        }

        /// @brief 独立したスタックフレーム内で対数空間パラメータを置き換えた1つのリーフのコピーを作成します。
        /// @details 変更前にリーフを複製するため、スライスが拒否されても共有木は一切変更されません。
        /// @param[in] leaf 元のカーネルリーフ。
        /// @param[in] params 平坦化された全入力パラメータスパン。
        /// @param[in,out] offset `params` における `leaf` 先頭パラメータのインデックス。成功時はその直後まで進めます。
        /// @param[out] status リーフがスライスを拒否した際にエラーが設定されます。
        /// @return 更新されたリーフ仕様。`status` にエラーが設定された場合は `std::nullopt`。
        [[nodiscard]] CXXGPR_NOINLINE std::optional<KernelSpec> update_leaf_params(
            const KernelLeaf& leaf,
            std::span<const double> params,
            std::size_t& offset,
            std::expected<void, GprError>& status
        )
        {
            KernelLeaf copy = leaf;
            const std::size_t count = detail::leaf_num_params(copy);
            auto res = std::visit([sub = params.subspan(offset, count)](auto& typed_leaf) {
                return typed_leaf.set_params(sub);
            }, copy);
            if (!res.has_value())
            {
                status = std::unexpected(std::move(res).error());
                return std::nullopt;
            }
            offset += count;
            return KernelSpec(std::move(copy));
        }

        /// @brief 独立したスタックフレーム内で2つの更新済み部分木を和または積ノードへ結合します。
        /// @param[in] sum 和ノードなら `true`、積ノードなら `false`。
        /// @param[in] lhs ムーブ元となる更新済みの左部分木。
        /// @param[in] rhs ムーブ元となる更新済みの右部分木。
        /// @return 合成されたカーネル仕様。
        [[nodiscard]] CXXGPR_NOINLINE std::optional<KernelSpec> join_updated(
            bool sum, KernelSpec&& lhs, KernelSpec&& rhs
        )
        {
            return sum ? KernelSpec::sum(std::move(lhs), std::move(rhs))
                       : KernelSpec::product(std::move(lhs), std::move(rhs));
        }

    }  // namespace

    /// @brief パラメータおよびバインディング照会のために KernelSpec 木を走査する内部フレンドヘルパー。
    /// @details 公開ヘッダに内部木ノードを露出させずに、再帰的な深さ優先ASTウォーカーを
    /// カプセル化します。
    struct KernelSpecAccess
    {
        /// @brief `offset` から平坦化された対数空間パラメータを再帰的に書き込みます。
        /// @details `status` がエラー状態になった時点で後続の部分木を短絡スキップします。
        /// @param[in] spec 走査対象の部分木ルート仕様。
        /// @param[out] out 平坦化された全出力パラメータスパン。
        /// @param[in] offset この部分木に対する `out` 内の開始インデックス。
        /// @param[in,out] status いずれかのリーフパラメータ照会が失敗した場合に更新される入出力ステータス。
        /// @return この部分木のパラメータ直後の更新済みオフセット。
        static std::size_t fill_params(
            const KernelSpec& spec, std::span<double> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            if (!status.has_value())
            {
                return offset;
            }
            // パラメータオフセットが正規順序を保つよう、深さ優先・左から右の順で走査します。
            if (const auto* leaf = std::get_if<KernelLeaf>(&spec.node_))
            {
                return fill_leaf_params(*leaf, out, offset, status);
            }
            if (const auto* s = std::get_if<KernelSpec::SumNode>(&spec.node_))
            {
                offset = fill_params(*s->lhs, out, offset, status);
                return fill_params(*s->rhs, out, offset, status);
            }
            const auto& p = std::get<KernelSpec::ProductNode>(spec.node_);
            offset = fill_params(*p.lhs, out, offset, status);
            return fill_params(*p.rhs, out, offset, status);
        }

        /// @brief `offset` から平坦化されたパラメータ開区間を再帰的に書き込みます。
        /// @details `status` がエラー状態になった時点で後続の部分木を短絡スキップします。
        /// @param[in] spec 走査対象の部分木ルート仕様。
        /// @param[out] out 平坦化された全出力区間スパン。
        /// @param[in] offset この部分木に対する `out` 内の開始インデックス。
        /// @param[in,out] status いずれかのリーフ境界照会が失敗した場合に更新される入出力ステータス。
        /// @return この部分木の区間直後の更新済みオフセット。
        static std::size_t fill_bounds(
            const KernelSpec& spec, std::span<Interval> out, std::size_t offset, std::expected<void, GprError>& status
        )
        {
            if (!status.has_value())
            {
                return offset;
            }
            // 平坦化パラメータインデックスと一致するよう、深さ優先・左から右の順で走査します。
            if (const auto* leaf = std::get_if<KernelLeaf>(&spec.node_))
            {
                return fill_leaf_bounds(*leaf, out, offset, status);
            }
            if (const auto* s = std::get_if<KernelSpec::SumNode>(&spec.node_))
            {
                offset = fill_bounds(*s->lhs, out, offset, status);
                return fill_bounds(*s->rhs, out, offset, status);
            }
            const auto& p = std::get<KernelSpec::ProductNode>(spec.node_);
            offset = fill_bounds(*p.lhs, out, offset, status);
            return fill_bounds(*p.rhs, out, offset, status);
        }

        /// @brief 更新された対数空間リーフパラメータを持つ新しい KernelSpec 部分木を構築します。
        /// @details コピーオンライト走査を行うため、検証失敗時は元の共有ASTノードを変更せずに
        /// 中断します。
        /// @param[in] spec 元の部分木ルート仕様。
        /// @param[in] params 平坦化された全入力パラメータスパン。
        /// @param[in,out] offset `params` 内の現在位置を追跡する入出力カーソル。
        /// @return 更新された KernelSpec 部分木、またはいずれかのリーフがスライスを拒否した場合は `GprError`。
        /// @retval GprErrorCode::NonFiniteInput いずれかの対数空間パラメータがNaNまたは無限大の場合。
        /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかの値がリーフの境界外に出た場合。
        static std::expected<KernelSpec, GprError> with_updated_params(
            const KernelSpec& spec, std::span<const double> params, std::size_t& offset
        )
        {
            std::expected<void, GprError> status;
            auto updated = update_params_node(spec, params, offset, status);
            if (!updated.has_value())
            {
                return std::unexpected(std::move(status).error());
            }
            return std::move(*updated);
        }

        /// @brief 更新された対数空間リーフパラメータを持つ KernelSpec 部分木を再帰的に構築します。
        /// @details 各ネスト階層はスタック上に2つの更新済み部分木のみを保持し、リーフ更新・結合・エラー処理は
        /// それぞれ独立したフレームで実行します。訪問した各リーフは変更前に複製されるため、
        /// 失敗時も元の共有ノードは変更されません。
        /// @param[in] spec 元の部分木ルート仕様。
        /// @param[in] params 平坦化された全入力パラメータスパン。
        /// @param[in,out] offset `params` 内の現在位置を追跡する入出力カーソル。
        /// @param[out] status スライスを拒否した最初のリーフのエラーが設定されます。
        /// @return 更新された部分木。`status` がエラーを保持する場合に限り `std::nullopt`。
        static std::optional<KernelSpec> update_params_node(
            const KernelSpec& spec,
            std::span<const double> params,
            std::size_t& offset,
            std::expected<void, GprError>& status
        )
        {
            if (const auto* leaf = std::get_if<KernelLeaf>(&spec.node_))
            {
                return update_leaf_params(*leaf, params, offset, status);
            }
            const auto* s = std::get_if<KernelSpec::SumNode>(&spec.node_);
            const auto* p = (s == nullptr) ? &std::get<KernelSpec::ProductNode>(spec.node_) : nullptr;
            const KernelSpec& lhs_spec = (s != nullptr) ? *s->lhs : *p->lhs;
            const KernelSpec& rhs_spec = (s != nullptr) ? *s->rhs : *p->rhs;
            auto lhs = update_params_node(lhs_spec, params, offset, status);
            if (!lhs.has_value())
            {
                return std::nullopt;
            }
            auto rhs = update_params_node(rhs_spec, params, offset, status);
            if (!rhs.has_value())
            {
                return std::nullopt;
            }
            return join_updated(s != nullptr, std::move(*lhs), std::move(*rhs));
        }

        /// @brief 深さ優先・左から右のリーフ順で ParameterBinding エントリを再帰的に出力します。
        /// @details 単調増加する `leaf_id` とグローバルパラメータインデックスを割り当てます。
        /// @param[in] spec 部分木ルート仕様。
        /// @param[in,out] next_leaf_id リーフを1つ訪問するごとにインクリメントされる入出力リーフカウンタ。
        /// @param[in,out] next_param_idx パラメータ1つごとにインクリメントされる入出力グローバルパラメータカウンタ。
        /// @param[in,out] out ParameterBinding 記述子を受け取る出力先ベクタ。
        static void collect_bindings(
            const KernelSpec& spec,
            std::size_t& next_leaf_id,
            std::size_t& next_param_idx,
            std::vector<ParameterBinding>& out
        )
        {
            // 正規の深さ優先リーフIDおよび連続したローカルパラメータインデックスを割り当てます。
            if (const auto* leaf = std::get_if<KernelLeaf>(&spec.node_))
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
            if (const auto* s = std::get_if<KernelSpec::SumNode>(&spec.node_))
            {
                collect_bindings(*s->lhs, next_leaf_id, next_param_idx, out);
                collect_bindings(*s->rhs, next_leaf_id, next_param_idx, out);
                return;
            }
            const auto& p = std::get<KernelSpec::ProductNode>(spec.node_);
            collect_bindings(*p.lhs, next_leaf_id, next_param_idx, out);
            collect_bindings(*p.rhs, next_leaf_id, next_param_idx, out);
        }
    };

    /// @brief 任意の組み込みまたはカスタムカーネルリーフからリーフ仕様を構築します。
    /// @details `leaf` を基底の `NodeVariant` へムーブします。
    /// @param[in] leaf 組み込みまたはカスタムカーネルリーフ値。
    KernelSpec::KernelSpec(KernelLeaf leaf) : node_(std::move(leaf)) {}


    /// @brief 2つのカーネル仕様の和を構築します。
    /// @details 共有不変の子ノードを確保し、`SumNode` でラップします。
    /// @param[in] lhs 左辺の加数カーネル。
    /// @param[in] rhs 右辺の加数カーネル。
    /// @return `lhs + rhs` を表す合成 KernelSpec。
    KernelSpec KernelSpec::sum(KernelSpec lhs, KernelSpec rhs)
    {
        auto lhs_ptr = std::make_shared<const KernelSpec>(std::move(lhs));
        auto rhs_ptr = std::make_shared<const KernelSpec>(std::move(rhs));
        SumNode node{.lhs = std::move(lhs_ptr), .rhs = std::move(rhs_ptr)};
        return {InternalTag{}, std::move(node)};
    }

    /// @brief 2つのカーネル仕様の積を構築します。
    /// @details 共有不変の子ノードを確保し、`ProductNode` でラップします。
    /// @param[in] lhs 左辺の因数カーネル。
    /// @param[in] rhs 右辺の因数カーネル。
    /// @return `lhs * rhs` を表す合成 KernelSpec。
    KernelSpec KernelSpec::product(KernelSpec lhs, KernelSpec rhs)
    {
        auto lhs_ptr = std::make_shared<const KernelSpec>(std::move(lhs));
        auto rhs_ptr = std::make_shared<const KernelSpec>(std::move(rhs));
        ProductNode node{.lhs = std::move(lhs_ptr), .rhs = std::move(rhs_ptr)};
        return {InternalTag{}, std::move(node)};
    }

    /// @brief 木全体に含まれる対数空間ハイパーパラメータの総数を返します。
    /// @details リーフ、和ノード、積ノードにわたって再帰的にパラメータ数を合計します。
    /// @return ハイパーパラメータ総数。
    std::size_t KernelSpec::num_params() const noexcept
    {
        if (const auto* leaf = std::get_if<KernelLeaf>(&node_))
        {
            return detail::leaf_num_params(*leaf);
        }
        if (const auto* s = std::get_if<SumNode>(&node_))
        {
            return s->lhs->num_params() + s->rhs->num_params();
        }
        if (const auto* p = std::get_if<ProductNode>(&node_))
        {
            return p->lhs->num_params() + p->rhs->num_params();
        }
        return 0;
    }

    /// @brief 深さ優先・左から右のリーフ順で平坦化された対数空間ハイパーパラメータを書き込みます。
    /// @details 再帰的な深さ優先走査をディスパッチする前に `out` の長さを検証します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致またはリーフ失敗時は `GprError`。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> KernelSpec::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), num_params(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::expected<void, GprError> status{};
        KernelSpecAccess::fill_params(*this, out, 0, status);
        return status;
    }

    /// @brief 対数空間 `params` から全リーフパラメータをアトミックに更新します。
    /// @details 入力長を検証し、コピーオンライトで完全な置換木を構築した上で、
    /// すべてのリーフが新しい値を受理した場合のみ `*this` にコミットします。
    /// @param[in] params 長さ `num_params()` の無制約対数空間パラメータ入力スパン。
    /// @return 成功時は空の `expected`、いずれかの検証ステップが失敗した場合は `GprError`。
    /// @retval GprErrorCode::LengthMismatch `params.size() != num_params()` の場合。
    /// @retval GprErrorCode::NonFiniteInput いずれかの対数空間パラメータがNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかのパラメータがリーフの開区間外に出た場合。
    std::expected<void, GprError> KernelSpec::set_params(std::span<const double> params)
    {
        if (auto cnt = require_count(params.size(), num_params(), "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        // 失敗時のアトミックなロールバックを保証するため、`*this` を置き換える前に完全な更新木を構築します。
        std::size_t offset = 0;
        auto updated = KernelSpecAccess::with_updated_params(*this, params, offset);
        if (!updated.has_value())
        {
            return std::unexpected(std::move(updated).error());
        }
        *this = std::move(*updated);
        return {};
    }

    /// @brief 深さ優先・左から右のリーフ順で平坦化された開区間を書き込みます。
    /// @details 正規パラメータ順で木を走査する前に `out` の長さを検証します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致またはリーフ失敗時は `GprError`。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> KernelSpec::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), num_params(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::expected<void, GprError> status{};
        KernelSpecAccess::fill_bounds(*this, out, 0, status);
        return status;
    }

    /// @brief 深さ優先・左から右の順で平坦化されたパラメータ対リーフのバインディングを返します。
    /// @details バインディングを収集する前に、厳密なベクタ容量 `num_params()` を事前確保します。
    /// @return 平坦化パラメータ順に一致する ParameterBinding 記述子のベクタ。
    std::vector<ParameterBinding> KernelSpec::parameter_bindings() const
    {
        std::vector<ParameterBinding> bindings;
        bindings.reserve(num_params());
        std::size_t next_leaf_id = 0;
        std::size_t next_param_idx = 0;
        KernelSpecAccess::collect_bindings(*this, next_leaf_id, next_param_idx, bindings);
        return bindings;
    }

    /// @brief 木全体が必要とする入力座標モードを返します。
    /// @details 左右の部分木の CoordMode 要件を再帰的に結合します。
    /// @return 式木全体の集約 CoordMode。
    CoordMode KernelSpec::coord_mode() const noexcept
    {
        if (const auto* leaf = std::get_if<KernelLeaf>(&node_))
        {
            return detail::leaf_coord_mode(*leaf);
        }
        if (const auto* s = std::get_if<SumNode>(&node_))
        {
            return combine_coord_mode(s->lhs->coord_mode(), s->rhs->coord_mode());
        }
        if (const auto* p = std::get_if<ProductNode>(&node_))
        {
            return combine_coord_mode(p->lhs->coord_mode(), p->rhs->coord_mode());
        }
        return CoordMode::Either;
    }

    /// @brief この仕様をスカラー型 `T` 向けの結合平坦化済み実行カーネルへコンパイルします。
    /// @details `CompiledKernel<T>::from_spec(*this)` に委譲します。
    /// @tparam T カーネル評価スカラー型（`double` または `float`）。
    /// @return 実行層の `CompiledKernel<T>`。
    template <KernelScalarConcept T> CompiledKernel<T> KernelSpec::compile() const
    {
        return CompiledKernel<T>::from_spec(*this);
    }

    template CompiledKernel<double> KernelSpec::compile<double>() const;
    template CompiledKernel<float> KernelSpec::compile<float>() const;

    /// @brief 2つのカーネル仕様を加算により結合します。
    /// @details 両オペランドを `KernelSpec::sum()` へムーブします。
    /// @param[in] lhs 左辺の加数カーネル。
    /// @param[in] rhs 右辺の加数カーネル。
    /// @return 合成和 KernelSpec。
    KernelSpec operator+(KernelSpec lhs, KernelSpec rhs)
    {
        return KernelSpec::sum(std::move(lhs), std::move(rhs));
    }

    /// @brief 2つのカーネル仕様を乗算により結合します。
    /// @details 両オペランドを `KernelSpec::product()` へムーブします。
    /// @param[in] lhs 左辺の因数カーネル。
    /// @param[in] rhs 右辺の因数カーネル。
    /// @return 合成積 KernelSpec。
    KernelSpec operator*(KernelSpec lhs, KernelSpec rhs)
    {
        return KernelSpec::product(std::move(lhs), std::move(rhs));
    }

}  // namespace cxxgpr
