// SPDX-License-Identifier: Apache-2.0
/// @file config_json_kernel.cpp
/// @brief 座標カーネルツリーおよび距離カーネルツリーの JSON シリアライズおよびデシリアライズ。

#include "cxxgpr/kernel/leaves.hpp"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config_json_common.hpp"

namespace cxxgpr
{

    /// @brief JSON シリアライズ用に KernelSpec の AST ノードを公開する内部 friend ヘルパー。
    /// @details 内部 AST 定義を公開ヘッダへ漏らさずに、config_json.cpp が SumNode、ProductNode、
    /// および KernelLeaf バリアントを走査できるようにする。
    struct KernelSpecPersistAccess
    {
        /// @brief spec 内に格納されているルート NodeVariant を返す。
        /// @param[in] spec バリアントノードを検査するカーネル仕様。
        /// @return spec.node_ への const 参照。
        [[nodiscard]] static const KernelSpec::NodeVariant& node(const KernelSpec& spec) noexcept { return spec.node_; }

        /// @brief v が SumNode を保持していれば子ポインタを抽出し、そうでなければ {nullptr, nullptr} を返す。
        /// @param[in] v 検査対象の KernelSpec バリアントノード。
        /// @return SumNode の場合は左右の子ポインタのペア、それ以外は 2 つのヌルポインタ。
        [[nodiscard]] static std::pair<const KernelSpec*, const KernelSpec*> as_sum(
            const KernelSpec::NodeVariant& v
        ) noexcept
        {
            if (const auto* s = std::get_if<KernelSpec::SumNode>(&v))
            {
                return {s->lhs.get(), s->rhs.get()};
            }
            return {nullptr, nullptr};
        }

        /// @brief v が ProductNode を保持していれば子ポインタを抽出し、そうでなければ {nullptr, nullptr} を返す。
        /// @param[in] v 検査対象の KernelSpec バリアントノード。
        /// @return ProductNode の場合は左右の子ポインタのペア、それ以外は 2 つのヌルポインタ。
        [[nodiscard]] static std::pair<const KernelSpec*, const KernelSpec*> as_product(
            const KernelSpec::NodeVariant& v
        ) noexcept
        {
            if (const auto* p = std::get_if<KernelSpec::ProductNode>(&v))
            {
                return {p->lhs.get(), p->rhs.get()};
            }
            return {nullptr, nullptr};
        }
    };

}  // namespace cxxgpr

namespace cxxgpr::persist::detail
{
    namespace
    {
        /// @brief MaternNu 列挙値を正規の config.json 文字列トークンへ変換する。
        /// @param[in] nu Matern の滑らかさパラメータ列挙値。
        /// @return 正規の分数文字列（"1/2"、"3/2"、または "5/2"）。
        [[nodiscard]] std::string_view nu_to_str(MaternNu nu) noexcept
        {
            switch (nu)
            {
                case MaternNu::OneHalf:
                    return "1/2";
                case MaternNu::ThreeHalves:
                    return "3/2";
                case MaternNu::FiveHalves:
                    return "5/2";
            }
            return "5/2";
        }

        /// @brief 正規の Matern 滑らかさ文字列を MaternNu へパースする。
        /// @param[in] s シリアライズされた滑らかさ文字列（"1/2"、"3/2"、または "5/2"）。
        /// @return 対応する MaternNu 列挙値。未知の場合は PersistFailed(Config)。
        /// @retval GprErrorCode::PersistFailed s がサポート対象の Matern nu トークンでない場合。
        [[nodiscard]] std::expected<MaternNu, GprError> str_to_nu(std::string_view s)
        {
            if (s == "1/2")
            {
                return MaternNu::OneHalf;
            }
            if (s == "3/2")
            {
                return MaternNu::ThreeHalves;
            }
            if (s == "5/2")
            {
                return MaternNu::FiveHalves;
            }
            return std::unexpected(config_err("invalid matern nu string"));
        }

        /// @brief 単一の KernelLeaf バリアントをタグ付き config.json 表現へシリアライズする。
        /// @details 組み込みの 10 種類のリーフすべてについて、ハイパーパラメータを開区間境界とともにエンコードする。
        /// @param[in] leaf シリアライズ対象のカーネルリーフバリアント。
        /// @return リーフを表す単一キーの JSON オブジェクト。シリアライズ失敗時は GprError。
        [[nodiscard]] std::expected<nlohmann::json, GprError> encode_leaf(const KernelLeaf& leaf)
        {
            return std::visit(
                [](const auto& k) -> std::expected<nlohmann::json, GprError>
            {
                using K = std::decay_t<decltype(k)>;
                if constexpr (std::same_as<K, RbfKernel>)
                {
                    std::array<Interval, 1> ivs{Interval::default_positive()};
                    (void)k.bounds_into(ivs);
                    return nlohmann::json{
                        {"rbf", {{"length_scale", encode_bounded(k.lengthscale(), ivs[0])}}}
                    };
                }
                else if constexpr (std::same_as<K, RbfArdKernel>)
                {
                    const std::size_t np = k.num_params();
                    std::vector<Interval> ivs(np, Interval::default_positive());
                    (void)k.bounds_into(ivs);
                    const auto ls = k.lengthscales();
                    nlohmann::json arr = nlohmann::json::array();
                    for (std::size_t i = 0; i < np; ++i)
                    {
                        arr.push_back(encode_bounded(ls[i], ivs[i]));
                    }
                    return nlohmann::json{
                        {"rbf_ard", {{"length_scales", std::move(arr)}}}
                    };
                }
                else if constexpr (std::same_as<K, MaternKernel>)
                {
                    std::array<Interval, 1> ivs{Interval::default_positive()};
                    (void)k.bounds_into(ivs);
                    return nlohmann::json{
                        {"matern",
                         {{"nu", nu_to_str(k.nu())}, {"length_scale", encode_bounded(k.lengthscale(), ivs[0])}}}
                    };
                }
                else if constexpr (std::same_as<K, MaternArdKernel>)
                {
                    const std::size_t np = k.num_params();
                    std::vector<Interval> ivs(np, Interval::default_positive());
                    (void)k.bounds_into(ivs);
                    const auto ls = k.lengthscales();
                    nlohmann::json arr = nlohmann::json::array();
                    for (std::size_t i = 0; i < np; ++i)
                    {
                        arr.push_back(encode_bounded(ls[i], ivs[i]));
                    }
                    return nlohmann::json{
                        {"matern_ard", {{"nu", nu_to_str(k.nu())}, {"length_scales", std::move(arr)}}}
                    };
                }
                else if constexpr (std::same_as<K, PeriodicKernel>)
                {
                    std::array<Interval, 2> ivs{Interval::default_positive(), Interval::default_positive()};
                    (void)k.bounds_into(ivs);
                    return nlohmann::json{
                        {"periodic",
                         {{"length_scale", encode_bounded(k.lengthscale(), ivs[0])},
                                {"period", encode_bounded(k.period(), ivs[1])}}}
                    };
                }
                else if constexpr (std::same_as<K, RationalQuadraticKernel>)
                {
                    std::array<Interval, 2> ivs{Interval::default_positive(), Interval::default_positive()};
                    (void)k.bounds_into(ivs);
                    return nlohmann::json{
                        {"rq",
                         {{"length_scale", encode_bounded(k.lengthscale(), ivs[0])},
                                {"alpha", encode_bounded(k.alpha(), ivs[1])}}}
                    };
                }
                else if constexpr (std::same_as<K, RationalQuadraticArdKernel>)
                {
                    const std::size_t np = k.num_params();
                    std::vector<Interval> ivs(np, Interval::default_positive());
                    (void)k.bounds_into(ivs);
                    const auto ls = k.lengthscales();
                    nlohmann::json arr = nlohmann::json::array();
                    for (std::size_t i = 0; i + 1U < np; ++i)
                    {
                        arr.push_back(encode_bounded(ls[i], ivs[i]));
                    }
                    return nlohmann::json{
                        {"rq_ard",
                         {{"length_scales", std::move(arr)}, {"alpha", encode_bounded(k.alpha(), ivs[np - 1U])}}}
                    };
                }
                else if constexpr (std::same_as<K, ConstantKernel>)
                {
                    std::array<Interval, 1> ivs{Interval::default_positive()};
                    (void)k.bounds_into(ivs);
                    return nlohmann::json{
                        {"constant", {{"value", encode_bounded(k.constant(), ivs[0])}}}
                    };
                }
                else if constexpr (std::same_as<K, LinearKernel>)
                {
                    std::array<Interval, 1> ivs{Interval::default_positive()};
                    (void)k.bounds_into(ivs);
                    return nlohmann::json{
                        {"linear", {{"variance", encode_bounded(k.variance(), ivs[0])}}}
                    };
                }
                else if constexpr (std::same_as<K, WhiteKernel>)
                {
                    std::array<Interval, 1> ivs{Interval::default_positive()};
                    (void)k.bounds_into(ivs);
                    return nlohmann::json{
                        {"white", {{"variance", encode_bounded(k.variance(), ivs[0])}}}
                    };
                }
            }, leaf
            );
        }

        /// @brief エンコード済みの子ノードから和カーネルまたは積カーネルノードの JSON オブジェクトを構築する。
        /// @param[in] tag ノードタグ（"sum" または "product"）。
        /// @param[in] lhs エンコード済みの左子ノード（ムーブされる）。
        /// @param[in] rhs エンコード済みの右子ノード（ムーブされる）。
        /// @param[out] out ノードの JSON オブジェクトの出力先。
        CXXGPR_NOINLINE void make_composite_kernel_json(
            const char* tag, nlohmann::json&& lhs, nlohmann::json&& rhs, nlohmann::json& out
        )
        {
            out = nlohmann::json{
                {tag, {{"left", std::move(lhs)}, {"right", std::move(rhs)}}}
            };
        }

        /// @brief 過剰な深度を防止しつつ、KernelSpec ツリーを JSON へ再帰的にエンコードする。
        /// @details 各ネスト階層がスタック上に保持するのは 2 つのエンコード済み子ノードのみであり、
        /// リーフのエンコード、オブジェクト構築、およびエラー構築は独立したスタックフレームで実行する。
    }  // namespace

    /// @brief `encode_kernel_node` を実行する。
    /// @param[in] spec エンコード対象のカーネル仕様ツリーノード。
    /// @param[in] depth k_max_nesting_depth で上限管理される現在の AST 再帰深度。
    /// @param[out] out spec の JSON 表現の出力先。
    /// @param[out] err 最初の失敗を受け取るエラースロット（ネスト深度が 128 を超えた場合は
    /// PersistFailed(Config)、またはシリアライズに失敗したリーフのエラー）。
    void encode_kernel_node(const KernelSpec& spec, std::size_t depth, nlohmann::json& out, ErrorSlot& err)
    {
        if (depth > k_max_nesting_depth)
        {
            fail_config(err, "kernel nesting depth exceeds 128");
            return;
        }
        const auto& node = KernelSpecPersistAccess::node(spec);
        if (const auto* leaf = std::get_if<KernelLeaf>(&node))
        {
            produce_into(out, err, [leaf] { return encode_leaf(*leaf); });
            return;
        }
        // 二項の SumNode および ProductNode サブツリーを depth + 1 で再帰的にエンコードする。
        auto children = KernelSpecPersistAccess::as_sum(node);
        const bool is_sum = children.first != nullptr;
        if (!is_sum)
        {
            children = KernelSpecPersistAccess::as_product(node);
        }
        nlohmann::json lhs;
        encode_kernel_node(*children.first, depth + 1U, lhs, err);
        if (err.has_value())
        {
            return;
        }
        nlohmann::json rhs;
        encode_kernel_node(*children.second, depth + 1U, rhs, err);
        if (err.has_value())
        {
            return;
        }
        make_composite_kernel_json(is_sum ? "sum" : "product", std::move(lhs), std::move(rhs), out);
    }

    namespace
    {

        /// @brief カーネルリーフノード（タグが "sum" でも "product" でもないノード）をデコードする。
        /// @param[in] key ノードのタグ。
        /// @param[in] body key の配下に格納された JSON 値。
        /// @param[in] registry "custom" リーフをインスタンス化するために使用する拡張レジストリ。
        /// @return 成功時は復元されたリーフ KernelSpec、スキーマ・区間・レジストリ失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed スキーマが不正、タグが未知、またはカスタム ID が
        /// 欠落している場合。
        [[nodiscard]] std::expected<KernelSpec, GprError> decode_kernel_leaf(
            const std::string& key, const nlohmann::json& body, const PersistRegistry& /*registry*/
        )
        {
            if (!body.is_object())
            {
                return std::unexpected(config_err("kernel leaf body must be an object"));
            }

            if (key == "rbf")
            {
                if (!body.contains("length_scale"))
                {
                    return std::unexpected(config_err("rbf missing length_scale"));
                }
                auto p = decode_bounded(body["length_scale"]);
                if (!p.has_value())
                {
                    return std::unexpected(std::move(p).error());
                }
                auto k = RbfKernel::create(p->first, p->second);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            if (key == "rbf_ard" || key == "matern_ard")
            {
                if (!body.contains("length_scales") || !body["length_scales"].is_array()
                    || body["length_scales"].empty())
                {
                    return std::unexpected(config_err("ARD kernel missing length_scales array"));
                }
                std::vector<double> vals;
                std::vector<Interval> ivs;
                for (const auto& elem : body["length_scales"])
                {
                    auto p = decode_bounded(elem);
                    if (!p.has_value())
                    {
                        return std::unexpected(std::move(p).error());
                    }
                    vals.push_back(p->first);
                    ivs.push_back(p->second);
                }
                if (key == "rbf_ard")
                {
                    auto k = RbfArdKernel::create(vals, ivs);
                    if (!k.has_value())
                    {
                        return std::unexpected(std::move(k).error());
                    }
                    return KernelSpec(*k);
                }
                if (!body.contains("nu") || !body["nu"].is_string())
                {
                    return std::unexpected(config_err("matern_ard missing nu"));
                }
                auto nu = str_to_nu(body["nu"].get<std::string>());
                if (!nu.has_value())
                {
                    return std::unexpected(std::move(nu).error());
                }
                auto k = MaternArdKernel::create(vals, *nu, ivs);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            if (key == "matern")
            {
                if (!body.contains("nu") || !body["nu"].is_string() || !body.contains("length_scale"))
                {
                    return std::unexpected(config_err("matern missing nu or length_scale"));
                }
                auto nu = str_to_nu(body["nu"].get<std::string>());
                if (!nu.has_value())
                {
                    return std::unexpected(std::move(nu).error());
                }
                auto p = decode_bounded(body["length_scale"]);
                if (!p.has_value())
                {
                    return std::unexpected(std::move(p).error());
                }
                auto k = MaternKernel::create(p->first, *nu, p->second);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            if (key == "periodic")
            {
                if (!body.contains("length_scale") || !body.contains("period"))
                {
                    return std::unexpected(config_err("periodic missing length_scale or period"));
                }
                auto ls = decode_bounded(body["length_scale"]);
                if (!ls.has_value())
                {
                    return std::unexpected(std::move(ls).error());
                }
                auto per = decode_bounded(body["period"]);
                if (!per.has_value())
                {
                    return std::unexpected(std::move(per).error());
                }
                auto k = PeriodicKernel::create(ls->first, per->first, ls->second, per->second);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            if (key == "rq")
            {
                if (!body.contains("length_scale") || !body.contains("alpha"))
                {
                    return std::unexpected(config_err("rq missing length_scale or alpha"));
                }
                auto ls = decode_bounded(body["length_scale"]);
                if (!ls.has_value())
                {
                    return std::unexpected(std::move(ls).error());
                }
                auto al = decode_bounded(body["alpha"]);
                if (!al.has_value())
                {
                    return std::unexpected(std::move(al).error());
                }
                auto k = RationalQuadraticKernel::create(ls->first, al->first, ls->second, al->second);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            if (key == "rq_ard")
            {
                if (!body.contains("length_scales") || !body["length_scales"].is_array()
                    || body["length_scales"].empty() || !body.contains("alpha"))
                {
                    return std::unexpected(config_err("rq_ard missing length_scales or alpha"));
                }
                std::vector<double> vals;
                std::vector<Interval> ivs;
                for (const auto& elem : body["length_scales"])
                {
                    auto p = decode_bounded(elem);
                    if (!p.has_value())
                    {
                        return std::unexpected(std::move(p).error());
                    }
                    vals.push_back(p->first);
                    ivs.push_back(p->second);
                }
                auto al = decode_bounded(body["alpha"]);
                if (!al.has_value())
                {
                    return std::unexpected(std::move(al).error());
                }
                auto k = RationalQuadraticArdKernel::create(vals, al->first, ivs, al->second);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            if (key == "constant")
            {
                if (!body.contains("value"))
                {
                    return std::unexpected(config_err("constant missing value"));
                }
                auto p = decode_bounded(body["value"]);
                if (!p.has_value())
                {
                    return std::unexpected(std::move(p).error());
                }
                auto k = ConstantKernel::create(p->first, p->second);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            if (key == "linear" || key == "white")
            {
                if (!body.contains("variance"))
                {
                    return std::unexpected(config_err("linear/white missing variance"));
                }
                auto p = decode_bounded(body["variance"]);
                if (!p.has_value())
                {
                    return std::unexpected(std::move(p).error());
                }
                if (key == "linear")
                {
                    auto k = LinearKernel::create(p->first, p->second);
                    if (!k.has_value())
                    {
                        return std::unexpected(std::move(k).error());
                    }
                    return KernelSpec(*k);
                }
                auto k = WhiteKernel::create(p->first, p->second);
                if (!k.has_value())
                {
                    return std::unexpected(std::move(k).error());
                }
                return KernelSpec(*k);
            }
            return std::unexpected(config_err("unknown kernel node kind"));
        }

        /// @brief 和ノードまたは積ノードの本体を検証し、左右の子ノードを返す。
        /// @param[in] body "sum" または "product" タグの配下に格納された JSON 値。
        /// @param[out] err 子ノードが欠落している場合に PersistFailed(Config) を受け取るエラースロット。
        /// @return 左右の子ノードへのポインタ。err が設定された場合は 2 つのヌルポインタ。
        [[nodiscard]] CXXGPR_NOINLINE std::pair<const nlohmann::json*, const nlohmann::json*> composite_kernel_children(
            const nlohmann::json& body, ErrorSlot& err
        )
        {
            if (!body.is_object() || !body.contains("left") || !body.contains("right"))
            {
                fail_config(err, "composite kernel node missing left/right");
                return {nullptr, nullptr};
            }
            return {&body["left"], &body["right"]};
        }

        /// @brief デコード済みの左子ノード lhs を、デコード済みの右子ノードとの和または積で置き換える。
        /// @param[in] sum 和ノードなら true、積ノードなら false。
        /// @param[in,out] lhs 入力時はデコード済みの左子ノード、返却時は合成カーネル。
        /// @param[in] rhs デコード済みの右子ノード（ムーブされる）。
        CXXGPR_NOINLINE void combine_kernel_children(
            bool sum, std::optional<KernelSpec>& lhs, std::optional<KernelSpec>&& rhs
        )
        {
            // 呼び出し側は両方の子ノードがデコードされた後にのみ合成するため、ここでは両方とも値を持つ。
            if (lhs.has_value() && rhs.has_value())
            {
                lhs = sum ? (std::move(*lhs) + std::move(*rhs)) : (std::move(*lhs) * std::move(*rhs));
            }
        }

        /// @brief カーネル JSON ノードを KernelSpec ツリーへ再帰的にデコードする。
        /// @details 各ネスト階層がスタック上に保持するのはデコード済みの右子ノードのみであり、左子ノードは
        /// 直接 out へデコードされる。リーフのデコード、子探索、合成、およびエラー構築は独立したフレームで
        /// 実行する。
    }  // namespace

    /// @brief `decode_kernel_node` を実行する。
    /// @param[in] j リーフ、和、または積のカーネルノードを表す単一キーの JSON オブジェクト。
    /// @param[in] registry "custom" リーフをインスタンス化するために使用する拡張レジストリ。
    /// @param[in] depth k_max_nesting_depth で上限管理される現在の AST 再帰深度。
    /// @param[out] out 復元された KernelSpec の出力先。
    /// @param[out] err 最初の失敗を受け取るエラースロット（ネストが 128 を超えた場合、スキーマが不正な場合、
    /// カスタム ID が欠落している場合の PersistFailed、またはリーフの区間／レジストリエラー）。
    void decode_kernel_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::optional<KernelSpec>& out,
        ErrorSlot& err
    )
    {
        if (depth > k_max_nesting_depth)
        {
            fail_config(err, "kernel nesting depth exceeds 128");
            return;
        }
        if (!j.is_object() || j.size() != 1U)
        {
            fail_config(err, "kernel node must be a single-key JSON object");
            return;
        }
        const auto it = j.begin();
        const std::string& key = it.key();
        const nlohmann::json& body = it.value();

        // リーフバリアントより先に二項の和・積合成を復元する。
        if (key != "sum" && key != "product")
        {
            produce_into(out, err, [&] { return decode_kernel_leaf(key, body, registry); });
            return;
        }
        const auto [left, right] = composite_kernel_children(body, err);
        if (err.has_value())
        {
            return;
        }
        decode_kernel_node(*left, registry, depth + 1U, out, err);
        if (err.has_value())
        {
            return;
        }
        std::optional<KernelSpec> rhs;
        decode_kernel_node(*right, registry, depth + 1U, rhs, err);
        if (err.has_value())
        {
            return;
        }
        combine_kernel_children(key == "sum", out, std::move(rhs));
    }

    /// @brief persist_id() と persist_state_json() を実装するユーザー定義変換をシリアライズする。
    /// @tparam CustomTransformT 入力または出力変換のインターフェース型。
    /// @param[in] t シリアライズ対象のカスタム変換インスタンス。
    /// @return JSON オブジェクト {"custom": {"persist_id": ..., "state": ...}}。永続化不可の場合は GprError。

    namespace
    {
        /// @brief 記述済み DistanceKernel ツリーの距離指定リーフまたは座標リーフをエンコードする。
        /// @param[in] node 記述済みのリーフノード。
        /// @param[out] out リーフの JSON の出力先。
        /// @param[out] err リーフが欠落しているか永続化不可の場合に失敗を受け取るエラースロット。
        CXXGPR_NOINLINE void encode_distance_leaf(
            const cxxgpr::detail::DistanceNodeDesc& node, nlohmann::json& out, ErrorSlot& err
        )
        {
            if (!node.leaf.has_value())
            {
                fail_config(err, "distance kernel leaf is missing");
                return;
            }
            auto leaf = encode_leaf(*node.leaf);
            if (!leaf.has_value())
            {
                err.emplace(std::move(leaf).error());
                return;
            }
            if (node.kind == cxxgpr::detail::DistanceNodeDesc::Kind::Coord)
            {
                out = std::move(*leaf);
                return;
            }
            out = nlohmann::json{
                {"distance", {{"slot", node.slot}, {"leaf", std::move(*leaf)}}}
            };
        }

    }  // namespace

    /// @brief 記述済み DistanceKernel サブツリーを JSON へ再帰的にエンコードする。
    /// @details 各ネスト階層がスタック上に保持するのは 2 つのエンコード済み子ノードのみであり、
    /// リーフのエンコード、オブジェクト構築、およびエラー構築は独立したフレームで実行する。
    /// @param[in] node 記述済みのサブツリー。
    /// @param[in] depth k_max_nesting_depth で上限管理される現在の再帰深度。
    /// @param[out] out サブツリーの JSON の出力先。
    /// @param[out] err 最初の失敗を受け取るエラースロット（永続化不可のリーフ、または
    /// ネストが深すぎる場合）。
    void encode_distance_node(
        const cxxgpr::detail::DistanceNodeDesc& node, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        using Kind = cxxgpr::detail::DistanceNodeDesc::Kind;
        if (depth > k_max_nesting_depth)
        {
            fail_config(err, "kernel nesting depth exceeds 128");
            return;
        }
        if (node.kind == Kind::Supplied || node.kind == Kind::Coord)
        {
            encode_distance_leaf(node, out, err);
            return;
        }
        nlohmann::json lhs;
        encode_distance_node(*node.lhs, depth + 1U, lhs, err);
        if (err.has_value())
        {
            return;
        }
        nlohmann::json rhs;
        encode_distance_node(*node.rhs, depth + 1U, rhs, err);
        if (err.has_value())
        {
            return;
        }
        make_composite_kernel_json(node.kind == Kind::Sum ? "sum" : "product", std::move(lhs), std::move(rhs), out);
    }

    namespace
    {

        /// @brief 距離ツリーリーフのカーネル JSON（単一のカーネルリーフでなければならない）をデコードする。
        /// @param[in] leaf_json リーフのカーネル JSON ノード。
        /// @param[in] registry カスタムリーフを再生成するために使用するレジストリ。
        /// @return カーネルリーフ。スキーマ／レジストリ失敗時、またはノードが複合ノードの場合は GprError。
        [[nodiscard]] std::expected<KernelLeaf, GprError> decode_distance_leaf_kernel(
            const nlohmann::json& leaf_json, const PersistRegistry& registry
        )
        {
            std::optional<KernelSpec> spec;
            ErrorSlot err;
            decode_kernel_node(leaf_json, registry, 0U, spec, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }
            const auto* leaf =
                spec.has_value() ? std::get_if<KernelLeaf>(&KernelSpecPersistAccess::node(*spec)) : nullptr;
            if (leaf == nullptr)
            {
                return std::unexpected(config_err("a distance leaf must be a single kernel leaf"));
            }
            return *leaf;
        }

        /// @brief decode_distance_leaf() が見つけた和ノードまたは積ノードの子要素。
        struct DistanceChildren
        {
            /// @brief 左子ノード。複合ノードでない場合は null。
            const nlohmann::json* left = nullptr;
            /// @brief 右子ノード。複合ノードでない場合は null。
            const nlohmann::json* right = nullptr;
            /// @brief "sum" ノードなら true、"product" ノードなら false。
            bool sum = false;
        };

        /// @brief 複合ノード以外の距離ツリーノードをデコードするか、複合ノードの子要素を取得する。
        /// @param[in] j JSON ノード（和、積、距離リーフ、または座標リーフ）。
        /// @param[in] registry カスタムリーフを再生成するために使用するレジストリ。
        /// @param[out] children j が有効な "sum" または "product" ノードの場合の子要素（それ以外は null のまま）。
        /// @return 記述済みリーフノード、j が複合ノードの場合はヌルポインタ、スキーマまたはレジストリ失敗時は
        /// GprError。
        [[nodiscard]] std::expected<std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc>, GprError>
            decode_distance_leaf(const nlohmann::json& j, const PersistRegistry& registry, DistanceChildren& children)
        {
            using Kind = cxxgpr::detail::DistanceNodeDesc::Kind;
            if (!j.is_object() || j.size() != 1U)
            {
                return std::unexpected(config_err("kernel node must be a single-key JSON object"));
            }
            const auto it = j.begin();
            const std::string& key = it.key();
            const nlohmann::json& body = it.value();
            if (key == "sum" || key == "product")
            {
                if (!body.is_object() || !body.contains("left") || !body.contains("right"))
                {
                    return std::unexpected(config_err("composite kernel node missing left/right"));
                }
                // 子要素を呼び出し側へ渡し、呼び出し側でデコードする。
                children = DistanceChildren{.left = &body["left"], .right = &body["right"], .sum = key == "sum"};
                return nullptr;
            }
            auto node = std::make_shared<cxxgpr::detail::DistanceNodeDesc>();
            if (key == "distance")
            {
                if (!body.is_object() || !body.contains("slot") || !body["slot"].is_number_unsigned()
                    || !body.contains("leaf"))
                {
                    return std::unexpected(config_err("distance node needs an unsigned slot and a leaf"));
                }
                auto leaf = decode_distance_leaf_kernel(body["leaf"], registry);
                if (!leaf.has_value())
                {
                    return std::unexpected(std::move(leaf).error());
                }
                node->kind = Kind::Supplied;
                node->slot = body["slot"].get<std::size_t>();
                node->leaf = std::move(*leaf);
                return node;
            }
            auto leaf = decode_distance_leaf_kernel(j, registry);
            if (!leaf.has_value())
            {
                return std::unexpected(std::move(leaf).error());
            }
            node->kind = Kind::Coord;
            node->leaf = std::move(*leaf);
            return node;
        }

        /// @brief デコード済みの子ノードから記述済みの和ノードまたは積ノードを構築する。
        /// @param[in] sum 和ノードなら true、積ノードなら false。
        /// @param[in] lhs デコード済みの左子ノード（ムーブされる）。
        /// @param[in] rhs デコード済みの右子ノード（ムーブされる）。
        /// @param[out] out 複合ノードの出力先。
        CXXGPR_NOINLINE void make_distance_composite(
            bool sum,
            std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc>&& lhs,
            std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc>&& rhs,
            std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc>& out
        )
        {
            using Kind = cxxgpr::detail::DistanceNodeDesc::Kind;
            auto node = std::make_shared<cxxgpr::detail::DistanceNodeDesc>();
            node->kind = sum ? Kind::Sum : Kind::Product;
            node->lhs = std::move(lhs);
            node->rhs = std::move(rhs);
            out = std::move(node);
        }

        /// @brief 単一のカーネル JSON ノードを記述済み DistanceKernel サブツリーへ再帰的にデコードする。
        /// @details 各ネスト階層がスタック上に保持するのは 2 つのデコード済み子ノードのみであり、ノードのデコード、
    }  // namespace

    /// @brief 複合ノード構築、およびエラー構築は独立したフレームで実行する。
    /// @param[in] j JSON ノード（和、積、距離リーフ、または座標リーフ）。
    /// @param[in] registry カスタムリーフを再生成するために使用するレジストリ。
    /// @param[in] depth k_max_nesting_depth で上限管理される現在の再帰深度。
    /// @param[out] out 記述済みサブツリーの出力先。
    /// @param[out] err 最初のスキーマ・深度・レジストリエラーを受け取るエラースロット。
    void decode_distance_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc>& out,
        ErrorSlot& err
    )
    {
        if (depth > k_max_nesting_depth)
        {
            fail_config(err, "kernel nesting depth exceeds 128");
            return;
        }
        DistanceChildren children;
        produce_into(out, err, [&] { return decode_distance_leaf(j, registry, children); });
        if (err.has_value() || children.left == nullptr)
        {
            return;
        }
        std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc> lhs;
        decode_distance_node(*children.left, registry, depth + 1U, lhs, err);
        if (err.has_value())
        {
            return;
        }
        std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc> rhs;
        decode_distance_node(*children.right, registry, depth + 1U, rhs, err);
        if (err.has_value())
        {
            return;
        }
        make_distance_composite(children.sum, std::move(lhs), std::move(rhs), out);
    }

}  // namespace cxxgpr::persist::detail
