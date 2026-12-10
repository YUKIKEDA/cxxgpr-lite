// SPDX-License-Identifier: Apache-2.0
/// @file config_json_kernel.cpp
/// @brief JSON serialization and deserialization for coordinate and distance kernel trees.

#include "config_json_common.hpp"

#include "cxxgpr/kernel/leaves.hpp"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cxxgpr
{

    /// @brief Internal friend helper exposing KernelSpec AST nodes for JSON serialization.
    /// @details Allows config_json.cpp to traverse SumNode, ProductNode, and KernelLeaf variants without
    /// leaking internal AST definitions into public headers.
    struct KernelSpecPersistAccess
    {
        /// @brief Returns the root NodeVariant stored inside spec.
        /// @param[in] spec Kernel specification whose variant node is inspected.
        /// @return Constant reference to spec.node_.
        [[nodiscard]] static const KernelSpec::NodeVariant& node(const KernelSpec& spec) noexcept { return spec.node_; }

        /// @brief Extracts child pointers if v holds a SumNode, or {nullptr, nullptr} otherwise.
        /// @param[in] v KernelSpec variant node to inspect.
        /// @return Pair of left and right child pointers for SumNode, or two null pointers.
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

        /// @brief Extracts child pointers if v holds a ProductNode, or {nullptr, nullptr} otherwise.
        /// @param[in] v KernelSpec variant node to inspect.
        /// @return Pair of left and right child pointers for ProductNode, or two null pointers.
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
        /// @brief Maps MaternNu enum value to its canonical config.json string token.
        /// @param[in] nu Matern smoothness parameter enum.
        /// @return Canonical fraction string ("1/2", "3/2", or "5/2").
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

        /// @brief Parses canonical Matern smoothness string into MaternNu.
        /// @param[in] s Serialized smoothness string ("1/2", "3/2", or "5/2").
        /// @return Matching MaternNu enum value, or PersistFailed(Config) if unrecognized.
        /// @retval GprErrorCode::PersistFailed When s is not a supported Matern nu token.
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

        /// @brief Serializes a single KernelLeaf variant into its tagged config.json representation.
        /// @details Encodes hyperparameters alongside open bounds for all 10 built-in leaves.
        /// @param[in] leaf Kernel leaf variant to serialize.
        /// @return Single-key JSON object representing the leaf, or GprError on serialization failure.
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

        /// @brief Builds the JSON object of a sum or product kernel node from its encoded children.
        /// @param[in] tag Node tag, "sum" or "product".
        /// @param[in] lhs Encoded left child, moved from.
        /// @param[in] rhs Encoded right child, moved from.
        /// @param[out] out Destination of the JSON object of the node.
        CXXGPR_NOINLINE void make_composite_kernel_json(
            const char* tag, nlohmann::json&& lhs, nlohmann::json&& rhs, nlohmann::json& out
        )
        {
            out = nlohmann::json{
                {tag, {{"left", std::move(lhs)}, {"right", std::move(rhs)}}}
            };
        }

        /// @brief Recursively encodes a KernelSpec tree into JSON while guarding against excessive depth.
        /// @details A nesting level keeps only its two encoded children on the stack: leaf encoding, object
        /// construction, and error construction run in frames of their own.
    }  // namespace

    /// @param[in] spec Kernel specification tree node to encode.
    /// @param[in] depth Current AST recursion depth bounded by k_max_nesting_depth.
    /// @param[out] out Destination of the JSON representation of spec.
    /// @param[out] err Error slot that receives the first failure: PersistFailed(Config) when nesting depth
    /// exceeds 128, or the error of a leaf that fails to serialize.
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
        // Encode binary SumNode and ProductNode subtrees recursively with depth + 1.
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

        /// @brief Decodes a kernel leaf node, that is, a node whose tag is neither "sum" nor "product".
        /// @param[in] key Tag of the node.
        /// @param[in] body JSON value stored under key.
        /// @param[in] registry Extension registry used to instantiate "custom" leaves.
        /// @return Reconstructed leaf KernelSpec on success, or GprError on schema, interval, or registry failure.
        /// @retval GprErrorCode::PersistFailed When the schema is invalid, the tag is unknown, or a custom ID is
        /// missing.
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

        /// @brief Checks the body of a sum or product node and returns its left and right child nodes.
        /// @param[in] body JSON value stored under the "sum" or "product" tag.
        /// @param[out] err Error slot that receives PersistFailed(Config) when a child is missing.
        /// @return Pointers to the left and right child nodes, or two null pointers when err was filled.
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

        /// @brief Replaces the decoded left child in lhs with its sum or product with the decoded right child.
        /// @param[in] sum True for a sum node, false for a product node.
        /// @param[in,out] lhs Decoded left child on entry, the composite kernel on return.
        /// @param[in] rhs Decoded right child, moved from.
        CXXGPR_NOINLINE void combine_kernel_children(
            bool sum, std::optional<KernelSpec>& lhs, std::optional<KernelSpec>&& rhs
        )
        {
            // The caller combines only after both children decoded, so both hold a value here.
            if (lhs.has_value() && rhs.has_value())
            {
                lhs = sum ? (std::move(*lhs) + std::move(*rhs)) : (std::move(*lhs) * std::move(*rhs));
            }
        }

        /// @brief Recursively decodes a kernel JSON node into a KernelSpec tree.
        /// @details A nesting level keeps only the decoded right child on the stack, the left child being decoded
        /// straight into out: leaf decoding, child lookup, composition, and error construction run in frames of
        /// their own.
    }  // namespace

    /// @param[in] j Single-key JSON object representing a leaf, sum, or product kernel node.
    /// @param[in] registry Extension registry used to instantiate "custom" leaves.
    /// @param[in] depth Current AST recursion depth bounded by k_max_nesting_depth.
    /// @param[out] out Destination of the reconstructed KernelSpec.
    /// @param[out] err Error slot that receives the first failure: PersistFailed when nesting exceeds 128, the
    /// schema is invalid, or a custom ID is missing, or the interval or registry error of a leaf.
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

        // Reconstruct binary sum and product compositions before leaf variants.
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

    /// @brief Serializes a user-defined transform implementing persist_id() and persist_state_json().
    /// @tparam CustomTransformT Input or target transform interface type.
    /// @param[in] t Custom transform instance to serialize.
    /// @return JSON object {"custom": {"persist_id": ..., "state": ...}}, or GprError if non-persistable.

    namespace
    {
        /// @brief Encodes a supplied-distance or coordinate leaf of a described DistanceKernel tree.
        /// @param[in] node Described leaf node.
        /// @param[out] out Destination of the JSON of the leaf.
        /// @param[out] err Error slot that receives the failure when the leaf is missing or not persistable.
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

    /// @brief Recursively encodes a described DistanceKernel subtree into JSON.
    /// @details A nesting level keeps only its two encoded children on the stack: leaf encoding, object
    /// construction, and error construction run in frames of their own.
    /// @param[in] node Described subtree.
    /// @param[in] depth Current recursion depth bounded by k_max_nesting_depth.
    /// @param[out] out Destination of the JSON of the subtree.
    /// @param[out] err Error slot that receives the first failure: a leaf that is not persistable or nesting
    /// that is too deep.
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

        /// @brief Decodes the kernel JSON of a distance-tree leaf, which must be a single kernel leaf.
        /// @param[in] leaf_json Kernel JSON node of the leaf.
        /// @param[in] registry Registry used to recreate custom leaves.
        /// @return The kernel leaf, or GprError on schema or registry failure or when the node is a composite.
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

        /// @brief Children of a sum or product node found by decode_distance_leaf().
        struct DistanceChildren
        {
            /// @brief Left child node, or null when the node is not a composite.
            const nlohmann::json* left = nullptr;
            /// @brief Right child node, or null when the node is not a composite.
            const nlohmann::json* right = nullptr;
            /// @brief True for a "sum" node, false for a "product" node.
            bool sum = false;
        };

        /// @brief Decodes a distance-tree node other than a composite, or finds the children of a composite.
        /// @param[in] j JSON node: sum, product, distance leaf, or coordinate leaf.
        /// @param[in] registry Registry used to recreate custom leaves.
        /// @param[out] children Children of j when j is a valid "sum" or "product" node; left null otherwise.
        /// @return Described leaf node, a null pointer when j is a composite, or GprError on schema or registry
        /// failure.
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
                // Hand the children to the caller, which decodes them.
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

        /// @brief Builds a described sum or product node from its decoded children.
        /// @param[in] sum True for a sum node, false for a product node.
        /// @param[in] lhs Decoded left child, moved from.
        /// @param[in] rhs Decoded right child, moved from.
        /// @param[out] out Destination of the composite node.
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

        /// @brief Recursively decodes one kernel JSON node into a described DistanceKernel subtree.
        /// @details A nesting level keeps only its two decoded children on the stack: node decoding, composite
    }  // namespace

    /// construction, and error construction run in frames of their own.
    /// @param[in] j JSON node: sum, product, distance leaf, or coordinate leaf.
    /// @param[in] registry Registry used to recreate custom leaves.
    /// @param[in] depth Current recursion depth bounded by k_max_nesting_depth.
    /// @param[out] out Destination of the described subtree.
    /// @param[out] err Error slot that receives the first schema, depth, or registry error.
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
