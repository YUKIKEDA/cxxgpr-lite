// SPDX-License-Identifier: Apache-2.0
/// @file config_json_transform.cpp
/// @brief JSON serialization and deserialization for unfitted and fitted input/target transforms.

#include "config_json_common.hpp"

#include "cxxgpr/transform/columnwise.hpp"
#include "cxxgpr/transform/pipeline.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cxxgpr::persist::detail
{
    namespace
    {
        /// @retval GprErrorCode::PersistFailed When persist_id() is empty/reserved or state export fails.
        template <typename CustomTransformT>
        [[nodiscard]] std::expected<nlohmann::json, GprError> encode_custom_transform(const CustomTransformT& t)
        {
            const std::string_view pid = t.persist_id();
            if (pid.empty())
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::NotPersistable, "custom transform does not support persistence"
                    )
                );
            }
            if (auto v = validate_persist_id(pid); !v.has_value())
            {
                return std::unexpected(std::move(v).error());
            }
            auto st = t.persist_state_json();
            if (!st.has_value())
            {
                return std::unexpected(std::move(st).error());
            }
            auto state = encode_custom_state(*st);
            if (!state.has_value())
            {
                return std::unexpected(std::move(state).error());
            }
            return nlohmann::json{
                {"custom", {{"persist_id", std::string(pid)}, {"state", std::move(*state)}}}
            };
        }

        /// @brief Wraps the encoded children of a composite transform as {tag: {field: items}}.
        /// @param[in] tag Node tag, "pipeline" or "columnwise".
        /// @param[in] field Name of the child array, "steps" or "maps".
        /// @param[in] items Encoded children in order, moved from.
        /// @param[out] out Destination of the JSON object of the node.
        CXXGPR_NOINLINE void make_composite_transform_json(
            const char* tag, const char* field, nlohmann::json&& items, nlohmann::json& out
        )
        {
            out = nlohmann::json{
                {tag, {{field, std::move(items)}}}
            };
        }

        /// @brief Encodes a built-in leaf of the UnfittedInputTransform hierarchy.
        /// @param[in] t Unfitted input transform node to serialize.
        /// @param[out] out Destination of the JSON representation of t when it is a built-in leaf.
        /// @return True when t is an identity, standardize, or min-max transform and out holds its JSON.
        template <typename IdentityT, typename StandardizeT, typename MinMaxT, typename BaseT>
        [[nodiscard]] CXXGPR_NOINLINE bool encode_unfitted_transform_leaf(const BaseT& t, nlohmann::json& out)
        {
            if (dynamic_cast<const IdentityT*>(&t) != nullptr)
            {
                out = nlohmann::json("identity");
                return true;
            }
            if (dynamic_cast<const StandardizeT*>(&t) != nullptr)
            {
                out = nlohmann::json{
                    {"standardize", nlohmann::json::object()}
                };
                return true;
            }
            if (const auto* mm = dynamic_cast<const MinMaxT*>(&t))
            {
                const auto [lo, hi] = mm->feature_range();
                out = nlohmann::json{
                    {"min_max", {{"range_lo", lo}, {"range_hi", hi}}}
                };
                return true;
            }
            return false;
        }

        template <typename IdentityT, typename StandardizeT, typename MinMaxT, typename BaseT>
        [[nodiscard]] CXXGPR_NOINLINE bool encode_fitted_transform_leaf(const BaseT& t, nlohmann::json& out)
        {
            if (dynamic_cast<const IdentityT*>(&t) != nullptr)
            {
                out = nlohmann::json("identity");
                return true;
            }
            if (const auto* st = dynamic_cast<const StandardizeT*>(&t))
            {
                out = nlohmann::json{
                    {"standardize", {{"mean", st->mean()}, {"std", st->std()}}}
                };
                return true;
            }
            if (const auto* mm = dynamic_cast<const MinMaxT*>(&t))
            {
                const auto [lo, hi] = mm->feature_range();
                out = nlohmann::json{
                    {"min_max", {{"data_min", mm->min()}, {"data_max", mm->max()}, {"range_lo", lo}, {"range_hi", hi}}}
                };
                return true;
            }
            return false;
        }

        template <typename PipeT, typename ColT, typename BaseT, typename LeafFn>
        void encode_transform_node_impl(
            const BaseT& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err, const LeafFn& leaf_fn
        )
        {
            if (depth > k_max_nesting_depth)
            {
                fail_config(err, "transform nesting depth exceeds 128");
                return;
            }
            if (leaf_fn(t, out))
            {
                return;
            }
            const auto* pipe = dynamic_cast<const PipeT*>(&t);
            const ColT* col = nullptr;
            if constexpr (!std::is_void_v<ColT>)
            {
                if (pipe == nullptr)
                {
                    col = dynamic_cast<const ColT*>(&t);
                }
            }
            if (pipe == nullptr && col == nullptr)
            {
                produce_into(out, err, [&t] { return encode_custom_transform(t); });
                return;
            }
            nlohmann::json items(nlohmann::json::value_t::array);
            auto encode_children = [&](const auto& children)
            {
                for (const auto& child : children)
                {
                    nlohmann::json item;
                    encode_transform_node_impl<PipeT, ColT>(*child, depth + 1U, item, err, leaf_fn);
                    if (err.has_value())
                    {
                        return;
                    }
                    items.push_back(std::move(item));
                }
            };
            if (pipe != nullptr)
            {
                encode_children(pipe->steps());
            }
            else if constexpr (!std::is_void_v<ColT>)
            {
                encode_children(col->maps());
            }
            if (err.has_value())
            {
                return;
            }
            make_composite_transform_json(
                (pipe != nullptr) ? "pipeline" : "columnwise", (pipe != nullptr) ? "steps" : "maps", std::move(items),
                out
            );
        }
    }  // namespace


    void encode_unfitted_input_node(
        const transform::UnfittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::Pipeline, transform::ColumnwiseInput>(
            t, depth, out, err,
            [](const auto& node, nlohmann::json& dst) {
                return encode_unfitted_transform_leaf<
                    transform::IdentityInput, transform::StandardizeInput, transform::MinMaxInput>(node, dst);
            }
        );
    }

    void encode_fitted_input_node(
        const transform::FittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::FittedPipeline, transform::FittedColumnwiseInput>(
            t, depth, out, err,
            [](const auto& node, nlohmann::json& dst) {
                return encode_fitted_transform_leaf<
                    transform::FittedIdentityInput, transform::FittedStandardizeInput, transform::FittedMinMaxInput>(
                    node, dst
                );
            }
        );
    }

    void encode_unfitted_target_node(
        const transform::UnfittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::TargetPipeline, void>(
            t, depth, out, err,
            [](const auto& node, nlohmann::json& dst) {
                return encode_unfitted_transform_leaf<
                    transform::IdentityTarget, transform::StandardizeTarget, transform::MinMaxTarget>(node, dst);
            }
        );
    }

    void encode_fitted_target_node(
        const transform::FittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::FittedTargetPipeline, void>(
            t, depth, out, err,
            [](const auto& node, nlohmann::json& dst) {
                return encode_fitted_transform_leaf<
                    transform::FittedIdentityTarget, transform::FittedStandardizeTarget,
                    transform::FittedMinMaxTarget>(node, dst);
            }
        );
    }

    namespace
    {

        /// @brief Children of a composite transform node found by a non-recursive node decoder.
        struct CompositeItems
        {
            /// @brief JSON array of the child nodes, or null when the node is not a composite.
            const nlohmann::json* items = nullptr;
            /// @brief True for a "pipeline" node, false for a "columnwise" node.
            bool pipeline = false;
        };

        template <typename BaseT, typename CreateFn>
        [[nodiscard]] std::expected<std::unique_ptr<BaseT>, GprError> decode_custom_transform_body(
            const nlohmann::json& body, const char* missing_msg, const CreateFn& create_fn
        )
        {
            if (!body.is_object() || !body.contains("persist_id") || !body["persist_id"].is_string()
                || !body.contains("state"))
            {
                return std::unexpected(config_err(missing_msg));
            }
            const std::string pid = body["persist_id"].get<std::string>();
            const std::string st =
                body["state"].is_string() ? body["state"].get<std::string>() : body["state"].dump();
            return create_fn(pid, st);
        }

        template <typename BaseT, typename LeafFn, typename MakeCompositeFn>
        void decode_transform_node_impl(
            const nlohmann::json& j,
            const PersistRegistry& registry,
            std::size_t depth,
            std::unique_ptr<BaseT>& out,
            ErrorSlot& err,
            const LeafFn& leaf_fn,
            const MakeCompositeFn& make_composite_fn
        )
        {
            if (depth > k_max_nesting_depth)
            {
                fail_config(err, "transform nesting depth exceeds 128");
                return;
            }
            CompositeItems composite;
            produce_into(out, err, [&] { return leaf_fn(j, registry, composite); });
            if (err.has_value() || composite.items == nullptr)
            {
                return;
            }
            std::vector<std::unique_ptr<BaseT>> items;
            for (const auto& child : *composite.items)
            {
                std::unique_ptr<BaseT> item;
                decode_transform_node_impl(child, registry, depth + 1U, item, err, leaf_fn, make_composite_fn);
                if (err.has_value())
                {
                    return;
                }
                items.push_back(std::move(item));
            }
            make_composite_fn(composite.pipeline, std::move(items), out);
        }

        /// @brief Traits specializing transform leaf decoding and composite construction for each transform family.
        template <typename BaseT>
        struct TransformDecodeTraits;

        template <>
        struct TransformDecodeTraits<transform::UnfittedInputTransform>
        {
            using Base = transform::UnfittedInputTransform;
            using Identity = transform::IdentityInput;
            using Standardize = transform::StandardizeInput;
            using MinMax = transform::MinMaxInput;
            using Pipeline = transform::Pipeline;
            using Columnwise = transform::ColumnwiseInput;
            static constexpr bool k_fitted = false;
            static constexpr bool k_is_input = true;
            static constexpr const char* k_invalid_msg = "invalid unfitted input transform JSON";
            static constexpr const char* k_minmax_err = "min_max missing range_lo/range_hi";
            static constexpr const char* k_comp_err = "composite transform missing array";
            static constexpr const char* k_custom_err = "custom transform missing persist_id/state";
            static constexpr const char* k_unknown_msg = "unknown unfitted input transform";
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_unfitted_input(pid, st);
            }
        };

        template <>
        struct TransformDecodeTraits<transform::FittedInputTransform>
        {
            using Base = transform::FittedInputTransform;
            using Identity = transform::FittedIdentityInput;
            using Standardize = transform::FittedStandardizeInput;
            using MinMax = transform::FittedMinMaxInput;
            using Pipeline = transform::FittedPipeline;
            using Columnwise = transform::FittedColumnwiseInput;
            static constexpr bool k_fitted = true;
            static constexpr bool k_is_input = true;
            static constexpr const char* k_invalid_msg = "invalid fitted input transform JSON";
            static constexpr const char* k_std_err = "fitted standardize missing mean/std";
            static constexpr const char* k_minmax_err = "fitted min_max missing fields";
            static constexpr const char* k_comp_err = "fitted composite transform missing array";
            static constexpr const char* k_custom_err = "custom fitted input missing persist_id/state";
            static constexpr const char* k_unknown_msg = "unknown fitted input transform";
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_fitted_input(pid, st);
            }
        };

        template <>
        struct TransformDecodeTraits<transform::UnfittedTargetTransform>
        {
            using Base = transform::UnfittedTargetTransform;
            using Identity = transform::IdentityTarget;
            using Standardize = transform::StandardizeTarget;
            using MinMax = transform::MinMaxTarget;
            using Pipeline = transform::TargetPipeline;
            using Columnwise = void;
            static constexpr bool k_fitted = false;
            static constexpr bool k_is_input = false;
            static constexpr const char* k_invalid_msg = "invalid unfitted target transform JSON";
            static constexpr const char* k_minmax_err = "min_max target missing range_lo/range_hi";
            static constexpr const char* k_comp_err = "target pipeline missing steps";
            static constexpr const char* k_custom_err = "custom target missing persist_id/state";
            static constexpr const char* k_unknown_msg = "unknown unfitted target transform";
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_unfitted_target(pid, st);
            }
        };

        template <>
        struct TransformDecodeTraits<transform::FittedTargetTransform>
        {
            using Base = transform::FittedTargetTransform;
            using Identity = transform::FittedIdentityTarget;
            using Standardize = transform::FittedStandardizeTarget;
            using MinMax = transform::FittedMinMaxTarget;
            using Pipeline = transform::FittedTargetPipeline;
            using Columnwise = void;
            static constexpr bool k_fitted = true;
            static constexpr bool k_is_input = false;
            static constexpr const char* k_invalid_msg = "invalid fitted target transform JSON";
            static constexpr const char* k_std_err = "fitted standardize target missing mean/std";
            static constexpr const char* k_minmax_err = "fitted min_max target missing fields";
            static constexpr const char* k_comp_err = "fitted target pipeline missing steps";
            static constexpr const char* k_custom_err = "custom fitted target missing persist_id/state";
            static constexpr const char* k_unknown_msg = "unknown fitted target transform";
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_fitted_target(pid, st);
            }
        };

        /// @brief Decodes one non-composite transform leaf or extracts composite child array metadata.
        template <typename BaseT>
        [[nodiscard]] std::expected<std::unique_ptr<BaseT>, GprError> decode_transform_leaf_impl(
            const nlohmann::json& j, const PersistRegistry& registry, CompositeItems& composite
        )
        {
            using Traits = TransformDecodeTraits<BaseT>;
            if (j.is_string() && j.get<std::string>() == "identity")
            {
                return std::make_unique<typename Traits::Identity>();
            }
            if (!j.is_object() || j.size() != 1U)
            {
                return std::unexpected(config_err(Traits::k_invalid_msg));
            }
            const std::string& key = j.begin().key();
            const nlohmann::json& body = j.begin().value();
            if (key == "standardize")
            {
                if constexpr (!Traits::k_fitted)
                {
                    return std::make_unique<typename Traits::Standardize>();
                }
                else
                {
                    if (!body.is_object() || !body.contains("mean") || !body.contains("std"))
                    {
                        return std::unexpected(config_err(Traits::k_std_err));
                    }
                    if constexpr (Traits::k_is_input)
                    {
                        if (!body["mean"].is_array() || !body["std"].is_array())
                        {
                            return std::unexpected(config_err(Traits::k_std_err));
                        }
                        auto st = Traits::Standardize::from_parts(
                            body["mean"].get<std::vector<double>>(), body["std"].get<std::vector<double>>()
                        );
                        if (!st.has_value())
                        {
                            return std::unexpected(std::move(st).error());
                        }
                        return std::make_unique<typename Traits::Standardize>(std::move(*st));
                    }
                    else
                    {
                        auto st = Traits::Standardize::from_parts(
                            body["mean"].get<double>(), body["std"].get<double>()
                        );
                        if (!st.has_value())
                        {
                            return std::unexpected(std::move(st).error());
                        }
                        return std::make_unique<typename Traits::Standardize>(*st);
                    }
                }
            }
            if (key == "min_max")
            {
                if constexpr (!Traits::k_fitted)
                {
                    if (!body.is_object() || !body.contains("range_lo") || !body.contains("range_hi"))
                    {
                        return std::unexpected(config_err(Traits::k_minmax_err));
                    }
                    auto mm =
                        Traits::MinMax::create(body["range_lo"].get<double>(), body["range_hi"].get<double>());
                    if (!mm.has_value())
                    {
                        return std::unexpected(std::move(mm).error());
                    }
                    return std::make_unique<typename Traits::MinMax>(*mm);
                }
                else
                {
                    if (!body.is_object() || !body.contains("data_min") || !body.contains("data_max")
                        || !body.contains("range_lo") || !body.contains("range_hi"))
                    {
                        return std::unexpected(config_err(Traits::k_minmax_err));
                    }
                    if constexpr (Traits::k_is_input)
                    {
                        auto mm = Traits::MinMax::from_parts(
                            body["data_min"].get<std::vector<double>>(), body["data_max"].get<std::vector<double>>(),
                            body["range_lo"].get<double>(), body["range_hi"].get<double>()
                        );
                        if (!mm.has_value())
                        {
                            return std::unexpected(std::move(mm).error());
                        }
                        return std::make_unique<typename Traits::MinMax>(std::move(*mm));
                    }
                    else
                    {
                        auto mm = Traits::MinMax::from_parts(
                            body["data_min"].get<double>(), body["data_max"].get<double>(),
                            body["range_lo"].get<double>(), body["range_hi"].get<double>()
                        );
                        if (!mm.has_value())
                        {
                            return std::unexpected(std::move(mm).error());
                        }
                        return std::make_unique<typename Traits::MinMax>(*mm);
                    }
                }
            }
            if (key == "pipeline" || (Traits::k_is_input && key == "columnwise"))
            {
                const std::string_view arr_key = (key == "pipeline") ? "steps" : "maps";
                if (!body.is_object() || !body.contains(arr_key) || !body[arr_key].is_array())
                {
                    return std::unexpected(config_err(Traits::k_comp_err));
                }
                composite = CompositeItems{.items = &body[arr_key], .pipeline = (key == "pipeline")};
                return nullptr;
            }
            if (key == "custom")
            {
                return decode_custom_transform_body<BaseT>(
                    body, Traits::k_custom_err,
                    [&registry](const std::string& pid, const std::string& st)
                    { return Traits::create_custom(registry, pid, st); }
                );
            }
            return std::unexpected(config_err(Traits::k_unknown_msg));
        }

        /// @brief Builds a Pipeline or Columnwise composite from decoded children.
        template <typename BaseT>
        CXXGPR_NOINLINE void make_transform_composite_impl(
            bool pipeline, std::vector<std::unique_ptr<BaseT>>&& items, std::unique_ptr<BaseT>& out
        )
        {
            using Traits = TransformDecodeTraits<BaseT>;
            if constexpr (!std::is_void_v<typename Traits::Columnwise>)
            {
                if (!pipeline)
                {
                    out = std::make_unique<typename Traits::Columnwise>(std::move(items));
                    return;
                }
            }
            else
            {
                (void)pipeline;
            }
            out = std::make_unique<typename Traits::Pipeline>(std::move(items));
        }

    }  // namespace

    /// @brief Recursively decodes an UnfittedInputTransform hierarchy from JSON.
    void decode_unfitted_input_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::UnfittedInputTransform>& out,
        ErrorSlot& err
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::UnfittedInputTransform>,
            make_transform_composite_impl<transform::UnfittedInputTransform>
        );
    }

    /// @brief Recursively decodes a FittedInputTransform hierarchy and validates restored statistics.
    void decode_fitted_input_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::FittedInputTransform>& out,
        ErrorSlot& err
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::FittedInputTransform>,
            make_transform_composite_impl<transform::FittedInputTransform>
        );
    }

    /// @brief Recursively decodes an UnfittedTargetTransform hierarchy from JSON.
    void decode_unfitted_target_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::UnfittedTargetTransform>& out,
        ErrorSlot& err
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::UnfittedTargetTransform>,
            make_transform_composite_impl<transform::UnfittedTargetTransform>
        );
    }

    /// @brief Recursively decodes a FittedTargetTransform hierarchy and validates restored statistics.
    void decode_fitted_target_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::FittedTargetTransform>& out,
        ErrorSlot& err
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::FittedTargetTransform>,
            make_transform_composite_impl<transform::FittedTargetTransform>
        );
    }


}  // namespace cxxgpr::persist::detail
