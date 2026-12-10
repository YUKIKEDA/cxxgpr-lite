// SPDX-License-Identifier: Apache-2.0
/// @file config_json_common.hpp
/// @brief Shared internal JSON helpers and codec declarations for config.json serialization.

#pragma once

#include "config_json.hpp"

#include "cxxgpr/core/interval.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/noinline.hpp"
#include "json_depth.hpp"

namespace cxxgpr::persist::detail
{
    /// @brief Maximum recursive AST depth allowed when encoding or decoding kernel and transform trees.
    inline constexpr std::size_t k_max_nesting_depth = 128U;

    /// @brief Constructs a PersistFailed(Config) error with reason.
    /// @param[in] reason Diagnostic message describing the configuration error.
    /// @return GprError with PersistErrorKind::Config.
    [[nodiscard]] inline GprError config_err(std::string reason)
    {
        return GprError::persist_failed(PersistErrorKind::Config, std::move(reason));
    }

    /// @brief Error of one recursive encode or decode pass, recorded by the node that fails first.
    /// @details The recursive functions return nothing and stop as soon as the slot holds an error, so that no
    /// nesting level carries a std::expected (whose GprError alone spans a few hundred bytes) on the stack.
    using ErrorSlot = std::optional<GprError>;

    /// @brief Records PersistFailed(Config) with reason in err, in a stack frame of its own.
    /// @param[out] err Error slot of the running pass.
    /// @param[in] reason Diagnostic message describing the configuration error.
    CXXGPR_NOINLINE inline void fail_config(ErrorSlot& err, const char* reason)
    {
        err.emplace(config_err(reason));
    }

    /// @brief Runs a non-recursive step in a stack frame of its own and stores its value or its error.
    /// @details The recursive encoders and decoders hand every step that builds a std::expected, a JSON object,
    /// or an error message to this function, so that those temporaries occupy the stack once instead of once
    /// per nesting level.
    /// @tparam Out Destination type assignable from the value of the step.
    /// @tparam Step Callable returning a std::expected whose value is assignable to Out.
    /// @param[out] out Destination of the value of the step on success; left unchanged on failure.
    /// @param[out] err Error slot that receives the error of the step on failure.
    /// @param[in] step Non-recursive step to run.
    template <typename Out, typename Step>
    CXXGPR_NOINLINE void produce_into(Out& out, ErrorSlot& err, const Step& step)
    {
        auto result = step();
        if (!result.has_value())
        {
            err.emplace(std::move(result).error());
            return;
        }
        out = std::move(*result);
    }

    /// @brief Encodes the state text of a custom kernel or transform as the JSON value stored under "state".
    /// @details Text that parses as a JSON value other than a string is stored as that value, and the loader
    /// re-serializes it. Every other text is stored verbatim as a JSON string: text that does not parse, and
    /// text that is itself a JSON string literal, whose quotes would otherwise be lost because the loader hands
    /// any string value back as it is. Text stored as a string must be valid UTF-8, since config.json is.
    /// @param[in] text State text returned by persist_state_json().
    /// @return JSON value to store, or GprError when the text cannot be written into config.json.
    /// @retval GprErrorCode::PersistFailed When a stored JSON value is nested deeper than the loader accepts
    /// (Config) or text that has to be stored as a string is not valid UTF-8 (NotPersistable).
    [[nodiscard]] inline std::expected<nlohmann::json, GprError> encode_custom_state(const std::string& text)
    {
        // Non-throwing parse: text that is not JSON yields a discarded value. The parser is not recursive.
        auto parsed = nlohmann::json::parse(text, nullptr, false);
        if (!parsed.is_discarded() && !parsed.is_string())
        {
            // Bound the nesting of a value stored as JSON before dump() recurses into it once per level; the
            // loader would reject the deeper document anyway.
            if (auto depth_ok = check_json_max_depth(text, MAX_JSON_NESTING_DEPTH, PersistErrorKind::Config);
                !depth_ok.has_value())
            {
                return std::unexpected(std::move(depth_ok).error());
            }
            return parsed;
        }
        if (!is_valid_utf8(text))
        {
            return std::unexpected(
                GprError::persist_failed(
                    PersistErrorKind::NotPersistable,
                    "custom state is neither JSON nor valid UTF-8 text and cannot be stored in config.json"
                )
            );
        }
        return nlohmann::json(text);
    }

    /// @brief Checks, without recursion, that the object and array nesting of value does not exceed max_depth.
    /// @details Counts the levels that check_json_max_depth() counts in the serialized text of value, where the
    /// root container is level 1, so that a document is refused before dump() recurses into it once per level.
    /// @param[in] value JSON document to inspect.
    /// @param[in] max_depth Maximum permissible nesting depth of objects and arrays.
    /// @return Empty expected when the nesting stays within max_depth, or PersistFailed(Config) otherwise.
    /// @retval GprErrorCode::PersistFailed When objects and arrays are nested deeper than max_depth.
    [[nodiscard]] inline std::expected<void, GprError> check_value_max_depth(
        const nlohmann::json& value, std::size_t max_depth
    )
    {
        // Depth-first walk over an explicit stack of (node, level) pairs.
        std::vector<std::pair<const nlohmann::json*, std::size_t>> pending{
            {&value, 1U}
        };
        while (!pending.empty())
        {
            const auto [node, level] = pending.back();
            pending.pop_back();
            if (!node->is_structured())
            {
                continue;
            }
            if (level > max_depth)
            {
                return std::unexpected(config_err("JSON nesting depth exceeds limit"));
            }
            for (const auto& child : *node)
            {
                pending.emplace_back(&child, level + 1U);
            }
        }
        return {};
    }

    /// @brief Serializes a bounded parameter value and its open interval (lo, hi) as JSON.
    /// @param[in] val Parameter value in constrained user units.
    /// @param[in] iv Validated open interval bounds (lo, hi).
    /// @return JSON object containing "value", "lo", and "hi".
    [[nodiscard]] inline nlohmann::json encode_bounded(double val, const Interval& iv)
    {
        return nlohmann::json{
            {"value",     val},
            {   "lo", iv.lo()},
            {   "hi", iv.hi()}
        };
    }

    /// @brief Parses and validates a bounded parameter JSON object against Interval::positive and BoundedParam.
    /// @param[in] j JSON object containing numeric "value", "lo", and "hi" fields.
    /// @return Validated (value, Interval) pair or GprError on schema or range error.
    /// @retval GprErrorCode::PersistFailed When required numeric fields are missing or malformed.
    /// @retval GprErrorCode::InvalidInterval When bounds or value fail open-interval validation.
    [[nodiscard]] inline std::expected<std::pair<double, Interval>, GprError> decode_bounded(const nlohmann::json& j)
    {
        if (!j.is_object() || !j.contains("value") || !j.contains("lo") || !j.contains("hi"))
        {
            return std::unexpected(config_err("bounded parameter must have value, lo, hi"));
        }
        if (!j["value"].is_number() || !j["lo"].is_number() || !j["hi"].is_number())
        {
            return std::unexpected(config_err("bounded parameter fields must be numbers"));
        }
        const double val = j["value"].get<double>();
        const double lo = j["lo"].get<double>();
        const double hi = j["hi"].get<double>();
        // Re-validate open positivity bounds and membership of val inside (lo, hi).
        auto iv = Interval::positive(lo, hi);
        if (!iv.has_value())
        {
            return std::unexpected(std::move(iv).error());
        }
        auto bp = BoundedParam::create(val, *iv);
        if (!bp.has_value())
        {
            return std::unexpected(std::move(bp).error());
        }
        return std::pair<double, Interval>{bp->value(), *iv};
    }

    /// @brief Encodes a coordinate KernelSpec tree into JSON (implemented in config_json_kernel.cpp).
    void encode_kernel_node(const KernelSpec& spec, std::size_t depth, nlohmann::json& out, ErrorSlot& err);

    /// @brief Decodes a coordinate KernelSpec tree from JSON (implemented in config_json_kernel.cpp).
    void decode_kernel_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::optional<KernelSpec>& out,
        ErrorSlot& err
    );

    /// @brief Encodes a described DistanceKernel tree into JSON (implemented in config_json_kernel.cpp).
    void encode_distance_node(
        const cxxgpr::detail::DistanceNodeDesc& node, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief Decodes a described DistanceKernel tree from JSON (implemented in config_json_kernel.cpp).
    void decode_distance_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc>& out,
        ErrorSlot& err
    );

    /// @brief Encodes an UnfittedInputTransform hierarchy into JSON (implemented in config_json_transform.cpp).
    void encode_unfitted_input_node(
        const transform::UnfittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief Encodes a FittedInputTransform hierarchy into JSON (implemented in config_json_transform.cpp).
    void encode_fitted_input_node(
        const transform::FittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief Encodes an UnfittedTargetTransform hierarchy into JSON (implemented in config_json_transform.cpp).
    void encode_unfitted_target_node(
        const transform::UnfittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief Encodes a FittedTargetTransform hierarchy into JSON (implemented in config_json_transform.cpp).
    void encode_fitted_target_node(
        const transform::FittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief Decodes an UnfittedInputTransform hierarchy from JSON (implemented in config_json_transform.cpp).
    void decode_unfitted_input_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::UnfittedInputTransform>& out,
        ErrorSlot& err
    );

    /// @brief Decodes a FittedInputTransform hierarchy from JSON (implemented in config_json_transform.cpp).
    void decode_fitted_input_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::FittedInputTransform>& out,
        ErrorSlot& err
    );

    /// @brief Decodes an UnfittedTargetTransform hierarchy from JSON (implemented in config_json_transform.cpp).
    void decode_unfitted_target_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::UnfittedTargetTransform>& out,
        ErrorSlot& err
    );

    /// @brief Decodes a FittedTargetTransform hierarchy from JSON (implemented in config_json_transform.cpp).
    void decode_fitted_target_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::FittedTargetTransform>& out,
        ErrorSlot& err
    );

    /// @brief Encodes an OptimizerVariant into its single-key JSON object (implemented in config_json_optimizer.cpp).
    [[nodiscard]] std::expected<nlohmann::json, GprError> encode_optimizer(const OptimizerVariant& opt);

    /// @brief Decodes an OptimizerVariant from its single-key JSON object (implemented in config_json_optimizer.cpp).
    [[nodiscard]] std::expected<std::pair<OptimizerVariant, std::string>, GprError> decode_optimizer(
        const nlohmann::json& j
    );

}  // namespace cxxgpr::persist::detail
