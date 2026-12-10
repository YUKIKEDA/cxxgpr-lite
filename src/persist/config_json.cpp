// SPDX-License-Identifier: Apache-2.0
/// @file config_json.cpp
/// @brief Top-level JSON serialization and deserialization for Exact GPR config.json checkpoints.
/// @details Delegates kernel, transform, and optimizer subtrees to dedicated codec translation units while
/// assembling top-level config.json envelopes and enforcing MAX_JSON_NESTING_DEPTH and schema invariants.

#include "config_json_common.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <sstream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "persist/save_id.hpp"

namespace cxxgpr::persist::detail
{
    /// @brief Reports whether text is valid UTF-8, that is, whether it can be written as a JSON string.
    /// @param[in] text Bytes to check.
    /// @return True when the JSON serializer accepts text as a string value.
    bool is_valid_utf8(std::string_view text)
    {
        // Ask the serializer itself, so that the answer is exactly "dump() will not throw on this string".
        try
        {
            (void)nlohmann::json(std::string(text)).dump();
            return true;
        }
        catch (const nlohmann::json::exception&)
        {
            return false;
        }
    }


    namespace
    {
        /// @brief Parses the distance section and the distance kernel of a supplied-distance checkpoint.
        /// @param[in] root Parsed config.json root object.
        /// @param[in] registry Registry used to recreate custom leaves.
        /// @param[in,out] cfg Configuration receiving the distance kernel description and the mode.
        /// @return Empty expected on success, or GprError when the section is malformed or inconsistent.
        [[nodiscard]] std::expected<void, GprError> parse_distance_section(
            const nlohmann::json& root, const PersistRegistry& registry, ParsedConfig& cfg
        )
        {
            const auto& dj = root["distance"];
            if (!dj.is_object() || !dj.contains("points") || !dj["points"].is_string() || !dj.contains("slots")
                || !dj["slots"].is_array())
            {
                return std::unexpected(config_err("distance section needs points and slots"));
            }
            const std::string points = dj["points"].get<std::string>();
            if (points != "distance_only" && points != "with_points")
            {
                return std::unexpected(config_err("distance.points must be distance_only or with_points"));
            }
            cfg.distance_with_points = points == "with_points";
            if (cfg.distance_with_points != (cfg.d > 0U))
            {
                return std::unexpected(config_err("d must be positive exactly for a with_points model"));
            }
            // A distance-only model has no coordinates, so both coordinate transforms must be the identity.
            if (!cfg.distance_with_points
                && (!root.contains("x_unfitted") || root["x_unfitted"] != nlohmann::json("identity")
                    || !root.contains("x_transform") || root["x_transform"] != nlohmann::json("identity")))
            {
                return std::unexpected(
                    config_err("a distance_only model must have identity x_unfitted and x_transform")
                );
            }
            cxxgpr::detail::DistanceKernelDesc desc;
            for (const auto& s : dj["slots"])
            {
                if (!s.is_object() || !s.contains("kind") || !s["kind"].is_string())
                {
                    return std::unexpected(config_err("distance slot needs a kind"));
                }
                const std::string kind = s["kind"].get<std::string>();
                if (kind == "scalar")
                {
                    desc.slots.push_back(cxxgpr::detail::DistanceSlotDesc{.ard_dims = std::nullopt});
                }
                else if (kind == "ard" && s.contains("dims") && s["dims"].is_number_unsigned()
                    && s["dims"].get<std::size_t>() > 0U)
                {
                    desc.slots.push_back(cxxgpr::detail::DistanceSlotDesc{.ard_dims = s["dims"].get<std::size_t>()});
                }
                else
                {
                    return std::unexpected(config_err("distance slot kind must be scalar or ard with dims >= 1"));
                }
            }
            ErrorSlot err;
            decode_distance_node(root["kernel"], registry, 0U, desc.root, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }
            cfg.distance_kernel = std::move(desc);
            return {};
        }

    }  // namespace

    /// @brief Serializes a SaveInput bundle into pretty-printed config.json text.
    /// @details Encodes kernel AST, likelihood with bounds, jitter policy, unfitted/fitted transforms,
    /// precision/residual flags, exponential math mode, and distance cache policy.
    /// @param[in] input Borrowed model configuration and transform references to serialize.
    /// @return Formatted JSON text on success, or GprError if any subtree or custom component fails encoding.
    /// @retval GprErrorCode::PersistFailed When custom kernels/transforms are non-persistable or depth exceeds 128.
    std::expected<std::string, GprError> serialize_config_json(const SaveInput& input)
    {
        // Encode the kernel and transform trees in order; each pass stops at its first error.
        ErrorSlot err;
        nlohmann::json k_json;
        encode_kernel_node(input.kernel_spec, 0U, k_json, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_unf;
        encode_unfitted_input_node(input.unfitted_input, 0U, x_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_fit;
        encode_fitted_input_node(input.fitted_input, 0U, x_fit, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json y_unf;
        encode_unfitted_target_node(input.unfitted_target, 0U, y_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json y_fit;
        encode_fitted_target_node(input.fitted_target, 0U, y_fit, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }

        nlohmann::json root{
            {"format_version",                                     FORMAT_VERSION                              },
            {             "n",                                                                    input.n_train},
            {             "d",                                                                 input.n_features},
            {    "has_factor",                                                                 input.has_factor},
            {   "factor_kind",                                                                            "llt"},
            {        "kernel",                                                                std::move(k_json)},
            {    "likelihood",
             {{"noise_variance", encode_bounded(input.likelihood.noise_variance(), input.likelihood.bounds())}}},
            {    "x_unfitted",                                                                 std::move(x_unf)},
            {   "x_transform",                                                                 std::move(x_fit)},
            {    "y_unfitted",                                                                 std::move(y_unf)},
            {   "y_transform",                                                                 std::move(y_fit)},
        };
        if (input.optimizer != nullptr)
        {
            auto opt_json = encode_optimizer(*input.optimizer);
            if (!opt_json.has_value())
            {
                return std::unexpected(std::move(opt_json).error());
            }
            root["optimizer"] = std::move(*opt_json);
        }
        // Refuse to write a document that the loader would reject for its nesting depth, before the recursive
        // serializer descends into it once per level.
        if (auto depth_ok = check_value_max_depth(root, MAX_JSON_NESTING_DEPTH); !depth_ok.has_value())
        {
            return std::unexpected(std::move(depth_ok).error());
        }
        return root.dump(2);
    }

    /// @brief Inserts a top-level `save_id` field into an already-serialized config.json document.
    /// @details Re-parses the already-validated config.json string without re-invoking custom `persist_state_json()`
    /// callbacks, attaches `save_id`, and returns the pretty-printed JSON text.
    /// @param[in] config_json Pretty-printed config.json text produced by serialize_config_json or
    /// serialize_distance_config_json.
    /// @param[in] save_id Computed pairing identifier to store as top-level `save_id`.
    /// @return Formatted JSON string containing `save_id`, or GprError if config_json is not a valid JSON object.
    /// @retval GprErrorCode::PersistFailed When config_json cannot be parsed as a JSON object.
    std::expected<std::string, GprError> add_save_id_to_config_json(
        std::string_view config_json, std::string_view save_id
    )
    {
        nlohmann::json root = nlohmann::json::parse(config_json, nullptr, false);
        if (root.is_discarded() || !root.is_object())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Config, "failed to re-parse serialized config.json")
            );
        }
        root["save_id"] = std::string(save_id);
        return root.dump(2);
    }

    /// @brief Reads, depth-checks, parses, and validates config.json into a ParsedConfig struct.
    /// @details Enforces MAX_JSON_NESTING_DEPTH prior to JSON parsing, checks model/distance checkpoint
    /// compatibility, validates format_version and factor_kind == "llt", and deserializes kernels,
    /// likelihood, jitter, and transforms.
    /// @param[in] path Filesystem path to config.json.
    /// @param[in] registry Registry supplying custom kernel and transform deserialization factories.
    /// @param[in] distance True to parse a supplied-distance checkpoint, false for a coordinate checkpoint.
    /// @return Validated ParsedConfig on success, or GprError on I/O, JSON, version, or schema failure.
    /// @retval GprErrorCode::PersistFailed When file read, JSON depth/syntax, schema, model kind, or registry fails.
    /// @retval GprErrorCode::UnsupportedPersistVersion When format_version != FORMAT_VERSION.
    static std::expected<ParsedConfig, GprError> parse_config_impl(
        const std::filesystem::path& path, const PersistRegistry& registry, bool distance
    )
    {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs)
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Io, "failed to open config.json"));
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string json_text = oss.str();
        // Guard against excessively nested JSON inputs before invoking nlohmann::json::parse.
        if (auto depth_ok = check_json_max_depth(json_text, MAX_JSON_NESTING_DEPTH, PersistErrorKind::Config);
            !depth_ok.has_value())
        {
            return std::unexpected(std::move(depth_ok).error());
        }
        nlohmann::json root;
        try
        {
            root = nlohmann::json::parse(json_text);
        }
        catch (const nlohmann::json::exception&)
        {
            return std::unexpected(config_err("invalid JSON syntax in config.json"));
        }
        if (!root.is_object())
        {
            return std::unexpected(config_err("config.json root must be a JSON object"));
        }

        // Reject non-Exact GPR checkpoints (e.g., sparse or distance-supplied models) cleanly with WrongModel.
        if (root.contains("model"))
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::WrongModel, "model is not an Exact GPR checkpoint")
            );
        }
        if (root.contains("distance") != distance)
        {
            return std::unexpected(
                GprError::persist_failed(
                    PersistErrorKind::WrongModel,
                    distance ? "checkpoint is not a supplied-distance model"
                             : "distance-supplied model requires LoadedDistanceGpr"
                )
            );
        }

        if (!root.contains("format_version") || !root["format_version"].is_number_integer())
        {
            return std::unexpected(config_err("missing or non-integer format_version"));
        }
        const auto ver_i64 = root["format_version"].get<std::int64_t>();
        if (std::cmp_not_equal(ver_i64, FORMAT_VERSION))
        {
            return std::unexpected(
                GprError::unsupported_persist_version(
                    static_cast<std::uint32_t>(std::max<std::int64_t>(0, ver_i64)), FORMAT_VERSION
                )
            );
        }

        if (!root.contains("factor_kind") || !root["factor_kind"].is_string())
        {
            return std::unexpected(config_err("missing or non-string factor_kind"));
        }
        if (root["factor_kind"].get<std::string>() != "llt")
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::WrongModel, "only factor_kind == \"llt\" is supported")
            );
        }

        if (!root.contains("n") || !root["n"].is_number_unsigned() || !root.contains("d")
            || !root["d"].is_number_unsigned() || !root.contains("has_factor") || !root["has_factor"].is_boolean())
        {
            return std::unexpected(config_err("missing or invalid n, d, or has_factor"));
        }

        ParsedConfig cfg;
        if (root.contains("save_id"))
        {
            if (!root["save_id"].is_string())
            {
                return std::unexpected(config_err("save_id must be a string"));
            }
            const auto& sid = root["save_id"].get_ref<const std::string&>();
            if (!is_valid_save_id(sid))
            {
                return std::unexpected(config_err("save_id must be 32 lowercase hexadecimal digits"));
            }
            cfg.save_id = sid;
        }
        cfg.n = root["n"].get<std::size_t>();
        cfg.d = root["d"].get<std::size_t>();
        if (cfg.n == 0U || (!distance && cfg.d == 0U))
        {
            return std::unexpected(config_err("n and d must be positive for coordinate Exact GPR"));
        }
        cfg.has_factor = root["has_factor"].get<bool>();

        if (!root.contains("kernel") || !root.contains("likelihood")
            || !root.contains("x_unfitted") || !root.contains("x_transform") || !root.contains("y_unfitted")
            || !root.contains("y_transform"))
        {
            return std::unexpected(config_err("missing required configuration sections"));
        }

        // Parse nested kernel, likelihood, jitter, and transform subsections inside a JSON type-error guard.
        try
        {
            ErrorSlot err;
            if (distance)
            {
                if (auto ds = parse_distance_section(root, registry, cfg); !ds.has_value())
                {
                    return std::unexpected(std::move(ds).error());
                }
            }
            else
            {
                decode_kernel_node(root["kernel"], registry, 0U, cfg.kernel_spec, err);
                if (err.has_value())
                {
                    return std::unexpected(std::move(*err));
                }
            }

            const auto& lj = root["likelihood"];
            if (!lj.is_object() || !lj.contains("noise_variance"))
            {
                return std::unexpected(config_err("likelihood missing noise_variance"));
            }
            auto nv = decode_bounded(lj["noise_variance"]);
            if (!nv.has_value())
            {
                return std::unexpected(std::move(nv).error());
            }
            auto lik = GaussianLikelihood::create(nv->first, nv->second);
            if (!lik.has_value())
            {
                return std::unexpected(std::move(lik).error());
            }
            cfg.likelihood = *lik;


            decode_unfitted_input_node(root["x_unfitted"], registry, 0U, cfg.x_unfitted, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            decode_fitted_input_node(root["x_transform"], registry, 0U, cfg.x_transform, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            decode_unfitted_target_node(root["y_unfitted"], registry, 0U, cfg.y_unfitted, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            decode_fitted_target_node(root["y_transform"], registry, 0U, cfg.y_transform, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            if (root.contains("optimizer"))
            {
                auto opt = decode_optimizer(root["optimizer"]);
                if (!opt.has_value())
                {
                    return std::unexpected(std::move(opt).error());
                }
                cfg.optimizer = std::move(opt->first);
                cfg.optimizer_config_json = std::move(opt->second);
            }
        }
        catch (const nlohmann::json::exception&)
        {
            return std::unexpected(config_err("invalid field types in config.json"));
        }

        return cfg;
    }

    /// @brief Serializes a supplied-distance model into pretty-printed config.json text.
    /// @details Writes the same sections as a coordinate model, with the kernel tree carrying distance nodes and an
    /// extra distance section naming the mode and the slots.
    /// @param[in] input Borrowed model configuration and transform references to serialize.
    /// @param[in] kernel Structural description of the kernel of the model.
    /// @return Formatted JSON text, or GprError when a custom component is not persistable.
    /// @retval GprErrorCode::PersistFailed When a custom kernel or transform is non-persistable or nesting is too deep.
    std::expected<std::string, GprError> serialize_distance_config_json(
        const DistanceSaveInput& input, const cxxgpr::detail::DistanceKernelDesc& kernel
    )
    {
        // Encode the kernel and transform trees in order; each pass stops at its first error.
        ErrorSlot err;
        nlohmann::json k_json;
        encode_distance_node(*kernel.root, 0U, k_json, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_unf;
        encode_unfitted_input_node(input.unfitted_input, 0U, x_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_fit_json("identity");
        if (input.fitted_input != nullptr)
        {
            encode_fitted_input_node(*input.fitted_input, 0U, x_fit_json, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }
        }
        nlohmann::json y_unf;
        encode_unfitted_target_node(input.unfitted_target, 0U, y_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json y_fit;
        encode_fitted_target_node(input.fitted_target, 0U, y_fit, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }


        nlohmann::json slots = nlohmann::json::array();
        for (const auto& slot : kernel.slots)
        {
            if (slot.ard_dims.has_value())
            {
                slots.push_back({
                    {"kind",          "ard"},
                    {"dims", *slot.ard_dims}
                });
            }
            else
            {
                slots.push_back({
                    {"kind", "scalar"}
                });
            }
        }

        nlohmann::json root{
            {"format_version",                                     FORMAT_VERSION                              },
            {             "n",                                                                    input.n_train},
            {             "d",                                                                 input.n_features},
            {    "has_factor",                                                                 input.has_factor},
            {   "factor_kind",                                                                            "llt"},
            {        "kernel",                                                                std::move(k_json)},
            {    "likelihood",
             {{"noise_variance", encode_bounded(input.likelihood.noise_variance(), input.likelihood.bounds())}}},
            {    "x_unfitted",                                                                 std::move(x_unf)},
            {   "x_transform",                                                            std::move(x_fit_json)},
            {    "y_unfitted",                                                                 std::move(y_unf)},
            {   "y_transform",                                                                 std::move(y_fit)},
            {      "distance",
             {{"points",
             std::holds_alternative<const DistanceKernel<WithPoints>*>(input.kernel) ? "with_points"
             : "distance_only"},
             {"slots", std::move(slots)}}                                                                      },
        };
        if (input.optimizer != nullptr)
        {
            auto opt_json = encode_optimizer(*input.optimizer);
            if (!opt_json.has_value())
            {
                return std::unexpected(std::move(opt_json).error());
            }
            root["optimizer"] = std::move(*opt_json);
        }

        // Refuse to write a document that the loader would reject for its nesting depth: every composite kernel
        // node adds two JSON levels, so a tree accepted by the node-depth bound can still exceed the JSON bound.
        // The check runs before the recursive serializer descends into the document once per level.
        if (auto depth_ok = check_value_max_depth(root, MAX_JSON_NESTING_DEPTH); !depth_ok.has_value())
        {
            return std::unexpected(std::move(depth_ok).error());
        }
        return root.dump(2);
    }

    /// @brief Reads, validates and parses a coordinate checkpoint config.json.
    /// @param[in] path Filesystem path to config.json.
    /// @param[in] registry Registry supplying custom kernel and transform deserialization factories.
    /// @return Validated ParsedConfig on success, or GprError on I/O, JSON, version, or schema failure.
    /// @retval GprErrorCode::PersistFailed When file read, JSON depth/syntax, schema, model kind, or registry fails.
    /// @retval GprErrorCode::UnsupportedPersistVersion When format_version != FORMAT_VERSION.
    std::expected<ParsedConfig, GprError> parse_config_json(
        const std::filesystem::path& path, const PersistRegistry& registry
    )
    {
        return parse_config_impl(path, registry, false);
    }

    /// @brief Reads, validates and parses a supplied-distance checkpoint config.json.
    /// @param[in] path Filesystem path to config.json.
    /// @param[in] registry Registry supplying custom kernel and transform deserialization factories.
    /// @return Validated ParsedConfig on success, or GprError on I/O, JSON, version, or schema failure.
    /// @retval GprErrorCode::PersistFailed When file read, JSON depth/syntax, schema, model kind, or registry fails.
    /// @retval GprErrorCode::UnsupportedPersistVersion When format_version != FORMAT_VERSION.
    std::expected<ParsedConfig, GprError> parse_distance_config_json(
        const std::filesystem::path& path, const PersistRegistry& registry
    )
    {
        return parse_config_impl(path, registry, true);
    }

}  // namespace cxxgpr::persist::detail
