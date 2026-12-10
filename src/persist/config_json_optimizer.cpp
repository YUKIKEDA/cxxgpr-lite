// SPDX-License-Identifier: Apache-2.0
/// @file config_json_optimizer.cpp
/// @brief JSON serialization and deserialization for hyperparameter optimizers and restart configs.

#include "config_json_common.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace cxxgpr::persist::detail
{
    namespace
    {
        /// @brief Encodes a RestartConfig into a JSON object {"count", "seed"}.
        /// @param[in] restarts Multi-start restart configuration.
        /// @return JSON object storing count and seed.
        [[nodiscard]] nlohmann::json encode_restarts(const optimizer::RestartConfig& restarts)
        {
            return nlohmann::json{
                {"count", restarts.count},
                { "seed",  restarts.seed},
            };
        }

        /// @brief Decodes a RestartConfig JSON object {"count", "seed"}.
        /// @param[in] j JSON value expected to be an object with unsigned integer count and seed.
        /// @return Validated RestartConfig or PersistFailed(Config).
        [[nodiscard]] std::expected<optimizer::RestartConfig, GprError> decode_restarts(const nlohmann::json& j)
        {
            if (!j.is_object() || !j.contains("count") || !j.contains("seed") || !j["count"].is_number_unsigned()
                || !j["seed"].is_number_unsigned())
            {
                return std::unexpected(config_err("optimizer restarts must contain unsigned integer count and seed"));
            }
            return optimizer::RestartConfig{
                .count = j["count"].get<std::size_t>(),
                .seed = j["seed"].get<std::uint64_t>(),
            };
        }

        /// @brief Reads a required finite double field from an optimizer JSON object.
        /// @param[in] obj Optimizer body JSON object.
        /// @param[in] key Field name.
        /// @return Finite double value, or PersistFailed(Config).
        [[nodiscard]] std::expected<double, GprError> require_finite_double(
            const nlohmann::json& obj, std::string_view key
        )
        {
            const auto it = obj.find(key);
            if (it == obj.end() || !it->is_number())
            {
                return std::unexpected(config_err("optimizer missing numeric field " + std::string(key)));
            }
            const double val = it->get<double>();
            if (!std::isfinite(val))
            {
                return std::unexpected(config_err("optimizer field " + std::string(key) + " must be finite"));
            }
            return val;
        }

        /// @brief Reads a required unsigned integer field from an optimizer JSON object.
        /// @param[in] obj Optimizer body JSON object.
        /// @param[in] key Field name.
        /// @return Unsigned integer value, or PersistFailed(Config).
        [[nodiscard]] std::expected<std::size_t, GprError> require_unsigned_size(
            const nlohmann::json& obj, std::string_view key
        )
        {
            const auto it = obj.find(key);
            if (it == obj.end() || !it->is_number_unsigned())
            {
                return std::unexpected(config_err("optimizer missing unsigned integer field " + std::string(key)));
            }
            return it->get<std::size_t>();
        }

    }  // namespace

    /// @brief Encodes an OptimizerVariant into its single-key config.json representation.
    /// @param[in] opt Built-in or custom optimizer descriptor.
    /// @return Single-key JSON object on success, or GprError if a custom state cannot be encoded.
    [[nodiscard]] std::expected<nlohmann::json, GprError> encode_optimizer(const OptimizerVariant& opt)
    {
        return std::visit(
            [](const auto& o) -> std::expected<nlohmann::json, GprError>
        {
            using T = std::decay_t<decltype(o)>;
            if constexpr (std::same_as<T, optimizer::NelderMead>)
            {
                return nlohmann::json{
                    {"nelder_mead",
                     {{"max_iterations", o.max_iterations()}, {"tolerance", o.tolerance()},
                            {"restarts", encode_restarts(o.restarts())}}}
                };
            }
            else if constexpr (std::same_as<T, optimizer::FastSimulatedAnnealing>)
            {
                const std::string_view bp =
                    o.boundary_policy() == optimizer::BoundaryPolicy::Reflect ? "reflect" : "clamp";
                return nlohmann::json{
                    {"fsa",
                     {{"max_iterations", o.max_iterations()}, {"initial_temperature", o.initial_temperature()},
                            {"cooling_rate", o.cooling_rate()}, {"seed", o.seed()}, {"boundary_policy", bp},
                            {"restarts", encode_restarts(o.restarts())}}}
                };
            }
            else if constexpr (std::same_as<T, optimizer::Fixed>)
            {
                return nlohmann::json{
                    {"fixed", nlohmann::json::object()}
                };
            }
            else
            {
                if (auto valid = validate_persist_id(o.persist_id); !valid.has_value())
                {
                    return std::unexpected(std::move(valid).error());
                }
                auto state = encode_custom_state(o.state_json);
                if (!state.has_value())
                {
                    return std::unexpected(std::move(state).error());
                }
                return nlohmann::json{
                    {"custom", {{"persist_id", o.persist_id}, {"state", std::move(*state)}}}
                };
            }
        }, opt
        );
    }

    /// @brief Decodes and validates a single-key optimizer JSON object without invoking registry factories.
    /// @param[in] j JSON value read from top-level "optimizer".
    /// @return Pair of parsed OptimizerVariant and compact JSON text, or PersistFailed(Config/InvalidPersistId).
    [[nodiscard]] std::expected<std::pair<OptimizerVariant, std::string>, GprError> decode_optimizer(
        const nlohmann::json& j
    )
    {
        if (!j.is_object() || j.size() != 1U)
        {
            return std::unexpected(config_err("optimizer must be a single-key object"));
        }
        const auto it = j.begin();
        const std::string& key = it.key();
        const nlohmann::json& body = it.value();
        if (!body.is_object())
        {
            return std::unexpected(config_err("optimizer body must be an object"));
        }
        const std::string compact = j.dump();

        if (key == "fixed")
        {
            return std::pair<OptimizerVariant, std::string>{OptimizerVariant(optimizer::Fixed{}), compact};
        }
        if (key == "nelder_mead")
        {
            auto max_iter = require_unsigned_size(body, "max_iterations");
            auto tol = require_finite_double(body, "tolerance");
            if (!max_iter.has_value())
            {
                return std::unexpected(std::move(max_iter).error());
            }
            if (!tol.has_value())
            {
                return std::unexpected(std::move(tol).error());
            }
            if (!body.contains("restarts"))
            {
                return std::unexpected(config_err("nelder_mead optimizer missing restarts"));
            }
            auto restarts = decode_restarts(body["restarts"]);
            if (!restarts.has_value())
            {
                return std::unexpected(std::move(restarts).error());
            }
            const auto opt =
                optimizer::NelderMead{}.with_max_iterations(*max_iter).with_tolerance(*tol).with_restarts(
                    restarts->count, restarts->seed
                );
            return std::pair<OptimizerVariant, std::string>{OptimizerVariant(opt), compact};
        }
        if (key == "fsa")
        {
            auto max_iter = require_unsigned_size(body, "max_iterations");
            auto init_t = require_finite_double(body, "initial_temperature");
            auto cool = require_finite_double(body, "cooling_rate");
            if (!max_iter.has_value())
            {
                return std::unexpected(std::move(max_iter).error());
            }
            if (!init_t.has_value())
            {
                return std::unexpected(std::move(init_t).error());
            }
            if (!cool.has_value())
            {
                return std::unexpected(std::move(cool).error());
            }
            if (!body.contains("seed") || !body["seed"].is_number_unsigned())
            {
                return std::unexpected(config_err("fsa optimizer missing unsigned integer seed"));
            }
            if (!body.contains("boundary_policy") || !body["boundary_policy"].is_string())
            {
                return std::unexpected(config_err("fsa optimizer missing string boundary_policy"));
            }
            const std::string bp_str = body["boundary_policy"].get<std::string>();
            optimizer::BoundaryPolicy bp = optimizer::BoundaryPolicy::Clamp;
            if (bp_str == "clamp")
            {
                bp = optimizer::BoundaryPolicy::Clamp;
            }
            else if (bp_str == "reflect")
            {
                bp = optimizer::BoundaryPolicy::Reflect;
            }
            else
            {
                return std::unexpected(config_err("unknown fsa boundary_policy: " + bp_str));
            }
            if (!body.contains("restarts"))
            {
                return std::unexpected(config_err("fsa optimizer missing restarts"));
            }
            auto restarts = decode_restarts(body["restarts"]);
            if (!restarts.has_value())
            {
                return std::unexpected(std::move(restarts).error());
            }
            const auto opt = optimizer::FastSimulatedAnnealing{}
                                 .with_max_iterations(*max_iter)
                                 .with_initial_temperature(*init_t)
                                 .with_cooling_rate(*cool)
                                 .with_seed(body["seed"].get<std::uint64_t>())
                                 .with_boundary_policy(bp)
                                 .with_restarts(restarts->count, restarts->seed);
            return std::pair<OptimizerVariant, std::string>{OptimizerVariant(opt), compact};
        }
        if (key == "custom")
        {
            if (!body.contains("persist_id") || !body["persist_id"].is_string() || !body.contains("state"))
            {
                return std::unexpected(config_err("custom optimizer missing persist_id or state"));
            }
            const std::string pid = body["persist_id"].get<std::string>();
            if (auto valid = validate_persist_id(pid); !valid.has_value())
            {
                return std::unexpected(std::move(valid).error());
            }
            const std::string state_str =
                body["state"].is_string() ? body["state"].get<std::string>() : body["state"].dump();
            return std::pair<OptimizerVariant, std::string>{
                OptimizerVariant(CustomOptimizerDesc{.persist_id = pid, .state_json = state_str}), compact
            };
        }
        return std::unexpected(config_err("unknown optimizer kind: " + key));
    }

}  // namespace cxxgpr::persist::detail
