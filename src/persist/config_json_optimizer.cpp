// SPDX-License-Identifier: Apache-2.0
/// @file config_json_optimizer.cpp
/// @brief ハイパーパラメータ最適化器およびリスタート設定の JSON シリアライズおよびデシリアライズ。

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "config_json_common.hpp"

namespace cxxgpr::persist::detail
{
    namespace
    {
        /// @brief RestartConfig を JSON オブジェクト {"count", "seed"} へエンコードする。
        /// @param[in] restarts マルチスタートのリスタート設定。
        /// @return count と seed を格納した JSON オブジェクト。
        [[nodiscard]] nlohmann::json encode_restarts(const optimizer::RestartConfig& restarts)
        {
            return nlohmann::json{
                {"count", restarts.count},
                { "seed",  restarts.seed},
            };
        }

        /// @brief JSON オブジェクト {"count", "seed"} から RestartConfig をデコードする。
        /// @param[in] j 符号なし整数の count と seed を持つオブジェクトが期待される JSON 値。
        /// @return 検証済みの RestartConfig、または PersistFailed(Config)。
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

        /// @brief 最適化器 JSON オブジェクトから必須の有限 double フィールドを読み込む。
        /// @param[in] obj 最適化器本体の JSON オブジェクト。
        /// @param[in] key フィールド名。
        /// @return 有限の double 値、または PersistFailed(Config)。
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

        /// @brief 最適化器 JSON オブジェクトから必須の符号なし整数フィールドを読み込む。
        /// @param[in] obj 最適化器本体の JSON オブジェクト。
        /// @param[in] key フィールド名。
        /// @return 符号なし整数値、または PersistFailed(Config)。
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

    /// @brief OptimizerVariant を単一キーの config.json 表現へエンコードする。
    /// @param[in] opt 組み込みまたはカスタム最適化器の記述子。
    /// @return 成功時は単一キーの JSON オブジェクト、カスタム状態のエンコード失敗時は GprError。
    [[nodiscard]] std::expected<nlohmann::json, GprError> encode_optimizer(const OptimizerVariant& opt)
    {
        // 最適化器バリアントの具体型ごとに config.json 互換の単一キーオブジェクトを構築する。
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

    /// @brief レジストリファクトリを呼び出さずに単一キーの最適化器 JSON オブジェクトをデコードおよび検証する。
    /// @param[in] j トップレベル "optimizer" から読み込んだ JSON 値。
    /// @return パース済みの OptimizerVariant とコンパクトな JSON テキストのペア、または
    /// PersistFailed(Config/InvalidPersistId)。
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
            const auto opt = optimizer::NelderMead{}.with_max_iterations(*max_iter).with_tolerance(*tol).with_restarts(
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
