// SPDX-License-Identifier: Apache-2.0
/// @file persist_common.hpp
/// @brief Shared library-private helpers for coordinate and supplied-distance checkpoint persistence.

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/optimizer/fixed.hpp"
#include "cxxgpr/optimizer/optimizer.hpp"
#include "cxxgpr/persist/persist.hpp"

#include <cstddef>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "config_json.hpp"
#include "persist/save_id.hpp"
#include "safetensors.hpp"

namespace cxxgpr::persist::detail
{

    /// @brief Reinterprets a contiguous typed read-only span as a raw byte view for Safetensors output.
    template <typename T> [[nodiscard]] inline std::span<const std::byte> as_bytes(std::span<const T> s) noexcept
    {
        return std::as_bytes(s);
    }

    /// @brief Opens model.safetensors in `dir` and verifies its save_id pairing against config.json.
    [[nodiscard]] inline std::expected<std::shared_ptr<const MappedSafetensors>, GprError> open_paired_safetensors(
        const std::filesystem::path& dir, const std::optional<std::string>& config_save_id
    )
    {
        auto st = MappedSafetensors::open(dir / "model.safetensors");
        if (!st.has_value())
        {
            return std::unexpected(std::move(st).error());
        }
        if (auto paired = check_save_id_pairing(config_save_id, (*st)->save_id()); !paired.has_value())
        {
            return std::unexpected(std::move(paired).error());
        }
        return st;
    }

    /// @brief Returns the persisted optimizer kind when present.
    [[nodiscard]] inline std::optional<PersistOptimizerKind> optimizer_kind_opt(
        const std::optional<OptimizerVariant>& opt
    ) noexcept
    {
        return opt.has_value() ? std::optional<PersistOptimizerKind>{optimizer_kind_of(*opt)} : std::nullopt;
    }

    /// @brief Returns a non-owning view of the persisted optimizer JSON text when present.
    [[nodiscard]] inline std::optional<std::string_view> optimizer_config_json_opt(
        const std::optional<std::string>& json
    ) noexcept
    {
        return json.has_value() ? std::optional<std::string_view>{std::string_view(*json)} : std::nullopt;
    }

    /// @brief Returns the custom optimizer persist_id when a custom optimizer was persisted.
    [[nodiscard]] inline std::optional<std::string_view> custom_optimizer_persist_id_opt(
        const std::optional<OptimizerVariant>& opt
    ) noexcept
    {
        if (!opt.has_value())
        {
            return std::nullopt;
        }
        const auto* custom = std::get_if<CustomOptimizerDesc>(&*opt);
        return custom != nullptr ? std::optional<std::string_view>{std::string_view(custom->persist_id)}
                                 : std::nullopt;
    }

    /// @brief Returns the custom optimizer state JSON when a custom optimizer was persisted.
    [[nodiscard]] inline std::optional<std::string_view> custom_optimizer_state_json_opt(
        const std::optional<OptimizerVariant>& opt
    ) noexcept
    {
        if (!opt.has_value())
        {
            return std::nullopt;
        }
        const auto* custom = std::get_if<CustomOptimizerDesc>(&*opt);
        return custom != nullptr ? std::optional<std::string_view>{std::string_view(custom->state_json)}
                                 : std::nullopt;
    }

    /// @brief Resolves a persisted OptimizerVariant into a runnable CustomOptimizerHandle and optimize flag.
    [[nodiscard]] inline std::expected<std::pair<CustomOptimizerHandle, bool>, GprError> resolve_optimizer_handle(
        const OptimizerVariant& opt, const PersistRegistry& registry
    )
    {
        return std::visit(
            [&registry](const auto& o) -> std::expected<std::pair<CustomOptimizerHandle, bool>, GprError>
        {
            using T = std::decay_t<decltype(o)>;
            if constexpr (std::same_as<T, CustomOptimizerDesc>)
            {
                auto handle = registry.create_optimizer(o.persist_id, o.state_json);
                if (!handle.has_value())
                {
                    return std::unexpected(std::move(handle).error());
                }
                if (!handle->optimize)
                {
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Config, "custom optimizer factory returned empty optimize callback"
                        )
                    );
                }
                return std::pair<CustomOptimizerHandle, bool>{std::move(*handle), true};
            }
            else
            {
                const bool should_opt = !std::same_as<T, optimizer::Fixed>;
                CustomOptimizerHandle h{
                    .optimize = [o](optimizer::Objective& obj, std::span<const double> init)
                { return cxxgpr::detail::invoke_optimizer(o, obj, init); },
                    .uses_change_indices = optimizer_uses_change_indices_v<T>,
                };
                return std::pair<CustomOptimizerHandle, bool>{std::move(h), should_opt};
            }
        }, opt
        );
    }

}  // namespace cxxgpr::persist::detail
