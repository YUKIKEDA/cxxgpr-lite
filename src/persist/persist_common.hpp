// SPDX-License-Identifier: Apache-2.0
/// @file persist_common.hpp
/// @brief 座標チェックポイントおよび距離指定チェックポイントの永続化で共有するライブラリ内部ヘルパー。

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

/// @brief 内部実装名前空間 `cxxgpr::persist::detail`。
namespace cxxgpr::persist::detail
{

    /// @brief 連続した型付き読み取り専用スパンを Safetensors 出力用の生バイトビューとして再解釈する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] s `s` パラメータ。
    /// @return `as_bytes` の計算結果。
    template <typename T> [[nodiscard]] inline std::span<const std::byte> as_bytes(std::span<const T> s) noexcept
    {
        return std::as_bytes(s);
    }

    /// @brief `dir` 内の model.safetensors を開き、config.json との save_id ペアリングを検証する。
    /// @param[in] dir モデル保存・読み込み対象のディレクトリパス。
    /// @param[in] config_save_id `config_save_id` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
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

    /// @brief 永続化された最適化器種別が存在すれば返す。
    /// @param[in] opt ハイパーパラメータ最適化器の設定バリアント。
    /// @return `optimizer_kind_opt` の計算結果。
    [[nodiscard]] inline std::optional<PersistOptimizerKind> optimizer_kind_opt(
        const std::optional<OptimizerVariant>& opt
    ) noexcept
    {
        return opt.has_value() ? std::optional<PersistOptimizerKind>{optimizer_kind_of(*opt)} : std::nullopt;
    }

    /// @brief 永続化された最適化器 JSON テキストが存在すれば非所有ビューを返す。
    /// @param[in] json `json` パラメータ。
    /// @return `optimizer_config_json_opt` の計算結果。
    [[nodiscard]] inline std::optional<std::string_view> optimizer_config_json_opt(
        const std::optional<std::string>& json
    ) noexcept
    {
        return json.has_value() ? std::optional<std::string_view>{std::string_view(*json)} : std::nullopt;
    }

    /// @brief カスタム最適化器が永続化されている場合、その persist_id を返す。
    /// @param[in] opt ハイパーパラメータ最適化器の設定バリアント。
    /// @return `custom_optimizer_persist_id_opt` の計算結果。
    [[nodiscard]] inline std::optional<std::string_view> custom_optimizer_persist_id_opt(
        const std::optional<OptimizerVariant>& opt
    ) noexcept
    {
        if (!opt.has_value())
        {
            return std::nullopt;
        }
        const auto* custom = std::get_if<CustomOptimizerDesc>(&*opt);
        return custom != nullptr ? std::optional<std::string_view>{std::string_view(custom->persist_id)} : std::nullopt;
    }

    /// @brief カスタム最適化器が永続化されている場合、その状態 JSON を返す。
    /// @param[in] opt ハイパーパラメータ最適化器の設定バリアント。
    /// @return `custom_optimizer_state_json_opt` の計算結果。
    [[nodiscard]] inline std::optional<std::string_view> custom_optimizer_state_json_opt(
        const std::optional<OptimizerVariant>& opt
    ) noexcept
    {
        if (!opt.has_value())
        {
            return std::nullopt;
        }
        const auto* custom = std::get_if<CustomOptimizerDesc>(&*opt);
        return custom != nullptr ? std::optional<std::string_view>{std::string_view(custom->state_json)} : std::nullopt;
    }

    /// @brief 永続化された OptimizerVariant を実行可能な CustomOptimizerHandle と optimize フラグへ解決する。
    /// @param[in] opt ハイパーパラメータ最適化器の設定バリアント。
    /// @param[in] registry カスタム拡張の永続化レジストリ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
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
