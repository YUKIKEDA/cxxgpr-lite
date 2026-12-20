// SPDX-License-Identifier: Apache-2.0
/// @file persist_common.hpp
/// @brief 座標チェックポイントおよび距離指定チェックポイントの永続化で共有するライブラリ内部ヘルパー。

#pragma once

#include "cxxgpr/core/checked.hpp"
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

#include "checkpoint_io.hpp"
#include "config_json.hpp"
#include "core/finite_simd.hpp"
#include "persist/save_id.hpp"
#include "safetensors.hpp"

/// @brief 内部実装名前空間 `cxxgpr::persist::detail`。
namespace cxxgpr::persist::detail
{

    /// @brief 連続した型付き読み取り専用スパンの全要素が有限であるか検査する。
    /// @tparam T 浮動小数点要素型（`double` または `float`）。
    /// @param[in] sp 検査対象の読み取り専用スパン。
    /// @return 全要素が有限または空スパンの場合は空の `expected`、非有限要素を含む場合は `NonFiniteInput`。
    template <typename T>
    [[nodiscard]] inline std::expected<void, GprError> check_finite_span(std::span<const T> sp) noexcept
    {
        if (!cxxgpr::detail::all_finite_simd(sp.data(), sp.size()))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        return {};
    }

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

    /// @brief 出力ディレクトリを作成し、再パースなしで `save_id` を付与してチェックポイント一式を書き出す。
    /// @param[in] dir 出力先ディレクトリパス。
    /// @param[in,out] cfg_root 検証済みの `config.json` ルートオブジェクト（`save_id` が挿入される）。
    /// @param[in] tensors 書き出す Safetensors テンソル一覧。
    /// @return 成功時は空の expected、ディレクトリ作成またはファイル書き出し失敗時は `GprError`。
    [[nodiscard]] inline std::expected<void, GprError> finalize_and_write_checkpoint(
        const std::filesystem::path& dir, nlohmann::json& cfg_root, std::span<const TensorWriteView> tensors
    )
    {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Io, "failed to create target persistence directory")
            );
        }
        const std::string canonical_cfg = cfg_root.dump(2);
        const std::string sid = compute_save_id(canonical_cfg, tensors);
        cfg_root["save_id"] = sid;
        return write_checkpoint_files(dir, cfg_root.dump(2), tensors, sid);
    }

    /// @brief マップ済み Safetensors から保存済み RFP コレスキー因子 `l` と倍精度重み `alpha` のビューを読み取る。
    /// @param[in] st マップ済み Safetensors リーダー。
    /// @param[in] n 学習サンプル数。
    /// @param[out] out_is_mmap `l` が F64 ゼロコピー mmap の場合に `true` が設定される。
    /// @return 成功時は `(l_f32_or_f64_span, alpha_f64_span)`、欠落または検証失敗時は `GprError`。
    [[nodiscard]] inline std::expected<
        std::pair<std::variant<std::span<const float>, std::span<const double>>, std::span<const double>>,
        GprError>
        read_saved_factor_and_alpha_views(const MappedSafetensors& st, std::size_t n, bool& out_is_mmap)
    {
        auto rfp_len = checked_rfp_size(n);
        if (!rfp_len.has_value())
        {
            return std::unexpected(std::move(rfp_len).error());
        }
        const std::array<std::size_t, 1> rfp_shape{*rfp_len};
        const std::array<std::size_t, 1> a_shape{n};
        const auto dtype = st.dtype_of("l");
        if (!dtype.has_value())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "missing tensor in model.safetensors")
            );
        }
        std::variant<std::span<const float>, std::span<const double>> l_var;
        if (*dtype == TensorDtype::F64)
        {
            auto l_sp = st.read_f64("l", rfp_shape);
            if (!l_sp.has_value())
            {
                return std::unexpected(std::move(l_sp).error());
            }
            l_var = *l_sp;
            out_is_mmap = true;
        }
        else
        {
            auto l_sp = st.read_f32("l", rfp_shape);
            if (!l_sp.has_value())
            {
                return std::unexpected(std::move(l_sp).error());
            }
            l_var = *l_sp;
            out_is_mmap = false;
        }
        auto a_sp = st.read_f64("alpha", a_shape);
        if (!a_sp.has_value())
        {
            return std::unexpected(std::move(a_sp).error());
        }
        return std::pair{l_var, *a_sp};
    }

}  // namespace cxxgpr::persist::detail
