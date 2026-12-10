// SPDX-License-Identifier: Apache-2.0
/// @file save_id.hpp
/// @brief 永続化されたチェックポイントのコンテンツアドレス方式ペアリング識別子の計算および検証。
/// @details config.json（`save_id`）と model.safetensors（`__metadata__["cxxgpr.save_id"]`）で共有される
/// 32 文字の小文字 16 進 SHA-256 コンテンツ識別子を計算し、識別子構文を検証して、
/// 読み込み時に保存ペアの一致を強制する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "persist/safetensors.hpp"

/// @brief Exact GPR のシリアライズおよび読み込み用の内部永続化ヘルパー。
namespace cxxgpr::persist::detail
{

    /// @brief text が有効な 32 文字の小文字 16 進ペアリング識別子であれば true を返す。
    /// @param[in] text 候補の識別子文字列。
    /// @return text の長さが 32 であり、かつすべての文字が `[0-9a-f]` に含まれる場合のみ true。
    [[nodiscard]] bool is_valid_save_id(std::string_view text) noexcept;

    /// @brief config.json（save_id 除く）とテンソル群からチェックポイントのペアリング識別子を計算する。
    /// @details ドメインタグ `cxxgpr.save_id.v1\0`、長さプレフィックス付き config JSON バイト列、および
    /// 格納オフセット順の長さプレフィックス付きテンソル記述子と生ペイロードを SHA-256 でハッシュ化し、
    /// 先頭 16 バイトを 32 文字の小文字 16 進数として返す。
    /// @param[in] config_json_without_id トップレベルキー `save_id` を含まないシリアライズ済み config.json バイト列。
    /// @param[in] tensors model.safetensors のオフセット順に並んだテンソル記述子と生ペイロード。
    /// @return 32 文字の小文字 16 進ペアリング識別子。
    [[nodiscard]] std::string compute_save_id(
        std::string_view config_json_without_id, std::span<const TensorWriteView> tensors
    );

    /// @brief 読み込み時に config.json と model.safetensors のペアリング識別子が一致することを検証する。
    /// @details 両方の識別子が欠落している場合（レガシーチェックポイント）または両方が存在して一致する場合に成功する。
    /// 不一致または片側のみ存在する識別子は PersistFailed(Tensor) として拒否する。
    /// @param[in] config_id config.json から読み込んだ検証済みの省略可能な `save_id`。
    /// @param[in] tensor_id model.safetensors の `__metadata__` から読み込んだ検証済みの省略可能な `cxxgpr.save_id`。
    /// @return 一致した場合は空の expected、異なる保存処理由来のファイルであれば PersistFailed(Tensor)。
    /// @retval GprErrorCode::PersistFailed ペアリング識別子が異なるか、片方のファイルのみが識別子を持つ場合。
    [[nodiscard]] std::expected<void, GprError> check_save_id_pairing(
        const std::optional<std::string>& config_id, const std::optional<std::string>& tensor_id
    );

}  // namespace cxxgpr::persist::detail
