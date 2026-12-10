// SPDX-License-Identifier: Apache-2.0

/// @file checkpoint_io.hpp
/// @brief 座標チェックポイントと距離指定チェックポイントで共有するライブラリ内部のアトミックライター。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "safetensors.hpp"

/// @brief 永続化層のライブラリ内部ヘルパー。
namespace cxxgpr::persist::detail
{

    /// @brief ステージング用の一時ファイル経由で config.json と model.safetensors を書き込み、リネームして配置する。
    /// @param[in] dir 既存の出力先ディレクトリ。
    /// @param[in] cfg_str シリアライズ済みの config.json テキスト。
    /// @param[in] tensors model.safetensors に格納するテンソル群。
    /// @param[in] save_id model.safetensors の `__metadata__` に書き込む省略可能なペアリング識別子。
    /// @return 成功時は空の expected、書き込みまたはリネーム失敗時は GprError（一時ファイルは削除される）。
    /// @retval GprErrorCode::PersistFailed ファイルの書き込みまたはリネームに失敗した場合。
    [[nodiscard]] std::expected<void, GprError> write_checkpoint_files(
        const std::filesystem::path& dir,
        const std::string& cfg_str,
        std::span<const TensorWriteView> tensors,
        std::optional<std::string_view> save_id = std::nullopt
    );

}  // namespace cxxgpr::persist::detail
