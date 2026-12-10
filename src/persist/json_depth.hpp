// SPDX-License-Identifier: Apache-2.0
/// @file json_depth.hpp
/// @brief 再帰パーサ呼び出し前の反復型 JSON ネスト深度ガード。
/// @details 文字列リテラルのエスケープを追跡しながら生の JSON テキストを線形走査し、
/// パーサのスタックオーバーフローを招くことなく過剰にネストされたペイロードを決定論的に拒否する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <cstddef>
#include <expected>
#include <string_view>

/// @brief Exact GPR のシリアライズおよび読み込み用の内部永続化ヘルパー。
namespace cxxgpr::persist::detail
{

    /// @brief 永続化された設定ファイルおよびテンソルヘッダに許容される JSON オブジェクト／配列の最大ネスト深度。
    inline constexpr std::size_t MAX_JSON_NESTING_DEPTH = 128U;

    /// @brief パース前に JSON オブジェクトおよび配列のネストが max_depth を超えないことを反復的に検査する。
    /// @details 文字列リテラル内の波括弧や角括弧を無視しつつ text を 1 回の線形パスで走査し、
    /// 悪意ある入力や破損した JSON 入力によるスタック枯渇を防ぐ。
    /// @param[in] text 検査対象の生 JSON テキスト。
    /// @param[in] max_depth '{' および '[' デリミタに許容される最大ネスト深度。
    /// @param[in] kind max_depth 超過時に報告する永続化エラーのサブカテゴリ。
    /// @return ネストが max_depth 以内なら空の expected、超過時は PersistFailed エラー。
    /// @retval GprErrorCode::PersistFailed 構造的なネスト深度が max_depth を超えた場合。
    [[nodiscard]] inline std::expected<void, GprError> check_json_max_depth(
        std::string_view text, std::size_t max_depth, PersistErrorKind kind
    )
    {
        std::size_t depth = 0U;
        bool in_string = false;
        bool escaped = false;
        for (const char ch : text)
        {
            // 文字列内のデリミタを無視するため、文字列リテラル状態とバックスラッシュエスケープを追跡する。
            if (in_string)
            {
                if (escaped)
                {
                    escaped = false;
                }
                else if (ch == '\\')
                {
                    escaped = true;
                }
                else if (ch == '"')
                {
                    in_string = false;
                }
                continue;
            }
            if (ch == '"')
            {
                in_string = true;
            }
            else if (ch == '{' || ch == '[')
            {
                // 構造的なネスト深度が max_depth を超えた時点で即座に失敗とする。
                ++depth;
                if (depth > max_depth)
                {
                    return std::unexpected(GprError::persist_failed(kind, "JSON nesting depth exceeds limit"));
                }
            }
            else if (ch == '}' || ch == ']')
            {
                // 不正な閉じデリミタは JSON パーサ側の処理に委ねるため、デクリメントは 0 でクランプする。
                if (depth > 0U)
                {
                    --depth;
                }
            }
        }
        return {};
    }

}  // namespace cxxgpr::persist::detail
