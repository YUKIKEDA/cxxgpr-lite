// SPDX-License-Identifier: Apache-2.0
/// @file build_info.cpp
/// @brief ビルド来歴情報の収集および JSON シリアライズの実装。
/// @details コンパイル時のビルド構成マクロと依存関係バージョンヘッダを
/// BuildInfo 構造体および整形済み JSON 文字列へと実体化する。

#include "cxxgpr/core/build_info.hpp"

#include "cxxgpr/build_config.hpp"
#include "cxxgpr/git_revision.hpp"

#include <nlohmann/json.hpp>

#include <format>
#include <string>

namespace cxxgpr
{

    /// @brief 生成されたビルドマクロと依存関係マクロから BuildInfo スナップショットを構築する。
    /// @details Git メタデータ、正規化プラットフォームキー、ビルド構成、および
    /// nlohmann_json と BLAS バックエンドのバージョンを設定する。
    /// @return 情報が設定された BuildInfo 値。
    BuildInfo build_info()
    {
        // スキーマバージョンとコンパイル時のライブラリおよび Git 来歴フィールドを設定する。
        BuildInfo info;
        info.schema = "cxxgpr.build-info/1";
        info.version = CXXGPR_VERSION;
        info.git_commit = CXXGPR_GIT_COMMIT;
        info.uncommitted_changes = (CXXGPR_GIT_DIRTY != 0);
        info.compiler = CXXGPR_COMPILER;
        info.platform = CXXGPR_PLATFORM;
        // OS・アーキテクチャ・コンパイラのキーを結合し、ベースライン参照用の三つ組を作成する。
        info.platform_key = std::format("{}-{}-{}", CXXGPR_OS_KEY, CXXGPR_ARCH_KEY, CXXGPR_COMPILER_KEY);
        info.configuration = CXXGPR_BUILD_CONFIGURATION;
        info.floating_point = CXXGPR_FLOATING_POINT;
        // リンクされた依存関係の正確な major.minor.patch バージョンを記録する。
        info.dependencies = {
            DependencyVersion{
                              .name = "nlohmann_json",
                              .version = std::format(
                    "{}.{}.{}", NLOHMANN_JSON_VERSION_MAJOR, NLOHMANN_JSON_VERSION_MINOR, NLOHMANN_JSON_VERSION_PATCH
                ), },
            DependencyVersion{
                              .name = "blas_backend",
                              .version = CXXGPR_BLAS_BACKEND_NAME,
                              },
        };
        return info;
    }

    /// @brief 現在のビルド来歴情報をインデント付き JSON 文字列としてシリアライズする。
    /// @details BuildInfo の各フィールドと依存関係エントリを、末尾に単一の改行を持つ
    /// JSON オブジェクトへと変換する。
    /// @return build_info() を表す 2 スペースインデントの JSON 文字列。
    std::string build_info_json()
    {
        const BuildInfo info = build_info();
        // 各依存関係エントリを明示的な name/version の JSON オブジェクトにシリアライズする。
        nlohmann::json deps = nlohmann::json::array();
        for (const auto& dep : info.dependencies)
        {
            deps.push_back({
                {   "name",    dep.name},
                {"version", dep.version}
            });
        }
        // トップレベルの来歴キーを組み立て、末尾 LF 付きの 2 スペースインデント JSON を出力する。
        const nlohmann::json doc = {
            {             "schema",              info.schema},
            {            "version",             info.version},
            {         "git_commit",          info.git_commit},
            {"uncommitted_changes", info.uncommitted_changes},
            {           "compiler",            info.compiler},
            {           "platform",            info.platform},
            {       "platform_key",        info.platform_key},
            {      "configuration",       info.configuration},
            {     "floating_point",      info.floating_point},
            {       "dependencies",                     deps},
        };
        return doc.dump(2) + '\n';
    }

}  // namespace cxxgpr
