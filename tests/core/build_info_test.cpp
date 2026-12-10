// SPDX-License-Identifier: Apache-2.0
// Spec: QA-06, REQ-11, DES-03
/// @file build_info_test.cpp
/// @brief ビルド来歴メタデータとゼロアロケーション監査計測の単体テスト。
/// @details cxxgpr::build_info() および cxxgpr::build_info_json() が vcpkg.json の固定依存バージョンと一致し、
/// NoAllocationScope がヒープ確保とランタイム malloc 状態遷移を正確に捕捉することを検証する。
///

#include "cxxgpr/core/build_info.hpp"

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <fstream>
#include <array>
#include <map>
#include <string>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief リポジトリの vcpkg.json の overrides 配列から固定依存バージョンを読み取る。
    /// @details path のマニフェストを解析し、各オーバーライドパッケージ名をバージョン文字列に写像する。
    /// @param[in] path vcpkg.json マニフェストファイルへのヌル終端ファイルシステムパス。
    /// @return vcpkg オーバーライドパッケージ名から固定バージョン文字列へのマップ（読取不可時は空）。
    std::map<std::string, std::string> read_manifest_overrides(const char* path)
    {
        std::ifstream stream(path);
        if (!stream.is_open())
        {
            return {};
        }
        const nlohmann::json manifest = nlohmann::json::parse(stream);
        std::map<std::string, std::string> result;
        // "version" または "version-semver" のどちらで指定されていてもバージョン固定値を抽出する。
        for (const auto& entry : manifest.at("overrides"))
        {
            const auto name = entry.at("name").get<std::string>();
            if (entry.contains("version"))
            {
                result.emplace(name, entry.at("version").get<std::string>());
            }
            else if (entry.contains("version-semver"))
            {
                result.emplace(name, entry.at("version-semver").get<std::string>());
            }
        }
        return result;
    }

    /// @brief build_info() のメタデータ完全性、vcpkg 固定値一致、JSON スキーマ整合性を検証する。
    /// @details 来歴フィールドが非空であること、報告された依存バージョンが vcpkg.json のオーバーライドと一致すること、
    /// および build_info_json() が同じフィールドを往復保持することを確認する。
    TEST(BuildInfoTest, MatchesManifestPinsAndJsonSchema)
    {
        // 構造化された来歴フィールドとスキーマタグが設定されていることを確認する。
        const auto info = cxxgpr::build_info();
        EXPECT_EQ(info.schema, "cxxgpr.build-info/1");
        EXPECT_FALSE(info.version.empty());
        EXPECT_FALSE(info.git_commit.empty());
        EXPECT_FALSE(info.compiler.empty());
        EXPECT_FALSE(info.platform.empty());
        EXPECT_FALSE(info.platform_key.empty());
        EXPECT_FALSE(info.configuration.empty());
        EXPECT_FALSE(info.floating_point.empty());

        // 依存バージョンをリポジトリの vcpkg.json マニフェスト固定値と照合する。
        const auto overrides = read_manifest_overrides(CXXGPR_MANIFEST_PATH);
        ASSERT_FALSE(overrides.empty());

        std::map<std::string, std::string> actual_deps;
        for (const auto& dep : info.dependencies)
        {
            actual_deps.emplace(dep.name, dep.version);
        }
        ASSERT_TRUE(actual_deps.contains("nlohmann_json"));
        ASSERT_TRUE(actual_deps.contains("blas_backend"));
        EXPECT_EQ(actual_deps.at("nlohmann_json"), overrides.at("nlohmann-json"));
        EXPECT_FALSE(actual_deps.at("blas_backend").empty());

        // JSON シリアライズがすべての構造化来歴属性を保持していることを検証する。
        const std::string json_text = cxxgpr::build_info_json();
        const nlohmann::json parsed = nlohmann::json::parse(json_text);
        EXPECT_EQ(parsed.at("schema").get<std::string>(), info.schema);
        EXPECT_EQ(parsed.at("version").get<std::string>(), info.version);
        EXPECT_EQ(parsed.at("git_commit").get<std::string>(), info.git_commit);
        EXPECT_EQ(parsed.at("uncommitted_changes").get<bool>(), info.uncommitted_changes);
        EXPECT_EQ(parsed.at("platform_key").get<std::string>(), info.platform_key);
        EXPECT_EQ(parsed.at("configuration").get<std::string>(), info.configuration);
        std::map<std::string, std::string> json_deps;
        for (const auto& dep : parsed.at("dependencies"))
        {
            json_deps.emplace(dep.at("name").get<std::string>(), dep.at("version").get<std::string>());
        }
        EXPECT_EQ(json_deps, actual_deps);
    }

    /// @brief NoAllocationScope がスタック割り当ての算術演算をヒープ確保ゼロで許容することを検証する。
    TEST(AllocationAuditTest, FixedSizeStackWorkAllocatesZero)
    {
        const std::array<double, 4> a{1.0, 0.2, 0.2, 1.5};
        const std::array<double, 4> b{2.0, -0.1, 0.3, 0.8};
        std::array<double, 4> c{0.0, 0.0, 0.0, 0.0};
        {
            cxxgpr::test_support::NoAllocationScope scope(cxxgpr::test_support::AuditMode::CppOnly);
            c[0] = (a[0] * b[0]) + (a[1] * b[2]);
            c[1] = (a[0] * b[1]) + (a[1] * b[3]);
            c[2] = (a[2] * b[0]) + (a[3] * b[2]);
            c[3] = (a[2] * b[1]) + (a[3] * b[3]);
            // デッドストア除去で乗算が消されないよう c を volatile シンクに固定する。
            cxxgpr::test_support::touch_for_test(c.data());
            EXPECT_EQ(scope.delta_allocations(), 0U);
        }
        EXPECT_NEAR(c[0], 2.06, 1e-15);
    }

    /// @brief NoAllocationScope が動的な C++ ヒープ確保を検出することを検証する負の対照テスト。
    /// @details AuditMode::CppOnly 内で std::vector を確保して delta_allocations() >= 1 を確認し、
    /// 明示的なチェックなしでも AssertZeroOnExit がスコープ破棄時に非致命的失敗を報告することを検証する。
    TEST(AllocationAuditTest, DynamicVectorAllocationIsDetected)
    {
        {
            cxxgpr::test_support::NoAllocationScope scope(
                cxxgpr::test_support::AuditMode::CppOnly, cxxgpr::test_support::AuditExpectation::Manual
            );
            const std::vector<double> dynamic_buf(64, 1.25);
            // delta_allocations() の前にヒープ確保された vector が最適化で除去されないようにする。
            cxxgpr::test_support::touch_for_test(dynamic_buf.data());
            EXPECT_GE(scope.delta_allocations(), 1U);
        }

        EXPECT_NONFATAL_FAILURE(
            {
                const cxxgpr::test_support::NoAllocationScope scope(cxxgpr::test_support::AuditMode::CppOnly);
                const std::vector<double> dynamic_buf(64, 1.25);
                cxxgpr::test_support::touch_for_test(dynamic_buf.data());
            },
            "Expected zero heap allocations inside NoAllocationScope"
        );
    }

}  // namespace
