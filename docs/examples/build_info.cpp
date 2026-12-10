// SPDX-License-Identifier: Apache-2.0
// リンクされた cxxgpr ライブラリのビルド来歴を確認する。
#include <cxxgpr/core/build_info.hpp>

#include <iostream>

int main()
{
    // [struct]
    const cxxgpr::BuildInfo info = cxxgpr::build_info();
    std::cout << "schema:        " << info.schema << '\n'
              << "version:       " << info.version << '\n'
              << "git commit:    " << info.git_commit << (info.uncommitted_changes ? " (dirty)" : "") << '\n'
              << "compiler:      " << info.compiler << '\n'
              << "platform:      " << info.platform << '\n'
              << "platform key:  " << info.platform_key << '\n'
              << "configuration: " << info.configuration << '\n'
              << "fp mode:      " << info.floating_point << '\n';
    for (const cxxgpr::DependencyVersion& dep : info.dependencies)
    {
        std::cout << "dependency:    " << dep.name << ' ' << dep.version << '\n';
    }
    // [end]

    // [json]
    // 同じデータを単一の JSON ドキュメントとして出力（ログやバグ報告に便利）。
    const std::string json = cxxgpr::build_info_json();
    std::cout << '\n' << json;
    // [end]

    // ライブラリがバージョンを返さない場合、または JSON にそれが含まれない場合は失敗とする。
    const bool ok = !info.version.empty() && json.find(info.version) != std::string::npos;
    return ok ? 0 : 1;
}
