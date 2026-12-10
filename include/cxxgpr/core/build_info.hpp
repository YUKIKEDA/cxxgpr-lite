// SPDX-License-Identifier: Apache-2.0
/// @file build_info.hpp
/// @brief 構造化されたビルド来歴・依存関係メタデータの型とアクセサ。
/// @details 再現性の追跡およびベースライン検証のため、ツールチェーン、Git リビジョン、
/// 浮動小数点設定、リンク済み依存ライブラリのバージョンを公開する。

#pragma once

#include <string>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief リンクされたサードパーティ依存ライブラリの名称とセマンティックバージョン。
    /// @details コンパイル時に依存ヘッダまたはパッケージバージョンマクロから設定される。
    struct DependencyVersion
    {
        /// @brief リンクされた依存ライブラリの正規パッケージ識別子。
        std::string name;
        /// @brief major.minor.patch 形式のセマンティックバージョン文字列。
        std::string version;
    };

    /// @brief 再現性追跡およびベースライン検証用のビルド・ツールチェーン・依存関係来歴情報。
    /// @details スキーマ識別子、ライブラリバージョン、Git の状態、コンパイラおよびプラットフォームキー、
    /// ビルド構成、浮動小数点モード、リンク済みサードパーティ依存バージョンを保持する。
    struct BuildInfo
    {
        /// @brief 来歴ペイロードのスキーマバージョン識別子（例: "cxxgpr.build-info/1"）。
        std::string schema;
        /// @brief コンパイルされた cxxgpr ライブラリのセマンティックバージョン文字列。
        std::string version;
        /// @brief 構成・ビルド時に記録された Git コミットハッシュ。
        std::string git_commit;
        /// @brief ビルド時に作業ツリーへ未コミットの変更が存在した場合に true。
        bool uncommitted_changes = false;
        /// @brief 人間が読める形式のコンパイラ識別文字列。
        std::string compiler;
        /// @brief ターゲット OS およびアーキテクチャの説明。
        std::string platform;
        /// @brief ベースライン成果物のキーとして使用する正規化済み os-arch-compiler トリプレット。
        std::string platform_key;
        /// @brief CMake ビルド構成名（Debug や Release など）。
        std::string configuration;
        /// @brief 有効な浮動小数点精度および縮約（contraction）設定の説明。
        std::string floating_point;
        /// @brief リンクされたサードパーティ依存バージョンの順序付きリスト。
        std::vector<DependencyVersion> dependencies;
    };

    /// @brief コンパイル済み cxxgpr ライブラリの構造化ビルド来歴を返す。
    /// @details コンパイル時のバージョン、Git 状態、プラットフォーム、依存関係マクロを
    /// BuildInfo スナップショットとして組み立てる。
    /// @return 現在のライブラリビルドを記述した BuildInfo インスタンス。
    [[nodiscard]] BuildInfo build_info();

    /// @brief 構造化ビルド来歴を整形済み JSON 文字列として返す。
    /// @details build_info() の出力を 2 スペースインデント・末尾改行付きの
    /// JSON オブジェクトへ変換する。
    /// @return build_info() の整形済み JSON 文字列表現。
    [[nodiscard]] std::string build_info_json();

}  // namespace cxxgpr
