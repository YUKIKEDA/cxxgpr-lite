// SPDX-License-Identifier: Apache-2.0
/// @file config_json.hpp
/// @brief 永続化された config.json メタデータに対する内部シリアライザおよびパーサの宣言。
/// @details ParsedConfig と、SaveInput および PersistRegistry をオンディスクの Exact GPR config.json
/// スキーマへ橋渡しする JSON シリアライズ／デシリアライズのエントリポイントを定義する。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"
#include "cxxgpr/kernel/spec.hpp"
#include "cxxgpr/persist/persist.hpp"
#include "cxxgpr/transform/input.hpp"
#include "cxxgpr/transform/target.hpp"

#include <cstddef>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "kernel/distance_desc.hpp"

/// @brief Exact GPR のシリアライズおよび読み込み用の内部永続化ヘルパー。
namespace cxxgpr::persist::detail
{

    /// @brief 永続化された config.json ファイルからパースおよび検証された設定メタデータ。
    /// @details モデル次元、因子メタデータ、カーネルツリー、尤度、および未学習・学習済みの入力／出力変換を保持する。
    struct ParsedConfig
    {
        /// @brief 学習サンプル数 n。
        std::size_t n{0};
        /// @brief 入力特徴量の次元数 d。
        std::size_t d{0};
        /// @brief model.safetensors に事前計算済みの Cholesky 因子 l と重みベクトル alpha が保存されている場合は true。
        bool has_factor{false};
        /// @brief ハイパーパラメータと境界を含むデシリアライズ済みのカーネル式仕様。
        std::optional<KernelSpec> kernel_spec;
        /// @brief 境界を含むデシリアライズ済みのガウス観測ノイズ尤度。
        std::optional<GaussianLikelihood> likelihood;
        /// @brief refit および into_trainer ワークフロー用に復元された未学習の入力変換。
        std::unique_ptr<transform::UnfittedInputTransform> x_unfitted;
        /// @brief 学習特徴量およびクエリ特徴量に適用される復元済みの学習済み入力変換。
        std::unique_ptr<transform::FittedInputTransform> x_transform;
        /// @brief refit および into_trainer ワークフロー用に復元された未学習の出力変換。
        std::unique_ptr<transform::UnfittedTargetTransform> y_unfitted;
        /// @brief 予測値の逆スケーリングに使用される復元済みの学習済み出力変換。
        std::unique_ptr<transform::FittedTargetTransform> y_transform;
        /// @brief 距離指定チェックポイントのカーネル構造記述（それ以外の場合は空）。
        std::optional<cxxgpr::detail::DistanceKernelDesc> distance_kernel;
        /// @brief 距離指定チェックポイントが座標を保持している場合（with_points）は true。
        bool distance_with_points{false};
        /// @brief トップレベルの `save_id` から読み込んだ省略可能なペアリング識別子。
        std::optional<std::string> save_id;
        /// @brief トップレベルの `optimizer` からパースされた省略可能な最適化器設定。
        std::optional<OptimizerVariant> optimizer;
        /// @brief ログ出力および検査用の、永続化された `optimizer` セクションのコンパクトな JSON テキスト。
        std::optional<std::string> optimizer_config_json;
    };

    /// @brief text が有効な UTF-8 であるか、すなわち JSON 文字列として書き込めるかを判定する。
    /// @param[in] text 検査対象のバイト列。
    /// @return JSON シリアライザが text を文字列値として受理できる場合は true。
    [[nodiscard]] bool is_valid_utf8(std::string_view text);

    /// @brief モデルメタデータ、カーネルツリー、尤度、および変換を config.json テキストへシリアライズする。
    /// @details 開区間付きの有界パラメータをエンコードし、ネスト深度および persist_id 規則を強制しながら
    /// カスタムカーネル／変換状態のシリアライズを委譲する。
    /// @param[in] input シリアライズ対象のモデル設定および変換への借用参照。
    /// @return 成功時は整形済み JSON 文字列、シリアライズまたは検証失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed カスタムコンポーネントが永続化不可または深度上限を超過した場合。
    [[nodiscard]] std::expected<std::string, GprError> serialize_config_json(const SaveInput& input);

    /// @brief シリアライズ済みの config.json ドキュメントへトップレベル `save_id` フィールドを挿入する。
    /// @details 計算済みのペアリング ID を追加する際にカスタム `persist_state_json()`
    /// コールバックの再呼び出しを回避する。
    /// @param[in] config_json serialize_config_json または serialize_distance_config_json により生成された
    /// 整形済み config.json テキスト。
    /// @param[in] save_id トップレベル `save_id` として保存する計算済みペアリング識別子。
    /// @return `save_id` を含む整形済み JSON 文字列。config_json をオブジェクトとしてパースできない場合は GprError。
    /// @retval GprErrorCode::PersistFailed config_json が有効な JSON オブジェクトでない場合。
    [[nodiscard]] std::expected<std::string, GprError> add_save_id_to_config_json(
        std::string_view config_json, std::string_view save_id
    );

    /// @brief 永続化された config.json ファイルを読み込み、検証して ParsedConfig へパースする。
    /// @details パース前に MAX_JSON_NESTING_DEPTH を強制し、format_version と factor_kind を検証し、
    /// 非互換な距離専用または非 Exact チェックポイントを拒否して、registry 経由でカスタム拡張を復元する。
    /// @param[in] path config.json のファイルシステムパス。
    /// @param[in] registry ユーザー定義カスタムカーネルおよび変換のファクトリを提供するレジストリ。
    /// @return 成功時は構築された ParsedConfig、I/O・スキーマ・バージョン・レジストリ失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed ファイル I/O、JSON
    /// スキーマ、モデル種別、またはレジストリ検索に失敗した場合。
    /// @retval GprErrorCode::UnsupportedPersistVersion format_version が FORMAT_VERSION と一致しない場合。
    [[nodiscard]] std::expected<ParsedConfig, GprError> parse_config_json(
        const std::filesystem::path& path, const PersistRegistry& registry
    );

    /// @brief 距離指定モデルを整形済み config.json テキストへシリアライズする。
    /// @param[in] input シリアライズ対象のモデル設定および変換への借用参照。
    /// @param[in] kernel モデルのカーネル構造記述。
    /// @return 整形済み JSON テキスト。カスタムコンポーネントが永続化不可の場合は GprError。
    /// @retval GprErrorCode::PersistFailed カスタムカーネルまたは変換が永続化不可、またはネストが深すぎる場合。
    [[nodiscard]] std::expected<std::string, GprError> serialize_distance_config_json(
        const DistanceSaveInput& input, const cxxgpr::detail::DistanceKernelDesc& kernel
    );

    /// @brief 距離指定チェックポイントの config.json を読み込み、検証およびパースする。
    /// @param[in] path config.json のファイルシステムパス。
    /// @param[in] registry カスタムカーネルおよび変換のファクトリを提供するレジストリ。
    /// @return 距離カーネル記述を含む構築済み ParsedConfig、または失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed ファイル、JSON スキーマ、またはレジストリ検索に失敗した場合、もしくは
    /// チェックポイントが座標モデルまたは非 Exact モデル（WrongModel）の場合。
    /// @retval GprErrorCode::UnsupportedPersistVersion format_version が FORMAT_VERSION と一致しない場合。
    [[nodiscard]] std::expected<ParsedConfig, GprError> parse_distance_config_json(
        const std::filesystem::path& path, const PersistRegistry& registry
    );

}  // namespace cxxgpr::persist::detail
