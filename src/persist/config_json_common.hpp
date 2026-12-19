// SPDX-License-Identifier: Apache-2.0
/// @file config_json_common.hpp
/// @brief config.json シリアライズ用の共有内部 JSON ヘルパーおよびコーデック宣言。

#pragma once

#include "cxxgpr/core/interval.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config_json.hpp"
#include "core/noinline.hpp"
#include "json_depth.hpp"

/// @brief 内部実装名前空間 `cxxgpr::persist::detail`。
namespace cxxgpr::persist::detail
{
    /// @brief カーネルツリーおよび変換ツリーのエンコード／デコード時に許可される再帰 AST 深度の上限。
    inline constexpr std::size_t k_max_nesting_depth = 128U;

    /// @brief reason を持つ PersistFailed(Config) エラーを構築する。
    /// @param[in] reason 設定エラーを説明する診断メッセージ。
    /// @return PersistErrorKind::Config を持つ GprError。
    [[nodiscard]] inline GprError config_err(std::string reason)
    {
        return GprError::persist_failed(PersistErrorKind::Config, std::move(reason));
    }

    /// @brief 1 回の再帰エンコードまたはデコードパスにおけるエラー（最初に失敗したノードによって記録される）。
    /// @details 再帰関数は何も返さずスロットにエラーが入った時点で即座に停止するため、どのネスト階層でも
    /// スタック上に std::expected（GprError 単体でも数百バイトを占める）を保持せずに済む。
    using ErrorSlot = std::optional<GprError>;

    /// @brief 独立したスタックフレーム内で reason を持つ PersistFailed(Config) を err に記録する。
    /// @param[out] err 実行中パスのエラースロット。
    /// @param[in] reason 設定エラーを説明する診断メッセージ。
    CXXGPR_NOINLINE inline void fail_config(ErrorSlot& err, const char* reason)
    {
        err.emplace(config_err(reason));
    }

    /// @brief 非再帰ステップを独立したスタックフレームで実行し、その値またはエラーを格納する。
    /// @details 再帰エンコーダおよびデコーダは std::expected・JSON オブジェクト・エラーメッセージを構築する
    /// すべてのステップを本関数へ委譲することで、それらの一時オブジェクトがネスト階層ごとではなく
    /// スタック上で 1 回分のみ占有されるようにする。
    /// @tparam Out ステップの値を代入可能な出力先型。
    /// @tparam Step Out へ代入可能な値を持つ std::expected を返す呼び出し可能オブジェクト。
    /// @param[out] out 成功時にステップの値を格納する出力先（失敗時は変更されない）。
    /// @param[out] err 失敗時にステップのエラーを受け取るエラースロット。
    /// @param[in] step 実行する非再帰ステップ。
    template <typename Out, typename Step> CXXGPR_NOINLINE void produce_into(Out& out, ErrorSlot& err, const Step& step)
    {
        auto result = step();
        if (!result.has_value())
        {
            err.emplace(std::move(result).error());
            return;
        }
        out = std::move(*result);
    }

    /// @brief カスタムカーネルまたは変換の状態テキストを "state" 配下に保存する JSON 値へエンコードする。
    /// @details 文字列以外の JSON 値としてパースできるテキストはその値として保存され、ローダーが再シリアライズする。
    /// それ以外のテキスト（パースできないテキスト、および JSON 文字列リテラル自体のテキスト。後者はローダーが
    /// 文字列値をそのまま返すため引用符が失われてしまう）は JSON 文字列としてそのまま保存する。
    /// 文字列として保存するテキストは config.json と同様に有効な UTF-8 でなければならない。
    /// @param[in] text persist_state_json() が返した状態テキスト。
    /// @return 保存する JSON 値。config.json に書き込めない場合は GprError。
    /// @retval GprErrorCode::PersistFailed 保存する JSON 値のネストがローダーの上限を超える場合（Config）、
    /// または文字列として保存すべきテキストが有効な UTF-8 でない場合（NotPersistable）。
    [[nodiscard]] inline std::expected<nlohmann::json, GprError> encode_custom_state(const std::string& text)
    {
        // 例外を送出しないパース: JSON でないテキストは discarded 値となる。パーサは非再帰。
        auto parsed = nlohmann::json::parse(text, nullptr, false);
        if (!parsed.is_discarded() && !parsed.is_string())
        {
            // dump() が階層ごとに再帰する前に JSON として保存する値のネストを制限する。
            // これより深いドキュメントはローダー側でも拒否される。
            if (auto depth_ok = check_json_max_depth(text, MAX_JSON_NESTING_DEPTH, PersistErrorKind::Config);
                !depth_ok.has_value())
            {
                return std::unexpected(std::move(depth_ok).error());
            }
            return parsed;
        }
        if (!is_valid_utf8(text))
        {
            return std::unexpected(
                GprError::persist_failed(
                    PersistErrorKind::NotPersistable,
                    "custom state is neither JSON nor valid UTF-8 text and cannot be stored in config.json"
                )
            );
        }
        return nlohmann::json(text);
    }

    /// @brief value のオブジェクトおよび配列のネスト深度が max_depth を超えないことを非再帰で検査する。
    /// @details check_json_max_depth() がシリアライズ済みテキストで数える階層数（ルートコンテナをレベル 1 とする）を
    /// カウントし、dump() が階層ごとに再帰する前にドキュメントを拒否できるようにする。
    /// @param[in] value 検査対象の JSON ドキュメント。
    /// @param[in] max_depth オブジェクトおよび配列に許容される最大ネスト深度。
    /// @return ネストが max_depth 以内なら空の expected、超過していれば PersistFailed(Config)。
    /// @retval GprErrorCode::PersistFailed オブジェクトおよび配列のネストが max_depth を超えた場合。
    [[nodiscard]] inline std::expected<void, GprError> check_value_max_depth(
        const nlohmann::json& value, std::size_t max_depth
    )
    {
        // (node, level) ペアの明示的スタックによる深さ優先走査。
        std::vector<std::pair<const nlohmann::json*, std::size_t>> pending{
            {&value, 1U}
        };
        while (!pending.empty())
        {
            const auto [node, level] = pending.back();
            pending.pop_back();
            if (!node->is_structured())
            {
                continue;
            }
            if (level > max_depth)
            {
                return std::unexpected(config_err("JSON nesting depth exceeds limit"));
            }
            for (const auto& child : *node)
            {
                pending.emplace_back(&child, level + 1U);
            }
        }
        return {};
    }

    /// @brief 有界パラメータの値とその開区間 (lo, hi) を JSON へシリアライズする。
    /// @param[in] val 制約付きユーザー単位でのパラメータ値。
    /// @param[in] iv 検証済みの開区間境界 (lo, hi)。
    /// @return "value"、"lo"、"hi" を含む JSON オブジェクト。
    [[nodiscard]] inline nlohmann::json encode_bounded(double val, const Interval& iv)
    {
        return nlohmann::json{
            {"value",     val},
            {   "lo", iv.lo()},
            {   "hi", iv.hi()}
        };
    }

    /// @brief 有界パラメータの JSON オブジェクトをパースし、Interval::positive と BoundedParam に対して検証する。
    /// @param[in] j 数値フィールド "value"、"lo"、"hi" を含む JSON オブジェクト。
    /// @return 検証済みの (value, Interval) ペア、またはスキーマ／範囲エラー時は GprError。
    /// @retval GprErrorCode::PersistFailed 必須の数値フィールドが欠落または不正な場合。
    /// @retval GprErrorCode::InvalidInterval 境界または値が区間検証に失敗した場合。
    [[nodiscard]] inline std::expected<std::pair<double, Interval>, GprError> decode_bounded(const nlohmann::json& j)
    {
        if (!j.is_object() || !j.contains("value") || !j.contains("lo") || !j.contains("hi"))
        {
            return std::unexpected(config_err("bounded parameter must have value, lo, hi"));
        }
        if (!j["value"].is_number() || !j["lo"].is_number() || !j["hi"].is_number())
        {
            return std::unexpected(config_err("bounded parameter fields must be numbers"));
        }
        const double val = j["value"].get<double>();
        const double lo = j["lo"].get<double>();
        const double hi = j["hi"].get<double>();
        // 正の開区間境界と val が (lo, hi) 内に含まれることを再検証する。
        auto iv = Interval::positive(lo, hi);
        if (!iv.has_value())
        {
            return std::unexpected(std::move(iv).error());
        }
        auto bp = BoundedParam::create(val, *iv);
        if (!bp.has_value())
        {
            return std::unexpected(std::move(bp).error());
        }
        return std::pair<double, Interval>{bp->value(), *iv};
    }

    /// @brief 座標 KernelSpec ツリーを JSON へエンコードする（実装は config_json_kernel.cpp）。
    /// @param[in] spec `spec` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_kernel_node(const KernelSpec& spec, std::size_t depth, nlohmann::json& out, ErrorSlot& err);

    /// @brief JSON から座標 KernelSpec ツリーをデコードする（実装は config_json_kernel.cpp）。
    /// @param[in] j デコード対象の JSON 値。
    /// @param[in] registry カスタム拡張の永続化レジストリ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void decode_kernel_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::optional<KernelSpec>& out,
        ErrorSlot& err
    );

    /// @brief 記述済みの DistanceKernel ツリーを JSON へエンコードする（実装は config_json_kernel.cpp）。
    /// @param[in] node `node` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_distance_node(
        const cxxgpr::detail::DistanceNodeDesc& node, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief JSON から記述済みの DistanceKernel ツリーをデコードする（実装は config_json_kernel.cpp）。
    /// @param[in] j デコード対象の JSON 値。
    /// @param[in] registry カスタム拡張の永続化レジストリ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[in,out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void decode_distance_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::shared_ptr<const cxxgpr::detail::DistanceNodeDesc>& out,
        ErrorSlot& err
    );

    /// @brief UnfittedInputTransform 階層を JSON へエンコードする（実装は config_json_transform.cpp）。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_unfitted_input_node(
        const transform::UnfittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief FittedInputTransform 階層を JSON へエンコードする（実装は config_json_transform.cpp）。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_fitted_input_node(
        const transform::FittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief UnfittedTargetTransform 階層を JSON へエンコードする（実装は config_json_transform.cpp）。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_unfitted_target_node(
        const transform::UnfittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief FittedTargetTransform 階層を JSON へエンコードする（実装は config_json_transform.cpp）。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_fitted_target_node(
        const transform::FittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    );

    /// @brief JSON から UnfittedInputTransform 階層をデコードする（実装は config_json_transform.cpp）。
    /// @param[in] j デコード対象の JSON 値。
    /// @param[in] registry カスタム拡張の永続化レジストリ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void decode_unfitted_input_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::UnfittedInputTransform>& out,
        ErrorSlot& err
    );

    /// @brief JSON から FittedInputTransform 階層をデコードする（実装は config_json_transform.cpp）。
    /// @param[in] j デコード対象の JSON 値。
    /// @param[in] registry カスタム拡張の永続化レジストリ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void decode_fitted_input_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::FittedInputTransform>& out,
        ErrorSlot& err
    );

    /// @brief JSON から UnfittedTargetTransform 階層をデコードする（実装は config_json_transform.cpp）。
    /// @param[in] j デコード対象の JSON 値。
    /// @param[in] registry カスタム拡張の永続化レジストリ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void decode_unfitted_target_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::UnfittedTargetTransform>& out,
        ErrorSlot& err
    );

    /// @brief JSON から FittedTargetTransform 階層をデコードする（実装は config_json_transform.cpp）。
    /// @param[in] j デコード対象の JSON 値。
    /// @param[in] registry カスタム拡張の永続化レジストリ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void decode_fitted_target_node(
        const nlohmann::json& j,
        const PersistRegistry& registry,
        std::size_t depth,
        std::unique_ptr<transform::FittedTargetTransform>& out,
        ErrorSlot& err
    );

    /// @brief OptimizerVariant を単一キーの JSON オブジェクトへエンコードする（実装は config_json_optimizer.cpp）。
    /// @param[in] opt ハイパーパラメータ最適化器の設定バリアント。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    [[nodiscard]] std::expected<nlohmann::json, GprError> encode_optimizer(const OptimizerVariant& opt);

    /// @brief 単一キーの JSON オブジェクトから OptimizerVariant をデコードする（実装は config_json_optimizer.cpp）。
    /// @param[in] j デコード対象の JSON 値。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    [[nodiscard]] std::expected<std::pair<OptimizerVariant, std::string>, GprError> decode_optimizer(
        const nlohmann::json& j
    );

}  // namespace cxxgpr::persist::detail
