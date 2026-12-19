// SPDX-License-Identifier: Apache-2.0
/// @file config_json_transform.cpp
/// @brief 未学習および学習済みの入力／出力変換に対する JSON シリアライズおよびデシリアライズ。

#include "cxxgpr/transform/columnwise.hpp"
#include "cxxgpr/transform/pipeline.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config_json_common.hpp"

namespace cxxgpr::persist::detail
{
    namespace
    {
        /// @brief `encode_custom_transform` を実行する。
        /// @retval GprErrorCode::PersistFailed persist_id()
        /// が空または予約済みの場合、もしくは状態エクスポートに失敗した場合。
        /// @tparam CustomTransformT `CustomTransformT` テンプレート型パラメータ。
        /// @param[in] t `t` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <typename CustomTransformT>
        [[nodiscard]] std::expected<nlohmann::json, GprError> encode_custom_transform(const CustomTransformT& t)
        {
            // カスタム変換の永続化識別子を検証してから状態 JSON をシリアライズする。
            const std::string_view pid = t.persist_id();
            if (pid.empty())
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::NotPersistable, "custom transform does not support persistence"
                    )
                );
            }
            if (auto v = validate_persist_id(pid); !v.has_value())
            {
                return std::unexpected(std::move(v).error());
            }
            auto st = t.persist_state_json();
            if (!st.has_value())
            {
                return std::unexpected(std::move(st).error());
            }
            auto state = encode_custom_state(*st);
            if (!state.has_value())
            {
                return std::unexpected(std::move(state).error());
            }
            return nlohmann::json{
                {"custom", {{"persist_id", std::string(pid)}, {"state", std::move(*state)}}}
            };
        }

        /// @brief 複合変換のエンコード済み子要素を {tag: {field: items}} としてラップする。
        /// @param[in] tag ノードタグ（"pipeline" または "columnwise"）。
        /// @param[in] field 子配列のフィールド名（"steps" または "maps"）。
        /// @param[in] items 順序通りにエンコードされた子要素（ムーブされる）。
        /// @param[out] out ノードの JSON オブジェクトの出力先。
        CXXGPR_NOINLINE void make_composite_transform_json(
            const char* tag, const char* field, nlohmann::json&& items, nlohmann::json& out
        )
        {
            out = nlohmann::json{
                {tag, {{field, std::move(items)}}}
            };
        }

        /// @brief UnfittedInputTransform 階層の組み込みリーフをエンコードする。
        /// @param[in] t シリアライズ対象の未学習入力変換ノード。
        /// @param[out] out t が組み込みリーフである場合にその JSON 表現を格納する出力先。
        /// @return t が恒等・標準化・最小最大変換のいずれかであり out に JSON が格納された場合は true。
        /// @tparam IdentityT `IdentityT` テンプレート型パラメータ。
        /// @tparam StandardizeT `StandardizeT` テンプレート型パラメータ。
        /// @tparam MinMaxT `MinMaxT` テンプレート型パラメータ。
        /// @tparam BaseT 変換階層の基底クラス型。
        template <typename IdentityT, typename StandardizeT, typename MinMaxT, typename BaseT>
        [[nodiscard]] CXXGPR_NOINLINE bool encode_unfitted_transform_leaf(const BaseT& t, nlohmann::json& out)
        {
            if (dynamic_cast<const IdentityT*>(&t) != nullptr)
            {
                out = nlohmann::json("identity");
                return true;
            }
            if (dynamic_cast<const StandardizeT*>(&t) != nullptr)
            {
                out = nlohmann::json{
                    {"standardize", nlohmann::json::object()}
                };
                return true;
            }
            if (const auto* mm = dynamic_cast<const MinMaxT*>(&t))
            {
                const auto [lo, hi] = mm->feature_range();
                out = nlohmann::json{
                    {"min_max", {{"range_lo", lo}, {"range_hi", hi}}}
                };
                return true;
            }
            return false;
        }

        /// @brief `encode_fitted_transform_leaf` を実行する。
        /// @tparam IdentityT `IdentityT` テンプレート型パラメータ。
        /// @tparam StandardizeT `StandardizeT` テンプレート型パラメータ。
        /// @tparam MinMaxT `MinMaxT` テンプレート型パラメータ。
        /// @tparam BaseT 変換階層の基底クラス型。
        /// @param[in] t `t` パラメータ。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
        template <typename IdentityT, typename StandardizeT, typename MinMaxT, typename BaseT>
        [[nodiscard]] CXXGPR_NOINLINE bool encode_fitted_transform_leaf(const BaseT& t, nlohmann::json& out)
        {
            if (dynamic_cast<const IdentityT*>(&t) != nullptr)
            {
                out = nlohmann::json("identity");
                return true;
            }
            if (const auto* st = dynamic_cast<const StandardizeT*>(&t))
            {
                out = nlohmann::json{
                    {"standardize", {{"mean", st->mean()}, {"std", st->std()}}}
                };
                return true;
            }
            if (const auto* mm = dynamic_cast<const MinMaxT*>(&t))
            {
                const auto [lo, hi] = mm->feature_range();
                out = nlohmann::json{
                    {"min_max", {{"data_min", mm->min()}, {"data_max", mm->max()}, {"range_lo", lo}, {"range_hi", hi}}}
                };
                return true;
            }
            return false;
        }

        /// @brief `encode_transform_node_impl` を実行する。
        /// @tparam PipeT `PipeT` テンプレート型パラメータ。
        /// @tparam ColT `ColT` テンプレート型パラメータ。
        /// @tparam BaseT 変換階層の基底クラス型。
        /// @tparam LeafFn リーフ評価コールバック型。
        /// @param[in] t `t` パラメータ。
        /// @param[in] depth 現在の AST 再帰またはネスト深さ。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
        /// @param[in] leaf_fn `leaf_fn` パラメータ。
        template <typename PipeT, typename ColT, typename BaseT, typename LeafFn>
        void encode_transform_node_impl(
            const BaseT& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err, const LeafFn& leaf_fn
        )
        {
            if (depth > k_max_nesting_depth)
            {
                fail_config(err, "transform nesting depth exceeds 128");
                return;
            }
            if (leaf_fn(t, out))
            {
                return;
            }
            const auto* pipe = dynamic_cast<const PipeT*>(&t);
            const ColT* col = nullptr;
            if constexpr (!std::is_void_v<ColT>)
            {
                if (pipe == nullptr)
                {
                    col = dynamic_cast<const ColT*>(&t);
                }
            }
            if (pipe == nullptr && col == nullptr)
            {
                produce_into(out, err, [&t] { return encode_custom_transform(t); });
                return;
            }
            nlohmann::json items(nlohmann::json::value_t::array);
            auto encode_children = [&](const auto& children)
            {
                for (const auto& child : children)
                {
                    nlohmann::json item;
                    encode_transform_node_impl<PipeT, ColT>(*child, depth + 1U, item, err, leaf_fn);
                    if (err.has_value())
                    {
                        return;
                    }
                    items.push_back(std::move(item));
                }
            };
            if (pipe != nullptr)
            {
                encode_children(pipe->steps());
            }
            else if constexpr (!std::is_void_v<ColT>)
            {
                encode_children(col->maps());
            }
            if (err.has_value())
            {
                return;
            }
            make_composite_transform_json(
                (pipe != nullptr) ? "pipeline" : "columnwise", (pipe != nullptr) ? "steps" : "maps", std::move(items),
                out
            );
        }
    }  // namespace

    /// @brief `encode_unfitted_input_node` を実行する。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_unfitted_input_node(
        const transform::UnfittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::Pipeline, transform::ColumnwiseInput>(
            t, depth, out, err, [](const auto& node, nlohmann::json& dst)
        {
            return encode_unfitted_transform_leaf<
                transform::IdentityInput, transform::StandardizeInput, transform::MinMaxInput>(node, dst);
        }
        );
    }

    /// @brief `encode_fitted_input_node` を実行する。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_fitted_input_node(
        const transform::FittedInputTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::FittedPipeline, transform::FittedColumnwiseInput>(
            t, depth, out, err, [](const auto& node, nlohmann::json& dst)
        {
            return encode_fitted_transform_leaf<
                transform::FittedIdentityInput, transform::FittedStandardizeInput, transform::FittedMinMaxInput>(
                node, dst
            );
        }
        );
    }

    /// @brief `encode_unfitted_target_node` を実行する。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_unfitted_target_node(
        const transform::UnfittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::TargetPipeline, void>(
            t, depth, out, err, [](const auto& node, nlohmann::json& dst)
        {
            return encode_unfitted_transform_leaf<
                transform::IdentityTarget, transform::StandardizeTarget, transform::MinMaxTarget>(node, dst);
        }
        );
    }

    /// @brief `encode_fitted_target_node` を実行する。
    /// @param[in] t `t` パラメータ。
    /// @param[in] depth 現在の AST 再帰またはネスト深さ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
    void encode_fitted_target_node(
        const transform::FittedTargetTransform& t, std::size_t depth, nlohmann::json& out, ErrorSlot& err
    )
    {
        encode_transform_node_impl<transform::FittedTargetPipeline, void>(
            t, depth, out, err, [](const auto& node, nlohmann::json& dst)
        {
            return encode_fitted_transform_leaf<
                transform::FittedIdentityTarget, transform::FittedStandardizeTarget, transform::FittedMinMaxTarget>(
                node, dst
            );
        }
        );
    }

    namespace
    {

        /// @brief 非再帰ノードデコーダが見つけた複合変換ノードの子要素情報。
        struct CompositeItems
        {
            /// @brief 子ノードの JSON 配列。複合ノードでない場合は null。
            const nlohmann::json* items = nullptr;
            /// @brief "pipeline" ノードなら true、"columnwise" ノードなら false。
            bool pipeline = false;
        };

        /// @brief `decode_custom_transform_body` を実行する。
        /// @tparam BaseT 変換階層の基底クラス型。
        /// @tparam CreateFn `CreateFn` テンプレート型パラメータ。
        /// @param[in] body `body` パラメータ。
        /// @param[in] missing_msg `missing_msg` パラメータ。
        /// @param[in] create_fn `create_fn` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <typename BaseT, typename CreateFn>
        [[nodiscard]] std::expected<std::unique_ptr<BaseT>, GprError> decode_custom_transform_body(
            const nlohmann::json& body, const char* missing_msg, const CreateFn& create_fn
        )
        {
            if (!body.is_object() || !body.contains("persist_id") || !body["persist_id"].is_string()
                || !body.contains("state"))
            {
                return std::unexpected(config_err(missing_msg));
            }
            const std::string pid = body["persist_id"].get<std::string>();
            const std::string st = body["state"].is_string() ? body["state"].get<std::string>() : body["state"].dump();
            return create_fn(pid, st);
        }

        /// @brief `decode_transform_node_impl` を実行する。
        /// @tparam BaseT 変換階層の基底クラス型。
        /// @tparam LeafFn リーフ評価コールバック型。
        /// @tparam MakeCompositeFn `MakeCompositeFn` テンプレート型パラメータ。
        /// @param[in] j デコード対象の JSON 値。
        /// @param[in] registry カスタム拡張の永続化レジストリ。
        /// @param[in] depth 現在の AST 再帰またはネスト深さ。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
        /// @param[in] leaf_fn `leaf_fn` パラメータ。
        /// @param[in] make_composite_fn `make_composite_fn` パラメータ。
        template <typename BaseT, typename LeafFn, typename MakeCompositeFn>
        void decode_transform_node_impl(
            const nlohmann::json& j,
            const PersistRegistry& registry,
            std::size_t depth,
            std::unique_ptr<BaseT>& out,
            ErrorSlot& err,
            const LeafFn& leaf_fn,
            const MakeCompositeFn& make_composite_fn
        )
        {
            if (depth > k_max_nesting_depth)
            {
                fail_config(err, "transform nesting depth exceeds 128");
                return;
            }
            CompositeItems composite;
            produce_into(out, err, [&] { return leaf_fn(j, registry, composite); });
            if (err.has_value() || composite.items == nullptr)
            {
                return;
            }
            std::vector<std::unique_ptr<BaseT>> items;
            for (const auto& child : *composite.items)
            {
                std::unique_ptr<BaseT> item;
                decode_transform_node_impl(child, registry, depth + 1U, item, err, leaf_fn, make_composite_fn);
                if (err.has_value())
                {
                    return;
                }
                items.push_back(std::move(item));
            }
            make_composite_fn(composite.pipeline, std::move(items), out);
        }

        /// @brief 各変換ファミリーに対する変換リーフのデコードおよび複合変換構築を特殊化するトレイト。
        /// @tparam BaseT 変換階層の基底クラス型。
        template <typename BaseT> struct TransformDecodeTraits;

        /// @brief `UnfittedInputTransform` の状態と補助操作を保持する内部型。
        template <> struct TransformDecodeTraits<transform::UnfittedInputTransform>
        {
            /// @brief `Base` の型エイリアスまたはスコープ導入宣言。
            using Base = transform::UnfittedInputTransform;
            /// @brief `Identity` の型エイリアスまたはスコープ導入宣言。
            using Identity = transform::IdentityInput;
            /// @brief `Standardize` の型エイリアスまたはスコープ導入宣言。
            using Standardize = transform::StandardizeInput;
            /// @brief `MinMax` の型エイリアスまたはスコープ導入宣言。
            using MinMax = transform::MinMaxInput;
            /// @brief `Pipeline` の型エイリアスまたはスコープ導入宣言。
            using Pipeline = transform::Pipeline;
            /// @brief `Columnwise` の型エイリアスまたはスコープ導入宣言。
            using Columnwise = transform::ColumnwiseInput;
            /// @brief `k_fitted` を保持するメンバまたは定数。
            static constexpr bool k_fitted = false;
            /// @brief `k_is_input` を保持するメンバまたは定数。
            static constexpr bool k_is_input = true;
            /// @brief `k_invalid_msg` を保持するメンバまたは定数。
            static constexpr const char* k_invalid_msg = "invalid unfitted input transform JSON";
            /// @brief `k_minmax_err` を保持するメンバまたは定数。
            static constexpr const char* k_minmax_err = "min_max missing range_lo/range_hi";
            /// @brief `k_comp_err` を保持するメンバまたは定数。
            static constexpr const char* k_comp_err = "composite transform missing array";
            /// @brief `k_custom_err` を保持するメンバまたは定数。
            static constexpr const char* k_custom_err = "custom transform missing persist_id/state";
            /// @brief `k_unknown_msg` を保持するメンバまたは定数。
            static constexpr const char* k_unknown_msg = "unknown unfitted input transform";

            /// @brief `create_custom` を実行する。
            /// @param[in] reg `reg` パラメータ。
            /// @param[in] pid `pid` パラメータ。
            /// @param[in] st `st` パラメータ。
            /// @return `create_custom` の計算結果。
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_unfitted_input(pid, st);
            }
        };

        /// @brief `FittedInputTransform` の状態と補助操作を保持する内部型。
        template <> struct TransformDecodeTraits<transform::FittedInputTransform>
        {
            /// @brief `Base` の型エイリアスまたはスコープ導入宣言。
            using Base = transform::FittedInputTransform;
            /// @brief `Identity` の型エイリアスまたはスコープ導入宣言。
            using Identity = transform::FittedIdentityInput;
            /// @brief `Standardize` の型エイリアスまたはスコープ導入宣言。
            using Standardize = transform::FittedStandardizeInput;
            /// @brief `MinMax` の型エイリアスまたはスコープ導入宣言。
            using MinMax = transform::FittedMinMaxInput;
            /// @brief `Pipeline` の型エイリアスまたはスコープ導入宣言。
            using Pipeline = transform::FittedPipeline;
            /// @brief `Columnwise` の型エイリアスまたはスコープ導入宣言。
            using Columnwise = transform::FittedColumnwiseInput;
            /// @brief `k_fitted` を保持するメンバまたは定数。
            static constexpr bool k_fitted = true;
            /// @brief `k_is_input` を保持するメンバまたは定数。
            static constexpr bool k_is_input = true;
            /// @brief `k_invalid_msg` を保持するメンバまたは定数。
            static constexpr const char* k_invalid_msg = "invalid fitted input transform JSON";
            /// @brief `k_std_err` を保持するメンバまたは定数。
            static constexpr const char* k_std_err = "fitted standardize missing mean/std";
            /// @brief `k_minmax_err` を保持するメンバまたは定数。
            static constexpr const char* k_minmax_err = "fitted min_max missing fields";
            /// @brief `k_comp_err` を保持するメンバまたは定数。
            static constexpr const char* k_comp_err = "fitted composite transform missing array";
            /// @brief `k_custom_err` を保持するメンバまたは定数。
            static constexpr const char* k_custom_err = "custom fitted input missing persist_id/state";
            /// @brief `k_unknown_msg` を保持するメンバまたは定数。
            static constexpr const char* k_unknown_msg = "unknown fitted input transform";

            /// @brief `create_custom` を実行する。
            /// @param[in] reg `reg` パラメータ。
            /// @param[in] pid `pid` パラメータ。
            /// @param[in] st `st` パラメータ。
            /// @return `create_custom` の計算結果。
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_fitted_input(pid, st);
            }
        };

        /// @brief `UnfittedTargetTransform` の状態と補助操作を保持する内部型。
        template <> struct TransformDecodeTraits<transform::UnfittedTargetTransform>
        {
            /// @brief `Base` の型エイリアスまたはスコープ導入宣言。
            using Base = transform::UnfittedTargetTransform;
            /// @brief `Identity` の型エイリアスまたはスコープ導入宣言。
            using Identity = transform::IdentityTarget;
            /// @brief `Standardize` の型エイリアスまたはスコープ導入宣言。
            using Standardize = transform::StandardizeTarget;
            /// @brief `MinMax` の型エイリアスまたはスコープ導入宣言。
            using MinMax = transform::MinMaxTarget;
            /// @brief `Pipeline` の型エイリアスまたはスコープ導入宣言。
            using Pipeline = transform::TargetPipeline;
            /// @brief `Columnwise` の型エイリアスまたはスコープ導入宣言。
            using Columnwise = void;
            /// @brief `k_fitted` を保持するメンバまたは定数。
            static constexpr bool k_fitted = false;
            /// @brief `k_is_input` を保持するメンバまたは定数。
            static constexpr bool k_is_input = false;
            /// @brief `k_invalid_msg` を保持するメンバまたは定数。
            static constexpr const char* k_invalid_msg = "invalid unfitted target transform JSON";
            /// @brief `k_minmax_err` を保持するメンバまたは定数。
            static constexpr const char* k_minmax_err = "min_max target missing range_lo/range_hi";
            /// @brief `k_comp_err` を保持するメンバまたは定数。
            static constexpr const char* k_comp_err = "target pipeline missing steps";
            /// @brief `k_custom_err` を保持するメンバまたは定数。
            static constexpr const char* k_custom_err = "custom target missing persist_id/state";
            /// @brief `k_unknown_msg` を保持するメンバまたは定数。
            static constexpr const char* k_unknown_msg = "unknown unfitted target transform";

            /// @brief `create_custom` を実行する。
            /// @param[in] reg `reg` パラメータ。
            /// @param[in] pid `pid` パラメータ。
            /// @param[in] st `st` パラメータ。
            /// @return `create_custom` の計算結果。
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_unfitted_target(pid, st);
            }
        };

        /// @brief `FittedTargetTransform` の状態と補助操作を保持する内部型。
        template <> struct TransformDecodeTraits<transform::FittedTargetTransform>
        {
            /// @brief `Base` の型エイリアスまたはスコープ導入宣言。
            using Base = transform::FittedTargetTransform;
            /// @brief `Identity` の型エイリアスまたはスコープ導入宣言。
            using Identity = transform::FittedIdentityTarget;
            /// @brief `Standardize` の型エイリアスまたはスコープ導入宣言。
            using Standardize = transform::FittedStandardizeTarget;
            /// @brief `MinMax` の型エイリアスまたはスコープ導入宣言。
            using MinMax = transform::FittedMinMaxTarget;
            /// @brief `Pipeline` の型エイリアスまたはスコープ導入宣言。
            using Pipeline = transform::FittedTargetPipeline;
            /// @brief `Columnwise` の型エイリアスまたはスコープ導入宣言。
            using Columnwise = void;
            /// @brief `k_fitted` を保持するメンバまたは定数。
            static constexpr bool k_fitted = true;
            /// @brief `k_is_input` を保持するメンバまたは定数。
            static constexpr bool k_is_input = false;
            /// @brief `k_invalid_msg` を保持するメンバまたは定数。
            static constexpr const char* k_invalid_msg = "invalid fitted target transform JSON";
            /// @brief `k_std_err` を保持するメンバまたは定数。
            static constexpr const char* k_std_err = "fitted standardize target missing mean/std";
            /// @brief `k_minmax_err` を保持するメンバまたは定数。
            static constexpr const char* k_minmax_err = "fitted min_max target missing fields";
            /// @brief `k_comp_err` を保持するメンバまたは定数。
            static constexpr const char* k_comp_err = "fitted target pipeline missing steps";
            /// @brief `k_custom_err` を保持するメンバまたは定数。
            static constexpr const char* k_custom_err = "custom fitted target missing persist_id/state";
            /// @brief `k_unknown_msg` を保持するメンバまたは定数。
            static constexpr const char* k_unknown_msg = "unknown fitted target transform";

            /// @brief `create_custom` を実行する。
            /// @param[in] reg `reg` パラメータ。
            /// @param[in] pid `pid` パラメータ。
            /// @param[in] st `st` パラメータ。
            /// @return `create_custom` の計算結果。
            static auto create_custom(const PersistRegistry& reg, const std::string& pid, const std::string& st)
            {
                return reg.create_fitted_target(pid, st);
            }
        };

        /// @brief 単一の非複合変換リーフをデコードするか、複合ノードの子配列メタデータを抽出する。
        /// @tparam BaseT 変換階層の基底クラス型。
        /// @param[in] j デコード対象の JSON 値。
        /// @param[in] registry カスタム拡張の永続化レジストリ。
        /// @param[in,out] composite `composite` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <typename BaseT>
        [[nodiscard]] std::expected<std::unique_ptr<BaseT>, GprError> decode_transform_leaf_impl(
            const nlohmann::json& j, const PersistRegistry& registry, CompositeItems& composite
        )
        {
            using Traits = TransformDecodeTraits<BaseT>;
            if (j.is_string() && j.get<std::string>() == "identity")
            {
                return std::make_unique<typename Traits::Identity>();
            }
            if (!j.is_object() || j.size() != 1U)
            {
                return std::unexpected(config_err(Traits::k_invalid_msg));
            }
            const std::string& key = j.begin().key();
            const nlohmann::json& body = j.begin().value();
            if (key == "standardize")
            {
                if constexpr (!Traits::k_fitted)
                {
                    return std::make_unique<typename Traits::Standardize>();
                }
                else
                {
                    if (!body.is_object() || !body.contains("mean") || !body.contains("std"))
                    {
                        return std::unexpected(config_err(Traits::k_std_err));
                    }
                    if constexpr (Traits::k_is_input)
                    {
                        if (!body["mean"].is_array() || !body["std"].is_array())
                        {
                            return std::unexpected(config_err(Traits::k_std_err));
                        }
                        auto st = Traits::Standardize::from_parts(
                            body["mean"].get<std::vector<double>>(), body["std"].get<std::vector<double>>()
                        );
                        if (!st.has_value())
                        {
                            return std::unexpected(std::move(st).error());
                        }
                        return std::make_unique<typename Traits::Standardize>(std::move(*st));
                    }
                    else
                    {
                        auto st =
                            Traits::Standardize::from_parts(body["mean"].get<double>(), body["std"].get<double>());
                        if (!st.has_value())
                        {
                            return std::unexpected(std::move(st).error());
                        }
                        return std::make_unique<typename Traits::Standardize>(*st);
                    }
                }
            }
            if (key == "min_max")
            {
                if constexpr (!Traits::k_fitted)
                {
                    if (!body.is_object() || !body.contains("range_lo") || !body.contains("range_hi"))
                    {
                        return std::unexpected(config_err(Traits::k_minmax_err));
                    }
                    auto mm = Traits::MinMax::create(body["range_lo"].get<double>(), body["range_hi"].get<double>());
                    if (!mm.has_value())
                    {
                        return std::unexpected(std::move(mm).error());
                    }
                    return std::make_unique<typename Traits::MinMax>(*mm);
                }
                else
                {
                    if (!body.is_object() || !body.contains("data_min") || !body.contains("data_max")
                        || !body.contains("range_lo") || !body.contains("range_hi"))
                    {
                        return std::unexpected(config_err(Traits::k_minmax_err));
                    }
                    if constexpr (Traits::k_is_input)
                    {
                        auto mm = Traits::MinMax::from_parts(
                            body["data_min"].get<std::vector<double>>(), body["data_max"].get<std::vector<double>>(),
                            body["range_lo"].get<double>(), body["range_hi"].get<double>()
                        );
                        if (!mm.has_value())
                        {
                            return std::unexpected(std::move(mm).error());
                        }
                        return std::make_unique<typename Traits::MinMax>(std::move(*mm));
                    }
                    else
                    {
                        auto mm = Traits::MinMax::from_parts(
                            body["data_min"].get<double>(), body["data_max"].get<double>(),
                            body["range_lo"].get<double>(), body["range_hi"].get<double>()
                        );
                        if (!mm.has_value())
                        {
                            return std::unexpected(std::move(mm).error());
                        }
                        return std::make_unique<typename Traits::MinMax>(*mm);
                    }
                }
            }
            if (key == "pipeline" || (Traits::k_is_input && key == "columnwise"))
            {
                const std::string_view arr_key = (key == "pipeline") ? "steps" : "maps";
                if (!body.is_object() || !body.contains(arr_key) || !body[arr_key].is_array())
                {
                    return std::unexpected(config_err(Traits::k_comp_err));
                }
                composite = CompositeItems{.items = &body[arr_key], .pipeline = (key == "pipeline")};
                return nullptr;
            }
            if (key == "custom")
            {
                return decode_custom_transform_body<BaseT>(
                    body, Traits::k_custom_err, [&registry](const std::string& pid, const std::string& st)
                { return Traits::create_custom(registry, pid, st); }
                );
            }
            return std::unexpected(config_err(Traits::k_unknown_msg));
        }

        /// @brief デコード済みの子要素から Pipeline または Columnwise 複合変換を構築する。
        /// @tparam BaseT 変換階層の基底クラス型。
        /// @param[in] pipeline `pipeline` パラメータ。
        /// @param[in] items `items` パラメータ。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        template <typename BaseT>
        CXXGPR_NOINLINE void make_transform_composite_impl(
            bool pipeline, std::vector<std::unique_ptr<BaseT>>&& items, std::unique_ptr<BaseT>& out
        )
        {
            using Traits = TransformDecodeTraits<BaseT>;
            if constexpr (!std::is_void_v<typename Traits::Columnwise>)
            {
                if (!pipeline)
                {
                    out = std::make_unique<typename Traits::Columnwise>(std::move(items));
                    return;
                }
            }
            else
            {
                (void)pipeline;
            }
            out = std::make_unique<typename Traits::Pipeline>(std::move(items));
        }

    }  // namespace

    /// @brief JSON から UnfittedInputTransform 階層を再帰的にデコードする。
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
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::UnfittedInputTransform>,
            make_transform_composite_impl<transform::UnfittedInputTransform>
        );
    }

    /// @brief JSON から FittedInputTransform 階層を再帰的にデコードし、復元された統計量を検証する。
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
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::FittedInputTransform>,
            make_transform_composite_impl<transform::FittedInputTransform>
        );
    }

    /// @brief JSON から UnfittedTargetTransform 階層を再帰的にデコードする。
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
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::UnfittedTargetTransform>,
            make_transform_composite_impl<transform::UnfittedTargetTransform>
        );
    }

    /// @brief JSON から FittedTargetTransform 階層を再帰的にデコードし、復元された統計量を検証する。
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
    )
    {
        decode_transform_node_impl(
            j, registry, depth, out, err, decode_transform_leaf_impl<transform::FittedTargetTransform>,
            make_transform_composite_impl<transform::FittedTargetTransform>
        );
    }

}  // namespace cxxgpr::persist::detail
