// SPDX-License-Identifier: Apache-2.0
/// @file config_json.cpp
/// @brief Exact GPR config.json チェックポイントのトップレベル JSON シリアライズおよびデシリアライズ。
/// @details カーネル、変換、および最適化器のサブツリーを専用のコーデック翻訳単位へ委譲しつつ、
/// トップレベルの config.json エンベロープを組み立て、MAX_JSON_NESTING_DEPTH とスキーマ不変条件を強制する。

#include "config_json_common.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <sstream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "persist/save_id.hpp"

namespace cxxgpr::persist::detail
{
    /// @brief text が有効な UTF-8 であるか、すなわち JSON 文字列として書き込めるかを判定する。
    /// @param[in] text 検査対象のバイト列。
    /// @return JSON シリアライザが text を文字列値として受理できる場合は true。
    bool is_valid_utf8(std::string_view text)
    {
        // 「この文字列に対して dump() が例外を投げない」ことと厳密に一致させるため、シリアライザ自身に問い合わせる。
        try
        {
            (void)nlohmann::json(std::string(text)).dump();
            return true;
        }
        catch (const nlohmann::json::exception&)
        {
            return false;
        }
    }


    namespace
    {
        /// @brief 距離指定チェックポイントの distance セクションおよび距離カーネルをパースする。
        /// @param[in] root パース済みの config.json ルートオブジェクト。
        /// @param[in] registry カスタムリーフを再生成するために使用するレジストリ。
        /// @param[in,out] cfg 距離カーネル記述とモードを受け取る設定構造体。
        /// @return 成功時は空の expected、セクションが不正または不整合な場合は GprError。
        [[nodiscard]] std::expected<void, GprError> parse_distance_section(
            const nlohmann::json& root, const PersistRegistry& registry, ParsedConfig& cfg
        )
        {
            const auto& dj = root["distance"];
            if (!dj.is_object() || !dj.contains("points") || !dj["points"].is_string() || !dj.contains("slots")
                || !dj["slots"].is_array())
            {
                return std::unexpected(config_err("distance section needs points and slots"));
            }
            const std::string points = dj["points"].get<std::string>();
            if (points != "distance_only" && points != "with_points")
            {
                return std::unexpected(config_err("distance.points must be distance_only or with_points"));
            }
            cfg.distance_with_points = points == "with_points";
            if (cfg.distance_with_points != (cfg.d > 0U))
            {
                return std::unexpected(config_err("d must be positive exactly for a with_points model"));
            }
            // 距離専用モデルは座標を持たないため、座標変換はいずれも恒等変換でなければならない。
            if (!cfg.distance_with_points
                && (!root.contains("x_unfitted") || root["x_unfitted"] != nlohmann::json("identity")
                    || !root.contains("x_transform") || root["x_transform"] != nlohmann::json("identity")))
            {
                return std::unexpected(
                    config_err("a distance_only model must have identity x_unfitted and x_transform")
                );
            }
            cxxgpr::detail::DistanceKernelDesc desc;
            for (const auto& s : dj["slots"])
            {
                if (!s.is_object() || !s.contains("kind") || !s["kind"].is_string())
                {
                    return std::unexpected(config_err("distance slot needs a kind"));
                }
                const std::string kind = s["kind"].get<std::string>();
                if (kind == "scalar")
                {
                    desc.slots.push_back(cxxgpr::detail::DistanceSlotDesc{.ard_dims = std::nullopt});
                }
                else if (kind == "ard" && s.contains("dims") && s["dims"].is_number_unsigned()
                    && s["dims"].get<std::size_t>() > 0U)
                {
                    desc.slots.push_back(cxxgpr::detail::DistanceSlotDesc{.ard_dims = s["dims"].get<std::size_t>()});
                }
                else
                {
                    return std::unexpected(config_err("distance slot kind must be scalar or ard with dims >= 1"));
                }
            }
            ErrorSlot err;
            decode_distance_node(root["kernel"], registry, 0U, desc.root, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }
            cfg.distance_kernel = std::move(desc);
            return {};
        }

    }  // namespace

    /// @brief SaveInput バンドルを整形済み config.json テキストへシリアライズする。
    /// @details カーネル AST、境界付き尤度、未学習／学習済み変換、
    /// 反復改良サマリ、および距離キャッシュポリシーをエンコードする。
    /// @param[in] input シリアライズ対象のモデル設定および変換への借用参照。
    /// @return 成功時は整形済み JSON テキスト、いずれかのサブツリーまたはカスタムコンポーネントのエンコード失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed カスタムカーネル／変換が永続化不可、または深度が 128 を超えた場合。
    std::expected<std::string, GprError> serialize_config_json(const SaveInput& input)
    {
        // カーネルツリーと変換ツリーを順にエンコードする。各パスは最初のエラーで停止する。
        ErrorSlot err;
        nlohmann::json k_json;
        encode_kernel_node(input.kernel_spec, 0U, k_json, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_unf;
        encode_unfitted_input_node(input.unfitted_input, 0U, x_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_fit;
        encode_fitted_input_node(input.fitted_input, 0U, x_fit, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json y_unf;
        encode_unfitted_target_node(input.unfitted_target, 0U, y_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json y_fit;
        encode_fitted_target_node(input.fitted_target, 0U, y_fit, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }

        nlohmann::json root{
            {"format_version",                                     FORMAT_VERSION                              },
            {             "n",                                                                    input.n_train},
            {             "d",                                                                 input.n_features},
            {    "has_factor",                                                                 input.has_factor},
            {   "factor_kind",                                                                            "llt"},
            {        "kernel",                                                                std::move(k_json)},
            {    "likelihood",
             {{"noise_variance", encode_bounded(input.likelihood.noise_variance(), input.likelihood.bounds())}}},
            {    "x_unfitted",                                                                 std::move(x_unf)},
            {   "x_transform",                                                                 std::move(x_fit)},
            {    "y_unfitted",                                                                 std::move(y_unf)},
            {   "y_transform",                                                                 std::move(y_fit)},
        };
        if (input.optimizer != nullptr)
        {
            auto opt_json = encode_optimizer(*input.optimizer);
            if (!opt_json.has_value())
            {
                return std::unexpected(std::move(opt_json).error());
            }
            root["optimizer"] = std::move(*opt_json);
        }
        // 再帰シリアライザが階層ごとに下降する前に、ネスト深度の超過によりローダーが拒否するドキュメントの
        // 書き込みを事前に拒否する。
        if (auto depth_ok = check_value_max_depth(root, MAX_JSON_NESTING_DEPTH); !depth_ok.has_value())
        {
            return std::unexpected(std::move(depth_ok).error());
        }
        return root.dump(2);
    }

    /// @brief シリアライズ済みの config.json ドキュメントへトップレベル `save_id` フィールドを挿入する。
    /// @details カスタム `persist_state_json()` コールバックを再呼び出しせずに検証済み config.json 文字列を再パースし、
    /// `save_id` を付与して整形済み JSON テキストを返す。
    /// @param[in] config_json serialize_config_json または serialize_distance_config_json により生成された
    /// 整形済み config.json テキスト。
    /// @param[in] save_id トップレベル `save_id` として保存する計算済みペアリング識別子。
    /// @return `save_id` を含む整形済み JSON 文字列。config_json が有効な JSON オブジェクトでない場合は GprError。
    /// @retval GprErrorCode::PersistFailed config_json を JSON オブジェクトとしてパースできない場合。
    std::expected<std::string, GprError> add_save_id_to_config_json(
        std::string_view config_json, std::string_view save_id
    )
    {
        nlohmann::json root = nlohmann::json::parse(config_json, nullptr, false);
        if (root.is_discarded() || !root.is_object())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Config, "failed to re-parse serialized config.json")
            );
        }
        root["save_id"] = std::string(save_id);
        return root.dump(2);
    }

    /// @brief config.json を読み込み、深度検査・パース・検証を行って ParsedConfig 構造体を構築する。
    /// @details JSON パース前に MAX_JSON_NESTING_DEPTH を強制し、モデル／距離チェックポイントの互換性を確認し、
    /// format_version と factor_kind == "llt" を検証して、カーネル、
    /// 尤度、および変換をデシリアライズする。
    /// @param[in] path config.json のファイルシステムパス。
    /// @param[in] registry カスタムカーネルおよび変換のデシリアライズファクトリを提供するレジストリ。
    /// @param[in] distance 距離指定チェックポイントをパースする場合は true、座標チェックポイントの場合は false。
    /// @return 成功時は検証済み ParsedConfig、I/O・JSON・バージョン・スキーマ失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed ファイル読み込み、JSON 深度／構文、スキーマ、モデル種別、またはレジストリに失敗した場合。
    /// @retval GprErrorCode::UnsupportedPersistVersion format_version != FORMAT_VERSION の場合。
    static std::expected<ParsedConfig, GprError> parse_config_impl(
        const std::filesystem::path& path, const PersistRegistry& registry, bool distance
    )
    {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs)
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Io, "failed to open config.json"));
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string json_text = oss.str();
        // nlohmann::json::parse を呼び出す前に過剰にネストされた JSON 入力を防ぐ。
        if (auto depth_ok = check_json_max_depth(json_text, MAX_JSON_NESTING_DEPTH, PersistErrorKind::Config);
            !depth_ok.has_value())
        {
            return std::unexpected(std::move(depth_ok).error());
        }
        nlohmann::json root;
        try
        {
            root = nlohmann::json::parse(json_text);
        }
        catch (const nlohmann::json::exception&)
        {
            return std::unexpected(config_err("invalid JSON syntax in config.json"));
        }
        if (!root.is_object())
        {
            return std::unexpected(config_err("config.json root must be a JSON object"));
        }

        // 非 Exact GPR チェックポイント（スパースモデルや距離指定モデルなど）を WrongModel として明確に拒否する。
        if (root.contains("model"))
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::WrongModel, "model is not an Exact GPR checkpoint")
            );
        }
        if (root.contains("distance") != distance)
        {
            return std::unexpected(
                GprError::persist_failed(
                    PersistErrorKind::WrongModel,
                    distance ? "checkpoint is not a supplied-distance model"
                             : "distance-supplied model requires LoadedDistanceGpr"
                )
            );
        }

        if (!root.contains("format_version") || !root["format_version"].is_number_integer())
        {
            return std::unexpected(config_err("missing or non-integer format_version"));
        }
        const auto ver_i64 = root["format_version"].get<std::int64_t>();
        if (std::cmp_not_equal(ver_i64, FORMAT_VERSION))
        {
            return std::unexpected(
                GprError::unsupported_persist_version(
                    static_cast<std::uint32_t>(std::max<std::int64_t>(0, ver_i64)), FORMAT_VERSION
                )
            );
        }

        if (!root.contains("factor_kind") || !root["factor_kind"].is_string())
        {
            return std::unexpected(config_err("missing or non-string factor_kind"));
        }
        if (root["factor_kind"].get<std::string>() != "llt")
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::WrongModel, "only factor_kind == \"llt\" is supported")
            );
        }

        if (!root.contains("n") || !root["n"].is_number_unsigned() || !root.contains("d")
            || !root["d"].is_number_unsigned() || !root.contains("has_factor") || !root["has_factor"].is_boolean())
        {
            return std::unexpected(config_err("missing or invalid n, d, or has_factor"));
        }

        ParsedConfig cfg;
        if (root.contains("save_id"))
        {
            if (!root["save_id"].is_string())
            {
                return std::unexpected(config_err("save_id must be a string"));
            }
            const auto& sid = root["save_id"].get_ref<const std::string&>();
            if (!is_valid_save_id(sid))
            {
                return std::unexpected(config_err("save_id must be 32 lowercase hexadecimal digits"));
            }
            cfg.save_id = sid;
        }
        cfg.n = root["n"].get<std::size_t>();
        cfg.d = root["d"].get<std::size_t>();
        if (cfg.n == 0U || (!distance && cfg.d == 0U))
        {
            return std::unexpected(config_err("n and d must be positive for coordinate Exact GPR"));
        }
        cfg.has_factor = root["has_factor"].get<bool>();

        if (!root.contains("kernel") || !root.contains("likelihood")
            || !root.contains("x_unfitted") || !root.contains("x_transform") || !root.contains("y_unfitted")
            || !root.contains("y_transform"))
        {
            return std::unexpected(config_err("missing required configuration sections"));
        }

        // JSON 型エラーガード内でネストされたカーネル、尤度、および変換サブセクションをパースする。
        try
        {
            ErrorSlot err;
            if (distance)
            {
                if (auto ds = parse_distance_section(root, registry, cfg); !ds.has_value())
                {
                    return std::unexpected(std::move(ds).error());
                }
            }
            else
            {
                decode_kernel_node(root["kernel"], registry, 0U, cfg.kernel_spec, err);
                if (err.has_value())
                {
                    return std::unexpected(std::move(*err));
                }
            }

            const auto& lj = root["likelihood"];
            if (!lj.is_object() || !lj.contains("noise_variance"))
            {
                return std::unexpected(config_err("likelihood missing noise_variance"));
            }
            auto nv = decode_bounded(lj["noise_variance"]);
            if (!nv.has_value())
            {
                return std::unexpected(std::move(nv).error());
            }
            auto lik = GaussianLikelihood::create(nv->first, nv->second);
            if (!lik.has_value())
            {
                return std::unexpected(std::move(lik).error());
            }
            cfg.likelihood = *lik;


            decode_unfitted_input_node(root["x_unfitted"], registry, 0U, cfg.x_unfitted, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            decode_fitted_input_node(root["x_transform"], registry, 0U, cfg.x_transform, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            decode_unfitted_target_node(root["y_unfitted"], registry, 0U, cfg.y_unfitted, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            decode_fitted_target_node(root["y_transform"], registry, 0U, cfg.y_transform, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }

            if (root.contains("optimizer"))
            {
                auto opt = decode_optimizer(root["optimizer"]);
                if (!opt.has_value())
                {
                    return std::unexpected(std::move(opt).error());
                }
                cfg.optimizer = std::move(opt->first);
                cfg.optimizer_config_json = std::move(opt->second);
            }
        }
        catch (const nlohmann::json::exception&)
        {
            return std::unexpected(config_err("invalid field types in config.json"));
        }

        return cfg;
    }

    /// @brief 距離指定モデルを整形済み config.json テキストへシリアライズする。
    /// @details 座標モデルと同じセクションを書き出し、カーネルツリーに距離ノードを含め、
    /// モードとスロットを示す追加の distance セクションを出力する。
    /// @param[in] input シリアライズ対象のモデル設定および変換への借用参照。
    /// @param[in] kernel モデルのカーネル構造記述。
    /// @return 整形済み JSON テキスト。カスタムコンポーネントが永続化不可の場合は GprError。
    /// @retval GprErrorCode::PersistFailed カスタムカーネルまたは変換が永続化不可、またはネストが深すぎる場合。
    std::expected<std::string, GprError> serialize_distance_config_json(
        const DistanceSaveInput& input, const cxxgpr::detail::DistanceKernelDesc& kernel
    )
    {
        // カーネルツリーと変換ツリーを順にエンコードする。各パスは最初のエラーで停止する。
        ErrorSlot err;
        nlohmann::json k_json;
        encode_distance_node(*kernel.root, 0U, k_json, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_unf;
        encode_unfitted_input_node(input.unfitted_input, 0U, x_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json x_fit_json("identity");
        if (input.fitted_input != nullptr)
        {
            encode_fitted_input_node(*input.fitted_input, 0U, x_fit_json, err);
            if (err.has_value())
            {
                return std::unexpected(std::move(*err));
            }
        }
        nlohmann::json y_unf;
        encode_unfitted_target_node(input.unfitted_target, 0U, y_unf, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }
        nlohmann::json y_fit;
        encode_fitted_target_node(input.fitted_target, 0U, y_fit, err);
        if (err.has_value())
        {
            return std::unexpected(std::move(*err));
        }


        nlohmann::json slots = nlohmann::json::array();
        for (const auto& slot : kernel.slots)
        {
            if (slot.ard_dims.has_value())
            {
                slots.push_back({
                    {"kind",          "ard"},
                    {"dims", *slot.ard_dims}
                });
            }
            else
            {
                slots.push_back({
                    {"kind", "scalar"}
                });
            }
        }

        nlohmann::json root{
            {"format_version",                                     FORMAT_VERSION                              },
            {             "n",                                                                    input.n_train},
            {             "d",                                                                 input.n_features},
            {    "has_factor",                                                                 input.has_factor},
            {   "factor_kind",                                                                            "llt"},
            {        "kernel",                                                                std::move(k_json)},
            {    "likelihood",
             {{"noise_variance", encode_bounded(input.likelihood.noise_variance(), input.likelihood.bounds())}}},
            {    "x_unfitted",                                                                 std::move(x_unf)},
            {   "x_transform",                                                            std::move(x_fit_json)},
            {    "y_unfitted",                                                                 std::move(y_unf)},
            {   "y_transform",                                                                 std::move(y_fit)},
            {      "distance",
             {{"points",
             std::holds_alternative<const DistanceKernel<WithPoints>*>(input.kernel) ? "with_points"
             : "distance_only"},
             {"slots", std::move(slots)}}                                                                      },
        };
        if (input.optimizer != nullptr)
        {
            auto opt_json = encode_optimizer(*input.optimizer);
            if (!opt_json.has_value())
            {
                return std::unexpected(std::move(opt_json).error());
            }
            root["optimizer"] = std::move(*opt_json);
        }

        // ネスト深度の超過によりローダーが拒否するドキュメントの書き込みを拒否する。複合カーネルノードは
        // 1 つにつき JSON 階層を 2 段追加するため、ノード深度上限を通過したツリーでも JSON 上限を超え得る。
        // この検査は再帰シリアライザがドキュメントを階層ごとに下降する前に実行する。
        if (auto depth_ok = check_value_max_depth(root, MAX_JSON_NESTING_DEPTH); !depth_ok.has_value())
        {
            return std::unexpected(std::move(depth_ok).error());
        }
        return root.dump(2);
    }

    /// @brief 座標チェックポイントの config.json を読み込み、検証およびパースする。
    /// @param[in] path config.json のファイルシステムパス。
    /// @param[in] registry カスタムカーネルおよび変換のデシリアライズファクトリを提供するレジストリ。
    /// @return 成功時は検証済み ParsedConfig、I/O・JSON・バージョン・スキーマ失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed ファイル読み込み、JSON 深度／構文、スキーマ、モデル種別、またはレジストリに失敗した場合。
    /// @retval GprErrorCode::UnsupportedPersistVersion format_version != FORMAT_VERSION の場合。
    std::expected<ParsedConfig, GprError> parse_config_json(
        const std::filesystem::path& path, const PersistRegistry& registry
    )
    {
        return parse_config_impl(path, registry, false);
    }

    /// @brief 距離指定チェックポイントの config.json を読み込み、検証およびパースする。
    /// @param[in] path config.json のファイルシステムパス。
    /// @param[in] registry カスタムカーネルおよび変換のデシリアライズファクトリを提供するレジストリ。
    /// @return 成功時は検証済み ParsedConfig、I/O・JSON・バージョン・スキーマ失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed ファイル読み込み、JSON 深度／構文、スキーマ、モデル種別、またはレジストリに失敗した場合。
    /// @retval GprErrorCode::UnsupportedPersistVersion format_version != FORMAT_VERSION の場合。
    std::expected<ParsedConfig, GprError> parse_distance_config_json(
        const std::filesystem::path& path, const PersistRegistry& registry
    )
    {
        return parse_config_impl(path, registry, true);
    }

}  // namespace cxxgpr::persist::detail
