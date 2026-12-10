// SPDX-License-Identifier: Apache-2.0
/// @file persist.hpp
/// @brief Exact GPR チェックポイントの保存および読み込みを行うモデル永続化 API。
/// @details ディレクトリベースのチェックポイントシリアライズ（config.json および model.safetensors）、
/// PersistRegistry によるカスタム拡張ファクトリ登録、LoadedGpr による F64 コレスキー因子のゼロコピー mmap 読み込み、
/// および精度検証付きの型付き FittedGpr モデルへの抽出を提供する。

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/gpr/distance_gpr.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"
#include "cxxgpr/kernel/spec.hpp"
#include "cxxgpr/optimizer/optimizer.hpp"
#include "cxxgpr/transform/input.hpp"
#include "cxxgpr/transform/target.hpp"
#include "cxxgpr/workspace/buffers.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

/// @defgroup cxxgpr_persist モデル永続化と拡張レジストリ
/// @brief ディレクトリベースのシリアライズ（`config.json` + `model.safetensors`）および mmap 読み込み。
/// @{

/// @brief モデルのシリアライズ、デシリアライズ、およびカスタム拡張レジストリ API。
namespace cxxgpr::persist
{

    /// @brief 本リリースが実装する永続化ディレクトリフォーマットバージョン。
    inline constexpr std::uint32_t FORMAT_VERSION = 1U;

    /// @brief ユーザー定義のカーネル、変換、および最適化器での使用が禁止されている予約済み persist_id プレフィックス。
    inline constexpr std::string_view RESERVED_PREFIX = "cxxgpr.";

    /// @brief 永続化された config.json に格納されている最適化器種別を識別する判別子。
    enum class PersistOptimizerKind : std::uint8_t
    {
        /// @brief 組み込みの Nelder-Mead シンプレックス最適化器（optimizer::NelderMead）。
        NelderMead,
        /// @brief 組み込みの Fast Simulated Annealing 最適化器（optimizer::FastSimulatedAnnealing）。
        FastSimulatedAnnealing,
        /// @brief 組み込みの Fixed（無操作）最適化器（optimizer::Fixed）。
        Fixed,
        /// @brief persist_id および JSON 状態で識別される呼び出し側定義のカスタム最適化器。
        Custom,
    };

    /// @brief チェックポイント永続化に対応する呼び出し側定義の最適化器が満たすコンセプト。
    /// @details カスタムカーネルおよび変換で用いられる persist_id() および persist_state_json() 契約を反映する。
    /// @tparam O 候補となる最適化器型。
    template <typename O>
    concept PersistableOptimizerConcept = requires(const O& opt) {
        { opt.persist_id() } -> std::convertible_to<std::string_view>;
        { opt.persist_state_json() } -> std::same_as<std::expected<std::string, GprError>>;
    };

    /// @brief シリアライズ済み JSON 状態から UnfittedInputTransform を再構築するファクトリコールバック。
    using UnfittedInputFactory = std::function<
        std::expected<std::unique_ptr<transform::UnfittedInputTransform>, GprError>(std::string_view state_json)>;

    /// @brief シリアライズ済み JSON 状態から FittedInputTransform を再構築するファクトリコールバック。
    using FittedInputFactory = std::function<
        std::expected<std::unique_ptr<transform::FittedInputTransform>, GprError>(std::string_view state_json)>;

    /// @brief シリアライズ済み JSON 状態から UnfittedTargetTransform を再構築するファクトリコールバック。
    using UnfittedTargetFactory = std::function<
        std::expected<std::unique_ptr<transform::UnfittedTargetTransform>, GprError>(std::string_view state_json)>;

    /// @brief シリアライズ済み JSON 状態から FittedTargetTransform を再構築するファクトリコールバック。
    using FittedTargetFactory = std::function<
        std::expected<std::unique_ptr<transform::FittedTargetTransform>, GprError>(std::string_view state_json)>;

    /// @brief PersistRegistry 経由で再構築されたカスタム最適化器の型消去ランタイムハンドル。
    struct CustomOptimizerHandle
    {
        /// @brief LoadedGpr::refit() 中に MLL 目的関数に対して呼び出される最適化コールバック。
        std::function<std::expected<optimizer::OptimizerResult, GprError>(
            optimizer::Objective&, std::span<const double>
        )>
            optimize;
        /// @brief 最適化器がインクリメンタル座標変更更新を使用する場合は true。
        bool uses_change_indices{false};
    };

    /// @brief シリアライズ済み JSON 状態から CustomOptimizerHandle を再構築するファクトリコールバック。
    using CustomOptimizerFactory =
        std::function<std::expected<CustomOptimizerHandle, GprError>(std::string_view state_json)>;

    /// @brief ユーザー提供の persist_id を空文字・予約プレフィックス・エンコーディング規則に対して検証する。
    /// @details 空文字列、RESERVED_PREFIX（"cxxgpr."）で始まる識別子、および有効な UTF-8 でない識別子を
    /// 拒否する（config.json は UTF-8 JSON のため、無効な UTF-8 識別子は書き込めない）。
    /// @param[in] persist_id 候補となる拡張識別子文字列。
    /// @return 成功時は空の expected、不正な場合は PersistFailed(InvalidPersistId)。
    /// @retval GprErrorCode::PersistFailed persist_id が空、予約プレフィックスを使用、または有効な UTF-8 でない
    /// 場合。
    [[nodiscard]] std::expected<void, GprError> validate_persist_id(std::string_view persist_id);

    /// @brief ユーザー定義の persist_id 文字列を 5 つの拡張カテゴリのデシリアライズファクトリへ
    /// 対応付けるレジストリ。
    /// @details 永続化内部実装をユーザー型と結合させることなく、カスタム最適化器および未学習・学習済みの
    /// 入力/目的変数変換の保存と読み込みを可能にする。
    class PersistRegistry
    {
    public:
        /// @brief カスタム未学習入力変換ファクトリを persist_id の下に登録する。
        /// @details unfitted_inputs_ へ挿入する前に不正な識別子や登録済み識別子を拒否する。
        /// @param[in] persist_id 予約プレフィックス外の一意なユーザー拡張識別子。
        /// @param[in] factory シリアライズ済み状態 JSON を受け取るデシリアライズコールバック。
        /// @return 成功時は空の expected、検証または重複失敗時は PersistFailed(InvalidPersistId)。
        /// @retval GprErrorCode::PersistFailed persist_id が不正または既に登録済みの場合。
        [[nodiscard]] std::expected<void, GprError> register_unfitted_input(
            std::string persist_id, UnfittedInputFactory factory
        );

        /// @brief カスタム学習済み入力変換ファクトリを persist_id の下に登録する。
        /// @details fitted_inputs_ へ挿入する前に不正な識別子や登録済み識別子を拒否する。
        /// @param[in] persist_id 予約プレフィックス外の一意なユーザー拡張識別子。
        /// @param[in] factory シリアライズ済み状態 JSON を受け取るデシリアライズコールバック。
        /// @return 成功時は空の expected、検証または重複失敗時は PersistFailed(InvalidPersistId)。
        /// @retval GprErrorCode::PersistFailed persist_id が不正または既に登録済みの場合。
        [[nodiscard]] std::expected<void, GprError> register_fitted_input(
            std::string persist_id, FittedInputFactory factory
        );

        /// @brief カスタム未学習目的変数変換ファクトリを persist_id の下に登録する。
        /// @details unfitted_targets_ へ挿入する前に不正な識別子や登録済み識別子を拒否する。
        /// @param[in] persist_id 予約プレフィックス外の一意なユーザー拡張識別子。
        /// @param[in] factory シリアライズ済み状態 JSON を受け取るデシリアライズコールバック。
        /// @return 成功時は空の expected、検証または重複失敗時は PersistFailed(InvalidPersistId)。
        /// @retval GprErrorCode::PersistFailed persist_id が不正または既に登録済みの場合。
        [[nodiscard]] std::expected<void, GprError> register_unfitted_target(
            std::string persist_id, UnfittedTargetFactory factory
        );

        /// @brief カスタム学習済み目的変数変換ファクトリを persist_id の下に登録する。
        /// @details fitted_targets_ へ挿入する前に不正な識別子や登録済み識別子を拒否する。
        /// @param[in] persist_id 予約プレフィックス外の一意なユーザー拡張識別子。
        /// @param[in] factory シリアライズ済み状態 JSON を受け取るデシリアライズコールバック。
        /// @return 成功時は空の expected、検証または重複失敗時は PersistFailed(InvalidPersistId)。
        /// @retval GprErrorCode::PersistFailed persist_id が不正または既に登録済みの場合。
        [[nodiscard]] std::expected<void, GprError> register_fitted_target(
            std::string persist_id, FittedTargetFactory factory
        );

        /// @brief 型消去された LoadedGpr::refit() 向けにカスタム最適化器ファクトリを persist_id の下に登録する。
        /// @details optimizers_ へ挿入する前に不正な識別子や登録済み識別子を拒否する。
        /// @param[in] persist_id 予約プレフィックス外の一意なユーザー拡張識別子。
        /// @param[in] factory JSON 状態から CustomOptimizerHandle を返すデシリアライズコールバック。
        /// @return 成功時は空の expected、検証または重複失敗時は PersistFailed(InvalidPersistId)。
        /// @retval GprErrorCode::PersistFailed persist_id が不正または既に登録済みの場合。
        [[nodiscard]] std::expected<void, GprError> register_optimizer(
            std::string persist_id, CustomOptimizerFactory factory
        );

        /// @brief persist_id により登録済みのカスタム未学習入力変換ファクトリを検索して呼び出す。
        /// @details 一致するファクトリが未登録の場合は PersistFailed(UnregisteredId) を返す。
        /// @param[in] persist_id 永続化された config.json から読み取った識別子。
        /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
        /// @return 再構築された UnfittedInputTransform ポインタ、または失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed persist_id が未登録またはファクトリ検証に失敗した場合。
        [[nodiscard]] std::expected<std::unique_ptr<transform::UnfittedInputTransform>, GprError> create_unfitted_input(
            std::string_view persist_id, std::string_view state_json
        ) const;

        /// @brief persist_id により登録済みのカスタム学習済み入力変換ファクトリを検索して呼び出す。
        /// @details 一致するファクトリが未登録の場合は PersistFailed(UnregisteredId) を返す。
        /// @param[in] persist_id 永続化された config.json から読み取った識別子。
        /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
        /// @return 再構築された FittedInputTransform ポインタ、または失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed persist_id が未登録またはファクトリ検証に失敗した場合。
        [[nodiscard]] std::expected<std::unique_ptr<transform::FittedInputTransform>, GprError> create_fitted_input(
            std::string_view persist_id, std::string_view state_json
        ) const;

        /// @brief persist_id により登録済みのカスタム未学習目的変数変換ファクトリを検索して呼び出す。
        /// @details 一致するファクトリが未登録の場合は PersistFailed(UnregisteredId) を返す。
        /// @param[in] persist_id 永続化された config.json から読み取った識別子。
        /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
        /// @return 再構築された UnfittedTargetTransform ポインタ、または失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed persist_id が未登録またはファクトリ検証に失敗した場合。
        [[nodiscard]] std::expected<std::unique_ptr<transform::UnfittedTargetTransform>, GprError>
            create_unfitted_target(std::string_view persist_id, std::string_view state_json) const;

        /// @brief persist_id により登録済みのカスタム学習済み目的変数変換ファクトリを検索して呼び出す。
        /// @details 一致するファクトリが未登録の場合は PersistFailed(UnregisteredId) を返す。
        /// @param[in] persist_id 永続化された config.json から読み取った識別子。
        /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
        /// @return 再構築された FittedTargetTransform ポインタ、または失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed persist_id が未登録またはファクトリ検証に失敗した場合。
        [[nodiscard]] std::expected<std::unique_ptr<transform::FittedTargetTransform>, GprError> create_fitted_target(
            std::string_view persist_id, std::string_view state_json
        ) const;

        /// @brief persist_id により登録済みのカスタム最適化器ファクトリを検索して呼び出す。
        /// @details 一致する最適化器ファクトリが未登録の場合は PersistFailed(UnregisteredId) を返す。
        /// @param[in] persist_id 永続化された config.json から読み取った識別子。
        /// @param[in] state_json ファクトリへ渡すシリアライズ済み JSON 状態文字列。
        /// @return 再構築された CustomOptimizerHandle、または未登録・ファクトリ失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed persist_id が未登録またはファクトリ検証に失敗した場合。
        [[nodiscard]] std::expected<CustomOptimizerHandle, GprError> create_optimizer(
            std::string_view persist_id, std::string_view state_json
        ) const;

    private:
        /// @brief persist_id をキーとする登録済みカスタムカーネルリーフファクトリ。
        /// @brief persist_id をキーとする登録済みカスタム未学習入力変換ファクトリ。
        std::unordered_map<std::string, UnfittedInputFactory> unfitted_inputs_;
        /// @brief persist_id をキーとする登録済みカスタム学習済み入力変換ファクトリ。
        std::unordered_map<std::string, FittedInputFactory> fitted_inputs_;
        /// @brief persist_id をキーとする登録済みカスタム未学習目的変数変換ファクトリ。
        std::unordered_map<std::string, UnfittedTargetFactory> unfitted_targets_;
        /// @brief persist_id をキーとする登録済みカスタム学習済み目的変数変換ファクトリ。
        std::unordered_map<std::string, FittedTargetFactory> fitted_targets_;
        /// @brief persist_id をキーとする登録済みカスタム最適化器ファクトリ。
        std::unordered_map<std::string, CustomOptimizerFactory> optimizers_;
    };

    /// @brief 最適化器記述子用の内部永続化ヘルパ。
    namespace detail
    {

        /// @brief 呼び出し側定義のカスタム最適化器のシリアライズ済み識別子および状態ペイロード。
        struct CustomOptimizerDesc
        {
            /// @brief config.json に格納される検証済み拡張識別子。
            std::string persist_id;
            /// @brief persist_state_json() から返された、または config.json からデコードされたシリアライズ済み JSON 状態文字列。
            std::string state_json;
        };

        /// @brief 組み込み最適化器設定またはカスタム最適化器のいずれかを記述する型安全な variant。
        using OptimizerVariant = std::variant<
            optimizer::NelderMead,
            optimizer::FastSimulatedAnnealing,
            optimizer::Fixed,
            CustomOptimizerDesc>;

        /// @brief OptimizerVariant を公開の PersistOptimizerKind 判別子へ対応付ける。
        /// @param[in] opt 永続化された最適化器記述子。
        /// @return 対応する PersistOptimizerKind タグ。
        [[nodiscard]] inline PersistOptimizerKind optimizer_kind_of(const OptimizerVariant& opt) noexcept
        {
            if (std::holds_alternative<optimizer::NelderMead>(opt))
            {
                return PersistOptimizerKind::NelderMead;
            }
            if (std::holds_alternative<optimizer::FastSimulatedAnnealing>(opt))
            {
                return PersistOptimizerKind::FastSimulatedAnnealing;
            }
            if (std::holds_alternative<optimizer::Fixed>(opt))
            {
                return PersistOptimizerKind::Fixed;
            }
            return PersistOptimizerKind::Custom;
        }

        /// @brief 組み込みの cxxgpr 最適化器型のいずれかに一致するコンセプト。
        /// @tparam O 候補となる最適化器型。
        template <typename O>
        concept BuiltinOptimizerConcept = std::same_as<O, optimizer::NelderMead>
            || std::same_as<O, optimizer::FastSimulatedAnnealing> || std::same_as<O, optimizer::Fixed>;

        /// @brief 具象の組み込みまたは永続化可能カスタム最適化器から OptimizerVariant を構築する。
        /// @tparam O 学習済みモデルが保持する具象最適化器型。
        /// @param[in] optimizer 永続化用に記述する最適化器インスタンス。
        /// @return 成功時は OptimizerVariant、カスタム最適化器が永続化不可の場合は PersistFailed。
        /// @retval GprErrorCode::PersistFailed カスタム最適化器が有効な persist_id または状態シリアライザを欠く場合。
        template <typename O>
        [[nodiscard]] std::expected<OptimizerVariant, GprError> make_optimizer_save_desc(const O& optimizer)
        {
            if constexpr (BuiltinOptimizerConcept<O>)
            {
                return OptimizerVariant(optimizer);
            }
            else if constexpr (PersistableOptimizerConcept<O>)
            {
                const std::string_view pid = optimizer.persist_id();
                if (pid.empty())
                {
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::NotPersistable, "custom optimizer does not support persistence"
                        )
                    );
                }
                if (auto valid = validate_persist_id(pid); !valid.has_value())
                {
                    return std::unexpected(std::move(valid).error());
                }
                auto state = optimizer.persist_state_json();
                if (!state.has_value())
                {
                    return std::unexpected(std::move(state).error());
                }
                return OptimizerVariant(
                    CustomOptimizerDesc{.persist_id = std::string(pid), .state_json = std::move(*state)}
                );
            }
            else
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::NotPersistable, "custom optimizer does not support persistence"
                    )
                );
            }
        }

        /// @brief 永続化された OptimizerVariant ポインタから型 O の組み込み最適化器を抽出する。
        /// @tparam O 要求された組み込み最適化器型。
        /// @param[in] opt 格納済み OptimizerVariant へのポインタ、または未保存時は null。
        /// @return 復元された最適化器 O、未保存または不一致時は PersistFailed(WrongModel)。
        /// @retval GprErrorCode::PersistFailed 最適化器が保存されていない、または保存された種別が O と一致しない場合。
        template <BuiltinOptimizerConcept O>
        [[nodiscard]] std::expected<O, GprError> restore_builtin_optimizer(const OptimizerVariant* opt)
        {
            if (opt == nullptr)
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::WrongModel, "checkpoint does not contain a persisted optimizer configuration"
                    )
                );
            }
            const auto* matched = std::get_if<O>(opt);
            if (matched == nullptr)
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::WrongModel, "requested optimizer type does not match persisted optimizer"
                    )
                );
            }
            return *matched;
        }

    }  // namespace detail

    /// @brief ディスクから読み込まれた型消去 Exact GPR モデル（固定混合精度: float RFP コレスキー + double 反復改良）。
    /// F64 コレスキー因子のゼロコピー読み取り専用 mmap および精度非依存の予測をサポートする。
    /// @details 不変なチェックポイント状態を std::shared_ptr<const Impl> で保持するため、コピーはマップされた
    /// 因子バッキングストレージを共有しつつ、倍精度昇格推論や型付き抽出にそのまま使用できる。
    class LoadedGpr
    {
    public:
        /// @brief 永続化された Exact GPR ディレクトリ（config.json + model.safetensors）を読み込み検証する。
        /// @details 設定をパースし、model.safetensors をメモリマップし、テンソル形状と有限性を検証したうえで、
        /// has_factor に応じてコレスキー因子をバインドまたは再構築する。
        /// @param[in] dir config.json と model.safetensors を含むディレクトリ。
        /// @param[in] registry カスタムカーネルおよび変換用の任意カスタム拡張レジストリ。
        /// @return 検証済みの LoadedGpr ハンドル、または I/O・スキーマ・バージョン・因子失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed ディレクトリファイル、JSON、テンソル、またはレジストリ検索に失敗した場合。
        /// @retval GprErrorCode::UnsupportedPersistVersion アーティファクトの format_version が未サポートの場合。
        /// @retval GprErrorCode::CholeskyFailed has_factor が false のときに因子再構築に失敗した場合。
        [[nodiscard]] static std::expected<LoadedGpr, GprError> load(
            const std::filesystem::path& dir, const PersistRegistry& registry = {}
        );

        /// @brief 不変の内部チェックポイント実装を共有して LoadedGpr をコピー構築する。
        /// @details マップ済みテンソルをコピーせずに共有所有ハンドルをインクリメントする。
        LoadedGpr(const LoadedGpr&) = default;

        /// @brief 不変の内部チェックポイント実装を共有して LoadedGpr をコピー代入する。
        /// @details マップ済みテンソルをコピーせずに共有所有ハンドルをインクリメントする。
        /// @return この LoadedGpr への参照。
        LoadedGpr& operator=(const LoadedGpr&) = default;

        /// @brief 共有チェックポイント所有権を移転して LoadedGpr をムーブ構築する。
        /// @details マップ済みバッファを解放せずに std::shared_ptr<const Impl> を移転する。
        LoadedGpr(LoadedGpr&&) noexcept = default;

        /// @brief 共有チェックポイント所有権を移転して LoadedGpr をムーブ代入する。
        /// @details マップ済みバッファを解放せずに std::shared_ptr<const Impl> を移転する。
        /// @return この LoadedGpr への参照。
        LoadedGpr& operator=(LoadedGpr&&) noexcept = default;

        /// @brief この LoadedGpr ハンドルを破棄し、最後の参照が消えたときにマップ済みリソースを解放する。
        ~LoadedGpr();

        /// @brief 学習サンプル数 n を返す。
        /// @return 学習サンプル数 n。
        [[nodiscard]] std::size_t n() const noexcept;

        /// @brief 学習特徴量次元数 d を返す。
        /// @return 学習特徴量次元数 d。
        [[nodiscard]] std::size_t d() const noexcept;
        /// @brief モデルが has_factor == true のディレクトリから読み込まれた場合に true を返す。
        /// @return 事前計算済みの L および alpha テンソルが model.safetensors から読み込まれた場合は true。
        [[nodiscard]] bool has_factor() const noexcept;

        /// @brief F64 コレスキー因子 l が読み取り専用 mmap ビューによって直接裏付けられている場合に true を返す。
        /// @return F64 因子（倍精度フォールバック）がメモリマップされている場合は true。
        [[nodiscard]] bool has_mmap_factor() const noexcept;

        /// @brief 復元されたカーネル仕様を返す。
        /// @return デシリアライズされた KernelSpec への定数参照。
        [[nodiscard]] const KernelSpec& kernel_spec() const noexcept;

        /// @brief 復元されたガウス観測ノイズ尤度を返す。
        /// @return デシリアライズされた GaussianLikelihood への定数参照。
        [[nodiscard]] const GaussianLikelihood& likelihood() const noexcept;

        /// @brief チェックポイントの config.json に最適化器設定が記録されている場合に true を返す。
        /// @return optimizer セクションが存在した場合は true、存在しない旧形式チェックポイントでは false。
        [[nodiscard]] bool has_optimizer() const noexcept;

        /// @brief config.json に存在する永続化最適化器種別を返す。
        /// @return PersistOptimizerKind タグ、または最適化器が保存されていない場合は std::nullopt。
        [[nodiscard]] std::optional<PersistOptimizerKind> optimizer_kind() const noexcept;

        /// @brief ログ出力・監査用に永続化された optimizer セクションのコンパクト JSON シリアライズを返す。
        /// @return 任意の永続化最適化器種別に対する JSON テキストビュー、または未保存時は std::nullopt。
        [[nodiscard]] std::optional<std::string_view> optimizer_config_json() const noexcept;

        /// @brief 永続化されたカスタム最適化器の persist_id を返す。
        /// @return optimizer_kind() == PersistOptimizerKind::Custom の場合は識別子ビュー、それ以外は std::nullopt。
        [[nodiscard]] std::optional<std::string_view> custom_optimizer_persist_id() const noexcept;

        /// @brief 永続化されたカスタム最適化器のシリアライズ済み状態文字列を返す。
        /// @return optimizer_kind() == PersistOptimizerKind::Custom の場合は状態文字列ビュー、それ以外は std::nullopt。
        [[nodiscard]] std::optional<std::string_view> custom_optimizer_state_json() const noexcept;

        /// @brief config.json に記録された組み込み最適化器設定を復元する。
        /// @tparam O チェックポイント内に期待される組み込み最適化器型。
        /// @return 復元された最適化器 O、未保存または別種別の場合は PersistFailed(WrongModel)。
        /// @retval GprErrorCode::PersistFailed 最適化器が永続化されていない、または種別が O と一致しない場合。
        template <detail::BuiltinOptimizerConcept O> [[nodiscard]] std::expected<O, GprError> restore_optimizer() const
        {
            return detail::restore_builtin_optimizer<O>(saved_optimizer());
        }

        /// @brief 倍精度へ昇格された事後平均および対角分散を計算する。
        /// @details xs を検証し、復元された入力変換を適用し、永続化された精度ポリシーの下で事後モーメントを評価し、
        /// 元のスケールへ目的変数逆変換を適用する。
        /// @param[in] xs 列優先クエリ特徴量行列（m x d）。
        /// @param[in] options 任意の予測制御（ノイズなし対ノイズあり分散など）。
        /// @return 元の目的変数スケールでの倍精度 Prediction、または失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != d() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs が NaN または Inf を含む場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
            MatrixRef<double> xs, const PredictOptions& options = {}
        ) const;

        /// @brief float クエリに対して倍精度へ昇格された事後平均および対角分散を計算する。
        /// @param[in] xs 列優先単精度クエリ特徴量行列（m x d）。
        /// @param[in] options 任意の予測制御。
        /// @return 元の目的変数スケールでの倍精度 Prediction、または失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != d() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs が NaN または Inf を含む場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
            MatrixRef<float> xs, const PredictOptions& options = {}
        ) const;

        /// @brief 生の列優先スパンから事後平均および対角分散を計算する。
        /// @details xs の長さを n_rows * n_cols と照合し、先頭次元 n_rows の MatrixRef<double> としてラップして
        /// predict() に委譲する。
        /// @param[in] xs 長さ n_rows * n_cols の連続列優先クエリデータ。
        /// @param[in] n_rows クエリ点数 m。
        /// @param[in] n_cols クエリ点あたりの特徴量数（d() と一致する必要がある）。
        /// @param[in] options 任意の予測制御。
        /// @return 元の目的変数スケールでの倍精度 Prediction、または失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空、または n_rows もしくは n_cols が 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch xs.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != d() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs が NaN または Inf を含む場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
            std::span<const double> xs, std::size_t n_rows, std::size_t n_cols, const PredictOptions& options = {}
        ) const
        {
            auto view = cxxgpr::detail::matrix_view_from_span(xs, n_rows, n_cols);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return predict(*view, options);
        }

        /// @brief 生の単精度スパンから事後平均および対角分散を計算する。
        /// @param[in] xs 長さ n_rows * n_cols の連続列優先 float クエリデータ。
        /// @param[in] n_rows クエリ点数 m。
        /// @param[in] n_cols クエリ点あたりの特徴量数（d() と一致する必要がある）。
        /// @param[in] options 任意の予測制御。
        /// @return 元の目的変数スケールでの倍精度 Prediction、または失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空、または n_rows もしくは n_cols が 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch xs.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != d() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs が NaN または Inf を含む場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
            std::span<const float> xs, std::size_t n_rows, std::size_t n_cols, const PredictOptions& options = {}
        ) const
        {
            auto view = cxxgpr::detail::matrix_view_from_span(xs, n_rows, n_cols);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return predict(*view, options);
        }

        /// @brief 事後平均および対角分散を計算して out へ書き込む（倍精度昇格）。
        /// @details 内部クエリスクラッチバッファを再利用し、元のスケールで結果を out へ書き込む。
        /// @param[in] xs 列優先クエリ特徴量行列（m x d）。
        /// @param[out] out 成功時に結果が格納される出力先予測構造体。
        /// @param[in] options 任意の予測制御。
        /// @return 成功時は空の expected、検証または数値エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != d() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs が NaN または Inf を含む場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
        [[nodiscard]] std::expected<void, GprError> predict_into(
            MatrixRef<double> xs, Prediction<double>& out, const PredictOptions& options = {}
        ) const;

        /// @brief 単精度クエリ特徴量に対して事後平均および対角分散を計算し out へ書き込む。
        /// @param[in] xs 列優先 float クエリ特徴量行列（m x d）。
        /// @param[out] out 成功時に結果が格納される出力先予測構造体。
        /// @param[in] options 任意の予測制御。
        /// @return 成功時は空の expected、検証または数値エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != d() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs が NaN または Inf を含む場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
        [[nodiscard]] std::expected<void, GprError> predict_into(
            MatrixRef<float> xs, Prediction<double>& out, const PredictOptions& options = {}
        ) const;

        /// @brief 元の目的変数スケールでの閉形式 Leave-One-Out 予測を計算する
        /// （倍精度昇格）。
        /// @details キャッシュ済みの学習コレスキー因子 L と重み alpha を用いて解析的 LOO モーメントを計算し、
        /// 目的変数逆変換を適用する。
        /// @param[in] options 任意の予測制御。
        /// @return 元の目的変数スケールでの倍精度 LOO Prediction、または失敗時は GprError。
        /// @retval GprErrorCode::NonFiniteKernelValue 目的変数逆変換が非有限出力に遭遇した場合。
        [[nodiscard]] std::expected<Prediction<double>, GprError> loo_predict(const PredictOptions& options = {}) const;

        /// @brief 永続化された精度ポリシーと最適化器を用いて新しい学習データ上でこのモデルを再学習する。
        /// @details 永続化された最適化器を遅延解決し（組み込み最適化器は直接、カスタム最適化器は registry 経由）、
        /// 現在のハイパーパラメータからウォームスタートして新しい LoadedGpr を返す。成功・失敗いずれの場合も
        /// *this は変更しない。
        /// @param[in] x 列優先学習特徴量行列（n x d）。
        /// @param[in] y 学習目的変数ベクタ（長さ n）。
        /// @param[in] registry optimizer_kind() == Custom のときにカスタム最適化器ファクトリを提供するレジストリ。
        /// @return 新たに学習された LoadedGpr、または検証失敗・最適化器未保存/未登録・学習失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed 最適化器が保存されていない、またはカスタム最適化器が未登録の場合。
        [[nodiscard]] std::expected<LoadedGpr, GprError> refit(
            MatrixRef<double> x, std::span<const double> y, const PersistRegistry& registry = {}
        ) const;

        /// @brief 永続化された精度と最適化器を用いて生の列優先倍精度スパン上でこのモデルを再学習する。
        /// @param[in] x 長さ n_rows * n_cols の連続列優先学習データ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量数 d。
        /// @param[in] y 学習目的変数ベクタ（長さ n_rows）。
        /// @param[in] registry optimizer_kind() == Custom のときにカスタム最適化器ファクトリを提供するレジストリ。
        /// @return 新たに学習された LoadedGpr、または失敗時は GprError。
        [[nodiscard]] std::expected<LoadedGpr, GprError> refit(
            std::span<const double> x,
            std::size_t n_rows,
            std::size_t n_cols,
            std::span<const double> y,
            const PersistRegistry& registry = {}
        ) const
        {
            auto view = cxxgpr::detail::matrix_view_from_span(x, n_rows, n_cols);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return refit(*view, y, registry);
        }

        /// @brief 指定された最適化器を用いて型付き FittedGpr<O> を抽出する
        /// （精度不一致時は PersistFailed(WrongModel) を返す）。
        /// @details 結果の FittedGpr が mmap の寿命から完全に独立するよう、復元されたテンソルを独立した FittedPayload へ
        /// コピーし、クローンされた未学習・学習済み変換と対にする。
        /// @tparam O 返却される FittedGpr に refit / into_trainer 用として関連付ける最適化器型。
        /// @param[in] optimizer 抽出された FittedGpr に格納される最適化器インスタンス。
        /// @return 成功時は型付き FittedGpr、または
        /// 不一致時は PersistFailed(WrongModel)。
        /// @retval GprErrorCode::PersistFailed P::persist_kind() != precision_kind() の場合。
        template <typename O = optimizer::NelderMead>
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> into_fitted(O optimizer = O{}) const;

        /// @brief config.json に格納された組み込み最適化器を用いて型付き FittedGpr<O> を抽出する。
        /// @details into_fitted() へ委譲する前に永続化された最適化器設定から最適化器 O を復元する。
        /// @tparam O チェックポイントの永続化最適化器に一致する組み込み最適化器型。
        /// @return 復元された最適化器を持つ型付き FittedGpr、または不一致時は PersistFailed(WrongModel)。
        /// @retval GprErrorCode::PersistFailed 精度または永続化最適化器が <O, P> と一致しない場合。
        template <detail::BuiltinOptimizerConcept O = optimizer::NelderMead>
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> into_fitted_saved() const
        {
            auto opt = restore_optimizer<O>();
            if (!opt.has_value())
            {
                return std::unexpected(std::move(opt).error());
            }
            return into_fitted<O>(std::move(*opt));
        }

    private:
        /// @brief 永続化された最適化器記述子への非所有ポインタを返す（未保存時は null）。
        /// @return 格納された OptimizerVariant へのポインタ、または nullptr。
        [[nodiscard]] const detail::OptimizerVariant* saved_optimizer() const noexcept;
        /// @brief チェックポイント設定、マップ済み safetensors、および型付き状態を保持する不透明 pimpl。
        struct Impl;

        /// @brief 検証済み共有チェックポイント実装をラップする非公開コンストラクタ。
        /// @param[in] impl 共有不変チェックポイントペイロード。
        explicit LoadedGpr(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

        /// @brief impl_ から所有 FittedPayload を実体化し、未学習変換をクローンする。
        /// @param[out] out_unfitted_in クローンされた未学習入力変換が格納される出力ポインタ。
        /// @param[out] out_unfitted_tgt クローンされた未学習目的変数変換が格納される出力ポインタ。
        /// @return 所有 FittedPayload、または抽出失敗時は GprError。
                [[nodiscard]] std::expected<cxxgpr::detail::FittedPayload, GprError> extract_payload(
            std::unique_ptr<transform::UnfittedInputTransform>& out_unfitted_in,
            std::unique_ptr<transform::UnfittedTargetTransform>& out_unfitted_tgt
        ) const;

        /// @brief ディスクから読み込まれた共有不変チェックポイント状態。
        std::shared_ptr<const Impl> impl_;

        /// @cond CXXGPR_DETAIL
        /// @brief save(const LoadedGpr&) に内部チェックポイント状態へのアクセスを許可する。
        /// @param[in] model 永続化する読み込み済みモデル。
        /// @param[in] dir 出力先ディレクトリ。
        /// @param[in] registry カスタム拡張レジストリ。
        /// @return 成功時は空の expected、または GprError。
        friend std::expected<void, GprError> save(
            const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry
        );
        /// @brief save_with_factor(const LoadedGpr&) に内部チェックポイント状態へのアクセスを許可する。
        /// @param[in] model 永続化する読み込み済みモデル。
        /// @param[in] dir 出力先ディレクトリ。
        /// @param[in] registry カスタム拡張レジストリ。
        /// @return 成功時は空の expected、または GprError。
        friend std::expected<void, GprError> save_with_factor(
            const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry
        );
        /// @endcond
    };

    /// @cond CXXGPR_OUT_OF_CLASS_DEFINITION
    /// @brief LoadedGpr::into_fitted() のクラス外定義。公開ドキュメントは宣言側に記載されている。
    /// @tparam O 返却される FittedGpr に付与する最適化器型。
    /// @param[in] optimizer 返却される FittedGpr へ転送される最適化器設定。
    /// @return 型付き FittedGpr、または精度不一致時は GprError。
    /// @retval GprErrorCode::PersistFailed P::persist_kind() が precision_kind() と一致しない場合。
    template <typename O>
    std::expected<FittedGpr<O>, GprError> LoadedGpr::into_fitted(O optimizer) const
    {
        // FittedGpr が mmap バッキングより長生きするよう、テンソルおよび変換の所有コピーを抽出する。
        std::unique_ptr<transform::UnfittedInputTransform> unfitted_in;
        std::unique_ptr<transform::UnfittedTargetTransform> unfitted_tgt;
        auto payload = extract_payload(unfitted_in, unfitted_tgt);
        if (!payload.has_value())
        {
            return std::unexpected(std::move(payload).error());
        }
        return FittedGpr<O>(
            std::move(*payload), std::move(optimizer), std::move(unfitted_in), std::move(unfitted_tgt)
        );
    }

    /// @endcond

    /// @brief 型付き FittedGpr アクセサをディスクライターへ橋渡しする内部永続化ヘルパ。
    namespace detail
    {

        /// @brief モデル保存に必要なすべての設定およびテンソルスパンの型消去ビュー。
        /// @details 呼び出し側の精度ポリシーに従って選択された生データスパンおよび因子/alpha スパンを借用することで、
        /// persist.cpp のテンプレート肥大化を防ぐ。
        struct SaveInput
        {
            /// @brief 学習サンプル数 n。
            std::size_t n_train{0};
            /// @brief 学習特徴量次元数 d。
            std::size_t n_features{0};
            /// @brief 生の学習データと併せて l および alpha テンソルが永続化される場合は true。
            bool has_factor{false};
            /// @brief config.json へシリアライズする学習済みカーネル仕様。
            const KernelSpec& kernel_spec;
            /// @brief シリアライズする学習済みガウス観測ノイズ尤度。
            const GaussianLikelihood& likelihood;
            /// @brief refit / into_trainer 用に保持される未学習入力変換設定。
            const transform::UnfittedInputTransform& unfitted_input;
            /// @brief 学習・クエリ座標へ適用される学習済み入力変換状態。
            const transform::FittedInputTransform& fitted_input;
            /// @brief refit / into_trainer 用に保持される未学習目的変数変換設定。
            const transform::UnfittedTargetTransform& unfitted_target;
            /// @brief 逆スケーリングに使用される学習済み目的変数変換状態。
            const transform::FittedTargetTransform& fitted_target;
            /// @brief 倍精度の生の列優先学習特徴量（n * d）。
            std::span<const double> x_raw;
            /// @brief 倍精度の生の学習目的変数（n）。
            std::span<const double> y_raw;
            /// @brief 倍精度コレスキー因子 L スパン（Storage == double かつ has_factor でない限り空）。
            std::span<const double> l_f64;
            /// @brief 単精度コレスキー因子 L スパン（Storage == float かつ has_factor でない限り空）。
            std::span<const float> l_f32;
            /// @brief 倍精度予測重みベクタ alpha スパン（Refine == double でない限り空）。
            std::span<const double> alpha_f64;
            /// @brief 単精度予測重みベクタ alpha スパン（Refine == float でない限り空）。
            std::span<const float> alpha_f32;
            /// @brief config.json のトップレベル "optimizer" 配下にシリアライズされる任意の最適化器記述子。
            const OptimizerVariant* optimizer{nullptr};
        };

        /// @brief 入力を検証し、config.json と model.safetensors を dir へアトミックに書き込む。
        /// @details dir 内に一時ファイルをステージングし、成功時に所定の位置へアトミックにリネームする。
        /// @param[in] input 借用されたモデル設定および生データ/因子テンソルスパン。
        /// @param[in] dir 出力先ディレクトリパス（存在しない場合は作成される）。
        /// @param[in] registry カスタム拡張レジストリ（保存時は現在未使用、対称性のために予約）。
        /// @return 成功時は空の expected、検証・シリアライズ・I/O 失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput n_train または n_features が 0 の場合。
        /// @retval GprErrorCode::NonFiniteInput 永続化対象テンソルのいずれかの要素が非有限の場合。
        /// @retval GprErrorCode::PersistFailed シリアライズ、ディレクトリ作成、書き込み、またはリネームに失敗した場合。
        [[nodiscard]] std::expected<void, GprError> save_model_impl(
            const SaveInput& input, const std::filesystem::path& dir, const PersistRegistry& registry
        );

    }  // namespace detail

    /// @brief 因子テンソルを含めずに学習済みモデルをアトミックに永続化する（has_factor = false）。
    /// @details 設定、変換、および生の (x, y) データをシリアライズし、ディスク容量を削減する代わりに
    /// 読み込み時に LoadedGpr がコレスキー因子を再構築する。
    /// @tparam O model が保持する最適化器型。
    /// @tparam K カーネル仕様型（KernelSpec）。
    /// @param[in] model 永続化する学習済み GPR モデル。
    /// @param[in] dir 出力先チェックポイントディレクトリパス。
    /// @param[in] registry 任意のカスタム拡張レジストリ。
    /// @return 成功時は空の expected、永続化不可コンポーネントまたは I/O 失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed カスタムカーネル/変換が永続化不可、または I/O に失敗した場合。
    template <typename O>
    [[nodiscard]] std::expected<void, GprError> save(
        const FittedGpr<O>& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    )
    {
        auto opt_desc = detail::make_optimizer_save_desc(model.optimizer());
        if (!opt_desc.has_value())
        {
            return std::unexpected(std::move(opt_desc).error());
        }
        const detail::SaveInput input{
            .n_train = model.n_train(),
            .n_features = model.n_features(),
            .has_factor = false,
            .kernel_spec = model.kernel_spec(),
            .likelihood = model.likelihood(),
            .unfitted_input = model.unfitted_input_transform(),
            .fitted_input = model.input_transform(),
            .unfitted_target = model.unfitted_target_transform(),
            .fitted_target = model.target_transform(),
            .x_raw = model.x_raw(),
            .y_raw = model.y_raw(),
            .l_f64 = {},
            .l_f32 = {},
            .alpha_f64 = {},
            .alpha_f32 = {},
            .optimizer = &*opt_desc,
        };
        return detail::save_model_impl(input, dir, registry);
    }

    /// @brief 因子 L および alpha テンソルを含めて学習済みモデルをアトミックに永続化する（has_factor = true）。
    /// @details LoadedGpr が F64 因子をゼロコピー mmap で直接マップできるよう、生データと併せて精度ポリシー P に
    /// 一致する L（F64 または F32）および alpha（F64 または F32）を永続化する。
    /// @tparam O model が保持する最適化器型。
    /// @tparam K カーネル仕様型（KernelSpec）。
    /// @param[in] model 永続化する学習済み GPR モデル。
    /// @param[in] dir 出力先チェックポイントディレクトリパス。
    /// @param[in] registry 任意のカスタム拡張レジストリ。
    /// @return 成功時は空の expected、永続化不可コンポーネントまたは I/O 失敗時は GprError。
    /// @retval GprErrorCode::PersistFailed カスタムカーネル/変換が永続化不可、または I/O に失敗した場合。
    template <typename O>
    [[nodiscard]] std::expected<void, GprError> save_with_factor(
        const FittedGpr<O>& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    )
    {
        auto opt_desc = detail::make_optimizer_save_desc(model.optimizer());
        if (!opt_desc.has_value())
        {
            return std::unexpected(std::move(opt_desc).error());
        }
        const std::size_t n = model.n_train();
        // RFP コレスキー因子スパンをバインドする（倍精度 RFP フォールバックが L_f64 を保持している場合は F64）。
        std::span<const double> l_f64;
        std::span<const float> l_f32;
        if (model.uses_f64_factor())
        {
            l_f64 = model.l_factor_f64().as_span();
        }
        else
        {
            l_f32 = model.l_factor().as_span();
        }
        const std::span<const double> alpha_f64 = model.alpha();
        const std::span<const float> alpha_f32{};
        const detail::SaveInput input{
            .n_train = n,
            .n_features = model.n_features(),
            .has_factor = true,
            .kernel_spec = model.kernel_spec(),
            .likelihood = model.likelihood(),
            .unfitted_input = model.unfitted_input_transform(),
            .fitted_input = model.input_transform(),
            .unfitted_target = model.unfitted_target_transform(),
            .fitted_target = model.target_transform(),
            .x_raw = model.x_raw(),
            .y_raw = model.y_raw(),
            .l_f64 = l_f64,
            .l_f32 = l_f32,
            .alpha_f64 = alpha_f64,
            .alpha_f32 = alpha_f32,
            .optimizer = &*opt_desc,
        };
        return detail::save_model_impl(input, dir, registry);
    }

    /// @brief 因子テンソルを含めずに型消去された LoadedGpr をアトミックに永続化する（has_factor = false）。
    /// @param[in] model 永続化する読み込み済みまたは再学習済みの LoadedGpr。
    /// @param[in] dir 出力先チェックポイントディレクトリパス。
    /// @param[in] registry 任意のカスタム拡張レジストリ。
    /// @return 成功時は空の expected、シリアライズまたは I/O 失敗時は GprError。
    [[nodiscard]] std::expected<void, GprError> save(
        const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    );

    /// @brief 因子 L および重み alpha を含めて型消去された LoadedGpr をアトミックに永続化する。
    /// @param[in] model 永続化する読み込み済みまたは再学習済みの LoadedGpr。
    /// @param[in] dir 出力先チェックポイントディレクトリパス。
    /// @param[in] registry 任意のカスタム拡張レジストリ。
    /// @return 成功時は空の expected、シリアライズまたは I/O 失敗時は GprError。
    [[nodiscard]] std::expected<void, GprError> save_with_factor(
        const LoadedGpr& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    );

    /// @brief 外部提供距離モデル永続化用のライブラリ内部ヘルパ。
    namespace detail
    {

        /// @brief 永続化レイヤへ FittedDistanceGpr の状態へのアクセスを提供するライブラリ内部ブリッジ。
        struct DistanceModelAccess
        {
            /// @brief モデルの不変な学習済み状態を返す。
            /// @tparam O 最適化器型。
            /// @tparam C 距離モード。
            /// @param[in] model 学習済みモデル。
            /// @return 共有された学習済み状態。
            template <typename O, DistanceModeConcept C>
            [[nodiscard]] static const std::shared_ptr<const cxxgpr::detail::DistanceFittedPayload<C>>& payload(
                const FittedDistanceGpr<O, C>& model
            ) noexcept
            {
                return model.payload_;
            }

            /// @brief モデルの未学習座標変換を返す。
            /// @tparam O 最適化器型。
            /// @tparam C 距離モード。
            /// @param[in] model 学習済みモデル。
            /// @return 未学習入力変換（DistanceOnly モデルでは恒等変換）。
            template <typename O, DistanceModeConcept C>
            [[nodiscard]] static const transform::UnfittedInputTransform& unfitted_input(
                const FittedDistanceGpr<O, C>& model
            ) noexcept
            {
                return *model.input_transform_;
            }

            /// @brief モデルの未学習目的変数変換を返す。
            /// @tparam O 最適化器型。
            /// @tparam C 距離モード。
            /// @param[in] model 学習済みモデル。
            /// @return 未学習目的変数変換。
            template <typename O, DistanceModeConcept C>
            [[nodiscard]] static const transform::UnfittedTargetTransform& unfitted_target(
                const FittedDistanceGpr<O, C>& model
            ) noexcept
            {
                return *model.target_transform_;
            }

            /// @brief 復元された各部品から学習済みモデルを構築する。
            /// @tparam O 最適化器型。
            /// @tparam C 距離モード。
            /// @param[in] payload 復元された学習済み状態。
            /// @param[in] optimizer refit および into_trainer 用に保持される最適化器。
            /// @param[in] input_transform 未学習座標変換。
            /// @param[in] target_transform 未学習目的変数変換。
            /// @return 学習済みモデル。
            template <typename O, DistanceModeConcept C>
            [[nodiscard]] static FittedDistanceGpr<O, C> make(
                std::shared_ptr<const cxxgpr::detail::DistanceFittedPayload<C>> payload,
                O optimizer,
                std::unique_ptr<transform::UnfittedInputTransform> input_transform,
                std::unique_ptr<transform::UnfittedTargetTransform> target_transform
            )
            {
                return FittedDistanceGpr<O, C>(
                    std::move(payload), std::move(optimizer), std::move(input_transform),
                    std::move(target_transform)
                );
            }
        };

        /// @brief 永続化対象となる外部提供距離モデルの借用記述。
        struct DistanceSaveInput
        {
            /// @brief 学習点数。
            std::size_t n_train{0};
            /// @brief 座標次元数（DistanceOnly モデルでは 0）。
            std::size_t n_features{0};
            /// @brief 因子および重みを書き込むかどうか。
            bool has_factor{false};
            /// @brief 指数評価モード。
            /// @brief モデルのカーネル（そのモードにより DistanceOnly または WithPoints が決まる）。
            std::variant<const DistanceKernel<DistanceOnly>*, const DistanceKernel<WithPoints>*> kernel;
            /// @brief 検証済み学習テーブル（スカラ型により格納精度が決まる）。
            std::variant<const CheckedDistanceStore<double>*, const CheckedDistanceStore<float>*> store;
            /// @brief 学習済みノイズ分散を持つ尤度。
            const GaussianLikelihood& likelihood;
            /// @brief 未学習座標変換。
            const transform::UnfittedInputTransform& unfitted_input;
            /// @brief 学習済み座標変換（DistanceOnly モデルでは null）。
            const transform::FittedInputTransform* fitted_input;
            /// @brief 未学習目的変数変換。
            const transform::UnfittedTargetTransform& unfitted_target;
            /// @brief 学習済み目的変数変換。
            const transform::FittedTargetTransform& fitted_target;
            /// @brief 生の学習座標（DistanceOnly では空）。
            std::span<const double> x_raw;
            /// @brief 生の学習目的変数。
            std::span<const double> y_raw;
            /// @brief double のコレスキー因子（因子付きの double 格納でない限り空）。
            std::span<const double> l_f64;
            /// @brief float のコレスキー因子（因子付きの float 格納でない限り空）。
            std::span<const float> l_f32;
            /// @brief double の重み（因子付きの double 反復改良でない限り空）。
            std::span<const double> alpha_f64;
            /// @brief float の重み（因子付きの float 反復改良でない限り空）。
            std::span<const float> alpha_f32;
            /// @brief config.json のトップレベル "optimizer" 配下にシリアライズされる任意の最適化器記述子。
            const OptimizerVariant* optimizer{nullptr};
        };

        /// @brief 外部提供距離モデルのチェックポイントを検証し、アトミックに書き込む。
        /// @param[in] input 借用されたモデル記述。
        /// @param[in] dir 出力先ディレクトリ。
        /// @param[in] registry カスタムカーネルおよび変換のレジストリ。
        /// @return 成功時は空の expected、検証・シリアライズ・I/O 失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> save_distance_model_impl(
            const DistanceSaveInput& input, const std::filesystem::path& dir, const PersistRegistry& registry
        );

        /// @brief 学習済み外部提供距離モデルの借用記述を構築して書き込む。
        /// @tparam O 最適化器型。
        /// @tparam C 距離モード。
        /// @param[in] model 学習済みモデル。
        /// @param[in] dir 出力先ディレクトリ。
        /// @param[in] registry カスタムカーネルおよび変換のレジストリ。
        /// @param[in] with_factor 因子および重みを書き込むかどうか。
        /// @return 成功時は空の expected、または GprError。
        template <typename O, DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> save_distance_model(
            const FittedDistanceGpr<O, C>& model,
            const std::filesystem::path& dir,
            const PersistRegistry& registry,
            bool with_factor
        )
        {
            if (!model.retains_distances())
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::NotPersistable,
                        "supplied-distance model trained without retained distances cannot be saved"
                    )
                );
            }
            auto opt_desc = make_optimizer_save_desc(model.optimizer());
            if (!opt_desc.has_value())
            {
                return std::unexpected(std::move(opt_desc).error());
            }
            const auto& payload = *DistanceModelAccess::payload(model);
            std::span<const double> l_f64;
            std::span<const float> l_f32;
            std::span<const double> alpha_f64;
            std::span<const float> alpha_f32;
            if (with_factor)
            {
                if (model.uses_f64_factor())
                {
                    l_f64 = payload.l_factor_f64.view();
                }
                else
                {
                    l_f32 = payload.l_factor.view();
                }
                alpha_f64 = payload.alpha;
            }
            const DistanceSaveInput input{
                .n_train = payload.n_train,
                .n_features = payload.n_features,
                .has_factor = with_factor,
                    .kernel = &payload.kernel,
                .store = payload.store.get(),
                .likelihood = payload.likelihood,
                .unfitted_input = DistanceModelAccess::unfitted_input(model),
                .fitted_input = payload.input_transform.get(),
                .unfitted_target = DistanceModelAccess::unfitted_target(model),
                .fitted_target = *payload.target_transform,
                .x_raw = payload.x_raw,
                .y_raw = payload.y_raw,
                .l_f64 = l_f64,
                .l_f32 = l_f32,
                .alpha_f64 = alpha_f64,
                .alpha_f32 = alpha_f32,
                .optimizer = &*opt_desc,
            };
            return save_distance_model_impl(input, dir, registry);
        }

    }  // namespace detail

    /// @brief 因子を含めずに外部提供距離モデルを保存する。
    /// @details config.json と model.safetensors をアトミックに書き込む。因子は読み込み時に再計算される。
    /// @tparam O 最適化器型。
    /// @tparam C 距離モード。
    /// @param[in] model 学習済み外部提供距離モデル。
    /// @param[in] dir 出力先ディレクトリ（必要に応じて作成される）。
    /// @param[in] registry カスタムカーネルおよび変換を指定するレジストリ。
    /// @return 成功時は空の expected、または GprError。
    /// @retval GprErrorCode::PersistFailed カスタムコンポーネントが永続化不可、または書き込みに失敗した場合。
    template <typename O, DistanceModeConcept C>
    [[nodiscard]] std::expected<void, GprError> save(
        const FittedDistanceGpr<O, C>& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    )
    {
        return detail::save_distance_model(model, dir, registry, false);
    }

    /// @brief 因子および重みを含めて外部提供距離モデルを保存する。
    /// @details このチェックポイントを読み込むと厳密な学習済み状態が復元されるため、予測はビット単位で一致する。
    /// @tparam O 最適化器型。
    /// @tparam C 距離モード。
    /// @param[in] model 学習済み外部提供距離モデル。
    /// @param[in] dir 出力先ディレクトリ（必要に応じて作成される）。
    /// @param[in] registry カスタムカーネルおよび変換を指定するレジストリ。
    /// @return 成功時は空の expected、または GprError。
    /// @retval GprErrorCode::PersistFailed カスタムコンポーネントが永続化不可、または書き込みに失敗した場合。
    template <typename O, DistanceModeConcept C>
    [[nodiscard]] std::expected<void, GprError> save_with_factor(
        const FittedDistanceGpr<O, C>& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    )
    {
        return detail::save_distance_model(model, dir, registry, true);
    }

    /// @brief ディスクから復元された外部提供距離モデル。
    /// @details 4 つの精度ポリシーのいずれかの学習済み状態を保持する。読み込まれたカーネルは新規発行された
    /// スロットを所有するため、kernel().slots() から取得してクエリテーブルをバインドする。コピーは独立したクエリバッファを所有する。
    /// @tparam C チェックポイント保存時の距離モード。
    template <DistanceModeConcept C> class LoadedDistanceGpr
    {
    public:
        /// @brief 外部提供距離チェックポイントを読み込む。
        /// @param[in] dir config.json と model.safetensors を保持するディレクトリ。
        /// @param[in] registry カスタムカーネルおよび変換を再生成するレジストリ。
        /// @return 読み込まれたモデル、または GprError。
        /// @retval GprErrorCode::PersistFailed ファイルが読み取り不可・形式不正、または別種別のモデルを保持している場合。
        /// @retval GprErrorCode::UnsupportedPersistVersion フォーマットバージョンが未サポートの場合。
        /// @retval GprErrorCode::InvalidDistance 格納されている距離テーブルが不正な場合。
        [[nodiscard]] static std::expected<LoadedDistanceGpr, GprError> load(
            const std::filesystem::path& dir, const PersistRegistry& registry = {}
        );

        /// @brief 独立したクエリバッファを持つ読み込み済みモデルをコピー構築する。
        /// @param[in] other コピー元のモデル。
        LoadedDistanceGpr(const LoadedDistanceGpr& other);

        /// @brief 独立したクエリバッファを持つ読み込み済みモデルをコピー代入する。
        /// @param[in] other コピー元のモデル。
        /// @return このモデルへの参照。
        LoadedDistanceGpr& operator=(const LoadedDistanceGpr& other);

        /// @brief 読み込み済みモデルをムーブ構築する。
        /// @param[in] other ムーブ元のモデル。
        LoadedDistanceGpr(LoadedDistanceGpr&& other) noexcept;

        /// @brief 読み込み済みモデルをムーブ代入する。
        /// @param[in] other ムーブ元のモデル。
        /// @return このモデルへの参照。
        LoadedDistanceGpr& operator=(LoadedDistanceGpr&& other) noexcept;

        /// @brief 読み込み済みモデルを破棄する。
        ~LoadedDistanceGpr();

        /// @brief 学習点数を返す。
        /// @return 学習点数。
        [[nodiscard]] std::size_t n() const noexcept;

        /// @brief 座標次元数を返す（DistanceOnly モデルでは 0）。
        /// @return 座標次元数。
        [[nodiscard]] std::size_t d() const noexcept;
        /// @brief チェックポイントが因子と重みを保持していたかどうかを返す。
        /// @return 因子が保存されており再計算されなかった場合は true。
        [[nodiscard]] bool has_factor() const noexcept;

        /// @brief コレスキー因子がファイルの読み取り専用メモリマップから直接読み取られているかどうかを返す。
        /// @details F64 因子（倍精度フォールバック）が save_with_factor() 経由で読み込まれた場合に true となる。
        /// 本オブジェクトまたはそのコピーが存在する間はファイルをインプレースで書き換えてはならない。
        /// save() による置換は安全である。into_fitted() は因子をコピーするためファイルに依存しない。
        /// @return 因子がメモリマップされている場合は true、所有されている場合は false。
        [[nodiscard]] bool has_mmap_factor() const noexcept;

        /// @brief 新規発行されたスロットを持つカーネルを返す。
        /// @return 学習済みハイパーパラメータを保持するカーネル。
        [[nodiscard]] const DistanceKernel<C>& kernel() const;

        /// @brief 学習済みノイズ分散を持つ尤度を返す。
        /// @return ガウス尤度。
        [[nodiscard]] const GaussianLikelihood& likelihood() const;

        /// @brief チェックポイントの config.json に最適化器設定が記録されている場合に true を返す。
        /// @return optimizer セクションが存在した場合は true、存在しない旧形式チェックポイントでは false。
        [[nodiscard]] bool has_optimizer() const noexcept;

        /// @brief config.json に存在する永続化最適化器種別を返す。
        /// @return PersistOptimizerKind タグ、または最適化器が保存されていない場合は std::nullopt。
        [[nodiscard]] std::optional<PersistOptimizerKind> optimizer_kind() const noexcept;

        /// @brief ログ出力・監査用に永続化された optimizer セクションのコンパクト JSON シリアライズを返す。
        /// @return 任意の永続化最適化器種別に対する JSON テキストビュー、または未保存時は std::nullopt。
        [[nodiscard]] std::optional<std::string_view> optimizer_config_json() const noexcept;

        /// @brief 永続化されたカスタム最適化器の persist_id を返す。
        /// @return optimizer_kind() == PersistOptimizerKind::Custom の場合は識別子ビュー、それ以外は std::nullopt。
        [[nodiscard]] std::optional<std::string_view> custom_optimizer_persist_id() const noexcept;

        /// @brief 永続化されたカスタム最適化器のシリアライズ済み状態文字列を返す。
        /// @return optimizer_kind() == PersistOptimizerKind::Custom の場合は状態文字列ビュー、それ以外は std::nullopt。
        [[nodiscard]] std::optional<std::string_view> custom_optimizer_state_json() const noexcept;

        /// @brief config.json に記録された組み込み最適化器設定を復元する。
        /// @tparam O チェックポイント内に期待される組み込み最適化器型。
        /// @return 復元された最適化器 O、未保存または別種別の場合は PersistFailed(WrongModel)。
        /// @retval GprErrorCode::PersistFailed 最適化器が永続化されていない、または種別が O と一致しない場合。
        template <detail::BuiltinOptimizerConcept O> [[nodiscard]] std::expected<O, GprError> restore_optimizer() const
        {
            return detail::restore_builtin_optimizer<O>(saved_optimizer());
        }

        /// @brief DistanceOnly モデルのクエリにおける平均および分散を予測する。
        /// @param[in] cross kernel() のスロットにバインドされた学習点・クエリ点間テーブル。
        /// @param[in] options 分散選択オプション。
        /// @return double の Prediction、または GprError。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
            const DistanceSource& cross, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, DistanceOnly>;

        /// @brief WithPoints モデルのクエリにおける平均および分散を予測する。
        /// @param[in] cross kernel() のスロットにバインドされた学習点・クエリ点間テーブル。
        /// @param[in] xq クエリ座標（m x d）。
        /// @param[in] options 分散選択オプション。
        /// @return double の Prediction、または GprError。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
            const DistanceSource& cross, MatrixRef<double> xq, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, WithPoints>;

        /// @brief WithPoints モデルの単精度クエリ座標における平均および分散を予測する。
        /// @param[in] cross kernel() のスロットにバインドされた学習点・クエリ点間テーブル。
        /// @param[in] xq 単精度クエリ座標（m x d）。
        /// @param[in] options 分散選択オプション。
        /// @return double の Prediction、または GprError。
        [[nodiscard]] std::expected<Prediction<double>, GprError> predict(
            const DistanceSource& cross, MatrixRef<float> xq, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, WithPoints>;

        /// @brief 学習点における Leave-One-Out 予測を計算する。
        /// @param[in] options 分散選択オプション。
        /// @return double の Leave-One-Out 予測、または GprError。
        [[nodiscard]] std::expected<Prediction<double>, GprError> loo_predict(const PredictOptions& options = {}) const;

        /// @brief 永続化された最適化器を用いて新しい学習距離テーブル上で DistanceOnly モデルを再学習する。
        /// @details 永続化された最適化器を遅延解決し、成功・失敗いずれの場合も *this は変更しない。
        /// @param[in] train kernel() のスロットにバインドされた正方学習距離テーブル。
        /// @param[in] y 新しい学習目的変数。
        /// @param[in] registry optimizer_kind() == Custom のときにカスタム最適化器ファクトリを提供するレジストリ。
        /// @return 新たに学習された LoadedDistanceGpr、または失敗時は GprError。
        [[nodiscard]] std::expected<LoadedDistanceGpr, GprError> refit(
            const DistanceSource& train, std::span<const double> y, const PersistRegistry& registry = {}
        ) const
            requires std::same_as<C, DistanceOnly>;

        /// @brief 永続化された最適化器を用いて新しい学習距離テーブルおよび座標上で WithPoints モデルを
        /// 再学習する。
        /// @details 永続化された最適化器を遅延解決し、成功・失敗いずれの場合も *this は変更しない。
        /// @param[in] train kernel() のスロットにバインドされた正方学習距離テーブル。
        /// @param[in] x 新しい学習座標（n x d）。
        /// @param[in] y 新しい学習目的変数。
        /// @param[in] registry optimizer_kind() == Custom のときにカスタム最適化器ファクトリを提供するレジストリ。
        /// @return 新たに学習された LoadedDistanceGpr、または失敗時は GprError。
        [[nodiscard]] std::expected<LoadedDistanceGpr, GprError> refit(
            const DistanceSource& train,
            MatrixRef<double> x,
            std::span<const double> y,
            const PersistRegistry& registry = {}
        ) const
            requires std::same_as<C, WithPoints>;

        /// @brief 復元された状態を共有する型付き FittedDistanceGpr を抽出する。
        /// @tparam O refit および into_trainer 用に保持される最適化器型。
        /// @param[in] optimizer 保持する最適化器。
        /// @return 学習済みモデル、または P が格納精度と一致しない場合は GprError。
        /// @retval GprErrorCode::PersistFailed 要求された精度ポリシーが格納されたものと異なる場合。
        template <typename O = optimizer::NelderMead>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> into_fitted(O optimizer = O{}) const
        {
            return detail::DistanceModelAccess::make<O, C>(
                fitted_payload(), std::move(optimizer), unfitted_input_clone(), unfitted_target_clone()
            );
        }

        /// @brief config.json に格納された組み込み最適化器を用いて型付き FittedDistanceGpr を抽出する。
        /// @tparam O チェックポイントの永続化最適化器に一致する組み込み最適化器型。
        /// @return 復元された最適化器を持つ型付き FittedDistanceGpr、または不一致時は PersistFailed(WrongModel)。
        /// @retval GprErrorCode::PersistFailed 精度または永続化最適化器が <O, P> と一致しない場合。
        template <detail::BuiltinOptimizerConcept O = optimizer::NelderMead>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> into_fitted_saved() const
        {
            auto opt = restore_optimizer<O>();
            if (!opt.has_value())
            {
                return std::unexpected(std::move(opt).error());
            }
            return into_fitted<O>(std::move(*opt));
        }

    private:
        /// @brief 永続化された最適化器記述子への非所有ポインタを返す（未保存時は null）。
        /// @return 格納された OptimizerVariant へのポインタ、または nullptr。
        [[nodiscard]] const detail::OptimizerVariant* saved_optimizer() const noexcept;
        /// @brief 格納精度の学習済みモデルを保持する Pimpl 状態。
        struct Impl;

        /// @brief 復元された状態をラップする。
        /// @param[in] impl 復元された状態。
        explicit LoadedDistanceGpr(std::unique_ptr<Impl> impl) noexcept;

        /// @brief 精度ポリシー P に対する共有学習済み状態を返す。
        /// @return 共有された学習済み状態。
                [[nodiscard]] std::shared_ptr<const cxxgpr::detail::DistanceFittedPayload<C>> fitted_payload() const;

        /// @brief 未学習座標変換のコピーを返す。
        /// @return クローンされた変換。
        [[nodiscard]] std::unique_ptr<transform::UnfittedInputTransform> unfitted_input_clone() const;

        /// @brief 未学習目的変数変換のコピーを返す。
        /// @return クローンされた変換。
        [[nodiscard]] std::unique_ptr<transform::UnfittedTargetTransform> unfitted_target_clone() const;

        /// @brief 復元された状態への所有ポインタ。
        std::unique_ptr<Impl> impl_;

        /// @cond CXXGPR_DETAIL
        /// @brief save(const LoadedDistanceGpr&) に内部チェックポイント状態へのアクセスを許可する。
        /// @tparam M 距離モード。
        /// @param[in] model 永続化する読み込み済みモデル。
        /// @param[in] dir 出力先ディレクトリ。
        /// @param[in] registry カスタム拡張レジストリ。
        /// @return 成功時は空の expected、または GprError。
        template <DistanceModeConcept M>
        friend std::expected<void, GprError> save(
            const LoadedDistanceGpr<M>& model, const std::filesystem::path& dir, const PersistRegistry& registry
        );
        /// @brief save_with_factor(const LoadedDistanceGpr&) に内部チェックポイント状態へのアクセスを許可する。
        /// @tparam M 距離モード。
        /// @param[in] model 永続化する読み込み済みモデル。
        /// @param[in] dir 出力先ディレクトリ。
        /// @param[in] registry カスタム拡張レジストリ。
        /// @return 成功時は空の expected、または GprError。
        template <DistanceModeConcept M>
        friend std::expected<void, GprError> save_with_factor(
            const LoadedDistanceGpr<M>& model, const std::filesystem::path& dir, const PersistRegistry& registry
        );
        /// @endcond
    };

    /// @brief 因子を含めずに型消去された LoadedDistanceGpr を保存する。
    /// @tparam C 距離モード。
    /// @param[in] model 読み込み済みまたは再学習済みの外部提供距離モデル。
    /// @param[in] dir 出力先ディレクトリ。
    /// @param[in] registry 任意のカスタム拡張レジストリ。
    /// @return 成功時は空の expected、または GprError。
    template <DistanceModeConcept C>
    [[nodiscard]] std::expected<void, GprError> save(
        const LoadedDistanceGpr<C>& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    );

    /// @brief 因子および重みを含めて型消去された LoadedDistanceGpr を保存する。
    /// @tparam C 距離モード。
    /// @param[in] model 読み込み済みまたは再学習済みの外部提供距離モデル。
    /// @param[in] dir 出力先ディレクトリ。
    /// @param[in] registry 任意のカスタム拡張レジストリ。
    /// @return 成功時は空の expected、または GprError。
    template <DistanceModeConcept C>
    [[nodiscard]] std::expected<void, GprError> save_with_factor(
        const LoadedDistanceGpr<C>& model, const std::filesystem::path& dir, const PersistRegistry& registry = {}
    );

}  // namespace cxxgpr::persist

/// @}
