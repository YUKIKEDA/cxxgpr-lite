// SPDX-License-Identifier: Apache-2.0
/// @file target.hpp
/// @brief 目的変数変換インターフェースおよび組み込み前処理写像。
/// @details FittedTargetTransform と UnfittedTargetTransform の基底クラス、および予測平均・予測分散・
/// クエリ間共分散を元の目的変数スケールへ戻す恒等・標準化・最小最大目的変数変換を
/// 定義する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

/// @brief 特徴量および目的変数の前処理変換と合成可能パイプライン。
namespace cxxgpr::transform
{

    /// @brief 学習済み目的変数変換の基底インターフェース。
    /// @details 学習用目的変数をモデル空間へ変換し、解析的なヤコビアンスケーリングにより事後予測平均・分散・
    /// 共分散をユーザー単位系へ戻す。
    class FittedTargetTransform
    {
    public:
        /// @brief 基底ポインタ経由の多態的破棄を可能にする仮想デストラクタ。
        /// @details 派生した学習済み目的変数変換が所有状態を安全に解放することを保証する。
        virtual ~FittedTargetTransform() = default;

        /// @brief 目的変数値に順方向変換をインプレース適用する。
        /// @details 非空性と有限性を検証した後、y を直接インプレースで書き換える。
        /// @param[in,out] y インプレース変換する目的変数値の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> transform(std::span<double> y) const = 0;

        /// @brief 事前確保済み出力バッファへ順方向変換を適用する。
        /// @details デフォルト実装は y と out の長さを検証し、非エイリアス時に y をコピーして
        /// transform(out) に委譲する。
        /// @param[in] y 目的変数値の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> transform_into(
            std::span<const double> y, std::span<double> out
        ) const;

        /// @brief 変換空間の予測平均を元の目的変数スケールへインプレースで戻す。
        /// @details 事後平均予測値に対して目的変数逆写像を評価する。
        /// @param[in,out] mean インプレースで更新される変換済み予測平均の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_transform_mean(std::span<double> mean) const = 0;

        /// @brief 予測平均を元の目的変数スケールへ戻し out へ書き込む。
        /// @details デフォルト実装は長さを検証し、非エイリアス時に mean をコピーして
        /// inverse_transform_mean(out) に委譲する。
        /// @param[in] mean 変換済み予測平均の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_transform_mean_into(
            std::span<const double> mean, std::span<double> out
        ) const;

        /// @brief 変換空間の予測分散を元の目的変数スケールへインプレースで戻す。
        /// @details 逆写像の導関数の二乗 (dy/dz)^2 で分散をスケーリングする。
        /// @param[in,out] var インプレースで更新される変換済み予測分散の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_transform_variance(std::span<double> var) const = 0;

        /// @brief 予測分散を元の目的変数スケールへ戻し out へ書き込む。
        /// @details デフォルト実装は長さを検証し、非エイリアス時に var をコピーして
        /// inverse_transform_variance(out) に委譲する。
        /// @param[in] var 変換済み予測分散の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_transform_variance_into(
            std::span<const double> var, std::span<double> out
        ) const;

        /// @brief 変換空間のクエリ間共分散行列を元のスケールへ戻す。
        /// @details デフォルト実装は inverse_transform_variance(cov) に委譲する。すべてのアフィン目的変数変換では
        /// 各要素が (dy/dz)^2 倍されるため厳密に一致する。
        /// @param[in,out] cov インプレースで更新される平坦化 m x m 共分散バッファの可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput cov が空の場合。
        /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_transform_covariance(std::span<double> cov) const;

        /// @brief クエリ間共分散行列を元のスケールへ戻し out へ書き込む。
        /// @details デフォルト実装は inverse_transform_variance_into(cov, out) に委譲し、アフィン目的変数変換に対して
        /// 厳密である。
        /// @param[in] cov 平坦化 m x m 変換済み共分散バッファの読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput cov が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != cov.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_transform_covariance_into(
            std::span<const double> cov, std::span<double> out
        ) const;

        /// @brief この学習済み目的変数変換の多態的ディープコピーを返す。
        /// @details 目的変数パイプラインや学習済みモデルのコピー時に使用される。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] virtual std::unique_ptr<FittedTargetTransform> clone() const = 0;

        /// @brief 呼び出し側定義変換のレジストリ識別子を返す（組み込み変換の場合は空）。
        /// @details 組み込み変換はカスタムレジストリ ID ではなく構造化設定を通じてシリアライズされる。
        /// @return レジストリ識別子ビュー、または組み込み変換の場合は空の string_view。
        [[nodiscard]] virtual std::string_view persist_id() const { return ""; }

        /// @brief persist_id と対になる JSON 状態文字列を返す。
        /// @details 永続化可能なカスタム変換はこのメソッドをオーバーライドする。デフォルト実装は
        /// PersistFailed(NotPersistable) を返す。
        /// @return 成功時はシリアライズ済み JSON 状態文字列、永続化未対応時は GprError。
        /// @retval GprErrorCode::PersistFailed オーバーライドされていない場合、PersistErrorKind::NotPersistable
        /// を伴う。
        [[nodiscard]] virtual std::expected<std::string, GprError> persist_state_json() const;
    };

    /// @brief 未学習目的変数変換の基底インターフェース。
    /// @details 未学習設定を変更せずに、学習用目的変数から目的変数正規化パラメータを推定する。
    class UnfittedTargetTransform
    {
    public:
        /// @brief 基底ポインタ経由の多態的破棄を可能にする仮想デストラクタ。
        /// @details 派生した未学習目的変数変換が所有設定を安全に解放することを保証する。
        virtual ~UnfittedTargetTransform() = default;

        /// @brief 学習用目的変数から変換パラメータを推定する。
        /// @details 目的変数の非空性と有限性を検証した後、ボックス化された FittedTargetTransform を返す。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時はボックス化された学習済み目的変数変換、不正な学習用目的変数時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<std::unique_ptr<FittedTargetTransform>, GprError> fit(
            std::span<const double> y
        ) const = 0;

        /// @brief この未学習目的変数変換の多態的ディープコピーを返す。
        /// @details モデル仕様や目的変数パイプラインのコピー時に使用される。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] virtual std::unique_ptr<UnfittedTargetTransform> clone() const = 0;

        /// @brief 呼び出し側定義変換のレジストリ識別子を返す（組み込み変換の場合は空）。
        /// @details 組み込み変換はカスタムレジストリ ID ではなく構造化設定を通じてシリアライズされる。
        /// @return レジストリ識別子ビュー、または組み込み変換の場合は空の string_view。
        [[nodiscard]] virtual std::string_view persist_id() const { return ""; }

        /// @brief persist_id と対になる JSON 状態文字列を返す。
        /// @details 永続化可能なカスタム変換はこのメソッドをオーバーライドする。デフォルト実装は
        /// PersistFailed(NotPersistable) を返す。
        /// @return 成功時はシリアライズ済み JSON 状態文字列、永続化未対応時は GprError。
        /// @retval GprErrorCode::PersistFailed オーバーライドされていない場合、PersistErrorKind::NotPersistable
        /// を伴う。
        [[nodiscard]] virtual std::expected<std::string, GprError> persist_state_json() const;
    };

    /// @brief 目的変数および予測値を変更しない学習済み恒等目的変数変換。
    /// @details すべての順方向・逆方向呼び出しにおいて値を変更せず、非空性と有限性のみを検証する。
    class FittedIdentityTarget final : public FittedTargetTransform
    {
    public:
        /// @brief y を変更せずに非空性と有限性を検証する。
        /// @details 標準的な目的変数ベクタ検証をインプレースで実行する。
        /// @param[in,out] y 検証する目的変数値の可変スパン。
        /// @return 成功時は空の expected、空または非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> transform(std::span<double> y) const override;

        /// @brief 非空性と有限性を検証し、y を out へコピーする。
        /// @details out が y とエイリアスしている場合はコピーを省略する。
        /// @param[in] y 目的変数値の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> transform_into(
            std::span<const double> y, std::span<double> out
        ) const override;

        /// @brief mean を変更せずに非空性と有限性を検証する。
        /// @details 標準的な目的変数ベクタ検証をインプレースで実行する。
        /// @param[in,out] mean 検証する予測平均の可変スパン。
        /// @return 成功時は空の expected、空または非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean(std::span<double> mean) const override;

        /// @brief 非空性と有限性を検証し、mean を out へコピーする。
        /// @details transform_into(mean, out) に直接委譲する。
        /// @param[in] mean 予測平均の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean_into(
            std::span<const double> mean, std::span<double> out
        ) const override;

        /// @brief var を変更せずに非空性と有限性を検証する。
        /// @details 標準的な目的変数ベクタ検証をインプレースで実行する。
        /// @param[in,out] var 検証する予測分散の可変スパン。
        /// @return 成功時は空の expected、空または非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance(std::span<double> var) const override;

        /// @brief 非空性と有限性を検証し、var を out へコピーする。
        /// @details transform_into(var, out) に直接委譲する。
        /// @param[in] var 予測分散の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance_into(
            std::span<const double> var, std::span<double> out
        ) const override;

        /// @brief この学習済み恒等目的変数変換の多態的ディープコピーを返す。
        /// @details 新たな FittedIdentityTarget インスタンスを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedTargetTransform> clone() const override;

        /// @brief 2 つの FittedIdentityTarget インスタンスの等価性を比較する。
        /// @details FittedIdentityTarget は状態を持たないため常に true を返す。
        /// @param[in] other 比較対象の FittedIdentityTarget インスタンス。
        /// @return 任意の 2 つの FittedIdentityTarget インスタンスに対して true。
        [[nodiscard]] bool operator==(const FittedIdentityTarget& other) const noexcept = default;
    };

    /// @brief 未学習の恒等目的変数変換（デフォルト）。
    /// @details 学習用目的変数を検証した後、FittedIdentityTarget を生成する。
    class IdentityTarget final : public UnfittedTargetTransform
    {
    public:
        /// @brief 非空性と有限性を検証し、型付きの学習済み恒等変換を返す。
        /// @details y に対する要約統計量は計算しない。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時は FittedIdentityTarget、不正な学習用目的変数時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<FittedIdentityTarget, GprError> fit_typed(std::span<const double> y) const;

        /// @brief 非空性と有限性を検証し、ボックス化された学習済み恒等変換を返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedTargetTransform> にボックス化する。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時はボックス化された FittedIdentityTarget、不正な学習用目的変数時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedTargetTransform>, GprError> fit(
            std::span<const double> y
        ) const override;

        /// @brief この未学習恒等目的変数変換の多態的ディープコピーを返す。
        /// @details 新たな IdentityTarget インスタンスを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedTargetTransform> clone() const override;

        /// @brief 2 つの IdentityTarget インスタンスの等価性を比較する。
        /// @details IdentityTarget は状態を持たないため常に true を返す。
        /// @param[in] other 比較対象の IdentityTarget インスタンス。
        /// @return 任意の 2 つの IdentityTarget インスタンスに対して true。
        [[nodiscard]] bool operator==(const IdentityTarget& other) const noexcept = default;
    };

    /// @brief 学習平均および母標準偏差を保持する学習済み目的変数標準化変換。
    /// @details y -> (y - mean) / std と変換し、予測平均を mean + std * z、予測分散・共分散を
    /// std^2 * v により元のスケールへ戻す。
    class FittedStandardizeTarget final : public FittedTargetTransform
    {
    public:
        /// @brief 有限な mean および正の有限な std から FittedStandardizeTarget を構築する。
        /// @details std > 0 を検証する前に mean と std の有限性を強制する。
        /// @param[in] mean 有限な目的変数平均オフセット。
        /// @param[in] std 厳密に正で有限な目的変数スケール除数。
        /// @return 成功時は検証済みの FittedStandardizeTarget、不正なパラメータ時は GprError。
        /// @retval GprErrorCode::NonFiniteInput mean または std が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidHyperparameter std <= 0 の場合。
        [[nodiscard]] static std::expected<FittedStandardizeTarget, GprError> from_parts(double mean, double std);

        /// @brief 学習平均を返す。
        /// @details 順方向変換で減算され、予測平均の逆変換で加算される。
        /// @return 有限な目的変数平均オフセット。
        [[nodiscard]] double mean() const noexcept { return mean_; }

        /// @brief 学習スケール（母標準偏差、定数目的変数の場合は 1.0）を返す。
        /// @details 常に有限かつ厳密に正である。
        /// @return 正の目的変数標準偏差スケール。
        [[nodiscard]] double std() const noexcept { return std_; }

        /// @brief 目的変数をインプレースで標準化する: (y - mean) / std。
        /// @details y を検証した後、アフィンシフトとスケーリングをインプレース適用する。
        /// @param[in,out] y インプレースで更新される目的変数値の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> transform(std::span<double> y) const override;

        /// @brief 目的変数を標準化して out へ書き込む: (y - mean) / std。
        /// @details ヒープ確保なしで標準化後の値を out へ書き込む。
        /// @param[in] y 目的変数値の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> transform_into(
            std::span<const double> y, std::span<double> out
        ) const override;

        /// @brief 予測平均をインプレースで復元する: mean + std * z。
        /// @details 標準化された予測平均に対して標準化の逆変換を行う。
        /// @param[in,out] mean インプレースで更新される標準化済み予測平均の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean(std::span<double> mean) const override;

        /// @brief 予測平均を復元して out へ書き込む: mean + std * z。
        /// @details ヒープ確保なしで元スケールの予測平均を直接 out へ書き込む。
        /// @param[in] mean 標準化済み予測平均の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean_into(
            std::span<const double> mean, std::span<double> out
        ) const override;

        /// @brief 予測分散をインプレースで std^2 倍する。
        /// @details 変換済み分散に二乗ヤコビアン係数 (dy/dz)^2 = std^2 を適用する。
        /// @param[in,out] var インプレースで更新される標準化済み予測分散の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance(std::span<double> var) const override;

        /// @brief 予測分散を std^2 倍して out へ書き込む。
        /// @details ヒープ確保なしで元スケールの予測分散を out へ書き込む。
        /// @param[in] var 標準化済み予測分散の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance_into(
            std::span<const double> var, std::span<double> out
        ) const override;

        /// @brief この学習済み目的変数標準化変換の多態的ディープコピーを返す。
        /// @details 保持している平均および標準偏差を保存したコピーを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedTargetTransform> clone() const override;

        /// @brief 2 つの FittedStandardizeTarget インスタンスの値等価性を比較する。
        /// @details mean_ および std_ フィールドの等価性を比較する。
        /// @param[in] other 比較対象の FittedStandardizeTarget インスタンス。
        /// @return 両インスタンスが等しい mean および std 値を保持している場合は true。
        [[nodiscard]] bool operator==(const FittedStandardizeTarget& other) const noexcept = default;

    private:
        /// @brief 検証済みの目的変数平均および正のスケールを格納する非公開コンストラクタ。
        /// @details 検証成功後に FittedStandardizeTarget::from_parts からのみ呼び出される。
        /// @param[in] mean 検証済みの有限目的変数平均。
        /// @param[in] std 検証済みの正の有限目的変数スケール。
        FittedStandardizeTarget(double mean, double std) noexcept : mean_(mean), std_(std) {}

        /// @brief 順方向変換で減算される学習用目的変数平均。
        double mean_ = 0.0;
        /// @brief 正の目的変数スケール係数（母標準偏差、または定数目的変数の場合は 1.0）。
        double std_ = 1.0;
    };

    /// @brief 未学習の目的変数中心化・スケーリング変換。
    /// @details 経験的目的変数平均および母標準偏差（定数の場合は 1.0）を計算する。
    class StandardizeTarget final : public UnfittedTargetTransform
    {
    public:
        /// @brief 学習平均および母標準偏差（定数目的変数の場合は 1.0）を推定する。
        /// @details 母標準偏差正規化（偏差二乗和を y.size() で除算）を用いる。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時は FittedStandardizeTarget、不正な目的変数時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<FittedStandardizeTarget, GprError> fit_typed(std::span<const double> y) const;

        /// @brief 学習平均および母標準偏差を推定し、ボックス化された学習済み変換を返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedTargetTransform> にボックス化する。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時はボックス化された FittedStandardizeTarget、不正な目的変数時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedTargetTransform>, GprError> fit(
            std::span<const double> y
        ) const override;

        /// @brief この未学習目的変数標準化変換の多態的ディープコピーを返す。
        /// @details 新たな StandardizeTarget インスタンスを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedTargetTransform> clone() const override;

        /// @brief 2 つの StandardizeTarget インスタンスの等価性を比較する。
        /// @details StandardizeTarget は設定状態を持たないため常に true を返す。
        /// @param[in] other 比較対象の StandardizeTarget インスタンス。
        /// @return 任意の 2 つの StandardizeTarget インスタンスに対して true。
        [[nodiscard]] bool operator==(const StandardizeTarget& other) const noexcept = default;
    };

    /// @brief 閉区間へ写像する学習済み目的変数最小最大変換。
    /// @details 定数目的変数のフォールバック幅 1.0 を用いて [data_min, data_max] を [range_lo, range_hi] へ写像し、
    /// 予測分散を (data_span / out_span)^2 倍する。
    class FittedMinMaxTarget final : public FittedTargetTransform
    {
    public:
        /// @brief 検証済み極値および有限区間 [range_lo, range_hi] から FittedMinMaxTarget を構築する。
        /// @details 有効な有限区間 range_lo < range_hi、有限極値、および data_min <= data_max を強制する。
        /// @param[in] data_min 学習用目的変数の最小値。
        /// @param[in] data_max 学習用目的変数の最大値（>= data_min である必要がある）。
        /// @param[in] range_lo 出力区間の有限下端。
        /// @param[in] range_hi 出力区間の有限上端（range_lo より大きい必要がある）。
        /// @return 成功時は検証済みの FittedMinMaxTarget、不正な区間または極値時は GprError。
        /// @retval GprErrorCode::InvalidConfig range_lo または range_hi が非有限、あるいは range_hi <= range_lo
        /// の場合。
        /// @retval GprErrorCode::NonFiniteInput data_min または data_max が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidHyperparameter data_min > data_max の場合。
        [[nodiscard]] static std::expected<FittedMinMaxTarget, GprError> from_parts(
            double data_min, double data_max, double range_lo, double range_hi
        );

        /// @brief 出力区間 [lo, hi] を返す。
        /// @details MinMaxTarget::create で構築時に設定されるか、デフォルトの [0.0, 1.0] となる。
        /// @return ペア {range_lo, range_hi}。
        [[nodiscard]] std::pair<double, double> feature_range() const noexcept { return {range_lo_, range_hi_}; }

        /// @brief 学習時の最小値を返す。
        /// @details 目的変数の学習中に観測された下界。
        /// @return 有限な学習用目的変数の最小値。
        [[nodiscard]] double min() const noexcept { return data_min_; }

        /// @brief 学習時の最大値を返す。
        /// @details 目的変数の学習中に観測された上界。
        /// @return 有限な学習用目的変数の最大値。
        [[nodiscard]] double max() const noexcept { return data_max_; }

        /// @brief 目的変数を [range_lo, range_hi] へインプレースでスケーリングする。
        /// @details range_lo + out_span * (y - data_min) / data_span をインプレース適用する。
        /// @param[in,out] y インプレースで更新される目的変数値の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> transform(std::span<double> y) const override;

        /// @brief 目的変数を [range_lo, range_hi] へスケーリングして out へ書き込む。
        /// @details ヒープ確保なしでスケーリング済み目的変数を out へ書き込む。
        /// @param[in] y 目的変数値の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> transform_into(
            std::span<const double> y, std::span<double> out
        ) const override;

        /// @brief 予測平均を元の目的変数スケールへインプレースで復元する。
        /// @details data_min + data_span * (mean - range_lo) / out_span をインプレース適用する。
        /// @param[in,out] mean インプレースで更新される変換済み予測平均の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean(std::span<double> mean) const override;

        /// @brief 予測平均を元の目的変数スケールへ復元して out へ書き込む。
        /// @details ヒープ確保なしで元スケールの予測平均を out へ書き込む。
        /// @param[in] mean 変換済み予測平均の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean_into(
            std::span<const double> mean, std::span<double> out
        ) const override;

        /// @brief 予測分散をインプレースで (data_span / (range_hi - range_lo))^2 倍する。
        /// @details 定数目的変数の安全なフォールバック幅を用いて二乗ヤコビアン係数 (dy/dz)^2 を適用する。
        /// @param[in,out] var インプレースで更新される変換済み予測分散の可変スパン。
        /// @return 成功時は空の expected、空または非有限入力時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance(std::span<double> var) const override;

        /// @brief 予測分散を元の目的変数スケールへスケーリングして out へ書き込む。
        /// @details ヒープ確保なしで元スケールの予測分散を out へ書き込む。
        /// @param[in] var 変換済み予測分散の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance_into(
            std::span<const double> var, std::span<double> out
        ) const override;

        /// @brief この学習済み目的変数最小最大変換の多態的ディープコピーを返す。
        /// @details 保持している極値および出力区間境界を保存したコピーを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedTargetTransform> clone() const override;

        /// @brief 2 つの FittedMinMaxTarget インスタンスの値等価性を比較する。
        /// @details 学習極値および出力区間境界を比較する。
        /// @param[in] other 比較対象の FittedMinMaxTarget インスタンス。
        /// @return 両インスタンスが同一の極値および区間を保持している場合は true。
        [[nodiscard]] bool operator==(const FittedMinMaxTarget& other) const noexcept = default;

    private:
        /// @brief 事前検証済みの極値および出力区間境界を格納する非公開コンストラクタ。
        /// @details 検証成功後に FittedMinMaxTarget::from_parts からのみ呼び出される。
        /// @param[in] data_min 検証済みの学習用目的変数最小値。
        /// @param[in] data_max 検証済みの学習用目的変数最大値。
        /// @param[in] range_lo 検証済みの出力区間下界。
        /// @param[in] range_hi 検証済みの出力区間上界。
        FittedMinMaxTarget(double data_min, double data_max, double range_lo, double range_hi) noexcept :
            data_min_(data_min),
            data_max_(data_max),
            range_lo_(range_lo),
            range_hi_(range_hi)
        {
        }

        /// @brief 安全な学習データ幅（data_max_ - data_min_、定数の場合は 1.0）を返す。
        /// @details すべての学習用目的変数が同一値の場合のゼロ除算を防止する。
        /// @return 正の有限データ幅。
        [[nodiscard]] double data_span() const noexcept;

        /// @brief 設定された出力区間幅 range_hi_ - range_lo_ を返す。
        /// @details 生成時に range_hi_ > range_lo_ が強制されるため厳密に正であることが保証される。
        /// @return 正の区間幅。
        [[nodiscard]] double out_span() const noexcept;

        /// @brief 学習中に観測された学習用目的変数の最小値。
        double data_min_ = 0.0;
        /// @brief 学習中に観測された学習用目的変数の最大値。
        double data_max_ = 0.0;
        /// @brief 目的変数出力区間の下端。
        double range_lo_ = 0.0;
        /// @brief 目的変数出力区間の上端。
        double range_hi_ = 1.0;
    };

    /// @brief [0, 1] または検証済み [lo, hi] 区間へ写像する未学習の目的変数最小最大変換。
    /// @details fit() 時に経験的な目的変数極値を記録し、設定された出力範囲を保持する。
    class MinMaxTarget final : public UnfittedTargetTransform
    {
    public:
        /// @brief デフォルト区間 [0, 1] へ写像する MinMaxTarget を構築する。
        /// @details range_lo_ = 0.0、range_hi_ = 1.0 を設定する。
        MinMaxTarget() noexcept = default;

        /// @brief [lo, hi] へ写像する MinMaxTarget を生成する（非有限境界や hi <= lo は拒否する）。
        /// @details 変換設定を構築する前に出力区間境界を検証する。
        /// @param[in] lo 目的変数出力区間の有限下端。
        /// @param[in] hi 目的変数出力区間の有限上端（lo より大きい必要がある）。
        /// @return 成功時は検証済みの MinMaxTarget、不正な境界時は GprErrorCode::InvalidConfig。
        /// @retval GprErrorCode::InvalidConfig lo または hi が非有限、あるいは hi <= lo の場合。
        [[nodiscard]] static std::expected<MinMaxTarget, GprError> create(double lo, double hi);

        /// @brief 出力区間 [lo, hi] を返す。
        /// @details デフォルト構築時は {0.0, 1.0} となる。
        /// @return ペア {range_lo, range_hi}。
        [[nodiscard]] std::pair<double, double> feature_range() const noexcept { return {range_lo_, range_hi_}; }

        /// @brief 学習時の最小値・最大値を推定し、型付きの学習済み変換を返す。
        /// @details 全学習用目的変数の極値を走査する前に y を検証する。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時は FittedMinMaxTarget、不正な学習用目的変数時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<FittedMinMaxTarget, GprError> fit_typed(std::span<const double> y) const;

        /// @brief 学習時の最小値・最大値を推定し、ボックス化された学習済み変換を返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedTargetTransform> にボックス化する。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時はボックス化された FittedMinMaxTarget、不正な学習用目的変数時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedTargetTransform>, GprError> fit(
            std::span<const double> y
        ) const override;

        /// @brief この未学習目的変数最小最大変換の多態的ディープコピーを返す。
        /// @details feature_range() を保持した新たな MinMaxTarget を確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedTargetTransform> clone() const override;

        /// @brief 2 つの MinMaxTarget インスタンスの値等価性を比較する。
        /// @details 設定された range_lo および range_hi の端点を比較する。
        /// @param[in] other 比較対象の MinMaxTarget インスタンス。
        /// @return 両インスタンスが同一の feature_range を共有する場合は true。
        [[nodiscard]] bool operator==(const MinMaxTarget& other) const noexcept = default;

    private:
        /// @brief 検証済み区間端点 [lo, hi] を格納する非公開コンストラクタ。
        /// @details validate_feature_range 成功後に MinMaxTarget::create からのみ呼び出される。
        /// @param[in] lo 検証済みの下界。
        /// @param[in] hi 検証済みの上界。
        MinMaxTarget(double lo, double hi) noexcept : range_lo_(lo), range_hi_(hi) {}

        /// @brief 目的変数出力区間の下端。
        double range_lo_ = 0.0;
        /// @brief 目的変数出力区間の上端。
        double range_hi_ = 1.0;
    };

}  // namespace cxxgpr::transform
