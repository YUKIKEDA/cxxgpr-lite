// SPDX-License-Identifier: Apache-2.0
/// @file input.hpp
/// @brief 入力特徴量変換インターフェースおよび組み込み前処理写像。
/// @details FittedInputTransform と UnfittedInputTransform の基底クラス、および密にパックされた列優先特徴量行列上で
/// 動作する恒等・列単位標準化・列単位最小最大スケーリング変換を
/// 定義する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// @brief 特徴量および目的変数の前処理変換と合成可能パイプライン。
namespace cxxgpr::transform
{

    /// @brief 学習済み入力特徴量変換の基底インターフェース。
    /// @details 実装は列優先特徴量行列を順方向にモデル座標へ、逆方向にユーザー特徴量座標へ写像し、
    /// インプレース実行およびゼロアロケーションのアウトオブプレース実行の両方をサポートする。
    class FittedInputTransform
    {
    public:
        /// @brief 基底ポインタ経由の多態的破棄を可能にする仮想デストラクタ。
        /// @details 派生した学習済み入力変換が所有パラメータバッファを安全に解放することを保証する。
        virtual ~FittedInputTransform() = default;

        /// @brief 学習済み変換を列優先特徴量行列へインプレース適用する。
        /// @details 入力行列 x は col * n_rows + row として列優先でパックされる。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数（正である必要がある）。
        /// @param[in] n_cols 特徴量列数（該当する場合は学習済み次元数と一致する必要がある）。
        /// @return 成功時は空の expected、不正な次元・パッキング・値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols が学習済み列数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const = 0;

        /// @brief 学習済み変換を事前確保済み出力バッファへアウトオブプレース適用する。
        /// @details デフォルト実装はパッキングと有限性を検証し、非エイリアス時に x を out へコピーして
        /// apply(out, n_rows, n_cols) に委譲する。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数（正である必要がある）。
        /// @param[in] n_cols 特徴量列数。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な次元・バッファサイズ・値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols が学習済み列数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const;

        /// @brief 変換済み特徴量を元の座標へインプレースで戻す。
        /// @details 列優先ストレージ上で apply() の解析的逆変換を適用する。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数（正である必要がある）。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、不正な次元・パッキング・値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols が学習済み列数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const = 0;

        /// @brief 変換済み特徴量を元の座標へ戻し事前確保済みバッファへ書き込む。
        /// @details デフォルト実装は入力を検証し、非エイリアス時に x を out へコピーして
        /// inverse_apply(out, n_rows, n_cols) に委譲する。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数（正である必要がある）。
        /// @param[in] n_cols 特徴量列数。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な次元・バッファサイズ・値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols が学習済み列数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<void, GprError> inverse_apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const;

        /// @brief この学習済み変換の多態的ディープコピーを返す。
        /// @details パイプライン、列単位コンテナ、または学習済みモデルのコピー時に使用される。
        /// @return *this のディープコピーを所有する新規確保された unique_ptr。
        [[nodiscard]] virtual std::unique_ptr<FittedInputTransform> clone() const = 0;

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

    /// @brief 未学習入力特徴量変換の基底インターフェース。
    /// @details 未学習仕様を変更せずに、列優先の学習特徴量から変換パラメータを
    /// 学習する。
    class UnfittedInputTransform
    {
    public:
        /// @brief 基底ポインタ経由の多態的破棄を可能にする仮想デストラクタ。
        /// @details 派生した未学習変換が所有設定を安全に解放することを保証する。
        virtual ~UnfittedInputTransform() = default;

        /// @brief 列優先の学習特徴量から変換パラメータを推定する。
        /// @details 入力パッキングと有限性を検証した後、ボックス化された FittedInputTransform を生成する。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時はボックス化された学習済み変換、不正な学習データまたは設定時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] virtual std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const = 0;

        /// @brief この未学習変換の多態的ディープコピーを返す。
        /// @details モデル仕様、パイプライン、または列単位コンテナのコピー時に使用される。
        /// @return *this のディープコピーを所有する新規確保された unique_ptr。
        [[nodiscard]] virtual std::unique_ptr<UnfittedInputTransform> clone() const = 0;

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

    /// @brief 特徴量を変更しない学習済み恒等入力変換。
    /// @details エラーセマンティクスが有効な変換と一致するよう、すべての呼び出しで行列のパッキング・境界・有限性は
    /// 検証する。
    class FittedIdentityInput final : public FittedInputTransform
    {
    public:
        /// @brief x を変更せずにパッキングと有限性を検証する。
        /// @details x の値を一切変更せずに標準的な行列検証を実行する。
        /// @param[in,out] x インプレースで検証される可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、不正な次元・パッキング・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief パッキングと有限性を検証し、x を out へコピーする。
        /// @details out が x と直接エイリアスしている場合はコピーを回避する。
        /// @param[in] x 読み取り専用の列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な次元・バッファサイズ・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief x を変更せずにパッキングと有限性を検証する。
        /// @details 恒等変換は自己逆写像であるため apply() に直接委譲する。
        /// @param[in,out] x インプレースで検証される可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、不正な次元・パッキング・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief パッキングと有限性を検証し、x を out へコピーする。
        /// @details 恒等変換は自己逆写像であるため apply_into() に直接委譲する。
        /// @param[in] x 読み取り専用の列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な次元・バッファサイズ・非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief この学習済み恒等変換の多態的ディープコピーを返す。
        /// @details 新たな FittedIdentityInput インスタンスを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedInputTransform> clone() const override;

        /// @brief 2 つの FittedIdentityInput インスタンスの等価性を比較する。
        /// @details FittedIdentityInput は状態を持たないため常に true を返す。
        /// @param[in] other 比較対象の FittedIdentityInput インスタンス。
        /// @return 任意の 2 つの FittedIdentityInput インスタンスに対して true。
        [[nodiscard]] bool operator==(const FittedIdentityInput& other) const noexcept = default;
    };

    /// @brief 未学習の恒等入力変換（デフォルト）。
    /// @details 学習行列を検証した後、FittedIdentityInput を生成する。
    class IdentityInput final : public UnfittedInputTransform
    {
    public:
        /// @brief パッキングと有限性を検証し、型付きの学習済み恒等変換を返す。
        /// @details 列ごとの統計量は計算しない。
        /// @param[in] x 読み取り専用の列優先学習特徴量バッファ。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は FittedIdentityInput、不正な学習行列時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<FittedIdentityInput, GprError> fit_typed(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const;

        /// @brief パッキングと有限性を検証し、ボックス化された学習済み恒等変換を返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedInputTransform> にボックス化する。
        /// @param[in] x 読み取り専用の列優先学習特徴量バッファ。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時はボックス化された FittedIdentityInput、不正な学習行列時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief この未学習恒等変換の多態的ディープコピーを返す。
        /// @details 新たな IdentityInput インスタンスを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedInputTransform> clone() const override;

        /// @brief 2 つの IdentityInput インスタンスの等価性を比較する。
        /// @details IdentityInput は状態を持たないため常に true を返す。
        /// @param[in] other 比較対象の IdentityInput インスタンス。
        /// @return 任意の 2 つの IdentityInput インスタンスに対して true。
        [[nodiscard]] bool operator==(const IdentityInput& other) const noexcept = default;
    };

    /// @brief 学習平均および母標準偏差を保持する学習済み列単位標準化変換。
    /// @details 特徴量列ごとに z = (x - mean) / std を適用し、x = z * std + mean で逆変換する。
    class FittedStandardizeInput final : public FittedInputTransform
    {
    public:
        /// @brief 検証済みの列別平均および正の標準偏差から FittedStandardizeInput を構築する。
        /// @details 非空性、ベクタ長の一致、有限性、および厳密に正のスケールを強制する。
        /// @param[in] mean 列別の平均オフセット。
        /// @param[in] std 列別の正のスケール係数（通常は母標準偏差、定数列の場合は
        /// 1.0）。
        /// @return 成功時は検証済みの FittedStandardizeInput、不正なパラメータ時は GprError。
        /// @retval GprErrorCode::EmptyInput mean または std が空の場合。
        /// @retval GprErrorCode::LengthMismatch std.size() != mean.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput mean または std のいずれかの要素が非有限の場合。
        /// @retval GprErrorCode::InvalidHyperparameter std のいずれかの要素が <= 0 の場合。
        [[nodiscard]] static std::expected<FittedStandardizeInput, GprError> from_parts(
            std::vector<double> mean, std::vector<double> std
        );

        /// @brief 列別の学習平均を返す。
        /// @details 長さは学習済みの特徴量列数と等しい。
        /// @return 列別平均オフセットの読み取り専用スパン。
        [[nodiscard]] std::span<const double> mean() const noexcept { return mean_; }

        /// @brief 列別の学習スケール（母標準偏差、定数列の場合は 1.0）を返す。
        /// @details すべての要素が有限かつ厳密に正である。
        /// @return 列別スケール除数の読み取り専用スパン。
        [[nodiscard]] std::span<const double> std() const noexcept { return std_; }

        /// @brief 特徴量をインプレースで標準化する: (x - mean) / std。
        /// @details 長さ n_rows の各列スライスに対して独立に動作する。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（mean().size() と一致する必要がある）。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 特徴量を標準化して out へ書き込む: (x - mean) / std。
        /// @details ヒープ確保なしで直接 out へ書き込む。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（mean().size() と一致する必要がある）。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief 元の特徴量座標をインプレースで復元する: x * std + mean。
        /// @details 列ごとにインプレースで apply() を逆変換する。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先標準化済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（mean().size() と一致する必要がある）。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 元の特徴量座標を復元して out へ書き込む: x * std + mean。
        /// @details ヒープ確保なしで元の座標を直接 out へ書き込む。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先標準化済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（mean().size() と一致する必要がある）。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief この学習済み標準化変換の多態的ディープコピーを返す。
        /// @details 列別の平均およびスケールベクタを保存したコピーを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedInputTransform> clone() const override;

        /// @brief 2 つの FittedStandardizeInput インスタンスの値等価性を比較する。
        /// @details 列別の mean および std ベクタを要素ごとに比較する。
        /// @param[in] other 比較対象の FittedStandardizeInput インスタンス。
        /// @return 両インスタンスが同一の mean および std ベクタを保持している場合は true。
        [[nodiscard]] bool operator==(const FittedStandardizeInput& other) const noexcept = default;

    private:
        /// @brief 事前検証済みの列別平均およびスケールを受け取る非公開コンストラクタ。
        /// @details 検証成功後に FittedStandardizeInput::from_parts からのみ呼び出される。
        /// @param[in] mean 検証済みの有限列別平均ベクタ。
        /// @param[in] std 検証済みの正の有限列別スケールベクタ。
        FittedStandardizeInput(std::vector<double> mean, std::vector<double> std) noexcept :
            mean_(std::move(mean)),
            std_(std::move(std))
        {
        }

        /// @brief 順方向標準化時に減算される列別学習平均。
        std::vector<double> mean_;
        /// @brief 列別の正の学習スケール係数（母標準偏差、または定数列の場合は 1.0）。
        std::vector<double> std_;
    };

    /// @brief 未学習の列単位中心化・スケーリング変換。
    /// @details 各列の経験平均および母標準偏差（定数の場合は 1.0 へフォールバック）を
    /// 計算する。
    class StandardizeInput final : public UnfittedInputTransform
    {
    public:
        /// @brief 列別の平均および母標準偏差（定数列の場合は 1.0）を推定する。
        /// @details 母標準偏差正規化（偏差二乗和を n_rows で除算）を用いて統計量を計算する。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は FittedStandardizeInput、不正な学習入力時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<FittedStandardizeInput, GprError> fit_typed(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const;

        /// @brief 列別の平均および母標準偏差を推定し、ボックス化された学習済み変換を返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedInputTransform> でラップする。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時はボックス化された FittedStandardizeInput、不正な学習入力時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief この未学習標準化変換の多態的ディープコピーを返す。
        /// @details 新たな StandardizeInput インスタンスを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedInputTransform> clone() const override;

        /// @brief 2 つの StandardizeInput インスタンスの等価性を比較する。
        /// @details StandardizeInput は設定状態を持たないため常に true を返す。
        /// @param[in] other 比較対象の StandardizeInput インスタンス。
        /// @return 任意の 2 つの StandardizeInput インスタンスに対して true。
        [[nodiscard]] bool operator==(const StandardizeInput& other) const noexcept = default;
    };

    /// @brief 閉区間へ写像する学習済み列単位最小最大変換。
    /// @details ゼロ除算を避けるため幅 0 の定数列を単位幅 1.0 として扱い、[data_min, data_max] を
    /// [range_lo, range_hi] へアフィン写像する。
    class FittedMinMaxInput final : public FittedInputTransform
    {
    public:
        /// @brief 検証済み極値および有限区間 [range_lo, range_hi] から FittedMinMaxInput を構築する。
        /// @details 非空性、ベクタ長の一致、有限性、range_lo < range_hi、およびすべての列での
        /// data_min[c] <= data_max[c] を強制する。
        /// @param[in] data_min 列別の学習最小値。
        /// @param[in] data_max 列別の学習最大値。
        /// @param[in] range_lo 出力区間の有限下端。
        /// @param[in] range_hi 出力区間の有限上端（range_lo より大きい必要がある）。
        /// @return 成功時は検証済みの FittedMinMaxInput、不正な極値または区間時は GprError。
        /// @retval GprErrorCode::EmptyInput data_min または data_max が空の場合。
        /// @retval GprErrorCode::LengthMismatch data_max.size() != data_min.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput data_min または data_max のいずれかの要素が非有限の場合。
        /// @retval GprErrorCode::InvalidConfig range_lo または range_hi が非有限、あるいは range_hi <= range_lo
        /// の場合。
        /// @retval GprErrorCode::InvalidHyperparameter いずれかの列 c で data_min[c] > data_max[c] の場合。
        [[nodiscard]] static std::expected<FittedMinMaxInput, GprError> from_parts(
            std::vector<double> data_min, std::vector<double> data_max, double range_lo, double range_hi
        );

        /// @brief 出力区間 [lo, hi] を返す。
        /// @details MinMaxInput::create で構築時に設定されるか、デフォルトの [0.0, 1.0] となる。
        /// @return ペア {range_lo, range_hi}。
        [[nodiscard]] std::pair<double, double> feature_range() const noexcept { return {range_lo_, range_hi_}; }

        /// @brief 列別の学習最小値を返す。
        /// @details 長さは学習済みの特徴量列数と等しい。
        /// @return 列別学習最小値の読み取り専用スパン。
        [[nodiscard]] std::span<const double> min() const noexcept { return data_min_; }

        /// @brief 列別の学習最大値を返す。
        /// @details 長さは学習済みの特徴量列数と等しい。
        /// @return 列別学習最大値の読み取り専用スパン。
        [[nodiscard]] std::span<const double> max() const noexcept { return data_max_; }

        /// @brief 特徴量を [range_lo, range_hi] へインプレースでスケーリングする。
        /// @details 列ごとに range_lo + (range_hi - range_lo) * (x - data_min) / safe_span(data_max, data_min) を
        /// 適用する。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（min().size() と一致する必要がある）。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 特徴量を [range_lo, range_hi] へスケーリングして out へ書き込む。
        /// @details ヒープ確保なしでスケーリング済み特徴量を直接 out へ書き込む。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（min().size() と一致する必要がある）。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief 元の特徴量座標をインプレースで復元する。
        /// @details 列ごとに data_min + safe_span(data_max, data_min) * (x - range_lo) / (range_hi - range_lo) を
        /// 適用する。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先スケーリング済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（min().size() と一致する必要がある）。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 元の特徴量座標を復元して out へ書き込む。
        /// @details ヒープ確保なしで元スケールの特徴量値を直接 out へ書き込む。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先スケーリング済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（min().size() と一致する必要がある）。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief この学習済み最小最大変換の多態的ディープコピーを返す。
        /// @details 極値および出力区間境界を保存したコピーを確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedInputTransform> clone() const override;

        /// @brief 2 つの FittedMinMaxInput インスタンスの値等価性を比較する。
        /// @details 極値ベクタおよび出力区間境界を比較する。
        /// @param[in] other 比較対象の FittedMinMaxInput インスタンス。
        /// @return 両インスタンスが同一の極値および出力区間を保持している場合は true。
        [[nodiscard]] bool operator==(const FittedMinMaxInput& other) const noexcept = default;

    private:
        /// @brief 事前検証済みの極値および出力区間境界を受け取る非公開コンストラクタ。
        /// @details 検証成功後に FittedMinMaxInput::from_parts からのみ呼び出される。
        /// @param[in] data_min 検証済みの列別最小値。
        /// @param[in] data_max 検証済みの列別最大値。
        /// @param[in] range_lo 検証済みの出力区間下界。
        /// @param[in] range_hi 検証済みの出力区間上界。
        FittedMinMaxInput(
            std::vector<double> data_min, std::vector<double> data_max, double range_lo, double range_hi
        ) noexcept :
            data_min_(std::move(data_min)),
            data_max_(std::move(data_max)),
            range_lo_(range_lo),
            range_hi_(range_hi)
        {
        }

        /// @brief 学習中に観測された列別学習最小値。
        std::vector<double> data_min_;
        /// @brief 学習中に観測された列別学習最大値。
        std::vector<double> data_max_;
        /// @brief 出力区間の下端。
        double range_lo_ = 0.0;
        /// @brief 出力区間の上端。
        double range_hi_ = 1.0;
    };

    /// @brief [0, 1] または検証済み [lo, hi] 区間へ写像する未学習の列単位最小最大変換。
    /// @details fit() 時に列別の経験的極値を記録し、設定された出力範囲を保持する。
    class MinMaxInput final : public UnfittedInputTransform
    {
    public:
        /// @brief デフォルト区間 [0, 1] へ写像する MinMaxInput を構築する。
        /// @details range_lo_ = 0.0、range_hi_ = 1.0 を設定する。
        MinMaxInput() noexcept = default;

        /// @brief [lo, hi] へ写像する MinMaxInput を生成する（非有限境界や hi <= lo は拒否する）。
        /// @details 変換設定を構築する前に出力区間境界を検証する。
        /// @param[in] lo 出力区間の有限下端。
        /// @param[in] hi 出力区間の有限上端（lo より大きい必要がある）。
        /// @return 成功時は検証済みの MinMaxInput、不正な境界時は GprErrorCode::InvalidConfig。
        /// @retval GprErrorCode::InvalidConfig lo または hi が非有限、あるいは hi <= lo の場合。
        [[nodiscard]] static std::expected<MinMaxInput, GprError> create(double lo, double hi);

        /// @brief 出力区間 [lo, hi] を返す。
        /// @details デフォルト構築時は {0.0, 1.0} となる。
        /// @return ペア {range_lo, range_hi}。
        [[nodiscard]] std::pair<double, double> feature_range() const noexcept { return {range_lo_, range_hi_}; }

        /// @brief 列別の最小値・最大値を推定し、型付きの学習済み変換を返す。
        /// @details 全 n_rows 要素にわたる列単位極値を計算する前に x を検証する。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は FittedMinMaxInput、不正な学習入力時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<FittedMinMaxInput, GprError> fit_typed(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const;

        /// @brief 列別の最小値・最大値を推定し、ボックス化された学習済み変換を返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedInputTransform> にボックス化する。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時はボックス化された FittedMinMaxInput、不正な学習入力時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief この未学習最小最大変換の多態的ディープコピーを返す。
        /// @details feature_range() を保持した新たな MinMaxInput を確保する。
        /// @return *this のコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedInputTransform> clone() const override;

        /// @brief 2 つの MinMaxInput インスタンスの値等価性を比較する。
        /// @details 設定された range_lo および range_hi の端点を比較する。
        /// @param[in] other 比較対象の MinMaxInput インスタンス。
        /// @return 両インスタンスが同一の feature_range を共有する場合は true。
        [[nodiscard]] bool operator==(const MinMaxInput& other) const noexcept = default;

    private:
        /// @brief 検証済み区間端点 [lo, hi] を格納する非公開コンストラクタ。
        /// @details validate_feature_range 成功後に MinMaxInput::create からのみ呼び出される。
        /// @param[in] lo 検証済みの下界。
        /// @param[in] hi 検証済みの上界。
        MinMaxInput(double lo, double hi) noexcept : range_lo_(lo), range_hi_(hi) {}

        /// @brief 特徴量出力区間の下端。
        double range_lo_ = 0.0;
        /// @brief 特徴量出力区間の上端。
        double range_hi_ = 1.0;
    };

}  // namespace cxxgpr::transform
