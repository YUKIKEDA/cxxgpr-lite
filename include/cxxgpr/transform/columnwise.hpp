// SPDX-License-Identifier: Apache-2.0
/// @file columnwise.hpp
/// @brief 列単位の異種入力特徴量変換アダプタ。
/// @details 列優先特徴量行列の各列に対して個別の FittedInputTransform / UnfittedInputTransform インスタンスを
/// 独立して割り当て・適用するための ColumnwiseInput および FittedColumnwiseInput を定義する。

#pragma once

#include "cxxgpr/transform/input.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <vector>

/// @brief 特徴量および目的変数の前処理変換と合成可能パイプライン。
namespace cxxgpr::transform
{

    /// @brief 各特徴量列に独立した写像を適用する学習済み列単位入力特徴量変換。
    /// @details 連続した各列スライス（長さ n_rows）を n_rows x 1 部分行列として
    /// 対応する maps_ の要素へディスパッチする。
    class FittedColumnwiseInput final : public FittedInputTransform
    {
    public:
        /// @brief 空の学習済み列単位変換を構築する。
        /// @details 要素が設定または代入で置換されるまで列写像を 0 個保持する。
        FittedColumnwiseInput() noexcept = default;

        /// @brief 特徴量ごとの学習済み写像から学習済み列単位変換を構築する。
        /// @details 渡された列単位変換ポインタの所有権を取得する。
        /// @param[in] maps 学習済み列単位入力変換の順序付きベクタ。
        explicit FittedColumnwiseInput(std::vector<std::unique_ptr<FittedInputTransform>> maps) noexcept;

        /// @brief 学習済み列単位変換をディープコピーする。
        /// @details 非 null の各列写像を新たに所有するベクタへクローンする。
        /// @param[in] other コピー元の FittedColumnwiseInput。
        FittedColumnwiseInput(const FittedColumnwiseInput& other);

        /// @brief 学習済み列単位変換をディープコピー代入する。
        /// @details 自己代入を防御しつつ、所有する列写像を other の写像のディープクローンで置換する。
        /// @param[in] other コピー元の FittedColumnwiseInput。
        /// @return *this への参照。
        FittedColumnwiseInput& operator=(const FittedColumnwiseInput& other);

        /// @brief 学習済み列単位変換をムーブ構築する。
        /// @details クローンを行わずに基盤となる列写像ベクタの所有権を移転する。
        FittedColumnwiseInput(FittedColumnwiseInput&&) noexcept = default;

        /// @brief 学習済み列単位変換をムーブ代入する。
        /// @details クローンを行わずに基盤となる列写像ベクタの所有権を移転する。
        /// @return *this への参照。
        FittedColumnwiseInput& operator=(FittedColumnwiseInput&&) noexcept = default;

        /// @brief 学習済み列単位変換と所有する列単位写像を破棄する。
        /// @details FittedInputTransform の仮想デストラクタをオーバーライドする。
        ~FittedColumnwiseInput() override = default;

        /// @brief 列単位写像の個数を返す。
        /// @details apply()、apply_into()、inverse_apply()、および inverse_apply_into() に渡す n_cols
        /// と一致する必要がある。
        /// @return 設定された特徴量列写像の個数。
        [[nodiscard]] std::size_t size() const noexcept { return maps_.size(); }

        /// @brief 列写像が 1 つも設定されていない場合に true を返す。
        /// @details size() == 0 と等価。
        /// @return 列写像が 0 個の場合は true。
        [[nodiscard]] bool empty() const noexcept { return maps_.empty(); }

        /// @brief 学習済み列単位写像への読み取り専用ビューを返す。
        /// @details 列順 [0, size()) を保持する。
        /// @return 列単位の学習済み変換への unique_ptr の読み取り専用スパン。
        [[nodiscard]] std::span<const std::unique_ptr<FittedInputTransform>> maps() const noexcept { return maps_; }

        /// @brief 各列の学習済み写像を対応する列へインプレースで適用する。
        /// @details 行列の次元を size() と照合して検証し、連続した各列スライスに対して maps_[col]->apply を
        /// 呼び出す。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（size() と等しい必要がある）。
        /// @return 成功時は空の expected、検証失敗または null 写像エントリ検出時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリが null の場合。
        [[nodiscard]] std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 各列の学習済み写像をメモリ確保なしで x から out へ適用する。
        /// @details 入出力サイズを size() と照合して検証し、列スライスごとに maps_[col]->apply_into を呼び出す。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（size() と等しい必要がある）。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗または null 写像エントリ検出時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリが null の場合。
        [[nodiscard]] std::expected<void, GprError> apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief 各列の学習済み写像の逆変換を対応する列へインプレースで適用する。
        /// @details 行列の次元を size() と照合して検証し、列スライスごとに maps_[col]->inverse_apply を呼び出す。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先変換済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（size() と等しい必要がある）。
        /// @return 成功時は空の expected、検証失敗または null 写像エントリ検出時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 各列の学習済み写像の逆変換をメモリ確保なしで x から out へ適用する。
        /// @details 入出力サイズを size() と照合して検証し、列スライスごとに maps_[col]->inverse_apply_into を
        /// 呼び出す。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先変換済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数（size() と等しい必要がある）。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗または null 写像エントリ検出時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief この学習済み列単位変換の多態的ディープコピーを返す。
        /// @details すべての列単位学習済み変換をクローンする。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedInputTransform> clone() const override;

    private:
        /// @brief 各入力特徴量列に 1 つずつ対応する学習済み変換の順序付きリスト。
        std::vector<std::unique_ptr<FittedInputTransform>> maps_;
    };

    /// @brief 各特徴量列に 1 つの写像を割り当てる未学習の列単位入力特徴量変換。
    /// @details フルーエントな then() ビルダーメソッドにより異種列単位前処理仕様を合成できる。
    class ColumnwiseInput final : public UnfittedInputTransform
    {
    public:
        /// @brief 空の列単位変換仕様を構築する。
        /// @details 学習前に、学習データの n_cols と一致する個数の写像を追加する必要がある。
        ColumnwiseInput() noexcept = default;

        /// @brief 特徴量ごとの未学習写像から列単位変換を構築する。
        /// @details 渡された未学習列写像ベクタの所有権を取得する。
        /// @param[in] maps 未学習の列単位入力変換の順序付きベクタ。
        explicit ColumnwiseInput(std::vector<std::unique_ptr<UnfittedInputTransform>> maps) noexcept;

        /// @brief 未学習の列単位変換をディープコピーする。
        /// @details 非 null の各未学習列写像を新たに所有するベクタへクローンする。
        /// @param[in] other コピー元の ColumnwiseInput。
        ColumnwiseInput(const ColumnwiseInput& other);

        /// @brief 未学習の列単位変換をディープコピー代入する。
        /// @details 自己代入を防御しつつ、所有する列写像を other の写像のディープクローンで置換する。
        /// @param[in] other コピー元の ColumnwiseInput。
        /// @return *this への参照。
        ColumnwiseInput& operator=(const ColumnwiseInput& other);

        /// @brief 未学習の列単位変換をムーブ構築する。
        /// @details クローンを行わずに基盤となる列写像ベクタの所有権を移転する。
        ColumnwiseInput(ColumnwiseInput&&) noexcept = default;

        /// @brief 未学習の列単位変換をムーブ代入する。
        /// @details クローンを行わずに基盤となる列写像ベクタの所有権を移転する。
        /// @return *this への参照。
        ColumnwiseInput& operator=(ColumnwiseInput&&) noexcept = default;

        /// @brief 未学習の列単位変換と所有する列単位仕様を破棄する。
        /// @details UnfittedInputTransform の仮想デストラクタをオーバーライドする。
        ~ColumnwiseInput() override = default;

        /// @brief 次の特徴量列に対する写像をクローンして末尾に追加する。
        /// @details 名前付き ColumnwiseInput 変数上でのチェーン呼び出しに対応する左辺値オーバーロード。
        /// @param[in] map 次の特徴量列用にクローンして追加する未学習入力変換。
        /// @return *this への参照。
        ColumnwiseInput& then(const UnfittedInputTransform& map) &;

        /// @brief 右辺値に対して次の特徴量列の写像をクローンして末尾に追加する。
        /// @details フルーエントな構築式に対応する右辺値オーバーロード。
        /// @param[in] map 次の特徴量列用にクローンして追加する未学習入力変換。
        /// @return *this への右辺値参照。
        ColumnwiseInput&& then(const UnfittedInputTransform& map) &&;

        /// @brief 次の特徴量列に対する所有権付き写像を末尾に追加する。
        /// @details 空スロットを格納せず、null ポインタは無視する。
        /// @param[in] map 次の特徴量列用の所有権付き未学習入力変換。
        /// @return *this への参照。
        ColumnwiseInput& then(std::unique_ptr<UnfittedInputTransform> map) &;

        /// @brief 右辺値に対して次の特徴量列の所有権付き写像を末尾に追加する。
        /// @details 空スロットを格納せず、null ポインタは無視する。
        /// @param[in] map 次の特徴量列用の所有権付き未学習入力変換。
        /// @return *this への右辺値参照。
        ColumnwiseInput&& then(std::unique_ptr<UnfittedInputTransform> map) &&;

        /// @brief 設定されている列写像の個数を返す。
        /// @details 学習時の入力 n_cols はこの値と等しい必要がある。
        /// @return 設定された列単位写像の個数。
        [[nodiscard]] std::size_t size() const noexcept { return maps_.size(); }

        /// @brief 列写像が 1 つも設定されていない場合に true を返す。
        /// @details size() == 0 と等価。
        /// @return 列写像が 0 個の場合は true。
        [[nodiscard]] bool empty() const noexcept { return maps_.empty(); }

        /// @brief 未学習の列単位写像への読み取り専用ビューを返す。
        /// @details 列順 [0, size()) を保持する。
        /// @return 列単位の未学習変換への unique_ptr の読み取り専用スパン。
        [[nodiscard]] std::span<const std::unique_ptr<UnfittedInputTransform>> maps() const noexcept { return maps_; }

        /// @brief 各列の写像を x の対応列で独立して学習する（n_cols == size() が必要）。
        /// @details 行列のパッキングと列数を size() と照合して検証し、各列写像をその連続した
        /// n_rows x 1 スライスで学習する。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数（size() と等しい必要がある）。
        /// @return 成功時は FittedColumnwiseInput、検証失敗または null 写像エントリ検出時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリが null の場合。
        [[nodiscard]] std::expected<FittedColumnwiseInput, GprError> fit_typed(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const;

        /// @brief 各列の写像を独立して学習し、ボックス化された学習済み列単位変換を返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedInputTransform> にボックス化する。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数（size() と等しい必要がある）。
        /// @return 成功時はボックス化された FittedColumnwiseInput、検証失敗または null 写像エントリ検出時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリが null の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief この未学習列単位変換の多態的ディープコピーを返す。
        /// @details すべての列単位未学習変換仕様をクローンする。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedInputTransform> clone() const override;

    private:
        /// @brief 想定される各特徴量列に 1 つずつ対応する未学習変換の順序付きリスト。
        std::vector<std::unique_ptr<UnfittedInputTransform>> maps_;
    };

}  // namespace cxxgpr::transform
