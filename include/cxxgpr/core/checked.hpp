// SPDX-License-Identifier: Apache-2.0
/// @file checked.hpp
/// @brief オーバーフロー安全な算術演算および厳密な入力検証ヘルパ。
/// @details cxxgpr API 全体で使用される、チェック付きサイズ計算、有限値チェック、
/// 行列・ベクトル形状バリデータを提供する。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"

#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <string_view>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief 2 つの std::size_t を加算し、符号なしラップアラウンド時は SizeOverflow を返す。
    /// @details 加算前に a <= max - b を検証することで符号なし整数ラップアラウンドを防ぐ。
    /// @param[in] a 1 つ目の非負加数。
    /// @param[in] b 2 つ目の非負加数。
    /// @return 和 a + b。符号なしオーバーフロー時は GprError。
    /// @retval GprErrorCode::SizeOverflow a + b が std::numeric_limits<std::size_t>::max() を超える場合。
    [[nodiscard]] std::expected<std::size_t, GprError> checked_add(std::size_t a, std::size_t b) noexcept;

    /// @brief 2 つの std::size_t を乗算し、符号なしラップアラウンド時は SizeOverflow を返す。
    /// @details いずれかの因数が 0 なら即座に 0 を返し、そうでなければ a <= max / b を検証する。
    /// @param[in] a 1 つ目の非負因数。
    /// @param[in] b 2 つ目の非負因数。
    /// @return 積 a * b。符号なしオーバーフロー時は GprError。
    /// @retval GprErrorCode::SizeOverflow a * b が std::numeric_limits<std::size_t>::max() を超える場合。
    [[nodiscard]] std::expected<std::size_t, GprError> checked_mul(std::size_t a, std::size_t b) noexcept;

    /// @brief 空でない列優先行列の次元積 n_rows * n_cols を計算する。
    /// @details checked_mul() へ委譲する前に次元 0 を拒否する。
    /// @param[in] n_rows 行列の行数（1 以上）。
    /// @param[in] n_cols 行列の列数（1 以上）。
    /// @return 総要素数 n_rows * n_cols。空次元またはオーバーフロー時は GprError。
    /// @retval GprErrorCode::EmptyInput n_rows == 0 または n_cols == 0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
    [[nodiscard]] std::expected<std::size_t, GprError> column_major_len(
        std::size_t n_rows, std::size_t n_cols
    ) noexcept;

    /// @brief 偽の中間オーバーフローなしにパックド下三角長 n * (n + 1) / 2 を計算する。
    /// @details 乗算前に偶数の因数を 2 で割ることで、n * (n + 1) が早期にオーバーフローしないようにする。
    /// @param[in] n 行列次数（行数および列数）。
    /// @return パックド三角要素数。オーバーフロー時は GprError。
    /// @retval GprErrorCode::SizeOverflow n * (n + 1) / 2 が std::size_t をオーバーフローする場合。
    [[nodiscard]] std::expected<std::size_t, GprError> packed_len(std::size_t n) noexcept;

    /// @brief 空でない通常下三角 RFP 要素数 n * (n + 1) / 2 を計算する。
    /// @details packed_len() へオーバーフロー検証を委譲する前に n == 0 を EmptyInput で拒否する。
    /// @param[in] n 行列次数（1 以上）。
    /// @return 通常下三角 RFP 要素数。次数 0 またはオーバーフロー時は GprError。
    /// @retval GprErrorCode::EmptyInput n == 0 の場合。
    /// @retval GprErrorCode::SizeOverflow n * (n + 1) / 2 が std::size_t をオーバーフローする場合。
    [[nodiscard]] std::expected<std::size_t, GprError> checked_rfp_size(std::size_t n) noexcept;

    /// @brief チェック付き検証ルーチン用の内部実装ヘルパ。
    namespace detail
    {

        /// @brief require_count で actual != expected となった際の LengthMismatch エラーを整形する。
        /// @details 診断文字列の整形をアウトオブラインに保つため、インラインヘッダ検査から分離されている。
        /// @param[in] actual 観測された要素数。
        /// @param[in] expected 要求される要素数。
        /// @param[in] what 検査対象を表す人間可読なラベル。
        /// @return GprErrorCode::LengthMismatch を持つ GprError。
        [[nodiscard]] GprError make_count_mismatch_error(
            std::size_t actual, std::size_t expected, std::string_view what
        );

        /// @brief 生の列優先スパンの長さを次元に対して検証した後、MatrixRef としてラップする。
        /// @details スパンと両次元が空でないこと、n_rows * n_cols がオーバーフローしないこと、
        /// data.size() がその積と等しいことをこの順に検証する。3 つすべてを満たした後でのみビューを構築するため、
        /// 宣言された行列より短いスパン（非 null ポインタを持つ長さ 0 のスパンを含む）は
        /// 範囲外読み取りされずに拒否される。
        /// @param[in] data 連続な列優先行列データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @return 先頭次元 n_rows のビュー。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput data が空、または n_rows == 0 もしくは n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data.size() != n_rows * n_cols の場合。
        [[nodiscard]] std::expected<MatrixRef<double>, GprError> matrix_view_from_span(
            std::span<const double> data, std::size_t n_rows, std::size_t n_cols
        );

        /// @brief 形状検証後、生の単精度列優先スパンを MatrixRef<float> としてラップする。
        /// @details ポインタを束縛する前に EmptyInput -> SizeOverflow -> LengthMismatch の順で検証する。
        /// @param[in] data 連続な列優先行列データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @return 先頭次元 n_rows のビュー。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput data が空、または n_rows == 0 もしくは n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data.size() != n_rows * n_cols の場合。
        [[nodiscard]] std::expected<MatrixRef<float>, GprError> matrix_view_from_span(
            std::span<const float> data, std::size_t n_rows, std::size_t n_cols
        );

        /// @brief 空の目的変数ベクトルを先に拒否したうえで、生の列優先学習スパンを MatrixRef としてラップする。
        /// @details x のサイズエラーより先に空の y を報告することで、どちらかの引数が空であることを
        /// オーバーフローや長さ不一致より優先させ、その後に x へ matrix_view_from_span() を適用する。
        /// 空でない y の長さ検証は学習エントリポイントに委ねる。
        /// @param[in] x 連続な列優先の学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y 学習用目的変数ベクトル。
        /// @return 先頭次元 n_rows のビュー。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空、あるいは n_rows == 0 もしくは n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        [[nodiscard]] std::expected<MatrixRef<double>, GprError> training_view_from_span(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        );

        /// @brief 空の目的変数ベクトルを先に拒否したうえで、float 学習スパン（double 目的変数）をラップする。
        /// @param[in] x 連続な単精度列優先の学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y 学習用目的変数ベクトル。
        /// @return 先頭次元 n_rows のビュー。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空、あるいは n_rows == 0 もしくは n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        [[nodiscard]] std::expected<MatrixRef<float>, GprError> training_view_from_span(
            std::span<const float> x, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        );

        /// @brief 空の目的変数ベクトルを先に拒否したうえで、double 学習スパン（float 目的変数）をラップする。
        /// @param[in] x 連続な倍精度列優先の学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y 単精度の学習用目的変数ベクトル。
        /// @return 先頭次元 n_rows のビュー。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空、あるいは n_rows == 0 もしくは n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        [[nodiscard]] std::expected<MatrixRef<double>, GprError> training_view_from_span(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        );

        /// @brief 空の目的変数ベクトルを先に拒否したうえで、float 学習スパン（float 目的変数）をラップする。
        /// @param[in] x 連続な単精度列優先の学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y 単精度の学習用目的変数ベクトル。
        /// @return 先頭次元 n_rows のビュー。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空、あるいは n_rows == 0 もしくは n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        [[nodiscard]] std::expected<MatrixRef<float>, GprError> training_view_from_span(
            std::span<const float> x, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        );

    }  // namespace detail

    /// @brief 個数 0 を EmptyInput で拒否する。
    /// @details n > 0 であれば常に成功を返す。
    /// @param[in] n 検証する要素数または次元数。
    /// @return 成功時は空の expected、n == 0 の場合は GprError。
    /// @retval GprErrorCode::EmptyInput n == 0 の場合。
    [[nodiscard]] std::expected<void, GprError> require_nonempty(std::size_t n) noexcept;

    /// @brief actual と expected の一致を検証し、不一致の場合は LengthMismatch を返す。
    /// @details 一致時の高速パスをインラインで処理し、診断メッセージ整形は detail::make_count_mismatch_error()
    /// へ委譲する。
    /// @param[in] actual 観測された個数。
    /// @param[in] expected 要求される個数。
    /// @param[in] what 診断メッセージ用の人間可読なラベル。
    /// @return 個数が一致すれば空の expected、そうでなければ GprError。
    /// @retval GprErrorCode::LengthMismatch actual != expected の場合。
    [[nodiscard]] inline std::expected<void, GprError> require_count(
        std::size_t actual, std::size_t expected, std::string_view what
    )
    {
        // エラー文字列を構築せず一致時の高速パスを返す。
        if (actual == expected)
        {
            return {};
        }
        return std::unexpected(detail::make_count_mismatch_error(actual, expected, what));
    }

    /// @brief double スパン内の NaN または Inf 要素を NonFiniteInput で拒否する（非正規化数は許可）。
    /// @details std::isfinite を用いて全要素を検査する。空スパンは自明に成功する。
    /// @param[in] values 検査対象の倍精度スカラースパン。
    /// @return 全要素が有限なら空の expected、そうでなければ GprError。
    /// @retval GprErrorCode::NonFiniteInput いずれかの要素が NaN または +/-Inf の場合。
    [[nodiscard]] std::expected<void, GprError> require_finite(std::span<const double> values) noexcept;

    /// @brief float スパン内の NaN または Inf 要素を NonFiniteInput で拒否する（非正規化数は許可）。
    /// @details std::isfinite を用いて全要素を検査する。空スパンは自明に成功する。
    /// @param[in] values 検査対象の単精度スカラースパン。
    /// @return 全要素が有限なら空の expected、そうでなければ GprError。
    /// @retval GprErrorCode::NonFiniteInput いずれかの要素が NaN または +/-Inf の場合。
    [[nodiscard]] std::expected<void, GprError> require_finite(std::span<const float> values) noexcept;

}  // namespace cxxgpr
