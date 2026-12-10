// SPDX-License-Identifier: Apache-2.0
/// @file span_shape_contract.hpp
/// @brief 生の列優先スパンと次元を受け取る公開オーバーロード向けの共通負の対照テスト。
/// @details スパンが n_rows * n_cols と食い違うあらゆるケースで 1 つのオーバーロードを実行し返却エラーコードを
/// 検査することで、各オーバーロードが同じ形状契約と検証順序を守ることを保証する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <vector>

/// @brief スパンオーバーロードの負の対照テストで共有されるテスト支援ユーティリティ。
namespace cxxgpr::test_support
{

    /// @brief expected 結果をエラーコードへ縮約し、成功時は nullopt を返す。
    /// @tparam T 結果の成功値型。
    /// @param[in] result テスト対象オーバーロードが返した結果。
    /// @return 失敗結果のエラーコード、または呼び出し成功時は std::nullopt。
    template <typename T>
    [[nodiscard]] std::optional<GprErrorCode> error_code_of(const std::expected<T, GprError>& result)
    {
        if (result.has_value())
        {
            return std::nullopt;
        }
        return result.error().code();
    }

    /// @brief 1 つのスパンオーバーロードを形状契約 EmptyInput -> SizeOverflow -> LengthMismatch に対して検証する。
    /// @details 短いスパン、長いスパン、次元積のオーバーフロー、ヌルポインタの空スパン、非ヌルポインタかつ非ゼロ次元の
    /// 空スパン、ゼロ次元を持つ非空スパン、さらに 2 つの違反が同時に成立する入力を網羅する。非ヌル空スパンは
    /// ヒープブロック末尾の 1 つ先を指すため、参照外しする実装は AddressSanitizer で捕捉される。
    /// 有効な形状は拒否呼び出しの前後で成功しなければならない。
    ///
    /// @tparam Call 呼び出し可能型 (std::span<const double>, std::size_t, std::size_t) -> std::optional<GprErrorCode>。
    /// @param[in] call テスト対象オーバーロードを呼び出し error_code_of() で結果を縮約するアダプタ。
    /// @param[in] valid オーバーロードが受理する、ちょうど n_rows * n_cols 個の有限値からなる列優先データ。
    /// @param[in] n_rows valid に一致する行数（1 以上）。
    /// @param[in] n_cols valid に一致する列数（1 以上）。
    template <typename Call>
    void expect_span_shape_contract(
        const Call& call, std::span<const double> valid, std::size_t n_rows, std::size_t n_cols
    )
    {
        using Code = std::optional<GprErrorCode>;
        constexpr std::size_t huge = std::numeric_limits<std::size_t>::max();
        ASSERT_EQ(valid.size(), n_rows * n_cols);
        ASSERT_GE(valid.size(), 2U);

        std::vector<double> padded(valid.begin(), valid.end());
        padded.push_back(valid.front());
        const std::span<const double> too_long(padded);
        const std::span<const double> too_short = valid.first(valid.size() - 1U);
        // ぴったり確保したヒープブロック末尾の 1 つ先を指す非ヌルポインタ、サイズ 0。
        const std::vector<double> block(valid.begin(), valid.end());
        const std::span<const double> empty_non_null = std::span<const double>(block).last(0U);
        ASSERT_NE(empty_non_null.data(), nullptr);
        const std::span<const double> empty_null;

        EXPECT_EQ(call(valid, n_rows, n_cols), Code{}) << "valid shape before the rejected calls";

        EXPECT_EQ(call(too_short, n_rows, n_cols), Code{GprErrorCode::LengthMismatch}) << "short span";
        EXPECT_EQ(call(too_long, n_rows, n_cols), Code{GprErrorCode::LengthMismatch}) << "long span";
        EXPECT_EQ(call(valid, huge, 2U), Code{GprErrorCode::SizeOverflow}) << "overflowing n_rows * n_cols";
        EXPECT_EQ(call(valid, 2U, huge), Code{GprErrorCode::SizeOverflow}) << "overflowing n_rows * n_cols";
        EXPECT_EQ(call(empty_null, n_rows, n_cols), Code{GprErrorCode::EmptyInput}) << "empty span, null pointer";
        EXPECT_EQ(call(empty_non_null, n_rows, n_cols), Code{GprErrorCode::EmptyInput})
            << "empty span, non-null pointer, non-zero dimensions";
        EXPECT_EQ(call(valid, 0U, n_cols), Code{GprErrorCode::EmptyInput}) << "non-empty span, zero n_rows";
        EXPECT_EQ(call(valid, n_rows, 0U), Code{GprErrorCode::EmptyInput}) << "non-empty span, zero n_cols";

        // 2 つの違反が同時に存在する場合、検証順序で先にある方が報告される。
        EXPECT_EQ(call(empty_non_null, huge, 2U), Code{GprErrorCode::EmptyInput}) << "empty before overflow";
        EXPECT_EQ(call(valid, 0U, huge), Code{GprErrorCode::EmptyInput}) << "zero dimension before overflow";
        EXPECT_EQ(call(too_short, huge, 2U), Code{GprErrorCode::SizeOverflow}) << "overflow before length mismatch";

        EXPECT_EQ(call(valid, n_rows, n_cols), Code{}) << "valid shape after the rejected calls";
    }

}  // namespace cxxgpr::test_support
