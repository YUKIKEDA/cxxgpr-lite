// SPDX-License-Identifier: Apache-2.0
/// @file factor_validation.hpp
/// @brief コレスキー因子が検証済みかどうかを示す因子来歴タグ。
#pragma once

/// @brief 内部実装名前空間 `cxxgpr::linalg::detail`。
namespace cxxgpr::linalg::detail
{
    /// @brief 因子に公開入力チェックが必要かどうかを決定する。
    enum class FactorValidation
    {
        /// @brief 呼び出し元提供の格納データを検証する。
        Check,
        /// @brief 不変モデルが正の対角を持つ有限な因子を所有している。
        AlreadyValidated
    };
}  // namespace cxxgpr::linalg::detail
