// SPDX-License-Identifier: Apache-2.0
/// @file exp.cpp
/// @brief 連続カーネルスライスに対するSIMD有限性検証の翻訳単位サポート。

#include <cstddef>

#include "core/finite_simd.hpp"
#include "kernel/exp_simd.hpp"

namespace cxxgpr::detail
{

    /// @brief `ptr` から始まる `len` 個の `double` 要素がすべて有限値かを検証します。
    /// @param[in] ptr 連続入力バッファへのポインタ。
    /// @param[in] len 検証する `double` 要素数。
    /// @return すべての要素が有限であれば `true`、それ以外は `false`。
    bool all_finite_slice(const double* ptr, std::size_t len) noexcept
    {
        return all_finite_simd(ptr, len);
    }

    /// @brief `ptr` から始まる `len` 個の `float` 要素がすべて有限値かを検証します。
    /// @param[in] ptr 連続入力バッファへのポインタ。
    /// @param[in] len 検証する `float` 要素数。
    /// @return すべての要素が有限であれば `true`、それ以外は `false`。
    bool all_finite_slice(const float* ptr, std::size_t len) noexcept
    {
        return all_finite_simd(ptr, len);
    }

}  // namespace cxxgpr::detail
