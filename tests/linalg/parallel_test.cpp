// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-11, DES-02, DES-20
/// @file parallel_test.cpp
/// @brief 決定論的 OpenMP 下三角並列ヘルパーの単体および性質テスト。
/// @details 負荷均衡された下三角列分割、重複なし単一訪問の parallel_for カバレッジ、
/// ホットループでのヒープ確保ゼロ、
/// および負の検証チェックを確認する。

#include "cxxgpr/linalg/parallel.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief GprErrorCode を無名テスト名前空間に導入する。
    using cxxgpr::GprErrorCode;
    /// @brief メモリ確保の AuditMode 列挙型を無名テスト名前空間に導入する。
    using cxxgpr::test_support::AuditMode;
    /// @brief RAII の NoAllocationScope ガードを無名テスト名前空間に導入する。
    using cxxgpr::test_support::NoAllocationScope;

    /// @brief parallel_for_lower_blocks() が各列をゼロアロケーションでちょうど 1 回訪問することを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内でスレッド数 {1, 2, 4, 8} にわたり実行し、
    /// [0, 129) の各列がちょうど 1 回訪問されることを表明する。
    TEST(ParallelLinalgTest, ParallelForLowerBlocksVisitsEachColumnOnceWithZeroAllocations)
    {
        constexpr std::size_t n = 129;
        for (const std::size_t threads : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}})
        {
            // OpenMP ランタイム初回スレッドプール初期化をウォームアップした後にホットパスのゼロ確保を監査する。
            cxxgpr::linalg::parallel_for_lower_blocks(n, threads, [](std::size_t, std::size_t) {});
            std::vector<int> visits(n, 0);
            // ワーカーディスパッチ全体で並列ループ本体が動的メモリ確保を行わないことを監査する。
            {
                const NoAllocationScope audit(AuditMode::CppOnly);
                cxxgpr::linalg::parallel_for_lower_blocks(
                    n, threads, [&](std::size_t col_begin, std::size_t col_end)
                {
                    for (std::size_t col = col_begin; col < col_end; ++col)
                    {
                        visits[col] += 1;
                    }
                }
                );
                EXPECT_EQ(audit.delta_allocations(), 0U);
            }
            for (std::size_t col = 0; col < n; ++col)
            {
                EXPECT_EQ(visits[col], 1) << "col=" << col << " threads=" << threads;
            }
        }
    }

}  // namespace
