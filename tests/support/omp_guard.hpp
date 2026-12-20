// SPDX-License-Identifier: Apache-2.0
/// @file omp_guard.hpp
/// @brief 並列ビット一致テスト向けに OpenMP 最大スレッド数を一時変更してスコープ退出時に復元する RAII ガード。

#pragma once

#include <cstddef>

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief テスト支援ユーティリティ名前空間。
namespace cxxgpr::test_support
{

    /// @brief スコープ生存期間中のみ `omp_set_num_threads` を切り替え、破棄時に元のスレッド数へ戻す RAII ガード。
    class ScopedMaxThreadsGuard final
    {
    public:
        /// @brief 現在の OpenMP 最大スレッド数を保存し、指定されたスレッド数へ変更する。
        /// @param[in] threads スコープ内で使用するスレッド数。
        explicit ScopedMaxThreadsGuard(std::size_t threads) noexcept
        {
#ifdef _OPENMP
            prev_ = omp_get_max_threads();
            omp_set_num_threads(static_cast<int>(threads));
#else
            (void)threads;
#endif
        }

        /// @brief コピー構築を禁止する。
        ScopedMaxThreadsGuard(const ScopedMaxThreadsGuard&) = delete;

        /// @brief コピー代入を禁止する。
        /// @return 自身の参照（削除済み）。
        ScopedMaxThreadsGuard& operator=(const ScopedMaxThreadsGuard&) = delete;

        /// @brief ムーブ構築を禁止する。
        ScopedMaxThreadsGuard(ScopedMaxThreadsGuard&&) = delete;

        /// @brief ムーブ代入を禁止する。
        /// @return 自身の参照（削除済み）。
        ScopedMaxThreadsGuard& operator=(ScopedMaxThreadsGuard&&) = delete;

        /// @brief スコープ退出時に保存していた OpenMP 最大スレッド数を復元する。
        ~ScopedMaxThreadsGuard() noexcept
        {
#ifdef _OPENMP
            omp_set_num_threads(prev_);
#endif
        }

    private:
#ifdef _OPENMP
        /// @brief スコープ進入前の `omp_get_max_threads()` 値。
        int prev_{1};
#endif
    };

}  // namespace cxxgpr::test_support
