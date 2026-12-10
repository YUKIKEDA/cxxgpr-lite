// SPDX-License-Identifier: Apache-2.0
/// @file small_stack.cpp
/// @brief スタック深度テスト用の明示的スタックサイズ指定スレッド起動ヘルパー。
/// @details std::thread にはスタックサイズを指定する手段がないため、各プラットフォームのネイティブスレッド API で
/// run_with_stack_size を実装する。

#include "small_stack.hpp"

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <pthread.h>
#endif

/// @brief 確保監査およびコンパイラのデッドストア障壁用のテスト支援ユーティリティ。
namespace cxxgpr::test_support
{
    namespace
    {

#ifdef _WIN32
        /// @brief 引数として渡された std::function を実行するスレッドエントリポイント。
        /// @param[in] arg 実行する std::function<void()> へのポインタ。
        /// @return 常に 0。
        DWORD WINAPI run_body(LPVOID arg)
        {
            (*static_cast<std::function<void()>*>(arg))();
            return 0;
        }
#else
        /// @brief 引数として渡された std::function を実行するスレッドエントリポイント。
        /// @param[in] arg 実行する std::function<void()> へのポインタ。
        /// @return 常にヌルポインタ。
        void* run_body(void* arg)
        {
            (*static_cast<std::function<void()>*>(arg))();
            return nullptr;
        }
#endif

    }  // namespace

    /// @brief スタック予約全体が stack_bytes の新しいスレッド上で body を完了まで実行する。
    /// @param[in] stack_bytes スレッドのスタックサイズ（バイト）。プラットフォームの粒度へ切り上げられる場合がある。
    /// @param[in] body スレッド上で実行する処理。例外を送出してはならない。
    /// @return スレッドが body を完了まで実行した場合は true、プラットフォームがスレッド作成を拒否した場合は false。
    bool run_with_stack_size(std::size_t stack_bytes, const std::function<void()>& body)
    {
        // スレッドはこのコピーへのポインタを受け取り、下で join されるためコピーの方が長く生存する。
        std::function<void()> task = body;
#ifdef _WIN32
        // STACK_SIZE_PARAM_IS_A_RESERVATION により stack_bytes が予約サイズとなる。これがないと初期コミットのみが
        // 設定され、予約サイズは実行ファイル既定の 1 MiB のままになる。
        HANDLE thread = CreateThread(nullptr, stack_bytes, run_body, &task, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
        if (thread == nullptr)
        {
            return false;
        }
        const bool joined = WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0;
        CloseHandle(thread);
        return joined;
#else
        pthread_attr_t attr;
        if (pthread_attr_init(&attr) != 0)
        {
            return false;
        }
        pthread_t thread{};
        const bool created =
            pthread_attr_setstacksize(&attr, stack_bytes) == 0 && pthread_create(&thread, &attr, run_body, &task) == 0;
        pthread_attr_destroy(&attr);
        return created && pthread_join(thread, nullptr) == 0;
#endif
    }

}  // namespace cxxgpr::test_support
