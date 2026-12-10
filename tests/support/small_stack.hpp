// SPDX-License-Identifier: Apache-2.0
/// @file small_stack.hpp
/// @brief 意図的に小さなスタックを持つスレッド上でテスト本体を実行する。
/// @details OS やシェルが設定するメインスレッドのスタックサイズに依存せず、深い再帰が必要とするスタック量を
/// すべてのプラットフォームで上界制限できるようにする。

#pragma once

#include <cstddef>
#include <functional>

/// @brief 確保監査およびコンパイラのデッドストア障壁用のテスト支援ユーティリティ。
namespace cxxgpr::test_support
{

    /// @brief AddressSanitizer なしでの深いモデル処理向けスタック予算（バイト）。
    /// @return MSVC では Windows スレッド既定予約の 1 MiB、それ以外では 128 KiB。
    [[nodiscard]] constexpr std::size_t uninstrumented_deep_model_stack_bytes() noexcept
    {
#if defined(_MSC_VER)
        return std::size_t{1024} * 1024U;
#else
        return std::size_t{128} * 1024U;
#endif
    }

    /// @brief ビルドが AddressSanitizer レッドゾーンでスタックを計装しているかを報告する。
    /// @return AddressSanitizer が有効であれば true。
    [[nodiscard]] constexpr bool address_sanitizer_enabled() noexcept
    {
#if defined(__SANITIZE_ADDRESS__)
        return true;
#elif defined(__has_feature)
#    if __has_feature(address_sanitizer)
        return true;
#    else
        return false;
#    endif
#else
        return false;
#endif
    }

    /// @brief config.json が受理する最深モデルの保存・読み込み向けスタック予算（バイト）。
    /// @details 各値は、各再帰階層が子要素のみをスタック上に保持する場合の所要量の約 2 倍を 2 の累乗に切り上げた
    /// 値であり、各階層で一時オブジェクトを保持する場合はその数倍を要する。GCC 14 での実測値は
    /// 最適化なし 69 KiB／最適化あり 63 KiB（予算 128 KiB に対し）、レッドゾーンで各フレームが拡大する
    /// AddressSanitizer 下で 290 KiB（予算 1 MiB に対し）であった。ここでは MSVC を実測できず、
    /// 最適化なし Clang（91 KiB）由来の 256 KiB 予算は CI の MSVC Debug には小さすぎたため、
    /// MSVC は要件そのもの（最深受理モデルが Windows スレッド既定の 1 MiB スタックに収まること）で検証する。
    /// 階層ごとのスタック削減前のコードは MSVC Debug CI でそのスタックを超過していた。
    /// @return AddressSanitizer 下では 1 MiB、それ以外は uninstrumented_deep_model_stack_bytes()。
    [[nodiscard]] constexpr std::size_t deep_model_stack_bytes() noexcept
    {
        return address_sanitizer_enabled() ? std::size_t{1024} * 1024U : uninstrumented_deep_model_stack_bytes();
    }

    /// @brief スタック予約全体が stack_bytes の新しいスレッド上で body を完了まで実行する。
    /// @details POSIX では pthread_attr_setstacksize、Windows では STACK_SIZE_PARAM_IS_A_RESERVATION 付き
    /// CreateThread を使い、双方で同じ種類の上限となるようにする。より多くのスタックを要する処理はテストプロセスを
    /// クラッシュさせ、CTest が失敗として報告する。
    /// @param[in] stack_bytes スレッドのスタックサイズ（バイト）。プラットフォームの粒度へ切り上げられる場合がある。
    /// @param[in] body スレッド上で実行する処理。例外を送出してはならない。
    /// @return スレッドが body を完了まで実行した場合は true、プラットフォームがスレッド作成を拒否した場合は false。
    [[nodiscard]] bool run_with_stack_size(std::size_t stack_bytes, const std::function<void()>& body);

}  // namespace cxxgpr::test_support
