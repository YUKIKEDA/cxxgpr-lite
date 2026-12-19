// SPDX-License-Identifier: Apache-2.0
/// @file allocation_audit.hpp
/// @brief ゼロアロケーションホットパステスト用のスレッドローカルヒープ確保監査ユーティリティ。
/// @details グローバル operator new 上書きに基づくスレッドローカル確保カウンタと、
/// C++ ヒープ確保を追跡する RAII スコープガードを提供する。

#pragma once

#include <cstddef>
#include <source_location>

/// @brief 確保監査およびコンパイラのデッドストア障壁用のテスト支援ユーティリティ。
namespace cxxgpr::test_support
{

    /// @brief NoAllocationScope がスコープ退出時にヒープ確保ゼロを表明するかどうかを制御する。
    enum class AuditExpectation
    {
        /// @brief 破棄時に delta_allocations() != 0 であれば GoogleTest の非致命的失敗を報告する。
        AssertZeroOnExit,
        /// @brief 確保回数の検証を呼び出し側の明示的なアサーションに委ねる（負のテスト用）。
        Manual,
    };

    /// @brief テストでのデッドストア除去を防ぐため volatile シンク経由でポインタを観測する。
    /// @details 確保増分を計測する前に計算済みバッファをコンパイラに実体化させる。
    /// @param[in] ptr デッドコードとして除去されてはならないテストデータへのポインタ。
    void touch_for_test(const void* ptr) noexcept;

    /// @brief C++ ヒープ確保を追跡する RAII スコープ。
    /// @details 開始時にスレッドローカル確保カウンタをスナップショットし、破棄時に増分ゼロを検証する。
    class NoAllocationScope final
    {
    public:
        /// @brief 確保監査スコープに入り、現在のスレッド確保回数をスナップショットする。
        /// @details 破棄されるまで C++ operator new/delete の確保を追跡する。
        /// @param[in] expectation 破棄時に追跡対象確保がゼロであることを表明するかどうか。
        /// @param[in] loc AssertZeroOnExit が確保を検出した際に報告するソース位置。
        explicit NoAllocationScope(
            AuditExpectation expectation = AuditExpectation::AssertZeroOnExit,
            std::source_location loc = std::source_location::current()
        ) noexcept;

        /// @brief 確保監査スコープを終了し、期待条件を検査する。
        /// @details AssertZeroOnExit が有効な場合に確保増分ゼロを検証する。
        ~NoAllocationScope() noexcept;

        /// @brief RAII 監査ガードはスコープ付き状態遷移を所有するためコピーコンストラクタを削除。
        NoAllocationScope(const NoAllocationScope&) = delete;

        /// @brief 単一スコープ生存期間セマンティクスを保つためコピー代入演算子を削除。
        /// @return *this への参照（削除済み）。
        NoAllocationScope& operator=(const NoAllocationScope&) = delete;

        /// @brief RAII 監査ガードはスコープ所有権を移譲できないためムーブコンストラクタを削除。
        NoAllocationScope(NoAllocationScope&&) = delete;

        /// @brief 単一スコープ生存期間セマンティクスを保つためムーブ代入演算子を削除。
        /// @return *this への参照（削除済み）。
        NoAllocationScope& operator=(NoAllocationScope&&) = delete;

        /// @brief このスコープに入ってから実行された追跡対象 C++ ヒープ確保回数を返す。
        /// @return 構築以降に呼び出しスレッドで実行された追跡対象 C++ ヒープ確保回数。
        [[nodiscard]] std::size_t delta_allocations() const noexcept;

    private:
        /// @brief スコープ開始時に取得したスレッドローカル確保カウンタのスナップショット。
        std::size_t start_count_;
        /// @brief スコープ退出時のアサーションポリシー。
        AuditExpectation expectation_;
        /// @brief スコープ退出時の失敗診断に使用する呼び出し元のソース位置。
        std::source_location loc_;
    };

}  // namespace cxxgpr::test_support
