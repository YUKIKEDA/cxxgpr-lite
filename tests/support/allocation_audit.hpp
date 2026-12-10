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

    /// @brief NoAllocationScope 内でどのヒープ確保機構を監査するかを選択する。
    /// @details 確保監査スコープのモードを選択する。
    enum class AuditMode
    {
        /// @brief Eigen のランタイム malloc 状態を変更せず、グローバル C++ operator new の確保を追跡する。
        CppOnly,
    };

    /// @brief NoAllocationScope がスコープ退出時にヒープ確保ゼロを表明するかどうかを制御する。
    enum class AuditExpectation
    {
        /// @brief 破棄時に delta_allocations() != 0 であれば GoogleTest の非致命的失敗を報告する。
        AssertZeroOnExit,
        /// @brief 確保回数の検証を呼び出し側の明示的なアサーションに委ねる（負のテスト用）。
        Manual,
    };

    /// @brief 追跡対象の C++ ヒープ確保回数のスレッドローカル累積値を返す。
    /// @details 呼び出しスレッドにおける上書き済みグローバル operator new 関数のすべての呼び出しを数える。
    /// @return 現在スレッドでの追跡対象 C++ ヒープ確保の累積回数。
    [[nodiscard]] std::size_t thread_allocation_count() noexcept;

    /// @brief テストでのデッドストア除去を防ぐため volatile シンク経由でポインタを観測する。
    /// @details 確保増分を計測する前に計算済みバッファをコンパイラに実体化させる。
    /// @param[in] ptr デッドコードとして除去されてはならないテストデータへのポインタ。
    void touch_for_test(const void* ptr) noexcept;

    /// @brief C++ ヒープ確保を追跡する RAII スコープ。
    /// @details 開始時にスレッドローカル確保カウンタをスナップショットし、必要に応じて破棄時に元の状態へ
    /// 戻すまで Eigen 内部のランタイム malloc フラグを無効化する。
    class NoAllocationScope final
    {
    public:
        /// @brief 確保監査スコープに入り、現在のスレッド確保回数をスナップショットする。
        /// @details 破棄されるまで C++ operator new/delete の確保を追跡する。
        /// @param[in] mode 確保監査モード。
        /// @param[in] expectation 破棄時に追跡対象確保がゼロであることを表明するかどうか。
        /// @param[in] loc AssertZeroOnExit が確保を検出した際に報告するソース位置。
        explicit NoAllocationScope(
            AuditMode mode = AuditMode::CppOnly,
            AuditExpectation expectation = AuditExpectation::AssertZeroOnExit,
            std::source_location loc = std::source_location::current()
        ) noexcept;

        /// @brief 確保監査スコープを終了し、期待条件を検査する。
        /// @details AssertZeroOnExit が有効な場合に確保増分ゼロを検証する。
        ~NoAllocationScope() noexcept;

        /// @brief RAII 監査ガードはスコープ付き状態遷移を所有するためコピーコンストラクタを削除。
        /// @details スコープガードはコピー不可である。
        NoAllocationScope(const NoAllocationScope&) = delete;

        /// @brief 単一スコープ生存期間セマンティクスを保つためコピー代入演算子を削除。
        /// @details 監査領域に入った後のスコープガードはコピー代入できない。
        /// @return *this への参照（削除済み）。
        NoAllocationScope& operator=(const NoAllocationScope&) = delete;

        /// @brief RAII 監査ガードはスコープ所有権を移譲できないためムーブコンストラクタを削除。
        /// @details 入れ子監査スコープ間で順序外の破棄が起きるのを防ぐ。
        NoAllocationScope(NoAllocationScope&&) = delete;

        /// @brief 単一スコープ生存期間セマンティクスを保つためムーブ代入演算子を削除。
        /// @details 監査領域に入った後のスコープガードはムーブ代入できない。
        /// @return *this への参照（削除済み）。
        NoAllocationScope& operator=(NoAllocationScope&&) = delete;

        /// @brief このスコープに入ってから実行された追跡対象 C++ ヒープ確保回数を返す。
        /// @details 現在のスレッド確保回数と start_count_ の差を計算する。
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

    /// @brief 現在スレッドでの累積確保バイト数と単一確保ピークサイズを追跡する RAII スコープ。
    /// @details 累積確保バイト数をスナップショットし、生存期間中のスレッドローカル単一確保ピークを分離し、
    /// 破棄時に外側スコープの最大値を復元する。
    class AllocationBytesScope final
    {
    public:
        /// @brief 呼び出しスレッドでの累積および単一確保ピークバイト数の追跡を開始する。
        AllocationBytesScope() noexcept;

        /// @brief 破棄時に外側スコープの単一確保ピークを復元する。
        ~AllocationBytesScope() noexcept;

        /// @brief RAII バイトスコープはスコープ付きピーク遷移を所有するためコピーコンストラクタを削除。
        AllocationBytesScope(const AllocationBytesScope&) = delete;

        /// @brief 単一スコープ生存期間セマンティクスを保つためコピー代入演算子を削除。
        /// @return *this への参照（削除済み）。
        AllocationBytesScope& operator=(const AllocationBytesScope&) = delete;

        /// @brief RAII バイトスコープはスコープ所有権を移譲できないためムーブコンストラクタを削除。
        AllocationBytesScope(AllocationBytesScope&&) = delete;

        /// @brief 単一スコープ生存期間セマンティクスを保つためムーブ代入演算子を削除。
        /// @return *this への参照（削除済み）。
        AllocationBytesScope& operator=(AllocationBytesScope&&) = delete;

        /// @brief このスコープに入ってから C++ ヒープ確保で要求された累積バイト数を返す。
        /// @return このスコープ中に呼び出しスレッドで確保された総バイト数。
        [[nodiscard]] std::size_t delta_bytes() const noexcept;

        /// @brief このスコープが有効な間に要求された最大の単一 C++ ヒープ確保サイズを返す。
        /// @return このスコープ中に呼び出しスレッドで発生した単一確保ピークサイズ（バイト）。
        [[nodiscard]] std::size_t max_single_allocation_bytes() const noexcept;

    private:
        /// @brief スコープ開始時に取得した累積確保バイト数のスナップショット。
        std::size_t start_bytes_;
        /// @brief 退出時に復元される外側スコープの単一確保ピークサイズ。
        std::size_t prev_max_bytes_;
    };

}  // namespace cxxgpr::test_support
