// SPDX-License-Identifier: Apache-2.0
/// @file allocation_audit.cpp
/// @brief グローバル operator new 確保カウンタおよび NoAllocationScope ガードの実装。
/// @details すべての標準アライン済み／非アラインのグローバル operator new/delete オーバーロードを上書きし、
/// 再帰的確保を引き起こさずにスレッドローカルカウンタを加算する。

#include "allocation_audit.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace
{

    /// @brief 追跡対象のグローバル operator new 呼び出しごとに加算されるスレッドローカルカウンタ。
    thread_local std::size_t g_thread_alloc_count = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

    /// @brief 追跡対象の operator new 呼び出しごとに更新されるスレッドローカル累積バイトカウンタ。
    thread_local std::size_t g_thread_alloc_bytes = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

    /// @brief アクティブな AllocationBytesScope 内で観測されたスレッドローカル単一確保最大バイト数。
    thread_local std::size_t g_thread_max_alloc_bytes =
        0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

    /// @brief デッドストア除去を防ぐため touch_for_test() が書き込む volatile ポインタシンク。
    volatile const void* g_escape_sink = nullptr;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

    /// @brief std::malloc で非アライン領域を確保し、スレッドの確保カウンタを加算する。
    /// @details C++ の一意ポインタ確保規則を満たすため、size が 0 のときは最低 1 バイトを要求する。
    /// @param[in] size 要求する確保サイズ（バイト）。
    /// @return 確保された領域へのポインタ、または確保失敗時は nullptr。
    void* alloc_unaligned(std::size_t size) noexcept
    {
        // 失敗した確保も監査カウンタに現れるよう malloc より前に加算する。
        ++g_thread_alloc_count;
        g_thread_alloc_bytes += size;
        g_thread_max_alloc_bytes = std::max(g_thread_max_alloc_bytes, size);
        // 各 libc 実装間で移植性のある非ヌル返却を得るため、0 バイト確保は 1 バイトに丸める。
        return std::malloc(size == 0 ? 1 : size);
    }

    /// @brief プラットフォームのアライン済み malloc で過アライン領域を確保し、スレッドカウンタを加算する。
    /// @details posix_memalign および _aligned_malloc の要件に従い、最小アラインメント sizeof(void*) を強制する。
    /// @param[in] size 要求する確保サイズ（バイト）。
    /// @param[in] alignment 要求するアラインメント（バイト）。
    /// @return アライン済み領域へのポインタ、または確保失敗時は nullptr。
    void* alloc_aligned(std::size_t size, std::size_t alignment) noexcept
    {
        ++g_thread_alloc_count;
        g_thread_alloc_bytes += size;
        g_thread_max_alloc_bytes = std::max(g_thread_max_alloc_bytes, size);
        // アラインメントがプラットフォーム最小値（>= sizeof(void*)）を満たすようにする。
        const std::size_t effective_align = alignment < sizeof(void*) ? sizeof(void*) : alignment;
        const std::size_t effective_size = size == 0 ? effective_align : size;
#ifdef _WIN32
        return _aligned_malloc(effective_size, effective_align);
#else
        void* ptr = nullptr;
        if (posix_memalign(&ptr, effective_align, effective_size) != 0)
        {
            return nullptr;
        }
        return ptr;
#endif
    }

    /// @brief alloc_aligned() で確保した領域を対応するプラットフォーム解放関数で解放する。
    /// @details Windows では _aligned_free、POSIX プラットフォームでは std::free に振り分ける。
    /// @param[in,out] ptr 以前 alloc_aligned() が返したポインタ、または nullptr。
    void free_aligned(void* ptr) noexcept
    {
        // Windows では _aligned_malloc ポインタに std::free が無効なため _aligned_free と対にする。
#ifdef _WIN32
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

}  // namespace

// NOLINTBEGIN(readability-inconsistent-declaration-parameter-name)
/// @brief グローバルな例外送出単一オブジェクト operator new を監査付き非アライン確保で置換する。
/// @details スレッドローカル確保回数を加算し、失敗時は std::bad_alloc を送出する。
/// @param[in] size 確保するバイト数。
/// @return 確保された領域への非ヌルポインタ。
void* operator new(std::size_t size)
{
    if (void* ptr = alloc_unaligned(size))
    {
        return ptr;
    }
    throw std::bad_alloc();
}

/// @brief グローバルな例外送出配列 operator new[] を単一オブジェクト operator new へ委譲して置換する。
/// @details 同じ監査付き確保カウンタと bad_alloc 動作を共有する。
/// @param[in] size 確保するバイト数。
/// @return 確保された配列領域への非ヌルポインタ。
void* operator new[](std::size_t size)
{
    return ::operator new(size);
}

/// @brief グローバルな nothrow 単一オブジェクト operator new を監査付き非アライン確保で置換する。
/// @details スレッドローカル確保回数を加算し、失敗時は nullptr を返す。
/// @param[in] size 確保するバイト数。
/// @return 確保された領域へのポインタ、または確保失敗時は nullptr。
void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
    return alloc_unaligned(size);
}

/// @brief グローバルな nothrow 配列 operator new[] を監査付き非アライン確保で置換する。
/// @details スレッドローカル確保回数を加算し、失敗時は nullptr を返す。
/// @param[in] size 確保するバイト数。
/// @return 確保された配列領域へのポインタ、または確保失敗時は nullptr。
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept
{
    return alloc_unaligned(size);
}

/// @brief グローバルなサイズなし単一オブジェクト operator delete を std::free で置換する。
/// @details std::malloc による非アライン operator new 上書きと対になる。
/// @param[in,out] ptr 解放する領域へのポインタ、または nullptr。
void operator delete(void* ptr) noexcept
{
    std::free(ptr);
}

/// @brief グローバルなサイズなし配列 operator delete[] を std::free で置換する。
/// @details std::malloc による非アライン operator new[] 上書きと対になる。
/// @param[in,out] ptr 解放する配列領域へのポインタ、または nullptr。
void operator delete[](void* ptr) noexcept
{
    std::free(ptr);
}

/// @brief グローバルなサイズ付き単一オブジェクト operator delete を std::free で置換する。
/// @details std::malloc が内部でブロックサイズを追跡するため size は無視する。
/// @param[in,out] ptr 解放する領域へのポインタ、または nullptr。
void operator delete(void* ptr, std::size_t) noexcept
{
    std::free(ptr);
}

/// @brief グローバルなサイズ付き配列 operator delete[] を std::free で置換する。
/// @details std::malloc が内部でブロックサイズを追跡するため size は無視する。
/// @param[in,out] ptr 解放する配列領域へのポインタ、または nullptr。
void operator delete[](void* ptr, std::size_t) noexcept
{
    std::free(ptr);
}

/// @brief グローバルな nothrow 単一オブジェクト operator delete を std::free で置換する。
/// @details コンストラクタ巻き戻し時の nothrow 非アライン operator new と対になる。
/// @param[in,out] ptr 解放する領域へのポインタ、または nullptr。
void operator delete(void* ptr, const std::nothrow_t&) noexcept
{
    std::free(ptr);
}

/// @brief グローバルな nothrow 配列 operator delete[] を std::free で置換する。
/// @details コンストラクタ巻き戻し時の nothrow 非アライン operator new[] と対になる。
/// @param[in,out] ptr 解放する配列領域へのポインタ、または nullptr。
void operator delete[](void* ptr, const std::nothrow_t&) noexcept
{
    std::free(ptr);
}

/// @brief グローバルな例外送出アライン済み単一オブジェクト operator new を監査付きアライン確保で置換する。
/// @details スレッドローカル確保回数を加算し、失敗時は std::bad_alloc を送出する。
/// @param[in] size 確保するバイト数。
/// @param[in] alignment 要求アラインメント（バイト）。
/// @return 確保されたアライン済み領域への非ヌルポインタ。
void* operator new(std::size_t size, std::align_val_t alignment)
{
    if (void* ptr = alloc_aligned(size, static_cast<std::size_t>(alignment)))
    {
        return ptr;
    }
    throw std::bad_alloc();
}

/// @brief グローバルな例外送出アライン済み配列 operator new[] をアライン済み operator new へ委譲して置換する。
/// @details 同じ監査付きアライン確保カウンタと bad_alloc 動作を共有する。
/// @param[in] size 確保するバイト数。
/// @param[in] alignment 要求アラインメント（バイト）。
/// @return 確保されたアライン済み配列領域への非ヌルポインタ。
void* operator new[](std::size_t size, std::align_val_t alignment)
{
    return ::operator new(size, alignment);
}

/// @brief グローバルな nothrow アライン済み単一オブジェクト operator new を監査付きアライン確保で置換する。
/// @details スレッドローカル確保回数を加算し、失敗時は nullptr を返す。
/// @param[in] size 確保するバイト数。
/// @param[in] alignment 要求アラインメント（バイト）。
/// @return 確保されたアライン済み領域へのポインタ、または確保失敗時は nullptr。
void* operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept
{
    return alloc_aligned(size, static_cast<std::size_t>(alignment));
}

/// @brief グローバルな nothrow アライン済み配列 operator new[] を監査付きアライン確保で置換する。
/// @details スレッドローカル確保回数を加算し、失敗時は nullptr を返す。
/// @param[in] size 確保するバイト数。
/// @param[in] alignment 要求アラインメント（バイト）。
/// @return 確保されたアライン済み配列領域へのポインタ、または確保失敗時は nullptr。
void* operator new[](std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept
{
    return alloc_aligned(size, static_cast<std::size_t>(alignment));
}

/// @brief グローバルなサイズなしアライン済み単一オブジェクト operator delete を free_aligned() で置換する。
/// @details プラットフォームアライン確保を用いるアライン済み operator new 上書きと対になる。
/// @param[in,out] ptr 解放するアライン済み領域へのポインタ、または nullptr。
void operator delete(void* ptr, std::align_val_t) noexcept
{
    free_aligned(ptr);
}

/// @brief グローバルなサイズなしアライン済み配列 operator delete[] を free_aligned() で置換する。
/// @details プラットフォームアライン確保を用いるアライン済み operator new[] 上書きと対になる。
/// @param[in,out] ptr 解放するアライン済み配列領域へのポインタ、または nullptr。
void operator delete[](void* ptr, std::align_val_t) noexcept
{
    free_aligned(ptr);
}

/// @brief グローバルなサイズ付きアライン済み単一オブジェクト operator delete を free_aligned() で置換する。
/// @details プラットフォームのアライン済みアロケータがブロックサイズを追跡するため size と alignment は無視する。
/// @param[in,out] ptr 解放するアライン済み領域へのポインタ、または nullptr。
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept
{
    free_aligned(ptr);
}

/// @brief グローバルなサイズ付きアライン済み配列 operator delete[] を free_aligned() で置換する。
/// @details プラットフォームのアライン済みアロケータがブロックサイズを追跡するため size と alignment は無視する。
/// @param[in,out] ptr 解放するアライン済み配列領域へのポインタ、または nullptr。
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept
{
    free_aligned(ptr);
}

/// @brief グローバルな nothrow アライン済み単一オブジェクト operator delete を free_aligned() で置換する。
/// @details コンストラクタ巻き戻し時の nothrow アライン済み operator new と対になる。
/// @param[in,out] ptr 解放するアライン済み領域へのポインタ、または nullptr。
void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept
{
    free_aligned(ptr);
}

/// @brief グローバルな nothrow アライン済み配列 operator delete[] を free_aligned() で置換する。
/// @details コンストラクタ巻き戻し時の nothrow アライン済み operator new[] と対になる。
/// @param[in,out] ptr 解放するアライン済み配列領域へのポインタ、または nullptr。
void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept
{
    free_aligned(ptr);
}

// NOLINTEND(readability-inconsistent-declaration-parameter-name)

namespace cxxgpr::test_support
{

    /// @brief 追跡対象の C++ ヒープ確保回数のスレッドローカル累積値を返す。
    /// @details 上書きされたすべてのグローバル operator new 関数で更新されるスレッドローカルカウンタを読み取る。
    /// @return 呼び出しスレッドでの追跡対象確保の累積回数。
    std::size_t thread_allocation_count() noexcept
    {
        return g_thread_alloc_count;
    }

    /// @brief デッドストア除去を抑止するため volatile シンク経由でポインタを観測する。
    /// @details 指し先を読み取ったり参照外ししたりせず、ptr をグローバル volatile シンクに書き込む。
    /// @param[in] ptr 生存状態を維持すべきテストデータへのポインタ。
    void touch_for_test(const void* ptr) noexcept
    {
        g_escape_sink = ptr;
    }

    /// @brief thread_allocation_count() のスナップショットを取得する。
    /// @details アクティブなスコープに対する基準 C++ 確保カウンタを記録する。
    /// @param[in] mode 確保監査モード。
    /// @param[in] expectation 破棄時に追跡対象確保がゼロであることを表明するかどうか。
    /// @param[in] loc スコープ退出時の失敗診断に使用する呼び出し元のソース位置。
    NoAllocationScope::NoAllocationScope(
        AuditMode /*mode*/, AuditExpectation expectation, std::source_location loc
    ) noexcept :
        start_count_(g_thread_alloc_count),
        expectation_(expectation),
        loc_(loc)
    {
    }

    /// @brief 設定されている場合に確保ゼロを表明する。
    /// @details GoogleTest 失敗を報告する前に prev_eigen_allowed_ を復元し、入れ子不変条件を維持する。
    NoAllocationScope::~NoAllocationScope() noexcept
    {
        const std::size_t delta = g_thread_alloc_count - start_count_;
        if (expectation_ == AuditExpectation::AssertZeroOnExit && delta != 0U)
        {
            ADD_FAILURE_AT(loc_.file_name(), static_cast<int>(loc_.line()))
                << "Expected zero heap allocations inside NoAllocationScope, but observed " << delta;
        }
    }

    /// @brief スコープ構築以降にこのスレッドで実行された追跡対象 C++ ヒープ確保回数を計算する。
    /// @details 現在のスレッドローカルカウンタからスコープ開始時の start_count_ を差し引く。
    /// @return このスコープ内で呼び出しスレッドが実行した追跡対象確保回数。
    std::size_t NoAllocationScope::delta_allocations() const noexcept
    {
        return g_thread_alloc_count - start_count_;
    }

    /// @brief 累積バイト数をスナップショットし、スレッドローカル単一確保最大値をリセットする。
    AllocationBytesScope::AllocationBytesScope() noexcept :
        start_bytes_(g_thread_alloc_bytes),
        prev_max_bytes_(g_thread_max_alloc_bytes)
    {
        g_thread_max_alloc_bytes = 0U;
    }

    /// @brief 破棄時に外側スコープの単一確保ピークバイト数を復元する。
    AllocationBytesScope::~AllocationBytesScope() noexcept
    {
        g_thread_max_alloc_bytes = std::max(prev_max_bytes_, g_thread_max_alloc_bytes);
    }

    /// @brief スコープ構築以降に C++ ヒープ確保で要求された累積バイト数を返す。
    /// @return 構築以降に呼び出しスレッドで確保された総バイト数。
    std::size_t AllocationBytesScope::delta_bytes() const noexcept
    {
        return g_thread_alloc_bytes - start_bytes_;
    }

    /// @brief このスコープ中に要求された最大の単一 C++ ヒープ確保サイズを返す。
    /// @return 呼び出しスレッドでの単一確保ピークサイズ（バイト）。
    std::size_t AllocationBytesScope::max_single_allocation_bytes() const noexcept
    {
        return g_thread_max_alloc_bytes;
    }

}  // namespace cxxgpr::test_support
