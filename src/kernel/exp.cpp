// SPDX-License-Identifier: Apache-2.0
/// @file exp.cpp
/// @brief 連続カーネルスライスに対するSIMD有限性検証および実行時CPUID+XGETBV AVX-512ディスパッチ制御。

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER) && defined(_M_X64)
#    include <immintrin.h>
#    include <intrin.h>
#elifdef __x86_64__
#    include <cpuid.h>
#endif

#include "core/finite_simd.hpp"
#include "kernel/exp_simd.hpp"

namespace cxxgpr::detail
{

    namespace
    {

        /// @brief CPUID および XGETBV により OS と CPU の双方が AVX-512 (F + DQ + VL) + FMA
        /// を有効化しているか検査する。
        /// @return ハードウェアと OS コンテキスト退避の双方が利用可能な場合のみ `true`。
        [[nodiscard]] bool probe_cpu_avx512_support() noexcept
        {
#if defined(_MSC_VER) && defined(_M_X64)
            std::array<int, 4U> info{};
            __cpuid(info.data(), 0);
            if (info[0U] < 7)
            {
                return false;
            }
            __cpuid(info.data(), 1);
            constexpr int k_ecx_req = (1 << 12) | (1 << 27) | (1 << 28);  // FMA | OSXSAVE | AVX
            if ((info[2U] & k_ecx_req) != k_ecx_req)
            {
                return false;
            }
            const unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 0xE6ULL) != 0xE6ULL)
            {
                return false;
            }
            __cpuidex(info.data(), 7, 0);
            constexpr unsigned int k_ebx_req =
                (1U << 16U) | (1U << 17U) | (1U << 31U);  // AVX512F | AVX512DQ | AVX512VL
            return (static_cast<unsigned int>(info[1U]) & k_ebx_req) == k_ebx_req;
#elifdef __x86_64__
            unsigned int eax = 0U;
            unsigned int ebx = 0U;
            unsigned int ecx = 0U;
            unsigned int edx = 0U;
            if (__get_cpuid_max(0U, nullptr) < 7U)
            {
                return false;
            }
            __cpuid(1U, eax, ebx, ecx, edx);
            constexpr unsigned int k_ecx_req = (1U << 12U) | (1U << 27U) | (1U << 28U);  // FMA | OSXSAVE | AVX
            if ((ecx & k_ecx_req) != k_ecx_req)
            {
                return false;
            }
            std::uint32_t xcr0_lo = 0U;
            std::uint32_t xcr0_hi = 0U;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            (void)xcr0_hi;
            if ((xcr0_lo & 0xE6U) != 0xE6U)
            {
                return false;
            }
            __cpuid_count(7U, 0U, eax, ebx, ecx, edx);
            constexpr unsigned int k_ebx_req =
                (1U << 16U) | (1U << 17U) | (1U << 31U);  // AVX512F | AVX512DQ | AVX512VL
            return (ebx & k_ebx_req) == k_ebx_req;
#else
            return false;
#endif
        }

    }  // namespace

    /// @brief 実行時 AVX-512 ディスパッチ状態（`0 = 未初期化`, `1 = 有効`, `-1 = 無効`）。
    std::atomic<int> g_avx512_dispatch_state{0};

    /// @brief 実行中の CPU および OS が隔離 AVX-512 カーネル群を実行可能かを返します。
    /// @return `AVX512F + AVX512DQ + AVX512VL + FMA` および `XCR0[7:5,2:1]` が有効な場合 `true`。
    bool cpu_supports_avx512_kernels() noexcept
    {
        static const bool k_supported = probe_cpu_avx512_support();
        return k_supported;
    }

    /// @brief 未初期化時に `g_avx512_dispatch_state` を CPUID 判定結果で初期化します。
    /// @return 初期化後のディスパッチ状態（`1` または `-1`）。
    int init_avx512_dispatch_slow() noexcept
    {
        const int resolved = cpu_supports_avx512_kernels() ? 1 : -1;
        int expected = 0;
        if (g_avx512_dispatch_state.compare_exchange_strong(expected, resolved, std::memory_order_relaxed))
        {
            return resolved;
        }
        return expected;
    }

    /// @brief 単体テスト向けに実行時 AVX-512 ディスパッチを上書き設定します。
    /// @param[in] mode `-1` で自動 CPUID 判定、`0` で AVX2 強制、`1` で（ハードウェア対応時のみ）AVX-512 強制。
    void set_avx512_dispatch_override_for_testing(int mode) noexcept
    {
        if (mode == 0)
        {
            g_avx512_dispatch_state.store(-1, std::memory_order_relaxed);
            return;
        }
        g_avx512_dispatch_state.store(cpu_supports_avx512_kernels() ? 1 : -1, std::memory_order_relaxed);
    }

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
