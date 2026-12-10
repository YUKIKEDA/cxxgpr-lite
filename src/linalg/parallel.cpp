// SPDX-License-Identifier: Apache-2.0
/// @file parallel.cpp
/// @brief 面積均衡 OpenMP 下三角分割および決定的列リダクションの実装。
/// @details オーバーフローしない下三角分割のために厳密な 128 ビット整数演算を使用し、
/// スレッド数決定性のために列ごとの部分結果に対して直列 Neumaier リダクションを用いる。

#include "cxxgpr/linalg/parallel.hpp"

#include "cxxgpr/core/checked.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _OPENMP
#    include <omp.h>
#endif

namespace cxxgpr::linalg
{

    namespace
    {

        /// @brief 厳密な分割目標比較に使用する符号なし 128 ビット整数ペア。
        /// @details lower_area(n, n) にブロック数を掛ける際の 64 ビットオーバーフローを防ぐ。
        struct Uint128
        {
            /// @brief 128 ビット符号なし整数の上位 64 ビット。
            std::uint64_t hi = 0;
            /// @brief 128 ビット符号なし整数の下位 64 ビット。
            std::uint64_t lo = 0;
        };

        /// @brief 2 つの 64 ビット符号なし整数の厳密な 128 ビット積を計算する。
        /// @details 各オペランドを 32 ビットの上下半分に分割し、下位ワードから上位ワードへ桁上げを伝播させる。
        /// @param[in] a 第 1 の 64 ビット符号なし被乗数。
        /// @param[in] b 第 2 の 64 ビット符号なし乗数。
        /// @return 厳密な 128 ビット符号なし積 a * b。
        [[nodiscard]] constexpr Uint128 mul_u64_u128(std::uint64_t a, std::uint64_t b) noexcept
        {
            // すべての部分積が uint64_t にきれいに収まるよう 32 ビットリムに分解する。
            const std::uint64_t a_lo = a & 0xffffffffULL;
            const std::uint64_t a_hi = a >> 32U;
            const std::uint64_t b_lo = b & 0xffffffffULL;
            const std::uint64_t b_hi = b >> 32U;

            const std::uint64_t p00 = a_lo * b_lo;
            const std::uint64_t p01 = a_lo * b_hi;
            const std::uint64_t p10 = a_hi * b_lo;
            const std::uint64_t p11 = a_hi * b_hi;

            const std::uint64_t mid = (p00 >> 32U) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
            const std::uint64_t lo = (p00 & 0xffffffffULL) | (mid << 32U);
            const std::uint64_t hi = p11 + (p01 >> 32U) + (p10 >> 32U) + (mid >> 32U);
            return {.hi = hi, .lo = lo};
        }

        /// @brief 2 つの 128 ビット符号なし整数について a >= b を比較する。
        /// @details (hi, lo) 上の辞書式順序を評価する。
        /// @param[in] a 左辺の 128 ビット符号なし整数。
        /// @param[in] b 右辺の 128 ビット符号なし整数。
        /// @return a >= b であれば true。
        [[nodiscard]] constexpr bool u128_ge(Uint128 a, Uint128 b) noexcept
        {
            return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
        }

        /// @brief 2 つの 128 ビット符号なし整数について a < b を比較する。
        /// @details (hi, lo) 上の辞書式順序を評価する。
        /// @param[in] a 左辺の 128 ビット符号なし整数。
        /// @param[in] b 右辺の 128 ビット符号なし整数。
        /// @return a < b であれば true。
        [[nodiscard]] constexpr bool u128_lt(Uint128 a, Uint128 b) noexcept
        {
            return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
        }

        /// @brief 128 ビット符号なし演算で a >= b を前提に a から b を減算する。
        /// @details 下位 64 ビットワードから上位 64 ビットワードへ 1 ビットのボローを伝播させる。
        /// @param[in] a 被減数 (a >= b を満たす必要がある)。
        /// @param[in] b 減数。
        /// @return 差 a - b。
        [[nodiscard]] constexpr Uint128 u128_sub(Uint128 a, Uint128 b) noexcept
        {
            const std::uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
            return {.hi = a.hi - b.hi - borrow, .lo = a.lo - b.lo};
        }

        /// @brief 列 [0, min(col, n)) 内の下三角要素数を 64 ビット演算で計算する。
        /// @details c = min(col, n) として c * n - c * (c - 1) / 2 を評価する。
        /// @param[in] n 行列の次数。
        /// @param[in] col 排他的終了列インデックス。
        /// @return 列 [0, min(col, n)) 内の下三角要素数。
        [[nodiscard]] constexpr std::uint64_t lower_area_u64(std::uint64_t n, std::uint64_t col) noexcept
        {
            const std::uint64_t c = std::min(col, n);
            const std::uint64_t tri = (c > 0) ? (c * (c - 1)) / 2 : 0;
            return (c * n) - tri;
        }

        /// @brief 要求スレッド数を解決し、ゼロの場合は openmp_max_threads() にフォールバックする。
        /// @details 正のスレッド数はそのまま保持する。
        /// @param[in] num_threads 要求スレッド数、または OpenMP 自動照会のための 0。
        /// @return 実効の正のスレッド数。
        [[nodiscard]] std::size_t resolve_threads(std::size_t num_threads) noexcept
        {
            if (num_threads == 0)
            {
                return openmp_max_threads();
            }
            return num_threads;
        }

    }  // namespace

    /// @brief n x n 行列の列 [0, col) における下三角要素数 (対角を含む) を
    /// 返す。
    /// @details col を n にクランプして lower_area_u64 に委譲する。
    /// @param[in] n 行列次数 (行数および列数)。
    /// @param[in] col 排他的終了列インデックス。
    /// @return 列 [0, min(col, n)) が覆う下三角要素数。
    std::size_t lower_area(std::size_t n, std::size_t col) noexcept
    {
        return static_cast<std::size_t>(lower_area_u64(static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(col)));
    }

    /// @brief n x n 下三角における面積均衡分割ブロックの開始列インデックスを返す。
    /// @details 厳密な 128 ビット交差乗算を用いた二分探索により、累積面積が下三角全体の
    /// block_idx / n_blocks に最も近い列を特定する。
    /// @param[in] n 行列次数 (行数および列数)。
    /// @param[in] block_idx [0, n_blocks] 内の 0 始まりブロックインデックス。
    /// @param[in] n_blocks 総分割ブロック数 (最小 1 にクランプ)。
    /// @return [0, n] 内の開始列インデックス。
    std::size_t lower_block_start(std::size_t n, std::size_t block_idx, std::size_t n_blocks) noexcept
    {
        const std::size_t blocks = std::max<std::size_t>(n_blocks, 1);
        if (block_idx >= blocks || n == 0)
        {
            return n;
        }

        // オーバーフローを避けるため、target = block_idx * area(n, n) と area(n, mid) * blocks を 128 ビットで交差乗算比較する。
        const auto n64 = static_cast<std::uint64_t>(n);
        const auto k64 = static_cast<std::uint64_t>(blocks);
        const Uint128 target = mul_u64_u128(static_cast<std::uint64_t>(block_idx), lower_area_u64(n64, n64));

        std::size_t lo = 0;
        std::size_t hi = n;
        while (lo < hi)
        {
            const std::size_t mid = lo + ((hi - lo) / 2);
            const Uint128 lhs = mul_u64_u128(lower_area_u64(n64, static_cast<std::uint64_t>(mid)), k64);
            if (u128_ge(lhs, target))
            {
                hi = mid;
            }
            else
            {
                lo = mid + 1;
            }
        }

        // lo - 1 と lo のうち、割合面積目標に厳密に近い方を選択する。
        if (lo > 0)
        {
            const Uint128 prev_scaled = mul_u64_u128(lower_area_u64(n64, static_cast<std::uint64_t>(lo - 1)), k64);
            const Uint128 curr_scaled = mul_u64_u128(lower_area_u64(n64, static_cast<std::uint64_t>(lo)), k64);
            const Uint128 dist_prev = u128_sub(target, prev_scaled);
            const Uint128 dist_curr = u128_sub(curr_scaled, target);
            if (u128_lt(dist_prev, dist_curr))
            {
                return lo - 1;
            }
        }
        return lo;
    }

    /// @brief 実行に利用可能な最大 OpenMP スレッド数を返す。
    /// @details _OPENMP 有効でコンパイルされている場合は omp_get_max_threads() を照会し、最小 1 にクランプする。
    /// @return 正のスレッド数 (常に 1 以上)。
    std::size_t openmp_max_threads() noexcept
    {
#ifdef _OPENMP
        const int threads = omp_get_max_threads();
        return threads > 1 ? static_cast<std::size_t>(threads) : 1;
#else
        return 1;
#endif
    }

    /// @brief [0, n) を覆う面積均衡列ブロック上で fn(col_begin, col_end, ctx) を実行する。
    /// @details OpenMP が有効かつ 2 ブロック以上を使用する場合は面積均衡下三角列区間上で OpenMP static-1 スケジューリングを用い、
    /// それ以外の場合は [0, n) 上で直列実行する。
    /// @param[in] n 列範囲 [0, n) を指定する行列次数。
    /// @param[in] num_threads 要求スレッド数、または openmp_max_threads() を照会する 0。
    /// @param[in] fn 非空列ブロック [col_begin, col_end) ごとに 1 回呼ばれるコールバック。
    /// @param[in,out] ctx fn へ変更なしで転送される不透明コンテキストポインタ。
    void parallel_for_lower_blocks_raw(
        std::size_t n,
        std::size_t num_threads,
        void (*fn)(std::size_t col_begin, std::size_t col_end, void* ctx),
        void* ctx
    )
    {
        if (n == 0 || fn == nullptr)
        {
            return;
        }
#ifdef _OPENMP
        // 各スレッドが面積均衡な列スライスを得られるよう、ブロック数を min(effective_threads, n) で上限設定する。
        const std::size_t effective_threads = resolve_threads(num_threads);
        const std::size_t n_blocks = std::min(effective_threads, n);
        if (n_blocks > 1)
        {
            const int blocks_i = static_cast<int>(
                std::min<std::size_t>(n_blocks, static_cast<std::size_t>(std::numeric_limits<int>::max()))
            );
#    pragma omp parallel for schedule(static, 1) num_threads(blocks_i)
            for (int b = 0; b < blocks_i; ++b)
            {
                const auto ub = static_cast<std::size_t>(b);
                const std::size_t col_begin = lower_block_start(n, ub, n_blocks);
                const std::size_t col_end = lower_block_start(n, ub + 1, n_blocks);
                if (col_begin < col_end)
                {
                    fn(col_begin, col_end, ctx);
                }
            }
            return;
        }
#else
        (void)resolve_threads(num_threads);
#endif

        // 単一スレッドまたは非 OpenMP フォールバックでは、範囲 [0, n) 全体を順次実行する。
        fn(0, n, ctx);
    }

}  // namespace cxxgpr::linalg
