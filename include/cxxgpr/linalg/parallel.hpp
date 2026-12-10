// SPDX-License-Identifier: Apache-2.0
/// @file parallel.hpp
/// @brief 面積均衡下三角 OpenMP 分割および決定論的な列リダクション。
/// @details スレッド数に依らずビット単位で同一のリダクション結果を維持する、三角列分割ヘルパと
/// ゼロアロケーション並列ディスパッチプリミティブを提供する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>

/// @brief cxxgpr 用の密行列および分解済み線形代数プリミティブ。
namespace cxxgpr::linalg
{

    /// @brief n x n 行列の列 [0, col) に含まれる下三角要素数（対角成分を含む）を
    /// 返す。
    /// @details col を n でクランプしたうえで col * n - col * (col - 1) / 2 を計算する。
    /// @param[in] n 行列の次数（行数および列数）。
    /// @param[in] col 排他的な終了列インデックス。
    /// @return 列 [0, min(col, n)) が覆う下三角要素数。
    [[nodiscard]] std::size_t lower_area(std::size_t n, std::size_t col) noexcept;

    /// @brief n x n 下三角領域における面積均衡分割ブロックの開始列インデックスを返す。
    /// @details 累積下三角面積が全三角面積の block_idx / n_blocks に最も近くなる列境界を
    /// 探索する。
    /// @param[in] n 行列の次数（行数および列数）。
    /// @param[in] block_idx [0, n_blocks] の範囲にある 0 始まりのブロックインデックス。
    /// @param[in] n_blocks 総分割ブロック数（最小 1 にクランプされる）。
    /// @return [0, n] の範囲にある開始列インデックス。
    [[nodiscard]] std::size_t lower_block_start(std::size_t n, std::size_t block_idx, std::size_t n_blocks) noexcept;

    /// @brief 実行に利用可能な OpenMP 最大スレッド数を返す。
    /// @details OpenMP が有効な場合は omp_get_max_threads() を問い合わせ、無効な場合は 1 を返す。
    /// @return 正のスレッド数（常に 1 以上）。
    [[nodiscard]] std::size_t openmp_max_threads() noexcept;

    /// @brief [0, n) を覆う面積均衡列ブロック群に対して fn(col_begin, col_end, ctx) を実行する。
    /// @details 各列を 1 つのブロックに排他的に割り当てつつ下三角の計算負荷をスレッド間で均衡化する。
    /// num_threads == 0 を渡すと openmp_max_threads() が選択される。
    /// @param[in] n 列範囲 [0, n) を指定する行列次数。
    /// @param[in] num_threads 要求スレッド数。0 の場合は openmp_max_threads() を参照する。
    /// @param[in] fn 空でない各列ブロック [col_begin, col_end) に対して 1 回呼び出されるコールバック。
    /// @param[in,out] ctx fn へそのまま転送される不透明なコンテキストポインタ。
    void parallel_for_lower_blocks_raw(
        std::size_t n,
        std::size_t num_threads,
        void (*fn)(std::size_t col_begin, std::size_t col_end, void* ctx),
        void* ctx
    );

    /// @brief [0, n) を覆う面積均衡列ブロック群に対して fn(col_begin, col_end) を実行する。
    /// @details ステートレスなトランポリンポインタ経由で呼び出し可能オブジェクトを parallel_for_lower_blocks_raw へ
    /// ゼロヒープアロケーションで転送する。
    /// @tparam Fn fn(std::size_t col_begin, std::size_t col_end) として呼び出し可能な型。
    /// @param[in] n 列範囲 [0, n) を指定する行列次数。
    /// @param[in] num_threads 要求スレッド数。0 の場合は openmp_max_threads() を参照する。
    /// @param[in] fn 空でない各列ブロック [col_begin, col_end) に対して 1 回呼び出される呼び出し可能オブジェクト。
    template <typename Fn> void parallel_for_lower_blocks(std::size_t n, std::size_t num_threads, Fn&& fn)
    {
        // std::function のヒープ確保を避けるため、キャプチャなしラムダ経由で Fn を生ポインタ転送する。
        auto* fn_ptr = std::addressof(fn);
        using FnPtr = decltype(fn_ptr);
        parallel_for_lower_blocks_raw(n, num_threads, [](std::size_t col_begin, std::size_t col_end, void* ctx) {
            (*static_cast<FnPtr>(ctx))(col_begin, col_end);
        }, fn_ptr);
    }

}  // namespace cxxgpr::linalg
