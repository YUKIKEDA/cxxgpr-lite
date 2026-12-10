// SPDX-License-Identifier: Apache-2.0
/// @file rng.hpp
/// @brief SplitMix64 でシード初期化される決定論的 Xoshiro256++ 擬似乱数生成器。
/// @details テスト、初期化、およびランダム化最適化リスタート向けに、再現性があり
/// プラットフォーム非依存な PRNG と一様／正規サンプリングヘルパを提供する。

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief クロスプラットフォーム再現性のため SplitMix64 でシード初期化する決定論的 Xoshiro256++ PRNG。
    /// @details 64 ビットシードから固定の SplitMix64 展開により 256 ビット状態配列を初期化し、
    /// 64 ビット出力、[0, 1) の double、有界整数、(0, 1) の double、および
    /// Box-Muller 法による標準正規乱数を生成する。
    class Xoshiro256PlusPlus
    {
    public:
        /// @brief SplitMix64 を用いて 64 ビットシードから 256 ビット生成器状態を初期化する。
        /// @details SplitMix64 状態を 4 回進めて独立した初期ワード s_[0..3] を導出する。
        /// @param[in] seed 決定論的な 64 ビットシード値。
        explicit constexpr Xoshiro256PlusPlus(std::uint64_t seed) noexcept
        {
            std::uint64_t x = seed;
            // SplitMix64 を用いて 64 ビットシードを十分に攪拌された 4 つの 64 ビットワードへ展開する。
            auto next_splitmix = [&x]() noexcept -> std::uint64_t
            {
                // 64 ビット黄金比定数を加算し、Stafford の Mix13 アバランシェステップを適用する。
                x += 0x9e3779b97f4a7c15ULL;
                std::uint64_t z = x;
                z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31U);
            };
            s_ = {next_splitmix(), next_splitmix(), next_splitmix(), next_splitmix()};
        }

        /// @brief 生成器を進めて次の 64 ビット擬似乱数ワードを返す。
        /// @details Xoshiro256++ スクランブラ rotl(s0 + s3, 23) + s0 と 256 ビット状態に対する
        /// F_2 上の線形遷移を適用する。
        /// @return 次の 64 ビット符号なし擬似乱数整数。
        [[nodiscard]] constexpr std::uint64_t next_u64() noexcept
        {
            // 線形状態を進める前に ++ 出力スクランブラを計算する。
            const std::uint64_t result = std::rotl(s_[0] + s_[3], 23) + s_[0];
            // シフト・XOR・ローテート遷移で 256 ビット Xoshiro 状態を進める。
            const std::uint64_t t = s_[1] << 17U;
            s_[2] ^= s_[0];
            s_[3] ^= s_[1];
            s_[1] ^= s_[2];
            s_[0] ^= s_[3];
            s_[2] ^= t;
            s_[3] = std::rotl(s_[3], 45);
            return result;
        }

        /// @brief 上位 53 ビットから [0, 1) の一様分布に従う double を返す。
        /// @details next_u64() を右に 11 ビットシフトし、2^-53 を乗じる。
        /// @return 半開区間 [0, 1) 上の一様 double 値。
        [[nodiscard]] double unit() noexcept;

        /// @brief 閉区間 [0, max] 上で一様分布する整数を返す。
        /// @details 除算バイアスのない不偏な 128 ビット棄却サンプリングを用いる。
        /// @param[in] max サンプリングされる整数範囲の包括的上限。
        /// @return [0, max] から一様にサンプリングされたインデックス。
        [[nodiscard]] std::size_t up_to(std::size_t max) noexcept;

        /// @brief 厳密な 0 および 1 の端点から離した (0, 1) 内部にクランプされた double を返す。
        /// @details 後続の log(u) 評価が有限に保たれるよう、unit() を [2^-53, 1 - 2^-53] にクランプする。
        /// @return 開区間 (0, 1) の厳密な内部の double 値。
        [[nodiscard]] double open_unit() noexcept;

        /// @brief Box-Muller 変換により標準正規乱数を返す。
        /// @details open_unit() を 2 回呼び出し、sqrt(-2 * ln(u1)) * cos(2 * pi * u2) を計算する。
        /// @return N(0, 1) からの擬似乱数サンプル。
        [[nodiscard]] double unit_normal() noexcept;

        /// @brief 2 つの生成器インスタンスの内部状態が等しいか比較する。
        /// @details s_ 内の 4 つの 64 ビット状態ワードをすべて比較する。
        /// @param[in] other 比較対象の生成器インスタンス。
        /// @return 両生成器が同一の 256 ビット内部状態を保持していれば true。
        [[nodiscard]] constexpr bool operator==(const Xoshiro256PlusPlus& other) const noexcept = default;

    private:
        /// @brief 4 つの 64 ビットワードとして格納される 256 ビット Xoshiro 内部状態。
        std::array<std::uint64_t, 4> s_{};
    };

    /// @brief シード付き決定論的乱数生成のための正規エイリアス。
    /// @details ライブラリ全体で Xoshiro256PlusPlus のエイリアスとして使用する。
    using SeededRng = Xoshiro256PlusPlus;

}  // namespace cxxgpr
