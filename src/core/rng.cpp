// SPDX-License-Identifier: Apache-2.0
/// @file rng.cpp
/// @brief Xoshiro256++ の浮動小数点一様サンプラの実装。
/// @details 53 ビット一様スケーリングおよび開区間 (0, 1) クランプを実装する。

#include "cxxgpr/core/rng.hpp"

namespace cxxgpr
{

    namespace
    {

        /// @brief 53 ビット符号なし整数を [0, 1) に写像する正規化係数 2^-53。
        constexpr double unit_scale = 1.0 / static_cast<double>(1ULL << 53U);

    }  // namespace

    /// @brief 上位 53 ビットから [0, 1) 上の一様分布に従う double 値を返す。
    /// @details next_u64() の下位 11 ビットを破棄し、2^-53 を乗算する。
    /// @return [0, 1) 内の一様 double 値。
    double Xoshiro256PlusPlus::unit() noexcept
    {
        // IEEE-754 倍精度仮数部をきれいに埋めるため、上位 53 ビットを使用する。
        return static_cast<double>(next_u64() >> 11U) * unit_scale;
    }

    /// @brief 正確な端点 0 および 1 から離して開区間 (0, 1) 内に厳密クランプした double 値を返す。
    /// @details unit() を [unit_scale, 1 - unit_scale] にクランプする。
    /// @return (0, 1) 内に厳密に収まる double 値。
    double Xoshiro256PlusPlus::open_unit() noexcept
    {
        // 後段の対数計算が有限に保たれるよう、正確な 0.0 および 1.0 から 2^-53 だけ内側へクランプする。
        const double u = unit();
        constexpr double eps = unit_scale;
        if (u <= eps)
        {
            return eps;
        }
        if (u >= 1.0 - eps)
        {
            return 1.0 - eps;
        }
        return u;
    }

}  // namespace cxxgpr
