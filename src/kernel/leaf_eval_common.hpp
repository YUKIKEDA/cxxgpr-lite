// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval_common.hpp
/// @brief リーフパラメータ管理、相互評価、およびRFP評価のための共有内部インラインヘルパー。

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>

#include "kernel/exp_simd.hpp"
#include "kernel/leaf_eval.hpp"
#include "kernel/rfp_ops.hpp"
#include "linalg/rfp.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief 内部実装名前空間 `cxxgpr::detail::leaf_eval_internal`。
namespace cxxgpr::detail::leaf_eval_internal
{
    /// @brief 次元ごとの `extra_scale / (ls[k]^2)` ARD重みに対するメモリ確保なしビュー。
    /// @details 一般的な次元数（`d <= 256`）ではスタック確保済みの事前計算バッファから読み込み、
    /// 任意の大きな `d` ではオンザフライ評価にフォールバックすることで、すべての次元でヒープ確保ゼロを保証します。
    /// @tparam T 格納用浮動小数点スカラー型。
    template <KernelScalarConcept T> struct ArdWeightView
    {
        /// @brief `d <= 256` のときはスタック上の事前計算済み重み、それ以外は空。
        std::span<const T> precomputed;
        /// @brief `precomputed` が空のときにオンザフライフォールバックで使用する元の長さスケール。
        std::span<const double> ls;
        /// @brief 各逆二乗重みに畳み込まれる追加のスカラー係数。
        T extra_scale{T{1}};

        /// @brief このビューが重みなし（等方性）評価を表すかを返します。
        /// @return 事前計算済み重みも元の長さスケールも設定されていない場合 `true`。
        [[nodiscard]] bool empty() const noexcept { return precomputed.empty() && ls.empty(); }

        /// @brief 次元ごとの重み数を返します。
        /// @return 次元数。
        [[nodiscard]] std::size_t size() const noexcept
        {
            return !precomputed.empty() ? precomputed.size() : ls.size();
        }

        /// @brief 次元 `dim` の逆二乗重みを返します。
        /// @param[in] dim 特徴次元インデックス。
        /// @return `extra_scale / static_cast<T>(ls[dim] * ls[dim])`。
        [[nodiscard]] T operator[](std::size_t dim) const noexcept
        {
            return !precomputed.empty() ? precomputed[dim] : (extra_scale / static_cast<T>(ls[dim] * ls[dim]));
        }
    };

    /// @brief ヒープ確保なしで `extra_scale / (ls[k]^2)` の重みを用いて `fn(ArdWeightView<T> weights)` を
    /// 呼び出します。
    /// @details `d <= 256` ではスタック配列に事前計算し、`d > 256` ではオンザフライで評価することで、
    /// すべてのARD次元で厳密にメモリ確保を行いません。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @tparam Fn `ArdWeightView<T>` を受け取り `std::expected<void, GprError>` を返す呼び出し可能オブジェクト。
    /// @param[in] ls 次元ごとの長さスケールスパン。
    /// @param[in] extra_scale 各逆二乗重みに畳み込まれる追加のスカラー係数。
    /// @param[in] fn 逆二乗長さスケール重みビューを受け取るコールバック。
    /// @return `fn` が返した結果。
    template <KernelScalarConcept T, typename Fn>
    [[nodiscard]] std::expected<void, GprError> with_ard_inv_ell2(std::span<const double> ls, T extra_scale, Fn&& fn)
    {
        constexpr std::size_t k_stack_cap = 256U;
        if (ls.size() <= k_stack_cap)
        {
            std::array<T, k_stack_cap> buf{};
            for (std::size_t d = 0U; d < ls.size(); ++d)
            {
                buf[d] = extra_scale / static_cast<T>(ls[d] * ls[d]);
            }
            return fn(
                ArdWeightView<T>{
                    .precomputed = std::span<const T>(buf.data(), ls.size()),
                    .ls = {},
                    .extra_scale = T{1},
                }
            );
        }
        return fn(ArdWeightView<T>{.precomputed = {}, .ls = ls, .extra_scale = extra_scale});
    }

    /// @brief 点座標行列が非空かつ全要素が有限値であることを検証します。
    /// @details 連続メモリアクセスのため列優先順で走査します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] x 形状 `(n_points, n_dims)` の入力点行列。
    /// @return 成功時は空の `expected`、検証失敗時は入力エラー。
    /// @retval GprErrorCode::EmptyInput `x` の行数または列数が0の場合。
    /// @retval GprErrorCode::NonFiniteInput `x` のいずれかの座標がNaNまたは無限大の場合。
    template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> validate_points(MatrixRef<T> x)
    {
        if (x.rows() == 0 || x.cols() == 0)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (x.is_contiguous())
        {
            if (!detail::all_finite_slice(x.data(), x.rows() * x.cols()))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return {};
        }
        // MatrixRef の格納レイアウトに合わせて列優先順で走査します。
        for (std::size_t col = 0; col < x.cols(); ++col)
        {
            if (!detail::all_finite_slice(x.col(col).data(), x.rows()))
            {
                return std::unexpected(GprError::non_finite_input());
            }
        }
        return {};
    }

    /// @brief 2つの点行間のユークリッド内積を計算します。
    /// @details 線形カーネル向けに $\sum_d x_1[\text{row1}, d] \cdot x_2[\text{row2}, d]$ を評価します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] x1 第1の点座標行列。
    /// @param[in] row1 `x1` 内の行インデックス。
    /// @param[in] x2 第2の点座標行列。
    /// @param[in] row2 `x2` 内の行インデックス。
    /// @return 2つの特徴ベクトルの内積。
    template <KernelScalarConcept T>
    [[nodiscard]] T dot_points(MatrixRef<T> x1, std::size_t row1, MatrixRef<T> x2, std::size_t row2) noexcept
    {
        // 全入力次元にわたって内積を累積計算します。
        T acc = T{0};
        for (std::size_t d = 0; d < x1.cols(); ++d)
        {
            acc += x1(row1, d) * x2(row2, d);
        }
        return acc;
    }

    /// @brief キャッシュ済みの場合ヒープ確保なしで次元ごとの長さスケールを用いてコールバックを呼び出します。
    /// @details `cached_ls` が非空の場合（ホットパス）は直接それを使用し、単体の非キャッシュ呼び出し時のみ
    /// `k.lengthscales()` にフォールバックします。
    /// @tparam KernelT `.lengthscales()` を公開するARDカーネルリーフ型。
    /// @tparam Fn `std::span<const double>` を受け取り `std::expected<void, GprError>` を返す呼び出し可能オブジェクト。
    /// @param[in] k ARDカーネルリーフのインスタンス。
    /// @param[in] cached_ls 事前キャッシュ済みの長さスケールスパン（未キャッシュ時は空）。
    /// @param[in] fn 長さスケールスパンを受け取るコールバック。
    /// @return `fn` が返した結果。
    template <typename KernelT, typename Fn>
    [[nodiscard]] std::expected<void, GprError> with_ard_ls(
        const KernelT& k, std::span<const double> cached_ls, Fn&& fn
    )
    {
        // 事前キャッシュ済み長さスケールが与えられた場合はそれを読み込み、コンパイル済みホットパスでのヒープ確保を回避します。
        if (!cached_ls.empty())
        {
            return fn(cached_ls);
        }
        const auto fallback = k.lengthscales();
        return fn(std::span<const double>(fallback));
    }

    /// @brief Matern動径スケーリング係数の二乗 $2\nu$ を返します。
    /// @details `OneHalf -> 1`、`ThreeHalves -> 3`、`FiveHalves -> 5` に写像します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] nu Matern平滑度パラメータ。
    /// @return 動径係数の二乗 $2\nu$。
    template <KernelScalarConcept T> [[nodiscard]] constexpr T matern_scale_sq(MaternNu nu) noexcept
    {
        switch (nu)
        {
            case MaternNu::OneHalf:
                return T{1};
            case MaternNu::ThreeHalves:
                return T{3};
            case MaternNu::FiveHalves:
                return T{5};
        }
        return T{1};
    }

    /// @brief 連続スライス `src[0..len)` に対して `periodic` 動径変換を単一パス融合SIMDで `dst` へ評価します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] src 非負の二乗距離を保持する入力スライス（`dst` とのエイリアス可）。
    /// @param[out] dst Periodic カーネル値が書き込まれる出力スライス。
    /// @param[in] len スライスの要素数。
    /// @param[in] inv_two_ell2_coeff 事前計算済みの負の乗数 `-2 / ell^2`。
    /// @param[in] period 正の周期 `period > 0`。
    template <KernelScalarConcept T>
    inline void transform_periodic_d2_slice(
        const T* src, T* dst, std::size_t len, T inv_two_ell2_coeff, T period
    ) noexcept
    {
        detail::periodic_d2(src, dst, len, inv_two_ell2_coeff, period);
    }

    /// @brief 連続列スライス `col_ptr[0..len)` に対して `periodic` 動径変換をインプレースで適用します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in,out] col_ptr 非負の二乗距離を保持する連続列スライス。
    /// @param[in] len 列スライスの要素数。
    /// @param[in] inv_two_ell2_coeff 事前計算済みの負の乗数 `-2 / ell^2`。
    /// @param[in] period 正の周期 `period > 0`。
    template <KernelScalarConcept T>
    inline void transform_periodic_d2_slice_in_place(
        T* col_ptr, std::size_t len, T inv_two_ell2_coeff, T period
    ) noexcept
    {
        detail::periodic_d2_in_place(col_ptr, len, inv_two_ell2_coeff, period);
    }

    /// @brief 連続スライス `src[0..len)` に対して `rational_quadratic` 動径変換を単一パス融合SIMDで `dst`
    /// へ評価します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] src 非負の二乗距離を保持する入力スライス（`dst` とのエイリアス可）。
    /// @param[out] dst Rational Quadratic カーネル値が書き込まれる出力スライス。
    /// @param[in] len スライスの要素数。
    /// @param[in] w_scale 生の `d^2` を `w` に変換するスケール係数（既にスケーリング済みの場合は `T{1}`）。
    /// @param[in] alpha 有理二次カーネルの形状パラメータ `alpha > 0`。
    template <KernelScalarConcept T>
    inline void transform_rq_slice(const T* src, T* dst, std::size_t len, T w_scale, T alpha) noexcept
    {
        detail::rq_s2(src, dst, len, w_scale, alpha);
    }

    /// @brief 連続スライス `col_ptr[0..len)` に対して `rational_quadratic` 動径変換をインプレースで適用します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in,out] col_ptr `w >= 0`（または `w_scale` を乗じる前の `d^2`）を保持する連続列スライス。
    /// @param[in] len 列スライスの要素数。
    /// @param[in] w_scale 生の `d^2` を `w` に変換するスケール係数（既にスケーリング済みの場合は `T{1}`）。
    /// @param[in] alpha 有理二次カーネルの形状パラメータ `alpha > 0`。
    template <KernelScalarConcept T>
    inline void transform_rq_slice_in_place(T* col_ptr, std::size_t len, T w_scale, T alpha) noexcept
    {
        detail::rq_s2_in_place(col_ptr, len, w_scale, alpha);
    }

    /// @brief 点行列の特徴次元数がARDカーネルリーフと一致することを検証します。
    /// @details `x_dim != expected` の場合、`GprErrorCode::DimensionMismatch` を返します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] x_dim 入力点行列の列数。
    /// @param[in] expected ARDリーフが期待する長さスケール数。
    /// @return 一致時は空の `expected`、不一致時は次元不一致エラー。
    /// @retval GprErrorCode::DimensionMismatch `x_dim != expected` の場合。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> check_ard_dim(std::size_t x_dim, std::size_t expected)
    {
        if (x_dim != expected)
        {
            return std::unexpected(GprError::dimension_mismatch(x_dim, expected));
        }
        return {};
    }

    // --- 各演算向けのディスパッチヘルパー ---

}  // namespace cxxgpr::detail::leaf_eval_internal
