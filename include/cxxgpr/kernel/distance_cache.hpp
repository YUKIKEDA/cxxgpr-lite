// SPDX-License-Identifier: Apache-2.0
/// @file distance_cache.hpp
/// @brief カーネル評価用の事前計算済み二乗距離およびパック済み ARD 差分キャッシュ。
/// @details 最適化反復における座標の再スキャンを避けるため、密な n x n ユークリッド二乗距離行列と
/// 下三角にパックされた次元ごとの二乗差分 (dx_d)^2 を保持する DistanceCache<T> を定義する。
/// 
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief 学習点の事前計算済みユークリッド二乗距離およびパック済み ARD 二乗差分。
    /// @details 等方性リーフ用の任意な n x n 列優先二乗距離テーブルと、ARD リーフ用の
    /// サイズ d * n * (n + 1) / 2 の任意なパック済み下三角次元別 (dx_d)^2 バッファを保持する。
    /// 
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class DistanceCache
    {
    public:
        /// @brief 未確保状態の空の距離キャッシュを構築する。
        /// @details ensure() または build() でデータが格納されるまで、
        /// 点数および次元数を 0 として初期化する。
        DistanceCache() noexcept = default;

        /// @brief キャッシュフラグおよびポリシーに従い、学習点 x に対する距離キャッシュを構築する。
        /// @details x を検証し、ポリシーが Cached の場合に要求された距離バッファおよび/または ARD バッファを構築する。
        /// @param[in] x 列優先順の形状 n x d の学習入力行列。
        /// @param[in] cache_dist 密な n x n 二乗距離行列を構築するかどうか。
        /// @param[in] cache_ard パック済み下三角 ARD 二乗差分配列を構築するかどうか。
        /// @return 成功時は構築された DistanceCache<T>、不正な入力の場合は GprError。
        /// @retval GprErrorCode::EmptyInput x の行数または列数が 0、あるいはデータが null の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::SizeOverflow キャッシュ要素数が std::size_t をオーバーフローする場合。
        [[nodiscard]] static std::expected<DistanceCache<T>, GprError> build(
            MatrixRef<T> x, bool cache_dist, bool cache_ard
        );

        /// @brief 学習点 x に対してこのキャッシュをインプレースで構築または再利用する。
        /// @details 内部バッファを変更する前に x を検証する。ポリシーが Uncached またはフラグが
        /// false の場合、対応する内部ベクタはクリアされる。
        /// @param[in] x 列優先順の形状 n x d の学習入力行列。
        /// @param[in] cache_dist 密な n x n 二乗距離行列を構築するかどうか。
        /// @param[in] cache_ard パック済み下三角 ARD 二乗差分配列を構築するかどうか。
        /// @return 成功時は空の expected、x が不正または確保サイズがオーバーフローした場合は GprError。
        /// @retval GprErrorCode::EmptyInput x の行数または列数が 0、あるいはデータが null の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::SizeOverflow キャッシュ要素数が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<void, GprError> ensure(
            MatrixRef<T> x, bool cache_dist, bool cache_ard
        );

        /// @brief キャッシュ済みエントリをクリアし、保持している点数および次元数を 0 にリセットする。
        /// @details 論理的な内容をクリアしつつ、再利用のためにベクタの容量は保持する。
        void reset() noexcept;

        /// @brief キャッシュが表す学習点数を返す。
        /// @details 最後に成功した ensure() または build() の x.rows() に等しく、リセット時は 0 となる。
        /// @return 学習点数 n。
        [[nodiscard]] std::size_t num_points() const noexcept { return num_points_; }

        /// @brief キャッシュが表す入力次元数を返す。
        /// @details 最後に成功した ensure() または build() の x.cols() に等しく、リセット時は 0 となる。
        /// @return 入力特徴量の次元数 d。
        [[nodiscard]] std::size_t num_dims() const noexcept { return num_dims_; }

        /// @brief 密な二乗距離行列が構築されている場合に true を返す。
        /// @details 内部の n x n 二乗距離ストレージが空でないかを確認する。
        /// @return dist_view() が有効な n x n キャッシュ済み距離を指す場合は true。
        [[nodiscard]] bool has_dist() const noexcept { return !dist_.empty(); }

        /// @brief パック済み下三角 ARD 二乗差分配列が構築されている場合に true を返す。
        /// @details 内部の d * n * (n + 1) / 2 ARD ストレージが空でないかを確認する。
        /// @return ard_packed() が有効なパック済み次元別二乗差分を指す場合は true。
        [[nodiscard]] bool has_ard() const noexcept { return !ard_sq_diff_.empty(); }

        /// @brief n x n 二乗距離行列への不変な列優先ビューを返す。
        /// @details has_dist() が false の場合は空のビューを返す。
        /// @return キャッシュ済みユークリッド二乗距離に対する不変な n x n 列優先ビュー。
        [[nodiscard]] MatrixRef<T> dist_view() const noexcept;

        /// @brief n x n 二乗距離行列への可変な列優先ビューを返す。
        /// @details has_dist() が false の場合は空のビューを返す。
        /// @return キャッシュ済みユークリッド二乗距離に対する可変な n x n 列優先ビュー。
        [[nodiscard]] MatrixMut<T> dist_mut() noexcept;

        /// @brief パック済み下三角 ARD 二乗差分に対する不変なスパンを返す。
        /// @details レイアウトは長さ n * (n + 1) / 2 の連続した d 個の次元ブロックで構成され、各ブロックは
        /// 列優先の下三角要素（row >= col）を col * (2n - col + 1) / 2 + (row - col) に格納する。
        /// @return 長さ d * n * (n + 1) / 2 の不変スパン（未構築の場合は空）。
        [[nodiscard]] std::span<const T> ard_packed() const noexcept { return ard_sq_diff_; }

    private:
        /// @brief キャッシュが現在表している学習点数 n。
        std::size_t num_points_ = 0;
        /// @brief キャッシュが現在表している入力特徴量次元数 d。
        std::size_t num_dims_ = 0;
        /// @brief 点対間のユークリッド二乗距離を保持する列優先の密な n x n バッファ。
        std::vector<T> dist_;
        /// @brief 長さ d * n * (n + 1) / 2 のパック済み下三角次元別 (dx_d)^2 バッファ。
        std::vector<T> ard_sq_diff_;
    };

    extern template class DistanceCache<double>;
    extern template class DistanceCache<float>;

}  // namespace cxxgpr
