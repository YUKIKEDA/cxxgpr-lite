// SPDX-License-Identifier: Apache-2.0
/// @file distance_cache.hpp
/// @brief 等方性カーネル評価用の事前計算済み二乗距離キャッシュ。
/// @details 最適化反復における座標の再スキャンを避けるため、密な n x n ユークリッド二乗距離行列を
/// 保持する DistanceCache<T> を定義する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"

#include <cstddef>
#include <expected>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief 学習点の事前計算済みユークリッド二乗距離キャッシュ。
    /// @details 等方性リーフ用の n x n 列優先二乗距離テーブルを保持する。
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class DistanceCache
    {
    public:
        /// @brief 未確保状態の空の距離キャッシュを構築する。
        /// @details ensure() または build() でデータが格納されるまで、
        /// 点数および次元数を 0 として初期化する。
        DistanceCache() noexcept = default;

        /// @brief 学習点 x に対する n x n 二乗距離キャッシュを構築する。
        /// @param[in] x 列優先順の形状 n x d の学習入力行列。
        /// @return 成功時は構築された DistanceCache<T>、不正な入力の場合は GprError。
        /// @retval GprErrorCode::EmptyInput x の行数または列数が 0、あるいはデータが null の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::SizeOverflow キャッシュ要素数が std::size_t をオーバーフローする場合。
        [[nodiscard]] static std::expected<DistanceCache<T>, GprError> build(MatrixRef<T> x);

        /// @brief 学習点 x に対してこのキャッシュをインプレースで構築または再利用する。
        /// @details 内部バッファを変更する前に x を検証する。
        /// @param[in] x 列優先順の形状 n x d の学習入力行列。
        /// @return 成功時は空の expected、x が不正または確保サイズがオーバーフローした場合は GprError。
        /// @retval GprErrorCode::EmptyInput x の行数または列数が 0、あるいはデータが null の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::SizeOverflow キャッシュ要素数が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<void, GprError> ensure(MatrixRef<T> x);

        /// @brief キャッシュ済みエントリをクリアし、保持している点数および次元数を 0 にリセットする。
        /// @details 論理的な内容をクリアしつつ、再利用のためにベクタの容量は保持する。
        void reset() noexcept;

        /// @brief キャッシュが表す学習点数を返す。
        /// @return 学習点数 n。
        [[nodiscard]] std::size_t num_points() const noexcept { return num_points_; }

        /// @brief キャッシュが表す入力次元数を返す。
        /// @return 入力特徴量の次元数 d。
        [[nodiscard]] std::size_t num_dims() const noexcept { return num_dims_; }

        /// @brief 密な二乗距離行列が構築されている場合に true を返す。
        /// @return dist_view() が有効な n x n キャッシュ済み距離を指す場合は true。
        [[nodiscard]] bool has_dist() const noexcept { return !dist_.empty(); }

        /// @brief n x n 二乗距離行列への不変な列優先ビューを返す。
        /// @details has_dist() が false の場合は空のビューを返す。
        /// @return キャッシュ済みユークリッド二乗距離に対する不変な n x n 列優先ビュー。
        [[nodiscard]] MatrixRef<T> dist_view() const noexcept;

    private:
        /// @brief キャッシュが現在表している学習点数 n。
        std::size_t num_points_ = 0;
        /// @brief キャッシュが現在表している入力特徴量次元数 d。
        std::size_t num_dims_ = 0;
        /// @brief 点対間のユークリッド二乗距離を保持する列優先の密な n x n バッファ。
        std::vector<T> dist_;
    };

    extern template class DistanceCache<double>;
    extern template class DistanceCache<float>;

}  // namespace cxxgpr
