// SPDX-License-Identifier: Apache-2.0
/// @file distance_cache.cpp
/// @brief DistanceCache<T> の密二乗距離キャッシュおよびパック ARD キャッシュビルダーの実装。
/// @details 対称 n x n 二乗ユークリッド距離と下三角パック形式の次元別二乗差 (dx_d)^2 を、
/// OpenMP 列並列ループおよびオーバーフロー検査付きで計算する。
#include "cxxgpr/kernel/distance_cache.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "kernel/exp_simd.hpp"
#include "kernel/rfp_ops.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

namespace cxxgpr
{

    namespace
    {

        /// @brief 次数 `n` の距離キャッシュビルダー向けに段階的な OpenMP スレッド数を選択する。
        /// @param[in] n 行列次数。
        /// @return OpenMP プール再サイズのスラッシングを避けるため RFP 線形代数・カーネルチーム上限に一致させたスレッド数。
        [[nodiscard]] inline std::size_t distance_cache_openmp_threads(std::size_t n) noexcept
        {
            const std::size_t max_t = linalg::openmp_max_threads();
            if (max_t <= 1U)
            {
                return 1U;
            }
            if (n < 384U)
            {
                return std::min<std::size_t>(max_t, 4U);
            }
            if (n < 768U)
            {
                return std::min<std::size_t>(max_t, 8U);
            }
            return max_t;
        }

        /// @brief 点行列 x が空でなく有限値のみを含むことを検証する。
        /// @details メモリ確保前に早期失敗できるよう、列優先の列を順次走査する。
        /// @tparam T カーネルのスカラー型（double または float）。
        /// @param[in] x 形状 n x d の入力座標行列。
        /// @return 成功時は空の expected、不正入力時は GprError。
        /// @retval GprErrorCode::EmptyInput x のサイズが 0 またはデータポインタが null の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかの座標要素が NaN または無限大の場合。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_cache_points(MatrixRef<T> x)
        {
            if (x.is_empty() || x.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            // キャッシュ確保前に NaN/inf を弾くため、連続メモリ順で列を走査する。
            for (std::size_t col = 0; col < x.cols(); ++col)
            {
                const auto column = x.col(col);
                for (std::size_t row = 0; row < x.rows(); ++row)
                {
                    if (!std::isfinite(column[row]))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                }
            }
            return {};
        }

        /// @brief d * n * (n + 1) / 2 を std::size_t オーバーフロー検査付きで計算する。
        /// @details ARD キャッシュ領域の確保前に n + 1、n * (n + 1)、d * tri を個別に検査する。
        /// @param[in] n 訓練点数。
        /// @param[in] d 特徴次元数。
        /// @return パック要素の総数。オーバーフロー時は GprError。
        /// @retval GprErrorCode::SizeOverflow いずれかの中間積または和が std::size_t を超える場合。
        [[nodiscard]] std::expected<std::size_t, GprError> checked_packed_ard_len(std::size_t n, std::size_t d)
        {
            // n * (n + 1) の乗算前に n + 1 のラップアラウンドを防止する。
            if (n > (std::numeric_limits<std::size_t>::max() - 1U))
            {
                return std::unexpected(GprError::size_overflow());
            }
            auto n_times_n1 = checked_mul(n, n + 1U);
            if (!n_times_n1.has_value())
            {
                return std::unexpected(std::move(n_times_n1).error());
            }
            const std::size_t tri = *n_times_n1 / 2U;
            return checked_mul(d, tri);
        }

        /// @brief 点行列 x から対称 n x n 二乗ユークリッド距離行列を構築する。
        /// @details 各下三角要素 sum_k (x_{ik} - x_{jk})^2 を 1 回だけ計算して上下三角へミラーし、
        /// 対角成分をゼロに設定する。
        /// @tparam T カーネルのスカラー型（double または float）。
        /// @param[in] x 形状 n x d の検証済み訓練座標行列。
        /// @param[out] dst 列優先レイアウトで長さ n * n に事前確保された出力バッファ。
        template <KernelScalarConcept T> void fill_square_dist_matrix(MatrixRef<T> x, std::span<T> dst) noexcept
        {
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            MatrixMut<T> dist(dst.data(), n, n, n);
            // 大規模 n に対して面積均衡ブロックを用い、SSE2 で特徴次元ごとに連続列スライスを累積する。
            auto fill_lower_range = [&](std::size_t col_begin, std::size_t col_end)
            {
                for (std::size_t col = col_begin; col < col_end; ++col)
                {
                    dist(col, col) = T{0};
                    const std::size_t len = n - (col + 1U);
                    if (len == 0U)
                    {
                        continue;
                    }
                    T* col_ptr = dst.data() + (col * n) + (col + 1U);
                    constexpr std::size_t k_tile = 256U;
                    for (std::size_t t0 = 0U; t0 < len; t0 += k_tile)
                    {
                        const std::size_t tlen = std::min(k_tile, len - t0);
                        const std::size_t row_off = col + 1U + t0;
                        detail::set_scaled_sq_diff_slice(
                            col_ptr + t0, x.col(0U).data() + row_off, x(col, 0U), T{1}, tlen
                        );
                        std::size_t k = 1U;
                        for (; k + 4U <= d; k += 4U)
                        {
                            detail::add_scaled_sq_diff_slice_4(
                                col_ptr + t0,
                                x.col(k).data() + row_off, x(col, k), T{1},
                                x.col(k + 1U).data() + row_off, x(col, k + 1U), T{1},
                                x.col(k + 2U).data() + row_off, x(col, k + 2U), T{1},
                                x.col(k + 3U).data() + row_off, x(col, k + 3U), T{1},
                                tlen
                            );
                        }
                        for (; k < d; ++k)
                        {
                            detail::add_scaled_sq_diff_slice(
                                col_ptr + t0, x.col(k).data() + row_off, x(col, k), T{1}, tlen
                            );
                        }
                    }
                }
            };
            const std::size_t nt = (n >= 256U) ? distance_cache_openmp_threads(n) : 1U;
            if (nt > 1U)
            {
                linalg::parallel_for_lower_blocks(n, nt, fill_lower_range);
            }
            else
            {
                fill_lower_range(0U, n);
            }
            // 全行列読み出しで対称要素を参照できるよう、並列タイル化パスで下三角を上三角へミラーする。
            constexpr std::size_t k_mirror_tile = 64U;
            const std::size_t num_tiles = (n + k_mirror_tile - 1U) / k_mirror_tile;
#ifdef _OPENMP
#    pragma omp parallel for schedule(dynamic, 1) if (nt > 1U && num_tiles > 1U) num_threads(static_cast<int>(nt))
#endif
            for (std::ptrdiff_t tj_s = 0; tj_s < static_cast<std::ptrdiff_t>(num_tiles); ++tj_s)
            {
                const std::size_t j0 = static_cast<std::size_t>(tj_s) * k_mirror_tile;
                const std::size_t j1 = std::min(j0 + k_mirror_tile, n);
                for (std::size_t i0 = j0; i0 < n; i0 += k_mirror_tile)
                {
                    const std::size_t i1 = std::min(i0 + k_mirror_tile, n);
                    for (std::size_t col = j0; col < j1; ++col)
                    {
                        const std::size_t row_start = std::max(i0, col + 1U);
                        for (std::size_t row = row_start; row < i1; ++row)
                        {
                            dist(col, row) = dist(row, col);
                        }
                    }
                }
            }
        }

        /// @brief 下三角パック形式の次元別二乗差 (dx_d)^2 を構築する。
        /// @details 各次元 dim in [0, d) について、列 col が dim_base + col * (2n - col + 1) / 2 から始まる
        /// 列優先下三角パック順で n * (n + 1) / 2 個の要素を格納する。
        /// @tparam T カーネルのスカラー型（double または float）。
        /// @param[in] x 形状 n x d の検証済み訓練座標行列。
        /// @param[out] dst 長さ d * n * (n + 1) / 2 に事前確保されたパック出力バッファ。
        template <KernelScalarConcept T> void fill_packed_ard_sq_diff(MatrixRef<T> x, std::span<T> dst) noexcept
        {
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            const std::size_t per_dim = (n * (n + 1U)) / 2U;
            const std::size_t total_jobs = d * n;
            const auto jobs_s = static_cast<std::ptrdiff_t>(total_jobs);
            // 大規模多次元キャッシュで d 回のバリアの代わりに単一 OpenMP 領域を使うため、(dim, col) の作業を平坦化する。
            const std::size_t nt = ((d * per_dim) >= 32768U) ? distance_cache_openmp_threads(n) : 1U;
#ifdef _OPENMP
#    pragma omp parallel for schedule(dynamic, 16) if (nt > 1U) num_threads(static_cast<int>(nt))
#else
            (void)nt;
#endif
            for (std::ptrdiff_t job_s = 0; job_s < jobs_s; ++job_s)
            {
                const auto job = static_cast<std::size_t>(job_s);
                const std::size_t dim = job / n;
                const std::size_t s = job % n;
                const auto x_col = x.col(dim);
                RfpMut<T> dim_rfp(dst.data() + (dim * per_dim), n);
                const auto sl = detail::rfp_slice(dim_rfp, s);
                detail::set_scaled_sq_diff_slice(
                    sl.ptr, x_col.data() + sl.partner_begin, x_col[sl.anchor], T{1}, sl.len
                );
                sl.ptr[sl.diag_pos] = T{0};
            }
        }

    }  // namespace

    /// @brief キャッシュフラグとポリシーに従い、訓練点 x に対する距離キャッシュを構築する。
    /// @details 新規 DistanceCache<T> を確保し、検証とデータ構築を ensure() に委譲する。
    /// @tparam T カーネル評価のスカラー型（double または float）。
    /// @param[in] x 形状 n x d の訓練入力行列。
    /// @param[in] cache_dist 密な n x n 二乗距離行列を構築するかどうか。
    /// @param[in] cache_ard 下三角パック形式の ARD 二乗差バッファを構築するかどうか。
    /// @return 成功時は構築済み DistanceCache<T>、不正入力またはオーバーフロー時は GprError。
    /// @retval GprErrorCode::EmptyInput x が空または null の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの座標が NaN または無限大の場合。
    /// @retval GprErrorCode::SizeOverflow 要求バッファサイズが std::size_t を超える場合。
    template <KernelScalarConcept T>
    std::expected<DistanceCache<T>, GprError> DistanceCache<T>::build(
        MatrixRef<T> x, bool cache_dist, bool cache_ard
    )
    {
        DistanceCache<T> out;
        if (auto ok = out.ensure(x, cache_dist, cache_ard); !ok.has_value())
        {
            return std::unexpected(std::move(ok).error());
        }
        return out;
    }

    /// @brief 訓練点 x に対してこのキャッシュをインプレースで構築または再利用する。
    /// @details 既存のキャッシュ状態を変更する前に点の検証とバッファサイズ検査を行う。
    /// @tparam T カーネル評価のスカラー型（double または float）。
    /// @param[in] x 形状 n x d の訓練入力行列。
    /// @param[in] cache_dist 密な n x n 二乗距離行列を構築するかどうか。
    /// @param[in] cache_ard 下三角パック形式の ARD 二乗差バッファを構築するかどうか。
    /// @return 成功時は空の expected、検証またはサイズ検査失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x が空または null の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの座標が NaN または無限大の場合。
    /// @retval GprErrorCode::SizeOverflow 要求バッファサイズが std::size_t を超える場合。
    template <KernelScalarConcept T>
    std::expected<void, GprError> DistanceCache<T>::ensure(
        MatrixRef<T> x, bool cache_dist, bool cache_ard
    )
    {
        // バッファサイズ計算や状態変更の前に、入力座標と次元数を検証する。
        if (auto valid = validate_cache_points(x); !valid.has_value())
        {
            return valid;
        }

        const std::size_t n = x.rows();
        const std::size_t d = x.cols();

        std::size_t dist_len = 0;
        std::size_t ard_len = 0;
        if (cache_dist || cache_ard)
        {
            if (cache_dist)
            {
                auto n2 = checked_mul(n, n);
                if (!n2.has_value())
                {
                    return std::unexpected(std::move(n2).error());
                }
                dist_len = *n2;
            }
            if (cache_ard)
            {
                auto alen = checked_packed_ard_len(n, d);
                if (!alen.has_value())
                {
                    return std::unexpected(std::move(alen).error());
                }
                ard_len = *alen;
            }
        }

        // 次元数を確定し、各キャッシュバッファを独立に構築またはクリアする。
        num_points_ = n;
        num_dims_ = d;

        if (dist_len == 0U)
        {
            dist_.clear();
        }
        else
        {
            dist_.resize(dist_len);
            fill_square_dist_matrix(x, std::span<T>(dist_));
        }

        if (ard_len == 0U)
        {
            ard_sq_diff_.clear();
        }
        else
        {
            ard_sq_diff_.resize(ard_len);
            fill_packed_ard_sq_diff(x, std::span<T>(ard_sq_diff_));
        }

        return {};
    }

    /// @brief キャッシュ済みエントリをクリアし、保持している点数と次元数を 0 にリセットする。
    /// @details 後続の ensure() 呼び出しでメモリを再利用できるよう、要素をクリアしつつ vector の容量は保持する。
    /// @tparam T カーネル評価のスカラー型（double または float）。
    /// @return なし（void）。
    template <KernelScalarConcept T> void DistanceCache<T>::reset() noexcept
    {
        // 容量を解放せずに論理次元数をリセットし、vector をクリアする。
        num_points_ = 0;
        num_dims_ = 0;
        dist_.clear();
        ard_sq_diff_.clear();
    }

    /// @brief n x n 二乗距離行列の列優先イミュータブルビューを返す。
    /// @details 距離行列が未構築の場合は空ビューを返す。
    /// @tparam T カーネル評価のスカラー型（double または float）。
    /// @return 列優先の n x n イミュータブルビュー、または空の MatrixRef<T>。
    template <KernelScalarConcept T> MatrixRef<T> DistanceCache<T>::dist_view() const noexcept
    {
        if (dist_.empty())
        {
            return {};
        }
        return {dist_.data(), num_points_, num_points_, num_points_};
    }

    template class DistanceCache<double>;
    template class DistanceCache<float>;

}  // namespace cxxgpr
