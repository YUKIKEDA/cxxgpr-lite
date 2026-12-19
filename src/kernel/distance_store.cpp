// SPDX-License-Identifier: Apache-2.0
/// @file distance_store.cpp
/// @brief CheckedDistanceStore、シングルパス距離検証・tidy 修復、パッキング、および倍精度昇格の実装。

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_simd.hpp"
#include "kernel/distance_desc.hpp"
#include "kernel/distance_internal.hpp"
#include "kernel/rfp_ops.hpp"

namespace cxxgpr
{
    /// @brief 検証済み内部状態から `CheckedDistanceStore<T>` を構築する。
    /// @details `DistanceStoreBuilder::build` から呼び出される内部コンストラクタ。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] impl 検証済み距離ストア状態への参照カウント付きポインタ。
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>::CheckedDistanceStore(std::shared_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief `CheckedDistanceStore<T>` を破棄し、共有内部参照を解放する。
    /// @details `CheckedDistanceStore<T>::Impl` が完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    template <KernelScalarConcept T> CheckedDistanceStore<T>::~CheckedDistanceStore() = default;

    /// @brief 共有ストアポインタを移譲して `CheckedDistanceStore<T>` をムーブ構築する。
    /// @details デフォルトのムーブがハンドルを破棄・再配置できるよう、`CheckedDistanceStore<T>::Impl` が
    /// 完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other ムーブ元のストアインスタンス。
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>::CheckedDistanceStore(CheckedDistanceStore&& other) noexcept = default;

    /// @brief 共有ストアポインタを移譲して `CheckedDistanceStore<T>` をムーブ代入する。
    /// @details `CheckedDistanceStore<T>::Impl` が完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other ムーブ元のストアインスタンス。
    /// @return このストアへの参照。
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>& CheckedDistanceStore<T>::operator=(CheckedDistanceStore&& other) noexcept = default;

    /// @brief 不変の検証済みテーブルを $O(1)$ 時間で共有して `CheckedDistanceStore<T>` をコピー構築する。
    /// @details `CheckedDistanceStore<T>::Impl` が完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other コピー元のストアインスタンス。
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>::CheckedDistanceStore(const CheckedDistanceStore& other) noexcept = default;

    /// @brief 不変の検証済みテーブルを $O(1)$ 時間で共有して `CheckedDistanceStore<T>` をコピー代入する。
    /// @details `CheckedDistanceStore<T>::Impl` が完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other コピー元のストアインスタンス。
    /// @return このストアへの参照。
    template <KernelScalarConcept T>
    CheckedDistanceStore<T>& CheckedDistanceStore<T>::operator=(const CheckedDistanceStore& other) noexcept = default;

    /// @brief 格納されている各二乗距離ブロックの行数を返す。
    /// @details 正方ストアでは訓練点数、クロスストアでは第 1 点集合のサイズ、
    /// ムーブ済みストアでは `0` となる。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 行数 `n_rows`。
    template <KernelScalarConcept T> std::size_t CheckedDistanceStore<T>::rows() const noexcept
    {
        return impl_ ? impl_->n_rows : 0U;
    }

    /// @brief 格納されている各二乗距離ブロックの列数を返す。
    /// @details 正方ストアでは訓練点数、クロスストアではクエリ点集合のサイズ、
    /// ムーブ済みストアでは `0` となる。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 列数 `n_cols`。
    template <KernelScalarConcept T> std::size_t CheckedDistanceStore<T>::cols() const noexcept
    {
        return impl_ ? impl_->n_cols : 0U;
    }

    /// @brief このストアが正方の訓練距離ブロックを保持している場合 true を返す。
    /// @details `prepare_square` の出力と矩形 `prepare_cross` の出力を区別する。ムーブ済みの場合は
    /// false を返す。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 正方訓練ストアなら true、矩形クロスストアまたはムーブ済みなら false。
    template <KernelScalarConcept T> bool CheckedDistanceStore<T>::is_square() const noexcept
    {
        return impl_ && impl_->square;
    }

    // --- CompiledDistanceKernel<T>::Impl ---

    /// @brief 外部提供距離と座標を混在させたコンパイル済みカーネルの PIMPL 状態。
    /// @details ゼロアロケーションの評価・勾配・ヘシアン計算を支援するため、平坦化された加算・乗算 AST ノード、
    /// パラメータ束縛、距離スロット記述子、およびキャッシュ済み ARD 長さスケールを保持する。
    /// @tparam T スカラー型（@c double または @c float）。

    namespace
    {
        /// @brief 対称性検証時に使用するタイル次元（上下三角タイルが L1D キャッシュに収まる 32x32）。
        constexpr std::size_t k_pair_tile = 32U;

        /// @brief 有限の @c double 値 @p val を @p T に縮小変換し、オーバーフロー時は座標付きでエラーを報告する。
        /// @tparam T 格納先スカラー型（@c double または @c float）。
        /// @param[in] val キャスト対象の修復済み非負二乗距離値。
        /// @param[in] slot エラー診断コンテキスト用の任意パックスロットインデックス。
        /// @param[in] dim エラー診断コンテキスト用の任意 ARD 次元インデックス。
        /// @param[in] row @p val が位置する行列の行インデックス。
        /// @param[in] col @p val が位置する行列の列インデックス。
        /// @return 成功時は @p T 型へキャストされた値、非有限オーバーフロー時は @c GprError::invalid_distance。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<T, GprError> checked_cast(
            double val,
            std::optional<std::size_t> slot,
            std::optional<std::size_t> dim,
            std::size_t row,
            std::size_t col
        )
        {
            const auto cast = static_cast<T>(val);
            if (!std::isfinite(cast))
            {
                return std::unexpected(
                    GprError::invalid_distance(slot, dim, std::pair{row, col}, "value overflows storage scalar range")
                );
            }
            return cast;
        }

        /// @brief `src` の有限性を検査し、列並列に絶対値最大値を計算する。
        /// @tparam SrcT 入力スカラー型（@c double または @c float）。
        /// @param[in] src 列優先の行列ビュー。
        /// @param[out] out_max_abs 全要素が有限な場合の全要素にわたる `std::abs` の最大値。
        /// @return 全要素が有限であれば `true`、そうでなければ `false`。
        template <typename SrcT>
        [[nodiscard]] bool scan_max_abs_and_finite(MatrixRef<SrcT> src, double& out_max_abs) noexcept
        {
            const std::size_t n_rows = src.rows();
            const std::size_t n_cols = src.cols();
            double max_abs = 0.0;

            if ((n_rows * n_cols) >= 65536U)
            {
#ifdef _OPENMP
                const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
                std::atomic<bool> finite_failed{false};
#    pragma omp parallel shared(src, max_abs, finite_failed, n_rows, cols_s)
                {
                    double local_max = 0.0;
#    pragma omp for schedule(static)
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        if (finite_failed.load(std::memory_order_relaxed))
                        {
                            continue;
                        }
                        const auto col = static_cast<std::size_t>(col_s);
                        const SrcT* const col_ptr = &src(0U, col);
                        if (!detail::all_finite_simd(col_ptr, n_rows))
                        {
                            finite_failed.store(true, std::memory_order_relaxed);
                            continue;
                        }
                        for (std::size_t row = 0U; row < n_rows; ++row)
                        {
                            local_max = std::max(local_max, static_cast<double>(std::abs(col_ptr[row])));
                        }
                    }
#    pragma omp critical
                    {
                        max_abs = std::max(max_abs, local_max);
                    }
                }
                if (finite_failed.load(std::memory_order_relaxed))
                {
                    return false;
                }
#else
                for (std::size_t col = 0U; col < n_cols; ++col)
                {
                    const SrcT* const col_ptr = &src(0U, col);
                    if (!detail::all_finite_simd(col_ptr, n_rows))
                    {
                        return false;
                    }
                    for (std::size_t row = 0U; row < n_rows; ++row)
                    {
                        max_abs = std::max(max_abs, static_cast<double>(std::abs(col_ptr[row])));
                    }
                }
#endif
                out_max_abs = max_abs;
                return true;
            }

            for (std::size_t col = 0U; col < n_cols; ++col)
            {
                const SrcT* const col_ptr = &src(0U, col);
                if (!detail::all_finite_simd(col_ptr, n_rows))
                {
                    return false;
                }
                for (std::size_t row = 0U; row < n_rows; ++row)
                {
                    max_abs = std::max(max_abs, static_cast<double>(std::abs(col_ptr[row])));
                }
            }
            out_max_abs = max_abs;
            return true;
        }

        /// @brief 失敗した正方距離行列に対して、正規の最初の `GprError` を逐次的に特定する。
        /// @details 任意のスレッド数にわたって決定的なエラー優先順（`non-finite` > `negative` > `nonzero diagonal` >
        /// `asymmetry` > `overflow`）を保持する。
        /// @tparam SrcT 入力スカラー型（`double` または `float`）。
        /// @tparam DstT 格納先スカラー型（`double` または `float`）。
        /// @param[in] src 入力の正方二乗距離行列ビュー。
        /// @param[in] tidy_tol 微小な負値・対角誤差・非対称性の修復を有効にする任意の相対許容誤差。
        /// @param[in] slot_idx エラー診断用のパックスロットインデックス。
        /// @param[in] dim_idx エラー診断用の任意 ARD 次元インデックス。
        /// @return 最初の違反要素を特定する正規の `GprError`。
        /// @brief スケール済み tidy 許容誤差 `*tidy_tol * max_abs` を計算・検証し、double オーバーフローを拒否する。
        /// @param[in] tidy_tol 任意の相対 tidy 許容誤差。
        /// @param[in] max_abs ブロック内の有限な距離要素の絶対値最大値。
        /// @param[in] slot_idx エラー診断用のパックスロットインデックス。
        /// @param[in] dim_idx エラー診断用の任意 ARD 次元インデックス。
        /// @return スケール済み絶対許容誤差（tidy 無効時は `0.0`）、オーバーフロー時は `InvalidDistance`。
        [[nodiscard]] std::expected<double, GprError> compute_tidy_tol(
            std::optional<double> tidy_tol,
            double max_abs,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx
        )
        {
            if (!tidy_tol.has_value())
            {
                return 0.0;
            }
            const double tol = *tidy_tol * max_abs;
            if (!std::isfinite(tol))
            {
                return std::unexpected(
                    GprError::invalid_distance(slot_idx, dim_idx, std::pair{0U, 0U}, "tidy tolerance overflow")
                );
            }
            return tol;
        }

        /// @brief 中間値 `(b - a)` のオーバーフローを起こさずに、ほぼ等しい 2 つの有限距離要素を対称化する。
        /// @param[in] a 下三角要素 `(i, j)`。
        /// @param[in] b 上三角要素 `(j, i)`。
        /// @return `0.0` 以上にクランプされた非負の中点値。
        [[nodiscard]] double safe_tidy_mean(double a, double b) noexcept
        {
            const double mean = (a == b) ? a : ((a * 0.5) + (b * 0.5));
            return std::max(0.0, mean);
        }

        /// @brief 失敗した正方距離行列に対して、正規の最初の `GprError` を逐次的に特定する。
        /// @tparam SrcT 入力スカラー型（`double` または `float`）。
        /// @tparam DstT 格納先スカラー型（`double` または `float`）。
        /// @param[in] src 入力の正方二乗距離行列ビュー。
        /// @param[in] tidy_tol 微小な負値・対角誤差・非対称性の修復を有効にする任意の相対許容誤差。
        /// @param[in] slot_idx エラー診断用のパックスロットインデックス。
        /// @param[in] dim_idx エラー診断用の任意 ARD 次元インデックス。
        /// @return 最初の違反要素を特定する正規の `GprError`。
        /// @brief @p src の非有限要素を走査し、実効 tidy 許容誤差を計算する。
        template <typename SrcT>
        [[nodiscard]] std::expected<double, GprError> diagnose_finiteness_and_tol(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx
        )
        {
            const std::size_t n_rows = src.rows();
            const std::size_t n_cols = src.cols();
            double max_abs = 0.0;
            for (std::size_t col = 0U; col < n_cols; ++col)
            {
                for (std::size_t row = 0U; row < n_rows; ++row)
                {
                    const auto v = static_cast<double>(src(row, col));
                    if (!std::isfinite(v))
                    {
                        return std::unexpected(
                            GprError::invalid_distance(slot_idx, dim_idx, std::pair{row, col}, "distance is not finite")
                        );
                    }
                    max_abs = std::max(std::abs(v), max_abs);
                }
            }
            return compute_tidy_tol(tidy_tol, max_abs, slot_idx, dim_idx);
        }

        /// @brief 下三角の非対角ペアをタイル順に走査し、エラーがあれば最初のエラーを返す。
        /// @tparam Fn 呼び出し可能オブジェクト型。
        /// @param[in] n 標本数または正方行列の次数。
        /// @param[in] check_pair `check_pair` パラメータ。
        /// @return `find_tiled_pair_error` の計算結果。
        template <typename Fn>
        [[nodiscard]] std::optional<GprError> find_tiled_pair_error(std::size_t n, Fn&& check_pair)
        {
            for (std::size_t j0 = 0U; j0 < n; j0 += k_pair_tile)
            {
                const std::size_t j1 = std::min(j0 + k_pair_tile, n);
                for (std::size_t i0 = j0; i0 < n; i0 += k_pair_tile)
                {
                    const std::size_t i1 = std::min(i0 + k_pair_tile, n);
                    for (std::size_t j = j0; j < j1; ++j)
                    {
                        for (std::size_t i = std::max(i0, j + 1U); i < i1; ++i)
                        {
                            if (auto err = check_pair(i, j); err.has_value())
                            {
                                return err;
                            }
                        }
                    }
                }
            }
            return std::nullopt;
        }

        /// @brief 失敗した距離ブロック（正方または矩形）に対して、正規の最初の `GprError` を逐次的に特定する。
        /// @tparam SrcT 入力ソース要素のスカラー型。
        /// @tparam DstT 出力先要素のスカラー型。
        /// @param[in] src 入力データまたは距離ソース。
        /// @param[in] tidy_tol `tidy_tol` パラメータ。
        /// @param[in] slot_idx `slot_idx` パラメータ。
        /// @param[in] dim_idx `dim_idx` パラメータ。
        /// @param[in] is_square `is_square` パラメータ。
        /// @return `diagnose_block_error` の計算結果。
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] GprError diagnose_block_error(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool is_square
        )
        {
            const auto tol_exp = diagnose_finiteness_and_tol<SrcT>(src, tidy_tol, slot_idx, dim_idx);
            if (!tol_exp.has_value())
            {
                return tol_exp.error();
            }
            const double tol = *tol_exp;
            const bool has_tidy = tidy_tol.has_value();

            if (!is_square)
            {
                const std::size_t n_rows = src.rows();
                const std::size_t n_cols = src.cols();
                for (std::size_t col = 0U; col < n_cols; ++col)
                {
                    for (std::size_t row = 0U; row < n_rows; ++row)
                    {
                        const auto v = static_cast<double>(src(row, col));
                        if (!has_tidy && v < 0.0)
                        {
                            return GprError::invalid_distance(
                                slot_idx, dim_idx, std::pair{row, col}, "distance is negative"
                            );
                        }
                        if (has_tidy && v < -tol)
                        {
                            return GprError::invalid_distance(
                                slot_idx, dim_idx, std::pair{row, col}, "negative distance exceeds tidy tolerance"
                            );
                        }
                        if (auto cast = checked_cast<DstT>(std::max(0.0, v), slot_idx, dim_idx, row, col);
                            !cast.has_value())
                        {
                            return std::move(cast).error();
                        }
                    }
                }
                return GprError::invalid_distance(slot_idx, dim_idx, std::pair{0U, 0U}, "invalid squared distance");
            }

            const std::size_t n = src.rows();
            if (!has_tidy)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    const auto diag = static_cast<double>(src(col, col));
                    if (diag < 0.0)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{col, col}, "distance is negative"
                        );
                    }
                    if (diag != 0.0)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{col, col}, "diagonal must be zero"
                        );
                    }
                }
                if (auto err = find_tiled_pair_error(
                        n,
                        [&](std::size_t i, std::size_t j) -> std::optional<GprError>
                {
                    const auto a = static_cast<double>(src(i, j));
                    const auto b = static_cast<double>(src(j, i));
                    if (a < 0.0)
                    {
                        return GprError::invalid_distance(slot_idx, dim_idx, std::pair{i, j}, "distance is negative");
                    }
                    if (b < 0.0)
                    {
                        return GprError::invalid_distance(slot_idx, dim_idx, std::pair{j, i}, "distance is negative");
                    }
                    if (a != b)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{i, j}, "square distance matrix is not symmetric"
                        );
                    }
                    return std::nullopt;
                }
                    );
                    err.has_value())
                {
                    return std::move(*err);
                }
            }
            else
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    for (std::size_t row = 0U; row < n; ++row)
                    {
                        if (static_cast<double>(src(row, col)) < -tol)
                        {
                            return GprError::invalid_distance(
                                slot_idx, dim_idx, std::pair{row, col}, "negative distance exceeds tidy tolerance"
                            );
                        }
                    }
                    if (std::abs(static_cast<double>(src(col, col))) > tol)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{col, col}, "nonzero diagonal exceeds tidy tolerance"
                        );
                    }
                }
                if (auto err = find_tiled_pair_error(
                        n,
                        [&](std::size_t i, std::size_t j) -> std::optional<GprError>
                {
                    const auto a = static_cast<double>(src(i, j));
                    const auto b = static_cast<double>(src(j, i));
                    if (std::abs(a - b) > tol)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{i, j}, "asymmetry exceeds tidy tolerance"
                        );
                    }
                    return std::nullopt;
                }
                    );
                    err.has_value())
                {
                    return std::move(*err);
                }
            }
            for (std::size_t j = 0U; j < n; ++j)
            {
                for (std::size_t i = j + 1U; i < n; ++i)
                {
                    const double repaired =
                        safe_tidy_mean(static_cast<double>(src(i, j)), static_cast<double>(src(j, i)));
                    if (auto cast = checked_cast<DstT>(repaired, slot_idx, dim_idx, i, j); !cast.has_value())
                    {
                        return std::move(cast).error();
                    }
                }
            }
            return GprError::invalid_distance(slot_idx, dim_idx, std::pair{0U, 0U}, "invalid squared distance");
        }

        /// @brief @p tidy_tol が有効な場合に @p src から tidy 許容誤差を計算し、無効時は 0.0 を返す。
        /// @tparam SrcT 入力ソース要素のスカラー型。
        /// @tparam DstT 出力先要素のスカラー型。
        /// @param[in] src 入力データまたは距離ソース。
        /// @param[in] tidy_tol `tidy_tol` パラメータ。
        /// @param[in] slot_idx `slot_idx` パラメータ。
        /// @param[in] dim_idx `dim_idx` パラメータ。
        /// @param[in] is_square `is_square` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<double, GprError> prepare_tidy_tol(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool is_square
        )
        {
            if (!tidy_tol.has_value())
            {
                return 0.0;
            }
            double max_abs = 0.0;
            if (!scan_max_abs_and_finite<SrcT>(src, max_abs))
            {
                return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, is_square));
            }
            return compute_tidy_tol(tidy_tol, max_abs, slot_idx, dim_idx);
        }

        /// @brief 正方二乗距離ブロックを検証し、必要に応じて（パックまたは密形式で）@p dst に書き込む。
        /// @details 融合 SIMD/OpenMP 検証とタイルブロッキングを使用し、@c assume_valid 下での値走査スキップに対応し、
        /// ゼロコピー借用が有効な場合は出力先への書き込みを省略する。
        /// @tparam SrcT 入力スカラー型（@c double または @c float）。
        /// @tparam DstT 格納先スカラー型（@c double または @c float）。
        /// @param[in] src 入力の正方二乗距離行列ビュー。
        /// @param[in] tidy_tol 微小な負値・対角誤差・非対称性の修復を有効にする任意の相対許容誤差。
        /// @param[in] slot_idx エラー診断用のパックスロットインデックス。
        /// @param[in] dim_idx エラー診断用の任意 ARD 次元インデックス。
        /// @param[in] pack_lower @c true なら下三角パックを追記、そうでなければ全 @c n x n にリサイズしてミラーする。
        /// @param[in] skip_value_checks @c true なら要素検証走査を省略する（`assume_valid`）。
        /// @param[in,out] dst 出力先の下三角パック格納ベクタ。
        /// @return 成功時は空の expected、不正要素またはオーバーフロー時はそれを記述する @c GprError。
        /// @param[out] out_ptr `out_ptr` パラメータ。
        /// @param[in] allow_inner_omp `allow_inner_omp` パラメータ。
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<void, GprError> validate_and_pack_square_into(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool skip_value_checks,
            DstT* out_ptr,
            bool allow_inner_omp
        )
        {
            const std::size_t n = src.rows();
            const bool is_odd = (n & 1U) != 0U;
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t ldarf = is_odd ? n : (n + 1U);
            DstT* const a11 = is_odd ? out_ptr : (out_ptr + 1U);
            DstT* const t22 = is_odd ? (out_ptr + n) : out_ptr;

            if (skip_value_checks)
            {
                RfpMut<DstT> out_rfp(out_ptr, n);
                const auto copy_slice = [&](std::size_t si) noexcept
                {
                    const auto sl = detail::rfp_slice(out_rfp, si);
                    const SrcT* const col_ptr = &src(sl.partner_begin, sl.anchor);
                    for (std::size_t p = 0U; p < sl.len; ++p)
                    {
                        sl.ptr[p] = static_cast<DstT>(col_ptr[p]);
                    }
                    sl.ptr[sl.diag_pos] = DstT{0};
                };
                if (allow_inner_omp && n >= 128U)
                {
                    const auto n_s = static_cast<std::ptrdiff_t>(n);
#ifdef _OPENMP
#    pragma omp parallel for schedule(guided)
#endif
                    for (std::ptrdiff_t si = 0; si < n_s; ++si)
                    {
                        copy_slice(static_cast<std::size_t>(si));
                    }
                }
                else
                {
                    for (std::size_t si = 0U; si < n; ++si)
                    {
                        copy_slice(si);
                    }
                }
                return {};
            }

            const auto tol_exp = prepare_tidy_tol<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, true);
            if (!tol_exp.has_value())
            {
                return std::unexpected(tol_exp.error());
            }
            const double tol = *tol_exp;
            const bool has_tidy = tidy_tol.has_value();
            std::atomic<bool> failed{false};

            auto check_and_convert = [&](double a, double b, DstT& val) noexcept -> bool
            {
                if (!has_tidy)
                {
                    if (!(a >= 0.0) || a != b || !std::isfinite(a))
                    {
                        return false;
                    }
                    val = (a == 0.0) ? DstT{0} : static_cast<DstT>(a);
                }
                else
                {
                    if (a < -tol || b < -tol || std::abs(a - b) > tol)
                    {
                        return false;
                    }
                    const double repaired = safe_tidy_mean(a, b);
                    val = (repaired == 0.0) ? DstT{0} : static_cast<DstT>(repaired);
                }
                if constexpr (!std::same_as<DstT, double>)
                {
                    if (!std::isfinite(val))
                    {
                        return false;
                    }
                }
                return true;
            };

            // 対角チェックとゼロ初期化
            for (std::size_t j = 0U; j < n1; ++j)
            {
                const auto diag = static_cast<double>(src(j, j));
                const bool diag_ok = has_tidy ? (std::abs(diag) <= tol) : (std::isfinite(diag) && diag == 0.0);
                if (!diag_ok)
                {
                    return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, true));
                }
                a11[(j * ldarf) + j] = DstT{0};
            }
            for (std::size_t j = n1; j < n; ++j)
            {
                const auto diag = static_cast<double>(src(j, j));
                const bool diag_ok = has_tidy ? (std::abs(diag) <= tol) : (std::isfinite(diag) && diag == 0.0);
                if (!diag_ok)
                {
                    return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, true));
                }
                t22[((j - n1) * ldarf) + (j - n1)] = DstT{0};
            }

            // 前半 (j < n1, i > j): RFP 列方向へ単位ストライド書き込み
            auto process_lower_half = [&](std::size_t col_begin, std::size_t col_end)
            {
                if (failed.load(std::memory_order_relaxed))
                {
                    return;
                }
                for (std::size_t j0 = col_begin; j0 < col_end; j0 += k_pair_tile)
                {
                    const std::size_t j1 = std::min(j0 + k_pair_tile, col_end);
                    for (std::size_t i0 = j0; i0 < n; i0 += k_pair_tile)
                    {
                        const std::size_t i1 = std::min(i0 + k_pair_tile, n);
                        for (std::size_t j = j0; j < j1; ++j)
                        {
                            const SrcT* const col_j = &src(0U, j);
                            DstT* const dst_col = a11 + (j * ldarf);
                            const std::size_t ibeg = std::max(i0, j + 1U);
                            for (std::size_t i = ibeg; i < i1; ++i)
                            {
                                DstT val{0};
                                if (!check_and_convert(
                                        static_cast<double>(col_j[i]), static_cast<double>(src(j, i)), val
                                    ))
                                {
                                    failed.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                dst_col[i] = val;
                            }
                        }
                    }
                }
            };

            // 後半 (n1 <= j < i < n): 上三角転置ブロック列 (i - n1) へ単位ストライド書き込み
            auto process_upper_half = [&](std::size_t row_begin, std::size_t row_end)
            {
                if (failed.load(std::memory_order_relaxed))
                {
                    return;
                }
                for (std::size_t i0 = row_begin; i0 < row_end; i0 += k_pair_tile)
                {
                    const std::size_t i1 = std::min(i0 + k_pair_tile, row_end);
                    for (std::size_t j0 = n1; j0 < i1; j0 += k_pair_tile)
                    {
                        const std::size_t j1 = std::min(j0 + k_pair_tile, i1);
                        for (std::size_t i = std::max(i0, j0 + 1U); i < i1; ++i)
                        {
                            const SrcT* const col_i = &src(0U, i);
                            DstT* const dst_col = t22 + ((i - n1) * ldarf);
                            const std::size_t jend = std::min(j1, i);
                            for (std::size_t j = j0; j < jend; ++j)
                            {
                                DstT val{0};
                                if (!check_and_convert(
                                        static_cast<double>(src(i, j)), static_cast<double>(col_i[j]), val
                                    ))
                                {
                                    failed.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                dst_col[j - n1] = val;
                            }
                        }
                    }
                }
            };

            if (allow_inner_omp && n >= 128U)
            {
                linalg::parallel_for_lower_blocks(n1, 0U, process_lower_half);
                if (!failed.load(std::memory_order_relaxed) && n > n1)
                {
                    const auto rem = static_cast<std::ptrdiff_t>(n - n1);
#ifdef _OPENMP
#    pragma omp parallel for schedule(guided)
#endif
                    for (std::ptrdiff_t off = 0; off < rem; off += static_cast<std::ptrdiff_t>(k_pair_tile))
                    {
                        const std::size_t rb = n1 + static_cast<std::size_t>(off);
                        const std::size_t re = std::min(rb + k_pair_tile, n);
                        process_upper_half(rb, re);
                    }
                }
            }
            else
            {
                process_lower_half(0U, n1);
                if (!failed.load(std::memory_order_relaxed) && n > n1)
                {
                    process_upper_half(n1, n);
                }
            }

            if (failed.load(std::memory_order_relaxed))
            {
                return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, true));
            }
            return {};
        }

        /// @brief `validate_and_pack_square_block` を実行する。
        /// @tparam SrcT 入力ソース要素のスカラー型。
        /// @tparam DstT 出力先要素のスカラー型。
        /// @param[in] src 入力データまたは距離ソース。
        /// @param[in] tidy_tol `tidy_tol` パラメータ。
        /// @param[in] slot_idx `slot_idx` パラメータ。
        /// @param[in] dim_idx `dim_idx` パラメータ。
        /// @param[in] skip_value_checks `skip_value_checks` パラメータ。
        /// @param[out] dst 書き込み先の出力ビューまたは領域。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<void, GprError> validate_and_pack_square_block(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool skip_value_checks,
            detail::UninitVector<DstT>& dst
        )
        {
            const std::size_t n = src.rows();
            const auto per_dim_exp = packed_len(n);
            if (!per_dim_exp.has_value())
            {
                return std::unexpected(std::move(per_dim_exp).error());
            }
            const std::size_t base_offset = dst.size();
            dst.resize(base_offset + *per_dim_exp);
            return validate_and_pack_square_into<SrcT, DstT>(
                src, tidy_tol, slot_idx, dim_idx, skip_value_checks, dst.data() + base_offset, true
            );
        }

        /// @brief 矩形クロス二乗距離ブロックを検証し、必要に応じて @p dst に要素を追記する。
        /// @details SIMD 有限性検証と OpenMP 列並列の検査・変換を実行し（@c assume_valid 下では要素走査を省略）、
        /// ゼロコピー借用が有効な場合は出力先への書き込みを省略する。
        /// @tparam SrcT 入力スカラー型（@c double または @c float）。
        /// @tparam DstT 格納先スカラー型（@c double または @c float）。
        /// @param[in] src 入力の矩形二乗距離行列ビュー。
        /// @param[in] tidy_tol 微小な負値のクランプを許可する任意の相対許容誤差。
        /// @param[in] slot_idx エラー診断用のパックスロットインデックス。
        /// @param[in] dim_idx エラー診断用の任意 ARD 次元インデックス。
        /// @param[in] skip_value_checks @c true なら要素検証走査を省略する（`assume_valid`）。
        /// @param[in,out] dst 出力先の列優先バッファ。
        /// @return 成功時は空の expected、不正要素またはオーバーフロー時はそれを記述する @c GprError。
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<void, GprError> validate_and_copy_rect_block(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx,
            bool skip_value_checks,
            detail::UninitVector<DstT>& dst
        )
        {
            const std::size_t n_rows = src.rows();
            const std::size_t n_cols = src.cols();
            const auto len_exp = column_major_len(n_rows, n_cols);
            if (!len_exp.has_value())
            {
                return std::unexpected(std::move(len_exp).error());
            }
            const std::size_t base_offset = dst.size();
            dst.resize(base_offset + *len_exp);

            if (skip_value_checks)
            {
                const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (*len_exp >= 65536U)
#endif
                for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                {
                    const auto col = static_cast<std::size_t>(col_s);
                    const SrcT* const src_col = &src(0U, col);
                    DstT* const dst_col = &dst[base_offset + (col * n_rows)];
                    for (std::size_t row = 0U; row < n_rows; ++row)
                    {
                        dst_col[row] = static_cast<DstT>(src_col[row]);
                    }
                }
                return {};
            }

            const auto tol_exp = prepare_tidy_tol<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, false);
            if (!tol_exp.has_value())
            {
                return std::unexpected(tol_exp.error());
            }
            const double tol = *tol_exp;

            std::atomic<bool> failed{false};
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (*len_exp >= 65536U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                if (failed.load(std::memory_order_relaxed))
                {
                    continue;
                }
                const auto col = static_cast<std::size_t>(col_s);
                const SrcT* const src_col = &src(0U, col);
                if (!tidy_tol.has_value() && !detail::all_finite_simd(src_col, n_rows))
                {
                    failed.store(true, std::memory_order_relaxed);
                    continue;
                }
                DstT* const dst_col = &dst[base_offset + (col * n_rows)];
                const double min_val = tidy_tol.has_value() ? -tol : 0.0;
                bool col_bad = false;
                for (std::size_t row = 0U; row < n_rows; ++row)
                {
                    const auto v = static_cast<double>(src_col[row]);
                    if (!(v >= min_val))
                    {
                        col_bad = true;
                        break;
                    }
                    const double repaired = std::max(0.0, v);
                    const DstT val = (repaired == 0.0) ? DstT{0} : static_cast<DstT>(repaired);
                    if constexpr (!std::same_as<DstT, double>)
                    {
                        if (!std::isfinite(val))
                        {
                            col_bad = true;
                            break;
                        }
                    }
                    dst_col[row] = val;
                }
                if (col_bad)
                {
                    failed.store(true, std::memory_order_relaxed);
                }
            }
            if (failed.load(std::memory_order_relaxed))
            {
                return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, false));
            }
            return {};
        }

        /// @brief 出力バッファへの確保やコピーを行わずに矩形クロス二乗距離ブロックの要素値を検証する。
        /// @details `validate_and_copy_rect_block` と同一の SIMD 有限性検証・負値検査・型変換オーバーフロー検査・
        /// `diagnose_block_error` 優先順位をゼロアロケーションで実行する。
        /// @tparam SrcT 入力スカラー型（@c double または @c float）。
        /// @tparam DstT 検証対象の格納スカラー型（@c double または @c float）。
        /// @param[in] src 入力の矩形二乗距離行列ビュー。
        /// @param[in] tidy_tol 微小な負値のクランプを許可する任意の相対許容誤差。
        /// @param[in] slot_idx エラー診断用のパックスロットインデックス。
        /// @param[in] dim_idx エラー診断用の任意 ARD 次元インデックス。
        /// @return 成功時は空の expected、不正要素またはオーバーフロー時はそれを記述する @c GprError。
        template <typename SrcT, KernelScalarConcept DstT>
        [[nodiscard]] std::expected<void, GprError> validate_rect_block_values_only(
            MatrixRef<SrcT> src,
            std::optional<double> tidy_tol,
            std::optional<std::size_t> slot_idx,
            std::optional<std::size_t> dim_idx
        )
        {
            const std::size_t n_rows = src.rows();
            const std::size_t n_cols = src.cols();
            const auto len_exp = column_major_len(n_rows, n_cols);
            if (!len_exp.has_value())
            {
                return std::unexpected(std::move(len_exp).error());
            }

            const auto tol_exp = prepare_tidy_tol<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, false);
            if (!tol_exp.has_value())
            {
                return std::unexpected(tol_exp.error());
            }
            const double tol = *tol_exp;

            std::atomic<bool> failed{false};
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (*len_exp >= 65536U)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                if (failed.load(std::memory_order_relaxed))
                {
                    continue;
                }
                const auto col = static_cast<std::size_t>(col_s);
                const SrcT* const src_col = &src(0U, col);
                if (!tidy_tol.has_value() && !detail::all_finite_simd(src_col, n_rows))
                {
                    failed.store(true, std::memory_order_relaxed);
                    continue;
                }
                const double min_val = tidy_tol.has_value() ? -tol : 0.0;
                bool col_bad = false;
                for (std::size_t row = 0U; row < n_rows; ++row)
                {
                    const auto v = static_cast<double>(src_col[row]);
                    if (!(v >= min_val))
                    {
                        col_bad = true;
                        break;
                    }
                    if constexpr (!std::same_as<DstT, double>)
                    {
                        const double repaired = std::max(0.0, v);
                        const DstT val = (repaired == 0.0) ? DstT{0} : static_cast<DstT>(repaired);
                        if (!std::isfinite(val))
                        {
                            col_bad = true;
                            break;
                        }
                    }
                }
                if (col_bad)
                {
                    failed.store(true, std::memory_order_relaxed);
                }
            }
            if (failed.load(std::memory_order_relaxed))
            {
                return std::unexpected(diagnose_block_error<SrcT, DstT>(src, tidy_tol, slot_idx, dim_idx, false));
            }
            return {};
        }

        /// @brief @p id を持つ @p kernel のスロット記述子を返す。他カーネルのスロットの場合は nullptr。
        /// @param[in] kslots コンパイル済みカーネルのスロット記述子一覧。
        /// @param[in] id 呼び出し側から提供されたスロット識別子。
        /// @return @p kslots 内のポインタ。@p id を持つスロットがない場合は nullptr。
        [[nodiscard]] const SlotDescriptor* find_desc(const std::vector<SlotDescriptor>& kslots, SlotId id)
        {
            for (const auto& d : kslots)
            {
                if (d.id == id)
                {
                    return &d;
                }
            }
            return nullptr;
        }

    }  // namespace

    /// @brief @p source の外部提供スカラーおよび ARD エントリのうち、スロット @p id を束縛する個数を数える。
    /// @param[in] source 未検証の供給データ。
    /// @param[in] id スロット識別子。
    /// @return @p id を束縛するエントリ数（スカラーと ARD エントリの合計）。
    [[nodiscard]] std::size_t DistanceStoreBuilder::count_bindings(const DistanceSource& source, SlotId id) noexcept
    {
        std::size_t count = 0;
        for (const auto& e : source.scalars_)
        {
            count += (e.slot == id) ? 1U : 0U;
        }
        for (const auto& e : source.ards_)
        {
            count += (e.slot == id) ? 1U : 0U;
        }
        return count;
    }

    /// @brief テーブル値を読み取らずに、@p kernel に対して @p source の構造を検証する。
    /// @details 以下の順で適用する：@c tidy 許容誤差（InvalidConfig）、各スカラーエントリと続く各 ARD エントリに対する
    /// 他カーネルのスロット（UnsupportedKernelOperation）・別種別のスロット（DistanceSlot NotRead）・
    /// 重複束縛（DistanceSlot Duplicate）、欠落スロット（DistanceSlot Missing）、スロットなしカーネル
    /// （UnsupportedKernelOperation）、空テーブル（EmptyInput）、オーバーフローするサイズ積（SizeOverflow）、
    /// 形状の異なるテーブルまたは非正方の訓練テーブル（LengthMismatch）。次元ごとの ARD テーブル数は
    /// 形状の異なるテーブルまたは非正方の訓練テーブル（LengthMismatch）。次元ごとの ARD テーブル数は
    /// check_ard_counts() で別途検査される。この検査ではメモリ確保を一切行わない。
    /// @tparam T コンパイル済みカーネルの格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source 未検証の供給データ。
    /// @param[in] is_square 訓練用（正方）供給データなら true、クロス供給データなら false。
    /// @return 共通のテーブル形状、または最初に違反した GprError。

    /// @brief `check_structure` を実行する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] is_square `is_square` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<detail::DistanceTableShape, GprError> DistanceStoreBuilder::check_structure(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
    )
    {
        if (source.assume_valid_ && source.tidy_rel_tol_.has_value())
        {
            return std::unexpected(GprError::invalid_config("assume_valid and tidy cannot both be enabled"));
        }
        if (source.tidy_rel_tol_.has_value())
        {
            const double tol = *source.tidy_rel_tol_;
            if (!std::isfinite(tol) || tol < 0.0)
            {
                return std::unexpected(GprError::invalid_config("tidy relative tolerance must be finite and >= 0"));
            }
        }

        const auto& kslots = kernel.slots();
        for (const auto& entry : source.scalars_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            if (desc == nullptr)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance source supplies a slot from another kernel")
                );
            }
            if (desc->ard_dims.has_value())
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::NotRead, desc->at));
            }
            if (count_bindings(source, entry.slot) > 1U)
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Duplicate, desc->at));
            }
        }
        for (const auto& entry : source.ards_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            if (desc == nullptr)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance source supplies a slot from another kernel")
                );
            }
            if (!desc->ard_dims.has_value())
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::NotRead, desc->at));
            }
            if (count_bindings(source, entry.slot) > 1U)
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Duplicate, desc->at));
            }
        }
        for (const auto& desc : kslots)
        {
            if (count_bindings(source, desc.id) == 0U)
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Missing, desc.at));
            }
        }
        if (kslots.empty())
        {
            return std::unexpected(GprError::unsupported_kernel_operation("kernel has no supplied distance slots"));
        }

        const auto mat_shape = [](const auto& var)
        {
            return std::visit(
                [](const auto& mat) noexcept
            {
                return std::pair{
                    mat.data() != nullptr, detail::DistanceTableShape{mat.rows(), mat.cols()}
                };
            }, var
            );
        };
        const auto check_non_empty_ard = [](const auto& vec)
        {
            return !vec.empty() && std::ranges::all_of(vec, [](const auto& blk) noexcept {
                return blk.data() != nullptr && blk.rows() > 0U && blk.cols() > 0U;
            });
        };

        // 形状比較の前に、すべてのテーブルが空でないことを確認する。
        for (const auto& entry : source.scalars_)
        {
            const auto [has_data, s] = mat_shape(entry.d2);
            if (!has_data || s.rows == 0U || s.cols == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
        }
        for (const auto& entry : source.ards_)
        {
            if (!std::visit(check_non_empty_ard, entry.d2_per_dim))
            {
                return std::unexpected(GprError::empty_input());
            }
        }

        const detail::DistanceTableShape shape = !source.scalars_.empty() ? mat_shape(source.scalars_[0].d2).second
                                                                          : std::visit([](const auto& vec) noexcept {
            return detail::DistanceTableShape{vec[0].rows(), vec[0].cols()};
        }, source.ards_[0].d2_per_dim);

        // カーネルが期待する次元数を用いて、格納ブロックのサイズ積を計算する。
        const auto block_len = is_square ? packed_len(shape.rows) : column_major_len(shape.rows, shape.cols);
        if (!block_len.has_value())
        {
            return std::unexpected(block_len.error());
        }
        if (auto dense = column_major_len(shape.rows, shape.cols); !dense.has_value())
        {
            return std::unexpected(std::move(dense).error());
        }
        for (const auto& desc : kslots)
        {
            if (desc.ard_dims.has_value())
            {
                if (auto total = checked_mul(*block_len, *desc.ard_dims); !total.has_value())
                {
                    return std::unexpected(std::move(total).error());
                }
            }
        }

        if (is_square && shape.rows != shape.cols)
        {
            return std::unexpected(GprError::length_mismatch("square distance matrix must have equal rows and cols"));
        }
        for (const auto& entry : source.scalars_)
        {
            const auto s = mat_shape(entry.d2).second;
            if (s.rows != shape.rows || s.cols != shape.cols)
            {
                return std::unexpected(GprError::length_mismatch("scalar distance block shape mismatch"));
            }
        }
        for (const auto& entry : source.ards_)
        {
            const bool matched = std::visit(
                [&shape](const auto& vec)
            {
                return std::ranges::all_of(vec, [&shape](const auto& blk) noexcept {
                    return blk.rows() == shape.rows && blk.cols() == shape.cols;
                });
            }, entry.d2_per_dim
            );
            if (!matched)
            {
                return std::unexpected(GprError::length_mismatch("ARD distance block shape mismatch"));
            }
        }
        return shape;
    }

    /// @brief @p source の各 ARD エントリが、スロット宣言どおりの個数の次元別テーブルを提供しているかを検証する。
    /// @tparam T コンパイル済みカーネルの格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source check_structure() を通過した供給データ。
    /// @return 空の expected、またはテーブル数が不正な最初の ARD エントリに対する DimensionMismatch。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::check_ard_counts(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    )
    {
        for (const auto& entry : source.ards_)
        {
            const auto* desc = find_desc(kernel.slots(), entry.slot);
            const std::size_t expected_dims = (desc != nullptr) ? desc->ard_dims.value_or(0U) : 0U;
            const std::size_t supplied_dims =
                std::visit([](const auto& vec) noexcept { return vec.size(); }, entry.d2_per_dim);
            if (supplied_dims != expected_dims)
            {
                return std::unexpected(GprError::dimension_mismatch(supplied_dims, expected_dims));
            }
        }
        return {};
    }

    /// @brief 矩形クロス供給データのテーブル値をストア確保やコピーなしで検証する。
    /// @details check_structure() と check_ard_counts() が @p source を受理していることが前提。
    /// @c assume_valid 設定時は要素検証を省略し、それ以外では `pack_values()` と同一の順序・診断規則で検査する。
    /// @tparam T 検証対象の格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source 検証対象のクロス距離供給データ。
    /// @return 成功時は空の expected、不正要素検出時は InvalidDistance。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::validate_cross_values(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    )
    {
        if (source.assume_valid_)
        {
            return {};
        }
        const auto& kslots = kernel.slots();
        for (const auto& entry : source.scalars_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            if (desc == nullptr)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance source supplies a slot from another kernel")
                );
            }
            const std::size_t at = desc->at;
            std::expected<void, GprError> res;
            std::visit(
                [&](auto mat)
            {
                using SrcT = std::remove_const_t<std::remove_pointer_t<decltype(mat.data())>>;
                res = validate_rect_block_values_only<SrcT, T>(mat, source.tidy_rel_tol_, at, std::nullopt);
            }, entry.d2
            );
            if (!res.has_value())
            {
                return res;
            }
        }
        for (const auto& entry : source.ards_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            if (desc == nullptr)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance source supplies a slot from another kernel")
                );
            }
            const std::size_t at = desc->at;
            std::expected<void, GprError> res;
            std::visit(
                [&](const auto& vec)
            {
                using SrcT = std::remove_const_t<std::remove_pointer_t<decltype(vec[0].data())>>;
                const std::size_t dims = vec.size();
                for (std::size_t dim = 0U; dim < dims; ++dim)
                {
                    res = validate_rect_block_values_only<SrcT, T>(vec[dim], source.tidy_rel_tol_, at, dim);
                    if (!res.has_value())
                    {
                        return;
                    }
                }
            }, entry.d2_per_dim
            );
            if (!res.has_value())
            {
                return res;
            }
        }
        return {};
    }

    /// @brief @p source のテーブルを検証（@c assume_valid 設定時は省略）し、@p impl に格納または借用する。
    /// @details check_structure() と check_ard_counts() が @p source を受理していることが前提。所有出力先
    /// ベクタはクリアして再充填され、呼び出し間で容量を保持する。@p allow_borrow が true で束縛エントリの
    /// スカラー型が @c T と一致し @c tidy() なしの場合、テーブルコピーなしで呼び出し側ビューを直接借用する。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source 検証してパックまたは借用する供給データ。
    /// @param[in] shape check_structure() が返した共通テーブル形状。
    /// @param[in] is_square 訓練用（正方）ストアなら true、クロスストアなら false。
    /// @param[in] allow_borrow 互換な呼び出し側ビューの一時的ゼロコピー借用を許可する場合は true。
    /// @param[in,out] impl インプレースで再充填されるストア状態。
    /// @return 空の expected、または最初の不正要素に対する InvalidDistance。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::pack_values(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        detail::DistanceTableShape shape,
        bool is_square,
        CheckedDistanceStore<T>::Impl& impl
    )
    {
        const auto& kslots = kernel.slots();
        const std::size_t num_scalar = DistanceStoreBuilder::kernel_num_scalar_slots(kernel);
        const std::size_t num_ard = DistanceStoreBuilder::kernel_num_ard_slots(kernel);
        impl.kernel_slots = kslots;
        impl.n_rows = shape.rows;
        impl.n_cols = shape.cols;
        impl.square = is_square;
        impl.scalar_tables.resize(num_scalar);
        impl.ard_dims.assign(num_ard, 0U);
        impl.ard_data.resize(num_ard);
        for (auto& table : impl.scalar_tables)
        {
            table.clear();
        }
        for (auto& table : impl.ard_data)
        {
            table.clear();
        }

        const bool skip_checks = source.assume_valid_;
        for (const auto& entry : source.scalars_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            const std::size_t at = desc->at;
            std::expected<void, GprError> res;
            std::visit(
                [&](auto mat)
            {
                using SrcT = std::remove_const_t<std::remove_pointer_t<decltype(mat.data())>>;
                if (is_square)
                {
                    res = validate_and_pack_square_block<SrcT, T>(
                        mat, source.tidy_rel_tol_, at, std::nullopt, skip_checks, impl.scalar_tables[at]
                    );
                }
                else
                {
                    res = validate_and_copy_rect_block<SrcT, T>(
                        mat, source.tidy_rel_tol_, at, std::nullopt, skip_checks, impl.scalar_tables[at]
                    );
                }
            }, entry.d2
            );
            if (!res.has_value())
            {
                return res;
            }
        }

        for (const auto& entry : source.ards_)
        {
            const auto* desc = find_desc(kslots, entry.slot);
            const std::size_t at = desc->at;
            std::expected<void, GprError> res;
            std::visit(
                [&](const auto& vec)
            {
                using SrcT = std::remove_const_t<std::remove_pointer_t<decltype(vec[0].data())>>;
                const std::size_t dims = vec.size();
                impl.ard_dims[at] = dims;
                // これらの積がオーバーフローしないことは check_structure() で検証済み。
                const std::size_t block = is_square ? packed_len(shape.rows).value_or(0U)
                                                    : column_major_len(shape.rows, shape.cols).value_or(0U);
                if (is_square && dims >= 2U)
                {
                    impl.ard_data[at].resize(block * dims);
                    T* const base_ptr = impl.ard_data[at].data();
                    std::atomic<std::size_t> first_fail_dim{dims};
                    const auto dims_s = static_cast<std::ptrdiff_t>(dims);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((block * dims) >= 16384U)
#endif
                    for (std::ptrdiff_t dim_s = 0; dim_s < dims_s; ++dim_s)
                    {
                        const auto dim = static_cast<std::size_t>(dim_s);
                        if (first_fail_dim.load(std::memory_order_relaxed) < dim)
                        {
                            continue;
                        }
                        auto r = validate_and_pack_square_into<SrcT, T>(
                            vec[dim], source.tidy_rel_tol_, at, dim, skip_checks, base_ptr + (dim * block), false
                        );
                        if (!r.has_value())
                        {
                            std::size_t cur = first_fail_dim.load(std::memory_order_relaxed);
                            while (
                                dim < cur && !first_fail_dim.compare_exchange_weak(cur, dim, std::memory_order_relaxed))
                            {
                            }
                        }
                    }
                    const std::size_t bad_dim = first_fail_dim.load(std::memory_order_relaxed);
                    if (bad_dim < dims)
                    {
                        res = std::unexpected(
                            diagnose_block_error<SrcT, T>(vec[bad_dim], source.tidy_rel_tol_, at, bad_dim, true)
                        );
                    }
                }
                else
                {
                    impl.ard_data[at].reserve(block * dims);
                    for (std::size_t dim = 0; dim < dims; ++dim)
                    {
                        const auto& blk = vec[dim];
                        if (is_square)
                        {
                            res = validate_and_pack_square_block<SrcT, T>(
                                blk, source.tidy_rel_tol_, at, dim, skip_checks, impl.ard_data[at]
                            );
                        }
                        else
                        {
                            res = validate_and_copy_rect_block<SrcT, T>(
                                blk, source.tidy_rel_tol_, at, dim, skip_checks, impl.ard_data[at]
                            );
                        }
                        if (!res.has_value())
                        {
                            return;
                        }
                    }
                }
            }, entry.d2_per_dim
            );
            if (!res.has_value())
            {
                return res;
            }
        }
        return {};
    }

    /// @brief @p kernel のスロット記述子に対して @p source を検証し、@c CheckedDistanceStore を構築する。
    /// @details check_structure()、check_ard_counts()、pack_values() をこの順に実行するため、
    /// 任意のテーブル値が読み取られる前にすべての構造・形状エラーが報告される。
    /// @tparam T 格納先スカラー型（@c double または @c float）。
    /// @param[in] kernel 期待されるスロット署名を定義するコンパイル済み混合距離カーネル。
    /// @param[in] source スカラーおよび次元別 ARD ブロックを提供する未検証のビルダーソース。
    /// @param[in] is_square 訓練用正方距離ストアなら @c true、矩形クロスストアなら @c false。
    /// @param[in] allow_borrow 一致する呼び出し側ビューのゼロコピー借用を許可する場合は true。
    /// @return 成功時は不変の @c CheckedDistanceStore、失敗時は原因を説明する構造化 @c GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<CheckedDistanceStore<T>, GprError> DistanceStoreBuilder::build(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
    )
    {
        auto shape = check_structure(kernel, source, is_square);
        if (!shape.has_value())
        {
            return std::unexpected(std::move(shape).error());
        }
        if (auto counts = check_ard_counts(kernel, source); !counts.has_value())
        {
            return std::unexpected(std::move(counts).error());
        }
        return DistanceStoreBuilder::build_shaped(kernel, source, *shape, is_square);
    }

    /// @brief @p source の値を @p store に検証格納し、既存ストレージがあれば再利用する。
    /// @details 呼び出し側はすでに @p source に対し check_structure() と check_ard_counts() を実行済み。
    /// 初回呼び出しでストアを作成し、以降はインプレースで再充填して形状拡大時のみ確保する。
    /// 内部 @c Impl が他の所有者と共有されている場合（@c use_count() > 1）、新規 @c Impl を確保する。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source 検証してパックする供給データ。
    /// @param[in] shape check_structure() が返した共通テーブル形状。
    /// @param[in] is_square 訓練用（正方）ストアなら true、クロスストアなら false。
    /// @param[in,out] store 再利用可能ストア。失敗後は部分的なデータを保持する。
    /// @param[in] allow_borrow 一致する呼び出し側ビューのゼロコピー借用を許可する場合は true。
    /// @return 再充填されたストアへのポインタ（非 null）、または最初の不正要素に対する InvalidDistance。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<const CheckedDistanceStore<T>*, GprError> DistanceStoreBuilder::build_into(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        detail::DistanceTableShape shape,
        bool is_square,
        std::optional<CheckedDistanceStore<T>>& store
    )
    {
        if (!store.has_value() || !store->impl_ || store->impl_.use_count() > 1)
        {
            store = CheckedDistanceStore<T>(std::make_shared<typename CheckedDistanceStore<T>::Impl>());
        }
        auto& filled = *store;
        if (auto packed = pack_values(kernel, source, shape, is_square, *filled.impl_); !packed.has_value())
        {
            return std::unexpected(std::move(packed).error());
        }
        return &filled;
    }

    /// @brief 構造検査通過後に @p source の値を新規ストアへ検証格納する。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source 検証してパックする供給データ。
    /// @param[in] shape check_structure() が返した共通テーブル形状。
    /// @param[in] is_square 訓練用（正方）ストアなら true、クロスストアなら false。
    /// @param[in] allow_borrow 一致する呼び出し側ビューのゼロコピー借用を許可する場合は true。
    /// @return 新規ストア、または最初の不正要素に対する InvalidDistance。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<CheckedDistanceStore<T>, GprError> DistanceStoreBuilder::build_shaped(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        detail::DistanceTableShape shape,
        bool is_square
    )
    {
        auto impl = std::make_shared<typename CheckedDistanceStore<T>::Impl>();
        if (auto packed = pack_values(kernel, source, shape, is_square, *impl); !packed.has_value())
        {
            return std::unexpected(std::move(packed).error());
        }
        return CheckedDistanceStore<T>(std::move(impl));
    }

    /// @brief 事前検証済み @c CheckedDistanceStore が @p kernel および正方/クロスモードと一致するか検証する。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] store 呼び出し側が提供した事前検証済みストア。
    /// @param[in] is_square 正方訓練ストアなら true、クロスストアなら false。
    /// @return 成功時はストア形状、不一致時は EmptyInput / UnsupportedKernelOperation。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<detail::DistanceTableShape, GprError> DistanceStoreBuilder::validate_store_for_kernel(
        const CompiledDistanceKernel<T>& kernel, const CheckedDistanceStore<T>& store, bool is_square
    )
    {
        if (!store.impl_ || store.impl_->n_rows == 0U || store.impl_->n_cols == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (store.impl_->kernel_slots != kernel.slots())
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (store.impl_->square != is_square)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation(
                    is_square ? "expected square training distance store" : "expected rectangular cross distance store"
                )
            );
        }
        return detail::DistanceTableShape{.rows = store.impl_->n_rows, .cols = store.impl_->n_cols};
    }

    /// @brief バッファをコピーせず @p store の検証済み状態を参照する内部共有ハンドルを作成する。
    /// @tparam T 格納スカラー型。
    /// @param[in] store 共有対象の事前検証済みストア。
    /// @return @p store の `Impl` を参照する共有ハンドル。@p store がムーブ済みの場合は nullptr。
    template <KernelScalarConcept T>
    [[nodiscard]] std::shared_ptr<const CheckedDistanceStore<T>> DistanceStoreBuilder::share_store(
        const CheckedDistanceStore<T>& store
    )
    {
        if (!store.impl_)
        {
            return nullptr;
        }
        return std::shared_ptr<const CheckedDistanceStore<T>>(new CheckedDistanceStore<T>(store.impl_));
    }

    /// @brief 反復改良のため、事前検証済み float 訓練ストアを所有 double ストアへ拡幅する。
    /// @param[in] kernel64 ストアのスロットに一致する倍精度コンパイル済みカーネル。
    /// @param[in] store32 事前検証済みの単精度訓練ストア。
    /// @return @p kernel64 向けにパック/密レイアウトを保持した所有倍精度ストア。
    [[nodiscard]] std::expected<CheckedDistanceStore<double>, GprError> DistanceStoreBuilder::promote_to_double(
        const CompiledDistanceKernel<double>& kernel64, const CheckedDistanceStore<float>& store32
    )
    {
        if (!store32.impl_ || store32.impl_->n_rows == 0U || store32.impl_->n_cols == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        const auto& src = *store32.impl_;
        if (src.kernel_slots != kernel64.slots())
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        const std::size_t n = src.n_rows;
        const std::size_t cols = src.n_cols;
        auto impl = std::make_shared<CheckedDistanceStore<double>::Impl>();
        impl->kernel_slots = src.kernel_slots;
        impl->n_rows = n;
        impl->n_cols = cols;
        impl->square = src.square;
        const std::size_t num_scalar = src.scalar_tables.size();
        const std::size_t num_ard = src.ard_data.size();
        impl->scalar_tables.resize(num_scalar);
        impl->ard_dims = src.ard_dims;
        impl->ard_data.resize(num_ard);

        for (std::size_t at = 0U; at < num_scalar; ++at)
        {
            const auto& src_tbl = src.scalar_tables[at];
            auto& dst_tbl = impl->scalar_tables[at];
            dst_tbl.resize(src_tbl.size());
            for (std::size_t idx = 0U; idx < src_tbl.size(); ++idx)
            {
                dst_tbl[idx] = static_cast<double>(src_tbl[idx]);
            }
        }

        for (std::size_t at = 0U; at < num_ard; ++at)
        {
            const auto& src_ard = src.ard_data[at];
            auto& dst_ard = impl->ard_data[at];
            dst_ard.resize(src_ard.size());
            for (std::size_t idx = 0U; idx < src_ard.size(); ++idx)
            {
                dst_ard[idx] = static_cast<double>(src_ard[idx]);
            }
        }
        return CheckedDistanceStore<double>(std::move(impl));
    }

    /// @brief 事前検証済みの矩形 float クロスストアを再利用可能 double ストアへ拡幅する。
    /// @param[in] kernel64 ストアのスロットに一致する倍精度コンパイル済みカーネル。
    /// @param[in] store32 事前検証済みの単精度矩形クロスストア。
    /// @param[in,out] dst インプレースで充填される再利用可能 optional double ストア。
    /// @return 充填された倍精度ストアへのポインタ。不正・不一致・正方入力時は GprError。
    [[nodiscard]] std::expected<const CheckedDistanceStore<double>*, GprError> DistanceStoreBuilder::
        promote_cross_into_double(
            const CompiledDistanceKernel<double>& kernel64,
            const CheckedDistanceStore<float>& store32,
            std::optional<CheckedDistanceStore<double>>& dst
        )
    {
        if (!store32.impl_ || store32.impl_->n_rows == 0U || store32.impl_->n_cols == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        const auto& src = *store32.impl_;
        if (src.kernel_slots != kernel64.slots())
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (src.square)
        {
            return std::unexpected(GprError::unsupported_kernel_operation("expected rectangular cross distance store"));
        }

        if (!dst.has_value() || !dst->impl_)
        {
            dst = CheckedDistanceStore<double>(std::make_shared<CheckedDistanceStore<double>::Impl>());
        }
        auto& impl = *dst->impl_;
        const std::size_t n = src.n_rows;
        const std::size_t cols = src.n_cols;
        const std::size_t num_scalar = src.scalar_tables.size();
        const std::size_t num_ard = src.ard_data.size();

        impl.kernel_slots = src.kernel_slots;
        impl.n_rows = n;
        impl.n_cols = cols;
        impl.square = false;
        impl.scalar_tables.resize(num_scalar);
        impl.ard_dims = src.ard_dims;
        impl.ard_data.resize(num_ard);

        const std::size_t blk_len = n * cols;
        for (std::size_t at = 0U; at < num_scalar; ++at)
        {
            const auto& src_tbl = src.scalar_tables[at];
            auto& dst_tbl = impl.scalar_tables[at];
            dst_tbl.resize(blk_len);
            for (std::size_t idx = 0U; idx < blk_len; ++idx)
            {
                dst_tbl[idx] = static_cast<double>(src_tbl[idx]);
            }
        }

        for (std::size_t at = 0U; at < num_ard; ++at)
        {
            const auto& src_ard = src.ard_data[at];
            auto& dst_ard = impl.ard_data[at];
            dst_ard.resize(src_ard.size());
            for (std::size_t idx = 0U; idx < src_ard.size(); ++idx)
            {
                dst_ard[idx] = static_cast<double>(src_ard[idx]);
            }
        }
        return &*dst;
    }

    /// @brief 永続化のために CheckedDistanceStore の検証済みテーブルを読み出すフレンドヘルパー。
    struct DistanceStoreExport
    {
        /// @brief 各スロットテーブルの下三角をパックする。
        /// @tparam T ストアの格納スカラー型。
        /// @param[in] store 正方ストア。
        /// @return スロット順のパック配列。
        template <KernelScalarConcept T> static std::vector<std::vector<T>> packed(const CheckedDistanceStore<T>& store)
        {
            const auto& impl = *store.impl_;
            const std::size_t n = impl.n_rows;
            const std::size_t per_dim = rfp_size(n);
            auto rfp_to_packed_lower = [n, per_dim](std::span<const T> rfp_buf, std::size_t num_tables)
            {
                std::vector<T> res(num_tables * per_dim);
                for (std::size_t m = 0U; m < num_tables; ++m)
                {
                    const T* const src_tbl = rfp_buf.data() + (m * per_dim);
                    T* const dst_tbl = res.data() + (m * per_dim);
                    std::size_t p = 0U;
                    for (std::size_t j = 0U; j < n; ++j)
                    {
                        for (std::size_t i = j; i < n; ++i)
                        {
                            dst_tbl[p++] = src_tbl[detail::rfp_index(n, i, j)];
                        }
                    }
                }
                return res;
            };
            std::vector<std::vector<T>> out;
            out.reserve(impl.kernel_slots.size());
            for (const auto& slot : impl.kernel_slots)
            {
                if (slot.ard_dims.has_value())
                {
                    out.push_back(rfp_to_packed_lower(impl.ard_data[slot.at], *slot.ard_dims));
                }
                else
                {
                    out.push_back(rfp_to_packed_lower(impl.scalar_tables[slot.at], 1U));
                }
            }
            return out;
        }
    };

    /// @brief ストアの検証済み訓練テーブルを、スロットごとに下三角パック配列としてエクスポートする。
    /// @tparam T ストアの格納スカラー型。
    /// @param[in] store CompiledDistanceKernel::prepare_square で構築された正方ストア。
    /// @return スロット順のパック配列。
    template <KernelScalarConcept T>
    std::vector<std::vector<T>> detail::export_packed_distance_tables(const CheckedDistanceStore<T>& store)
    {
        return DistanceStoreExport::packed<T>(store);
    }

    /// @brief `check_distance_structure` を実行する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] is_square `is_square` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    template <KernelScalarConcept T>
    std::expected<detail::DistanceTableShape, GprError> detail::check_distance_structure(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
    )
    {
        return DistanceStoreBuilder::check_structure(kernel, source, is_square);
    }

    /// @brief 供給データの ARD テーブル数を検証する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] source 構造検査を通過した供給データ。
    /// @return 空の expected、または DimensionMismatch。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::check_distance_ard_counts(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    )
    {
        return DistanceStoreBuilder::check_ard_counts(kernel, source);
    }

    /// @brief 矩形クロス供給データのテーブル値をストア確保なしで検証する（distance_store.hpp を参照）。
    /// @tparam T 検証対象の格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] source 構造・次元数検査を通過したクロス供給データ。
    /// @return 空の expected、または InvalidDistance。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::validate_cross_distance_source_values(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    )
    {
        return DistanceStoreBuilder::validate_cross_values(kernel, source);
    }

    /// @brief 点行列の列数を座標リーフに対して検証する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] cols 点行列の列数。

    /// @brief `fill_distance_store` を実行する。
    /// @param[in,out] store 再利用可能ストア。
    /// @param[in] allow_borrow 一致する呼び出し側ビューのゼロコピー借用を許可する場合は true。
    /// @return 再充填されたストアへのポインタ、または InvalidDistance。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] shape 距離テーブルの行列形状メタデータ。
    /// @param[in] is_square `is_square` パラメータ。
    template <KernelScalarConcept T>
    std::expected<const CheckedDistanceStore<T>*, GprError> detail::fill_distance_store(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        DistanceTableShape shape,
        bool is_square,
        std::optional<CheckedDistanceStore<T>>& store
    )
    {
        return DistanceStoreBuilder::build_into(kernel, source, shape, is_square, store);
    }

    /// @brief テーブル値を新規ストアへ検証格納する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] source 検証対象の供給データ。
    /// @param[in] shape 構造検査から得た形状。
    /// @param[in] is_square 正方ストアなら true。
    /// @param[in] allow_borrow 一致する呼び出し側ビューのゼロコピー借用を許可する場合は true。
    /// @return 新規ストア、または InvalidDistance。
    template <KernelScalarConcept T>
    std::expected<CheckedDistanceStore<T>, GprError> detail::make_distance_store(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, DistanceTableShape shape, bool is_square
    )
    {
        return DistanceStoreBuilder::build_shaped(kernel, source, shape, is_square);
    }

    /// @brief 事前検証済み @c CheckedDistanceStore を @p kernel に対して検証する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] store 事前検証済みストア。
    /// @param[in] is_square 正方訓練ストアなら true、クロスストアなら false。
    /// @return ストア形状、または GprError。
    template <KernelScalarConcept T>
    std::expected<detail::DistanceTableShape, GprError> detail::validate_store_for_kernel(
        const CompiledDistanceKernel<T>& kernel, const CheckedDistanceStore<T>& store, bool is_square
    )
    {
        return DistanceStoreBuilder::validate_store_for_kernel(kernel, store, is_square);
    }

    /// @brief 残差反復改良のため float 訓練ストアを double へ拡幅する（distance_store.hpp を参照）。
    /// @param[in] kernel64 倍精度コンパイル済みカーネル。
    /// @param[in] store32 単精度ストア。
    /// @return 倍精度ストア、または GprError。
    std::expected<CheckedDistanceStore<double>, GprError> detail::promote_store_to_double(
        const CompiledDistanceKernel<double>& kernel64, const CheckedDistanceStore<float>& store32
    )
    {
        return DistanceStoreBuilder::promote_to_double(kernel64, store32);
    }

    /// @brief float クロスストアを再利用可能 double ストアへ拡幅する（distance_store.hpp を参照）。
    /// @param[in] kernel64 倍精度コンパイル済みカーネル。
    /// @param[in] store32 単精度矩形クロスストア。
    /// @param[in,out] dst インプレースで充填される再利用可能 optional double ストア。
    /// @return 充填された倍精度ストアへのポインタ、または GprError。
    std::expected<const CheckedDistanceStore<double>*, GprError> detail::promote_cross_store_into_double(
        const CompiledDistanceKernel<double>& kernel64,
        const CheckedDistanceStore<float>& store32,
        std::optional<CheckedDistanceStore<double>>& dst
    )
    {
        return DistanceStoreBuilder::promote_cross_into_double(kernel64, store32, dst);
    }

    /// @brief @p store を参照する内部共有ハンドルを作成する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] store 事前検証済みストア。
    /// @return @p store を参照する共有ハンドル。ムーブ済みの場合は null。
    template <KernelScalarConcept T>
    std::shared_ptr<const CheckedDistanceStore<T>> detail::share_distance_store(const CheckedDistanceStore<T>& store)
    {
        return DistanceStoreBuilder::share_store(store);
    }

    /// @brief 再利用可能スクラッチを用いてカーネル対角成分を評価する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] n 対角要素数。
    /// @param[in] x 任意の点行列。
    /// @param[out] out 長さ n の出力先。
    /// @param[in,out] scratch 拡張専用スクラッチ。

    template class CheckedDistanceStore<double>;
    template class CheckedDistanceStore<float>;
    template std::expected<CheckedDistanceStore<double>, GprError> DistanceStoreBuilder::build<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, bool
    );
    template std::expected<CheckedDistanceStore<float>, GprError> DistanceStoreBuilder::build<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, bool
    );
    template std::expected<CheckedDistanceStore<double>, GprError> DistanceStoreBuilder::build_shaped<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, detail::DistanceTableShape, bool
    );
    template std::expected<CheckedDistanceStore<float>, GprError> DistanceStoreBuilder::build_shaped<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, detail::DistanceTableShape, bool
    );
    template std::vector<std::vector<double>> detail::export_packed_distance_tables<double>(
        const CheckedDistanceStore<double>&
    );
    template std::vector<std::vector<float>> detail::export_packed_distance_tables<float>(
        const CheckedDistanceStore<float>&
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::check_distance_structure<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, bool
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::check_distance_structure<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, bool
    );
    template std::expected<void, GprError> detail::check_distance_ard_counts<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&
    );
    template std::expected<void, GprError> detail::check_distance_ard_counts<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&
    );
    template std::expected<void, GprError> detail::validate_cross_distance_source_values<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&
    );
    template std::expected<void, GprError> detail::validate_cross_distance_source_values<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&
    );
    template std::expected<CheckedDistanceStore<double>, GprError> detail::make_distance_store<double>(
        const CompiledDistanceKernel<double>&, const DistanceSource&, DistanceTableShape, bool
    );
    template std::expected<const CheckedDistanceStore<double>*, GprError> detail::fill_distance_store<double>(
        const CompiledDistanceKernel<double>&,
        const DistanceSource&,
        DistanceTableShape,
        bool,
        std::optional<CheckedDistanceStore<double>>&
    );
    template std::expected<CheckedDistanceStore<float>, GprError> detail::make_distance_store<float>(
        const CompiledDistanceKernel<float>&, const DistanceSource&, DistanceTableShape, bool
    );
    template std::expected<const CheckedDistanceStore<float>*, GprError> detail::fill_distance_store<float>(
        const CompiledDistanceKernel<float>&,
        const DistanceSource&,
        DistanceTableShape,
        bool,
        std::optional<CheckedDistanceStore<float>>&
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::validate_store_for_kernel<double>(
        const CompiledDistanceKernel<double>&, const CheckedDistanceStore<double>&, bool
    );
    template std::expected<detail::DistanceTableShape, GprError> detail::validate_store_for_kernel<float>(
        const CompiledDistanceKernel<float>&, const CheckedDistanceStore<float>&, bool
    );
    template std::shared_ptr<const CheckedDistanceStore<double>> detail::share_distance_store<double>(
        const CheckedDistanceStore<double>&
    );
    template std::shared_ptr<const CheckedDistanceStore<float>> detail::share_distance_store<float>(
        const CheckedDistanceStore<float>&
    );

}  // namespace cxxgpr
