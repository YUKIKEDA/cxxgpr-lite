// SPDX-License-Identifier: Apache-2.0
/// @file predict_common.hpp
/// @brief `workspace` 層および `gpr` 層で共有される RFP 周辺尤度評価・タイル並列ストリーミング予測ヘルパー。

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <expected>
#include <numbers>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "linalg/blas_backend.hpp"
#include "linalg/factor_validation.hpp"
#include "linalg/rfp.hpp"

/// @brief 内部実装名前空間 `cxxgpr::detail`。
namespace cxxgpr::detail
{

    /// @brief 等長の 2 つのスパンの内積を倍精度で累積計算する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] a 第 1 入力ベクトル。
    /// @param[in] b 第 2 入力ベクトル。
    /// @return 倍精度累積内積。
    template <typename T>
    [[nodiscard]] inline double engine_dot_f64(std::span<const T> a, std::span<const T> b) noexcept
    {
        return dot_accum<double>(a.data(), b.data(), a.size());
    }

    /// @brief オーバーフロー時に `GprError::size_overflow()` を返す検査付き可変長加算。
    /// @tparam Args 可変長数値引数型パック。
    /// @param[in] vals 加算対象の非負サイズ値パック。
    /// @return 成功時は総和、オーバーフロー時は `GprError`。
    template <typename... Args> [[nodiscard]] inline std::expected<std::size_t, GprError> checked_add_all(Args... vals)
    {
        std::expected<std::size_t, GprError> acc = 0U;
        ((acc = acc.has_value() ? checked_add(*acc, static_cast<std::size_t>(vals)) : acc), ...);
        return acc;
    }

    /// @brief オーバーフロー時に `GprError::size_overflow()` を返す検査付き可変長乗算。
    /// @tparam Args 可変長数値引数型パック。
    /// @param[in] vals 乗算対象の非負サイズ値パック。
    /// @return 成功時は総積、オーバーフロー時は `GprError`。
    template <typename... Args> [[nodiscard]] inline std::expected<std::size_t, GprError> checked_mul_all(Args... vals)
    {
        std::expected<std::size_t, GprError> acc = 1U;
        ((acc = acc.has_value() ? checked_mul(*acc, static_cast<std::size_t>(vals)) : acc), ...);
        return acc;
    }

    /// @brief 組み立て済みの RFP グラム行列にノイズ分散を加算して分解し、重み `alpha` と負の対数周辺尤度を計算する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @tparam CoreWs `k_mut()`・`k_ref()`・`rhs` を提供するコアワークスペース型。
    /// @tparam NonFiniteAsInputError 非有限内積または非有限 MLL 検出時に `NonFiniteInput` を返す場合は `true`、
    /// `NonFiniteKernelValue` を返す場合は `false`。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] y_train 学習用目的変数スパン。
    /// @param[in,out] core コレスキー分解および MLL 計算用のコアワークスペース。
    /// @return 成功時は負の対数周辺尤度、失敗時は `GprError`。
    template <typename T, typename CoreWs, bool NonFiniteAsInputError = false>
    [[nodiscard]] inline std::expected<double, GprError> factor_assembled_k_rfp_and_mll(
        const GaussianLikelihood& likelihood, std::span<const T> y_train, CoreWs& core
    )
    {
        auto make_non_finite_error = []() -> GprError
        {
            if constexpr (NonFiniteAsInputError)
            {
                return GprError::non_finite_input();
            }
            else
            {
                return GprError::non_finite_kernel_value();
            }
        };

        // 検証済み RFP グラム行列の対角に観測ノイズを加え、その場で Cholesky 分解・求解する。
        const std::size_t n = y_train.size();
        const auto noise_var = static_cast<T>(likelihood.noise_variance());
        if (auto diag = linalg::rfp::rfp_add_to_diag(core.k_mut(), noise_var); !diag.has_value())
        {
            return std::unexpected(std::move(diag).error());
        }
        auto chol =
            linalg::rfp::rfp_try_cholesky_in_place(core.k_mut(), linalg::detail::FactorValidation::AlreadyValidated);
        if (!chol.has_value())
        {
            return std::unexpected(std::move(chol).error());
        }
        if (!*chol)
        {
            return std::unexpected(GprError::cholesky_failed(n, CholeskyStage::Fit));
        }

        std::ranges::copy(y_train, core.rhs.begin());
        if (auto solve = linalg::rfp::rfp_solve_llt_in_place(
                core.k_ref(), std::span<T>(core.rhs.data(), n), linalg::detail::FactorValidation::AlreadyValidated
            );
            !solve.has_value())
        {
            return std::unexpected(std::move(solve).error());
        }
        const double y_alpha = engine_dot_f64(y_train, std::span<const T>(core.rhs.data(), n));
        if (!std::isfinite(y_alpha))
        {
            return std::unexpected(make_non_finite_error());
        }
        auto logdet = linalg::rfp::rfp_log_det_from_l(core.k_ref(), linalg::detail::FactorValidation::AlreadyValidated);
        if (!logdet.has_value())
        {
            return std::unexpected(std::move(logdet).error());
        }
        const double mll = 0.5 * (y_alpha + *logdet + (static_cast<double>(n) * std::log(2.0 * std::numbers::pi)));
        if (!std::isfinite(mll))
        {
            return std::unexpected(make_non_finite_error());
        }
        return mll;
    }

    /// @brief f64 フォールバック予測における 1 列ブロック分の平均および潜在分散の更新を計算する。
    /// @param[in] l_f64 検証済みの倍精度 RFP コレスキー因子。
    /// @param[in] alpha 学習済み倍精度重みベクトル。
    /// @param[in] k_ss クエリ事前対角ベクトル。
    /// @param[in,out] k_block 交差共分散列ブロック（`L^{-1} K_*` で上書き）。
    /// @param[in] col_begin 処理対象列ブロックの開始インデックス。
    /// @param[in,out] out_mean 予測平均出力スパン。
    /// @param[in,out] out_variance 潜在予測分散出力スパン。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    [[nodiscard]] inline std::expected<void, GprError> accumulate_f64_predict_block(
        RfpRef<double> l_f64,
        std::span<const double> alpha,
        std::span<const double> k_ss,
        MatrixMut<double> k_block,
        std::size_t col_begin,
        std::span<double> out_mean,
        std::span<double> out_variance
    )
    {
        const std::size_t n = k_block.rows();
        const std::size_t cols_cur = k_block.cols();
        const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * cols_cur) >= 65536U && omp_in_parallel() == 0)
#endif
        for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
        {
            const auto c = static_cast<std::size_t>(c_s);
            const double* col_ptr = k_block.data() + (c * n);
            out_mean[col_begin + c] = engine_dot_f64(std::span<const double>(col_ptr, n), alpha);
        }

        if (auto sv = linalg::rfp::rfp_solve_lower_in_place(
                l_f64, k_block, linalg::detail::FactorValidation::AlreadyValidated
            );
            !sv.has_value())
        {
            return sv;
        }

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * cols_cur) >= 65536U && omp_in_parallel() == 0)
#endif
        for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
        {
            const auto c = static_cast<std::size_t>(c_s);
            const double* v_col = k_block.data() + (c * n);
            const double sq_norm = engine_dot_f64(std::span<const double>(v_col, n), std::span<const double>(v_col, n));
            out_variance[col_begin + c] = k_ss[col_begin + c] - sq_norm;
        }
        return {};
    }

    /// @brief 有限性を検証し、数値誤差による負の潜在分散をゼロにクランプして観測ノイズを加算する。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] variance_kind 潜在分散または観測分散の種別。
    /// @param[in,out] out_variance クランプおよびノイズ加算対象の分散スパン。
    /// @return 成功時は空の `expected`、非有限値検出時は `GprError`。
    [[nodiscard]] inline std::expected<void, GprError> finalize_predict_variances(
        const GaussianLikelihood& likelihood, VarianceKind variance_kind, std::span<double> out_variance
    )
    {
        const double noise_var = (variance_kind == VarianceKind::Observation) ? likelihood.noise_variance() : 0.0;
        for (double& slot : out_variance)
        {
            if (!std::isfinite(slot))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            slot = std::max(0.0, slot) + noise_var;
        }
        return {};
    }

    /// @brief ストリーミング予測および倍精度フォールバック予測で共有する 1 タイルあたりの最大クエリ列幅。
    inline constexpr std::size_t k_predict_stream_block_cols = 64U;

    /// @brief 外側タイル並列予測で使用するワーカースロット数を決定する。
    /// @param[in] n 学習標本数。
    /// @param[in] m クエリ点数。
    /// @param[in] num_tiles 分割された列タイル総数。
    /// @return 有効化するワーカースロット数（逐次実行時は `1`）。
    [[nodiscard]] inline std::size_t select_predict_tile_slots(
        std::size_t n, std::size_t m, std::size_t num_tiles
    ) noexcept
    {
#ifdef _OPENMP
        if (omp_in_parallel() == 0 && num_tiles >= 2U)
        {
            const std::size_t max_nt = linalg::openmp_max_threads();
            if (max_nt >= 2U)
            {
                const auto total_work = checked_mul(n, m);
                if (!total_work.has_value() || *total_work >= 16384U)
                {
                    return std::min(max_nt, num_tiles);
                }
            }
        }
#else
        (void)n;
        (void)m;
        (void)num_tiles;
#endif
        return 1U;
    }

    /// @brief タイル分割されたクエリ列を逐次または OpenMP 外側並列で実行し、最小タイル番号のエラーを決定的に返す。
    /// @tparam RunTileFn `(tile_idx, slot_idx) -> std::optional<GprError>` を返すコールバック型。
    /// @param[in] num_tiles 列タイル総数。
    /// @param[in] active_slots 並列実行するワーカースロット数。
    /// @param[in] run_tile 各タイルを評価するコールバック。
    /// @return 成功時は空の `expected`、失敗時は最小タイルインデックスの `GprError`。
    template <typename RunTileFn>
    [[nodiscard]] inline std::expected<void, GprError> execute_predict_tiles(
        std::size_t num_tiles, std::size_t active_slots, RunTileFn&& run_tile
    )
    {
#ifdef _OPENMP
        if (active_slots >= 2U)
        {
            std::optional<GprError> first_err;
            std::size_t first_err_tile = num_tiles;
            std::atomic<bool> failed{false};
            const auto num_tiles_s = static_cast<std::ptrdiff_t>(num_tiles);
#    pragma omp parallel num_threads(static_cast<int>(active_slots))
            {
                const auto slot_idx = static_cast<std::size_t>(omp_get_thread_num());
#    pragma omp for schedule(static)
                for (std::ptrdiff_t t_s = 0; t_s < num_tiles_s; ++t_s)
                {
                    if (failed.load(std::memory_order_relaxed))
                    {
                        continue;
                    }
                    const auto t = static_cast<std::size_t>(t_s);
                    if (auto tile_err = run_tile(t, slot_idx); tile_err.has_value())
                    {
                        failed.store(true, std::memory_order_relaxed);
#    pragma omp critical(cxxgpr_predict_tile_err)
                        {
                            if (t < first_err_tile)
                            {
                                first_err_tile = t;
                                first_err = std::move(*tile_err);
                            }
                        }
                    }
                }
            }
            if (first_err.has_value())
            {
                return std::unexpected(std::move(*first_err));
            }
            return {};
        }
#else
        (void)active_slots;
#endif
        for (std::size_t t = 0U; t < num_tiles; ++t)
        {
            if (auto tile_err = run_tile(t, 0U); tile_err.has_value())
            {
                return std::unexpected(std::move(*tile_err));
            }
        }
        return {};
    }

    /// @brief タイル並列予測の有効スロット数とブロックバッファ容量を検証・拡張する。
    /// @tparam NestedT ネストスクラッチバッファ型。
    /// @param[in] n 学習標本数。
    /// @param[in] m クエリ点数。
    /// @param[in] block_cols 1 タイルあたりの最大列数。
    /// @param[in] need_depth64 1 スロットあたりの倍精度ネスト深さ。
    /// @param[in] n_slots 要求ワーカースロット数。
    /// @param[in,out] k_block64 スロット別の倍精度交差共分散ブロックバッファ。
    /// @param[in,out] scratch_block64 スロット別の倍精度交差評価スクラッチバッファ。
    /// @param[in,out] k_block32 オプションの単精度三角求解用ブロックバッファ（不要時は `nullptr`）。
    /// @param[in,out] nested64 倍精度ネストバッファプール。
    /// @param[out] out 予測平均・分散の出力先。
    /// @param[in] variance_kind 出力する予測分散の種別。
    /// @return 成功時は `(num_tiles, active_slots, per_slot_bnm)`、オーバーフロー時は `GprError`。
    template <typename NestedT>
    [[nodiscard]] inline std::expected<std::tuple<std::size_t, std::size_t, std::size_t>, GprError>
        prepare_predict_block_buffers(
            std::size_t n,
            std::size_t m,
            std::size_t block_cols,
            std::size_t need_depth64,
            std::size_t n_slots,
            std::vector<double>& k_block64,
            std::vector<double>& scratch_block64,
            std::vector<float>* k_block32,
            NestedT& nested64,
            Prediction<double>& out,
            VarianceKind variance_kind
        )
    {
        const std::size_t num_tiles = (m + block_cols - 1U) / block_cols;
        const std::size_t active_slots = std::max<std::size_t>(1U, std::min(n_slots, num_tiles));
        auto per_slot_bnm = checked_mul(n, block_cols);
        auto total_bnm = checked_mul_all(active_slots, n, block_cols);
        auto total_depth = checked_mul(active_slots, need_depth64);
        if (!per_slot_bnm.has_value() || !total_bnm.has_value() || !total_depth.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        if (k_block64.size() < *total_bnm)
        {
            k_block64.resize(*total_bnm);
        }
        if (scratch_block64.size() < *total_bnm)
        {
            scratch_block64.resize(*total_bnm);
        }
        if (k_block32 != nullptr && k_block32->size() < *total_bnm)
        {
            k_block32->resize(*total_bnm);
        }
        if (nested64.depth() < *total_depth || nested64.rows() < n || nested64.cols() < block_cols)
        {
            nested64.resize(
                std::max(nested64.depth(), *total_depth), std::max(nested64.rows(), n),
                std::max(nested64.cols(), block_cols)
            );
        }
        out.mean.resize(m);
        out.variance.resize(m);
        out.variance_kind = variance_kind;
        return std::tuple<std::size_t, std::size_t, std::size_t>{num_tiles, active_slots, *per_slot_bnm};
    }

    /// @brief 単精度 RFP 因子 `L_f32` と倍精度交差カーネル列ブロック評価を融合したストリーミング予測を実行する。
    /// @tparam NestedT 倍精度ネストスクラッチバッファ型。
    /// @tparam EvalCrossBlockFn `(col_begin, cols_cur, slot_idx, kb64, sb64)` を評価するコールバック型。
    /// @param[in] n 学習標本数。
    /// @param[in] m クエリ点数。
    /// @param[in] block_cols 1 タイルあたりの最大クエリ列数。
    /// @param[in] need_depth64 1 スロットあたりの倍精度ネスト深さ。
    /// @param[in] l_f32 検証済みの単精度 RFP コレスキー因子。
    /// @param[in] alpha 学習済み倍精度重みベクトル。
    /// @param[in] k_ss64 倍精度クエリ事前対角スパン。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] options 予測オプション。
    /// @param[in,out] k_block64 スロット別の倍精度交差共分散ブロックバッファ。
    /// @param[in,out] scratch_block64 スロット別の倍精度交差評価スクラッチバッファ。
    /// @param[in,out] k_block32 スロット別の単精度三角求解用ブロックバッファ。
    /// @param[in,out] nested64 倍精度ネストバッファプール。
    /// @param[out] out 予測平均・分散の出力先。
    /// @param[in] n_slots 並列ワーカースロット数。
    /// @param[in] eval_cross_block 各タイルの倍精度交差共分散ブロックを評価するコールバック。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <typename NestedT, typename EvalCrossBlockFn>
    [[nodiscard]] inline std::expected<void, GprError> run_mixed_streamed_predict_blocks(
        std::size_t n,
        std::size_t m,
        std::size_t block_cols,
        std::size_t need_depth64,
        RfpRef<float> l_f32,
        std::span<const double> alpha,
        std::span<const double> k_ss64,
        const GaussianLikelihood& likelihood,
        const PredictOptions& options,
        std::vector<double>& k_block64,
        std::vector<double>& scratch_block64,
        std::vector<float>& k_block32,
        NestedT& nested64,
        Prediction<double>& out,
        std::size_t n_slots,
        EvalCrossBlockFn&& eval_cross_block
    )
    {
        auto prep = prepare_predict_block_buffers(
            n, m, block_cols, need_depth64, n_slots, k_block64, scratch_block64, &k_block32, nested64, out,
            options.variance_kind
        );
        if (!prep.has_value())
        {
            return std::unexpected(std::move(prep).error());
        }
        const auto [num_tiles, active_slots, per_slot_bnm] = *prep;

        auto run_tile = [&](std::size_t tile_idx, std::size_t slot_idx) -> std::optional<GprError>
        {
            const std::size_t col_begin = tile_idx * block_cols;
            const std::size_t cols_cur = std::min(block_cols, m - col_begin);
            const std::size_t slot_off = slot_idx * per_slot_bnm;
            double* const kb64_ptr = k_block64.data() + slot_off;
            double* const sb64_ptr = scratch_block64.data() + slot_off;
            float* const kb32_ptr = k_block32.data() + slot_off;

            MatrixMut<double> kb64(kb64_ptr, n, cols_cur, n);
            MatrixMut<double> sb64(sb64_ptr, n, cols_cur, n);
            if (auto ap64 = eval_cross_block(col_begin, cols_cur, slot_idx, kb64, sb64); !ap64.has_value())
            {
                return std::move(ap64).error();
            }

            // 倍精度での平均内積と単精度三角求解バッファへの縮小変換を単一ストリームに融合する。
            [[maybe_unused]] const std::size_t block_elems = n * cols_cur;
            const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (block_elems >= 65536U && omp_in_parallel() == 0)
#endif
            for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
            {
                const auto c = static_cast<std::size_t>(c_s);
                const double* const col64 = kb64_ptr + (c * n);
                float* const col32 = kb32_ptr + (c * n);
                out.mean[col_begin + c] = dot_accum<double>(col64, alpha.data(), n);
                std::size_t r = 0U;
#ifdef __AVX2__
                for (; r + 4U <= n; r += 4U)
                {
                    _mm_storeu_ps(col32 + r, _mm256_cvtpd_ps(_mm256_loadu_pd(col64 + r)));
                }
#endif
                for (; r < n; ++r)
                {
                    col32[r] = static_cast<float>(col64[r]);
                }
            }

            MatrixMut<float> kb32_mut(kb32_ptr, n, cols_cur, n);
            if (auto sv = linalg::rfp::rfp_solve_lower_in_place(
                    l_f32, kb32_mut, linalg::detail::FactorValidation::AlreadyValidated
                );
                !sv.has_value())
            {
                return std::move(sv).error();
            }

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (block_elems >= 65536U && omp_in_parallel() == 0)
#endif
            for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
            {
                const auto c = static_cast<std::size_t>(c_s);
                const float* const v_col = kb32_ptr + (c * n);
                out.variance[col_begin + c] = k_ss64[col_begin + c] - dot_accum<double>(v_col, v_col, n);
            }
            return std::nullopt;
        };

        if (auto tiles_ok = execute_predict_tiles(num_tiles, active_slots, run_tile); !tiles_ok.has_value())
        {
            return tiles_ok;
        }
        return finalize_predict_variances(likelihood, options.variance_kind, out.variance);
    }

    /// @brief クエリ列に対するブロック化倍精度フォールバック予測を実行し、分散を確定する。
    /// @tparam NestedT ネストスクラッチバッファ型。
    /// @tparam EvalCrossBlockFn クロス共分散列ブロック評価コールバック型。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] m クエリ点数または列数。
    /// @param[in] block_cols 1 ブロックあたりに処理する最大列数。
    /// @param[in] need_depth64 1 スロットあたりの倍精度ネスト深さ。
    /// @param[in] l_f64 検証済みの倍精度 RFP コレスキー因子。
    /// @param[in] alpha 学習済み倍精度重みベクトル。
    /// @param[in] k_ss64 倍精度クエリ事前対角スパン。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] options 予測または評価の動作オプション。
    /// @param[in,out] k_block64 スロット別の倍精度交差共分散ブロックバッファ。
    /// @param[in,out] scratch_block64 スロット別の倍精度交差評価スクラッチバッファ。
    /// @param[in,out] nested64 倍精度評価用のネストバッファプール。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in] n_slots 並列実行用に確保済みのワーカースロット数。
    /// @param[in] eval_cross_block `(col_begin, cols_cur, slot_idx, kb64, sb64)` を受け取るコールバック。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <typename NestedT, typename EvalCrossBlockFn>
    [[nodiscard]] inline std::expected<void, GprError> run_f64_fallback_predict_blocks(
        std::size_t n,
        std::size_t m,
        std::size_t block_cols,
        std::size_t need_depth64,
        RfpRef<double> l_f64,
        std::span<const double> alpha,
        std::span<const double> k_ss64,
        const GaussianLikelihood& likelihood,
        const PredictOptions& options,
        std::vector<double>& k_block64,
        std::vector<double>& scratch_block64,
        NestedT& nested64,
        Prediction<double>& out,
        std::size_t n_slots,
        EvalCrossBlockFn&& eval_cross_block
    )
    {
        auto prep = prepare_predict_block_buffers(
            n, m, block_cols, need_depth64, n_slots, k_block64, scratch_block64, nullptr, nested64, out,
            options.variance_kind
        );
        if (!prep.has_value())
        {
            return std::unexpected(std::move(prep).error());
        }
        const auto [num_tiles, active_slots, per_slot_bnm] = *prep;

        auto run_tile = [&](std::size_t tile_idx, std::size_t slot_idx) -> std::optional<GprError>
        {
            const std::size_t col_begin = tile_idx * block_cols;
            const std::size_t cols_cur = std::min(block_cols, m - col_begin);
            const std::size_t slot_off = slot_idx * per_slot_bnm;
            MatrixMut<double> kb64(k_block64.data() + slot_off, n, cols_cur, n);
            MatrixMut<double> sb64(scratch_block64.data() + slot_off, n, cols_cur, n);
            if (auto ap64 = eval_cross_block(col_begin, cols_cur, slot_idx, kb64, sb64); !ap64.has_value())
            {
                return std::move(ap64).error();
            }
            if (auto acc = accumulate_f64_predict_block(l_f64, alpha, k_ss64, kb64, col_begin, out.mean, out.variance);
                !acc.has_value())
            {
                return std::move(acc).error();
            }
            return std::nullopt;
        };

        if (auto tiles_ok = execute_predict_tiles(num_tiles, active_slots, run_tile); !tiles_ok.has_value())
        {
            return tiles_ok;
        }
        return finalize_predict_variances(likelihood, options.variance_kind, out.variance);
    }

    /// @brief ストリーミング座標予測向けにタイル座標バッファと事前対角バッファを拡張する。
    /// @param[in] n 学習標本数。
    /// @param[in] m クエリ点数。
    /// @param[in] d 特徴量次元数。
    /// @param[in] depth 倍精度カーネルのネスト深さ。
    /// @param[in,out] query_x_block_f64 タイル別の倍精度クエリ座標バッファ。
    /// @param[in,out] query_kss_f64 クエリ事前対角バッファ。
    /// @param[in,out] query_diag_scratch_f64 事前対角評価用スクラッチバッファ。
    /// @return 成功時は `(block_cols, n_slots, per_slot_bxd)`、オーバーフロー時は `GprError`。
    [[nodiscard]] inline std::expected<std::tuple<std::size_t, std::size_t, std::size_t>, GprError>
        ensure_streamed_coord_diag_buffers(
            std::size_t n,
            std::size_t m,
            std::size_t d,
            std::size_t depth,
            std::vector<double>& query_x_block_f64,
            std::vector<double>& query_kss_f64,
            std::vector<double>& query_diag_scratch_f64
        )
    {
        auto diag_scratch_len = checked_mul(depth + 1U, m);
        if (!diag_scratch_len.has_value())
        {
            return std::unexpected(std::move(diag_scratch_len).error());
        }
        const std::size_t block_cols = std::min(m, k_predict_stream_block_cols);
        const std::size_t num_tiles = (m + block_cols - 1U) / block_cols;
        const std::size_t n_slots = select_predict_tile_slots(n, m, num_tiles);
        auto per_slot_bxd = checked_mul(block_cols, d);
        auto total_bxd = checked_mul_all(n_slots, block_cols, d);
        if (!per_slot_bxd.has_value() || !total_bxd.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        if (query_x_block_f64.size() < *total_bxd)
        {
            query_x_block_f64.resize(*total_bxd);
        }
        if (query_kss_f64.size() < m)
        {
            query_kss_f64.resize(m);
        }
        if (query_diag_scratch_f64.size() < *diag_scratch_len)
        {
            query_diag_scratch_f64.resize(*diag_scratch_len);
        }
        return std::tuple<std::size_t, std::size_t, std::size_t>{block_cols, n_slots, *per_slot_bxd};
    }

}  // namespace cxxgpr::detail
