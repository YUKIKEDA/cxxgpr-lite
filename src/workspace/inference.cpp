// SPDX-License-Identifier: Apache-2.0
/// @file inference.cpp
/// @brief 事後 GPR 予測、共分散、サンプリング、および LOO の実装および明示的実体化。
/// @details 事前分解済みコレスキーモデルに対して事後平均、対角/完全予測共分散、決定的なコレスキー
/// 事後サンプル、および閉形式 Leave-One-Out 予測を計算する。

#include "cxxgpr/workspace/inference.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/rng.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "core/finite_simd.hpp"
#include "gpr/engine_common.hpp"
#include "kernel/cross_level.hpp"
#include "linalg/blas_backend.hpp"
#include "linalg/rfp.hpp"
#include "workspace/predict_diagonal.hpp"

namespace cxxgpr
{

    namespace
    {

        /// @brief 学習特徴量、コレスキー因子、重みベクトル alpha、およびクエリ特徴量を検証する。
        /// @details ワークスペースバッファを確保・変更する前に、非空性、n x n 因子形状、長さ n の alpha、
        /// 特徴量列数の一致、および alpha の有限性を強制する。
        /// @param[in] x_train 列優先の n x d 学習特徴量行列ビュー。
        /// @param[in] l_factor 正方 n x n 下三角コレスキー因子ビュー。
        /// @param[in] alpha Refine 精度で事前求解された重みベクトル A^-1 * y。
        /// @param[in] x_query 列優先の m x d クエリ特徴量行列ビュー。
        /// @return 成功時は空の expected、いずれかの検査に失敗した場合は GprError。
        /// @retval GprErrorCode::EmptyInput いずれかの入力ビューまたは alpha スパンが空の場合。
        /// @retval GprErrorCode::LengthMismatch l_factor が n x n でない、または alpha.size() != n の場合。
        /// @retval GprErrorCode::DimensionMismatch x_query.cols() != x_train.cols() の場合。
        /// @retval GprErrorCode::NonFiniteInput alpha に NaN または +/-Inf が含まれる場合。
        [[nodiscard]] std::expected<void, GprError> validate_predict_inputs(
            MatrixRef<float> x_train, RfpRef<float> l_factor, std::span<const double> alpha, MatrixRef<float> x_query
        )
        {
            // 検証順序を適用する: 非空 -> 因子および alpha 次元 -> 特徴量次元 -> 有限性。
            if (x_train.is_empty() || x_query.is_empty() || l_factor.is_empty() || l_factor.data() == nullptr
                || alpha.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            const std::size_t n = x_train.rows();
            const std::size_t d = x_train.cols();
            if (l_factor.order() != n)
            {
                return std::unexpected(
                    GprError::length_mismatch("Cholesky factor dimension must match training samples")
                );
            }
            if (alpha.size() != n)
            {
                return std::unexpected(GprError::length_mismatch("alpha length must match training sample count"));
            }
            if (x_query.cols() != d)
            {
                return std::unexpected(GprError::dimension_mismatch(x_query.cols(), d));
            }
            for (const auto val : alpha)
            {
                if (!std::isfinite(val))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief K_* = k(X, X_*) を評価し、事後平均 mu_* = K_*^T * alpha を計算し、V = L^-1 * K_* を解く。
        /// @details 必要に応じてワークスペースを単調拡張し、Storage 精度で交差共分散を計算して Refine 精度で
        /// K_*^T * alpha を out_mean に累積し、linalg::solve_lower_in_place() により workspace.query_k_star を
        /// インプレースで上書きする。
        /// @param[in] kernel コンパイル済み実行層カーネル木。
        /// @param[in] x_train 列優先の n x d 学習座標行列。
        /// @param[in] l_factor 正方 n x n 下三角コレスキー因子 L。
        /// @param[in] alpha Refine 精度で事前求解された重みベクトル A^-1 * y。
        /// @param[in] x_query 列優先の m x d クエリ座標行列。
        /// @param[in,out] workspace K_* および続く V = L^-1 * K_* を格納する再利用可能クエリワークスペース。
        /// @param[out] out_mean 事後平均 mu_* を受け取る長さ m にリサイズされる出力ベクトル。
        /// @return 成功時は空の expected、不正入力・カーネルエラー・求解失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput 入力が空の場合。
        /// @retval GprErrorCode::LengthMismatch l_factor または alpha のサイズが n と一致しない場合。
        /// @retval GprErrorCode::DimensionMismatch x_query.cols() != x_train.cols() または ARD 次元と不一致の場合。
        /// @retval GprErrorCode::NonFiniteInput alpha または座標に NaN または +/-Inf が含まれる場合。
        /// @retval GprErrorCode::SizeOverflow ワークスペース次元が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor に非正の対角ピボットがある場合。
        [[nodiscard]] std::expected<void, GprError> compute_mean_and_v_into(
            const CompiledKernel<float>& kernel,
            MatrixRef<float> x_train,
            RfpRef<float> l_factor,
            std::span<const double> alpha,
            MatrixRef<float> x_query,
            QueryWorkspace& workspace,
            std::vector<double>& out_mean
        )
        {
            using Storage = float;
            using Refine = double;

            if (auto valid = validate_predict_inputs(x_train, l_factor, alpha, x_query); !valid.has_value())
            {
                return valid;
            }

            const std::size_t n = x_train.rows();
            const std::size_t m = x_query.rows();
            const std::size_t d = x_train.cols();

            // 次元が現在容量を超えた場合にのみクエリワークスペースを 1 回拡張する。
            if (auto ens = workspace.ensure(n, m, d, kernel.nested_depth()); !ens.has_value())
            {
                return ens;
            }

            // 交差共分散行列 K_* = k(X_train, X_query) を query_k_star へ評価する。
            MatrixMut<Storage> k_star_mut(workspace.query_k_star.data(), n, m, n);
            MatrixMut<Storage> scratch_mut(workspace.query_scratch.data(), n, m, n);
            if (auto cross =
                    kernel.apply_cross_points(x_train, x_query, k_star_mut, scratch_mut, workspace.query_nested);
                !cross.has_value())
            {
                return cross;
            }

            // K_* を上書きする前に、Refine 精度で事後平均 mu_* = K_*^T * alpha を計算する。
            out_mean.resize(m);
            const std::size_t n_local = n;
            const std::size_t m_local = m;
            const Storage* k_star_ptr = workspace.query_k_star.data();
            const Refine* alpha_ptr = alpha.data();
            Refine* mean_ptr = out_mean.data();

            const auto m_signed = static_cast<std::ptrdiff_t>(m_local);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_local * m_local) >= 65536U)
#endif
            for (std::ptrdiff_t col_idx = 0; col_idx < m_signed; ++col_idx)
            {
                const auto j = static_cast<std::size_t>(col_idx);
                const Storage* col_ptr = k_star_ptr + (j * n_local);
                mean_ptr[j] = detail::dot_accum<Refine>(col_ptr, alpha_ptr, n_local);
            }

            // 後続の分散/共分散射影のため、K_* をインプレースで V = L^-1 * K_* に上書きする。
            if (auto solve = linalg::rfp::rfp_solve_lower_in_place(
                    l_factor, k_star_mut, linalg::detail::FactorValidation::Check
                );
                !solve.has_value())
            {
                return solve;
            }

            return {};
        }

    }  // namespace

    /// @brief 倍精度交差カーネル評価を 1 回のみ列ブロック実行し、平均算出と単精度 L 求解・分散算出を融合する。
    /// @param[in] kernel_f64 倍精度コンパイル済みカーネル。
    /// @param[in] likelihood 学習済みガウス尤度。
    /// @param[in] x_train_f64 倍精度学習座標。
    /// @param[in] l_f32 検証済みの単精度 RFP コレスキー因子。
    /// @param[in] alpha 改良済み倍精度重み。
    /// @param[in] x_query_f64 倍精度クエリ座標。
    /// @param[in] options 予測オプション。
    /// @param[in,out] ws 再利用可能クエリワークスペース。
    /// @param[out] out 出力予測モーメント。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    std::expected<void, GprError> detail::predict_mixed_streamed_into(
        const CompiledKernel<double>& kernel_f64,
        const GaussianLikelihood& likelihood,
        MatrixRef<double> x_train_f64,
        RfpRef<float> l_f32,
        std::span<const double> alpha,
        MatrixRef<double> x_query_f64,
        const PredictOptions& options,
        QueryWorkspace& ws,
        Prediction<double>& out
    )
    {
        const std::size_t n = x_train_f64.rows();
        const std::size_t d = x_train_f64.cols();
        const std::size_t m = x_query_f64.rows();
        if (n == 0U || m == 0U || d == 0U || l_f32.is_empty() || l_f32.data() == nullptr || alpha.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (l_f32.order() != n || alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("factor or alpha size mismatch in prediction"));
        }
        if (x_query_f64.cols() != d)
        {
            return std::unexpected(GprError::dimension_mismatch(x_query_f64.cols(), d));
        }

        constexpr std::size_t k_stream_block_cols = 64U;
        const std::size_t block_cols = std::min(m, k_stream_block_cols);
        const std::size_t num_tiles = (m + block_cols - 1U) / block_cols;
        const std::size_t n_slots = detail::select_predict_tile_slots(n, m, num_tiles);
        const std::size_t depth = kernel_f64.nested_depth();
        auto diag_scratch_len = checked_mul(depth + 1U, m);
        auto per_slot_bxd = checked_mul(block_cols, d);
        auto per_slot_bnm = checked_mul(n, block_cols);
        auto total_bxd = detail::checked_mul_all(n_slots, block_cols, d);
        auto total_bnm = detail::checked_mul_all(n_slots, n, block_cols);
        auto total_depth = checked_mul(n_slots, depth);
        if (!diag_scratch_len.has_value())
        {
            return std::unexpected(std::move(diag_scratch_len).error());
        }
        if (!per_slot_bxd.has_value() || !total_bxd.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        if (!per_slot_bnm.has_value() || !total_bnm.has_value() || !total_depth.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }

        if (ws.query_kss_f64.size() < m)
        {
            ws.query_kss_f64.resize(m);
        }
        if (ws.query_diag_scratch_f64.size() < *diag_scratch_len)
        {
            ws.query_diag_scratch_f64.resize(*diag_scratch_len);
        }
        if (auto diag = kernel_f64.fill_diag(
                x_query_f64, std::span<double>(ws.query_kss_f64.data(), m), ws.query_diag_scratch_f64
            );
            !diag.has_value())
        {
            return diag;
        }
        for (std::size_t feat = 0U; feat < d; ++feat)
        {
            if (!detail::all_finite_simd(&x_train_f64(0U, feat), n))
            {
                return std::unexpected(GprError::non_finite_input());
            }
        }

        if (ws.query_x_block_f64.size() < *total_bxd)
        {
            ws.query_x_block_f64.resize(*total_bxd);
        }
        if (ws.query_k_block_f64.size() < *total_bnm)
        {
            ws.query_k_block_f64.resize(*total_bnm);
        }
        if (ws.query_scratch_block_f64.size() < *total_bnm)
        {
            ws.query_scratch_block_f64.resize(*total_bnm);
        }
        if (ws.query_k_star.size() < *total_bnm)
        {
            ws.query_k_star.resize(*total_bnm);
        }
        if (ws.query_nested_f64.depth() < *total_depth || ws.query_nested_f64.rows() < n
            || ws.query_nested_f64.cols() < block_cols)
        {
            ws.query_nested_f64.resize(
                std::max(ws.query_nested_f64.depth(), *total_depth), std::max(ws.query_nested_f64.rows(), n),
                std::max(ws.query_nested_f64.cols(), block_cols)
            );
        }

        out.mean.resize(m);
        out.variance.resize(m);
        out.variance_kind = options.variance_kind;

        auto eval_tile = [&](std::size_t tile_idx, std::size_t slot_idx) -> std::optional<GprError>
        {
            const std::size_t row_offset = tile_idx * block_cols;
            const std::size_t cols_cur = std::min(block_cols, m - row_offset);
            double* const x_blk_ptr = ws.query_x_block_f64.data() + (slot_idx * (*per_slot_bxd));
            double* const kb64_ptr = ws.query_k_block_f64.data() + (slot_idx * (*per_slot_bnm));
            double* const sb64_ptr = ws.query_scratch_block_f64.data() + (slot_idx * (*per_slot_bnm));
            float* const kb32_ptr = ws.query_k_star.data() + (slot_idx * (*per_slot_bnm));

            for (std::size_t feat = 0U; feat < d; ++feat)
            {
                std::copy_n(&x_query_f64(row_offset, feat), cols_cur, x_blk_ptr + (feat * cols_cur));
            }
            const MatrixRef<double> xqb_ref(x_blk_ptr, cols_cur, d, cols_cur);
            const MatrixMut<double> kb64_mut(kb64_ptr, n, cols_cur, n);
            const MatrixMut<double> sb64_mut(sb64_ptr, n, cols_cur, n);
            {
                const detail::ScopedCrossEvalHint cross_hint(slot_idx * depth, true);
                if (auto ap =
                        kernel_f64.apply_cross_points(x_train_f64, xqb_ref, kb64_mut, sb64_mut, ws.query_nested_f64);
                    !ap.has_value())
                {
                    return std::move(ap).error();
                }
            }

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
                out.mean[row_offset + c] = detail::dot_accum<double>(col64, alpha.data(), n);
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
                out.variance[row_offset + c] =
                    ws.query_kss_f64[row_offset + c] - detail::dot_accum<double>(v_col, v_col, n);
            }
            return std::nullopt;
        };

#ifdef _OPENMP
        if (n_slots >= 2U)
        {
            std::optional<GprError> first_err;
            std::size_t first_err_tile = num_tiles;
            std::atomic<bool> failed{false};
            const auto num_tiles_s = static_cast<std::ptrdiff_t>(num_tiles);
#    pragma omp parallel num_threads(static_cast<int>(n_slots))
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
                    if (auto tile_err = eval_tile(t, slot_idx); tile_err.has_value())
                    {
                        failed.store(true, std::memory_order_relaxed);
#    pragma omp critical(cxxgpr_predict_stream_tile_err)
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
        }
        else
#endif
        {
            for (std::size_t t = 0U; t < num_tiles; ++t)
            {
                if (auto tile_err = eval_tile(t, 0U); tile_err.has_value())
                {
                    return std::unexpected(std::move(*tile_err));
                }
            }
        }

        const double noise_var =
            (options.variance_kind == VarianceKind::Observation) ? likelihood.noise_variance() : 0.0;
        for (std::size_t j = 0U; j < m; ++j)
        {
            const double latent_var = out.variance[j];
            if (!std::isfinite(latent_var))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out.variance[j] = std::max(0.0, latent_var) + noise_var;
        }
        return {};
    }

    /// @brief 事前確保済みバッファを用いて事後平均および対角予測分散を out へ計算する。
    /// @details compute_mean_and_v_into() を呼んで mu_* と V = L^-1 * K_* を得た後、ヒープ確保なしで
    /// workspace.query_kss に k(x*_j, x*_j) を評価し、max(0, k_** - ||v_j||_2^2) (+ sigma_n^2) を求める。
    /// @param[in] kernel Storage 精度のコンパイル済み実行層カーネル木。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] x_train Storage 精度の列優先 n x d 学習特徴量行列。
    /// @param[in] l_factor A = K + sigma_n^2 I の正方 n x n 下三角コレスキー因子 L。
    /// @param[in] alpha Refine 精度の事前求解済み重みベクトル A^-1 * y (長さ n)。
    /// @param[in] x_query Storage 精度の列優先 m x d クエリ特徴量行列。
    /// @param[in] options 潜在分散または観測分散を選択する予測設定。
    /// @param[in,out] workspace 必要に応じて拡張される再利用可能クエリ予測ワークスペース。
    /// @param[out] out 長さ m の平均および分散ベクトルが格納される出力先 Prediction 構造体。
    /// @return 成功時は空の expected、不正入力・次元・三角求解失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x_train、x_query、l_factor、または alpha が空の場合。
    /// @retval GprErrorCode::LengthMismatch l_factor が n x n でない、または alpha.size() != n の場合。
    /// @retval GprErrorCode::DimensionMismatch x_query.cols() != x_train.cols() または ARD 次元と不一致の場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または座標に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::SizeOverflow ワークスペースサイジングが std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor に非正の対角ピボットがある場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
    std::expected<void, GprError> predict_into(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x_train,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        MatrixRef<float> x_query,
        const PredictOptions& options,
        QueryWorkspace& workspace,
        Prediction<double>& out
    )
    {
        using Storage = float;
        using Refine = double;

        if (auto mv = compute_mean_and_v_into(kernel, x_train, l_factor, alpha, x_query, workspace, out.mean);
            !mv.has_value())
        {
            return mv;
        }

        const std::size_t n = x_train.rows();
        const std::size_t m = x_query.rows();
        std::span<Storage> kss_span(workspace.query_kss.data(), m);
        if (auto diag = kernel.fill_diag(x_query, kss_span, workspace.query_diag_scratch); !diag.has_value())
        {
            return diag;
        }

        out.variance.resize(m);
        out.variance_kind = options.variance_kind;

        const Refine noise_var = (options.variance_kind == VarianceKind::Observation)
            ? static_cast<Refine>(likelihood.noise_variance())
            : Refine{0};
        const Storage* v_ptr = workspace.query_k_star.data();
        const Storage* kss_ptr = workspace.query_kss.data();
        Refine* var_ptr = out.variance.data();

        const auto m_signed = static_cast<std::ptrdiff_t>(m);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n * m) >= 65536U)
#endif
        for (std::ptrdiff_t col_idx = 0; col_idx < m_signed; ++col_idx)
        {
            const auto j = static_cast<std::size_t>(col_idx);
            const Storage* v_col = v_ptr + (j * n);
            const auto sq_norm = detail::dot_accum<Refine>(v_col, v_col, n);
            const auto prior_var = static_cast<Refine>(kss_ptr[j]);
            var_ptr[j] = prior_var - sq_norm;
        }

        for (std::size_t j = 0; j < m; ++j)
        {
            const Refine latent_var = var_ptr[j];
            if (!std::isfinite(latent_var))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            var_ptr[j] = std::max(Refine{0}, latent_var) + noise_var;
        }

        return {};
    }

    /// @brief クエリ点 x_query に対する事後平均および対角予測分散を計算する。
    /// @details Prediction<double> インスタンスを確保し、predict_into() に委譲する。
    /// @param[in] kernel Storage 精度のコンパイル済み実行層カーネル木。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] x_train Storage 精度の列優先 n x d 学習特徴量行列。
    /// @param[in] l_factor A = K + sigma_n^2 I の正方 n x n 下三角コレスキー因子 L。
    /// @param[in] alpha Refine 精度の事前求解済み重みベクトル A^-1 * y (長さ n)。
    /// @param[in] x_query Storage 精度の列優先 m x d クエリ特徴量行列。
    /// @param[in] options 潜在分散または観測分散を選択する予測設定。
    /// @param[in,out] workspace 必要に応じて拡張される再利用可能クエリ予測ワークスペース。
    /// @return 値が格納された Prediction<double>、predict_into() 失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x_train、x_query、l_factor、または alpha が空の場合。
    /// @retval GprErrorCode::LengthMismatch l_factor が n x n でない、または alpha.size() != n の場合。
    /// @retval GprErrorCode::DimensionMismatch x_query.cols() != x_train.cols() または ARD 次元と不一致の場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または座標に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::SizeOverflow ワークスペースサイジングが std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor に非正の対角ピボットがある場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf の場合。
    std::expected<Prediction<double>, GprError> predict(
        const CompiledKernel<float>& kernel,
        const GaussianLikelihood& likelihood,
        MatrixRef<float> x_train,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        MatrixRef<float> x_query,
        const PredictOptions& options,
        QueryWorkspace& workspace
    )
    {
        Prediction<double> result;
        if (auto res = predict_into(kernel, likelihood, x_train, l_factor, alpha, x_query, options, workspace, result);
            !res.has_value())
        {
            return std::unexpected(std::move(res).error());
        }
        return result;
    }

    /// @brief 閉形式 Leave-One-Out 予測平均および分散 (GPML §5.4.2) を out へ計算する。
    /// @details linalg::inv_diag_from_chol_l() で q_ii = [A^-1]_ii を評価した後、
    /// mu_LOO,i = y_i - alpha_i / q_ii および sigma^2_LOO,i = 1 / q_ii を計算する
    /// (options.variance_kind == VarianceKind::Latent の場合は sigma_n^2 を減算してゼロクランプする)。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] l_factor A = K + sigma_n^2 I の正方 n x n 下三角コレスキー因子 L。
    /// @param[in] alpha Refine 精度の事前求解済み重みベクトル A^-1 * y (長さ n)。
    /// @param[in] y_train Refine 精度の変換済み学習目的変数ベクトル y (長さ n)。
    /// @param[in] options 潜在または観測 LOO 分散を選択する予測設定。
    /// @param[in,out] scratch_rfp L^-1 計算用の呼び出し元提供次数 n 可変 RFP ワークスペース。
    /// @param[in,out] scratch_diag [A^-1]_ii を受け取る呼び出し元提供の長さ n 可変スパン。
    /// @param[out] out LOO 平均および分散が格納される出力先 Prediction 構造体。
    /// @return 成功時は空の expected、不正入力・バッファ・非正 q_ii 時は GprError。
    /// @retval GprErrorCode::EmptyInput l_factor、alpha、または y_train が空の場合。
    /// @retval GprErrorCode::LengthMismatch l_factor が非正方、または alpha/y_train/scratch サイズ不一致の場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または y_train に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor が特異または q_ii <= 0 を生じる場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 1 / q_ii、LOO 平均、または LOO 分散が非有限へ
    /// オーバーフローする場合。
    std::expected<void, GprError> loo_predict_into(
        const GaussianLikelihood& likelihood,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options,
        RfpMut<float> scratch_rfp,
        std::span<double> scratch_diag,
        Prediction<double>& out
    )
    {
        using Refine = double;

        // 非空性・因子形状・ベクトル長・有限性を事前に検証する。
        if (l_factor.is_empty() || l_factor.data() == nullptr || alpha.empty() || y_train.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = l_factor.order();
        if (alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("alpha length must match factor dimension"));
        }
        if (y_train.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("y_train length must match factor dimension"));
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(alpha[i]) || !std::isfinite(y_train[i]))
            {
                return std::unexpected(GprError::non_finite_input());
            }
        }

        // ヒープバッファを確保せずに倍精度で A^-1 = (L * L^T)^-1 の対角成分を計算する。
        if (auto inv_res = linalg::rfp::rfp_inv_diag_from_l(
                l_factor, scratch_rfp, scratch_diag, linalg::detail::FactorValidation::Check
            );
            !inv_res.has_value())
        {
            return inv_res;
        }

        out.mean.resize(n);
        out.variance.resize(n);
        out.variance_kind = options.variance_kind;

        // GPML §5.4.2 の閉形式 LOO 平均 y_i - alpha_i / [A^-1]_ii および分散 1 / [A^-1]_ii を評価する。
        const auto noise_var = static_cast<Refine>(likelihood.noise_variance());
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto q_ii = static_cast<Refine>(scratch_diag[i]);
            if (!std::isfinite(q_ii) || q_ii <= Refine{0})
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            const Refine inv_q = Refine{1} / q_ii;
            const Refine mean_i = y_train[i] - (alpha[i] / q_ii);
            const Refine var_i =
                (options.variance_kind == VarianceKind::Observation) ? inv_q : std::max(Refine{0}, inv_q - noise_var);
            // 非正規化の正の q_ii は上の > 0 検査を通過するが、1 / q_ii や alpha_i / q_ii は Inf
            // にオーバーフローし得る。
            if (!std::isfinite(inv_q) || !std::isfinite(mean_i) || !std::isfinite(var_i))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out.mean[i] = mean_i;
            out.variance[i] = var_i;
        }

        return {};
    }

    /// @brief 閉形式 Leave-One-Out 予測平均および分散 (GPML §5.4.2) を計算する。
    /// @details 一時的な n x n および長さ n のスクラッチバッファを確保して loo_predict_into() に委譲する。
    /// @param[in] likelihood sigma_n^2 を提供する観測ガウスノイズ尤度。
    /// @param[in] l_factor A = K + sigma_n^2 I の正方 n x n 下三角コレスキー因子 L。
    /// @param[in] alpha Refine 精度の事前求解済み重みベクトル A^-1 * y (長さ n)。
    /// @param[in] y_train Refine 精度の変換済み学習目的変数ベクトル y (長さ n)。
    /// @param[in] options 潜在または観測 LOO 分散を選択する予測設定。
    /// @return 値が格納された LOO Prediction<double>、失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput l_factor、alpha、または y_train が空の場合。
    /// @retval GprErrorCode::SizeOverflow n * n が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::LengthMismatch l_factor が非正方、または alpha/y_train 長が不一致の場合。
    /// @retval GprErrorCode::NonFiniteInput alpha または y_train に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::NonPositiveDefiniteMatrix l_factor が特異または q_ii <= 0 を生じる場合。
    /// @retval GprErrorCode::NonFiniteKernelValue 1 / q_ii、LOO 平均、または LOO 分散が非有限へ
    /// オーバーフローする場合。
    std::expected<Prediction<double>, GprError> loo_predict(
        const GaussianLikelihood& likelihood,
        RfpRef<float> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options
    )
    {
        using Storage = float;

        if (l_factor.is_empty() || l_factor.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = l_factor.order();
        auto rfp_len = checked_rfp_size(n);
        if (!rfp_len.has_value())
        {
            return std::unexpected(std::move(rfp_len).error());
        }
        std::vector<Storage> scratch_rfp(*rfp_len);
        std::vector<double> scratch_diag(n);
        RfpMut<Storage> scratch_mut(scratch_rfp.data(), n);

        Prediction<double> result;
        if (auto res =
                loo_predict_into(likelihood, l_factor, alpha, y_train, options, scratch_mut, scratch_diag, result);
            !res.has_value())
        {
            return std::unexpected(std::move(res).error());
        }
        return result;
    }

    /// @brief `loo_predict_f64` を実行する。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] l_factor `l_factor` パラメータ。
    /// @param[in] alpha `alpha` パラメータ。
    /// @param[in] y_train 学習用目的変数スパン。
    /// @param[in] options 予測または評価の動作オプション。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    std::expected<Prediction<double>, GprError> loo_predict_f64(
        const GaussianLikelihood& likelihood,
        RfpRef<double> l_factor,
        std::span<const double> alpha,
        std::span<const double> y_train,
        const PredictOptions& options
    )
    {
        if (l_factor.is_empty() || l_factor.data() == nullptr || alpha.empty() || y_train.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        const std::size_t n = l_factor.order();
        if (alpha.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("alpha length must match factor dimension"));
        }
        if (y_train.size() != n)
        {
            return std::unexpected(GprError::length_mismatch("y_train length must match factor dimension"));
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(alpha[i]) || !std::isfinite(y_train[i]))
            {
                return std::unexpected(GprError::non_finite_input());
            }
        }
        auto rfp_len = checked_rfp_size(n);
        if (!rfp_len.has_value())
        {
            return std::unexpected(std::move(rfp_len).error());
        }
        std::vector<double> scratch_rfp(*rfp_len);
        std::vector<double> scratch_diag(n);
        RfpMut<double> scratch_mut(scratch_rfp.data(), n);
        if (auto inv_res = linalg::rfp::rfp_inv_diag_from_l(
                l_factor, scratch_mut, scratch_diag, linalg::detail::FactorValidation::Check
            );
            !inv_res.has_value())
        {
            return std::unexpected(std::move(inv_res).error());
        }
        Prediction<double> out;
        out.mean.resize(n);
        out.variance.resize(n);
        out.variance_kind = options.variance_kind;
        const double noise_var = likelihood.noise_variance();
        for (std::size_t i = 0; i < n; ++i)
        {
            const double q_ii = scratch_diag[i];
            if (!std::isfinite(q_ii) || q_ii <= 0.0)
            {
                return std::unexpected(GprError::non_positive_definite_matrix());
            }
            const double inv_q = 1.0 / q_ii;
            const double mean_i = y_train[i] - (alpha[i] / q_ii);
            const double var_i =
                (options.variance_kind == VarianceKind::Observation) ? inv_q : std::max(0.0, inv_q - noise_var);
            if (!std::isfinite(inv_q) || !std::isfinite(mean_i) || !std::isfinite(var_i))
            {
                return std::unexpected(GprError::non_finite_kernel_value());
            }
            out.mean[i] = mean_i;
            out.variance[i] = var_i;
        }
        return out;
    }

}  // namespace cxxgpr
