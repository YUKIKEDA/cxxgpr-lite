// SPDX-License-Identifier: Apache-2.0
/// @file engine_common.hpp
/// @brief 座標ベースおよび提供距離ベースの GPR エンジン間で共有されるライブラリ非公開ヘルパー。

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/linalg/parallel.hpp"
#include "cxxgpr/precision/refine.hpp"
#include "cxxgpr/transform/target.hpp"
#include "cxxgpr/workspace/inference.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#    include <immintrin.h>
#endif

#ifdef _OPENMP
#    include <omp.h>
#endif

#include "gpr/mixed_refine.hpp"
#include "kernel/rfp_ops.hpp"
#include "linalg/blas_backend.hpp"
#include "linalg/rfp.hpp"

/// @brief 内部実装名前空間 `cxxgpr::detail`。
namespace cxxgpr::detail
{

    /// @brief 等長の 2 つのスパンの内積を倍精度で累積計算する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] a `a` パラメータ。
    /// @param[in] b `b` パラメータ。
    /// @return `engine_dot_f64` の計算結果。
    template <typename T>
    [[nodiscard]] inline double engine_dot_f64(std::span<const T> a, std::span<const T> b) noexcept
    {
        return dot_accum<double>(a.data(), b.data(), a.size());
    }

    /// @brief 学習バッファ内の現在のコレスキー因子と対になるパラメータベクトルおよび負の MLL を追跡する。
    class LastFactorTracker
    {
    public:
        /// @brief `LastFactorTracker` インスタンスを構築する。
        /// @param[in] dim `dim` パラメータ。
        explicit LastFactorTracker(std::size_t dim) : params_(dim, 0.0) {}

        /// @brief `invalidate` を実行する。
        void invalidate() noexcept { valid_ = false; }

        /// @brief `record` を実行する。
        /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
        /// @param[in] mll `mll` パラメータ。
        void record(std::span<const double> params, double mll) noexcept
        {
            std::ranges::copy(params, params_.begin());
            mll_ = mll;
            valid_ = true;
        }

        /// @brief `matches` を実行する。
        /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
        /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
        [[nodiscard]] bool matches(std::span<const double> params) const noexcept
        {
            if (!valid_ || params.size() != params_.size())
            {
                return false;
            }
            for (std::size_t i = 0; i < params.size(); ++i)
            {
                if (std::bit_cast<std::uint64_t>(params[i]) != std::bit_cast<std::uint64_t>(params_[i]))
                {
                    return false;
                }
            }
            return true;
        }

        /// @brief `last_mll` を実行する。
        /// @return `last_mll` の計算結果。
        [[nodiscard]] double last_mll() const noexcept { return mll_; }

    private:
        /// @brief `params_` を保持するメンバまたは定数。
        std::vector<double> params_;
        /// @brief `mll_` を保持するメンバまたは定数。
        double mll_{0.0};
        /// @brief `valid_` を保持するメンバまたは定数。
        bool valid_{false};
    };

    /// @brief パラメータベクトル長を検証し、カーネルおよび尤度のパラメータを適用する。
    /// @tparam KernelT コンパイル済みカーネル型。
    /// @param[in,out] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in,out] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] params 平坦化された無制約ハイパーパラメータスパン。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <typename KernelT>
    [[nodiscard]] inline std::expected<void, GprError> apply_kernel_and_likelihood_params(
        KernelT& kernel, GaussianLikelihood& likelihood, std::span<const double> params
    )
    {
        const std::size_t nk = kernel.num_params();
        if (params.size() != nk + 1U)
        {
            return std::unexpected(GprError::length_mismatch("parameter length must match kernel + noise params"));
        }
        if (auto kp = kernel.set_params(params.subspan(0, nk)); !kp.has_value())
        {
            return kp;
        }
        return likelihood.set_params(params.subspan(nk, 1U));
    }

    /// @brief 区間バッファ長を検証し、カーネル境界に続いて尤度ノイズ境界を書き込む。
    /// @tparam KernelT コンパイル済みカーネル型。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in,out] out 計算結果の書き込み先出力バッファ。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <typename KernelT>
    [[nodiscard]] inline std::expected<void, GprError> fill_kernel_and_likelihood_intervals(
        const KernelT& kernel, const GaussianLikelihood& likelihood, std::span<Interval> out
    )
    {
        const std::size_t nk = kernel.num_params();
        if (out.size() != nk + 1U)
        {
            return std::unexpected(GprError::length_mismatch("interval buffer length must match parameter count"));
        }
        if (auto kb = kernel.bounds_into(out.subspan(0, nk)); !kb.has_value())
        {
            return kb;
        }
        return likelihood.bounds_into(out.subspan(nk, 1U));
    }

    /// @brief 最適化ループで float RFP コレスキー分解が失敗したときにのみ遅延確保される倍精度 RFP ワークスペース。
    struct DoubleFallbackWorkspace
    {
        /// @brief `n` を保持するメンバまたは定数。
        std::size_t n = 0U;
        /// @brief `k_matrix` を保持するメンバまたは定数。
        std::vector<double> k_matrix;
        /// @brief `exp_buf` を保持するメンバまたは定数。
        std::vector<double> exp_buf;
        /// @brief `rhs` を保持するメンバまたは定数。
        std::vector<double> rhs;
        /// @brief `nested` を保持するメンバまたは定数。
        NestedBuffers<double> nested;

        /// @brief `ensure` を実行する。
        /// @param[in] order `order` パラメータ。
        /// @param[in] nested_depth `nested_depth` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        [[nodiscard]] std::expected<void, GprError> ensure(std::size_t order, std::size_t nested_depth)
        {
            auto rfp_len = checked_rfp_size(order);
            if (!rfp_len.has_value())
            {
                return std::unexpected(std::move(rfp_len).error());
            }
            n = order;
            if (k_matrix.size() < *rfp_len)
            {
                k_matrix.assign(*rfp_len, 0.0);
            }
            if (exp_buf.size() < *rfp_len)
            {
                exp_buf.assign(*rfp_len, 0.0);
            }
            if (rhs.size() < order)
            {
                rhs.assign(order, 0.0);
            }
            if (nested_depth > 0U && (nested.rfp_depth() < nested_depth || nested.rfp_stride() < *rfp_len))
            {
                nested.resize_rfp(nested_depth, order);
            }
            return {};
        }

        /// @brief `k_mut` を実行する。
        /// @return `k_mut` の計算結果。
        [[nodiscard]] RfpMut<double> k_mut() noexcept { return {k_matrix.data(), n}; }

        /// @brief `k_ref` を実行する。
        /// @return `k_ref` の計算結果。
        [[nodiscard]] RfpRef<double> k_ref() const noexcept { return {k_matrix.data(), n}; }

        /// @brief `exp_mut` を実行する。
        /// @return `exp_mut` の計算結果。
        [[nodiscard]] RfpMut<double> exp_mut() noexcept { return {exp_buf.data(), n}; }
    };

    /// @brief 最適化ループで float RFP コレスキー分解が連続失敗した際に float 試行をスキップし、
    /// 一定間隔でプローブ復帰を判定するヒステリシス制御。
    struct FloatFallbackHysteresis
    {
        /// @brief `k_enter_f64_after` を保持するメンバまたは定数。
        static constexpr std::size_t k_enter_f64_after = 2U;
        /// @brief `k_probe_interval` を保持するメンバまたは定数。
        static constexpr std::size_t k_probe_interval = 32U;

        /// @brief `consecutive_f32_failures` を保持するメンバまたは定数。
        std::size_t consecutive_f32_failures = 0U;
        /// @brief `f64_steps_since_probe` を保持するメンバまたは定数。
        std::size_t f64_steps_since_probe = 0U;
        /// @brief `prefer_f64` を保持するメンバまたは定数。
        bool prefer_f64 = false;

        /// @brief 今回の評価で float 試行をスキップして直接 double 経路を使うべきなら true。
        /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
        [[nodiscard]] bool should_skip_f32() noexcept
        {
            if (!prefer_f64)
            {
                return false;
            }
            ++f64_steps_since_probe;
            if (f64_steps_since_probe >= k_probe_interval)
            {
                f64_steps_since_probe = 0U;
                return false;
            }
            return true;
        }

        /// @brief `record_f32_success` を実行する。
        void record_f32_success() noexcept
        {
            consecutive_f32_failures = 0U;
            f64_steps_since_probe = 0U;
            prefer_f64 = false;
        }

        /// @brief `record_f32_cholesky_failure` を実行する。
        void record_f32_cholesky_failure() noexcept
        {
            ++consecutive_f32_failures;
            if (consecutive_f32_failures >= k_enter_f64_after)
            {
                prefer_f64 = true;
                f64_steps_since_probe = 0U;
            }
        }
    };

    /// @brief 組み立て済みの RFP グラム行列 (float または double) にノイズ分散を加算し、L を分解し、alpha を解いて MLL
    /// を計算する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @tparam CoreWs コアワークスペースバッファ型。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] y_train 学習用目的変数スパン。
    /// @param[in,out] core コレスキー分解および MLL 計算用のコアワークスペース。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    template <typename T, typename CoreWs>
    [[nodiscard]] inline std::expected<double, GprError> factor_assembled_k_rfp_and_mll(
        const GaussianLikelihood& likelihood, std::span<const T> y_train, CoreWs& core
    )
    {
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
        auto logdet = linalg::rfp::rfp_log_det_from_l(core.k_ref(), linalg::detail::FactorValidation::AlreadyValidated);
        if (!logdet.has_value())
        {
            return std::unexpected(std::move(logdet).error());
        }
        const double y_alpha = engine_dot_f64(y_train, std::span<const T>(core.rhs.data(), n));
        const double mll = 0.5 * (y_alpha + *logdet + (static_cast<double>(n) * std::log(2.0 * std::numbers::pi)));
        if (!std::isfinite(mll))
        {
            return std::unexpected(GprError::non_finite_kernel_value());
        }
        return mll;
    }

    /// @brief f64 フォールバック予測における 1 列ブロック分の平均および潜在分散の更新を計算する。
    /// @param[in] l_f64 `l_f64` パラメータ。
    /// @param[in] alpha `alpha` パラメータ。
    /// @param[in] k_ss `k_ss` パラメータ。
    /// @param[in,out] k_block `k_block` パラメータ。
    /// @param[in] col_begin 処理対象列ブロックの開始インデックス。
    /// @param[in,out] out_mean `out_mean` パラメータ。
    /// @param[in,out] out_variance `out_variance` パラメータ。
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
    /// @param[in] variance_kind `variance_kind` パラメータ。
    /// @param[in,out] out_variance `out_variance` パラメータ。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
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

    /// @brief 評価済みの対数行列式と解かれた alpha から負の MLL を計算する。
    /// @param[in] logdet `logdet` パラメータ。
    /// @param[in] y_f64 倍精度の目的変数スパン。
    /// @param[in] alpha `alpha` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    [[nodiscard]] inline std::expected<double, GprError> compute_mll_from_logdet_and_alpha(
        double logdet, std::span<const double> y_f64, std::span<const double> alpha
    )
    {
        const double y_alpha = engine_dot_f64(y_f64, alpha);
        const double mll =
            0.5 * (y_alpha + logdet + (static_cast<double>(y_f64.size()) * std::log(2.0 * std::numbers::pi)));
        if (!std::isfinite(mll))
        {
            return std::unexpected(GprError::non_finite_kernel_value());
        }
        return mll;
    }

    /// @brief float RFP 因子 L と倍精度重み alpha から負の対数周辺尤度を計算する。
    /// @param[in] l_ref `l_ref` パラメータ。
    /// @param[in] y_f64 倍精度の目的変数スパン。
    /// @param[in] alpha `alpha` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    [[nodiscard]] inline std::expected<double, GprError> compute_mll_from_factor_and_alpha(
        RfpRef<float> l_ref, std::span<const double> y_f64, std::span<const double> alpha
    )
    {
        auto logdet = linalg::rfp::rfp_log_det_from_l(l_ref);
        if (!logdet.has_value())
        {
            return std::unexpected(std::move(logdet).error());
        }
        return compute_mll_from_logdet_and_alpha(*logdet, y_f64, alpha);
    }

    /// @brief 座標ベースおよび提供距離ベース GPR エンジン共通の混合精度 RefineSystem アダプタ。
    /// @tparam Adapter `matvec_and_inf_norm(v, av_out, compute_b_inf, diag_offset)`、
    /// `release_scratch()`、および `eval_full_rfp(a_mut, scratch_mut)` を提供するポリシー。
    template <typename Adapter> class MixedRefineSystem final : public RefineSystem
    {
    public:
        /// @brief `MixedRefineSystem` インスタンスを構築する。
        /// @param[in] adapter `adapter` パラメータ。
        /// @param[in] y_f64 倍精度の目的変数スパン。
        /// @param[in,out] l_f32_vec `l_f32_vec` パラメータ。
        /// @param[in] diag_offset `diag_offset` パラメータ。
        MixedRefineSystem(
            Adapter adapter, std::span<const double> y_f64, std::vector<float>& l_f32_vec, double diag_offset
        ) :
            adapter_(std::move(adapter)),
            y_f64_(y_f64),
            l_f32_vec_(&l_f32_vec),
            l_f32_(l_f32_vec.data(), y_f64.size()),
            diag_offset_(diag_offset),
            r_f32_buf_(y_f64.size(), 0.0F)
        {
        }

        /// @brief `rhs` を実行する。
        /// @return `rhs` の計算結果。
        [[nodiscard]] std::span<const double> rhs() const noexcept override { return y_f64_; }

        /// @brief `residual` を実行する。
        /// @param[in] w `w` パラメータ。
        /// @param[in] r_out `r_out` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        [[nodiscard]] std::expected<double, GprError> residual(
            std::span<const double> w, std::span<double> r_out
        ) override
        {
            const std::size_t n = y_f64_.size();
            std::vector<double> av(n, 0.0);
            auto norm = matvec_and_inf_norm(w, av, true);
            if (!norm.has_value())
            {
                return std::unexpected(std::move(norm).error());
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                r_out[i] = y_f64_[i] - av[i];
            }
            return *norm;
        }

        /// @brief `matvec_and_inf_norm` を実行する。
        /// @param[in] v `v` パラメータ。
        /// @param[in] av_out `av_out` パラメータ。
        /// @param[in] compute_b_inf `compute_b_inf` パラメータ。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        [[nodiscard]] std::expected<double, GprError> matvec_and_inf_norm(
            std::span<const double> v, std::span<double> av_out, bool compute_b_inf
        )
        {
            return adapter_.matvec_and_inf_norm(v, av_out, compute_b_inf, diag_offset_);
        }

        /// @brief `apply_preconditioner` を実行する。
        /// @param[in] r `r` パラメータ。
        /// @param[in] z `z` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        [[nodiscard]] std::expected<void, GprError> apply_preconditioner(std::span<const double> r, std::span<double> z)
        {
            return apply_scaled_f32_preconditioner(l_f32_.as_ref(), r, std::span<float>(r_f32_buf_), z);
        }

        /// @brief `correct` を実行する。
        /// @param[in] r `r` パラメータ。
        /// @param[in] w `w` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        [[nodiscard]] std::expected<void, GprError> correct(std::span<const double> r, std::span<double> w) override
        {
            const std::size_t n = r.size();
            for (std::size_t i = 0; i < n; ++i)
            {
                r_f32_buf_[i] = static_cast<float>(r[i]);
            }
            if (auto solve = linalg::rfp::rfp_solve_llt_in_place(
                    l_f32_.as_ref(), std::span<float>(r_f32_buf_), linalg::detail::FactorValidation::AlreadyValidated
                );
                !solve.has_value())
            {
                return solve;
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                w[i] += static_cast<double>(r_f32_buf_[i]);
            }
            return {};
        }

        /// @brief `accept` を実行する。
        /// @return 成功時は計算結果、失敗時は `GprError`。
        [[nodiscard]] std::expected<bool, GprError> accept(std::span<const double> /*w*/, double /*tol*/) override
        {
            return true;
        }

        /// @brief `fallback` を実行する。
        /// @param[in] w `w` パラメータ。
        /// @return 成功時は空の `expected`、失敗時は `GprError`。
        [[nodiscard]] std::expected<void, GprError> fallback(std::span<double> w) override
        {
            adapter_.release_scratch();
            std::vector<float>{}.swap(r_f32_buf_);
            if (l_f32_vec_ != nullptr)
            {
                std::vector<float>{}.swap(*l_f32_vec_);
            }
            l_f32_ = RfpMut<float>{};

            const std::size_t n = y_f64_.size();
            auto rfp_len = checked_rfp_size(n);
            if (!rfp_len.has_value())
            {
                return std::unexpected(std::move(rfp_len).error());
            }
            std::vector<double> a_f64;
            if constexpr (requires { adapter_.take_preassembled_rfp(); })
            {
                a_f64 = adapter_.take_preassembled_rfp();
                if (a_f64.size() < *rfp_len)
                {
                    return std::unexpected(GprError::length_mismatch("preassembled RFP buffer size mismatch"));
                }
            }
            else
            {
                a_f64.resize(*rfp_len);
                std::vector<double> scratch_f64(*rfp_len);
                RfpMut<double> a_init_mut(a_f64.data(), n);
                RfpMut<double> sc_mut(scratch_f64.data(), n);
                if (auto ap = adapter_.eval_full_rfp(a_init_mut, sc_mut); !ap.has_value())
                {
                    return ap;
                }
            }
            RfpMut<double> a_mut(a_f64.data(), n);
            if (auto dg = linalg::rfp::rfp_add_to_diag(a_mut, diag_offset_); !dg.has_value())
            {
                return dg;
            }
            if (auto ch = linalg::rfp::rfp_cholesky_in_place(a_mut, CholeskyStage::Fit); !ch.has_value())
            {
                return ch;
            }
            std::ranges::copy(y_f64_, w.begin());
            if (auto sv = linalg::rfp::rfp_solve_llt_in_place(
                    a_mut.as_ref(), w, linalg::detail::FactorValidation::AlreadyValidated
                );
                !sv.has_value())
            {
                return sv;
            }
            auto logdet =
                linalg::rfp::rfp_log_det_from_l(a_mut.as_ref(), linalg::detail::FactorValidation::AlreadyValidated);
            if (!logdet.has_value())
            {
                return std::unexpected(std::move(logdet).error());
            }
            fallback_logdet_ = *logdet;
            fallback_l_f64_ = std::move(a_f64);
            used_f64_fallback_ = true;
            return {};
        }

        /// @brief `used_f64_fallback` を実行する。
        /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
        [[nodiscard]] bool used_f64_fallback() const noexcept { return used_f64_fallback_; }

        /// @brief `take_fallback_l_f64` を実行する。
        /// @return `take_fallback_l_f64` の計算結果。
        [[nodiscard]] std::vector<double> take_fallback_l_f64() noexcept { return std::move(fallback_l_f64_); }

        /// @brief `fallback_logdet` を実行する。
        /// @return `fallback_logdet` の計算結果。
        [[nodiscard]] const std::optional<double>& fallback_logdet() const noexcept { return fallback_logdet_; }

    private:
        /// @brief `adapter_` を保持するメンバまたは定数。
        Adapter adapter_;
        /// @brief `y_f64_` を保持するメンバまたは定数。
        std::span<const double> y_f64_;
        /// @brief `l_f32_vec_` を保持するメンバまたは定数。
        std::vector<float>* l_f32_vec_{nullptr};
        /// @brief `l_f32_` を保持するメンバまたは定数。
        RfpMut<float> l_f32_;
        /// @brief `diag_offset_` を保持するメンバまたは定数。
        double diag_offset_{0.0};
        /// @brief `r_f32_buf_` を保持するメンバまたは定数。
        std::vector<float> r_f32_buf_;
        /// @brief `fallback_l_f64_` を保持するメンバまたは定数。
        std::vector<double> fallback_l_f64_;
        /// @brief `used_f64_fallback_` を保持するメンバまたは定数。
        bool used_f64_fallback_{false};
        /// @brief `fallback_logdet_` を保持するメンバまたは定数。
        std::optional<double> fallback_logdet_;
    };

    /// @brief 事前組み立て済み倍精度 RFP グラム行列上で MKL `dsymv`/`dgemv` を用いる共通高速反復改良アダプタ。
    /// @details 座標ベース `Gpr`（中規模次数 `n <= 2048`）および提供距離ベース `DistanceGpr` 間で共有し、
    /// 反復ごとのカーネル再評価を単一の RFP 事前組み立て + L2/L3 常駐 BLAS-2 演算へ置換する。またフォールバック時は
    /// `take_preassembled_rfp()` により追加確保・再評価ゼロで直接 `LAPACKE_dpftrf_work` に移行する。
    struct PreassembledRfpRefineAdapter
    {
        /// @brief 対角シフト加算前の倍精度通常下三角 RFP グラム行列。
        std::vector<double> k64_rfp;
        /// @brief 学習標本数（正方行列次数 `n`）。
        std::size_t n_train{0U};
        /// @brief `||B||_inf` 算出用の行絶対値和スクラッチバッファ。
        std::vector<double> row_abs;

        /// @brief 事前組み立て済み倍精度 RFP バッファを受け取ってアダプタを構築する。
        /// @param[in] gram_rfp 長さ `rfp_size(n)` の倍精度 RFP グラム行列。
        /// @param[in] n 行列次数。
        PreassembledRfpRefineAdapter(std::vector<double>&& gram_rfp, std::size_t n) :
            k64_rfp(std::move(gram_rfp)),
            n_train(n),
            row_abs(n, 0.0)
        {
        }

        /// @brief 連続する非対角スライス `off_ptr[0..off_len)` の絶対値を行和とアンカー和へ分岐なし SIMD 累積する。
        /// @param[in] off_ptr 非対角連続スライス先頭ポインタ。
        /// @param[in,out] dst_partner 対応するパートナー行の `row_abs` スライス先頭ポインタ。
        /// @param[in] off_len 非対角要素数。
        /// @return スライス全体の絶対値総和。
        [[nodiscard]] static double accumulate_offdiag_abs_simd(
            const double* off_ptr, double* dst_partner, std::size_t off_len
        ) noexcept
        {
            std::size_t idx = 0U;
            double abs_anchor = 0.0;
#ifdef __AVX2__
            const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
            __m256d vacc = _mm256_setzero_pd();
            for (; idx + 4U <= off_len; idx += 4U)
            {
                const __m256d vx = _mm256_and_pd(_mm256_loadu_pd(off_ptr + idx), abs_mask);
                vacc = _mm256_add_pd(vacc, vx);
                const __m256d vp = _mm256_loadu_pd(dst_partner + idx);
                _mm256_storeu_pd(dst_partner + idx, _mm256_add_pd(vp, vx));
            }
            const __m128d vlo = _mm256_castpd256_pd128(vacc);
            const __m128d vhi = _mm256_extractf128_pd(vacc, 1);
            const __m128d vsum2 = _mm_add_pd(vlo, vhi);
            const __m128d vshuf = _mm_unpackhi_pd(vsum2, vsum2);
            abs_anchor = _mm_cvtsd_f64(_mm_add_sd(vsum2, vshuf));
#endif
            for (; idx < off_len; ++idx)
            {
                const double av = std::abs(off_ptr[idx]);
                abs_anchor += av;
                dst_partner[idx] += av;
            }
            return abs_anchor;
        }

        /// @brief RFP 3 ブロック上で `(K + diag_offset I) * v` および必要に応じて `||K + diag_offset I||_inf`
        /// を計算する。
        /// @param[in] v 長さ `n_train` の入力ベクトル。
        /// @param[out] out_bv 長さ `n_train` の出力行列ベクトル積。
        /// @param[in] compute_b_inf 無限大ノルムを同時算出する場合に true。
        /// @param[in] diag_offset 対角シフト（観測ノイズ分散）。
        /// @return `compute_b_inf` が true の場合は無限大ノルム、それ以外は `0.0`。
        [[nodiscard]] std::expected<double, GprError> matvec_and_inf_norm(
            std::span<const double> v, std::span<double> out_bv, bool compute_b_inf, double diag_offset
        )
        {
            const std::size_t n = n_train;
            if (n == 0U || k64_rfp.size() < rfp_size(n))
            {
                return std::unexpected(GprError::empty_input());
            }
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k_half = n / 2U;
            const bool is_odd = (n & 1U) != 0U;
            const std::size_t lda = is_odd ? n : (n + 1U);
            const double* const base = k64_rfp.data();
            const double* const a11 = is_odd ? base : (base + 1U);
            const double* const a21 = is_odd ? (base + n1) : (base + k_half + 1U);
            const double* const t22 = is_odd ? (base + n) : base;

            for (std::size_t i = 0U; i < n; ++i)
            {
                out_bv[i] = diag_offset * v[i];
            }
            blas_symv_lower(n1, 1.0, a11, lda, v.data(), 1.0, out_bv.data());
            if (k_half > 0U)
            {
                blas_symv_upper(k_half, 1.0, t22, lda, v.data() + n1, 1.0, out_bv.data() + n1);
                blas_gemv(false, k_half, n1, 1.0, a21, lda, v.data(), 1.0, out_bv.data() + n1);
                blas_gemv(true, k_half, n1, 1.0, a21, lda, v.data() + n1, 1.0, out_bv.data());
            }

            if (!compute_b_inf)
            {
                return 0.0;
            }
            if (row_abs.size() < n)
            {
                row_abs.resize(n);
            }
            std::ranges::fill(row_abs, 0.0);
            const RfpRef<double> k_ref(k64_rfp.data(), n);
            for (std::size_t s = 0U; s < n1; ++s)
            {
                const auto sl = rfp_slice(k_ref, s);
                double abs_a = std::abs(sl.ptr[0] + diag_offset);
                if (sl.len > 1U)
                {
                    abs_a += accumulate_offdiag_abs_simd(sl.ptr + 1U, row_abs.data() + s + 1U, sl.len - 1U);
                }
                row_abs[s] += abs_a;
            }
            for (std::size_t s = n1; s < n; ++s)
            {
                const auto sl = rfp_slice(k_ref, s);
                const std::size_t off_len = sl.len - 1U;
                double abs_a = std::abs(sl.ptr[off_len] + diag_offset);
                if (off_len > 0U)
                {
                    abs_a += accumulate_offdiag_abs_simd(sl.ptr, row_abs.data() + n1, off_len);
                }
                row_abs[s] += abs_a;
            }
            return inf_norm(std::span<const double>(row_abs.data(), n));
        }

        /// @brief 行ノルム用スクラッチバッファのみを解放する（`k64_rfp` はフォールバック移譲用に保持）。
        void release_scratch() noexcept { std::vector<double>{}.swap(row_abs); }

        /// @brief 保持している事前組み立て済み倍精度 RFP バッファをゼロコピーでムーブ抽出する。
        /// @return ムーブされた倍精度 RFP グラム行列ベクタ。
        [[nodiscard]] std::vector<double> take_preassembled_rfp() noexcept { return std::move(k64_rfp); }

        /// @brief 事前組み立て済み倍精度 RFP バッファを出力先ビューへコピーする。
        /// @param[out] gram_mut コピー先の倍精度 RFP ビュー。
        /// @return 成功時は空の `expected`、サイズ不一致時は `GprError`。
        [[nodiscard]] std::expected<void, GprError> eval_full_rfp(
            RfpMut<double> gram_mut, RfpMut<double> /*scratch_mut*/
        ) const
        {
            const std::size_t rlen = rfp_size(n_train);
            if (gram_mut.order() != n_train || k64_rfp.size() < rlen)
            {
                return std::unexpected(GprError::length_mismatch("RFP buffer size mismatch"));
            }
            std::copy_n(k64_rfp.data(), rlen, gram_mut.data());
            return {};
        }
    };

    /// @brief 事前組み立て済み倍精度 RFP アダプタを用いる `MixedRefineSystem` 型エイリアス。
    using PreassembledRfpRefineSystem = MixedRefineSystem<PreassembledRfpRefineAdapter>;

    /// @brief rfp_try_cholesky_in_place() の後に float 解 + 定常反復改良、または直接倍精度フォールバックを実行する。
    /// @tparam SysT 混合精度反復改良システム型。
    /// @param[in] chol_ok `chol_ok` パラメータ。
    /// @param[in] l_f32_ref `l_f32_ref` パラメータ。
    /// @param[in] y_f64 倍精度の目的変数スパン。
    /// @param[in,out] sys `sys` パラメータ。
    /// @param[out] out_alpha `out_alpha` パラメータ。
    /// @param[out] out_l_factor_f64 `out_l_factor_f64` パラメータ。
    /// @param[out] out_summary `out_summary` パラメータ。
    /// @param[in,out] in_out_mll `in_out_mll` パラメータ。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <typename SysT>
    [[nodiscard]] inline std::expected<void, GprError> finish_mixed_refine_after_try_chol(
        bool chol_ok,
        RfpRef<float> l_f32_ref,
        std::span<const double> y_f64,
        SysT& sys,
        std::vector<double>& out_alpha,
        std::vector<double>& out_l_factor_f64,
        std::optional<RefinementSummary>& out_summary,
        double& in_out_mll
    )
    {
        const std::size_t n = y_f64.size();
        if (chol_ok)
        {
            // 通常ダイナミックレンジでは単一の前処理求解結果を MLL と初期解 alpha_0 の双方に共用し、二重求解を省く。
            std::vector<float> init_tmp_f32(n, 0.0F);
            std::optional<double> float_solve_mll;
            double max_abs_y = 0.0;
            for (std::size_t i = 0U; i < n; ++i)
            {
                max_abs_y = std::max(max_abs_y, std::abs(y_f64[i]));
                init_tmp_f32[i] = static_cast<float>(y_f64[i]);
            }
            bool init_alpha_ready = false;
            if (auto sv = linalg::rfp::rfp_solve_llt_in_place(
                    l_f32_ref, std::span<float>(init_tmp_f32), linalg::detail::FactorValidation::AlreadyValidated
                );
                sv.has_value())
            {
                auto logdet_f32 =
                    linalg::rfp::rfp_log_det_from_l(l_f32_ref, linalg::detail::FactorValidation::AlreadyValidated);
                double y_alpha_f32 = 0.0;
                bool all_sol_finite = true;
                for (std::size_t i = 0U; i < n; ++i)
                {
                    const float sol_i = init_tmp_f32[i];
                    all_sol_finite = all_sol_finite && std::isfinite(sol_i);
                    y_alpha_f32 += static_cast<double>(static_cast<float>(y_f64[i])) * static_cast<double>(sol_i);
                }
                if (logdet_f32.has_value() && std::isfinite(y_alpha_f32))
                {
                    const double val =
                        0.5 * (y_alpha_f32 + *logdet_f32 + (static_cast<double>(n) * std::log(2.0 * std::numbers::pi)));
                    if (std::isfinite(val))
                    {
                        float_solve_mll = val;
                    }
                }
                if (all_sol_finite && (max_abs_y == 0.0 || (max_abs_y >= 1e-18 && max_abs_y <= 1e18)))
                {
                    for (std::size_t i = 0U; i < n; ++i)
                    {
                        out_alpha[i] = static_cast<double>(init_tmp_f32[i]);
                    }
                    init_alpha_ready = true;
                }
            }
            if (!init_alpha_ready)
            {
                if (auto init_sv =
                        apply_scaled_f32_preconditioner(l_f32_ref, y_f64, std::span<float>(init_tmp_f32), out_alpha);
                    !init_sv.has_value())
                {
                    std::ranges::fill(out_alpha, 0.0);
                }
            }
            auto summary = refine_reevaluate_stationary(sys, out_alpha);
            if (!summary.has_value())
            {
                return std::unexpected(std::move(summary).error());
            }
            if (!sys.used_f64_fallback() && float_solve_mll.has_value())
            {
                in_out_mll = *float_solve_mll;
            }
            else
            {
                auto mll = sys.fallback_logdet().has_value()
                    ? compute_mll_from_logdet_and_alpha(*sys.fallback_logdet(), y_f64, out_alpha)
                    : compute_mll_from_factor_and_alpha(l_f32_ref, y_f64, out_alpha);
                if (!mll.has_value())
                {
                    return std::unexpected(std::move(mll).error());
                }
                in_out_mll = *mll;
            }
            if (sys.used_f64_fallback())
            {
                out_l_factor_f64 = sys.take_fallback_l_f64();
            }
            out_summary = *summary;
            return {};
        }

        if (auto fb = sys.fallback(out_alpha); !fb.has_value())
        {
            return fb;
        }
        auto mll = sys.fallback_logdet().has_value()
            ? compute_mll_from_logdet_and_alpha(*sys.fallback_logdet(), y_f64, out_alpha)
            : compute_mll_from_factor_and_alpha(l_f32_ref, y_f64, out_alpha);
        if (!mll.has_value())
        {
            return std::unexpected(std::move(mll).error());
        }
        in_out_mll = *mll;
        out_l_factor_f64 = sys.take_fallback_l_f64();
        out_summary = RefinementSummary{
            .status = RefinementStatus::FloatFactorFailed,
            .iterations = 0U,
            .final_relative_residual = 0.0,
        };
        return {};
    }

    /// @brief f64 フォールバックまたは f32 因子のいずれかに対して、元の目的変数スケールで閉形式 LOO-CV
    /// モーメントを計算する。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] n_train `n_train` パラメータ。
    /// @param[in] l_factor_f64 `l_factor_f64` パラメータ。
    /// @param[in] l_factor_f32 `l_factor_f32` パラメータ。
    /// @param[in] alpha `alpha` パラメータ。
    /// @param[in] y_transformed 変換適用後の目的変数スパン。
    /// @param[in] options 予測または評価の動作オプション。
    /// @param[in] target_transform `target_transform` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    [[nodiscard]] inline std::expected<Prediction<double>, GprError> loo_predict_with_target_transform(
        const GaussianLikelihood& likelihood,
        std::size_t n_train,
        std::span<const double> l_factor_f64,
        std::span<const float> l_factor_f32,
        std::span<const double> alpha,
        std::span<const double> y_transformed,
        const PredictOptions& options,
        const transform::FittedTargetTransform& target_transform
    )
    {
        std::expected<Prediction<double>, GprError> loo = std::unexpected(GprError::empty_input());
        if (!l_factor_f64.empty())
        {
            const RfpRef<double> l_f64_ref(l_factor_f64.data(), n_train);
            loo = loo_predict_f64(likelihood, l_f64_ref, alpha, y_transformed, options);
        }
        else
        {
            const RfpRef<float> l_f32_ref(l_factor_f32.data(), n_train);
            loo = loo_predict(likelihood, l_f32_ref, alpha, y_transformed, options);
        }
        if (!loo.has_value())
        {
            return loo;
        }
        if (auto r = target_transform.inverse_transform_mean(loo->mean); !r.has_value())
        {
            return std::unexpected(std::move(r).error());
        }
        if (auto r = target_transform.inverse_transform_variance(loo->variance); !r.has_value())
        {
            return std::unexpected(std::move(r).error());
        }
        return loo;
    }

    /// @brief オーバーフロー時に GprError::size_overflow() を返す検査付き可変長加算。
    /// @tparam Args 可変長数値引数型パック。
    /// @param[in] vals `vals` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    template <typename... Args> [[nodiscard]] inline std::expected<std::size_t, GprError> checked_add_all(Args... vals)
    {
        std::expected<std::size_t, GprError> acc = 0U;
        ((acc = acc.has_value() ? checked_add(*acc, static_cast<std::size_t>(vals)) : acc), ...);
        return acc;
    }

    /// @brief オーバーフロー時に GprError::size_overflow() を返す検査付き可変長乗算。
    /// @tparam Args 可変長数値引数型パック。
    /// @param[in] vals `vals` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    template <typename... Args> [[nodiscard]] inline std::expected<std::size_t, GprError> checked_mul_all(Args... vals)
    {
        std::expected<std::size_t, GprError> acc = 1U;
        ((acc = acc.has_value() ? checked_mul(*acc, static_cast<std::size_t>(vals)) : acc), ...);
        return acc;
    }

    /// @brief 座標ベースおよび距離ベース GPR エンジンで FitMemoryEstimate を計算するための共通入力。
    struct FitMemoryCommonInputs
    {
        /// @brief `n_samples` を保持するメンバまたは定数。
        std::size_t n_samples{0U};
        /// @brief `nd` を保持するメンバまたは定数。
        std::size_t nd{0U};
        /// @brief `rfp_len` を保持するメンバまたは定数。
        std::size_t rfp_len{0U};
        /// @brief `np` を保持するメンバまたは定数。
        std::size_t np{0U};
        /// @brief `nested_depth` を保持するメンバまたは定数。
        std::size_t nested_depth{0U};
        /// @brief `nested_depth64` を保持するメンバまたは定数。
        std::size_t nested_depth64{0U};
        /// @brief `rfp_buf_count` を保持するメンバまたは定数。
        std::size_t rfp_buf_count{0U};
        /// @brief `leaf_cache_bufs` を保持するメンバまたは定数。
        std::size_t leaf_cache_bufs{0U};
        /// @brief `training_data_bytes` を保持するメンバまたは定数。
        std::size_t training_data_bytes{0U};
        /// @brief `train_phase_distance_bytes` を保持するメンバまたは定数。
        std::size_t train_phase_distance_bytes{0U};
        /// @brief `reported_distance_cache_bytes` を保持するメンバまたは定数。
        std::size_t reported_distance_cache_bytes{0U};
        /// @brief `refine_live_base_bytes` を保持するメンバまたは定数。
        std::size_t refine_live_base_bytes{0U};
        /// @brief `panel_count` を保持するメンバまたは定数。
        std::size_t panel_count{0U};
        /// @brief `ir_vec_f64_count` を保持するメンバまたは定数。
        std::size_t ir_vec_f64_count{0U};
        /// @brief `fitted_extra_bytes` を保持するメンバまたは定数。
        std::size_t fitted_extra_bytes{0U};
        /// @brief 反復改良フェーズで倍精度 RFP グラム行列を事前組み立てする場合に true。
        bool preassemble_refine_rfp{false};
    };

    /// @brief 両 GPR エンジンで共有されるコア・改良・フォールバック・学習済みメモリ見積もりを計算する。
    /// @param[in] in `in` パラメータ。
    /// @return 成功時は計算結果、失敗時は `GprError`。
    [[nodiscard]] inline std::expected<FitMemoryEstimate, GprError> finalize_fit_memory_estimate(
        const FitMemoryCommonInputs& in
    )
    {
        constexpr std::size_t f32_bytes = sizeof(float);
        constexpr std::size_t f64_bytes = sizeof(double);

        auto km_rfp_bytes = checked_mul_all(in.rfp_buf_count, in.rfp_len, f32_bytes);
        if (!km_rfp_bytes.has_value())
        {
            return std::unexpected(std::move(km_rfp_bytes).error());
        }
        const std::size_t core_vec_bytes = (in.n_samples * f32_bytes) + (3U * in.n_samples * f64_bytes);
        auto km_res = checked_add(*km_rfp_bytes, core_vec_bytes);
        if (!km_res.has_value())
        {
            return std::unexpected(std::move(km_res).error());
        }
        const std::size_t kernel_matrix_bytes = *km_res;

        auto lc_res = checked_mul_all(in.leaf_cache_bufs, in.rfp_len, f32_bytes);
        if (!lc_res.has_value())
        {
            return std::unexpected(std::move(lc_res).error());
        }
        const std::size_t leaf_cache_bytes = *lc_res;
        const std::size_t optimizer_scratch_bytes = in.np * f64_bytes;

        auto train_res = checked_add_all(
            in.training_data_bytes, in.train_phase_distance_bytes, kernel_matrix_bytes, leaf_cache_bytes,
            optimizer_scratch_bytes
        );
        if (!train_res.has_value())
        {
            return std::unexpected(std::move(train_res).error());
        }
        const std::size_t train_phase_bytes = *train_res;

        const std::size_t block_cols = detail::refinement_sym_block_cols(in.n_samples);
        auto k_f32_bytes = checked_mul_all(in.rfp_len, f32_bytes);
        auto col_partials_bytes = checked_mul_all(3U, in.n_samples, f64_bytes);
        if (!k_f32_bytes.has_value() || !col_partials_bytes.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto live_base = checked_add_all(in.refine_live_base_bytes, *k_f32_bytes, *col_partials_bytes);
        if (!live_base.has_value())
        {
            return std::unexpected(std::move(live_base).error());
        }

        auto asm_rfp_bytes = checked_mul_all(1U + in.nested_depth, in.rfp_len, f32_bytes);
        auto asm_extra_bytes = checked_mul_all(in.n_samples, f32_bytes);
        if (!asm_rfp_bytes.has_value() || !asm_extra_bytes.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto asm_scratch = checked_add(*asm_rfp_bytes, *asm_extra_bytes);
        if (!asm_scratch.has_value())
        {
            return std::unexpected(std::move(asm_scratch).error());
        }

        auto panel_bytes = checked_mul_all(in.panel_count, in.n_samples, block_cols, f64_bytes);
        auto ir_vec_f32 = checked_mul_all(2U, in.n_samples, f32_bytes);
        auto ir_vec_f64 = checked_mul_all(in.ir_vec_f64_count, in.n_samples, f64_bytes);
        if (!panel_bytes.has_value() || !ir_vec_f32.has_value() || !ir_vec_f64.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto ir_scratch = checked_add_all(*panel_bytes, *ir_vec_f32, *ir_vec_f64);
        if (!ir_scratch.has_value())
        {
            return std::unexpected(std::move(ir_scratch).error());
        }

        auto fb_rfp_bytes = checked_mul_all(2U + in.nested_depth64, in.rfp_len, f64_bytes);
        if (!fb_rfp_bytes.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        std::size_t preasm_refine_bytes = 0U;
        if (in.preassemble_refine_rfp)
        {
            preasm_refine_bytes = *fb_rfp_bytes;
        }
        const std::size_t refinement_bytes = std::max({*asm_scratch, *ir_scratch, preasm_refine_bytes});
        auto refine_phase_bytes = checked_add(*live_base, refinement_bytes);
        if (!refine_phase_bytes.has_value())
        {
            return std::unexpected(std::move(refine_phase_bytes).error());
        }
        const std::size_t peak_bytes = std::max(train_phase_bytes, *refine_phase_bytes);
        auto fallback_phase_bytes = checked_add_all(in.refine_live_base_bytes, *col_partials_bytes, *fb_rfp_bytes);
        if (!fallback_phase_bytes.has_value())
        {
            return std::unexpected(std::move(fallback_phase_bytes).error());
        }
        const std::size_t fallback_peak_bytes = std::max(peak_bytes, *fallback_phase_bytes);

        auto fitted_x = checked_mul_all(in.nd, 2U * f64_bytes);
        auto fitted_y = checked_mul_all(in.n_samples, 3U * f64_bytes);
        auto fitted_l = checked_mul_all(in.rfp_len, f32_bytes);
        if (!fitted_x.has_value() || !fitted_y.has_value() || !fitted_l.has_value())
        {
            return std::unexpected(GprError::size_overflow());
        }
        auto fitted_res = checked_add_all(*fitted_x, *fitted_y, *fitted_l, in.fitted_extra_bytes);
        if (!fitted_res.has_value())
        {
            return std::unexpected(std::move(fitted_res).error());
        }

        return FitMemoryEstimate{
            .peak_bytes = peak_bytes,
            .fallback_peak_bytes = fallback_peak_bytes,
            .fitted_bytes = *fitted_res,
            .training_data_bytes = in.training_data_bytes,
            .distance_cache_bytes = in.reported_distance_cache_bytes,
            .kernel_matrix_bytes = kernel_matrix_bytes,
            .leaf_cache_bytes = leaf_cache_bytes,
            .optimizer_scratch_bytes = optimizer_scratch_bytes,
            .refinement_bytes = refinement_bytes,
        };
    }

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

    /// @brief クエリ列に対するブロック化倍精度フォールバック予測を実行し、分散を確定する。
    /// @tparam NestedT ネストスクラッチバッファ型。
    /// @tparam EvalCrossBlockFn クロス共分散列ブロック評価コールバック型。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] m クエリ点数または列数。
    /// @param[in] block_cols 1 ブロックあたりに処理する最大列数。
    /// @param[in] need_depth64 `need_depth64` パラメータ。
    /// @param[in] l_f64 `l_f64` パラメータ。
    /// @param[in] alpha `alpha` パラメータ。
    /// @param[in] k_ss64 `k_ss64` パラメータ。
    /// @param[in] likelihood ガウス観測ノイズ尤度モデル。
    /// @param[in] options 予測または評価の動作オプション。
    /// @param[in,out] k_block64 `k_block64` パラメータ。
    /// @param[in,out] scratch_block64 `scratch_block64` パラメータ。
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
        if (nested64.depth() < *total_depth || nested64.rows() < n || nested64.cols() < block_cols)
        {
            nested64.resize(
                std::max(nested64.depth(), *total_depth), std::max(nested64.rows(), n),
                std::max(nested64.cols(), block_cols)
            );
        }

        out.mean.resize(m);
        out.variance.resize(m);
        out.variance_kind = options.variance_kind;

        auto run_tile = [&](std::size_t tile_idx, std::size_t slot_idx) -> std::optional<GprError>
        {
            const std::size_t col_begin = tile_idx * block_cols;
            const std::size_t cols_cur = std::min(block_cols, m - col_begin);
            const std::size_t slot_off = slot_idx * (*per_slot_bnm);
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
#    pragma omp critical(cxxgpr_f64_fallback_tile_err)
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
            return finalize_predict_variances(likelihood, options.variance_kind, out.variance);
        }
#endif
        for (std::size_t t = 0U; t < num_tiles; ++t)
        {
            if (auto tile_err = run_tile(t, 0U); tile_err.has_value())
            {
                return std::unexpected(std::move(*tile_err));
            }
        }
        return finalize_predict_variances(likelihood, options.variance_kind, out.variance);
    }

}  // namespace cxxgpr::detail
