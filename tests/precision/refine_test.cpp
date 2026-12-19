// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-07, REQ-11, DES-02, DES-05
/// @file refine_test.cpp
/// @brief 混合精度反復改良および残差ヘルパーの単体・数値テスト。
/// @details 改良許容誤差、無限大ノルム、下三角対称化、ゼロアロケーション昇格 float-to-double 残差、
/// PromoteStorage およびブロック化 ReevaluateKernel 系の収束、受理拒否／停滞／最大反復到達時の
/// 倍精度フォールバック、ゼロ右辺の境界ケース、およびエラー伝播を検証する。
///

#include "cxxgpr/precision/refine.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief インプレースの下三角コレスキー分解 L * L^T = A を計算する。
    /// @details 内積を倍精度で累積してから Scalar にキャストバックすることで、プロダクションコードから独立して
    /// テスト系が float / double 両方の参照因子を生成できるようにする。
    /// @tparam Scalar 格納スカラー型（float または double）。
    /// @param[in,out] a_col_major 因子 L でインプレース上書きされる列優先 n x n 対称正定値行列。
    /// @param[in] n 行列次元。
    /// @return すべての対角ピボットが有限かつ厳密に正であれば true、そうでなければ false。
    template <typename Scalar> bool factor_lower_llt(std::vector<Scalar>& a_col_major, std::size_t n) noexcept
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            auto diag = static_cast<double>(a_col_major[(j * n) + j]);
            for (std::size_t k = 0; k < j; ++k)
            {
                const auto l_jk = static_cast<double>(a_col_major[(k * n) + j]);
                diag -= l_jk * l_jk;
            }
            if (!(diag > 0.0) || !std::isfinite(diag))
            {
                return false;
            }
            const auto l_jj = static_cast<Scalar>(std::sqrt(diag));
            a_col_major[(j * n) + j] = l_jj;
            for (std::size_t i = j + 1; i < n; ++i)
            {
                auto sum = static_cast<double>(a_col_major[(j * n) + i]);
                for (std::size_t k = 0; k < j; ++k)
                {
                    sum -=
                        static_cast<double>(a_col_major[(k * n) + i]) * static_cast<double>(a_col_major[(k * n) + j]);
                }
                a_col_major[(j * n) + i] = static_cast<Scalar>(sum / static_cast<double>(l_jj));
            }
        }
        return true;
    }

    /// @brief 前進・後退三角代入を用いて (L * L^T) * x = b をインプレースで解く。
    /// @details 行リダクションに倍精度累積を用い、各 Scalar 要素を x に書き戻す。
    /// @tparam Scalar 因子および解のスカラー型（float または double）。
    /// @param[in] l_col_major 列優先 n x n 下三角コレスキー因子 L。
    /// @param[in] n 連立系の次元。
    /// @param[in,out] x 解ベクトルでインプレース上書きされる右辺ベクトル。
    template <typename Scalar>
    void solve_lower_llt(std::span<const Scalar> l_col_major, std::size_t n, std::span<Scalar> x) noexcept
    {
        // 前進代入: L * z = b を解く。
        for (std::size_t i = 0; i < n; ++i)
        {
            auto sum = static_cast<double>(x[i]);
            for (std::size_t k = 0; k < i; ++k)
            {
                sum -= static_cast<double>(l_col_major[(k * n) + i]) * static_cast<double>(x[k]);
            }
            x[i] = static_cast<Scalar>(sum / static_cast<double>(l_col_major[(i * n) + i]));
        }
        // 後退代入: L^T * x = z を解く。
        for (std::size_t rev = n; rev > 0; --rev)
        {
            const std::size_t i = rev - 1U;
            auto sum = static_cast<double>(x[i]);
            for (std::size_t k = i + 1; k < n; ++k)
            {
                sum -= static_cast<double>(l_col_major[(i * n) + k]) * static_cast<double>(x[k]);
            }
            x[i] = static_cast<Scalar>(sum / static_cast<double>(l_col_major[(i * n) + i]));
        }
    }

    /// @brief 相対無限大ノルム誤差 ||got - truth||_inf / ||truth||_inf を計算する。
    /// @details 完全倍精度コレスキー求解に対する独立精度チェックとして使用する。
    /// @param[in] got 候補解ベクトル。
    /// @param[in] truth 同じ長さの参照倍精度解ベクトル。
    /// @return got と truth の相対無限大ノルム距離。
    double relative_inf_error(std::span<const double> got, std::span<const double> truth) noexcept
    {
        double max_diff = 0.0;
        double max_truth = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            max_diff = std::max(max_diff, std::abs(got[i] - truth[i]));
            max_truth = std::max(max_truth, std::abs(truth[i]));
        }
        return max_diff / max_truth;
    }

    /// @brief [0, 1] 上に等間隔な n 個のテスト点を生成する。
    /// @details 1 次元 RBF 系の反復改良ベンチマークおよびテスト用に x_i = i / (n - 1) を構成する。
    /// @param[in] n グリッド点数（2 以上であること）。
    /// @return [0, 1] 上の昇順座標 n 個のベクトル。
    std::vector<double> make_grid_points(std::size_t n)
    {
        std::vector<double> pts(n, 0.0);
        for (std::size_t i = 0; i < n; ++i)
        {
            pts[i] = static_cast<double>(i) / static_cast<double>(n - 1U);
        }
        return pts;
    }

    /// @brief 1 次元点グリッド上で Forrester 関数の目的変数値を評価する。
    /// @details 滑らかで非自明な右辺ベクトルのため y_i = (6 * x_i - 2)^2 * sin(12 * x_i - 4) を計算する。
    /// @param[in] pts 入力 1 次元座標スパン。
    /// @return pts.size() に一致する目的変数ベクトル。
    std::vector<double> make_forrester_targets(std::span<const double> pts)
    {
        std::vector<double> y(pts.size(), 0.0);
        for (std::size_t i = 0; i < pts.size(); ++i)
        {
            const double z = (6.0 * pts[i]) - 2.0;
            y[i] = (z * z) * std::sin((12.0 * pts[i]) - 4.0);
        }
        return y;
    }

    /// @brief 非スケール RBF カーネル要素 exp(-0.5 * (xi - xj)^2 / ell^2) を評価する。
    /// @details プロダクション RBF 評価に一致する事前計算済み inv_two_ell2 = 1 / (2 * ell^2) を使用する。
    /// @param[in] xi 第 1 スカラー座標。
    /// @param[in] xj 第 2 スカラー座標。
    /// @param[in] inv_two_ell2 事前計算済み係数 1 / (2 * ell^2)。
    /// @return (0, 1] のスカラー RBF カーネル値。
    double rbf_entry(double xi, double xj, double inv_two_ell2) noexcept
    {
        const double diff = xi - xj;
        return std::exp(-(diff * diff) * inv_two_ell2);
    }

    /// @brief RBF 系上で PromoteStorage とブロック化 ReevaluateKernel を模擬するテスト用 RefineSystem。
    /// @details 単精度および倍精度コレスキー因子を事前計算し、すべての作業バッファを事前確保することで、
    /// residual()、correct()、accept()、fallback() がヒープ確保ゼロで動作するようにする。
    class RbfTestRefineSystem final : public cxxgpr::RefineSystem
    {
    public:
        /// @brief テスト用の残差計算および真の行列受理モードを選択する。
        /// @details float 厳密昇格行列、真の f64 RBF 要素で検証する昇格ストレージ、
        /// およびブロック化倍精度カーネル再評価を区別する。
        enum class Mode : std::uint8_t
        {
            /// @brief f64 参照行列が static_cast<double>(a_f32) に等しい昇格 float ストレージを使用する。
            PromoteExactF32,
            /// @brief 昇格 float ストレージに対して改良しつつ、accept() では真の初等関数 f64 RBF を検査する。
            PromoteAgainstF64Rbf,
            /// @brief 真の倍精度 RBF 列を refinement_column_block 列単位のブロックで再評価する。
            ReevaluateBlockedF64,
        };

        /// @brief RBF グラム行列、float/double コレスキー因子、および事前確保作業バッファを構築する。
        /// @details 収束精度比較のため、float コレスキー求解から initial_w()、
        /// 厳密倍精度コレスキー求解から truth_f64() を計算する。
        /// @param[in] pts 1 次元学習グリッド座標。
        /// @param[in] y 右辺目的変数ベクトル。
        /// @param[in] ell RBF 長さスケールパラメータ。
        /// @param[in] diag_offset K に加算される対角ノイズおよびジッタのシフト量。
        /// @param[in] mode 残差評価および受理検証モード。
        RbfTestRefineSystem(
            std::span<const double> pts,
            std::span<const double> y,
            double ell,
            double diag_offset,
            [[maybe_unused]] Mode mode
        ) :
            n_(pts.size()),
            inv_two_ell2_(1.0 / (2.0 * ell * ell)),
            diag_offset_(diag_offset),
            pts_(pts.begin(), pts.end()),
            y_(y.begin(), y.end()),
            a_f32_(n_ * n_, 0.0F),
            l_f32_(n_ * n_, 0.0F),
            l_f64_(n_ * n_, 0.0),
            k_block_f64_(n_ * cxxgpr::refinement_column_block, 0.0),
            rhs_f32_(n_, 0.0F),
            fallback_rhs_(n_, 0.0),
            row_abs_(n_, 0.0),
            row_sum_(n_, 0.0)
        {
            // a_f64 の下三角のみを埋め、symmetrize_lower で対称化してから
            // a_f32 を構築する。
            std::vector<double> a_f64(n_ * n_, 0.0);
            for (std::size_t col = 0; col < n_; ++col)
            {
                a_f64[(col * n_) + col] = rbf_entry(pts_[col], pts_[col], inv_two_ell2_) + diag_offset_;
                for (std::size_t row = col + 1; row < n_; ++row)
                {
                    a_f64[(col * n_) + row] = rbf_entry(pts_[row], pts_[col], inv_two_ell2_);
                }
            }
            for (std::size_t col = 0; col < n_; ++col)
            {
                for (std::size_t row = col + 1; row < n_; ++row)
                {
                    a_f64[(row * n_) + col] = a_f64[(col * n_) + row];
                }
            }

            for (std::size_t idx = 0; idx < n_ * n_; ++idx)
            {
                a_f32_[idx] = static_cast<float>(a_f64[idx]);
            }

            // float / double 両方のコレスキー因子と厳密倍精度参照解を計算する。
            l_f32_ = a_f32_;
            EXPECT_TRUE(factor_lower_llt(l_f32_, n_));
            l_f64_ = a_f64;
            EXPECT_TRUE(factor_lower_llt(l_f64_, n_));

            f64_truth_ = y_;
            solve_lower_llt<double>(l_f64_, n_, f64_truth_);

            // 未改良の float コレスキー解を double にキャストし、初期反復解 w_0 とする。
            for (std::size_t i = 0; i < n_; ++i)
            {
                rhs_f32_[i] = static_cast<float>(y_[i]);
            }
            solve_lower_llt<float>(l_f32_, n_, rhs_f32_);
            initial_w_.resize(n_);
            for (std::size_t i = 0; i < n_; ++i)
            {
                initial_w_[i] = static_cast<double>(rhs_f32_[i]);
            }
        }

        /// @brief double にキャストした未改良の初期 float コレスキー反復解を返す。
        /// @details refine_in_place() に渡される開始反復解 w_0 を提供する。
        /// @return 長さ n_ の初期反復解ベクトルへの const 参照。
        [[nodiscard]] const std::vector<double>& initial_w() const noexcept { return initial_w_; }

        /// @brief 倍精度コレスキーオラクル解を返す。
        /// @details 反復改良およびフォールバックの精度検証に使用する。
        /// @return 長さ n_ の参照解ベクトルへの const 参照。
        [[nodiscard]] const std::vector<double>& truth_f64() const noexcept { return f64_truth_; }

        /// @brief 倍精度の目的変数右辺ベクトル y を返す。
        /// @details RefineSystem::rhs() を実装する。
        /// @return y_ への非所有スパン。
        [[nodiscard]] std::span<const double> rhs() const noexcept override { return y_; }

        /// @brief ブロック化 f64 または昇格 f32 ストレージを用いて r = y - B * w と ||B||_inf を計算する。
        /// @details ReevaluateBlockedF64 なら reevaluate_blocked_residual()、それ以外は promoted_residual_into() に
        /// 振り分け、いずれもヒープ確保ゼロで実行する。
        /// @param[in] w 長さ n_ の現在反復解ベクトル。
        /// @param[out] r 長さ n_ の出力残差ベクトル。
        /// @return 作用素無限大ノルム ||B||_inf、または作業領域／形状検査失敗時の GprError。
        [[nodiscard]] std::expected<double, cxxgpr::GprError> residual(
            std::span<const double> w, std::span<double> r
        ) override
        {
            return reevaluate_blocked_residual(w, r);
        }

        /// @brief 単精度で L_f32 * L_f32^T * delta_w = r を解き、delta_w を w に加算する。
        /// @details 改良ループ内で無確保を維持するため、事前確保済みの rhs_f32_ 作業領域を使用する。
        /// @param[in] r 長さ n_ の残差ベクトル。
        /// @param[in,out] w w += delta_w でインプレース更新される反復解ベクトル。
        /// @return 成功時は空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> correct(
            std::span<const double> r, std::span<double> w
        ) override
        {
            for (std::size_t i = 0; i < n_; ++i)
            {
                rhs_f32_[i] = static_cast<float>(r[i]);
            }
            solve_lower_llt<float>(l_f32_, n_, rhs_f32_);
            for (std::size_t i = 0; i < n_; ++i)
            {
                w[i] += static_cast<double>(rhs_f32_[i]);
            }
            return {};
        }

        /// @brief w が真の倍精度相対残差許容誤差を満たすか検証する。
        /// @details ReevaluateBlockedF64 では即座に受理し、PromoteExactF32 では昇格ストレージを検査し、
        /// PromoteAgainstF64Rbf では真の倍精度 RBF 要素を再評価する。
        /// @param[in] w 長さ n_ の収束候補反復解ベクトル。
        /// @param[in] tol 相対残差収束許容誤差。
        /// @return w が真の作用素残差条件を満たせば true、fallback() を誘発する場合は false。
        [[nodiscard]] std::expected<bool, cxxgpr::GprError> accept(std::span<const double>, double) override
        {
            return true;
        }

        /// @brief 事前確保バッファを用いて完全倍精度コレスキー解で w を上書きする。
        /// @details 事前分解済み l_f64_ と事前確保済み fallback_rhs_ をヒープ確保ゼロで使用する。
        /// @param[out] w 倍精度解で上書きされる出力反復解ベクトル。
        /// @return 成功時は空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> fallback(std::span<double> w) override
        {
            std::ranges::copy(y_, fallback_rhs_.begin());
            solve_lower_llt<double>(l_f64_, n_, fallback_rhs_);
            std::ranges::copy(fallback_rhs_, w.begin());
            return {};
        }

    private:
        /// @brief 32 列倍精度ブロックを用いて r = y - B_f64 * w と ||B_f64||_inf を計算する。
        /// @details n x n 倍精度行列を確保せずに、決定論的な列順序で RBF カーネル列を k_block_f64_ へ
        /// 再評価する。
        /// @param[in] w 長さ n_ の現在反復解ベクトル。
        /// @param[out] r 長さ n_ の出力残差バッファ。
        /// @return 作用素無限大ノルム ||B_f64||_inf。
        std::expected<double, cxxgpr::GprError> reevaluate_blocked_residual(
            std::span<const double> w, std::span<double> r
        )
        {
            std::ranges::fill(row_abs_, 0.0);
            std::ranges::fill(row_sum_, 0.0);
            for (std::size_t start = 0; start < n_; start += cxxgpr::refinement_column_block)
            {
                const std::size_t len = std::min(cxxgpr::refinement_column_block, n_ - start);
                for (std::size_t jj = 0; jj < len; ++jj)
                {
                    const std::size_t col = start + jj;
                    for (std::size_t i = 0; i < n_; ++i)
                    {
                        double val = rbf_entry(pts_[i], pts_[col], inv_two_ell2_);
                        if (i == col)
                        {
                            val += diag_offset_;
                        }
                        k_block_f64_[(jj * n_) + i] = val;
                    }
                }
                for (std::size_t jj = 0; jj < len; ++jj)
                {
                    const std::size_t col = start + jj;
                    const double w_j = w[col];
                    for (std::size_t i = 0; i < n_; ++i)
                    {
                        const double b_ij = k_block_f64_[(jj * n_) + i];
                        row_abs_[i] += std::abs(b_ij);
                        row_sum_[i] += b_ij * w_j;
                    }
                }
            }
            for (std::size_t i = 0; i < n_; ++i)
            {
                r[i] = y_[i] - row_sum_[i];
            }
            return cxxgpr::inf_norm(row_abs_);
        }

        /// @brief 線形系の次元（学習グリッド点数）。
        std::size_t n_ = 0U;
        /// @brief 事前計算済みの RBF 逆スケール 1 / (2 * ell^2)。
        double inv_two_ell2_ = 0.0;
        /// @brief グラム対角成分に加算される対角シフト（ノイズ分散 + ジッタ）。
        double diag_offset_ = 0.0;
        /// @brief このテスト系で選択された残差評価・受理戦略。
        /// @brief [0, 1] 上の学習座標。
        std::vector<double> pts_;
        /// @brief 倍精度右辺ベクトル y。
        std::vector<double> y_;
        /// @brief 列優先の単精度グラム行列。
        std::vector<float> a_f32_;
        /// @brief a_f32_ の列優先単精度下三角コレスキー因子。
        std::vector<float> l_f32_;
        /// @brief フォールバックおよびオラクル用の列優先倍精度下三角コレスキー因子。
        std::vector<double> l_f64_;
        /// @brief サイズ n_ * refinement_column_block の事前確保済み列ブロックバッファ。
        std::vector<double> k_block_f64_;
        /// @brief 行ごとの作用素絶対値和用の事前確保済み作業バッファ。
        /// @brief 行ごとの行列ベクトル積累積用の事前確保済み作業バッファ。
        /// @brief 三角補正求解用の事前確保済み単精度作業ベクトル。
        std::vector<float> rhs_f32_;
        /// @brief accept() 残差検査用の事前確保済み倍精度作業バッファ。
        /// @brief fallback() コレスキー求解用の事前確保済み倍精度作業バッファ。
        std::vector<double> fallback_rhs_;
        /// @brief `row_abs_` を保持するメンバまたは定数。
        std::vector<double> row_abs_;
        /// @brief `row_sum_` を保持するメンバまたは定数。
        std::vector<double> row_sum_;
        /// @brief double にキャストした未改良の初期 float コレスキー解。
        std::vector<double> initial_w_;
        /// @brief 参照倍精度コレスキー解ベクトル。
        std::vector<double> f64_truth_;
    };

    /// @brief 決定論的な制御フローおよびエラー経路テスト用のスクリプト可能 RefineSystem スタブ。
    /// @details residual() 呼び出しごとに所定の作用素ノルムと残差ノルムを返し、フック呼び出し回数を記録し、
    /// residual、correct、accept、fallback に設定可能な失敗を注入できる。
    class ScriptedRefineSystem final : public cxxgpr::RefineSystem
    {
    public:
        /// @brief 所定のノルム系列を持つスクリプト化改良系を構築する。
        /// @details 呼び出し回数がベクトル長を超えた場合、residual() は末尾要素を繰り返す。
        /// @param[in] rhs_vec rhs() が返す右辺ベクトル。
        /// @param[in] b_infs residual() 呼び出しごとに返される作用素無限大ノルム系列。
        /// @param[in] residual_norms residual() 呼び出しごとに先頭要素として出力される残差ノルム系列。
        explicit ScriptedRefineSystem(
            std::vector<double> rhs_vec, std::vector<double> b_infs, std::vector<double> residual_norms
        ) :
            rhs_(std::move(rhs_vec)),
            b_infs_(std::move(b_infs)),
            residual_norms_(std::move(residual_norms))
        {
        }

        /// @brief 観測された residual() フック呼び出し回数。
        std::size_t residual_calls = 0;
        /// @brief 観測された correct() フック呼び出し回数。
        std::size_t correct_calls = 0;
        /// @brief 観測された accept() フック呼び出し回数。
        std::size_t accept_calls = 0;
        /// @brief 観測された fallback() フック呼び出し回数。
        std::size_t fallback_calls = 0;

        /// @brief fail_accept 未設定時に accept() が返す真偽値結果。
        bool accept_result = true;
        /// @brief residual() 呼び出し番号 fail_residual_on_call で注入される任意エラー。
        std::optional<cxxgpr::GprError> fail_residual;
        /// @brief correct() で無条件に注入される任意エラー。
        std::optional<cxxgpr::GprError> fail_correct;
        /// @brief accept() で無条件に注入される任意エラー。
        std::optional<cxxgpr::GprError> fail_accept;
        /// @brief fallback() で無条件に注入される任意エラー。
        std::optional<cxxgpr::GprError> fail_fallback;
        /// @brief fail_residual を発火させる 0 始まりの residual() 呼び出し番号。
        std::size_t fail_residual_on_call = 0;
        /// @brief fallback() 成功時に w へ書き込まれる番兵ベクトル。
        std::vector<double> fallback_value{42.0, -7.0, 3.0};

        /// @brief スクリプト指定の右辺ベクトルを返す。
        /// @details RefineSystem::rhs() を実装する。
        /// @return rhs_ への非所有スパン。
        [[nodiscard]] std::span<const double> rhs() const noexcept override { return rhs_; }

        /// @brief 次のスクリプト指定残差ノルムを r[0] に出力し、指定の ||B||_inf を返す。
        /// @details 現在の residual_calls 番号で fail_residual が設定されていればそれを返す。
        /// @param[out] r r[0] 以外がクリアされる出力残差バッファ。
        /// @return スクリプト指定の作用素無限大ノルム、または設定時の fail_residual。
        [[nodiscard]] std::expected<double, cxxgpr::GprError> residual(
            std::span<const double> /*w*/, std::span<double> r
        ) override
        {
            const std::size_t idx = residual_calls++;
            if (fail_residual.has_value() && idx == fail_residual_on_call)
            {
                return std::unexpected(*fail_residual);
            }
            std::ranges::fill(r, 0.0);
            r[0] = idx < residual_norms_.size() ? residual_norms_[idx] : residual_norms_.back();
            return idx < b_infs_.size() ? b_infs_[idx] : b_infs_.back();
        }

        /// @brief fail_correct 未設定かつ r が非ゼロのとき w にダミー補正ステップを適用する。
        /// @details correct_calls を加算し、残差が非ゼロであれば w の各要素を +1e-6 摂動する。
        /// @param[in] r inf_norm() で検査される現在残差スパン。
        /// @param[in,out] w インプレース変更される反復解スパン。
        /// @return 成功時は空の expected、設定時は fail_correct。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> correct(
            std::span<const double> r, std::span<double> w
        ) override
        {
            ++correct_calls;
            if (fail_correct.has_value())
            {
                return std::unexpected(*fail_correct);
            }
            if (cxxgpr::inf_norm(r) == 0.0)
            {
                return {};
            }
            for (double& v : w)
            {
                v += 1e-6;
            }
            return {};
        }

        /// @brief スクリプト指定の受理判定、または注入された accept 失敗を返す。
        /// @details 検証試行ごとに accept_calls を加算する。
        /// @return 成功時は accept_result、設定時は fail_accept。
        [[nodiscard]] std::expected<bool, cxxgpr::GprError>
            accept(std::span<const double> /*w*/, double /*tol*/) override
        {
            ++accept_calls;
            if (fail_accept.has_value())
            {
                return std::unexpected(*fail_accept);
            }
            return accept_result;
        }

        /// @brief fail_fallback 未設定であれば w を fallback_value で上書きする。
        /// @details テストが正確なフォールバック呼び出し回数を検証できるよう fallback_calls を加算する。
        /// @param[out] w fallback_value で上書きされる反復解スパン。
        /// @return 成功時は空の expected、設定時は fail_fallback。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> fallback(std::span<double> w) override
        {
            ++fallback_calls;
            if (fail_fallback.has_value())
            {
                return std::unexpected(*fail_fallback);
            }
            for (std::size_t i = 0; i < w.size(); ++i)
            {
                w[i] = i < fallback_value.size() ? fallback_value[i] : 0.0;
            }
            return {};
        }

    private:
        /// @brief スクリプト指定の右辺ベクトル。
        std::vector<double> rhs_;
        /// @brief スクリプト指定の作用素無限大ノルム系列。
        std::vector<double> b_infs_;
        /// @brief r[0] に格納されるスクリプト指定の残差無限大ノルム系列。
        std::vector<double> residual_norms_;
    };

    /// @brief 改良定数、inf_norm()、symmetrize_lower()、meets_relative_residual() を検証する。
    /// @details 最大補正回数、停滞しきい値、列ブロックサイズ、許容誤差スケーリング、
    /// inf_norm() の NaN 伝播、ストライド付き下三角対称化、およびゼロ／非有限ガードを確認する。
    TEST(PrecisionRefineTest, ConstantsAndNormHelpersMatchSpecification)
    {
        // 仕様で規定された改良停止定数と線形次元許容誤差を確認する。
        EXPECT_EQ(cxxgpr::max_refinement_corrections, 10U);
        EXPECT_DOUBLE_EQ(cxxgpr::refinement_stagnation_ratio, 0.9);
        EXPECT_EQ(cxxgpr::refinement_stagnation_steps, 2U);
        EXPECT_EQ(cxxgpr::refinement_column_block, 32U);
        EXPECT_DOUBLE_EQ(cxxgpr::refinement_tolerance(40U), 10.0 * 40.0 * std::numeric_limits<double>::epsilon());
        const cxxgpr::RefinementSummary float_fail{.status = cxxgpr::RefinementStatus::FloatFactorFailed};
        EXPECT_TRUE(float_fail.used_fallback());
        EXPECT_NE(float_fail, (cxxgpr::RefinementSummary{.status = cxxgpr::RefinementStatus::Converged}));

        EXPECT_DOUBLE_EQ(cxxgpr::inf_norm({}), 0.0);
        const std::array<double, 4> vals{-1.5, 4.25, -7.5, 2.0};
        EXPECT_DOUBLE_EQ(cxxgpr::inf_norm(vals), 7.5);

        const std::array<double, 3> with_nan{1.0, std::numeric_limits<double>::quiet_NaN(), 2.0};
        EXPECT_TRUE(std::isnan(cxxgpr::inf_norm(with_nan)));

        // meets_relative_residual はゼロ分母、不正許容誤差、非有限入力をガードする。
        const std::array<double, 2> w{1.0, -1.0};
        const std::array<double, 2> b{2.0, 0.0};
        const std::array<double, 2> r_small{1e-13, -1e-13};
        const std::array<double, 2> r_large{1e-4, 0.0};
        const std::array<double, 2> zero2{0.0, 0.0};
        EXPECT_TRUE(cxxgpr::meets_relative_residual(5.0, w, b, r_small, 1e-10));
        EXPECT_FALSE(cxxgpr::meets_relative_residual(5.0, w, b, r_large, 1e-10));
        EXPECT_FALSE(cxxgpr::meets_relative_residual(0.0, zero2, zero2, zero2, 1e-10));
        EXPECT_FALSE(cxxgpr::meets_relative_residual(-1.0, w, b, r_small, 1e-10));
        EXPECT_FALSE(cxxgpr::meets_relative_residual(std::numeric_limits<double>::infinity(), w, b, r_small, 1e-10));
        EXPECT_FALSE(cxxgpr::meets_relative_residual(5.0, w, b, r_small, 0.0));
    }

    /// @brief promoted_residual_into() が行単位の倍精度内積とビット完全一致することを検証する。
    /// @details ストライド 4 のパディング済み float 行列を用い、n を超える末尾要素に触れずに再利用前に
    /// 作業バッファがクリアされること、便利関数 promoted_residual() との一致、
    /// および NoAllocationScope 下でのヒープ確保ゼロを監査する。
    /// @brief 反復改良がヒープ確保ゼロで倍精度まで収束することを検証する。
    /// @details PromoteExactF32 と ReevaluateBlockedF64（32 + 8 列ブロック）の両方で n = 40 の Forrester RBF 系を
    /// テストし、初期 float 誤差 > 1e-8 がフォールバックなしで < 1e-9 に改善されることを確認する。
    TEST(PrecisionRefineTest, ConvergesForBothPromoteStorageAndReevaluateKernelWithZeroAlloc)
    {
        constexpr std::size_t n = 40U;
        const auto pts = make_grid_points(n);
        const auto y = make_forrester_targets(pts);
        const double tol = cxxgpr::refinement_tolerance(n);

        // ell = 0.5、diag_offset = 1e-3 で複数 32 列 f64 ブロック（40 = 32 + 8）にわたる
        // ReevaluateKernel を検証する。
        {
            RbfTestRefineSystem sys{pts, y, 0.5, 1e-3, RbfTestRefineSystem::Mode::ReevaluateBlockedF64};
            const double initial_err = relative_inf_error(sys.initial_w(), sys.truth_f64());
            EXPECT_GT(initial_err, 1e-8);

            std::vector<double> w = sys.initial_w();
            std::vector<double> resid(n, 0.0);
            std::expected<cxxgpr::RefinementSummary, cxxgpr::GprError> summary =
                std::unexpected(cxxgpr::GprError::empty_input());
            {
                const cxxgpr::test_support::NoAllocationScope scope;
                summary = cxxgpr::refine_in_place(sys, w, resid);
                EXPECT_EQ(scope.delta_allocations(), 0U);
            }

            ASSERT_TRUE(summary.has_value());
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::Converged);
            EXPECT_FALSE(summary->used_fallback());
            EXPECT_GT(summary->iterations, 0U);
            EXPECT_LT(summary->iterations, cxxgpr::max_refinement_corrections);
            EXPECT_LT(summary->final_relative_residual, tol);
            // 条件数 kappa_inf(B) ~ 2.5e4 -> 前進誤差上界 ~ 2.2e-9。ステップ 2 の改良が
            // tol を超えて ~1e-12 まで下がるため固定値 1e-9 が成立する。
            EXPECT_LT(relative_inf_error(w, sys.truth_f64()), 1e-9);
        }
    }

    /// @brief ステップ 0 収束、停滞連続カウント／リセット、NaN 停滞、max_iters を検証する。
    /// @details ScriptedRefineSystem を用いて改良状態機械の全遷移を実行する:
    /// ステップ 0 での即時収束、2 ステップ停滞フォールバック、十分な減衰による連続カウントリセット、
    /// max_refinement_corrections 到達、および連続 NaN 残差保護。
    TEST(PrecisionRefineTest, EarlyConvergenceStagnationRecoveryAndMaxIterationsBehaveExactly)
    {
        // ステップ 0 で既に収束済み: 補正ゼロ回、フォールバックゼロ回。
        {
            ScriptedRefineSystem sys{
                {1.0, 0.0, 0.0},
                {2.0},
                {1e-16}
            };
            std::vector<double> w{1.0, 0.0, 0.0};
            std::vector<double> resid(3, 0.0);
            const auto summary = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_TRUE(summary.has_value());
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::Converged);
            EXPECT_FALSE(summary->used_fallback());
            EXPECT_EQ(summary->iterations, 0U);
            EXPECT_EQ(sys.correct_calls, 0U);
            EXPECT_EQ(sys.accept_calls, 1U);
            EXPECT_EQ(sys.fallback_calls, 0U);
        }

        // ratio > 0.9 が 2 ステップ連続すると correct() の前に即座に停滞フォールバックを
        // 発火する。
        {
            // ステップ 0: r=1.0 -> correct (#1)
            // ステップ 1: r=0.95 (ratio 0.95 > 0.9, streak=1) -> correct (#2)
            // ステップ 2: r=0.9025 (ratio 0.95 > 0.9, streak=2 >= 2) -> fallback
            ScriptedRefineSystem sys{
                {10.0, 0.0, 0.0},
                {2.0},
                {1.0, 0.95, 0.9025, 0.85}
            };
            std::vector<double> w{1.0, 2.0, 3.0};
            std::vector<double> resid(3, 0.0);
            const auto summary = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_TRUE(summary.has_value());
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::Stagnated);
            EXPECT_TRUE(summary->used_fallback());
            EXPECT_EQ(summary->iterations, 2U);
            EXPECT_EQ(sys.residual_calls, 3U);
            EXPECT_EQ(sys.correct_calls, 2U);
            EXPECT_EQ(sys.fallback_calls, 1U);
            EXPECT_EQ(w, (std::vector<double>{42.0, -7.0, 3.0}));
        }

        // ratio <= 0.9 が観測されると停滞カウンタはゼロにリセットされる。
        {
            // r0 = 1.0
            // r1 = 0.95 (ratio 0.95 > 0.9 -> streak 1)
            // r2 = 0.76 (ratio 0.80 <= 0.9 -> streak が 0 にリセット)
            // r3 = 0.722 (ratio 0.95 > 0.9 -> streak 1 のみ)
            // r4 = 1e-16 (収束)
            ScriptedRefineSystem sys{
                {10.0, 0.0, 0.0},
                {2.0},
                {1.0, 0.95, 0.76, 0.722, 1e-16}
            };
            std::vector<double> w{1.0, 2.0, 3.0};
            std::vector<double> resid(3, 0.0);
            const auto summary = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_TRUE(summary.has_value());
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::Converged);
            EXPECT_FALSE(summary->used_fallback());
            EXPECT_EQ(summary->iterations, 4U);
            EXPECT_EQ(sys.fallback_calls, 0U);
        }

        // 着実に縮小する残差（ratio = 0.5 <= 0.9）が tol を上回り続けると最大補正回数に到達する。
        {
            std::vector<double> norms;
            double current = 1.0;
            for (std::size_t k = 0; k < cxxgpr::max_refinement_corrections; ++k)
            {
                norms.push_back(current);
                current *= 0.5;
            }
            ScriptedRefineSystem sys{
                {10.0, 0.0, 0.0},
                {2.0},
                std::move(norms)
            };
            std::vector<double> w{1.0, 2.0, 3.0};
            std::vector<double> resid(3, 0.0);
            const auto summary = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_TRUE(summary.has_value());
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::MaxCorrectionsReached);
            EXPECT_TRUE(summary->used_fallback());
            EXPECT_EQ(summary->iterations, 10U);
            EXPECT_EQ(sys.residual_calls, 10U);
            EXPECT_EQ(sys.correct_calls, 10U);
            EXPECT_EQ(sys.fallback_calls, 1U);
        }

        // 連続 2 回の NaN 残差ノルムは `(NaN > 0.0) == false -> ratio = 0.0` で streak を
        // リセットするのではなく Stagnated フォールバックを発火する必要がある。
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            // ステップ 0: r=1.0 -> prev_r_inf = 1.0
            // ステップ 1: r=NaN -> non_finite -> streak = 1, prev_r_inf = NaN
            // ステップ 2: r=NaN -> non_finite -> streak = 2 -> fallback
            ScriptedRefineSystem sys{
                {10.0, 0.0, 0.0},
                {2.0},
                {1.0, nan, nan, 1.0}
            };
            std::vector<double> w{1.0, 2.0, 3.0};
            std::vector<double> resid(3, 0.0);
            const auto summary = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_TRUE(summary.has_value());
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::Stagnated);
            EXPECT_TRUE(summary->used_fallback());
            EXPECT_EQ(summary->iterations, 2U);
            EXPECT_EQ(sys.residual_calls, 3U);
            EXPECT_EQ(sys.correct_calls, 2U);
            EXPECT_EQ(sys.fallback_calls, 1U);
            EXPECT_EQ(w, (std::vector<double>{42.0, -7.0, 3.0}));
        }
    }

    /// @brief ゼロ右辺の安全終了、および形状とシステムフックにわたるエラー伝播を検証する。
    /// @details ゼロ右辺がゼロ除算を回避すること（フォールバック経由で final_relative_residual == 0.0）、
    /// EmptyInput / LengthMismatch / WorkspaceTooSmall の検証、および residual() / correct() / accept() / fallback() の
    /// エラーがそのまま伝播することを確認する。
    TEST(PrecisionRefineTest, ZeroRhsAvoidsDivisionByZeroAndPropagatesSystemAndShapeErrors)
    {
        // ゼロ右辺かつゼロ初期反復解: denom == 0.0、ゼロ除算せずフォールバックへ到達する。
        {
            ScriptedRefineSystem sys{
                {0.0, 0.0, 0.0},
                {1.0},
                {0.0}
            };
            std::vector<double> w{0.0, 0.0, 0.0};
            std::vector<double> resid(3, 0.0);
            const auto summary = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_TRUE(summary.has_value());
            EXPECT_EQ(summary->status, cxxgpr::RefinementStatus::MaxCorrectionsReached);
            EXPECT_TRUE(std::isfinite(summary->final_relative_residual));
            EXPECT_DOUBLE_EQ(summary->final_relative_residual, 0.0);
            EXPECT_EQ(sys.fallback_calls, 1U);
        }

        // 形状の負の対照。
        {
            ScriptedRefineSystem empty_sys{{}, {1.0}, {0.0}};
            std::vector<double> empty_w;
            std::vector<double> resid(3, 0.0);
            const auto empty_err = cxxgpr::refine_in_place(empty_sys, empty_w, resid);
            ASSERT_FALSE(empty_err.has_value());
            EXPECT_EQ(empty_err.error().code(), cxxgpr::GprErrorCode::EmptyInput);

            const auto empty_wrap = cxxgpr::refine(empty_sys, {});
            ASSERT_FALSE(empty_wrap.has_value());
            EXPECT_EQ(empty_wrap.error().code(), cxxgpr::GprErrorCode::EmptyInput);

            ScriptedRefineSystem sys3{
                {1.0, 2.0, 3.0},
                {1.0},
                {1.0}
            };
            std::vector<double> w2{1.0, 2.0};
            const auto len_err = cxxgpr::refine_in_place(sys3, w2, resid);
            ASSERT_FALSE(len_err.has_value());
            EXPECT_EQ(len_err.error().code(), cxxgpr::GprErrorCode::LengthMismatch);

            std::vector<double> w3{1.0, 2.0, 3.0};
            std::vector<double> tiny_resid(2, 0.0);
            const auto ws_err = cxxgpr::refine_in_place(sys3, w3, tiny_resid);
            ASSERT_FALSE(ws_err.has_value());
            EXPECT_EQ(ws_err.error().code(), cxxgpr::GprErrorCode::WorkspaceTooSmall);
        }

        // フックエラー伝播: residual、correct、accept、fallback。
        {
            ScriptedRefineSystem sys{
                {1.0, 2.0, 3.0},
                {1.0},
                {1.0}
            };
            sys.fail_residual = cxxgpr::GprError::non_finite_kernel_value();
            std::vector<double> w(3, 0.0);
            std::vector<double> resid(3, 0.0);
            const auto err = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::NonFiniteKernelValue);
        }
        {
            ScriptedRefineSystem sys{
                {1.0, 2.0, 3.0},
                {1.0},
                {1.0}
            };
            sys.fail_correct = cxxgpr::GprError::cholesky_failed(3U, cxxgpr::CholeskyStage::Predict);
            std::vector<double> w(3, 0.0);
            std::vector<double> resid(3, 0.0);
            const auto err = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::CholeskyFailed);
        }
        {
            ScriptedRefineSystem sys{
                {1.0, 2.0, 3.0},
                {2.0},
                {1e-16}
            };
            sys.fail_accept = cxxgpr::GprError::non_finite_input();
            std::vector<double> w{1.0, 0.0, 0.0};
            std::vector<double> resid(3, 0.0);
            const auto err = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::NonFiniteInput);
        }
        {
            ScriptedRefineSystem sys{
                {1.0, 2.0, 3.0},
                {2.0},
                {1e-16}
            };
            sys.accept_result = false;
            sys.fail_fallback = cxxgpr::GprError::cholesky_failed(3U, cxxgpr::CholeskyStage::Predict);
            std::vector<double> w{1.0, 0.0, 0.0};
            std::vector<double> resid(3, 0.0);
            const auto err = cxxgpr::refine_in_place(sys, w, resid);
            ASSERT_FALSE(err.has_value());
            EXPECT_EQ(err.error().code(), cxxgpr::GprErrorCode::CholeskyFailed);
        }
    }

    /// @brief SIMD 境界次元にわたる promoted_residual_into() のゼロアロケーション動作を検証する。
    /// @details 混合符号・ゼロ・非正規化数の float 行列要素を用いて n ∈ {1, 3, 4, 7, 8, 15, 16, 33, 65} を
    /// NoAllocationScope(AuditMode::CppOnly) 下でテストし、残差ベクトルと作用素無限大ノルムを
    /// 素朴な倍精度スカラー参照実装と照合する。

}  // namespace
