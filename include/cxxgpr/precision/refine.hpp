// SPDX-License-Identifier: Apache-2.0
/// @file refine.hpp
/// @brief 混合精度反復改良ループ、残差評価、および受容インタフェース。
/// @details 停止条件、float から double への昇格残差計算、行列対称化、および
/// 混合精度連立一次方程式の反復改良と倍精度フォールバックを駆動する RefineSystem 抽象化を
/// 定義する。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief フォールバック前に試行する最大補正ステップ数。
    inline constexpr std::size_t max_refinement_corrections = 10;

    /// @brief ステップが反復改良の停滞として計上される残差ノルム比の閾値。
    inline constexpr double refinement_stagnation_ratio = 0.9;

    /// @brief 即座にフォールバック解法を起動する連続停滞ステップ数。
    inline constexpr std::size_t refinement_stagnation_steps = 2;

    /// @brief 倍精度カーネル再評価時に 1 ブロックあたりで処理する行列列数。
    inline constexpr std::size_t refinement_column_block = 32;

    /// @brief 混合精度反復改良の停止許容誤差 10 * dim * eps_64 を返す。
    /// @details マシンイプシロンを系の次元 dim に比例してスケーリングする。
    /// @param[in] dim 線形方程式系の次元 n。
    /// @return 相対無限ノルム残差に対する収束許容誤差。
    [[nodiscard]] constexpr double refinement_tolerance(std::size_t dim) noexcept
    {
        return 10.0 * static_cast<double>(dim) * std::numeric_limits<double>::epsilon();
    }

    /// @brief 無限ノルム max_i |values[i]| を返す（空の場合は 0.0）。
    /// @details いずれかの要素が NaN の場合は即座に NaN を伝播する。
    /// @param[in] values 入力スカラーベクトルスパン。
    /// @return 最大絶対値。空の場合は 0.0、NaN を含む場合は NaN。
    [[nodiscard]] double inf_norm(std::span<const double> values) noexcept;

    /// @brief denom > 0 のもとで ||residual||_inf / (b_inf * ||w||_inf + ||b||_inf) < tol を満たすか判定する。
    /// @details 非有限オペランド、非正の許容誤差、および 0 または非有限の分母を拒否する。
    /// @param[in] b_inf 係数行列の作用素無限ノルム ||B||_inf。
    /// @param[in] w 現在の反復解ベクトル。
    /// @param[in] b 右辺ベクトル。
    /// @param[in] residual 残差ベクトル r = b - B * w。
    /// @param[in] tol 相対残差の収束閾値。
    /// @return スケール済み相対残差が有限かつ tol 未満である場合に限り true。
    [[nodiscard]] bool meets_relative_residual(
        double b_inf, std::span<const double> w, std::span<const double> b, std::span<const double> residual, double tol
    ) noexcept;

    /// @brief 混合精度反復改良ループの実行結果。
    /// @details 正常収束とフォールバック発火要因を区別する。
    enum class RefinementStatus : std::uint8_t
    {
        /// @brief 反復解が相対残差許容誤差を満たし accept() を通過した。
        Converged,
        /// @brief シフトなしの float コレスキー分解が失敗し、直接倍精度 RFP フォールバックを起動した。
        FloatFactorFailed,
        /// @brief 反復解は残差許容誤差を満たしたが、accept() が棄却しフォールバックを起動した。
        RejectedByAccept,
        /// @brief 残差が十分に縮小せず、フォールバックを起動した。
        Stagnated,
        /// @brief 収束しないまま max_refinement_corrections を使い切り、フォールバックを起動した。
        MaxCorrectionsReached,
    };

    /// @brief 反復改良によって生成される診断サマリ。
    /// @details 終了ステータス、完了した補正回数、および最終相対残差を記録する。
    struct RefinementSummary
    {
        /// @brief 反復改良ループが報告した最終終了理由。
        RefinementStatus status = RefinementStatus::MaxCorrectionsReached;
        /// @brief 終了前に実行された補正ステップ数。
        std::size_t iterations = 0;
        /// @brief 終了またはフォールバック直前に評価された相対無限ノルム残差。
        double final_relative_residual = 0.0;

        /// @brief 反復改良が倍精度フォールバック解法へ委譲した場合に true を返す。
        /// @details status != RefinementStatus::Converged と等価である。
        /// @return fallback() が呼び出された場合は true。
        [[nodiscard]] constexpr bool used_fallback() const noexcept { return status != RefinementStatus::Converged; }

        /// @brief 2 つの反復改良サマリの値等価性を比較する。
        /// @details status、iterations、および final_relative_residual を比較する。
        /// @param[in] lhs 左辺の反復改良サマリ。
        /// @param[in] rhs 右辺の反復改良サマリ。
        /// @return すべてのフィールドが等しければ true。
        [[nodiscard]] friend constexpr bool operator==(
            const RefinementSummary& lhs, const RefinementSummary& rhs
        ) noexcept = default;
    };

    /// @brief 倍精度残差に対して反復改良される抽象線形方程式系インタフェース。
    /// @details 汎用的な反復改良ループを、具体的な格納昇格またはカーネル再評価による線形系と
    /// それらの倍精度フォールバックソルバから分離する。
    class RefineSystem
    {
    public:
        /// @brief 基底ポインタ経由で線形系を安全に破棄する。
        /// @details 派生線形系の多態的所有を可能にする仮想デストラクタ。
        virtual ~RefineSystem() = default;

        /// @brief 派生系状態のスライシングを防ぐためコピー構築不可。
        /// @details 多態基底インタフェースではコピー構築を削除している。
        RefineSystem(const RefineSystem&) = delete;
        /// @brief 派生系状態のスライシングを防ぐためコピー代入不可。
        /// @details 多態基底インタフェースではコピー代入を削除している。
        /// @return *this への参照（削除済み）。
        RefineSystem& operator=(const RefineSystem&) = delete;
        /// @brief 多態基底クラス経由ではムーブ構築不可。
        /// @details 多態基底インタフェースではムーブ構築を削除している。
        RefineSystem(RefineSystem&&) = delete;
        /// @brief 多態基底クラス経由ではムーブ代入不可。
        /// @details 多態基底インタフェースではムーブ代入を削除している。
        /// @return *this への参照（削除済み）。
        RefineSystem& operator=(RefineSystem&&) = delete;

        /// @brief 倍精度の右辺ベクトル b を返す。
        /// @details *this に対する反復改良呼び出しの生存期間中、有効であり続けなければならない。
        /// @return 長さ dim の b 上の非所有スパン。
        [[nodiscard]] virtual std::span<const double> rhs() const noexcept = 0;

        /// @brief r = b - B * w を書き込み、||B||_inf を返す。
        /// @details 停止判定および補正ステップのために高精度残差を評価する。
        /// @param[in] w 長さ dim の現在の倍精度反復解。
        /// @param[out] r 長さ dim の出力残差バッファ。
        /// @return 作用素無限ノルム ||B||_inf。評価失敗時は GprError。
        [[nodiscard]] virtual std::expected<double, GprError> residual(
            std::span<const double> w, std::span<double> r
        ) = 0;

        /// @brief 保持されている低精度因子による r の解を w に加算する。
        /// @details B * delta_w = r を近似的に解く delta_w を用いて w <- w + delta_w と更新する。
        /// @param[in] r 現在の残差ベクトル b - B * w。
        /// @param[in,out] w インプレース更新される反復解ベクトル。
        /// @return 成功時は空の expected、三角方程式解法失敗時は GprError。
        /// @retval {} 補正が成功し、w がインプレース更新された。
        /// @retval GprError 派生クラスの入力検査または三角方程式解法が失敗した場合。
        [[nodiscard]] virtual std::expected<void, GprError> correct(std::span<const double> r, std::span<double> w) = 0;

        /// @brief 収束した反復解が真の高精度受容検査を満たすか検証する。
        /// @details 既定実装は無条件に true を返す。派生系は受容前に厳密な倍精度残差を
        /// 検証してもよい。
        /// @param[in] w 長さ dim の収束候補反復解。
        /// @param[in] tol 目標相対残差許容誤差。
        /// @return w を受容する場合は true、fallback() を起動する場合は false、検証失敗時は GprError。
        [[nodiscard]] virtual std::expected<bool, GprError> accept(std::span<const double> w, double tol);

        /// @brief 反復改良が早期停止した際、w を完全な倍精度フォールバック解で置き換える。
        /// @details accept() が false を返したとき、停滞したとき、または最大補正回数に達したときに呼び出される。
        /// @param[out] w 倍精度フォールバック解でインプレース上書きされる反復解ベクトル。
        /// @return 成功時は空の expected、フォールバック分解または解法が失敗した場合は GprError。
        /// @retval {} フォールバックが成功し、w がインプレース上書きされた。
        /// @retval GprError 派生クラスのフォールバック分解または解法が失敗した場合。
        [[nodiscard]] virtual std::expected<void, GprError> fallback(std::span<double> w) = 0;

    protected:
        /// @brief 派生線形系向けに多態インタフェースをデフォルト構築する。
        /// @details 抽象基底クラスの直接インスタンス化を防ぐため protected としている。
        RefineSystem() = default;
    };

    /// @brief 呼び出し元所有の残差バッファを用い、ゼロヒープアロケーションで初期反復解 w をインプレース改良する。
    /// @details 最大 max_refinement_corrections ステップまで反復し、meets_relative_residual() で収束を判定、
    /// system.accept() で検証を行い、棄却・停滞・反復上限到達時には system.fallback() へ
    /// フォールバックする。
    /// @param[in,out] system 残差、補正、受容判定、およびフォールバックを提供する多態線形系。
    /// @param[in,out] w 改良解またはフォールバック解でインプレース上書きされる初期反復解。
    /// @param[in,out] residual_scratch 中間残差用に呼び出し元が提供する長さ w.size() 以上のバッファ。
    /// @return 収束またはフォールバック結果を表す RefinementSummary。失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput w または system.rhs() が空の場合。
    /// @retval GprErrorCode::LengthMismatch w.size() != system.rhs().size() の場合。
    /// @retval GprErrorCode::WorkspaceTooSmall residual_scratch.size() < w.size() の場合。
    [[nodiscard]] std::expected<RefinementSummary, GprError> refine_in_place(
        RefineSystem& system, std::span<double> w, std::span<double> residual_scratch
    );

    /// @brief 残差スクラッチを確保して改良済み反復解ベクトルを返す利便ラッパー。
    /// @details サイズ w.size() の一時残差バッファを用いて refine_in_place() に委譲する。
    /// @param[in,out] system 残差、補正、受容判定、およびフォールバックを提供する多態線形系。
    /// @param[in] w ムーブ入力されインプレース改良される初期反復解ベクトル。
    /// @return 改良済み（またはフォールバック）解ベクトル。検証またはソルバ失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput w または system.rhs() が空の場合。
    /// @retval GprErrorCode::LengthMismatch w.size() != system.rhs().size() の場合。
    [[nodiscard]] std::expected<std::vector<double>, GprError> refine(RefineSystem& system, std::vector<double> w);

}  // namespace cxxgpr
