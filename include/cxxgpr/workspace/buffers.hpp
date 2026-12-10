// SPDX-License-Identifier: Apache-2.0
/// @file buffers.hpp
/// @brief 厳密ガウス過程回帰（Exact GPR）向けの事前確保済み学習・クエリ時ワークスペースバッファ。
/// @details 最適化およびクエリのホットパス内でヒープ確保をゼロにして周辺尤度および事後予測ルーチンを
/// 実行できるよう、WorkspaceCore、FitBuffers、および QueryWorkspace を
/// 宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief 周辺尤度評価間で共有される再利用可能なコア学習バッファ。
    /// @details k_matrix、exp_buf、コレスキー方程式の右辺 rhs／解 alpha、パラメータロールバック用
    /// バッファ、およびツリー評価用バッファを所有する。
    struct WorkspaceCore
    {
        /// @brief コレスキー因子およびカーネル行列の格納スカラー型。
        using Storage = float;

        /// @brief n 個の学習点に合わせてコアバッファを確保する。
        /// @details k_matrix、exp_buf、および rhs を確保する前に n > 0 を検証し、rfp_size(n) が
        /// std::size_t をオーバーフローしないことを確認する。
        /// @param[in] n 学習サンプル数（行列次数）。
        /// @return 確保済み WorkspaceCore。n == 0 または rfp_size(n) オーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow rfp_size(n) が std::size_t をオーバーフローする場合。
        [[nodiscard]] static std::expected<WorkspaceCore, GprError> create(std::size_t n);

        /// @brief このワークスペースが確保対象とする学習サンプル数 n を返す。
        /// @details デフォルト構築された未初期化インスタンスでは 0 となる。
        /// @return 学習次数 n。
        [[nodiscard]] std::size_t order() const noexcept { return order_; }

        /// @brief k_matrix に対する変更可能な通常下三角 RFP ビューを返す。
        /// @details 係数行列 A = K + sigma_n^2 I またはその下三角コレスキー因子 L を参照する。
        /// @return k_matrix の変更可能な通常下三角 RFP ビュー。
        [[nodiscard]] RfpMut<Storage> k_mut() noexcept;
        /// @brief k_matrix に対する読み取り専用の通常下三角 RFP ビューを返す。
        /// @details factor_and_mll() 後の分解済み下三角コレスキー因子 L を参照する。
        /// @return k_matrix の読み取り専用通常下三角 RFP ビュー。
        [[nodiscard]] RfpRef<Storage> k_ref() const noexcept;
        /// @brief exp_buf に対する変更可能な通常下三角 RFP ビューを返す。
        /// @details カーネル評価および逆行列計算用スクラッチとして使用する。
        /// @return exp_buf の変更可能な通常下三角 RFP ビュー。
        [[nodiscard]] RfpMut<Storage> exp_mut() noexcept;
        /// @brief 学習次数 n。
        std::size_t order_ = 0;
        /// @brief 係数行列 A = K + sigma_n^2 I、その後は下三角コレスキー因子 L（通常下三角 RFP パック）。
        std::vector<Storage> k_matrix;
        /// @brief カーネル評価および連立方程式解法用の再利用可能 RFP スクラッチ。
        std::vector<Storage> exp_buf;
        /// @brief 右辺ベクトル y、その後はコレスキー解 alpha（長さ n）。
        std::vector<Storage> rhs;
        /// @brief 分解失敗時のロールバック用スクラッチパラメータベクトル。
        std::vector<double> theta;
        /// @brief ツリー評価用の事前確保済みネスト中間バッファ。
        NestedBuffers<Storage> nested;
    };

    /// @brief WorkspaceCore と任意の DistanceCache を組み合わせた学習バッファ。
    /// @details 学習時距離キャッシュにおけるメモリと速度のトレードオフを制御する。
    struct FitBuffers
    {
        /// @brief 格納スカラー型。
        using Storage = float;

        /// @brief n 点用の学習バッファを確保し、任意で距離キャッシュを有効化する。
        /// @details WorkspaceCore を確保し、enable_distance_cache が true の場合は空の DistanceCache を構築する。
        /// @param[in] n 学習サンプル数。
        /// @param[in] enable_distance_cache 反復評価向けに任意の DistanceCache を確保する場合は true。
        /// @return 確保済み FitBuffers。n == 0 またはサイズ計算オーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow rfp_size(n) が std::size_t をオーバーフローする場合。
        [[nodiscard]] static std::expected<FitBuffers, GprError> create(
            std::size_t n,
            bool enable_distance_cache = true
        );

        /// @brief コアの分解および評価用スクラッチバッファ。
        WorkspaceCore core;
        /// @brief 任意の学習距離キャッシュ（反復最適化評価時に構築される）。
        std::optional<DistanceCache<Storage>> dist;
    };

    /// @brief 学習済みモデルが所有する再利用可能なクエリ時予測ワークスペース。
    /// @details クエリ特徴量、相互共分散 K_*、三角方程式解 V、事前対角成分 k_**、およびネストカーネルスクラッチを
    /// 保持するため単調に拡張され、一度ウォームアップされれば反復予測時にメモリ確保を行わない。
    struct QueryWorkspace
    {
        /// @brief 格納スカラー型。
        using Storage = float;

        /// @brief バッファが n 個の学習点、m 個のクエリ、d 個の特徴量、および depth を収容できることを保証する。
        /// @details まず次元乗算の上限を検証し、現在のサイズが必要量より小さい場合のみベクトルをリサイズすることで、
        /// 同規模以下のクエリ間で既存のヒープ容量を維持する。
        /// @param[in] n 学習サンプル数。
        /// @param[in] m クエリ点数。
        /// @param[in] d 特徴量次元数。
        /// @param[in] nested_depth カーネルツリーのネストバッファ深さ。
        /// @return 成功時は空の expected、空次元またはサイズオーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n == 0、m == 0、または d == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow m * d、n * m、または (nested_depth + 1) * m が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<void, GprError> ensure(
            std::size_t n, std::size_t m, std::size_t d, std::size_t nested_depth
        );

        /// @brief 倍精度の変換済みクエリ特徴量（m x d、列優先）。
        std::vector<double> query_xs;
        /// @brief Storage スカラー型へキャストされたクエリ特徴量（m x d、列優先）。
        std::vector<Storage> query_x;
        /// @brief 相互共分散 k(X, X*)、その後は L^-1 K_*（n x m、列優先）。
        std::vector<Storage> query_k_star;
        /// @brief 相互共分散ツリー評価用スクラッチ（n x m、列優先）。
        std::vector<Storage> query_scratch;
        /// @brief 相互共分散評価用のネスト中間バッファ。
        NestedBuffers<Storage> query_nested;
        /// @brief 各クエリ点の事前対角成分 k(x*_j, x*_j)（長さ m）。
        std::vector<Storage> query_kss;
        /// @brief ゼロアロケーション対角ツリー評価用スクラッチ（長さ (nested_depth + 1) * m 以上）。
        std::vector<Storage> query_diag_scratch;
        /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度クエリ座標ブロック（min(m, 32) x d）。
        std::vector<double> query_x_block_f64;
        /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度相互共分散ブロック（n x min(m, 32)）。
        std::vector<double> query_k_block_f64;
        /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度相互評価スクラッチブロック（n x min(m, 32)）。
        std::vector<double> query_scratch_block_f64;
        /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度ネストツリーバッファ（depth x n x min(m, 32)）。
        NestedBuffers<double> query_nested_f64;
        /// @brief f64 因子保持時に使用する再利用可能な倍精度事前対角 k(x*_j, x*_j) バッファ（長さ m）。
        std::vector<double> query_kss_f64;
        /// @brief f64 因子保持時に使用する再利用可能な倍精度対角スクラッチ（(nested_depth + 1) * m）。
        std::vector<double> query_diag_scratch_f64;
        /// @brief 現在の学習点数容量 n。
        std::size_t train_n = 0;
        /// @brief 現在のクエリ点数容量 m。
        std::size_t query_m = 0;
        /// @brief 現在の特徴量次元容量 d。
        std::size_t dims = 0;
    };





}  // namespace cxxgpr
