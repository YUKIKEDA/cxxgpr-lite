// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval.hpp
/// @brief 内部カーネルリーフ評価、パラメータ操作、およびパックARDディスパッチの宣言。
/// @details 二乗距離、座標、およびパック下三角ARD入力にわたって KernelSpec、CompiledKernel、
/// CompiledDistanceKernel で共有される低レベルリーフ演算を宣言します。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

/// @brief カーネルリーフ評価およびパラメータディスパッチの内部実装ヘルパー。
namespace cxxgpr::detail
{

    /// @brief 既存容量を再確保せずにリーフごとのARD長さスケールキャッシュベクタをインプレースで設定します。
    /// @details 各ARDリーフの長さスケールを `cached_ls[idx]` に書き込み、非ARDエントリはベクタ容量を
    /// 保持したままクリアします。
    /// @param[in] leaves コンパイル済みカーネルリーフベクタ。
    /// @param[in,out] cached_ls `leaves.size()` にリサイズされるリーフごとの長さスケールスナップショットベクタ。
    void refresh_cached_ls_entries(std::span<const KernelLeaf> leaves, std::vector<std::vector<double>>& cached_ls);

    /// @brief 組み込みリーフに対しホットパスでのメモリ確保なしで対数空間 `params` から `leaves` 内の
    /// 全リーフハイパーパラメータをアトミックに更新します。
    /// @details 検証・更新ともにメモリ確保が発生しないよう、`leaves` をインプレース更新する前に
    /// すべてのパラメータを各リーフの境界に対して検証します。
    /// @param[in,out] leaves 更新対象のコンパイル済みカーネルリーフベクタ。
    /// @param[in] params 長さ `expected_params` の対数空間パラメータスパン。
    /// @param[in] expected_params `leaves` 全体で期待される平坦化パラメータ数。
    /// @return 成功時は空の `expected`、エラー時は `leaves` を変更せず `GprError` を返します。
    /// @retval GprErrorCode::LengthMismatch `params.size() != expected_params` の場合。
    /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータがNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかの値がリーフの開区間外に出た場合。
    [[nodiscard]] std::expected<void, GprError> set_leaves_params_atomic(
        std::vector<KernelLeaf>& leaves, std::span<const double> params, std::size_t expected_params
    );

    /// @brief 単一のカーネルリーフが必要とする座標表現モードを返します。
    /// @details 等方性リーフを `Dist`、ARDおよび線形リーフを `Points`、
    /// `ConstantKernel`/`WhiteKernel` を `Either` に写像します。
    /// @param[in] leaf 検査対象のカーネルリーフバリアント。
    /// @return `leaf` に必要な `CoordMode`。
    [[nodiscard]] CoordMode leaf_coord_mode(const KernelLeaf& leaf) noexcept;

    /// @brief 合成演算子をまたいで 2 つのリーフまたは部分木の `CoordMode` 要件を結合します。
    /// @details `CoordMode::Either` は単位元として振る舞い、異なる `Dist` と `Points` の組は `CoordMode::Mixed`
    /// になります。
    /// @param[in] a 左の子ノードの座標モード。
    /// @param[in] b 右の子ノードの座標モード。
    /// @return 両部分木の要件を包含する `CoordMode`。
    [[nodiscard]] constexpr CoordMode combine_coord_mode(CoordMode a, CoordMode b) noexcept
    {
        if (a == b)
        {
            return a;
        }
        if (a == CoordMode::Either)
        {
            return b;
        }
        if (b == CoordMode::Either)
        {
            return a;
        }
        return CoordMode::Mixed;
    }

    /// @brief 単一のカーネルリーフが所有する対数空間ハイパーパラメータ数を返します。
    /// @details アクティブなバリアント要素の `num_params()` に委譲します。
    /// @param[in] leaf 検査対象のカーネルリーフバリアント。
    /// @return 対数空間ハイパーパラメータ数。
    [[nodiscard]] std::size_t leaf_num_params(const KernelLeaf& leaf) noexcept;

    /// @brief カーネルリーフの無制約対数空間ハイパーパラメータを `out` に書き込みます。
    /// @details アクティブなバリアント要素の `get_params(out)` に委譲します。
    /// @param[in] leaf 照会対象のカーネルリーフバリアント。
    /// @param[out] out サイズ `leaf_num_params(leaf)` の出力先スパン。
    /// @return 成功時は空の `expected`、スパン長不一致時は `GprError`。
    /// @retval GprErrorCode::LengthMismatch `out.size() != leaf_num_params(leaf)` の場合。
    [[nodiscard]] std::expected<void, GprError> leaf_get_params(const KernelLeaf& leaf, std::span<double> out);

    /// @brief 無制約の対数空間値からカーネルリーフのパラメータをアトミックに更新します。
    /// @details アクティブなバリアント要素の `set_params(params)` に委譲します。
    /// @param[in,out] leaf 更新対象のカーネルリーフバリアント。
    /// @param[in] params サイズ `leaf_num_params(leaf)` の対数空間パラメータ入力スパン。
    /// @return 成功時は空の `expected`、要素数不一致・非有限値・境界エラー時は `GprError`。
    /// @retval GprErrorCode::LengthMismatch `params.size() != leaf_num_params(leaf)` の場合。
    /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータがNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかの値がリーフの開区間外に出た場合。
    [[nodiscard]] std::expected<void, GprError> leaf_set_params(KernelLeaf& leaf, std::span<const double> params);

    /// @brief カーネルリーフのユーザー単位でのパラメータ開区間を `out` に書き込みます。
    /// @details アクティブなバリアント要素の `bounds_into(out)` に委譲します。
    /// @param[in] leaf 照会対象のカーネルリーフバリアント。
    /// @param[out] out サイズ `leaf_num_params(leaf)` の出力先スパン。
    /// @return 成功時は空の `expected`、スパン長不一致時は `GprError`。
    /// @retval GprErrorCode::LengthMismatch `out.size() != leaf_num_params(leaf)` の場合。
    [[nodiscard]] std::expected<void, GprError> leaf_bounds_into(const KernelLeaf& leaf, std::span<Interval> out);

    /// @brief 二乗距離からリーフの矩形相互共分散行列を評価します。
    /// @details 等方性距離リーフ、`ConstantKernel`、および `WhiteKernel`（0を書き込み）をサポートします。
    /// @tparam T カーネル評価スカラー型（`double` または `float`）。
    /// @param[in] leaf 評価対象のカーネルリーフバリアント。
    /// @param[in] dist 列優先の `n1 x n2` 二乗距離行列。
    /// @param[out] out 列優先の `n1 x n2` 出力先相互共分散行列。
    /// @param[in] validate_entries `true` の場合、評価前に `dist` の全要素が有限であることを検証します。
    /// @return 成功時は空の `expected`、不正入力または座標専用リーフの場合は `GprError`。
    /// @retval GprErrorCode::EmptyInput `dist` が空の場合。
    /// @retval GprErrorCode::LengthMismatch `out` の形状が `dist` と異なる場合。
    /// @retval GprErrorCode::NonFiniteInput `validate_entries` が `true` かつ `dist` のいずれかの要素が非有限の場合。
    /// @retval GprErrorCode::UnsupportedKernelOperation `leaf` が点座標を必要とする場合。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_cross_dist(
        const KernelLeaf& leaf, MatrixRef<T> dist, MatrixMut<T> out, bool validate_entries = true
    );

    /// @brief 座標行列 `x1`, `x2` からリーフの矩形相互共分散行列を評価します。
    /// @details 任意の組み込みリーフについて全ペアの `k(x1_i, x2_j)` を計算します。
    /// @tparam T カーネル評価スカラー型（`double` または `float`）。
    /// @param[in] leaf 評価対象のカーネルリーフバリアント。
    /// @param[in] x1 列優先の形状 `n1 x d` の第1点行列。
    /// @param[in] x2 列優先の形状 `n2 x d` の第2点行列。
    /// @param[out] out 列優先の `n1 x n2` 出力先相互共分散行列。
    /// @param[in] cached_ls 事前キャッシュ済みの `double` 型ARD長さスケール（空の場合は `leaf` から読み込み）。
    /// @param[in] coordinates_validated 呼び出し元が既に全座標の有限性を検証済みの場合 `true`。
    /// @return 成功時は空の `expected`、不正入力または形状／次元不一致時は `GprError`。
    /// @retval GprErrorCode::EmptyInput `x1` または `x2` が空の場合。
    /// @retval GprErrorCode::LengthMismatch `out` の形状が `n1 x n2` でない場合。
    /// @retval GprErrorCode::DimensionMismatch `x1.cols() != x2.cols()` またはARD次元数と一致しない場合。
    /// @retval GprErrorCode::NonFiniteInput `x1` または `x2` のいずれかの要素が非有限の場合。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_cross_points(
        const KernelLeaf& leaf,
        MatrixRef<T> x1,
        MatrixRef<T> x2,
        MatrixMut<T> out,
        std::span<const double> cached_ls = {},
        bool coordinates_validated = false
    );

    /// @brief 点行列 `x` 上の単一カーネルリーフの学習対角成分 `k(x_i, x_i)` を埋めます。
    /// @details 定常リーフは `1`、`ConstantKernel` は `constant()`、`WhiteKernel` は `variance()`、
    /// `LinearKernel` は `variance * ||x_i||_2^2` として評価します。
    /// @tparam T カーネル評価スカラー型（`double` または `float`）。
    /// @param[in] leaf 評価対象のカーネルリーフバリアント。
    /// @param[in] x 列優先の `n x d` 入力座標行列。
    /// @param[out] out 対角要素を受け取る長さ `n` の出力先スパン。
    /// @param[in] cached_ls 事前キャッシュ済みの `double` 型ARD長さスケール（空の場合は `leaf` から読み込み）。
    /// @return 成功時は空の `expected`、不正入力・長さ不一致・ARD次元不一致時は `GprError`。
    /// @retval GprErrorCode::EmptyInput `x` が空の場合。
    /// @retval GprErrorCode::LengthMismatch `out.size() != x.rows()` の場合。
    /// @retval GprErrorCode::DimensionMismatch `x.cols()` がARDリーフの次元数と一致しない場合。
    /// @retval GprErrorCode::NonFiniteInput `x` のいずれかの要素が非有限の場合。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_fill_diag(
        const KernelLeaf& leaf, MatrixRef<T> x, std::span<T> out, std::span<const double> cached_ls = {}
    );

    /// @brief 二乗距離から正方グラム行列を通常下三角RFP格納領域へ直接評価します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] dist 列優先の `n x n` 二乗距離行列。
    /// @param[out] out 次数 `n` の通常下三角RFP出力先行列ビュー。
    /// @param[in] validate_entries `true` の場合、有効な `dist` 要素が有限であることを検証します。
    /// @param[in] symmetric_upper `true` の場合、上三角もミラー済みとみなして `T22` を連続スライス参照します。
    /// @return 成功時は空の `expected`、検証または演算失敗時はエラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_dist_rfp(
        const KernelLeaf& leaf,
        MatrixRef<T> dist,
        RfpMut<T> out,
        bool validate_entries = true,
        bool symmetric_upper = false
    );

    /// @brief パック下三角二乗距離から正方グラム行列を通常下三角RFP格納領域へ
    /// 直接評価します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] packed_lower 長さ `n * (n + 1) / 2` の列優先パック下三角データ。
    /// @param[in] n 行列の次数。
    /// @param[out] out 次数 `n` の通常下三角RFP出力先行列ビュー。
    /// @param[in] validate_entries `true` の場合、パック要素が有限であることを検証します。
    /// @return 成功時は空の `expected`、検証または演算失敗時はエラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_dist_packed_rfp(
        const KernelLeaf& leaf,
        std::span<const T> packed_lower,
        std::size_t n,
        RfpMut<T> out,
        bool validate_entries = false
    );

    /// @brief 点座標から正方グラム行列を通常下三角RFP格納領域へ直接評価します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] x 列優先の `n x d` 座標行列。
    /// @param[out] out 次数 `n` の通常下三角RFP出力先行列ビュー。
    /// @param[in] cached_ls 任意のキャッシュ済みARD長さスケール。
    /// @return 成功時は空の `expected`、検証・次元・演算失敗時はエラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_points_rfp(
        const KernelLeaf& leaf, MatrixRef<T> x, RfpMut<T> out, std::span<const double> cached_ls = {}
    );

    /// @brief パック済みまたは借用された二乗差分からARDカーネルリーフを通常下三角RFP格納領域へ
    /// 直接評価します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf ARDカーネルリーフバリアント。
    /// @param[in] ls 次元ごとの長さスケール値。
    /// @param[in] ard_packed 下三角パック済み `(dx_d)^2` バッファ。
    /// @param[in] n 行列の次数。
    /// @param[out] out 次数 `n` の通常下三角RFP出力先行列ビュー。
    /// @return 成功時は空の `expected`、検証・形状・演算失敗時はエラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_ard_packed_rfp(
        const KernelLeaf& leaf, std::span<const double> ls, std::span<const T> ard_packed, std::size_t n, RfpMut<T> out
    );

    /// @brief ARDカーネルリーフを通常下三角RFP格納領域へインクリメンタルに直接評価します。
    /// @details 長さ `rfp_size(n)` の通常下三角RFP順で `ard_s2_cache` を維持します。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf ARDカーネルリーフバリアント。
    /// @param[in] ls 現在の次元ごとの長さスケール。
    /// @param[in] x `ard_packed` が空のときに使用する座標行列 `(n, d)`。
    /// @param[in] ard_packed 下三角パック済み `(dx_d)^2` バッファ、または空。
    /// @param[in] n 行列の次数。
    /// @param[out] out 次数 `n` の通常下三角RFP出力先行列ビュー。
    /// @param[in,out] ard_s2_cache 呼び出し元所有の長さ `rfp_size(n)` のRFP順 $s^2$ キャッシュ。
    /// @param[in,out] prev_ls 呼び出し元所有の長さスケール基準バッファ。
    /// @param[in,out] s2_valid `ard_s2_cache` が `prev_ls` と一致している間 `true`。
    /// @param[in,out] inc_steps 前回の再構築以降に適用された連続インクリメンタル更新回数。
    /// @param[in] commit_s2 `ard_s2_cache` / `prev_ls` を更新する場合は `true`、非破壊試行の場合は `false`。
    /// @return 成功時は空の `expected`、検証・形状・演算失敗時はエラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_apply_ard_incremental_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        MatrixRef<T> x,
        std::span<const T> ard_packed,
        std::size_t n,
        RfpMut<T> out,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2 = true
    );

    /// @brief 受理されたARD長さスケールをRFP順の `ard_s2_cache` 基準へコミットします。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf ARDカーネルリーフバリアント。
    /// @param[in] ls 受理された次元ごとの長さスケール。
    /// @param[in] x `ard_packed` が空のときに使用する座標行列 `(n, d)`。
    /// @param[in] ard_packed 下三角パック済み `(dx_d)^2` バッファ、または空。
    /// @param[in] n 行列の次数。
    /// @param[in,out] ard_s2_cache 呼び出し元所有の長さ `rfp_size(n)` のRFP順 $s^2$ キャッシュ。
    /// @param[in,out] prev_ls 呼び出し元所有の長さスケール基準バッファ。
    /// @param[in,out] s2_valid `ard_s2_cache` が `prev_ls` と一致している間 `true`。
    /// @param[in,out] inc_steps 前回の再構築以降に適用された連続インクリメンタル更新回数。
    /// @return 成功時は空の `expected`、検証・形状・演算失敗時はエラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> leaf_commit_ard_s2_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        MatrixRef<T> x,
        std::span<const T> ard_packed,
        std::size_t n,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    );

}  // namespace cxxgpr::detail
