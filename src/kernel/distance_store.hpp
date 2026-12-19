// SPDX-License-Identifier: Apache-2.0
/// @file distance_store.hpp
/// @brief モデルエンジン向けの外部提供距離テーブル段階的検証および再利用可能ストアの内部宣言。
/// @details 公開 API の prepare_square() と prepare_cross() は 1 回の呼び出しで供給データを検証し新規ストアを返す。
/// モデルエンジンでは全入力の形状検査を任意のテーブル値検査より先に実行するため同じ検査を複数フェーズに分割し、
/// ウォームアップ後はメモリ再確保なしで学習済みモデルごとに 1 つのストアを再充填する必要がある。

#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/distance.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

/// @brief cxxgpr の内部実装詳細。
namespace cxxgpr::detail
{

    /// @brief 供給データ内の全テーブルに共通する形状。
    struct DistanceTableShape
    {
        /// @brief 各テーブルの行数。
        std::size_t rows{0};
        /// @brief 各テーブルの列数。
        std::size_t cols{0};
    };

    /// @brief テーブル値を読み取らずに、供給データのスロット・空チェック・サイズ積・形状を検証する。
    /// @details 検査順：InvalidConfig（tidy
    /// 許容誤差）、UnsupportedKernelOperation（他カーネルのスロット）、DistanceSlot
    /// （種別不一致・重複・欠落）、UnsupportedKernelOperation（スロットなしカーネル）、EmptyInput（空テーブル）、
    /// SizeOverflow、LengthMismatch（非正方の訓練テーブル、または形状不一致のテーブル）。メモリ確保は一切行わない。
    /// @tparam T コンパイル済みカーネルの格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source 未検証の供給データ。
    /// @param[in] is_square 訓練用供給データなら true、クロス用なら false。
    /// @return 共通のテーブル形状、または最初に違反した GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<DistanceTableShape, GprError> check_distance_structure(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, bool is_square
    );

    /// @brief 各 ARD エントリが、スロット宣言どおりの個数の次元別テーブルを提供しているかを検証する。
    /// @tparam T コンパイル済みカーネルの格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source check_distance_structure() を通過した供給データ。
    /// @return 空の expected、または DimensionMismatch。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> check_distance_ard_counts(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    );

    /// @brief 点行列の列数をカーネルの座標リーフに対して検証する。
    /// @tparam T コンパイル済みカーネルの格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] cols 点行列の列数。
    /// @return 空の expected。ARD 座標リーフが別の次元数を要求する場合は DimensionMismatch。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> check_distance_point_cols(
        const CompiledDistanceKernel<T>& kernel, std::size_t cols
    );

    /// @brief 矩形クロス供給データのテーブル値をストア確保やコピーなしで検証する。
    /// @details check_distance_structure() と check_distance_ard_counts() を通過したクロス供給データを前提とし、
    /// @c assume_valid 設定時は要素走査を即座に省略する。それ以外ではスカラーエントリ順・ARD エントリ（次元順）で
    /// 非有限値、負値、および @c T への変換オーバーフローを検査し、違反時は @c InvalidDistance を返す。
    /// @tparam T 検証対象の格納スカラー型（`double` または `float`）。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] source 検証対象のクロス距離供給データ。
    /// @return 成功時は空の expected、不正要素検出時は @c InvalidDistance。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> validate_cross_distance_source_values(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source
    );

    /// @brief 供給データのテーブル値を検証し、再利用可能ストアに格納する。
    /// @details check_distance_structure() が @p shape を返し、check_distance_ard_counts() が @p source を
    /// 受理していることが前提。初回呼び出しでストアを作成し、以降はインプレースで再充填してテーブル拡大時のみ
    /// メモリ確保を行う。@p allow_borrow が true で束縛された入力スカラー型が @c T と一致し @c tidy() なしの場合、
    /// スカラーブロック（およびクロス ARD ブロック）はコピーせず呼び出し側ビューを直接借用する。失敗後、ストアは
    /// 部分的なデータを保持するため使用前に再充填が必要。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] source 検証対象の供給データ。
    /// @param[in] shape check_distance_structure() が返した形状。
    /// @param[in] is_square 訓練用（正方）ストアなら true、クロスストアなら false。
    /// @param[in,out] store 再利用可能ストア。
    /// @param[in] allow_borrow 一致する呼び出し側ビューのゼロコピー借用を許可する場合は true。
    /// @return 再充填されたストアへのポインタ（非 null）、または最初の不正要素に対する InvalidDistance。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<const CheckedDistanceStore<T>*, GprError> fill_distance_store(
        const CompiledDistanceKernel<T>& kernel,
        const DistanceSource& source,
        DistanceTableShape shape,
        bool is_square,
        std::optional<CheckedDistanceStore<T>>& store
    );

    /// @brief 供給データのテーブル値を検証し、新規ストアに格納する。
    /// @details check_distance_structure() が @p shape を返し、check_distance_ard_counts() が @p source を
    /// 受理していることが前提。prepare_square() または prepare_cross() の値検証フェーズと等価。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] source 検証対象の供給データ。
    /// @param[in] shape check_distance_structure() が返した形状。
    /// @param[in] is_square 訓練用（正方）ストアなら true、クロスストアなら false。
    /// @param[in] allow_borrow 一時利用のために一致する呼び出し側ビューのゼロコピー借用を許可する場合は true。
    /// @return 新規ストア、または最初の不正要素に対する InvalidDistance。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<CheckedDistanceStore<T>, GprError> make_distance_store(
        const CompiledDistanceKernel<T>& kernel, const DistanceSource& source, DistanceTableShape shape, bool is_square
    );

    /// @brief 呼び出し側提供の事前検証済み @c CheckedDistanceStore が @p kernel および形状モードと一致するか検証する。
    /// @details 空またはムーブ済みストアには EmptyInput、スロットやモードの不一致には UnsupportedKernelOperation
    /// を返す。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel 期待されるスロットを定義するコンパイル済みカーネル。
    /// @param[in] store 呼び出し側が提供した事前検証済みストア。
    /// @param[in] is_square 正方の訓練ストアなら true、クロスストアなら false。
    /// @return 成功時はストアの次元、空または非互換ストアの場合は GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<DistanceTableShape, GprError> validate_store_for_kernel(
        const CompiledDistanceKernel<T>& kernel, const CheckedDistanceStore<T>& store, bool is_square
    );

    /// @brief 混合精度残差反復改良のため、事前検証済み @c float ストアを @c double ストアへ拡幅する。
    /// @details 全距離スロットにわたって下三角パックレイアウトを保持する。
    /// @param[in] kernel64 ストアのスロットに一致する倍精度コンパイル済みカーネル。
    /// @param[in] store32 検証済みの単精度訓練ストア。
    /// @return 同一の検証済み要素を持つ倍精度ストア。空または確保失敗時は GprError。
    [[nodiscard]] std::expected<CheckedDistanceStore<double>, GprError> promote_store_to_double(
        const CompiledDistanceKernel<double>& kernel64, const CheckedDistanceStore<float>& store32
    );

    /// @brief 事前検証済みの矩形 @c float クロスストアを再利用可能 @c double ストアへ拡幅する。
    /// @details @p dst が @p store32 以上のサイズを確保済みであれば、ヒープ確保なしで既存容量を再利用する。
    /// @param[in] kernel64 @p store32 のスロットに一致する倍精度コンパイル済みカーネル。
    /// @param[in] store32 検証済みの単精度矩形クロスストア。
    /// @param[in,out] dst インプレースで充填される再利用可能 optional double ストア。
    /// @return 充填された倍精度ストアへのポインタ。空・不一致・正方入力時は GprError。
    [[nodiscard]] std::expected<const CheckedDistanceStore<double>*, GprError> promote_cross_store_into_double(
        const CompiledDistanceKernel<double>& kernel64,
        const CheckedDistanceStore<float>& store32,
        std::optional<CheckedDistanceStore<double>>& dst
    );

    /// @brief テーブルをコピーせず @p store の不変検証済み状態を参照する共有ハンドルを作成する。
    /// @tparam T 格納スカラー型。
    /// @param[in] store 内部共有対象の事前検証済みストア。
    /// @return @p store の内部状態を参照する共有ハンドル。@p store がムーブ済みの場合は null。
    template <KernelScalarConcept T>
    [[nodiscard]] std::shared_ptr<const CheckedDistanceStore<T>> share_distance_store(
        const CheckedDistanceStore<T>& store
    );

    /// @brief 呼び出し側所有の拡張専用スクラッチベクタを用いてカーネル対角成分を評価する。
    /// @details CompiledDistanceKernel::fill_diag() と同一契約。同サイズ以下の @p n での反復呼び出しでは
    /// @p scratch を再利用しメモリ確保を行わない。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] n 対角要素数。
    /// @param[in] x @p n 行の任意の点行列。
    /// @param[out] out 長さ @p n の出力先。
    /// @param[in,out] scratch 拡張専用スクラッチ領域。
    /// @return 空の expected、または GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> fill_distance_diag(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t n,
        std::optional<MatrixRef<T>> x,
        std::span<T> out,
        std::vector<T>& scratch
    );

    /// @brief @p kernel 内の平坦化されたカーネルリーフ数を返す。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @return コンパイル済みリーフ総数。
    template <KernelScalarConcept T>
    [[nodiscard]] std::size_t distance_num_leaves(const CompiledDistanceKernel<T>& kernel) noexcept;

    /// @brief @p kernel 内の ARD カーネルリーフ数を返す。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @return ARD リーフ数（外部提供 ARD リーフと座標 ARD リーフの両方を計上）。
    template <KernelScalarConcept T>
    [[nodiscard]] std::size_t distance_ard_leaf_count(const CompiledDistanceKernel<T>& kernel) noexcept;

    /// @brief リーフごとの ARD 次元数を返す（非 ARD リーフは `0`）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @return 長さ `distance_num_leaves(kernel)` の不変スパン。
    template <KernelScalarConcept T>
    [[nodiscard]] std::span<const std::size_t> distance_ard_dims_per_leaf(
        const CompiledDistanceKernel<T>& kernel
    ) noexcept;

    /// @brief グローバルなカーネルハイパーパラメータインデックスを所有リーフインデックスへ写像する。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @param[in] param_idx `[0, kernel.num_params())` 内のグローバルハイパーパラメータインデックス。
    /// @return 0 始まりのリーフインデックス、または `IndexOutOfRange`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<std::size_t, GprError> distance_leaf_index_for_param(
        const CompiledDistanceKernel<T>& kernel, std::size_t param_idx
    );

    /// @brief 正方下三角の列 `[col_begin, col_end)`、行 `[col_begin, n)` を @p out に評価する。
    /// @details @p store の下三角のみを対称的に読み取り、上三角隅要素（`row < col`）には 0 を書き込み、
    /// `WhiteKernel` 対角には `(col, col)` を書き込む。また @p dist_block スクラッチを用いることで、
    /// サイズ確保後の反復ブロック評価では追加メモリ確保を行わない。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @param[in] store 事前検証済みの正方外部提供距離ストア。
    /// @param[in] x `WithPoints` 木用の任意の訓練座標。
    /// @param[in] col_begin `[0, store.rows())` 内の開始列インデックス（含む）。
    /// @param[in] col_end `(col_begin, store.rows()]` 内の終了列インデックス（含まない）。
    /// @param[out] out 出力先の `(n - col_begin) x (col_end - col_begin)` パネルビュー。
    /// @param[in,out] scratch 非エイリアスな `(n - col_begin) x (col_end - col_begin)` スクラッチビュー。
    /// @param[in,out] nested 合成・カスタムノード用に事前確保された中間バッファプール。
    /// @param[in,out] dist_block 連続した二乗距離パネル要素用の拡張専用スクラッチベクタ。
    /// @return 成功時は空の expected、検証または評価失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> distance_apply_square_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested,
        std::vector<T>& dist_block
    );

    /// @brief 矩形クロスグラム行列の列 `[col_begin, col_end)` を @p out に評価する。
    /// @details 外部提供クロス距離テーブルを `[col_begin, col_end)` で切り出し、点が存在する場合は
    /// すでに切り出された形状 `(col_end - col_begin) x d` のクエリ座標 @p x2_block を受け取る。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @param[in] store 事前検証済みの矩形クロス外部提供距離ストア（`!is_square()`）。
    /// @param[in] x1 `WithPoints` 木用の任意の訓練座標 `n x d`。
    /// @param[in] x2_block `WithPoints` 木用の任意のクエリ座標スライス `(col_end - col_begin) x d`。
    /// @param[in] col_begin `[0, store.cols())` 内の開始列インデックス（含む）。
    /// @param[in] col_end `(col_begin, store.cols()]` 内の終了列インデックス（含まない）。
    /// @param[out] out 出力先の `n x (col_end - col_begin)` クロス共分散ブロックビュー。
    /// @param[in,out] scratch 非エイリアスな `n x (col_end - col_begin)` スクラッチビュー。
    /// @param[in,out] nested 合成・カスタムノード用に事前確保された中間バッファプール。
    /// @return 成功時は空の expected、検証または評価失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> distance_apply_cross_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    );

    /// @brief `leaf_idx` の受理済み長さスケールをその RFP 順 `ard_s2_cache` ベースラインにコミットする。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @param[in] leaf_idx `[0, distance_num_leaves(kernel))` 内の 0 始まりリーフインデックス。
    /// @param[in] store 事前検証済みの正方外部提供距離ストア。
    /// @param[in] x `WithPoints` 木用の任意の座標行列。
    /// @param[in,out] ard_s2_cache 呼び出し側所有の長さ `rfp_size(n)` の RFP 順 $s^2$ バッファ。
    /// @param[in,out] prev_ls 呼び出し側所有のベースライン長さスケールスナップショット。
    /// @param[in,out] s2_valid `ard_s2_cache` が `prev_ls` と一致している間 true。
    /// @param[in,out] inc_steps 前回再構築以降に適用された連続インクリメンタル差分更新回数。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> distance_commit_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    );

    /// @brief `distance_apply_leaf_incremental` を実行する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
    /// @param[in] store 検証済みの距離ストア。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
    /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
    /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
    /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
    /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
    /// @param[in] commit_s2 評価結果の二乗距離キャッシュを即座に確定するかどうか。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> distance_apply_leaf_incremental(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2 = true
    );

    /// @brief 検証済み DistanceSource（tidy 無効）から CheckedDistanceStore<double> を構築せず直接倍精度 RFP
    /// グラム行列を評価する。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
    /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> distance_apply_source_rfp(
        const CompiledDistanceKernel<double>& kernel,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x,
        RfpMut<double> out,
        RfpMut<double> scratch,
        NestedBuffers<double>& nested
    );

    /// @brief 検証済み DistanceSource（tidy 無効）から直接 1 リーフを倍精度 RFP 評価し、ARD s^2 を増分更新する。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
    /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
    /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
    /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
    /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
    /// @param[in] commit_s2 評価結果の二乗距離キャッシュを即座に確定するかどうか。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> distance_apply_source_leaf_incremental(
        const CompiledDistanceKernel<double>& kernel,
        std::size_t leaf_idx,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x,
        RfpMut<double> out,
        NestedBuffers<double>& nested,
        std::span<double> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2 = true
    );

    /// @brief 検証済み DistanceSource（tidy 無効）から直接 1 リーフの倍精度 ARD s^2 ベースラインをコミットする。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
    /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
    /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
    /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> distance_commit_source_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<double>& kernel,
        std::size_t leaf_idx,
        const DistanceSource& source,
        std::size_t n,
        std::optional<MatrixRef<double>> x,
        std::span<double> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    );

    /// @brief 値検証済みの矩形 DistanceSource（tidy 無効）からストアコピーなしで列ブロック `[col_begin, col_end)`
    /// を倍精度評価する。
    /// @param[in] kernel 倍精度コンパイル済み距離カーネル。
    /// @param[in] source 外部提供の矩形交差距離ソース。
    /// @param[in] x1 任意の訓練座標行列 `n x d`。
    /// @param[in] x2_block 任意のクエリ座標ブロック `(col_end - col_begin) x d`。
    /// @param[in] col_begin 開始クエリ列インデックス（含む）。
    /// @param[in] col_end 終了クエリ列インデックス（含まない）。
    /// @param[out] out 出力先の `n x (col_end - col_begin)` 倍精度ブロックビュー。
    /// @param[in,out] scratch 非エイリアスな同形状スクラッチビュー。
    /// @param[in,out] nested ネスト評価バッファプール。
    /// @return 成功時は空の expected、評価失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> distance_apply_source_cross_col_block(
        const CompiledDistanceKernel<double>& kernel,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x1,
        std::optional<MatrixRef<double>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<double> out,
        MatrixMut<double> scratch,
        NestedBuffers<double>& nested
    );

    /// @brief `distance_combine_from_leaf_grams` を実行する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] leaf_grams `leaf_grams` パラメータ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
    /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> distance_combine_from_leaf_grams(
        const CompiledDistanceKernel<T>& kernel,
        std::span<const RfpRef<T>> leaf_grams,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    );

}  // namespace cxxgpr::detail
