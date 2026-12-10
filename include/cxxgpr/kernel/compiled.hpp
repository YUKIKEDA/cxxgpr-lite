// SPDX-License-Identifier: Apache-2.0
/// @file compiled.hpp
/// @brief 実行レイヤのコンパイル済みカーネル評価器および事前確保済み中間バッファ。
/// @details ゼロアロケーションでのツリー評価を行う NestedBuffers<T> と、KernelSpec ツリーの
/// 結合則平坦化、ARD 長さスケールのキャッシュ、Accurate / FastApprox 指数バックエンドの対応、
/// DistanceCache<T> の利用、および周辺尤度最適化のためのシングルパス重み付き勾配計算を提供する
/// CompiledKernel<T> を宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"
#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief ゼロアロケーションのツリー評価用事前確保ネスト中間行列バッファ。
    /// @details 再帰的な和・積の評価が level() 経由でエイリアスしないスクラッチ行列を取得できるよう、
    /// 形状 rows x cols の行列を depth 個収容する単一の連続した列優先ブロックを確保する。
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class NestedBuffers
    {
    public:
        /// @brief 容量 0 の空のネストバッファを構築する。
        /// @details resize() が呼ばれるまで depth、rows、cols は 0 で初期化される。
        NestedBuffers() noexcept = default;

        /// @brief 形状 rows x cols の連続列優先バッファを depth 個構築する。
        /// @details depth * rows * cols 要素を単一の連続ベクタに事前確保する。
        /// @param[in] depth ネスト中間行列の階層数。
        /// @param[in] rows 各階層行列の行容量。
        /// @param[in] cols 各階層行列の列容量。
        NestedBuffers(std::size_t depth, std::size_t rows, std::size_t cols);

        /// @brief 形状 rows x cols の行列を depth 個保持できるようバッファをリサイズする。
        /// @details 既存の連続ストレージを拡張または再利用し、容量が十分な場合は縮小を行わない。
        /// @param[in] depth 必要なネストバッファの階層数。
        /// @param[in] rows 各階層行列に必要な行容量。
        /// @param[in] cols 各階層行列に必要な列容量。
        void resize(std::size_t depth, std::size_t rows, std::size_t cols);

        /// @brief ネストバッファの階層数を返す。
        /// @details level() で利用可能な最大再帰深度インデックス + 1 を示す。
        /// @return 確保済みバッファの階層数。
        [[nodiscard]] std::size_t depth() const noexcept { return depth_; }

        /// @brief 各バッファの行容量を返す。
        /// @details level() が返す各行列ビューは rows <= この容量 を満たす必要がある。
        /// @return バッファ階層あたりの最大行数。
        [[nodiscard]] std::size_t rows() const noexcept { return rows_; }

        /// @brief 各バッファの列容量を返す。
        /// @details level() が返す各行列ビューは cols <= この容量 を満たす必要がある。
        /// @return バッファ階層あたりの最大列数。
        [[nodiscard]] std::size_t cols() const noexcept { return cols_; }

        /// @brief バッファ階層 index に対する形状 rows x cols の可変ビューを返す。
        /// @details ストレージスライス index 上に密にパックされた列優先 MatrixMut<T> を生成する。
        /// @param[in] index [0, depth()) の範囲の 0 始まりバッファ階層インデックス。
        /// @param[in] rows 返却される行列ビューの論理行数。
        /// @param[in] cols 返却される行列ビューの論理列数。
        /// @return 階層 index に裏付けられた形状 rows x cols の可変列優先ビュー。
        [[nodiscard]] MatrixMut<T> level(std::size_t index, std::size_t rows, std::size_t cols);

        /// @brief 通常下三角 RFP バッファの次元を再構成し、必要に応じてバッキングストレージを単調拡張する。
        /// @details 通常下三角 RFP の評価および縮約のために `rfp_size(order)` スカラからなるバッファを `depth` 個保持し、
        /// より小さい部分問題に対しても容量を保持し続ける。
        /// @param[in] depth RFP バッファの階層数。
        /// @param[in] order 各 RFP バッファ階層の行列次数 `n`。
        void resize_rfp(std::size_t depth, std::size_t order);

        /// @brief 設定されている RFP バッファの階層数を返す。
        /// @details rfp_level() で利用可能な最大再帰深度インデックス + 1 を示す。
        /// @return 有効な RFP バッファの階層容量。
        [[nodiscard]] std::size_t rfp_depth() const noexcept { return rfp_depth_; }

        /// @brief RFP ストレージの階層あたりのスカラストライド `rfp_size(order)` を返す。
        /// @details 直近の resize_rfp() 呼び出しにおける `order * (order + 1) / 2` に等しい。
        /// @return 階層あたりの RFP 要素ストライド。
        [[nodiscard]] std::size_t rfp_stride() const noexcept { return rfp_stride_; }

        /// @brief RFP バッファ階層 `index` への可変な通常下三角 RFP ビューを返す。
        /// @details 連続する RFP バッキングストレージの `index * rfp_stride()` 位置を次数 `order` で参照する。
        /// @param[in] index 0 始まりの RFP バッファ階層インデックス（`< rfp_depth()`）。
        /// @param[in] order 返却されるビューの行列次数（`rfp_size(order) <= rfp_stride()`）。
        /// @return 階層 `index` に裏付けられた可変な通常下三角 RFP ビュー。
        [[nodiscard]] RfpMut<T> rfp_level(std::size_t index, std::size_t order);

    private:
        /// @brief 事前確保された行列の階層数。
        std::size_t depth_ = 0;
        /// @brief 各バッファ階層の行ストライドおよび行容量。
        std::size_t rows_ = 0;
        /// @brief 各バッファ階層の列容量。
        std::size_t cols_ = 0;
        /// @brief 長さ depth_ * rows_ * cols_ の連続バッキングストレージ。
        std::vector<T> storage_;
        /// @brief 設定された RFP バッファの階層数。
        std::size_t rfp_depth_ = 0;
        /// @brief 隣接する RFP バッファ階層間のスカラストライド `rfp_size(order)`。
        std::size_t rfp_stride_ = 0;
        /// @brief 長さ `rfp_depth_ * rfp_stride_` の連続 RFP バッキングストレージ。
        std::vector<T> rfp_storage_;
    };

    /// @brief 組み込みリーフに対して静的ディスパッチを行う平坦化済み実行レイヤカーネルツリー。
    /// @details 倍精度の KernelSpec をスカラ型 T に特化した結合則平坦化済みの和・積実行ツリーへ
    /// コンパイルし、ゼロアロケーションのホットパスでグラム行列、相互共分散行列、および対角要素の評価を提供する。
    /// 
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class CompiledKernel
    {
    public:
        /// @brief KernelSpec を平坦化済みの CompiledKernel<T> へコンパイルする。
        /// @details ネストされた和と積を結合則に従って平坦化し、ARD 長さスケールをキャッシュし、
        /// パラメータとリーフのバインディングおよび必要なネストバッファ深度を事前計算する。
        /// @param[in] spec 変換元の宣言レイヤカーネル式ツリー。
        /// @return グラム行列および微分評価の準備が整ったコンパイル済み実行レイヤカーネル。
        [[nodiscard]] static CompiledKernel<T> from_spec(const KernelSpec& spec);

        /// @brief 独立した可変リーフ状態を持つコンパイル済みカーネルをコピー構築する。
        /// @details 内部の実行ツリーをディープコピーする。
        /// @param[in] other コピー元の CompiledKernel インスタンス。
        CompiledKernel(const CompiledKernel& other);

        /// @brief 独立した可変リーフ状態を持つコンパイル済みカーネルをコピー代入する。
        /// @details 自己代入でない場合に内部の実行ツリーをディープコピーする。
        /// @param[in] other コピー元の CompiledKernel インスタンス。
        /// @return この CompiledKernel への参照。
        CompiledKernel& operator=(const CompiledKernel& other);

        /// @brief コンパイル済みカーネルをムーブ構築する。
        /// @details 内部のコンパイル済み実装ポインタの所有権を移転する。
        /// @param[in] other ムーブ元の CompiledKernel インスタンス。
        CompiledKernel(CompiledKernel&& other) noexcept;

        /// @brief コンパイル済みカーネルをムーブ代入する。
        /// @details 内部のコンパイル済み実装ポインタの所有権を移転する。
        /// @param[in] other ムーブ元の CompiledKernel インスタンス。
        /// @return この CompiledKernel への参照。
        CompiledKernel& operator=(CompiledKernel&& other) noexcept;

        /// @brief コンパイル済みカーネルを破棄し、内部実装を解放する。
        /// @details Impl が完全型となるアウトオブラインで Pimpl 実装を解放する。
        ~CompiledKernel();

        /// @brief 対数空間ハイパーパラメータの総数を返す。
        /// @details parameter_bindings() のサイズ、および get_params/set_params で期待されるスパン長と一致する。
        /// @return 全リーフにわたるハイパーパラメータの総数。
        [[nodiscard]] std::size_t num_params() const noexcept;

        /// @brief 深さ優先・左から右の順におけるリーフノードの個数を返す。
        /// @details combine_from_leaf_grams() に渡す leaf_grams の必要長と等しい。
        /// @return 平坦化ツリー内のリーフ数。
        [[nodiscard]] std::size_t num_leaves() const noexcept;

        /// @brief コンパイル済みツリーが必要とする入力座標モードを返す。
        /// @details 二乗距離、点座標、またはその両方がサポートされるかを示す。
        /// @return コンパイル済みカーネルツリーの集約 CoordMode。
        [[nodiscard]] CoordMode coord_mode() const noexcept;

        /// @brief ツリー評価に必要なネスト中間バッファの階層数を返す。
        /// @details make_nested_buffers() 経由で NestedBuffers<T> に渡される depth パラメータと一致する。
        /// @return 必要な NestedBuffers の深度。
        [[nodiscard]] std::size_t nested_depth() const noexcept;

        /// @brief コンパイル済みツリー内のいずれかのリーフが二乗距離キャッシュを参照する場合に true を返す。
        /// @details 等方性距離リーフ向けの DistanceCache 構築の指針となる。
        /// @return 等方性またはカスタム距離リーフが存在する場合は true。
        [[nodiscard]] bool reads_distances() const noexcept;

        /// @brief コンパイル済みツリー内のいずれかのリーフがパック済み ARD 二乗差分キャッシュを参照する場合に true を返す。
        /// @details RbfArdKernel、MaternArdKernel、および RationalQuadraticArdKernel リーフ向けの
        /// DistanceCache 構築の指針となる。
        /// @return ARD リーフが存在する場合は true。
        [[nodiscard]] bool needs_ard_sq_diff() const noexcept;

        /// @brief コンパイル済みツリー内の ARD カーネルリーフ数を返す。
        /// @return RbfArdKernel、MaternArdKernel、および RationalQuadraticArdKernel リーフの個数。
        [[nodiscard]] std::size_t ard_leaf_count() const noexcept;

        /// @brief 深さ優先のリーフ順で各リーフの ARD 長さスケール個数を返す。
        /// @details 要素 i はリーフ i が ARD リーフであれば特徴量次元数、そうでなければ 0 となる。
        /// @return リーフごとの ARD 次元数を示す長さ num_leaves() のスパン。
        [[nodiscard]] std::span<const std::size_t> ard_dims_per_leaf() const noexcept;



        /// @brief このカーネルおよび形状 rows x cols の出力行列向けにサイズ設定された NestedBuffers を確保する。
        /// @details 形状 rows x cols の中間行列を nested_depth() 個確保する。
        /// @param[in] rows 対象行列の行数。
        /// @param[in] cols 対象行列の列数。
        /// @return ゼロアロケーションのカーネル呼び出しに使用可能な事前サイズ済み NestedBuffers<T>。
        [[nodiscard]] NestedBuffers<T> make_nested_buffers(std::size_t rows, std::size_t cols) const;


        /// @brief 次数 `order` の通常下三角 RFP 評価向けにサイズ設定された再利用可能な `NestedBuffers<T>` プールを確保する。
        /// @details RFP ストレージを `rfp_size(order)` スカラ × `nested_depth()` 階層に設定する。
        /// @param[in] order 行列次数 `n`。
        /// @return RFP 呼び出し向けに事前サイズ設定された `NestedBuffers<T>` インスタンス。
        [[nodiscard]] NestedBuffers<T> make_rfp_nested_buffers(std::size_t order) const;

        /// @brief 平坦化された対数空間ハイパーパラメータを out へ書き込む。
        /// @details 深さ優先・左から右の順でリーフを走査する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params から全リーフのパラメータをアトミックに更新する。
        /// @details ステージングコピー上で各リーフスライスを検証し、コミット前にキャッシュ済み ARD 長さスケールを更新する。
        /// 更新に失敗した場合、パラメータは変更されない。
        /// @param[in] params 長さ num_params() の制約なし対数空間パラメータの入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・範囲エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != num_params() の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータが NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかの値がリーフの区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 平坦化された開区間を out へ書き込む。
        /// @details 深さ優先・左から右のパラメータ順で区間を格納する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 平坦化されたパラメータとリーフのバインディングを返す。
        /// @details get_params() および set_params() と同一の順序で並ぶ。
        /// @return ParameterBinding 記述子ベクタへの const 参照。
        [[nodiscard]] const std::vector<ParameterBinding>& parameter_bindings() const noexcept;





        /// @brief 呼び出し側バッファを用いて矩形二乗距離行列から相互共分散行列を評価する。
        /// @details coord_mode() が距離行列をサポートしている必要がある（CoordMode::Dist または Either）。
        /// @param[in] dist 列優先の n1 x n2 矩形二乗距離行列。
        /// @param[out] out 列優先の n1 x n2 出力先相互共分散行列。
        /// @param[in,out] scratch 非エイリアスな n1 x n2 スクラッチ行列バッファ。
        /// @param[in,out] nested depth >= nested_depth() かつ形状 >= n1 x n2 の事前確保済み NestedBuffers。
        /// @return 成功時は空の expected、不正な入力・バッファ・モード時は GprError。
        /// @retval GprErrorCode::WorkspaceTooSmall scratch または nested バッファのサイズが不足している場合。
        /// @retval GprErrorCode::InvalidConfig scratch が out とエイリアスしている場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation ツリーが点座標を必要とする場合。
        /// @retval GprErrorCode::EmptyInput dist が空の場合。
        /// @retval GprErrorCode::LengthMismatch out の形状が dist と異なる場合。
        /// @retval GprErrorCode::NonFiniteInput dist のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> apply_cross(
            MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief 矩形二乗距離行列から相互共分散行列を評価する。
        /// @details make_nested_buffers() により一時的な NestedBuffers を確保する簡易オーバーロード。
        /// @param[in] dist 列優先の n1 x n2 矩形二乗距離行列。
        /// @param[out] out 列優先の n1 x n2 出力先相互共分散行列。
        /// @param[in,out] scratch 非エイリアスな n1 x n2 スクラッチ行列バッファ。
        /// @return 成功時は空の expected、不正な入力・バッファ・モード時は GprError。
        /// @retval GprErrorCode::WorkspaceTooSmall scratch のサイズが不足している場合。
        /// @retval GprErrorCode::InvalidConfig scratch が out とエイリアスしている場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation ツリーが点座標を必要とする場合。
        /// @retval GprErrorCode::EmptyInput dist が空の場合。
        /// @retval GprErrorCode::LengthMismatch out の形状が dist と異なる場合。
        /// @retval GprErrorCode::NonFiniteInput dist のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> apply_cross(
            MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch
        ) const;

        /// @brief 呼び出し側バッファを用いて点座標 x1 と x2 から相互共分散行列を評価する。
        /// @details 任意の組み込みカーネルツリーについて全点対の k(x1_i, x2_j) を計算する。
        /// @param[in] x1 列優先順の形状 n1 x d の第 1 入力座標行列。
        /// @param[in] x2 列優先順の形状 n2 x d の第 2 入力座標行列。
        /// @param[out] out 列優先の n1 x n2 出力先相互共分散行列。
        /// @param[in,out] scratch 非エイリアスな n1 x n2 スクラッチ行列バッファ。
        /// @param[in,out] nested depth >= nested_depth() かつ形状 >= n1 x n2 の事前確保済み NestedBuffers。
        /// @return 成功時は空の expected、不正な入力・次元・バッファ時は GprError。
        /// @retval GprErrorCode::WorkspaceTooSmall scratch または nested バッファのサイズが不足している場合。
        /// @retval GprErrorCode::InvalidConfig scratch が out とエイリアスしている場合。
        /// @retval GprErrorCode::EmptyInput x1 または x2 が空の場合。
        /// @retval GprErrorCode::LengthMismatch out の形状が n1 x n2 でない場合。
        /// @retval GprErrorCode::DimensionMismatch x1.cols() != x2.cols() または ARD 次元数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x1 または x2 のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> apply_cross_points(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief 点座標 x1 と x2 から相互共分散行列を評価する。
        /// @details make_nested_buffers() により一時的な NestedBuffers を確保する簡易オーバーロード。
        /// @param[in] x1 列優先順の形状 n1 x d の第 1 入力座標行列。
        /// @param[in] x2 列優先順の形状 n2 x d の第 2 入力座標行列。
        /// @param[out] out 列優先の n1 x n2 出力先相互共分散行列。
        /// @param[in,out] scratch 非エイリアスな n1 x n2 スクラッチ行列バッファ。
        /// @return 成功時は空の expected、不正な入力・次元・バッファ時は GprError。
        /// @retval GprErrorCode::WorkspaceTooSmall scratch のサイズが不足している場合。
        /// @retval GprErrorCode::InvalidConfig scratch が out とエイリアスしている場合。
        /// @retval GprErrorCode::EmptyInput x1 または x2 が空の場合。
        /// @retval GprErrorCode::LengthMismatch out の形状が n1 x n2 でない場合。
        /// @retval GprErrorCode::DimensionMismatch x1.cols() != x2.cols() または ARD 次元数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x1 または x2 のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> apply_cross_points(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch
        ) const;

        /// @brief 呼び出し側スクラッチを用いて点群 x に対する対角要素 k(x_i, x_i) を計算する（ゼロアロケーション）。
        /// @details ゼロアロケーション実行のため、長さ (nested_depth() + 1) * x.rows() 以上の scratch が必要。
        /// @param[in] x 列優先の n x d 入力座標行列。
        /// @param[out] out k(x_i, x_i) を受け取る長さ n の出力先スパン。
        /// @param[in,out] scratch 呼び出し側が提供する長さ >= (nested_depth() + 1) * x.rows() のスクラッチスパン。
        /// @return 成功時は空の expected、不正な入力・次元・スクラッチ不足時は GprError。
        /// @retval GprErrorCode::EmptyInput x が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != x.rows() または scratch のサイズが不足している場合。
        /// @retval GprErrorCode::DimensionMismatch x.cols() が ARD リーフの次元数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> fill_diag(
            MatrixRef<T> x, std::span<T> out, std::span<T> scratch
        ) const;

        /// @brief 点群 x に対する対角要素 k(x_i, x_i) を計算する。
        /// @details 一時的なスクラッチベクタを確保してから fill_diag() に委譲する簡易オーバーロード。
        /// @param[in] x 列優先の n x d 入力座標行列。
        /// @param[out] out k(x_i, x_i) を受け取る長さ n の出力先スパン。
        /// @return 成功時は空の expected、不正な入力または次元不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput x が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != x.rows() の場合。
        /// @retval GprErrorCode::DimensionMismatch x.cols() が ARD リーフの次元数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> fill_diag(MatrixRef<T> x, std::span<T> out) const;















        /// @brief 平坦化パラメータ param_idx を所有する [0, num_leaves()) のリーフインデックスを返す。
        /// @details 範囲チェック後に bindings[param_idx].leaf_id を参照する。
        /// @param[in] param_idx 0 始まりの平坦化ハイパーパラメータインデックス。
        /// @return 所有リーフインデックス、または param_idx が範囲外の場合は GprError。
        /// @retval GprErrorCode::IndexOutOfRange param_idx >= num_params() の場合。
        [[nodiscard]] std::expected<std::size_t, GprError> leaf_index_for_param(std::size_t param_idx) const;













        /// @brief 二乗距離行列から対称グラム行列を通常下三角 RFP ストレージへ直接評価する。
        /// @details 全行列パディングを行わず、呼び出し側提供の RFP スクラッチと事前確保済み RFP ネストバッファを使用する。
        /// @param[in] dist 列優先の n x n 二乗距離行列。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先グラム行列。
        /// @param[in,out] scratch 次数 `n` の非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested `resize_rfp(nested_depth(), n)` でサイズ設定済みの事前確保 NestedBuffers。
        /// @return 成功時は空の expected、不正なバッファ・形状・カーネルモード時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply(
            MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief 一時バッファを用いて二乗距離行列から対称グラム行列を RFP ストレージへ評価する。
        /// @details `make_rfp_nested_buffers()` で一時 NestedBuffers を確保する簡易オーバーロード。
        /// @param[in] dist 列優先の n x n 二乗距離行列。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先グラム行列。
        /// @param[in,out] scratch 次数 `n` の非エイリアスな RFP スクラッチビュー。
        /// @return 成功時は空の expected、不正なバッファ・形状・カーネルモード時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply(MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch) const;

        /// @brief 点座標から正方学習グラム行列を RFP ストレージへ直接評価する。
        /// @details 入力を検証し、コンパイル済みカーネル AST を通常下三角 RFP 出力へ評価する。
        /// @param[in] x 列優先の n x d 学習座標行列。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先グラム行列。
        /// @param[in,out] scratch 次数 `n` の非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested `resize_rfp(nested_depth(), n)` でサイズ設定済みの事前確保 NestedBuffers。
        /// @return 成功時は空の expected、不正な入力またはバッファ時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply_points(
            MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief 一時バッファを用いて点座標から正方学習グラム行列を RFP ストレージへ評価する。
        /// @details `make_rfp_nested_buffers()` で一時 NestedBuffers を確保する簡易オーバーロード。
        /// @param[in] x 列優先の n x d 学習座標行列。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先グラム行列。
        /// @param[in,out] scratch 次数 `n` の非エイリアスな RFP スクラッチビュー。
        /// @return 成功時は空の expected、不正な入力またはバッファ時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply_points(
            MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch
        ) const;

        /// @brief 事前計算済み `DistanceCache<T>` を用いて学習グラム行列を RFP ストレージへ直接評価する。
        /// @details `cache` に格納されている場合はキャッシュ済みの二乗距離およびパック済み ARD 差分を利用する。
        /// @param[in] x 列優先の n x d 学習座標行列。
        /// @param[in] cache `x` と形状・次元が一致する事前計算済み DistanceCache。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先グラム行列。
        /// @param[in,out] scratch 次数 `n` の非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested `resize_rfp(nested_depth(), n)` でサイズ設定済みの事前確保 NestedBuffers。
        /// @return 成功時は空の expected、不正な入力・キャッシュ不一致・バッファ異常時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply_cached(
            MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief 一時バッファを用いてキャッシュ済み学習グラム行列を RFP ストレージへ直接評価する。
        /// @details `make_rfp_nested_buffers()` で一時 NestedBuffers を確保する簡易オーバーロード。
        /// @param[in] x 列優先の n x d 学習座標行列。
        /// @param[in] cache `x` と形状・次元が一致する事前計算済み DistanceCache。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先グラム行列。
        /// @param[in,out] scratch 次数 `n` の非エイリアスな RFP スクラッチビュー。
        /// @return 成功時は空の expected、不正な入力・キャッシュ不一致・バッファ異常時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply_cached(
            MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch
        ) const;



        /// @brief コンパイル済みの 1 リーフをインクリメンタルに通常下三角 RFP ストレージへ直接評価する。
        /// @details `cache` または非キャッシュ ARD インクリメンタル評価が有効な場合、RFP 順の ARD $s^2$ キャッシュ状態を
        /// 維持する。
        /// @param[in] leaf_idx `[0, num_leaves())` の範囲の 0 始まりリーフインデックス。
        /// @param[in] x 列優先の n x d 学習座標行列。
        /// @param[in] cache 任意の事前計算済み DistanceCache ポインタ、または `nullptr`。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先グラム行列。
        /// @param[in,out] nested 事前確保済みのネストバッファプール。
        /// @param[in,out] ard_s2_cache 呼び出し側所有の長さ `rfp_size(n)` の RFP 順 $s^2$ バッファ。
        /// @param[in,out] prev_ls 呼び出し側所有の長さスケールスナップショットバッファ。
        /// @param[in,out] s2_valid `ard_s2_cache` が `prev_ls` と一致している間は true。
        /// @param[in,out] inc_steps 前回の再構築以降に適用された連続インクリメンタル更新回数。
        /// @param[in] commit_s2 `ard_s2_cache` / `prev_ls` を更新する場合は true、非破壊的な試行評価では false。
        /// @return 成功時は空の expected、不正なインデックス・入力・キャッシュ不一致時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply_leaf_incremental(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2 = true
        ) const;

        /// @brief `leaf_idx` の受理済み長さスケールを RFP 順 `ard_s2_cache` ベースラインへコミットする。
        /// @details 非 ARD リーフに対しては何もしない。
        /// @param[in] leaf_idx `[0, num_leaves())` の範囲の 0 始まりリーフインデックス。
        /// @param[in] x 列優先の n x d 学習座標行列。
        /// @param[in] cache 任意の事前計算済み DistanceCache ポインタ、または `nullptr`。
        /// @param[in,out] ard_s2_cache 呼び出し側所有の長さ `rfp_size(n)` の RFP 順 $s^2$ バッファ。
        /// @param[in,out] prev_ls 呼び出し側所有の長さスケールスナップショットバッファ。
        /// @param[in,out] s2_valid `ard_s2_cache` が `prev_ls` と一致している間は true。
        /// @param[in,out] inc_steps 前回の再構築以降に適用された連続インクリメンタル更新回数。
        /// @return 成功時は空の expected、不正なインデックス・入力・キャッシュ不一致時は GprError。
        [[nodiscard]] std::expected<void, GprError> commit_leaf_ard_s2_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps
        ) const;

        /// @brief 事前計算済みのリーフ別 RFP グラム行列を合成された通常下三角 RFP 行列へ結合する。
        /// @details 平坦化済み AST を走査し、`leaf_grams[0..num_leaves()-1]` を `out` へ結合する。
        /// @param[in] leaf_grams リーフインデックス順に並んだ事前計算済み RFP グラムビューのスパン。
        /// @param[out] out 次数 `n` の通常下三角 RFP 出力先合成グラム行列。
        /// @param[in,out] scratch 次数 `n` の非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested 事前確保済みの RFP ネストバッファプール。
        /// @return 成功時は空の expected、形状不一致・エイリアス・バッファ不足時は GprError。
        [[nodiscard]] std::expected<void, GprError> combine_from_leaf_grams(
            std::span<const RfpRef<T>> leaf_grams, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;


    private:
        /// @brief 平坦化済みの和・積実行ノード、リーフ、およびバインディングを保持する Pimpl 状態。
        struct Impl;

        /// @brief コンパイル済み Impl 状態の所有権を取得する非公開コンストラクタ。
        /// @details CompiledKernel<T>::from_spec() から呼び出される。
        /// @param[in] impl ヒープ確保されたコンパイル済み実行実装。
        explicit CompiledKernel(std::unique_ptr<Impl> impl) noexcept;

        /// @brief コンパイル済みカーネル実装への所有ポインタ。
        std::unique_ptr<Impl> impl_;
    };

    extern template class NestedBuffers<double>;
    extern template class NestedBuffers<float>;
    extern template class CompiledKernel<double>;
    extern template class CompiledKernel<float>;

}  // namespace cxxgpr
