// SPDX-License-Identifier: Apache-2.0
/// @file distance_gpr.hpp
/// @brief 呼び出し元が提供する二乗距離に基づくガウス過程回帰: DistanceGpr および FittedDistanceGpr。
/// @details DistanceGpr は DistanceKernel から構築され、座標の代わりに学習点間の二乗距離
/// （測地線距離、グラフ距離、その他の距離）を保持する DistanceSource を用いて学習する。学習済み
/// モデルは学習点からクエリ点までの二乗距離を保持する矩形の DistanceSource を入力として予測する。
/// ライフサイクル、エラー契約、および数値処理は Gpr および FittedGpr に準拠する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/kernel/distance.hpp"
#include "cxxgpr/optimizer/optimizer.hpp"
#include "cxxgpr/precision/refine.hpp"
#include "cxxgpr/transform/input.hpp"
#include "cxxgpr/transform/target.hpp"
#include "cxxgpr/workspace/buffers.hpp"
#include "cxxgpr/workspace/leaf_cache.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief 提供された二乗距離に対するガウス過程回帰の未学習トレーナー。
    /// @tparam O 最適化器型。
    /// @tparam C 距離モード（距離のみ、または距離と座標の併用）。
    template <typename O, DistanceModeConcept C> class DistanceGpr;
    /// @brief 学習結果を所有する学習済み提供距離モデル。
    /// @tparam O 最適化器型。
    /// @tparam C 距離モード（距離のみ、または距離と座標の併用）。
    template <typename O, DistanceModeConcept C> class FittedDistanceGpr;

    /// @brief 永続化層のライブラリ内部実装。
    namespace persist::detail
    {
        /// @brief 永続化層が使用するライブラリ内部アクセサ。
        struct DistanceModelAccess;
    }  // namespace persist::detail

    /// @brief 提供距離モデル向けの内部学習・予測エンジン。
    namespace detail
    {

        /// @brief 要素を所有するか読み取り専用メモリマップを参照するコレスキー因子ストレージ。
        /// @details 読み込まれた倍精度チェックポイントはコピーせずに格納因子をメモリマップする。マッピングは
        /// このオブジェクトのコピーが存在する限り keepalive によって生存保証される。それ以外の因子は所有される。
        /// @tparam Storage 格納スカラー型。
        template <typename Storage> struct DistanceFactorStorage
        {
            /// @brief 所有要素、列優先 n x n（因子がマップされている場合は空）。
            std::vector<Storage> owned;
            /// @brief マップされた要素、列優先 n x n（因子が所有されている場合は空）。
            std::span<const Storage> mapped;
            /// @brief mapped の裏付けとなるマッピングの所有者（因子が所有されている場合は null）。
            std::shared_ptr<const void> keepalive;

            /// @brief 因子の先頭要素へのポインタを返す。
            /// @return マップ済みまたは所有要素へのポインタ。
            [[nodiscard]] const Storage* data() const noexcept { return mapped.empty() ? owned.data() : mapped.data(); }

            /// @brief 因子の要素列を返す。
            /// @return マップ済みまたは所有要素への読み取り専用スパン。
            [[nodiscard]] std::span<const Storage> view() const noexcept
            {
                return mapped.empty() ? std::span<const Storage>(owned) : mapped;
            }

            /// @brief 因子がメモリマップを参照しているかどうかを報告する。
            /// @return 要素が所有ではなくマップされている場合は true。
            [[nodiscard]] bool is_mapped() const noexcept { return !mapped.empty(); }
        };

        /// @brief 学習済み提供距離モデルのコピー間で共有される不変な学習済み状態。
        /// @tparam C 距離モード（DistanceOnly または WithPoints）。
        template <DistanceModeConcept C> struct DistanceFittedPayload
        {
            /// @brief 格納スカラー型。
            using Storage = float;
            /// @brief 反復改良および出力スカラー型。
            using Refine = double;

            /// @brief 学習済みハイパーパラメータを保持するカーネル。
            DistanceKernel<C> kernel;
            /// @brief 学習済みノイズ分散を保持する観測ノイズ尤度。
            GaussianLikelihood likelihood;
            /// @brief 格納スカラー型でコンパイルされた実行層カーネル。
            std::shared_ptr<const CompiledDistanceKernel<Storage>> compiled;
            /// @brief 混合精度予測で使用される倍精度コンパイル済みカーネル。
            std::shared_ptr<const CompiledDistanceKernel<double>> compiled64;
            /// @brief 格納スカラー型の検証済み学習距離テーブル。
            std::shared_ptr<const CheckedDistanceStore<Storage>> store;
            /// @brief 学習済み座標変換（WithPoints のみ、それ以外は null）。
            std::shared_ptr<const transform::FittedInputTransform> input_transform;
            /// @brief 学習済み目的変数変換。
            std::shared_ptr<const transform::FittedTargetTransform> target_transform;
            /// @brief 生の学習座標、列優先 n x d（WithPoints のみ）。
            std::vector<double> x_raw;
            /// @brief 生の学習目的変数。
            std::vector<double> y_raw;
            /// @brief 格納スカラー型の変換済み学習座標（WithPoints のみ）。
            std::vector<Storage> x_train;
            /// @brief 倍精度の変換済み学習座標（WithPoints モードのみ）。
            std::vector<double> x_train_f64;
            /// @brief 反復改良スカラー型の変換済み学習目的変数。
            std::vector<Refine> y_transformed;
            /// @brief 通常下三角 RFP ストレージにおける K + noise I の下三角コレスキー因子（所有またはマップ）。
            DistanceFactorStorage<Storage> l_factor;
            /// @brief 倍精度フォールバック後に保持される倍精度下三角 RFP コレスキー因子（所有または
            /// マップ）。
            DistanceFactorStorage<double> l_factor_f64;
            /// @brief 重みベクトル alpha = (K + noise I)^-1 y。
            std::vector<Refine> alpha;
            /// @brief 学習点数。
            std::size_t n_train{0};
            /// @brief 座標次元数（DistanceOnly では 0）。
            std::size_t n_features{0};
            /// @brief 学習済みハイパーパラメータにおける負の周辺対数尤度。
            double neg_log_marginal_likelihood{0.0};
            /// @brief 最適化器の軌跡サマリ。
            optimizer::OptimizerResult optimizer_result;
            /// @brief 混合精度反復改良サマリ（P が倍精度反復改良を行わない場合は std::nullopt）。
            std::optional<RefinementSummary> refinement_summary;
        };

        /// @brief 単一の学習済みモデルオブジェクトが所有する再利用可能なクエリ用スクラッチバッファ。
        /// @details 各メンバは単調に拡張されて再利用されるため、前回と同規模以下の予測ではメモリ確保を行わない。
        /// 内容はスクラッチであり、失敗した呼び出しによって部分的に書き換わる場合があり、各呼び出しが
        /// 読み取る領域を上書きする。
        /// @tparam Storage 格納スカラー型。
        template <typename Storage> struct DistanceQueryScratch
        {
            /// @brief 最新クエリの検証済みクロス距離テーブル（毎回の呼び出しでインプレース更新される）。
            std::optional<CheckedDistanceStore<Storage>> cross_store;
            /// @brief 事前対角評価用スクラッチ。
            std::vector<Storage> diag_scratch;
            /// @brief 相互共分散 K(X, X*)、その後は L^-1 K(X, X*)（n x m）。
            std::vector<Storage> k_star;
            /// @brief カーネルツリー評価用スクラッチ（n x m）。
            std::vector<Storage> scratch;
            /// @brief 事前対角成分 k(x*, x*)（長さ m）。
            std::vector<Storage> k_ss;
            /// @brief 倍精度の変換済みクエリ座標（m x d）。
            std::vector<double> xq_double;
            /// @brief 格納スカラー型の変換済みクエリ座標（m x d）。
            std::vector<Storage> xq;
            /// @brief クロス評価用のネストバッファ。
            NestedBuffers<Storage> nested;
            /// @brief 目的変数逆変換用の倍精度平均ステージングバッファ。
            std::vector<double> mean_tmp;
            /// @brief 目的変数逆変換用の倍精度分散ステージングバッファ。
            std::vector<double> var_tmp;
            /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度クロス距離ストア。
            std::optional<CheckedDistanceStore<double>> cross_store64;
            /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度相互共分散ブロック（n x min(m, 32)）。
            std::vector<double> k_block64;
            /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度カーネルスクラッチブロック（n x min(m, 32)）。
            std::vector<double> scratch_block64;
            /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度クエリ座標ブロック（min(m, 32) x d）。
            std::vector<double> xq_block64;
            /// @brief 倍精度クロスカーネル予測用の再利用可能な倍精度ネストツリーバッファ（depth x n x min(m, 32)）。
            NestedBuffers<double> nested64;
            /// @brief 倍精度フォールバック因子が有効なときの倍精度事前対角成分 k(x*, x*)。
            std::vector<double> k_ss64;
            /// @brief 倍精度フォールバック因子が有効なときの倍精度事前対角評価用スクラッチ。
            std::vector<double> diag_scratch64;
        };

        /// @brief アウトオブラインエンジンへ渡される借用学習構成。
        /// @tparam C 距離モード。
        template <DistanceModeConcept C> struct DistanceTrainConfig
        {
            /// @brief 学習対象カーネル（そのパラメータが初期ハイパーパラメータとなる）。
            const DistanceKernel<C>& kernel;
            /// @brief 初期観測ノイズ尤度。
            const GaussianLikelihood& likelihood;
            /// @brief 未学習の座標変換。
            const transform::UnfittedInputTransform& input_transform;
            /// @brief 未学習の目的変数変換。
            const transform::UnfittedTargetTransform& target_transform;
            /// @brief 指数関数評価バックエンド。
            /// @brief 学習済みモデルが検証済み学習距離テーブルを保持する場合に true（永続化に必須）。
            bool retain_distances = true;
            /// @brief ハイパーパラメータを最適化する場合は true、初期値で分解のみ行う場合は false。
            bool optimize;
            /// @brief 呼び出し元の最適化器がパラメータ変更インデックスを追跡する場合に true（増分リーフキャッシュを
            /// 有効化する）。
            bool use_change_indices = false;
            /// @brief 最適化が目的関数値のみを使用するか最適化を行わない場合に true（コレスキーバッファを
            /// 再利用する）。
        };

        /// @brief 呼び出し元の DistanceSource または事前検証済み CheckedDistanceStore を参照するバリアント。
        /// @tparam Storage カーネル格納スカラー型。
        template <typename Storage>
        using DistanceTableRef = std::variant<const DistanceSource*, const CheckedDistanceStore<Storage>*>;

        /// @brief 提供距離モデルを学習または分解し、学習済みペイロードを返す。
        /// @details 入力を検証し、変換を学習・適用し、距離テーブルを 1 回検証したうえで、
        /// 提供されたコールバック経由でハイパーパラメータを最適化（cfg.optimize が false なら 1 回評価）し、
        /// 因子、重み、および学習済みハイパーパラメータを返す。
        /// @tparam C 距離モード。
        /// @param[in] cfg 借用された学習構成。
        /// @param[in] train カーネルスロットに束縛された正方学習距離テーブル。
        /// @param[in] x 学習座標（WithPoints では必須、それ以外は無視）。
        /// @param[in] y 学習目的変数。
        /// @param[in] optimize_cb 目的関数に対して最適化器を実行するコールバック。
        /// @param[in] optimize_ctx コールバックへ転送される不透明ポインタ。
        /// @return 学習済みペイロード。検証失敗時は最初の失敗を表す GprError。
        /// @retval GprErrorCode::EmptyInput y またはテーブルが空の場合。
        /// @retval GprErrorCode::LengthMismatch y.size() または座標の行数がテーブルと一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput y または x に NaN あるいは Inf が含まれる場合。
        /// @retval GprErrorCode::InvalidDistance テーブルが無効な場合。
        /// @retval GprErrorCode::DistanceSlot スロットが欠落、重複、または不一致の場合。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<DistanceFittedPayload<C>, GprError> train_distance_payload(
            const DistanceTrainConfig<C>& cfg,
            DistanceTableRef<float> train,
            std::optional<PointMatrixRef> x,
            TargetSpanRef y,
            std::expected<optimizer::OptimizerResult, GprError> (*optimize_cb)(
                void*, optimizer::Objective&, std::span<const double>
            ),
            void* optimize_ctx
        );

        /// @brief 最適化を行わず、保存済みパーツから提供距離モデルの学習済みペイロードを組み立てる。
        /// @details 永続化されたモデルの復元に使用する。距離テーブルを 1 回検証し、学習済み変換を適用し、
        /// 保存された因子と重みを検査して、それらから周辺尤度を導出する。
        /// @tparam C 距離モード。
        /// @param[in] kernel 学習済みハイパーパラメータを保持するカーネル。
        /// @param[in] likelihood 学習済みノイズ分散を保持する尤度。
        /// @param[in] train カーネルスロットに束縛された正方学習距離テーブル。
        /// @param[in] x_raw 生の学習座標、列優先 n x n_features（WithPoints のみ）。
        /// @param[in] n_features 座標次元数（DistanceOnly では 0）。
        /// @param[in] y_raw 生の学習目的変数。
        /// @param[in] input_transform 学習済み座標変換（WithPoints のみ）。
        /// @param[in] target_transform 学習済み目的変数変換。
        /// @param[in] l_factor 通常下三角 RFP ストレージの下三角コレスキー因子（`float` または `double` スパン）。
        /// @param[in] alpha 変換後目的変数空間における重み。
        /// @param[in] l_keepalive l_factor の裏付けとなる読み取り専用マッピングの所有者。非 null かつ因子スカラーが
        /// double の場合、ペイロードはコピーせずに l_factor を参照する。
        /// @return 学習済みペイロード。検証失敗時は最初の失敗を表す GprError。
        /// @retval GprErrorCode::PersistFailed 因子または重みが使用不可能な場合。
        /// @retval GprErrorCode::InvalidDistance テーブルが無効な場合。
        /// @retval GprErrorCode::DistanceSlot スロットが欠落、重複、または不一致の場合。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<DistanceFittedPayload<C>, GprError> assemble_distance_payload(
            const DistanceKernel<C>& kernel,
            const GaussianLikelihood& likelihood,
            const DistanceSource& train,
            std::span<const double> x_raw,
            std::size_t n_features,
            std::span<const double> y_raw,
            const std::shared_ptr<const transform::FittedInputTransform>& input_transform,
            const std::shared_ptr<const transform::FittedTargetTransform>& target_transform,
            std::variant<std::span<const float>, std::span<const double>> l_factor,
            std::span<const double> alpha,
            std::shared_ptr<const void> l_keepalive
        );

        /// @brief m 個のクエリ点における事後平均および対角分散を計算する。
        /// @tparam C 距離モード。
        /// @param[in] payload 学習済み状態。
        /// @param[in,out] scratch 再利用可能なクエリバッファ。
        /// @param[in] cross 学習点からクエリ点までの二乗距離を格納した矩形 n x m テーブル。
        /// @param[in] xq クエリ座標 m x d（WithPoints のみ）。
        /// @param[in] options 分散種別の選択。
        /// @param[out] out 元の目的変数スケールでの予測結果。
        /// @return 成功時は空の expected、クエリ入力無効時は GprError。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<void, GprError> predict_distance_into(
            const DistanceFittedPayload<C>& payload,
            DistanceQueryScratch<float>& scratch,
            DistanceTableRef<float> cross,
            std::optional<PointMatrixRef> xq,
            const PredictOptions& options,
            Prediction<double>& out
        );

        /// @brief 学習点における閉形式の Leave-One-Out 平均および分散を計算する。
        /// @tparam C 距離モード。
        /// @param[in] payload 学習済み状態。
        /// @param[in] options 分散種別の選択。
        /// @return 元の目的変数スケールでの Leave-One-Out 予測結果、または GprError。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<Prediction<double>, GprError> loo_distance(
            const DistanceFittedPayload<C>& payload, const PredictOptions& options
        );

        /// @brief DistanceGpr::estimate_*_memory() からエンジンへ渡される構成バンドル。
        /// @tparam C 距離モード（DistanceOnly または WithPoints）。
        template <DistanceModeConcept C> struct DistanceEstimateConfig
        {
            /// @brief スロット、リーフ数、および深さを決定するために使用する距離カーネル式。
            const DistanceKernel<C>& kernel;
            /// @brief 学習済みモデルが検証済み学習距離テーブルを保持する場合に true。
            bool retain_distances;
            /// @brief fit() の見積もりなら true、factor() の見積もりなら false。
            bool optimize;
            /// @brief 最適化器が増分 LeafCache 更新を使用する場合に true。
            bool use_change_indices;
            /// @brief 最適化が目的関数値のみを使用する場合に true。
        };

        /// @brief DistanceGpr のピーク、フォールバック時ピーク、学習済み、およびバッファ別ヒープバイト数を見積もる。
        /// @tparam C 距離モード（DistanceOnly または WithPoints）。
        /// @param[in] cfg トレーナー構成フラグおよび距離カーネル。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @param[in] n_features 座標列数 d（DistanceOnly では 0）。
        /// @return 成功時は FitMemoryEstimate、次元無効時は EmptyInput または SizeOverflow。
        template <DistanceModeConcept C>
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_distance_memory(
            const DistanceEstimateConfig<C>& cfg, std::size_t n_samples, std::size_t n_features
        );

        extern template std::expected<FitMemoryEstimate, GprError> estimate_distance_memory<
                        DistanceOnly>(const DistanceEstimateConfig<DistanceOnly>&, std::size_t, std::size_t);
        extern template std::expected<FitMemoryEstimate, GprError> estimate_distance_memory<
                        WithPoints>(const DistanceEstimateConfig<WithPoints>&, std::size_t, std::size_t);

    }  // namespace detail

    /// @brief 提供距離入力引数を DistanceSource または CheckedDistanceStore<Storage> に制約する。
    /// @tparam D 候補入力型。
    /// @tparam Storage CheckedDistanceStore を渡す際に要求される格納スカラー型。
    template <typename D, typename Storage>
    concept DistanceInputConcept = std::same_as<std::remove_cvref_t<D>, DistanceSource>
        || std::same_as<std::remove_cvref_t<D>, CheckedDistanceStore<Storage>>;

    /// @brief 予測、サンプリング、および交差検証が可能な提供二乗距離ベースの学習済みガウス過程。
    /// @details コピーは不変な学習済み状態を共有し、独立したクエリバッファを所有する。クエリメソッドは
    /// `const` だがモデル所有のスクラッチバッファへ書き込むため、同一オブジェクトを複数スレッドから同時に
    /// 使用してはならない。代わりにスレッドごとにモデルをコピーすること。
    /// @tparam O refit() および into_trainer() のために保持される最適化器ポリシー。
    /// @tparam C 距離モード（DistanceOnly または WithPoints）。
    template <
        typename O = optimizer::NelderMead,
        DistanceModeConcept C = DistanceOnly>
    class FittedDistanceGpr
    {
    public:
        /// @brief 格納スカラー型。
        using Storage = float;
        /// @brief 反復改良および出力スカラー型。
        using Refine = double;

        /// @brief モデルをコピーする。コピーは学習済み状態を共有し、空のクエリバッファで開始する。
        /// @param[in] other コピー元モデル。
        FittedDistanceGpr(const FittedDistanceGpr& other) :
            payload_(other.payload_),
            optimizer_(other.optimizer_),
            input_transform_(other.input_transform_ ? other.input_transform_->clone() : nullptr),
            target_transform_(other.target_transform_->clone())
        {
        }

        /// @brief モデルをコピー代入する。
        /// @param[in] other 代入元モデル。
        /// @return このモデルへの参照。
        FittedDistanceGpr& operator=(const FittedDistanceGpr& other)
        {
            if (this != &other)
            {
                FittedDistanceGpr copy(other);
                *this = std::move(copy);
            }
            return *this;
        }

        /// @brief モデルをムーブ構築する。
        FittedDistanceGpr(FittedDistanceGpr&&) noexcept = default;

        /// @brief モデルをムーブ代入する。
        /// @return このモデルへの参照。
        FittedDistanceGpr& operator=(FittedDistanceGpr&&) noexcept = default;

        /// @brief モデルを破棄する。
        ~FittedDistanceGpr() = default;

        /// @brief m 個のクエリ点における事後平均および対角分散を計算する。
        /// @details 入力は次の順で検査され、最初の失敗が返される: テーブルの構造（スロット、空チェック、
        /// サイズ積、形状）、行数、ARD テーブル数、そして最後にテーブル値。失敗しても学習済み状態は変更されない。
        ///
        /// @tparam CrossT 提供距離コンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] cross kernel() のスロットに束縛された、学習点からクエリ点までの二乗距離を保持する
        /// 矩形 n x m テーブル。
        /// @param[in] options 分散種別の選択。
        /// @return 元の目的変数スケールでの予測結果、または GprError。
        /// @retval GprErrorCode::InvalidConfig cross の tidy 許容誤差が無効、または assume_valid() と
        /// 併用されている場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation cross が別カーネルのスロットまたは非互換ストアを
        /// 束縛している場合。
        /// @retval GprErrorCode::DistanceSlot スロットが欠落、重複、または種別不一致の場合。
        /// @retval GprErrorCode::EmptyInput テーブルまたはストアが空、あるいはムーブ済みの場合。
        /// @retval GprErrorCode::LengthMismatch テーブル間で形状が異なる、または行数が n_train() と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch ARD スロットが誤った数のテーブルを提供した場合。
        /// @retval GprErrorCode::InvalidDistance テーブル要素が非有限または負の場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 0 クランプ前の潜在予測分散が NaN または +/-Inf の
        /// 場合。
        template <DistanceInputConcept<Storage> CrossT>
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict(
            const CrossT& cross, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            Prediction<Refine> out;
            if (auto res = predict_into(cross, out, options); !res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            return out;
        }

        /// @brief WithPoints モデルにおける m 個のクエリ点の事後平均および対角分散を計算する。
        /// @details 空の xq、テーブル構造、テーブル行数と xq 行数、ARD テーブル数と xq 列数、
        /// xq の有限性、テーブル値の順で検査する。失敗しても学習済み状態は変更されない。
        ///
        /// @tparam CrossT 提供距離コンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] cross 学習点からクエリ点までの二乗距離を保持する矩形 n x m テーブル。
        /// @param[in] xq 倍精度のクエリ座標 m x d。
        /// @param[in] options 分散種別の選択。
        /// @return 元の目的変数スケールでの予測結果、または GprError。
        /// @retval GprErrorCode::EmptyInput xq、テーブル、またはストアが空、あるいはムーブ済みの場合。
        /// @retval GprErrorCode::InvalidConfig cross の tidy 許容誤差が無効、または assume_valid() と
        /// 併用されている場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation cross が別カーネルのスロットまたは非互換ストアを
        /// 束縛している場合。
        /// @retval GprErrorCode::DistanceSlot スロットが欠落、重複、または種別不一致の場合。
        /// @retval GprErrorCode::LengthMismatch テーブル間で形状が異なる、行数が n_train() と異なる、または
        /// xq.rows() がテーブル列数と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch xq.cols() != n_features()、または ARD スロットのテーブル数不一致の場合。
        ///
        /// @retval GprErrorCode::NonFiniteInput xq に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::InvalidDistance テーブル要素が非有限または負の場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 0 クランプ前の潜在予測分散が NaN または +/-Inf の
        /// 場合。
        template <DistanceInputConcept<Storage> CrossT>
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict(
            const CrossT& cross, MatrixRef<double> xq, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, WithPoints>
        {
            Prediction<Refine> out;
            if (auto res = predict_into(cross, xq, out, options); !res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            return out;
        }

        /// @brief 単精度座標を用いる m 個のクエリ点における事後平均および対角分散を計算する。
        /// @tparam CrossT 提供距離コンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] cross 学習点からクエリ点までの二乗距離を保持する矩形 n x m テーブル。
        /// @param[in] xq 単精度のクエリ座標 m x d。
        /// @param[in] options 分散種別の選択。
        /// @return 元の目的変数スケールでの予測結果、または GprError。
        template <DistanceInputConcept<Storage> CrossT>
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict(
            const CrossT& cross, MatrixRef<float> xq, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, WithPoints>
        {
            Prediction<Refine> out;
            if (auto res = predict_into(cross, xq, out, options); !res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            return out;
        }

        /// @brief predict() と同様だが、out へ書き込み、このオブジェクトのクエリワークスペースを再利用する。
        /// @details 検証済みクロステーブル、密クエリバッファ、および out はこれまでに見た最大クエリ数まで拡張される。
        /// m クエリで 1 回呼び出した後は、同じスロットかつ m クエリ以下の呼び出しでヒープ確保を行わない。
        /// 初回呼び出しおよびより多いクエリ数（またはより多い ARD 次元数）の呼び出し時のみ確保する。
        /// @tparam CrossT 提供距離コンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] cross 学習点からクエリ点までの矩形 n x m テーブル。
        /// @param[out] out 予測出力バッファ。
        /// @param[in] options 分散種別の選択。
        /// @return 成功時は空の expected、失敗時は GprError（predict() を参照）。
        /// @note モデルのコピーは個別のワークスペースを所有する。同一オブジェクトを複数スレッドから同時にクエリしてはならない。
        template <DistanceInputConcept<Storage> CrossT>
        [[nodiscard]] std::expected<void, GprError> predict_into(
            const CrossT& cross, Prediction<Refine>& out, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            return detail::predict_distance_into<C>(
                *payload_, scratch_, detail::DistanceTableRef<Storage>(&cross), std::nullopt, options, out
            );
        }

        /// @brief WithPoints モデル向けの predict() 相当だが、out へ書き込みクエリワークスペースを再利用する。
        /// @details 同じスロットかつ同等以上のクエリ数でのウォームアップ呼び出し後はメモリ確保を行わない。
        /// DistanceOnly オーバーロードも参照のこと。
        /// @tparam CrossT 提供距離コンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] cross 学習点からクエリ点までの矩形 n x m テーブル。
        /// @param[in] xq 倍精度のクエリ座標 m x d。
        /// @param[out] out 予測出力バッファ。
        /// @param[in] options 分散種別の選択。
        /// @return 成功時は空の expected、失敗時は GprError（predict() を参照）。
        template <DistanceInputConcept<Storage> CrossT>
        [[nodiscard]] std::expected<void, GprError> predict_into(
            const CrossT& cross, MatrixRef<double> xq, Prediction<Refine>& out, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, WithPoints>
        {
            return detail::predict_distance_into<C>(
                *payload_, scratch_, detail::DistanceTableRef<Storage>(&cross), detail::PointMatrixRef(xq), options, out
            );
        }

        /// @brief 単精度クエリ座標を受け取る WithPoints モデル向け predict_into()。
        /// @details 単調拡張されるクエリ用スクラッチバッファへ @p xq を拡幅するため、ウォームアップ後は
        /// @p m クエリ以下の反復呼び出しでヒープ確保を行わない。
        /// @tparam CrossT 提供距離コンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] cross 学習点からクエリ点までの矩形 n x m テーブル。
        /// @param[in] xq 単精度のクエリ座標 m x d。
        /// @param[out] out 予測出力バッファ。
        /// @param[in] options 分散種別の選択。
        /// @return 成功時は空の expected、失敗時は GprError（predict() を参照）。
        template <DistanceInputConcept<Storage> CrossT>
        [[nodiscard]] std::expected<void, GprError> predict_into(
            const CrossT& cross, MatrixRef<float> xq, Prediction<Refine>& out, const PredictOptions& options = {}
        ) const
            requires std::same_as<C, WithPoints>
        {
            return detail::predict_distance_into<C>(
                *payload_, scratch_, detail::DistanceTableRef<Storage>(&cross), detail::PointMatrixRef(xq), options, out
            );
        }

        /// @brief 学習点における閉形式の Leave-One-Out 平均および分散を計算する。
        /// @param[in] options 分散種別の選択。
        /// @return 元の目的変数スケールでの Leave-One-Out 予測結果、または GprError。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> loo_predict(const PredictOptions& options = {}) const
        {
            return detail::loo_distance<C>(*payload_, options);
        }

        /// @brief この学習済みモデルが永続化向けに学習距離テーブルを保持している場合に true を返す。
        /// @return 距離保持を有効にして学習した場合は true、@c with_retain_distances(false) で
        /// 学習した場合は false。
        [[nodiscard]] bool retains_distances() const noexcept { return payload_ && payload_->store != nullptr; }

        /// @brief 学習済みハイパーパラメータおよびこのモデルの構成で初期化されたトレーナーを返す。
        /// @return 学習済みハイパーパラメータでウォームスタートされた未学習 DistanceGpr。
        [[nodiscard]] DistanceGpr<O, C> into_trainer() const;

        /// @brief このモデルのハイパーパラメータからウォームスタートし、新しいテーブルで新しいモデルを学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 新しい学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] y 倍精度の新しい学習目的変数。
        /// @return 新しく学習されたモデル、または GprError。いずれの場合もこのモデルは変更されない。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr, GprError> refit(
            const TrainT& train, std::span<const double> y
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            return into_trainer().fit(train, y);
        }

        /// @brief このモデルのハイパーパラメータからウォームスタートし、新しいテーブルと float 目的変数で学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 新しい学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] y 単精度の新しい学習目的変数。
        /// @return 新しく学習されたモデル、または GprError。いずれの場合もこのモデルは変更されない。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr, GprError> refit(
            const TrainT& train, std::span<const float> y
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            return into_trainer().fit(train, y);
        }

        /// @brief このモデルからウォームスタートし、新しいテーブルと座標で新しい WithPoints モデルを学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 新しい学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 倍精度の新しい学習座標 n x d。
        /// @param[in] y 倍精度の新しい目的変数。
        /// @return 新しく学習されたモデル、または GprError。いずれの場合もこのモデルは変更されない。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr, GprError> refit(
            const TrainT& train, MatrixRef<double> x, std::span<const double> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return into_trainer().fit(train, x, y);
        }

        /// @brief ウォームスタートして float 座標および double 目的変数で新しい WithPoints モデルを学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 新しい学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 単精度の新しい学習座標 n x d。
        /// @param[in] y 倍精度の新しい目的変数。
        /// @return 新しく学習されたモデル、または GprError。いずれの場合もこのモデルは変更されない。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr, GprError> refit(
            const TrainT& train, MatrixRef<float> x, std::span<const double> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return into_trainer().fit(train, x, y);
        }

        /// @brief ウォームスタートして double 座標および float 目的変数で新しい WithPoints モデルを学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 新しい学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 倍精度の新しい学習座標 n x d。
        /// @param[in] y 単精度の新しい目的変数。
        /// @return 新しく学習されたモデル、または GprError。いずれの場合もこのモデルは変更されない。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr, GprError> refit(
            const TrainT& train, MatrixRef<double> x, std::span<const float> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return into_trainer().fit(train, x, y);
        }

        /// @brief ウォームスタートして float 座標および float 目的変数で新しい WithPoints モデルを学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 新しい学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 単精度の新しい学習座標 n x d。
        /// @param[in] y 単精度の新しい目的変数。
        /// @return 新しく学習されたモデル、または GprError。いずれの場合もこのモデルは変更されない。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr, GprError> refit(
            const TrainT& train, MatrixRef<float> x, std::span<const float> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return into_trainer().fit(train, x, y);
        }

        /// @brief 学習済みハイパーパラメータを保持するカーネルを返す（そのスロットがテーブル束縛を定義する）。
        /// @return 学習済みカーネル。
        [[nodiscard]] const DistanceKernel<C>& kernel() const noexcept { return payload_->kernel; }

        /// @brief 学習済み観測ノイズ尤度を返す。
        /// @return 学習済み尤度。
        [[nodiscard]] const GaussianLikelihood& likelihood() const noexcept { return payload_->likelihood; }

        /// @brief 学習点数を返す。
        /// @return 学習点数 n。
        [[nodiscard]] std::size_t n_train() const noexcept { return payload_->n_train; }

        /// @brief 座標次元数を返す（DistanceOnly では 0）。
        /// @return 特徴量数 d。
        [[nodiscard]] std::size_t n_features() const noexcept { return payload_->n_features; }

        /// @brief 学習済みパラメータにおける負の周辺対数尤度（最小化された目的関数値）を返す。
        /// @return 負の周辺対数尤度。
        [[nodiscard]] double neg_log_marginal_likelihood() const noexcept
        {
            return payload_->neg_log_marginal_likelihood;
        }

        /// @brief 変換後目的変数スケールにおける重みベクトル alpha = (K + noise I)^-1 y を返す。
        /// @return 長さ n の重みベクトル。
        [[nodiscard]] std::span<const Refine> alpha() const noexcept { return payload_->alpha; }

        /// @brief 通常下三角 RFP コレスキー因子 L の読み取り専用ビューを返す。
        /// @details 学習時に直接倍精度コレスキー分解へフォールバックした場合は空となる。代わりに l_factor_f64() を参照すること。
        /// @return 次数 n_train() の通常下三角 RFP 因子ビュー。倍精度フォールバック因子が有効な場合は空ビュー。
        ///
        [[nodiscard]] RfpRef<Storage> l_factor() const noexcept
        {
            return RfpRef<Storage>(
                payload_->l_factor.data(), payload_->l_factor.view().empty() ? std::size_t{0} : payload_->n_train
            );
        }

        /// @brief 倍精度フォールバック因子が有効なとき、倍精度通常下三角 RFP 因子の読み取り専用ビューを返す。
        ///
        /// @return 次数 n_train() の通常下三角 RFP 倍精度因子ビュー。それ以外の場合は空ビュー。
        [[nodiscard]] RfpRef<double> l_factor_f64() const noexcept
        {
            return RfpRef<double>(
                payload_->l_factor_f64.data(),
                payload_->l_factor_f64.view().empty() ? std::size_t{0} : payload_->n_train
            );
        }

        /// @brief 推論および因子シリアライズが倍精度 RFP コレスキー因子を使用しているか報告する。
        /// @return 学習時に倍精度フォールバック因子を保持した場合は true。
        [[nodiscard]] bool uses_f64_factor() const noexcept
        {
            return !payload_->l_factor_f64.view().empty();
        }

        /// @brief 最終重みに対する混合精度反復改良サマリを返す。
        /// @return サマリ。精度ポリシーが倍精度反復改良を行わない場合は std::nullopt。
        [[nodiscard]] const std::optional<RefinementSummary>& refinement_summary() const noexcept
        {
            return payload_->refinement_summary;
        }

        /// @brief refit() および into_trainer() のために保持されている最適化器構成を返す。
        /// @return 最適化器インスタンスへの const 参照。
        [[nodiscard]] const O& optimizer() const noexcept { return optimizer_; }

        /// @brief 学習実行時の最適化器軌跡サマリを返す。
        /// @return 最適化器結果。
        [[nodiscard]] const optimizer::OptimizerResult& optimizer_result() const noexcept
        {
            return payload_->optimizer_result;
        }

    private:
        friend class DistanceGpr<O, C>;
        friend struct persist::detail::DistanceModelAccess;

        /// @brief 学習ペイロードおよびトレーナー構成から学習済みモデルを構築する。
        /// @param[in] payload コピー間で共有される不変な学習済み状態。
        /// @param[in] optimizer 再学習のために保持する最適化器。
        /// @param[in] input_transform 再学習のために保持する未学習入力変換。
        /// @param[in] target_transform 再学習のために保持する未学習目的変数変換。
        FittedDistanceGpr(
            std::shared_ptr<const detail::DistanceFittedPayload<C>> payload,
            O optimizer,
            std::unique_ptr<transform::UnfittedInputTransform> input_transform,
            std::unique_ptr<transform::UnfittedTargetTransform> target_transform
        ) :
            payload_(std::move(payload)),
            optimizer_(std::move(optimizer)),
            input_transform_(std::move(input_transform)),
            target_transform_(std::move(target_transform))
        {
        }

        /// @brief コピー間で共有される不変な学習済み状態。
        std::shared_ptr<const detail::DistanceFittedPayload<C>> payload_;
        /// @brief 再学習のために保持する最適化器。
        O optimizer_;
        /// @brief 再学習のために保持する未学習入力変換。
        std::unique_ptr<transform::UnfittedInputTransform> input_transform_;
        /// @brief 再学習のために保持する未学習目的変数変換。
        std::unique_ptr<transform::UnfittedTargetTransform> target_transform_;
        /// @brief カーネル指数関数評価モード。
        /// @brief 予測呼び出し間で再利用されるモデルごとのスクラッチバッファ。
        mutable detail::DistanceQueryScratch<Storage> scratch_;
    };

    /// @brief 提供された二乗距離に対するガウス過程回帰の未学習トレーナー。
    /// @details すべてのメソッドは `const` であり、ビルダーメソッドは新しいトレーナーを返す。学習が失敗しても
    /// トレーナーおよび既存の学習済みモデルは一切変更されない。
    /// @tparam O 最適化器ポリシー（NelderMead、FastSimulatedAnnealing、Fixed、またはユーザー型）。
    /// @tparam C 距離モード（DistanceOnly または WithPoints）。
    template <
        typename O = optimizer::NelderMead,
        DistanceModeConcept C = DistanceOnly>
    class DistanceGpr
    {
    public:
        /// @brief 格納スカラー型。
        using Storage = float;
        /// @brief 反復改良および出力スカラー型。
        using Refine = double;

        /// @brief 距離カーネルと最適化器からトレーナーを構築する。
        /// @details ノイズ分散 1e-2、恒等変換、高精度指数演算、および学習距離保持有効で初期化する。
        ///
        /// @param[in] kernel パラメータが初期ハイパーパラメータとなり、スロットが距離テーブルを定義する
        /// カーネル。
        /// @param[in] optimizer ハイパーパラメータ最適化器。
        explicit DistanceGpr(DistanceKernel<C> kernel, O optimizer = O{}) :
            kernel_(std::move(kernel)),
            optimizer_(std::move(optimizer)),
            likelihood_(GaussianLikelihood::create(1e-2).value()),
            input_transform_(std::make_unique<transform::IdentityInput>()),
            target_transform_(std::make_unique<transform::IdentityTarget>())
        {
        }

        /// @brief 変換をクローンしてトレーナーをコピーする。
        /// @param[in] other コピー元トレーナー。
        DistanceGpr(const DistanceGpr& other) :
            kernel_(other.kernel_),
            optimizer_(other.optimizer_),
            likelihood_(other.likelihood_),
            input_transform_(other.input_transform_->clone()),
            target_transform_(other.target_transform_->clone()),
            retain_distances_(other.retain_distances_)
        {
        }

        /// @brief トレーナーをムーブ構築する。
        DistanceGpr(DistanceGpr&&) noexcept = default;

        /// @brief トレーナーを破棄する。
        ~DistanceGpr() = default;

        /// @brief コピー代入は削除されている。代わりに新しいトレーナーを構築すること。
        /// @return 該当なし（演算子は削除済み）。
        DistanceGpr& operator=(const DistanceGpr&) = delete;

        /// @brief ムーブ代入は削除されている。代わりに新しいトレーナーを構築すること。
        /// @return 該当なし（演算子は削除済み）。
        DistanceGpr& operator=(DistanceGpr&&) = delete;

        /// @brief ガウス観測ノイズ尤度（カスタム境界付き）を差し替えたトレーナーを返す。
        /// @param[in] likelihood 初期ノイズ分散および区間を指定する検証済み GaussianLikelihood。
        /// @return @p likelihood で構成された新しいトレーナー。
        [[nodiscard]] DistanceGpr with_likelihood(GaussianLikelihood likelihood) const
        {
            DistanceGpr copy(*this);
            copy.likelihood_ = likelihood;
            return copy;
        }

        /// @brief 初期観測ノイズ分散を変更したトレーナーを返す。
        /// @param[in] noise_variance 尤度の開区間内にある初期ノイズ分散。
        /// @return 新しいトレーナー、または GprError。
        /// @retval GprErrorCode::InvalidNoiseVariance 値が開区間外または非有限の場合。
        [[nodiscard]] std::expected<DistanceGpr, GprError> with_noise_variance(double noise_variance) const
        {
            auto lik = GaussianLikelihood::create(noise_variance);
            if (!lik.has_value())
            {
                return std::unexpected(std::move(lik).error());
            }
            return with_likelihood(*lik);
        }

        /// @brief 学習済みモデルが学習距離テーブルを保持するかどうかを制御するトレーナーを返す。
        /// @details @p retain が false の場合、fit() および factor() は互換入力に対して呼び出し元ビューを借用し、
        /// 学習済みペイロードへの学習距離ストア格納を省略する。永続化は NotPersistable で失敗する。
        /// @param[in] retain 学習距離テーブルを保持する場合は true（既定）、省略する場合は false。
        /// @return 距離保持ポリシー @p retain で構成された新しいトレーナー。
        [[nodiscard]] DistanceGpr with_retain_distances(bool retain = true) const
        {
            DistanceGpr copy(*this);
            copy.retain_distances_ = retain;
            return copy;
        }

        /// @brief 目的変数変換を設定したトレーナーを返す。
        /// @param[in] target_transform 未学習の目的変数変換（クローンされる）。
        /// @return 新しいトレーナー。
        [[nodiscard]] DistanceGpr with_target_transform(
            const transform::UnfittedTargetTransform& target_transform
        ) const
        {
            DistanceGpr copy(*this);
            copy.target_transform_ = target_transform.clone();
            return copy;
        }

        /// @brief 座標変換を設定したトレーナーを返す（WithPoints モデルのみ利用可能）。
        /// @param[in] input_transform 未学習の入力変換（クローンされる）。提供距離自体は変換されない。
        /// @return 新しいトレーナー。
        [[nodiscard]] DistanceGpr with_input_transform(const transform::UnfittedInputTransform& input_transform) const
            requires std::same_as<C, WithPoints>
        {
            DistanceGpr copy(*this);
            copy.input_transform_ = input_transform.clone();
            return copy;
        }

        /// @brief 別の最適化器を設定したトレーナーを返す。
        /// @tparam O2 新しい最適化器型。
        /// @param[in] optimizer 新しい最適化器インスタンス。
        /// @return 新しい最適化器型を持つ新しいトレーナー。
        template <typename O2> [[nodiscard]] DistanceGpr<O2, C> with_optimizer(O2 optimizer) const
        {
            DistanceGpr<O2, C> next(kernel_, std::move(optimizer));
            next.likelihood_ = likelihood_;
            next.input_transform_ = input_transform_->clone();
            next.target_transform_ = target_transform_->clone();
            next.retain_distances_ = retain_distances_;
            return next;
        }

        /// @brief 提供された学習距離上でハイパーパラメータを最適化してモデルを学習する。
        /// @details 空の y、テーブル構造（スロット、空チェック、サイズ積、形状）、テーブル次数に対する y.size()、
        /// ARD テーブル数、y の有限性、最後にテーブル値の順で検査する。テーブル検証は目的関数評価ごとではなく
        /// 1 回だけ実行される。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train カーネルのスロットに束縛された、学習点間の二乗距離を保持する正方テーブル。
        ///
        /// @param[in] y 倍精度の学習目的変数（各学習点に 1 つ）。
        /// @return 学習済みモデル、またはこのトレーナーを変更しないまま GprError。
        /// @retval GprErrorCode::EmptyInput y、テーブル、またはストアが空、あるいはムーブ済みの場合。
        /// @retval GprErrorCode::InvalidConfig train の tidy 許容誤差が無効、または assume_valid() と
        /// 併用されている場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation train が別カーネルのスロットまたは非互換ストアを
        /// 束縛している場合。
        /// @retval GprErrorCode::DistanceSlot スロットが欠落、重複、または種別不一致の場合。
        /// @retval GprErrorCode::LengthMismatch テーブルが非正方、テーブル間で形状が異なる、または y.size() が
        /// テーブル次数と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch ARD スロットが誤った数のテーブルを提供した場合。
        /// @retval GprErrorCode::NonFiniteInput y に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::InvalidDistance テーブルに非有限、負、非対称、または対角非ゼロの要素がある
        /// 場合（DistanceSource::tidy() で修復された場合を除く）。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> fit(
            const TrainT& train, std::span<const double> y
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            return run(detail::DistanceTableRef<Storage>(&train), std::nullopt, detail::TargetSpanRef(y), true);
        }

        /// @brief 提供された学習距離および float 目的変数上でハイパーパラメータを最適化してモデルを学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] y 単精度の学習目的変数（各学習点に 1 つ）。
        /// @return 学習済みモデル、またはこのトレーナーを変更しないまま GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> fit(
            const TrainT& train, std::span<const float> y
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            return run(detail::DistanceTableRef<Storage>(&train), std::nullopt, detail::TargetSpanRef(y), true);
        }

        /// @brief 倍精度の座標および目的変数を用いて WithPoints モデルのハイパーパラメータを最適化・学習する。
        /// @details DistanceOnly オーバーロードと同様に検査し、x について y と同時の空チェック、テーブル次数に対する
        /// x.rows()、ARD テーブル数と同時の座標リーフに対する x.cols()、y と同時の x の有限性を追加検査する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 倍精度の学習座標 n x d。
        /// @param[in] y 倍精度の学習目的変数。
        /// @return 学習済みモデル、またはこのトレーナーを変更しないまま GprError。
        /// @retval GprErrorCode::EmptyInput y、x、テーブル、またはストアが空、あるいはムーブ済みの場合。
        /// @retval GprErrorCode::LengthMismatch x.rows() または y.size() がテーブル次数と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch x.cols() が ARD 座標リーフと一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput y または x に NaN あるいは Inf が含まれる場合。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> fit(
            const TrainT& train, MatrixRef<double> x, std::span<const double> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), true
            );
        }

        /// @brief float 座標および double 目的変数を用いて WithPoints モデルのハイパーパラメータを最適化・学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 単精度の学習座標 n x d。
        /// @param[in] y 倍精度の学習目的変数。
        /// @return 学習済みモデル、またはこのトレーナーを変更しないまま GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> fit(
            const TrainT& train, MatrixRef<float> x, std::span<const double> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), true
            );
        }

        /// @brief double 座標および float 目的変数を用いて WithPoints モデルのハイパーパラメータを最適化・学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 倍精度の学習座標 n x d。
        /// @param[in] y 単精度の学習目的変数。
        /// @return 学習済みモデル、またはこのトレーナーを変更しないまま GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> fit(
            const TrainT& train, MatrixRef<double> x, std::span<const float> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), true
            );
        }

        /// @brief float 座標および float 目的変数を用いて WithPoints モデルのハイパーパラメータを最適化・学習する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 単精度の学習座標 n x d。
        /// @param[in] y 単精度の学習目的変数。
        /// @return 学習済みモデル、またはこのトレーナーを変更しないまま GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> fit(
            const TrainT& train, MatrixRef<float> x, std::span<const float> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), true
            );
        }

        /// @brief 最適化を行わず現在のハイパーパラメータで分解のみを実行する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] y 倍精度の学習目的変数。
        /// @return 自明な最適化器軌跡を持つ学習済みモデル、または GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> factor(
            const TrainT& train, std::span<const double> y
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            return run(detail::DistanceTableRef<Storage>(&train), std::nullopt, detail::TargetSpanRef(y), false);
        }

        /// @brief 最適化を行わず単精度目的変数を用いて現在のハイパーパラメータで分解のみを実行する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] y 単精度の学習目的変数。
        /// @return 自明な最適化器軌跡を持つ学習済みモデル、または GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> factor(
            const TrainT& train, std::span<const float> y
        ) const
            requires std::same_as<C, DistanceOnly>
        {
            return run(detail::DistanceTableRef<Storage>(&train), std::nullopt, detail::TargetSpanRef(y), false);
        }

        /// @brief 最適化を行わず現在のハイパーパラメータで WithPoints モデルを分解のみ実行する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 倍精度の学習座標 n x d。
        /// @param[in] y 倍精度の学習目的変数。
        /// @return 自明な最適化器軌跡を持つ学習済みモデル、または GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> factor(
            const TrainT& train, MatrixRef<double> x, std::span<const double> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), false
            );
        }

        /// @brief 最適化を行わず float 座標および double 目的変数で WithPoints モデルを分解する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 単精度の学習座標 n x d。
        /// @param[in] y 倍精度の学習目的変数。
        /// @return 自明な最適化器軌跡を持つ学習済みモデル、または GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> factor(
            const TrainT& train, MatrixRef<float> x, std::span<const double> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), false
            );
        }

        /// @brief 最適化を行わず double 座標および float 目的変数で WithPoints モデルを分解する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 倍精度の学習座標 n x d。
        /// @param[in] y 単精度の学習目的変数。
        /// @return 自明な最適化器軌跡を持つ学習済みモデル、または GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> factor(
            const TrainT& train, MatrixRef<double> x, std::span<const float> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), false
            );
        }

        /// @brief 最適化を行わず float 座標および float 目的変数で WithPoints モデルを分解する。
        /// @tparam TrainT 提供学習テーブルコンテナ（@c DistanceSource または @c CheckedDistanceStore<Storage>）。
        /// @param[in] train 学習点間の二乗距離を保持する正方テーブル。
        /// @param[in] x 単精度の学習座標 n x d。
        /// @param[in] y 単精度の学習目的変数。
        /// @return 自明な最適化器軌跡を持つ学習済みモデル、または GprError。
        template <DistanceInputConcept<Storage> TrainT>
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> factor(
            const TrainT& train, MatrixRef<float> x, std::span<const float> y
        ) const
            requires std::same_as<C, WithPoints>
        {
            return run(
                detail::DistanceTableRef<Storage>(&train), detail::PointMatrixRef(x), detail::TargetSpanRef(y), false
            );
        }

        /// @brief 初期ハイパーパラメータを保持するカーネルを返す。
        /// @return カーネル。
        [[nodiscard]] const DistanceKernel<C>& kernel() const noexcept { return kernel_; }

        /// @brief 初期観測ノイズ尤度を返す。
        /// @return 尤度。
        [[nodiscard]] const GaussianLikelihood& likelihood() const noexcept { return likelihood_; }

        /// @brief 学習済みモデルが学習距離テーブルを保持するかどうかを返す。
        /// @return 学習済みモデル上に学習テーブルが保持される場合は true（永続化に必須）。
        [[nodiscard]] bool retains_distances() const noexcept { return retain_distances_; }

        /// @brief 最適化器を返す。
        /// @return 最適化器インスタンス。
        [[nodiscard]] const O& optimizer() const noexcept { return optimizer_; }

        /// @brief n_samples 点の DistanceOnly モデルに対する fit() のヒープメモリ使用量を見積もる。
        /// @details retain_distances() が true の場合、または反復改良のためにテーブルが倍精度へ昇格される場合は、
        /// 所有パックド下三角学習距離テーブルを仮定する。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、サンプル数 0 またはオーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n_samples == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow バッファサイズ積が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_fit_memory(std::size_t n_samples) const
            requires std::same_as<C, DistanceOnly>
        {
            return estimate_memory_impl(n_samples, 0U, /*optimize=*/true);
        }

        /// @brief n_samples 点の DistanceOnly モデルに対する factor() のヒープメモリ使用量を見積もる。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、サンプル数 0 またはオーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n_samples == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow バッファサイズ積が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_factor_memory(std::size_t n_samples) const
            requires std::same_as<C, DistanceOnly>
        {
            return estimate_memory_impl(n_samples, 0U, /*optimize=*/false);
        }

        /// @brief WithPoints モデルに対する fit() のヒープメモリ使用量を見積もる。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @param[in] n_features 座標列数 d。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、次元 0 またはオーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n_samples == 0 または n_features == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow バッファサイズ積が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_fit_memory(
            std::size_t n_samples, std::size_t n_features
        ) const
            requires std::same_as<C, WithPoints>
        {
            return estimate_memory_impl(n_samples, n_features, /*optimize=*/true);
        }

        /// @brief WithPoints モデルに対する factor() のヒープメモリ使用量を見積もる。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @param[in] n_features 座標列数 d。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、次元 0 またはオーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n_samples == 0 または n_features == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow バッファサイズ積が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_factor_memory(
            std::size_t n_samples, std::size_t n_features
        ) const
            requires std::same_as<C, WithPoints>
        {
            return estimate_memory_impl(n_samples, n_features, /*optimize=*/false);
        }

    private:
        template <typename O2, DistanceModeConcept C2> friend class DistanceGpr;
        friend class FittedDistanceGpr<O, C>;

        /// @brief fit() または factor() のメモリ見積もりをアウトオブラインエンジンへディスパッチする。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @param[in] n_features 座標列数 d（DistanceOnly では 0）。
        /// @param[in] optimize fit() 見積もりなら true、factor() なら false。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、失敗時は GprError。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_memory_impl(
            std::size_t n_samples, std::size_t n_features, bool optimize
        ) const
        {
            const bool active_opt = optimize && !std::same_as<O, optimizer::Fixed>;
            const detail::DistanceEstimateConfig<C> cfg{
                .kernel = kernel_,
                .retain_distances = retain_distances_,
                .optimize = active_opt,
                .use_change_indices = optimizer_uses_change_indices_v<O>,
            };
            return detail::estimate_distance_memory<C>(cfg, n_samples, n_features);
        }

        /// @brief 任意で先にハイパーパラメータを最適化してから学習済みモデルを学習する。
        /// @param[in] train 学習セットの提供二乗距離または事前検証済みストア。
        /// @param[in] x 任意の学習点（WithPoints モードで存在）。
        /// @param[in] y 学習目的変数。
        /// @param[in] optimize 最終学習の前に最適化器を実行するかどうか。
        /// @return 学習済みモデル、または GprError。
        [[nodiscard]] std::expected<FittedDistanceGpr<O, C>, GprError> run(
            detail::DistanceTableRef<Storage> train,
            std::optional<detail::PointMatrixRef> x,
            detail::TargetSpanRef y,
            bool optimize
        ) const
        {
            const detail::DistanceTrainConfig<C> cfg{
                .kernel = kernel_,
                .likelihood = likelihood_,
                .input_transform = *input_transform_,
                .target_transform = *target_transform_,
                .retain_distances = retain_distances_,
                .optimize = optimize && !std::same_as<O, optimizer::Fixed>,
                .use_change_indices = optimizer_uses_change_indices_v<O>,
            };
            auto cb = [](void* ctx, optimizer::Objective& obj,
                          std::span<const double> init) -> std::expected<optimizer::OptimizerResult, GprError>
            {
                return detail::invoke_optimizer(*static_cast<const O*>(ctx), obj, init);
            };
            auto payload = detail::train_distance_payload<C>(cfg, train, x, y, +cb, const_cast<O*>(&optimizer_));
            if (!payload.has_value())
            {
                return std::unexpected(std::move(payload).error());
            }
            return FittedDistanceGpr<O, C>(
                std::make_shared<const detail::DistanceFittedPayload<C>>(std::move(*payload)), optimizer_,
                input_transform_->clone(), target_transform_->clone()
            );
        }

        /// @brief 初期カーネル。
        DistanceKernel<C> kernel_;
        /// @brief 最適化器。
        O optimizer_;
        /// @brief 初期ノイズ分散を持つガウス尤度。
        GaussianLikelihood likelihood_;
        /// @brief 未学習の入力変換。
        std::unique_ptr<transform::UnfittedInputTransform> input_transform_;
        /// @brief 未学習の目的変数変換。
        std::unique_ptr<transform::UnfittedTargetTransform> target_transform_;
        /// @brief カーネル指数関数評価モード。
        /// @brief 学習済みモデルが検証済み学習距離ストアを保持するかどうか。
        bool retain_distances_{true};
    };

    /// @brief 学習済みモデルを、学習済みハイパーパラメータを保持するトレーナーへ戻す。
    /// @return 学習済みカーネル、尤度、および構成で初期化されたトレーナー。
    /// @tparam O 最適化器型。
    /// @tparam C 距離モード（距離のみ、または距離と座標の併用）。
    template <typename O, DistanceModeConcept C>
    DistanceGpr<O, C> FittedDistanceGpr<O, C>::into_trainer() const
    {
        DistanceGpr<O, C> trainer(payload_->kernel, optimizer_);
        trainer.likelihood_ = payload_->likelihood;
        trainer.input_transform_ =
            input_transform_ ? input_transform_->clone() : std::make_unique<transform::IdentityInput>();
        trainer.target_transform_ = target_transform_->clone();
        trainer.retain_distances_ = retains_distances();
        return trainer;
    }

}  // namespace cxxgpr
