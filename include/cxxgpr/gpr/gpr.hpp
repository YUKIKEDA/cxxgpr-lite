// SPDX-License-Identifier: Apache-2.0
/// @file gpr.hpp
/// @brief 未学習の厳密ガウス過程回帰トレーナー（Gpr）および学習済み事後推論モデル（FittedGpr）。
/// @details 学習前構成（Gpr）と学習後推論（FittedGpr）を型レベルで分離し、不変なビルダーメソッド、
/// 非例外の std::expected による fit／factor／predict／sample／LOO 操作、および内部ペイロード調停を
/// 公開する。

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/likelihood.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/spec.hpp"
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

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief 最適化器、精度ポリシー、およびカーネル仕様でパラメータ化された未学習の厳密ガウス過程回帰
    /// トレーナー。
    /// @details FittedGpr とのフレンド宣言および相互参照を可能にする前方宣言。
    /// @tparam O 最適化器ポリシー型（例: optimizer::NelderMead、optimizer::FastSimulatedAnnealing、optimizer::Fixed）。
    /// @tparam K カーネル仕様型（現在は KernelSpec）。
    template <typename O> class Gpr;

    /// @brief 予測、サンプリング、および LOO をサポートする学習済み厳密ガウス過程回帰モデル。
    /// @details Gpr::fit()、Gpr::factor()、および永続化との相互運用を可能にする前方宣言。
    /// @tparam O refit() および into_trainer() のために保持される最適化器ポリシー型。
    /// @tparam K カーネル仕様型（現在は KernelSpec）。
    template <typename O> class FittedGpr;

    /// @ingroup cxxgpr_gpr
    /// @brief GPR の fit() または factor() 呼び出しに対するヒープメモリ使用量の見積もり（バイト単位）。
    /// @details 通常パスのピークメモリ、最悪時の倍精度 RFP フォールバックピークメモリ
    /// （倍精度フォールバックが発火しない場合は peak_bytes と等しい）、定常状態の学習済みモデルメモリ、
    /// および主要ワークスペースバッファの内訳を保持する。fit() や factor() へ渡される呼び出し元所有の入力バッファは含まない。
    struct FitMemoryEstimate
    {
        /// @brief 通常実行パスにおけるピークヒープメモリ（バイト）。
        std::size_t peak_bytes{0};
        /// @brief 混合精度学習が倍精度 RFP コレスキー分解へフォールバックした場合のピークヒープメモリ（バイト）。
        std::size_t fallback_peak_bytes{0};
        /// @brief 通常パスにおいて学習済みモデルが保持する定常状態のヒープメモリ（バイト）。
        std::size_t fitted_bytes{0};
        /// @brief コピー・変換済み学習座標、目的変数、および alpha ベクトル用のピークヒープバイト数。
        std::size_t training_data_bytes{0};
        /// @brief キャッシュされたペアワイズ／ARD 距離テーブルまたは所有距離ストア用のピークヒープバイト数。
        std::size_t distance_cache_bytes{0};
        /// @brief グラム／コレスキー行列、W、RFP 評価スクラッチ、およびコアベクトル用のピークヒープバイト数。
        std::size_t kernel_matrix_bytes{0};
        /// @brief 増分 LeafCache、ARD s^2 キャッシュ、および積随伴バッファ用のピークヒープバイト数。
        std::size_t leaf_cache_bytes{0};
        /// @brief 最適化器固有スクラッチ用のピークヒープバイト数。
        std::size_t optimizer_scratch_bytes{0};
        /// @brief 混合精度反復改良スクラッチバッファ用のピークヒープバイト数。
        std::size_t refinement_bytes{0};
    };

    /// @brief 保存済み Exact GPR モデルを読み込むための LoadedGpr を含む永続化 API 名前空間。
    namespace persist
    {
        /// @brief ディスクから読み込まれた型消去 Exact GPR モデルの前方宣言。
        class LoadedGpr;
    }  // namespace persist

    /// @brief 公開 Gpr／FittedGpr テンプレートを gpr_engine.cpp から分離する内部実装ヘルパ。
    namespace detail
    {

        /// @brief fit() または factor() 成功時に FittedGpr へ移譲される型消去済み学習成果物。
        /// @details 学習済みハイパーパラメータ、コンパイル済みカーネル、学習済み変換、生および変換済み
        /// 学習データ、コレスキー因子 L、反復改良済み予測重み alpha、および学習診断情報を所有する。
        struct FittedPayload
        {
            /// @brief 学習特徴量およびコレスキー因子 L 用の格納スカラー型。
            using Storage = float;
            /// @brief 変換済み目的変数および重み alpha 用の反復改良・出力スカラー型。
            using Refine = double;

            /// @brief 最終最適化ハイパーパラメータで更新されたカーネル仕様。
            KernelSpec kernel_spec;
            /// @brief 最終最適化分散で更新されたガウス観測ノイズ尤度。
            GaussianLikelihood likelihood;
            /// @brief Storage 精度に一致するコンパイル済みカーネル評価器。
            std::shared_ptr<const CompiledKernel<Storage>> compiled_kernel;
            /// @brief 混合精度予測で使用される倍精度コンパイル済みカーネル評価器。
            std::shared_ptr<const CompiledKernel<double>> compiled_kernel_f64;
            /// @brief 学習およびクエリ特徴量行列に適用される学習済み入力変換。
            std::unique_ptr<transform::FittedInputTransform> input_transform;
            /// @brief 予測平均・分散・共分散の逆スケーリングに使用される学習済み目的変数変換。
            std::unique_ptr<transform::FittedTargetTransform> target_transform;
            /// @brief 変換前の生の列優先学習特徴量（倍精度、n_train * n_features）。
            std::vector<double> x_raw;
            /// @brief 変換前の生の学習目的変数（倍精度、n_train）。
            std::vector<double> y_raw;
            /// @brief Storage 精度へキャストされた変換済み列優先学習特徴量（n_train * n_features）。
            std::vector<Storage> x_train;
            /// @brief 混合精度予測で使用される倍精度の変換済み学習特徴量。
            ///
            std::vector<double> x_train_f64;
            /// @brief Refine 精度へキャストされた変換済み学習目的変数（n_train）。
            std::vector<Refine> y_transformed;
            /// @brief 通常下三角 RFP ストレージにおける K + (sigma_n^2 + j) I の下三角コレスキー因子 L。
            std::vector<Storage> l_factor;
            /// @brief 倍精度フォールバック解法後に保持される倍精度通常下三角 RFP 因子 L。
            std::vector<double> l_factor_f64;
            /// @brief Refine 精度の線形方程式解重みベクトル alpha = A^-1 y_transformed（n_train）。
            std::vector<Refine> alpha;
            /// @brief 学習サンプル数 n。
            std::size_t n_train{0};
            /// @brief 学習特徴量の列数 d。
            std::size_t n_features{0};
            /// @brief 最終学習パラメータで評価された負の周辺対数尤度。
            double neg_log_marginal_likelihood{0.0};
            /// @brief 混合精度反復改良サマリ（P が f64 反復改良を行わない場合は std::nullopt）。
            std::optional<RefinementSummary> refinement_summary;
            /// @brief 最適化器の収束軌跡および最終パラメータ診断情報。
            optimizer::OptimizerResult optimizer_result;
        };

        /// @brief Gpr::run_impl() から train_or_factor_payload() へ渡される不変構成バンドル。
        /// @details 学習実行を gpr_engine.cpp にアウトオブラインで保持できるよう、借用したトレーナーポリシー、
        /// 変換プロトタイプ、および最適化フラグを集約する。
        struct TrainConfig
        {
            /// @brief 初期カーネル仕様およびパラメータ境界。
            const KernelSpec& kernel_spec;
            /// @brief 初期ガウス観測ノイズ尤度および境界。
            const GaussianLikelihood& likelihood;
            /// @brief クローンされて学習特徴量に適合される未学習の入力変換。
            const transform::UnfittedInputTransform& input_transform;
            /// @brief クローンされて学習目的変数に適合される未学習の目的変数変換。
            const transform::UnfittedTargetTransform& target_transform;
            /// @brief ハイパーパラメータ最適化器を呼び出す場合は true、単発分解のみの場合は false。
            bool optimize;
            /// @brief 最適化器が changed_indices 経由の増分 LeafCache 更新を利用する場合は true。
            bool use_change_indices;
            /// @brief 目的関数値のみを要求する組み込み最適化器の場合は true。
        };

        /// @brief Objective MLL 目的関数上で具体的な最適化器を呼び出す型消去コールバック。
        using OptimizeCallback = std::expected<optimizer::OptimizerResult, GprError> (*)(
            void* ctx, optimizer::Objective& obj, std::span<const double> initial_params
        );

        /// @brief 倍精度または単精度の列優先点行列を参照するバリアント。
        using PointMatrixRef = std::variant<MatrixRef<double>, MatrixRef<float>>;

        /// @brief 倍精度または単精度の目的変数スパンを参照するバリアント。
        using TargetSpanRef = std::variant<std::span<const double>, std::span<const float>>;

        /// @brief 学習入力を検証し、変換を学習、任意でハイパーパラメータを最適化して
        /// FittedPayload を構築する。
        /// @details サポートされる全 4 種の精度ポリシーに対して gpr_engine.cpp で明示的に実体化される。
        /// @param[in] cfg 借用されたトレーナー構成および変換プロトタイプ。
        /// @param[in] x 倍精度または単精度の列優先学習特徴量行列（n x d）。
        /// @param[in] y 倍精度または単精度の長さ n の学習目的変数ベクトル。
        /// @param[in] optimize_cb 具体的な最適化器型 O へ橋渡しするコールバック。
        /// @param[in,out] optimize_ctx 具体的な最適化器インスタンスへの不透明ポインタ。
        /// @return 成功時は構築された FittedPayload。検証・最適化・コレスキー分解失敗時は
        /// GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空あるいは null の場合。
        /// @retval GprErrorCode::LengthMismatch y.size() != x.rows() の場合。
        /// @retval GprErrorCode::NonFiniteInput x または y に NaN あるいは Inf が含まれる場合。
        /// @retval GprErrorCode::CholeskyFailed 行列分解に失敗した場合。
                [[nodiscard]] std::expected<FittedPayload, GprError> train_or_factor_payload(
            const TrainConfig& cfg,
            PointMatrixRef x,
            TargetSpanRef y,
            OptimizeCallback optimize_cb,
            void* optimize_ctx
        );

        /// @brief クエリ行列 xs を検証し、事後予測を out へ実行して逆目的変数スケーリングを適用する。
        /// @details 同規模以上のバッチで一度ウォームアップすれば、ワークスペースバッファを再利用してヒープ確保を回避する。
        /// @param[in] payload 因子、重み、および変換を保持する学習済みモデルペイロード。
        /// @param[in] xs 倍精度または単精度の列優先クエリ特徴量行列（m x d）。
        /// @param[in] options 予測分散オプション。
        /// @param[in,out] workspace 必要に応じてリサイズされる変更可能クエリワークスペース。
        /// @param[out] out 元の目的変数スケールで書き込まれる出力予測バッファ。
        /// @return 成功時は空の expected、入力または変換エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != payload.n_features の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
                [[nodiscard]] std::expected<void, GprError> fitted_predict_into(
            const FittedPayload& payload,
            PointMatrixRef xs,
            const PredictOptions& options,
            QueryWorkspace& workspace,
            Prediction<double>& out
        );

        /// @brief 元の目的変数スケールにおける閉形式の Leave-One-Out 予測を計算する。
        /// @details 変換後空間で GPML 解析的 LOO モーメントを評価し、逆目的変数変換を適用する。
        /// @param[in] payload 学習済みモデルペイロード。
        /// @param[in] options 予測分散オプション。
        /// @return LOO 平均および分散を格納した Prediction<Refine>。失敗時は GprError。
        /// @retval GprErrorCode::NonFiniteKernelValue 逆スケーリングが非有限値を生じた場合。
                [[nodiscard]] std::expected<Prediction<double>, GprError> fitted_loo_predict(
            const FittedPayload& payload, const PredictOptions& options
        );

        /// @brief 幅 32 ブロックで倍精度事後平均寄与 mu = K_*^T * alpha を計算する。
        /// @details ウォームアップ後にヒープ確保を行わない再利用ワークスペースバッファを用い、最大幅
        /// refinement_column_block (32) の倍精度列ブロックで相互共分散 K(X_train_f64, X_query_f64) を評価し、
        /// 行昇順で内積を累積する。
        /// @param[in] kernel_f64 倍精度コンパイル済みカーネル評価器。
        /// @param[in] x_train_f64 倍精度の変換済み学習特徴量（n x d、列優先）。
        /// @param[in] x_query_f64 倍精度の変換済みクエリ特徴量（m x d、列優先）。
        /// @param[in] alpha 長さ n の倍精度重みベクトル。
        /// @param[in,out] ws 事前サイズ確保済みの倍精度列ブロックスクラッチを保持する再利用可能クエリワークスペース。
        /// @param[out] out_mean 変換後スケールの長さ m の出力事後平均ベクトル。
        /// @return 成功時は空の expected、カーネル評価失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> compute_reeval_cross_mean_f64(
            const CompiledKernel<double>& kernel_f64,
            MatrixRef<double> x_train_f64,
            MatrixRef<double> x_query_f64,
            std::span<const double> alpha,
            QueryWorkspace& ws,
            std::span<double> out_mean
        );

        /// @brief 保持されている L_f64 RFP 因子を用いて倍精度事後平均および対角分散を計算する。
        /// @details ウォームアップ後にヒープ確保を行わず、幅 32 ブロックで K_* の評価と V = L_f64^{-1} K_* の解法を
        /// 実行する。
        /// @param[in] kernel_f64 倍精度コンパイル済みカーネル評価器。
        /// @param[in] likelihood noise_variance() を提供する観測ノイズ尤度。
        /// @param[in] x_train_f64 倍精度の変換済み学習特徴量（n x d、列優先）。
        /// @param[in] l_f64 次数 n の検証済み倍精度通常下三角 RFP 因子 L。
        /// @param[in] alpha 長さ n の倍精度重みベクトル。
        /// @param[in] x_query_f64 倍精度の変換済みクエリ特徴量（m x d、列優先）。
        /// @param[in] options 潜在分散または観測分散を選択する予測構成。
        /// @param[in,out] ws 呼び出し間で再利用される変更可能クエリワークスペース。
        /// @param[out] out 変換後スケールで書き込まれる出力 Prediction<double>。
        /// @return 成功時は空の expected、カーネル評価・解法・分散計算失敗時は GprError。
                [[nodiscard]] std::expected<void, GprError> predict_f64_fallback_into(
            const CompiledKernel<double>& kernel_f64,
            const GaussianLikelihood& likelihood,
            MatrixRef<double> x_train_f64,
            RfpRef<double> l_f64,
            std::span<const double> alpha,
            MatrixRef<double> x_query_f64,
            const PredictOptions& options,
            QueryWorkspace& ws,
            Prediction<double>& out
        );

        /// @brief 事前変換済み学習データから再構築された因子および反復改良状態。
        struct MixedReevaluateFactorResult
        {
            /// @brief 再評価型反復改良および予測で使用される倍精度コンパイル済みカーネル。
            std::shared_ptr<const CompiledKernel<double>> compiled_kernel_f64;
            /// @brief 次数 n の通常下三角 RFP 単精度コレスキー因子 L（l_factor_f64 が保持される場合は空）。
            std::vector<float> l_factor;
            /// @brief 直接倍精度フォールバック解法後に保持される倍精度通常下三角 RFP 因子 L。
            std::vector<double> l_factor_f64;
            /// @brief 長さ n の倍精度解重みベクトル。
            std::vector<double> alpha;
            /// @brief 再構築された因子と重みに一致する負の周辺対数尤度。
            double neg_log_marginal_likelihood = 0.0;
        };

        /// @brief 事前変換済みデータから混合精度線形系を分解・反復改良する。
        /// @param[in] spec 反復改良中に倍精度で評価される不変カーネル仕様。
        /// @param[in] likelihood 観測ガウスノイズ尤度。
        /// @param[in] x_f64 倍精度の事前変換済み学習座標。
        /// @param[in] x_f32 単精度の事前変換済み学習座標。
        /// @param[in] y_f64 倍精度の事前変換済み学習目的変数。
        /// @param[in] kernel_f32 RFP 分解用のコンパイル済み単精度カーネルツリー。
        /// @return 分解・反復改良済みのペイロード結果。失敗時は GprError。
        [[nodiscard]] std::expected<MixedReevaluateFactorResult, GprError> factor_mixed_reevaluate_transformed(
            const KernelSpec& spec,
            const GaussianLikelihood& likelihood,
            MatrixRef<double> x_f64,
            MatrixRef<float> x_f32,
            std::span<const double> y_f64,
            const CompiledKernel<float>& kernel_f32
        );

        /// @brief ハイパーパラメータ最適化を具体的な最適化器ポリシー O へディスパッチする。
        /// @details 最適化器型ごとの静的ディスパッチを維持しつつ、すべての呼び出し箇所を統一する。
        /// @tparam O optimize(Objective&, std::span<const double>) を提供する最適化器型。
        /// @param[in] opt 構成済み最適化器インスタンス。
        /// @param[in,out] obj 値のみの負の周辺対数尤度目的関数。
        /// @param[in] initial_params 開始となる無制約対数空間ハイパーパラメータベクトル。
        /// @return 最終パラメータと収束フラグを含む OptimizerResult。失敗時は GprError。
        /// @note 未収束はエラーではなく、converged == false の結果として返される。組み込み最適化器は
        /// 無効な構成または目的関数失敗のみを GprError として報告する。
        /// @note ユーザー定義最適化器が返した GprError はそのまま転送される。
        template <typename O>
        [[nodiscard]] std::expected<optimizer::OptimizerResult, GprError> invoke_optimizer(
            const O& opt, optimizer::Objective& obj, std::span<const double> initial_params
        )
        {
            return opt.optimize(obj, initial_params);
        }




        /// @brief Gpr::estimate_*_memory() から estimate_gpr_memory() へ渡される構成バンドル。
        struct EstimateConfig
        {
            /// @brief リーフ数、深さ、およびパラメータ数を決定するために使用するカーネル仕様。
            const KernelSpec& kernel_spec;
            /// @brief fit() 見積もりなら true、factor() 見積もりなら false。
            bool optimize;
            /// @brief 最適化器が増分 LeafCache 更新を使用する場合は true。
            bool use_change_indices;
            /// @brief 最適化が目的関数値のみを使用する場合（勾配や W 行列なし）は true。
        };

        /// @brief Gpr::fit() または factor() のピーク、フォールバック時ピーク、学習済み、およびバッファ別ヒープバイト数を見積もる。
        /// @param[in] cfg トレーナー構成フラグおよびカーネル仕様。
        /// @param[in] n_samples 学習行数 n。
        /// @param[in] n_features 学習特徴量列数 d。
        /// @return 成功時は FitMemoryEstimate、次元無効時は EmptyInput または SizeOverflow。
                [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_gpr_memory(
            const EstimateConfig& cfg, std::size_t n_samples, std::size_t n_features
        );


    }  // namespace detail

    /// @defgroup cxxgpr_gpr 厳密ガウス過程回帰トレーナーおよび推論モデル
    /// @brief 高レベルな型安全学習および事後予測 API。
    /// @{

    /// @ingroup cxxgpr_gpr
    /// @brief 最適化器 O、精度ポリシー P、およびカーネル仕様 K でパラメータ化された未学習の厳密ガウス過程回帰
    /// トレーナー。学習済みになるまで予測や LOO 操作を公開しない。
    /// @details 更新された構成のコピーを返す不変ビルダーセッタを採用し、fit() および factor() を
    /// 学習失敗時でも *this を変更しない const 操作として扱う。
    /// @code
    /// const auto kernel = cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());
    /// const auto model = cxxgpr::Gpr<>(kernel).fit(x_train, n_samples, n_features, y_train).value();
    /// const auto pred = model.predict(x_query, m_queries, n_features).value();
    /// @endcode
    /// @note 入力座標バッファは厳密に列優先順で解釈される。
    /// @attention 1.0 未満のバージョン（0.x）では、テンプレート既定値や補助診断フィールドが変更される場合がある。
    /// @see FittedGpr, KernelSpec
    /// @tparam O ハイパーパラメータ最適化器型（既定は optimizer::NelderMead）。
    template <typename O = optimizer::NelderMead>
    class Gpr
    {

    public:
        /// @brief カーネル仕様と任意の最適化器から未学習 GPR トレーナーを構築する。
        /// @details ノイズ分散 1e-2、恒等入力／目的変数変換、自動倍精度 RFP フォールバック付き
        /// 直接コレスキー分解、高速指数演算、および最適化時の自動距離キャッシュで初期化する。
        ///
        /// @param[in] kernel_spec 初期カーネル式およびパラメータ境界。
        /// @param[in] optimizer 任意のハイパーパラメータ最適化器構成。
        explicit Gpr(KernelSpec kernel_spec, O optimizer = O{}) :
            kernel_spec_(std::move(kernel_spec)),
            optimizer_(std::move(optimizer)),
            likelihood_(GaussianLikelihood::create(1e-2).value()),
            input_transform_(std::make_unique<transform::IdentityInput>()),
            target_transform_(std::make_unique<transform::IdentityTarget>())
        {
        }

        /// @brief 多態的な変換構成をクローンしてトレーナーをコピー構築する。
        /// @details 未学習の入力および目的変数変換の unique_ptr 構成をディープコピーする。
        /// @param[in] other コピー元トレーナーインスタンス。
        Gpr(const Gpr& other) :
            kernel_spec_(other.kernel_spec_),
            optimizer_(other.optimizer_),
            likelihood_(other.likelihood_),
            input_transform_(other.input_transform_->clone()),
            target_transform_(other.target_transform_->clone())
        {
        }

        /// @brief 多態的な変換構成をクローンしてトレーナーをコピー代入する。
        /// @details 自己代入をガードし、コピー＆ムーブスワップへ委譲する。
        /// @param[in] other 代入元トレーナーインスタンス。
        /// @return この Gpr トレーナーへの参照。
        Gpr& operator=(const Gpr& other)
        {
            // 変換クローン時に強い例外・状態安全性を保つためコピー＆ムーブを使用する。
            if (this != &other)
            {
                Gpr copy(other);
                *this = std::move(copy);
            }
            return *this;
        }

        /// @brief 変換所有権を移譲して Gpr トレーナーをムーブ構築する。
        Gpr(Gpr&&) noexcept = default;

        /// @brief 変換所有権を移譲して Gpr トレーナーをムーブ代入する。
        /// @return この Gpr トレーナーへの参照。
        Gpr& operator=(Gpr&&) noexcept = default;

        /// @brief Gpr トレーナーおよび所有する未学習変換構成を破棄する。
        ~Gpr() = default;

        /// @brief 最適化器構成を更新したコピーを返す。
        /// @details *this は変更しない。
        /// @param[in] optimizer 新しい最適化器インスタンス。
        /// @return optimizer で構成された *this のコピー。
        [[nodiscard]] Gpr with_optimizer(O optimizer) const
        {
            Gpr copy(*this);
            copy.optimizer_ = std::move(optimizer);
            return copy;
        }

        /// @brief ガウス観測ノイズ尤度を更新したコピーを返す。
        /// @details *this は変更しない。
        /// @param[in] likelihood 検証済み GaussianLikelihood インスタンス。
        /// @return likelihood で構成された *this のコピー。
        [[nodiscard]] Gpr with_likelihood(GaussianLikelihood likelihood) const
        {
            Gpr copy(*this);
            copy.likelihood_ = likelihood;
            return copy;
        }

        /// @brief 正値性を検証したうえで観測ノイズ分散を更新したコピーを返す。
        /// @details noise_variance から GaussianLikelihood を構築し、失敗時は *this を変更しない。
        /// @param[in] noise_variance 正かつ有限の観測ノイズ分散。
        /// @return ノイズ分散が更新された *this のコピー。無効入力時は InvalidNoiseVariance。
        /// @retval GprErrorCode::InvalidNoiseVariance noise_variance が非有限または厳密に正でない場合。
        [[nodiscard]] std::expected<Gpr, GprError> with_noise_variance(double noise_variance) const
        {
            // *this をクローンする前に GaussianLikelihood::create で noise_variance を検証する。
            auto lik = GaussianLikelihood::create(noise_variance);
            if (!lik.has_value())
            {
                return std::unexpected(std::move(lik).error());
            }
            return with_likelihood(*lik);
        }

        /// @brief 未学習の入力特徴量変換を更新したコピーを返す。
        /// @details input_transform を多態的にクローンし、*this は変更しない。
        /// @param[in] input_transform クローンする未学習の入力特徴量変換。
        /// @return input_transform のクローンで構成された *this のコピー。
        [[nodiscard]] Gpr with_input_transform(const transform::UnfittedInputTransform& input_transform) const
        {
            Gpr copy(*this);
            copy.input_transform_ = input_transform.clone();
            return copy;
        }

        /// @brief 未学習の目的変数変換を更新したコピーを返す。
        /// @details target_transform を多態的にクローンし、*this は変更しない。
        /// @param[in] target_transform クローンする未学習の目的変数変換。
        /// @return target_transform のクローンで構成された *this のコピー。
        [[nodiscard]] Gpr with_target_transform(const transform::UnfittedTargetTransform& target_transform) const
        {
            Gpr copy(*this);
            copy.target_transform_ = target_transform.clone();
            return copy;
        }

        /// @brief 現在のカーネル仕様を返す。
        /// @return 構成済み KernelSpec への const 参照。
        [[nodiscard]] const KernelSpec& kernel_spec() const noexcept { return kernel_spec_; }

        /// @brief 現在の最適化器構成を返す。
        /// @return 構成済み最適化器インスタンスへの const 参照。
        [[nodiscard]] const O& optimizer() const noexcept { return optimizer_; }

        /// @brief 現在のガウス観測ノイズ尤度を返す。
        /// @return 構成済み GaussianLikelihood への const 参照。
        [[nodiscard]] const GaussianLikelihood& likelihood() const noexcept { return likelihood_; }

        /// @brief 列優先学習データ (x, y) 上で変換を学習しハイパーパラメータを最適化する
        /// （失敗時は *this を変更しない）。
        /// @details 列優先入力を検証し、入力／目的変数変換を学習、負の MLL を最適化
        /// （O が optimizer::Fixed の場合を除く）、最終パラメータで再分解して所有 FittedGpr を返す。
        /// @param[in] x 列優先学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空あるいは null の場合。
        /// @retval GprErrorCode::LengthMismatch y.size() != x.rows() の場合。
        /// @retval GprErrorCode::NonFiniteInput x または y に NaN あるいは Inf が含まれる場合。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        /// @pre `x` は形状 `(n, d)` の有限な列優先データを指し、`y.size() == x.rows()` を満たすこと。
        /// @post エラー時、`*this` は一切変更されない。
        /// @see factor(), FittedGpr::predict(), FittedGpr::predict_into()
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            MatrixRef<double> x, std::span<const double> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/true);
        }

        /// @brief 単精度の特徴量および目的変数上で変換を学習しハイパーパラメータを最適化する。
        /// @param[in] x 列優先の単精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            MatrixRef<float> x, std::span<const float> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/true);
        }

        /// @brief 単精度の特徴量および倍精度の目的変数上で変換を学習しハイパーパラメータを最適化する。
        /// @param[in] x 列優先の単精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の倍精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            MatrixRef<float> x, std::span<const double> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/true);
        }

        /// @brief 倍精度の特徴量および単精度の目的変数上で変換を学習しハイパーパラメータを最適化する。
        /// @param[in] x 列優先の倍精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            MatrixRef<double> x, std::span<const float> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/true);
        }

        /// @brief 生の列優先特徴量スパンから変換を学習しハイパーパラメータを最適化する。
        /// @details x_col_major の長さを n_rows * n_cols に対して検査し、先頭次元 n_rows の
        /// MatrixRef<double> としてラップしてから fit() を呼び出す。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        /// @retval GprErrorCode::EmptyInput x_col_major または y が空、あるいは n_rows または n_cols が 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x_col_major.size() != n_rows * n_cols または y.size() != n_rows の場合。
        /// @retval GprErrorCode::NonFiniteInput 入力に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            std::span<const double> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return fit(*view, y);
        }

        /// @brief 単精度の特徴量および目的変数スパンから変換を学習しハイパーパラメータを最適化する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先単精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            std::span<const float> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return fit(*view, y);
        }

        /// @brief 単精度の特徴量スパンおよび倍精度の目的変数から変換を学習しハイパーパラメータを最適化する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先単精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の倍精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            std::span<const float> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return fit(*view, y);
        }

        /// @brief 倍精度の特徴量スパンおよび単精度の目的変数から変換を学習しハイパーパラメータを最適化する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先倍精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> fit(
            std::span<const double> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return fit(*view, y);
        }

        /// @brief 最適化反復を実行せず、現在のハイパーパラメータで変換を学習し厳密系を分解する
        /// （失敗時は *this を変更しない）。
        /// @details 初期パラメータでコレスキー因子 L、反復改良済み重み alpha、および MLL を計算する。
        /// @param[in] x 列優先学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空あるいは null の場合。
        /// @retval GprErrorCode::LengthMismatch y.size() != x.rows() の場合。
        /// @retval GprErrorCode::NonFiniteInput x または y に NaN あるいは Inf が含まれる場合。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            MatrixRef<double> x, std::span<const double> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/false);
        }

        /// @brief 単精度の特徴量および目的変数上で、現在のハイパーパラメータのまま変換を学習し分解する。
        /// @param[in] x 列優先の単精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            MatrixRef<float> x, std::span<const float> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/false);
        }

        /// @brief 単精度の特徴量および倍精度の目的変数上で、現在のハイパーパラメータのまま変換を学習し分解する。
        /// @param[in] x 列優先の単精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の倍精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            MatrixRef<float> x, std::span<const double> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/false);
        }

        /// @brief 倍精度の特徴量および単精度の目的変数上で、現在のハイパーパラメータのまま変換を学習し分解する。
        /// @param[in] x 列優先の倍精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            MatrixRef<double> x, std::span<const float> y
        ) const
        {
            return run_impl(detail::PointMatrixRef(x), detail::TargetSpanRef(y), /*optimize=*/false);
        }

        /// @brief 生の列優先特徴量スパンから変換を学習し厳密系を分解する。
        /// @details x_col_major の長さを n_rows * n_cols に対して検査し、先頭次元 n_rows の
        /// MatrixRef<double> としてラップしてから factor() を呼び出す。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        /// @retval GprErrorCode::EmptyInput x_col_major または y が空、あるいは n_rows または n_cols が 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x_col_major.size() != n_rows * n_cols または y.size() != n_rows の場合。
        /// @retval GprErrorCode::NonFiniteInput 入力に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            std::span<const double> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return factor(*view, y);
        }

        /// @brief 単精度の特徴量および目的変数スパンから変換を学習し分解する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先単精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            std::span<const float> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return factor(*view, y);
        }

        /// @brief 単精度の特徴量スパンおよび倍精度の目的変数から変換を学習し分解する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先単精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の倍精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            std::span<const float> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return factor(*view, y);
        }

        /// @brief 倍精度の特徴量スパンおよび単精度の目的変数から変換を学習し分解する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先倍精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> factor(
            std::span<const double> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return factor(*view, y);
        }

        /// @brief n_samples 学習点および n_features 列に対する fit() のヒープメモリ使用量を見積もる。
        /// @details 学習行列を確保することなく、通常パスのピークバイト数、倍精度フォールバックピークバイト数、
        /// 学習済みモデルバイト数、および主要ワークスペースバッファの内訳を計算する。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @param[in] n_features 特徴量列数 d。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、次元 0 またはサイズオーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n_samples == 0 または n_features == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow バッファサイズ積が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_fit_memory(
            std::size_t n_samples, std::size_t n_features
        ) const
        {
            return estimate_memory_impl(n_samples, n_features, /*optimize=*/true);
        }

        /// @brief n_samples 学習点および n_features 列に対する factor() のヒープメモリ使用量を見積もる。
        /// @details 距離キャッシュや最適化器スクラッチを伴わない単発分解のメモリ使用量を反映する。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @param[in] n_features 特徴量列数 d。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、次元 0 またはサイズオーバーフロー時は GprError。
        /// @retval GprErrorCode::EmptyInput n_samples == 0 または n_features == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow バッファサイズ積が std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_factor_memory(
            std::size_t n_samples, std::size_t n_features
        ) const
        {
            return estimate_memory_impl(n_samples, n_features, /*optimize=*/false);
        }

    private:
        friend class FittedGpr<O>;

        /// @brief fit() または factor() のメモリ見積もりをアウトオブラインエンジンへディスパッチする。
        /// @param[in] n_samples 学習サンプル数 n。
        /// @param[in] n_features 特徴量列数 d。
        /// @param[in] optimize fit() 見積もりなら true、factor() なら false。
        /// @return 成功時は見積もり結果 FitMemoryEstimate、失敗時は GprError。
        [[nodiscard]] std::expected<FitMemoryEstimate, GprError> estimate_memory_impl(
            std::size_t n_samples, std::size_t n_features, bool optimize
        ) const
        {
            const bool active_opt = optimize && !std::same_as<O, optimizer::Fixed>;
            const detail::EstimateConfig cfg{
                .kernel_spec = kernel_spec_,
                .optimize = active_opt,
                .use_change_indices = optimizer_uses_change_indices_v<O>,
            };
            return detail::estimate_gpr_memory(cfg, n_samples, n_features);
        }

        /// @brief FittedGpr::into_trainer() から使用される非公開の完全状態コンストラクタ。
        /// @param[in] kernel_spec 初期または学習済みカーネル仕様。
        /// @param[in] optimizer 最適化器構成。
        /// @param[in] likelihood ガウス観測ノイズ尤度。
        /// @param[in] input_transform 所有する未学習入力変換。
        /// @param[in] target_transform 所有する未学習目的変数変換。
        Gpr(KernelSpec kernel_spec,
            O optimizer,
            GaussianLikelihood likelihood,
            std::unique_ptr<transform::UnfittedInputTransform> input_transform,
            std::unique_ptr<transform::UnfittedTargetTransform> target_transform) :
            kernel_spec_(std::move(kernel_spec)),
            optimizer_(std::move(optimizer)),
            likelihood_(likelihood),
            input_transform_(std::move(input_transform)),
            target_transform_(std::move(target_transform))
        {
        }

        /// @brief *this を const のまま保ちつつ train_or_factor_payload() 経由で fit() または factor() を実行する。
        /// @details 具体的な最適化器 O を型消去コールバック経由で橋渡しし、学習成功後にのみ FittedGpr を
        /// アトミックに構築する。
        /// @param[in] x 列優先学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の学習目的変数ベクトル。
        /// @param[in] optimize ハイパーパラメータを最適化する場合は true（O が optimizer::Fixed の場合は無視）。
        /// @return 成功時は構築された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> run_impl(
            detail::PointMatrixRef x, detail::TargetSpanRef y, bool optimize
        ) const
        {
            // *this のメンバを一切変更せずに借用構成を組み立てる。
            const detail::TrainConfig cfg{
                .kernel_spec = kernel_spec_,
                .likelihood = likelihood_,
                .input_transform = *input_transform_,
                .target_transform = *target_transform_,
                .optimize = optimize && !std::same_as<O, optimizer::Fixed>,
                .use_change_indices = optimizer_uses_change_indices_v<O>,
            };
            // 静的型付き最適化器をアウトオブライン学習エンジンへ橋渡しする。
            auto cb = [](void* ctx, optimizer::Objective& obj,
                          std::span<const double> init) -> std::expected<optimizer::OptimizerResult, GprError>
            {
                return detail::invoke_optimizer(*static_cast<const O*>(ctx), obj, init);
            };
            auto payload = detail::train_or_factor_payload(cfg, x, y, cb, const_cast<O*>(&optimizer_));
            if (!payload.has_value())
            {
                return std::unexpected(std::move(payload).error());
            }
            // ペイロード構築が成功した後でのみ FittedGpr を構築し未学習変換をクローンする。
            return FittedGpr<O>(
                std::move(*payload), optimizer_, input_transform_->clone(), target_transform_->clone()
            );
        }

        /// @brief 初期カーネル式仕様およびハイパーパラメータ境界。
        KernelSpec kernel_spec_;
        /// @brief ハイパーパラメータ最適化器ポリシー構成。
        O optimizer_;
        /// @brief 初期ガウス観測ノイズ尤度。
        GaussianLikelihood likelihood_;
        /// @brief 所有する未学習入力特徴量変換プロトタイプ。
        std::unique_ptr<transform::UnfittedInputTransform> input_transform_;
        /// @brief 所有する未学習目的変数変換プロトタイプ。
        std::unique_ptr<transform::UnfittedTargetTransform> target_transform_;
    };

    /// @brief 事後予測、ゼロアロケーション predict_into、完全事後共分散、事後サンプリング、および
    /// 閉形式 LOO 推論を提供する学習済み厳密ガウス過程回帰モデル。
    /// @details 不変な学習済みペイロード状態と再利用可能な QueryWorkspace を保持し、同規模以上の
    /// クエリバッチで一度ウォームアップすれば predict_into() でのヒープ確保をゼロにする。
    /// @tparam O into_trainer() および refit() のために保持される最適化器ポリシー型。
    /// @tparam K カーネル仕様型（KernelSpec）。
    template <typename O = optimizer::NelderMead>
    class FittedGpr
    {
    public:
        /// @brief 学習特徴量およびコレスキー因子に使用される格納スカラー型。
        using Storage = float;
        /// @brief 出力および重みのスカラー型（double 固定）。
        using Refine = double;

        /// @brief 独立した QueryWorkspace を持つ学習済みモデルをコピー構築する。
        /// @details ペイロードベクトルをディープコピーし、学習済み・未学習変換をクローンし、
        /// query_ws_ を独立利用向けに新規初期化する。
        /// @param[in] other コピー元の学習済みモデルインスタンス。
        FittedGpr(const FittedGpr& other) :
            payload_{
                .kernel_spec = other.payload_.kernel_spec,
                .likelihood = other.payload_.likelihood,
                .compiled_kernel = other.payload_.compiled_kernel,
                .compiled_kernel_f64 = other.payload_.compiled_kernel_f64,
                .input_transform = other.payload_.input_transform->clone(),
                .target_transform = other.payload_.target_transform->clone(),
                .x_raw = other.payload_.x_raw,
                .y_raw = other.payload_.y_raw,
                .x_train = other.payload_.x_train,
                .x_train_f64 = other.payload_.x_train_f64,
                .y_transformed = other.payload_.y_transformed,
                .l_factor = other.payload_.l_factor,
                .l_factor_f64 = other.payload_.l_factor_f64,
                .alpha = other.payload_.alpha,
                .n_train = other.payload_.n_train,
                .n_features = other.payload_.n_features,
                    .neg_log_marginal_likelihood = other.payload_.neg_log_marginal_likelihood,
                .refinement_summary = other.payload_.refinement_summary,
                .optimizer_result = other.payload_.optimizer_result,
            },
            optimizer_(other.optimizer_),
            unfitted_input_(other.unfitted_input_->clone()),
            unfitted_target_(other.unfitted_target_->clone())
        {
        }

        /// @brief 独立した QueryWorkspace を持つ学習済みモデルをコピー代入する。
        /// @details 安全なリソースクローンのためコピー＆ムーブを使用する。
        /// @param[in] other 代入元の学習済みモデルインスタンス。
        /// @return この FittedGpr への参照。
        FittedGpr& operator=(const FittedGpr& other)
        {
            if (this != &other)
            {
                FittedGpr copy(other);
                *this = std::move(copy);
            }
            return *this;
        }

        /// @brief ペイロードおよびワークスペースバッファを移譲して学習済みモデルをムーブ構築する。
        FittedGpr(FittedGpr&&) noexcept = default;

        /// @brief ペイロードおよびワークスペースバッファを移譲して学習済みモデルをムーブ代入する。
        /// @return この FittedGpr への参照。
        FittedGpr& operator=(FittedGpr&&) noexcept = default;

        /// @brief 学習済みモデルを破棄し、所有バッファおよび変換を解放する。
        ~FittedGpr() = default;

        /// @brief 元の目的変数スケールにおける事後平均および対角分散を計算する。
        /// @details 既定または呼び出し元指定の PredictOptions で predict_with() へ委譲する。
        /// @param[in] xs 列優先クエリ特徴量行列（m x n_features()）。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 元の目的変数スケールでの Prediction<Refine>。検証失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != n_features() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict(
            MatrixRef<double> xs, const PredictOptions& options = {}
        ) const
        {
            return predict_with(xs, options);
        }

        /// @brief 単精度クエリ特徴量に対する事後平均および対角分散を計算する。
        /// @param[in] xs 列優先の単精度クエリ特徴量行列（m x n_features()）。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 元の目的変数スケールでの Prediction<Refine>。検証失敗時は GprError。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict(
            MatrixRef<float> xs, const PredictOptions& options = {}
        ) const
        {
            return predict_with(xs, options);
        }

        /// @brief 生の列優先クエリスパンから事後平均および対角分散を計算する。
        /// @details xs の長さを n_rows * n_cols に対して検査し、先頭次元 n_rows の MatrixRef<double> として
        /// ラップしてから predict_with() を呼び出す。
        /// @param[in] xs 長さ n_rows * n_cols の連続列優先クエリデータ。
        /// @param[in] n_rows クエリ点数 m。
        /// @param[in] n_cols クエリ点あたりの特徴量数（n_features() と一致すること）。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 元の目的変数スケールでの Prediction<Refine>。失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空、または n_rows あるいは n_cols が 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch xs.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != n_features() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict(
            std::span<const double> xs, std::size_t n_rows, std::size_t n_cols, const PredictOptions& options = {}
        ) const
        {
            auto view = detail::matrix_view_from_span(xs, n_rows, n_cols);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return predict_with(*view, options);
        }

        /// @brief 生の単精度列優先クエリスパンから事後平均および対角分散を計算する。
        /// @param[in] xs 長さ n_rows * n_cols の連続列優先単精度クエリデータ。
        /// @param[in] n_rows クエリ点数 m。
        /// @param[in] n_cols クエリ点あたりの特徴量数（n_features() と一致すること）。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 元の目的変数スケールでの Prediction<Refine>。失敗時は GprError。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict(
            std::span<const float> xs, std::size_t n_rows, std::size_t n_cols, const PredictOptions& options = {}
        ) const
        {
            auto view = detail::matrix_view_from_span(xs, n_rows, n_cols);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return predict_with(*view, options);
        }

        /// @brief 明示的な PredictOptions を指定して事後平均および対角分散を計算する。
        /// @details Prediction<Refine> を確保し predict_with_into() へ委譲する。
        /// @param[in] xs 列優先クエリ特徴量行列（m x n_features()）。
        /// @param[in] options 予測分散制御オプション。
        /// @return 元の目的変数スケールでの Prediction<Refine>。失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != n_features() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict_with(
            MatrixRef<double> xs, const PredictOptions& options
        ) const
        {
            // 確保と逆スケーリングのコードパスを統一するため predict_with_into を再利用する。
            Prediction<Refine> out;
            if (auto res = predict_with_into(xs, options, out); !res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            return out;
        }

        /// @brief 単精度クエリに対して明示的な PredictOptions を指定し事後平均および対角分散を計算する。
        /// @param[in] xs 列優先の単精度クエリ特徴量行列（m x n_features()）。
        /// @param[in] options 予測分散制御オプション。
        /// @return 元の目的変数スケールでの Prediction<Refine>。失敗時は GprError。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> predict_with(
            MatrixRef<float> xs, const PredictOptions& options
        ) const
        {
            Prediction<Refine> out;
            if (auto res = predict_with_into(xs, options, out); !res.has_value())
            {
                return std::unexpected(std::move(res).error());
            }
            return out;
        }

        /// @ingroup cxxgpr_gpr
        /// @brief 事後平均および対角分散を out へ計算する（同一クエリ形状でのウォームアップ後は
        /// ゼロヒープアロケーション）。
        /// @details predict_with_into() へ委譲する。
        /// @param[in] xs 列優先クエリ特徴量行列（m x n_features()）。
        /// @param[out] out 元の目的変数スケールで書き込まれる出力予測バッファ。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 成功時は空の expected、検証または変換失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != n_features() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        /// @pre `xs.cols() == n_features()` かつすべてのクエリ座標が有限であること。
        /// @note ウォームアップ済みクエリ容量以下の `xs.rows()` で反復呼び出しするとヒープ確保を行わない。
        /// @see predict(), predict_with_into()
        [[nodiscard]] std::expected<void, GprError> predict_into(
            MatrixRef<double> xs, Prediction<Refine>& out, const PredictOptions& options = {}
        ) const
        {
            return predict_with_into(xs, options, out);
        }

        /// @brief 単精度クエリ特徴量に対する事後平均および対角分散を out へ計算する。
        /// @details @p xs を @c QueryWorkspace::query_xs へ拡幅するため、ウォームアップ後は @p m クエリ以下の
        /// 反復呼び出しでヒープ確保を行わない。
        /// @param[in] xs 列優先の単精度クエリ特徴量行列（m x n_features()）。
        /// @param[out] out 元の目的変数スケールで書き込まれる出力予測バッファ。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 成功時は空の expected、検証または変換失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> predict_into(
            MatrixRef<float> xs, Prediction<Refine>& out, const PredictOptions& options = {}
        ) const
        {
            return predict_with_into(xs, options, out);
        }

        /// @brief 生の列優先クエリスパンから事後平均および対角分散を out へ計算する。
        /// @details xs の長さを n_rows * n_cols に対して検査し、先頭次元 n_rows の MatrixRef<double> として
        /// ラップしてから predict_with_into() を呼び出す。
        /// @param[in] xs 長さ n_rows * n_cols の連続列優先クエリデータ。
        /// @param[in] n_rows クエリ点数 m。
        /// @param[in] n_cols クエリ点あたりの特徴量数（n_features() と一致すること）。
        /// @param[out] out 元の目的変数スケールで書き込まれる出力予測バッファ。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 成功時は空の expected、検証または変換失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空、または n_rows あるいは n_cols が 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch xs.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != n_features() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        [[nodiscard]] std::expected<void, GprError> predict_into(
            std::span<const double> xs,
            std::size_t n_rows,
            std::size_t n_cols,
            Prediction<Refine>& out,
            const PredictOptions& options = {}
        ) const
        {
            auto view = detail::matrix_view_from_span(xs, n_rows, n_cols);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return predict_with_into(*view, options, out);
        }

        /// @brief 生の単精度列優先クエリスパンから事後平均および対角分散を out へ計算する。
        /// @param[in] xs 長さ n_rows * n_cols の連続列優先単精度クエリデータ。
        /// @param[in] n_rows クエリ点数 m。
        /// @param[in] n_cols クエリ点あたりの特徴量数（n_features() と一致すること）。
        /// @param[out] out 元の目的変数スケールで書き込まれる出力予測バッファ。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return 成功時は空の expected、検証または変換失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> predict_into(
            std::span<const float> xs,
            std::size_t n_rows,
            std::size_t n_cols,
            Prediction<Refine>& out,
            const PredictOptions& options = {}
        ) const
        {
            auto view = detail::matrix_view_from_span(xs, n_rows, n_cols);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return predict_with_into(*view, options, out);
        }

        /// @brief 明示的な PredictOptions を指定して事後平均および対角分散を out へ計算する。
        /// @details 変更可能な query_ws_ を用いて detail::fitted_predict_into() へ直接転送する。
        /// @param[in] xs 列優先クエリ特徴量行列（m x n_features()）。
        /// @param[in] options 予測分散制御オプション。
        /// @param[out] out 元の目的変数スケールで書き込まれる出力予測バッファ。
        /// @return 成功時は空の expected、検証または変換失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput xs が空または null の場合。
        /// @retval GprErrorCode::DimensionMismatch xs.cols() != n_features() の場合。
        /// @retval GprErrorCode::NonFiniteInput xs に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::NonFiniteKernelValue 潜在予測分散が NaN または +/-Inf になった場合。
        [[nodiscard]] std::expected<void, GprError> predict_with_into(
            MatrixRef<double> xs, const PredictOptions& options, Prediction<Refine>& out
        ) const
        {
            return detail::fitted_predict_into(payload_, detail::PointMatrixRef(xs), options, query_ws_, out);
        }

        /// @brief 単精度クエリに対して明示的な PredictOptions を指定し事後平均および対角分散を out へ計算する。
        /// @param[in] xs 列優先の単精度クエリ特徴量行列（m x n_features()）。
        /// @param[in] options 予測分散制御オプション。
        /// @param[out] out 元の目的変数スケールで書き込まれる出力予測バッファ。
        /// @return 成功時は空の expected、検証または変換失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> predict_with_into(
            MatrixRef<float> xs, const PredictOptions& options, Prediction<Refine>& out
        ) const
        {
            return detail::fitted_predict_into(payload_, detail::PointMatrixRef(xs), options, query_ws_, out);
        }

        /// @brief 元の目的変数スケールにおける閉形式の Leave-One-Out 予測平均および分散を計算する
        /// （GPML §5.4.2）。
        /// @details loo_predict_with() へ委譲する。
        /// @param[in] options 任意の予測分散制御オプション。
        /// @return LOO 平均および分散を格納した Prediction<Refine>。失敗時は GprError。
        /// @retval GprErrorCode::NonFiniteKernelValue 逆スケーリングが非有限モーメントを生じた場合。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> loo_predict(const PredictOptions& options = {}) const
        {
            return loo_predict_with(options);
        }

        /// @brief 明示的な PredictOptions を指定して閉形式の Leave-One-Out 予測平均および分散を
        /// 計算する。
        /// @details detail::fitted_loo_predict() へ直接転送する。
        /// @param[in] options 予測分散制御オプション。
        /// @return LOO 平均および分散を格納した Prediction<Refine>。失敗時は GprError。
        /// @retval GprErrorCode::NonFiniteKernelValue 逆スケーリングが非有限モーメントを生じた場合。
        [[nodiscard]] std::expected<Prediction<Refine>, GprError> loo_predict_with(const PredictOptions& options) const
        {
            return detail::fitted_loo_predict(payload_, options);
        }

        /// @brief 学習済みカーネルハイパーパラメータ、ノイズ尤度、変換、およびポリシー設定で初期化された
        /// 未学習 Gpr トレーナーへこの学習済みモデルを戻す。
        /// @details ウォームスタート学習のために保持している未学習入力／目的変数変換構成をクローンする。
        /// @return 学習済みハイパーパラメータでウォームスタートされた未学習 Gpr<O>。
        [[nodiscard]] Gpr<O> into_trainer() const
        {
            return Gpr<O>(
                payload_.kernel_spec, optimizer_, payload_.likelihood, unfitted_input_->clone(),
                unfitted_target_->clone()
            );
        }

        /// @brief この学習済みモデルのハイパーパラメータおよび構成を開始点として (x, y) 上で新しいモデルを
        /// 再最適化する。
        /// @details *this を変更せずに into_trainer().fit(x, y) 経由でウォームスタートする。
        /// @param[in] x 列優先学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空あるいは null の場合。
        /// @retval GprErrorCode::LengthMismatch y.size() != x.rows() の場合。
        /// @retval GprErrorCode::NonFiniteInput x または y に NaN あるいは Inf が含まれる場合。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            MatrixRef<double> x, std::span<const double> y
        ) const
        {
            return into_trainer().fit(x, y);
        }

        /// @brief 単精度の特徴量および目的変数上で新しいモデルを再最適化する。
        /// @param[in] x 列優先の単精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            MatrixRef<float> x, std::span<const float> y
        ) const
        {
            return into_trainer().fit(x, y);
        }

        /// @brief 単精度の特徴量および倍精度の目的変数上で新しいモデルを再最適化する。
        /// @param[in] x 列優先の単精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の倍精度学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            MatrixRef<float> x, std::span<const double> y
        ) const
        {
            return into_trainer().fit(x, y);
        }

        /// @brief 倍精度の特徴量および単精度の目的変数上で新しいモデルを再最適化する。
        /// @param[in] x 列優先の倍精度学習特徴量行列（n x d）。
        /// @param[in] y 長さ n の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            MatrixRef<double> x, std::span<const float> y
        ) const
        {
            return into_trainer().fit(x, y);
        }

        /// @brief 生の列優先特徴量スパンから新しいモデルを再最適化する。
        /// @details x_col_major の長さを n_rows * n_cols に対して検査し、先頭次元 n_rows の
        /// MatrixRef<double> としてラップしてから refit() を呼び出す。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        /// @retval GprErrorCode::EmptyInput x_col_major または y が空、あるいは n_rows または n_cols が 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x_col_major.size() != n_rows * n_cols または y.size() != n_rows の場合。
        /// @retval GprErrorCode::NonFiniteInput 入力に NaN または Inf が含まれる場合。
        /// @retval GprErrorCode::CholeskyFailed コレスキー分解に失敗した場合。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            std::span<const double> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return refit(*view, y);
        }

        /// @brief 単精度の特徴量および目的変数スパンから新しいモデルを再最適化する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先単精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            std::span<const float> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return refit(*view, y);
        }

        /// @brief 単精度の特徴量スパンおよび倍精度の目的変数から新しいモデルを再最適化する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先単精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の倍精度学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            std::span<const float> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return refit(*view, y);
        }

        /// @brief 倍精度の特徴量スパンおよび単精度の目的変数から新しいモデルを再最適化する。
        /// @param[in] x_col_major 長さ n_rows * n_cols の連続列優先倍精度特徴量バッファ。
        /// @param[in] n_rows 学習サンプル数 n。
        /// @param[in] n_cols 特徴量列数 d。
        /// @param[in] y 長さ n_rows の単精度学習目的変数ベクトル。
        /// @return 成功時は新しく学習された FittedGpr、失敗時は *this を変更せず GprError。
        [[nodiscard]] std::expected<FittedGpr<O>, GprError> refit(
            std::span<const double> x_col_major, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        ) const
        {
            auto view = detail::training_view_from_span(x_col_major, n_rows, n_cols, y);
            if (!view.has_value())
            {
                return std::unexpected(std::move(view).error());
            }
            return refit(*view, y);
        }

        /// @brief 更新されたハイパーパラメータを持つ学習済みカーネル仕様を返す。
        /// @return 学習済み KernelSpec への const 参照。
        [[nodiscard]] const KernelSpec& kernel_spec() const noexcept { return payload_.kernel_spec; }

        /// @brief 学習済みガウス観測ノイズ尤度を返す。
        /// @return 学習済み GaussianLikelihood への const 参照。
        [[nodiscard]] const GaussianLikelihood& likelihood() const noexcept { return payload_.likelihood; }

        /// @brief 学習サンプル数 n を返す。
        /// @return 学習サンプル数 n。
        [[nodiscard]] std::size_t n_train() const noexcept { return payload_.n_train; }

        /// @brief 学習特徴量次元数 d を返す。
        /// @return 学習特徴量次元数 d。
        [[nodiscard]] std::size_t n_features() const noexcept { return payload_.n_features; }

        /// @brief 最終パラメータにおける負の周辺対数尤度（最小化された目的関数値、小さいほど良い）を
        /// 返す。
        /// @return 最終負の周辺対数尤度スカラー値。
        [[nodiscard]] double neg_log_marginal_likelihood() const noexcept
        {
            return payload_.neg_log_marginal_likelihood;
        }

        /// @brief 反復改良済みの予測重みベクトル alpha = A^-1 y_transformed を返す。
        /// @return 長さ n_train() の重みベクトル alpha への読み取り専用スパン。
        [[nodiscard]] std::span<const Refine> alpha() const noexcept { return payload_.alpha; }

        /// @brief A = K + (sigma_n^2 + j) I の通常下三角 RFP コレスキー因子 L を返す。
        /// @details 学習時に直接倍精度コレスキー分解へフォールバックした場合は空となる。代わりに l_factor_f64() を参照すること。
        /// @return 次数 n_train() の RfpRef<Storage> ビュー。倍精度フォールバック因子が有効な場合は空ビュー。
        [[nodiscard]] RfpRef<Storage> l_factor() const noexcept
        {
            return {payload_.l_factor.data(), payload_.l_factor.empty() ? std::size_t{0} : payload_.n_train};
        }

        /// @brief 倍精度フォールバック因子が有効なとき、倍精度通常下三角 RFP コレスキー因子を
        /// 返す。
        /// @return 次数 n_train() の RfpRef<double> ビュー。それ以外の場合は空ビュー。
        [[nodiscard]] RfpRef<double> l_factor_f64() const noexcept
        {
            return {
                payload_.l_factor_f64.data(), payload_.l_factor_f64.empty() ? std::size_t{0} : payload_.n_train
            };
        }

        /// @brief 推論および因子シリアライズが倍精度 RFP コレスキー因子を使用しているか報告する。
        /// @return 学習時に倍精度フォールバック因子を保持した場合は true。
        [[nodiscard]] bool uses_f64_factor() const noexcept
        {
            return !payload_.l_factor_f64.empty();
        }

        /// @brief 学習済み入力変換を返す。
        /// @return 学習済み入力特徴量変換への const 参照。
        [[nodiscard]] const transform::FittedInputTransform& input_transform() const noexcept
        {
            return *payload_.input_transform;
        }

        /// @brief 学習済み目的変数変換を返す。
        /// @return 学習済み目的変数変換への const 参照。
        [[nodiscard]] const transform::FittedTargetTransform& target_transform() const noexcept
        {
            return *payload_.target_transform;
        }

        /// @brief 混合精度学習による反復改良サマリを返す（ディスクから読み込んだ場合は std::nullopt）。
        /// @return 任意の RefinementSummary 診断情報への const 参照。
        [[nodiscard]] const std::optional<RefinementSummary>& refinement_summary() const noexcept
        {
            return payload_.refinement_summary;
        }

        /// @brief refit() および into_trainer() のために保持されている最適化器構成を返す。
        /// @return 最適化器インスタンスへの const 参照。
        [[nodiscard]] const O& optimizer() const noexcept { return optimizer_; }

        /// @brief 最適化器の収束サマリを返す。
        /// @return optimizer::OptimizerResult への const 参照。
        [[nodiscard]] const optimizer::OptimizerResult& optimizer_result() const noexcept
        {
            return payload_.optimizer_result;
        }

        /// @brief 変換前の生の列優先学習特徴量（倍精度）を返す。
        /// @return 長さ n_train() * n_features() の生学習特徴量の読み取り専用スパン。
        [[nodiscard]] std::span<const double> x_raw() const noexcept { return payload_.x_raw; }

        /// @brief 変換前の生の学習目的変数（倍精度）を返す。
        /// @return 長さ n_train() の生学習目的変数の読み取り専用スパン。
        [[nodiscard]] std::span<const double> y_raw() const noexcept { return payload_.y_raw; }

        /// @brief 永続化および再学習のために保持されている未学習入力変換構成を返す。
        /// @return 保持されている UnfittedInputTransform への const 参照。
        [[nodiscard]] const transform::UnfittedInputTransform& unfitted_input_transform() const noexcept
        {
            return *unfitted_input_;
        }

        /// @brief 永続化および再学習のために保持されている未学習目的変数変換構成を返す。
        /// @return 保持されている UnfittedTargetTransform への const 参照。
        [[nodiscard]] const transform::UnfittedTargetTransform& unfitted_target_transform() const noexcept
        {
            return *unfitted_target_;
        }

    private:
        friend class Gpr<O>;
        friend class persist::LoadedGpr;

        /// @brief Gpr::run_impl() および LoadedGpr::into_fitted() から呼び出される非公開コンストラクタ。
        /// @param[in] payload 因子、重み、および学習済み変換を保持する検証済み学習ペイロード。
        /// @param[in] optimizer into_trainer() および refit() のために保持する最適化器構成。
        /// @param[in] unfitted_input 永続化および再学習用にクローンされた未学習入力変換。
        /// @param[in] unfitted_target 永続化および再学習用にクローンされた未学習目的変数変換。
        FittedGpr(
            detail::FittedPayload payload,
            O optimizer,
            std::unique_ptr<transform::UnfittedInputTransform> unfitted_input,
            std::unique_ptr<transform::UnfittedTargetTransform> unfitted_target
        ) :
            payload_(std::move(payload)),
            optimizer_(std::move(optimizer)),
            unfitted_input_(std::move(unfitted_input)),
            unfitted_target_(std::move(unfitted_target))
        {
        }

        /// @brief 所有する学習済みモデル状態（カーネル、因子、重み、変換、診断情報）。
        detail::FittedPayload payload_;
        /// @brief into_trainer() および refit() のために保持される最適化器構成。
        O optimizer_;
        /// @brief 永続化および refit() のために保持される未学習入力変換。
        std::unique_ptr<transform::UnfittedInputTransform> unfitted_input_;
        /// @brief 永続化および refit() のために保持される未学習目的変数変換。
        std::unique_ptr<transform::UnfittedTargetTransform> unfitted_target_;
        /// @brief predict_into() でのメモリ確保を回避する変更可能・再利用可能なクエリ用スクラッチバッファ。
        mutable QueryWorkspace query_ws_;
    };

    /// @}

}  // namespace cxxgpr
