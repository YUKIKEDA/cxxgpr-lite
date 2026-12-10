// SPDX-License-Identifier: Apache-2.0
/// @file error.hpp
/// @brief エラーカテゴリ、診断用列挙型、および GprError 値型。
/// @details すべての cxxgpr ライブラリ境界で std::expected を通じて返される非例外エラーペイロードを
/// 定義し、次元、コレスキー分解の失敗、区間、距離スロット、および永続化診断に関する
/// 構造化メタデータを含む。

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

/// @defgroup cxxgpr_core コア型およびエラー処理
/// @brief エラー診断、強型付き有界パラメータ、ビュー、および決定論的 PRNG プリミティブ。
/// @{

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @ingroup cxxgpr_core
    /// @brief cxxgpr API 境界から返されるエラーカテゴリ。
    /// @details 入力検証、パラメータ境界、距離行列チェック、線形代数エラー、
    /// 最適化ステータス、ワークスペース容量、モデル永続化を網羅する。
    /// @note すべてのライブラリ API は API 境界を越えて例外を送出せず、代わりに
    /// std::expected を介してエラーを返す。
    /// @see GprError
    enum class GprErrorCode : std::uint8_t
    {
        /// @brief 入力行列、目的変数ベクトル、またはバッファスパンが空であるか次元が 0 である。
        EmptyInput,
        /// @brief 次元数またはパックドバッファサイズの計算が std::size_t をオーバーフローした。
        SizeOverflow,
        /// @brief 指定されたベクトルまたは行列バッファの長さが期待される次元と一致しない。
        LengthMismatch,
        /// @brief 特徴量行列の列数が期待されるカーネル次元と一致しない。
        DimensionMismatch,
        /// @brief パラメータ、距離スロット、または要素インデックスが有効範囲外である。
        IndexOutOfRange,
        /// @brief 指定された学習点数が操作の最小必要点数未満である。
        InsufficientData,
        /// @brief 入力座標、目的変数、またはスカラー値に NaN または +/-Inf が含まれている。
        NonFiniteInput,
        /// @brief カーネル評価で NaN または +/-Inf の行列要素が生成された。
        NonFiniteKernelValue,
        /// @brief カーネルハイパーパラメータの値またはベクトルが検証に失敗した。
        InvalidHyperparameter,
        /// @brief 観測ノイズ分散または対数ノイズ分散が検証に失敗した。
        InvalidNoiseVariance,
        /// @brief 開区間の境界が無効であるか、有界パラメータが区間の範囲外にある。
        InvalidInterval,
        /// @brief モデル、最適化器、またはカーネルの構成に無効な設定が含まれている。
        InvalidConfig,
        /// @brief 指定された二乗距離行列が対称性、対角成分、非負性、または形状の規則に違反している。
        InvalidDistance,
        /// @brief 指定された距離ソースがカーネルの要求する距離スロットと一致しない。
        DistanceSlot,
        /// @brief カーネルが要求された操作をサポートしていない（例: 距離専用カーネルでの特徴量評価）。
        UnsupportedKernelOperation,
        /// @brief コレスキー分解に失敗した（倍精度 RFP フォールバック後を含む）。
        CholeskyFailed,
        /// @brief 行列が厳密な正定値性チェックに失敗した。
        NonPositiveDefiniteMatrix,
        /// @brief 呼び出し元が提供したワークスペースまたはスクラッチバッファが必要なサイズより小さい。
        WorkspaceTooSmall,
        /// @brief I/O、JSON、テンソル、またはレジストリのエラーによりモデル永続化の保存または読み込みに失敗した。
        PersistFailed,
        /// @brief 永続化成果物のフォーマットバージョンがこのライブラリビルドでサポートされていない。
        UnsupportedPersistVersion,
    };

    /// @brief コレスキー分解が失敗した呼び出し箇所。
    /// @details コレスキー分解の失敗がモデル学習時か予測時かを識別する。
    enum class CholeskyStage : std::uint8_t
    {
        /// @brief ノイズ付き学習グラム行列の分解中に失敗した。
        Fit,
        /// @brief 予測または事後共分散の評価中に分解に失敗した。
        Predict,
    };

    /// @brief 指定された距離ソースがカーネルのスロットと一致しない理由。
    /// @details GprErrorCode::DistanceSlot と併用し、未使用・重複・欠落スロットを区別する。
    enum class SlotErrorKind : std::uint8_t
    {
        /// @brief 指定された距離ソースが、カーネルの参照しないスロットインデックスを対象としている。
        NotRead,
        /// @brief 同一のスロットインデックスに対して 2 つ以上の距離ソースが指定された。
        Duplicate,
        /// @brief カーネルが必要とするスロットに対して距離ソースが指定されていない。
        Missing,
    };

    /// @brief 永続化の保存または読み込み失敗のカテゴリ。
    /// @details プログラムからの検査向けに GprErrorCode::PersistFailed エラーを細分類する。
    enum class PersistErrorKind : std::uint8_t
    {
        /// @brief ファイルシステムのオープン、読み込み、書き込み、またはメタデータエラー。
        Io,
        /// @brief 永続化された JSON 構成が不正であるかスキーマ制約に違反している。
        Config,
        /// @brief 永続化された safetensors のヘッダ、dtype、形状、またはペイロードが無効である。
        Tensor,
        /// @brief カスタムカーネルの永続化識別子が形式検証に失敗した。
        InvalidPersistId,
        /// @brief モデルまたはカスタムカーネルが永続化に対応していない。
        NotPersistable,
        /// @brief 永続化されたカスタムカーネル識別子に対応するローダーファクトリが登録されていない。
        UnregisteredId,
        /// @brief 成果物の精度モードまたはモデルファミリが対象のモデル型と一致しない。
        WrongModel,
    };

    /// @brief 開区間または有界パラメータエラーのカテゴリ。
    /// @details GprErrorCode::InvalidInterval の診断を細分類する。
    enum class IntervalErrorKind : std::uint8_t
    {
        /// @brief 区間境界が有限性または狭義順序（lo < hi）を満たしていない。
        InvalidBounds,
        /// @brief パラメータ値が非有限であるか開区間 (lo, hi) の範囲外である。
        OutOfRange,
    };

    /// @brief すべての cxxgpr 公開 API で std::expected 経由で返される値型エラー。
    /// @details エラーカテゴリコード、静的リテラルメッセージまたは所有動的メッセージ、
    /// および特定のエラー種別に対応する任意の型付きメタデータを保持する。
    class GprError
    {
    public:
        /// @brief EmptyInput エラーを構築する。
        /// @details ヒープ確保を行わず静的診断メッセージを使用する。
        /// @return コード GprErrorCode::EmptyInput を持つ GprError。
        [[nodiscard]] static GprError empty_input();

        /// @brief SizeOverflow エラーを構築する。
        /// @details ヒープ確保を行わず静的診断メッセージを使用する。
        /// @return コード GprErrorCode::SizeOverflow を持つ GprError。
        [[nodiscard]] static GprError size_overflow();

        /// @brief 詳細付きの LengthMismatch エラーを構築する。
        /// @details 指定された不一致の説明を診断メッセージへ整形する。
        /// @param[in] reason 期待されるバッファ長と実際のバッファ長に関する人間可読な説明。
        /// @return コード GprErrorCode::LengthMismatch を持つ GprError。
        [[nodiscard]] static GprError length_mismatch(std::string reason);

        /// @brief 実際の特徴量次元と期待される特徴量次元を記録した DimensionMismatch エラーを構築する。
        /// @details 整形された診断メッセージとともに x_dim() と expected_dim() を設定する。
        /// @param[in] x_dim 指定された特徴量列数。
        /// @param[in] expected_dim 要求される特徴量列数。
        /// @return コード GprErrorCode::DimensionMismatch を持つ GprError。
        [[nodiscard]] static GprError dimension_mismatch(std::size_t x_dim, std::size_t expected_dim);

        /// @brief 詳細付きの IndexOutOfRange エラーを構築する。
        /// @details 指定された範囲外理由を診断メッセージへ整形する。
        /// @param[in] reason 無効なインデックスに関する人間可読な説明。
        /// @return コード GprErrorCode::IndexOutOfRange を持つ GprError。
        [[nodiscard]] static GprError index_out_of_range(std::string reason);

        /// @brief 提供された点数と最小必要点数を記録した InsufficientData エラーを構築する。
        /// @details 整形された診断メッセージとともに n_points() と min_points() を設定する。
        /// @param[in] n_points 提供された学習サンプル数。
        /// @param[in] min_points 必要最小限の学習サンプル数。
        /// @return コード GprErrorCode::InsufficientData を持つ GprError。
        [[nodiscard]] static GprError insufficient_data(std::size_t n_points, std::size_t min_points);

        /// @brief NonFiniteInput エラーを構築する。
        /// @details NaN または Inf の入力値を示す静的診断メッセージを使用する。
        /// @return コード GprErrorCode::NonFiniteInput を持つ GprError。
        [[nodiscard]] static GprError non_finite_input();

        /// @brief NonFiniteKernelValue エラーを構築する。
        /// @details 非有限のカーネル出力を示す静的診断メッセージを使用する。
        /// @return コード GprErrorCode::NonFiniteKernelValue を持つ GprError。
        [[nodiscard]] static GprError non_finite_kernel_value();

        /// @brief 詳細付きの InvalidHyperparameter エラーを構築する。
        /// @details 指定されたハイパーパラメータ検証エラーの理由をメッセージへ整形する。
        /// @param[in] reason ハイパーパラメータ違反の人間可読な説明。
        /// @return コード GprErrorCode::InvalidHyperparameter を持つ GprError。
        [[nodiscard]] static GprError invalid_hyperparameter(std::string reason);

        /// @brief 詳細付きの InvalidNoiseVariance エラーを構築する。
        /// @details 指定された観測ノイズ違反の理由をメッセージへ整形する。
        /// @param[in] reason 無効なノイズ分散の人間可読な説明。
        /// @return コード GprErrorCode::InvalidNoiseVariance を持つ GprError。
        [[nodiscard]] static GprError invalid_noise_variance(std::string reason);

        /// @brief 無効な区間境界 (lo, hi) に対する InvalidInterval エラーを構築する。
        /// @details IntervalErrorKind::InvalidBounds、interval_lo()、および interval_hi() を記録する。
        /// @param[in] lo 候補下限。
        /// @param[in] hi 候補上限。
        /// @return コード GprErrorCode::InvalidInterval を持つ GprError。
        [[nodiscard]] static GprError invalid_interval_bounds(double lo, double hi);

        /// @brief (lo, hi) の範囲外にあるパラメータ値に対する InvalidInterval エラーを構築する。
        /// @details IntervalErrorKind::OutOfRange、interval_value()、interval_lo()、および interval_hi() を記録する。
        /// @param[in] value 候補パラメータ値。
        /// @param[in] lo 排他的下限。
        /// @param[in] hi 排他的上限。
        /// @return コード GprErrorCode::InvalidInterval を持つ GprError。
        [[nodiscard]] static GprError invalid_interval_out_of_range(double value, double lo, double hi);

        /// @brief 詳細付きの InvalidConfig エラーを構築する。
        /// @details 構成エラーの説明をメッセージへ整形する。
        /// @param[in] reason 無効な構成設定の人間可読な説明。
        /// @return コード GprErrorCode::InvalidConfig を持つ GprError。
        [[nodiscard]] static GprError invalid_config(std::string reason);

        /// @brief スロット、ARD 次元、行列座標対、および原因を特定する InvalidDistance エラーを構築する。
        /// @details 外側のラッパーが未設定のスロットや次元インデックスを補完できるよう、指定された位置メタデータをすべて保持する。
        /// @param[in] slot 違反が発生した任意の距離スロットインデックス。
        /// @param[in] dim 距離ソース内の任意の ARD 次元インデックス。
        /// @param[in] pair 問題のある要素の任意の (row, col) 行列座標。
        /// @param[in] reason 距離検証失敗の人間可読な原因。
        /// @return コード GprErrorCode::InvalidDistance を持つ GprError。
        [[nodiscard]] static GprError invalid_distance(
            std::optional<std::size_t> slot,
            std::optional<std::size_t> dim,
            std::optional<std::pair<std::size_t, std::size_t>> pair,
            std::string reason
        );

        /// @brief スロット照合不一致に対する DistanceSlot エラーを構築する。
        /// @details slot_error_kind() と任意の distance_slot() を設定する。
        /// @param[in] kind スロット照合失敗の具体的なカテゴリ。
        /// @param[in] slot 問題となった任意のスロットインデックス。
        /// @return コード GprErrorCode::DistanceSlot を持つ GprError。
        [[nodiscard]] static GprError distance_slot(SlotErrorKind kind, std::optional<std::size_t> slot);

        /// @brief 詳細付きの UnsupportedKernelOperation エラーを構築する。
        /// @details 未サポート操作の説明を診断メッセージへ整形する。
        /// @param[in] reason カーネルがその操作を実行できない理由の人間可読な説明。
        /// @return コード GprErrorCode::UnsupportedKernelOperation を持つ GprError。
        [[nodiscard]] static GprError unsupported_kernel_operation(std::string reason);

        /// @brief 行列サイズとライフサイクル段階を記録した CholeskyFailed エラーを構築する。
        /// @details matrix_size() と cholesky_stage() を設定する。
        /// @param[in] matrix_size 分解に失敗した正方行列の次数。
        /// @param[in] stage 分解に失敗したモデルライフサイクル段階。
        /// @return コード GprErrorCode::CholeskyFailed を持つ GprError。
        [[nodiscard]] static GprError cholesky_failed(std::size_t matrix_size, CholeskyStage stage);

        /// @brief NonPositiveDefiniteMatrix エラーを構築する。
        /// @details 厳密な正定値性チェック用の静的診断メッセージを使用する。
        /// @return コード GprErrorCode::NonPositiveDefiniteMatrix を持つ GprError。
        [[nodiscard]] static GprError non_positive_definite_matrix();

        /// @brief WorkspaceTooSmall エラーを構築する。
        /// @details 呼び出し元バッファ容量不足を示す静的診断メッセージを使用する。
        /// @return コード GprErrorCode::WorkspaceTooSmall を持つ GprError。
        [[nodiscard]] static GprError workspace_too_small();

        /// @brief 失敗種別と理由を特定する PersistFailed エラーを構築する。
        /// @details 整形された診断メッセージとともに persist_error_kind() を設定する。
        /// @param[in] kind 永続化失敗のサブカテゴリ。
        /// @param[in] reason 人間可読な失敗説明。
        /// @return コード GprErrorCode::PersistFailed を持つ GprError。
        [[nodiscard]] static GprError persist_failed(PersistErrorKind kind, std::string reason);

        /// @brief 検出バージョンとサポートバージョンを記録した UnsupportedPersistVersion エラーを構築する。
        /// @details found_version() と supported_version() を設定する。
        /// @param[in] found 永続化成果物から読み取られたフォーマットバージョン整数。
        /// @param[in] supported このライブラリビルドでサポートされるフォーマットバージョン整数。
        /// @return コード GprErrorCode::UnsupportedPersistVersion を持つ GprError。
        [[nodiscard]] static GprError unsupported_persist_version(std::uint32_t found, std::uint32_t supported);

        /// @brief エラーカテゴリコードを返す。
        /// @details このエラーがどの GprErrorCode 種別を表すかを識別する。
        /// @return エラーカテゴリ列挙値。
        [[nodiscard]] GprErrorCode code() const noexcept { return code_; }

        /// @brief 人間可読な診断メッセージを返す。
        /// @details 所有動的メッセージが空でなければそれを優先し、空であれば静的リテラルを返す。
        /// @return 診断メッセージ文字列への非所有ビュー。
        [[nodiscard]] std::string_view message() const noexcept
        {
            // 所有動的テキストがある場合はそれを返し、静的エラーではリテラルビューのみを保持する。
            return dynamic_message_.empty() ? static_message_ : std::string_view{dynamic_message_};
        }

        /// @brief 該当する場合、DimensionMismatch の実際の特徴量列数を返す。
        /// @details dimension_mismatch() で構築された場合にのみ設定される。
        /// @return 指定された特徴量列数、または std::nullopt。
        [[nodiscard]] std::optional<std::size_t> x_dim() const noexcept { return x_dim_; }

        /// @brief 該当する場合、DimensionMismatch の期待される特徴量次元を返す。
        /// @details dimension_mismatch() で構築された場合にのみ設定される。
        /// @return 期待される特徴量次元、または std::nullopt。
        [[nodiscard]] std::optional<std::size_t> expected_dim() const noexcept { return expected_dim_; }

        /// @brief 該当する場合、InsufficientData の提供された点数を返す。
        /// @details insufficient_data() で構築された場合にのみ設定される。
        /// @return 提供された学習サンプル数、または std::nullopt。
        [[nodiscard]] std::optional<std::size_t> n_points() const noexcept { return n_points_; }

        /// @brief 該当する場合、InsufficientData の最小必要点数を返す。
        /// @details insufficient_data() で構築された場合にのみ設定される。
        /// @return 最小必要学習サンプル数、または std::nullopt。
        [[nodiscard]] std::optional<std::size_t> min_points() const noexcept { return min_points_; }

        /// @brief 該当する場合、CholeskyFailed の正方行列次数を返す。
        /// @details cholesky_failed() で構築された場合にのみ設定される。
        /// @return 正方行列次数 n、または std::nullopt。
        [[nodiscard]] std::optional<std::size_t> matrix_size() const noexcept { return matrix_size_; }

        /// @brief 該当する場合、CholeskyFailed の呼び出し段階を返す。
        /// @details cholesky_failed() で構築された場合にのみ設定される。
        /// @return コレスキー分解の呼び出し段階、または std::nullopt。
        [[nodiscard]] std::optional<CholeskyStage> cholesky_stage() const noexcept { return cholesky_stage_; }

        /// @brief 該当する場合、InvalidInterval の区間エラーサブタイプを返す。
        /// @details invalid_interval_bounds() および invalid_interval_out_of_range() により設定される。
        /// @return 区間エラーサブタイプ、または std::nullopt。
        [[nodiscard]] std::optional<IntervalErrorKind> interval_error_kind() const noexcept
        {
            return interval_error_kind_;
        }

        /// @brief 該当する場合、InvalidInterval::OutOfRange の範囲外値を返す。
        /// @details invalid_interval_out_of_range() で構築された場合にのみ設定される。
        /// @return 区間外の候補パラメータ値、または std::nullopt。
        [[nodiscard]] std::optional<double> interval_value() const noexcept { return interval_value_; }

        /// @brief 該当する場合、InvalidInterval の下限を返す。
        /// @details invalid_interval_bounds() および invalid_interval_out_of_range() により設定される。
        /// @return 区間下限、または std::nullopt。
        [[nodiscard]] std::optional<double> interval_lo() const noexcept { return interval_lo_; }

        /// @brief 該当する場合、InvalidInterval の上限を返す。
        /// @details invalid_interval_bounds() および invalid_interval_out_of_range() により設定される。
        /// @return 区間上限、または std::nullopt。
        [[nodiscard]] std::optional<double> interval_hi() const noexcept { return interval_hi_; }

        /// @brief 判明している場合、距離エラーで問題となった距離スロットインデックスを返す。
        /// @details InvalidDistance または DistanceSlot エラーで設定されることがある。
        /// @return 問題となった距離スロットインデックス、または std::nullopt。
        [[nodiscard]] std::optional<std::size_t> distance_slot() const noexcept { return distance_slot_; }

        /// @brief 判明している場合、InvalidDistance で問題となった ARD 次元インデックスを返す。
        /// @details 構築時に直接設定されるか、with_dim_if_unset() により付与される。
        /// @return 問題となった ARD 次元インデックス、または std::nullopt。
        [[nodiscard]] std::optional<std::size_t> distance_dim() const noexcept { return distance_dim_; }

        /// @brief 判明している場合、InvalidDistance で問題となった行列要素座標 (row, col) を返す。
        /// @details 特定の行列要素で要素単位の距離チェックが失敗した場合に設定される。
        /// @return 0 始まりの (row, col) インデックス対、または std::nullopt。
        [[nodiscard]] std::optional<std::pair<std::size_t, std::size_t>> distance_pair() const noexcept
        {
            return distance_pair_;
        }

        /// @brief 該当する場合、InvalidDistance の原因説明を返す。
        /// @details code() != GprErrorCode::InvalidDistance の場合は常に std::nullopt を返す。
        /// @return 距離失敗原因の文字列ビュー、または std::nullopt。
        [[nodiscard]] std::optional<std::string_view> distance_reason() const noexcept
        {
            // 他のコードでは nullopt を返すよう、InvalidDistance エラーのときのみ distance_reason_ を公開する。
            if (code_ != GprErrorCode::InvalidDistance)
            {
                return std::nullopt;
            }
            return std::string_view{distance_reason_};
        }

        /// @brief 該当する場合、DistanceSlot のスロットエラーサブタイプを返す。
        /// @details distance_slot() で構築された場合にのみ設定される。
        /// @return 距離スロット不一致サブタイプ、または std::nullopt。
        [[nodiscard]] std::optional<SlotErrorKind> slot_error_kind() const noexcept { return slot_error_kind_; }

        /// @brief 該当する場合、PersistFailed の永続化失敗サブタイプを返す。
        /// @details persist_failed() で構築された場合にのみ設定される。
        /// @return 永続化失敗サブタイプ、または std::nullopt。
        [[nodiscard]] std::optional<PersistErrorKind> persist_error_kind() const noexcept
        {
            return persist_error_kind_;
        }

        /// @brief 該当する場合、UnsupportedPersistVersion で検出された永続化フォーマットバージョンを返す。
        /// @details unsupported_persist_version() で構築された場合にのみ設定される。
        /// @return 成果物から検出されたフォーマットバージョン、または std::nullopt。
        [[nodiscard]] std::optional<std::uint32_t> found_version() const noexcept { return found_version_; }

        /// @brief 該当する場合、UnsupportedPersistVersion のサポート対象永続化フォーマットバージョンを返す。
        /// @details unsupported_persist_version() で構築された場合にのみ設定される。
        /// @return このビルドでサポートされるフォーマットバージョン、または std::nullopt。
        [[nodiscard]] std::optional<std::uint32_t> supported_version() const noexcept { return supported_version_; }

        /// @brief InvalidDistance エラーに距離スロットが未設定であれば設定し、そうでなければ *this を返す。
        /// @details dim、pair、reason を保持したまま slot_place を含むよう整形済みメッセージを再構築する。
        /// @param[in] slot_place distance_slot() が空の場合に付与する距離スロットインデックス。
        /// @return スロットが設定された更新済み GprError、または変更なしの *this のコピー。
        [[nodiscard]] GprError with_slot_if_unset(std::size_t slot_place) const;

        /// @brief InvalidDistance エラーに ARD 次元が未設定であれば設定し、そうでなければ *this を返す。
        /// @details slot、pair、reason を保持したまま dim_place を含むよう整形済みメッセージを再構築する。
        /// @param[in] dim_place distance_dim() が空の場合に付与する ARD 次元インデックス。
        /// @return 次元が設定された更新済み GprError、または変更なしの *this のコピー。
        [[nodiscard]] GprError with_dim_if_unset(std::size_t dim_place) const;

        /// @brief 2 つの GprError インスタンスの構造的等価性を比較する。
        /// @details エラーコード、メッセージフィールド、およびすべての任意メタデータフィールドを比較する。
        /// @param[in] other 比較対象の GprError インスタンス。
        /// @return すべてのフィールドが等しければ true。
        [[nodiscard]] bool operator==(const GprError& other) const = default;

    private:
        /// @brief メモリ確保を行わずに静的文字列リテラルを裏付けとする GprError を構築する。
        /// @details message() が static_message_ を参照するよう dynamic_message_ を空のままにする。
        /// @param[in] code エラーカテゴリコード。
        /// @param[in] static_message 静的記憶域の診断文字列ビュー。
        GprError(GprErrorCode code, std::string_view static_message) noexcept :
            code_(code),
            static_message_(static_message)
        {
        }

        /// @brief 動的に整形された診断文字列を所有する GprError を構築する。
        /// @details message() が dynamic_message_ を参照するよう static_message_ を空のままにする。
        /// @param[in] code エラーカテゴリコード。
        /// @param[in] dynamic_message 所有する診断メッセージ文字列。
        GprError(GprErrorCode code, std::string dynamic_message) noexcept :
            code_(code),
            dynamic_message_(std::move(dynamic_message))
        {
        }

        /// @brief エラーカテゴリ判別子。
        GprErrorCode code_;
        /// @brief dynamic_message_ が空のときに使用する静的記憶域診断メッセージへの非所有ビュー。
        std::string_view static_message_;
        /// @brief 整形済みエラー種別用の所有診断文字列。
        std::string dynamic_message_;

        /// @brief DimensionMismatch 用の実際の特徴量列数。
        std::optional<std::size_t> x_dim_;
        /// @brief DimensionMismatch 用の期待される特徴量次元。
        std::optional<std::size_t> expected_dim_;
        /// @brief InsufficientData 用の提供された学習サンプル数。
        std::optional<std::size_t> n_points_;
        /// @brief InsufficientData 用の最小必要サンプル数。
        std::optional<std::size_t> min_points_;
        /// @brief CholeskyFailed 用の行列次数 n。
        std::optional<std::size_t> matrix_size_;
        /// @brief CholeskyFailed 用の分解ライフサイクル段階。
        std::optional<CholeskyStage> cholesky_stage_;
        /// @brief InvalidInterval 用のサブタイプタグ。
        std::optional<IntervalErrorKind> interval_error_kind_;
        /// @brief InvalidInterval::OutOfRange 用の範囲外候補値。
        std::optional<double> interval_value_;
        /// @brief InvalidInterval 用の下限端点。
        std::optional<double> interval_lo_;
        /// @brief InvalidInterval 用の上限端点。
        std::optional<double> interval_hi_;
        /// @brief InvalidDistance または DistanceSlot 用の問題となった距離スロットインデックス。
        std::optional<std::size_t> distance_slot_;
        /// @brief InvalidDistance 用の問題となった ARD 次元インデックス。
        std::optional<std::size_t> distance_dim_;
        /// @brief InvalidDistance 用の問題となった (row, col) 行列座標。
        std::optional<std::pair<std::size_t, std::size_t>> distance_pair_;
        /// @brief InvalidDistance の情報補完のため別途保持される根本原因テキスト。
        std::string distance_reason_;
        /// @brief DistanceSlot 用のサブタイプタグ。
        std::optional<SlotErrorKind> slot_error_kind_;
        /// @brief PersistFailed 用のサブタイプタグ。
        std::optional<PersistErrorKind> persist_error_kind_;
        /// @brief UnsupportedPersistVersion 用の検出された永続化フォーマットバージョン。
        std::optional<std::uint32_t> found_version_;
        /// @brief UnsupportedPersistVersion 用のサポート対象永続化フォーマットバージョン。
        std::optional<std::uint32_t> supported_version_;
    };

}  // namespace cxxgpr

/// @}
