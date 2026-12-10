// SPDX-License-Identifier: Apache-2.0
/// @file views.hpp
/// @brief 行列ビュー、予測結果型、および三角／分散列挙型。
/// @details 内部ストレージ型を公開ヘッダに露出させない軽量な非所有列優先行列ビュー
/// （MatrixRef、MatrixMut）を定義するとともに、予測オプションおよび
/// 出力構造体を提供する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief カーネル格納および評価でサポートされる浮動小数点スカラー型を制約する。
    /// @tparam T 候補スカラー型。
    template <typename T>
    concept KernelScalarConcept = std::same_as<T, float> || std::same_as<T, double>;

    /// @brief 学習済みモデルが報告する予測分散の種類を選択する。
    /// @details ノイズを含まない潜在関数の不確実性とノイズを含む観測の不確実性を区別する。
    enum class VarianceKind : std::uint8_t
    {
        /// @brief 観測ノイズを含まない潜在関数 f* の予測分散。
        Latent,
        /// @brief sigma_n^2 を含む新規観測 y* の予測分散。
        Observation,
    };

    /// @brief 予測呼び出しを制御する構成オプション。
    /// @details FittedGpr 予測ルーチン向けの予測分散種別選択をまとめる。
    struct PredictOptions
    {
        /// @brief 潜在関数または観測の予測分散を選択する（既定は Observation）。
        VarianceKind variance_kind{VarianceKind::Observation};

        /// @brief 2 つの PredictOptions インスタンスの値等価性を比較する。
        /// @details variance_kind を直接比較する。
        /// @param[in] other 比較対象の PredictOptions インスタンス。
        /// @return オプションが一致すれば true。
        [[nodiscard]] constexpr bool operator==(const PredictOptions& other) const noexcept = default;
    };

    /// @brief 元の目的変数スケールにおける予測平均および対角分散。
    /// @details m 個のクエリ入力に対する点ごとの予測呼び出しから返される。
    /// @tparam T 返される予測値のスカラー型（double または float）。
    template <typename T = double> struct Prediction
    {
        /// @brief 元の目的変数スケールにおける予測平均値。
        std::vector<T> mean;
        /// @brief 元の目的変数スケールにおける予測対角分散値。
        std::vector<T> variance;
        /// @brief 分散がノイズ分散を除外（Latent）するか含む（Observation）かを示す。
        VarianceKind variance_kind{VarianceKind::Observation};

        /// @brief 2 つの Prediction インスタンスの値等価性を比較する。
        /// @details mean、variance、および variance_kind を要素ごとに比較する。
        /// @param[in] other 比較対象の Prediction インスタンス。
        /// @return すべてのフィールドが等しければ true。
        [[nodiscard]] bool operator==(const Prediction& other) const noexcept = default;
    };

    /// @brief 元の目的変数スケールにおける予測平均および完全な列優先クエリ間共分散行列。
    /// @details m 個のクエリ入力に対する同時事後共分散予測呼び出しから返される。
    /// @tparam T 返される予測値のスカラー型（double または float）。
    template <typename T = double> struct PredictiveCovariance
    {
        /// @brief 長さ n_points の予測平均値。
        std::vector<T> mean;
        /// @brief col * n_points + row として格納された列優先の m x m 事後共分散行列。
        std::vector<T> covariance;
        /// @brief クエリ点数 m。
        std::size_t n_points{0};
        /// @brief 共分散がノイズ分散を除外（Latent）するか含む（Observation）かを示す。
        VarianceKind variance_kind{VarianceKind::Observation};

        /// @brief 2 つの PredictiveCovariance インスタンスの値等価性を比較する。
        /// @details mean、covariance、n_points、および variance_kind を比較する。
        /// @param[in] other 比較対象の PredictiveCovariance インスタンス。
        /// @return すべてのフィールドが等しければ true。
        [[nodiscard]] bool operator==(const PredictiveCovariance& other) const noexcept = default;
    };

    /// @brief 通常下三角 Rectangular Full Packed のスカラー要素数 n * (n + 1) / 2 を返す。
    /// @details 偶数の因数を先に 2 で割ることで、有効な小さい次数での中間乗算オーバーフローを回避する。
    /// @param[in] n 正方行列の次数。
    /// @return フラットなスカラー要素数 n * (n + 1) / 2。
    [[nodiscard]] constexpr std::size_t rfp_size(std::size_t n) noexcept
    {
        return ((n % 2U) == 0U) ? ((n / 2U) * (n + 1U)) : (n * ((n / 2U) + 1U));
    }

    /// @brief 行列および RFP ビュー用の内部実装ヘルパ。
    namespace detail
    {

        /// @brief row >= col を満たす (row, col) の通常下三角 RFP フラットインデックス（TRANSR='N', UPLO='L'）を計算する。
        /// @param[in] n 正方行列の次数（n >= 1）。
        /// @param[in] row [col, n) の範囲にある 0 始まりの行インデックス。
        /// @param[in] col [0, n) の範囲にある 0 始まりの列インデックス。
        /// @return 長さ n * (n + 1) / 2 の連続 RFP バッファ内の 0 始まりオフセット。
        [[nodiscard]] constexpr std::size_t rfp_index(std::size_t n, std::size_t row, std::size_t col) noexcept
        {
            if ((n & 1U) != 0U)
            {
                const std::size_t n1 = (n + 1U) / 2U;
                if (col < n1)
                {
                    return (col * n) + row;
                }
                return ((row - n1 + 1U) * n) + (col - n1);
            }
            const std::size_t k = n / 2U;
            const std::size_t lda = n + 1U;
            if (col < k)
            {
                return (col * lda) + row + 1U;
            }
            return ((row - k) * lda) + (col - k);
        }

        /// @brief span_size 要素の連続バッファが厳密に rows x cols 行列を保持しているか検査する。
        /// @details EmptyInput チェック（span_size、rows、または cols が 0）、
        /// SizeOverflow チェック（rows * cols が std::size_t をオーバーフロー）、および LengthMismatch チェック
        /// （span_size != rows * cols）をこの順に適用する。空バッファはポインタが非 null であっても読み取り可能な
        /// 要素を指さない可能性があるため拒否される。
        /// @param[in] span_size 指定されたバッファの要素数。
        /// @param[in] rows 宣言された行列の行数。
        /// @param[in] cols 宣言された行列の列数。
        /// @return 形状が有効なら空の expected、そうでなければ最初に違反した GprError。
        /// @retval GprErrorCode::EmptyInput span_size == 0、rows == 0、または cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow rows * cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch span_size != rows * cols の場合。
        [[nodiscard]] std::expected<void, GprError> check_matrix_span_shape(
            std::size_t span_size, std::size_t rows, std::size_t cols
        );

        /// @brief span_size 要素の連続バッファが厳密に次数 n の通常下三角 RFP 配列を保持しているか
        /// 検査する。
        /// EmptyInput（span_size == 0 または order == 0）、SizeOverflow（rfp_size(order) がオーバーフロー）、および
        /// LengthMismatch（span_size != order * (order + 1) / 2）を順に強制する。
        /// @param[in] span_size 指定されたバッファの要素数。
        /// @param[in] order 論理的な正方行列の次数 n。
        /// @return RFP 形状が有効なら空の expected、そうでなければ最初に違反した GprError。
        /// @retval GprErrorCode::EmptyInput span_size == 0 または order == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow order * (order + 1) / 2 が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch span_size != order * (order + 1) / 2 の場合。
        [[nodiscard]] std::expected<void, GprError> check_rfp_span_shape(std::size_t span_size, std::size_t order);

    }  // namespace detail

    /// @brief 列優先行列バッファに対する非所有の読み取り専用ビュー。
    /// @details サードパーティ行列型を公開 API に露出させることなく、オフセット col * col_stride_ + row で
    /// 要素 (row, col) にアクセスする。
    /// @tparam T 行列要素のスカラー型。
    template <typename T> class MatrixRef
    {
    public:
        /// @brief 空の行列ビューを構築する。
        /// @details data_ を nullptr に、すべての次元およびストライドを 0 に設定する。
        constexpr MatrixRef() noexcept = default;

        /// @brief 生ポインタ、次元、および列ストライドから列優先ビューを構築する。
        /// @details col_stride >= rows のとき、密にパッキングされていないストライド付き部分行列ビューを許可する。
        /// @param[in] data 列優先レイアウトにおける要素 (0, 0) へのポインタ。
        /// @param[in] rows 行列の行数。
        /// @param[in] cols 行列の列数。
        /// @param[in] col_stride 連続する列間の要素単位の距離。
        /// @pre rows と cols が非ゼロのとき、data は少なくとも (cols - 1) * col_stride + rows 個の読み取り可能要素を
        /// 指していること。本コンストラクタはこれを検査しないため、スパン上の検証済みビュー構築には from_span() を使用すること。
        constexpr MatrixRef(const T* data, std::size_t rows, std::size_t cols, std::size_t col_stride) noexcept :
            data_(data),
            rows_(rows),
            cols_(cols),
            col_stride_(col_stride)
        {
        }

        /// @brief col_stride == rows となる密な列優先ビューを構築する。
        /// @details col_stride == rows としてストライド付きコンストラクタに委譲する。
        /// @param[in] data 密にパッキングされた列優先バッファへのポインタ。
        /// @param[in] rows 行列の行数。
        /// @param[in] cols 行列の列数。
        /// @pre data は少なくとも rows * cols 個の読み取り可能要素を指していること。本コンストラクタはこれを検査しないため、
        /// スパン上の検証済みビュー構築には from_span() を使用すること。
        constexpr MatrixRef(const T* data, std::size_t rows, std::size_t cols) noexcept :
            MatrixRef(data, rows, cols, rows)
        {
        }

        /// @brief 長さを検証したうえでスパン上の密な列優先ビューを構築する。
        /// @details data、rows、cols が空でないこと、rows * cols がオーバーフローしないこと、
        /// data.size() が rows * cols と等しいことをこの順に検査する。3 つすべてが成立した後でのみ
        /// col_stride == rows として data.data() を束縛するため、data の末尾を越えてアクセスすることはない。
        /// @param[in] data 列優先行列を裏付ける連続スパン。
        /// @param[in] rows 行列の行数。
        /// @param[in] cols 行列の列数。
        /// @return data 上のビュー。形状条件違反時は最初に違反した条件を示す GprError。
        /// @retval GprErrorCode::EmptyInput data が空、rows == 0、または cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow rows * cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data.size() != rows * cols の場合。
        /// @note 成功時にメモリ確保を行わない。
        /// @see MatrixMut::from_span()
        [[nodiscard]] static std::expected<MatrixRef, GprError> from_span(
            std::span<const T> data, std::size_t rows, std::size_t cols
        )
        {
            // ビューがスパン末尾を越えないよう、ポインタを束縛する前に形状を検証する。
            if (auto ok = detail::check_matrix_span_shape(data.size(), rows, cols); !ok.has_value())
            {
                return std::unexpected(std::move(ok).error());
            }
            return MatrixRef(data.data(), rows, cols, rows);
        }

        /// @brief 要素 (0, 0) へのベースポインタを返す。
        /// @details デフォルト構築された空ビューでは nullptr になり得る。
        /// @return 基礎となる行列バッファ先頭への const ポインタ。
        [[nodiscard]] constexpr const T* data() const noexcept { return data_; }

        /// @brief 行数を返す。
        /// @details 行インデックスは 0 .. rows() - 1 の範囲を取る。
        /// @return 行列の行数。
        [[nodiscard]] constexpr std::size_t rows() const noexcept { return rows_; }

        /// @brief 列数を返す。
        /// @details 列インデックスは 0 .. cols() - 1 の範囲を取る。
        /// @return 行列の列数。
        [[nodiscard]] constexpr std::size_t cols() const noexcept { return cols_; }

        /// @brief 隣接する列間の要素単位の距離を返す。
        /// @details 密にパッキングされている場合は rows() と等しい。
        /// @return 要素単位の先頭次元列ストライド。
        [[nodiscard]] constexpr std::size_t col_stride() const noexcept { return col_stride_; }

        /// @brief 行数または列数が 0 の場合に true を返す。
        /// @details このビューがどの要素も参照しないことを示す。
        /// @return rows_ == 0 || cols_ == 0 の場合に限り true。
        [[nodiscard]] constexpr bool is_empty() const noexcept { return rows_ == 0 || cols_ == 0; }

        /// @brief 行列が正方（rows == cols）である場合に true を返す。
        /// @details 0 x 0 ビューも正方とみなされる点に注意。
        /// @return rows_ == cols_ の場合に限り true。
        [[nodiscard]] constexpr bool is_square() const noexcept { return rows_ == cols_; }

        /// @brief ストライドパディングなしで列が密にパッキングされている場合に true を返す。
        /// @details col_stride_ == rows_ と等価である。
        /// @return 列間パディングが存在しない場合に限り true。
        [[nodiscard]] constexpr bool is_contiguous() const noexcept { return col_stride_ == rows_; }

        /// @brief 列優先アドレッシングを用いて要素 (row, col) への const 参照を返す。
        /// @details 呼び出し元は row < rows() かつ col < cols() を保証する必要がある。
        /// @param[in] row 0 始まりの行インデックス。
        /// @param[in] col 0 始まりの列インデックス。
        /// @return 要素 (row, col) への const 参照。
        [[nodiscard]] constexpr const T& operator()(std::size_t row, std::size_t col) const noexcept
        {
            // 列優先インデックスは 1 列ごとに col_stride_、1 行ごとに 1 進む。
            return data_[col * col_stride_ + row];
        }

        /// @brief 列 col_idx に対する連続な読み取り専用スパンを返す。
        /// @details ビューが null／空であるか col_idx >= cols() の場合は空スパンを返す。
        /// @param[in] col_idx 0 始まりの列インデックス。
        /// @return 列 col_idx の長さ rows() の連続スパン。無効な場合は空スパン。
        [[nodiscard]] constexpr std::span<const T> col(std::size_t col_idx) const noexcept
        {
            // null バッファポインタ、行数 0、または範囲外の列インデックスを防ぐ。
            if (data_ == nullptr || rows_ == 0 || col_idx >= cols_)
            {
                return {};
            }
            return {data_ + col_idx * col_stride_, rows_};
        }

    private:
        /// @brief 基礎となる列優先バッファ内の要素 (0, 0) へのポインタ。
        const T* data_{nullptr};
        /// @brief 行列の行数。
        std::size_t rows_{0};
        /// @brief 行列の列数。
        std::size_t cols_{0};
        /// @brief 連続する列の先頭間の要素ストライド。
        std::size_t col_stride_{0};
    };

    /// @brief 列優先行列バッファに対する非所有の変更可能ビュー。
    /// @details カスタムカーネル実装およびゼロアロケーションワークスペースバッファ向けに、
    /// 読み書き可能な列優先アクセスと MatrixRef<T> への暗黙変換を提供する。
    /// @tparam T 行列要素のスカラー型。
    template <typename T> class MatrixMut
    {
    public:
        /// @brief 空の変更可能行列ビューを構築する。
        /// @details data_ を nullptr に、すべての次元およびストライドを 0 に設定する。
        constexpr MatrixMut() noexcept = default;

        /// @brief 生ポインタ、次元、および列ストライドから変更可能な列優先ビューを構築する。
        /// @details col_stride >= rows となるストライド付き部分行列への書き込み先をサポートする。
        /// @param[in] data 列優先レイアウトにおける要素 (0, 0) への変更可能ポインタ。
        /// @param[in] rows 行列の行数。
        /// @param[in] cols 行列の列数。
        /// @param[in] col_stride 連続する列間の要素単位の距離。
        /// @pre rows と cols が非ゼロのとき、data は少なくとも (cols - 1) * col_stride + rows 個の書き込み可能要素を
        /// 指していること。本コンストラクタはこれを検査しないため、スパン上の検証済みビュー構築には from_span() を使用すること。
        constexpr MatrixMut(T* data, std::size_t rows, std::size_t cols, std::size_t col_stride) noexcept :
            data_(data),
            rows_(rows),
            cols_(cols),
            col_stride_(col_stride)
        {
        }

        /// @brief col_stride == rows となる密な変更可能列優先ビューを構築する。
        /// @details col_stride == rows としてストライド付きコンストラクタに委譲する。
        /// @param[in] data 密にパッキングされた列優先バッファへの変更可能ポインタ。
        /// @param[in] rows 行列の行数。
        /// @param[in] cols 行列の列数。
        /// @pre data は少なくとも rows * cols 個の書き込み可能要素を指していること。本コンストラクタはこれを検査しないため、
        /// スパン上の検証済みビュー構築には from_span() を使用すること。
        constexpr MatrixMut(T* data, std::size_t rows, std::size_t cols) noexcept : MatrixMut(data, rows, cols, rows) {}

        /// @brief 長さを検証したうえでスパン上の密な変更可能列優先ビューを構築する。
        /// @details data、rows、cols が空でないこと、rows * cols がオーバーフローしないこと、
        /// data.size() が rows * cols と等しいことをこの順に検査する。3 つすべてが成立した後でのみ
        /// col_stride == rows として data.data() を束縛するため、data の末尾を越えてアクセスすることはない。
        /// @param[in] data 列優先行列を裏付ける連続変更可能スパン。
        /// @param[in] rows 行列の行数。
        /// @param[in] cols 行列の列数。
        /// @return data 上の変更可能ビュー。形状条件違反時は最初に違反した条件を示す GprError。
        /// @retval GprErrorCode::EmptyInput data が空、rows == 0、または cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow rows * cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data.size() != rows * cols の場合。
        /// @note 成功時にメモリ確保を行わない。
        /// @see MatrixRef::from_span()
        [[nodiscard]] static std::expected<MatrixMut, GprError> from_span(
            std::span<T> data, std::size_t rows, std::size_t cols
        )
        {
            // ビューがスパン末尾を越えないよう、ポインタを束縛する前に形状を検証する。
            if (auto ok = detail::check_matrix_span_shape(data.size(), rows, cols); !ok.has_value())
            {
                return std::unexpected(std::move(ok).error());
            }
            return MatrixMut(data.data(), rows, cols, rows);
        }

        /// @brief 要素 (0, 0) への変更可能ベースポインタを返す。
        /// @details デフォルト構築された空ビューでは nullptr になり得る。
        /// @return 基礎となる行列バッファ先頭への変更可能ポインタ。
        [[nodiscard]] constexpr T* data() const noexcept { return data_; }

        /// @brief 行数を返す。
        /// @details 行インデックスは 0 .. rows() - 1 の範囲を取る。
        /// @return 行列の行数。
        [[nodiscard]] constexpr std::size_t rows() const noexcept { return rows_; }

        /// @brief 列数を返す。
        /// @details 列インデックスは 0 .. cols() - 1 の範囲を取る。
        /// @return 行列の列数。
        [[nodiscard]] constexpr std::size_t cols() const noexcept { return cols_; }

        /// @brief 隣接する列間の要素単位の距離を返す。
        /// @details 密にパッキングされている場合は rows() と等しい。
        /// @return 要素単位の先頭次元列ストライド。
        [[nodiscard]] constexpr std::size_t col_stride() const noexcept { return col_stride_; }

        /// @brief 行数または列数が 0 の場合に true を返す。
        /// @details このビューがどの要素も参照しないことを示す。
        /// @return rows_ == 0 || cols_ == 0 の場合に限り true。
        [[nodiscard]] constexpr bool is_empty() const noexcept { return rows_ == 0 || cols_ == 0; }

        /// @brief 行列が正方（rows == cols）である場合に true を返す。
        /// @details 0 x 0 ビューも正方とみなされる点に注意。
        /// @return rows_ == cols_ の場合に限り true。
        [[nodiscard]] constexpr bool is_square() const noexcept { return rows_ == cols_; }

        /// @brief ストライドパディングなしで列が密にパッキングされている場合に true を返す。
        /// @details col_stride_ == rows_ と等価である。
        /// @return 列間パディングが存在しない場合に限り true。
        [[nodiscard]] constexpr bool is_contiguous() const noexcept { return col_stride_ == rows_; }

        /// @brief 列優先アドレッシングを用いて要素 (row, col) への変更可能参照を返す。
        /// @details 呼び出し元は row < rows() かつ col < cols() を保証する必要がある。
        /// @param[in] row 0 始まりの行インデックス。
        /// @param[in] col 0 始まりの列インデックス。
        /// @return 要素 (row, col) への変更可能参照。
        [[nodiscard]] constexpr T& operator()(std::size_t row, std::size_t col) const noexcept
        {
            // 列優先インデックスは 1 列ごとに col_stride_、1 行ごとに 1 進む。
            return data_[col * col_stride_ + row];
        }

        /// @brief 列 col_idx に対する連続な変更可能スパンを返す。
        /// @details ビューが null／空であるか col_idx >= cols() の場合は空スパンを返す。
        /// @param[in] col_idx 0 始まりの列インデックス。
        /// @return 列 col_idx の長さ rows() の連続変更可能スパン。無効な場合は空スパン。
        [[nodiscard]] constexpr std::span<T> col(std::size_t col_idx) const noexcept
        {
            // null バッファポインタ、行数 0、または範囲外の列インデックスを防ぐ。
            if (data_ == nullptr || rows_ == 0 || col_idx >= cols_)
            {
                return {};
            }
            return {data_ + col_idx * col_stride_, rows_};
        }

        /// @brief 同一の行列領域を参照する読み取り専用ビューを返す。
        /// @details データポインタ、次元、および列ストライドを保持する。
        /// @return 同一バッファ上の MatrixRef<T>。
        [[nodiscard]] constexpr MatrixRef<T> as_ref() const noexcept { return {data_, rows_, cols_, col_stride_}; }

        /// @brief 変更可能ビューを読み取り専用ビューへ暗黙変換する。
        /// @details MatrixMut<T> が MatrixRef<T> 引数へシームレスに束縛できるよう as_ref() へ委譲する。
        /// @return 同一バッファを参照する MatrixRef<T>。
        // NOLINTNEXTLINE(google-explicit-constructor)
        [[nodiscard]] constexpr operator MatrixRef<T>() const noexcept { return as_ref(); }

    private:
        /// @brief 基礎となる列優先バッファ内の要素 (0, 0) への変更可能ポインタ。
        T* data_{nullptr};
        /// @brief 行列の行数。
        std::size_t rows_{0};
        /// @brief 行列の列数。
        std::size_t cols_{0};
        /// @brief 連続する列の先頭間の要素ストライド。
        std::size_t col_stride_{0};
    };

    /// @brief 通常下三角 RFP レイアウトの対称または下三角行列に対する非所有の読み取り専用ビュー。
    /// @details BLAS/LAPACK 通常下三角 Rectangular Full Packed（`TRANSR='N'`, `UPLO='L'`）順の
    /// `n * (n + 1) / 2` バッファ内で下三角（`row >= col`）にアクセスする。
    /// @tparam T 行列要素のスカラー型。
    template <typename T> class RfpRef
    {
    public:
        /// @brief ビューが参照するスカラー要素型。
        using value_type = T;

        /// @brief 空の RFP ビューを構築する。
        /// @details data_ を nullptr に、order_ を 0 に設定する。
        constexpr RfpRef() noexcept = default;

        /// @brief 生ポインタと行列次数から読み取り専用 RFP ビューを構築する。
        /// @param[in] data 長さ `rfp_size(order)` 以上の通常下三角 RFP バッファへのポインタ。
        /// @param[in] order 論理的な正方行列の次数 `n`。
        /// @pre `order > 0` のとき、data は少なくとも `rfp_size(order)` 個の読み取り可能要素を指していること。
        constexpr RfpRef(const T* data, std::size_t order) noexcept : data_(data), order_(order) {}

        /// @brief `order` に対して長さを検証したうえでスパン上の読み取り専用 RFP ビューを構築する。
        /// @param[in] data `rfp_size(order)` 個の通常下三角 RFP スカラーを保持する連続スパン。
        /// @param[in] order 論理的な正方行列の次数 `n`。
        /// @return data 上の読み取り専用 RfpRef<T>。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput data が空または order == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow order * (order + 1) / 2 が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data.size() != order * (order + 1) / 2 の場合。
        [[nodiscard]] static std::expected<RfpRef, GprError> from_span(std::span<const T> data, std::size_t order)
        {
            if (auto ok = detail::check_rfp_span_shape(data.size(), order); !ok.has_value())
            {
                return std::unexpected(std::move(ok).error());
            }
            return RfpRef(data.data(), order);
        }

        /// @brief RFP ストレージへのベースポインタを返す。
        /// @return RFP バッファの要素 0 への const ポインタ。空の場合は nullptr。
        [[nodiscard]] constexpr const T* data() const noexcept { return data_; }

        /// @brief 論理的な正方行列の次数 `n` を返す。
        /// @return 正方行列次数 `n`。
        [[nodiscard]] constexpr std::size_t order() const noexcept { return order_; }

        /// @brief パックド RFP スカラー要素数 `n * (n + 1) / 2` を返す。
        /// @return このビューが参照する総要素数。
        [[nodiscard]] constexpr std::size_t size() const noexcept { return rfp_size(order_); }

        /// @brief 次数が 0 またはデータポインタが null の場合に true を返す。
        /// @return このビューがどの要素も参照しない場合に限り true。
        [[nodiscard]] constexpr bool is_empty() const noexcept { return order_ == 0U || data_ == nullptr; }

        /// @brief すべての `rfp_size(order())` 個の RFP 要素を覆う連続な読み取り専用スパンを返す。
        /// @return 基礎となる RFP ストレージ上の連続スパン。is_empty() が true なら空スパン。
        [[nodiscard]] constexpr std::span<const T> as_span() const noexcept
        {
            if (is_empty())
            {
                return {};
            }
            return {data_, size()};
        }

        /// @brief `row >= col && row < order()` を満たす下三角要素 `(row, col)` を読み取る。
        /// @param[in] row `row >= col` を満たす 0 始まりの行インデックス。
        /// @param[in] col `col < order()` を満たす 0 始まりの列インデックス。
        /// @return `(row, col)` に格納されたスカラー要素。
        [[nodiscard]] constexpr T operator()(std::size_t row, std::size_t col) const noexcept
        {
            return data_[detail::rfp_index(order_, row, col)];
        }

        /// @brief どちらの三角領域からも対称要素 `(row, col)`（`row, col < order()`）を読み取る。
        /// @param[in] row 0 始まりの行インデックス。
        /// @param[in] col 0 始まりの列インデックス。
        /// @return `(*this)(max(row, col), min(row, col))` に等しい対称要素。
        [[nodiscard]] constexpr T at_symmetric(std::size_t row, std::size_t col) const noexcept
        {
            return (row >= col) ? (*this)(row, col) : (*this)(col, row);
        }

        /// @brief この RFP ビューを密な正方 MatrixMut<T> の下三角へ展開し、狭義上三角要素を
        /// 0 で埋める。
        /// @param[out] dst 次数 `order()` の書き込み先列優先正方行列ビュー。
        /// @return 成功時は空の expected、ビューが空または形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput `*this` または `dst` が空あるいは null の場合。
        /// @retval GprErrorCode::LengthMismatch `dst` が非正方または `dst.rows() != order()` の場合。
        [[nodiscard]] std::expected<void, GprError> unpack_lower(MatrixMut<T> dst) const
        {
            if (is_empty() || dst.is_empty() || dst.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (!dst.is_square() || dst.rows() != order_)
            {
                return std::unexpected(
                    GprError::length_mismatch("rfp_unpack_lower: destination matrix must be square of matching order")
                );
            }
            const std::size_t n = order_;
            const bool is_odd = (n & 1U) != 0U;
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t lda = is_odd ? n : (n + 1U);
            const T* const a11 = is_odd ? data_ : (data_ + 1U);
            const T* const t22 = is_odd ? (data_ + n) : data_;
            for (std::size_t col = 0U; col < n1; ++col)
            {
                T* const dst_col = dst.data() + (col * dst.col_stride());
                std::fill_n(dst_col, col, T{0});
                std::copy_n(a11 + (col * lda) + col, n - col, dst_col + col);
            }
            for (std::size_t col = n1; col < n; ++col)
            {
                const std::size_t tc = col - n1;
                T* const dst_col = dst.data() + (col * dst.col_stride());
                std::fill_n(dst_col, col, T{0});
                for (std::size_t row = col; row < n; ++row)
                {
                    dst_col[row] = t22[((row - n1) * lda) + tc];
                }
            }
            return {};
        }

    private:
        /// @brief RFP スカラーストレージへの非所有ポインタ。
        const T* data_{nullptr};
        /// @brief 論理的な正方行列の次数 `n`。
        std::size_t order_{0U};
    };

    /// @brief 通常下三角 RFP レイアウトの対称または下三角行列に対する非所有の変更可能ビュー。
    /// @details 下三角（`row >= col`）への読み書きアクセス、ゼロコピースパンアクセス、および
    /// RfpRef<T> への暗黙変換を提供する。
    /// @tparam T 行列要素のスカラー型。
    template <typename T> class RfpMut
    {
    public:
        /// @brief ビューが参照するスカラー要素型。
        using value_type = T;

        /// @brief 空の変更可能 RFP ビューを構築する。
        /// @details data_ を nullptr に、order_ を 0 に設定する。
        constexpr RfpMut() noexcept = default;

        /// @brief 生ポインタと行列次数から変更可能 RFP ビューを構築する。
        /// @param[in] data 長さ `rfp_size(order)` 以上の通常下三角 RFP バッファへの変更可能ポインタ。
        /// @param[in] order 論理的な正方行列の次数 `n`。
        /// @pre `order > 0` のとき、data は少なくとも `rfp_size(order)` 個の書き込み可能要素を指していること。
        constexpr RfpMut(T* data, std::size_t order) noexcept : data_(data), order_(order) {}

        /// @brief `order` に対して長さを検証したうえでスパン上の変更可能 RFP ビューを構築する。
        /// @param[in] data `rfp_size(order)` 個の通常下三角 RFP スカラーを保持する連続変更可能スパン。
        /// @param[in] order 論理的な正方行列の次数 `n`。
        /// @return data 上の変更可能 RfpMut<T>。空・オーバーフロー・形状不一致時は GprError。
        /// @retval GprErrorCode::EmptyInput data が空または order == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow order * (order + 1) / 2 が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data.size() != order * (order + 1) / 2 の場合。
        [[nodiscard]] static std::expected<RfpMut, GprError> from_span(std::span<T> data, std::size_t order)
        {
            if (auto ok = detail::check_rfp_span_shape(data.size(), order); !ok.has_value())
            {
                return std::unexpected(std::move(ok).error());
            }
            return RfpMut(data.data(), order);
        }

        /// @brief RFP ストレージへの変更可能ベースポインタを返す。
        /// @return RFP バッファの要素 0 への変更可能ポインタ。空の場合は nullptr。
        [[nodiscard]] constexpr T* data() const noexcept { return data_; }

        /// @brief 論理的な正方行列の次数 `n` を返す。
        /// @return 正方行列次数 `n`。
        [[nodiscard]] constexpr std::size_t order() const noexcept { return order_; }

        /// @brief パックド RFP スカラー要素数 `n * (n + 1) / 2` を返す。
        /// @return このビューが参照する総要素数。
        [[nodiscard]] constexpr std::size_t size() const noexcept { return rfp_size(order_); }

        /// @brief 次数が 0 またはデータポインタが null の場合に true を返す。
        /// @return このビューがどの要素も参照しない場合に限り true。
        [[nodiscard]] constexpr bool is_empty() const noexcept { return order_ == 0U || data_ == nullptr; }

        /// @brief すべての `rfp_size(order())` 個の RFP 要素を覆う連続な変更可能スパンを返す。
        /// @return 基礎となる RFP ストレージ上の連続変更可能スパン。is_empty() が true なら空スパン。
        [[nodiscard]] constexpr std::span<T> as_span() const noexcept
        {
            if (is_empty())
            {
                return {};
            }
            return {data_, size()};
        }

        /// @brief 同一バッファを参照する読み取り専用 RfpRef<T> を返す。
        /// @return 読み取り専用 RfpRef<T>。
        [[nodiscard]] constexpr RfpRef<T> as_ref() const noexcept { return {data_, order_}; }

        /// @brief この変更可能ビューを読み取り専用 RfpRef<T> へ暗黙変換する。
        /// @return 同一バッファを参照する読み取り専用 RfpRef<T>。
        // NOLINTNEXTLINE(google-explicit-constructor)
        [[nodiscard]] constexpr operator RfpRef<T>() const noexcept { return as_ref(); }

        /// @brief `row >= col && row < order()` を満たす下三角要素 `(row, col)` を読み書きする。
        /// @param[in] row `row >= col` を満たす 0 始まりの行インデックス。
        /// @param[in] col `col < order()` を満たす 0 始まりの列インデックス。
        /// @return `(row, col)` に格納されたスカラーへの変更可能参照。
        [[nodiscard]] constexpr T& operator()(std::size_t row, std::size_t col) const noexcept
        {
            return data_[detail::rfp_index(order_, row, col)];
        }

        /// @brief どちらの三角領域からも対称要素 `(row, col)`（`row, col < order()`）を読み取る。
        /// @param[in] row 0 始まりの行インデックス。
        /// @param[in] col 0 始まりの列インデックス。
        /// @return `as_ref().at_symmetric(row, col)` に等しい対称要素。
        [[nodiscard]] constexpr T at_symmetric(std::size_t row, std::size_t col) const noexcept
        {
            return as_ref().at_symmetric(row, col);
        }

    private:
        /// @brief RFP スカラーストレージへの非所有変更可能ポインタ。
        T* data_{nullptr};
        /// @brief 論理的な正方行列の次数 `n`。
        std::size_t order_{0U};
    };

    /// @brief カーネル仕様、評価、および距離行列ユーティリティ。
}  // namespace cxxgpr
