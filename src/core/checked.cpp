// SPDX-License-Identifier: Apache-2.0
/// @file checked.cpp
/// @brief オーバーフロー安全な算術演算および厳密な入力検証ヘルパーの実装。
/// @details 検査付き符号なしサイズ演算、有限性チェック、および特徴量行列・目的変数・
/// クエリ入力に対する順序付き事前条件バリデータを実装する。

#include "cxxgpr/core/checked.hpp"

#include "cxxgpr/core/views.hpp"

#include <algorithm>
#include <cmath>
#include <expected>
#include <format>
#include <limits>

namespace cxxgpr
{

    namespace
    {

        /// @brief 浮動小数点スパン内の全要素が有限値であることを検証する。
        /// @details std::isfinite を使用するため、正規化数・ゼロ・非正規化数は通過し、NaN および +/-Inf は失敗となる。
        /// @tparam T 浮動小数点スカラー型 (float または double)。
        /// @param[in] values 検査対象の入力スパン。
        /// @return 全要素が有限であれば空の expected、そうでなければ GprError。
        /// @retval GprErrorCode::NonFiniteInput いずれかの要素が NaN または +/-Inf の場合。
        template <typename T> std::expected<void, GprError> require_finite_impl(std::span<const T> values) noexcept
        {
            // std::isfinite は非正規化数を許容し、NaN および +/-Inf を拒否する。
            const bool all_finite =
                std::all_of(values.begin(), values.end(), [](T value) noexcept { return std::isfinite(value); });
            if (!all_finite)
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return {};
        }

        /// @brief 行列の非空性、次元積のオーバーフロー、およびバッファ長を検証する。
        /// @details 値の検査を行う前に EmptyInput -> SizeOverflow -> LengthMismatch の順で検証する。
        /// @param[in] data_size 提供されたフラットバッファ長。
        /// @param[in] n_rows 行列の行数。
        /// @param[in] n_cols 行列の列数。
        /// @param[in] name 長さ不一致の診断メッセージに含める行列ラベル。
        /// @return 成功時は積 n_rows * n_cols、形状違反時は GprError。
        /// @retval GprErrorCode::EmptyInput n_rows == 0、n_cols == 0、または data_size == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data_size != n_rows * n_cols の場合。
        std::expected<std::size_t, GprError> validate_shape_header(
            std::size_t data_size, std::size_t n_rows, std::size_t n_cols, std::string_view name
        )
        {
            // 形状チェックを EmptyInput -> SizeOverflow -> LengthMismatch の順序で適用する。
            if (n_rows == 0 || n_cols == 0 || data_size == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            auto expected = checked_mul(n_rows, n_cols);
            if (!expected)
            {
                return expected;
            }
            if (data_size != *expected)
            {
                return std::unexpected(
                    GprError::length_mismatch(std::format("expected {} {} values, got {}", *expected, name, data_size))
                );
            }
            return *expected;
        }

    }  // namespace

    namespace detail
    {

        /// @brief span_size 要素の連続バッファが厳密に rows x cols 行列を格納しているか検証する。
        /// @details 共通の形状チェックに委譲し、MatrixRef::from_span() と MatrixMut::from_span() が
        /// validate_matrix() と同一の EmptyInput -> SizeOverflow -> LengthMismatch 順を適用するようにする。
        /// @param[in] span_size 提供されたバッファの要素数。
        /// @param[in] rows 宣言された行列の行数。
        /// @param[in] cols 宣言された行列の列数。
        /// @return 形状が有効な場合は空の expected、違反時は最初に検出された GprError。
        /// @retval GprErrorCode::EmptyInput span_size == 0、rows == 0、または cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow rows * cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch span_size != rows * cols の場合。
        std::expected<void, GprError> check_matrix_span_shape(std::size_t span_size, std::size_t rows, std::size_t cols)
        {
            if (auto len = validate_shape_header(span_size, rows, cols, "matrix"); !len.has_value())
            {
                return std::unexpected(std::move(len).error());
            }
            return {};
        }

        /// @brief 連続バッファが次数 n の normal 下三角 RFP 配列を格納しているか検証する。
        /// @details EmptyInput -> SizeOverflow -> LengthMismatch の順序で検証する。
        /// @param[in] span_size 提供されたバッファの要素数。
        /// @param[in] order 宣言された正方行列の次数。
        /// @return 形状が有効な場合は空の expected、違反時は GprError。
        /// @retval GprErrorCode::EmptyInput span_size == 0 または order == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow order * (order + 1) / 2 が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch span_size != order * (order + 1) / 2 の場合。
        std::expected<void, GprError> check_rfp_span_shape(std::size_t span_size, std::size_t order)
        {
            if (span_size == 0U || order == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
            auto expected = packed_len(order);
            if (!expected.has_value())
            {
                return std::unexpected(std::move(expected).error());
            }
            if (span_size != *expected)
            {
                return std::unexpected(
                    GprError::length_mismatch(std::format("expected {} rfp values, got {}", *expected, span_size))
                );
            }
            return {};
        }

    }  // namespace detail

    /// @brief 2 つの std::size_t 値を加算し、符号なしラップアラウンド時は SizeOverflow を返す。
    /// @details 加算前に a > max - b を判定することで、符号なしラップアラウンドの発生を防ぐ。
    /// @param[in] a 第 1 非負被加数。
    /// @param[in] b 第 2 非負加数。
    /// @return 和 a + b、オーバーフロー時は GprError。
    /// @retval GprErrorCode::SizeOverflow a + b が std::numeric_limits<std::size_t>::max() を超える場合。
    std::expected<std::size_t, GprError> checked_add(std::size_t a, std::size_t b) noexcept
    {
        // 符号なしラップアラウンドを防ぐため、a + b > SIZE_MAX を a > SIZE_MAX - b に変形して判定する。
        if (a > std::numeric_limits<std::size_t>::max() - b)
        {
            return std::unexpected(GprError::size_overflow());
        }
        return a + b;
    }

    /// @brief 2 つの std::size_t 値を乗算し、符号なしラップアラウンド時は SizeOverflow を返す。
    /// @details max を b で除算する前にゼロオペランドを短絡処理する。
    /// @param[in] a 第 1 非負因数。
    /// @param[in] b 第 2 非負因数。
    /// @return 積 a * b、オーバーフロー時は GprError。
    /// @retval GprErrorCode::SizeOverflow a * b が std::numeric_limits<std::size_t>::max() を超える場合。
    std::expected<std::size_t, GprError> checked_mul(std::size_t a, std::size_t b) noexcept
    {
        // a > SIZE_MAX / b を比較する前にゼロ除算を防ぐ。
        if (a == 0 || b == 0)
        {
            return std::size_t{0};
        }
        if (a > std::numeric_limits<std::size_t>::max() / b)
        {
            return std::unexpected(GprError::size_overflow());
        }
        return a * b;
    }

    /// @brief 非空の列優先次元に対して n_rows * n_cols を計算する。
    /// @details 乗算オーバーフローを検査する前に、ゼロ次元を EmptyInput として拒否する。
    /// @param[in] n_rows 行列の行数。
    /// @param[in] n_cols 行列の列数。
    /// @return 総要素数 n_rows * n_cols、または GprError。
    /// @retval GprErrorCode::EmptyInput n_rows == 0 または n_cols == 0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
    std::expected<std::size_t, GprError> column_major_len(std::size_t n_rows, std::size_t n_cols) noexcept
    {
        // 呼び出し側が非空バッファを前提にできるよう、乗算前にゼロ次元を拒否する。
        if (n_rows == 0 || n_cols == 0)
        {
            return std::unexpected(GprError::empty_input());
        }
        return checked_mul(n_rows, n_cols);
    }

    /// @brief 中間オーバーフローを起こさずに下三角パック長 n * (n + 1) / 2 を計算する。
    /// @details checked_mul() を呼ぶ前に、偶数の因数を 2 で除算する。
    /// @param[in] n 行列の次数。
    /// @return 下三角パック要素数、オーバーフロー時は GprError。
    /// @retval GprErrorCode::SizeOverflow n * (n + 1) / 2 が std::size_t をオーバーフローする場合。
    std::expected<std::size_t, GprError> packed_len(std::size_t n) noexcept
    {
        // n * (n + 1) が早期にオーバーフローしないよう、n が偶数の場合は先に 2 で割る。
        if ((n % 2U) == 0U)
        {
            return checked_mul(n / 2U, n + 1U);
        }
        // n == SIZE_MAX でのラップを避けるため、(n + 1) / 2 を n / 2 + 1 として計算する。
        return checked_mul(n, (n / 2U) + 1U);
    }

    /// @brief 非空の normal 下三角 RFP 要素数 n * (n + 1) / 2 を計算する。
    /// @details packed_len(n) を検査する前に n == 0 を EmptyInput として拒否する。
    /// @param[in] n 行列の次数 (>= 1 である必要がある)。
    /// @return パック RFP 要素数、次数がゼロまたはオーバーフロー時は GprError。
    /// @retval GprErrorCode::EmptyInput n == 0 の場合。
    /// @retval GprErrorCode::SizeOverflow n * (n + 1) / 2 が std::size_t をオーバーフローする場合。
    std::expected<std::size_t, GprError> checked_rfp_size(std::size_t n) noexcept
    {
        if (n == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        return packed_len(n);
    }

    /// @brief ゼロカウントを EmptyInput として拒否する。
    /// @details n != 0 の場合に成功を返す。
    /// @param[in] n 検証対象の要素数または次元数。
    /// @return 成功時は空の expected、n == 0 の場合は GprError。
    /// @retval GprErrorCode::EmptyInput n == 0 の場合。
    std::expected<void, GprError> require_nonempty(std::size_t n) noexcept
    {
        // 公開バリデータ全体でサイズゼロを空入力エラーとして扱う。
        if (n == 0)
        {
            return std::unexpected(GprError::empty_input());
        }
        return {};
    }

    namespace detail
    {

        /// @brief require_count で actual != expected の場合に LengthMismatch エラーを整形する。
        /// @details 検査対象項目・期待要素数・実際の要素数を含む診断文字列を生成する。
        /// @param[in] actual 観測された要素数。
        /// @param[in] expected 必要な要素数。
        /// @param[in] what 検査対象量を表す人間可読なラベル。
        /// @return エラーコード GprErrorCode::LengthMismatch を持つ GprError。
        GprError make_count_mismatch_error(std::size_t actual, std::size_t expected, std::string_view what)
        {
            return GprError::length_mismatch(std::format("expected {} {}, got {}", expected, what, actual));
        }

        /// @brief 次元に対する長さを検証した上で、生の列優先スパンを MatrixRef としてラップする。
        /// @details ポインタを束縛する前に EmptyInput -> SizeOverflow -> LengthMismatch の順で共通の形状チェックを適用し、
        /// スパン末尾を超えるビューが構築されないようにする。空スパンはポインタが非 null であっても
        /// 読み取り可能な要素を指していない可能性があるため拒否する。
        /// @param[in] data 連続した列優先行列データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @return リーディング次元 n_rows のビュー、または空・オーバーフロー・不一致形状に対する GprError。
        /// @retval GprErrorCode::EmptyInput data が空、n_rows == 0、または n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch data.size() != n_rows * n_cols の場合。
        std::expected<MatrixRef<double>, GprError> matrix_view_from_span(
            std::span<const double> data, std::size_t n_rows, std::size_t n_cols
        )
        {
            // ビューは data.size() == n_rows * n_cols が確定した後にのみ構築する。
            if (auto len = validate_shape_header(data.size(), n_rows, n_cols, "matrix"); !len.has_value())
            {
                return std::unexpected(std::move(len).error());
            }
            return MatrixRef<double>(data.data(), n_rows, n_cols, n_rows);
        }

        /// @brief 形状を検証した上で、生の単精度列優先スパンを MatrixRef<float> としてラップする。
        /// @param[in] data 連続した列優先 float 行列データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @return リーディング次元 n_rows のビュー、または空・オーバーフロー・不一致形状に対する GprError。
        std::expected<MatrixRef<float>, GprError> matrix_view_from_span(
            std::span<const float> data, std::size_t n_rows, std::size_t n_cols
        )
        {
            if (auto len = validate_shape_header(data.size(), n_rows, n_cols, "matrix"); !len.has_value())
            {
                return std::unexpected(std::move(len).error());
            }
            return MatrixRef<float>(data.data(), n_rows, n_cols, n_rows);
        }

        /// @brief 空の目的変数ベクトルを先に拒否した上で、生の列優先学習スパンを MatrixRef としてラップする。
        /// @details 両引数にわたって EmptyInput が SizeOverflow や LengthMismatch より優先されるよう、
        /// x の形状チェックより先に y の空チェックを行い、その後 matrix_view_from_span() に委譲する。
        /// @param[in] x 連続した列優先の学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y 学習目的変数ベクトル。
        /// @return リーディング次元 n_rows のビュー、または空・オーバーフロー・不一致形状に対する GprError。
        /// @retval GprErrorCode::EmptyInput x または y が空、n_rows == 0、または n_cols == 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        std::expected<MatrixRef<double>, GprError> training_view_from_span(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        )
        {
            // 検証順序において、空の目的変数は x のあらゆるサイズエラーより優先される。
            if (y.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return matrix_view_from_span(x, n_rows, n_cols);
        }

        /// @brief 空の目的変数ベクトルを先に拒否した上で、double 目的変数を伴う生の float 学習スパンをラップする。
        /// @param[in] x 連続した列優先の float 学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y double 型の学習目的変数ベクトル。
        /// @return リーディング次元 n_rows のビュー、または空・オーバーフロー・不一致形状に対する GprError。
        std::expected<MatrixRef<float>, GprError> training_view_from_span(
            std::span<const float> x, std::size_t n_rows, std::size_t n_cols, std::span<const double> y
        )
        {
            if (y.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return matrix_view_from_span(x, n_rows, n_cols);
        }

        /// @brief 空の目的変数ベクトルを先に拒否した上で、float 目的変数を伴う生の double 学習スパンをラップする。
        /// @param[in] x 連続した列優先の double 学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y float 型の学習目的変数ベクトル。
        /// @return リーディング次元 n_rows のビュー、または空・オーバーフロー・不一致形状に対する GprError。
        std::expected<MatrixRef<double>, GprError> training_view_from_span(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        )
        {
            if (y.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return matrix_view_from_span(x, n_rows, n_cols);
        }

        /// @brief 空の目的変数ベクトルを先に拒否した上で、float 目的変数を伴う生の float 学習スパンをラップする。
        /// @param[in] x 連続した列優先の float 学習特徴量データ。
        /// @param[in] n_rows 宣言された行数。
        /// @param[in] n_cols 宣言された列数。
        /// @param[in] y float 型の学習目的変数ベクトル。
        /// @return リーディング次元 n_rows のビュー、または空・オーバーフロー・不一致形状に対する GprError。
        std::expected<MatrixRef<float>, GprError> training_view_from_span(
            std::span<const float> x, std::size_t n_rows, std::size_t n_cols, std::span<const float> y
        )
        {
            if (y.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return matrix_view_from_span(x, n_rows, n_cols);
        }

    }  // namespace detail

    /// @brief double スパン内の NaN または Inf 要素を NonFiniteInput で拒否する。
    /// @details require_finite_impl<double>() に委譲する。
    /// @param[in] values 検査対象の倍精度スカラーのスパン。
    /// @return 全要素が有限であれば空の expected、そうでなければ GprError。
    /// @retval GprErrorCode::NonFiniteInput いずれかの要素が NaN または +/-Inf の場合。
    std::expected<void, GprError> require_finite(std::span<const double> values) noexcept
    {
        return require_finite_impl(values);
    }

    /// @brief float スパン内の NaN または Inf 要素を NonFiniteInput で拒否する。
    /// @details require_finite_impl<float>() に委譲する。
    /// @param[in] values 検査対象の単精度スカラーのスパン。
    /// @return 全要素が有限であれば空の expected、そうでなければ GprError。
    /// @retval GprErrorCode::NonFiniteInput いずれかの要素が NaN または +/-Inf の場合。
    std::expected<void, GprError> require_finite(std::span<const float> values) noexcept
    {
        return require_finite_impl(values);
    }

    /// @brief n_rows x n_cols に一致する非空かつ有限な列優先行列スパンを検証する。
    /// @details 最初に形状ヘッダの事前条件を検証し、その後 x の有限性を検査する。
    /// @param[in] x フラットな列優先行列バッファ。
    /// @param[in] n_rows 行列の行数。
    /// @param[in] n_cols 行列の列数。
    /// @param[in] name 長さ不一致の診断メッセージに含める行列ラベル。
    /// @return 有効な場合は空の expected、違反時は最初に違反した事前条件を表す GprError。
    /// @retval GprErrorCode::EmptyInput n_rows == 0、n_cols == 0、または x が空の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または +/-Inf の場合。
    std::expected<void, GprError> validate_matrix(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::string_view name
    )
    {
        // 要素を走査する前に、非空性・次元オーバーフロー・スパン長を検証する。
        auto len = validate_shape_header(x.size(), n_rows, n_cols, name);
        if (!len)
        {
            return std::unexpected(std::move(len.error()));
        }
        return require_finite(x);
    }

    /// @brief 厳密なエラー優先順位に従って学習入力 (X, y) を検証する。
    /// @details グラム行列の n_rows * n_rows オーバーフローチェックを含め、
    /// EmptyInput -> SizeOverflow -> LengthMismatch -> DimensionMismatch -> NonFiniteInput -> InsufficientData の順で検証する。
    /// @param[in] x 形状 n_rows x n_cols のフラットな列優先特徴量行列バッファ。
    /// @param[in] n_rows 学習サンプル数。
    /// @param[in] n_cols 入力特徴量の次元数。
    /// @param[in] y 長さ n_rows の目的変数ベクトルスパン。
    /// @param[in] expected_d カーネル互換性のために要求されるオプションの特徴量次元。
    /// @param[in] min_points 最小限必要な学習点数。
    /// @return 全事前条件を満たす場合は空の expected、そうでなければ最優先の GprError。
    /// @retval GprErrorCode::EmptyInput n_rows == 0、n_cols == 0、x が空、または y が空の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols または n_rows * n_rows が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols または y.size() != n_rows の場合。
    /// @retval GprErrorCode::DimensionMismatch expected_d が指定されており n_cols != *expected_d の場合。
    /// @retval GprErrorCode::NonFiniteInput x または y に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::InsufficientData n_rows < min_points の場合。
    std::expected<void, GprError> validate_training(
        std::span<const double> x,
        std::size_t n_rows,
        std::size_t n_cols,
        std::span<const double> y,
        std::optional<std::size_t> expected_d,
        std::size_t min_points
    )
    {
        // 厳密な検証の全順序を適用する:
        // EmptyInput -> SizeOverflow -> LengthMismatch -> DimensionMismatch -> NonFiniteInput ->
        // InsufficientData.
        if (n_rows == 0 || n_cols == 0 || x.empty() || y.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        // 特徴量行列サイズと n_rows x n_rows グラム行列容量の双方についてオーバーフローを検査する。
        auto expected_x = checked_mul(n_rows, n_cols);
        if (!expected_x)
        {
            return std::unexpected(expected_x.error());
        }
        if (auto gram_len = checked_mul(n_rows, n_rows); !gram_len)
        {
            return std::unexpected(gram_len.error());
        }
        // 次元チェックを行う前に、バッファ長が宣言された行列および目的変数の次元と一致することを検証する。
        if (x.size() != *expected_x)
        {
            return std::unexpected(
                GprError::length_mismatch(std::format("expected {} feature values, got {}", *expected_x, x.size()))
            );
        }
        if (y.size() != n_rows)
        {
            return std::unexpected(
                GprError::length_mismatch(std::format("expected {} targets, got {}", n_rows, y.size()))
            );
        }
        // すべての浮動小数点要素を走査する前に、特徴量次元数を検証する。
        if (expected_d.has_value() && n_cols != *expected_d)
        {
            return std::unexpected(GprError::dimension_mismatch(n_cols, *expected_d));
        }
        if (auto ok = require_finite(x); !ok)
        {
            return ok;
        }
        if (auto ok = require_finite(y); !ok)
        {
            return ok;
        }
        // 構造エラーおよび有限性エラーを優先させるため、最小サンプル数チェックは最後に行う。
        if (n_rows < min_points)
        {
            return std::unexpected(GprError::insufficient_data(n_rows, min_points));
        }
        return {};
    }

    /// @brief 距離のみによる学習向けに目的変数ベクトル y とサンプル数 n を検証する。
    /// @details 特徴量行列 X を要求せず、EmptyInput -> SizeOverflow (n * n) -> LengthMismatch -> NonFiniteInput ->
    /// InsufficientData の順で検証する。
    /// @param[in] n 提供された距離行列から示唆される学習サンプル数。
    /// @param[in] y 期待長 n の目的変数ベクトルスパン。
    /// @param[in] min_points 最小限必要な学習点数。
    /// @return 有効な場合は空の expected、そうでなければ最優先の GprError。
    /// @retval GprErrorCode::EmptyInput n == 0 または y が空の場合。
    /// @retval GprErrorCode::SizeOverflow n * n が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::LengthMismatch y.size() != n の場合。
    /// @retval GprErrorCode::NonFiniteInput y に NaN または +/-Inf が含まれる場合。
    /// @retval GprErrorCode::InsufficientData n < min_points の場合。
    std::expected<void, GprError> validate_distance_targets(
        std::size_t n, std::span<const double> y, std::size_t min_points
    )
    {
        // validate_training と同じ検証順序に従う:
        // EmptyInput -> SizeOverflow -> LengthMismatch -> NonFiniteInput -> InsufficientData.
        if (n == 0 || y.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto gram_len = checked_mul(n, n); !gram_len)
        {
            return std::unexpected(gram_len.error());
        }
        if (y.size() != n)
        {
            return std::unexpected(GprError::length_mismatch(std::format("expected {} targets, got {}", n, y.size())));
        }
        if (auto ok = require_finite(y); !ok)
        {
            return ok;
        }
        if (n < min_points)
        {
            return std::unexpected(GprError::insufficient_data(n, min_points));
        }
        return {};
    }

    /// @brief 期待される特徴量次元に対してクエリ入力 Xs を検証する。
    /// @details 列優先のクエリ特徴量に対し、EmptyInput -> SizeOverflow -> LengthMismatch -> DimensionMismatch ->
    /// NonFiniteInput の順で検証する。
    /// @param[in] xs 形状 n_rows x n_cols のフラットな列優先クエリ行列バッファ。
    /// @param[in] n_rows クエリ点数。
    /// @param[in] n_cols クエリ特徴量の列数。
    /// @param[in] expected_d 学習済みモデルが要求する特徴量次元。
    /// @return 有効な場合は空の expected、違反時は事前条件違反を表す GprError。
    /// @retval GprErrorCode::EmptyInput n_rows == 0、n_cols == 0、または xs が空の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::LengthMismatch xs.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != expected_d の場合。
    /// @retval GprErrorCode::NonFiniteInput xs のいずれかの要素が NaN または +/-Inf の場合。
    std::expected<void, GprError> validate_query(
        std::span<const double> xs, std::size_t n_rows, std::size_t n_cols, std::size_t expected_d
    )
    {
        // まず形状ヘッダ、次に列数、最後にクエリ座標の有限性を検査する。
        auto len = validate_shape_header(xs.size(), n_rows, n_cols, "query feature");
        if (!len)
        {
            return std::unexpected(std::move(len.error()));
        }
        if (n_cols != expected_d)
        {
            return std::unexpected(GprError::dimension_mismatch(n_cols, expected_d));
        }
        return require_finite(xs);
    }

}  // namespace cxxgpr
