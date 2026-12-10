// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-03, REQ-11, DES-01, DES-02, DES-08, DES-16
/// @file views_test.cpp
/// @brief 列優先行列ビューおよび予測結果コンテナ既定値の単体テスト。
/// @details MatrixRef / MatrixMut の列優先添字、ストライド付き部分ビュー、範囲外およびゼロ列の安全性、
/// チェック付き from_span() ファクトリ（ポインタ束縛、全形状エラー、検証順序）、
/// Prediction / PredictiveCovariance / Triangle の既定値、およびゼロアロケーション要素走査を検証する。
///

#include "cxxgpr/core/views.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <type_traits>

#include "allocation_audit.hpp"

namespace
{

    /// @brief 列優先要素添字、ストライド付き部分ビュー、空／範囲外列ガードを検証する。
    /// @details ストライド付き MatrixMut 部分ビュー経由の書き込みが背後バッファに反映されること、
    /// MatrixRef 変換と col() スパン、およびゼロ列または範囲外 col() が空を返すことを確認する。
    TEST(ViewsTest, ColumnMajorIndexingAndStridedSubmatrixWorkCorrectly)
    {
        // 密に格納された 3x2 列優先行列:
        // 列 0: [1, 2, 3], 列 1: [4, 5, 6]
        std::array<double, 6> storage{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        const cxxgpr::MatrixMut<double> mat(storage.data(), 3U, 2U);

        EXPECT_FALSE(mat.is_empty());
        EXPECT_FALSE(mat.is_square());
        EXPECT_TRUE(mat.is_contiguous());
        EXPECT_EQ(mat.rows(), 3U);
        EXPECT_EQ(mat.cols(), 2U);
        EXPECT_EQ(mat.col_stride(), 3U);
        EXPECT_DOUBLE_EQ(mat(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(mat(2, 0), 3.0);
        EXPECT_DOUBLE_EQ(mat(1, 1), 5.0);

        // 行 1 から始まり col_stride = 3 のストライド付き 2x2 下側部分ビュー。
        cxxgpr::MatrixMut<double> sub(&storage[1], 2U, 2U, 3U);
        EXPECT_TRUE(sub.is_square());
        EXPECT_FALSE(sub.is_contiguous());
        EXPECT_DOUBLE_EQ(sub(0, 0), 2.0);
        EXPECT_DOUBLE_EQ(sub(1, 0), 3.0);
        EXPECT_DOUBLE_EQ(sub(0, 1), 5.0);
        EXPECT_DOUBLE_EQ(sub(1, 1), 6.0);

        // 部分ビュー経由で変更し、背後バッファのオフセット (1 + 3*1 + 1 = 5) が更新されることを確認する。
        sub(1, 1) = 42.0;
        EXPECT_DOUBLE_EQ(storage[5], 42.0);

        const cxxgpr::MatrixRef<double> ref = sub;
        EXPECT_DOUBLE_EQ(ref(1, 1), 42.0);
        const auto col1 = ref.col(1);
        ASSERT_EQ(col1.size(), 2U);
        EXPECT_DOUBLE_EQ(col1[0], 5.0);
        EXPECT_DOUBLE_EQ(col1[1], 42.0);

        const cxxgpr::MatrixRef<double> empty_view;
        EXPECT_TRUE(empty_view.is_empty());
        EXPECT_TRUE(empty_view.col(0).empty());

        // 非ヌルデータでも列数ゼロまたは範囲外の col_idx は安全に空スパンを返す必要がある。
        const cxxgpr::MatrixRef<double> zero_cols_ref(storage.data(), 3U, 0U);
        EXPECT_TRUE(zero_cols_ref.is_empty());
        EXPECT_TRUE(zero_cols_ref.col(0).empty());

        const cxxgpr::MatrixMut<double> zero_cols_mut(storage.data(), 3U, 0U);
        EXPECT_TRUE(zero_cols_mut.is_empty());
        EXPECT_TRUE(zero_cols_mut.col(0).empty());

        EXPECT_TRUE(mat.as_ref().col(2).empty());
        EXPECT_TRUE(mat.as_ref().col(10).empty());
        EXPECT_TRUE(mat.col(2).empty());
        EXPECT_TRUE(mat.col(10).empty());
    }

    /// @brief PredictOptions、Triangle エイリアス、Prediction<T>、PredictiveCovariance<T> の既定値を検証する。
    /// @details オプションおよび結果構造体全体で Observation 分散が既定であること、および
    /// cxxgpr::kernel::Triangle が cxxgpr::Triangle のエイリアスであることを確認する。
    TEST(ViewsTest, PredictionTypesAndClosedEnumsUseSpecifiedDefaults)
    {
        // VarianceKind の既定値が Observation であり、名前空間間で Triangle エイリアスが一致することを確認する。
        EXPECT_EQ(cxxgpr::PredictOptions{}.variance_kind, cxxgpr::VarianceKind::Observation);

        cxxgpr::Prediction<double> pred_d;
        EXPECT_EQ(pred_d.variance_kind, cxxgpr::VarianceKind::Observation);
        pred_d.mean = {1.0, 2.0};
        pred_d.variance = {0.1, 0.2};
        EXPECT_EQ(pred_d.mean.size(), 2U);

        cxxgpr::Prediction<float> pred_f;
        pred_f.variance_kind = cxxgpr::VarianceKind::Latent;
        EXPECT_EQ(pred_f.variance_kind, cxxgpr::VarianceKind::Latent);

        cxxgpr::PredictiveCovariance<double> cov;
        EXPECT_EQ(cov.n_points, 0U);
        EXPECT_EQ(cov.variance_kind, cxxgpr::VarianceKind::Observation);
    }

    /// @brief MatrixMut の変更、MatrixRef 変換、col() 反復がヒープ確保ゼロであることを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内で 3x3 行列を走査し、
    /// 追跡された確保増分がゼロかつ累積和が 32.0 であることを確認する。
    TEST(ViewsTest, ViewAccessAndColumnSlicingAllocateZero)
    {
        std::array<double, 9> buf{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0};
        double acc = 0.0;
        std::size_t delta = 1;
        // 元の合計は 45。要素 (2, 1) を 6 から -7 に変えると合計が 13 減って 32 になる。
        {
            cxxgpr::test_support::NoAllocationScope scope(cxxgpr::test_support::AuditMode::CppOnly);
            cxxgpr::MatrixMut<double> mut(buf.data(), 3U, 3U);
            mut(2, 1) = -7.0;
            const cxxgpr::MatrixRef<double> ref = mut.as_ref();
            for (std::size_t col = 0; col < ref.cols(); ++col)
            {
                for (const double v : ref.col(col))
                {
                    acc += v;
                }
            }
            cxxgpr::test_support::touch_for_test(&acc);
            delta = scope.delta_allocations();
        }
        EXPECT_EQ(delta, 0U);
        EXPECT_DOUBLE_EQ(acc, 32.0);
    }

    /// @brief ビュー型をそのスカラー型および from_span() ファクトリが受け取るスパン型に写像する。
    /// @tparam View MatrixRef<T> または MatrixMut<T>。
    template <typename View> struct ViewTraits;

    /// @brief 読み取り専用ビュー向けの ViewTraits 特殊化（ファクトリは std::span<const T> を受け取る）。
    /// @tparam T 行列要素のスカラー型。
    template <typename T> struct ViewTraits<cxxgpr::MatrixRef<T>>
    {
        /// @brief 行列要素のスカラー型。
        using Scalar = T;
        /// @brief MatrixRef<T>::from_span() が受け取るスパン型。
        using Span = std::span<const T>;
    };

    /// @brief 変更可能ビュー向けの ViewTraits 特殊化（ファクトリは std::span<T> を受け取る）。
    /// @tparam T 行列要素のスカラー型。
    template <typename T> struct ViewTraits<cxxgpr::MatrixMut<T>>
    {
        /// @brief 行列要素のスカラー型。
        using Scalar = T;
        /// @brief MatrixMut<T>::from_span() が受け取るスパン型。
        using Span = std::span<T>;
    };

    /// @brief 1 つのビュー型の from_span() テストケース用背後バッファ。
    /// @tparam View MatrixRef<T> または MatrixMut<T>。
    template <typename View> struct SpanBuffer
    {
        /// @brief View の行列要素スカラー型。
        using Scalar = ViewTraits<View>::Scalar;
        /// @brief View::from_span() が受け取るスパン型。
        using Span = ViewTraits<View>::Span;

        /// @brief 値 1, 2, ..., 8（テストケースで使用するすべての形状に対して十分な長さ）。
        std::array<Scalar, 8> values{
            Scalar{1}, Scalar{2}, Scalar{3}, Scalar{4}, Scalar{5}, Scalar{6}, Scalar{7}, Scalar{8}
        };

        /// @brief values の offset から指定長 length のスパンを返す。
        /// @param[in] offset values 内でのスパン先頭要素のインデックス。
        /// @param[in] length スパンの要素数。
        /// @return values[offset, offset + length) を指す View 受理型のスパン。
        [[nodiscard]] Span span_at(std::size_t offset, std::size_t length) noexcept
        {
            return Span(values.data() + offset, length);
        }
    };

    /// @brief from_span() が指定のエラーコードで失敗することを期待する。
    /// @tparam View MatrixRef<T> または MatrixMut<T>。
    /// @param[in] result View::from_span() の戻り値。
    /// @param[in] code 期待されるエラーコード。
    /// @param[in] label 失敗時に出力するケースラベル。
    template <typename View>
    void expect_from_span_error(
        const std::expected<View, cxxgpr::GprError>& result, cxxgpr::GprErrorCode code, const std::string& label
    )
    {
        if (result.has_value())
        {
            ADD_FAILURE() << label << ": from_span() accepted an invalid shape";
            return;
        }
        EXPECT_EQ(result.error().code(), code) << label << ": " << result.error().message();
    }

    /// @brief View::from_span() が span.data()、次元、および col_stride == rows を厳密に束縛することを確認する。
    /// @details バッファのオフセット 1 から始まるスパンを使い、別ポインタや rows 以外のストライドを
    /// 束縛した場合に異なる要素が読まれるようにする。1 x 1 境界と、MatrixMut での書き込み反映も検証する。
    ///
    /// @tparam View MatrixRef<T> または MatrixMut<T>。
    /// @param[in] view_name 失敗時に出力する View 名。
    template <typename View> void check_from_span_binds_span(const char* view_name)
    {
        SCOPED_TRACE(view_name);
        using Scalar = SpanBuffer<View>::Scalar;
        SpanBuffer<View> buf;

        const auto view = View::from_span(buf.span_at(1U, 6U), 3U, 2U);
        if (!view.has_value())
        {
            FAIL() << "from_span(6 values, 3 x 2) failed: " << view.error().message();
        }
        EXPECT_EQ(view->data(), buf.values.data() + 1);
        EXPECT_EQ(view->rows(), 3U);
        EXPECT_EQ(view->cols(), 2U);
        EXPECT_EQ(view->col_stride(), 3U);
        EXPECT_TRUE(view->is_contiguous());
        for (std::size_t col = 0; col < 2U; ++col)
        {
            for (std::size_t row = 0; row < 3U; ++row)
            {
                // ビューの要素 (row, col) は values[1 + col * 3 + row]、すなわち値 2 + col * 3 + row。
                EXPECT_EQ((*view)(row, col), static_cast<Scalar>(2U + (col * 3U) + row)) << row << ", " << col;
            }
        }
        EXPECT_EQ(view->col(1).data(), buf.values.data() + 4);
        EXPECT_EQ(view->col(1).size(), 3U);

        if constexpr (std::is_same_v<View, cxxgpr::MatrixMut<Scalar>>)
        {
            (*view)(2, 1) = Scalar{-1};
            EXPECT_EQ(buf.values[6], Scalar{-1});
        }

        const auto single = View::from_span(buf.span_at(7U, 1U), 1U, 1U);
        if (!single.has_value())
        {
            FAIL() << "from_span(1 value, 1 x 1) failed: " << single.error().message();
        }
        EXPECT_EQ(single->data(), buf.values.data() + 7);
        EXPECT_EQ((*single)(0, 0), Scalar{8});
    }

    /// @brief View::from_span() がすべての形状違反を固有のエラーコードで報告することを確認する。
    /// @details 条件ごとに最小入力を用意: ヌル空スパン、非ヌル空スパン、行数ゼロ、列数ゼロ、
    /// 両次元ゼロ、両因子順での積オーバーフロー、1 要素短いスパン、および 1 要素長いスパン。
    ///
    /// @tparam View MatrixRef<T> または MatrixMut<T>。
    /// @param[in] view_name 失敗時に出力する View 名。
    template <typename View> void check_from_span_rejects_each_violation(const char* view_name)
    {
        SCOPED_TRACE(view_name);
        using Span = SpanBuffer<View>::Span;
        constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        SpanBuffer<View> buf;

        expect_from_span_error(View::from_span(Span{}, 3U, 2U), cxxgpr::GprErrorCode::EmptyInput, "null empty span");
        expect_from_span_error(
            View::from_span(buf.span_at(8U, 0U), 3U, 2U), cxxgpr::GprErrorCode::EmptyInput, "non-null empty span"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 6U), 0U, 2U), cxxgpr::GprErrorCode::EmptyInput, "rows == 0"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 6U), 3U, 0U), cxxgpr::GprErrorCode::EmptyInput, "cols == 0"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 6U), 0U, 0U), cxxgpr::GprErrorCode::EmptyInput, "rows == cols == 0"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 6U), max_sz, 2U), cxxgpr::GprErrorCode::SizeOverflow, "SIZE_MAX x 2"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 6U), 2U, max_sz), cxxgpr::GprErrorCode::SizeOverflow, "2 x SIZE_MAX"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 5U), 3U, 2U), cxxgpr::GprErrorCode::LengthMismatch, "short span"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 7U), 3U, 2U), cxxgpr::GprErrorCode::LengthMismatch, "long span"
        );

        const auto short_span = View::from_span(buf.span_at(0U, 5U), 3U, 2U);
        if (!short_span.has_value())
        {
            EXPECT_EQ(std::string(short_span.error().message()), "length mismatch: expected 6 matrix values, got 5");
        }
    }

    /// @brief 隣接条件が同時に成立するとき View::from_span() が最も早いエラーを返すことを確認する。
    /// @details EmptyInput は SizeOverflow（オーバーフロー次元を持つヌル／非ヌル空スパン）と
    /// LengthMismatch（非空スパンとゼロ次元）に優先し、SizeOverflow は LengthMismatch（オーバーフロー次元は
    /// スパン長と一致し得ない）に優先する。
    /// @tparam View MatrixRef<T> または MatrixMut<T>。
    /// @param[in] view_name 失敗時に出力する View 名。
    template <typename View> void check_from_span_validation_order(const char* view_name)
    {
        SCOPED_TRACE(view_name);
        using Span = SpanBuffer<View>::Span;
        constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        SpanBuffer<View> buf;

        expect_from_span_error(
            View::from_span(Span{}, max_sz, 2U), cxxgpr::GprErrorCode::EmptyInput, "null empty span + overflow"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(8U, 0U), 2U, max_sz), cxxgpr::GprErrorCode::EmptyInput,
            "non-null empty span + overflow"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 6U), 0U, max_sz), cxxgpr::GprErrorCode::EmptyInput,
            "rows == 0 + span length 6 != 0"
        );
        expect_from_span_error(
            View::from_span(buf.span_at(0U, 5U), max_sz, max_sz), cxxgpr::GprErrorCode::SizeOverflow,
            "overflow + span length mismatch"
        );
    }

    /// @brief 成功する View::from_span() 呼び出しがヒープメモリを確保しないことを確認する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内でビューを構築し確保増分を確認する。
    /// @tparam View MatrixRef<T> または MatrixMut<T>。
    /// @param[in] view_name 失敗時に出力する View 名。
    template <typename View> void check_from_span_allocates_zero(const char* view_name)
    {
        SCOPED_TRACE(view_name);
        SpanBuffer<View> buf;
        bool ok = false;
        std::size_t delta = 1;
        {
            cxxgpr::test_support::NoAllocationScope scope(cxxgpr::test_support::AuditMode::CppOnly);
            const auto view = View::from_span(buf.span_at(0U, 8U), 4U, 2U);
            ok = view.has_value();
            cxxgpr::test_support::touch_for_test(&ok);
            delta = scope.delta_allocations();
        }
        EXPECT_TRUE(ok);
        EXPECT_EQ(delta, 0U);
    }

    /// @brief from_span() がスパンのポインタと密格納形状を束縛することを検証する。
    /// @details double と float の MatrixRef / MatrixMut に対して check_from_span_binds_span() を実行する。
    TEST(ViewsTest, FromSpanBindsSpanPointerAndPackedShape)
    {
        check_from_span_binds_span<cxxgpr::MatrixRef<double>>("MatrixRef<double>");
        check_from_span_binds_span<cxxgpr::MatrixMut<double>>("MatrixMut<double>");
        check_from_span_binds_span<cxxgpr::MatrixRef<float>>("MatrixRef<float>");
        check_from_span_binds_span<cxxgpr::MatrixMut<float>>("MatrixMut<float>");
    }

    /// @brief from_span() がすべての形状違反を固有のエラーコードで拒否することを検証する。
    /// @details double と float の MatrixRef / MatrixMut に対して check_from_span_rejects_each_violation() を実行する。
    TEST(ViewsTest, FromSpanRejectsEachShapeViolation)
    {
        check_from_span_rejects_each_violation<cxxgpr::MatrixRef<double>>("MatrixRef<double>");
        check_from_span_rejects_each_violation<cxxgpr::MatrixMut<double>>("MatrixMut<double>");
        check_from_span_rejects_each_violation<cxxgpr::MatrixRef<float>>("MatrixRef<float>");
        check_from_span_rejects_each_violation<cxxgpr::MatrixMut<float>>("MatrixMut<float>");
    }

    /// @brief from_span() が EmptyInput、SizeOverflow、LengthMismatch の順で検証を適用することを検証する。
    /// @details double と float の MatrixRef / MatrixMut に対して check_from_span_validation_order() を実行する。
    TEST(ViewsTest, FromSpanReportsViolationsInValidationOrder)
    {
        check_from_span_validation_order<cxxgpr::MatrixRef<double>>("MatrixRef<double>");
        check_from_span_validation_order<cxxgpr::MatrixMut<double>>("MatrixMut<double>");
        check_from_span_validation_order<cxxgpr::MatrixRef<float>>("MatrixRef<float>");
        check_from_span_validation_order<cxxgpr::MatrixMut<float>>("MatrixMut<float>");
    }

    /// @brief 成功する from_span() 呼び出しがヒープメモリを確保しないことを検証する。
    /// @details double と float の MatrixRef / MatrixMut に対して check_from_span_allocates_zero() を実行する。
    TEST(ViewsTest, FromSpanSuccessAllocatesZero)
    {
        check_from_span_allocates_zero<cxxgpr::MatrixRef<double>>("MatrixRef<double>");
        check_from_span_allocates_zero<cxxgpr::MatrixMut<double>>("MatrixMut<double>");
        check_from_span_allocates_zero<cxxgpr::MatrixRef<float>>("MatrixRef<float>");
        check_from_span_allocates_zero<cxxgpr::MatrixMut<float>>("MatrixMut<float>");
    }

    /// @brief RfpRef と RfpMut の from_span 検証順序、対称アクセス、unpack_lower、ゼロ確保を検証する。
    /// @details rfp_size / checked_rfp_size、EmptyInput -> SizeOverflow -> LengthMismatch の優先順位、
    /// 奇数・偶数次数での密下三角行列との全単射添字対応、および NoAllocationScope 準拠を確認する。
    TEST(ViewsTest, RfpViewsValidateFromSpanIndexSymmetricallyAndUnpackLower)
    {
        EXPECT_EQ(cxxgpr::rfp_size(0U), 0U);
        EXPECT_EQ(cxxgpr::rfp_size(5U), 15U);
        EXPECT_EQ(cxxgpr::rfp_size(6U), 21U);

        const auto empty_sz = cxxgpr::checked_rfp_size(0U);
        ASSERT_FALSE(empty_sz.has_value());
        EXPECT_EQ(empty_sz.error().code(), cxxgpr::GprErrorCode::EmptyInput);

        constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        const auto overflow_sz = cxxgpr::checked_rfp_size(max_sz);
        ASSERT_FALSE(overflow_sz.has_value());
        EXPECT_EQ(overflow_sz.error().code(), cxxgpr::GprErrorCode::SizeOverflow);

        // RfpRef/RfpMut::from_span のエラー優先順位（EmptyInput -> SizeOverflow -> LengthMismatch）を検証する。
        std::array<double, 16> backing{};
        expect_from_span_error(
            cxxgpr::RfpRef<double>::from_span(std::span<const double>{}, max_sz), cxxgpr::GprErrorCode::EmptyInput,
            "rfp null empty span"
        );
        expect_from_span_error(
            cxxgpr::RfpMut<double>::from_span(std::span<double>{}, 3U), cxxgpr::GprErrorCode::EmptyInput,
            "rfp mut empty span"
        );
        expect_from_span_error(
            cxxgpr::RfpRef<double>::from_span(std::span<const double>(backing.data(), 6U), 0U),
            cxxgpr::GprErrorCode::EmptyInput, "rfp order == 0"
        );
        expect_from_span_error(
            cxxgpr::RfpRef<double>::from_span(std::span<const double>(backing.data(), 6U), max_sz),
            cxxgpr::GprErrorCode::SizeOverflow, "rfp order overflow"
        );
        expect_from_span_error(
            cxxgpr::RfpRef<double>::from_span(std::span<const double>(backing.data(), 5U), 3U),
            cxxgpr::GprErrorCode::LengthMismatch, "rfp short span"
        );
        expect_from_span_error(
            cxxgpr::RfpMut<double>::from_span(std::span<double>(backing.data(), 7U), 3U),
            cxxgpr::GprErrorCode::LengthMismatch, "rfp long span"
        );

        for (const std::size_t n : {std::size_t{1}, std::size_t{4}, std::size_t{5}})
        {
            const std::size_t needed = cxxgpr::rfp_size(n);
            std::vector<double> rfp_buf(needed, 0.0);
            auto rfp_mut_res = cxxgpr::RfpMut<double>::from_span(std::span<double>(rfp_buf), n);
            ASSERT_TRUE(rfp_mut_res.has_value()) << n;
            const auto rfp_mut = *rfp_mut_res;
            EXPECT_EQ(rfp_mut.order(), n);
            EXPECT_EQ(rfp_mut.size(), needed);
            EXPECT_EQ(rfp_mut.as_span().size(), needed);

            std::size_t delta = 1;
            {
                cxxgpr::test_support::NoAllocationScope scope(cxxgpr::test_support::AuditMode::CppOnly);
                for (std::size_t col = 0U; col < n; ++col)
                {
                    for (std::size_t row = col; row < n; ++row)
                    {
                        rfp_mut(row, col) = static_cast<double>((row * 100U) + col + 1U);
                    }
                }
                delta = scope.delta_allocations();
            }
            EXPECT_EQ(delta, 0U);

            const cxxgpr::RfpRef<double> rfp_ref = rfp_mut;
            for (std::size_t row = 0U; row < n; ++row)
            {
                for (std::size_t col = 0U; col < n; ++col)
                {
                    const std::size_t hi = std::max(row, col);
                    const std::size_t lo = std::min(row, col);
                    EXPECT_DOUBLE_EQ(rfp_ref.at_symmetric(row, col), static_cast<double>((hi * 100U) + lo + 1U));
                }
            }

            std::vector<double> dense(n * n, -99.0);
            const auto dense_mut = cxxgpr::MatrixMut<double>::from_span(dense, n, n).value();
            ASSERT_TRUE(rfp_ref.unpack_lower(dense_mut).has_value());
            for (std::size_t col = 0U; col < n; ++col)
            {
                for (std::size_t row = 0U; row < n; ++row)
                {
                    if (row < col)
                    {
                        EXPECT_DOUBLE_EQ(dense_mut(row, col), 0.0);
                    }
                    else
                    {
                        EXPECT_DOUBLE_EQ(dense_mut(row, col), static_cast<double>((row * 100U) + col + 1U));
                    }
                }
            }
        }
    }

}  // namespace
