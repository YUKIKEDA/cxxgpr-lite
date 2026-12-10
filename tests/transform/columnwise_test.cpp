// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-02, REQ-03, REQ-10, REQ-11, DES-01, DES-02, DES-18
/// @file columnwise_test.cpp
/// @brief 列ごとの特徴量写像を行う ColumnwiseInput と FittedColumnwiseInput の単体テスト。
/// @details 列ごとの MinMax/Standardize/Pipeline/カスタム変換の合成、正確な往復逆変換、
/// ゼロアロケーションホットパス実行、厳密な入力検証順序、およびディープコピークローン独立性を検証する。
///

#include "cxxgpr/transform/columnwise.hpp"

#include "cxxgpr/transform/pipeline.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>

#include "allocation_audit.hpp"

namespace
{

    /// @brief GprError を無名テスト名前空間に導入する。
    using cxxgpr::GprError;
    /// @brief GprErrorCode を無名テスト名前空間に導入する。
    using cxxgpr::GprErrorCode;
    /// @brief 確保の AuditMode 列挙型を無名テスト名前空間に導入する。
    using cxxgpr::test_support::AuditMode;
    /// @brief RAII の NoAllocationScope ガードを無名テスト名前空間に導入する。
    using cxxgpr::test_support::NoAllocationScope;
    /// @brief ColumnwiseInput 仕様ビルダーを無名テスト名前空間に導入する。
    using cxxgpr::transform::ColumnwiseInput;
    /// @brief FittedColumnwiseInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedColumnwiseInput;
    /// @brief FittedInputTransform 基底インタフェースを無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedInputTransform;
    /// @brief IdentityInput 変換を無名テスト名前空間に導入する。
    using cxxgpr::transform::IdentityInput;
    /// @brief MinMaxInput 変換を無名テスト名前空間に導入する。
    using cxxgpr::transform::MinMaxInput;
    /// @brief Pipeline 変換合成器を無名テスト名前空間に導入する。
    using cxxgpr::transform::Pipeline;
    /// @brief StandardizeInput 変換を無名テスト名前空間に導入する。
    using cxxgpr::transform::StandardizeInput;
    /// @brief UnfittedInputTransform 基底インタフェースを無名テスト名前空間に導入する。
    using cxxgpr::transform::UnfittedInputTransform;

    /// @brief 列ごと変換アサーション全体で使用する浮動小数点比較許容誤差。
    constexpr double k_tol = 1e-10;

    /// @brief 特徴量列を 2.0 倍し、逆変換で半分にするテスト用学習済み入力変換。
    /// @details ColumnwiseInput が列ごとにカスタム FittedInputTransform 実装へ振り分けることを検証するために使用する。
    class FittedTimesTwoCol final : public FittedInputTransform
    {
    public:
        /// @brief x の全要素をインプレースで 2.0 倍する。
        /// @details 空スパンまたはゼロ次元を GprErrorCode::EmptyInput で拒否する。
        /// @param[in,out] x 変更可能な列優先特徴量行列スパン。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、退化入力時は EmptyInput。
        [[nodiscard]] std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            if (n_rows == 0 || n_cols == 0 || x.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            for (double& v : x)
            {
                v *= 2.0;
            }
            return {};
        }

        /// @brief apply() を逆変換するため x の全要素をインプレースで半分にする。
        /// @details 空スパンまたはゼロ次元を GprErrorCode::EmptyInput で拒否する。
        /// @param[in,out] x 変更可能な列優先特徴量行列スパン。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、退化入力時は EmptyInput。
        [[nodiscard]] std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            if (n_rows == 0 || n_cols == 0 || x.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            for (double& v : x)
            {
                v *= 0.5;
            }
            return {};
        }

        /// @brief このカスタム学習済み列変換を新しい unique_ptr にクローンする。
        /// @details ColumnwiseInput / FittedColumnwiseInput の値セマンティクスコピーを支える。
        /// @return *this のヒープ確保コピー。
        [[nodiscard]] std::unique_ptr<FittedInputTransform> clone() const override
        {
            return std::make_unique<FittedTimesTwoCol>(*this);
        }
    };

    /// @brief FittedTimesTwoCol インスタンスを生成するテスト用未学習入力変換ファクトリ。
    /// @details ユーザー定義 UnfittedInputTransform サブクラスでの ColumnwiseInput::then() をテストする。
    class UnfittedTimesTwoCol final : public UnfittedInputTransform
    {
    public:
        /// @brief 空入力を検査した後、状態を持たない FittedTimesTwoCol インスタンスを生成する。
        /// @details 空スパンまたはゼロ次元を GprErrorCode::EmptyInput で拒否する。
        /// @param[in] x 学習特徴量行列スパン。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return unique_ptr で包んだ FittedTimesTwoCol、または退化入力時は EmptyInput。
        [[nodiscard]] std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            if (n_rows == 0 || n_cols == 0 || x.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return std::make_unique<FittedTimesTwoCol>();
        }

        /// @brief この未学習変換仕様を新しい unique_ptr にクローンする。
        /// @details 学習前の ColumnwiseInput コピーを支える。
        /// @return *this のヒープ確保コピー。
        [[nodiscard]] std::unique_ptr<UnfittedInputTransform> clone() const override
        {
            return std::make_unique<UnfittedTimesTwoCol>(*this);
        }
    };

    /// @brief ColumnwiseInput が列ごとに異なる変換を独立して学習・適用することを検証する。
    /// @details 列 0 に MinMaxInput、列 1 に StandardizeInput を割り当て、単一列参照学習との一致および
    /// インプレース／非インプレース双方の往復変換を検証する。
    TEST(TransformColumnwiseTest, MinMaxAndStandardizeEachColumn)
    {
        const std::array<double, 6> x{0.0, 2.0, 4.0, 1.0, 3.0, 5.0};
        auto spec = ColumnwiseInput().then(MinMaxInput{}).then(StandardizeInput{});
        EXPECT_EQ(spec.size(), 2U);

        auto fitted = spec.fit_typed(x, 3, 2);
        ASSERT_TRUE(fitted.has_value());
        EXPECT_EQ(fitted->size(), 2U);

        // 正解オラクルとして各単一列変換を独立に学習する。
        auto mm = MinMaxInput{}.fit_typed(std::span<const double>(x).subspan(0, 3), 3, 1);
        auto st = StandardizeInput{}.fit_typed(std::span<const double>(x).subspan(3, 3), 3, 1);
        ASSERT_TRUE(mm.has_value());
        ASSERT_TRUE(st.has_value());

        std::array<double, 6> expected = x;
        ASSERT_TRUE(mm->apply(std::span<double>(expected).subspan(0, 3), 3, 1).has_value());
        ASSERT_TRUE(st->apply(std::span<double>(expected).subspan(3, 3), 3, 1).has_value());

        std::array<double, 6> got = x;
        ASSERT_TRUE(fitted->apply(got, 3, 2).has_value());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_NEAR(got[i], expected[i], k_tol);
        }

        ASSERT_TRUE(fitted->inverse_apply(got, 3, 2).has_value());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_NEAR(got[i], x[i], k_tol);
        }

        // 非インプレースの *_into オーバーロードが同一の順変換・逆変換値を生成することを確認する。
        std::array<double, 6> out{};
        ASSERT_TRUE(fitted->apply_into(x, 3, 2, out).has_value());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_NEAR(out[i], expected[i], k_tol);
        }
        std::array<double, 6> rec{};
        ASSERT_TRUE(fitted->inverse_apply_into(out, 3, 2, rec).has_value());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_NEAR(rec[i], x[i], k_tol);
        }
    }

    /// @brief カスタム変換および入れ子 Pipeline オブジェクトが列ごとに正しく実行されることを検証する。
    /// @details IdentityInput と UnfittedTimesTwoCol の組に加え、列 0 に MinMax+Standardize の
    /// 入れ子 Pipeline、列 1 に IdentityInput を並べて検証する。
    TEST(TransformColumnwiseTest, CustomAndPipelineMapsWorkPerColumn)
    {
        const std::array<double, 4> x{1.0, 2.0, 3.0, 4.0};
        auto col_pipe = Pipeline().then(MinMaxInput{}).then(StandardizeInput{});
        auto spec = ColumnwiseInput().then(IdentityInput{}).then(UnfittedTimesTwoCol{});
        auto fitted = spec.fit_typed(x, 2, 2);
        ASSERT_TRUE(fitted.has_value());

        // 列 0 は [1, 2] のまま。列 1 は [6, 8] に 2 倍された後 [3, 4] へ逆変換される。
        std::array<double, 4> z = x;
        ASSERT_TRUE(fitted->apply(z, 2, 2).has_value());
        EXPECT_NEAR(z[0], 1.0, k_tol);
        EXPECT_NEAR(z[1], 2.0, k_tol);
        EXPECT_NEAR(z[2], 6.0, k_tol);
        EXPECT_NEAR(z[3], 8.0, k_tol);

        ASSERT_TRUE(fitted->inverse_apply(z, 2, 2).has_value());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_NEAR(z[i], x[i], k_tol);
        }

        // ColumnwiseInput 内の Pipeline も検証する
        auto nested = ColumnwiseInput().then(col_pipe).then(IdentityInput{}).fit_typed(x, 2, 2);
        ASSERT_TRUE(nested.has_value());
        std::array<double, 4> nz = x;
        ASSERT_TRUE(nested->apply(nz, 2, 2).has_value());
        EXPECT_NEAR(nz[0], -1.0, k_tol);
        EXPECT_NEAR(nz[1], 1.0, k_tol);
        EXPECT_NEAR(nz[2], 3.0, k_tol);
        EXPECT_NEAR(nz[3], 4.0, k_tol);
    }

    /// @brief FittedColumnwiseInput の apply/inverse メソッドがヒープ確保ゼロであることを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内で apply、inverse_apply、apply_into、
    /// inverse_apply_into を実行し delta_allocations() == 0 を確認する。
    TEST(TransformColumnwiseTest, HotPathZeroAllocation)
    {
        const std::array<double, 6> x{0.0, 2.0, 4.0, 1.0, 3.0, 5.0};
        auto fitted = ColumnwiseInput().then(MinMaxInput{}).then(StandardizeInput{}).fit_typed(x, 3, 2);
        ASSERT_TRUE(fitted.has_value());

        // NoAllocationScope 下で順／逆のインプレース・非インプレース計 4 メソッドを監査する。
        std::array<double, 6> mut_buf = x;
        std::array<double, 6> out_buf{};
        {
            const NoAllocationScope audit(AuditMode::CppOnly);
            ASSERT_TRUE(fitted->apply(mut_buf, 3, 2).has_value());
            ASSERT_TRUE(fitted->inverse_apply(mut_buf, 3, 2).has_value());
            ASSERT_TRUE(fitted->apply_into(x, 3, 2, out_buf).has_value());
            ASSERT_TRUE(fitted->inverse_apply_into(out_buf, 3, 2, mut_buf).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief ColumnwiseInput が厳密な入力検証優先順位を強制することを検証する負の対照テスト。
    /// @details 複数違反が同時に存在するとき fit_typed() と apply_into() の双方で
    /// EmptyInput > SizeOverflow > LengthMismatch > DimensionMismatch > NonFiniteInput が守られることを確認する。
    TEST(TransformColumnwiseTest, ValidationEnforcesStrictTotalOrder)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const std::array<double, 4> x{0.0, 1.0, 2.0, 3.0};
        const std::array<double, 4> nan_x{nan, 1.0, 2.0, 3.0};
        auto spec = ColumnwiseInput().then(MinMaxInput{});

        // EmptyInput -> SizeOverflow -> LengthMismatch -> DimensionMismatch -> NonFiniteInput
        EXPECT_EQ(spec.fit_typed(x, 0, 1).error().code(), GprErrorCode::EmptyInput);

        const std::size_t huge = (std::numeric_limits<std::size_t>::max() / 2U) + 1U;
        EXPECT_EQ(spec.fit_typed(nan_x, huge, 3).error().code(), GprErrorCode::SizeOverflow);

        EXPECT_EQ(spec.fit_typed(nan_x, 3, 1).error().code(), GprErrorCode::LengthMismatch);

        // 1 列仕様に対する次元不一致は nan_x の NaN 走査より先に発火する必要がある。
        auto dim_err = spec.fit_typed(nan_x, 2, 2);
        ASSERT_FALSE(dim_err.has_value());
        EXPECT_EQ(dim_err.error().code(), GprErrorCode::DimensionMismatch);
        EXPECT_EQ(dim_err.error().x_dim(), 2U);
        EXPECT_EQ(dim_err.error().expected_dim(), 1U);

        EXPECT_EQ(spec.fit_typed(nan_x, 4, 1).error().code(), GprErrorCode::NonFiniteInput);

        // FittedColumnwiseInput::apply_into() でも同一の検証優先順位であることを検証する。
        auto fitted = spec.fit_typed(x, 4, 1);
        ASSERT_TRUE(fitted.has_value());
        std::array<double, 4> mut_x = nan_x;
        std::array<double, 4> out_x{};
        std::array<double, 2> short_out{};
        EXPECT_EQ(fitted->apply_into(mut_x, 3, 1, out_x).error().code(), GprErrorCode::LengthMismatch);
        EXPECT_EQ(fitted->apply_into(mut_x, 4, 1, short_out).error().code(), GprErrorCode::LengthMismatch);
        EXPECT_EQ(fitted->apply_into(mut_x, 2, 2, out_x).error().code(), GprErrorCode::DimensionMismatch);
        EXPECT_EQ(fitted->apply_into(mut_x, 4, 1, out_x).error().code(), GprErrorCode::NonFiniteInput);
    }

    /// @brief ColumnwiseInput と FittedColumnwiseInput のコピーが深いステップ所有権を保つことを検証する。
    /// @details コピーした ColumnwiseInput を then() で変更しても元仕様に影響しないこと、および
    /// FittedColumnwiseInput をコピー代入した際に列写像数が保持されることを確認する。
    TEST(TransformColumnwiseTest, ClonePreservesMapCount)
    {
        auto spec = ColumnwiseInput().then(MinMaxInput{}).then(StandardizeInput{});
        ColumnwiseInput copy(spec);
        // コピーに 3 列目の変換を追加しても元の仕様は変更されない必要がある。
        copy.then(IdentityInput{});
        EXPECT_EQ(spec.size(), 2U);
        EXPECT_EQ(copy.size(), 3U);

        auto fitted = spec.fit_typed(std::array<double, 4>{0.0, 1.0, 2.0, 3.0}, 2, 2);
        ASSERT_TRUE(fitted.has_value());
        FittedColumnwiseInput fitted_copy;
        fitted_copy = *fitted;
        EXPECT_EQ(fitted_copy.size(), 2U);
    }

}  // namespace
