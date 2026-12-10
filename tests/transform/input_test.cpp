// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-02, REQ-03, REQ-10, REQ-11, DES-01, DES-02, DES-18
/// @file input_test.cpp
/// @brief 組込みおよびカスタム入力特徴量前処理変換の単体テスト。
/// @details IdentityInput、StandardizeInput、MinMaxInput（定数列の単位フォールバックおよびカスタム範囲付き）、
/// IEEE 754 非正規化数受理、ゼロアロケーションホットパス、厳密な検証エラー優先順位、
/// ファクトリ／from_parts の負の対照、およびカスタム拡張を検証する。

#include "cxxgpr/transform/input.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "allocation_audit.hpp"

namespace
{

    /// @brief GprError を無名テスト名前空間に導入する。
    using cxxgpr::GprError;
    /// @brief GprErrorCode を無名テスト名前空間に導入する。
    using cxxgpr::GprErrorCode;
    /// @brief PersistErrorKind を無名テスト名前空間に導入する。
    using cxxgpr::PersistErrorKind;
    /// @brief 確保の AuditMode 列挙型を無名テスト名前空間に導入する。
    using cxxgpr::test_support::AuditMode;
    /// @brief RAII の NoAllocationScope ガードを無名テスト名前空間に導入する。
    using cxxgpr::test_support::NoAllocationScope;
    /// @brief FittedIdentityInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedIdentityInput;
    /// @brief FittedInputTransform 基底インタフェースを無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedInputTransform;
    /// @brief FittedMinMaxInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedMinMaxInput;
    /// @brief FittedStandardizeInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedStandardizeInput;
    /// @brief IdentityInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::IdentityInput;
    /// @brief MinMaxInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::MinMaxInput;
    /// @brief StandardizeInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::StandardizeInput;
    /// @brief UnfittedInputTransform 基底インタフェースを無名テスト名前空間に導入する。
    using cxxgpr::transform::UnfittedInputTransform;

    /// @brief 入力変換テスト全体で使用する浮動小数点比較許容誤差。
    constexpr double k_tol = 1e-12;

    /// @brief 特徴量を 2.0 倍し expected_cols_ を記録するテスト用学習済みカスタム入力変換。
    /// @details FittedInputTransform の仮想ディスパッチ、次元検査、および既定の
    /// apply_into/inverse_apply_into フォールバックを実行する。
    class FittedTimesTwo final : public FittedInputTransform
    {
    public:
        /// @brief expected_cols 列の特徴量に束縛された学習済みスケーリング変換を構築する。
        /// @details apply() と inverse_apply() が次元一致を強制できるよう expected_cols を保持する。
        /// @param[in] expected_cols 期待される特徴量列数。
        explicit FittedTimesTwo(std::size_t expected_cols) : expected_cols_(expected_cols) {}

        /// @brief 空入力および列数を検査した後、全特徴量要素を 2.0 倍する。
        /// @details 空形状では EmptyInput、n_cols != expected_cols_ では DimensionMismatch を返す。
        /// @param[in,out] x 変更可能な列優先特徴量行列スパン。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、不正次元時は検証エラー。
        [[nodiscard]] std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            if (n_rows == 0 || n_cols == 0 || x.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            if (n_cols != expected_cols_)
            {
                return std::unexpected(GprError::dimension_mismatch(n_cols, expected_cols_));
            }
            for (double& v : x)
            {
                v *= 2.0;
            }
            return {};
        }

        /// @brief apply() を逆変換するため全特徴量要素を半分にする。
        /// @details 空形状では EmptyInput、n_cols != expected_cols_ では DimensionMismatch を返す。
        /// @param[in,out] x 変更可能な列優先特徴量行列スパン。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、不正次元時は検証エラー。
        [[nodiscard]] std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            if (n_rows == 0 || n_cols == 0 || x.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            if (n_cols != expected_cols_)
            {
                return std::unexpected(GprError::dimension_mismatch(n_cols, expected_cols_));
            }
            for (double& v : x)
            {
                v *= 0.5;
            }
            return {};
        }

        /// @brief このカスタム学習済み変換を新しい unique_ptr にクローンする。
        /// @details 複製されたインスタンスでも expected_cols_ を保持する。
        /// @return *this のヒープ確保コピー。
        [[nodiscard]] std::unique_ptr<FittedInputTransform> clone() const override
        {
            return std::make_unique<FittedTimesTwo>(*this);
        }

        /// @brief このカスタム変換のテスト用永続化識別子を返す。
        /// @details カスタムサブクラスに対する既定の NotPersistable JSON 拒否を検証するために使用する。
        /// @return 静的永続化識別子文字列 "test.times_two"。
        [[nodiscard]] std::string_view persist_id() const override { return "test.times_two"; }

    private:
        /// @brief fit() 中に記録された期待特徴量列次元。
        std::size_t expected_cols_ = 0;
    };

    /// @brief FittedTimesTwo インスタンスを生成するテスト用未学習カスタム入力変換。
    /// @details fit() 中に学習列数を取得し、persist_state_json() は既定のまま残す。
    class UnfittedTimesTwo final : public UnfittedInputTransform
    {
    public:
        /// @brief 空入力をガードした上で n_cols を記録して FittedTimesTwo を学習する。
        /// @details x が空またはいずれかの次元がゼロであれば EmptyInput を返す。
        /// @param[in] x 学習特徴量行列スパン。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 学習特徴量列数。
        /// @return unique_ptr で包んだ FittedTimesTwo、または退化入力時は EmptyInput。
        [[nodiscard]] std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            if (n_rows == 0 || n_cols == 0 || x.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return std::make_unique<FittedTimesTwo>(n_cols);
        }

        /// @brief この未学習カスタム変換を新しい unique_ptr にクローンする。
        /// @details 変換コンテナ内での多態的コピーを可能にする。
        /// @return *this のヒープ確保コピー。
        [[nodiscard]] std::unique_ptr<UnfittedInputTransform> clone() const override
        {
            return std::make_unique<UnfittedTimesTwo>(*this);
        }

        /// @brief このカスタム変換のテスト用永続化識別子を返す。
        /// @details カスタム拡張テストのため FittedTimesTwo::persist_id() と一致させる。
        /// @return 静的永続化識別子文字列 "test.times_two"。
        [[nodiscard]] std::string_view persist_id() const override { return "test.times_two"; }
    };

    /// @brief IdentityInput が apply と inverse_apply を通じて特徴量値を不変に保つことを検証する。
    /// @details インプレース apply() に加え、非インプレース apply_into() / inverse_apply_into() も確認する。
    TEST(TransformInputTest, IdentityLeavesFeaturesUnchanged)
    {
        const std::array<double, 4> orig{1.0, 2.0, 3.0, 4.0};
        auto fitted = IdentityInput{}.fit_typed(orig, 2, 2);
        ASSERT_TRUE(fitted.has_value());

        // 順変換および逆変換はすべての要素をそのまま保持する必要がある。
        std::array<double, 4> x = orig;
        ASSERT_TRUE(fitted->apply(x, 2, 2).has_value());
        EXPECT_DOUBLE_EQ(x[0], 1.0);
        EXPECT_DOUBLE_EQ(x[3], 4.0);

        std::array<double, 4> out{};
        ASSERT_TRUE(fitted->apply_into(orig, 2, 2, out).has_value());
        EXPECT_EQ(out, orig);
        ASSERT_TRUE(fitted->inverse_apply_into(orig, 2, 2, out).has_value());
        EXPECT_EQ(out, orig);
    }

    /// @brief StandardizeInput が定数列フォールバック付きで列ごとの母平均／母標準偏差を推定することを検証する。
    /// @details [0, 2, 4] で母標準偏差 = sqrt(8/3)、定数列 [5, 5, 5] で標準偏差フォールバック 1.0、
    /// apply() 後のゼロ平均中心化、および正確な inverse_apply() 復元を確認する。
    TEST(TransformInputTest, StandardizeEachColumnWithConstantFallback)
    {
        // 列 0: [0, 2, 4] -> 平均 2、母標準偏差 sqrt(8/3)
        // 列 1: [5, 5, 5] -> 平均 5、定数フォールバック標準偏差 = 1.0
        const std::array<double, 6> x{0.0, 2.0, 4.0, 5.0, 5.0, 5.0};
        auto fitted = StandardizeInput{}.fit_typed(x, 3, 2);
        ASSERT_TRUE(fitted.has_value());
        ASSERT_EQ(fitted->mean().size(), 2U);
        ASSERT_EQ(fitted->std().size(), 2U);
        EXPECT_NEAR(fitted->mean()[0], 2.0, k_tol);
        EXPECT_NEAR(fitted->std()[0], std::sqrt(8.0 / 3.0), k_tol);
        EXPECT_NEAR(fitted->mean()[1], 5.0, k_tol);
        EXPECT_DOUBLE_EQ(fitted->std()[1], 1.0);

        // apply は列 0 をゼロ平均に、定数列 1 を NaN なしでゼロに写像する。
        std::array<double, 6> z = x;
        ASSERT_TRUE(fitted->apply(z, 3, 2).has_value());
        EXPECT_NEAR((z[0] + z[1] + z[2]) / 3.0, 0.0, k_tol);
        EXPECT_NEAR(z[3], 0.0, k_tol);
        EXPECT_NEAR(z[4], 0.0, k_tol);
        EXPECT_NEAR(z[5], 0.0, k_tol);

        ASSERT_TRUE(fitted->inverse_apply(z, 3, 2).has_value());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_NEAR(z[i], x[i], k_tol);
        }
    }

    /// @brief MinMaxInput の既定 [0, 1] およびカスタム [-1, 3] スケーリングと定数列フォールバックを検証する。
    /// @details 定数列 [7, 7, 7] がゼロ除算なしに下限（0.0 または -1.0）へ写像されること、および
    /// inverse_apply_into() が元の値を正確に復元することを確認する。
    TEST(TransformInputTest, MinMaxDefaultAndCustomRangeWithConstantFallback)
    {
        const std::array<double, 6> x{0.0, 2.0, 4.0, 7.0, 7.0, 7.0};
        auto fitted = MinMaxInput{}.fit_typed(x, 3, 2);
        ASSERT_TRUE(fitted.has_value());
        EXPECT_EQ(fitted->feature_range(), (std::pair<double, double>{0.0, 1.0}));
        EXPECT_DOUBLE_EQ(fitted->min()[0], 0.0);
        EXPECT_DOUBLE_EQ(fitted->max()[0], 4.0);
        EXPECT_DOUBLE_EQ(fitted->min()[1], 7.0);
        EXPECT_DOUBLE_EQ(fitted->max()[1], 7.0);

        // 定数列 1 は max - min = 0 で除算せず feature_range.first（0.0）へ写像される。
        std::array<double, 6> z = x;
        ASSERT_TRUE(fitted->apply(z, 3, 2).has_value());
        EXPECT_NEAR(z[0], 0.0, k_tol);
        EXPECT_NEAR(z[1], 0.5, k_tol);
        EXPECT_NEAR(z[2], 1.0, k_tol);
        EXPECT_NEAR(z[3], 0.0, k_tol);
        EXPECT_NEAR(z[4], 0.0, k_tol);
        EXPECT_NEAR(z[5], 0.0, k_tol);

        // カスタム範囲 [-1, 3] は [0, 4] をオフセット -1 で 1:1 に写像し、元の入力を正確に復元する。
        auto custom_spec = MinMaxInput::create(-1.0, 3.0);
        ASSERT_TRUE(custom_spec.has_value());
        auto custom_fitted = custom_spec->fit_typed(x, 3, 2);
        ASSERT_TRUE(custom_fitted.has_value());
        std::array<double, 6> out{};
        ASSERT_TRUE(custom_fitted->apply_into(x, 3, 2, out).has_value());
        EXPECT_NEAR(out[0], -1.0, k_tol);
        EXPECT_NEAR(out[1], 1.0, k_tol);
        EXPECT_NEAR(out[2], 3.0, k_tol);
        EXPECT_NEAR(out[3], -1.0, k_tol);

        std::array<double, 6> recovered{};
        ASSERT_TRUE(custom_fitted->inverse_apply_into(out, 3, 2, recovered).has_value());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_NEAR(recovered[i], x[i], k_tol);
        }
    }

    /// @brief IEEE 754 非正規化数入力が有限性検証を通過して正しく変換されることを検証する。
    /// @details denorm_min() 値で StandardizeInput を学習・適用し、有限出力を確認する。
    TEST(TransformInputTest, SubnormalValuesAreAcceptedAsFinite)
    {
        // 正の IEEE 754 非正規化数は std::isfinite() を通過し、有限の標準化特徴量を生成する必要がある。
        const double sub = std::numeric_limits<double>::denorm_min();
        const std::array<double, 2> x{sub, 2.0 * sub};
        auto std_fitted = StandardizeInput{}.fit_typed(x, 2, 1);
        ASSERT_TRUE(std_fitted.has_value());
        std::array<double, 2> out{};
        ASSERT_TRUE(std_fitted->apply_into(x, 2, 1, out).has_value());
        EXPECT_TRUE(std::isfinite(out[0]));
        EXPECT_TRUE(std::isfinite(out[1]));
    }

    /// @brief 組込みの Identity、Standardize、MinMax 変換がヒープメモリを確保しないことを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内で各学習済み写像の順／逆 4 メソッドを実行し、
    /// delta_allocations() == 0 を確認する。
    TEST(TransformInputTest, HotPathZeroAllocationForBuiltins)
    {
        const std::array<double, 6> x{0.0, 2.0, 4.0, 1.0, 3.0, 5.0};
        auto id = IdentityInput{}.fit(x, 3, 2);
        auto st = StandardizeInput{}.fit(x, 3, 2);
        auto mm = MinMaxInput{}.fit(x, 3, 2);
        ASSERT_TRUE(id.has_value());
        ASSERT_TRUE(st.has_value());
        ASSERT_TRUE(mm.has_value());

        // すべての学習済み組込み入力写像について 4 つの仮想操作を監査する。
        std::array<double, 6> mut_buf = x;
        std::array<double, 6> out_buf{};
        for (const auto* map : {id->get(), st->get(), mm->get()})
        {
            const NoAllocationScope audit(AuditMode::CppOnly);
            ASSERT_TRUE(map->apply(mut_buf, 3, 2).has_value());
            ASSERT_TRUE(map->inverse_apply(mut_buf, 3, 2).has_value());
            ASSERT_TRUE(map->apply_into(x, 3, 2, out_buf).has_value());
            ASSERT_TRUE(map->inverse_apply_into(out_buf, 3, 2, mut_buf).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief FittedStandardizeInput が厳密な検証エラー優先順位を強制することを検証する負の対照テスト。
    /// @details EmptyInput、SizeOverflow、LengthMismatch（x および out）、DimensionMismatch、NonFiniteInput の
    /// 複合違反を厳密な降順優先度で検証する。
    TEST(TransformInputTest, ValidationEnforcesStrictTotalOrder)
    {
        const std::array<double, 4> train{0.0, 1.0, 2.0, 3.0};
        auto st = StandardizeInput{}.fit_typed(train, 2, 2);
        ASSERT_TRUE(st.has_value());

        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::array<double, 4> nan_buf{nan, 1.0, 2.0, 3.0};
        std::array<double, 2> short_buf{nan, 1.0};
        std::array<double, 4> out_buf{};
        std::array<double, 2> bad_out{};

        // 1. EmptyInput は SizeOverflow、LengthMismatch、DimensionMismatch、NonFiniteInput に優先する
        auto r_empty = st->apply(short_buf, 0, 1);
        ASSERT_FALSE(r_empty.has_value());
        EXPECT_EQ(r_empty.error().code(), GprErrorCode::EmptyInput);

        // 2. SizeOverflow は LengthMismatch、DimensionMismatch、NonFiniteInput に優先する
        const std::size_t huge = (std::numeric_limits<std::size_t>::max() / 2U) + 1U;
        auto r_ovf = st->apply(nan_buf, huge, 3);
        ASSERT_FALSE(r_ovf.has_value());
        EXPECT_EQ(r_ovf.error().code(), GprErrorCode::SizeOverflow);

        // 3. LengthMismatch (x) は DimensionMismatch および NonFiniteInput に優先する
        auto r_len_x = st->apply(nan_buf, 3, 1);
        ASSERT_FALSE(r_len_x.has_value());
        EXPECT_EQ(r_len_x.error().code(), GprErrorCode::LengthMismatch);

        // 4. LengthMismatch (out) は DimensionMismatch および NonFiniteInput に優先する
        auto r_len_out = st->apply_into(nan_buf, 4, 1, bad_out);
        ASSERT_FALSE(r_len_out.has_value());
        EXPECT_EQ(r_len_out.error().code(), GprErrorCode::LengthMismatch);

        // 5. DimensionMismatch は NonFiniteInput に優先する
        auto r_dim = st->apply_into(nan_buf, 4, 1, out_buf);
        ASSERT_FALSE(r_dim.has_value());
        EXPECT_EQ(r_dim.error().code(), GprErrorCode::DimensionMismatch);
        EXPECT_EQ(r_dim.error().x_dim(), 1U);
        EXPECT_EQ(r_dim.error().expected_dim(), 2U);

        // 6. 形状と次元が一致しているときの NonFiniteInput
        auto r_nan = st->apply_into(nan_buf, 2, 2, out_buf);
        ASSERT_FALSE(r_nan.has_value());
        EXPECT_EQ(r_nan.error().code(), GprErrorCode::NonFiniteInput);
    }

    /// @brief MinMaxInput::create() および from_parts() が不正引数を拒否することを検証する負の対照テスト。
    /// @details 同値／反転／非有限の MinMax 範囲、空／不一致／非有限／非正の
    /// FittedStandardizeInput 部品、および反転／不一致の FittedMinMaxInput 部品を確認する。
    TEST(TransformInputTest, MinMaxCreateAndFromPartsRejectInvalidInputs)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        // 退化・反転・非有限の特徴量範囲は InvalidConfig で失敗する必要がある。
        EXPECT_EQ(MinMaxInput::create(1.0, 1.0).error().code(), GprErrorCode::InvalidConfig);
        EXPECT_EQ(MinMaxInput::create(2.0, 1.0).error().code(), GprErrorCode::InvalidConfig);
        EXPECT_EQ(MinMaxInput::create(nan, 1.0).error().code(), GprErrorCode::InvalidConfig);
        EXPECT_EQ(MinMaxInput::create(0.0, inf).error().code(), GprErrorCode::InvalidConfig);

        // 部品からの学習済み統計量再構築は空、不一致、NaN、および std <= 0 を拒否する必要がある。
        EXPECT_EQ(FittedStandardizeInput::from_parts({}, {}).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(FittedStandardizeInput::from_parts({0.0}, {1.0, 2.0}).error().code(), GprErrorCode::LengthMismatch);
        EXPECT_EQ(FittedStandardizeInput::from_parts({nan}, {1.0}).error().code(), GprErrorCode::NonFiniteInput);
        EXPECT_EQ(FittedStandardizeInput::from_parts({0.0}, {0.0}).error().code(), GprErrorCode::InvalidHyperparameter);

        EXPECT_EQ(FittedMinMaxInput::from_parts({}, {}, 0.0, 1.0).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(
            FittedMinMaxInput::from_parts({0.0}, {1.0, 2.0}, 0.0, 1.0).error().code(), GprErrorCode::LengthMismatch
        );
        EXPECT_EQ(
            FittedMinMaxInput::from_parts({0.0, 3.0}, {1.0, 2.0}, 0.0, 1.0).error().code(),
            GprErrorCode::InvalidHyperparameter
        );
        EXPECT_TRUE(FittedMinMaxInput::from_parts({0.0, 2.0}, {1.0, 2.0}, 0.0, 1.0).has_value());
    }

    /// @brief ユーザー定義 UnfittedInputTransform と既定の apply_into/persist フォールバックを検証する。
    /// @details persist_id()、persist_state_json() の既定 NotPersistable エラー、および
    /// 多態的 fit() + 既定の非インプレース apply_into()/inverse_apply_into() 往復を確認する。
    TEST(TransformInputTest, CustomTransformInterfaceAndDefaultIntoFallback)
    {
        UnfittedTimesTwo custom;
        EXPECT_EQ(custom.persist_id(), "test.times_two");
        // 明示的な永続化サポートを持たないカスタム変換は PersistErrorKind::NotPersistable を報告する。
        auto p_err = custom.persist_state_json();
        ASSERT_FALSE(p_err.has_value());
        EXPECT_EQ(p_err.error().code(), GprErrorCode::PersistFailed);
        EXPECT_EQ(p_err.error().persist_error_kind(), PersistErrorKind::NotPersistable);

        // 基底クラスの apply_into/inverse_apply_into フォールバックが適切にコピー・委譲することを検証する。
        const std::array<double, 4> x{1.0, 2.0, 3.0, 4.0};
        auto fitted = custom.fit(x, 2, 2);
        ASSERT_TRUE(fitted.has_value());
        std::array<double, 4> out{};
        ASSERT_TRUE((*fitted)->apply_into(x, 2, 2, out).has_value());
        EXPECT_DOUBLE_EQ(out[0], 2.0);
        EXPECT_DOUBLE_EQ(out[3], 8.0);
        std::array<double, 4> rec{};
        ASSERT_TRUE((*fitted)->inverse_apply_into(out, 2, 2, rec).has_value());
        EXPECT_EQ(rec, x);
    }

}  // namespace
