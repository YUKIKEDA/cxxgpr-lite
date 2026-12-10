// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-02, REQ-10, REQ-11, DES-01, DES-02, DES-18
/// @file target_test.cpp
/// @brief 組込みおよびカスタム目的変数前処理変換の単体テスト。
/// @details IdentityTarget、StandardizeTarget、MinMaxTarget の平均／分散／共分散の順・逆写像、
/// NaN を生まない定数目的変数の単位フォールバック、ゼロアロケーションホットパス、
/// 検証エラー優先順位、およびカスタム UnfittedTargetTransform 拡張を検証する。

#include "cxxgpr/transform/target.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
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
    /// @brief PersistErrorKind を無名テスト名前空間に導入する。
    using cxxgpr::PersistErrorKind;
    /// @brief 確保の AuditMode 列挙型を無名テスト名前空間に導入する。
    using cxxgpr::test_support::AuditMode;
    /// @brief RAII の NoAllocationScope ガードを無名テスト名前空間に導入する。
    using cxxgpr::test_support::NoAllocationScope;
    /// @brief FittedMinMaxTarget を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedMinMaxTarget;
    /// @brief FittedStandardizeTarget を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedStandardizeTarget;
    /// @brief FittedTargetTransform 基底インタフェースを無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedTargetTransform;
    /// @brief IdentityTarget を無名テスト名前空間に導入する。
    using cxxgpr::transform::IdentityTarget;
    /// @brief MinMaxTarget を無名テスト名前空間に導入する。
    using cxxgpr::transform::MinMaxTarget;
    /// @brief StandardizeTarget を無名テスト名前空間に導入する。
    using cxxgpr::transform::StandardizeTarget;
    /// @brief UnfittedTargetTransform 基底インタフェースを無名テスト名前空間に導入する。
    using cxxgpr::transform::UnfittedTargetTransform;

    /// @brief 目的変数変換アサーション全体で使用する浮動小数点比較許容誤差。
    constexpr double k_tol = 1e-12;

    /// @brief スケーリングなしで学習済みの標本平均だけ目的変数をシフトするテスト用学習済み目的変数変換。
    /// @details カスタム FittedTargetTransform の多態性と既定の inverse_transform_covariance() 委譲を
    /// テストするため、予測分散はスケールしない（単位ヤコビアン）。
    class FittedCenterY final : public FittedTargetTransform
    {
    public:
        /// @brief 指定された標本オフセットで平均中心化目的変数変換を構築する。
        /// @details transform() で減算し inverse_transform_mean() で加算して戻せるよう mean を保持する。
        /// @param[in] mean 学習目的変数の標本平均。
        explicit FittedCenterY(double mean) : mean_(mean) {}

        /// @brief y の全要素から学習済み平均をインプレースで減算する。
        /// @details 空スパンを GprErrorCode::EmptyInput で拒否する。
        /// @param[in,out] y 中心化する目的変数値の変更可能スパン。
        /// @return 成功時は空の expected、y が空なら EmptyInput。
        [[nodiscard]] std::expected<void, GprError> transform(std::span<double> y) const override
        {
            if (y.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            for (double& v : y)
            {
                v -= mean_;
            }
            return {};
        }

        /// @brief すべての予測平均要素に学習済み平均をインプレースで加算して戻す。
        /// @details 空スパンを GprErrorCode::EmptyInput で拒否する。
        /// @param[in,out] mean 標準化済み予測平均の変更可能スパン。
        /// @return 成功時は空の expected、mean が空なら EmptyInput。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean(std::span<double> mean) const override
        {
            if (mean.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            for (double& v : mean)
            {
                v += mean_;
            }
            return {};
        }

        /// @brief 平均中心化のヤコビアンは単位であるため予測分散を変更せずに残す。
        /// @details 空スパンを GprErrorCode::EmptyInput で拒否する。
        /// @param[in,out] var 予測分散の変更可能スパン。
        /// @return 成功時は空の expected、var が空なら EmptyInput。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance(std::span<double> var) const override
        {
            if (var.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            return {};
        }

        /// @brief この学習済み中心化変換を新しい unique_ptr にクローンする。
        /// @details クローンされたインスタンスでも mean_ を保持する。
        /// @return *this のヒープ確保コピー。
        [[nodiscard]] std::unique_ptr<FittedTargetTransform> clone() const override
        {
            return std::make_unique<FittedCenterY>(*this);
        }

    private:
        /// @brief transform() 中に減算される学習目的変数の標本平均。
        double mean_ = 0.0;
    };

    /// @brief 標本平均中心化の FittedCenterY を学習するテスト用未学習カスタム目的変数変換。
    /// @details 非空の目的変数スパンから標本平均を計算し、persist_state_json() は既定のまま残す。
    class UnfittedCenterY final : public UnfittedTargetTransform
    {
    public:
        /// @brief 標本目的変数平均を計算して FittedCenterY 変換を返す。
        /// @details 空スパンを GprErrorCode::EmptyInput で拒否する。
        /// @param[in] y 学習目的変数ベクトルスパン。
        /// @return unique_ptr で包んだ FittedCenterY、または y が空なら EmptyInput。
        [[nodiscard]] std::expected<std::unique_ptr<FittedTargetTransform>, GprError> fit(
            std::span<const double> y
        ) const override
        {
            if (y.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            double sum = 0.0;
            for (const double v : y)
            {
                sum += v;
            }
            return std::make_unique<FittedCenterY>(sum / static_cast<double>(y.size()));
        }

        /// @brief この未学習中心化変換を新しい unique_ptr にクローンする。
        /// @details 多態的な目的変数変換コンテナ内でのコピーを支える。
        /// @return *this のヒープ確保コピー。
        [[nodiscard]] std::unique_ptr<UnfittedTargetTransform> clone() const override
        {
            return std::make_unique<UnfittedCenterY>(*this);
        }
    };

    /// @brief IdentityTarget が目的変数、平均、分散、共分散を変更しないことを検証する。
    /// @details 順・逆の 4 操作すべてが orig の完全コピーを返すことを確認する。
    TEST(TransformTargetTest, IdentityLeavesTargetsAndPredictionsUnchanged)
    {
        const std::array<double, 3> orig{1.0, 2.0, 3.0};
        auto fitted = IdentityTarget{}.fit_typed(orig);
        ASSERT_TRUE(fitted.has_value());

        // 順変換およびすべての予測逆変換メソッドは厳密な無操作である必要がある。
        std::array<double, 3> buf = orig;
        ASSERT_TRUE(fitted->transform(buf).has_value());
        EXPECT_EQ(buf, orig);
        ASSERT_TRUE(fitted->inverse_transform_mean(buf).has_value());
        EXPECT_EQ(buf, orig);
        ASSERT_TRUE(fitted->inverse_transform_variance(buf).has_value());
        EXPECT_EQ(buf, orig);
        ASSERT_TRUE(fitted->inverse_transform_covariance(buf).has_value());
        EXPECT_EQ(buf, orig);
    }

    /// @brief StandardizeTarget が目的変数を中心化・スケーリングし分散／共分散を std^2 倍することを検証する。
    /// @details [1, 3, 5] に対する平均 3.0 および母標準偏差 sqrt(8/3)、transform() 後のゼロ平均・単位分散、
    /// 正確な平均往復、および分散・共分散の s^2 スケーリングを確認する。
    TEST(TransformTargetTest, StandardizeCentersScalesAndInvertsMeanVarianceCovariance)
    {
        const std::array<double, 3> y{1.0, 3.0, 5.0};
        auto fitted = StandardizeTarget{}.fit_typed(y);
        ASSERT_TRUE(fitted.has_value());
        const double s = fitted->std();
        EXPECT_NEAR(fitted->mean(), 3.0, k_tol);
        EXPECT_NEAR(s, std::sqrt(8.0 / 3.0), k_tol);

        // 変換後の目的変数は標本平均 0、標本母分散 1 を持つ必要がある。
        std::array<double, 3> z = y;
        ASSERT_TRUE(fitted->transform(z).has_value());
        EXPECT_NEAR((z[0] + z[1] + z[2]) / 3.0, 0.0, k_tol);
        EXPECT_NEAR(((z[0] * z[0]) + (z[1] * z[1]) + (z[2] * z[2])) / 3.0, 1.0, k_tol);

        ASSERT_TRUE(fitted->inverse_transform_mean(z).has_value());
        for (std::size_t i = 0; i < y.size(); ++i)
        {
            EXPECT_NEAR(z[i], y[i], k_tol);
        }

        // 予測分散と予測共分散はいずれも std^2 で二次的にスケールされる。
        std::array<double, 3> var{0.25, 1.0, 4.0};
        ASSERT_TRUE(fitted->inverse_transform_variance(var).has_value());
        EXPECT_NEAR(var[0], 0.25 * s * s, k_tol);
        EXPECT_NEAR(var[1], 1.0 * s * s, k_tol);
        EXPECT_NEAR(var[2], 4.0 * s * s, k_tol);

        std::array<double, 4> cov{1.0, 0.5, 0.5, 4.0};
        ASSERT_TRUE(fitted->inverse_transform_covariance(cov).has_value());
        EXPECT_NEAR(cov[0], 1.0 * s * s, k_tol);
        EXPECT_NEAR(cov[1], 0.5 * s * s, k_tol);
        EXPECT_NEAR(cov[2], 0.5 * s * s, k_tol);
        EXPECT_NEAR(cov[3], 4.0 * s * s, k_tol);
    }

    /// @brief 定数の学習目的変数が NaN を生まずに単位スケールへフォールバックすることを検証する。
    /// @details StandardizeTarget と MinMaxTarget の双方が定数 [4, 4, 4] を 0.0 に写像し、
    /// ゼロ除算なしで 4.0 に逆変換できることを確認する。
    TEST(TransformTargetTest, ConstantTargetsUseUnitFallbackWithoutNaN)
    {
        const std::array<double, 3> y{4.0, 4.0, 4.0};
        auto std_fitted = StandardizeTarget{}.fit_typed(y);
        ASSERT_TRUE(std_fitted.has_value());
        EXPECT_DOUBLE_EQ(std_fitted->mean(), 4.0);
        EXPECT_DOUBLE_EQ(std_fitted->std(), 1.0);

        // 定数目的変数は単位標準偏差フォールバックで 0.0 に中心化され、4.0 へ往復復元される。
        std::array<double, 3> z = y;
        ASSERT_TRUE(std_fitted->transform(z).has_value());
        EXPECT_DOUBLE_EQ(z[0], 0.0);
        ASSERT_TRUE(std_fitted->inverse_transform_mean(z).has_value());
        EXPECT_DOUBLE_EQ(z[0], 4.0);

        auto mm_fitted = MinMaxTarget{}.fit_typed(y);
        ASSERT_TRUE(mm_fitted.has_value());
        std::array<double, 3> zm = y;
        ASSERT_TRUE(mm_fitted->transform(zm).has_value());
        EXPECT_DOUBLE_EQ(zm[0], 0.0);
        ASSERT_TRUE(mm_fitted->inverse_transform_mean(zm).has_value());
        EXPECT_DOUBLE_EQ(zm[0], 4.0);
    }

    /// @brief MinMaxTarget のカスタム範囲スケーリング、平均逆変換、ヤコビアン分散スケーリングを検証する。
    /// @details [1, 3, 5] を [-1, 1]（ヤコビアン dy/dz = 4 / 2 = 2）に写像し、inverse_transform_mean_into と
    /// inverse_transform_variance_into（scale^2 = 4）を確認する。
    TEST(TransformTargetTest, MinMaxScalesAndInvertsMeanAndVariance)
    {
        const std::array<double, 3> y{1.0, 3.0, 5.0};
        auto spec = MinMaxTarget::create(-1.0, 1.0);
        ASSERT_TRUE(spec.has_value());
        auto fitted = spec->fit_typed(y);
        ASSERT_TRUE(fitted.has_value());
        EXPECT_DOUBLE_EQ(fitted->min(), 1.0);
        EXPECT_DOUBLE_EQ(fitted->max(), 5.0);

        std::array<double, 3> z{};
        ASSERT_TRUE(fitted->transform_into(y, z).has_value());
        EXPECT_NEAR(z[0], -1.0, k_tol);
        EXPECT_NEAR(z[1], 0.0, k_tol);
        EXPECT_NEAR(z[2], 1.0, k_tol);

        std::array<double, 3> rec{};
        ASSERT_TRUE(fitted->inverse_transform_mean_into(z, rec).has_value());
        for (std::size_t i = 0; i < y.size(); ++i)
        {
            EXPECT_NEAR(rec[i], y[i], k_tol);
        }

        // data_span = 4, out_span = 2 -> scale = 2 -> scale^2 = 4
        const std::array<double, 2> var_in{1.0, 0.25};
        std::array<double, 2> var_out{};
        ASSERT_TRUE(fitted->inverse_transform_variance_into(var_in, var_out).has_value());
        EXPECT_NEAR(var_out[0], 4.0, k_tol);
        EXPECT_NEAR(var_out[1], 1.0, k_tol);
    }

    /// @brief 組込みの IdentityTarget、StandardizeTarget、MinMaxTarget がヒープ確保ゼロであることを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内でインプレース・非インプレース計 8 操作を実行し、
    /// delta_allocations() == 0 を確認する。
    TEST(TransformTargetTest, HotPathZeroAllocationForBuiltins)
    {
        const std::array<double, 3> y{1.0, 3.0, 5.0};
        auto id = IdentityTarget{}.fit(y);
        auto st = StandardizeTarget{}.fit(y);
        auto mm = MinMaxTarget{}.fit(y);
        ASSERT_TRUE(id.has_value());
        ASSERT_TRUE(st.has_value());
        ASSERT_TRUE(mm.has_value());

        // すべての学習済み組込み目的変数写像について FittedTargetTransform の 8 操作すべてを監査する。
        std::array<double, 3> mut_buf = y;
        std::array<double, 3> out_buf{};
        for (const auto* map : {id->get(), st->get(), mm->get()})
        {
            const NoAllocationScope audit(AuditMode::CppOnly);
            ASSERT_TRUE(map->transform(mut_buf).has_value());
            ASSERT_TRUE(map->inverse_transform_mean(mut_buf).has_value());
            ASSERT_TRUE(map->inverse_transform_variance(mut_buf).has_value());
            ASSERT_TRUE(map->inverse_transform_covariance(mut_buf).has_value());
            ASSERT_TRUE(map->transform_into(y, out_buf).has_value());
            ASSERT_TRUE(map->inverse_transform_mean_into(out_buf, mut_buf).has_value());
            ASSERT_TRUE(map->inverse_transform_variance_into(out_buf, mut_buf).has_value());
            ASSERT_TRUE(map->inverse_transform_covariance_into(out_buf, mut_buf).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief 目的変数検証の優先順位および不正なファクトリ／from_parts 引数を検証する負の対照テスト。
    /// @details EmptyInput > LengthMismatch > NonFiniteInput の順序に加え、create() と from_parts() 全体での
    /// InvalidConfig および InvalidHyperparameter 検査を確認する。
    TEST(TransformTargetTest, RejectsInvalidInputsInOrder)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        // 空および非有限の目的変数配列は fit_typed() 中に失敗する。
        EXPECT_EQ(IdentityTarget{}.fit_typed({}).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(StandardizeTarget{}.fit_typed({}).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(MinMaxTarget{}.fit_typed({}).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(
            StandardizeTarget{}.fit_typed(std::array<double, 2>{1.0, nan}).error().code(), GprErrorCode::NonFiniteInput
        );
        EXPECT_EQ(IdentityTarget{}.fit_typed(std::array<double, 1>{inf}).error().code(), GprErrorCode::NonFiniteInput);

        auto fitted = StandardizeTarget{}.fit_typed(std::array<double, 2>{1.0, 3.0});
        ASSERT_TRUE(fitted.has_value());

        std::array<double, 2> bad_y{1.0, nan};
        std::array<double, 1> short_out{};
        std::array<double, 2> good_out{};

        // EmptyInput -> LengthMismatch -> NonFiniteInput
        EXPECT_EQ(fitted->transform_into({}, short_out).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(fitted->transform_into(bad_y, short_out).error().code(), GprErrorCode::LengthMismatch);
        EXPECT_EQ(fitted->transform_into(bad_y, good_out).error().code(), GprErrorCode::NonFiniteInput);

        EXPECT_EQ(MinMaxTarget::create(1.0, 0.0).error().code(), GprErrorCode::InvalidConfig);
        EXPECT_EQ(MinMaxTarget::create(nan, 1.0).error().code(), GprErrorCode::InvalidConfig);

        EXPECT_EQ(FittedStandardizeTarget::from_parts(0.0, 0.0).error().code(), GprErrorCode::InvalidHyperparameter);
        EXPECT_EQ(FittedStandardizeTarget::from_parts(nan, 1.0).error().code(), GprErrorCode::NonFiniteInput);
        EXPECT_EQ(
            FittedMinMaxTarget::from_parts(2.0, 1.0, 0.0, 1.0).error().code(), GprErrorCode::InvalidHyperparameter
        );
    }

    /// @brief カスタム UnfittedTargetTransform / FittedTargetTransform の多態性と往復を検証する。
    /// @details persist_state_json() の既定 NotPersistable エラーを確認し、
    /// transform_into() と inverse_transform_mean_into() が [1, 3] を中心化・復元することを検証する。
    TEST(TransformTargetTest, CustomTargetInterfaceWorks)
    {
        UnfittedCenterY custom;
        // シリアライズ上書きを持たないカスタム目的変数変換は PersistErrorKind::NotPersistable を報告する。
        EXPECT_EQ(custom.persist_state_json().error().persist_error_kind(), PersistErrorKind::NotPersistable);
        const std::array<double, 2> y{1.0, 3.0};
        auto fitted = custom.fit(y);
        ASSERT_TRUE(fitted.has_value());
        std::array<double, 2> out{};
        ASSERT_TRUE((*fitted)->transform_into(y, out).has_value());
        EXPECT_DOUBLE_EQ(out[0], -1.0);
        EXPECT_DOUBLE_EQ(out[1], 1.0);
        std::array<double, 2> rec{};
        ASSERT_TRUE((*fitted)->inverse_transform_mean_into(out, rec).has_value());
        EXPECT_EQ(rec, y);
    }

}  // namespace
