// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-02, REQ-03, REQ-10, REQ-11, DES-01, DES-02, DES-18
/// @file pipeline_test.cpp
/// @brief 逐次的な入力および目的変数前処理パイプラインの単体テスト。
/// @details 空の恒等パイプライン、多段 MinMax->Standardize の入力・目的変数合成、
/// 正確な往復変換および分散／共分散スケーリング、ディープコピー／クローンセマンティクス、
/// ゼロアロケーションホットパス、および入力エラー順序を検証する。

#include "cxxgpr/transform/pipeline.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "allocation_audit.hpp"
#include "small_stack.hpp"

namespace
{

    /// @brief GprErrorCode を無名テスト名前空間に導入する。
    using cxxgpr::GprErrorCode;
    /// @brief 確保の AuditMode 列挙型を無名テスト名前空間に導入する。
    using cxxgpr::test_support::AuditMode;
    /// @brief RAII の NoAllocationScope ガードを無名テスト名前空間に導入する。
    using cxxgpr::test_support::NoAllocationScope;
    /// @brief FittedPipeline を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedPipeline;
    /// @brief FittedTargetPipeline を無名テスト名前空間に導入する。
    using cxxgpr::transform::FittedTargetPipeline;
    /// @brief MinMaxInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::MinMaxInput;
    /// @brief MinMaxTarget を無名テスト名前空間に導入する。
    using cxxgpr::transform::MinMaxTarget;
    /// @brief Pipeline を無名テスト名前空間に導入する。
    using cxxgpr::transform::Pipeline;
    /// @brief StandardizeInput を無名テスト名前空間に導入する。
    using cxxgpr::transform::StandardizeInput;
    /// @brief StandardizeTarget を無名テスト名前空間に導入する。
    using cxxgpr::transform::StandardizeTarget;
    /// @brief TargetPipeline を無名テスト名前空間に導入する。
    using cxxgpr::transform::TargetPipeline;

    /// @brief パイプラインアサーション全体で使用する浮動小数点比較許容誤差。
    constexpr double k_tol = 1e-10;

    /// @brief 空の入力 Pipeline がデータを変更しない恒等変換として学習されることを検証する。
    /// @details empty() == true、size() == 0、および apply() / inverse_apply() を通じた
    /// 無変更往復を確認する。
    TEST(TransformPipelineTest, EmptyInputPipelineIsIdentity)
    {
        const std::array<double, 4> orig{1.0, 2.0, 3.0, 4.0};
        const Pipeline empty;
        EXPECT_TRUE(empty.empty());
        EXPECT_EQ(empty.size(), 0U);

        // 空のパイプラインを学習すると空の恒等 FittedPipeline が生成される。
        auto fitted = empty.fit_typed(orig, 2, 2);
        ASSERT_TRUE(fitted.has_value());
        EXPECT_TRUE(fitted->empty());

        std::array<double, 4> x = orig;
        ASSERT_TRUE(fitted->apply(x, 2, 2).has_value());
        EXPECT_EQ(x, orig);
        ASSERT_TRUE(fitted->inverse_apply(x, 2, 2).has_value());
        EXPECT_EQ(x, orig);
    }

    /// @brief 逐次的な MinMaxInput->StandardizeInput が段階的に学習され往復変換できることを検証する。
    /// @details オラクルとして生入力に MinMaxInput、その出力に StandardizeInput を学習し、
    /// インプレースおよび非インプレースの Pipeline apply/inverse 一致を確認する。
    TEST(TransformPipelineTest, InputMinMaxThenStandardizeMatchesManualAndRoundTrips)
    {
        const std::array<double, 6> x{0.0, 2.0, 4.0, 1.0, 3.0, 5.0};
        auto pipeline = Pipeline().then(MinMaxInput{}).then(StandardizeInput{});
        EXPECT_EQ(pipeline.size(), 2U);
        EXPECT_FALSE(pipeline.empty());

        auto fitted = pipeline.fit_typed(x, 3, 2);
        ASSERT_TRUE(fitted.has_value());
        EXPECT_EQ(fitted->size(), 2U);

        // 正解参照パイプラインとして MinMax に続けて Standardize を手動合成する。
        auto mm = MinMaxInput{}.fit_typed(x, 3, 2);
        ASSERT_TRUE(mm.has_value());
        std::array<double, 6> mid = x;
        ASSERT_TRUE(mm->apply(mid, 3, 2).has_value());
        auto st = StandardizeInput{}.fit_typed(mid, 3, 2);
        ASSERT_TRUE(st.has_value());
        std::array<double, 6> expected = mid;
        ASSERT_TRUE(st->apply(expected, 3, 2).has_value());

        // 順パイプラインは手動の逐次適用と一致し、逆変換は逆順に戻る必要がある。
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

    /// @brief 空の TargetPipeline が目的変数、平均、分散、共分散を変更しないことを検証する。
    /// @details 未学習・学習済み双方のターゲットパイプラインで empty() == true を確認し、
    /// 順／逆の 4 操作すべてが厳密な無操作であることを確認する。
    TEST(TransformPipelineTest, EmptyTargetPipelineIsIdentity)
    {
        const std::array<double, 2> orig{1.0, 2.0};
        const TargetPipeline empty;
        EXPECT_TRUE(empty.empty());
        auto fitted = empty.fit_typed(orig);
        ASSERT_TRUE(fitted.has_value());
        EXPECT_TRUE(fitted->empty());

        // すべての順変換・逆変換操作が orig を未変更のまま保持する必要がある。
        std::array<double, 2> y = orig;
        ASSERT_TRUE(fitted->transform(y).has_value());
        EXPECT_EQ(y, orig);
        ASSERT_TRUE(fitted->inverse_transform_mean(y).has_value());
        EXPECT_EQ(y, orig);
        ASSERT_TRUE(fitted->inverse_transform_variance(y).has_value());
        EXPECT_EQ(y, orig);
        ASSERT_TRUE(fitted->inverse_transform_covariance(y).has_value());
        EXPECT_EQ(y, orig);
    }

    /// @brief TargetPipeline の逐次 MinMaxTarget->StandardizeTarget とヤコビアンスケーリングを検証する。
    /// @details 逐次的な順／逆平均往復と、予測分散および共分散が積ヤコビアンの二乗
    /// (s * (max - min))^2 でスケールされることを確認する。
    TEST(TransformPipelineTest, TargetMinMaxThenStandardizeRoundTrips)
    {
        const std::array<double, 3> y{1.0, 3.0, 5.0};
        auto pipeline = TargetPipeline().then(MinMaxTarget{}).then(StandardizeTarget{});
        EXPECT_EQ(pipeline.size(), 2U);

        auto fitted = pipeline.fit_typed(y);
        ASSERT_TRUE(fitted.has_value());

        // 各段を逐次学習して正確な合成順変換値とスケール係数を得る。
        auto mm = MinMaxTarget{}.fit_typed(y);
        ASSERT_TRUE(mm.has_value());
        std::array<double, 3> mid = y;
        ASSERT_TRUE(mm->transform(mid).has_value());
        auto st = StandardizeTarget{}.fit_typed(mid);
        ASSERT_TRUE(st.has_value());
        std::array<double, 3> expected = mid;
        ASSERT_TRUE(st->transform(expected).has_value());

        std::array<double, 3> got = y;
        ASSERT_TRUE(fitted->transform(got).has_value());
        for (std::size_t i = 0; i < y.size(); ++i)
        {
            EXPECT_NEAR(got[i], expected[i], k_tol);
        }

        ASSERT_TRUE(fitted->inverse_transform_mean(got).has_value());
        for (std::size_t i = 0; i < y.size(); ++i)
        {
            EXPECT_NEAR(got[i], y[i], k_tol);
        }

        // 合成逆ヤコビアン dy/dz は s * (max - min) に等しいため、分散は (dy/dz)^2 倍される。
        const double s = st->std();
        const double mm_scale = mm->max() - mm->min();
        const double scale2 = (s * mm_scale) * (s * mm_scale);

        std::array<double, 2> var{1.0, 0.25};
        ASSERT_TRUE(fitted->inverse_transform_variance(var).has_value());
        EXPECT_NEAR(var[0], 1.0 * scale2, k_tol);
        EXPECT_NEAR(var[1], 0.25 * scale2, k_tol);

        std::array<double, 2> cov_out{};
        ASSERT_TRUE(fitted->inverse_transform_covariance_into(std::array<double, 2>{1.0, 0.25}, cov_out).has_value());
        EXPECT_NEAR(cov_out[0], 1.0 * scale2, k_tol);
        EXPECT_NEAR(cov_out[1], 0.25 * scale2, k_tol);
    }

    /// @brief 未学習および学習済みパイプラインのコピーが独立したステップ列を保持することを検証する。
    /// @details コピーした Pipeline / TargetPipeline に追加ステップを加えても元を変更しないこと、
    /// および FittedPipeline / FittedTargetPipeline のコピー代入を検証する。
    TEST(TransformPipelineTest, CloneAndCopyPreserveSteps)
    {
        auto p = Pipeline().then(MinMaxInput{}).then(StandardizeInput{});
        Pipeline p_copy(p);
        // p_copy に 3 つ目のステップを追加しても p のサイズは 2 のまま残る必要がある。
        p_copy.then(MinMaxInput{});
        EXPECT_EQ(p.size(), 2U);
        EXPECT_EQ(p_copy.size(), 3U);

        auto q = TargetPipeline().then(MinMaxTarget{}).then(StandardizeTarget{});
        TargetPipeline q_copy(q);
        q_copy.then(MinMaxTarget{});
        EXPECT_EQ(q.size(), 2U);
        EXPECT_EQ(q_copy.size(), 3U);

        // 学習済みパイプラインの値コピー代入がステップ数を正しく保持することを検証する。
        auto fp = p.fit_typed(std::array<double, 4>{0.0, 1.0, 2.0, 3.0}, 2, 2);
        ASSERT_TRUE(fp.has_value());
        FittedPipeline fp_copy;
        fp_copy = *fp;
        EXPECT_EQ(fp_copy.size(), 2U);

        auto fq = q.fit_typed(std::array<double, 2>{1.0, 3.0});
        ASSERT_TRUE(fq.has_value());
        FittedTargetPipeline fq_copy;
        fq_copy = *fq;
        EXPECT_EQ(fq_copy.size(), 2U);
    }

    /// @brief FittedPipeline および FittedTargetPipeline がヒープ確保ゼロで実行されることを検証する。
    /// @details AuditMode::CppOnly の NoAllocationScope 内で 2 段入力・目的変数パイプラインの
    /// すべてのインプレースおよび非インプレースメソッドを監査し、確保増分ゼロを表明する。
    TEST(TransformPipelineTest, HotPathZeroAllocationForPipelines)
    {
        const std::array<double, 6> x{0.0, 2.0, 4.0, 1.0, 3.0, 5.0};
        auto fp = Pipeline().then(MinMaxInput{}).then(StandardizeInput{}).fit_typed(x, 3, 2);
        ASSERT_TRUE(fp.has_value());

        // NoAllocationScope 内で FittedPipeline の順／逆 4 メソッドすべてを監査する。
        std::array<double, 6> x_mut = x;
        std::array<double, 6> x_out{};
        {
            const NoAllocationScope audit(AuditMode::CppOnly);
            ASSERT_TRUE(fp->apply(x_mut, 3, 2).has_value());
            ASSERT_TRUE(fp->inverse_apply(x_mut, 3, 2).has_value());
            ASSERT_TRUE(fp->apply_into(x, 3, 2, x_out).has_value());
            ASSERT_TRUE(fp->inverse_apply_into(x_out, 3, 2, x_mut).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }

        // NoAllocationScope 内で FittedTargetPipeline の平均・分散・共分散計 8 メソッドすべてを監査する。
        const std::array<double, 3> y{1.0, 3.0, 5.0};
        auto fq = TargetPipeline().then(MinMaxTarget{}).then(StandardizeTarget{}).fit_typed(y);
        ASSERT_TRUE(fq.has_value());

        std::array<double, 3> y_mut = y;
        std::array<double, 3> y_out{};
        {
            const NoAllocationScope audit(AuditMode::CppOnly);
            ASSERT_TRUE(fq->transform(y_mut).has_value());
            ASSERT_TRUE(fq->inverse_transform_mean(y_mut).has_value());
            ASSERT_TRUE(fq->inverse_transform_variance(y_mut).has_value());
            ASSERT_TRUE(fq->inverse_transform_covariance(y_mut).has_value());
            ASSERT_TRUE(fq->transform_into(y, y_out).has_value());
            ASSERT_TRUE(fq->inverse_transform_mean_into(y_out, y_mut).has_value());
            ASSERT_TRUE(fq->inverse_transform_variance_into(y_out, y_mut).has_value());
            ASSERT_TRUE(fq->inverse_transform_covariance_into(y_out, y_mut).has_value());
            EXPECT_EQ(audit.delta_allocations(), 0U);
        }
    }

    /// @brief パイプラインで空入力および非有限入力が順序通りに失敗することを検証する負の対照テスト。
    /// @details Pipeline および TargetPipeline の双方で EmptyInput と NonFiniteInput の拒否を確認する。
    TEST(TransformPipelineTest, RejectsInvalidInputsInOrder)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        // 空のパイプラインでも恒等学習済みオブジェクトを返す前に入力スパンを検証する必要がある。
        EXPECT_EQ(Pipeline{}.fit_typed({}, 0, 1).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(
            Pipeline{}.fit_typed(std::array<double, 2>{1.0, nan}, 1, 2).error().code(), GprErrorCode::NonFiniteInput
        );

        EXPECT_EQ(TargetPipeline{}.fit_typed({}).error().code(), GprErrorCode::EmptyInput);
        EXPECT_EQ(TargetPipeline{}.fit_typed(std::array<double, 1>{inf}).error().code(), GprErrorCode::NonFiniteInput);
    }

    /// @brief 深さ 128 の入れ子 Pipeline / TargetPipeline の学習、適用、逆変換、破棄が小さなスタックに
    /// 収まることを検証する。
    TEST(TransformPipelineTest, DeepNestedPipelinesFitApplyAndDestroyInSmallStack)
    {
        // Spec: REQ-02, REQ-03
        const bool ran = cxxgpr::test_support::run_with_stack_size(
            cxxgpr::test_support::deep_model_stack_bytes(), []()
        {
            Pipeline pipe;
            pipe.then(StandardizeInput{});
            TargetPipeline tpipe;
            tpipe.then(StandardizeTarget{});
            for (int depth = 1; depth < 128; ++depth)
            {
                Pipeline outer;
                outer.then(pipe);
                pipe = std::move(outer);

                TargetPipeline t_outer;
                t_outer.then(tpipe);
                tpipe = std::move(t_outer);
            }

            std::array<double, 6> x{1.0, 2.0, 3.0, -1.0, 0.5, 2.5};
            const auto fitted_in = pipe.fit_typed(x, 3, 2);
            ASSERT_TRUE(fitted_in.has_value());
            std::array<double, 6> x_buf = x;
            ASSERT_TRUE(fitted_in->apply(x_buf, 3, 2).has_value());
            ASSERT_TRUE(fitted_in->inverse_apply(x_buf, 3, 2).has_value());
            for (std::size_t i = 0; i < x.size(); ++i)
            {
                EXPECT_NEAR(x_buf[i], x[i], 1e-12);
            }

            std::array<double, 3> y{2.0, 4.0, 6.0};
            const auto fitted_tgt = tpipe.fit_typed(y);
            ASSERT_TRUE(fitted_tgt.has_value());
            std::array<double, 3> y_buf = y;
            ASSERT_TRUE(fitted_tgt->transform(y_buf).has_value());
            ASSERT_TRUE(fitted_tgt->inverse_transform_mean(y_buf).has_value());
            for (std::size_t i = 0; i < y.size(); ++i)
            {
                EXPECT_NEAR(y_buf[i], y[i], 1e-12);
            }
        }
        );
        ASSERT_TRUE(ran);
    }

    /// @brief 内部検証なしで任意に NaN を書き込むカスタム学習済み入力変換。
    class CustomFittedInput final : public cxxgpr::transform::FittedInputTransform
    {
    public:
        /// @brief テスト変換を構築する。
        /// @param[in] emit_nan true なら要素 0 に quiet NaN を書き込み、false なら無検証の恒等変換として動作する。
        explicit CustomFittedInput(bool emit_nan) noexcept : emit_nan_(emit_nan) {}

        /// @brief 変換をインプレースで適用する。
        /// @param[in,out] x 特徴量行列バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply(
            std::span<double> x, std::size_t /*n_rows*/, std::size_t /*n_cols*/
        ) const override
        {
            if (emit_nan_)
            {
                x[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 変換を非インプレースで out に適用する。
        /// @param[in] x 読み取り専用入力行列バッファ。
        /// @param[out] out 出力行列バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> apply_into(
            std::span<const double> x, std::size_t /*n_rows*/, std::size_t /*n_cols*/, std::span<double> out
        ) const override
        {
            std::ranges::copy(x, out.begin());
            if (emit_nan_)
            {
                out[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆変換をインプレースで適用する。
        /// @param[in,out] x 変換済み特徴量行列バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_apply(
            std::span<double> x, std::size_t /*n_rows*/, std::size_t /*n_cols*/
        ) const override
        {
            if (emit_nan_)
            {
                x[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆変換を非インプレースで out に適用する。
        /// @param[in] x 読み取り専用の変換済み特徴量行列バッファ。
        /// @param[out] out 出力行列バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_apply_into(
            std::span<const double> x, std::size_t /*n_rows*/, std::size_t /*n_cols*/, std::span<double> out
        ) const override
        {
            std::ranges::copy(x, out.begin());
            if (emit_nan_)
            {
                out[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief この変換をクローンする。
        /// @return 所有権付きディープコピー。
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::FittedInputTransform> clone() const override
        {
            return std::make_unique<CustomFittedInput>(*this);
        }

    private:
        /// @brief 要素 0 に quiet NaN を出力するかどうか。
        bool emit_nan_{false};
    };

    /// @brief 入力を検証せずに CustomFittedInput を返すカスタム未学習入力変換。
    class CustomUnfittedInput final : public cxxgpr::transform::UnfittedInputTransform
    {
    public:
        /// @brief 未学習テスト変換を構築する。
        /// @param[in] emit_nan 学習済み変換へ引き渡されるフラグ。
        explicit CustomUnfittedInput(bool emit_nan) noexcept : emit_nan_(emit_nan) {}

        /// @brief x を検査せずに CustomFittedInput を返す。
        /// @return 学習済み変換ポインタ。
        [[nodiscard]] std::expected<std::unique_ptr<cxxgpr::transform::FittedInputTransform>, cxxgpr::GprError> fit(
            std::span<const double> /*x*/, std::size_t /*n_rows*/, std::size_t /*n_cols*/
        ) const override
        {
            return std::make_unique<CustomFittedInput>(emit_nan_);
        }

        /// @brief この未学習変換をクローンする。
        /// @return 所有権付きディープコピー。
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::UnfittedInputTransform> clone() const override
        {
            return std::make_unique<CustomUnfittedInput>(*this);
        }

    private:
        /// @brief 学習済み変換が quiet NaN を出力するかどうか。
        bool emit_nan_{false};
    };

    /// @brief 内部検証なしで任意に NaN を書き込むカスタム学習済み目的変数変換。
    class CustomFittedTarget final : public cxxgpr::transform::FittedTargetTransform
    {
    public:
        /// @brief テスト目的変数変換を構築する。
        /// @param[in] emit_nan true なら要素 0 に quiet NaN を書き込み、false なら無検証の恒等変換として動作する。
        explicit CustomFittedTarget(bool emit_nan) noexcept : emit_nan_(emit_nan) {}

        /// @brief 目的変数変換をインプレースで適用する。
        /// @param[in,out] y 目的変数バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> transform(std::span<double> y) const override
        {
            if (emit_nan_)
            {
                y[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 目的変数変換を非インプレースで out に適用する。
        /// @param[in] y 読み取り専用目的変数バッファ。
        /// @param[out] out 出力バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> transform_into(
            std::span<const double> y, std::span<double> out
        ) const override
        {
            std::ranges::copy(y, out.begin());
            if (emit_nan_)
            {
                out[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆平均変換をインプレースで適用する。
        /// @param[in,out] mean 予測平均バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_mean(
            std::span<double> mean
        ) const override
        {
            if (emit_nan_)
            {
                mean[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆平均変換を非インプレースで out に適用する。
        /// @param[in] mean 読み取り専用予測平均バッファ。
        /// @param[out] out 出力バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_mean_into(
            std::span<const double> mean, std::span<double> out
        ) const override
        {
            std::ranges::copy(mean, out.begin());
            if (emit_nan_)
            {
                out[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆分散変換をインプレースで適用する。
        /// @param[in,out] var 予測分散バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_variance(
            std::span<double> var
        ) const override
        {
            if (emit_nan_)
            {
                var[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆分散変換を非インプレースで out に適用する。
        /// @param[in] var 読み取り専用予測分散バッファ。
        /// @param[out] out 出力バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_variance_into(
            std::span<const double> var, std::span<double> out
        ) const override
        {
            std::ranges::copy(var, out.begin());
            if (emit_nan_)
            {
                out[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆共分散変換をインプレースで適用する。
        /// @param[in,out] cov 予測共分散バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_covariance(
            std::span<double> cov
        ) const override
        {
            if (emit_nan_)
            {
                cov[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief 逆共分散変換を非インプレースで out に適用する。
        /// @param[in] cov 読み取り専用予測共分散バッファ。
        /// @param[out] out 出力バッファ。
        /// @return 空の expected。
        [[nodiscard]] std::expected<void, cxxgpr::GprError> inverse_transform_covariance_into(
            std::span<const double> cov, std::span<double> out
        ) const override
        {
            std::ranges::copy(cov, out.begin());
            if (emit_nan_)
            {
                out[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return {};
        }

        /// @brief この目的変数変換をクローンする。
        /// @return 所有権付きディープコピー。
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::FittedTargetTransform> clone() const override
        {
            return std::make_unique<CustomFittedTarget>(*this);
        }

    private:
        /// @brief 要素 0 に quiet NaN を出力するかどうか。
        bool emit_nan_{false};
    };

    /// @brief 入力を検証せずに CustomFittedTarget を返すカスタム未学習目的変数変換。
    class CustomUnfittedTarget final : public cxxgpr::transform::UnfittedTargetTransform
    {
    public:
        /// @brief 未学習テスト目的変数変換を構築する。
        /// @param[in] emit_nan 学習済み目的変数変換へ引き渡されるフラグ。
        explicit CustomUnfittedTarget(bool emit_nan) noexcept : emit_nan_(emit_nan) {}

        /// @brief y を検査せずに CustomFittedTarget を返す。
        /// @return 学習済み目的変数変換ポインタ。
        [[nodiscard]] std::expected<std::unique_ptr<cxxgpr::transform::FittedTargetTransform>, cxxgpr::GprError> fit(
            std::span<const double> /*y*/
        ) const override
        {
            return std::make_unique<CustomFittedTarget>(emit_nan_);
        }

        /// @brief この未学習目的変数変換をクローンする。
        /// @return 所有権付きディープコピー。
        [[nodiscard]] std::unique_ptr<cxxgpr::transform::UnfittedTargetTransform> clone() const override
        {
            return std::make_unique<CustomUnfittedTarget>(*this);
        }

    private:
        /// @brief 学習済み変換が quiet NaN を出力するかどうか。
        bool emit_nan_{false};
    };

    /// @brief 平坦化後も入れ子パイプライン境界が非有限の中間出力を拒否し続けることを検証する。
    /// @details カスタムステップが空またはカスタムの入れ子パイプラインの前に NaN を出力したときの
    /// fit および apply/inverse 経路の双方をガードする。
    TEST(TransformPipelineTest, NestedPipelineBoundariesRejectNonFiniteIntermediateOutputs)
    {
        // Spec: REQ-02, REQ-03, REQ-10
        const std::array<double, 4> x_src{1.0, 2.0, 3.0, 4.0};
        const std::array<double, 3> y_src{1.0, 2.0, 3.0};

        // 1. Fit 段階: 空またはパススルー入れ子パイプラインの前に出力された NaN は NonFiniteInput で失敗する必要がある。
        {
            const auto res_empty = Pipeline{}.then(CustomUnfittedInput{true}).then(Pipeline{}).fit_typed(x_src, 2, 2);
            ASSERT_FALSE(res_empty.has_value());
            EXPECT_EQ(res_empty.error().code(), GprErrorCode::NonFiniteInput);

            const auto res_nested = Pipeline{}
                                        .then(CustomUnfittedInput{true})
                                        .then(Pipeline{}.then(CustomUnfittedInput{false}))
                                        .fit_typed(x_src, 2, 2);
            ASSERT_FALSE(res_nested.has_value());
            EXPECT_EQ(res_nested.error().code(), GprErrorCode::NonFiniteInput);

            const auto tres_empty =
                TargetPipeline{}.then(CustomUnfittedTarget{true}).then(TargetPipeline{}).fit_typed(y_src);
            ASSERT_FALSE(tres_empty.has_value());
            EXPECT_EQ(tres_empty.error().code(), GprErrorCode::NonFiniteInput);

            const auto tres_nested = TargetPipeline{}
                                         .then(CustomUnfittedTarget{true})
                                         .then(TargetPipeline{}.then(CustomUnfittedTarget{false}))
                                         .fit_typed(y_src);
            ASSERT_FALSE(tres_nested.has_value());
            EXPECT_EQ(tres_nested.error().code(), GprErrorCode::NonFiniteInput);
        }

        // 2. FittedPipeline の順／逆境界検証。
        {
            auto make_input_pair = [](std::unique_ptr<cxxgpr::transform::FittedInputTransform> first,
                                       std::unique_ptr<cxxgpr::transform::FittedInputTransform> second)
            {
                std::vector<std::unique_ptr<cxxgpr::transform::FittedInputTransform>> steps;
                steps.push_back(std::move(first));
                steps.push_back(std::move(second));
                return FittedPipeline(std::move(steps));
            };

            std::vector<std::unique_ptr<cxxgpr::transform::FittedInputTransform>> pass_steps;
            pass_steps.push_back(std::make_unique<CustomFittedInput>(false));
            const FittedPipeline nested_pass(std::move(pass_steps));

            const FittedPipeline fwd_empty =
                make_input_pair(std::make_unique<CustomFittedInput>(true), std::make_unique<FittedPipeline>());
            const FittedPipeline fwd_pass =
                make_input_pair(std::make_unique<CustomFittedInput>(true), nested_pass.clone());

            for (const FittedPipeline* pipe : {&fwd_empty, &fwd_pass})
            {
                std::array<double, 4> x_mut = x_src;
                std::array<double, 4> x_out{};
                const auto r_apply = pipe->apply(x_mut, 2, 2);
                ASSERT_FALSE(r_apply.has_value());
                EXPECT_EQ(r_apply.error().code(), GprErrorCode::NonFiniteInput);

                const auto r_into = pipe->apply_into(x_src, 2, 2, x_out);
                ASSERT_FALSE(r_into.has_value());
                EXPECT_EQ(r_into.error().code(), GprErrorCode::NonFiniteInput);
            }

            const FittedPipeline inv_empty =
                make_input_pair(std::make_unique<FittedPipeline>(), std::make_unique<CustomFittedInput>(true));
            const FittedPipeline inv_pass =
                make_input_pair(nested_pass.clone(), std::make_unique<CustomFittedInput>(true));

            for (const FittedPipeline* pipe : {&inv_empty, &inv_pass})
            {
                std::array<double, 4> x_mut = x_src;
                std::array<double, 4> x_out{};
                const auto r_inv = pipe->inverse_apply(x_mut, 2, 2);
                ASSERT_FALSE(r_inv.has_value());
                EXPECT_EQ(r_inv.error().code(), GprErrorCode::NonFiniteInput);

                const auto r_inv_into = pipe->inverse_apply_into(x_src, 2, 2, x_out);
                ASSERT_FALSE(r_inv_into.has_value());
                EXPECT_EQ(r_inv_into.error().code(), GprErrorCode::NonFiniteInput);
            }

            // 入れ子のみの空 FittedPipeline でも *_into 呼び出しでは x を out へコピーする必要がある。
            std::vector<std::unique_ptr<cxxgpr::transform::FittedInputTransform>> nested_empty_steps;
            nested_empty_steps.push_back(std::make_unique<FittedPipeline>());
            const FittedPipeline only_nested_empty(std::move(nested_empty_steps));
            std::array<double, 4> x_out{};
            ASSERT_TRUE(only_nested_empty.apply_into(x_src, 2, 2, x_out).has_value());
            EXPECT_EQ(x_out, x_src);
            x_out.fill(0.0);
            ASSERT_TRUE(only_nested_empty.inverse_apply_into(x_src, 2, 2, x_out).has_value());
            EXPECT_EQ(x_out, x_src);
        }

        // 3. FittedTargetPipeline の順／逆境界検証。
        {
            auto make_target_pair = [](std::unique_ptr<cxxgpr::transform::FittedTargetTransform> first,
                                        std::unique_ptr<cxxgpr::transform::FittedTargetTransform> second)
            {
                std::vector<std::unique_ptr<cxxgpr::transform::FittedTargetTransform>> steps;
                steps.push_back(std::move(first));
                steps.push_back(std::move(second));
                return FittedTargetPipeline(std::move(steps));
            };

            std::vector<std::unique_ptr<cxxgpr::transform::FittedTargetTransform>> pass_steps;
            pass_steps.push_back(std::make_unique<CustomFittedTarget>(false));
            const FittedTargetPipeline nested_pass(std::move(pass_steps));

            const FittedTargetPipeline fwd_empty =
                make_target_pair(std::make_unique<CustomFittedTarget>(true), std::make_unique<FittedTargetPipeline>());
            const FittedTargetPipeline fwd_pass =
                make_target_pair(std::make_unique<CustomFittedTarget>(true), nested_pass.clone());

            for (const FittedTargetPipeline* pipe : {&fwd_empty, &fwd_pass})
            {
                std::array<double, 3> y_mut = y_src;
                std::array<double, 3> y_out{};
                const auto r_tr = pipe->transform(y_mut);
                ASSERT_FALSE(r_tr.has_value());
                EXPECT_EQ(r_tr.error().code(), GprErrorCode::NonFiniteInput);

                const auto r_tr_into = pipe->transform_into(y_src, y_out);
                ASSERT_FALSE(r_tr_into.has_value());
                EXPECT_EQ(r_tr_into.error().code(), GprErrorCode::NonFiniteInput);
            }

            const FittedTargetPipeline inv_empty =
                make_target_pair(std::make_unique<FittedTargetPipeline>(), std::make_unique<CustomFittedTarget>(true));
            const FittedTargetPipeline inv_pass =
                make_target_pair(nested_pass.clone(), std::make_unique<CustomFittedTarget>(true));

            for (const FittedTargetPipeline* pipe : {&inv_empty, &inv_pass})
            {
                std::array<double, 3> y_mut = y_src;
                std::array<double, 3> y_out{};
                const auto r_inv = pipe->inverse_transform_mean(y_mut);
                ASSERT_FALSE(r_inv.has_value());
                EXPECT_EQ(r_inv.error().code(), GprErrorCode::NonFiniteInput);

                const auto r_inv_into = pipe->inverse_transform_mean_into(y_src, y_out);
                ASSERT_FALSE(r_inv_into.has_value());
                EXPECT_EQ(r_inv_into.error().code(), GprErrorCode::NonFiniteInput);
            }

            // 入れ子のみの空 FittedTargetPipeline でも *_into 呼び出しでは y を out へコピーする必要がある。
            std::vector<std::unique_ptr<cxxgpr::transform::FittedTargetTransform>> nested_empty_steps;
            nested_empty_steps.push_back(std::make_unique<FittedTargetPipeline>());
            const FittedTargetPipeline only_nested_empty(std::move(nested_empty_steps));
            std::array<double, 3> y_out{};
            ASSERT_TRUE(only_nested_empty.transform_into(y_src, y_out).has_value());
            EXPECT_EQ(y_out, y_src);
            y_out.fill(0.0);
            ASSERT_TRUE(only_nested_empty.inverse_transform_mean_into(y_src, y_out).has_value());
            EXPECT_EQ(y_out, y_src);
        }
    }

}  // namespace
