// SPDX-License-Identifier: Apache-2.0
// Spec: REQ-02, REQ-11, DES-01, DES-02
/// @file error_test.cpp
/// @brief GprError のファクトリメソッド、構造化ペイロード、等価性セマンティクスの単体テスト。
/// @details すべての GprErrorCode バリアント、任意診断アクセサ、with_slot_if_unset()/with_dim_if_unset() による
/// 距離スロットメタデータ付与、および値等価比較を網羅する。

#include "cxxgpr/core/error.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace
{

    /// @brief すべての GprErrorCode ファクトリが一致するコードと非空メッセージを構築することを検証する。
    /// @details 両方の区間エラー副種別を含む全列挙子ごとに GprError を 1 つずつ構築し、
    /// code() と message() の不変条件を確認する。
    TEST(ErrorTest, AllErrorCodesConstructWithNonEmptyMessagesAndMetadata)
    {
        // すべての GprErrorCode バリアントについて代表的な GprError を 1 つずつ構築する。
        const std::vector<std::pair<cxxgpr::GprError, cxxgpr::GprErrorCode>> cases = {
            {cxxgpr::GprError::empty_input(), cxxgpr::GprErrorCode::EmptyInput},
            {cxxgpr::GprError::size_overflow(), cxxgpr::GprErrorCode::SizeOverflow},
            {cxxgpr::GprError::length_mismatch("expected 3 values, got 2"), cxxgpr::GprErrorCode::LengthMismatch},
            {cxxgpr::GprError::dimension_mismatch(3, 2), cxxgpr::GprErrorCode::DimensionMismatch},
            {cxxgpr::GprError::index_out_of_range("index 4 out of range 0..3"), cxxgpr::GprErrorCode::IndexOutOfRange},
            {cxxgpr::GprError::insufficient_data(1, 2), cxxgpr::GprErrorCode::InsufficientData},
            {cxxgpr::GprError::non_finite_input(), cxxgpr::GprErrorCode::NonFiniteInput},
            {cxxgpr::GprError::non_finite_kernel_value(), cxxgpr::GprErrorCode::NonFiniteKernelValue},
            {cxxgpr::GprError::invalid_hyperparameter("lengthscale must be positive"),
             cxxgpr::GprErrorCode::InvalidHyperparameter},
            {cxxgpr::GprError::invalid_noise_variance("noise variance must be positive"),
             cxxgpr::GprErrorCode::InvalidNoiseVariance},
            {cxxgpr::GprError::invalid_interval_bounds(1.0, 0.0), cxxgpr::GprErrorCode::InvalidInterval},
            {cxxgpr::GprError::invalid_interval_out_of_range(2.0, 0.0, 1.0), cxxgpr::GprErrorCode::InvalidInterval},
            {cxxgpr::GprError::invalid_config("max_iterations must be positive"), cxxgpr::GprErrorCode::InvalidConfig},
            {cxxgpr::GprError::invalid_distance(0, 1, std::pair<std::size_t, std::size_t>{2, 0}, "-1 is negative"),
             cxxgpr::GprErrorCode::InvalidDistance},
            {cxxgpr::GprError::distance_slot(cxxgpr::SlotErrorKind::Duplicate, 0), cxxgpr::GprErrorCode::DistanceSlot},
            {cxxgpr::GprError::unsupported_kernel_operation("coordinates unsupported"),
             cxxgpr::GprErrorCode::UnsupportedKernelOperation},
            {cxxgpr::GprError::cholesky_failed(4, cxxgpr::CholeskyStage::Fit),
             cxxgpr::GprErrorCode::CholeskyFailed},
            {cxxgpr::GprError::non_positive_definite_matrix(), cxxgpr::GprErrorCode::NonPositiveDefiniteMatrix},
            {cxxgpr::GprError::workspace_too_small(), cxxgpr::GprErrorCode::WorkspaceTooSmall},
            {cxxgpr::GprError::persist_failed(cxxgpr::PersistErrorKind::Tensor, "missing alpha"),
             cxxgpr::GprErrorCode::PersistFailed},
            {cxxgpr::GprError::unsupported_persist_version(2, 1), cxxgpr::GprErrorCode::UnsupportedPersistVersion},
        };

        // コード不一致や空メッセージを残すファクトリがないことを確認する。
        for (const auto& [err, expected_code] : cases)
        {
            EXPECT_EQ(err.code(), expected_code);
            EXPECT_FALSE(err.message().empty());
        }
    }

    /// @brief 構造化診断ペイロードアクセサがファクトリ引数と文字列を正確に返すことを検証する。
    /// @details DimensionMismatch、InsufficientData、CholeskyFailed、
    /// InvalidInterval（境界不正 vs 範囲外）、PersistFailed、UnsupportedPersistVersion のペイロードを確認する。
    TEST(ErrorTest, StructuredPayloadAccessorsMatchConstructedValues)
    {
        // DimensionMismatch は x_dim と expected_dim を公開し、無関係な optional は未設定のままにする。
        const auto dim_err = cxxgpr::GprError::dimension_mismatch(3, 1);
        EXPECT_EQ(dim_err.x_dim(), 3U);
        EXPECT_EQ(dim_err.expected_dim(), 1U);
        EXPECT_EQ(dim_err.message(), "input dimension mismatch: X.ncols()=3, expected 1");
        EXPECT_FALSE(dim_err.n_points().has_value());

        const auto data_err = cxxgpr::GprError::insufficient_data(2, 5);
        EXPECT_EQ(data_err.n_points(), 2U);
        EXPECT_EQ(data_err.min_points(), 5U);
        EXPECT_EQ(data_err.message(), "insufficient data: n=2, at least 5 points required");

        // CholeskyFailed は最終ジッタ、行列次元、および Fit / Predict の呼び出し段階を記録する。
        const auto chol_err = cxxgpr::GprError::cholesky_failed(4, cxxgpr::CholeskyStage::Predict);
        EXPECT_EQ(chol_err.matrix_size(), 4U);
        EXPECT_EQ(chol_err.cholesky_stage(), cxxgpr::CholeskyStage::Predict);
        EXPECT_NE(chol_err.message().find("stage=Predict"), std::string::npos);
        EXPECT_NE(chol_err.message().find("size=4"), std::string::npos);

        // InvalidInterval は InvalidBounds（違反値なし）と OutOfRange を区別する。
        const auto bounds_err = cxxgpr::GprError::invalid_interval_bounds(5.0, 2.0);
        EXPECT_EQ(bounds_err.interval_error_kind(), cxxgpr::IntervalErrorKind::InvalidBounds);
        EXPECT_FALSE(bounds_err.interval_value().has_value());
        EXPECT_EQ(bounds_err.interval_lo(), 5.0);
        EXPECT_EQ(bounds_err.interval_hi(), 2.0);

        const auto range_err = cxxgpr::GprError::invalid_interval_out_of_range(10.0, 1.0, 5.0);
        EXPECT_EQ(range_err.interval_error_kind(), cxxgpr::IntervalErrorKind::OutOfRange);
        EXPECT_EQ(range_err.interval_value(), 10.0);
        EXPECT_EQ(range_err.interval_lo(), 1.0);
        EXPECT_EQ(range_err.interval_hi(), 5.0);

        // PersistFailed と UnsupportedPersistVersion はエラー副種別とフォーマットバージョンを保持する。
        const auto persist_err = cxxgpr::GprError::persist_failed(cxxgpr::PersistErrorKind::WrongModel, "expected Gpr");
        EXPECT_EQ(persist_err.persist_error_kind(), cxxgpr::PersistErrorKind::WrongModel);
        EXPECT_EQ(persist_err.message(), "persist failed (wrong_model): expected Gpr");

        const auto ver_err = cxxgpr::GprError::unsupported_persist_version(2, 1);
        EXPECT_EQ(ver_err.found_version(), 2U);
        EXPECT_EQ(ver_err.supported_version(), 1U);
        EXPECT_EQ(ver_err.message(), "unsupported persist format version 2; this library reads version 1");
    }

    /// @brief 距離エラーのスロット／次元メタデータ付与および DistanceSlot ペイロードを検証する。
    /// @details with_dim_if_unset()/with_slot_if_unset() の先勝ち付与、非距離エラーでの付与無視、
    /// および Duplicate / NotRead の各 DistanceSlot 形式を確認する。
    TEST(ErrorTest, DistanceSlotAndWithSlotIfUnsetBehaveConsistently)
    {
        // 素の InvalidDistance は外側ラッパーが付与するまでスロットと次元を省略する。
        const auto bare = cxxgpr::GprError::invalid_distance(
            std::nullopt, std::nullopt, std::pair<std::size_t, std::size_t>{3, 0}, "-1 is negative"
        );
        EXPECT_EQ(bare.message(), "invalid squared distance at (3, 0): -1 is negative");
        EXPECT_FALSE(bare.distance_slot().has_value());
        EXPECT_FALSE(bare.distance_dim().has_value());
        EXPECT_EQ(bare.distance_pair(), (std::pair<std::size_t, std::size_t>{3, 0}));
        EXPECT_EQ(bare.distance_reason(), std::optional<std::string_view>{"-1 is negative"});

        // 後続の with_*_if_unset 呼び出しは最初に設定されたスロットと次元を保持する必要がある。
        const auto slotted = bare.with_dim_if_unset(2).with_slot_if_unset(1).with_slot_if_unset(4).with_dim_if_unset(5);
        EXPECT_EQ(slotted.distance_slot(), 1U);
        EXPECT_EQ(slotted.distance_dim(), 2U);
        EXPECT_EQ(slotted.distance_pair(), (std::pair<std::size_t, std::size_t>{3, 0}));
        EXPECT_EQ(slotted.distance_reason(), std::optional<std::string_view>{"-1 is negative"});
        EXPECT_EQ(slotted.message(), "invalid squared distance in slot 1, dimension 2 at (3, 0): -1 is negative");

        // InvalidDistance 以外のエラーは distance_reason を持たず with_*_if_unset を無視する。
        const auto empty = cxxgpr::GprError::empty_input();
        EXPECT_FALSE(empty.distance_reason().has_value());
        EXPECT_EQ(empty.with_slot_if_unset(0), empty);
        EXPECT_EQ(empty.with_dim_if_unset(0), empty);

        // DistanceSlot は Duplicate（スロット番号付き）と NotRead（任意スロット）を記録する。
        const auto dup_slot = cxxgpr::GprError::distance_slot(cxxgpr::SlotErrorKind::Duplicate, 0);
        EXPECT_EQ(dup_slot.slot_error_kind(), cxxgpr::SlotErrorKind::Duplicate);
        EXPECT_EQ(dup_slot.distance_slot(), 0U);
        EXPECT_EQ(
            dup_slot.message(), "distance slot mismatch in slot 0: two sources were supplied for one distance slot"
        );

        const auto not_read = cxxgpr::GprError::distance_slot(cxxgpr::SlotErrorKind::NotRead, std::nullopt);
        EXPECT_EQ(not_read.slot_error_kind(), cxxgpr::SlotErrorKind::NotRead);
        EXPECT_FALSE(not_read.distance_slot().has_value());
    }

    /// @brief GprError::operator== がエラーコードとメタデータペイロードを区別することを検証する。
    /// @details 同一の静的／動的エラーは等価と判定され、コードや次元ペイロードが異なる場合は
    /// 非等価と判定されることを確認する。
    TEST(ErrorTest, EqualityComparesCodesAndPayloads)
    {
        // 静的エラーは自身と等しく、異なる GprErrorCode 値とは異なる。
        EXPECT_EQ(cxxgpr::GprError::empty_input(), cxxgpr::GprError::empty_input());
        EXPECT_NE(cxxgpr::GprError::empty_input(), cxxgpr::GprError::size_overflow());
        // エラーコードが一致していてもペイロードが等価判定に関与する。
        EXPECT_NE(cxxgpr::GprError::dimension_mismatch(2, 1), cxxgpr::GprError::dimension_mismatch(3, 1));
        EXPECT_EQ(cxxgpr::GprError::invalid_noise_variance("bad"), cxxgpr::GprError::invalid_noise_variance("bad"));
    }

}  // namespace
