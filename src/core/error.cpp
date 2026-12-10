// SPDX-License-Identifier: Apache-2.0
/// @file error.cpp
/// @brief GprError ファクトリ、診断メッセージ整形、およびメタデータ付与の実装。
/// @details すべての GprErrorCode バリアントに対して診断文字列を整形し、オプションの
/// 構造化ペイロードを設定する。

#include "cxxgpr/core/error.hpp"

#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace cxxgpr
{

    namespace
    {

        /// @brief CholeskyStage 列挙値を人間可読なステージ名に変換する。
        /// @details CholeskyFailed 診断メッセージの整形時に使用する。
        /// @param[in] stage コレスキー分解の呼び出しステージ。
        /// @return ステージラベル文字列 ("Fit"、"Predict"、または "Unknown")。
        constexpr std::string_view stage_label(CholeskyStage stage) noexcept
        {
            switch (stage)
            {
                case CholeskyStage::Fit:
                    return "Fit";
                case CholeskyStage::Predict:
                    return "Predict";
            }
            // 列挙外の値が CholeskyStage にキャストされた場合の防御的フォールバック。
            return "Unknown";
        }

        /// @brief SlotErrorKind 列挙値を診断用の説明断片に変換する。
        /// @details DistanceSlot エラーメッセージ内でスロット不一致のセマンティクスを説明する。
        /// @param[in] kind 距離スロット不一致のサブタイプ。
        /// @return スロットエラー種別に対応する説明句。
        constexpr std::string_view slot_kind_message(SlotErrorKind kind) noexcept
        {
            switch (kind)
            {
                case SlotErrorKind::NotRead:
                    return "a supplied source names a slot the kernel does not read";
                case SlotErrorKind::Duplicate:
                    return "two sources were supplied for one distance slot";
                case SlotErrorKind::Missing:
                    return "a kernel slot has no supplied distance source";
            }
            // 列挙外の SlotErrorKind 値に対する防御的フォールバック。
            return "unknown distance slot error";
        }

        /// @brief PersistErrorKind 列挙値を短い snake_case タグに変換する。
        /// @details エラーを簡潔に識別するため PersistFailed メッセージに埋め込まれる。
        /// @param[in] kind 永続化失敗のサブタイプ。
        /// @return 短いカテゴリ識別子文字列。
        constexpr std::string_view persist_kind_label(PersistErrorKind kind) noexcept
        {
            switch (kind)
            {
                case PersistErrorKind::Io:
                    return "io";
                case PersistErrorKind::Config:
                    return "config";
                case PersistErrorKind::Tensor:
                    return "tensor";
                case PersistErrorKind::InvalidPersistId:
                    return "invalid_persist_id";
                case PersistErrorKind::NotPersistable:
                    return "not_persistable";
                case PersistErrorKind::UnregisteredId:
                    return "unregistered_id";
                case PersistErrorKind::WrongModel:
                    return "wrong_model";
            }
            // 列挙外の PersistErrorKind 値に対する防御的フォールバック。
            return "unknown";
        }

        /// @brief オプションのスロット・ARD 次元・要素座標を位置情報句に整形する。
        /// @details 指定されたオプションフィールドに応じて " in slot 0, dimension 1 at (2, 3)" のような
        /// 文字列断片を生成する。
        /// @param[in] slot オプションの距離スロットインデックス。
        /// @param[in] dim オプションの ARD 次元インデックス。
        /// @param[in] pair オプションの (row, col) 行列座標。
        /// @return 整形済みの位置接尾辞。全フィールドが std::nullopt の場合は空文字列。
        std::string format_distance_place(
            std::optional<std::size_t> slot,
            std::optional<std::size_t> dim,
            std::optional<std::pair<std::size_t, std::size_t>> pair
        )
        {
            std::string out;
            bool has_location = false;
            // 値が設定されている場合にのみスロット・次元・行列座標を追記する。
            if (slot.has_value())
            {
                out += std::format(" in slot {}", *slot);
                has_location = true;
            }
            if (dim.has_value())
            {
                out += has_location ? std::format(", dimension {}", *dim) : std::format(" in dimension {}", *dim);
            }
            if (pair.has_value())
            {
                out += std::format(" at ({}, {})", pair->first, pair->second);
            }
            return out;
        }

        /// @brief InvalidDistance エラーの完全な診断メッセージを整形する。
        /// @details format_distance_place() のオプション位置座標と reason を結合する。
        /// @param[in] slot オプションの距離スロットインデックス。
        /// @param[in] dim オプションの ARD 次元インデックス。
        /// @param[in] pair オプションの (row, col) 行列座標。
        /// @param[in] reason 根本的な検証失敗の原因。
        /// @return 整形済みの完全なエラー文字列。
        std::string format_invalid_distance_message(
            std::optional<std::size_t> slot,
            std::optional<std::size_t> dim,
            std::optional<std::pair<std::size_t, std::size_t>> pair,
            std::string_view reason
        )
        {
            return std::format("invalid squared distance{}: {}", format_distance_place(slot, dim, pair), reason);
        }

    }  // namespace

    /// @brief EmptyInput エラーを構築する。
    /// @details 動的メモリ確保を行わずに静的文字列リテラルを格納する。
    /// @return エラーコード GprErrorCode::EmptyInput を持つ GprError。
    GprError GprError::empty_input()
    {
        return {GprErrorCode::EmptyInput, std::string_view{"input is empty"}};
    }

    /// @brief SizeOverflow エラーを構築する。
    /// @details 動的メモリ確保を行わずに静的文字列リテラルを格納する。
    /// @return エラーコード GprErrorCode::SizeOverflow を持つ GprError。
    GprError GprError::size_overflow()
    {
        return {GprErrorCode::SizeOverflow, std::string_view{"size overflows std::size_t"}};
    }

    /// @brief 詳細メッセージ付きの LengthMismatch エラーを構築する。
    /// @details reason の先頭に "length mismatch: " を付与する。
    /// @param[in] reason 期待長と実際の長さに関する説明。
    /// @return エラーコード GprErrorCode::LengthMismatch を持つ GprError。
    GprError GprError::length_mismatch(std::string reason)
    {
        return {GprErrorCode::LengthMismatch, std::format("length mismatch: {}", reason)};
    }

    /// @brief 実際の特徴量次元と期待される特徴量次元を記録した DimensionMismatch エラーを構築する。
    /// @details 不一致メッセージを整形し、x_dim_ と expected_dim_ を設定する。
    /// @param[in] x_dim 提供された特徴量列数。
    /// @param[in] expected_dim 要求される特徴量列数。
    /// @return エラーコード GprErrorCode::DimensionMismatch を持つ GprError。
    GprError GprError::dimension_mismatch(std::size_t x_dim, std::size_t expected_dim)
    {
        // 診断テキストを整形し、プログラムから参照できるよう双方の列数を保持する。
        GprError err(
            GprErrorCode::DimensionMismatch,
            std::format("input dimension mismatch: X.ncols()={}, expected {}", x_dim, expected_dim)
        );
        err.x_dim_ = x_dim;
        err.expected_dim_ = expected_dim;
        return err;
    }

    /// @brief 詳細メッセージ付きの IndexOutOfRange エラーを構築する。
    /// @details reason の先頭に "index out of range: " を付与する。
    /// @param[in] reason 範囲外インデックスアクセスの説明。
    /// @return エラーコード GprErrorCode::IndexOutOfRange を持つ GprError。
    GprError GprError::index_out_of_range(std::string reason)
    {
        return {GprErrorCode::IndexOutOfRange, std::format("index out of range: {}", reason)};
    }

    /// @brief 提供点数と最小必要点数を記録した InsufficientData エラーを構築する。
    /// @details サンプル数メッセージを整形し、n_points_ と min_points_ を設定する。
    /// @param[in] n_points 提供された学習点数。
    /// @param[in] min_points 最小限必要な学習点数。
    /// @return エラーコード GprErrorCode::InsufficientData を持つ GprError。
    GprError GprError::insufficient_data(std::size_t n_points, std::size_t min_points)
    {
        // 呼び出し側がしきい値を参照できるよう、メッセージと併せて点数を格納する。
        GprError err(
            GprErrorCode::InsufficientData,
            std::format("insufficient data: n={}, at least {} points required", n_points, min_points)
        );
        err.n_points_ = n_points;
        err.min_points_ = min_points;
        return err;
    }

    /// @brief NonFiniteInput エラーを構築する。
    /// @details 動的メモリ確保を行わずに静的文字列リテラルを格納する。
    /// @return エラーコード GprErrorCode::NonFiniteInput を持つ GprError。
    GprError GprError::non_finite_input()
    {
        return {GprErrorCode::NonFiniteInput, std::string_view{"input contains a non-finite value (NaN/Inf)"}};
    }

    /// @brief NonFiniteKernelValue エラーを構築する。
    /// @details 動的メモリ確保を行わずに静的文字列リテラルを格納する。
    /// @return エラーコード GprErrorCode::NonFiniteKernelValue を持つ GprError。
    GprError GprError::non_finite_kernel_value()
    {
        return {GprErrorCode::NonFiniteKernelValue, std::string_view{"kernel evaluation produced a non-finite value"}};
    }

    /// @brief 詳細メッセージ付きの InvalidHyperparameter エラーを構築する。
    /// @details reason の先頭に "invalid hyperparameter: " を付与する。
    /// @param[in] reason 不正なハイパーパラメータの説明。
    /// @return エラーコード GprErrorCode::InvalidHyperparameter を持つ GprError。
    GprError GprError::invalid_hyperparameter(std::string reason)
    {
        return {GprErrorCode::InvalidHyperparameter, std::format("invalid hyperparameter: {}", reason)};
    }

    /// @brief 詳細メッセージ付きの InvalidNoiseVariance エラーを構築する。
    /// @details reason の先頭に "invalid observation noise variance: " を付与する。
    /// @param[in] reason 不正なノイズ分散の説明。
    /// @return エラーコード GprErrorCode::InvalidNoiseVariance を持つ GprError。
    GprError GprError::invalid_noise_variance(std::string reason)
    {
        return {GprErrorCode::InvalidNoiseVariance, std::format("invalid observation noise variance: {}", reason)};
    }

    /// @brief 無効な区間境界 (lo, hi) に対する InvalidInterval エラーを構築する。
    /// @details interval_error_kind_、interval_lo_、および interval_hi_ を設定する。
    /// @param[in] lo 候補の下端。
    /// @param[in] hi 候補の上端。
    /// @return エラーコード GprErrorCode::InvalidInterval を持つ GprError。
    GprError GprError::invalid_interval_bounds(double lo, double hi)
    {
        // InvalidBounds としてタグ付けし、診断報告用に両端点を保持する。
        GprError err(
            GprErrorCode::InvalidInterval,
            std::format("interval bounds must be finite and satisfy lo < hi (got lo={}, hi={})", lo, hi)
        );
        err.interval_error_kind_ = IntervalErrorKind::InvalidBounds;
        err.interval_lo_ = lo;
        err.interval_hi_ = hi;
        return err;
    }

    /// @brief 区間 (lo, hi) の範囲外にあるパラメータ値に対する InvalidInterval エラーを構築する。
    /// @details interval_error_kind_、interval_value_、interval_lo_、および interval_hi_ を設定する。
    /// @param[in] value 候補のパラメータ値。
    /// @param[in] lo 排他的下界。
    /// @param[in] hi 排他的上界。
    /// @return エラーコード GprErrorCode::InvalidInterval を持つ GprError。
    GprError GprError::invalid_interval_out_of_range(double value, double lo, double hi)
    {
        // OutOfRange としてタグ付けし、値と区間境界を併せて記録する。
        GprError err(
            GprErrorCode::InvalidInterval, std::format("value {} is not strictly inside ({}, {})", value, lo, hi)
        );
        err.interval_error_kind_ = IntervalErrorKind::OutOfRange;
        err.interval_value_ = value;
        err.interval_lo_ = lo;
        err.interval_hi_ = hi;
        return err;
    }

    /// @brief 詳細メッセージ付きの InvalidConfig エラーを構築する。
    /// @details reason の先頭に "invalid configuration: " を付与する。
    /// @param[in] reason 設定エラーの説明。
    /// @return エラーコード GprErrorCode::InvalidConfig を持つ GprError。
    GprError GprError::invalid_config(std::string reason)
    {
        return {GprErrorCode::InvalidConfig, std::format("invalid configuration: {}", reason)};
    }

    /// @brief スロット・ARD 次元・行列座標・原因を特定する InvalidDistance エラーを構築する。
    /// @details 位置情報付きメッセージを整形し、後の情報追記のために distance_reason_ を保持する。
    /// @param[in] slot オプションの距離スロットインデックス。
    /// @param[in] dim オプションの ARD 次元インデックス。
    /// @param[in] pair オプションの (row, col) 行列座標。
    /// @param[in] reason 人間可読な検証失敗の説明。
    /// @return エラーコード GprErrorCode::InvalidDistance を持つ GprError。
    GprError GprError::invalid_distance(
        std::optional<std::size_t> slot,
        std::optional<std::size_t> dim,
        std::optional<std::pair<std::size_t, std::size_t>> pair,
        std::string reason
    )
    {
        // with_*_if_unset がメッセージを再構築できるよう、reason を distance_reason_ へムーブする前にメッセージを整形する。
        GprError err(GprErrorCode::InvalidDistance, format_invalid_distance_message(slot, dim, pair, reason));
        err.distance_slot_ = slot;
        err.distance_dim_ = dim;
        err.distance_pair_ = pair;
        err.distance_reason_ = std::move(reason);
        return err;
    }

    /// @brief スロット照合の不一致に対する DistanceSlot エラーを構築する。
    /// @details slot_error_kind_ と distance_slot_ を設定し、説明的なスロットメッセージを生成する。
    /// @param[in] kind スロット不一致のカテゴリ。
    /// @param[in] slot オプションの該当スロットインデックス。
    /// @return エラーコード GprErrorCode::DistanceSlot を持つ GprError。
    GprError GprError::distance_slot(SlotErrorKind kind, std::optional<std::size_t> slot)
    {
        // オプションのスロット位置と kind の標準説明を結合する。
        GprError err(
            GprErrorCode::DistanceSlot,
            std::format(
                "distance slot mismatch{}: {}", format_distance_place(slot, std::nullopt, std::nullopt),
                slot_kind_message(kind)
            )
        );
        err.slot_error_kind_ = kind;
        err.distance_slot_ = slot;
        return err;
    }

    /// @brief 詳細メッセージ付きの UnsupportedKernelOperation エラーを構築する。
    /// @details reason の先頭に "unsupported kernel operation: " を付与する。
    /// @param[in] reason 非対応カーネル操作の説明。
    /// @return エラーコード GprErrorCode::UnsupportedKernelOperation を持つ GprError。
    GprError GprError::unsupported_kernel_operation(std::string reason)
    {
        return {GprErrorCode::UnsupportedKernelOperation, std::format("unsupported kernel operation: {}", reason)};
    }

    /// @brief 行列サイズとステージを記録した CholeskyFailed エラーを構築する。
    /// @details matrix_size_ と cholesky_stage_ を設定する。
    /// @param[in] matrix_size 正方行列の次数 n。
    /// @param[in] stage 分解呼び出しステージ。
    /// @return エラーコード GprErrorCode::CholeskyFailed を持つ GprError。
    GprError GprError::cholesky_failed(std::size_t matrix_size, CholeskyStage stage)
    {
        GprError err(
            GprErrorCode::CholeskyFailed,
            std::format("Cholesky factorization failed (stage={}, size={})", stage_label(stage), matrix_size)
        );
        err.matrix_size_ = matrix_size;
        err.cholesky_stage_ = stage;
        return err;
    }

    /// @brief NonPositiveDefiniteMatrix エラーを構築する。
    /// @details 動的メモリ確保を行わずに静的文字列リテラルを格納する。
    /// @return エラーコード GprErrorCode::NonPositiveDefiniteMatrix を持つ GprError。
    GprError GprError::non_positive_definite_matrix()
    {
        return {GprErrorCode::NonPositiveDefiniteMatrix, std::string_view{"matrix is not positive semidefinite"}};
    }

    /// @brief WorkspaceTooSmall エラーを構築する。
    /// @details 動的メモリ確保を行わずに静的文字列リテラルを格納する。
    /// @return エラーコード GprErrorCode::WorkspaceTooSmall を持つ GprError。
    GprError GprError::workspace_too_small()
    {
        return {GprErrorCode::WorkspaceTooSmall, std::string_view{"workspace capacity is insufficient"}};
    }

    /// @brief 失敗種別と理由を特定する PersistFailed エラーを構築する。
    /// @details persist_error_kind_ を設定し、サブカテゴリラベルをメッセージに整形する。
    /// @param[in] kind 永続化失敗のサブタイプ。
    /// @param[in] reason 人間可読な永続化失敗の説明。
    /// @return エラーコード GprErrorCode::PersistFailed を持つ GprError。
    GprError GprError::persist_failed(PersistErrorKind kind, std::string reason)
    {
        // メッセージ整形時に PersistErrorKind のサブタイプタグを付与する。
        GprError err(
            GprErrorCode::PersistFailed, std::format("persist failed ({}): {}", persist_kind_label(kind), reason)
        );
        err.persist_error_kind_ = kind;
        return err;
    }

    /// @brief 検出バージョンと対応バージョンを記録した UnsupportedPersistVersion エラーを構築する。
    /// @details found_version_ と supported_version_ を設定する。
    /// @param[in] found 永続化データから検出されたバージョン番号。
    /// @param[in] supported このライブラリビルドがサポートするバージョン番号。
    /// @return エラーコード GprErrorCode::UnsupportedPersistVersion を持つ GprError。
    GprError GprError::unsupported_persist_version(std::uint32_t found, std::uint32_t supported)
    {
        // 互換性診断のため、検出バージョンと対応バージョンの双方を記録する。
        GprError err(
            GprErrorCode::UnsupportedPersistVersion,
            std::format("unsupported persist format version {}; this library reads version {}", found, supported)
        );
        err.found_version_ = found;
        err.supported_version_ = supported;
        return err;
    }

    /// @brief InvalidDistance エラーに距離スロットが未設定であれば設定し、そうでなければ *this を返す。
    /// @details 整形済みメッセージにスロットインデックスが含まれるよう invalid_distance() で再構築する。
    /// @param[in] slot_place distance_slot_ が未設定の場合に付与する距離スロットインデックス。
    /// @return スロットを設定した更新済み GprError、または未変更の *this のコピー。
    GprError GprError::with_slot_if_unset(std::size_t slot_place) const
    {
        // 内部バリデータによってスロットがまだ注釈されていない InvalidDistance エラーのみを補強する。
        if (code_ != GprErrorCode::InvalidDistance || distance_slot_.has_value())
        {
            return *this;
        }
        return invalid_distance(slot_place, distance_dim_, distance_pair_, distance_reason_);
    }

    /// @brief InvalidDistance エラーに ARD 次元が未設定であれば設定し、そうでなければ *this を返す。
    /// @details 整形済みメッセージに ARD 次元が含まれるよう invalid_distance() で再構築する。
    /// @param[in] dim_place distance_dim_ が未設定の場合に付与する ARD 次元インデックス。
    /// @return 次元を設定した更新済み GprError、または未変更の *this のコピー。
    GprError GprError::with_dim_if_unset(std::size_t dim_place) const
    {
        // ARD 次元インデックスが未設定の InvalidDistance エラーのみを補強する。
        if (code_ != GprErrorCode::InvalidDistance || distance_dim_.has_value())
        {
            return *this;
        }
        return invalid_distance(distance_slot_, dim_place, distance_pair_, distance_reason_);
    }

}  // namespace cxxgpr
