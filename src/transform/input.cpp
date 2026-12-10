// SPDX-License-Identifier: Apache-2.0
/// @file input.cpp
/// @brief 組み込み入力特徴量変換および基底クラスのアウトオブプレースフォールバックの実装。
/// @details IdentityInput、StandardizeInput、MinMaxInput、それぞれの学習済み版、およびデフォルト基底クラスの
/// アウトオブプレース変換・永続化ヘルパーを実装する。

#include "cxxgpr/transform/input.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "transform/detail.hpp"

namespace cxxgpr::transform
{

    namespace
    {

        /// @brief 列優先行列を検証し、各列に対して col_fn(col, col_span) をインプレースで呼び出す。
        /// @details 各連続列 [col * n_rows, (col + 1) * n_rows) をスライスする前に expected_cols の一致を
        /// 強制する。
        /// @tparam Fn col_fn(std::size_t col, std::span<double> col_span) として呼び出し可能な型。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @param[in] expected_cols 期待される特徴量列数。
        /// @param[in] col_fn 列ごとのインプレース変換コールバック。
        /// @return 成功時は空の expected、失敗時は正規行列検証の GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != expected_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        template <typename Fn>
        std::expected<void, GprError> apply_columns_in_place(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols, std::size_t expected_cols, Fn&& col_fn
        )
        {
            // 学習済み列数チェック付きで正規の入力行列検証を強制する。
            if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, expected_cols); !check)
            {
                return check;
            }
            // 内側ループがメモリ上で順次実行されるよう、連続した列スパンをスライスする。
            for (std::size_t col = 0; col < n_cols; ++col)
            {
                auto col_span = x.subspan(col * n_rows, n_rows);
                col_fn(col, col_span);
            }
            return {};
        }

        /// @brief 入力／出力行列を検証し、col_fn(col, src_col, dst_col) をアウトオブプレースで呼び出す。
        /// @details 連続した入力列および出力列をスライスする前に expected_cols と out.size() の一致を強制する。
        /// @tparam Fn col_fn(std::size_t col, std::span<const double> src, std::span<double> dst) として
        /// 呼び出し可能な型。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @param[in] expected_cols 期待される特徴量列数。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @param[in] col_fn 列ごとのアウトオブプレース変換コールバック。
        /// @return 成功時は空の expected、失敗時は正規行列検証の GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch n_cols != expected_cols の場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        template <typename Fn>
        std::expected<void, GprError> apply_columns_into(
            std::span<const double> x,
            std::size_t n_rows,
            std::size_t n_cols,
            std::size_t expected_cols,
            std::span<double> out,
            Fn&& col_fn
        )
        {
            if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, expected_cols, out.size()); !check)
            {
                return check;
            }
            // メモリ確保なしで x と out の対応する連続列スパンをスライスする。
            for (std::size_t col = 0; col < n_cols; ++col)
            {
                auto src_col = x.subspan(col * n_rows, n_rows);
                auto dst_col = out.subspan(col * n_rows, n_rows);
                col_fn(col, src_col, dst_col);
            }
            return {};
        }

    }  // namespace

    /// @brief 学習済み変換を事前確保済みの出力バッファへアウトオブプレース適用する。
    /// @details 入力と出力サイズを検証し、エイリアスしていなければ x を out へコピーして apply() へ委譲する。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証または変換失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols が学習済み列数と一致しない場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedInputTransform::apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, std::nullopt, out.size()); !check)
        {
            return check;
        }
        // 呼び出し側がエイリアスするインプレースバッファを渡した場合は冗長なコピーを省略する。
        if (out.data() != x.data())
        {
            std::ranges::copy(x, out.begin());
        }
        return apply(out, n_rows, n_cols);
    }

    /// @brief 変換済み特徴量を元の座標へ戻して事前確保済みバッファへ書き込む。
    /// @details 入力と出力サイズを検証し、エイリアスしていなければ x を out へコピーして
    /// inverse_apply() へ委譲する。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先変換済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証または逆変換失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols が学習済み列数と一致しない場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedInputTransform::inverse_apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, std::nullopt, out.size()); !check)
        {
            return check;
        }
        // 呼び出し側がエイリアスするインプレースバッファを渡した場合は冗長なコピーを省略する。
        if (out.data() != x.data())
        {
            std::ranges::copy(x, out.begin());
        }
        return inverse_apply(out, n_rows, n_cols);
    }

    /// @brief persist_id と対になる JSON 状態文字列を返す。
    /// @details カスタム JSON シリアライズを持たない変換に対して NotPersistable を返す基底フォールバック。
    /// @return PersistErrorKind::NotPersistable を持つ unexpected GprErrorCode::PersistFailed。
    /// @retval GprErrorCode::PersistFailed 永続化可能なサブクラスでオーバーライドされない限り常に返される。
    std::expected<std::string, GprError> FittedInputTransform::persist_state_json() const
    {
        return std::unexpected(
            GprError::persist_failed(
                PersistErrorKind::NotPersistable, "this input transform does not implement persist_state"
            )
        );
    }

    /// @brief persist_id と対になる JSON 状態文字列を返す。
    /// @details カスタム JSON シリアライズを持たない変換に対して NotPersistable を返す基底フォールバック。
    /// @return PersistErrorKind::NotPersistable を持つ unexpected GprErrorCode::PersistFailed。
    /// @retval GprErrorCode::PersistFailed 永続化可能なサブクラスでオーバーライドされない限り常に返される。
    std::expected<std::string, GprError> UnfittedInputTransform::persist_state_json() const
    {
        return std::unexpected(
            GprError::persist_failed(
                PersistErrorKind::NotPersistable, "this input transform does not implement persist_state"
            )
        );
    }

    // --- IdentityInput / FittedIdentityInput ---

    /// @brief x を変更せずにパッキングと有限性を検証する。
    /// @details detail::validate_input_matrix へ直接委譲する。
    /// @param[in,out] x インプレース検証される可変列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は空の expected、不正な次元・パッキング・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityInput::apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        return detail::validate_input_matrix(x, n_rows, n_cols);
    }

    /// @brief パッキングと有限性を検証し、x を out へコピーする。
    /// @details コピー前に out.data() != x.data() でエイリアシングをガードする。
    /// @param[in] x 読み取り専用の列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、不正な次元・バッファサイズ・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityInput::apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, std::nullopt, out.size()); !check)
        {
            return check;
        }
        if (out.data() != x.data())
        {
            std::ranges::copy(x, out.begin());
        }
        return {};
    }

    /// @brief x を変更せずにパッキングと有限性を検証する。
    /// @details 恒等変換の逆変換は順変換と同一。
    /// @param[in,out] x インプレース検証される可変列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は空の expected、不正な次元・パッキング・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityInput::inverse_apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        return apply(x, n_rows, n_cols);
    }

    /// @brief パッキングと有限性を検証し、x を out へコピーする。
    /// @details 恒等変換の逆変換は順変換と同一。
    /// @param[in] x 読み取り専用の列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、不正な次元・バッファサイズ・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityInput::inverse_apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        return apply_into(x, n_rows, n_cols, out);
    }

    /// @brief この学習済み恒等変換の多相ディープコピーを返す。
    /// @details 新しい FittedIdentityInput のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<FittedInputTransform> FittedIdentityInput::clone() const
    {
        return std::make_unique<FittedIdentityInput>(*this);
    }

    /// @brief パッキングと有限性を検証し、型付きの学習済み恒等変換を返す。
    /// @details 不正な学習行列でも fit() 時に一貫してエラーが返るようにする。
    /// @param[in] x 読み取り専用の列優先学習特徴量バッファ。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は FittedIdentityInput、不正な学習行列時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<FittedIdentityInput, GprError> IdentityInput::fit_typed(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        return FittedIdentityInput{};
    }

    /// @brief パッキングと有限性を検証し、ボックス化された学習済み恒等変換を返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] x 読み取り専用の列優先学習特徴量バッファ。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時はボックス化された FittedIdentityInput、不正な学習行列時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<std::unique_ptr<FittedInputTransform>, GprError> IdentityInput::fit(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        auto typed = fit_typed(x, n_rows, n_cols);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedIdentityInput>(std::move(*typed));
    }

    /// @brief この未学習恒等変換の多相ディープコピーを返す。
    /// @details 新しい IdentityInput のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedInputTransform> IdentityInput::clone() const
    {
        return std::make_unique<IdentityInput>(*this);
    }

    // --- StandardizeInput / FittedStandardizeInput ---

    /// @brief 検証済みの列ごとの平均と正の標準偏差から FittedStandardizeInput を構築する。
    /// @details 検証順序 EmptyInput -> LengthMismatch -> NonFiniteInput -> InvalidHyperparameter を強制する。
    /// @param[in] mean 列ごとの平均オフセット。
    /// @param[in] std 列ごとの正のスケール係数。
    /// @return 成功時は検証済み FittedStandardizeInput、不正なパラメータ時は GprError。
    /// @retval GprErrorCode::EmptyInput mean または std が空の場合。
    /// @retval GprErrorCode::LengthMismatch std.size() != mean.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput mean または std のいずれかの要素が非有限の場合。
    /// @retval GprErrorCode::InvalidHyperparameter std のいずれかの要素が <= 0 の場合。
    std::expected<FittedStandardizeInput, GprError> FittedStandardizeInput::from_parts(
        std::vector<double> mean, std::vector<double> std
    )
    {
        // 検証順序を強制する: 空チェック -> 長さ不一致 -> 有限性 -> 正のスケール。
        if (mean.empty() || std.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto len_res = require_count(std.size(), mean.size(), "std"); !len_res)
        {
            return std::unexpected(std::move(len_res).error());
        }
        if (auto fin_mean = require_finite(mean); !fin_mean)
        {
            return std::unexpected(std::move(fin_mean).error());
        }
        if (auto fin_std = require_finite(std); !fin_std)
        {
            return std::unexpected(std::move(fin_std).error());
        }
        for (const double s : std)
        {
            if (s <= 0.0)
            {
                return std::unexpected(GprError::invalid_hyperparameter("fitted standardize scale must be positive"));
            }
        }
        return FittedStandardizeInput(std::move(mean), std::move(std));
    }

    /// @brief 特徴量をインプレースで標準化する: (x - mean) / std。
    /// @details 正であることが保証された s を用いて列スライスごとに z = (x - m) / s を適用する。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（mean().size() と一致しなければならない）。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeInput::apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        return apply_columns_in_place(
            x, n_rows, n_cols, mean_.size(), [this](std::size_t col, std::span<double> col_span) noexcept
        {
            const double m = mean_[col];
            const double s = std_[col];
            for (double& v : col_span)
            {
                v = (v - m) / s;
            }
        }
        );
    }

    /// @brief 特徴量を標準化して out へ書き込む: (x - mean) / std。
    /// @details メモリ確保を行わずに標準化済み列スライスを out へ書き込む。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（mean().size() と一致しなければならない）。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeInput::apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        return apply_columns_into(
            x, n_rows, n_cols, mean_.size(), out,
            [this](std::size_t col, std::span<const double> src, std::span<double> dst) noexcept
        {
            const double m = mean_[col];
            const double s = std_[col];
            for (std::size_t i = 0; i < src.size(); ++i)
            {
                dst[i] = (src[i] - m) / s;
            }
        }
        );
    }

    /// @brief 元の特徴量座標をインプレースで復元する: x * std + mean。
    /// @details 列スライスごとにアフィン逆変換をインプレース適用する。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先標準化済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（mean().size() と一致しなければならない）。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeInput::inverse_apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        return apply_columns_in_place(
            x, n_rows, n_cols, mean_.size(), [this](std::size_t col, std::span<double> col_span) noexcept
        {
            const double m = mean_[col];
            const double s = std_[col];
            for (double& v : col_span)
            {
                v = (v * s) + m;
            }
        }
        );
    }

    /// @brief 元の特徴量座標を復元して out へ書き込む: x * std + mean。
    /// @details メモリ確保を行わずに元の座標の列スライスを out へ書き込む。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先標準化済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（mean().size() と一致しなければならない）。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != mean().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeInput::inverse_apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        return apply_columns_into(
            x, n_rows, n_cols, mean_.size(), out,
            [this](std::size_t col, std::span<const double> src, std::span<double> dst) noexcept
        {
            const double m = mean_[col];
            const double s = std_[col];
            for (std::size_t i = 0; i < src.size(); ++i)
            {
                dst[i] = (src[i] * s) + m;
            }
        }
        );
    }

    /// @brief この学習済み標準化変換の多相ディープコピーを返す。
    /// @details 列ごとの平均および標準偏差ベクタを保ったコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<FittedInputTransform> FittedStandardizeInput::clone() const
    {
        return std::make_unique<FittedStandardizeInput>(*this);
    }

    /// @brief 列ごとの平均および母標準偏差を推定する（定数列には 1.0 を使用）。
    /// @details 2 パスの列統計量を計算する前に行列パッキングと有限性を検証する。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は FittedStandardizeInput、不正な学習入力時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<FittedStandardizeInput, GprError> StandardizeInput::fit_typed(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        // 各連続列について標本平均および母標準偏差を独立に計算する。
        std::vector<double> mean;
        std::vector<double> std_dev;
        mean.reserve(n_cols);
        std_dev.reserve(n_cols);
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            const auto [m, s] = detail::compute_mean_and_population_std(x.subspan(col * n_rows, n_rows));
            mean.push_back(m);
            std_dev.push_back(s);
        }
        return FittedStandardizeInput::from_parts(std::move(mean), std::move(std_dev));
    }

    /// @brief 列ごとの平均および母標準偏差を推定し、ボックス化された学習済み変換を返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時はボックス化された FittedStandardizeInput、不正な学習入力時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<std::unique_ptr<FittedInputTransform>, GprError> StandardizeInput::fit(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        auto typed = fit_typed(x, n_rows, n_cols);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedStandardizeInput>(std::move(*typed));
    }

    /// @brief この未学習標準化変換の多相ディープコピーを返す。
    /// @details 新しい StandardizeInput のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedInputTransform> StandardizeInput::clone() const
    {
        return std::make_unique<StandardizeInput>(*this);
    }

    // --- MinMaxInput / FittedMinMaxInput ---

    /// @brief 検証済みの極値と有限範囲 [range_lo, range_hi] から FittedMinMaxInput を構築する。
    /// @details 検証順序 EmptyInput -> LengthMismatch -> NonFiniteInput -> InvalidConfig ->
    /// InvalidHyperparameter を強制する。
    /// @param[in] data_min 列ごとの学習最小値。
    /// @param[in] data_max 列ごとの学習最大値。
    /// @param[in] range_lo ターゲット区間の有限下端。
    /// @param[in] range_hi ターゲット区間の有限上端（range_lo より大きくなければならない）。
    /// @return 成功時は検証済み FittedMinMaxInput、不正な極値または範囲時は GprError。
    /// @retval GprErrorCode::EmptyInput data_min または data_max が空の場合。
    /// @retval GprErrorCode::LengthMismatch data_max.size() != data_min.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput data_min または data_max のいずれかの要素が非有限の場合。
    /// @retval GprErrorCode::InvalidConfig range_lo または range_hi が非有限、または range_hi <= range_lo の場合。
    /// @retval GprErrorCode::InvalidHyperparameter いずれかの列 c で data_min[c] > data_max[c] の場合。
    std::expected<FittedMinMaxInput, GprError> FittedMinMaxInput::from_parts(
        std::vector<double> data_min, std::vector<double> data_max, double range_lo, double range_hi
    )
    {
        // 検証順序を強制する: 空チェック -> 長さ一致 -> 有限性 -> 有効な出力範囲 -> min <= max。
        if (data_min.empty() || data_max.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto len_res = require_count(data_max.size(), data_min.size(), "data_max"); !len_res)
        {
            return std::unexpected(std::move(len_res).error());
        }
        if (auto fin_min = require_finite(data_min); !fin_min)
        {
            return std::unexpected(std::move(fin_min).error());
        }
        if (auto fin_max = require_finite(data_max); !fin_max)
        {
            return std::unexpected(std::move(fin_max).error());
        }
        if (auto range_res = detail::validate_feature_range(range_lo, range_hi); !range_res)
        {
            return std::unexpected(std::move(range_res).error());
        }
        for (std::size_t col = 0; col < data_min.size(); ++col)
        {
            if (data_min[col] > data_max[col])
            {
                return std::unexpected(
                    GprError::invalid_hyperparameter(
                        std::format(
                            "fitted min-max input needs data_min <= data_max, column {} has {} > {}", col,
                            data_min[col], data_max[col]
                        )
                    )
                );
            }
        }
        return FittedMinMaxInput(std::move(data_min), std::move(data_max), range_lo, range_hi);
    }

    /// @brief 特徴量を [range_lo, range_hi] 上へインプレーススケーリングする。
    /// @details 列ごとに range_lo + (range_hi - range_lo) * (v - data_min) / safe_span(data_max, data_min) を適用する。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（min().size() と一致しなければならない）。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxInput::apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        // out_span / safe_span でスケーリングする。定数列は単位スパン 1.0 を使用し min_v を range_lo_ へ写像する。
        const double out_span = range_hi_ - range_lo_;
        return apply_columns_in_place(
            x, n_rows, n_cols, data_min_.size(), [this, out_span](std::size_t col, std::span<double> col_span) noexcept
        {
            const double min_v = data_min_[col];
            const double span = detail::safe_span(data_max_[col], min_v);
            for (double& v : col_span)
            {
                v = range_lo_ + (out_span * (v - min_v) / span);
            }
        }
        );
    }

    /// @brief 特徴量を [range_lo, range_hi] 上へスケーリングして out へ書き込む。
    /// @details メモリ確保を行わずにスケーリング済み列を直接 out へ書き込む。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（min().size() と一致しなければならない）。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxInput::apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        const double out_span = range_hi_ - range_lo_;
        return apply_columns_into(
            x, n_rows, n_cols, data_min_.size(), out,
            [this, out_span](std::size_t col, std::span<const double> src, std::span<double> dst) noexcept
        {
            const double min_v = data_min_[col];
            const double span = detail::safe_span(data_max_[col], min_v);
            for (std::size_t i = 0; i < src.size(); ++i)
            {
                dst[i] = range_lo_ + (out_span * (src[i] - min_v) / span);
            }
        }
        );
    }

    /// @brief 元の特徴量座標をインプレースで復元する。
    /// @details 列ごとに data_min + safe_span(data_max, data_min) * (v - range_lo) / (range_hi - range_lo) を適用する。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先スケーリング済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（min().size() と一致しなければならない）。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxInput::inverse_apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        // 逆ヤコビアン係数 span / out_span を用いてアフィン最小最大スケーリングを逆変換する。
        const double out_span = range_hi_ - range_lo_;
        return apply_columns_in_place(
            x, n_rows, n_cols, data_min_.size(), [this, out_span](std::size_t col, std::span<double> col_span) noexcept
        {
            const double min_v = data_min_[col];
            const double span = detail::safe_span(data_max_[col], min_v);
            for (double& v : col_span)
            {
                v = min_v + (span * (v - range_lo_) / out_span);
            }
        }
        );
    }

    /// @brief 元の特徴量座標を復元して out へ書き込む。
    /// @details メモリ確保を行わずに逆スケーリング済み特徴量列を直接 out へ書き込む。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先スケーリング済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（min().size() と一致しなければならない）。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != min().size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxInput::inverse_apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        const double out_span = range_hi_ - range_lo_;
        return apply_columns_into(
            x, n_rows, n_cols, data_min_.size(), out,
            [this, out_span](std::size_t col, std::span<const double> src, std::span<double> dst) noexcept
        {
            const double min_v = data_min_[col];
            const double span = detail::safe_span(data_max_[col], min_v);
            for (std::size_t i = 0; i < src.size(); ++i)
            {
                dst[i] = min_v + (span * (src[i] - range_lo_) / out_span);
            }
        }
        );
    }

    /// @brief この学習済み最小最大変換の多相ディープコピーを返す。
    /// @details 保持している極値とターゲット区間境界を保ったコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<FittedInputTransform> FittedMinMaxInput::clone() const
    {
        return std::make_unique<FittedMinMaxInput>(*this);
    }

    /// @brief [lo, hi] へ写像する MinMaxInput を生成する（非有限境界または hi <= lo は拒否）。
    /// @details detail::validate_feature_range によりターゲット区間境界を検証する。
    /// @param[in] lo ターゲット出力区間の有限下端。
    /// @param[in] hi ターゲット出力区間の有限上端（lo より大きくなければならない）。
    /// @return 成功時は検証済み MinMaxInput、不正な境界時は GprErrorCode::InvalidConfig。
    /// @retval GprErrorCode::InvalidConfig lo または hi が非有限、または hi <= lo の場合。
    std::expected<MinMaxInput, GprError> MinMaxInput::create(double lo, double hi)
    {
        if (auto range_res = detail::validate_feature_range(lo, hi); !range_res)
        {
            return std::unexpected(std::move(range_res).error());
        }
        return MinMaxInput(lo, hi);
    }

    /// @brief 列ごとの最小値と最大値を推定し、型付きの学習済み変換を返す。
    /// @details 行列パッキングと有限性を検証した後、std::ranges::minmax_element で
    /// 列ごとの極値を求める。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時は FittedMinMaxInput、不正な学習入力時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<FittedMinMaxInput, GprError> MinMaxInput::fit_typed(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        // 連続した列優先スライス全体から列ごとの最小値と最大値を記録する。
        std::vector<double> data_min;
        std::vector<double> data_max;
        data_min.reserve(n_cols);
        data_max.reserve(n_cols);
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            const auto col_span = x.subspan(col * n_rows, n_rows);
            const auto [min_it, max_it] = std::ranges::minmax_element(col_span);
            data_min.push_back(*min_it);
            data_max.push_back(*max_it);
        }
        return FittedMinMaxInput::from_parts(std::move(data_min), std::move(data_max), range_lo_, range_hi_);
    }

    /// @brief 列ごとの最小値と最大値を推定し、ボックス化された学習済み変換を返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @return 成功時はボックス化された FittedMinMaxInput、不正な学習入力時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    std::expected<std::unique_ptr<FittedInputTransform>, GprError> MinMaxInput::fit(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        auto typed = fit_typed(x, n_rows, n_cols);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedMinMaxInput>(std::move(*typed));
    }

    /// @brief この未学習最小最大変換の多相ディープコピーを返す。
    /// @details feature_range() を保った新しい MinMaxInput のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedInputTransform> MinMaxInput::clone() const
    {
        return std::make_unique<MinMaxInput>(*this);
    }

}  // namespace cxxgpr::transform
