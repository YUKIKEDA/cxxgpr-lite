// SPDX-License-Identifier: Apache-2.0
/// @file columnwise.cpp
/// @brief ColumnwiseInput および FittedColumnwiseInput 特徴量変換の実装。
/// @details ディープコピー、フルーエントビルダー連鎖、列ごとの学習、および列優先特徴量行列に対する
/// 連続列スライスのディスパッチを実装する。

#include "cxxgpr/transform/columnwise.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "transform/detail.hpp"

namespace cxxgpr::transform
{

    namespace
    {

        /// @brief 多相変換 unique_ptr のベクタをディープクローンする。
        /// @details 出力先ベクタを構築する際、ヌルポインタはスキップする。
        /// @tparam Ptr clone() を公開するスマートポインタ型。
        /// @param[in] src 多相変換ポインタのコピー元ベクタ。
        /// @return src 内の非ヌル要素すべてのクローンを保持するベクタ。
        template <typename Ptr> std::vector<Ptr> clone_ptr_vec(const std::vector<Ptr>& src)
        {
            // 事前に十分な容量を確保し、各要素をクローンする際にヌルエントリをスキップする。
            std::vector<Ptr> out;
            out.reserve(src.size());
            for (const auto& item : src)
            {
                if (item != nullptr)
                {
                    out.push_back(item->clone());
                }
            }
            return out;
        }

    }  // namespace

    // --- FittedColumnwiseInput ---

    /// @brief 特徴量ごとの学習済みマップから学習済み列別変換を構築する。
    /// @details 実行時まで各エントリを変更・検証することなく maps の所有権を受け取る。
    /// @param[in] maps 列ごとの学習済み入力変換の順序付きベクタ。
    FittedColumnwiseInput::FittedColumnwiseInput(std::vector<std::unique_ptr<FittedInputTransform>> maps) noexcept :
        maps_(std::move(maps))
    {
    }

    /// @brief 学習済み列別変換をディープコピーする。
    /// @details clone_ptr_vec によりすべての非ヌル列別マップをクローンする。
    /// @param[in] other コピー元の FittedColumnwiseInput。
    FittedColumnwiseInput::FittedColumnwiseInput(const FittedColumnwiseInput& other) : maps_(clone_ptr_vec(other.maps_))
    {
    }

    /// @brief 学習済み列別変換をディープコピー代入する。
    /// @details &other != this のとき、所有する列マップを other のマップのディープクローンで置き換える。
    /// @param[in] other コピー元の FittedColumnwiseInput。
    /// @return *this への参照。
    FittedColumnwiseInput& FittedColumnwiseInput::operator=(const FittedColumnwiseInput& other)
    {
        if (this != &other)
        {
            maps_ = clone_ptr_vec(other.maps_);
        }
        return *this;
    }

    /// @brief 各列の学習済みマップを対応する列へインプレース適用する。
    /// @details 行列パッキングおよび maps_.size() との列数一致を検証した後、各連続列スライスを
    /// n_rows x 1 ビューとしてディスパッチする。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（size() と一致しなければならない）。
    /// @return 成功時は空の expected、検証失敗またはヌルマップエントリ時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリがヌルの場合。
    std::expected<void, GprError> FittedColumnwiseInput::apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        // 列をスライスする前に、正規の行列検証と n_cols == maps_.size() を強制する。
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, maps_.size()); !check)
        {
            return check;
        }
        // 列優先格納では各列が連続ブロック [col * n_rows, (col + 1) * n_rows) を占める。
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            if (maps_[col] == nullptr)
            {
                return std::unexpected(GprError::invalid_config("columnwise map contains null entry"));
            }
            if (auto res = maps_[col]->apply(x.subspan(col * n_rows, n_rows), n_rows, 1); !res)
            {
                return res;
            }
        }
        return {};
    }

    /// @brief メモリ確保を行わずに各列の学習済みマップを x から out へ適用する。
    /// @details 行列パッキング、列数一致、および out.size() を検証した後、各連続列スライスを
    /// apply_into へディスパッチする。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（size() と一致しなければならない）。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証失敗またはヌルマップエントリ時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリがヌルの場合。
    std::expected<void, GprError> FittedColumnwiseInput::apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, maps_.size(), out.size()); !check)
        {
            return check;
        }
        // 各連続列スライスを対応する出力列スライスへ直接ディスパッチする。
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            if (maps_[col] == nullptr)
            {
                return std::unexpected(GprError::invalid_config("columnwise map contains null entry"));
            }
            if (auto res = maps_[col]->apply_into(
                    x.subspan(col * n_rows, n_rows), n_rows, 1, out.subspan(col * n_rows, n_rows)
                );
                !res)
            {
                return res;
            }
        }
        return {};
    }

    /// @brief 各列の学習済みマップを対応する列上でインプレース逆変換する。
    /// @details 行列パッキングおよび maps_.size() との列数一致を検証した後、列スライスごとに
    /// inverse_apply をディスパッチする。
    /// @param[in,out] x サイズ n_rows * n_cols の可変列優先変換済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（size() と一致しなければならない）。
    /// @return 成功時は空の expected、検証失敗またはヌルマップエントリ時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリがヌルの場合。
    std::expected<void, GprError> FittedColumnwiseInput::inverse_apply(
        std::span<double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, maps_.size()); !check)
        {
            return check;
        }
        // 列別マップには列間の結合がないため、各列を独立に逆変換する。
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            if (maps_[col] == nullptr)
            {
                return std::unexpected(GprError::invalid_config("columnwise map contains null entry"));
            }
            if (auto res = maps_[col]->inverse_apply(x.subspan(col * n_rows, n_rows), n_rows, 1); !res)
            {
                return res;
            }
        }
        return {};
    }

    /// @brief メモリ確保を行わずに各列の学習済みマップを x から out へ逆変換する。
    /// @details 行列パッキング、列数一致、および out.size() を検証した後、列スライスごとに
    /// inverse_apply_into をディスパッチする。
    /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先変換済み特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数（size() と一致しなければならない）。
    /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、検証失敗またはヌルマップエントリ時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリがヌルの場合。
    std::expected<void, GprError> FittedColumnwiseInput::inverse_apply_into(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, maps_.size(), out.size()); !check)
        {
            return check;
        }
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            if (maps_[col] == nullptr)
            {
                return std::unexpected(GprError::invalid_config("columnwise map contains null entry"));
            }
            if (auto res = maps_[col]->inverse_apply_into(
                    x.subspan(col * n_rows, n_rows), n_rows, 1, out.subspan(col * n_rows, n_rows)
                );
                !res)
            {
                return res;
            }
        }
        return {};
    }

    /// @brief この学習済み列別変換の多相ディープコピーを返す。
    /// @details コピーコンストラクタを使用して新しい FittedColumnwiseInput を確保する。
    /// @return *this のディープコピーを所有する unique_ptr。
    std::unique_ptr<FittedInputTransform> FittedColumnwiseInput::clone() const
    {
        return std::make_unique<FittedColumnwiseInput>(*this);
    }

    // --- ColumnwiseInput ---

    /// @brief 特徴量ごとの未学習マップから列別変換を構築する。
    /// @details 渡された未学習列マップのベクタの所有権を受け取る。
    /// @param[in] maps 列ごとの未学習入力変換の順序付きベクタ。
    ColumnwiseInput::ColumnwiseInput(std::vector<std::unique_ptr<UnfittedInputTransform>> maps) noexcept :
        maps_(std::move(maps))
    {
    }

    /// @brief 未学習列別変換をディープコピーする。
    /// @details clone_ptr_vec によりすべての非ヌル未学習マップをクローンする。
    /// @param[in] other コピー元の ColumnwiseInput。
    ColumnwiseInput::ColumnwiseInput(const ColumnwiseInput& other) : maps_(clone_ptr_vec(other.maps_)) {}

    /// @brief 未学習列別変換をディープコピー代入する。
    /// @details &other != this のとき、所有するマップを other のマップのディープクローンで置き換える。
    /// @param[in] other コピー元の ColumnwiseInput。
    /// @return *this への参照。
    ColumnwiseInput& ColumnwiseInput::operator=(const ColumnwiseInput& other)
    {
        if (this != &other)
        {
            maps_ = clone_ptr_vec(other.maps_);
        }
        return *this;
    }

    /// @brief 次の特徴量列に対するマップをクローンして末尾に追加する。
    /// @details 左辺値インスタンス上で map をクローンして maps_ に追加する。
    /// @param[in] map 次の特徴量列向けにクローンして追加する未学習入力変換。
    /// @return *this への参照。
    ColumnwiseInput& ColumnwiseInput::then(const UnfittedInputTransform& map) &
    {
        maps_.push_back(map.clone());
        return *this;
    }

    /// @brief 右辺値インスタンス上で次の特徴量列に対するマップをクローンして末尾に追加する。
    /// @details map をクローンして maps_ に追加し、std::move(*this) を返す。
    /// @param[in] map 次の特徴量列向けにクローンして追加する未学習入力変換。
    /// @return *this への右辺値参照。
    ColumnwiseInput&& ColumnwiseInput::then(const UnfittedInputTransform& map) &&
    {
        maps_.push_back(map.clone());
        return std::move(*this);
    }

    /// @brief 次の特徴量列に対する所有マップを末尾に追加する。
    /// @details 非ヌルの map を maps_ へムーブし、ヌルポインタは無視する。
    /// @param[in] map 次の特徴量列に対する所有未学習入力変換。
    /// @return *this への参照。
    ColumnwiseInput& ColumnwiseInput::then(std::unique_ptr<UnfittedInputTransform> map) &
    {
        // 有効なフルーエント連鎖に空スロットが混入しないよう、ヌルポインタは無視する。
        if (map != nullptr)
        {
            maps_.push_back(std::move(map));
        }
        return *this;
    }

    /// @brief 右辺値インスタンス上で次の特徴量列に対する所有マップを末尾に追加する。
    /// @details 非ヌルの map を maps_ へムーブし、std::move(*this) を返す。
    /// @param[in] map 次の特徴量列に対する所有未学習入力変換。
    /// @return *this への右辺値参照。
    ColumnwiseInput&& ColumnwiseInput::then(std::unique_ptr<UnfittedInputTransform> map) &&
    {
        // 有効なフルーエント連鎖に空スロットが混入しないよう、ヌルポインタは無視する。
        if (map != nullptr)
        {
            maps_.push_back(std::move(map));
        }
        return std::move(*this);
    }

    /// @brief 各列マップを x の対応する列上で独立に学習する（n_cols == size() が必須）。
    /// @details 行列パッキングおよび maps_.size() との列数一致を検証した後、各列マップをその
    /// 連続な n_rows x 1 スライス上で学習する。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数（size() と一致しなければならない）。
    /// @return 成功時は FittedColumnwiseInput、検証失敗またはヌルマップエントリ時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリがヌルの場合。
    std::expected<FittedColumnwiseInput, GprError> ColumnwiseInput::fit_typed(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        // 各列マップを学習する前に、行列形状、期待列数、および有限性を検証する。
        if (auto check = detail::validate_input_matrix(x, n_rows, n_cols, maps_.size()); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        std::vector<std::unique_ptr<FittedInputTransform>> fitted;
        fitted.reserve(maps_.size());
        for (std::size_t col = 0; col < n_cols; ++col)
        {
            if (maps_[col] == nullptr)
            {
                return std::unexpected(GprError::invalid_config("columnwise map contains null entry"));
            }
            // 各列変換をその連続な n_rows x 1 スライス上で独立に学習する。
            auto fitted_col = maps_[col]->fit(x.subspan(col * n_rows, n_rows), n_rows, 1);
            if (!fitted_col)
            {
                return std::unexpected(std::move(fitted_col).error());
            }
            fitted.push_back(std::move(*fitted_col));
        }
        return FittedColumnwiseInput(std::move(fitted));
    }

    /// @brief 各列マップを独立に学習し、ボックス化された学習済み列別変換を返す。
    /// @details fit_typed へ委譲し、型付き結果を std::unique_ptr<FittedInputTransform> でラップする。
    /// @param[in] x 読み取り専用の列優先学習特徴量行列。
    /// @param[in] n_rows 学習サンプル行数。
    /// @param[in] n_cols 特徴量列数（size() と一致しなければならない）。
    /// @return 成功時はボックス化された FittedColumnwiseInput、検証失敗またはヌルマップエントリ時は GprError。
    /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空／0 の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
    /// @retval GprErrorCode::DimensionMismatch n_cols != size() の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidConfig maps() のいずれかのエントリがヌルの場合。
    std::expected<std::unique_ptr<FittedInputTransform>, GprError> ColumnwiseInput::fit(
        std::span<const double> x, std::size_t n_rows, std::size_t n_cols
    ) const
    {
        auto typed = fit_typed(x, n_rows, n_cols);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedColumnwiseInput>(std::move(*typed));
    }

    /// @brief この未学習列別変換の多相ディープコピーを返す。
    /// @details コピーコンストラクタを使用して新しい ColumnwiseInput を確保する。
    /// @return *this のディープコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedInputTransform> ColumnwiseInput::clone() const
    {
        return std::make_unique<ColumnwiseInput>(*this);
    }

}  // namespace cxxgpr::transform
