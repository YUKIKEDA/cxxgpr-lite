// SPDX-License-Identifier: Apache-2.0
/// @file detail.hpp
/// @brief 変換実装向けの内部検証および数値要約ヘルパー。
/// @details 正規の入力行列およびターゲットベクトル検証、最小最大区間検証、2 パス
/// 母標準偏差、および安全なゼロスパンフォールバックヘルパーを提供する。

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"

#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <utility>
#include <vector>

/// @brief 変換実装向けの内部検証および数値要約ヘルパー。
namespace cxxgpr::transform::detail
{

    /// @brief 最小最大出力区間 [lo, hi] が有限かつ厳密に順序付けられていることを検証する。
    /// @details NaN、無限大、または hi <= lo の縮退／逆転境界を拒否する。
    /// @param[in] lo ターゲット区間の下端。
    /// @param[in] hi ターゲット区間の上端。
    /// @return 成功時は空の expected、不正な境界時は GprErrorCode::InvalidConfig。
    /// @retval GprErrorCode::InvalidConfig lo または hi が非有限、または hi <= lo の場合。
    [[nodiscard]] inline std::expected<void, GprError> validate_feature_range(double lo, double hi)
    {
        // スケーリング分母が厳密に正となるよう、非有限または縮退／逆転した区間を拒否する。
        if (!std::isfinite(lo) || !std::isfinite(hi) || hi <= lo)
        {
            return std::unexpected(
                GprError::invalid_config(
                    std::format("feature range must satisfy lo < hi and both finite, got [{}, {}]", lo, hi)
                )
            );
        }
        return {};
    }

    /// @brief 列優先の特徴量行列バッファ、および省略可能な列数と出力バッファ長を検証する。
    /// @details 正規の検証順序 EmptyInput -> SizeOverflow -> LengthMismatch ->
    /// DimensionMismatch -> NonFiniteInput を強制する。
    /// @param[in] x 読み取り専用の列優先特徴量バッファ。
    /// @param[in] n_rows サンプル行数。
    /// @param[in] n_cols 特徴量列数。
    /// @param[in] expected_cols n_cols と照合する省略可能な期待特徴量列数。
    /// @param[in] out_size n_rows * n_cols と照合する省略可能な出力バッファ長。
    /// @return 成功時は空の expected、失敗時は最優先の GprError。
    /// @retval GprErrorCode::EmptyInput n_rows == 0、n_cols == 0、または x が空の場合。
    /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローした場合。
    /// @retval GprErrorCode::LengthMismatch x.size() または *out_size が n_rows * n_cols と異なる場合。
    /// @retval GprErrorCode::DimensionMismatch expected_cols が指定され n_cols != *expected_cols の場合。
    /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
    [[nodiscard]] inline std::expected<void, GprError> validate_input_matrix(
        std::span<const double> x,
        std::size_t n_rows,
        std::size_t n_cols,
        std::optional<std::size_t> expected_cols = std::nullopt,
        std::optional<std::size_t> out_size = std::nullopt
    )
    {
        // 正規順序で検証する: EmptyInput -> SizeOverflow -> LengthMismatch -> DimensionMismatch ->
        // NonFiniteInput。
        if (n_rows == 0 || n_cols == 0 || x.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        auto expected = checked_mul(n_rows, n_cols);
        if (!expected)
        {
            return std::unexpected(std::move(expected).error());
        }
        if (auto len_res = require_count(x.size(), *expected, "values"); !len_res)
        {
            return len_res;
        }
        if (out_size.has_value())
        {
            if (auto out_res = require_count(*out_size, *expected, "output values"); !out_res)
            {
                return out_res;
            }
        }
        if (expected_cols.has_value() && n_cols != *expected_cols)
        {
            return std::unexpected(GprError::dimension_mismatch(n_cols, *expected_cols));
        }
        return require_finite(x);
    }

    /// @brief ターゲットまたは予測ベクトルバッファ、および省略可能な出力バッファ長を検証する。
    /// @details 正規の検証順序 EmptyInput -> LengthMismatch -> NonFiniteInput を強制する。
    /// @param[in] y ターゲット値または予測値の読み取り専用スパン。
    /// @param[in] out_size y.size() と照合する省略可能な出力バッファ長。
    /// @return 成功時は空の expected、失敗時は最優先の GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::LengthMismatch out_size が指定され *out_size != y.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    [[nodiscard]] inline std::expected<void, GprError> validate_target_vector(
        std::span<const double> y, std::optional<std::size_t> out_size = std::nullopt
    )
    {
        // 正規順序で検証する: EmptyInput -> LengthMismatch -> NonFiniteInput。
        if (y.empty())
        {
            return std::unexpected(GprError::empty_input());
        }
        if (out_size.has_value())
        {
            if (auto out_res = require_count(*out_size, y.size(), "output values"); !out_res)
            {
                return out_res;
            }
        }
        return require_finite(y);
    }

    /// @brief 非空の有限スパンに対して標本平均および母標準偏差を計算する。
    /// @details 偏差二乗和を N で割る 2 パス計算を行い、母標準偏差が 0 または非有限の場合は
    /// 1.0 にフォールバックする。
    /// @param[in] values サンプル観測値の非空かつ有限なスパン。
    /// @return safe_population_std > 0 を満たすペア {mean, safe_population_std}。
    [[nodiscard]] inline std::pair<double, double> compute_mean_and_population_std(
        std::span<const double> values
    ) noexcept
    {
        // 2 パス評価により中心化二乗偏差の精度を保つ。定数入力はスケール 1.0 にフォールバックする。
        const auto n = static_cast<double>(values.size());
        double sum = 0.0;
        for (const double v : values)
        {
            sum += v;
        }
        const double mean = sum / n;
        double sq_sum = 0.0;
        for (const double v : values)
        {
            const double delta = v - mean;
            sq_sum += delta * delta;
        }
        const double std_dev = std::sqrt(sq_sum / n);
        const double safe_std = (std_dev > 0.0 && std::isfinite(std_dev)) ? std_dev : 1.0;
        return {mean, safe_std};
    }

    /// @brief ゼロまたは非有限スパンに対する 1.0 フォールバック付きで max_val - min_val を計算する。
    /// @details 定数の特徴量やターゲットを変換または逆変換する際のゼロ除算を防止する。
    /// @param[in] max_val 観測された最大値。
    /// @param[in] min_val 観測された最小値。
    /// @return 厳密に正の有限スパン（max_val - min_val が正かつ有限ならその値、そうでなければ 1.0）。
    [[nodiscard]] inline double safe_span(double max_val, double min_val) noexcept
    {
        // 極値が一致するか差が無限大へオーバーフローする場合は単位スパン 1.0 にフォールバックする。
        const double span = max_val - min_val;
        if (span > 0.0 && std::isfinite(span))
        {
            return span;
        }
        return 1.0;
    }

    /// @brief 多相変換スマートポインタのベクタをディープクローンする（ヌル要素はスキップ）。
    /// @tparam Ptr `clone()` メソッドを公開するスマートポインタ型。
    /// @param[in] src 多相変換ポインタのコピー元ベクタ。
    /// @return `src` 内のすべての非ヌル要素のディープコピーを保持するベクタ。
    template <typename Ptr> [[nodiscard]] inline std::vector<Ptr> clone_ptr_vec(const std::vector<Ptr>& src)
    {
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

}  // namespace cxxgpr::transform::detail
