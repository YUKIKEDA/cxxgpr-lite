// SPDX-License-Identifier: Apache-2.0
/// @file distance_engine_common.hpp
/// @brief 呼び出し元提供距離に基づく学習・予測エンジン向けの共通内部ヘルパー。

#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/gpr/distance_gpr.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <expected>
#include <variant>
#include <vector>

#include "core/finite_simd.hpp"

/// @brief 内部実装名前空間 `cxxgpr::detail`。
namespace cxxgpr::detail
{
    /// @brief double または float の行列ビューを double ベクトルへコピーし、非有限要素を拒否する。
    /// @details 事前に確保済みの容量を縮小せずに @p out をリサイズするため、ウォームアップ後の
    /// クエリステージングではメモリ確保が発生しない。
    /// @param[in] x_var 元の double または float 列優先ビュー。
    /// @param[out] out rows * cols にリサイズされる出力先ベクトル。
    /// @return 成功時は空の expected、失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput x が空の場合。
    /// @retval GprErrorCode::SizeOverflow rows * cols が std::size_t をオーバーフローする場合。
    /// @retval GprErrorCode::NonFiniteInput x に NaN または Inf が含まれる場合。
    [[nodiscard]] inline std::expected<void, GprError> copy_point_matrix_col_major(
        detail::PointMatrixRef x_var, std::vector<double>& out
    )
    {
        return std::visit(
            [&](auto x) -> std::expected<void, GprError>
        {
            if (x.is_empty() || x.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            const std::size_t n_rows = x.rows();
            const std::size_t n_cols = x.cols();
            auto nm = checked_mul(n_rows, n_cols);
            if (!nm.has_value())
            {
                return std::unexpected(std::move(nm).error());
            }
            out.resize(*nm);
            for (std::size_t col = 0U; col < n_cols; ++col)
            {
                const auto* const src_col = &x(0U, col);
                if (!detail::all_finite_simd(src_col, n_rows))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                double* const dst_col = out.data() + (col * n_rows);
                if constexpr (std::same_as<decltype(x), MatrixRef<double>>)
                {
                    std::copy_n(src_col, n_rows, dst_col);
                }
                else
                {
                    for (std::size_t row = 0U; row < n_rows; ++row)
                    {
                        dst_col[row] = static_cast<double>(src_col[row]);
                    }
                }
            }
            return {};
        }, x_var
        );
    }

    /// @brief double または float の目的変数スパンを検証し、倍精度ベクトルへ拡張コピーする。
    /// @param[in] y_var 元の double または float 目的変数スパン。
    /// @param[out] out y と同じ長さにリサイズされる出力先の double ベクトル。
    /// @return 成功時は空の expected、失敗時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y に NaN または Inf が含まれる場合。
    [[nodiscard]] inline std::expected<void, GprError> copy_target_span_to_double(
        detail::TargetSpanRef y_var, std::vector<double>& out
    )
    {
        return std::visit(
            [&](auto y) -> std::expected<void, GprError>
        {
            if (y.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            if (!detail::all_finite_simd(y.data(), y.size()))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            out.resize(y.size());
            if constexpr (std::same_as<decltype(y), std::span<const double>>)
            {
                std::copy_n(y.data(), y.size(), out.data());
            }
            else
            {
                for (std::size_t i = 0U; i < y.size(); ++i)
                {
                    out[i] = static_cast<double>(y[i]);
                }
            }
            return {};
        }, y_var
        );
    }

}  // namespace cxxgpr::detail
