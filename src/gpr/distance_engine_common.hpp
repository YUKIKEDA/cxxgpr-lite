// SPDX-License-Identifier: Apache-2.0
/// @file distance_engine_common.hpp
/// @brief Shared internal helpers for supplied-distance training and prediction engines.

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

namespace cxxgpr::detail
{
    /// @brief Copies a double or float matrix view into a double vector, rejecting non-finite entries.
    /// @details Resizes @p out without shrinking previously reserved capacity so query staging allocates nothing
    /// once warmed up.
    /// @param[in] x_var Source double or float column-major view.
    /// @param[out] out Destination vector resized to rows * cols.
    /// @return Empty expected on success, or GprError.
    /// @retval GprErrorCode::EmptyInput When x is empty.
    /// @retval GprErrorCode::SizeOverflow When rows * cols overflows std::size_t.
    /// @retval GprErrorCode::NonFiniteInput When x contains NaN or Inf.
    [[nodiscard]] inline std::expected<void, GprError> copy_distance_points(detail::PointMatrixRef x_var, std::vector<double>& out)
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

}  // namespace cxxgpr::detail
