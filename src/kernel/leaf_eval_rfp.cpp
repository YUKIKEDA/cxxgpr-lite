// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval_rfp.cpp
/// @brief RFP lower-triangular Gram evaluation and ARD incremental s^2 cache kernels for leaves.

#include "kernel/leaf_eval_common.hpp"

namespace cxxgpr::detail
{
    using namespace leaf_eval_internal;

    namespace
    {

        /// @brief Computes the column-major packed lower-triangular index for symmetric entry `(row, col)`.
        /// @details Maps `(row, col)` with $r = \max(\text{row}, \text{col})$ and $c = \min(\text{row}, \text{col})$
        /// to $c(2n - c - 1)/2 + r$.
        /// @param[in] n Square matrix side length.
        /// @param[in] row Row coordinate.
        /// @param[in] col Column coordinate.
        /// @return Linear offset into a packed lower-triangular block of length $n(n + 1)/2$.
        [[nodiscard]] inline std::size_t packed_lower_index(std::size_t n, std::size_t row, std::size_t col) noexcept
        {
            const std::size_t r = row >= col ? row : col;
            const std::size_t c = row >= col ? col : row;
            return ((c * ((2U * n) - c - 1U)) / 2U) + r;
        }

        /// @brief Computes ARD-scaled squared distance $s^2$ from packed differences using precomputed inverse-squared
        /// weights.
        /// @details Multiplies each dimension's packed entry by `weights[dim] = 1 / ell_dim^2` instead of dividing in
        /// the inner loop.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] packed Packed lower-triangular squared differences laid out as `dims x per_dim`.
        /// @param[in] n Number of points.
        /// @param[in] per_dim Stride between consecutive feature dimension blocks, equal to $n(n + 1)/2$.
        /// @param[in] weights Precomputed inverse-squared lengthscales.
        /// @param[in] row Row point index.
        /// @param[in] col Column point index.
        /// @return ARD-scaled squared distance $s^2$.
        /// @brief Lightweight non-owning adapter over packed square ARD squared differences.
        /// @tparam T Storage floating-point scalar type.
        template <KernelScalarConcept T> struct ArdSquareView
        {
            /// @brief Packed lower-triangular `(dx_d)^2` buffer when non-empty.
            std::span<const T> packed;
            /// @brief Square matrix order `n`.
            std::size_t n{0U};
            /// @brief Lower-triangle entry count per dimension `n * (n + 1) / 2`.
            std::size_t per_dim{0U};

            /// @brief Reads symmetric squared difference for dimension `dim` and pair `(row, col)`.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] row Zero-based row index.
            /// @param[in] col Zero-based column index.
            /// @return Stored `(x_{row, dim} - x_{col, dim})^2` entry.
            [[nodiscard]] T at(std::size_t dim, std::size_t row, std::size_t col) const noexcept
            {
                return packed[(dim * per_dim) + packed_lower_index(n, row, col)];
            }

            /// @brief Returns contiguous pointer to lower-triangular column slice starting at `(row_begin, col)`.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @return Pointer to contiguous column entries `[row_begin .. n - 1]`.
            [[nodiscard]] const T* lower_col_ptr(std::size_t dim, std::size_t col, std::size_t row_begin) const noexcept
            {
                const std::size_t col_packed_base = ((col * ((2U * n) - col - 1U)) / 2U) + row_begin;
                return &packed[(dim * per_dim) + col_packed_base];
            }

            /// @brief Accumulates weighted lower-triangular column slice `[row_begin .. row_begin + len)` into `dst`.
            /// @param[out] dst Destination slice receiving weighted squared distances.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @param[in] weights Precomputed per-dimension inverse lengthscale squared weights.
            /// @param[in] len Number of contiguous elements in the slice.
            void accum_lower_col(
                T* dst, std::size_t col, std::size_t row_begin, ArdWeightView<T> weights, std::size_t len
            ) const noexcept
            {
                detail::scale_set_slice(dst, lower_col_ptr(0U, col, row_begin), weights[0U], len);
                for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                {
                    detail::axpy_slice(dst, lower_col_ptr(dim, col, row_begin), weights[dim], len);
                }
            }

            /// @brief Adds scaled lower-triangular slice for dimension `dim` into `dst`.
            /// @param[in,out] dst Destination slice updated in place.
            /// @param[in] dim Zero-based feature dimension index.
            /// @param[in] col Zero-based column index.
            /// @param[in] row_begin Starting row index (`row_begin >= col`).
            /// @param[in] delta_w Incremental weight change applied to dimension `dim`.
            /// @param[in] len Number of contiguous elements in the slice.
            void axpy_lower_col(
                T* dst, std::size_t dim, std::size_t col, std::size_t row_begin, T delta_w, std::size_t len
            ) const noexcept
            {
                detail::axpy_slice(dst, lower_col_ptr(dim, col, row_begin), delta_w, len);
            }
        };






        /// @brief Single changed-dimension weight delta descriptor for stack-local ARD updates.
        struct ArdDeltaDim
        {
            /// @brief Changed coordinate dimension index.
            std::size_t dim = 0U;
            /// @brief Inverse-squared lengthscale delta `(1 / ell_new^2) - (1 / ell_old^2)`.
            double delta_w = 0.0;
        };

        /// @brief Stack-buffered capacity for fast enumeration of changed ARD dimensions without heap allocation.
        constexpr std::size_t k_inline_ard_delta_cap = 32U;

        /// @brief Analyzed plan describing whether an incremental ARD update is numerically safe.
        struct ArdDeltaPlan
        {
            /// @brief True when delta AXPY/coordinate updates are numerically safe and within the dim/step budget.
            bool can_increment = false;
            /// @brief Total number of dimensions whose bit patterns differ from `prev_ls`.
            std::size_t changed_dims = 0U;
            /// @brief Count of entries captured in `inline_deltas` (`<= k_inline_ard_delta_cap`).
            std::size_t inline_count = 0U;
            /// @brief Stack array of changed dimension descriptors used when `changed_dims <= k_inline_ard_delta_cap`.
            std::array<ArdDeltaDim, k_inline_ard_delta_cap> inline_deltas{};
        };

        /// @brief Validates inputs shared by incremental ARD evaluation and cache commit helpers.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] leaf ARD kernel leaf variant.
        /// @param[in] ls Current per-dimension lengthscale span.
        /// @param[in] x Training coordinate matrix (required when `ard_packed` is empty).
        /// @param[in] ard_packed Precomputed lower-packed per-dimension `(dx_d)^2` buffer, or empty.
        /// @brief Input mode resolved for ARD square kernel evaluation.
        struct ArdInputMode
        {
            /// @brief True when reading supplied packed ARD differences instead of coordinate `x`.
            bool use_supplied{false};
        };

        /// @brief Validates supplied packed ARD inputs or fallback coordinate matrix `x`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] leaf ARD leaf variant.
        /// @param[in] ls Lengthscale vector.
        /// @param[in] x Coordinate matrix used when @p ard_packed is empty.
        /// @param[in] ard_packed Packed lower-triangular differences.
        /// @param[in] n Expected point count.
        /// @return Resolved `ArdInputMode`, or `GprError`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<ArdInputMode, GprError> validate_ard_incremental_inputs(
            const KernelLeaf& leaf,
            std::span<const double> ls,
            MatrixRef<T> x,
            std::span<const T> ard_packed,
            std::size_t n
        )
        {
            if (n == 0U || ls.empty())
            {
                return std::unexpected(GprError::empty_input());
            }
            if (!std::holds_alternative<RbfArdKernel>(leaf) && !std::holds_alternative<MaternArdKernel>(leaf)
                && !std::holds_alternative<RationalQuadraticArdKernel>(leaf))
            {
                return std::unexpected(GprError::unsupported_kernel_operation("leaf is not an ARD kernel"));
            }
            const std::size_t per_dim = (n * (n + 1U)) / 2U;
            if (!ard_packed.empty())
            {
                if (ard_packed.size() != ls.size() * per_dim)
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache size mismatch"));
                }
                return ArdInputMode{.use_supplied = true};
            }
            if (x.is_empty() || x.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (x.rows() != n)
            {
                return std::unexpected(GprError::length_mismatch("point matrix row count mismatch"));
            }
            if (auto d_ok = check_ard_dim<T>(x.cols(), ls.size()); !d_ok.has_value())
            {
                return std::unexpected(d_ok.error());
            }
            return ArdInputMode{.use_supplied = false};
        }

        /// @brief Inspects lengthscale deltas against `prev_ls` to decide whether $O(n^2)$ incremental updates apply.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] ls Current per-dimension lengthscale span.
        /// @param[in] prev_ls Previously cached lengthscale baseline.
        /// @param[in] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in] inc_steps Consecutive incremental steps applied since last rebuild.
        /// @param[in] max_inc_steps Upper exclusive bound on allowed `inc_steps`.
        /// @return Populated `ArdDeltaPlan`.
        template <KernelScalarConcept T>
        [[nodiscard]] ArdDeltaPlan analyze_ard_delta(
            std::span<const double> ls,
            std::span<const double> prev_ls,
            bool s2_valid,
            std::size_t inc_steps,
            std::size_t max_inc_steps
        ) noexcept
        {
            constexpr double k_min_w_ratio = std::same_as<T, float> ? 0.25 : 1e-2;
            constexpr double k_max_w_ratio = std::same_as<T, float> ? 4.0 : 1e2;
            ArdDeltaPlan plan{};
            plan.can_increment = s2_valid && (inc_steps < max_inc_steps);
            if (!plan.can_increment)
            {
                return plan;
            }
            const std::size_t d = ls.size();
            for (std::size_t dim = 0U; dim < d; ++dim)
            {
                if (std::bit_cast<std::uint64_t>(prev_ls[dim]) == std::bit_cast<std::uint64_t>(ls[dim]))
                {
                    continue;
                }
                ++plan.changed_dims;
                const double old_ell = prev_ls[dim];
                const double new_ell = ls[dim];
                if (!(old_ell > 0.0) || !(new_ell > 0.0))
                {
                    plan.can_increment = false;
                    return plan;
                }
                const double old_w = 1.0 / (old_ell * old_ell);
                const double new_w = 1.0 / (new_ell * new_ell);
                const double ratio = new_w / old_w;
                // Guard against underflowed weights or catastrophic cancellation on large jumps.
                if (!std::isfinite(old_w) || !std::isfinite(new_w)
                    || !(ratio >= k_min_w_ratio && ratio <= k_max_w_ratio))
                {
                    plan.can_increment = false;
                    return plan;
                }
                if (plan.inline_count < k_inline_ard_delta_cap)
                {
                    plan.inline_deltas[plan.inline_count++] = ArdDeltaDim{.dim = dim, .delta_w = new_w - old_w};
                }
            }
            if ((plan.changed_dims * 2U) > d)
            {
                plan.can_increment = false;
            }
            return plan;
        }

        /// @brief Verifies finiteness of uncached coordinate columns touched by `plan`.
        /// @tparam T Storage floating-point scalar type.
        /// @param[in] x Coordinate matrix `(n, d)`.
        /// @param[in] ls Current lengthscales.
        /// @param[in] prev_ls Baseline lengthscales.
        /// @param[in] plan Analyzed delta plan.
        /// @return Empty expected if all touched columns are finite, or `NonFiniteInput`.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_uncached_changed_cols(
            MatrixRef<T> x, std::span<const double> ls, std::span<const double> prev_ls, const ArdDeltaPlan& plan
        )
        {
            const std::size_t n = x.rows();
            if (plan.changed_dims <= k_inline_ard_delta_cap)
            {
                for (std::size_t idx = 0U; idx < plan.inline_count; ++idx)
                {
                    if (!detail::all_finite_slice(x.col(plan.inline_deltas[idx].dim).data(), n))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                }
                return {};
            }
            for (std::size_t dim = 0U; dim < ls.size(); ++dim)
            {
                if (std::bit_cast<std::uint64_t>(prev_ls[dim]) == std::bit_cast<std::uint64_t>(ls[dim]))
                {
                    continue;
                }
                if (!detail::all_finite_slice(x.col(dim).data(), n))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }



    }  // namespace











    namespace
    {

        /// @brief Transforms cached ARD weighted squared distances on one RFP slice into kernel values.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf ARD kernel leaf variant (RBF, Matern, or RationalQuadratic).
        /// @param[in] s2_ptr Input pointer to ARD weighted squared distances on the slice.
        /// @param[out] out_ptr Output pointer receiving kernel slice values (may alias @p s2_ptr).
        /// @param[in] len Number of elements in the RFP slice.
        /// @param[in] diag_pos Index of the diagonal entry within the slice.
        template <KernelScalarConcept T>
        void transform_ard_rfp_slice_from_s2(
            const KernelLeaf& leaf,
            const T* s2_ptr,
            T* out_ptr,
            std::size_t len,
            std::size_t diag_pos
        ) noexcept
        {
            if (out_ptr != s2_ptr)
            {
                std::copy_n(s2_ptr, len, out_ptr);
            }
            out_ptr[diag_pos] = T{0};
            if (std::holds_alternative<RbfArdKernel>(leaf))
            {
                detail::exp_scaled_nonpos_in_place(out_ptr, len, T{-0.5});
                return;
            }
            if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
            {
                detail::matern_s2_in_place(out_ptr, len, matern_scale_sq<T>(mat->nu()), mat->nu());
                return;
            }
            if (const auto* rq = std::get_if<RationalQuadraticArdKernel>(&leaf))
            {
                const T alpha = static_cast<T>(rq->alpha());
                const T rq_scale = T{1} / (T{2} * alpha);
                transform_rq_slice_in_place(out_ptr, len, rq_scale, alpha);
            }
        }

        /// @brief Validates coordinate matrix dimensions, finiteness, and RFP buffer order.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] x Input point coordinate matrix.
        /// @param[in] out Destination square RFP buffer.
        /// @return Empty expected value on success, or @c GprError on empty, mismatched, or non-finite input.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points(MatrixRef<T> x, RfpMut<T> out)
        {
            if (x.is_empty() || x.data() == nullptr || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.order() != x.rows())
            {
                return std::unexpected(GprError::length_mismatch("RFP output order does not match x.rows()"));
            }
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            if (x.is_contiguous())
            {
                if (!detail::all_finite_slice(x.data(), n * d))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0U; col < d; ++col)
            {
                if (!detail::all_finite_slice(x.col(col).data(), n))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief Validates a dense symmetric squared-distance matrix against an RFP output buffer.
        /// @tparam DistT Distance scalar type (`double` or `float`).
        /// @tparam OutT RFP output scalar type (`double` or `float`).
        /// @param[in] dist Dense square matrix whose lower triangle holds squared distances.
        /// @param[in] out Destination square RFP buffer.
        /// @param[in] validate_entries If true, verifies lower-triangle elements are finite.
        /// @return Empty expected value on success, or @c GprError on invalid shape or non-finite input.
        template <typename DistT, KernelScalarConcept OutT>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_dist(
            MatrixRef<DistT> dist, RfpMut<OutT> out, bool validate_entries
        )
        {
            if (dist.is_empty() || dist.data() == nullptr || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (dist.rows() != dist.cols())
            {
                return std::unexpected(
                    GprError::length_mismatch("distance matrix for square evaluation must be square")
                );
            }
            if (out.order() != dist.rows())
            {
                return std::unexpected(GprError::length_mismatch("RFP output order does not match dist order"));
            }
            if (validate_entries)
            {
                const std::size_t n = dist.rows();
                for (std::size_t col = 0U; col < n; ++col)
                {
                    if (!detail::all_finite_slice(&dist(col, col), n - col))
                    {
                        return std::unexpected(GprError::non_finite_input());
                    }
                }
            }
            return {};
        }

        /// @brief Validates a packed column-major lower-triangle squared-distance span against an RFP buffer.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] packed_lower Packed lower-triangle squared-distance span of length @c n*(n+1)/2.
        /// @param[in] n Matrix order n.
        /// @param[in] out Destination square RFP buffer.
        /// @param[in] validate_entries If true, verifies all packed entries are finite.
        /// @return Empty expected value on success, or @c GprError on invalid length, shape, or non-finite input.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_rfp_packed_dist(
            std::span<const T> packed_lower, std::size_t n, RfpMut<T> out, bool validate_entries
        )
        {
            if (n == 0U || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.order() != n)
            {
                return std::unexpected(GprError::length_mismatch("RFP output order does not match n"));
            }
            if (packed_lower.size() != (n * (n + 1U)) / 2U)
            {
                return std::unexpected(GprError::length_mismatch("packed distance span length mismatch"));
            }
            if (validate_entries && !detail::all_finite_slice(packed_lower.data(), packed_lower.size()))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            return {};
        }

        /// @brief Abstraction unifying dense and packed column-major lower-triangular squared-distance sources.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        template <KernelScalarConcept T> struct SquareDistRfpSource
        {
            /// @brief Non-empty dense view when reading from a square storage-precision matrix.
            MatrixRef<T> dense;
            /// @brief Packed column-major lower-triangle span when @ref dense is empty.
            std::span<const T> packed;
            /// @brief Square matrix order n.
            std::size_t n = 0;

            /// @brief Reads entry (row, col) from the active lower-triangular source.
            /// @param[in] row Row index with @c row >= col.
            /// @param[in] col Column index.
            /// @return Squared distance value at (row, col).
            [[nodiscard]] T at_lower(std::size_t row, std::size_t col) const noexcept
            {
                if (!dense.is_empty())
                {
                    return dense(row, col);
                }
                return packed[rfp_packed_lower_index(n, row, col)];
            }

            /// @brief Returns a pointer to diagonal element (col, col) along contiguous column @p col.
            /// @param[in] col Column index.
            /// @return Pointer to entry (col, col) followed by column lower entries.
            [[nodiscard]] const T* lower_col_ptr(std::size_t col) const noexcept
            {
                if (!dense.is_empty())
                {
                    return &dense(col, col);
                }
                return &packed[rfp_packed_lower_index(n, col, col)];
            }

            /// @brief Copies `[col .. col + len)` lower-triangular slice into `dst`.
            /// @param[in] col Zero-based column index.
            /// @param[out] dst Destination slice buffer of length at least `len`.
            /// @param[in] len Number of contiguous elements to copy.
            void copy_lower_col(std::size_t col, T* dst, std::size_t len) const noexcept
            {
                std::copy_n(lower_col_ptr(col), len, dst);
            }
        };

        /// @brief Copies squared distances into RFP slices in parallel and applies @p slice_fn to each slice.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @tparam SliceFn Callable invoked as @c slice_fn(ptr, len) on each populated RFP slice.
        /// @param[in] src Unified dense or packed lower-triangular squared-distance source.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] slice_fn In-place kernel transform applied to each RFP slice.
        template <KernelScalarConcept T, typename SliceFn>
        void eval_sq_dist_rfp_slices(const SquareDistRfpSource<T>& src, RfpMut<T> out, SliceFn&& slice_fn) noexcept
        {
            const std::size_t n = src.n;
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    if (sl.is_col_slice)
                    {
                        src.copy_lower_col(sl.anchor, sl.ptr, sl.len);
                    }
                    else
                    {
                        for (std::size_t k = 0U; k < sl.len; ++k)
                        {
                            sl.ptr[k] = src.at_lower(sl.anchor, sl.partner_begin + k);
                        }
                    }
                    slice_fn(sl.ptr, sl.len);
                }
            }
            );
        }

        /// @brief Evaluates an isotropic or distance-supplied leaf kernel from @p src into RFP storage.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf Kernel leaf variant to evaluate.
        /// @param[in] src Pre-validated dense or packed lower-triangular squared-distance source.
        /// @param[out] out Destination square RFP buffer.
        /// @return Empty expected value on success, or @c GprError if the leaf requires coordinates.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> eval_leaf_dist_source_rfp(
            const KernelLeaf& leaf, const SquareDistRfpSource<T>& src, RfpMut<T> out
        )
        {
            const std::size_t n = src.n;
            if (const auto* rbf = std::get_if<RbfKernel>(&leaf))
            {
                const T ell = static_cast<T>(rbf->lengthscale());
                const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                eval_sq_dist_rfp_slices(src, out, [neg_inv_2l2](T* ptr, std::size_t len) noexcept {
                    detail::exp_scaled_nonpos_in_place(ptr, len, neg_inv_2l2);
                });
                return {};
            }
            if (const auto* mat = std::get_if<MaternKernel>(&leaf))
            {
                const T scale_sq =
                    matern_scale_sq<T>(mat->nu()) / static_cast<T>(mat->lengthscale() * mat->lengthscale());
                const MaternNu nu = mat->nu();
                eval_sq_dist_rfp_slices(src, out, [scale_sq, nu](T* ptr, std::size_t len) noexcept {
                    detail::matern_s2_in_place(ptr, len, scale_sq, nu);
                });
                return {};
            }
            if (const auto* per = std::get_if<PeriodicKernel>(&leaf))
            {
                const T ell = static_cast<T>(per->lengthscale());
                const T period = static_cast<T>(per->period());
                const T neg_coeff = -T{2} / (ell * ell);
                const T pi_p = std::numbers::pi_v<T> / period;
                eval_sq_dist_rfp_slices(src, out, [neg_coeff, pi_p](T* ptr, std::size_t len) noexcept {
                    transform_periodic_d2_slice_in_place(ptr, len, neg_coeff, pi_p);
                });
                return {};
            }
            if (const auto* rq = std::get_if<RationalQuadraticKernel>(&leaf))
            {
                const T ell = static_cast<T>(rq->lengthscale());
                const T alpha = static_cast<T>(rq->alpha());
                const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                eval_sq_dist_rfp_slices(src, out, [w_scale, alpha](T* ptr, std::size_t len) noexcept {
                    transform_rq_slice_in_place(ptr, len, w_scale, alpha);
                });
                return {};
            }
            if (const auto* ck = std::get_if<ConstantKernel>(&leaf))
            {
                fill_rfp(out, static_cast<T>(ck->constant()));
                return {};
            }
            if (const auto* wk = std::get_if<WhiteKernel>(&leaf))
            {
                fill_rfp(out, T{0});
                const T var = static_cast<T>(wk->variance());
                for (std::size_t s = 0U; s < n; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    sl.ptr[sl.diag_pos] = var;
                }
                return {};
            }
            return std::unexpected(
                GprError::unsupported_kernel_operation("coordinate-dependent leaf cannot use squared distances")
            );
        }

        /// @brief Computes weighted squared distances from coordinates directly into RFP slices.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @tparam SliceFn Callable invoked as @c slice_fn(ptr, len) after optional s^2 capture.
        /// @param[in] x Coordinate matrix (n x d).
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] weights Optional per-dimension weights @c 1/l_j^2; empty implies unit weights.
        /// @param[in] slice_fn In-place kernel transform applied to each slice after computing squared distances.
        template <KernelScalarConcept T, typename SliceFn>
        void eval_points_sq_dist_rfp_slices(
            MatrixRef<T> x,
            RfpMut<T> out,
            ArdWeightView<T> weights,
            SliceFn&& slice_fn
        ) noexcept
        {
            const std::size_t n = x.rows();
            const std::size_t d = x.cols();
            const bool use_weights = !weights.empty();
            const T w0 = use_weights ? weights[0U] : T{1};
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    detail::set_scaled_sq_diff_slice(
                        sl.ptr, x.col(0U).data() + sl.partner_begin, x(sl.anchor, 0U), w0, sl.len
                    );
                    for (std::size_t dim = 1U; dim < d; ++dim)
                    {
                        const auto col_vec = x.col(dim);
                        const T w_d = use_weights ? weights[dim] : T{1};
                        detail::add_scaled_sq_diff_slice(
                            sl.ptr, col_vec.data() + sl.partner_begin, col_vec[sl.anchor], w_d, sl.len
                        );
                    }
                    sl.ptr[sl.diag_pos] = T{0};
                    slice_fn(sl.ptr, sl.len);
                }
            }
            );
        }

        /// @brief Combines supplied per-dimension ARD squared distances directly into RFP slices.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @tparam SliceFn Callable invoked as @c slice_fn(ptr, len) after optional s^2 capture.
        /// @param[in] ard View over supplied packed per-dimension lower-triangle distances.
        /// @param[in] weights Per-dimension inverse squared lengthscales.
        /// @param[out] out Destination square RFP buffer.
        /// @param[in] slice_fn In-place kernel transform applied to each combined RFP slice.
        template <KernelScalarConcept T, typename SliceFn>
        void eval_packed_ard_rfp_slices(
            const ArdSquareView<T>& ard,
            ArdWeightView<T> weights,
            RfpMut<T> out,
            SliceFn&& slice_fn
        ) noexcept
        {
            const std::size_t n = ard.n;
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    if (sl.is_col_slice)
                    {
                        ard.accum_lower_col(sl.ptr, sl.anchor, sl.anchor, weights, sl.len);
                    }
                    else
                    {
                        const T w0 = weights[0U];
                        for (std::size_t k = 0U; k < sl.diag_pos; ++k)
                        {
                            sl.ptr[k] = ard.at(0U, sl.anchor, sl.partner_begin + k) * w0;
                        }
                        for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                        {
                            const T wd = weights[dim];
                            for (std::size_t k = 0U; k < sl.diag_pos; ++k)
                            {
                                sl.ptr[k] += ard.at(dim, sl.anchor, sl.partner_begin + k) * wd;
                            }
                        }
                    }
                    sl.ptr[sl.diag_pos] = T{0};
                    slice_fn(sl.ptr, sl.len);
                }
            }
            );
        }

        /// @brief Transforms a precomputed ARD s^2 RFP buffer into kernel values in parallel.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf ARD kernel leaf variant.
        /// @param[in] s2_rfp_span Precomputed ARD weighted squared distances stored in RFP layout.
        /// @param[in] n Matrix order n.
        /// @param[out] out Destination square RFP buffer.
        template <KernelScalarConcept T>
        void eval_ard_from_s2_rfp(
            const KernelLeaf& leaf, std::span<const T> s2_rfp_span, std::size_t n, RfpMut<T> out
        ) noexcept
        {
            const RfpRef<T> s2_rfp(s2_rfp_span.data(), n);
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto src_sl = rfp_slice(s2_rfp, s);
                    const auto dst_sl = rfp_slice(out, s);
                    transform_ard_rfp_slice_from_s2(
                        leaf, src_sl.ptr, dst_sl.ptr, dst_sl.len, dst_sl.diag_pos
                    );
                }
            }
            );
        }

        /// @brief Applies sparse ARD lengthscale delta updates to one RFP s^2 slice.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in,out] dst_ptr Pointer to cached s^2 entries for slice @p sl.
        /// @param[in] sl Geometry descriptor for the current RFP slice.
        /// @param[in] use_supplied True when reading per-dimension supplied distances rather than coordinates @p x.
        /// @param[in] x Coordinate matrix used when @p use_supplied is false.
        /// @param[in] ard Supplied per-dimension distance view used when @p use_supplied is true.
        /// @param[in] ls Current ARD lengthscale vector.
        /// @param[in] prev_ls Previously committed ARD lengthscale vector.
        /// @param[in] plan Analyzed delta plan listing changed dimensions.
        template <KernelScalarConcept T>
        void apply_ard_delta_rfp_slice(
            T* dst_ptr,
            const RfpSlice<T>& sl,
            bool use_supplied,
            MatrixRef<T> x,
            const ArdSquareView<T>& ard,
            std::span<const double> ls,
            std::span<const double> prev_ls,
            const ArdDeltaPlan& plan
        ) noexcept
        {
            auto add_dim_delta = [&](std::size_t dim, double delta_w_d) noexcept
            {
                const T delta_w = static_cast<T>(delta_w_d);
                if (delta_w == T{0})
                {
                    return;
                }
                if (use_supplied)
                {
                    if (sl.is_col_slice)
                    {
                        ard.axpy_lower_col(dst_ptr, dim, sl.anchor, sl.anchor, delta_w, sl.len);
                    }
                    else
                    {
                        for (std::size_t k = 0U; k < sl.diag_pos; ++k)
                        {
                            dst_ptr[k] += ard.at(dim, sl.anchor, sl.partner_begin + k) * delta_w;
                        }
                    }
                }
                else
                {
                    const auto col_vec = x.col(dim);
                    detail::add_scaled_sq_diff_slice(
                        dst_ptr, col_vec.data() + sl.partner_begin, col_vec[sl.anchor], delta_w, sl.len
                    );
                }
            };
            if (plan.changed_dims <= k_inline_ard_delta_cap)
            {
                for (std::size_t idx = 0U; idx < plan.inline_count; ++idx)
                {
                    add_dim_delta(plan.inline_deltas[idx].dim, plan.inline_deltas[idx].delta_w);
                }
                return;
            }
            for (std::size_t dim = 0U; dim < ls.size(); ++dim)
            {
                if (std::bit_cast<std::uint64_t>(prev_ls[dim]) == std::bit_cast<std::uint64_t>(ls[dim]))
                {
                    continue;
                }
                const double old_w = 1.0 / (prev_ls[dim] * prev_ls[dim]);
                const double new_w = 1.0 / (ls[dim] * ls[dim]);
                add_dim_delta(dim, new_w - old_w);
            }
        }

        /// @brief Fully recomputes the ARD s^2 RFP cache from inputs and optionally evaluates the kernel output.
        /// @tparam T Scalar evaluation type (@c double or @c float).
        /// @param[in] leaf ARD kernel leaf variant.
        /// @param[in] ls Current ARD lengthscale vector.
        /// @param[in] x Coordinate matrix when using coordinate inputs.
        /// @param[in] ard Supplied per-dimension distance view when using supplied inputs.
        /// @param[in] use_supplied True to consume @p ard instead of @p x.
        /// @param[in] n Square matrix order n.
        /// @param[out] ard_s2_cache Destination span storing recomputed s^2 entries in RFP layout.
        /// @param[in,out] eval_out Optional RFP output receiving evaluated kernel values when non-null.
        /// @return Empty expected value on success, or @c GprError on invalid weights.
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> rebuild_ard_s2_rfp(
            const KernelLeaf& leaf,
            std::span<const double> ls,
            MatrixRef<T> x,
            const ArdSquareView<T>& ard,
            bool use_supplied,
            std::size_t n,
            std::span<T> ard_s2_cache,
            RfpMut<T>* eval_out
        )
        {
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                parallel_for_rfp_slices(
                    n, 128U, [&](std::size_t s_begin, std::size_t s_end)
                {
                    for (std::size_t s = s_begin; s < s_end; ++s)
                    {
                        const auto s2_sl = rfp_slice(s2_rfp, s);
                        if (use_supplied)
                        {
                            if (s2_sl.is_col_slice)
                            {
                                ard.accum_lower_col(s2_sl.ptr, s2_sl.anchor, s2_sl.anchor, weights, s2_sl.len);
                            }
                            else
                            {
                                const T w0 = weights[0U];
                                for (std::size_t k = 0U; k < s2_sl.diag_pos; ++k)
                                {
                                    s2_sl.ptr[k] = ard.at(0U, s2_sl.anchor, s2_sl.partner_begin + k) * w0;
                                }
                                for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                                {
                                    const T wd = weights[dim];
                                    for (std::size_t k = 0U; k < s2_sl.diag_pos; ++k)
                                    {
                                        s2_sl.ptr[k] += ard.at(dim, s2_sl.anchor, s2_sl.partner_begin + k) * wd;
                                    }
                                }
                            }
                        }
                        else
                        {
                            detail::set_scaled_sq_diff_slice(
                                s2_sl.ptr, x.col(0U).data() + s2_sl.partner_begin, x(s2_sl.anchor, 0U), weights[0U],
                                s2_sl.len
                            );
                            for (std::size_t dim = 1U; dim < weights.size(); ++dim)
                            {
                                const auto col_vec = x.col(dim);
                                detail::add_scaled_sq_diff_slice(
                                    s2_sl.ptr, col_vec.data() + s2_sl.partner_begin, col_vec[s2_sl.anchor],
                                    weights[dim], s2_sl.len
                                );
                            }
                        }
                        s2_sl.ptr[s2_sl.diag_pos] = T{0};
                        if (eval_out != nullptr)
                        {
                            const auto out_sl = rfp_slice(*eval_out, s);
                            transform_ard_rfp_slice_from_s2(
                                leaf, s2_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos
                            );
                        }
                    }
                }
                );
                return {};
            }
            );
        }

    }  // namespace

    /// @brief Evaluates an isotropic or distance leaf from a dense lower-triangle distance matrix into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] dist Square matrix whose lower triangle holds pairwise squared distances.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] validate_entries If true, validates finiteness of lower-triangle entries.
    /// @return Empty expected value on success, or @c GprError on validation or leaf failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_dist_rfp(
        const KernelLeaf& leaf,
        MatrixRef<T> dist,
        RfpMut<T> out,
        bool validate_entries
    )
    {
        if (auto v = validate_rfp_dist(dist, out, validate_entries); !v.has_value())
        {
            return v;
        }
        return eval_leaf_dist_source_rfp(
            leaf, SquareDistRfpSource<T>{.dense = dist, .packed = {}, .n = dist.rows()}, out
        );
    }

    /// @brief Evaluates an isotropic or distance leaf from packed lower-triangle squared distances into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] packed_lower Packed column-major lower-triangle squared distances.
    /// @param[in] n Square matrix order n.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] validate_entries If true, validates finiteness of packed entries.
    /// @return Empty expected value on success, or @c GprError on validation or leaf failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_dist_packed_rfp(
        const KernelLeaf& leaf,
        std::span<const T> packed_lower,
        std::size_t n,
        RfpMut<T> out,
        bool validate_entries
    )
    {
        if (auto v = validate_rfp_packed_dist<T>(packed_lower, n, out, validate_entries); !v.has_value())
        {
            return v;
        }
        return eval_leaf_dist_source_rfp(
            leaf, SquareDistRfpSource<T>{.dense = {}, .packed = packed_lower, .n = n}, out
        );
    }

    /// @brief Evaluates any built-in leaf kernel from training coordinates directly into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf Kernel leaf variant.
    /// @param[in] x Coordinate matrix (n x d).
    /// @param[out] out Destination square RFP buffer.
    /// @param[in] cached_ls Optional cached ARD lengthscales matching dimension d.
    /// @return Empty expected value on success, or @c GprError on invalid input or evaluation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_points_rfp(
        const KernelLeaf& leaf,
        MatrixRef<T> x,
        RfpMut<T> out,
        std::span<const double> cached_ls
    )
    {
        if (auto v = validate_rfp_points(x, out); !v.has_value())
        {
            return v;
        }
        const std::size_t n = x.rows();
        return std::visit(
            [&](const auto& k) -> std::expected<void, GprError>
        {
            using LeafT = std::decay_t<decltype(k)>;
            if constexpr (std::is_same_v<LeafT, RbfKernel>)
            {
                const T ell = static_cast<T>(k.lengthscale());
                const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [neg_inv_2l2](T* ptr, std::size_t len) noexcept
                { detail::exp_scaled_nonpos_in_place(ptr, len, neg_inv_2l2); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, RbfArdKernel>)
            {
                return with_ard_ls(
                    k, cached_ls, [&](std::span<const double> ls)
                {
                    if (auto d = check_ard_dim<T>(x.cols(), ls.size()); !d.has_value())
                    {
                        return d;
                    }
                    return with_ard_inv_ell2<T>(
                        ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                    {
                        eval_points_sq_dist_rfp_slices(x, out, weights, [](T* ptr, std::size_t len) noexcept {
                            detail::exp_scaled_nonpos_in_place(ptr, len, T{-0.5});
                        });
                        return {};
                    }
                    );
                }
                );
            }
            else if constexpr (std::is_same_v<LeafT, MaternKernel>)
            {
                const T scale_sq = matern_scale_sq<T>(k.nu()) / static_cast<T>(k.lengthscale() * k.lengthscale());
                const MaternNu nu = k.nu();
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [scale_sq, nu](T* ptr, std::size_t len) noexcept
                { detail::matern_s2_in_place(ptr, len, scale_sq, nu); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, MaternArdKernel>)
            {
                return with_ard_ls(
                    k, cached_ls, [&](std::span<const double> ls)
                {
                    if (auto d = check_ard_dim<T>(x.cols(), ls.size()); !d.has_value())
                    {
                        return d;
                    }
                    const T c = matern_scale_sq<T>(k.nu());
                    const MaternNu nu = k.nu();
                    return with_ard_inv_ell2<T>(
                        ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                    {
                        eval_points_sq_dist_rfp_slices(
                            x, out, weights, [c, nu](T* ptr, std::size_t len) noexcept
                        { detail::matern_s2_in_place(ptr, len, c, nu); }
                        );
                        return {};
                    }
                    );
                }
                );
            }
            else if constexpr (std::is_same_v<LeafT, PeriodicKernel>)
            {
                const T ell = static_cast<T>(k.lengthscale());
                const T period = static_cast<T>(k.period());
                const T neg_coeff = -T{2} / (ell * ell);
                const T pi_p = std::numbers::pi_v<T> / period;
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [neg_coeff, pi_p](T* ptr, std::size_t len) noexcept
                { transform_periodic_d2_slice_in_place(ptr, len, neg_coeff, pi_p); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, RationalQuadraticKernel>)
            {
                const T ell = static_cast<T>(k.lengthscale());
                const T alpha = static_cast<T>(k.alpha());
                const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                eval_points_sq_dist_rfp_slices(
                    x, out, ArdWeightView<T>{}, [w_scale, alpha](T* ptr, std::size_t len) noexcept
                { transform_rq_slice_in_place(ptr, len, w_scale, alpha); }
                );
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, RationalQuadraticArdKernel>)
            {
                return with_ard_ls(
                    k, cached_ls, [&](std::span<const double> ls)
                {
                    if (auto d = check_ard_dim<T>(x.cols(), ls.size()); !d.has_value())
                    {
                        return d;
                    }
                    const T alpha = static_cast<T>(k.alpha());
                    const T rq_scale = T{1} / (T{2} * alpha);
                    return with_ard_inv_ell2<T>(
                        ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                    {
                        eval_points_sq_dist_rfp_slices(
                            x, out, weights, [rq_scale, alpha](T* ptr, std::size_t len) noexcept
                        { transform_rq_slice_in_place(ptr, len, rq_scale, alpha); }
                        );
                        return {};
                    }
                    );
                }
                );
            }
            else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
            {
                fill_rfp(out, static_cast<T>(k.constant()));
                return {};
            }
            else if constexpr (std::is_same_v<LeafT, LinearKernel>)
            {
                const T var = static_cast<T>(k.variance());
                const std::size_t d = x.cols();
                parallel_for_rfp_slices(
                    n, 128U, [&](std::size_t s_begin, std::size_t s_end)
                {
                    for (std::size_t s = s_begin; s < s_end; ++s)
                    {
                        const auto sl = rfp_slice(out, s);
                        detail::set_dot_slice(sl.ptr, x.col(0U).data() + sl.partner_begin, x(sl.anchor, 0U), sl.len);
                        for (std::size_t dim = 1U; dim < d; ++dim)
                        {
                            const auto col_vec = x.col(dim);
                            detail::add_dot_slice(
                                sl.ptr, col_vec.data() + sl.partner_begin, col_vec[sl.anchor], sl.len
                            );
                        }
                        detail::scale_set_slice(sl.ptr, sl.ptr, var, sl.len);
                    }
                }
                );
                return {};
            }
            else
            {
                fill_rfp(out, T{0});
                const T var = static_cast<T>(k.variance());
                for (std::size_t s = 0U; s < n; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    sl.ptr[sl.diag_pos] = var;
                }
                return {};
            }
        }, leaf
        );
    }

    /// @brief Evaluates an ARD leaf kernel from supplied packed per-dimension distances into RFP storage.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls ARD lengthscale vector of length d.
    /// @param[in] ard_packed Flattened per-dimension packed lower-triangle distances.
    /// @param[in] n Square matrix order n.
    /// @param[out] out Destination square RFP buffer.
    /// @return Empty expected value on success, or @c GprError on invalid shape, lengthscales, or leaf kind.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_ard_packed_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        std::span<const T> ard_packed,
        std::size_t n,
        RfpMut<T> out
    )
    {
        if (n == 0U || ls.empty() || out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (out.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP output matrix order mismatch"));
        }
        const std::size_t per_dim = rfp_size(n);
        if (ard_packed.size() != ls.size() * per_dim)
        {
            return std::unexpected(GprError::length_mismatch("ARD cache size mismatch"));
        }
        const ArdSquareView<T> ard{
            .packed = ard_packed,
            .n = n,
            .per_dim = per_dim,
        };
        if (std::holds_alternative<RbfArdKernel>(leaf))
        {
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                eval_packed_ard_rfp_slices(ard, weights, out, [](T* ptr, std::size_t len) noexcept {
                    detail::exp_scaled_nonpos_in_place(ptr, len, T{-0.5});
                });
                return {};
            }
            );
        }
        if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
        {
            const T c = matern_scale_sq<T>(mat->nu());
            const MaternNu nu = mat->nu();
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                eval_packed_ard_rfp_slices(ard, weights, out, [c, nu](T* ptr, std::size_t len) noexcept {
                    detail::matern_s2_in_place(ptr, len, c, nu);
                });
                return {};
            }
            );
        }
        if (const auto* rq = std::get_if<RationalQuadraticArdKernel>(&leaf))
        {
            const T alpha = static_cast<T>(rq->alpha());
            const T rq_scale = T{1} / (T{2} * alpha);
            return with_ard_inv_ell2<T>(
                ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
            {
                eval_packed_ard_rfp_slices(
                    ard, weights, out, [rq_scale, alpha](T* ptr, std::size_t len) noexcept
                { transform_rq_slice_in_place(ptr, len, rq_scale, alpha); }
                );
                return {};
            }
            );
        }
        return std::unexpected(GprError::unsupported_kernel_operation("leaf does not consume packed ARD distances"));
    }

    /// @brief Evaluates an ARD leaf kernel in RFP storage using incremental delta updates from cached s^2.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls Current ARD lengthscale vector.
    /// @param[in] x Coordinate matrix when evaluating from coordinates.
    /// @param[in] ard_packed Supplied per-dimension packed distances.
    /// @param[in] n Square matrix order n.
    /// @param[out] out Destination square RFP buffer.
    /// @param[in,out] ard_s2_cache Cached ARD weighted squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscale vector matching @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Sequential incremental update step counter.
    /// @param[in] commit_s2 If true, commits updated s^2 and lengthscales into cache buffers.
    /// @return Empty expected value on success, or @c GprError on validation or evaluation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_ard_incremental_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        MatrixRef<T> x,
        std::span<const T> ard_packed,
        std::size_t n,
        RfpMut<T> out,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    )
    {
        if (out.order() != n)
        {
            return std::unexpected(GprError::length_mismatch("RFP output matrix order mismatch"));
        }
        auto mode_res = validate_ard_incremental_inputs(leaf, ls, x, ard_packed, n);
        if (!mode_res.has_value())
        {
            return std::unexpected(std::move(mode_res).error());
        }
        const ArdInputMode mode = *mode_res;
        const std::size_t per_dim = rfp_size(n);
        const ArdSquareView<T> ard{
            .packed = ard_packed,
            .n = n,
            .per_dim = per_dim,
        };

        if (ard_s2_cache.size() != per_dim || prev_ls.size() < ls.size())
        {
            if (commit_s2)
            {
                s2_valid = false;
                inc_steps = 0U;
            }
            return mode.use_supplied
                ? leaf_apply_ard_packed_rfp(leaf, ls, ard_packed, n, out)
                : leaf_apply_points_rfp(leaf, x, out, ls);
        }

        constexpr std::size_t k_max_inc_steps = std::same_as<T, float> ? 16U : 64U;
        const ArdDeltaPlan plan = analyze_ard_delta<T>(ls, prev_ls, s2_valid, inc_steps, k_max_inc_steps);

        if (plan.can_increment)
        {
            if (plan.changed_dims == 0U)
            {
                if (commit_s2)
                {
                    std::ranges::copy(ls, prev_ls.begin());
                }
                eval_ard_from_s2_rfp<T>(leaf, ard_s2_cache, n, out);
                return {};
            }
            if (!mode.use_supplied)
            {
                if (auto fin = validate_uncached_changed_cols(x, ls, prev_ls, plan); !fin.has_value())
                {
                    return fin;
                }
            }
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto s2_sl = rfp_slice(s2_rfp, s);
                    const auto out_sl = rfp_slice(out, s);
                    if (commit_s2)
                    {
                        apply_ard_delta_rfp_slice(s2_sl.ptr, s2_sl, mode.use_supplied, x, ard, ls, prev_ls, plan);
                        transform_ard_rfp_slice_from_s2(
                            leaf, s2_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos
                        );
                    }
                    else
                    {
                        std::copy_n(s2_sl.ptr, s2_sl.len, out_sl.ptr);
                        apply_ard_delta_rfp_slice(out_sl.ptr, out_sl, mode.use_supplied, x, ard, ls, prev_ls, plan);
                        transform_ard_rfp_slice_from_s2(
                            leaf, out_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos
                        );
                    }
                }
            }
            );
            if (commit_s2)
            {
                ++inc_steps;
                std::ranges::copy(ls, prev_ls.begin());
            }
            return {};
        }

        if (!commit_s2)
        {
            return mode.use_supplied
                ? leaf_apply_ard_packed_rfp(leaf, ls, ard_packed, n, out)
                : leaf_apply_points_rfp(leaf, x, out, ls);
        }

        if (!mode.use_supplied)
        {
            if (auto v = validate_rfp_points(x, out); !v.has_value())
            {
                return v;
            }
        }
        if (auto res = rebuild_ard_s2_rfp(leaf, ls, x, ard, mode.use_supplied, n, ard_s2_cache, &out);
            !res.has_value())
        {
            return res;
        }
        s2_valid = true;
        inc_steps = 0U;
        std::ranges::copy(ls, prev_ls.begin());
        return {};
    }

    /// @brief Commits or rebuilds the cached ARD s^2 RFP baseline for a leaf without producing kernel values.
    /// @tparam T Scalar evaluation type (@c double or @c float).
    /// @param[in] leaf ARD kernel leaf variant.
    /// @param[in] ls Target ARD lengthscale vector to commit.
    /// @param[in] x Coordinate matrix when evaluating from coordinates.
    /// @param[in] ard_packed Supplied per-dimension packed distances.
    /// @param[in] n Square matrix order n.
    /// @param[in,out] ard_s2_cache Cached ARD weighted squared distances in RFP storage.
    /// @param[in,out] prev_ls Lengthscale vector synchronized with @p ard_s2_cache.
    /// @param[in,out] s2_valid Validity flag for @p ard_s2_cache.
    /// @param[in,out] inc_steps Sequential incremental update step counter.
    /// @return Empty expected value on success, or @c GprError on validation failure.
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_commit_ard_s2_rfp(
        const KernelLeaf& leaf,
        std::span<const double> ls,
        MatrixRef<T> x,
        std::span<const T> ard_packed,
        std::size_t n,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    )
    {
        auto mode_res = validate_ard_incremental_inputs(leaf, ls, x, ard_packed, n);
        if (!mode_res.has_value())
        {
            return std::unexpected(std::move(mode_res).error());
        }
        const ArdInputMode mode = *mode_res;
        const std::size_t per_dim = rfp_size(n);
        const ArdSquareView<T> ard{
            .packed = ard_packed,
            .n = n,
            .per_dim = per_dim,
        };
        if (ard_s2_cache.size() != per_dim || prev_ls.size() < ls.size())
        {
            return std::unexpected(GprError::length_mismatch("ARD s^2 baseline buffer size mismatch"));
        }

        constexpr std::size_t k_max_inc_steps = std::same_as<T, float> ? 16U : 64U;
        const ArdDeltaPlan plan = analyze_ard_delta<T>(ls, prev_ls, s2_valid, inc_steps, k_max_inc_steps - 1U);

        if (plan.can_increment)
        {
            if (plan.changed_dims == 0U)
            {
                return {};
            }
            if (!mode.use_supplied)
            {
                if (auto fin = validate_uncached_changed_cols(x, ls, prev_ls, plan); !fin.has_value())
                {
                    return fin;
                }
            }
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto s2_sl = rfp_slice(s2_rfp, s);
                    apply_ard_delta_rfp_slice(s2_sl.ptr, s2_sl, mode.use_supplied, x, ard, ls, prev_ls, plan);
                    s2_sl.ptr[s2_sl.diag_pos] = T{0};
                }
            }
            );
            ++inc_steps;
            std::ranges::copy(ls, prev_ls.begin());
            return {};
        }

        if (!mode.use_supplied)
        {
            RfpMut<T> s2_rfp(ard_s2_cache.data(), n);
            if (auto v = validate_rfp_points(x, s2_rfp); !v.has_value())
            {
                return v;
            }
        }
        if (auto res = rebuild_ard_s2_rfp<T>(
                leaf, ls, x, ard, mode.use_supplied, n, ard_s2_cache, nullptr
            );
            !res.has_value())
        {
            return res;
        }
        s2_valid = true;
        inc_steps = 0U;
        std::ranges::copy(ls, prev_ls.begin());
        return {};
    }



    template std::expected<void, GprError> leaf_apply_dist_rfp<double>(
        const KernelLeaf&, MatrixRef<double>, RfpMut<double>, bool
    );
    template std::expected<void, GprError> leaf_apply_dist_rfp<float>(
        const KernelLeaf&, MatrixRef<float>, RfpMut<float>, bool
    );
    template std::expected<void, GprError> leaf_apply_dist_packed_rfp<double>(
        const KernelLeaf&, std::span<const double>, std::size_t, RfpMut<double>, bool
    );
    template std::expected<void, GprError> leaf_apply_dist_packed_rfp<float>(
        const KernelLeaf&, std::span<const float>, std::size_t, RfpMut<float>, bool
    );
    template std::expected<void, GprError> leaf_apply_points_rfp<double>(
        const KernelLeaf&, MatrixRef<double>, RfpMut<double>, std::span<const double>
    );
    template std::expected<void, GprError> leaf_apply_points_rfp<float>(
        const KernelLeaf&, MatrixRef<float>, RfpMut<float>, std::span<const double>
    );
    template std::expected<void, GprError> leaf_apply_ard_packed_rfp<double>(
        const KernelLeaf&,
        std::span<const double>,
        std::span<const double>,
        std::size_t,
        RfpMut<double>
    );
    template std::expected<void, GprError> leaf_apply_ard_packed_rfp<float>(
        const KernelLeaf&,
        std::span<const double>,
        std::span<const float>,
        std::size_t,
        RfpMut<float>
    );
    template std::expected<void, GprError> leaf_apply_ard_incremental_rfp<double>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<double>,
        std::span<const double>,
        std::size_t,
        RfpMut<double>,
        std::span<double>,
        std::span<double>,
        bool&,
        std::size_t&,
        bool
    );
    template std::expected<void, GprError> leaf_apply_ard_incremental_rfp<float>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<float>,
        std::span<const float>,
        std::size_t,
        RfpMut<float>,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&,
        bool
    );
    template std::expected<void, GprError> leaf_commit_ard_s2_rfp<double>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<double>,
        std::span<const double>,
        std::size_t,
        std::span<double>,
        std::span<double>,
        bool&,
        std::size_t&
    );
    template std::expected<void, GprError> leaf_commit_ard_s2_rfp<float>(
        const KernelLeaf&,
        std::span<const double>,
        MatrixRef<float>,
        std::span<const float>,
        std::size_t,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&
    );

}  // namespace cxxgpr::detail
