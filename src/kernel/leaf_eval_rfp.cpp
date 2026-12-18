// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval_rfp.cpp
/// @brief リーフ向けのRFP下三角グラム行列評価およびARDインクリメンタル $s^2$ キャッシュカーネル。

#include "kernel/leaf_eval_common.hpp"

namespace cxxgpr::detail
{
    using namespace leaf_eval_internal;

    namespace
    {

        /// @brief 対称要素 `(row, col)` に対する列優先パック下三角インデックスを計算します。
        /// @brief RFP パック済み正方ARD二乗差分に対する軽量な非所有アダプタ。
        /// @tparam T 格納用浮動小数点スカラー型。
        template <KernelScalarConcept T> struct ArdSquareView
        {
            /// @brief 非空時の RFP パック `(dx_d)^2` バッファ（次元外側 `dims x per_dim`）。
            std::span<const T> packed;
            /// @brief 正方行列の次数 `n`。
            std::size_t n{0U};
            /// @brief 1次元あたりの RFP 要素数 `n * (n + 1) / 2`。
            std::size_t per_dim{0U};
        };

        /// @brief スタックローカルなARD更新向けの単一変更次元重み差分記述子。
        struct ArdDeltaDim
        {
            /// @brief 変更された座標次元インデックス。
            std::size_t dim = 0U;
            /// @brief 逆二乗長さスケールの差分 `(1 / ell_new^2) - (1 / ell_old^2)`。
            double delta_w = 0.0;
        };

        /// @brief ヒープ確保なしで変更ARD次元を高速列挙するためのスタックバッファ容量。
        constexpr std::size_t k_inline_ard_delta_cap = 64U;

        /// @brief インクリメンタルARD更新が数値的に安全かを記述する解析済みプラン。
        struct ArdDeltaPlan
        {
            /// @brief 差分AXPY／座標更新が数値的に安全かつ次元数・ステップ数予算内である場合 `true`。
            bool can_increment = false;
            /// @brief `prev_ls` とビットパターンが異なる次元の総数。
            std::size_t changed_dims = 0U;
            /// @brief `inline_deltas` に格納されたエントリ数（`<= k_inline_ard_delta_cap`）。
            std::size_t inline_count = 0U;
            /// @brief `changed_dims <= k_inline_ard_delta_cap` のときに使用する変更次元記述子のスタック配列。
            std::array<ArdDeltaDim, k_inline_ard_delta_cap> inline_deltas{};
        };

        /// @brief インクリメンタルARD評価とキャッシュコミットヘルパーで共有される入力を検証します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @param[in] leaf ARDカーネルリーフバリアント。
        /// @param[in] ls 現在の次元ごとの長さスケールスパン。
        /// @param[in] x 学習座標行列（`ard_packed` が空のときに必須）。
        /// @param[in] ard_packed 事前計算済みの次元ごと下三角パック `(dx_d)^2` バッファ、または空。
        /// @brief ARD正方カーネル評価向けに解決された入力モード。
        struct ArdInputMode
        {
            /// @brief 座標 `x` の代わりに外部供給されたパックARD差分を読み込む場合 `true`。
            bool use_supplied{false};
        };

        /// @brief 供給されたパックARD入力またはフォールバック座標行列 `x` を検証します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @param[in] leaf ARDリーフバリアント。
        /// @param[in] ls 長さスケールベクトル。
        /// @param[in] x @p ard_packed が空のときに使用する座標行列。
        /// @param[in] ard_packed パック下三角差分。
        /// @param[in] n 期待されるデータ点数。
        /// @return 解決された `ArdInputMode`、または `GprError`。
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

        /// @brief `prev_ls` に対する長さスケール差分を検査し、$O(n^2)$ インクリメンタル更新を適用できるか判定します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @param[in] ls 現在の次元ごとの長さスケールスパン。
        /// @param[in] prev_ls 以前にキャッシュされた長さスケール基準値。
        /// @param[in] s2_valid `ard_s2_cache` が `prev_ls` と一致している間 `true`。
        /// @param[in] inc_steps 前回の再構築以降に適用された連続インクリメンタルステップ数。
        /// @param[in] max_inc_steps 許容される `inc_steps` の排他的上限。
        /// @return 構築された `ArdDeltaPlan`。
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
                // 重みのアンダーフローや大きな変化時の桁落ちを防止します。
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

        /// @brief `plan` が参照する未キャッシュ座標列の有限性を検証します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @param[in] x 座標行列 `(n, d)`。
        /// @param[in] ls 現在の長さスケール。
        /// @param[in] prev_ls 基準長さスケール。
        /// @param[in] plan 解析済みの差分プラン。
        /// @return 参照列がすべて有限であれば空の `expected`、それ以外は `NonFiniteInput`。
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

        /// @brief 1つのRFPスライス上のキャッシュ済みARD重み付き二乗距離をカーネル値へ変換します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @param[in] leaf ARDカーネルリーフバリアント（RBF、Matern、または RationalQuadratic）。
        /// @param[in] s2_ptr スライス上のARD重み付き二乗距離への入力ポインタ。
        /// @param[out] out_ptr カーネルスライス値を受け取る出力ポインタ（@p s2_ptr とのエイリアス可）。
        /// @param[in] len RFPスライス内の要素数。
        /// @param[in] diag_pos スライス内の対角要素インデックス。
        template <KernelScalarConcept T>
        void transform_ard_rfp_slice_from_s2(
            const KernelLeaf& leaf, const T* s2_ptr, T* out_ptr, std::size_t len, std::size_t diag_pos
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

        /// @brief 座標行列の次元・有限性およびRFPバッファの次数を検証します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @param[in] x 入力点座標行列。
        /// @param[in] out 出力先の正方RFPバッファ。
        /// @return 成功時は空の `expected`、空入力・不一致・非有限入力時は @c GprError。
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

        /// @brief 密対称二乗距離行列をRFP出力バッファに対して検証します。
        /// @tparam DistT 距離スカラー型（`double` または `float`）。
        /// @tparam OutT RFP出力スカラー型（`double` または `float`）。
        /// @param[in] dist 下三角に二乗距離を保持する密正方行列。
        /// @param[in] out 出力先の正方RFPバッファ。
        /// @param[in] validate_entries `true` の場合、下三角要素が有限であることを検証します。
        /// @return 成功時は空の `expected`、不正形状または非有限入力時は @c GprError。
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

        /// @brief パック列優先下三角二乗距離スパンをRFPバッファに対して検証します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @param[in] packed_lower 長さ @c n*(n+1)/2 のパック下三角二乗距離スパン。
        /// @param[in] n 行列次数 `n`。
        /// @param[in] out 出力先の正方RFPバッファ。
        /// @param[in] validate_entries `true` の場合、全パック要素が有限であることを検証します。
        /// @return 成功時は空の `expected`、長さ・形状不正または非有限入力時は @c GprError。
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

        /// @brief 密行列およびパック列優先下三角の二乗距離ソースを統一する抽象化。
        /// @tparam T スカラー評価型（@c double または @c float）。
        template <KernelScalarConcept T> struct SquareDistRfpSource
        {
            /// @brief 正方格納精度行列から読み込む場合の非空密ビュー。
            MatrixRef<T> dense;
            /// @brief @ref dense が空のときに使用するパック列優先下三角スパン。
            std::span<const T> packed;
            /// @brief 正方行列次数 `n`。
            std::size_t n = 0;

            /// @brief アクティブな下三角ソースから要素 `(row, col)` を読み込みます。
            /// @param[in] row @c row >= col を満たす行インデックス。
            /// @param[in] col 列インデックス。
            /// @return `(row, col)` における二乗距離値。
            [[nodiscard]] T at_lower(std::size_t row, std::size_t col) const noexcept
            {
                if (!dense.is_empty())
                {
                    return dense(row, col);
                }
                return packed[rfp_packed_lower_index(n, row, col)];
            }

            /// @brief 連続列 @p col に沿った対角要素 `(col, col)` へのポインタを返します。
            /// @param[in] col 列インデックス。
            /// @return 要素 `(col, col)` およびそれに続く列下三角要素へのポインタ。
            [[nodiscard]] const T* lower_col_ptr(std::size_t col) const noexcept
            {
                if (!dense.is_empty())
                {
                    return &dense(col, col);
                }
                return &packed[rfp_packed_lower_index(n, col, col)];
            }

            /// @brief 下三角スライス `[col .. col + len)` を `dst` にコピーします。
            /// @param[in] col 0始まりの列インデックス。
            /// @param[out] dst 長さ `len` 以上の出力先スライスバッファ。
            /// @param[in] len コピーする連続要素数。
            void copy_lower_col(std::size_t col, T* dst, std::size_t len) const noexcept
            {
                std::copy_n(lower_col_ptr(col), len, dst);
            }

            /// @brief 密行列の上三角が下三角と対称ミラー済みである場合は true。
            bool symmetric_upper = false;
        };

        /// @brief 二乗距離を並列にRFPスライスへコピーし、各スライスに @p slice_fn を適用します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @tparam SliceFn 埋められた各RFPスライス上で @c slice_fn(ptr, len) として呼び出されるオブジェクト。
        /// @param[in] src 統一された密またはパック下三角二乗距離ソース。
        /// @param[out] out 出力先の正方RFPバッファ。
        /// @param[in] slice_fn 各RFPスライスに適用するインプレースのカーネル変換。
        template <KernelScalarConcept T, typename SliceFn>
        void eval_sq_dist_rfp_slices(const SquareDistRfpSource<T>& src, RfpMut<T> out, SliceFn&& slice_fn) noexcept
        {
            const std::size_t n = src.n;
            if (src.dense.is_empty())
            {
                // RFP レイアウトでパックされたスカラー距離テーブルは中間コピーなしの 1 パスで直接 SIMD 変換する。
                const std::size_t total = rfp_size(n);
                constexpr std::size_t k_chunk = 2048U;
                const std::size_t chunks = (total + k_chunk - 1U) / k_chunk;
                const T* const src_ptr = src.packed.data();
                T* const out_ptr = out.data();
                const auto chunks_s = static_cast<std::ptrdiff_t>(chunks);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (total >= 16384U && chunks > 1U)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < chunks_s; ++c_s)
                {
                    const std::size_t off = static_cast<std::size_t>(c_s) * k_chunk;
                    const std::size_t len = std::min(k_chunk, total - off);
                    slice_fn(src_ptr + off, out_ptr + off, len);
                }
                return;
            }
            if (src.symmetric_upper)
            {
                // 上下三角が対称な密距離キャッシュでは A11/A21・T22 とも列優先の連続スライスを直接 1 パス変換する。
                parallel_for_rfp_slices(
                    n, 128U, [&](std::size_t s_begin, std::size_t s_end)
                {
                    for (std::size_t s = s_begin; s < s_end; ++s)
                    {
                        const auto sl = rfp_slice(out, s);
                        slice_fn(&src.dense(sl.partner_begin, sl.anchor), sl.ptr, sl.len);
                    }
                }
                );
                return;
            }
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    if (sl.is_col_slice)
                    {
                        slice_fn(&src.dense(sl.anchor, sl.anchor), sl.ptr, sl.len);
                    }
                    else
                    {
                        for (std::size_t k = 0U; k < sl.len; ++k)
                        {
                            sl.ptr[k] = src.at_lower(sl.anchor, sl.partner_begin + k);
                        }
                        slice_fn(sl.ptr, sl.ptr, sl.len);
                    }
                }
            }
            );
        }

        /// @brief @p src から等方性または距離供給型リーフカーネルをRFP格納領域へ評価します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @param[in] leaf 評価対象のカーネルリーフバリアント。
        /// @param[in] src 検証済みの密またはパック下三角二乗距離ソース。
        /// @param[out] out 出力先の正方RFPバッファ。
        /// @return 成功時は空の `expected`、リーフが座標を必要とする場合は @c GprError。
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
                eval_sq_dist_rfp_slices(src, out, [neg_inv_2l2](const T* s_ptr, T* d_ptr, std::size_t len) noexcept {
                    detail::exp_scaled_nonpos(s_ptr, d_ptr, len, neg_inv_2l2);
                });
                return {};
            }
            if (const auto* mat = std::get_if<MaternKernel>(&leaf))
            {
                const T scale_sq =
                    matern_scale_sq<T>(mat->nu()) / static_cast<T>(mat->lengthscale() * mat->lengthscale());
                const MaternNu nu = mat->nu();
                eval_sq_dist_rfp_slices(src, out, [scale_sq, nu](const T* s_ptr, T* d_ptr, std::size_t len) noexcept {
                    detail::matern_s2(s_ptr, d_ptr, len, scale_sq, nu);
                });
                return {};
            }
            if (const auto* per = std::get_if<PeriodicKernel>(&leaf))
            {
                const T ell = static_cast<T>(per->lengthscale());
                const T period = static_cast<T>(per->period());
                const T neg_coeff = -T{2} / (ell * ell);
                const T pi_p = std::numbers::pi_v<T> / period;
                eval_sq_dist_rfp_slices(
                    src, out, [neg_coeff, pi_p](const T* s_ptr, T* d_ptr, std::size_t len) noexcept
                {
                    if (s_ptr != d_ptr)
                    {
                        std::copy_n(s_ptr, len, d_ptr);
                    }
                    transform_periodic_d2_slice_in_place(d_ptr, len, neg_coeff, pi_p);
                }
                );
                return {};
            }
            if (const auto* rq = std::get_if<RationalQuadraticKernel>(&leaf))
            {
                const T ell = static_cast<T>(rq->lengthscale());
                const T alpha = static_cast<T>(rq->alpha());
                const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                eval_sq_dist_rfp_slices(
                    src, out, [w_scale, alpha](const T* s_ptr, T* d_ptr, std::size_t len) noexcept
                {
                    if (s_ptr != d_ptr)
                    {
                        std::copy_n(s_ptr, len, d_ptr);
                    }
                    transform_rq_slice_in_place(d_ptr, len, w_scale, alpha);
                }
                );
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

        /// @brief `accum_points_sq_diff_slice` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[out] dst 書き込み先の出力ビューまたは領域。
        /// @param[in] x 入力特徴量座標ビュー。
        /// @param[in] anchor `anchor` パラメータ。
        /// @param[in] partner_begin `partner_begin` パラメータ。
        /// @param[in] len `len` パラメータ。
        /// @param[in] weights `weights` パラメータ。
        template <KernelScalarConcept T>
        inline void accum_points_sq_diff_slice(
            T* dst,
            MatrixRef<T> x,
            std::size_t anchor,
            std::size_t partner_begin,
            std::size_t len,
            ArdWeightView<T> weights
        ) noexcept
        {
            const std::size_t d = x.cols();
            const bool use_weights = !weights.empty();
            const T w0 = use_weights ? weights[0U] : T{1};
            constexpr std::size_t k_tile = 256U;
            for (std::size_t t0 = 0U; t0 < len; t0 += k_tile)
            {
                const std::size_t tlen = std::min(k_tile, len - t0);
                const std::size_t p_off = partner_begin + t0;
                T* const tile_ptr = dst + t0;
                detail::set_scaled_sq_diff_slice(tile_ptr, x.col(0U).data() + p_off, x(anchor, 0U), w0, tlen);
                std::size_t dim = 1U;
                for (; dim + 4U <= d; dim += 4U)
                {
                    const T wa = use_weights ? weights[dim] : T{1};
                    const T wb = use_weights ? weights[dim + 1U] : T{1};
                    const T wc = use_weights ? weights[dim + 2U] : T{1};
                    const T wd = use_weights ? weights[dim + 3U] : T{1};
                    detail::add_scaled_sq_diff_slice_4(
                        tile_ptr, x.col(dim).data() + p_off, x(anchor, dim), wa, x.col(dim + 1U).data() + p_off,
                        x(anchor, dim + 1U), wb, x.col(dim + 2U).data() + p_off, x(anchor, dim + 2U), wc,
                        x.col(dim + 3U).data() + p_off, x(anchor, dim + 3U), wd, tlen
                    );
                }
                for (; dim < d; ++dim)
                {
                    const auto col_vec = x.col(dim);
                    const T w_d = use_weights ? weights[dim] : T{1};
                    detail::add_scaled_sq_diff_slice(tile_ptr, col_vec.data() + p_off, col_vec[anchor], w_d, tlen);
                }
            }
        }

        /// @brief 座標から重み付き二乗距離を直接RFPスライスへ計算します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @tparam SliceFn 任意の $s^2$ キャプチャ後に @c slice_fn(ptr, len) として呼び出されるオブジェクト。
        /// @param[in] x 座標行列 `(n x d)`。
        /// @param[out] out 出力先の正方RFPバッファ。
        /// @param[in] weights 任意の次元ごとの重み @c 1/l_j^2（空の場合は単位重み）。
        /// @param[in] slice_fn 二乗距離計算後に各スライスへ適用するインプレースのカーネル変換。
        template <KernelScalarConcept T, typename SliceFn>
        void eval_points_sq_dist_rfp_slices(
            MatrixRef<T> x, RfpMut<T> out, ArdWeightView<T> weights, SliceFn&& slice_fn
        ) noexcept
        {
            const std::size_t n = x.rows();
            parallel_for_rfp_slices(
                n, 128U, [&](std::size_t s_begin, std::size_t s_end)
            {
                for (std::size_t s = s_begin; s < s_end; ++s)
                {
                    const auto sl = rfp_slice(out, s);
                    accum_points_sq_diff_slice(sl.ptr, x, sl.anchor, sl.partner_begin, sl.len, weights);
                    sl.ptr[sl.diag_pos] = T{0};
                    slice_fn(sl.ptr, sl.len);
                }
            }
            );
        }

        /// @brief `accum_rfp_packed_ard_chunk` を実行する。
        /// @tparam T 評価スカラー型（`double` または `float`）。
        /// @param[out] dst 書き込み先の出力ビューまたは領域。
        /// @param[in] ard `ard` パラメータ。
        /// @param[in] off `off` パラメータ。
        /// @param[in] len `len` パラメータ。
        /// @param[in] weights `weights` パラメータ。
        template <KernelScalarConcept T>
        inline void accum_rfp_packed_ard_chunk(
            T* dst, const ArdSquareView<T>& ard, std::size_t off, std::size_t len, ArdWeightView<T> weights
        ) noexcept
        {
            const std::size_t d = weights.size();
            const std::size_t per_dim = ard.per_dim;
            const T* const base = ard.packed.data() + off;
            detail::scale_set_slice(dst, base, weights[0U], len);
            std::size_t dim = 1U;
            for (; dim + 4U <= d; dim += 4U)
            {
                detail::axpy_slice_4(
                    dst, base + (dim * per_dim), weights[dim], base + ((dim + 1U) * per_dim), weights[dim + 1U],
                    base + ((dim + 2U) * per_dim), weights[dim + 2U], base + ((dim + 3U) * per_dim), weights[dim + 3U],
                    len
                );
            }
            for (; dim < d; ++dim)
            {
                detail::axpy_slice(dst, base + (dim * per_dim), weights[dim], len);
            }
        }

        /// @brief 供給された次元ごとのARD二乗距離を直接RFPスライスへ合成します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @tparam SliceFn 任意の $s^2$ キャプチャ後に @c slice_fn(ptr, len) として呼び出されるオブジェクト。
        /// @param[in] ard 供給された次元ごとのパック下三角距離へのビュー。
        /// @param[in] weights 次元ごとの逆二乗長さスケール。
        /// @param[out] out 出力先の正方RFPバッファ。
        /// @param[in] slice_fn 合成された各RFPスライスに適用するインプレースのカーネル変換。
        template <KernelScalarConcept T, typename SliceFn>
        void eval_packed_ard_rfp_slices(
            const ArdSquareView<T>& ard, ArdWeightView<T> weights, RfpMut<T> out, SliceFn&& slice_fn
        ) noexcept
        {
            // RFP パック ARD バッファを L1 に収まる 1024 要素チャンク単位で 4 次元融合 SIMD
            // 累算し、直後にカーネル変換する。
            const std::size_t total = ard.per_dim;
            constexpr std::size_t k_chunk = 1024U;
            const std::size_t chunks = (total + k_chunk - 1U) / k_chunk;
            const auto chunks_s = static_cast<std::ptrdiff_t>(chunks);
            T* const out_ptr = out.data();
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((total * weights.size()) >= 16384U && chunks > 1U)
#endif
            for (std::ptrdiff_t c_s = 0; c_s < chunks_s; ++c_s)
            {
                const std::size_t off = static_cast<std::size_t>(c_s) * k_chunk;
                const std::size_t len = std::min(k_chunk, total - off);
                accum_rfp_packed_ard_chunk(out_ptr + off, ard, off, len, weights);
                slice_fn(out_ptr + off, len);
            }
        }

        /// @brief 事前計算済みのARD $s^2$ RFPバッファを並列にカーネル値へ変換します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @param[in] leaf ARDカーネルリーフバリアント。
        /// @param[in] s2_rfp_span RFPレイアウトで格納された事前計算済みARD重み付き二乗距離。
        /// @param[in] n 行列次数 `n`。
        /// @param[out] out 出力先の正方RFPバッファ。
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
                    transform_ard_rfp_slice_from_s2(leaf, src_sl.ptr, dst_sl.ptr, dst_sl.len, dst_sl.diag_pos);
                }
            }
            );
        }

        /// @brief 1つのRFP $s^2$ スライスに対して疎なARD長さスケール差分更新を適用します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @param[in,out] dst_ptr スライス @p sl のキャッシュ済み $s^2$ 要素へのポインタ。
        /// @param[in] sl 現在のRFPスライスの幾何記述子。
        /// @param[in] use_supplied 座標 @p x ではなく次元ごとの供給距離を読み込む場合 `true`。
        /// @param[in] x @p use_supplied が `false` のときに使用する座標行列。
        /// @param[in] ard @p use_supplied が `true` のときに使用する供給次元別距離ビュー。
        /// @param[in] ls 現在のARD長さスケールベクトル。
        /// @param[in] prev_ls 以前にコミットされたARD長さスケールベクトル。
        /// @param[in] plan 変更次元を列挙する解析済み差分プラン。
        /// @param[in] flat_off `flat_off` パラメータ。
        template <KernelScalarConcept T>
        void apply_ard_delta_rfp_slice(
            T* dst_ptr,
            std::size_t flat_off,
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
                    // RFP パック ARD では全スライスが連続配置のため転置側でも直接 SIMD axpy 可能。
                    detail::axpy_slice(dst_ptr, ard.packed.data() + (dim * ard.per_dim) + flat_off, delta_w, sl.len);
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

        /// @brief 入力からARD $s^2$ RFPキャッシュを完全に再計算し、任意でカーネル出力を評価します。
        /// @tparam T スカラー評価型（@c double または @c float）。
        /// @param[in] leaf ARDカーネルリーフバリアント。
        /// @param[in] ls 現在のARD長さスケールベクトル。
        /// @param[in] x 座標入力を使用する場合の座標行列。
        /// @param[in] ard 供給入力を使用する場合の次元別距離ビュー。
        /// @param[in] use_supplied @p x の代わりに @p ard を使用する場合 `true`。
        /// @param[in] n 正方行列次数 `n`。
        /// @param[out] ard_s2_cache 再計算された $s^2$ 要素をRFPレイアウトで格納する出力先スパン。
        /// @param[in,out] eval_out 非null時に評価済みカーネル値を受け取る任意のRFP出力。
        /// @return 成功時は空の `expected`、不正重み時は @c GprError。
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
                            const auto flat_off = static_cast<std::size_t>(s2_sl.ptr - s2_rfp.data());
                            constexpr std::size_t k_tile = 256U;
                            for (std::size_t t0 = 0U; t0 < s2_sl.len; t0 += k_tile)
                            {
                                const std::size_t tlen = std::min(k_tile, s2_sl.len - t0);
                                accum_rfp_packed_ard_chunk(s2_sl.ptr + t0, ard, flat_off + t0, tlen, weights);
                            }
                        }
                        else
                        {
                            accum_points_sq_diff_slice(
                                s2_sl.ptr, x, s2_sl.anchor, s2_sl.partner_begin, s2_sl.len, weights
                            );
                        }
                        s2_sl.ptr[s2_sl.diag_pos] = T{0};
                        if (eval_out != nullptr)
                        {
                            const auto out_sl = rfp_slice(*eval_out, s);
                            transform_ard_rfp_slice_from_s2(leaf, s2_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos);
                        }
                    }
                }
                );
                return {};
            }
            );
        }

    }  // namespace

    /// @brief 密下三角距離行列から等方性または距離リーフをRFP格納領域へ評価します。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] dist 下三角にペアワイズ二乗距離を保持する正方行列。
    /// @param[out] out 出力先の正方RFPバッファ。
    /// @param[in] validate_entries `true` の場合、下三角要素の有限性を検証します。
    /// @param[in] symmetric_upper `true` の場合、ミラー済み上三角を用いて全スライスを連続処理します。
    /// @return 成功時は空の `expected`、検証またはリーフ評価失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_dist_rfp(
        const KernelLeaf& leaf, MatrixRef<T> dist, RfpMut<T> out, bool validate_entries, bool symmetric_upper
    )
    {
        if (auto v = validate_rfp_dist(dist, out, validate_entries); !v.has_value())
        {
            return v;
        }
        return eval_leaf_dist_source_rfp(
            leaf,
            SquareDistRfpSource<T>{.dense = dist, .packed = {}, .n = dist.rows(), .symmetric_upper = symmetric_upper},
            out
        );
    }

    /// @brief パック下三角二乗距離から等方性または距離リーフをRFP格納領域へ評価します。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] packed_lower パック列優先下三角二乗距離。
    /// @param[in] n 正方行列次数 `n`。
    /// @param[out] out 出力先の正方RFPバッファ。
    /// @param[in] validate_entries `true` の場合、パック要素の有限性を検証します。
    /// @return 成功時は空の `expected`、検証またはリーフ評価失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_dist_packed_rfp(
        const KernelLeaf& leaf, std::span<const T> packed_lower, std::size_t n, RfpMut<T> out, bool validate_entries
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

    /// @brief 学習座標から任意の組み込みリーフカーネルを直接RFP格納領域へ評価します。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] x 座標行列 `(n x d)`。
    /// @param[out] out 出力先の正方RFPバッファ。
    /// @param[in] cached_ls 次元 `d` に一致する任意のキャッシュ済みARD長さスケール。
    /// @return 成功時は空の `expected`、不正入力または評価失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_points_rfp(
        const KernelLeaf& leaf, MatrixRef<T> x, RfpMut<T> out, std::span<const double> cached_ls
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
                        eval_points_sq_dist_rfp_slices(x, out, weights, [c, nu](T* ptr, std::size_t len) noexcept {
                            detail::matern_s2_in_place(ptr, len, c, nu);
                        });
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
                        constexpr std::size_t k_tile = 256U;
                        for (std::size_t t0 = 0U; t0 < sl.len; t0 += k_tile)
                        {
                            const std::size_t tlen = std::min(k_tile, sl.len - t0);
                            const std::size_t p_off = sl.partner_begin + t0;
                            T* const tile_ptr = sl.ptr + t0;
                            detail::set_dot_slice(tile_ptr, x.col(0U).data() + p_off, x(sl.anchor, 0U), tlen);
                            std::size_t dim = 1U;
                            for (; dim + 4U <= d; dim += 4U)
                            {
                                detail::axpy_slice_4(
                                    tile_ptr, x.col(dim).data() + p_off, x(sl.anchor, dim),
                                    x.col(dim + 1U).data() + p_off, x(sl.anchor, dim + 1U),
                                    x.col(dim + 2U).data() + p_off, x(sl.anchor, dim + 2U),
                                    x.col(dim + 3U).data() + p_off, x(sl.anchor, dim + 3U), tlen
                                );
                            }
                            for (; dim < d; ++dim)
                            {
                                const auto col_vec = x.col(dim);
                                detail::add_dot_slice(tile_ptr, col_vec.data() + p_off, col_vec[sl.anchor], tlen);
                            }
                            detail::scale_set_slice(tile_ptr, tile_ptr, var, tlen);
                        }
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

    /// @brief 供給された次元別パック距離からARDリーフカーネルをRFP格納領域へ評価します。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] leaf ARDカーネルリーフバリアント。
    /// @param[in] ls 長さ `d` のARD長さスケールベクトル。
    /// @param[in] ard_packed 平坦化された次元別パック下三角距離。
    /// @param[in] n 正方行列次数 `n`。
    /// @param[out] out 出力先の正方RFPバッファ。
    /// @return 成功時は空の `expected`、形状・長さスケール・リーフ種別が不正な場合は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_ard_packed_rfp(
        const KernelLeaf& leaf, std::span<const double> ls, std::span<const T> ard_packed, std::size_t n, RfpMut<T> out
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
                eval_packed_ard_rfp_slices(ard, weights, out, [rq_scale, alpha](T* ptr, std::size_t len) noexcept {
                    transform_rq_slice_in_place(ptr, len, rq_scale, alpha);
                });
                return {};
            }
            );
        }
        return std::unexpected(GprError::unsupported_kernel_operation("leaf does not consume packed ARD distances"));
    }

    /// @brief キャッシュ済み $s^2$ からのインクリメンタル差分更新を用いてARDリーフカーネルをRFP格納領域へ評価します。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] leaf ARDカーネルリーフバリアント。
    /// @param[in] ls 現在のARD長さスケールベクトル。
    /// @param[in] x 座標から評価する場合の座標行列。
    /// @param[in] ard_packed 供給された次元別パック距離。
    /// @param[in] n 正方行列次数 `n`。
    /// @param[out] out 出力先の正方RFPバッファ。
    /// @param[in,out] ard_s2_cache RFP格納領域上のキャッシュ済みARD重み付き二乗距離。
    /// @param[in,out] prev_ls @p ard_s2_cache に対応する長さスケールベクトル。
    /// @param[in,out] s2_valid @p ard_s2_cache の有効性フラグ。
    /// @param[in,out] inc_steps 連続インクリメンタル更新ステップカウンタ。
    /// @param[in] commit_s2 `true` の場合、更新された $s^2$ と長さスケールをキャッシュバッファへコミットします。
    /// @return 成功時は空の `expected`、検証または評価失敗時は @c GprError。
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
            return mode.use_supplied ? leaf_apply_ard_packed_rfp(leaf, ls, ard_packed, n, out)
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
                        apply_ard_delta_rfp_slice(
                            s2_sl.ptr, static_cast<std::size_t>(s2_sl.ptr - s2_rfp.data()), s2_sl, mode.use_supplied, x,
                            ard, ls, prev_ls, plan
                        );
                        transform_ard_rfp_slice_from_s2(leaf, s2_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos);
                    }
                    else
                    {
                        std::copy_n(s2_sl.ptr, s2_sl.len, out_sl.ptr);
                        apply_ard_delta_rfp_slice(
                            out_sl.ptr, static_cast<std::size_t>(out_sl.ptr - out.data()), out_sl, mode.use_supplied, x,
                            ard, ls, prev_ls, plan
                        );
                        transform_ard_rfp_slice_from_s2(leaf, out_sl.ptr, out_sl.ptr, out_sl.len, out_sl.diag_pos);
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
            return mode.use_supplied ? leaf_apply_ard_packed_rfp(leaf, ls, ard_packed, n, out)
                                     : leaf_apply_points_rfp(leaf, x, out, ls);
        }

        if (!mode.use_supplied)
        {
            if (auto v = validate_rfp_points(x, out); !v.has_value())
            {
                return v;
            }
        }
        if (auto res = rebuild_ard_s2_rfp(leaf, ls, x, ard, mode.use_supplied, n, ard_s2_cache, &out); !res.has_value())
        {
            return res;
        }
        s2_valid = true;
        inc_steps = 0U;
        std::ranges::copy(ls, prev_ls.begin());
        return {};
    }

    /// @brief カーネル値を生成せずにリーフのキャッシュ済みARD $s^2$ RFP基準をコミットまたは再構築します。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] leaf ARDカーネルリーフバリアント。
    /// @param[in] ls コミット対象のARD長さスケールベクトル。
    /// @param[in] x 座標から評価する場合の座標行列。
    /// @param[in] ard_packed 供給された次元別パック距離。
    /// @param[in] n 正方行列次数 `n`。
    /// @param[in,out] ard_s2_cache RFP格納領域上のキャッシュ済みARD重み付き二乗距離。
    /// @param[in,out] prev_ls @p ard_s2_cache と同期される長さスケールベクトル。
    /// @param[in,out] s2_valid @p ard_s2_cache の有効性フラグ。
    /// @param[in,out] inc_steps 連続インクリメンタル更新ステップカウンタ。
    /// @return 成功時は空の `expected`、検証失敗時は @c GprError。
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
                    apply_ard_delta_rfp_slice(
                        s2_sl.ptr, static_cast<std::size_t>(s2_sl.ptr - s2_rfp.data()), s2_sl, mode.use_supplied, x,
                        ard, ls, prev_ls, plan
                    );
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
        if (auto res = rebuild_ard_s2_rfp<T>(leaf, ls, x, ard, mode.use_supplied, n, ard_s2_cache, nullptr);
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
        const KernelLeaf&, MatrixRef<double>, RfpMut<double>, bool, bool
    );
    template std::expected<void, GprError> leaf_apply_dist_rfp<float>(
        const KernelLeaf&, MatrixRef<float>, RfpMut<float>, bool, bool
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
        const KernelLeaf&, std::span<const double>, std::span<const double>, std::size_t, RfpMut<double>
    );
    template std::expected<void, GprError> leaf_apply_ard_packed_rfp<float>(
        const KernelLeaf&, std::span<const double>, std::span<const float>, std::size_t, RfpMut<float>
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
