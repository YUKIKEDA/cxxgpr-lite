// SPDX-License-Identifier: Apache-2.0
/// @file leaf_eval_cross.cpp
/// @brief 距離テーブルおよび点行列に対するカーネルリーフの矩形相互共分散評価。

#include "kernel/leaf_eval_common.hpp"

namespace cxxgpr::detail
{
    using namespace leaf_eval_internal;

    namespace
    {
        /// @brief 4クエリ列レジスタブロッキングにより矩形相互座標二乗差分を計算し、`slice_fn` を適用します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @tparam SliceFn `(T* col_ptr, std::size_t len)` を受け取る呼び出し可能オブジェクト。
        /// @param[in] x1 第1点行列 `(n1, d)`。
        /// @param[in] x2 第2点行列 `(n2, d)`。
        /// @param[out] out 出力先の相互共分散行列 `(n1, n2)`。
        /// @param[in] weights 次元ごとの逆二乗重み（重みなし二乗距離の場合は空）。
        /// @param[in] slice_fn 各列スライスに適用するインプレースのカーネル変換。
        template <KernelScalarConcept T, typename SliceFn>
        void eval_cross_points_sq_dist_cols(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, ArdWeightView<T> weights, SliceFn&& slice_fn
        )
        {
            const std::size_t n1 = x1.rows();
            const std::size_t n2 = x2.rows();
            const std::size_t d = x1.cols();
            const bool has_weights = !weights.empty();
            const bool can_reg_block_4 = !has_weights || !weights.precomputed.empty();
            const T* const w_ptr = has_weights ? weights.precomputed.data() : nullptr;

            // 高次元時は4クエリ列分の出力タイルを L1 キャッシュ内に収めるため 256 行単位でブロック化します。
            const std::size_t block = (d >= 4U) ? 256U : n1;
            const std::size_t blocks = 1U + ((n1 - 1U) / block);
            const std::size_t col_groups = (n2 + 3U) / 4U;
            const auto jobs = static_cast<std::ptrdiff_t>(col_groups * blocks);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (jobs > 1 && omp_in_parallel() == 0 \
            && (n1 * n2 >= 65536U || (blocks > 1U && n1 * n2 * d >= 131072U)))
#endif
            for (std::ptrdiff_t job = 0; job < jobs; ++job)
            {
                const auto grp = static_cast<std::size_t>(job) / blocks;
                const std::size_t col0 = grp * 4U;
                const std::size_t grp_cols = std::min<std::size_t>(4U, n2 - col0);
                const auto begin = (static_cast<std::size_t>(job) % blocks) * block;
                const auto len = std::min(block, n1 - begin);

                if (grp_cols == 4U && can_reg_block_4)
                {
                    detail::eval_cross_sq_dist_4cols(
                        x1.data(), x1.col_stride(), x2.data(), x2.col_stride(), begin, len, col0, &out(begin, col0),
                        out.col_stride(), d, w_ptr
                    );
                    for (std::size_t c = 0U; c < 4U; ++c)
                    {
                        slice_fn(&out(begin, col0 + c), len);
                    }
                    continue;
                }

                for (std::size_t c = 0U; c < grp_cols; ++c)
                {
                    const std::size_t col = col0 + c;
                    T* const col_ptr = &out(begin, col);
                    const T w0 = has_weights ? weights[0U] : T{1};
                    detail::set_scaled_sq_diff_slice(col_ptr, x1.col(0U).data() + begin, x2(col, 0U), w0, len);
                    std::size_t dim = 1U;
                    for (; dim + 4U <= d; dim += 4U)
                    {
                        const T wa = has_weights ? weights[dim] : T{1};
                        const T wb = has_weights ? weights[dim + 1U] : T{1};
                        const T wc = has_weights ? weights[dim + 2U] : T{1};
                        const T wd = has_weights ? weights[dim + 3U] : T{1};
                        detail::add_scaled_sq_diff_slice_4(
                            col_ptr, x1.col(dim).data() + begin, x2.col(dim)[col], wa, x1.col(dim + 1U).data() + begin,
                            x2.col(dim + 1U)[col], wb, x1.col(dim + 2U).data() + begin, x2.col(dim + 2U)[col], wc,
                            x1.col(dim + 3U).data() + begin, x2.col(dim + 3U)[col], wd, len
                        );
                    }
                    for (; dim < d; ++dim)
                    {
                        const T wd = has_weights ? weights[dim] : T{1};
                        detail::add_scaled_sq_diff_slice(
                            col_ptr, x1.col(dim).data() + begin, x2.col(dim)[col], wd, len
                        );
                    }
                    slice_fn(col_ptr, len);
                }
            }
        }

        /// @brief 矩形相互二乗距離行列および出力ビューの次元と任意の有限性を
        /// 検証します。
        /// @details 非空性、`out` との厳密な形状一致、および任意で `dist` 全要素の有限性を
        /// 確認します。
        /// @tparam DistT 距離スカラー型（`double` または `float`）。
        /// @tparam OutT 出力行列の浮動小数点スカラー型（`double` または `float`）。
        /// @param[in] dist 入力の矩形二乗距離行列。
        /// @param[in] out 出力先の相互共分散行列ビュー。
        /// @param[in] validate_entries `true` の場合、`dist` の全要素が有限であることを検証します。
        /// @return 成功時は空の `expected`、入力または形状の検証失敗時はエラー。
        /// @retval GprErrorCode::EmptyInput `dist` の行数または列数が0の場合。
        /// @retval GprErrorCode::LengthMismatch `out` の形状が `dist` と異なる場合。
        /// @retval GprErrorCode::NonFiniteInput `validate_entries` が `true` かつ `dist`
        /// のいずれかの要素が非有限の場合。
        template <typename DistT, KernelScalarConcept OutT>
        [[nodiscard]] std::expected<void, GprError> validate_cross_dist(
            MatrixRef<DistT> dist, MatrixMut<OutT> out, bool validate_entries = true
        )
        {
            // 全行列要素の有限性走査を行う前に、空入力と形状一致を確認します。
            if (dist.rows() == 0 || dist.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != dist.rows() || out.cols() != dist.cols())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            if (!validate_entries)
            {
                return {};
            }
            if (dist.is_contiguous())
            {
                if (!detail::all_finite_slice(dist.data(), dist.rows() * dist.cols()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < dist.cols(); ++col)
            {
                if (!detail::all_finite_slice(dist.col(col).data(), dist.rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief 2つの点行列と相互共分散出力行列を検証します。
        /// @details 非空検証、`(x1.rows(), x2.rows())` の出力形状検証、特徴次元の一致、および
        /// 両座標行列の有限性を検証します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @param[in] x1 形状 `(n1, d)` の第1点行列。
        /// @param[in] x2 形状 `(n2, d)` の第2点行列。
        /// @param[in] out 形状 `(n1, n2)` の出力先相互共分散行列ビュー。
        /// @param[in] coordinates_validated 呼び出し元が既に全座標の有限性を検証済みの場合 `true`。
        /// @return 成功時は空の `expected`、入力・次元・形状の検証失敗時はエラー。
        /// @retval GprErrorCode::EmptyInput `x1` または `x2` の行数・列数が0の場合。
        /// @retval GprErrorCode::LengthMismatch `out` の形状が `(x1.rows(), x2.rows())` と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch `x1.cols() != x2.cols()` の場合。
        /// @retval GprErrorCode::NonFiniteInput `x1` または `x2` のいずれかの座標が非有限の場合。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> validate_cross_points(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, bool coordinates_validated
        )
        {
            // 行列要素を走査する前に、空入力・出力形状・特徴次元数を検証します。
            if (x1.rows() == 0 || x1.cols() == 0 || x2.rows() == 0 || x2.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != x1.rows() || out.cols() != x2.rows())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            if (x1.cols() != x2.cols())
            {
                return std::unexpected(GprError::dimension_mismatch(x2.cols(), x1.cols()));
            }
            if (coordinates_validated)
            {
                return {};
            }
            if (auto v = validate_points(x1); !v.has_value())
            {
                return v;
            }
            return validate_points(x2);
        }

        /// @brief `elem_fn` を用いて距離行列から矩形相互出力行列を埋めます。
        /// @details 列数または総要素数が閾値を超えた場合にOpenMPで列方向に並列化します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @tparam ElemFn `elem_fn(dist(row, col), row, col)` として呼び出されるオブジェクト。
        /// @param[in] dist 入力の矩形二乗距離行列。
        /// @param[out] out 出力先の矩形行列。
        /// @param[in] elem_fn 要素評価ファンクタ。
        template <KernelScalarConcept T, typename ElemFn>
        void write_cross_dist(MatrixRef<T> dist, MatrixMut<T> out, ElemFn&& elem_fn)
        {
            const std::size_t n_rows = dist.rows();
            const std::size_t n_cols = dist.cols();
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
            // 行列サイズが大きいことでOpenMPのフォーク／ジョイン負荷を上回る場合のみ、互いに素な列を並列化します。
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U && omp_in_parallel() == 0)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                for (std::size_t row = 0; row < n_rows; ++row)
                {
                    out(row, col) = elem_fn(dist(row, col), row, col);
                }
            }
        }

        /// @brief `elem_fn` を用いて2つの点行列から矩形相互出力行列を埋めます。
        /// @details 行列面積が閾値を超えた場合にOpenMPで列方向に並列化します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @tparam ElemFn `elem_fn(row, col)` として呼び出されるオブジェクト。
        /// @param[in] x1 形状 `(n1, d)` の第1点行列。
        /// @param[in] x2 形状 `(n2, d)` の第2点行列。
        /// @param[out] out 形状 `(n1, n2)` の出力先矩形行列。
        /// @param[in] elem_fn 要素評価ファンクタ。
        template <KernelScalarConcept T, typename ElemFn>
        void write_cross_points(MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, ElemFn&& elem_fn)
        {
            const std::size_t n_rows = x1.rows();
            const std::size_t n_cols = x2.rows();
            const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
            // 各スレッドが列優先の連続メモリ領域へ書き込めるよう列方向に並列化します。
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U && omp_in_parallel() == 0)
#endif
            for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
            {
                const auto col = static_cast<std::size_t>(col_s);
                for (std::size_t row = 0; row < n_rows; ++row)
                {
                    out(row, col) = elem_fn(row, col);
                }
            }
        }

        /// @brief 矩形相互二乗距離行列に対して単一のカーネルリーフを評価します。
        /// @details `WhiteKernel` の相互共分散では全要素に0を書き込み、座標専用リーフは拒否します。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @param[in] leaf 評価対象のカーネルリーフバリアント。
        /// @param[in] dist 形状 `(n1, n2)` の矩形二乗距離行列。
        /// @param[out] out 形状 `(n1, n2)` の出力先相互共分散行列。
        /// @param[in] validate_entries `true` の場合、評価前に `dist` の全要素が有限であることを検証します。
        /// @return 成功時は空の `expected`、検証または演算失敗時はエラー。
        /// @retval GprErrorCode::UnsupportedKernelOperation `leaf` が点座標を必要とする場合。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> eval_leaf_cross_dist(
            const KernelLeaf& leaf, MatrixRef<T> dist, MatrixMut<T> out, bool validate_entries
        )
        {
            // 矩形相互距離行列および出力形状を検証します。
            if (auto v = validate_cross_dist(dist, out, validate_entries); !v.has_value())
            {
                return v;
            }
            const std::size_t n_rows = dist.rows();
            const std::size_t n_cols = dist.cols();
            return std::visit(
                [&](const auto& k) -> std::expected<void, GprError>
            {
                using LeafT = std::decay_t<decltype(k)>;
                if constexpr (std::is_same_v<LeafT, RbfKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U && omp_in_parallel() == 0)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        detail::exp_scaled_nonpos(&dist(0U, col), &out(0U, col), n_rows, neg_inv_2l2);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, MaternKernel>)
                {
                    const T scale_sq = matern_scale_sq<T>(k.nu()) / static_cast<T>(k.lengthscale() * k.lengthscale());
                    const MaternNu nu = k.nu();
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U && omp_in_parallel() == 0)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        detail::matern_s2(&dist(0U, col), &out(0U, col), n_rows, scale_sq, nu);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, PeriodicKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T period = static_cast<T>(k.period());
                    const T neg_coeff = -T{2} / (ell * ell);
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U && omp_in_parallel() == 0)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        transform_periodic_d2_slice(&dist(0U, col), &out(0U, col), n_rows, neg_coeff, period);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RationalQuadraticKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T alpha = static_cast<T>(k.alpha());
                    const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                    const auto cols_s = static_cast<std::ptrdiff_t>(n_cols);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * n_cols) >= 65536U && omp_in_parallel() == 0)
#endif
                    for (std::ptrdiff_t col_s = 0; col_s < cols_s; ++col_s)
                    {
                        const auto col = static_cast<std::size_t>(col_s);
                        transform_rq_slice(&dist(0U, col), &out(0U, col), n_rows, w_scale, alpha);
                    }
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
                {
                    const T c = static_cast<T>(k.constant());
                    const MatrixRef<T> shape_ref = dist;
                    write_cross_dist(shape_ref, out, [c](T, std::size_t, std::size_t) { return c; });
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, WhiteKernel>)
                {
                    // 異なる学習観測とクエリ観測間の相互共分散では白色ノイズ成分は0になります。
                    const MatrixRef<T> shape_ref = dist;
                    write_cross_dist(shape_ref, out, [](T, std::size_t, std::size_t) { return T{0}; });
                    return {};
                }
                else
                {
                    return std::unexpected(
                        GprError::unsupported_kernel_operation(
                            "coordinate-dependent leaf cannot be evaluated from squared distances"
                        )
                    );
                }
            }, leaf
            );
        }

        /// @brief 2つの点行列から直接、単一カーネルリーフの相互共分散を評価します。
        /// @details すべての組み込みおよびカスタムリーフで `k(x1, x2)` を評価します（`WhiteKernel` は0として評価）。
        /// @tparam T 格納用浮動小数点スカラー型。
        /// @param[in] leaf 評価対象のカーネルリーフバリアント。
        /// @param[in] x1 形状 `(n1, d)` の第1点行列。
        /// @param[in] x2 形状 `(n2, d)` の第2点行列。
        /// @param[out] out 形状 `(n1, n2)` の出力先相互共分散行列。
        /// @param[in] cached_ls 事前キャッシュ済みのARD長さスケール（空の場合は `leaf` から読み込み）。
        /// @param[in] coordinates_validated 呼び出し元が既に全座標の有限性を検証済みの場合 `true`。
        /// @return 成功時は空の `expected`、検証・次元・評価失敗時はエラー。
        /// @retval GprErrorCode::EmptyInput いずれかの点行列が空の場合。
        /// @retval GprErrorCode::LengthMismatch `out` の形状が `(x1.rows(), x2.rows())` と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch `x1`、`x2`、およびARDリーフ間で特徴次元数が一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput `x1` または `x2` のいずれかの座標が非有限の場合。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> eval_leaf_cross_points(
            const KernelLeaf& leaf,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            std::span<const double> cached_ls,
            bool coordinates_validated
        )
        {
            // ディスパッチ前に点行列の形状、特徴次元数の一致、および要素の有限性を検証します。
            if (auto v = validate_cross_points(x1, x2, out, coordinates_validated); !v.has_value())
            {
                return v;
            }
            return std::visit(
                [&](const auto& k) -> std::expected<void, GprError>
            {
                using LeafT = std::decay_t<decltype(k)>;
                if constexpr (std::is_same_v<LeafT, RbfKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [neg_inv_2l2](T* col_ptr, std::size_t len)
                    { detail::exp_scaled_nonpos_in_place(col_ptr, len, neg_inv_2l2); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RbfArdKernel>)
                {
                    return with_ard_ls(
                        k, cached_ls, [&](std::span<const double> ls)
                    {
                        if (auto d = check_ard_dim<T>(x1.cols(), ls.size()); !d.has_value())
                        {
                            return d;
                        }
                        return with_ard_inv_ell2<T>(
                            ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                        {
                            eval_cross_points_sq_dist_cols(x1, x2, out, weights, [](T* col_ptr, std::size_t len) {
                                detail::exp_scaled_nonpos_in_place(col_ptr, len, T{-0.5});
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
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [scale_sq, nu](T* col_ptr, std::size_t len)
                    { detail::matern_s2_in_place(col_ptr, len, scale_sq, nu); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, MaternArdKernel>)
                {
                    return with_ard_ls(
                        k, cached_ls, [&](std::span<const double> ls)
                    {
                        if (auto d = check_ard_dim<T>(x1.cols(), ls.size()); !d.has_value())
                        {
                            return d;
                        }
                        const T c = matern_scale_sq<T>(k.nu());
                        const MaternNu nu = k.nu();
                        return with_ard_inv_ell2<T>(
                            ls, T{1}, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                        {
                            eval_cross_points_sq_dist_cols(x1, x2, out, weights, [c, nu](T* col_ptr, std::size_t len) {
                                detail::matern_s2_in_place(col_ptr, len, c, nu);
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
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [neg_coeff, period](T* col_ptr, std::size_t len)
                    { transform_periodic_d2_slice_in_place(col_ptr, len, neg_coeff, period); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RationalQuadraticKernel>)
                {
                    const T ell = static_cast<T>(k.lengthscale());
                    const T alpha = static_cast<T>(k.alpha());
                    const T w_scale = T{1} / (T{2} * alpha * ell * ell);
                    eval_cross_points_sq_dist_cols(
                        x1, x2, out, ArdWeightView<T>{}, [w_scale, alpha](T* col_ptr, std::size_t len)
                    { transform_rq_slice_in_place(col_ptr, len, w_scale, alpha); }
                    );
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, RationalQuadraticArdKernel>)
                {
                    return with_ard_ls(
                        k, cached_ls, [&](std::span<const double> ls)
                    {
                        if (auto d = check_ard_dim<T>(x1.cols(), ls.size()); !d.has_value())
                        {
                            return d;
                        }
                        const T alpha = static_cast<T>(k.alpha());
                        const T inv_2alpha = T{1} / (T{2} * alpha);
                        return with_ard_inv_ell2<T>(
                            ls, inv_2alpha, [&](ArdWeightView<T> weights) -> std::expected<void, GprError>
                        {
                            eval_cross_points_sq_dist_cols(x1, x2, out, weights, [alpha](T* col_ptr, std::size_t len) {
                                transform_rq_slice_in_place(col_ptr, len, T{1}, alpha);
                            });
                            return {};
                        }
                        );
                    }
                    );
                }
                else if constexpr (std::is_same_v<LeafT, ConstantKernel>)
                {
                    const T c = static_cast<T>(k.constant());
                    write_cross_points(x1, x2, out, [c](std::size_t, std::size_t) { return c; });
                    return {};
                }
                else if constexpr (std::is_same_v<LeafT, LinearKernel>)
                {
                    const T var = static_cast<T>(k.variance());
                    const std::size_t n1 = x1.rows();
                    const std::size_t n2 = x2.rows();
                    const std::size_t d = x1.cols();
                    const std::size_t col_groups = (n2 + 3U) / 4U;
                    const auto groups_s = static_cast<std::ptrdiff_t>(col_groups);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n1 * n2) >= 65536U && col_groups > 1U && omp_in_parallel() == 0)
#endif
                    for (std::ptrdiff_t grp_s = 0; grp_s < groups_s; ++grp_s)
                    {
                        const std::size_t col0 = static_cast<std::size_t>(grp_s) * 4U;
                        const std::size_t grp_cols = std::min<std::size_t>(4U, n2 - col0);
                        constexpr std::size_t k_tile = 256U;
                        if (grp_cols == 4U)
                        {
                            for (std::size_t t0 = 0U; t0 < n1; t0 += k_tile)
                            {
                                const std::size_t tlen = std::min(k_tile, n1 - t0);
                                detail::eval_cross_dot_4cols(
                                    x1.data(), x1.col_stride(), x2.data(), x2.col_stride(), t0, tlen, col0,
                                    &out(t0, col0), out.col_stride(), d, var
                                );
                            }
                            continue;
                        }
                        for (std::size_t c = 0U; c < grp_cols; ++c)
                        {
                            const std::size_t col = col0 + c;
                            T* const col_ptr = &out(0U, col);
                            for (std::size_t t0 = 0U; t0 < n1; t0 += k_tile)
                            {
                                const std::size_t tlen = std::min(k_tile, n1 - t0);
                                T* const tile_ptr = col_ptr + t0;
                                detail::set_dot_slice(tile_ptr, x1.col(0U).data() + t0, x2(col, 0U), tlen);
                                std::size_t dim = 1U;
                                for (; dim + 4U <= d; dim += 4U)
                                {
                                    detail::axpy_slice_4(
                                        tile_ptr, x1.col(dim).data() + t0, x2.col(dim)[col],
                                        x1.col(dim + 1U).data() + t0, x2.col(dim + 1U)[col],
                                        x1.col(dim + 2U).data() + t0, x2.col(dim + 2U)[col],
                                        x1.col(dim + 3U).data() + t0, x2.col(dim + 3U)[col], tlen
                                    );
                                }
                                for (; dim < d; ++dim)
                                {
                                    detail::add_dot_slice(tile_ptr, x1.col(dim).data() + t0, x2.col(dim)[col], tlen);
                                }
                                detail::scale_set_slice(tile_ptr, tile_ptr, var, tlen);
                            }
                        }
                    }
                    return {};
                }
                else
                {
                    // WhiteKernel の相互共分散要素は恒等的に0です。
                    write_cross_points(x1, x2, out, [](std::size_t, std::size_t) { return T{0}; });
                    return {};
                }
            }, leaf
            );
        }
    }  // namespace

    /// @brief `leaf_apply_cross_dist` を実行する。
    /// @return 成功時は空の `expected`、検証または演算失敗時はエラー。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] leaf 評価対象の単一カーネルリーフ。
    /// @param[in] dist `dist` パラメータ。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in] validate_entries `validate_entries` パラメータ。
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_cross_dist(
        const KernelLeaf& leaf, MatrixRef<T> dist, MatrixMut<T> out, bool validate_entries
    )
    {
        return eval_leaf_cross_dist(leaf, dist, out, validate_entries);
    }

    /// @brief 点座標から `leaf` の矩形相互共分散行列を評価します。
    /// @details `eval_leaf_cross_points` の公開ラッパーです。
    /// @tparam T 格納用浮動小数点スカラー型。
    /// @param[in] leaf カーネルリーフバリアント。
    /// @param[in] x1 形状 `(n1, d)` の第1点行列。
    /// @param[in] x2 形状 `(n2, d)` の第2点行列。
    /// @param[out] out 形状 `(n1, n2)` の出力相互共分散行列。
    /// @param[in] cached_ls 事前キャッシュ済みのARD長さスケール（空の場合は `leaf` を照会）。
    /// @param[in] coordinates_validated 呼び出し元が既に全座標の有限性を検証済みの場合 `true`。
    /// @return 成功時は空の `expected`、検証・次元・演算失敗時はエラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> leaf_apply_cross_points(
        const KernelLeaf& leaf,
        MatrixRef<T> x1,
        MatrixRef<T> x2,
        MatrixMut<T> out,
        std::span<const double> cached_ls,
        bool coordinates_validated
    )
    {
        return eval_leaf_cross_points(leaf, x1, x2, out, cached_ls, coordinates_validated);
    }

    template std::expected<void, GprError> leaf_apply_cross_dist<double>(
        const KernelLeaf&, MatrixRef<double>, MatrixMut<double>, bool
    );
    template std::expected<void, GprError> leaf_apply_cross_dist<float>(
        const KernelLeaf&, MatrixRef<float>, MatrixMut<float>, bool
    );
    template std::expected<void, GprError> leaf_apply_cross_points<double>(
        const KernelLeaf&, MatrixRef<double>, MatrixRef<double>, MatrixMut<double>, std::span<const double>, bool
    );
    template std::expected<void, GprError> leaf_apply_cross_points<float>(
        const KernelLeaf&, MatrixRef<float>, MatrixRef<float>, MatrixMut<float>, std::span<const double>, bool
    );

}  // namespace cxxgpr::detail
