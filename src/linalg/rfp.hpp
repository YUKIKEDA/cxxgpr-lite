// SPDX-License-Identifier: Apache-2.0
/// @file rfp.hpp
/// @brief 内部 LAPACK Rectangular Full Packed (RFP) ビュー、分解、三角求解、および W 計算。
/// @details `n * (n + 1) / 2` スカラーを占有する列優先 normal 下三角 RFP 格納 (`TRANSR='N'`, `UPLO='L'`) を用い、
/// 中間の `n x n` ヒープ確保なしに Intel oneMKL の BLAS-3/LAPACKE カーネルへ
/// ディスパッチする。
#pragma once

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/views.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <utility>

#include "linalg/factor_validation.hpp"

/// @brief 厳密 GPR 向けの内部 Rectangular Full Packed 線形代数プリミティブ。
namespace cxxgpr::linalg::rfp
{

    /// @brief 公開の下三角パックサイズヘルパーを内部 RFP 名前空間へ再エクスポートする。
    using cxxgpr::rfp_size;

    /// @brief `std::size_t` オーバーフローを起こさずに `n * (n + 1) / 2` を安全に計算する。
    /// @param[in] n 正方行列の次数。
    /// @return 下三角パックスカラー数、オーバーフロー時は `SizeOverflow`。
    [[nodiscard]] inline std::expected<std::size_t, GprError> checked_rfp_size(std::size_t n) noexcept
    {
        return cxxgpr::packed_len(n);
    }

    /// @brief normal 下三角 RFP 格納の左上分割次数 `n1 = ceil(n / 2)` を返す。
    /// @param[in] n 行列の次数。
    /// @return 先頭下三角ブロック `A11` の次数 `(n + 1) / 2`。
    [[nodiscard]] constexpr std::size_t rfp_split_n1(std::size_t n) noexcept
    {
        return (n + 1U) / 2U;
    }

    /// @brief normal 下三角 RFP 格納の右下分割次数 `k = floor(n / 2)` を返す。
    /// @param[in] n 行列の次数。
    /// @return 転置末尾ブロック `T22 = A22^T` の次数 `n / 2`。
    [[nodiscard]] constexpr std::size_t rfp_split_k(std::size_t n) noexcept
    {
        return n / 2U;
    }

    /// @brief 2D RFP 配列ビューのリーディング次元 (奇数なら `n`、偶数なら `n + 1`) を返す。
    /// @param[in] n 行列の次数 (`n >= 1`)。
    /// @return ブロック `A11`、`A21`、`T22` のリーディング列ストライド。
    [[nodiscard]] constexpr std::size_t rfp_lda(std::size_t n) noexcept
    {
        return ((n & 1U) != 0U) ? n : (n + 1U);
    }

    /// @brief 内部の normal 下三角 RFP フラット要素インデックスヘルパーを再エクスポートする。
    using cxxgpr::detail::rfp_index;

    /// @brief normal 下三角 RFP 格納 (`A11`, `A21`, `T22 = A22^T`) を分解するサブブロックポインタとサイズ。
    /// @tparam Ptr ポインタ型 (`double*`、`const double*`、`float*`、または `const float*`)。
    template <typename Ptr> struct RfpBlocks
    {
        /// @brief 次数 `n1 x n1` (ストライド `lda`) の左下三角トップ左ブロック `A11`。
        Ptr a11{};
        /// @brief 形状 `k x n1` (ストライド `lda`) の矩形左下ブロック `A21`。
        Ptr a21{};
        /// @brief 次数 `k x k` (ストライド `lda`) の上三角転置右下ブロック `T22 = A22^T`。
        Ptr t22{};
        /// @brief ブロック `A11` の次数 (`(n + 1) / 2`)。
        std::size_t n1{0U};
        /// @brief ブロック `T22` の次数および `A21` の行数 (`n / 2`)。
        std::size_t k{0U};
        /// @brief 共有リーディング次元 (奇数の `n` では `n`、偶数の `n` では `n + 1`)。
        std::size_t lda{0U};
    };

    /// @brief 非空 RFP 配列に対するサブブロックポインタと次元を返す。
    /// @tparam Ptr ポインタ要素型。
    /// @param[in] arf normal 下三角 RFP 順の `rfp_size(n)` スカラーへのベースポインタ。
    /// @param[in] n 正方行列の次数 (`n >= 1`)。
    /// @return `A11`、`A21`、`T22` の構造化ブロックポインタおよびストライド。
    template <typename Ptr> [[nodiscard]] constexpr RfpBlocks<Ptr> rfp_blocks(Ptr arf, std::size_t n) noexcept
    {
        const std::size_t n1 = rfp_split_n1(n);
        const std::size_t k = rfp_split_k(n);
        const std::size_t lda = rfp_lda(n);
        if ((n & 1U) != 0U)
        {
            return {
                .a11 = arf,
                .a21 = arf + n1,
                .t22 = arf + n,
                .n1 = n1,
                .k = k,
                .lda = lda,
            };
        }
        return {
            .a11 = arf + 1U,
            .a21 = arf + k + 1U,
            .t22 = arf,
            .n1 = n1,
            .k = k,
            .lda = lda,
        };
    }

    /// @brief `cxxgpr::RfpRef` 上の不変非所有 RFP ビュー型エイリアス。
    /// @tparam T スカラー型 (`double` または `float`)。
    template <KernelScalarConcept T> using RfpView = cxxgpr::RfpRef<T>;

    /// @brief `cxxgpr::RfpMut` 上の可変非所有 RFP ビュー型エイリアス。
    /// @tparam T スカラー型 (`double` または `float`)。
    template <KernelScalarConcept T> using RfpMut = cxxgpr::RfpMut<T>;

    /// @brief 読み取り専用 RFP ビューの不変ブロックポインタを返す。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] view 読み取り専用 RFP 行列ビュー。
    /// @return `A11`、`A21`、`T22` を指す不変 `RfpBlocks<const T*>`。
    template <KernelScalarConcept T> [[nodiscard]] constexpr RfpBlocks<const T*> rfp_blocks(RfpView<T> view) noexcept
    {
        return rfp_blocks(view.data(), view.order());
    }

    /// @brief 可変 RFP ビューの可変ブロックポインタを返す。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] view 可変 RFP 行列ビュー。
    /// @return `A11`、`A21`、`T22` を指す可変 `RfpBlocks<T*>`。
    template <KernelScalarConcept T> [[nodiscard]] constexpr RfpBlocks<T*> rfp_blocks(RfpMut<T> view) noexcept
    {
        return rfp_blocks(view.data(), view.order());
    }

    /// @brief RFP ビュー内のすべての格納スカラーが有限 (`!NaN && !Inf`) であることを検証する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] a 検証対象の RFP 行列ビュー。
    /// @return 全要素が有限であれば空の expected、そうでなければ `GprError`。
    template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> rfp_require_finite(RfpView<T> a);

    /// @brief `src` から `dst` へ全 `rfp_size(n)` スカラーをコピーする (同一エイリアス時は無操作)。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] src コピー元 RFP ビュー。
    /// @param[out] dst 次数の等しいコピー先 RFP ビュー。
    /// @return 成功時は空の expected、ビュー不正または次数不一致時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_copy(RfpView<T> src, RfpMut<T> dst);

    /// @brief RFP 行列の全対角要素にスカラー `delta` をインプレースで加算する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in,out] a 可変 RFP 行列ビュー。
    /// @param[in] delta 対角 `(i, i)` に加算される有限スカラーシフト。
    /// @return 成功時は空の expected、ビュー不正または非有限シフト時は `GprError`。
    template <KernelScalarConcept T> [[nodiscard]] std::expected<void, GprError> rfp_add_to_diag(RfpMut<T> a, T delta);

    /// @brief Neumaier 総和を用いて RFP コレスキー因子から `log |A| = 2 * sum_i log(L_ii)` を計算する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in] validation 対角総和の前にバッファ全体の有限性検査を行うかどうかを制御する。
    /// @return 倍精度の対数行列式、または `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<double, GprError> rfp_log_det_from_l(
        RfpView<T> l, linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief 非 SPD 失敗時に診断文字列を確保せず、インプレース RFP コレスキー分解を試行する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in,out] a 成功時に RFP コレスキー因子でインプレース上書きされる対称 RFP 行列。
    /// @param[in] validation 分解前に全要素の有限性走査を行うかどうかを制御する。
    /// @return 成功時は `true`、非 SPD 時は `false`、空・オーバーフロー・非有限入力時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<bool, GprError> rfp_try_cholesky_in_place(
        RfpMut<T> a, linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief インプレース RFP コレスキー分解を実行し、SPD でない場合は `CholeskyFailed` を返す。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in,out] a 成功時に RFP コレスキー因子でインプレース上書きされる対称 RFP 行列。
    /// @param[in] stage 診断に記録される分解呼び出し箇所。
    /// @param[in] validation 分解前に全要素の有限性走査を行うかどうかを制御する。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_cholesky_in_place(
        RfpMut<T> a,
        CholeskyStage stage = CholeskyStage::Fit,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief RFP コレスキー因子 `L` と列優先右辺行列 `rhs` に対し、インプレースで `L * X = B` を解く。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs 解 `X` で上書きされる列優先右辺行列。
    /// @param[in] validation 求解前に因子検証を実行するかどうかを制御する。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l,
        MatrixMut<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief RFP コレスキー因子 `L` からインプレースで `L * x = b` を解くベクトルオーバーロード。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs インプレースで `x` に上書きされる右辺ベクトル。
    /// @param[in] validation 求解前に因子検証を実行するかどうかを制御する。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_lower_in_place(
        RfpView<T> l,
        std::span<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief RFP コレスキー因子 `L` に対してインプレースで `(L * L^T) * X = B` を解く。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs 解 `X` で上書きされる列優先右辺行列。
    /// @param[in] validation 求解前に因子検証を実行するかどうかを制御する。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l,
        MatrixMut<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief RFP コレスキー因子 `L` に対してインプレースで `(L * L^T) * x = b` を解くベクトルオーバーロード。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 読み取り専用 RFP コレスキー因子ビュー。
    /// @param[in,out] rhs インプレースで `x` に上書きされる右辺ベクトル。
    /// @param[in] validation 求解前に因子検証を実行するかどうかを制御する。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_solve_llt_in_place(
        RfpView<T> l,
        std::span<T> rhs,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    /// @brief RFP スクラッチを用い、倍精度で逆行列対角成分 `(A^-1)_ii = ||L^-1 e_i||_2^2` を計算する。
    /// @tparam T スカラー型 (`double` または `float`)。
    /// @param[in] l 次数 `n` の入力 RFP コレスキー因子ビュー。
    /// @param[out] z_rfp_scratch `Z = L^-1` で上書きされる次数 `n` の事前確保済み RFP スクラッチ
    /// (非エイリアスコピーとしてエイリアス可)。
    /// @param[out] out_diag `A^-1` の対角要素を受け取る長さ `n` の出力スパン。
    /// @param[in] validation 逆行列計算前に因子検証を実行するかどうかを制御する。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> rfp_inv_diag_from_l(
        RfpView<T> l,
        RfpMut<T> z_rfp_scratch,
        std::span<double> out_diag,
        linalg::detail::FactorValidation validation = linalg::detail::FactorValidation::Check
    );

    extern template std::expected<void, GprError> rfp_require_finite<double>(RfpView<double>);
    extern template std::expected<void, GprError> rfp_require_finite<float>(RfpView<float>);

    extern template std::expected<void, GprError> rfp_copy<double>(RfpView<double>, RfpMut<double>);
    extern template std::expected<void, GprError> rfp_copy<float>(RfpView<float>, RfpMut<float>);

    extern template std::expected<void, GprError> rfp_add_to_diag<double>(RfpMut<double>, double);
    extern template std::expected<void, GprError> rfp_add_to_diag<float>(RfpMut<float>, float);

    extern template std::expected<double, GprError> rfp_log_det_from_l<double>(
        RfpView<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<double, GprError> rfp_log_det_from_l<float>(
        RfpView<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<bool, GprError> rfp_try_cholesky_in_place<double>(
        RfpMut<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<bool, GprError> rfp_try_cholesky_in_place<float>(
        RfpMut<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_cholesky_in_place<double>(
        RfpMut<double>, CholeskyStage, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_cholesky_in_place<float>(
        RfpMut<float>, CholeskyStage, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_lower_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, MatrixMut<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, MatrixMut<float>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_llt_in_place<double>(
        RfpView<double>, std::span<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_solve_llt_in_place<float>(
        RfpView<float>, std::span<float>, linalg::detail::FactorValidation
    );

    extern template std::expected<void, GprError> rfp_inv_diag_from_l<double>(
        RfpView<double>, RfpMut<double>, std::span<double>, linalg::detail::FactorValidation
    );
    extern template std::expected<void, GprError> rfp_inv_diag_from_l<float>(
        RfpView<float>, RfpMut<float>, std::span<double>, linalg::detail::FactorValidation
    );

}  // namespace cxxgpr::linalg::rfp
