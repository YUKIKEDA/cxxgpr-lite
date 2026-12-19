// SPDX-License-Identifier: Apache-2.0
/// @file buffers.cpp
/// @brief 厳密 GPR ワークスペースバッファの実装および明示的実体化。
/// @details WorkspaceCore、FitBuffers、および QueryWorkspace に対する検査付き容量サイジング、
/// ビューアクセサ、および遅延バッファ初期化を実装する。

#include "cxxgpr/workspace/buffers.hpp"

#include "cxxgpr/core/checked.hpp"

#include <algorithm>
#include <utility>

#include "workspace/predict_common.hpp"

namespace cxxgpr
{

    /// @brief n 個の学習点に合わせてサイズ確保されたコアバッファを確保する。
    /// @details k_matrix・exp_buf・rhs をゼロ初期化する前に n > 0 および rfp_size(n) オーバーフローを
    /// 検証する。
    /// @param[in] n 学習サンプル数 (行列次数)。
    /// @return 確保済み WorkspaceCore、または n == 0 もしくは rfp_size(n) オーバーフロー時は GprError。
    /// @retval GprErrorCode::EmptyInput n == 0 の場合。
    /// @retval GprErrorCode::SizeOverflow rfp_size(n) が std::size_t をオーバーフローする場合。
    std::expected<WorkspaceCore, GprError> WorkspaceCore::create(std::size_t n)
    {
        // サイズゼロのワークスペースを拒否し、rfp_size(n) の整数オーバーフローをガードする。
        if (n == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        auto rfp_n = checked_rfp_size(n);
        if (!rfp_n.has_value())
        {
            return std::unexpected(std::move(rfp_n).error());
        }

        // 主要な RFP バッファおよび長さ n の求解バッファを事前確保する。
        WorkspaceCore core;
        core.order_ = n;
        core.k_matrix.assign(*rfp_n, Storage{0});
        core.exp_buf.assign(*rfp_n, Storage{0});
        core.rhs.assign(n, Storage{0});
        return core;
    }

    /// @brief k_matrix の可変 normal 下三角 RFP ビューを返す。
    /// @return k_matrix の可変 normal 下三角 RFP ビュー。
    RfpMut<float> WorkspaceCore::k_mut() noexcept
    {
        return {k_matrix.data(), order_};
    }

    /// @brief k_matrix の不変 normal 下三角 RFP ビューを返す。
    /// @return k_matrix の不変 normal 下三角 RFP ビュー。
    RfpRef<float> WorkspaceCore::k_ref() const noexcept
    {
        return {k_matrix.data(), order_};
    }

    /// @brief exp_buf の可変 normal 下三角 RFP ビューを返す。
    /// @return exp_buf の可変 normal 下三角 RFP ビュー。
    RfpMut<float> WorkspaceCore::exp_mut() noexcept
    {
        return {exp_buf.data(), order_};
    }

    /// @brief n 点用の学習バッファを確保し、オプションで距離キャッシュを有効化する。
    /// @details WorkspaceCore を作成し、enable_distance_cache が true の場合はオプションで DistanceCache を構築する。
    /// @param[in] n 学習サンプル数。
    /// @param[in] enable_distance_cache 反復評価用のオプション DistanceCache を構築する場合に true。
    /// @return 確保済み FitBuffers、または n == 0 もしくはサイズ計算オーバーフロー時は GprError。
    /// @retval GprErrorCode::EmptyInput n == 0 の場合。
    /// @retval GprErrorCode::SizeOverflow rfp_size(n) が std::size_t をオーバーフローする場合。
    std::expected<FitBuffers, GprError> FitBuffers::create(std::size_t n, bool enable_distance_cache)
    {
        auto core = WorkspaceCore::create(n);
        if (!core.has_value())
        {
            return std::unexpected(std::move(core).error());
        }

        FitBuffers out;
        out.core = std::move(*core);
        // オプションの DistanceCache を遅延構築する。実際の距離行列は初回学習時に格納される。
        if (enable_distance_cache)
        {
            out.dist.emplace();
        }
        return out;
    }

    /// @brief n 学習点・m クエリ・d 特徴量・ネスト深度を収容できるようクエリワークスペースを拡張する。
    /// @details いずれかのバッファを拡張する前にすべての要素数を検証し、現在サイズが不足しているベクトルのみを
    /// リサイズすることで、ウォームアップ済みの同等以下サイズのクエリがゼロアロケーションとなるようにする。
    /// @param[in] n 学習サンプル数。
    /// @param[in] m クエリ点数。
    /// @param[in] d 特徴量次元数。
    /// @param[in] nested_depth カーネル木のネストバッファ深度。
    /// @return 成功時は空の expected、空サイズまたはサイズオーバーフロー時は GprError。
    /// @retval GprErrorCode::EmptyInput n == 0、m == 0、または d == 0 の場合。
    /// @retval GprErrorCode::SizeOverflow m * d、n * m、または (nested_depth + 1) * m が std::size_t
    /// をオーバーフローする場合。
    std::expected<void, GprError> QueryWorkspace::ensure(
        std::size_t n, std::size_t m, std::size_t d, std::size_t nested_depth
    )
    {
        if (n == 0U || m == 0U || d == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        // いずれかのワークスペース記憶域を拡張する前に、すべてのクエリバッファ要素数を検証する。
        auto md = checked_mul(m, d);
        if (!md.has_value())
        {
            return std::unexpected(std::move(md).error());
        }
        auto nm = checked_mul(n, m);
        if (!nm.has_value())
        {
            return std::unexpected(std::move(nm).error());
        }
        auto diag_scratch_len = checked_mul(nested_depth + 1U, m);
        if (!diag_scratch_len.has_value())
        {
            return std::unexpected(std::move(diag_scratch_len).error());
        }

        const std::size_t block_cols = std::min(m, detail::k_predict_stream_block_cols);
        const std::size_t num_tiles = (m + block_cols - 1U) / block_cols;
        const std::size_t n_slots = detail::select_predict_tile_slots(n, m, num_tiles);
        auto total_bxd = detail::checked_mul_all(n_slots, block_cols, d);
        if (!total_bxd.has_value())
        {
            return std::unexpected(std::move(total_bxd).error());
        }
        auto total_bnm = detail::checked_mul_all(n_slots, n, block_cols);
        if (!total_bnm.has_value())
        {
            return std::unexpected(std::move(total_bnm).error());
        }
        auto total_depth = checked_mul(n_slots, nested_depth);
        if (!total_depth.has_value())
        {
            return std::unexpected(std::move(total_depth).error());
        }
        const std::size_t block_xd_len = *total_bxd;
        const std::size_t block_nm_len = *total_bnm;
        const std::size_t k_star_len = std::max(*nm, block_nm_len);

        // 同等以下サイズの後続クエリでヒープ確保を避けるため、単調増加で拡張する。
        if (query_xs.size() < *md)
        {
            query_xs.resize(*md);
        }
        if (query_k_star.size() < k_star_len)
        {
            query_k_star.resize(k_star_len);
        }
        if (query_scratch.size() < *nm)
        {
            query_scratch.resize(*nm);
        }
        if (query_kss.size() < m)
        {
            query_kss.resize(m);
        }
        if (query_diag_scratch.size() < *diag_scratch_len)
        {
            query_diag_scratch.resize(*diag_scratch_len);
        }
        if (query_nested.depth() < nested_depth || query_nested.rows() < n || query_nested.cols() < m)
        {
            query_nested.resize(nested_depth, n, m);
        }
        if (query_x_block_f64.size() < block_xd_len)
        {
            query_x_block_f64.resize(block_xd_len);
        }
        if (query_k_block_f64.size() < block_nm_len)
        {
            query_k_block_f64.resize(block_nm_len);
        }
        if (query_scratch_block_f64.size() < block_nm_len)
        {
            query_scratch_block_f64.resize(block_nm_len);
        }
        if (query_nested_f64.depth() < *total_depth || query_nested_f64.rows() < n
            || query_nested_f64.cols() < block_cols)
        {
            query_nested_f64.resize(
                std::max(query_nested_f64.depth(), *total_depth), std::max(query_nested_f64.rows(), n),
                std::max(query_nested_f64.cols(), block_cols)
            );
        }
        if (query_kss_f64.size() < m)
        {
            query_kss_f64.resize(m);
        }
        if (query_diag_scratch_f64.size() < *diag_scratch_len)
        {
            query_diag_scratch_f64.resize(*diag_scratch_len);
        }
        train_n = n;
        query_m = m;
        dims = d;
        return {};
    }

}  // namespace cxxgpr
