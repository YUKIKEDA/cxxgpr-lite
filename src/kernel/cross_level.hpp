// SPDX-License-Identifier: Apache-2.0
/// @file cross_level.hpp
/// @brief 並列タイルストリーミング予測向けの内部スレッドローカルクロス評価ヒント。
/// @details 公開ヘッダ `include/cxxgpr/kernel/compiled.hpp` や `include/cxxgpr/kernel/distance.hpp` の
/// シグネチャを変更することなく、外側 OpenMP タイル並列ループの各ワーカースレッドに対して独立した
/// `NestedBuffers` 階層オフセットおよび事前検証済み座標フラグを受け渡す。
#pragma once

#include <cstddef>

/// @brief 内部クロス評価スレッドヒント群。
namespace cxxgpr::detail
{

    /// @brief 現在のスレッドにおけるクロス共分散評価の内部実行ヒント。
    struct CrossEvalThreadHint
    {
        /// @brief 現在のスレッドに割り当てられた `NestedBuffers` の開始階層オフセット。
        std::size_t base_level{0U};
        /// @brief 呼び出し元が既に `x1` および `x2` の全要素有限性を一括検証済みの場合 `true`。
        bool coordinates_prevalidated{false};
    };

    /// @brief スレッドごとに独立したゼロ動的確保のクロス評価ヒント。
    inline constinit thread_local CrossEvalThreadHint g_cross_eval_hint{};

    /// @brief 現在のスレッドに設定されている `CrossEvalThreadHint` を取得します。
    /// @return 現在のスレッドのヒント値。
    [[nodiscard]] inline CrossEvalThreadHint current_cross_eval_hint() noexcept
    {
        return g_cross_eval_hint;
    }

    /// @brief スコープ内でのみ現在のスレッドの `CrossEvalThreadHint` を設定し、抜ける際に復元する RAII ガード。
    class ScopedCrossEvalHint
    {
    public:
        /// @brief 新しいクロス評価ヒントを設定し、直前の状態を退避します。
        /// @param[in] base_level このスレッドが使用する `NestedBuffers` の開始階層インデックス。
        /// @param[in] coordinates_prevalidated 座標の有限性検証を呼び出し元で完了済みの場合 `true`。
        ScopedCrossEvalHint(std::size_t base_level, bool coordinates_prevalidated) noexcept : prev_(g_cross_eval_hint)
        {
            g_cross_eval_hint = CrossEvalThreadHint{
                .base_level = base_level,
                .coordinates_prevalidated = coordinates_prevalidated,
            };
        }

        /// @brief コピー構築を禁止します。
        ScopedCrossEvalHint(const ScopedCrossEvalHint&) = delete;

        /// @brief コピー代入を禁止します。
        /// @return 自身の参照。
        ScopedCrossEvalHint& operator=(const ScopedCrossEvalHint&) = delete;

        /// @brief 退避していた直前のスレッドヒント状態を復元します。
        ~ScopedCrossEvalHint() noexcept { g_cross_eval_hint = prev_; }

    private:
        /// @brief スコープ進入前のスレッドヒント状態。
        CrossEvalThreadHint prev_{};
    };

}  // namespace cxxgpr::detail
