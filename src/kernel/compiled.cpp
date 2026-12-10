// SPDX-License-Identifier: Apache-2.0
/// @file compiled.cpp
/// @brief 実行層におけるコンパイル済みカーネル木の評価・微分・随伴走査。
/// @details `NestedBuffers`、`CompiledKernel::Impl` 内の結合則に基づく和・積の平坦化、キャッシュあり・
/// なしのカーネルグラム評価、解析的な対数ハイパーパラメータ 1 階・2 階微分、`keep_plan` による因数グラム
/// 保持、およびシングルパス `weighted_grads` 逆伝播縮約走査を実装する。

#include "cxxgpr/kernel/compiled.hpp"

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <variant>

#include "core/noinline.hpp"
#include "kernel/exp_simd.hpp"
#include "kernel/leaf_eval.hpp"
#include "kernel/rfp_ops.hpp"
#include "kernel/tree_eval.hpp"
#include "linalg/rfp.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

/// @brief cxxgpr ライブラリのルート名前空間。
namespace cxxgpr
{

    namespace
    {

        /// @brief `leaf` の評価が共有スカラー二乗距離キャッシュを利用できる場合 true を返す。
        /// @details 等方性距離リーフはスカラー二乗距離を参照し、座標専用リーフおよび
        /// 定数・ホワイトノイズリーフは参照しない。
        /// @param[in] leaf カーネルリーフ variant。
        /// @return `leaf` がスカラー二乗距離を消費する場合は true。
        [[nodiscard]] bool leaf_reads_distances(const KernelLeaf& leaf) noexcept
        {
            return std::holds_alternative<RbfKernel>(leaf) || std::holds_alternative<MaternKernel>(leaf)
                || std::holds_alternative<PeriodicKernel>(leaf) || std::holds_alternative<RationalQuadraticKernel>(leaf)
;
        }

        /// @brief `leaf` の評価がパックド次元別 ARD 二乗差を利用できる場合 true を返す。
        /// @details `RbfArdKernel`、`MaternArdKernel`、および `RationalQuadraticArdKernel` に一致する。
        /// @param[in] leaf カーネルリーフ variant。
        /// @return `leaf` がパックド ARD 二乗差を消費する場合は true。
        [[nodiscard]] bool leaf_needs_ard(const KernelLeaf& leaf) noexcept
        {
            return std::holds_alternative<RbfArdKernel>(leaf) || std::holds_alternative<MaternArdKernel>(leaf)
                || std::holds_alternative<RationalQuadraticArdKernel>(leaf);
        }

        /// @brief 合成演算子をまたいで 2 つのリーフまたは部分木の `CoordMode` 値を結合する。
        /// @details `Either` は単位元として振る舞い、一致するモードはそのまま保持され、競合する
        /// `Dist` と `Points` の要求は `CoordMode::Mixed` へ昇格される。
        /// @param[in] a 第 1 子の座標モード。
        /// @param[in] b 第 2 子の座標モード。
        /// @return 親ノードに対する結合済み `CoordMode`。
        [[nodiscard]] CoordMode combine_coord_mode(CoordMode a, CoordMode b) noexcept
        {
            // Either は + および * に関して中立であり、異なる Dist と Points モードは Mixed に結合される。
            if (a == b)
            {
                return a;
            }
            if (a == CoordMode::Either)
            {
                return b;
            }
            if (b == CoordMode::Either)
            {
                return a;
            }
            return CoordMode::Mixed;
        }

        /// @brief 分岐なしの SSE2 走査を用いて、列優先行列ビューの全要素が有限であることを検証する。
        /// @tparam T 格納浮動小数点スカラー型。
        /// @param[in] mat 列優先順で要素を検査する行列ビュー。
        /// @return 全要素が有限なら空の expected、そうでなければ `GprErrorCode::NonFiniteInput`。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> require_matrix_finite_simd(MatrixRef<T> mat)
        {
            if (mat.is_contiguous())
            {
                if (!detail::all_finite_slice(mat.data(), mat.rows() * mat.cols()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < mat.cols(); ++col)
            {
                if (!detail::all_finite_slice(mat.col(col).data(), mat.rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief スクラッチ行列が `out` と同一形状であり、`out` とエイリアスしていないことを検証する。
        /// @details 次元が異なる場合は `WorkspaceTooSmall`、ポインタがエイリアスしている場合は `InvalidConfig` を返す。
        /// @tparam T 格納浮動小数点スカラー型。
        /// @param[in] out 一致すべき次元を持つ基準出力行列ビュー。
        /// @param[in] scratch 検査対象のミュータブルなスクラッチ行列ビュー。
        /// @return 成功時は空の expected、失敗時はワークスペースまたはエイリアスエラー。
        /// @retval GprErrorCode::WorkspaceTooSmall `scratch` の行数または列数が `out` と異なる場合。
        /// @retval GprErrorCode::InvalidConfig `scratch.data() == out.data()` の場合。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError>
            require_scratch(MatrixRef<T> out, MatrixMut<T> scratch, std::string_view /*label*/)
        {
            if (scratch.rows() != out.rows() || scratch.cols() != out.cols())
            {
                return std::unexpected(GprError::workspace_too_small());
            }
            if (scratch.data() == out.data())
            {
                return std::unexpected(GprError::invalid_config("scratch buffer must not alias output"));
            }
            return {};
        }

        using detail::add_into;
        using detail::fill_region;
        using detail::mul_into;
        using detail::scale_region;

    }  // namespace

    // --- NestedBuffers ---

    /// @brief 形状 `rows x cols` の連続した中間行列バッファを `depth` 階層分構築する。
    /// @details 容量の確保は `resize` に委譲する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] depth 確保するネストバッファ階層数。
    /// @param[in] rows 1 バッファ階層あたりの行容量。
    /// @param[in] cols 1 バッファ階層あたりの列容量。
    template <KernelScalarConcept T>
    NestedBuffers<T>::NestedBuffers(std::size_t depth, std::size_t rows, std::size_t cols)
    {
        resize(depth, rows, cols);
    }

    /// @brief ネストバッファの次元を再構成し、必要であれば背面ストレージを単調に拡張する。
    /// @details 既存容量を縮小しないため、より小さい部分問題に対する反復 resize 呼び出しでの再確保を避ける。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] depth ネストバッファ階層数。
    /// @param[in] rows 1 階層あたりの行次元。
    /// @param[in] cols 1 階層あたりの列次元。
    template <KernelScalarConcept T>
    void NestedBuffers<T>::resize(std::size_t depth, std::size_t rows, std::size_t cols)
    {
        depth_ = depth;
        rows_ = rows;
        cols_ = cols;
        // より小さい部分問題で既存確保容量を再利用できるよう、ストレージを単調に拡張する。
        const std::size_t needed = depth * rows * cols;
        if (storage_.size() < needed)
        {
            storage_.resize(needed);
        }
    }

    /// @brief バッファ階層 `index` への列優先ミュータブルビューを返す。
    /// @details 連続スラブの `index * rows_ * cols_` 位置に対し、形状 `(rows, cols)`・ストライド `rows` で
    /// インデックス参照する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] index 0 始まりのバッファ階層インデックス（`< depth()`）。
    /// @param[in] rows 有効ビューの行数（`<= rows()`）。
    /// @param[in] cols 有効ビューの列数（`<= cols()`）。
    /// @return 階層 `index` を背面とするミュータブル行列ビュー。
    template <KernelScalarConcept T>
    MatrixMut<T> NestedBuffers<T>::level(std::size_t index, std::size_t rows, std::size_t cols)
    {
        T* ptr = storage_.data() + (index * rows_ * cols_);
        return {ptr, rows, cols, rows};
    }

    /// @brief 指定された深さと行列次数に対して、パックド RFP ネストスクラッチバッファを確保・リサイズする。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] depth 合成項が必要とするネスト RFP 階層数。
    /// @param[in] order 1 階層あたりのパック長 `rfp_size(n)` を決める行列次数 `n`。
    template <KernelScalarConcept T> void NestedBuffers<T>::resize_rfp(std::size_t depth, std::size_t order)
    {
        rfp_depth_ = depth;
        rfp_stride_ = rfp_size(order);
        const std::size_t needed = rfp_depth_ * rfp_stride_;
        if (rfp_storage_.size() < needed)
        {
            rfp_storage_.resize(needed);
        }
    }

    /// @brief ネストバッファ `index` に対する通常下三角 RFP ミュータブルビューを返す。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] index 0 始まりのネスト RFP スロットインデックス。
    /// @param[in] order RFP ビューの行列次数 `n`。
    /// @return 階層 `index` を背面とするミュータブル `RfpMut<T>`。
    template <KernelScalarConcept T> RfpMut<T> NestedBuffers<T>::rfp_level(std::size_t index, std::size_t order)
    {
        T* ptr = rfp_storage_.data() + (index * rfp_stride_);
        return {ptr, order};
    }

    /// @brief `CompiledKernel<T>` の内部平坦化木表現および評価エンジン。
    /// @details ネストされた `KernelSpec` の和・積木を結合則により平坦化した `SumTerm` と `ProductTerm` ノードへ
    /// コンパイルし、深さ優先・左から右の順序でハイパーパラメータを束縛し、ゼロアロケーション評価のため ARD 長さスケールを
    /// キャッシュし、値・勾配・ヘシアン・`keep_plan`・`weighted_grads` の各パスを実装する。
    /// @tparam T 格納浮動小数点スカラー型。
    template <KernelScalarConcept T> struct CompiledKernel<T>::Impl
    {
        /// @brief 単一のコンパイル済みカーネルリーフとそのパラメータスライスへの平坦化参照。
        /// @details リーフスロットを連続 `leaves` ベクタおよびグローバルパラメータベクタ範囲へ写像する。
        struct LeafRef
        {
            /// @brief `Impl::leaves` 内の 0 始まりインデックス。
            std::size_t leaf_idx = 0;
            /// @brief グローバルパラメータベクタ内でのこのリーフのハイパーパラメータ開始インデックス。
            std::size_t param_begin = 0;
            /// @brief このリーフが所有するハイパーパラメータ数。
            std::size_t param_count = 0;
        };

        /// @brief 平坦化された加算合成ノードの前方宣言。
        struct SumTerm;
        /// @brief 平坦化された乗算合成ノードの前方宣言。
        struct ProductTerm;
        /// @brief コンパイル済みカーネル AST ノードを表す variant（`LeafRef`、`SumTerm`、または `ProductTerm`）。
        using Term = std::variant<LeafRef, SumTerm, ProductTerm>;

        /// @brief 結合則により平坦化された加算合成カーネル項。
        /// @details 左から右の順序で収集された非和の被加数と、全被加数がカバーする半開グローバルパラメータ範囲
        /// `[param_begin, param_end)` を保持する。
        struct SumTerm
        {
            /// @brief 要素ごとに加算される子項一覧。
            std::vector<Term> terms;
            /// @brief この部分木が所有するハイパーパラメータの開始インデックス（含む）。
            std::size_t param_begin = 0;
            /// @brief この部分木が所有するハイパーパラメータの終了インデックス（含まない）。
            std::size_t param_end = 0;
        };

        /// @brief 結合則により平坦化された乗算合成カーネル項。
        /// @details 左から右の順序で収集された非積の因数と、全因数がカバーする半開グローバルパラメータ範囲
        /// `[param_begin, param_end)` を保持する。
        struct ProductTerm
        {
            /// @brief 要素ごとに乗算される子項一覧。
            std::vector<Term> terms;
            /// @brief この部分木が所有するハイパーパラメータの開始インデックス（含む）。
            std::size_t param_begin = 0;
            /// @brief この部分木が所有するハイパーパラメータの終了インデックス（含まない）。
            std::size_t param_end = 0;
        };

        /// @brief 非 ARD カーネルリーフを示す番兵スロットインデックス。
        static constexpr std::size_t k_no_ard_slot = ~std::size_t{0};

        /// @brief 深さ優先・左から右の評価順で格納されたコンパイル済みリーフカーネル群。
        std::vector<KernelLeaf> leaves;
        /// @brief ホットループでのヒープ確保を避けるため事前抽出されたリーフごとの ARD 長さスケールベクタ。
        std::vector<std::vector<double>> cached_ls;
        /// @brief 各リーフに対する [0, ard_leaf_count) 内の ARD リーフスロット写像（非 ARD は k_no_ard_slot）。
        std::vector<std::size_t> leaf_ard_slots;
        /// @brief 各リーフの特徴次元数（ARD リーフは次元数、非 ARD リーフは 0）。
        std::vector<std::size_t> leaf_dims;
        /// @brief `leaves` 内の ARD カーネルリーフ数。
        std::size_t ard_leaf_count = 0;
        /// @brief 深さ優先・左から右の順序のグローバル対リーフハイパーパラメータ束縛。
        std::vector<ParameterBinding> bindings;
        /// @brief ルートのコンパイル済み AST ノード。
        Term root;
        /// @brief 全リーフから推論された入力座標要件。
        CoordMode coord_mode = CoordMode::Either;
        /// @brief 木の評価に必要なネスト `n x n`（または `n1 x n2`）バッファの最小階層数。
        std::size_t nested_depth = 0;
        /// @brief 組み込みリーフが使用する指数関数評価バックエンド。
        /// @brief 少なくとも 1 つのリーフがスカラー二乗距離キャッシュを利用できる場合 true。
        bool reads_dist = false;
        /// @brief 少なくとも 1 つのリーフがパックド次元別 ARD 二乗差を利用できる場合 true。
        bool needs_ard = false;

        /// @brief 空のコンパイル済み実装をデフォルト構築する。
        Impl() = default;

        /// @brief 深い AST でスタックオーバーフローを起こさないよう、コンパイル済み実装を反復的にコピー構築する。
        /// @param[in] other コピー元のコンパイル済み実装。
        Impl(const Impl& other) :
            leaves(other.leaves),
            cached_ls(other.cached_ls),
            leaf_ard_slots(other.leaf_ard_slots),
            leaf_dims(other.leaf_dims),
            ard_leaf_count(other.ard_leaf_count),
            bindings(other.bindings),
            root(clone_term_iterative(other.root)),
            coord_mode(other.coord_mode),
            nested_depth(other.nested_depth),
            reads_dist(other.reads_dist),
            needs_ard(other.needs_ard)
        {
        }

        /// @brief コンパイル済み実装をムーブ構築する。
        Impl(Impl&&) noexcept = default;

        /// @brief コンパイル済み実装を反復的にコピー代入する。
        /// @param[in] other コピー元のコンパイル済み実装。
        /// @return *this への参照。
        Impl& operator=(const Impl& other)
        {
            if (this == &other)
            {
                return *this;
            }
            Impl copy(other);
            *this = std::move(copy);
            return *this;
        }

        /// @brief コンパイル済み実装をムーブ代入する。
        /// @return *this への参照。
        Impl& operator=(Impl&&) noexcept = default;

        /// @brief 深い木でもスタック深さを O(1) に保つため、コンパイル済み AST を反復的に破棄する。
        ~Impl() noexcept { destroy_term_iterative(root); }

        /// @brief 再帰呼び出しなしでコンパイル済み Term 木を反復的にディープコピーする。
        /// @param[in] src 複製元のルートコンパイル済み項。
        /// @return 複製されたコンパイル済み項。
        [[nodiscard]] static Term clone_term_iterative(const Term& src)
        {
            if (const auto* leaf = std::get_if<LeafRef>(&src))
            {
                return *leaf;
            }

            struct Frame
            {
                const std::vector<Term>* src_terms;
                std::size_t idx;
                bool is_sum;
                std::size_t param_begin;
                std::size_t param_end;
                std::vector<Term> dst_terms;
            };

            std::vector<Frame> stack;
            auto push_composite = [&stack](const Term& t)
            {
                if (const auto* s = std::get_if<SumTerm>(&t))
                {
                    stack.push_back(
                        Frame{
                            .src_terms = &s->terms,
                            .idx = 0U,
                            .is_sum = true,
                            .param_begin = s->param_begin,
                            .param_end = s->param_end,
                            .dst_terms = {},
                        }
                    );
                    stack.back().dst_terms.reserve(s->terms.size());
                }
                else
                {
                    const auto& p = std::get<ProductTerm>(t);
                    stack.push_back(
                        Frame{
                            .src_terms = &p.terms,
                            .idx = 0U,
                            .is_sum = false,
                            .param_begin = p.param_begin,
                            .param_end = p.param_end,
                            .dst_terms = {},
                        }
                    );
                    stack.back().dst_terms.reserve(p.terms.size());
                }
            };
            push_composite(src);
            while (true)
            {
                auto& top = stack.back();
                if (top.idx >= top.src_terms->size())
                {
                    Term finished = top.is_sum ? Term(
                                                     SumTerm{
                                                         .terms = std::move(top.dst_terms),
                                                         .param_begin = top.param_begin,
                                                         .param_end = top.param_end,
                                                     }
                                                 )
                                               : Term(
                                                     ProductTerm{
                                                         .terms = std::move(top.dst_terms),
                                                         .param_begin = top.param_begin,
                                                         .param_end = top.param_end,
                                                     }
                                                 );
                    stack.pop_back();
                    if (stack.empty())
                    {
                        return finished;
                    }
                    stack.back().dst_terms.push_back(std::move(finished));
                    continue;
                }
                const Term& child = (*top.src_terms)[top.idx++];
                if (const auto* leaf = std::get_if<LeafRef>(&child))
                {
                    top.dst_terms.push_back(*leaf);
                }
                else
                {
                    push_composite(child);
                }
            }
        }

        /// @brief 再帰呼び出しなしでネストされた SumTerm/ProductTerm 部分木を反復的に破棄する。
        /// @param[in,out] target 破棄対象のルートコンパイル済み項。
        static void destroy_term_iterative(Term& target) noexcept
        {
            std::vector<Term> pending;
            try
            {
                pending.push_back(std::move(target));
                while (!pending.empty())
                {
                    Term cur = std::move(pending.back());
                    pending.pop_back();
                    if (auto* s = std::get_if<SumTerm>(&cur))
                    {
                        for (auto& child : s->terms)
                        {
                            pending.push_back(std::move(child));
                        }
                        s->terms.clear();
                    }
                    else if (auto* p = std::get_if<ProductTerm>(&cur))
                    {
                        for (auto& child : p->terms)
                        {
                            pending.push_back(std::move(child));
                        }
                        p->terms.clear();
                    }
                }
            }
            catch (...)
            {
                // 破棄中に OOM が発生した場合は有界クリーンアップにフォールバックする（noexcept 境界は送出不可）。
                return;
            }
        }

        /// @brief 現在の ARD リーフハイパーパラメータから `cached_ls` スナップショットを更新する。
        /// @details ホットパス評価が `lengthscales()` のメモリ確保を行わず連続スパンを読み取れるよう、
        /// ARD リーフにはリーフごとのベクタを充填し、非 ARD エントリはクリアする。
        void refresh_cached_ls() { detail::refresh_cached_ls_entries(leaves, cached_ls); }

        /// @brief 構築済みの距離および ARD キャッシュが点行列 `x` の形状と一致するか検証する。
        /// @details 正方距離キャッシュの次元 `(n, n)`、ARD 点数 `n`、ARD 特徴数 `d`、および
        /// パック三角長 `d * n * (n + 1) / 2` を検査する。
        /// @param[in] x 形状 `(n, d)` の入力点行列。
        /// @param[in] cache 検証対象の事前計算済み距離・ARD キャッシュ。
        /// @return 互換なら空の expected、そうでなければ長さまたは次元不一致エラー。
        /// @retval GprErrorCode::LengthMismatch キャッシュ済み距離または ARD パック長が `x.rows()` と一致しない場合。
        /// @retval GprErrorCode::DimensionMismatch `cache.num_dims() != x.cols()` の場合。
        [[nodiscard]] std::expected<void, GprError> validate_cache_shape(
            MatrixRef<T> x, const DistanceCache<T>& cache
        ) const
        {
            if (cache.has_dist())
            {
                const auto dist = cache.dist_view();
                if (dist.rows() != x.rows() || dist.cols() != x.rows())
                {
                    return std::unexpected(GprError::length_mismatch("distance cache shape mismatch"));
                }
            }
            if (cache.has_ard())
            {
                if (cache.num_points() != x.rows())
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache row count mismatch"));
                }
                if (cache.num_dims() != x.cols())
                {
                    return std::unexpected(GprError::dimension_mismatch(cache.num_dims(), x.cols()));
                }
                const std::size_t per_dim = (x.rows() * (x.rows() + 1U)) / 2U;
                if (cache.ard_packed().size() != cache.num_dims() * per_dim)
                {
                    return std::unexpected(GprError::length_mismatch("ARD cache length mismatch"));
                }
            }
            return {};
        }

        /// @brief メモリ確保なしで `term` を評価するために必要なネスト中間バッファ深さを計算する。
        /// @details リーフ項は深さ 0 を要求し（呼び出し側提供の `out` または `scratch` へ直接評価）、
        /// 各非リーフ子は自身の必要深さに 1 ネスト階層を加える。
        /// @param[in] term コンパイル済み AST ノード。
        /// @return `term` の全部分木にわたって必要なネストバッファ深さの最大値。
        static std::size_t compute_nested_depth(const Term& term) noexcept
        {
            struct DepthFrame
            {
                const Term* node;
                std::size_t depth;
            };

            std::vector<DepthFrame> work;
            std::size_t max_depth = 0U;
            try
            {
                work.push_back(DepthFrame{.node = &term, .depth = 0U});
                while (!work.empty())
                {
                    const DepthFrame cur = work.back();
                    work.pop_back();
                    const std::vector<Term>* children = nullptr;
                    if (const auto* s = std::get_if<SumTerm>(cur.node))
                    {
                        children = &s->terms;
                    }
                    else if (const auto* p = std::get_if<ProductTerm>(cur.node))
                    {
                        children = &p->terms;
                    }
                    else
                    {
                        continue;
                    }
                    for (const auto& child : *children)
                    {
                        if (!std::holds_alternative<LeafRef>(child))
                        {
                            const std::size_t child_depth = cur.depth + 1U;
                            max_depth = std::max(max_depth, child_depth);
                            work.push_back(DepthFrame{.node = &child, .depth = child_depth});
                        }
                    }
                }
            }
            catch (...)
            {
                return max_depth;
            }
            return max_depth;
        }

        /// @brief `KernelSpec` AST を平坦化された `Term` 木へ反復的にコンパイルする。
        /// @details 明示的な作業スタックと平坦化スタックを用い、厳密な深さ優先・左から右のリーフおよび
        /// パラメータ順序を保ちながら、深い交互の和・積木でも小さいスレッドスタックを溢れさせない。
        /// @param[in] spec ルートのカーネル仕様ノード。
        /// @param[in,out] out_leaves コンパイル済みリーフオブジェクトの出力先ベクタ。
        /// @param[in,out] out_bindings グローバルハイパーパラメータ束縛の出力先ベクタ。
        /// @param[in,out] next_param_idx グローバルパラメータカウンタ。
        /// @return コンパイル済み `Term` 木。
        static Term compile_node(
            const KernelSpec& spec,
            std::vector<KernelLeaf>& out_leaves,
            std::vector<ParameterBinding>& out_bindings,
            std::size_t& next_param_idx
        )
        {
            enum class FrameKind : std::uint8_t
            {
                Sum,
                Product,
            };

            struct CompileFrame
            {
                FrameKind kind;
                std::vector<Term> terms;
                std::size_t param_begin;
            };

            struct WorkItem
            {
                const KernelSpec* node{nullptr};
                bool close_frame{false};
            };

            std::vector<CompileFrame> frames;
            std::vector<WorkItem> work;
            std::vector<const KernelSpec*> flatten;
            Term root;

            auto emit_term = [&frames, &root](Term&& t)
            {
                if (frames.empty())
                {
                    root = std::move(t);
                }
                else
                {
                    frames.back().terms.push_back(std::move(t));
                }
            };

            work.push_back(WorkItem{.node = &spec, .close_frame = false});
            while (!work.empty())
            {
                const WorkItem item = work.back();
                work.pop_back();

                if (item.close_frame)
                {
                    CompileFrame done = std::move(frames.back());
                    frames.pop_back();
                    if (done.kind == FrameKind::Sum)
                    {
                        emit_term(
                            SumTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx,
                            }
                        );
                    }
                    else
                    {
                        emit_term(
                            ProductTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx,
                            }
                        );
                    }
                    continue;
                }

                const KernelSpec& cur = *item.node;
                if (const auto* leaf = std::get_if<KernelLeaf>(&cur.node_))
                {
                    const std::size_t leaf_idx = out_leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(*leaf);
                    out_leaves.push_back(*leaf);
                    // このリーフの全ハイパーパラメータを深さ優先・左から右の順序で連続して束縛する。
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out_bindings.push_back(
                            ParameterBinding{
                                .index = next_param_idx++,
                                .leaf_id = leaf_idx,
                                .local_index = local,
                            }
                        );
                    }
                    emit_term(LeafRef{.leaf_idx = leaf_idx, .param_begin = p_begin, .param_count = p_count});
                    continue;
                }

                const bool is_sum = std::holds_alternative<KernelSpec::SumNode>(cur.node_);
                frames.push_back(
                    CompileFrame{
                        .kind = is_sum ? FrameKind::Sum : FrameKind::Product,
                        .terms = {},
                        .param_begin = next_param_idx,
                    }
                );
                work.push_back(WorkItem{.node = nullptr, .close_frame = true});

                // ポップ時に左から右へ訪問されるよう、ネストされた二項和・積を逆順で work に平坦化する。
                flatten.push_back(&cur);
                while (!flatten.empty())
                {
                    const KernelSpec* f = flatten.back();
                    flatten.pop_back();
                    if (is_sum)
                    {
                        if (const auto* s = std::get_if<KernelSpec::SumNode>(&f->node_))
                        {
                            flatten.push_back(s->lhs.get());
                            flatten.push_back(s->rhs.get());
                            continue;
                        }
                    }
                    else
                    {
                        if (const auto* p = std::get_if<KernelSpec::ProductNode>(&f->node_))
                        {
                            flatten.push_back(p->lhs.get());
                            flatten.push_back(p->rhs.get());
                            continue;
                        }
                    }
                    work.push_back(WorkItem{.node = f, .close_frame = false});
                }
            }
            return root;
        }

        /// @brief `leaves` 内のすべての ARD リーフが `x_dim` 次元の入力特徴を期待しているか検証する。
        /// @details `RbfArdKernel`、`MaternArdKernel`、および `RationalQuadraticArdKernel` の長さスケール数を検査する。
        /// @param[in] x_dim 点座標行列の特徴次元数。
        /// @return 一致すれば空の expected、そうでなければ次元不一致エラー。
        /// @retval GprErrorCode::DimensionMismatch いずれかの ARD リーフが異なる特徴数を期待する場合。
        [[nodiscard]] std::expected<void, GprError> validate_ard_dims(std::size_t x_dim) const
        {
            for (const auto& leaf : leaves)
            {
                std::size_t expected_dim = 0;
                if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
                {
                    expected_dim = k->num_params();
                }
                else if (const auto* k_m = std::get_if<MaternArdKernel>(&leaf))
                {
                    expected_dim = k_m->num_params();
                }
                else if (const auto* k_rq = std::get_if<RationalQuadraticArdKernel>(&leaf))
                {
                    // ホットパスで lengthscales() を確保しないよう、スカラー alpha パラメータ分を差し引く。
                    expected_dim = k_rq->num_params() - 1U;
                }
                if (expected_dim > 0 && x_dim != expected_dim)
                {
                    return std::unexpected(GprError::dimension_mismatch(x_dim, expected_dim));
                }
            }
            return {};
        }

        /// @brief クロス評価の前に矩形二乗距離行列 `dist` と出力 `out` を検証する。
        /// @param[in] dist 入力二乗距離行列。
        /// @param[in] out 出力行列ビュー。
        /// @return 成功時は空の expected、失敗時は検証エラー。
        [[nodiscard]] std::expected<void, GprError> validate_dist_call(MatrixRef<T> dist, MatrixRef<T> out) const
        {
            if (coord_mode == CoordMode::Points || coord_mode == CoordMode::Mixed)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "coordinate-dependent kernel cannot be evaluated from squared distances"
                    )
                );
            }
            if (dist.rows() == 0 || dist.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.rows() != dist.rows() || out.cols() != dist.cols())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            const std::size_t n_rows = dist.rows();
            const std::size_t n_cols = dist.cols();
            if (dist.is_contiguous())
            {
                if (!detail::all_finite_slice(dist.data(), n_rows * n_cols))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                return {};
            }
            for (std::size_t col = 0; col < n_cols; ++col)
            {
                if (!detail::all_finite_slice(&dist(0U, col), n_rows))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief クロス共分散評価のために点行列 `x1`・`x2` と矩形出力 `out` を検証する。
        /// @details 空チェック -> 出力形状 -> 特徴次元一致 -> ARD 次元 -> 有限性チェックの順で強制する。
        /// @param[in] x1 形状 `(n1, d)` の第 1 点行列。
        /// @param[in] x2 形状 `(n2, d)` の第 2 点行列。
        /// @param[in] out 形状 `(n1, n2)` の基準出力行列。
        /// @return 成功時は空の expected、失敗時は検証エラー。
        /// @retval GprErrorCode::EmptyInput `x1` または `x2` の行数・列数が 0 の場合。
        /// @retval GprErrorCode::LengthMismatch `out` が `(x1.rows(), x2.rows())` でない場合。
        /// @retval GprErrorCode::DimensionMismatch `x1.cols() != x2.cols()` または ARD リーフ次元が不一致の場合。
        /// @retval GprErrorCode::NonFiniteInput `x1` または `x2` のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> validate_cross_points_call(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixRef<T> out
        ) const
        {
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
            if (auto ard = validate_ard_dims(x1.cols()); !ard.has_value())
            {
                return ard;
            }
            if (auto f1 = require_matrix_finite_simd(x1); !f1.has_value())
            {
                return f1;
            }
            return require_matrix_finite_simd(x2);
        }

        // --- 評価ヘルパー ---

        /// @brief 再帰フレームで `GprError` を構築しないよう、アウトオブラインで `err` に WorkspaceTooSmall を書き込む。
        /// @param[out] err 出力先エラースロット。
        /// @return 常に false。
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_workspace_too_small(std::optional<GprError>& err) noexcept
        {
            err = GprError::workspace_too_small();
            return false;
        }

        /// @brief 空の合成ノードに対する UnsupportedKernelOperation をアウトオブラインで `err` に書き込む。
        /// @param[out] err 出力先エラースロット。
        /// @return 常に false。
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_empty_composite(std::optional<GprError>& err)
        {
            err = GprError::unsupported_kernel_operation("composite kernel has no terms");
            return false;
        }

        /// @brief expected を構築せずに、`nested` が十分なバッファ深さと要素容量を持つか検証する。
        /// @param[in,out] nested 呼び出し側提供のネストバッファプール。
        /// @param[in] level_idx 必要な 0 始まりバッファ階層インデックス。
        /// @param[in] rows 必要な行容量。
        /// @param[in] cols 必要な列容量。
        /// @param[out] err 失敗時に WorkspaceTooSmall を設定する。
        /// @return `nested` が十分なら true、そうでなければ false。
        [[nodiscard]] bool ensure_nested_ok(
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::size_t rows,
            std::size_t cols,
            std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.depth() <= level_idx || nested.rows() < rows || nested.cols() < cols)
            {
                return fail_workspace_too_small(err);
            }
            return true;
        }

        /// @brief アウトオブラインヘルパー内で失敗した `std::expected` のエラーを `err` に代入する。
        /// @param[in] res 失敗した expected 結果。
        /// @param[out] err 出力先エラースロット。
        /// @return `res` が成功していれば true、`err` 書き込み後は false。
        [[nodiscard]] static CXXGPR_NOINLINE bool capture_expected(
            std::expected<void, GprError>&& res, std::optional<GprError>& err
        ) noexcept
        {
            if (res.has_value())
            {
                return true;
            }
            err = std::move(res).error();
            return false;
        }

        /// @brief `eval_term_rec` 呼び出し間で単一参照として渡される不変コンテキスト。
        /// @tparam LeafEval 単一のリーフ項を評価する呼び出し可能オブジェクト。
        template <typename LeafEval> struct TermEvalCtx
        {
            /// @brief ネスト部分木用に事前確保された中間バッファプール。
            NestedBuffers<T>& nested;
            /// @brief 失敗時に設定されるアウトオブラインエラースロット。
            std::optional<GprError>& err;
            /// @brief リーフ位置でアウトオブライン呼び出しされるリーフ評価器。
            const LeafEval& eval_leaf;
        };

        /// @brief リーフ評価コールバックでパラメータ化された共有の反復的 AST 評価器。
        /// @details コンパクトなインラインフレームスタック（16 階層超のみヒープストレージへフォールバック）を使用し、
        /// 通常のホットパス（MSVC Debug を含む）でのヒープ確保をゼロに保ちつつ、深い交互カーネル木でも
        /// Debug ビルドの厳しいスレッドスタック上限内に収める。
        /// @tparam LeafEval `eval_leaf(std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t
        /// depth, std::optional<GprError>& err)` として呼び出されるコールバック。
        /// @param[in] root_term 評価対象のルート AST ノード。
        /// @param[out] root_out 評価結果を受け取る出力先行列ビュー。
        /// @param[in,out] root_scratch 兄弟リーフ評価用の再利用可能行列ビュー。
        /// @param[in] root_level_idx `ctx.nested` 内の初期ネスト深さ。
        /// @param[in] ctx 不変の評価コンテキスト。
        /// @return 成功時は true、`ctx.err` 書き込み後は false。
        template <typename LeafEval>
        [[nodiscard]] bool eval_term_rec(
            const Term& root_term,
            const MatrixMut<T>& root_out,
            const MatrixMut<T>& root_scratch,
            std::size_t root_level_idx,
            const TermEvalCtx<LeafEval>& ctx
        ) const
        {
            const std::size_t rows = root_out.rows();
            const std::size_t cols = root_out.cols();
            struct Ops
            {
                const Impl* self;
                const TermEvalCtx<LeafEval>& ctx;
                std::size_t rows;
                std::size_t cols;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return std::holds_alternative<LeafRef>(t); }
                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }
                [[nodiscard]] const std::vector<Term>& children(const Term& t) const noexcept
                {
                    return std::holds_alternative<SumTerm>(t) ? std::get<SumTerm>(t).terms
                                                              : std::get<ProductTerm>(t).terms;
                }
                [[nodiscard]] bool is_constant(const Term& t) const noexcept { return self->is_constant_term(t); }
                [[nodiscard]] T constant_scale(const std::vector<Term>& ts) const noexcept
                {
                    return self->constant_scale(ts);
                }
                [[nodiscard]] bool eval_leaf(const Term& t, MatrixMut<T> dst, std::size_t lvl) const
                {
                    return ctx.eval_leaf(std::get<LeafRef>(t).leaf_idx, dst, lvl, ctx.err);
                }
                [[nodiscard]] bool ensure_nested(std::size_t lvl) const
                {
                    return self->ensure_nested_ok(ctx.nested, lvl, rows, cols, ctx.err);
                }
                [[nodiscard]] MatrixMut<T> nested_level(std::size_t lvl) const
                {
                    return ctx.nested.level(lvl, rows, cols);
                }
                void add_buf(MatrixMut<T> dst, MatrixMut<T> src) const noexcept
                {
                    add_into(dst, src.as_ref());
                }
                void mul_buf(MatrixMut<T> dst, MatrixMut<T> src) const noexcept
                {
                    mul_into(dst, src.as_ref());
                }
                void fill(MatrixMut<T> dst, T val) const noexcept { fill_region(dst, val); }
                void scale(MatrixMut<T> dst, T val) const noexcept { scale_region(dst, val); }
                [[nodiscard]] bool fail_empty() const { return fail_empty_composite(ctx.err); }
            };
            return detail::eval_kernel_tree<Term, MatrixMut<T>, T>(
                root_term, root_out, root_scratch, root_level_idx, Ops{this, ctx, rows, cols}
            );
        }

        /// @brief 再帰フレームに `std::expected` を置かないよう、クロス距離リーフ 1 つをアウトオブラインで評価する。
        /// @param[in] leaf_idx `leaves` 内のリーフインデックス。
        /// @param[in] dist 矩形二乗距離行列。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、`err` 書き込み後は false。
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_cross_dist_step(
            std::size_t leaf_idx, MatrixRef<T> dist, MatrixMut<T> out, std::optional<GprError>& err
        ) const
        {
            return capture_expected(detail::leaf_apply_cross_dist(leaves[leaf_idx], dist, out), err);
        }

        /// @brief `bool` とアウトオブラインエラースロットを用いる `eval_term_cross_dist` の再帰本体。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[in] dist 矩形二乗距離行列。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] scratch 再利用可能スクラッチ行列。
        /// @param[in,out] nested 事前確保済み中間バッファプール。
        /// @param[in] level_idx `nested` 内の現在のネスト深さ。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、`err` 書き込み後は false。
        [[nodiscard]] bool eval_term_cross_dist_rec(
            const Term& term,
            const MatrixRef<T>& dist,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &dist](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_cross_dist_step(leaf_idx, dist, dst, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief 矩形二乗距離からコンパイル済み `Term` のクロス共分散を再帰的に評価する。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[in] dist 矩形二乗距離行列。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] scratch 再利用可能スクラッチ行列。
        /// @param[in,out] nested 事前確保済み中間バッファプール。
        /// @param[in] level_idx `nested` 内の現在のネスト深さ。
        /// @return 成功時は空の expected、失敗時はワークスペースまたは評価エラー。
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_dist(
            const Term& term,
            MatrixRef<T> dist,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_cross_dist_rec(term, dist, out, scratch, nested, level_idx, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief 再帰フレームに `std::expected` を置かないよう、クロス座標リーフ 1 つをアウトオブラインで評価する。
        /// @param[in] leaf_idx `leaves` 内のリーフインデックス。
        /// @param[in] x1 第 1 点行列。
        /// @param[in] x2 第 2 点行列。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] nested 事前確保済み中間バッファプール。
        /// @param[in] level_idx `nested` 内の現在のネスト深さ。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、`err` 書き込み後は false。
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_cross_points_step(
            std::size_t leaf_idx,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            NestedBuffers<T>& /*nested*/,
            std::size_t /*level_idx*/,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            return capture_expected(
                detail::leaf_apply_cross_points(kl, x1, x2, out, cached_ls[leaf_idx], true), err
            );
        }

        /// @brief `bool` とアウトオブラインエラースロットを用いる `eval_term_cross_points` の再帰本体。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[in] x1 第 1 点行列。
        /// @param[in] x2 第 2 点行列。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] scratch 再利用可能スクラッチ行列。
        /// @param[in,out] nested 事前確保済み中間バッファプール。
        /// @param[in] level_idx `nested` 内の現在のネスト深さ。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、`err` 書き込み後は false。
        [[nodiscard]] bool eval_term_cross_points_rec(
            const Term& term,
            const MatrixRef<T>& x1,
            const MatrixRef<T>& x2,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &x1, &x2, &nested](
                    std::size_t leaf_idx, const MatrixMut<T>& dst, std::size_t depth, std::optional<GprError>& e
                )
            {
                return eval_leaf_cross_points_step(leaf_idx, x1, x2, dst, nested, depth, e);
            };
            const TermEvalCtx<decltype(leaf_eval)> ctx{
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief 2 つの点座標行列からコンパイル済み `Term` のクロス共分散を再帰的に評価する。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[in] x1 第 1 点行列。
        /// @param[in] x2 第 2 点行列。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] scratch 再利用可能スクラッチ行列。
        /// @param[in,out] nested 事前確保済み中間バッファプール。
        /// @param[in] level_idx `nested` 内の現在のネスト深さ。
        /// @return 成功時は空の expected、失敗時はワークスペースまたは評価エラー。
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_points(
            const Term& term,
            MatrixRef<T> x1,
            MatrixRef<T> x2,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_cross_points_rec(term, x1, x2, out, scratch, nested, level_idx, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief サイズ不足の対角スクラッチバッファに対する LengthMismatch をアウトオブラインで書き込む。
        /// @param[out] err 出力先エラースロット。
        /// @return 常に false。
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_diag_scratch_too_small(std::optional<GprError>& err)
        {
            err = GprError::length_mismatch("diagonal evaluation scratch buffer is too small");
            return false;
        }

        /// @brief 再帰フレームに `std::expected` を置かないよう、対角リーフ 1 つをアウトオブラインで評価する。
        /// @param[in] leaf_idx `leaves` 内のリーフインデックス。
        /// @param[in] x 入力点座標行列。
        /// @param[out] out 出力対角スパン。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、`err` 書き込み後は false。
        [[nodiscard]] CXXGPR_NOINLINE bool fill_diag_leaf_step(
            std::size_t leaf_idx, const MatrixRef<T>& x, std::span<T> out, std::optional<GprError>& err
        ) const
        {
            return capture_expected(detail::leaf_fill_diag(leaves[leaf_idx], x, out, cached_ls[leaf_idx]), err);
        }

        /// @brief 再帰スタックフレームを最小に保つための `eval_fill_diag_rec` 用不変コンテキスト。
        struct FillDiagCtx
        {
            /// @brief 入力点座標行列。
            MatrixRef<T> x;
            /// @brief 再帰階層ごとにスライスされる呼び出し側提供のスクラッチベクタ。
            std::span<T> scratch_vec;
            /// @brief アウトオブラインエラースロット。
            std::optional<GprError>& err;
        };

        /// @brief 深いカーネル木でもスタック使用量を有界に保つ `eval_fill_diag` の反復本体。
        /// @param[in] root_term ルートのコンパイル済み AST ノード。
        /// @param[out] root_out 長さ `n` の出力対角スパン。
        /// @param[in] root_level_idx `ctx.scratch_vec` 内の初期ネスト深さ。
        /// @param[in] ctx 不変の対角評価コンテキスト。
        /// @return 成功時は true、`ctx.err` 書き込み後は false。
        [[nodiscard]] bool eval_fill_diag_rec(
            const Term& root_term, std::span<T> root_out, std::size_t root_level_idx, const FillDiagCtx& ctx
        ) const
        {
            struct Ops
            {
                const Impl* self;
                const FillDiagCtx* ctx;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return std::holds_alternative<LeafRef>(t); }
                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }
                [[nodiscard]] const std::vector<Term>& children(const Term& t) const noexcept
                {
                    return is_sum(t) ? std::get<SumTerm>(t).terms : std::get<ProductTerm>(t).terms;
                }
                [[nodiscard]] bool eval_leaf(const Term& t, std::span<T> out) const
                {
                    return self->fill_diag_leaf_step(std::get<LeafRef>(t).leaf_idx, ctx->x, out, ctx->err);
                }
                [[nodiscard]] T* scratch_slice(std::size_t level_idx, std::size_t n) const
                {
                    const std::size_t slice_offset = level_idx * n;
                    if (ctx->scratch_vec.size() < slice_offset + n)
                    {
                        (void)fail_diag_scratch_too_small(ctx->err);
                        return nullptr;
                    }
                    return ctx->scratch_vec.data() + slice_offset;
                }
                [[nodiscard]] bool fail_empty() const noexcept { return fail_empty_composite(ctx->err); }
            };
            return detail::eval_kernel_diag_tree(root_term, root_out, root_level_idx, Ops{this, &ctx});
        }

        /// @brief コンパイル済み `Term` の自己共分散対角 $k(x_i, x_i)$ を再帰的に評価する。
        /// @param[in] term コンパイル済み AST ノード。
        /// @param[in] x 形状 `(n, d)` の入力点座標行列。
        /// @param[out] out 長さ `n` の出力対角スパン。
        /// @param[in,out] scratch_vec 再帰階層ごとにスライスされる呼び出し側提供のスクラッチベクタ。
        /// @param[in] level_idx `scratch_vec` 内の現在のネスト深さ。
        /// @return 成功時は空の expected、失敗時はワークスペースまたは評価エラー。
        /// @retval GprErrorCode::LengthMismatch `scratch_vec` の長さが `(level_idx + 1) * out.size()` 未満の場合。
        [[nodiscard]] std::expected<void, GprError> eval_fill_diag(
            const Term& term, MatrixRef<T> x, std::span<T> out, std::span<T> scratch_vec, std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const FillDiagCtx ctx{
                .x = x,
                .scratch_vec = scratch_vec,
                .err = err,
            };
            if (!eval_fill_diag_rec(term, out, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief 距離専用評価の前に二乗距離行列と出力先 RFP ビューを検証する。
        /// @param[in] dist 対称な n x n 下三角二乗距離行列。
        /// @param[in] out 次数 n の出力先通常下三角 RFP ビュー。
        /// @return 成功時は空の expected、モード・形状・有限性違反時は GprError。
        [[nodiscard]] bool is_constant_term(const Term& term) const noexcept
        {
            const auto* ref = std::get_if<LeafRef>(&term);
            return ref != nullptr && std::holds_alternative<ConstantKernel>(leaves[ref->leaf_idx]);
        }

        [[nodiscard]] T constant_scale(std::span<const Term> terms) const noexcept
        {
            T scale = T{1};
            for (const auto& child : terms)
            {
                if (const auto* ref = std::get_if<LeafRef>(&child))
                {
                    if (const auto* ck = std::get_if<ConstantKernel>(&leaves[ref->leaf_idx]))
                    {
                        scale *= static_cast<T>(ck->constant());
                    }
                }
            }
            return scale;
        }

        [[nodiscard]] std::expected<void, GprError> validate_rfp_dist_call(MatrixRef<T> dist, RfpRef<T> out) const
        {
            if (coord_mode == CoordMode::Points || coord_mode == CoordMode::Mixed)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "coordinate-dependent kernel cannot be evaluated from squared distances"
                    )
                );
            }
            if (dist.rows() == 0U || dist.cols() == 0U || out.is_empty() || out.data() == nullptr)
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
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            const std::size_t n = dist.rows();
            for (std::size_t col = 0U; col < n; ++col)
            {
                if (!detail::all_finite_slice(&dist(col, col), n - col))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        /// @brief 要素走査を行わずに、座標行列形状・RFP 出力次数・ARD 次元を検証する。
        /// @param[in] x 列優先の n x d 座標行列。
        /// @param[in] out 次数 n の出力先通常下三角 RFP ビュー。
        /// @return 成功時は空の expected、空・次数・ARD 次元不一致時は GprError。
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points_shape(MatrixRef<T> x, RfpRef<T> out) const
        {
            if (x.rows() == 0U || x.cols() == 0U || out.is_empty() || out.data() == nullptr)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (out.order() != x.rows())
            {
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            return validate_ard_dims(x.cols());
        }

        /// @brief RFP 呼び出し向けに座標行列形状・ARD 次元・要素ごとの有限性を検証する。
        /// @param[in] x 列優先の n x d 座標行列。
        /// @param[in] out 次数 n の出力先通常下三角 RFP ビュー。
        /// @return 成功時は空の expected、形状または有限性違反時は GprError。
        [[nodiscard]] std::expected<void, GprError> validate_rfp_points_call(MatrixRef<T> x, RfpRef<T> out) const
        {
            if (auto shape = validate_rfp_points_shape(x, out); !shape.has_value())
            {
                return shape;
            }
            return require_matrix_finite_simd(x);
        }

        /// @brief ネスト RFP バッファプールが行列次数 `order` に対して `level_idx` をカバーするか検査する。
        /// @param[in] nested 検証対象のネストバッファプール。
        /// @param[in] level_idx 必要なネストスロットインデックス。
        /// @param[in] order 行列次数 `n`。
        /// @param[out] err 容量不足時に設定されるエラースロット。
        /// @return 容量が十分なら true、`err` 設定後は false。
        [[nodiscard]] bool ensure_rfp_nested_ok(
            NestedBuffers<T>& nested, std::size_t level_idx, std::size_t order, std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.rfp_depth() <= level_idx || nested.rfp_stride() < rfp_size(order))
            {
                return fail_workspace_too_small(err);
            }
            return true;
        }

        /// @brief 再帰 RFP カーネル評価呼び出し間で渡されるコンテキストバンドル。
        /// @tparam LeafEval 単一のリーフを RFP 出力ビューへ評価する呼び出し可能オブジェクト。
        template <typename LeafEval> struct RfpEvalCtx
        {
            /// @brief 事前確保済みのネストバッファプール。
            NestedBuffers<T>& nested;
            /// @brief 最初の失敗を捕捉する共有オプショナルエラースロット。
            std::optional<GprError>& err;
            /// @brief LeafRef ノードに対して呼び出されるリーフ評価コールバック。
            const LeafEval& eval_leaf;
        };

        /// @brief カーネル項木を通常下三角 RFP ストレージへ反復的に評価する。
        /// @details コンパクトなインラインフレームスタック（16 階層超のみヒープストレージへフォールバック）を使用し、
        /// 通常のホットパス（MSVC Debug を含む）でのヒープ確保をゼロに保ちつつ、深い交互カーネル木でも
        /// Debug ビルドの厳しいスレッドスタック上限内に収める。
        /// @tparam LeafEval リーフノードを `out` に評価する呼び出し可能オブジェクト。
        /// @param[in] root_term ルートの AST 項ノード。
        /// @param[out] root_out 通常下三角 RFP 出力先バッファ。
        /// @param[in,out] root_scratch 非エイリアスな一時 RFP バッファ。
        /// @param[in] root_level_idx 初期ネスト再帰深さ。
        /// @param[in] ctx 共有評価コンテキスト。
        /// @return 成功時は true、`ctx.err` が失敗を捕捉した場合は false。
        template <typename LeafEval>
        [[nodiscard]] bool eval_term_rfp_rec(
            const Term& root_term,
            const RfpMut<T>& root_out,
            const RfpMut<T>& root_scratch,
            std::size_t root_level_idx,
            const RfpEvalCtx<LeafEval>& ctx
        ) const
        {
            const std::size_t n = root_out.order();
            struct Ops
            {
                const Impl* self;
                const RfpEvalCtx<LeafEval>& ctx;
                std::size_t n;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return std::holds_alternative<LeafRef>(t); }
                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }
                [[nodiscard]] const std::vector<Term>& children(const Term& t) const noexcept
                {
                    return std::holds_alternative<SumTerm>(t) ? std::get<SumTerm>(t).terms
                                                              : std::get<ProductTerm>(t).terms;
                }
                [[nodiscard]] bool is_constant(const Term& t) const noexcept { return self->is_constant_term(t); }
                [[nodiscard]] T constant_scale(const std::vector<Term>& ts) const noexcept
                {
                    return self->constant_scale(ts);
                }
                [[nodiscard]] bool eval_leaf(const Term& t, RfpMut<T> dst, std::size_t lvl) const
                {
                    return ctx.eval_leaf(std::get<LeafRef>(t).leaf_idx, dst, lvl, ctx.err);
                }
                [[nodiscard]] bool ensure_nested(std::size_t lvl) const
                {
                    return self->ensure_rfp_nested_ok(ctx.nested, lvl, n, ctx.err);
                }
                [[nodiscard]] RfpMut<T> nested_level(std::size_t lvl) const { return ctx.nested.rfp_level(lvl, n); }
                void add_buf(RfpMut<T> dst, RfpMut<T> src) const noexcept { detail::add_rfp(dst, src.as_ref()); }
                void mul_buf(RfpMut<T> dst, RfpMut<T> src) const noexcept { detail::mul_rfp(dst, src.as_ref()); }
                void fill(RfpMut<T> dst, T val) const noexcept { detail::fill_rfp(dst, val); }
                void scale(RfpMut<T> dst, T val) const noexcept { detail::scale_rfp(dst, val); }
                [[nodiscard]] bool fail_empty() const { return fail_empty_composite(ctx.err); }
            };
            return detail::eval_kernel_tree<Term, RfpMut<T>, T>(
                root_term, root_out, root_scratch, root_level_idx, Ops{this, ctx, n}
            );
        }

        /// @brief 二乗距離から 1 つのカーネルリーフを RFP ストレージへ評価する。
        /// @param[in] leaf_idx リーフインデックス。
        /// @param[in] dist n x n 二乗距離行列。
        /// @param[out] out 通常下三角 RFP 出力先ビュー。
        /// @param[in,out] nested カスタムリーフ時に使用される密スクラッチプール。
        /// @param[out] err 共有エラースロット。
        /// @return 成功時は true、`err` に失敗が記録された場合は false。
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_dist_rfp_step(
            std::size_t leaf_idx,
            MatrixRef<T> dist,
            RfpMut<T> out,
            NestedBuffers<T>& /*nested*/,
            std::optional<GprError>& err
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            return capture_expected(detail::leaf_apply_dist_rfp(kl, dist, out), err);
        }

        /// @brief 座標カーネルリーフ 1 つを RFP ストレージへ評価し、必要に応じ ARD $s^2$ を捕捉する。
        /// @param[in] leaf_idx リーフインデックス。
        /// @param[in] x 列優先の n x d 座標行列。
        /// @param[out] out 通常下三角 RFP 出力先ビュー。
        /// @param[in,out] nested カスタムリーフ用に使用される密ネストバッファプール。
        /// @param[in] cache 任意の事前計算済み距離・ARD キャッシュ。
        /// @return 成功時は空の expected、失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> eval_leaf_at_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            RfpMut<T> out,
            NestedBuffers<T>& /*nested*/,
            const DistanceCache<T>* cache = nullptr
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (cache != nullptr && cache->has_dist() && leaf_reads_distances(kl))
            {
                const MatrixRef<T> dv = cache->dist_view();
                return detail::leaf_apply_dist_rfp(kl, dv, out);
            }
            if (leaf_needs_ard(kl) && cache != nullptr && cache->has_ard())
            {
                return detail::leaf_apply_ard_packed_rfp(kl, cached_ls[leaf_idx], cache->ard_packed(), x.rows(), out);
            }
            return detail::leaf_apply_points_rfp(kl, x, out, cached_ls[leaf_idx]);
        }

        /// @brief RFP モードで座標リーフ 1 つを評価し、エラーがあれば `err` に捕捉する。
        /// @param[in] leaf_idx リーフインデックス。
        /// @param[in] x 座標行列。
        /// @param[out] out 通常下三角 RFP 出力先ビュー。
        /// @param[in,out] nested 密ネストスクラッチプール。
        /// @param[in] cache 任意の事前計算済み距離・ARD キャッシュ。
        /// @param[out] err エラースロット。
        /// @return 成功時は true、エラー時は false。
        [[nodiscard]] CXXGPR_NOINLINE bool eval_leaf_points_rfp_step(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            const DistanceCache<T>* cache,
            std::optional<GprError>& err
        ) const
        {
            return capture_expected(eval_leaf_at_rfp(leaf_idx, x, out, nested, cache), err);
        }

        /// @brief 座標カーネル AST 項を RFP ストレージへ再帰的に評価する。
        /// @param[in] term AST 項ノード。
        /// @param[in] x 座標行列。
        /// @param[out] out 通常下三角 RFP 出力先ビュー。
        /// @param[in,out] scratch 非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested ネストバッファプール。
        /// @param[in] level_idx 再帰深さインデックス。
        /// @param[in] cache 任意の事前計算済み距離・ARD キャッシュ。
        /// @param[out] err 共有エラースロット。
        /// @return 成功時は true、`err` に失敗が記録された場合は false。
        [[nodiscard]] bool eval_term_points_rfp_rec(
            const Term& term,
            const MatrixRef<T>& x,
            const RfpMut<T>& out,
            const RfpMut<T>& scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache,
            std::optional<GprError>& err
        ) const
        {
            const auto leaf_eval =
                [this, &x, &nested, cache](
                    std::size_t leaf_idx, const RfpMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_points_rfp_step(leaf_idx, x, dst, nested, cache, e);
            };
            const RfpEvalCtx<decltype(leaf_eval)> ctx{
                .nested = nested,
                .err = err,
                .eval_leaf = leaf_eval,
            };
            return eval_term_rfp_rec(term, out, scratch, level_idx, ctx);
        }

        /// @brief 二乗距離カーネル AST 項を RFP ストレージへ評価する。
        /// @param[in] term ルート AST 項。
        /// @param[in] dist 二乗距離行列。
        /// @param[out] out 通常下三角 RFP 出力先ビュー。
        /// @param[in,out] scratch 非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested ネストバッファプール。
        /// @return 成功時は空の expected、失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> eval_term_dist_rfp(
            const Term& term, MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const
        {
            std::optional<GprError> err;
            const auto leaf_eval =
                [this, &dist, &nested](
                    std::size_t leaf_idx, const RfpMut<T>& dst, std::size_t /*depth*/, std::optional<GprError>& e
                )
            {
                return eval_leaf_dist_rfp_step(leaf_idx, dist, dst, nested, e);
            };
            const RfpEvalCtx<decltype(leaf_eval)> ctx{.nested = nested, .err = err, .eval_leaf = leaf_eval};
            if (!eval_term_rfp_rec(term, out, scratch, 0U, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief 座標カーネル AST 項を RFP ストレージへ評価する。
        /// @param[in] term ルート AST 項。
        /// @param[in] x 座標行列。
        /// @param[out] out 通常下三角 RFP 出力先ビュー。
        /// @param[in,out] scratch 非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested ネストバッファプール。
        /// @param[in] level_idx 初期ネスト階層インデックス。
        /// @param[in] cache 任意の事前計算済み距離・ARD キャッシュ。
        /// @return 成功時は空の expected、失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> eval_term_points_rfp(
            const Term& term,
            MatrixRef<T> x,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            const DistanceCache<T>* cache = nullptr
        ) const
        {
            std::optional<GprError> err;
            if (!eval_term_points_rfp_rec(
                    term, x, out, scratch, nested, level_idx, cache, err
                ))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief 座標リーフ 1 つを RFP ストレージへ評価し、有効時は ARD $s^2$ をインクリメンタルに更新する。
        /// @param[in] leaf_idx リーフインデックス。
        /// @param[in] x 座標行列。
        /// @param[in] cache 任意の事前計算済み距離・ARD キャッシュ。
        /// @param[out] out 通常下三角 RFP 出力先ビュー。
        /// @param[in,out] nested 密ネストバッファプール。
        /// @param[in,out] ard_s2_cache 呼び出し側所有の RFP 順 ARD $s^2$ バッファ。
        /// @param[in,out] prev_ls `ard_s2_cache` と一致するベースライン長さスケール。
        /// @param[in,out] s2_valid `ard_s2_cache` が `prev_ls` と一致している間 true。
        /// @param[in,out] inc_steps 適用された連続インクリメンタル差分更新回数。
        /// @param[in] commit_s2 受理済みベースライン更新を `ard_s2_cache` にコミットする場合 true。
        /// @return 成功時は空の expected、失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> eval_leaf_ard_incremental_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2
        ) const
        {
            const KernelLeaf& kl = leaves[leaf_idx];
            if (leaf_needs_ard(kl))
            {
                const std::span<const T> ard_packed =
                    (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
                return detail::leaf_apply_ard_incremental_rfp(
                    kl, cached_ls[leaf_idx], x, ard_packed, x.rows(), out, ard_s2_cache, prev_ls, s2_valid,
                    inc_steps, commit_s2
                );
            }
            return eval_leaf_at_rfp(leaf_idx, x, out, nested, cache);
        }

        /// @brief 事前計算済みリーフ別 RFP グラム行列を結合する際に渡されるコンテキスト。
        struct CombineRfpCtx
        {
            /// @brief 不変のリーフ別 RFP グラムビュースパン。
            std::span<const RfpRef<T>> leaf_grams;
            /// @brief 事前確保済みのネスト RFP バッファプール。
            NestedBuffers<T>& nested;
            /// @brief 最初の合成結合失敗を捕捉するエラースロット。
            std::optional<GprError>& err;
        };

        /// @brief 和・積 AST ノードに従い、事前計算済みリーフ RFP グラム行列を反復的に結合する。
        /// @param[in] root_term 結合対象のルート AST ノード。
        /// @param[out] root_out 通常下三角 RFP 出力先ビュー。
        /// @param[in] root_level_idx 初期ネスト再帰深さ。
        /// @param[in] ctx 結合コンテキスト。
        /// @return 成功時は true、`ctx.err` にエラーが記録された場合は false。
        [[nodiscard]] bool eval_combine_rfp_rec(
            const Term& root_term, const RfpMut<T>& root_out, std::size_t root_level_idx, const CombineRfpCtx& ctx
        ) const
        {
            struct CombineFrame
            {
                const Term* term{nullptr};
                T* out_data{nullptr};
                T* pending_rhs{nullptr};
                std::size_t level_idx{0U};
                std::size_t child_idx{0U};
                bool is_sum{false};
            };

            const std::size_t n = root_out.order();
            constexpr std::size_t k_inline_depth = 16U;
            std::array<CombineFrame, k_inline_depth> inline_frames{};
            std::optional<std::vector<CombineFrame>> overflow_frames;
            std::size_t depth = 0U;

            auto push_frame = [&](const CombineFrame& frame)
            {
                if (depth < k_inline_depth)
                {
                    inline_frames[depth] = frame;
                }
                else
                {
                    if (!overflow_frames.has_value())
                    {
                        overflow_frames.emplace();
                    }
                    overflow_frames->push_back(frame);
                }
                ++depth;
            };
            auto top_frame = [&]() noexcept -> CombineFrame&
            {
                return (depth <= k_inline_depth) ? inline_frames[depth - 1U] : overflow_frames->back();
            };
            auto pop_frame = [&]() noexcept
            {
                if (depth > k_inline_depth)
                {
                    overflow_frames->pop_back();
                }
                --depth;
            };

            const Term* cur_term = &root_term;
            T* cur_out = root_out.data();
            std::size_t cur_level = root_level_idx;

            for (;;)
            {
                bool has_completed = false;
                if (const auto* leaf = std::get_if<LeafRef>(cur_term))
                {
                    detail::copy_rfp(RfpMut<T>(cur_out, n), ctx.leaf_grams[leaf->leaf_idx]);
                    has_completed = true;
                }
                else
                {
                    const bool is_sum = std::holds_alternative<SumTerm>(*cur_term);
                    const auto& terms =
                        is_sum ? std::get<SumTerm>(*cur_term).terms : std::get<ProductTerm>(*cur_term).terms;
                    if (terms.empty())
                    {
                        return fail_empty_composite(ctx.err);
                    }
                    CombineFrame frame{};
                    frame.term = cur_term;
                    frame.out_data = cur_out;
                    frame.level_idx = cur_level;
                    frame.child_idx = 1U;
                    frame.is_sum = is_sum;
                    push_frame(frame);
                    cur_term = &terms[0];
                    continue;
                }

                while (has_completed)
                {
                    if (depth == 0U)
                    {
                        return true;
                    }
                    CombineFrame& top = top_frame();
                    const RfpMut<T> out_rfp(top.out_data, n);
                    if (top.pending_rhs != nullptr)
                    {
                        if (top.is_sum)
                        {
                            detail::add_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        else
                        {
                            detail::mul_rfp(out_rfp, RfpRef<T>(top.pending_rhs, n));
                        }
                        top.pending_rhs = nullptr;
                    }
                    const auto& terms =
                        top.is_sum ? std::get<SumTerm>(*top.term).terms : std::get<ProductTerm>(*top.term).terms;
                    while (top.child_idx < terms.size())
                    {
                        const Term& child = terms[top.child_idx++];
                        if (const auto* leaf = std::get_if<LeafRef>(&child))
                        {
                            if (top.is_sum)
                            {
                                detail::add_rfp(out_rfp, ctx.leaf_grams[leaf->leaf_idx]);
                            }
                            else
                            {
                                detail::mul_rfp(out_rfp, ctx.leaf_grams[leaf->leaf_idx]);
                            }
                            continue;
                        }
                        if (!ensure_rfp_nested_ok(ctx.nested, top.level_idx, n, ctx.err))
                        {
                            return false;
                        }
                        const auto buf = ctx.nested.rfp_level(top.level_idx, n);
                        top.pending_rhs = buf.data();
                        cur_term = &child;
                        cur_out = buf.data();
                        cur_level = top.level_idx + 1U;
                        has_completed = false;
                        break;
                    }
                    if (has_completed)
                    {
                        pop_frame();
                    }
                }
            }
        }


    };

    // --- CompiledKernel<T> 公開メソッド ---

    /// @brief 非公開の `Impl` 状態からコンパイル済みカーネルを構築する。
    /// @details `CompiledKernel::from_spec` から呼び出される内部コンストラクタ。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] impl コンパイル済み AST 状態への所有ポインタ。
    template <KernelScalarConcept T>
    CompiledKernel<T>::CompiledKernel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief `CompiledKernel<T>` をムーブ構築する。
    /// @details リーフや束縛をコピーせず、内部 `Impl` ポインタの所有権を移譲する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other ムーブ元のコンパイル済みカーネル。
    template <KernelScalarConcept T> CompiledKernel<T>::CompiledKernel(CompiledKernel&& other) noexcept = default;

    /// @brief `CompiledKernel<T>` をムーブ代入する。
    /// @details リーフや束縛をコピーせず、内部 `Impl` ポインタの所有権を移譲する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other ムーブ元のコンパイル済みカーネル。
    /// @return `*this` への参照。
    template <KernelScalarConcept T>
    CompiledKernel<T>& CompiledKernel<T>::operator=(CompiledKernel&& other) noexcept = default;

    /// @brief `CompiledKernel<T>` とその非公開 `Impl` を破棄する。
    /// @details `CompiledKernel<T>::Impl` が完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    template <KernelScalarConcept T> CompiledKernel<T>::~CompiledKernel() = default;

    /// @brief 独立したミュータブルなリーフ状態を持つ `CompiledKernel<T>` をコピー構築する。
    /// @details コンパイル済み `Impl` の AST・リーフ・束縛・キャッシュ済み長さスケールをディープコピーする。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other 複製元のコンパイル済みカーネルインスタンス。
    template <KernelScalarConcept T>
    CompiledKernel<T>::CompiledKernel(const CompiledKernel& other) : impl_(std::make_unique<Impl>(*other.impl_))
    {
    }

    /// @brief 独立したミュータブルなリーフ状態を持つ `CompiledKernel<T>` をコピー代入する。
    /// @details 自己代入をガードしつつ、`other` の `Impl` 状態をディープコピーする。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other 複製元のコンパイル済みカーネルインスタンス。
    /// @return `*this` への参照。
    template <KernelScalarConcept T> CompiledKernel<T>& CompiledKernel<T>::operator=(const CompiledKernel& other)
    {
        if (this != &other)
        {
            impl_ = std::make_unique<Impl>(*other.impl_);
        }
        return *this;
    }

    /// @brief `KernelSpec` 式木を平坦化された `CompiledKernel<T>` へコンパイルする。
    /// @details 結合則に基づく和・積を平坦化し、`CoordMode`、`reads_distances`、`needs_ard_sq_diff`、
    /// `nested_depth` を導出し、
    /// キャッシュ済み ARD 長さスケールベクタを充填する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] spec 宣言層のカーネル式木。
    /// @return コンパイル済み実行層カーネルインスタンス。
    template <KernelScalarConcept T> CompiledKernel<T> CompiledKernel<T>::from_spec(const KernelSpec& spec)
    {
        auto impl = std::make_unique<Impl>();
        std::size_t next_param_idx = 0;
        impl->root = Impl::compile_node(spec, impl->leaves, impl->bindings, next_param_idx);
        // 全コンパイル済みリーフにわたって木全体の座標モードとキャッシュ互換フラグを推論する。
        CoordMode mode = CoordMode::Either;
        bool reads_dist = false;
        bool needs_ard = false;
        for (const auto& leaf : impl->leaves)
        {
            mode = combine_coord_mode(mode, detail::leaf_coord_mode(leaf));
            if (leaf_reads_distances(leaf))
            {
                reads_dist = true;
            }
            if (leaf_needs_ard(leaf))
            {
                needs_ard = true;
            }
        }
        impl->coord_mode = mode;
        impl->reads_dist = reads_dist;
        impl->needs_ard = needs_ard;
        impl->nested_depth = Impl::compute_nested_depth(impl->root);
        impl->refresh_cached_ls();
        impl->leaf_dims.assign(impl->leaves.size(), 0U);
        impl->leaf_ard_slots.assign(impl->leaves.size(), Impl::k_no_ard_slot);
        std::size_t next_ard_slot = 0U;
        for (std::size_t i = 0U; i < impl->leaves.size(); ++i)
        {
            if (leaf_needs_ard(impl->leaves[i]))
            {
                impl->leaf_dims[i] = impl->cached_ls[i].size();
                impl->leaf_ard_slots[i] = next_ard_slot++;
            }
        }
        impl->ard_leaf_count = next_ard_slot;
        return CompiledKernel<T>(std::move(impl));
    }



    /// @brief コンパイル済みカーネル内の対数空間ハイパーパラメータ総数を返す。
    /// @details `parameter_bindings().size()` と等しい。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return ハイパーパラメータ総数。
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::num_params() const noexcept
    {
        return impl_->bindings.size();
    }

    /// @brief 深さ優先・左から右の順序でのコンパイル済みカーネルリーフ数を返す。
    /// @details 平坦化 AST 内の全リーフ出現数を数える。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return リーフノード数。
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::num_leaves() const noexcept
    {
        return impl_->leaves.size();
    }

    /// @brief コンパイル済みカーネル木が要求する入力座標モードを返す。
    /// @details 全リーフカーネルの結合要件（`Dist`、`Points`、`Either`、または `Mixed`）を反映する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 結合済み `CoordMode`。
    template <KernelScalarConcept T> CoordMode CompiledKernel<T>::coord_mode() const noexcept
    {
        return impl_->coord_mode;
    }

    /// @brief 木の評価に必要な `NestedBuffers<T>` の最小階層数を返す。
    /// @details 事前にワークスペースを確保する呼び出し側は、この深さを用いてホットパスでの確保ゼロを保証する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 必要なネストバッファ階層数。
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::nested_depth() const noexcept
    {
        return impl_->nested_depth;
    }

    /// @brief 木内のいずれかのリーフがスカラー二乗距離キャッシュを利用できる場合 true を返す。
    /// @details `DistanceCache` 構築時に未使用のスカラー距離バッファ確保を省略するために使用する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 少なくとも 1 つのリーフがスカラー二乗距離を読み取る場合は true。
    template <KernelScalarConcept T> bool CompiledKernel<T>::reads_distances() const noexcept
    {
        return impl_->reads_dist;
    }

    /// @brief 木内のいずれかのリーフがパックド ARD 二乗差キャッシュを利用できる場合 true を返す。
    /// @details `DistanceCache` 構築時に未使用の ARD パックバッファ確保を省略するために使用する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 少なくとも 1 つのリーフがパックド ARD 二乗差を読み取る場合は true。
    template <KernelScalarConcept T> bool CompiledKernel<T>::needs_ard_sq_diff() const noexcept
    {
        return impl_->needs_ard;
    }

    /// @brief コンパイル済み木内の ARD カーネルリーフ数を返す。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return ARD リーフ数。
    template <KernelScalarConcept T> std::size_t CompiledKernel<T>::ard_leaf_count() const noexcept
    {
        return impl_->ard_leaf_count;
    }

    /// @brief 深さ優先のリーフ順で各リーフの ARD 次元数を返す（非 ARD リーフは `0`）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return 長さ `num_leaves()` の不変スパン。
    template <KernelScalarConcept T> std::span<const std::size_t> CompiledKernel<T>::ard_dims_per_leaf() const noexcept
    {
        return impl_->leaf_dims;
    }

    /// @brief このコンパイル済みカーネルと行列形状 `(rows, cols)` に合わせた `NestedBuffers<T>` ワークスペースを確保する。
    /// @details `nested_depth()` 個の連続行列を事前確保する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] rows 行列の行容量。
    /// @param[in] cols 行列の列容量。
    /// @return 事前サイズ確保済みの `NestedBuffers<T>` インスタンス。
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledKernel<T>::make_nested_buffers(std::size_t rows, std::size_t cols) const
    {
        return NestedBuffers<T>(impl_->nested_depth, rows, cols);
    }


    /// @brief 対称評価用のパックド RFP ネストバッファを確保する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] order 行列次数 `n`。
    /// @return RFP 評価向けに構成・事前確保された `NestedBuffers<T>`。
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledKernel<T>::make_rfp_nested_buffers(std::size_t order) const
    {
        NestedBuffers<T> nested;
        nested.resize_rfp(impl_->nested_depth, order);
        return nested;
    }

    /// @brief 平坦化されたすべての対数空間ハイパーパラメータを `out` に書き込む。
    /// @details 深さ優先・左から右の順序で `leaves` 全体のパラメータスライスを収集する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の expected、失敗時は長さ不一致エラー。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_get_params(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief 対数空間の `params` から全リーフハイパーパラメータをアトミックに更新する。
    /// @details まず `leaves` のステージングコピーを検証・更新し、すべてのリーフがパラメータスライスを受理した
    /// 場合のみ `impl_->leaves` をコミットして `cached_ls` を更新する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] params 長さ `num_params()` の対数空間ハイパーパラメータスパン。
    /// @return 成功時は空の expected、失敗時は状態を変更せず長さまたは境界エラー。
    /// @retval GprErrorCode::LengthMismatch `params.size() != num_params()` の場合。
    /// @retval GprErrorCode::InvalidHyperparameter いずれかの値が対応する開パラメータ区間に違反する場合。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::set_params(std::span<const double> params)
    {
        if (auto res = detail::set_leaves_params_atomic(impl_->leaves, params, impl_->bindings.size());
            !res.has_value())
        {
            return res;
        }
        impl_->refresh_cached_ls();
        return {};
    }

    /// @brief 束縛されたすべてのパラメータに対する開ハイパーパラメータ区間を `out` に書き込む。
    /// @details 深さ優先・左から右の順序で `leaves` を走査する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の expected、失敗時は長さ不一致エラー。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        std::size_t offset = 0;
        for (const auto& leaf : impl_->leaves)
        {
            const std::size_t count = detail::leaf_num_params(leaf);
            if (auto res = detail::leaf_bounds_into(leaf, out.subspan(offset, count)); !res.has_value())
            {
                return res;
            }
            offset += count;
        }
        return {};
    }

    /// @brief このコンパイル済みカーネルの平坦化されたパラメータ対リーフ束縛一覧を返す。
    /// @details エントリはグローバルインデックス `[0, num_params())` の連番順に並ぶ。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @return パラメータ束縛ベクタへの const 参照。
    template <KernelScalarConcept T>
    const std::vector<ParameterBinding>& CompiledKernel<T>::parameter_bindings() const noexcept
    {
        return impl_->bindings;
    }

    /// @brief 呼び出し側バッファを用いて二乗距離から矩形クロス共分散行列を評価する。
    /// @details スクラッチの非エイリアス検査、距離の互換性・有限性検証を行い、`root` を評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] dist 形状 `(n1, n2)` の入力矩形二乗距離行列。
    /// @param[out] out 形状 `(n1, n2)` の出力先クロス共分散行列。
    /// @param[in,out] scratch 形状 `(n1, n2)` の非エイリアスなスクラッチ行列。
    /// @param[in,out] nested 事前確保済みネストバッファプール。
    /// @return 成功時は空の expected、失敗時は検証・ワークスペース・評価エラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross(
        MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_dist_call(dist, out.as_ref()); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_cross_dist(impl_->root, dist, out, scratch, nested, 0);
    }

    /// @brief 一時ネストバッファを用いて二乗距離から矩形クロス共分散行列を評価する。
    /// @details `make_nested_buffers(out.rows(), out.cols())` を確保する利便オーバーロード。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] dist 入力矩形二乗距離行列。
    /// @param[out] out 出力先クロス共分散行列ビュー。
    /// @param[in,out] scratch `out` と同形状の非エイリアスなスクラッチ行列。
    /// @return 成功時は空の expected、失敗時は検証または評価エラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross(
        MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross(dist, out, scratch, nested);
    }

    /// @brief 点行列 `x1` と `x2` から矩形クロス共分散行列を評価する。
    /// @details 呼び出し側提供の `scratch` と `nested` バッファを用い、ヒープ確保なしで実行する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x1 形状 `(n1, d)` の第 1 点行列。
    /// @param[in] x2 形状 `(n2, d)` の第 2 点行列。
    /// @param[out] out 形状 `(n1, n2)` の出力先クロス共分散行列。
    /// @param[in,out] scratch 形状 `(n1, n2)` の非エイリアスなスクラッチ行列。
    /// @param[in,out] nested 事前確保済みネストバッファプール。
    /// @return 成功時は空の expected、失敗時は検証・ワークスペース・評価エラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross_points(
        MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch, "scratch"); !sc.has_value())
        {
            return sc;
        }
        if (auto v = impl_->validate_cross_points_call(x1, x2, out.as_ref()); !v.has_value())
        {
            return v;
        }
        return impl_->eval_term_cross_points(impl_->root, x1, x2, out, scratch, nested, 0);
    }

    /// @brief 一時ネストバッファを用いて点行列から矩形クロス共分散行列を評価する。
    /// @details `make_nested_buffers(out.rows(), out.cols())` を確保する利便オーバーロード。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x1 形状 `(n1, d)` の第 1 点行列。
    /// @param[in] x2 形状 `(n2, d)` の第 2 点行列。
    /// @param[out] out 形状 `(n1, n2)` の出力先クロス共分散行列。
    /// @param[in,out] scratch 形状 `(n1, n2)` の非エイリアスなスクラッチ行列。
    /// @return 成功時は空の expected、失敗時は検証または評価エラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cross_points(
        MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross_points(x1, x2, out, scratch, nested);
    }

    /// @brief 呼び出し側提供のスクラッチを用いてクエリ点 `x` の対角成分 $k(x_i, x_i)$ を計算する。
    /// @details 空入力・出力スパン長・ARD 特徴数・スクラッチ長 `(nested_depth + 1) * n`・座標有限性を検証した後、
    /// ヒープ確保なしで `eval_fill_diag` を実行する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x 形状 `(n, d)` の入力点行列。
    /// @param[out] out 長さ `n` の出力対角スパン。
    /// @param[in,out] scratch 長さ `(nested_depth() + 1) * n` 以上のスクラッチベクタスパン。
    /// @return 成功時は空の expected、失敗時は検証・長さ・評価エラー。
    /// @retval GprErrorCode::EmptyInput `x` の行数または列数が 0 の場合。
    /// @retval GprErrorCode::LengthMismatch `out` または `scratch` のサイズが不正な場合。
    /// @retval GprErrorCode::DimensionMismatch `x.cols()` が ARD リーフの次元と一致しない場合。
    /// @retval GprErrorCode::NonFiniteInput `x` のいずれかの要素が非有限の場合。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::fill_diag(
        MatrixRef<T> x, std::span<T> out, std::span<T> scratch
    ) const
    {
        // 決定的な入力検査順を強制する：空チェック -> out 長 -> ARD 次元 -> scratch サイズ -> 有限性。
        if (x.rows() == 0 || x.cols() == 0)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto cnt = require_count(out.size(), x.rows(), "out"); !cnt.has_value())
        {
            return cnt;
        }
        if (auto ard = impl_->validate_ard_dims(x.cols()); !ard.has_value())
        {
            return ard;
        }
        const std::size_t min_scratch = (impl_->nested_depth + 1U) * out.size();
        if (scratch.size() < min_scratch)
        {
            return std::unexpected(GprError::length_mismatch("diagonal evaluation scratch buffer is too small"));
        }
        if (auto fin = require_matrix_finite_simd(x); !fin.has_value())
        {
            return fin;
        }
        return impl_->eval_fill_diag(impl_->root, x, out, scratch, 0);
    }

    /// @brief 一時スクラッチバッファを用いてクエリ点 `x` の対角成分 $k(x_i, x_i)$ を計算する。
    /// @details `(nested_depth() + 1) * out.size()` 要素を確保し、ゼロアロケーション版 `fill_diag` に転送する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x 形状 `(n, d)` の入力点行列。
    /// @param[out] out 長さ `n` の出力対角スパン。
    /// @return 成功時は空の expected、失敗時は検証または評価エラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::fill_diag(MatrixRef<T> x, std::span<T> out) const
    {
        const std::size_t min_scratch = (impl_->nested_depth + 1U) * out.size();
        std::vector<T> scratch_vec(min_scratch);
        return fill_diag(x, out, scratch_vec);
    }

    /// @brief 平坦化されたグローバルパラメータ `param_idx` を所有するコンパイル済みリーフインデックスを返す。
    /// @details インクリメンタルリーフキャッシュ評価器で、変更されたパラメータインデックスからダーティリーフを特定するために用いる。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] param_idx グローバルハイパーパラメータインデックス。
    /// @return `[0, num_leaves())` 内の 0 始まりリーフインデックス、または `GprErrorCode::IndexOutOfRange`。
    /// @retval GprErrorCode::IndexOutOfRange `param_idx >= num_params()` の場合。
    template <KernelScalarConcept T>
    std::expected<std::size_t, GprError> CompiledKernel<T>::leaf_index_for_param(std::size_t param_idx) const
    {
        if (param_idx >= impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return impl_->bindings[param_idx].leaf_id;
    }

    /// @brief 距離ベースのカーネル行列を通常下三角 RFP ストレージへ直接評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] dist 対称な n x n 下三角二乗距離行列。
    /// @param[out] out 次数 n の通常下三角 RFP 出力先行列。
    /// @param[in,out] scratch 次数 n の非エイリアスな RFP スクラッチビュー。
    /// @param[in,out] nested 再利用可能ネストワークスペースプール。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(
        MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_dist_call(dist, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        return impl_->eval_term_dist_rfp(impl_->root, dist, out, scratch, nested);
    }

    /// @brief ローカルネストバッファを用いて距離ベースカーネル行列を RFP ストレージへ直接評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] dist 対称な n x n 下三角二乗距離行列。
    /// @param[out] out 次数 n の通常下三角 RFP 出力先行列。
    /// @param[in,out] scratch 次数 n の非エイリアスな RFP スクラッチビュー。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply(MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply(dist, out, scratch, nested);
    }

    /// @brief 座標カーネル行列を通常下三角 RFP ストレージへ直接評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x 列優先の n x d 訓練座標行列。
    /// @param[out] out 次数 n の通常下三角 RFP 出力先行列。
    /// @param[in,out] scratch 次数 n の非エイリアスな RFP スクラッチビュー。
    /// @param[in,out] nested 再利用可能ネストワークスペースプール。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        return impl_->eval_term_points_rfp(impl_->root, x, out, scratch, nested, 0);
    }

    /// @brief ローカルネストバッファを用いて座標カーネル行列を RFP ストレージへ直接評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x 列優先の n x d 訓練座標行列。
    /// @param[out] out 次数 n の通常下三角 RFP 出力先行列。
    /// @param[in,out] scratch 次数 n の非エイリアスな RFP スクラッチビュー。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_points(
        MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply_points(x, out, scratch, nested);
    }

    /// @brief DistanceCache を再利用して座標カーネル行列を通常下三角 RFP ストレージへ直接評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x 列優先の n x d 訓練座標行列。
    /// @param[in] cache 事前計算済みの距離および ARD 二乗差キャッシュ。
    /// @param[out] out 次数 n の通常下三角 RFP 出力先行列。
    /// @param[in,out] scratch 次数 n の非エイリアスな RFP スクラッチビュー。
    /// @param[in,out] nested 再利用可能ネストワークスペースプール。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (auto v = impl_->validate_rfp_points_call(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto cs = impl_->validate_cache_shape(x, cache); !cs.has_value())
        {
            return cs;
        }
        return impl_->eval_term_points_rfp(impl_->root, x, out, scratch, nested, 0, &cache);
    }

    /// @brief DistanceCache とローカルネストバッファを用いて座標カーネル行列を RFP ストレージへ評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] x 列優先の n x d 訓練座標行列。
    /// @param[in] cache 事前計算済みの距離および ARD 二乗差キャッシュ。
    /// @param[out] out 次数 n の通常下三角 RFP 出力先行列。
    /// @param[in,out] scratch 次数 n の非エイリアスな RFP スクラッチビュー。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_cached(
        MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply_cached(x, cache, out, scratch, nested);
    }

    /// @brief 単一リーフを RFP ストレージへ評価する（有効時はインクリメンタル ARD 差分更新を使用）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] leaf_idx リーフインデックス。
    /// @param[in] x 列優先の n x d 座標行列。
    /// @param[in] cache 任意の事前計算済み距離・ARD キャッシュ。
    /// @param[out] out 通常下三角 RFP 出力先ビュー。
    /// @param[in,out] nested 再利用可能ネストワークスペースプール。
    /// @param[in,out] ard_s2_cache 呼び出し側所有の RFP 順 ARD $s^2$ バッファ。
    /// @param[in,out] prev_ls `ard_s2_cache` と一致するベースライン長さスケール。
    /// @param[in,out] s2_valid `ard_s2_cache` が `prev_ls` と一致している間 true。
    /// @param[in,out] inc_steps 適用された連続インクリメンタル差分更新回数。
    /// @param[in] commit_s2 更新を `ard_s2_cache` と `prev_ls` にコミットする場合 true。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::apply_leaf_incremental(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto v = impl_->validate_rfp_points_shape(x, out.as_ref()); !v.has_value())
        {
            return v;
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        return impl_->eval_leaf_ard_incremental_rfp(
            leaf_idx, x, cache, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief `leaf_idx` の受理済み長さスケールをその RFP 順 `ard_s2_cache` ベースラインにコミットする。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] leaf_idx リーフインデックス。
    /// @param[in] x 列優先の n x d 座標行列。
    /// @param[in] cache 任意の事前計算済み距離・ARD キャッシュ。
    /// @param[in,out] ard_s2_cache 呼び出し側所有の RFP 順 ARD $s^2$ バッファ。
    /// @param[in,out] prev_ls コミット時に更新されるベースライン長さスケール。
    /// @param[in,out] s2_valid ベースラインキャッシュが有効な場合に true に設定する。
    /// @param[in,out] inc_steps コミット時にインクリメンタル差分カウンタをリセットする。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::commit_leaf_ard_s2_rfp(
        std::size_t leaf_idx,
        MatrixRef<T> x,
        const DistanceCache<T>* cache,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    ) const
    {
        if (leaf_idx >= impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (x.is_empty() || x.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (cache != nullptr)
        {
            if (auto cs = impl_->validate_cache_shape(x, *cache); !cs.has_value())
            {
                return cs;
            }
        }
        const KernelLeaf& kl = impl_->leaves[leaf_idx];
        if (!leaf_needs_ard(kl))
        {
            return {};
        }
        const std::span<const T> ard_packed =
            (cache != nullptr && cache->has_ard()) ? cache->ard_packed() : std::span<const T>{};
        return detail::leaf_commit_ard_s2_rfp(
            kl, impl_->cached_ls[leaf_idx], x, ard_packed, x.rows(), ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief 事前計算済みのリーフ別 RFP ビューを結合して合成 RFP グラム行列を再構築する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] leaf_grams カーネルリーフに対応する不変のリーフ別 RFP グラムビュースパン。
    /// @param[out] out 通常下三角 RFP 出力先ビュー。
    /// @param[in,out] scratch 非エイリアスな RFP スクラッチビュー。
    /// @param[in,out] nested ネスト RFP バッファプール。
    /// @return 成功時は空の expected、失敗時は GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledKernel<T>::combine_from_leaf_grams(
        std::span<const RfpRef<T>> leaf_grams, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
    ) const
    {
        if (out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (leaf_grams.size() != impl_->leaves.size())
        {
            return std::unexpected(GprError::length_mismatch("leaf Gram count does not match compiled kernel leaves"));
        }
        for (const auto& gram : leaf_grams)
        {
            if (gram.order() != out.order() || gram.data() == nullptr)
            {
                return std::unexpected(GprError::length_mismatch("leaf Gram matrix order mismatch"));
            }
        }
        std::optional<GprError> err;
        const typename Impl::CombineRfpCtx ctx{
            .leaf_grams = leaf_grams,
            .nested = nested,
            .err = err,
        };
        if (!impl_->eval_combine_rfp_rec(impl_->root, out, 0U, ctx))
        {
            return std::unexpected(
                err.has_value() ? std::move(*err) : GprError::unsupported_kernel_operation("kernel evaluation failed")
            );
        }
        return {};
    }

    template class NestedBuffers<double>;
    template class NestedBuffers<float>;
    template class CompiledKernel<double>;
    template class CompiledKernel<float>;

}  // namespace cxxgpr
