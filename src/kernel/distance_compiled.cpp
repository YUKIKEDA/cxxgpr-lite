// SPDX-License-Identifier: Apache-2.0
/// @file distance_compiled.cpp
/// @brief CompiledDistanceKernel の実装：コンパイル、RFP/クロス/ブロック評価、および ARD インクリメンタルキャッシュ。

#include "cxxgpr/core/checked.hpp"
#include "cxxgpr/linalg/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "core/finite_simd.hpp"
#include "core/noinline.hpp"
#include "kernel/distance_internal.hpp"
#include "kernel/exp_simd.hpp"
#include "kernel/leaf_eval.hpp"
#include "kernel/rfp_ops.hpp"
#include "kernel/tree_eval.hpp"
#include "linalg/rfp.hpp"

namespace cxxgpr
{
    namespace
    {
        /// @brief `add_into` の型エイリアスまたはスコープ導入宣言。
        using detail::add_into;
        /// @brief `fill_region` の型エイリアスまたはスコープ導入宣言。
        using detail::fill_region;
        /// @brief `mul_into` の型エイリアスまたはスコープ導入宣言。
        using detail::mul_into;
        /// @brief `scale_region` の型エイリアスまたはスコープ導入宣言。
        using detail::scale_region;

        /// @brief 次元ごとの `extra_scale / (ls[k]^2)` ARD 重みのゼロアロケーションビュー。
        /// @details 一般的な次元数（`d <= 256`）ではスタック確保済みの事前計算バッファから読み取り、
        /// 任意の大きい `d` ではオンザフライ評価にフォールバックすることで、全次元数でヒープ確保ゼロを保証する。
        /// @tparam T 格納浮動小数点スカラー型。
        template <KernelScalarConcept T> struct ArdWeightView
        {
            /// @brief `d <= 256` 時のスタック背面事前計算重み（それ以外は空）。
            std::span<const T> precomputed;
            /// @brief `precomputed` が空のときにオンザフライフォールバックで用いる元の長さスケール。
            std::span<const double> ls;
            /// @brief 各二乗逆数重みに畳み込まれる追加スカラー係数。
            T extra_scale{T{1}};

            /// @brief このビューが空かどうかを報告する。
            /// @return 事前計算重みも元の長さスケールも設定されていない場合は true。
            [[nodiscard]] bool empty() const noexcept { return precomputed.empty() && ls.empty(); }

            /// @brief 次元別重みの個数を返す。
            /// @return 次元数。
            [[nodiscard]] std::size_t size() const noexcept
            {
                return !precomputed.empty() ? precomputed.size() : ls.size();
            }

            /// @brief 次元 `dim` の二乗逆数重みを返す。
            /// @param[in] dim 特徴次元インデックス。
            /// @return `extra_scale / static_cast<T>(ls[dim] * ls[dim])`。
            [[nodiscard]] T operator[](std::size_t dim) const noexcept
            {
                return !precomputed.empty() ? precomputed[dim] : (extra_scale / static_cast<T>(ls[dim] * ls[dim]));
            }
        };

        /// @brief ヒープ確保なしで `extra_scale / (ls[k]^2)` 重みを生成し、`fn(ArdWeightView<T> weights)` を
        /// 呼び出す。
        /// @details `d <= 256` ではスタック配列に事前計算し、`d > 256` ではオンザフライ評価することで、
        /// すべての ARD 次元数に対して厳密にゼロアロケーションを保つ。
        /// @tparam T 格納浮動小数点スカラー型。
        /// @tparam Fn `ArdWeightView<T>` を受け取る呼び出し可能オブジェクト。
        /// @param[in] ls 次元別長さスケールスパン。
        /// @param[in] extra_scale 各二乗逆数重みに畳み込まれる追加スカラー係数。
        /// @param[in] fn 二乗逆数長さスケール重みビューを消費するコールバック。
        /// @return `fn` が返した結果。
        template <KernelScalarConcept T, typename Fn>
        decltype(auto) with_ard_inv_ell2(std::span<const double> ls, T extra_scale, Fn&& fn)
        {
            constexpr std::size_t k_stack_cap = 256U;
            if (ls.size() <= k_stack_cap)
            {
                std::array<T, k_stack_cap> buf{};
                for (std::size_t d = 0U; d < ls.size(); ++d)
                {
                    buf[d] = extra_scale / static_cast<T>(ls[d] * ls[d]);
                }
                return fn(
                    ArdWeightView<T>{
                        .precomputed = std::span<const T>(buf.data(), ls.size()),
                        .ls = {},
                        .extra_scale = T{1},
                    }
                );
            }
            return fn(ArdWeightView<T>{.precomputed = {}, .ls = ls, .extra_scale = extra_scale});
        }

        /// @brief スライスに沿って有理二次（Rational Quadratic）放射変換 $\exp(-\alpha \log(1 + w))$
        /// をインプレース適用する。
        /// @details `col_ptr[k]` に $w_k \ge 0$ が格納されていることを前提とし、負の丸め誤差を 0 にクランプして `log1p`
        /// を評価し、 指数評価を `detail::exp_scaled_nonpos_in_place` にディスパッチする。
        /// @tparam T 格納浮動小数点スカラー型。
        /// @param[in,out] col_ptr スケール済み二乗距離 `w` を格納する連続列スライス。
        /// @param[in] len 列スライス内の要素数。
        /// @param[in] alpha 有理二次形状パラメータ $\alpha > 0$。
        template <KernelScalarConcept T> void transform_rq_slice_in_place(T* col_ptr, std::size_t len, T alpha) noexcept
        {
            for (std::size_t k = 0U; k < len; ++k)
            {
                const T w = col_ptr[k] < T{0} ? T{0} : col_ptr[k];
                col_ptr[k] = std::log1p(w);
            }
            detail::exp_scaled_nonpos_in_place(col_ptr, len, -alpha);
        }

        /// @brief `scratch` が `out` と同一形状であり、`out` とエイリアスしていないことを検証する。
        /// @details 次元不一致時は `WorkspaceTooSmall`、ポインタエイリアス時は `InvalidConfig` を返す。
        /// @tparam T 格納浮動小数点スカラー型。
        /// @param[in] out 基準出力行列ビュー。
        /// @param[in] scratch ミュータブルなスクラッチバッファビュー。
        /// @return 成功時は空の expected、失敗時はワークスペースまたはエイリアスエラー。
        /// @retval GprErrorCode::WorkspaceTooSmall `scratch` の形状が `out` と異なる場合。
        /// @retval GprErrorCode::InvalidConfig `scratch.data() == out.data()` の場合。
        template <KernelScalarConcept T>
        [[nodiscard]] std::expected<void, GprError> require_scratch(MatrixRef<T> out, MatrixMut<T> scratch)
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

        /// @brief Matern の二乗放射スケーリング係数 $2\nu$ を `double` で返す。
        /// @details `OneHalf -> 1.0`、`ThreeHalves -> 3.0`、`FiveHalves -> 5.0` に写像する。
        /// @param[in] nu Matern 滑らかさパラメータ。
        /// @return 二乗放射係数 $2\nu$。
        [[nodiscard]] constexpr double matern_scale_sq_d(MaternNu nu) noexcept
        {
            switch (nu)
            {
                case MaternNu::OneHalf:
                    return 1.0;
                case MaternNu::ThreeHalves:
                    return 3.0;
                case MaternNu::FiveHalves:
                    return 5.0;
            }
            return 1.0;
        }

    }  // namespace

    /// @brief `Impl` の状態と補助操作を保持する内部型。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    template <KernelScalarConcept T> struct CompiledDistanceKernel<T>::Impl
    {
        /// @brief スカラー外部提供距離リーフへのコンパイル済み参照。
        struct SuppliedScalarRef
        {
            /// @brief @c Impl::leaves および @c Impl::cached_ls 内でのこのリーフのインデックス。
            std::size_t leaf_idx = 0;
            /// @brief @c CheckedDistanceStore スカラースラブ配列内のパックスロットインデックス。
            std::size_t slot_at = 0;
            /// @brief 平坦化ハイパーパラメータベクタ内の開始インデックス（含む）。
            std::size_t param_begin = 0;
            /// @brief このリーフが所有するハイパーパラメータ数。
            std::size_t param_count = 0;
        };

        /// @brief 次元別外部提供 ARD 距離リーフへのコンパイル済み参照。
        struct SuppliedArdRef
        {
            /// @brief @c Impl::leaves および @c Impl::cached_ls 内でのこのリーフのインデックス。
            std::size_t leaf_idx = 0;
            /// @brief @c CheckedDistanceStore ARD スラブ配列内のパックスロットインデックス。
            std::size_t slot_at = 0;
            /// @brief このスロットおよびリーフが要求する ARD 次元数。
            std::size_t dims = 0;
            /// @brief 平坦化ハイパーパラメータベクタ内の開始インデックス（含む）。
            std::size_t param_begin = 0;
            /// @brief このリーフが所有するハイパーパラメータ数。
            std::size_t param_count = 0;
        };

        /// @brief 座標専用カーネルリーフへのコンパイル済み参照。
        struct CoordLeafRef
        {
            /// @brief @c Impl::leaves および @c Impl::cached_ls 内でのこのリーフのインデックス。
            std::size_t leaf_idx = 0;
            /// @brief 平坦化ハイパーパラメータベクタ内の開始インデックス（含む）。
            std::size_t param_begin = 0;
            /// @brief このリーフが所有するハイパーパラメータ数。
            std::size_t param_count = 0;
        };

        /// @brief コンパイル済み加算項ノードの前方宣言。
        struct SumTerm;
        /// @brief コンパイル済み乗算項ノードの前方宣言。
        struct ProductTerm;
        /// @brief 任意のリーフ参照または合成和・積項を表す再帰 variant。
        using Term = std::variant<SuppliedScalarRef, SuppliedArdRef, CoordLeafRef, SumTerm, ProductTerm>;

        /// @brief 子項を合算する平坦化加算ノード。
        struct SumTerm
        {
            /// @brief 加算される子部分項一覧。
            std::vector<Term> terms;
            /// @brief この和部分木内に含まれるパラメータの開始インデックス（含む）。
            std::size_t param_begin = 0;
            /// @brief この和部分木内に含まれるパラメータの終了インデックス（含まない）。
            std::size_t param_end = 0;
        };

        /// @brief 子項を乗算する平坦化乗算ノード。
        struct ProductTerm
        {
            /// @brief 乗算される子部分項一覧。
            std::vector<Term> terms;
            /// @brief この積部分木内に含まれるパラメータの開始インデックス（含む）。
            std::size_t param_begin = 0;
            /// @brief この積部分木内に含まれるパラメータの終了インデックス（含まない）。
            std::size_t param_end = 0;
        };

        /// @brief 非 ARD カーネルリーフを示す番兵スロットインデックス。
        static constexpr std::size_t k_no_ard_slot = ~std::size_t{0};

        /// @brief 平坦化された距離カーネルリーフのソース分類。
        enum class LeafKind : std::uint8_t
        {
            /// @brief `CheckedDistanceStore` からスカラー距離テーブルを読み取るリーフ。
            SuppliedScalar,
            /// @brief `CheckedDistanceStore` から次元別パック ARD テーブルを読み取るリーフ。
            SuppliedArd,
            /// @brief ストアテーブルなしで評価される座標または定数・ホワイトノイズリーフ。
            Coord,
        };

        /// @brief `leaf_idx` で直接添字付けされるコンパクトなリーフ別メタデータ。
        struct LeafMeta
        {
            /// @brief 距離ソース種別。
            LeafKind kind = LeafKind::Coord;
            /// @brief `CheckedDistanceStore` スカラーまたは ARD スラブベクタ内のスロットインデックス。
            std::size_t slot_at = 0U;
            /// @brief このリーフが所有する先頭グローバルパラメータインデックス。
            std::size_t param_begin = 0U;
            /// @brief このリーフが所有するハイパーパラメータ数。
            std::size_t param_count = 0U;
            /// @brief `[0, ard_leaf_count)` 内の密な ARD スロットインデックス、または `k_no_ard_slot`。
            std::size_t ard_slot = k_no_ard_slot;
            /// @brief ARD リーフの特徴次元数（非 ARD の場合は `0`）。
            std::size_t ard_dims = 0U;
        };

        /// @brief 先行順 AST 走査で並べられた平坦化リーフカーネルインスタンス群。
        std::vector<KernelLeaf> leaves;
        /// @brief ループ内メモリ確保を避けるためのリーフ別キャッシュ済み ARD 長さスケールベクタ（非 ARD リーフは空）。
        std::vector<std::vector<double>> cached_ls;
        /// @brief `leaves` と同一順序のコンパクトなリーフ別メタデータ。
        std::vector<LeafMeta> leaf_meta;
        /// @brief `leaf_idx` で添字付けされたリーフ別特徴次元数（非 ARD リーフは `0`）。
        std::vector<std::size_t> leaf_dims;
        /// @brief ARD リーフの総数（外部提供 ARD と座標 ARD の両方）。
        std::size_t ard_leaf_count = 0U;
        /// @brief 平坦化ハイパーパラメータインデックスからリーフインデックスとローカルパラメータオフセットへの写像。
        std::vector<ParameterBinding> bindings;
        /// @brief このコンパイル済みカーネルが必要とする重複排除済み外部提供距離スロット記述子。
        std::vector<SlotDescriptor> slots;
        /// @brief カーネルが参照する一意なスカラー距離スロット数。
        std::size_t num_scalar_slots = 0;
        /// @brief カーネルが参照する一意な ARD 距離スロット数。
        std::size_t num_ard_slots = 0;
        /// @brief コンパイルおよび結合則平坦化済みのカーネル式木のルート項。
        Term root;
        /// @brief 非 null の入力点行列を要求する座標依存リーフが少なくとも 1 つ存在する場合 true。
        bool has_coord_points = false;
        /// @brief ネストされた和・積の評価に必要な最大スクラッチネスト深さ。
        std::size_t nested_depth = 0;
        /// @brief @c Rbf、@c Matern52、および @c Matern32 項で共有される指数評価精度モード。

        /// @brief 空のコンパイル済み距離実装をデフォルト構築する。
        Impl() = default;

        /// @brief 深い AST でもスタックを有界に保つため、コンパイル済み距離実装を反復的にコピー構築する。
        /// @param[in] other コピー元のコンパイル済み距離実装。
        Impl(const Impl& other) :
            leaves(other.leaves),
            cached_ls(other.cached_ls),
            leaf_meta(other.leaf_meta),
            leaf_dims(other.leaf_dims),
            ard_leaf_count(other.ard_leaf_count),
            bindings(other.bindings),
            slots(other.slots),
            num_scalar_slots(other.num_scalar_slots),
            num_ard_slots(other.num_ard_slots),
            root(clone_term_iterative(other.root)),
            has_coord_points(other.has_coord_points),
            nested_depth(other.nested_depth)
        {
        }

        /// @brief コンパイル済み距離実装をムーブ構築する。
        Impl(Impl&&) noexcept = default;

        /// @brief コンパイル済み距離実装を反復的にコピー代入する。
        /// @param[in] other コピー元のコンパイル済み距離実装。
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

        /// @brief コンパイル済み距離実装をムーブ代入する。
        /// @return *this への参照。
        Impl& operator=(Impl&&) noexcept = default;

        /// @brief 深い木でもスタック深さを O(1) に保つため、コンパイル済み距離 AST を反復的に破棄する。
        ~Impl() noexcept { destroy_term_iterative(root); }

        /// @brief 再帰呼び出しなしでコンパイル済み距離 Term 木を反復的にディープコピーする。
        /// @param[in] src 複製元のルートコンパイル済み項。
        /// @return 複製されたコンパイル済み項。
        [[nodiscard]] static Term clone_term_iterative(const Term& src)
        {
            if (is_leaf_term(src))
            {
                return src;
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
                if (is_leaf_term(child))
                {
                    top.dst_terms.push_back(child);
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

        /// @brief @c cached_ls を @c leaves に格納された現在の ARD 長さスケールベクタと同期する。
        void refresh_cached_ls() { detail::refresh_cached_ls_entries(leaves, cached_ls); }

        /// @brief @p term が合成和・積ではなくリーフノードを表すかどうかを報告する。
        /// @param[in] term 判定対象のコンパイル済み AST 項。
        /// @return @p term が外部提供スカラー・外部提供 ARD・座標リーフ参照のいずれかなら @c true。
        static bool is_leaf_term(const Term& term) noexcept
        {
            return std::holds_alternative<SuppliedScalarRef>(term) || std::holds_alternative<SuppliedArdRef>(term)
                || std::holds_alternative<CoordLeafRef>(term);
        }

        /// @brief @p term の評価に必要なネスト一時バッファスタック深さを計算する。
        /// @details リーフ項は出力先バッファへ直接評価されるためネスト深さ 0 を要求する。
        /// @param[in] term 解析対象のコンパイル済み AST 項。
        /// @return @p term のネスト評価に必要な最小スクラッチバッファ深さ。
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
                        if (!is_leaf_term(child))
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

        /// @brief 外部提供距離スロット @p id に割り当てられたパック @c at インデックスを検索する。
        /// @param[in] slot_list スカラー/ARD パッキング順のカーネルスロット記述子一覧。
        /// @param[in] id 検索対象のスロット識別子。
        /// @return パックスラブオフセット @c desc.at（見つからない場合は 0）。
        static std::size_t find_slot_at(const std::vector<SlotDescriptor>& slot_list, SlotId id) noexcept
        {
            for (const auto& desc : slot_list)
            {
                if (desc.id == id)
                {
                    return desc.at;
                }
            }
            return 0;
        }

        /// @brief 距離カーネル AST ノードを平坦化された @c Term 木へ反復的にコンパイルする。
        /// @tparam Mode 距離カーネルモードタグ。
        /// @param[in] root_node コンパイル対象のルート AST ノード。
        /// @param[in,out] out リーフ状態・束縛・座標フラグを受け取る出力先 @c Impl。
        /// @param[in,out] next_param_idx リーフ訪問ごとにインクリメントされるグローバルパラメータカウンタ。
        /// @return @p root_node に対応するコンパイル済み @c Term。
        template <DistanceModeConcept Mode>
        static Term compile_node(
            const DistanceKernel<Mode>::InternalNode& root_node, Impl& out, std::size_t& next_param_idx
        )
        {
            using Node = DistanceKernel<Mode>::InternalNode;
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
                const Node* node{nullptr};
                bool close_frame{false};
            };

            std::vector<CompileFrame> frames;
            std::vector<WorkItem> work;
            std::vector<const Node*> flatten;
            Term compiled_root;

            auto emit_term = [&frames, &compiled_root](Term&& t)
            {
                if (frames.empty())
                {
                    compiled_root = std::move(t);
                }
                else
                {
                    frames.back().terms.push_back(std::move(t));
                }
            };

            work.push_back(WorkItem{.node = &root_node, .close_frame = false});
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
                                .param_end = next_param_idx
                            }
                        );
                    }
                    else
                    {
                        emit_term(
                            ProductTerm{
                                .terms = std::move(done.terms),
                                .param_begin = done.param_begin,
                                .param_end = next_param_idx
                            }
                        );
                    }
                    continue;
                }

                const Node& cur = *item.node;
                if (const auto* s = std::get_if<SuppliedScalarNode>(&cur.data))
                {
                    const std::size_t leaf_idx = out.leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(s->leaf);
                    out.leaves.push_back(s->leaf);
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out.bindings.push_back(
                            ParameterBinding{.index = next_param_idx++, .leaf_id = leaf_idx, .local_index = local}
                        );
                    }
                    const std::size_t slot_at = find_slot_at(out.slots, s->slot);
                    emit_term(
                        SuppliedScalarRef{
                            .leaf_idx = leaf_idx, .slot_at = slot_at, .param_begin = p_begin, .param_count = p_count
                        }
                    );
                    continue;
                }
                if (const auto* a = std::get_if<SuppliedArdNode>(&cur.data))
                {
                    const std::size_t leaf_idx = out.leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(a->leaf);
                    out.leaves.push_back(a->leaf);
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out.bindings.push_back(
                            ParameterBinding{.index = next_param_idx++, .leaf_id = leaf_idx, .local_index = local}
                        );
                    }
                    emit_term(
                        SuppliedArdRef{
                            .leaf_idx = leaf_idx,
                            .slot_at = find_slot_at(out.slots, a->slot),
                            .dims = a->dims,
                            .param_begin = p_begin,
                            .param_count = p_count
                        }
                    );
                    continue;
                }
                if (const auto* c = std::get_if<CoordLeafNode>(&cur.data))
                {
                    const std::size_t leaf_idx = out.leaves.size();
                    const std::size_t p_begin = next_param_idx;
                    const std::size_t p_count = detail::leaf_num_params(c->leaf);
                    out.leaves.push_back(c->leaf);
                    // Constant/White リーフは WithPoints 木内でも座標にアクセスしない。
                    // 実行時に非 null の X 行列を要求するのは、点を読み取る座標リーフのみ。
                    const CoordMode leaf_mode = detail::leaf_coord_mode(c->leaf);
                    if (leaf_mode != CoordMode::Either)
                    {
                        out.has_coord_points = true;
                    }
                    for (std::size_t local = 0; local < p_count; ++local)
                    {
                        out.bindings.push_back(
                            ParameterBinding{.index = next_param_idx++, .leaf_id = leaf_idx, .local_index = local}
                        );
                    }
                    emit_term(CoordLeafRef{.leaf_idx = leaf_idx, .param_begin = p_begin, .param_count = p_count});
                    continue;
                }

                const bool is_sum = std::holds_alternative<typename Node::Sum>(cur.data);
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
                    const Node* f = flatten.back();
                    flatten.pop_back();
                    if (is_sum)
                    {
                        if (const auto* sum = std::get_if<typename Node::Sum>(&f->data))
                        {
                            flatten.push_back(sum->lhs.get());
                            flatten.push_back(sum->rhs.get());
                            continue;
                        }
                    }
                    else
                    {
                        if (const auto* prod = std::get_if<typename Node::Product>(&f->data))
                        {
                            flatten.push_back(prod->lhs.get());
                            flatten.push_back(prod->rhs.get());
                            continue;
                        }
                    }
                    work.push_back(WorkItem{.node = f, .close_frame = false});
                }
            }
            return compiled_root;
        }

        // --- 評価用の検証ヘルパー ---

        /// @brief @p store がこのカーネルのスロット記述子・正方/クロスモード・出力形状と一致するか検証する。
        /// @param[in] store 事前検証済みの外部提供距離ストア。
        /// @param[in] expect_square 正方訓練ストアを要求するなら @c true、クロスストアなら @c false。
        /// @param[in] out 行数・列数が @p store と一致すべき出力行列。
        /// @return 成功時は空の expected、不一致時は原因を記述する構造化 @c GprError。
        [[nodiscard]] std::expected<void, GprError> validate_store(
            const CheckedDistanceStore<T>& store, bool expect_square, MatrixRef<T> out
        ) const
        {
            if (!store.impl_ || store.rows() == 0 || store.cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (store.impl_->kernel_slots != slots)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
                );
            }
            if (store.impl_->square != expect_square)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        expect_square ? "expected square training distance store"
                                      : "expected rectangular cross distance store"
                    )
                );
            }
            if (out.rows() != store.rows() || out.cols() != store.cols())
            {
                return std::unexpected(GprError::length_mismatch("output matrix shape mismatch"));
            }
            return {};
        }

        /// @brief 正方距離ストアの 1 スカラースロットに対する下三角パックバッファを返す。
        /// @param[in] slot_at 0 始まりのスカラースロットインデックス。
        /// @param[in] store 検証済みの正方 `CheckedDistanceStore`。
        /// @return 長さ `n * (n + 1) / 2` の下三角パックスパン。
        [[nodiscard]] static std::span<const T> scalar_square_packed(
            std::size_t slot_at, const CheckedDistanceStore<T>& store
        ) noexcept
        {
            return std::span<const T>(store.impl_->scalar_tables[slot_at]);
        }

        /// @brief 矩形クロス距離ストアの 1 スカラースロットに対する列優先行列ビューを返す。
        /// @param[in] slot_at 0 始まりのスカラースロットインデックス。
        /// @param[in] store 検証済みのクロス `CheckedDistanceStore`。
        /// @return クロス距離ブロック上の列優先 `MatrixRef<T>`。
        [[nodiscard]] static MatrixRef<T> scalar_cross_view(
            std::size_t slot_at, const CheckedDistanceStore<T>& store
        ) noexcept
        {
            return MatrixRef<T>(store.impl_->scalar_tables[slot_at].data(), store.rows(), store.cols());
        }

        /// @brief 座標 ARD リーフが特徴次元数 @p x_dim と一致するか検査する。
        /// @details 外部提供 ARD リーフは次元数が座標列ではなく専用の @c CheckedDistanceStore スロットに
        /// 対応するため意図的にスキップする。
        /// @param[in] x_dim 提供された座標行列の列数。
        /// @return 成功時は空の expected、不一致時は @c GprError::dimension_mismatch。
        [[nodiscard]] std::expected<void, GprError> validate_ard_coord_dims(std::size_t x_dim) const
        {
            for (std::size_t idx = 0; idx < leaves.size(); ++idx)
            {
                // 座標 ARD リーフのみ検査する（SuppliedArd リーフは専用の距離スロットを読み取る）。
                if (is_coord_leaf_idx(root, idx))
                {
                    const auto& leaf = leaves[idx];
                    std::size_t expected_dim = 0;
                    if (const auto* k = std::get_if<RbfArdKernel>(&leaf))
                    {
                        expected_dim = k->num_params();
                    }
                    else if (const auto* km = std::get_if<MaternArdKernel>(&leaf))
                    {
                        expected_dim = km->num_params();
                    }
                    else if (const auto* krq = std::get_if<RationalQuadraticArdKernel>(&leaf))
                    {
                        // ホットパスで lengthscales() を確保しないよう、スカラー alpha パラメータ分を差し引く。
                        expected_dim = krq->num_params() - 1U;
                    }
                    if (expected_dim > 0 && x_dim != expected_dim)
                    {
                        return std::unexpected(GprError::dimension_mismatch(x_dim, expected_dim));
                    }
                }
            }
            return {};
        }

        /// @brief リーフインデックス @p target_idx が @p term 内の座標リーフノードに束縛されているか報告する。
        /// @param[in] term 検索対象のコンパイル済み AST 部分木。
        /// @param[in] target_idx @c Impl::leaves 内のリーフインデックス。
        /// @return @p target_idx が @p term 内に @c CoordLeafRef として現れる場合は @c true。
        static bool is_coord_leaf_idx(const Term& term, std::size_t target_idx) noexcept
        {
            if (const auto* c = std::get_if<CoordLeafRef>(&term))
            {
                return c->leaf_idx == target_idx;
            }
            if (const auto* s = std::get_if<SumTerm>(&term))
            {
                for (const auto& child : s->terms)
                {
                    if (is_coord_leaf_idx(child, target_idx))
                    {
                        return true;
                    }
                }
            }
            else if (const auto* p = std::get_if<ProductTerm>(&term))
            {
                for (const auto& child : p->terms)
                {
                    if (is_coord_leaf_idx(child, target_idx))
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        /// @brief 任意の座標行列 @p x をカーネル要件および @p expected_rows に対して検証する。
        /// @details @c has_coord_points が false のとき @p x は省略可能だが、提供された場合は形状を検査する。
        /// @c has_coord_points が true のとき @p x は必須であり、非空・行数一致・ARD 次元一致・有限性を
        /// すべて満たす必要がある。
        /// @param[in] x 評価・微分に渡される任意の座標行列。
        /// @param[in] expected_rows 対になる距離ストアによって決まる行数（または列数）。
        /// @return 成功時は空の expected、欠落・不一致・非有限入力時はそのエラー。
        [[nodiscard]] std::expected<void, GprError> validate_optional_points(
            std::optional<MatrixRef<T>> x, std::size_t expected_rows
        ) const
        {
            if (!has_coord_points)
            {
                if (x.has_value())
                {
                    if (x->rows() == 0 || x->cols() == 0)
                    {
                        return std::unexpected(GprError::empty_input());
                    }
                    if (x->rows() != expected_rows)
                    {
                        return std::unexpected(GprError::length_mismatch("point row count mismatch"));
                    }
                }
                return {};
            }
            if (!x.has_value())
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation(
                        "WithPoints distance kernel with coordinate leaves requires point matrix"
                    )
                );
            }
            if (x->rows() == 0 || x->cols() == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (x->rows() != expected_rows)
            {
                return std::unexpected(GprError::length_mismatch("point row count mismatch"));
            }
            if (auto ard = validate_ard_coord_dims(x->cols()); !ard.has_value())
            {
                return ard;
            }
            for (std::size_t col = 0; col < x->cols(); ++col)
            {
                if (!detail::all_finite_simd(&(*x)(0U, col), x->rows()))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
            }
            return {};
        }

        // --- 外部提供 ARD の評価・勾配・ヘシアン ---

        /// @brief 事前計算済みの二乗逆数重みを用いて、要素 @c (row, col) の ARD スケール済み二乗距離 $s^2$ を
        /// 計算する。
        /// @details `(n, n)` の下三角パックスラブにわたる内側ループの浮動小数点除算を回避する。
        /// @param[in] packed 下三角パック形式の次元別二乗距離バッファ。
        /// @param[in] n 正方行列次数。
        /// @brief パック済み正方 ARD 二乗差に対する軽量な非所有アダプタ。
        struct ArdSquareView
        {
            /// @brief 下三角パック形式の `(dx_d)^2` バッファ。
            std::span<const T> packed{};
            /// @brief 正方行列次数 `n`。
            std::size_t n{0U};
            /// @brief 1 次元あたりのパック要素数 `n * (n + 1) / 2`。
            std::size_t per_dim{0U};

            /// @brief 次元 @p dim・ペア `(row, col)` の対称二乗差を読み取る。
            /// @param[in] dim 0 始まりの特徴次元インデックス。
            /// @param[in] row 0 始まりの行インデックス。
            /// @param[in] col 0 始まりの列インデックス。
            /// @return 格納されている `(x_{row, dim} - x_{col, dim})^2` 要素。
            [[nodiscard]] T at(std::size_t dim, std::size_t row, std::size_t col) const noexcept
            {
                const std::size_t r = (row >= col) ? row : col;
                const std::size_t c = (row >= col) ? col : row;
                return packed[(dim * per_dim) + detail::rfp_index(n, r, c)];
            }

            /// @brief `(row_begin, col)` から始まる下三角列スライスへの連続ポインタを返す。
            /// @param[in] dim 0 始まりの特徴次元インデックス。
            /// @param[in] col 0 始まりの列インデックス。
            /// @param[in] row_begin 開始行インデックス（`row_begin >= col`）。
            /// @return 連続する列要素 `[row_begin .. n - 1]` へのポインタ。
            [[nodiscard]] const T* lower_col_ptr(std::size_t dim, std::size_t col, std::size_t row_begin) const noexcept
            {
                const std::size_t col_packed_base = ((col * ((2U * n) - col - 1U)) / 2U) + row_begin;
                return &packed[(dim * per_dim) + col_packed_base];
            }
        };

        /// @brief @p store の ARD スロット @p slot_at に対する `ArdSquareView` を構築する。
        /// @param[in] store 事前検証済みの正方外部提供距離ストア。
        /// @param[in] slot_at 0 始まりの ARD スロットインデックス。
        /// @return パックストレージを読み取るアダプタ。
        [[nodiscard]] static ArdSquareView make_ard_square_view(
            const CheckedDistanceStore<T>& store, std::size_t slot_at
        ) noexcept
        {
            const std::size_t n = store.rows();
            const std::size_t per_dim = (n * (n + 1U)) / 2U;
            return ArdSquareView{
                .packed = std::span<const T>(store.impl_->ard_data[slot_at]),
                .n = n,
                .per_dim = per_dim,
            };
        }

        /// @brief クロスストアの列 `[col_begin, col_end)` にわたり外部提供 ARD リーフを評価する。
        /// @param[in] ref コンパイル済み外部提供 ARD リーフ参照。
        /// @param[in] store 次元別ブロックを含む事前検証済みクロス外部提供距離ストア。
        /// @param[in] col_begin クロス開始列インデックス（含む）。
        /// @param[in] col_end クロス終了列インデックス（含まない）。
        /// @param[out] out クロス共分散ブロック（`n_rows x (col_end - col_begin)`）を受け取る出力行列。
        void eval_supplied_ard_cross_block(
            const SuppliedArdRef& ref,
            const CheckedDistanceStore<T>& store,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out
        ) const
        {
            const std::size_t n_rows = store.rows();
            const std::size_t n_cols = store.cols();
            const std::size_t cols_cur = col_end - col_begin;
            if (n_rows == 0U || cols_cur == 0U)
            {
                return;
            }
            const std::size_t block_len = n_rows * n_cols;
            const std::span<const T> blocks(store.impl_->ard_data[ref.slot_at]);
            const std::span<const double> ls(cached_ls[ref.leaf_idx]);
            const auto& leaf = leaves[ref.leaf_idx];
            auto run_cross = [&](ArdWeightView<T> weights, auto&& slice_fn)
            {
                const auto cols_cur_s = static_cast<std::ptrdiff_t>(cols_cur);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if ((n_rows * cols_cur) >= 65536U)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_cur_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    const std::size_t src_col = col_begin + c;
                    const std::size_t col_offset = src_col * n_rows;
                    const std::size_t d_w = weights.size();
                    T* const col_ptr = &out(0U, c);
                    constexpr std::size_t k_tile = 256U;
                    for (std::size_t t0 = 0U; t0 < n_rows; t0 += k_tile)
                    {
                        const std::size_t tlen = std::min(k_tile, n_rows - t0);
                        T* const tile_ptr = col_ptr + t0;
                        const T* const base = &blocks[col_offset + t0];
                        detail::scale_set_slice(tile_ptr, base, weights[0U], tlen);
                        std::size_t m = 1U;
                        for (; m + 4U <= d_w; m += 4U)
                        {
                            detail::axpy_slice_4(
                                tile_ptr, base + (m * block_len), weights[m], base + ((m + 1U) * block_len),
                                weights[m + 1U], base + ((m + 2U) * block_len), weights[m + 2U],
                                base + ((m + 3U) * block_len), weights[m + 3U], tlen
                            );
                        }
                        for (; m < d_w; ++m)
                        {
                            detail::axpy_slice(tile_ptr, base + (m * block_len), weights[m], tlen);
                        }
                        slice_fn(tile_ptr, tlen);
                    }
                }
            };
            if (std::holds_alternative<RbfArdKernel>(leaf))
            {
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_cross(weights, [](T* col_ptr, std::size_t len) noexcept {
                        detail::exp_scaled_nonpos_in_place(col_ptr, len, T{-0.5});
                    });
                }
                );
                return;
            }
            if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
            {
                const T c = static_cast<T>(matern_scale_sq_d(mat->nu()));
                const MaternNu nu = mat->nu();
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_cross(weights, [c, nu](T* col_ptr, std::size_t len) noexcept {
                        detail::matern_s2_in_place(col_ptr, len, c, nu);
                    });
                }
                );
                return;
            }
            const auto& rq = std::get<RationalQuadraticArdKernel>(leaf);
            const T alpha = static_cast<T>(rq.alpha());
            const T rq_scale = T{1} / (T{2} * alpha);
            with_ard_inv_ell2<T>(
                ls, rq_scale, [&](ArdWeightView<T> weights)
            {
                run_cross(weights, [alpha](T* col_ptr, std::size_t len) noexcept {
                    transform_rq_slice_in_place(col_ptr, len, alpha);
                });
            }
            );
        }

        /// @brief 再帰フレームで @c GprError を構築しないよう、アウトオブラインで @p err に WorkspaceTooSmall
        /// を書き込む。
        /// @param[out] err 出力先エラースロット。
        /// @return 常に false。
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_workspace_too_small(std::optional<GprError>& err) noexcept
        {
            err = GprError::workspace_too_small();
            return false;
        }

        /// @brief 空の合成ノードに対する UnsupportedKernelOperation をアウトオブラインで @p err に書き込む。
        /// @param[out] err 出力先エラースロット。
        /// @return 常に false。
        [[nodiscard]] static CXXGPR_NOINLINE bool fail_empty_composite(std::optional<GprError>& err)
        {
            err = GprError::unsupported_kernel_operation("composite kernel has no terms");
            return false;
        }

        /// @brief @c std::expected を構築せずに、@p nested が @p level_idx を提供できるか検査する。
        /// @param[in,out] nested 呼び出し側提供のネストバッファプール。
        /// @param[in] level_idx 必要な 0 始まりバッファ階層インデックス。
        /// @param[in] rows 必要な行容量。
        /// @param[in] cols 必要な列容量。
        /// @param[out] err 失敗時に WorkspaceTooSmall を設定する。
        /// @return @p nested が十分なら true、そうでなければ false。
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

        /// @brief アウトオブラインで `std::expected<void, GprError>` の結果を @p err に捕捉する。
        /// @param[in] res 検査対象の expected 結果。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、@p err 書き込み後は false。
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

        /// @brief `term` が `ConstantKernel` をラップする `CoordLeafRef` の場合 true を返す。
        /// @param[in] term コンパイル済み距離 AST ノード。
        /// @return `term` が定数振幅リーフの場合は true。
        [[nodiscard]] bool is_constant_term(const Term& term) const noexcept
        {
            if (const auto* c = std::get_if<CoordLeafRef>(&term))
            {
                return std::holds_alternative<ConstantKernel>(leaves[c->leaf_idx]);
            }
            return false;
        }

        /// @brief `terms` 内のすべての直接子 `ConstantKernel` 因数のスカラー積を計算する。
        /// @param[in] terms `ProductTerm` の子因数一覧。
        /// @return `T` 型にキャストされた結合定数乗数。
        [[nodiscard]] T constant_scale(std::span<const Term> terms) const noexcept
        {
            T scale = T{1};
            for (const Term& t : terms)
            {
                if (const auto* c = std::get_if<CoordLeafRef>(&t))
                {
                    if (const auto* ck = std::get_if<ConstantKernel>(&leaves[c->leaf_idx]))
                    {
                        scale *= static_cast<T>(ck->constant());
                    }
                }
            }
            return scale;
        }

        /// @brief `compile_node` の後に `leaf_meta`、`leaf_dims`、および `ard_leaf_count` を充填する。
        void build_leaf_metadata()
        {
            leaf_meta.assign(leaves.size(), LeafMeta{});
            leaf_dims.assign(leaves.size(), 0U);
            ard_leaf_count = 0U;

            std::vector<const Term*> stack;
            stack.push_back(&root);
            while (!stack.empty())
            {
                const Term* t = stack.back();
                stack.pop_back();
                if (const auto* s = std::get_if<SuppliedScalarRef>(t))
                {
                    leaf_meta[s->leaf_idx] = LeafMeta{
                        .kind = LeafKind::SuppliedScalar,
                        .slot_at = s->slot_at,
                        .param_begin = s->param_begin,
                        .param_count = s->param_count,
                        .ard_slot = k_no_ard_slot,
                        .ard_dims = 0U,
                    };
                }
                else if (const auto* a = std::get_if<SuppliedArdRef>(t))
                {
                    const std::size_t slot = ard_leaf_count++;
                    leaf_meta[a->leaf_idx] = LeafMeta{
                        .kind = LeafKind::SuppliedArd,
                        .slot_at = a->slot_at,
                        .param_begin = a->param_begin,
                        .param_count = a->param_count,
                        .ard_slot = slot,
                        .ard_dims = a->dims,
                    };
                    leaf_dims[a->leaf_idx] = a->dims;
                }
                else if (const auto* c = std::get_if<CoordLeafRef>(t))
                {
                    std::size_t slot = k_no_ard_slot;
                    std::size_t dims = 0U;
                    if (!cached_ls[c->leaf_idx].empty())
                    {
                        slot = ard_leaf_count++;
                        dims = cached_ls[c->leaf_idx].size();
                    }
                    leaf_meta[c->leaf_idx] = LeafMeta{
                        .kind = LeafKind::Coord,
                        .slot_at = 0U,
                        .param_begin = c->param_begin,
                        .param_count = c->param_count,
                        .ard_slot = slot,
                        .ard_dims = dims,
                    };
                    leaf_dims[c->leaf_idx] = dims;
                }
                else if (const auto* sum = std::get_if<SumTerm>(t))
                {
                    for (const auto& child : sum->terms)
                    {
                        stack.push_back(&child);
                    }
                }
                else if (const auto* prod = std::get_if<ProductTerm>(t))
                {
                    for (const auto& child : prod->terms)
                    {
                        stack.push_back(&child);
                    }
                }
            }
        }

        /// @brief 正方距離ストアが RFP 出力次数およびスロットと一致するか検証する。
        /// @param[in] store 事前検証済みの正方 CheckedDistanceStore。
        /// @param[in] order 期待される行列次数 n。
        /// @return 成功時は空の expected、形状・スロット不一致時は GprError。
        [[nodiscard]] std::expected<void, GprError> validate_store_rfp(
            const CheckedDistanceStore<T>& store, std::size_t order
        ) const
        {
            if (!store.impl_ || store.rows() == 0U || store.cols() == 0U)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (store.impl_->kernel_slots != slots)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
                );
            }
            if (!store.impl_->square)
            {
                return std::unexpected(
                    GprError::unsupported_kernel_operation("expected square training distance store")
                );
            }
            if (order != store.rows())
            {
                return std::unexpected(GprError::length_mismatch("output RFP order mismatch"));
            }
            return {};
        }

        /// @brief スカラー外部提供距離スロットのリーフ 1 つを正方 RFP バッファへ評価する。
        /// @param[in] kl 評価対象のカーネルリーフ variant。
        /// @param[in] slot_at 外部提供スカラー距離スロットインデックス。
        /// @param[in] store 検証済みの正方距離ストア。
        /// @param[out] out 出力先の正方 RFP バッファ。
        /// @param[in,out] nested 呼び出し側所有のネストスクラッチバッファ。
        /// @return 成功時は空の expected、評価失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> apply_scalar_square_slot_rfp(
            const KernelLeaf& kl,
            std::size_t slot_at,
            const CheckedDistanceStore<T>& store,
            RfpMut<T> out,
            NestedBuffers<T>& /*nested*/
        ) const
        {
            return detail::leaf_apply_dist_packed_rfp(
                kl, scalar_square_packed(slot_at, store), store.rows(), out, false
            );
        }

        /// @brief ネスト RFP スクラッチの深さとストライドが階層 @p level_idx に対して十分か確認する。
        /// @param[in,out] nested 呼び出し側所有のネストバッファプール。
        /// @param[in] level_idx 必要な再帰深さインデックス。
        /// @param[in] order 正方行列次数 n。
        /// @param[out] err 容量不足時に workspace_too_small を受け取る。
        /// @return 十分なバッファ容量がある場合は true、そうでなければ false。
        [[nodiscard]] bool ensure_rfp_nested_ok(
            NestedBuffers<T>& nested, std::size_t level_idx, std::size_t order, std::optional<GprError>& err
        ) const noexcept
        {
            if (nested.rfp_depth() <= level_idx || nested.rfp_stride() < rfp_size(order))
            {
                err = GprError::workspace_too_small();
                return false;
            }
            return true;
        }

        /// @brief 単一の距離カーネルリーフまたは定数を正方 RFP バッファへ評価する。
        /// @param[in] term リーフまたは定数項ノード。
        /// @param[in] store 事前検証済みの正方 CheckedDistanceStore。
        /// @param[in] x 座標ベースリーフ用の任意の座標行列。
        /// @param[out] out 出力先の正方 RFP バッファ。
        /// @param[in,out] nested 呼び出し側所有のネストスクラッチバッファ。
        /// @param[out] err 失敗時に最初に発生したエラーを設定する。
        /// @return 成功時は true、@p err が設定された場合は false。
        [[nodiscard]] CXXGPR_NOINLINE bool eval_square_leaf_rfp_step(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::optional<GprError>& err
        ) const
        {
            if (const auto* s = std::get_if<SuppliedScalarRef>(&term))
            {
                return capture_expected(
                    apply_scalar_square_slot_rfp(leaves[s->leaf_idx], s->slot_at, store, out, nested), err
                );
            }
            if (const auto* a = std::get_if<SuppliedArdRef>(&term))
            {
                const ArdSquareView ard = make_ard_square_view(store, a->slot_at);
                return capture_expected(
                    detail::leaf_apply_ard_packed_rfp(
                        leaves[a->leaf_idx], cached_ls[a->leaf_idx], ard.packed, store.rows(), out
                    ),
                    err
                );
            }
            const auto& c = std::get<CoordLeafRef>(term);
            if (x.has_value())
            {
                return capture_expected(
                    detail::leaf_apply_points_rfp(leaves[c.leaf_idx], *x, out, cached_ls[c.leaf_idx]), err
                );
            }
            if (const auto* ck = std::get_if<ConstantKernel>(&leaves[c.leaf_idx]))
            {
                detail::fill_rfp(out, static_cast<T>(ck->constant()));
                return true;
            }
            const auto& wk = std::get<WhiteKernel>(leaves[c.leaf_idx]);
            const T var = static_cast<T>(wk.variance());
            detail::fill_rfp(out, T{0});
            for (std::size_t s = 0U; s < store.rows(); ++s)
            {
                const auto sl = detail::rfp_slice(out, s);
                sl.ptr[sl.diag_pos] = var;
            }
            return true;
        }

        /// @brief 外部提供距離 RFP カーネル式のための再帰評価コンテキスト。
        struct SquareRfpEvalCtx
        {
            /// @brief 事前検証済みの正方距離ストア。
            const CheckedDistanceStore<T>& store;
            /// @brief 任意の訓練座標行列。
            std::optional<MatrixRef<T>> x;
            /// @brief 呼び出し側所有のネスト RFP および密スクラッチプール。
            NestedBuffers<T>& nested;
            /// @brief 再帰評価中に記録された最初のエラー。
            std::optional<GprError>& err;
        };

        /// @brief 距離カーネル式の部分木を正方 RFP バッファへ再帰的に評価する。
        /// @param[in] term 評価対象の部分木ルートノード。
        /// @param[out] out 出力先の正方 RFP バッファ。
        /// @param[in,out] scratch @p out と同次数の非エイリアスな一時 RFP バッファ。
        /// @param[in] level_idx 現在のネストバッファ再帰深さ。
        /// @param[in] ctx 共有評価コンテキスト。
        /// @return 成功時は true、@c ctx.err にエラーが記録された場合は false。
        /// @brief 距離評価器全体で RFP と Matrix バッファ操作を統一する共有の木評価アダプタ。
        /// @tparam BufT 評価バッファビュー型。
        /// @tparam LeafFn リーフ評価コールバック型。
        /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
        /// @param[out] err 失敗時にエラー詳細を受け取る出力先。
        /// @param[in] rows 対象行列の行数。
        /// @param[in] cols 対象行列の列数。
        /// @param[in] leaf_fn `leaf_fn` パラメータ。
        template <typename BufT, typename LeafFn>
        [[nodiscard]] bool eval_tree_buf(
            const Term& term,
            const BufT& out,
            const BufT& scratch,
            std::size_t level_idx,
            NestedBuffers<T>& nested,
            std::optional<GprError>& err,
            std::size_t rows,
            std::size_t cols,
            LeafFn&& leaf_fn
        ) const
        {
            struct Ops
            {
                const Impl* self;
                NestedBuffers<T>& nested;
                std::optional<GprError>& err;
                std::size_t rows;
                std::size_t cols;
                LeafFn& leaf_fn;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return is_leaf_term(t); }

                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }

                [[nodiscard]] const std::vector<Term>& children(const Term& t) const
                {
                    return std::holds_alternative<SumTerm>(t) ? std::get<SumTerm>(t).terms
                                                              : std::get<ProductTerm>(t).terms;
                }

                [[nodiscard]] bool is_constant(const Term& t) const noexcept { return self->is_constant_term(t); }

                [[nodiscard]] T constant_scale(const std::vector<Term>& ts) const noexcept
                {
                    return self->constant_scale(ts);
                }

                [[nodiscard]] bool eval_leaf(const Term& t, BufT dst, std::size_t lvl) const
                {
                    return leaf_fn(t, dst, lvl);
                }

                [[nodiscard]] bool ensure_nested(std::size_t lvl) const
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        return self->ensure_rfp_nested_ok(nested, lvl, rows, err);
                    }
                    else
                    {
                        return self->ensure_nested_ok(nested, lvl, rows, cols, err);
                    }
                }

                [[nodiscard]] BufT nested_level(std::size_t lvl) const
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        return nested.rfp_level(lvl, rows);
                    }
                    else
                    {
                        return nested.level(lvl, rows, cols);
                    }
                }

                void add_buf(BufT dst, BufT src) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::add_rfp(dst, src.as_ref());
                    }
                    else
                    {
                        add_into(dst, src.as_ref());
                    }
                }

                void mul_buf(BufT dst, BufT src) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::mul_rfp(dst, src.as_ref());
                    }
                    else
                    {
                        mul_into(dst, src.as_ref());
                    }
                }

                void fill(BufT dst, T val) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::fill_rfp(dst, val);
                    }
                    else
                    {
                        fill_region(dst, val);
                    }
                }

                void scale(BufT dst, T val) const noexcept
                {
                    if constexpr (std::same_as<BufT, RfpMut<T>>)
                    {
                        detail::scale_rfp(dst, val);
                    }
                    else
                    {
                        scale_region(dst, val);
                    }
                }

                [[nodiscard]] bool fail_empty() const { return fail_empty_composite(err); }
            };

            return detail::eval_kernel_tree<Term, BufT, T>(
                term, out, scratch, level_idx, Ops{this, nested, err, rows, cols, leaf_fn}
            );
        }

        /// @brief `eval_term_square_rfp_rec` を実行する。
        /// @param[in] term `term` パラメータ。
        /// @param[out] out 計算結果の書き込み先出力バッファ。
        /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
        /// @param[in] level_idx `level_idx` パラメータ。
        /// @param[in] ctx `ctx` パラメータ。
        /// @return 条件を満たす場合または成功時は `true`、それ以外は `false`。
        [[nodiscard]] bool eval_term_square_rfp_rec(
            const Term& term,
            const RfpMut<T>& out,
            const RfpMut<T>& scratch,
            std::size_t level_idx,
            const SquareRfpEvalCtx& ctx
        ) const
        {
            return eval_tree_buf<RfpMut<T>>(
                term, out, scratch, level_idx, ctx.nested, ctx.err, out.order(), out.order(),
                [this, &ctx](const Term& t, RfpMut<T> dst, std::size_t)
            { return eval_square_leaf_rfp_step(t, ctx.store, ctx.x, dst, ctx.nested, ctx.err); }
            );
        }

        /// @brief 距離カーネル項木を正方 RFP バッファへ評価する（必要に応じ ARD s^2 を捕捉）。
        /// @param[in] term カーネル式のルート項。
        /// @param[in] store 事前検証済みの正方距離ストア。
        /// @param[in] x 座標ベースリーフ用の任意の座標行列。
        /// @param[out] out 出力先の正方 RFP バッファ。
        /// @param[in,out] scratch @p out と同次数の非エイリアスな一時 RFP バッファ。
        /// @param[in,out] nested 呼び出し側所有のネストスクラッチバッファ。
        /// @return 成功時は空の expected、評価失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> eval_term_square_rfp(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested
        ) const
        {
            std::optional<GprError> err;
            const SquareRfpEvalCtx ctx{
                .store = store,
                .x = x,
                .nested = nested,
                .err = err,
            };
            if (!eval_term_square_rfp_rec(term, out, scratch, 0U, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("distance kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief インクリメンタル ARD s^2 更新を用いて、1 つの距離カーネルリーフを RFP バッファへ評価する。
        /// @param[in] leaf_idx コンパイル済みカーネル内のリーフインデックス。
        /// @param[in] store 事前検証済みの正方距離ストア。
        /// @param[in] x 座標ベースリーフ用の任意の座標行列。
        /// @param[out] out 出力先の正方 RFP バッファ。
        /// @param[in,out] nested 呼び出し側所有のネストスクラッチバッファ。
        /// @param[in,out] ard_s2_cache RFP ストレージ内のキャッシュ済み ARD スケール済み二乗距離。
        /// @param[in,out] prev_ls @p ard_s2_cache に対応する前回キャッシュ済み ARD 長さスケール。
        /// @param[in,out] s2_valid @p ard_s2_cache が有効なキャッシュ値を保持しているかどうか。
        /// @param[in,out] inc_steps 適用された連続インクリメンタル差分更新の回数。
        /// @param[in] commit_s2 true の場合、更新された長さスケールとベースライン s^2 キャッシュをコミットする。
        /// @return 成功時は空の expected、評価失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> eval_leaf_incremental_rfp(
            std::size_t leaf_idx,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2
        ) const
        {
            const LeafMeta& meta = leaf_meta[leaf_idx];
            const KernelLeaf& kl = leaves[leaf_idx];
            if (meta.kind == LeafKind::SuppliedArd)
            {
                const ArdSquareView ard = make_ard_square_view(store, meta.slot_at);
                return detail::leaf_apply_ard_incremental_rfp(
                    kl, cached_ls[leaf_idx], MatrixRef<T>{}, ard.packed, store.rows(), out, ard_s2_cache, prev_ls,
                    s2_valid, inc_steps, commit_s2
                );
            }
            if (meta.kind == LeafKind::Coord && meta.ard_dims > 0U)
            {
                if (!x.has_value())
                {
                    return std::unexpected(GprError::unsupported_kernel_operation("coordinate matrix required"));
                }
                return detail::leaf_apply_ard_incremental_rfp(
                    kl, cached_ls[leaf_idx], *x, {}, store.rows(), out, ard_s2_cache, prev_ls, s2_valid, inc_steps,
                    commit_s2
                );
            }
            if (meta.kind == LeafKind::SuppliedScalar)
            {
                return apply_scalar_square_slot_rfp(kl, meta.slot_at, store, out, nested);
            }
            std::optional<GprError> err;
            const CoordLeafRef ref{
                .leaf_idx = leaf_idx, .param_begin = meta.param_begin, .param_count = meta.param_count
            };
            if (!eval_square_leaf_rfp_step(Term(ref), store, x, out, nested, err))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err) : GprError::unsupported_kernel_operation("leaf evaluation failed")
                );
            }
            return {};
        }

        /// @brief 受理されたステップの後に、1 つのリーフに対する RFP ストレージ内のキャッシュ済み ARD s^2
        /// ベースラインをコミットまたは再構築する。
        /// @param[in] leaf_idx コンパイル済みカーネル内のリーフインデックス。
        /// @param[in] store 事前検証済みの正方距離ストア。
        /// @param[in] x 座標ベースリーフ用の任意の座標行列。
        /// @param[in,out] ard_s2_cache RFP ストレージ内のキャッシュ済み ARD スケール済み二乗距離。
        /// @param[in,out] prev_ls @p ard_s2_cache と対応付けられた長さスケール。
        /// @param[in,out] s2_valid @p ard_s2_cache の有効フラグ。
        /// @param[in,out] inc_steps 全再構築時にリセットされるインクリメンタル更新カウンタ。
        /// @return 成功時は空の expected、失敗時は GprError。
        [[nodiscard]] std::expected<void, GprError> commit_leaf_ard_s2_rfp_impl(
            std::size_t leaf_idx,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps
        ) const
        {
            const LeafMeta& meta = leaf_meta[leaf_idx];
            const KernelLeaf& kl = leaves[leaf_idx];
            if (meta.kind == LeafKind::SuppliedArd)
            {
                const ArdSquareView ard = make_ard_square_view(store, meta.slot_at);
                return detail::leaf_commit_ard_s2_rfp(
                    kl, cached_ls[leaf_idx], MatrixRef<T>{}, ard.packed, store.rows(), ard_s2_cache, prev_ls, s2_valid,
                    inc_steps
                );
            }
            if (meta.kind == LeafKind::Coord && meta.ard_dims > 0U)
            {
                if (!x.has_value())
                {
                    return std::unexpected(GprError::unsupported_kernel_operation("coordinate matrix required"));
                }
                return detail::leaf_commit_ard_s2_rfp(
                    kl, cached_ls[leaf_idx], *x, {}, store.rows(), ard_s2_cache, prev_ls, s2_valid, inc_steps
                );
            }
            return {};
        }

        /// @brief カーネル式木に従い、事前評価済みのリーフ別 RFP グラム行列を結合する。
        /// @param[in] term 結合対象の現在の式ノード。
        /// @param[in] leaf_grams リーフインデックスで添字付けされた事前評価済み RFP グラムビュー。
        /// @param[out] out 出力先の正方 RFP バッファ。
        /// @param[in,out] scratch @p out と同次数の非エイリアスな一時 RFP バッファ。
        /// @param[in,out] nested 呼び出し側所有のネスト RFP バッファプール。
        /// @param[in] level_idx @p nested 内の現在の再帰深さインデックス。
        /// @param[out] err 失敗時に GprError を設定する。
        /// @return 成功時は true、@p err が設定された場合は false。
        [[nodiscard]] bool eval_combine_term_rfp_rec(
            const Term& term,
            std::span<const RfpRef<T>> leaf_grams,
            RfpMut<T> out,
            RfpMut<T> /*scratch*/,
            NestedBuffers<T>& nested,
            std::size_t level_idx,
            std::optional<GprError>& err
        ) const
        {
            const std::size_t n = out.order();

            struct Ops
            {
                const Impl* self;
                std::span<const RfpRef<T>> leaf_grams;
                NestedBuffers<T>& nested;
                std::optional<GprError>& err;
                std::size_t n;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return is_leaf_term(t); }

                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }

                [[nodiscard]] const std::vector<Term>& children(const Term& t) const
                {
                    return is_sum(t) ? std::get<SumTerm>(t).terms : std::get<ProductTerm>(t).terms;
                }

                [[nodiscard]] bool is_constant(const Term& t) const noexcept { return self->is_constant_term(t); }

                [[nodiscard]] bool is_white(const Term& t) const noexcept
                {
                    const auto* c = std::get_if<CoordLeafRef>(&t);
                    return c != nullptr && std::holds_alternative<WhiteKernel>(self->leaves[c->leaf_idx]);
                }

                [[nodiscard]] RfpRef<T> leaf_gram(const Term& t) const
                {
                    const std::size_t idx = std::visit(
                        [](const auto& node) noexcept -> std::size_t
                    {
                        using NodeT = std::decay_t<decltype(node)>;
                        if constexpr (std::is_same_v<NodeT, SumTerm> || std::is_same_v<NodeT, ProductTerm>)
                        {
                            return 0U;
                        }
                        else
                        {
                            return node.leaf_idx;
                        }
                    }, t
                    );
                    return leaf_grams[idx];
                }

                [[nodiscard]] bool ensure_nested(std::size_t lvl) const
                {
                    return self->ensure_rfp_nested_ok(nested, lvl, n, err);
                }

                [[nodiscard]] RfpMut<T> nested_level(std::size_t lvl) const noexcept
                {
                    return nested.rfp_level(lvl, n);
                }

                [[nodiscard]] bool fail_empty() const { return fail_empty_composite(err); }
            };

            return detail::eval_combine_rfp_tree<Term, T>(term, out, level_idx, Ops{this, leaf_grams, nested, err, n});
        }

        /// @brief 再帰フレームに `std::expected` を置かないよう、クロスリーフ項 1 つをアウトオブラインで評価する。
        /// @param[in] term リーフ AST ノード。
        /// @param[in] store 事前検証済みのクロス外部提供距離ストア。
        /// @param[in] x1 任意の左座標行列。
        /// @param[in] x2 任意の右座標行列。
        /// @param[in] col_begin @p store 内のクロス開始列インデックス（含む）。
        /// @param[in] col_end @p store 内のクロス終了列インデックス（含まない）。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] nested ネスト部分式用の多階層スクラッチワークスペース。
        /// @param[in] level_idx @p nested 内の現在の再帰深さ。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、@p err 書き込み後は false。
        [[nodiscard]] CXXGPR_NOINLINE bool eval_cross_leaf_step(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            NestedBuffers<T>& /*nested*/,
            std::size_t /*level_idx*/,
            std::optional<GprError>& err
        ) const
        {
            if (const auto* s = std::get_if<SuppliedScalarRef>(&term))
            {
                const MatrixRef<T> view = scalar_cross_view(s->slot_at, store);
                const MatrixRef<T> slice(&view(0U, col_begin), store.rows(), col_end - col_begin, view.col_stride());
                return capture_expected(detail::leaf_apply_cross_dist(leaves[s->leaf_idx], slice, out, false), err);
            }
            if (const auto* a = std::get_if<SuppliedArdRef>(&term))
            {
                eval_supplied_ard_cross_block(*a, store, col_begin, col_end, out);
                return true;
            }
            const auto& c = std::get<CoordLeafRef>(term);
            if (x1.has_value() && x2.has_value())
            {
                const KernelLeaf& kl = leaves[c.leaf_idx];
                return capture_expected(detail::leaf_apply_cross_points(kl, *x1, *x2, out, cached_ls[c.leaf_idx]), err);
            }
            const T val = std::holds_alternative<ConstantKernel>(leaves[c.leaf_idx])
                ? static_cast<T>(std::get<ConstantKernel>(leaves[c.leaf_idx]).constant())
                : T{0};
            for (std::size_t col = 0; col < out.cols(); ++col)
            {
                for (std::size_t row = 0; row < out.rows(); ++row)
                {
                    out(row, col) = val;
                }
            }
            return true;
        }

        /// @brief 再帰スタックフレームを最小に保つための `eval_term_cross_rec` 用不変コンテキスト。
        struct CrossEvalCtx
        {
            /// @brief 事前検証済みのクロス外部提供距離ストア。
            const CheckedDistanceStore<T>& store;
            /// @brief 任意の左座標行列。
            std::optional<MatrixRef<T>> x1;
            /// @brief 任意の右座標行列（全体または列範囲のスライス）。
            std::optional<MatrixRef<T>> x2;
            /// @brief @p store 内の開始列インデックス（含む）。
            std::size_t col_begin;
            /// @brief @p store 内の終了列インデックス（含まない）。
            std::size_t col_end;
            /// @brief ネスト合成ノード用の多階層ワークスペース。
            NestedBuffers<T>& nested;
            /// @brief アウトオブラインエラースロット。
            std::optional<GprError>& err;
        };

        /// @brief 階層あたりのスタックフレームサイズを最小化した `eval_term_cross` の再帰本体。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] scratch リーフ用スクラッチ行列。
        /// @param[in] level_idx @p ctx.nested 内の現在の再帰深さ。
        /// @param[in] ctx 不変のクロス評価コンテキスト。
        /// @return 成功時は true、@p ctx.err 書き込み後は false。
        [[nodiscard]] bool eval_term_cross_rec(
            const Term& term,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            std::size_t level_idx,
            const CrossEvalCtx& ctx
        ) const
        {
            return eval_tree_buf<MatrixMut<T>>(
                term, out, scratch, level_idx, ctx.nested, ctx.err, out.rows(), out.cols(),
                [this, &ctx](const Term& t, MatrixMut<T> dst, std::size_t lvl)
            {
                return eval_cross_leaf_step(
                    t, ctx.store, ctx.x1, ctx.x2, ctx.col_begin, ctx.col_end, dst, ctx.nested, lvl, ctx.err
                );
            }
            );
        }

        /// @brief クロスストアの列 `[col_begin, col_end)` 上でコンパイル済み項 @p term を評価する。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[in] store 事前検証済みのクロス外部提供距離ストア。
        /// @param[in] x1 任意の左座標行列。
        /// @param[in] x2 `[col_begin, col_end)` 用の任意の右座標スライス。
        /// @param[in] col_begin @p store 内の開始列インデックス（含む）。
        /// @param[in] col_end @p store 内の終了列インデックス（含まない）。
        /// @param[out] out 出力先のクロス共分散ブロックビュー。
        /// @param[in,out] scratch リーフ用スクラッチ行列。
        /// @param[in,out] nested 多階層ワークスペース。
        /// @param[in] level_idx @p nested 内の現在の再帰深さ。
        /// @return 成功時は空の expected、評価失敗時は構造化 @c GprError。
        [[nodiscard]] std::expected<void, GprError> eval_term_cross_block(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            std::optional<GprError> err;
            const CrossEvalCtx ctx{
                .store = store,
                .x1 = x1,
                .x2 = x2,
                .col_begin = col_begin,
                .col_end = col_end,
                .nested = nested,
                .err = err,
            };
            if (!eval_term_cross_rec(term, out, scratch, level_idx, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief 矩形クロス @c CheckedDistanceStore 上でコンパイル済み項 @p term を再帰的に評価する。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[in] store 事前検証済みのクロス外部提供距離ストア。
        /// @param[in] x1 任意の左座標行列。
        /// @param[in] x2 任意の右座標行列。
        /// @param[out] out 出力先のクロス共分散行列ビュー。
        /// @param[in,out] scratch リーフ用スクラッチ行列。
        /// @param[in,out] nested 多階層ワークスペース。
        /// @param[in] level_idx @p nested 内の現在の再帰深さ。
        /// @return 成功時は空の expected、評価失敗時は構造化 @c GprError。
        [[nodiscard]] std::expected<void, GprError> eval_term_cross(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::size_t level_idx
        ) const
        {
            return eval_term_cross_block(term, store, x1, x2, 0U, store.cols(), out, scratch, nested, level_idx);
        }

        /// @brief 正方下三角パネル `[col_begin, col_end)`、行 `[col_begin, n)` 上で外部提供 ARD リーフを
        /// @p out に評価する。
        /// @details @p store の下三角のみを対称的に読み取り、各列をインプレース変換する。
        /// @param[in] ref コンパイル済み外部提供 ARD リーフ参照。
        /// @param[in] store 事前検証済みの正方外部提供距離ストア。
        /// @param[in] col_begin 開始行および開始列インデックス（含む）。
        /// @param[in] cols_cur `[col_begin, col_end)` の列数。
        /// @param[out] out 出力先の `(n - col_begin) x cols_cur` パネルビュー。
        void eval_supplied_ard_square_block(
            const SuppliedArdRef& ref,
            const CheckedDistanceStore<T>& store,
            std::size_t col_begin,
            std::size_t cols_cur,
            MatrixMut<T> out
        ) const
        {
            const std::size_t n = store.rows();
            const std::size_t rows_cur = n - col_begin;
            if (n == 0U || cols_cur == 0U)
            {
                return;
            }
            const ArdSquareView ard = make_ard_square_view(store, ref.slot_at);
            const std::span<const double> ls(cached_ls[ref.leaf_idx]);
            const auto& leaf = leaves[ref.leaf_idx];
            const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
            const bool use_parallel = ((rows_cur * cols_cur) >= 65536U) && (cols_cur > 1U);
            auto run_block = [&ard, col_begin, n, cols_s, out, use_parallel](ArdWeightView<T> weights, auto&& slice_fn)
            {
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#else
                (void)use_parallel;
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    const std::size_t j = col_begin + c;
                    T* col_ptr = &out(0U, c);
                    std::fill_n(col_ptr, c, T{0});
                    const std::size_t len = n - j;
                    const std::size_t n1 = (n + 1U) / 2U;
                    const std::size_t k_contig = ((n & 1U) != 0U) ? n1 : (n / 2U);
                    if (j < k_contig)
                    {
                        const std::size_t off = detail::rfp_index(n, j, j);
                        detail::scale_set_slice(col_ptr + c, ard.packed.data() + off, weights[0U], len);
                        for (std::size_t m = 1U; m < weights.size(); ++m)
                        {
                            detail::axpy_slice(
                                col_ptr + c, ard.packed.data() + (m * ard.per_dim) + off, weights[m], len
                            );
                        }
                    }
                    else
                    {
                        const std::size_t lda = ((n & 1U) != 0U) ? n : (n + 1U);
                        const std::size_t off = detail::rfp_index(n, j, j);
                        const T* const src0 = ard.packed.data() + off;
                        const T w0 = weights[0U];
                        for (std::size_t r = 0U; r < len; ++r)
                        {
                            col_ptr[c + r] = src0[r * lda] * w0;
                        }
                        for (std::size_t m = 1U; m < weights.size(); ++m)
                        {
                            const T* const srcm = ard.packed.data() + (m * ard.per_dim) + off;
                            const T wm = weights[m];
                            for (std::size_t r = 0U; r < len; ++r)
                            {
                                col_ptr[c + r] += srcm[r * lda] * wm;
                            }
                        }
                    }
                    col_ptr[c] = T{0};
                    slice_fn(col_ptr + c, len);
                }
            };
            if (std::holds_alternative<RbfArdKernel>(leaf))
            {
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_block(weights, [](T* col_ptr, std::size_t len) noexcept {
                        detail::exp_scaled_nonpos_in_place(col_ptr, len, T{-0.5});
                    });
                }
                );
                return;
            }
            if (const auto* mat = std::get_if<MaternArdKernel>(&leaf))
            {
                const T c = static_cast<T>(matern_scale_sq_d(mat->nu()));
                const MaternNu nu = mat->nu();
                with_ard_inv_ell2<T>(
                    ls, T{1}, [&](ArdWeightView<T> weights)
                {
                    run_block(weights, [c, nu](T* col_ptr, std::size_t len) noexcept {
                        detail::matern_s2_in_place(col_ptr, len, c, nu);
                    });
                }
                );
                return;
            }
            const auto& rq = std::get<RationalQuadraticArdKernel>(leaf);
            const T alpha = static_cast<T>(rq.alpha());
            const T rq_scale = T{1} / (T{2} * alpha);
            with_ard_inv_ell2<T>(
                ls, rq_scale, [&](ArdWeightView<T> weights)
            {
                run_block(weights, [alpha](T* col_ptr, std::size_t len) noexcept {
                    transform_rq_slice_in_place(col_ptr, len, alpha);
                });
            }
            );
        }

        /// @brief 下三角の二乗距離 1 列を `dst_col` にコピーし、上三角隅要素をゼロクリアする。
        /// @param[in] packed 下三角パック形式の二乗距離スパン。
        /// @param[in] n 行列の一辺の長さ。
        /// @param[in] col_begin アクティブパネルの開始列インデックス。
        /// @param[in] c `[col_begin, col_end)` 内のローカル列オフセット。
        /// @param[out] dst_col 高さ `n - col_begin` の列バッファポインタ。
        /// @return `dst_col + c` から始まる有効な下三角要素数。
        [[nodiscard]] static std::size_t copy_scalar_lower_panel_col(
            std::span<const T> packed, std::size_t n, std::size_t col_begin, std::size_t c, T* dst_col
        ) noexcept
        {
            const std::size_t j = col_begin + c;
            std::fill_n(dst_col, c, T{0});
            const std::size_t lower_len = n - j;
            const std::size_t n1 = (n + 1U) / 2U;
            const std::size_t k_contig = ((n & 1U) != 0U) ? n1 : (n / 2U);
            const std::size_t diag_p = detail::rfp_index(n, j, j);
            if (j < k_contig)
            {
                std::copy_n(packed.data() + diag_p, lower_len, dst_col + c);
            }
            else
            {
                const std::size_t lda = ((n & 1U) != 0U) ? n : (n + 1U);
                const T* const src_col = packed.data() + diag_p;
                for (std::size_t r = 0U; r < lower_len; ++r)
                {
                    dst_col[c + r] = src_col[r * lda];
                }
            }
            return lower_len;
        }

        /// @brief 外部提供スカラー RBF または Matern リーフを単一の下三角パスで @p out に直接評価する。
        /// @param[in] leaf コンパイル済みカーネルリーフ variant。
        /// @param[in] packed 下三角パック形式の二乗距離スパン。
        /// @param[in] col_begin 開始行および開始列インデックス（含む）。
        /// @param[in] cols_cur `[col_begin, col_end)` の列数。
        /// @param[out] out 出力先の `(n - col_begin) x cols_cur` パネルビュー。
        /// @return 直接処理された場合は true、`leaf_apply_cross_dist` にフォールバックするリーフの場合は false。
        [[nodiscard]] bool eval_supplied_scalar_square_fast(
            const KernelLeaf& leaf,
            std::span<const T> packed,
            std::size_t col_begin,
            std::size_t cols_cur,
            MatrixMut<T> out
        ) const noexcept
        {
            const std::size_t rows_cur = out.rows();
            const std::size_t n = col_begin + rows_cur;
            const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
            [[maybe_unused]] const bool use_parallel = ((rows_cur * cols_cur) >= 65536U) && (cols_cur > 1U);

            if (const auto* rbf = std::get_if<RbfKernel>(&leaf))
            {
                const T ell = static_cast<T>(rbf->lengthscale());
                const T neg_inv_2l2 = -T{1} / (T{2} * ell * ell);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    T* const out_col = &out(0U, c);
                    const std::size_t lower_len = copy_scalar_lower_panel_col(packed, n, col_begin, c, out_col);
                    detail::exp_scaled_nonpos_in_place(out_col + c, lower_len, neg_inv_2l2);
                }
                return true;
            }
            if (const auto* mat = std::get_if<MaternKernel>(&leaf))
            {
                const T scale_sq = static_cast<T>(matern_scale_sq_d(mat->nu()))
                    / static_cast<T>(mat->lengthscale() * mat->lengthscale());
                const MaternNu nu = mat->nu();
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    T* const out_col = &out(0U, c);
                    const std::size_t lower_len = copy_scalar_lower_panel_col(packed, n, col_begin, c, out_col);
                    detail::matern_s2_in_place(out_col + c, lower_len, scale_sq, nu);
                }
                return true;
            }
            return false;
        }

        /// @brief 再帰スタックフレームを最小に保つための `eval_term_square_block_rec` 用不変コンテキスト。
        struct SquareBlockEvalCtx
        {
            /// @brief 事前検証済みの正方外部提供距離ストア。
            const CheckedDistanceStore<T>& store;
            /// @brief 行 `col_begin` から始まる任意の座標ビュー `(rows_cur, d)`。
            std::optional<MatrixRef<T>> x_rows;
            /// @brief 列 `[col_begin, col_end)` に対する任意の座標ビュー `(cols_cur, d)`。
            std::optional<MatrixRef<T>> x_cols;
            /// @brief 開始グローバル行・列インデックス（含む）。
            std::size_t col_begin;
            /// @brief アクティブ下三角パネルの行数（`n - col_begin`）。
            std::size_t rows_cur;
            /// @brief アクティブパネルの列数。
            std::size_t cols_cur;
            /// @brief ネスト合成およびカスタムノード用の多階層ワークスペース。
            NestedBuffers<T>& nested;
            /// @brief 連続した二乗距離パネルブロック用の拡張専用スクラッチベクタ。
            std::vector<T>& dist_block;
            /// @brief アウトオブラインエラースロット。
            std::optional<GprError>& err;
        };

        /// @brief 再帰フレームを最小に保つため、正方下三角パネルのリーフ項 1 つをアウトオブラインで評価する。
        /// @param[in] term リーフ AST ノード。
        /// @param[out] out 出力先の `rows_cur x cols_cur` パネルビュー。
        /// @param[in] level_idx `ctx.nested` 内の現在の再帰深さ。
        /// @param[in] ctx 不変の正方下三角パネル評価コンテキスト。
        /// @return 成功時は true、`ctx.err` 書き込み後は false。
        [[nodiscard]] CXXGPR_NOINLINE bool eval_square_block_leaf_step(
            const Term& term, MatrixMut<T> out, std::size_t /*level_idx*/, const SquareBlockEvalCtx& ctx
        ) const
        {
            const std::size_t n = ctx.store.rows();
            const std::size_t rows_cur = ctx.rows_cur;
            const std::size_t cols_cur = ctx.cols_cur;
            if (const auto* s = std::get_if<SuppliedScalarRef>(&term))
            {
                const std::span<const T> packed = scalar_square_packed(s->slot_at, ctx.store);
                if (eval_supplied_scalar_square_fast(leaves[s->leaf_idx], packed, ctx.col_begin, cols_cur, out))
                {
                    return true;
                }
                const std::size_t block_elems = rows_cur * cols_cur;
                if (ctx.dist_block.size() < block_elems)
                {
                    ctx.dist_block.resize(block_elems);
                }
                const auto cols_s = static_cast<std::ptrdiff_t>(cols_cur);
                [[maybe_unused]] const bool use_parallel = (block_elems >= 65536U) && (cols_cur > 1U);
#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (use_parallel)
#endif
                for (std::ptrdiff_t c_s = 0; c_s < cols_s; ++c_s)
                {
                    const auto c = static_cast<std::size_t>(c_s);
                    (void)copy_scalar_lower_panel_col(
                        packed, n, ctx.col_begin, c, ctx.dist_block.data() + (c * rows_cur)
                    );
                }
                const MatrixRef<T> dist_ref(ctx.dist_block.data(), rows_cur, cols_cur, rows_cur);
                return capture_expected(
                    detail::leaf_apply_cross_dist(leaves[s->leaf_idx], dist_ref, out, false), ctx.err
                );
            }
            if (const auto* a = std::get_if<SuppliedArdRef>(&term))
            {
                eval_supplied_ard_square_block(*a, ctx.store, ctx.col_begin, cols_cur, out);
                return true;
            }
            const auto& c = std::get<CoordLeafRef>(term);
            const KernelLeaf& kl = leaves[c.leaf_idx];
            if (const auto* ck = std::get_if<ConstantKernel>(&kl))
            {
                fill_region(out, static_cast<T>(ck->constant()));
                return true;
            }
            if (const auto* wk = std::get_if<WhiteKernel>(&kl))
            {
                fill_region(out, T{0});
                const T var = static_cast<T>(wk->variance());
                for (std::size_t col = 0U; col < cols_cur; ++col)
                {
                    out(col, col) = var;
                }
                return true;
            }
            if (ctx.x_rows.has_value() && ctx.x_cols.has_value())
            {
                return capture_expected(
                    detail::leaf_apply_cross_points(kl, *ctx.x_rows, *ctx.x_cols, out, cached_ls[c.leaf_idx], true),
                    ctx.err
                );
            }
            fill_region(out, T{0});
            return true;
        }

        /// @brief 階層あたりのスタックフレームサイズを最小化した `eval_term_square_block` の再帰本体。
        /// @param[in] term 評価対象のコンパイル済み AST ノード。
        /// @param[out] out 出力先の `n x cols_cur` ブロックビュー。
        /// @param[in,out] scratch 形状 `n x cols_cur` のリーフ用スクラッチビュー。
        /// @param[in] level_idx `ctx.nested` 内の現在の再帰深さ。
        /// @param[in] ctx 不変の正方列ブロック評価コンテキスト。
        /// @return 成功時は true、`ctx.err` 書き込み後は false。
        [[nodiscard]] bool eval_term_square_block_rec(
            const Term& term,
            const MatrixMut<T>& out,
            const MatrixMut<T>& scratch,
            std::size_t level_idx,
            const SquareBlockEvalCtx& ctx
        ) const
        {
            return eval_tree_buf<MatrixMut<T>>(
                term, out, scratch, level_idx, ctx.nested, ctx.err, out.rows(), out.cols(),
                [this, &ctx](const Term& t, MatrixMut<T> dst, std::size_t lvl)
            { return eval_square_block_leaf_step(t, dst, lvl, ctx); }
            );
        }

        /// @brief 正方下三角の列 `[col_begin, col_end)`、行 `[col_begin, n)` を @p out に評価する。
        /// @param[in] term コンパイル済みルート AST ノード。
        /// @param[in] store 事前検証済みの正方外部提供距離ストア。
        /// @param[in] x 任意の座標行列 `(n, d)`。
        /// @param[in] col_begin 開始行および開始列インデックス（含む）。
        /// @param[in] col_end 終了列インデックス（含まない）。
        /// @param[out] out 出力先の `(n - col_begin) x (col_end - col_begin)` パネルビュー。
        /// @param[in,out] scratch 同形状の非エイリアスなスクラッチビュー。
        /// @param[in,out] nested 事前確保済み中間バッファプール。
        /// @param[in,out] dist_block 拡張専用の二乗距離ブロックスクラッチベクタ。
        /// @return 成功時は空の expected、失敗時は `GprError`。
        [[nodiscard]] std::expected<void, GprError> eval_term_square_block(
            const Term& term,
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            std::size_t col_begin,
            std::size_t col_end,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested,
            std::vector<T>& dist_block
        ) const
        {
            const std::size_t n = store.rows();
            const std::size_t rows_cur = n - col_begin;
            const std::size_t cols_cur = col_end - col_begin;
            std::optional<MatrixRef<T>> x_rows_ref;
            std::optional<MatrixRef<T>> x_cols_ref;
            if (x.has_value())
            {
                const std::size_t d = x->cols();
                x_rows_ref = MatrixRef<T>(&(*x)(col_begin, 0U), rows_cur, d, x->col_stride());
                x_cols_ref = MatrixRef<T>(&(*x)(col_begin, 0U), cols_cur, d, x->col_stride());
            }
            std::optional<GprError> err;
            const SquareBlockEvalCtx ctx{
                .store = store,
                .x_rows = x_rows_ref,
                .x_cols = x_cols_ref,
                .col_begin = col_begin,
                .rows_cur = rows_cur,
                .cols_cur = cols_cur,
                .nested = nested,
                .dist_block = dist_block,
                .err = err,
            };
            if (!eval_term_square_block_rec(term, out, scratch, 0U, ctx))
            {
                return std::unexpected(
                    err.has_value() ? std::move(*err)
                                    : GprError::unsupported_kernel_operation("kernel evaluation failed")
                );
            }
            return {};
        }

        /// @brief 再帰フレームを最小に保つため、距離カーネル対角リーフ 1 つをアウトオブラインで評価する。
        /// @param[in] term リーフ AST ノード。
        /// @param[in] x 任意の座標行列。
        /// @param[out] out 出力対角スパン。
        /// @param[out] err 失敗時にエラーを設定する。
        /// @return 成功時は true、@p err 書き込み後は false。
        [[nodiscard]] CXXGPR_NOINLINE bool fill_diag_leaf_step(
            const Term& term, const std::optional<MatrixRef<T>>& x, std::span<T> out, std::optional<GprError>& err
        ) const
        {
            if (std::holds_alternative<SuppliedScalarRef>(term) || std::holds_alternative<SuppliedArdRef>(term))
            {
                std::fill(out.begin(), out.end(), T{1});
                return true;
            }
            const auto& c = std::get<CoordLeafRef>(term);
            if (x.has_value())
            {
                return capture_expected(
                    detail::leaf_fill_diag(leaves[c.leaf_idx], *x, out, cached_ls[c.leaf_idx]), err
                );
            }
            if (const auto* ck = std::get_if<ConstantKernel>(&leaves[c.leaf_idx]))
            {
                std::fill(out.begin(), out.end(), static_cast<T>(ck->constant()));
                return true;
            }
            const auto& wk = std::get<WhiteKernel>(leaves[c.leaf_idx]);
            std::fill(out.begin(), out.end(), static_cast<T>(wk.variance()));
            return true;
        }

        /// @brief 再帰スタックフレームを最小に保つための `eval_fill_diag_rec` 用不変コンテキスト。
        struct FillDiagCtx
        {
            /// @brief 座標ベースリーフ用の任意の座標行列。
            std::optional<MatrixRef<T>> x;
            /// @brief `level_idx * out.size()` で分割される平坦スクラッチベクタ。
            std::vector<T>& scratch_vec;
            /// @brief アウトオブラインエラースロット。
            std::optional<GprError>& err;
        };

        /// @brief 階層あたりのスタックフレームサイズを最小化した `eval_fill_diag` の再帰本体。
        /// @param[in] term 対角に沿って評価するコンパイル済み AST ノード。
        /// @param[out] out 長さ `n` の出力対角スパン。
        /// @param[in] level_idx `ctx.scratch_vec` 内の現在の再帰深さ。
        /// @param[in] ctx 不変の対角評価コンテキスト。
        /// @return 成功時は true、`ctx.err` 書き込み後は false。
        [[nodiscard]] bool eval_fill_diag_rec(
            const Term& term, std::span<T> out, std::size_t level_idx, const FillDiagCtx& ctx
        ) const
        {
            struct Ops
            {
                const Impl* self;
                const FillDiagCtx* ctx;

                [[nodiscard]] bool is_leaf(const Term& t) const noexcept { return is_leaf_term(t); }

                [[nodiscard]] bool is_sum(const Term& t) const noexcept { return std::holds_alternative<SumTerm>(t); }

                [[nodiscard]] const std::vector<Term>& children(const Term& t) const
                {
                    return is_sum(t) ? std::get<SumTerm>(t).terms : std::get<ProductTerm>(t).terms;
                }

                [[nodiscard]] bool eval_leaf(const Term& t, std::span<T> dst) const
                {
                    return self->fill_diag_leaf_step(t, ctx->x, dst, ctx->err);
                }

                [[nodiscard]] T* scratch_slice(std::size_t lvl, std::size_t n) const
                {
                    const std::size_t slice_offset = lvl * n;
                    if (ctx->scratch_vec.size() < slice_offset + n)
                    {
                        ctx->scratch_vec.resize(slice_offset + n);
                    }
                    return ctx->scratch_vec.data() + slice_offset;
                }

                [[nodiscard]] bool fail_empty() const { return fail_empty_composite(ctx->err); }
            };

            return detail::eval_kernel_diag_tree(term, out, level_idx, Ops{this, &ctx});
        }

        /// @brief コンパイル済み項 @p term の対角成分 $k(x_i, x_i)$ を @p out に再帰的に評価する。
        /// @param[in] term コンパイル済み AST ノード。
        /// @param[in] n 対角要素数。
        /// @param[in] x 座標ベースリーフ用の任意の座標行列。
        /// @param[out] out 長さ @p n の出力対角スパン。
        /// @param[in,out] scratch_vec @p level_idx * @p out.size() で分割される平坦スクラッチベクタ。
        /// @param[in] level_idx @p scratch_vec 内の現在の再帰深さ。
        /// @return 成功時は空の expected、評価失敗時は構造化 @c GprError。
        [[nodiscard]] std::expected<void, GprError> eval_fill_diag(
            const Term& term,
            std::size_t /*n*/,
            std::optional<MatrixRef<T>> x,
            std::span<T> out,
            std::vector<T>& scratch_vec,
            std::size_t level_idx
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

        /// @brief @c CheckedDistanceStore の検証・tidy 修復・パック確保を集約する内部ヘルパー。
        /// @details スロット対応・有限性・厳密または @c tidy_rel_tol_ 許容内の非負性と対称性、
        /// オーバーフロー検査付きの @c T へのスカラー縮小変換、およびキャッシュ効率の良いパッキングを強制する。
    };

    /// @brief `kernel_num_scalar_slots` を実行する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @return `kernel_num_scalar_slots` の計算結果。
    template <KernelScalarConcept T>
    std::size_t DistanceStoreBuilder::kernel_num_scalar_slots(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->num_scalar_slots;
    }

    /// @brief `kernel_num_ard_slots` を実行する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @return `kernel_num_ard_slots` の計算結果。
    template <KernelScalarConcept T>
    std::size_t DistanceStoreBuilder::kernel_num_ard_slots(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->num_ard_slots;
    }

    /// @brief 点行列の列数を @p kernel の座標リーフに対して検証する。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] cols 点行列の列数。
    /// @return 空の expected。ARD 座標リーフが別の次元数を要求する場合は DimensionMismatch。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::check_point_cols(
        const CompiledDistanceKernel<T>& kernel, std::size_t cols
    )
    {
        if (!kernel.impl_->has_coord_points)
        {
            return {};
        }
        return kernel.impl_->validate_ard_coord_dims(cols);
    }

    /// @brief 呼び出し側の拡張専用スクラッチベクタを用いてカーネル対角成分を @p out に評価する。
    /// @details CompiledDistanceKernel::fill_diag() と同一契約。@p scratch はネストサイズまで拡張されて
    /// 再利用されるため、同サイズ以下の @p n での反復呼び出しではメモリ確保を行わない。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] n 対角要素数。
    /// @param[in] x @p n 行の任意の点行列。
    /// @param[out] out 長さ @p n の出力先。
    /// @param[in,out] scratch 拡張専用スクラッチ領域。
    /// @return 空の expected、または GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::fill_diag_into(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t n,
        std::optional<MatrixRef<T>> x,
        std::span<T> out,
        std::vector<T>& scratch
    )
    {
        if (n == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto cnt = require_count(out.size(), n, "out"); !cnt.has_value())
        {
            return cnt;
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, n); !vp.has_value())
        {
            return vp;
        }
        const auto needed = checked_mul(kernel.impl_->nested_depth + 1U, n);
        if (!needed.has_value())
        {
            return std::unexpected(needed.error());
        }
        if (scratch.size() < *needed)
        {
            scratch.resize(*needed);
        }
        return kernel.impl_->eval_fill_diag(kernel.impl_->root, n, x, out, scratch, 0);
    }

    /// @brief @p kernel 内の平坦化されたカーネルリーフ数を返す。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @return 平坦化リーフ数。
    template <KernelScalarConcept T>
    [[nodiscard]] std::size_t DistanceStoreBuilder::num_leaves(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->leaves.size();
    }

    /// @brief @p kernel 内の ARD カーネルリーフ数を返す。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @return ARD カーネルリーフ数。
    template <KernelScalarConcept T>
    [[nodiscard]] std::size_t DistanceStoreBuilder::ard_leaf_count(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return kernel.impl_->ard_leaf_count;
    }

    /// @brief リーフごとの ARD 次元数を返す（非 ARD リーフは `0`）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @return リーフインデックスで添字付けされたリーフ別 ARD 座標/スロット次元数のスパン。
    template <KernelScalarConcept T>
    [[nodiscard]] std::span<const std::size_t> DistanceStoreBuilder::ard_dims_per_leaf(
        const CompiledDistanceKernel<T>& kernel
    ) noexcept
    {
        return kernel.impl_->leaf_dims;
    }

    /// @brief グローバルハイパーパラメータインデックス @p param_idx を所有リーフインデックスへ写像する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @param[in] param_idx 0 始まりのグローバルハイパーパラメータインデックス。
    /// @return 0 始まりの所有リーフインデックス、またはインデックス範囲外エラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<std::size_t, GprError> DistanceStoreBuilder::leaf_index_for_param(
        const CompiledDistanceKernel<T>& kernel, std::size_t param_idx
    )
    {
        if (param_idx >= kernel.impl_->bindings.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel parameter index out of range"));
        }
        return kernel.impl_->bindings[param_idx].leaf_id;
    }

    /// @brief 正方下三角の訓練グラム列 `[col_begin, col_end)`、行 `[col_begin, n)` を
    /// @p out に評価する。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @param[in] store 事前検証済みの正方外部提供距離ストア。
    /// @param[in] x `WithPoints` リーフ用の任意の訓練座標 `(n, d)`。
    /// @param[in] col_begin `[0, store.rows())` 内の開始行・列インデックス（含む）。
    /// @param[in] col_end `(col_begin, store.rows()]` 内の終了列インデックス（含まない）。
    /// @param[out] out 出力先の `(n - col_begin) x (col_end - col_begin)` パネルビュー。
    /// @param[in,out] scratch 非エイリアスな `(n - col_begin) x (col_end - col_begin)` スクラッチビュー。
    /// @param[in,out] nested 事前確保済み中間バッファプール。
    /// @param[in,out] dist_block 拡張専用の二乗距離ブロックスクラッチベクタ。
    /// @return 成功時は空の expected、失敗時は検証・ワークスペース・評価エラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_square_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested,
        std::vector<T>& dist_block
    )
    {
        if (!store.impl_ || store.rows() == 0U || store.cols() == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (store.impl_->kernel_slots != kernel.impl_->slots)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (!store.impl_->square)
        {
            return std::unexpected(GprError::unsupported_kernel_operation("expected square training distance store"));
        }
        if (col_begin >= col_end || col_end > store.rows())
        {
            return std::unexpected(GprError::index_out_of_range("square column block range out of bounds"));
        }
        const std::size_t rows_cur = store.rows() - col_begin;
        const std::size_t cols_cur = col_end - col_begin;
        if (out.rows() != rows_cur || out.cols() != cols_cur)
        {
            return std::unexpected(GprError::length_mismatch("output block shape mismatch"));
        }
        if (auto sc = require_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return kernel.impl_->eval_term_square_block(
            kernel.impl_->root, store, x, col_begin, col_end, out, scratch, nested, dist_block
        );
    }

    /// @brief 任意のインクリメンタル ARD s^2 キャッシュ付きで 1 つのカーネルリーフを RFP ストレージに評価する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] kernel リーフを所有するコンパイル済み距離カーネル。
    /// @param[in] leaf_idx @p kernel 内のリーフインデックス。
    /// @param[in] store 事前検証済みの正方 CheckedDistanceStore。
    /// @param[in] x 座標ベースリーフ用の任意の座標行列。
    /// @param[out] out 出力先の正方 RFP バッファ。
    /// @param[in,out] nested 呼び出し側所有のネストスクラッチバッファ。
    /// @param[in,out] ard_s2_cache RFP ストレージ内のキャッシュ済み ARD スケール済み二乗距離。
    /// @param[in,out] prev_ls @p ard_s2_cache に対応する長さスケールベクタ。
    /// @param[in,out] s2_valid @p ard_s2_cache の有効フラグ。
    /// @param[in,out] inc_steps インクリメンタル差分ステップカウンタ。
    /// @param[in] commit_s2 更新されたベースライン s^2 と長さスケールをインプレースでコミットするかどうか。
    /// @return 成功時は空の expected、不正インデックスまたは評価失敗時は GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_leaf_incremental_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    )
    {
        if (leaf_idx >= kernel.impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (auto vs = kernel.impl_->validate_store_rfp(store, out.order()); !vs.has_value())
        {
            return vs;
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return kernel.impl_->eval_leaf_incremental_rfp(
            leaf_idx, store, x, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief 受理されたパラメータステップの後に、1 つのリーフに対する ARD s^2 RFP
    /// ベースラインをコミットまたは再構築する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] kernel リーフを所有するコンパイル済み距離カーネル。
    /// @param[in] leaf_idx @p kernel 内のリーフインデックス。
    /// @param[in] store 事前検証済みの正方 CheckedDistanceStore。
    /// @param[in] x 座標ベースリーフ用の任意の座標行列。
    /// @param[in,out] ard_s2_cache RFP ストレージ内のキャッシュ済み ARD スケール済み二乗距離。
    /// @param[in,out] prev_ls @p ard_s2_cache に対応する長さスケールベクタ。
    /// @param[in,out] s2_valid @p ard_s2_cache の有効フラグ。
    /// @param[in,out] inc_steps インクリメンタル差分ステップカウンタ。
    /// @return 成功時は空の expected、不正インデックスまたは入力不一致時は GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::commit_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    )
    {
        if (leaf_idx >= kernel.impl_->leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (store.rows() == 0U || store.cols() == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto vp = kernel.impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return kernel.impl_->commit_leaf_ard_s2_rfp_impl(
            leaf_idx, store, x, ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief RFP ストレージ内の事前評価済みリーフグラム行列を結合して合成カーネル行列を構築する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] kernel 合成式を定義するコンパイル済み距離カーネル。
    /// @param[in] leaf_grams リーフ順に並んだ事前評価済み RFP リーフグラムビューのスパン。
    /// @param[out] out 出力先の正方 RFP バッファ。
    /// @param[in,out] scratch @p out と同次数の非エイリアスな一時 RFP バッファ。
    /// @param[in,out] nested 呼び出し側所有のネスト RFP バッファプール。
    /// @return 成功時は空の expected、形状不一致またはワークスペースエラー時は GprError。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::combine_from_leaf_grams_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::span<const RfpRef<T>> leaf_grams,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        if (out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (leaf_grams.size() != kernel.impl_->leaves.size())
        {
            return std::unexpected(GprError::length_mismatch("leaf gram combine shape mismatch"));
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        for (const auto& g : leaf_grams)
        {
            if (g.order() != out.order() || g.data() == nullptr)
            {
                return std::unexpected(GprError::length_mismatch("leaf gram order mismatch"));
            }
        }
        std::optional<GprError> err;
        if (!kernel.impl_->eval_combine_term_rfp_rec(kernel.impl_->root, leaf_grams, out, scratch, nested, 0U, err))
        {
            return std::unexpected(
                err.has_value() ? std::move(*err) : GprError::unsupported_kernel_operation("leaf gram combine failed")
            );
        }
        return {};
    }

    /// @brief 矩形クロスグラム行列の列 `[col_begin, col_end)` を @p out に評価する。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @param[in] store 事前検証済みの矩形クロスストア。
    /// @param[in] x1 任意の訓練座標行列 `n x d`。
    /// @param[in] x2_block 任意のクエリ座標ブロック `(col_end - col_begin) x d`。
    /// @param[in] col_begin `[0, store.cols())` 内の開始列インデックス（含む）。
    /// @param[in] col_end `(col_begin, store.cols()]` 内の終了列インデックス（含まない）。
    /// @param[out] out 出力先の `n x (col_end - col_begin)` ブロックビュー。
    /// @param[in,out] scratch 非エイリアスな `n x (col_end - col_begin)` スクラッチビュー。
    /// @param[in,out] nested 事前確保済み中間バッファプール。
    /// @return 成功時は空の expected、失敗時は検証・ワークスペース・評価エラー。
    template <KernelScalarConcept T>
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_cross_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        if (!store.impl_ || store.rows() == 0U || store.cols() == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (store.impl_->kernel_slots != kernel.impl_->slots)
        {
            return std::unexpected(
                GprError::unsupported_kernel_operation("distance store does not match this kernel's slots")
            );
        }
        if (store.impl_->square)
        {
            return std::unexpected(GprError::unsupported_kernel_operation("expected rectangular cross distance store"));
        }
        if (col_begin >= col_end || col_end > store.cols())
        {
            return std::unexpected(GprError::index_out_of_range("cross column block range out of bounds"));
        }
        const std::size_t cols_cur = col_end - col_begin;
        if (out.rows() != store.rows() || out.cols() != cols_cur)
        {
            return std::unexpected(GprError::length_mismatch("output block shape mismatch"));
        }
        if (auto sc = require_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vp1 = kernel.impl_->validate_optional_points(x1, store.rows()); !vp1.has_value())
        {
            return vp1;
        }
        if (auto vp2 = kernel.impl_->validate_optional_points(x2_block, cols_cur); !vp2.has_value())
        {
            return vp2;
        }
        if (x1.has_value() && x2_block.has_value() && x1->cols() != x2_block->cols())
        {
            return std::unexpected(GprError::dimension_mismatch(x2_block->cols(), x1->cols()));
        }
        return kernel.impl_->eval_term_cross_block(
            kernel.impl_->root, store, x1, x2_block, col_begin, col_end, out, scratch, nested, 0U
        );
    }

    // --- CompiledDistanceKernel<T> ---

    /// @brief コンパイル済み PIMPL 状態から @c CompiledDistanceKernel を構築する。
    /// @tparam T スカラー評価型（@c double または @c float）。

    /// @brief `CompiledDistanceKernel` インスタンスを構築する。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] impl `impl` パラメータ。
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>::CompiledDistanceKernel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl))
    {
    }

    /// @brief @c CompiledDistanceKernel インスタンスを破棄する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    template <KernelScalarConcept T> CompiledDistanceKernel<T>::~CompiledDistanceKernel() = default;

    /// @brief `CompiledDistanceKernel<T>` をムーブ構築する。
    /// @details リーフやスロット記述子をコピーせず、内部 `Impl` ポインタの所有権を移譲する。
    /// デフォルトのムーブが所有ポインタを破棄・再配置できるよう、`CompiledDistanceKernel<T>::Impl` が
    /// 完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other ムーブ元のコンパイル済み距離カーネル。
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>::CompiledDistanceKernel(CompiledDistanceKernel&& other) noexcept = default;

    /// @brief `CompiledDistanceKernel<T>` をムーブ代入する。
    /// @details 内部 `Impl` ポインタの所有権を移譲する。`CompiledDistanceKernel<T>::Impl` が
    /// 完全型である箇所でアウトオブライン定義される。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] other ムーブ元のコンパイル済み距離カーネル。
    /// @return `*this` への参照。
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>& CompiledDistanceKernel<T>::operator=(CompiledDistanceKernel&& other) noexcept = default;

    /// @brief コンパイル済み PIMPL 状態を複製して @c CompiledDistanceKernel をディープコピーする。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] other コピー元のコンパイル済みカーネルインスタンス。
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>::CompiledDistanceKernel(const CompiledDistanceKernel& other) :
        impl_(std::make_unique<Impl>(*other.impl_))
    {
    }

    /// @brief @p other の PIMPL 状態をディープコピーしてこのコンパイル済みカーネルに代入する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] other コピー元のコンパイル済みカーネルインスタンス。
    /// @return @c *this への参照。
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T>& CompiledDistanceKernel<T>::operator=(const CompiledDistanceKernel& other)
    {
        if (this != &other)
        {
            impl_ = std::make_unique<Impl>(*other.impl_);
        }
        return *this;
    }

    /// @brief このシンボリックな距離カーネル式を平坦化評価 IR へコンパイルする。
    /// @details スロット記述子を収集し、先行順走査により連続したリーフハイパーパラメータ束縛を割り当て、
    /// 必要なネストスクラッチ深さを計算し、ARD 長さスケールベクタをキャッシュする。
    /// @tparam Mode 距離モードタグ（@c DistanceOnly または @c WithPoints）。
    /// @tparam T 対象のスカラー評価精度（@c double または @c float）。
    /// @return ワークスペース再利用評価に対応した不変トポロジの @c CompiledDistanceKernel。
    template <DistanceModeConcept Mode>
    template <KernelScalarConcept T>
    CompiledDistanceKernel<T> DistanceKernel<Mode>::compile() const
    {
        auto impl = std::make_unique<typename CompiledDistanceKernel<T>::Impl>();
        impl->slots = slots();
        impl->num_scalar_slots = num_scalar_slots();
        impl->num_ard_slots = num_ard_slots();
        std::size_t next_param = 0;
        impl->root = CompiledDistanceKernel<T>::Impl::template compile_node<Mode>(*root_, *impl, next_param);
        impl->nested_depth = CompiledDistanceKernel<T>::Impl::compute_nested_depth(impl->root);
        impl->refresh_cached_ls();
        impl->build_leaf_metadata();
        return CompiledDistanceKernel<T>(std::move(impl));
    }

    /// @brief 全カーネルリーフにわたる平坦化ハイパーパラメータの総数を返す。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @return ハイパーパラメータ総数。
    template <KernelScalarConcept T> std::size_t CompiledDistanceKernel<T>::num_params() const noexcept
    {
        return impl_->bindings.size();
    }

    /// @brief このコンパイル済み式に含まれる平坦化リーフカーネル数を返す。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @return リーフ総数。
    template <KernelScalarConcept T> std::size_t CompiledDistanceKernel<T>::num_leaves() const noexcept
    {
        return impl_->leaves.size();
    }

    /// @brief 評価に非 null の点座標行列が必要かどうかを報告する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @return 座標依存リーフ（@c Constant および @c White を除く）が存在する場合は @c true。
    template <KernelScalarConcept T> bool CompiledDistanceKernel<T>::requires_points() const noexcept
    {
        return impl_->has_coord_points;
    }

    /// @brief ゼロアロケーション評価に必要な最小 @c NestedBuffers 深さを返す。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @return 必要なネストスクラッチ行列数。
    template <KernelScalarConcept T> std::size_t CompiledDistanceKernel<T>::nested_depth() const noexcept
    {
        return impl_->nested_depth;
    }

    /// @brief 最大 @p rows 行 @p cols 列の行列に対応する再利用可能 @c NestedBuffers スクラッチプールを確保する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] rows 1 スクラッチバッファあたりに必要な最大行容量。
    /// @param[in] cols 1 スクラッチバッファあたりに必要な最大列容量。
    /// @return @c nested_depth() に合わせた事前サイズ確保済みの @c NestedBuffers ワークスペース。
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledDistanceKernel<T>::make_nested_buffers(std::size_t rows, std::size_t cols) const
    {
        return NestedBuffers<T>(impl_->nested_depth, rows, cols);
    }

    /// @brief 次数 @p order 向けのネスト RFP（および必要に応じ密 Custom フォールバック）スクラッチバッファを確保する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] order 正方グラム行列の次数 n。
    /// @return RFP @c apply 呼び出しにそのまま使えるサイズ確保済み @c NestedBuffers<T>。
    template <KernelScalarConcept T>
    NestedBuffers<T> CompiledDistanceKernel<T>::make_rfp_nested_buffers(std::size_t order) const
    {
        NestedBuffers<T> nested;
        nested.resize_rfp(impl_->nested_depth, order);
        return nested;
    }

    /// @brief 平坦化されたすべてのリーフハイパーパラメータを @c parameter_bindings() 順で @p out にコピーする。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[out] out 長さ @c num_params() の出力先スパン。
    /// @return 成功時は空の expected、長さ不一致時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return cnt;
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

    /// @brief @p params から全リーフハイパーパラメータをアトミックに検証・更新する。
    /// @details 不正値があっても @c *this が変更されないよう一時リーフベクタに適用してからコミットし、
    /// その後キャッシュ済み ARD 長さスケールを更新する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] params 長さ @c num_params() の入力パラメータスパン。
    /// @return 成功時は空の expected、長さ不一致または定義域外パラメータ時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::set_params(std::span<const double> params)
    {
        if (auto res = detail::set_leaves_params_atomic(impl_->leaves, params, impl_->bindings.size());
            !res.has_value())
        {
            return res;
        }
        impl_->refresh_cached_ls();
        return {};
    }

    /// @brief パラメータごとの最適化区間境界を @c parameter_bindings() 順で @p out に書き込む。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[out] out 長さ @c num_params() の @c Interval 境界出力先スパン。
    /// @return 成功時は空の expected、スパン長不一致時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), impl_->bindings.size(), "out"); !cnt.has_value())
        {
            return cnt;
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

    /// @brief
    /// 各グローバルハイパーパラメータインデックスを所属リーフとローカルインデックスに結び付けるメタデータを返す。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @return 順序付きパラメータ束縛ベクタへの const 参照。
    template <KernelScalarConcept T>
    const std::vector<ParameterBinding>& CompiledDistanceKernel<T>::parameter_bindings() const noexcept
    {
        return impl_->bindings;
    }

    /// @brief このコンパイル済みカーネルが必要とする外部提供距離スロット記述子を返す。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @return カーネルのスロット記述子への const 参照。
    template <KernelScalarConcept T>
    const std::vector<SlotDescriptor>& CompiledDistanceKernel<T>::slots() const noexcept
    {
        return impl_->slots;
    }

    /// @brief @p source 内の正方訓練距離行列を検証・パックして @c CheckedDistanceStore を構築する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] source このカーネルのスロットに対応する未検証の外部提供距離行列。
    /// @return 成功時は検証済みの正方 @c CheckedDistanceStore、検証失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<CheckedDistanceStore<T>, GprError> CompiledDistanceKernel<T>::prepare_square(
        const DistanceSource& source
    ) const
    {
        return DistanceStoreBuilder::build<T>(*this, source, true);
    }

    /// @brief @p source 内の矩形クロス距離行列を検証・コピーして @c CheckedDistanceStore を構築する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] source このカーネルのスロットに対応する未検証のクロス外部提供距離行列。
    /// @return 成功時は検証済みの矩形 @c CheckedDistanceStore、検証失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<CheckedDistanceStore<T>, GprError> CompiledDistanceKernel<T>::prepare_cross(
        const DistanceSource& source
    ) const
    {
        return DistanceStoreBuilder::build<T>(*this, source, false);
    }

    /// @brief 呼び出し側提供のワークスペースバッファを用いて正方対称カーネル行列を RFP ストレージへ評価する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] store このカーネルのスロットに一致する事前検証済みの正方 @c CheckedDistanceStore。
    /// @param[in] x 行数が @c store.rows() に一致する任意の座標行列。
    /// @param[out] out 対称カーネル要素を受け取る出力先の正方 RFP バッファ。
    /// @param[in,out] scratch @p out と同次数の非エイリアスな一時 RFP バッファ。
    /// @param[in,out] nested 呼び出し側所有のネストスクラッチバッファプール。
    /// @return 成功時は空の expected、検証またはワークスペース不一致時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply(
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto vs = impl_->validate_store_rfp(store, out.order()); !vs.has_value())
        {
            return vs;
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vp = impl_->validate_optional_points(x, store.rows()); !vp.has_value())
        {
            return vp;
        }
        return impl_->eval_term_square_rfp(impl_->root, store, x, out, scratch, nested);
    }

    /// @brief 一時ネストワークスペースを用いて正方対称カーネル行列を RFP ストレージへ評価する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] store このカーネルのスロットに一致する事前検証済みの正方 @c CheckedDistanceStore。
    /// @param[in] x 行数が @c store.rows() に一致する任意の座標行列。
    /// @param[out] out 対称カーネル要素を受け取る出力先の正方 RFP バッファ。
    /// @param[in,out] scratch @p out と同次数の非エイリアスな一時 RFP バッファ。
    /// @return 成功時は空の expected、検証不一致時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply(
        const CheckedDistanceStore<T>& store, std::optional<MatrixRef<T>> x, RfpMut<T> out, RfpMut<T> scratch
    ) const
    {
        auto nested = make_rfp_nested_buffers(out.order());
        return apply(store, x, out, scratch, nested);
    }

    /// @brief 呼び出し側提供のワークスペースバッファを用いて矩形クロス共分散行列を評価する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] store このカーネルのスロットに一致する事前検証済みの矩形クロス @c CheckedDistanceStore。
    /// @param[in] x1 行数 @c store.rows() の任意の左座標行列。
    /// @param[in] x2 行数 @c store.cols() の任意の右座標行列。
    /// @param[out] out カーネル要素を受け取る出力 @c store.rows() x @c store.cols() 行列ビュー。
    /// @param[in,out] scratch @p out と同形状の非エイリアスな一時行列。
    /// @param[in,out] nested 呼び出し側所有のネスト評価スクラッチプール。
    /// @return 成功時は空の expected、次元・形状・ワークスペース不一致時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply_cross(
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    ) const
    {
        if (auto sc = require_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        if (auto vs = impl_->validate_store(store, false, out.as_ref()); !vs.has_value())
        {
            return vs;
        }
        if (auto vp1 = impl_->validate_optional_points(x1, store.rows()); !vp1.has_value())
        {
            return vp1;
        }
        if (auto vp2 = impl_->validate_optional_points(x2, store.cols()); !vp2.has_value())
        {
            return vp2;
        }
        if (x1.has_value() && x2.has_value() && x1->cols() != x2->cols())
        {
            return std::unexpected(GprError::dimension_mismatch(x2->cols(), x1->cols()));
        }
        return impl_->eval_term_cross(impl_->root, store, x1, x2, out, scratch, nested, 0);
    }

    /// @brief 内部確保した @c NestedBuffers プールを用いて矩形クロス共分散行列を評価する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] store このカーネルのスロットに一致する事前検証済みの矩形クロス @c CheckedDistanceStore。
    /// @param[in] x1 行数 @c store.rows() の任意の左座標行列。
    /// @param[in] x2 行数 @c store.cols() の任意の右座標行列。
    /// @param[out] out カーネル要素を受け取る出力 @c store.rows() x @c store.cols() 行列ビュー。
    /// @param[in,out] scratch @p out と同形状の非エイリアスな一時行列。
    /// @return 成功時は空の expected、検証失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::apply_cross(
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2,
        MatrixMut<T> out,
        MatrixMut<T> scratch
    ) const
    {
        auto nested = make_nested_buffers(out.rows(), out.cols());
        return apply_cross(store, x1, x2, out, scratch, nested);
    }

    /// @brief @p n 点に対するカーネル対角ベクトル $\mathrm{diag}(K(X, X))$ を評価する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] n 計算する対角要素数（非ゼロであること）。
    /// @param[in] x 座標リーフが要求する場合の @p n 行の任意の点座標行列。
    /// @param[out] out 自己カーネル分散を受け取る長さ @p n の出力先スパン。
    /// @return 成功時は空の expected、空入力・形状不一致・点欠落時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> CompiledDistanceKernel<T>::fill_diag(
        std::size_t n, std::optional<MatrixRef<T>> x, std::span<T> out
    ) const
    {
        std::vector<T> scratch_vec;
        return DistanceStoreBuilder::fill_diag_into(*this, n, x, out, scratch_vec);
    }

    /// @brief `check_distance_point_cols` を実行する。
    /// @return 空の expected、または DimensionMismatch。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] cols 対象行列の列数。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::check_distance_point_cols(
        const CompiledDistanceKernel<T>& kernel, std::size_t cols
    )
    {
        return DistanceStoreBuilder::check_point_cols(kernel, cols);
    }

    /// @brief テーブル値を再利用可能ストアへ検証格納する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済みカーネル。
    /// @param[in] source 検証対象の供給データ。
    /// @param[in] shape 構造検査から得た形状。
    /// @param[in] is_square 正方ストアなら true。

    /// @brief `fill_distance_diag` を実行する。
    /// @return 空の expected、または GprError。
    /// @tparam T 評価スカラー型（`double` または `float`）。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[in,out] out 計算結果の書き込み先出力バッファ。
    /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::fill_distance_diag(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t n,
        std::optional<MatrixRef<T>> x,
        std::span<T> out,
        std::vector<T>& scratch
    )
    {
        return DistanceStoreBuilder::fill_diag_into(kernel, n, x, out, scratch);
    }

    /// @brief コンパイル済みリーフ数を返す（distance_store.hpp を参照）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @return `kernel` 内の平坦化リーフ数。
    template <KernelScalarConcept T>
    std::size_t detail::distance_num_leaves(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return DistanceStoreBuilder::num_leaves(kernel);
    }

    /// @brief コンパイル済み ARD リーフ数を返す（distance_store.hpp を参照）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @return `kernel` 内の ARD リーフ数。
    template <KernelScalarConcept T>
    std::size_t detail::distance_ard_leaf_count(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return DistanceStoreBuilder::ard_leaf_count(kernel);
    }

    /// @brief リーフごとの ARD 次元数を返す（distance_store.hpp を参照）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @return リーフごとの ARD 次元数（非 ARD リーフは `0`）。
    template <KernelScalarConcept T>
    std::span<const std::size_t> detail::distance_ard_dims_per_leaf(const CompiledDistanceKernel<T>& kernel) noexcept
    {
        return DistanceStoreBuilder::ard_dims_per_leaf(kernel);
    }

    /// @brief グローバルハイパーパラメータインデックスを所有リーフインデックスへ写像する（distance_store.hpp を参照）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @param[in] param_idx 0 始まりのグローバルハイパーパラメータインデックス。
    /// @return 0 始まりの所有リーフインデックス、またはインデックス範囲外エラー。
    template <KernelScalarConcept T>
    std::expected<std::size_t, GprError> detail::distance_leaf_index_for_param(
        const CompiledDistanceKernel<T>& kernel, std::size_t param_idx
    )
    {
        return DistanceStoreBuilder::leaf_index_for_param(kernel, param_idx);
    }

    namespace
    {
        /// @brief Matérn 滑らかさパラメータに対応する二次スケール係数を返す。
        /// @param[in] nu Matérn 次数列挙値。
        /// @return 1/2 のとき 1.0、3/2 のとき 3.0、5/2 のとき 5.0。
        [[nodiscard]] constexpr double matern_scale_c_f64(MaternNu nu) noexcept
        {
            if (nu == MaternNu::OneHalf)
            {
                return 1.0;
            }
            if (nu == MaternNu::ThreeHalves)
            {
                return 3.0;
            }
            return 5.0;
        }

        /// @brief 64 次元固定スタックタイルで重み付き二乗距離スライスを動的確保ゼロで累算する。
        /// @tparam VecT 次元ごとの `MatrixRef<double>` または `MatrixRef<float>` 配列型。
        /// @param[out] dst_ptr 出力先スライスポインタ（長さ `len`）。
        /// @param[in] vec 次元ごとの距離行列配列。
        /// @param[in] row_begin 参照開始行インデックス。
        /// @param[in] col_idx 参照列インデックス。
        /// @param[in] len スライス要素数。
        /// @param[in] ls 長さスケール配列（長さ `dims`）。
        template <typename VecT>
        void accum_ard_source_slice_tiled(
            double* dst_ptr,
            const VecT& vec,
            std::size_t row_begin,
            std::size_t col_idx,
            std::size_t len,
            std::span<const double> ls
        ) noexcept
        {
            constexpr std::size_t k_tile = 64U;
            const std::size_t dims = ls.size();
            using ElemT = std::remove_const_t<std::remove_reference_t<decltype(vec[0](0U, 0U))>>;
            for (std::size_t m_base = 0U; m_base < dims; m_base += k_tile)
            {
                const std::size_t tile_n = std::min(k_tile, dims - m_base);
                std::array<double, k_tile> w_tile{};
                for (std::size_t t = 0U; t < tile_n; ++t)
                {
                    const double ell = ls[m_base + t];
                    w_tile[t] = 1.0 / (ell * ell);
                }
                if constexpr (std::is_same_v<ElemT, double>)
                {
                    std::size_t t = 0U;
                    if (m_base == 0U)
                    {
                        detail::scale_set_slice(dst_ptr, &vec[0U](row_begin, col_idx), w_tile[0U], len);
                        t = 1U;
                    }
                    for (; t + 4U <= tile_n; t += 4U)
                    {
                        const std::size_t m = m_base + t;
                        detail::axpy_slice_4(
                            dst_ptr, &vec[m](row_begin, col_idx), w_tile[t], &vec[m + 1U](row_begin, col_idx),
                            w_tile[t + 1U], &vec[m + 2U](row_begin, col_idx), w_tile[t + 2U],
                            &vec[m + 3U](row_begin, col_idx), w_tile[t + 3U], len
                        );
                    }
                    for (; t < tile_n; ++t)
                    {
                        detail::axpy_slice(dst_ptr, &vec[m_base + t](row_begin, col_idx), w_tile[t], len);
                    }
                }
                else
                {
                    std::size_t t = 0U;
                    if (m_base == 0U)
                    {
                        const float* const src0 = &vec[0U](row_begin, col_idx);
                        const double w0 = w_tile[0U];
                        for (std::size_t k = 0U; k < len; ++k)
                        {
                            dst_ptr[k] = static_cast<double>(src0[k]) * w0;
                        }
                        t = 1U;
                    }
                    for (; t < tile_n; ++t)
                    {
                        const float* const srcm = &vec[m_base + t](row_begin, col_idx);
                        const double wm = w_tile[t];
                        for (std::size_t k = 0U; k < len; ++k)
                        {
                            dst_ptr[k] += static_cast<double>(srcm[k]) * wm;
                        }
                    }
                }
            }
        }
    }  // namespace

    /// @brief 検証済み正方 `DistanceSource`（tidy 無効）から直接 RFP グラム行列をゼロコピー評価する。
    /// @param[in] kernel コンパイル済み倍精度距離カーネル。
    /// @param[in] source 呼び出し元提供の正方距離ソース。
    /// @param[in] x 任意の学習点座標ビュー。
    /// @param[out] out 出力 RFP グラム行列。
    /// @param[in,out] scratch スクラッチ RFP 行列。
    /// @param[in,out] nested ネストバッファプール。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_source_rfp(
        const CompiledDistanceKernel<double>& kernel,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x,
        RfpMut<double> out,
        RfpMut<double> scratch,
        NestedBuffers<double>& nested
    )
    {
        const std::size_t n = out.order();
        if (n == 0U || out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto sc = detail::require_rfp_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        const auto& impl = *kernel.impl_;
        if (auto vp = impl.validate_optional_points(x, n); !vp.has_value())
        {
            return vp;
        }

        const auto n_s = static_cast<std::ptrdiff_t>(n);
        std::optional<GprError> err;
        const bool ok = impl.eval_tree_buf(
            impl.root, out, scratch, 0U, nested, err, n, n,
            [&](const CompiledDistanceKernel<double>::Impl::Term& term, RfpMut<double> dst,
                std::size_t /*level*/) -> bool
        {
            using ImplT = CompiledDistanceKernel<double>::Impl;
            if (const auto* s = std::get_if<ImplT::SuppliedScalarRef>(&term))
            {
                const SlotId target_id = impl.slots[s->slot_at].id;
                const auto it = std::ranges::find_if(source.scalars_, [target_id](const auto& e) noexcept {
                    return e.slot == target_id;
                });
                if (it == source.scalars_.end())
                {
                    err = GprError::distance_slot(SlotErrorKind::Missing, s->slot_at);
                    return false;
                }
                return std::visit(
                    [&](const auto& mat) -> bool
                {
                    using ElemT = std::remove_const_t<std::remove_reference_t<decltype(mat(0U, 0U))>>;
                    if constexpr (std::is_same_v<ElemT, double>)
                    {
                        auto res = detail::leaf_apply_dist_rfp(impl.leaves[s->leaf_idx], mat, dst, false, true);
                        if (!res.has_value())
                        {
                            err = std::move(res).error();
                            return false;
                        }
                        return true;
                    }
                    else
                    {
                        const std::size_t rlen = rfp_size(n);
#ifdef _OPENMP
                        const bool use_omp = (rlen >= 16384U);
#    pragma omp parallel for schedule(guided) if (use_omp)
#endif
                        for (std::ptrdiff_t si = 0; si < n_s; ++si)
                        {
                            const auto sl = detail::rfp_slice(dst, static_cast<std::size_t>(si));
                            const float* const col_ptr = &mat(sl.partner_begin, sl.anchor);
                            for (std::size_t k = 0U; k < sl.len; ++k)
                            {
                                sl.ptr[k] = static_cast<double>(col_ptr[k]);
                            }
                            sl.ptr[sl.diag_pos] = 0.0;
                        }
                        auto res = detail::leaf_apply_dist_packed_rfp(
                            impl.leaves[s->leaf_idx], std::span<const double>(dst.data(), rlen), n, dst, false
                        );
                        if (!res.has_value())
                        {
                            err = std::move(res).error();
                            return false;
                        }
                        return true;
                    }
                }, it->d2
                );
            }
            if (const auto* a = std::get_if<ImplT::SuppliedArdRef>(&term))
            {
                const SlotId target_id = impl.slots[a->slot_at].id;
                const auto it = std::ranges::find_if(source.ards_, [target_id](const auto& e) noexcept {
                    return e.slot == target_id;
                });
                if (it == source.ards_.end())
                {
                    err = GprError::distance_slot(SlotErrorKind::Missing, a->slot_at);
                    return false;
                }
                const auto& leaf = impl.leaves[a->leaf_idx];
                const auto& ls = impl.cached_ls[a->leaf_idx];
                const std::size_t dims = ls.size();
                const std::size_t rlen = rfp_size(n);
                std::visit(
                    [&](const auto& vec)
                {
                    const auto eval_slice = [&](std::size_t si) noexcept
                    {
                        const auto sl = detail::rfp_slice(dst, si);
                        double* const out_ptr = sl.ptr;
                        const std::size_t len = sl.len;
                        accum_ard_source_slice_tiled(out_ptr, vec, sl.partner_begin, sl.anchor, len, ls);
                        out_ptr[sl.diag_pos] = 0.0;
                        if (std::holds_alternative<RbfArdKernel>(leaf))
                        {
                            detail::exp_scaled_nonpos_in_place(out_ptr, len, -0.5);
                        }
                        else if (const auto* mat_k = std::get_if<MaternArdKernel>(&leaf))
                        {
                            const MaternNu nu = mat_k->nu();
                            detail::matern_s2_in_place(out_ptr, len, matern_scale_c_f64(nu), nu);
                        }
                        else if (const auto* rq_k = std::get_if<RationalQuadraticArdKernel>(&leaf))
                        {
                            const double alpha = rq_k->alpha();
                            const double rq_scale = 1.0 / (2.0 * alpha);
                            for (std::size_t k = 0U; k < len; ++k)
                            {
                                out_ptr[k] = std::pow(1.0 + (out_ptr[k] * rq_scale), -alpha);
                            }
                        }
                    };
#ifdef _OPENMP
                    const bool use_omp = ((rlen * dims) >= 16384U);
#    pragma omp parallel for schedule(guided) if (use_omp)
#endif
                    for (std::ptrdiff_t si = 0; si < n_s; ++si)
                    {
                        eval_slice(static_cast<std::size_t>(si));
                    }
                }, it->d2_per_dim
                );
                return true;
            }
            const auto& c = std::get<ImplT::CoordLeafRef>(term);
            if (x.has_value())
            {
                auto res = detail::leaf_apply_points_rfp(impl.leaves[c.leaf_idx], *x, dst, impl.cached_ls[c.leaf_idx]);
                if (!res.has_value())
                {
                    err = std::move(res).error();
                    return false;
                }
                return true;
            }
            if (const auto* ck = std::get_if<ConstantKernel>(&impl.leaves[c.leaf_idx]))
            {
                detail::fill_rfp(dst, ck->constant());
                return true;
            }
            const auto& wk = std::get<WhiteKernel>(impl.leaves[c.leaf_idx]);
            const double var = wk.variance();
            detail::fill_rfp(dst, 0.0);
            for (std::size_t s_idx = 0U; s_idx < n; ++s_idx)
            {
                const auto sl = detail::rfp_slice(dst, s_idx);
                sl.ptr[sl.diag_pos] = var;
            }
            return true;
        }
        );
        if (!ok)
        {
            return std::unexpected(err.has_value() ? std::move(*err) : GprError::empty_input());
        }
        return {};
    }

    /// @brief 検証済み正方 `DistanceSource` の単一リーフを差分更新または再計算して RFP バッファへ評価する。
    /// @param[in] kernel コンパイル済み倍精度距離カーネル。
    /// @param[in] leaf_idx 評価対象リーフのインデックス。
    /// @param[in] source 呼び出し元提供の正方距離ソース。
    /// @param[in] x 任意の学習点座標ビュー。
    /// @param[out] out 出力 RFP リーフグラムスロット。
    /// @param[in,out] nested ネストバッファプール。
    /// @param[in,out] ard_s2_cache ARD 重み付き二乗距離キャッシュ。
    /// @param[in,out] prev_ls 前回確定時の長さスケール配列。
    /// @param[in,out] s2_valid `ard_s2_cache` の有効フラグ。
    /// @param[in,out] inc_steps 連続増分更新カウンタ。
    /// @param[in] commit_s2 評価と同時に `ard_s2_cache` と `prev_ls` を確定する場合 true。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_source_leaf_incremental_rfp(
        const CompiledDistanceKernel<double>& kernel,
        std::size_t leaf_idx,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x,
        RfpMut<double> out,
        NestedBuffers<double>& /*nested*/,
        std::span<double> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    )
    {
        const auto& impl = *kernel.impl_;
        if (leaf_idx >= impl.leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        const std::size_t n = out.order();
        if (n == 0U || out.is_empty() || out.data() == nullptr)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto vp = impl.validate_optional_points(x, n); !vp.has_value())
        {
            return vp;
        }
        using LeafKind = CompiledDistanceKernel<double>::Impl::LeafKind;
        const auto& meta = impl.leaf_meta[leaf_idx];
        const KernelLeaf& leaf = impl.leaves[leaf_idx];
        const std::size_t rlen = rfp_size(n);
        const auto n_s = static_cast<std::ptrdiff_t>(n);

        if (meta.kind == LeafKind::SuppliedScalar)
        {
            const SlotId target_id = impl.slots[meta.slot_at].id;
            const auto it = std::ranges::find_if(source.scalars_, [target_id](const auto& e) noexcept {
                return e.slot == target_id;
            });
            if (it == source.scalars_.end())
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Missing, meta.slot_at));
            }
            return std::visit(
                [&](const auto& mat) -> std::expected<void, GprError>
            {
                using ElemT = std::remove_const_t<std::remove_reference_t<decltype(mat(0U, 0U))>>;
                if constexpr (std::is_same_v<ElemT, double>)
                {
                    return detail::leaf_apply_dist_rfp(leaf, mat, out, false, true);
                }
                else
                {
#ifdef _OPENMP
                    const bool use_omp = (rlen >= 16384U);
#    pragma omp parallel for schedule(guided) if (use_omp)
#endif
                    for (std::ptrdiff_t si = 0; si < n_s; ++si)
                    {
                        const auto sl = detail::rfp_slice(out, static_cast<std::size_t>(si));
                        const float* const col_ptr = &mat(sl.partner_begin, sl.anchor);
                        for (std::size_t k = 0U; k < sl.len; ++k)
                        {
                            sl.ptr[k] = static_cast<double>(col_ptr[k]);
                        }
                        sl.ptr[sl.diag_pos] = 0.0;
                    }
                    return detail::leaf_apply_dist_packed_rfp(
                        leaf, std::span<const double>(out.data(), rlen), n, out, false
                    );
                }
            }, it->d2
            );
        }

        if (meta.kind == LeafKind::SuppliedArd)
        {
            const SlotId target_id = impl.slots[meta.slot_at].id;
            const auto it =
                std::ranges::find_if(source.ards_, [target_id](const auto& e) noexcept { return e.slot == target_id; });
            if (it == source.ards_.end())
            {
                return std::unexpected(GprError::distance_slot(SlotErrorKind::Missing, meta.slot_at));
            }
            const auto& ls = impl.cached_ls[leaf_idx];
            const std::size_t dims = ls.size();
            if (ard_s2_cache.size() != rlen || prev_ls.size() != dims)
            {
                return std::unexpected(GprError::length_mismatch("ARD s2 cache size mismatch"));
            }

            constexpr std::size_t k_max_inc_steps = 64U;
            constexpr std::size_t k_inline_cap = 64U;
            std::array<std::size_t, k_inline_cap> inline_dirty{};
            std::array<double, k_inline_cap> inline_dw{};
            std::size_t dirty_count = 0U;
            bool do_incremental = false;
            if (s2_valid && inc_steps < k_max_inc_steps)
            {
                for (std::size_t m = 0U; m < dims; ++m)
                {
                    if (ls[m] != prev_ls[m])
                    {
                        if (dirty_count < k_inline_cap)
                        {
                            inline_dirty[dirty_count] = m;
                            inline_dw[dirty_count] = (1.0 / (ls[m] * ls[m])) - (1.0 / (prev_ls[m] * prev_ls[m]));
                        }
                        ++dirty_count;
                    }
                }
                if (dirty_count == 0U || (dirty_count <= k_inline_cap && (dirty_count * 2U) <= dims))
                {
                    do_incremental = true;
                }
            }

            auto apply_radial = [&](double* ptr, std::size_t len) noexcept
            {
                if (std::holds_alternative<RbfArdKernel>(leaf))
                {
                    detail::exp_scaled_nonpos_in_place(ptr, len, -0.5);
                }
                else if (const auto* mat_k = std::get_if<MaternArdKernel>(&leaf))
                {
                    const MaternNu nu = mat_k->nu();
                    detail::matern_s2_in_place(ptr, len, matern_scale_c_f64(nu), nu);
                }
                else if (const auto* rq_k = std::get_if<RationalQuadraticArdKernel>(&leaf))
                {
                    const double alpha = rq_k->alpha();
                    const double rq_scale = 1.0 / (2.0 * alpha);
                    for (std::size_t k = 0U; k < len; ++k)
                    {
                        ptr[k] = std::pow(1.0 + (ptr[k] * rq_scale), -alpha);
                    }
                }
            };

            RfpMut<double> s2_rfp(ard_s2_cache.data(), n);
            if (do_incremental)
            {
                const std::size_t nd = dirty_count;
                std::visit(
                    [&](const auto& vec)
                {
                    const auto eval_slice = [&](std::size_t si) noexcept
                    {
                        const auto sl_out = detail::rfp_slice(out, si);
                        const auto sl_s2 = detail::rfp_slice(s2_rfp, si);
                        double* const out_ptr = sl_out.ptr;
                        double* const s2_ptr = sl_s2.ptr;
                        const std::size_t len = sl_out.len;
                        if (nd == 0U)
                        {
                            for (std::size_t k = 0U; k < len; ++k)
                            {
                                out_ptr[k] = s2_ptr[k];
                            }
                        }
                        else if (commit_s2)
                        {
                            for (std::size_t j = 0U; j < nd; ++j)
                            {
                                const auto* const src_col = &vec[inline_dirty[j]](sl_out.partner_begin, sl_out.anchor);
                                const double dw = inline_dw[j];
                                for (std::size_t k = 0U; k < len; ++k)
                                {
                                    s2_ptr[k] += dw * static_cast<double>(src_col[k]);
                                }
                            }
                            for (std::size_t k = 0U; k < len; ++k)
                            {
                                const double clamped = std::max(0.0, s2_ptr[k]);
                                s2_ptr[k] = clamped;
                                out_ptr[k] = clamped;
                            }
                            s2_ptr[sl_s2.diag_pos] = 0.0;
                        }
                        else
                        {
                            for (std::size_t k = 0U; k < len; ++k)
                            {
                                out_ptr[k] = s2_ptr[k];
                            }
                            for (std::size_t j = 0U; j < nd; ++j)
                            {
                                const auto* const src_col = &vec[inline_dirty[j]](sl_out.partner_begin, sl_out.anchor);
                                const double dw = inline_dw[j];
                                for (std::size_t k = 0U; k < len; ++k)
                                {
                                    out_ptr[k] += dw * static_cast<double>(src_col[k]);
                                }
                            }
                            for (std::size_t k = 0U; k < len; ++k)
                            {
                                out_ptr[k] = std::max(0.0, out_ptr[k]);
                            }
                        }
                        out_ptr[sl_out.diag_pos] = 0.0;
                        apply_radial(out_ptr, len);
                    };
#ifdef _OPENMP
                    const bool use_omp = (rlen >= 16384U);
#    pragma omp parallel for schedule(guided) if (use_omp)
#endif
                    for (std::ptrdiff_t si = 0; si < n_s; ++si)
                    {
                        eval_slice(static_cast<std::size_t>(si));
                    }
                }, it->d2_per_dim
                );
                if (commit_s2 && nd > 0U)
                {
                    std::ranges::copy(ls, prev_ls.begin());
                    ++inc_steps;
                }
                return {};
            }

            std::visit(
                [&](const auto& vec)
            {
                const auto eval_slice = [&](std::size_t si) noexcept
                {
                    const auto sl_out = detail::rfp_slice(out, si);
                    const auto sl_s2 = detail::rfp_slice(s2_rfp, si);
                    double* const out_ptr = sl_out.ptr;
                    double* const s2_ptr = sl_s2.ptr;
                    const std::size_t len = sl_out.len;
                    accum_ard_source_slice_tiled(out_ptr, vec, sl_out.partner_begin, sl_out.anchor, len, ls);
                    out_ptr[sl_out.diag_pos] = 0.0;
                    if (commit_s2)
                    {
                        for (std::size_t k = 0U; k < len; ++k)
                        {
                            s2_ptr[k] = out_ptr[k];
                        }
                    }
                    apply_radial(out_ptr, len);
                };
#ifdef _OPENMP
                const bool use_omp = ((rlen * dims) >= 16384U);
#    pragma omp parallel for schedule(guided) if (use_omp)
#endif
                for (std::ptrdiff_t si = 0; si < n_s; ++si)
                {
                    eval_slice(static_cast<std::size_t>(si));
                }
            }, it->d2_per_dim
            );
            if (commit_s2)
            {
                std::ranges::copy(ls, prev_ls.begin());
                s2_valid = true;
                inc_steps = 0U;
            }
            return {};
        }

        // CoordLeaf
        if (meta.ard_dims > 0U)
        {
            if (!x.has_value())
            {
                return std::unexpected(GprError::unsupported_kernel_operation("coordinate matrix required"));
            }
            return detail::leaf_apply_ard_incremental_rfp(
                leaf, impl.cached_ls[leaf_idx], *x, {}, n, out, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
            );
        }
        if (x.has_value())
        {
            return detail::leaf_apply_points_rfp(leaf, *x, out, impl.cached_ls[leaf_idx]);
        }
        if (const auto* ck = std::get_if<ConstantKernel>(&leaf))
        {
            detail::fill_rfp(out, ck->constant());
            return {};
        }
        const auto& wk = std::get<WhiteKernel>(leaf);
        const double var = wk.variance();
        detail::fill_rfp(out, 0.0);
        for (std::size_t s_idx = 0U; s_idx < n; ++s_idx)
        {
            const auto sl = detail::rfp_slice(out, s_idx);
            sl.ptr[sl.diag_pos] = var;
        }
        return {};
    }

    /// @brief 採択された試行ステップ後に `DistanceSource` 由来 ARD リーフの $s^2$ キャッシュを確定更新する。
    /// @param[in] kernel コンパイル済み倍精度距離カーネル。
    /// @param[in] leaf_idx 対象リーフのインデックス。
    /// @param[in] source 呼び出し元提供の正方距離ソース。
    /// @param[in] n 標本数。
    /// @param[in] x 任意の学習点座標ビュー。
    /// @param[in,out] ard_s2_cache ARD 重み付き二乗距離キャッシュ。
    /// @param[in,out] prev_ls 前回確定時の長さスケール配列。
    /// @param[in,out] s2_valid `ard_s2_cache` の有効フラグ。
    /// @param[in,out] inc_steps 連続増分更新カウンタ。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::commit_source_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<double>& kernel,
        std::size_t leaf_idx,
        const DistanceSource& source,
        std::size_t n,
        std::optional<MatrixRef<double>> x,
        std::span<double> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    )
    {
        const auto& impl = *kernel.impl_;
        if (leaf_idx >= impl.leaves.size())
        {
            return std::unexpected(GprError::index_out_of_range("kernel leaf index out of range"));
        }
        if (n == 0U)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto vp = impl.validate_optional_points(x, n); !vp.has_value())
        {
            return vp;
        }
        using LeafKind = CompiledDistanceKernel<double>::Impl::LeafKind;
        const auto& meta = impl.leaf_meta[leaf_idx];
        const KernelLeaf& leaf = impl.leaves[leaf_idx];
        if (meta.kind == LeafKind::Coord && meta.ard_dims > 0U)
        {
            if (!x.has_value())
            {
                return std::unexpected(GprError::unsupported_kernel_operation("coordinate matrix required"));
            }
            return detail::leaf_commit_ard_s2_rfp(
                leaf, impl.cached_ls[leaf_idx], *x, {}, n, ard_s2_cache, prev_ls, s2_valid, inc_steps
            );
        }
        if (meta.kind != LeafKind::SuppliedArd)
        {
            return {};
        }
        const SlotId target_id = impl.slots[meta.slot_at].id;
        const auto it =
            std::ranges::find_if(source.ards_, [target_id](const auto& e) noexcept { return e.slot == target_id; });
        if (it == source.ards_.end())
        {
            return std::unexpected(GprError::distance_slot(SlotErrorKind::Missing, meta.slot_at));
        }
        const auto& ls = impl.cached_ls[leaf_idx];
        const std::size_t dims = ls.size();
        const std::size_t rlen = rfp_size(n);
        const auto n_s = static_cast<std::ptrdiff_t>(n);
        if (ard_s2_cache.size() != rlen || prev_ls.size() != dims)
        {
            return std::unexpected(GprError::length_mismatch("ARD s2 cache size mismatch"));
        }

        constexpr std::size_t k_max_inc_steps = 64U;
        constexpr std::size_t k_inline_cap = 64U;
        std::array<std::size_t, k_inline_cap> inline_dirty{};
        std::array<double, k_inline_cap> inline_dw{};
        std::size_t dirty_count = 0U;
        bool do_incremental = false;
        if (s2_valid && inc_steps < k_max_inc_steps)
        {
            for (std::size_t m = 0U; m < dims; ++m)
            {
                if (ls[m] != prev_ls[m])
                {
                    if (dirty_count < k_inline_cap)
                    {
                        inline_dirty[dirty_count] = m;
                        inline_dw[dirty_count] = (1.0 / (ls[m] * ls[m])) - (1.0 / (prev_ls[m] * prev_ls[m]));
                    }
                    ++dirty_count;
                }
            }
            if (dirty_count == 0U)
            {
                return {};
            }
            if (dirty_count <= k_inline_cap && (dirty_count * 2U) <= dims)
            {
                do_incremental = true;
            }
        }

        RfpMut<double> s2_rfp(ard_s2_cache.data(), n);
        if (do_incremental)
        {
            const std::size_t nd = dirty_count;
            std::visit(
                [&](const auto& vec)
            {
#ifdef _OPENMP
                const bool use_omp = (rlen >= 16384U);
#    pragma omp parallel for schedule(guided) if (use_omp)
#endif
                for (std::ptrdiff_t si = 0; si < n_s; ++si)
                {
                    const auto sl = detail::rfp_slice(s2_rfp, static_cast<std::size_t>(si));
                    double* const s2_ptr = sl.ptr;
                    const std::size_t len = sl.len;
                    for (std::size_t j = 0U; j < nd; ++j)
                    {
                        const auto* const src_col = &vec[inline_dirty[j]](sl.partner_begin, sl.anchor);
                        const double dw = inline_dw[j];
                        for (std::size_t k = 0U; k < len; ++k)
                        {
                            s2_ptr[k] += dw * static_cast<double>(src_col[k]);
                        }
                    }
                    for (std::size_t k = 0U; k < len; ++k)
                    {
                        s2_ptr[k] = std::max(0.0, s2_ptr[k]);
                    }
                    s2_ptr[sl.diag_pos] = 0.0;
                }
            }, it->d2_per_dim
            );
            std::ranges::copy(ls, prev_ls.begin());
            ++inc_steps;
            return {};
        }

        std::visit(
            [&](const auto& vec)
        {
#ifdef _OPENMP
            const bool use_omp = ((rlen * dims) >= 16384U);
#    pragma omp parallel for schedule(guided) if (use_omp)
#endif
            for (std::ptrdiff_t si = 0; si < n_s; ++si)
            {
                const auto sl = detail::rfp_slice(s2_rfp, static_cast<std::size_t>(si));
                double* const s2_ptr = sl.ptr;
                const std::size_t len = sl.len;
                accum_ard_source_slice_tiled(s2_ptr, vec, sl.partner_begin, sl.anchor, len, ls);
                s2_ptr[sl.diag_pos] = 0.0;
            }
        }, it->d2_per_dim
        );
        std::ranges::copy(ls, prev_ls.begin());
        s2_valid = true;
        inc_steps = 0U;
        return {};
    }

    /// @brief 検証済み構造の矩形 DistanceSource（tidy 無効）から列ブロック `[col_begin, col_end)`
    /// をゼロコピー評価する。
    /// @param[in] kernel コンパイル済み倍精度距離カーネル。
    /// @param[in] source 呼び出し元提供の矩形クロス距離ソース。
    /// @param[in] x1 任意の学習点座標ビュー。
    /// @param[in] x2_block クエリ列ブロック座標ビュー。
    /// @param[in] col_begin 開始列インデックス。
    /// @param[in] col_end 終了列インデックス（排他）。
    /// @param[in] check_f32_range 単精度有限範囲検査を行う場合 true。
    /// @param[out] out 出力クロス共分散ブロック。
    /// @param[in,out] scratch スクラッチ行列。
    /// @param[in,out] nested ネストバッファプール。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    [[nodiscard]] std::expected<void, GprError> DistanceStoreBuilder::apply_source_cross_col_block(
        const CompiledDistanceKernel<double>& kernel,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x1,
        std::optional<MatrixRef<double>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        bool check_f32_range,
        MatrixMut<double> out,
        MatrixMut<double> scratch,
        NestedBuffers<double>& nested
    )
    {
        const std::size_t n = out.rows();
        const std::size_t cols_cur = out.cols();
        if (n == 0U || cols_cur == 0U || col_begin >= col_end || (col_end - col_begin) != cols_cur)
        {
            return std::unexpected(GprError::empty_input());
        }
        if (auto sc = require_scratch(out.as_ref(), scratch); !sc.has_value())
        {
            return sc;
        }
        const auto& impl = *kernel.impl_;
        if (auto vp1 = impl.validate_optional_points(x1, n); !vp1.has_value())
        {
            return vp1;
        }
        if (auto vp2 = impl.validate_optional_points(x2_block, cols_cur); !vp2.has_value())
        {
            return vp2;
        }
        if (x1.has_value() && x2_block.has_value() && x1->cols() != x2_block->cols())
        {
            return std::unexpected(GprError::dimension_mismatch(x2_block->cols(), x1->cols()));
        }

        const double max_allowed = check_f32_range ? static_cast<double>(std::numeric_limits<float>::max())
                                                   : std::numeric_limits<double>::max();
        auto validate_rect_slice = [&](const auto& mat, std::optional<std::size_t> slot_idx,
                                       std::optional<std::size_t> dim_idx) -> std::optional<GprError>
        {
            for (std::size_t c = 0U; c < cols_cur; ++c)
            {
                const std::size_t gcol = col_begin + c;
                const auto* const col_ptr = &mat(0U, gcol);
                if (!detail::all_finite_slice(col_ptr, n))
                {
                    return GprError::non_finite_input();
                }
                for (std::size_t r = 0U; r < n; ++r)
                {
                    const auto v = static_cast<double>(col_ptr[r]);
                    if (v < 0.0)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{r, gcol}, "distance is negative"
                        );
                    }
                    if (v > max_allowed)
                    {
                        return GprError::invalid_distance(
                            slot_idx, dim_idx, std::pair{r, gcol}, "squared distance overflows float storage"
                        );
                    }
                }
            }
            return std::nullopt;
        };

        std::optional<GprError> err;
        const bool ok = impl.eval_tree_buf(
            impl.root, out, scratch, 0U, nested, err, n, cols_cur,
            [&](const CompiledDistanceKernel<double>::Impl::Term& term, MatrixMut<double> dst,
                std::size_t /*level*/) -> bool
        {
            using ImplT = CompiledDistanceKernel<double>::Impl;
            if (const auto* s = std::get_if<ImplT::SuppliedScalarRef>(&term))
            {
                const SlotId target_id = impl.slots[s->slot_at].id;
                const auto it = std::ranges::find_if(source.scalars_, [target_id](const auto& e) noexcept {
                    return e.slot == target_id;
                });
                if (it == source.scalars_.end())
                {
                    err = GprError::distance_slot(SlotErrorKind::Missing, s->slot_at);
                    return false;
                }
                return std::visit(
                    [&](const auto& mat) -> bool
                {
                    if (auto verr = validate_rect_slice(mat, s->slot_at, std::nullopt); verr.has_value())
                    {
                        err = std::move(*verr);
                        return false;
                    }
                    using ElemT = std::remove_const_t<std::remove_reference_t<decltype(mat(0U, 0U))>>;
                    if constexpr (std::is_same_v<ElemT, double>)
                    {
                        const MatrixRef<double> slice(&mat(0U, col_begin), n, cols_cur, mat.col_stride());
                        auto res = detail::leaf_apply_cross_dist(impl.leaves[s->leaf_idx], slice, dst, false);
                        if (!res.has_value())
                        {
                            err = std::move(res).error();
                            return false;
                        }
                        return true;
                    }
                    else
                    {
                        for (std::size_t c = 0U; c < cols_cur; ++c)
                        {
                            const float* const src_col = &mat(0U, col_begin + c);
                            double* const dst_col = &dst(0U, c);
                            for (std::size_t r = 0U; r < n; ++r)
                            {
                                dst_col[r] = static_cast<double>(src_col[r]);
                            }
                        }
                        const MatrixRef<double> dst_as_dist(dst.data(), n, cols_cur, dst.col_stride());
                        auto res = detail::leaf_apply_cross_dist(impl.leaves[s->leaf_idx], dst_as_dist, dst, false);
                        if (!res.has_value())
                        {
                            err = std::move(res).error();
                            return false;
                        }
                        return true;
                    }
                }, it->d2
                );
            }
            if (const auto* a = std::get_if<ImplT::SuppliedArdRef>(&term))
            {
                const SlotId target_id = impl.slots[a->slot_at].id;
                const auto it = std::ranges::find_if(source.ards_, [target_id](const auto& e) noexcept {
                    return e.slot == target_id;
                });
                if (it == source.ards_.end())
                {
                    err = GprError::distance_slot(SlotErrorKind::Missing, a->slot_at);
                    return false;
                }
                const auto& leaf = impl.leaves[a->leaf_idx];
                const auto& ls = impl.cached_ls[a->leaf_idx];
                const std::size_t dims = ls.size();
                return std::visit(
                    [&](const auto& vec) -> bool
                {
                    for (std::size_t m = 0U; m < dims; ++m)
                    {
                        if (auto verr = validate_rect_slice(vec[m], a->slot_at, m); verr.has_value())
                        {
                            err = std::move(*verr);
                            return false;
                        }
                    }
                    for (std::size_t c = 0U; c < cols_cur; ++c)
                    {
                        const std::size_t gcol = col_begin + c;
                        double* const out_col = &dst(0U, c);
                        accum_ard_source_slice_tiled(out_col, vec, 0U, gcol, n, ls);
                        if (std::holds_alternative<RbfArdKernel>(leaf))
                        {
                            detail::exp_scaled_nonpos_in_place(out_col, n, -0.5);
                        }
                        else if (const auto* mat_k = std::get_if<MaternArdKernel>(&leaf))
                        {
                            const MaternNu nu = mat_k->nu();
                            detail::matern_s2_in_place(out_col, n, matern_scale_c_f64(nu), nu);
                        }
                        else if (const auto* rq_k = std::get_if<RationalQuadraticArdKernel>(&leaf))
                        {
                            const double alpha = rq_k->alpha();
                            const double rq_scale = 1.0 / (2.0 * alpha);
                            for (std::size_t r = 0U; r < n; ++r)
                            {
                                out_col[r] = std::pow(1.0 + (out_col[r] * rq_scale), -alpha);
                            }
                        }
                    }
                    return true;
                }, it->d2_per_dim
                );
            }
            const auto& c = std::get<ImplT::CoordLeafRef>(term);
            if (x1.has_value() && x2_block.has_value())
            {
                return ImplT::capture_expected(
                    detail::leaf_apply_cross_points(
                        impl.leaves[c.leaf_idx], *x1, *x2_block, dst, impl.cached_ls[c.leaf_idx]
                    ),
                    err
                );
            }
            const double val = std::holds_alternative<ConstantKernel>(impl.leaves[c.leaf_idx])
                ? std::get<ConstantKernel>(impl.leaves[c.leaf_idx]).constant()
                : 0.0;
            for (std::size_t col = 0U; col < cols_cur; ++col)
            {
                std::fill_n(&dst(0U, col), n, val);
            }
            return true;
        }
        );
        if (!ok)
        {
            return std::unexpected(
                err.has_value() ? std::move(*err)
                                : GprError::unsupported_kernel_operation("distance cross block evaluation failed")
            );
        }
        return {};
    }

    /// @brief 検証済み構造の矩形 DistanceSource から列ブロック `[col_begin, col_end)` を直接評価する。
    /// @param[in] kernel コンパイル済み倍精度距離カーネル。
    /// @param[in] source 呼び出し元提供の矩形クロス距離ソース。
    /// @param[in] x1 任意の学習点座標ビュー。
    /// @param[in] x2_block クエリ列ブロック座標ビュー。
    /// @param[in] col_begin 開始列インデックス。
    /// @param[in] col_end 終了列インデックス（排他）。
    /// @param[in] check_f32_range 単精度有限範囲検査を行う場合 true。
    /// @param[out] out 出力クロス共分散ブロック。
    /// @param[in,out] scratch スクラッチ行列。
    /// @param[in,out] nested ネストバッファプール。
    /// @return 成功時は空の expected、失敗時は `GprError`。
    std::expected<void, GprError> detail::distance_apply_source_cross_col_block(
        const CompiledDistanceKernel<double>& kernel,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x1,
        std::optional<MatrixRef<double>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        bool check_f32_range,
        MatrixMut<double> out,
        MatrixMut<double> scratch,
        NestedBuffers<double>& nested
    )
    {
        return DistanceStoreBuilder::apply_source_cross_col_block(
            kernel, source, x1, x2_block, col_begin, col_end, check_f32_range, out, scratch, nested
        );
    }

    /// @brief `distance_apply_source_rfp` を実行する。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in,out] scratch 一時計算用のスクラッチバッファ。
    /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    std::expected<void, GprError> detail::distance_apply_source_rfp(
        const CompiledDistanceKernel<double>& kernel,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x,
        RfpMut<double> out,
        RfpMut<double> scratch,
        NestedBuffers<double>& nested
    )
    {
        return DistanceStoreBuilder::apply_source_rfp(kernel, source, x, out, scratch, nested);
    }

    /// @brief `distance_apply_source_leaf_incremental` を実行する。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[out] out 計算結果の書き込み先出力バッファ。
    /// @param[in,out] nested 複合カーネル評価用のネストバッファプール。
    /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
    /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
    /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
    /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
    /// @param[in] commit_s2 評価結果の二乗距離キャッシュを即座に確定するかどうか。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    std::expected<void, GprError> detail::distance_apply_source_leaf_incremental(
        const CompiledDistanceKernel<double>& kernel,
        std::size_t leaf_idx,
        const DistanceSource& source,
        std::optional<MatrixRef<double>> x,
        RfpMut<double> out,
        NestedBuffers<double>& nested,
        std::span<double> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    )
    {
        return DistanceStoreBuilder::apply_source_leaf_incremental_rfp(
            kernel, leaf_idx, source, x, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief `distance_commit_source_leaf_ard_s2_rfp` を実行する。
    /// @param[in] kernel 評価対象のコンパイル済みカーネル。
    /// @param[in] leaf_idx カーネル内の対象リーフインデックス。
    /// @param[in] source 呼び出し元から供給された距離ソース。
    /// @param[in] n 標本数または正方行列の次数。
    /// @param[in] x 入力特徴量座標ビュー。
    /// @param[in] ard_s2_cache ARD 重み付き二乗距離の RFP キャッシュ。
    /// @param[in] prev_ls 前回確定時の ARD 長さスケール配列。
    /// @param[in,out] s2_valid ARD 二乗距離キャッシュが有効かどうかを示すフラグ。
    /// @param[in,out] inc_steps 連続して適用された増分 ARD 更新ステップ数。
    /// @return 成功時は空の `expected`、失敗時は `GprError`。
    std::expected<void, GprError> detail::distance_commit_source_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<double>& kernel,
        std::size_t leaf_idx,
        const DistanceSource& source,
        std::size_t n,
        std::optional<MatrixRef<double>> x,
        std::span<double> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    )
    {
        return DistanceStoreBuilder::commit_source_leaf_ard_s2_rfp(
            kernel, leaf_idx, source, n, x, ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief 正方下三角グラム列 `[col_begin, col_end)`、行 `[col_begin, n)` を評価する
    /// （distance_store.hpp を参照）。
    /// @tparam T 格納浮動小数点スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル木。
    /// @param[in] store 事前検証済みの正方外部提供距離ストア。
    /// @param[in] x `WithPoints` リーフ用の任意の訓練座標 `(n, d)`。
    /// @param[in] col_begin `[0, store.rows())` 内の開始行・列インデックス（含む）。
    /// @param[in] col_end `(col_begin, store.rows()]` 内の終了列インデックス（含まない）。
    /// @param[out] out 出力先の `(n - col_begin) x (col_end - col_begin)` パネルビュー。
    /// @param[in,out] scratch 非エイリアスな `(n - col_begin) x (col_end - col_begin)` スクラッチビュー。
    /// @param[in,out] nested 事前確保済み中間バッファプール。
    /// @param[in,out] dist_block 拡張専用の二乗距離ブロックスクラッチベクタ。
    /// @return 成功時は空の expected、失敗時は検証・ワークスペース・評価エラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_apply_square_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested,
        std::vector<T>& dist_block
    )
    {
        return DistanceStoreBuilder::apply_square_col_block(
            kernel, store, x, col_begin, col_end, out, scratch, nested, dist_block
        );
    }

    /// @brief 矩形クロスグラム行列の列 `[col_begin, col_end)` を評価する（distance_store.hpp を参照）。
    /// @tparam T 格納スカラー型。
    /// @param[in] kernel コンパイル済み距離カーネル。
    /// @param[in] store 事前検証済みの矩形クロスストア。
    /// @param[in] x1 任意の訓練座標 `n x d`。
    /// @param[in] x2_block 任意のクエリ座標スライス `(col_end - col_begin) x d`。
    /// @param[in] col_begin `[0, store.cols())` 内の開始列インデックス（含む）。
    /// @param[in] col_end `(col_begin, store.cols()]` 内の終了列インデックス（含まない）。
    /// @param[out] out 出力先の `n x (col_end - col_begin)` ブロックビュー。
    /// @param[in,out] scratch 非エイリアスな `n x (col_end - col_begin)` スクラッチビュー。
    /// @param[in,out] nested 事前確保済み中間バッファプール。
    /// @return 成功時は空の expected、失敗時は検証・ワークスペース・評価エラー。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_apply_cross_col_block(
        const CompiledDistanceKernel<T>& kernel,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x1,
        std::optional<MatrixRef<T>> x2_block,
        std::size_t col_begin,
        std::size_t col_end,
        MatrixMut<T> out,
        MatrixMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        return DistanceStoreBuilder::apply_cross_col_block(
            kernel, store, x1, x2_block, col_begin, col_end, out, scratch, nested
        );
    }

    template CompiledDistanceKernel<double> DistanceKernel<DistanceOnly>::compile<double>() const;
    template CompiledDistanceKernel<float> DistanceKernel<DistanceOnly>::compile<float>() const;
    template CompiledDistanceKernel<double> DistanceKernel<WithPoints>::compile<double>() const;
    template CompiledDistanceKernel<float> DistanceKernel<WithPoints>::compile<float>() const;
    template class CompiledDistanceKernel<double>;
    template class CompiledDistanceKernel<float>;
    template std::size_t DistanceStoreBuilder::kernel_num_scalar_slots<double>(
        const CompiledDistanceKernel<double>&
    ) noexcept;
    template std::size_t DistanceStoreBuilder::kernel_num_scalar_slots<float>(
        const CompiledDistanceKernel<float>&
    ) noexcept;
    template std::size_t DistanceStoreBuilder::kernel_num_ard_slots<double>(
        const CompiledDistanceKernel<double>&
    ) noexcept;
    template std::size_t DistanceStoreBuilder::kernel_num_ard_slots<float>(
        const CompiledDistanceKernel<float>&
    ) noexcept;
    template std::expected<void, GprError> detail::check_distance_point_cols<double>(
        const CompiledDistanceKernel<double>&, std::size_t
    );
    template std::expected<void, GprError> detail::check_distance_point_cols<float>(
        const CompiledDistanceKernel<float>&, std::size_t
    );
    template std::expected<void, GprError> detail::fill_distance_diag<double>(
        const CompiledDistanceKernel<double>&,
        std::size_t,
        std::optional<MatrixRef<double>>,
        std::span<double>,
        std::vector<double>&
    );
    template std::expected<void, GprError> detail::fill_distance_diag<float>(
        const CompiledDistanceKernel<float>&,
        std::size_t,
        std::optional<MatrixRef<float>>,
        std::span<float>,
        std::vector<float>&
    );
    template std::size_t detail::distance_num_leaves<double>(const CompiledDistanceKernel<double>&) noexcept;
    template std::size_t detail::distance_num_leaves<float>(const CompiledDistanceKernel<float>&) noexcept;
    template std::size_t detail::distance_ard_leaf_count<float>(const CompiledDistanceKernel<float>&) noexcept;
    template std::span<const std::size_t> detail::distance_ard_dims_per_leaf<float>(
        const CompiledDistanceKernel<float>&
    ) noexcept;
    template std::expected<std::size_t, GprError> detail::distance_leaf_index_for_param<float>(
        const CompiledDistanceKernel<float>&, std::size_t
    );
    template std::span<const std::size_t> detail::distance_ard_dims_per_leaf<double>(
        const CompiledDistanceKernel<double>&
    ) noexcept;
    template std::expected<std::size_t, GprError> detail::distance_leaf_index_for_param<double>(
        const CompiledDistanceKernel<double>&, std::size_t
    );
    template std::expected<void, GprError> detail::distance_apply_square_col_block<double>(
        const CompiledDistanceKernel<double>&,
        const CheckedDistanceStore<double>&,
        std::optional<MatrixRef<double>>,
        std::size_t,
        std::size_t,
        MatrixMut<double>,
        MatrixMut<double>,
        NestedBuffers<double>&,
        std::vector<double>&
    );
    template std::expected<void, GprError> detail::distance_apply_square_col_block<float>(
        const CompiledDistanceKernel<float>&,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        std::size_t,
        std::size_t,
        MatrixMut<float>,
        MatrixMut<float>,
        NestedBuffers<float>&,
        std::vector<float>&
    );
    template std::expected<void, GprError> detail::distance_apply_cross_col_block<double>(
        const CompiledDistanceKernel<double>&,
        const CheckedDistanceStore<double>&,
        std::optional<MatrixRef<double>>,
        std::optional<MatrixRef<double>>,
        std::size_t,
        std::size_t,
        MatrixMut<double>,
        MatrixMut<double>,
        NestedBuffers<double>&
    );
    template std::expected<void, GprError> detail::distance_apply_cross_col_block<float>(
        const CompiledDistanceKernel<float>&,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        std::optional<MatrixRef<float>>,
        std::size_t,
        std::size_t,
        MatrixMut<float>,
        MatrixMut<float>,
        NestedBuffers<float>&
    );

    /// @brief インクリメンタル ARD s^2 再利用付きで、距離カーネルの 1 リーフを RFP ストレージへ評価する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] kernel リーフを所有するコンパイル済み距離カーネル。
    /// @param[in] leaf_idx 対象のリーフインデックス。
    /// @param[in] store 事前検証済みの正方 @c CheckedDistanceStore。
    /// @param[in] x 座標ベースリーフ用の任意の座標行列。
    /// @param[out] out 出力先の正方 RFP バッファ。
    /// @param[in,out] nested 呼び出し側所有のネストスクラッチバッファ。
    /// @param[in,out] ard_s2_cache RFP ストレージ内のキャッシュ済み ARD スケール済み二乗距離。
    /// @param[in,out] prev_ls @p ard_s2_cache に対応する長さスケール。
    /// @param[in,out] s2_valid @p ard_s2_cache の有効フラグ。
    /// @param[in,out] inc_steps インクリメンタル更新ステップカウンタ。
    /// @param[in] commit_s2 true の場合、更新された s^2 キャッシュと長さスケールをコミットする。
    /// @return 成功時は空の expected、検証または評価失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_apply_leaf_incremental(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        RfpMut<T> out,
        NestedBuffers<T>& nested,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps,
        bool commit_s2
    )
    {
        return DistanceStoreBuilder::apply_leaf_incremental_rfp(
            kernel, leaf_idx, store, x, out, nested, ard_s2_cache, prev_ls, s2_valid, inc_steps, commit_s2
        );
    }

    /// @brief 受理された最適化ステップの後に、1 リーフの ARD s^2 RFP キャッシュをコミットまたは再構築する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] kernel リーフを所有するコンパイル済み距離カーネル。
    /// @param[in] leaf_idx 対象のリーフインデックス。
    /// @param[in] store 事前検証済みの正方 @c CheckedDistanceStore。
    /// @param[in] x 座標ベースリーフ用の任意の座標行列。
    /// @param[in,out] ard_s2_cache RFP ストレージ内のキャッシュ済み ARD スケール済み二乗距離。
    /// @param[in,out] prev_ls @p ard_s2_cache に対応する長さスケール。
    /// @param[in,out] s2_valid @p ard_s2_cache の有効フラグ。
    /// @param[in,out] inc_steps インクリメンタル更新ステップカウンタ。
    /// @return 成功時は空の expected、検証失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_commit_leaf_ard_s2_rfp(
        const CompiledDistanceKernel<T>& kernel,
        std::size_t leaf_idx,
        const CheckedDistanceStore<T>& store,
        std::optional<MatrixRef<T>> x,
        std::span<T> ard_s2_cache,
        std::span<double> prev_ls,
        bool& s2_valid,
        std::size_t& inc_steps
    )
    {
        return DistanceStoreBuilder::commit_leaf_ard_s2_rfp(
            kernel, leaf_idx, store, x, ard_s2_cache, prev_ls, s2_valid, inc_steps
        );
    }

    /// @brief 距離カーネルの式木に従い、事前評価済みの RFP リーフグラム行列を結合する。
    /// @tparam T スカラー評価型（@c double または @c float）。
    /// @param[in] kernel 式木を定義するコンパイル済み距離カーネル。
    /// @param[in] leaf_grams リーフごとに添字付けされた事前評価済み RFP リーフグラムビュー。
    /// @param[out] out 出力先の正方 RFP バッファ。
    /// @param[in,out] scratch @p out と同次数の非エイリアスな一時 RFP バッファ。
    /// @param[in,out] nested 呼び出し側所有のネスト RFP バッファプール。
    /// @return 成功時は空の expected、不一致または失敗時は @c GprError。
    template <KernelScalarConcept T>
    std::expected<void, GprError> detail::distance_combine_from_leaf_grams(
        const CompiledDistanceKernel<T>& kernel,
        std::span<const RfpRef<T>> leaf_grams,
        RfpMut<T> out,
        RfpMut<T> scratch,
        NestedBuffers<T>& nested
    )
    {
        return DistanceStoreBuilder::combine_from_leaf_grams_rfp(kernel, leaf_grams, out, scratch, nested);
    }

    template std::expected<void, GprError> detail::distance_apply_leaf_incremental<float>(
        const CompiledDistanceKernel<float>&,
        std::size_t,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        RfpMut<float>,
        NestedBuffers<float>&,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&,
        bool
    );
    template std::expected<void, GprError> detail::distance_commit_leaf_ard_s2_rfp<float>(
        const CompiledDistanceKernel<float>&,
        std::size_t,
        const CheckedDistanceStore<float>&,
        std::optional<MatrixRef<float>>,
        std::span<float>,
        std::span<double>,
        bool&,
        std::size_t&
    );
    template std::expected<void, GprError> detail::distance_combine_from_leaf_grams<float>(
        const CompiledDistanceKernel<float>&,
        std::span<const RfpRef<float>>,
        RfpMut<float>,
        RfpMut<float>,
        NestedBuffers<float>&
    );
    template std::expected<void, GprError> detail::distance_apply_leaf_incremental<double>(
        const CompiledDistanceKernel<double>&,
        std::size_t,
        const CheckedDistanceStore<double>&,
        std::optional<MatrixRef<double>>,
        RfpMut<double>,
        NestedBuffers<double>&,
        std::span<double>,
        std::span<double>,
        bool&,
        std::size_t&,
        bool
    );
    template std::expected<void, GprError> detail::distance_commit_leaf_ard_s2_rfp<double>(
        const CompiledDistanceKernel<double>&,
        std::size_t,
        const CheckedDistanceStore<double>&,
        std::optional<MatrixRef<double>>,
        std::span<double>,
        std::span<double>,
        bool&,
        std::size_t&
    );
    template std::expected<void, GprError> detail::distance_combine_from_leaf_grams<double>(
        const CompiledDistanceKernel<double>&,
        std::span<const RfpRef<double>>,
        RfpMut<double>,
        RfpMut<double>,
        NestedBuffers<double>&
    );

}  // namespace cxxgpr
