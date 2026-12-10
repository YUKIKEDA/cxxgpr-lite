// SPDX-License-Identifier: Apache-2.0
/// @file spec.hpp
/// @brief 宣言レイヤの合成可能カーネル式ツリー仕様。
/// @details CompiledKernel<T> へコンパイルする前に、組み込みおよびカスタムカーネルリーフの
/// 任意の和・積を倍精度で合成するための ParameterBinding、CoordMode、KernelLeaf、および KernelSpec を宣言する。
/// 
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/core/views.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <variant>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief 実行レイヤのコンパイル済みカーネルツリーの前方宣言。
    /// @details KernelSpec::compile<T>() により結合則平坦化とリーフキャッシュ付きで生成される。
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class CompiledKernel;

    /// @brief 平坦化された最適化パラメータベクタ内のインデックスをリーフとローカルスロットへ対応付ける。
    /// @details KernelSpec、CompiledKernel、DistanceKernel、および CompiledDistanceKernel で共有される
    /// 深さ優先・左から右の平坦化メタデータを記録する。
    struct ParameterBinding
    {
        /// @brief 平坦化されたカーネルパラメータベクタ内の 0 始まりインデックス。
        std::size_t index = 0;
        /// @brief 深さ優先・左から右の走査順における 0 始まりリーフインデックス。
        std::size_t leaf_id = 0;
        /// @brief そのリーフ内における 0 始まりパラメータインデックス。
        std::size_t local_index = 0;

        /// @brief 2 つの ParameterBinding 記述子間の値等価性を判定する。
        /// @details 平坦化インデックス、leaf_id、および local_index を比較する。
        /// @param[in] lhs 左辺の ParameterBinding オペランド。
        /// @param[in] rhs 右辺の ParameterBinding オペランド。
        /// @return 3 つのバインディングインデックスがすべて一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const ParameterBinding& lhs, const ParameterBinding& rhs
        ) noexcept = default;
    };

    /// @brief コンパイル済みカーネルツリーの評価に必要な入力表現。
    /// @details 式ツリー内の全リーフにわたる座標依存対距離依存の要件を集約する。
    enum class CoordMode : std::uint8_t
    {
        /// @brief 等方性距離リーフのみ。二乗距離行列を受け入れる。
        Dist,
        /// @brief 座標依存リーフ（ARD または Linear）。入力点行列を必要とする。
        Points,
        /// @brief Constant および White リーフのみ。距離形状または座標のいずれでも受け入れる。
        Either,
        /// @brief 等方性距離リーフと座標依存リーフの混在。
        Mixed,
    };

    /// @brief 全 10 種の組み込みカーネルリーフ型およびユーザー定義カスタムリーフの variant。
    /// @details KernelSpec ツリーのリーフに格納される値セマンティクスなリーフ設定を保持する。
    using KernelLeaf = std::variant<
        RbfKernel,
        RbfArdKernel,
        MaternKernel,
        MaternArdKernel,
        PeriodicKernel,
        RationalQuadraticKernel,
        RationalQuadraticArdKernel,
        ConstantKernel,
        LinearKernel,
        WhiteKernel>;

    /// @brief コンパイルまで倍精度パラメータを保持する宣言レイヤのカーネル式ツリー。
    /// @details 不変な二項和・積合成（+、*）、制約なし対数空間でのアトミックなコピーオンライト
    /// パラメータ更新、および CompiledKernel<T> へのコンパイルをサポートする。
    class KernelSpec
    {
    public:
        /// @brief 任意の組み込みまたはカスタムカーネルリーフからリーフ仕様を構築する。
        /// @details KernelLeaf 内の任意のリーフ型を単一リーフの KernelSpec へ暗黙変換する。
        /// @param[in] leaf 組み込みまたはカスタムカーネルリーフ値。
        /* implicit */ KernelSpec(KernelLeaf leaf);

        /// @brief 子部分木を共有してカーネル仕様をコピー構築する。
        /// @param[in] other コピー元のカーネル仕様。
        KernelSpec(const KernelSpec& other);

        /// @brief カーネル仕様をムーブ構築する。
        /// @param[in,out] other ムーブ元のカーネル仕様。
        KernelSpec(KernelSpec&& other) noexcept;

        /// @brief カーネル仕様をコピー代入する。
        /// @param[in] other コピー元のカーネル仕様。
        /// @return *this への参照。
        KernelSpec& operator=(const KernelSpec& other);

        /// @brief カーネル仕様をムーブ代入する。
        /// @param[in,out] other ムーブ元のカーネル仕様。
        /// @return *this への参照。
        KernelSpec& operator=(KernelSpec&& other) noexcept;

        /// @brief 深いツリーでのスタック消費量を抑えるため、式ツリーを反復的に破棄する。
        ~KernelSpec() noexcept;


        /// @brief 2 つのカーネル仕様の和を構築する。
        /// @details k_sum(x, x') = lhs(x, x') + rhs(x, x') を不変な二項 AST ノードとして合成する。
        /// @param[in] lhs 左辺の加算カーネル。
        /// @param[in] rhs 右辺の加算カーネル。
        /// @return lhs + rhs を表す合成 KernelSpec。
        [[nodiscard]] static KernelSpec sum(KernelSpec lhs, KernelSpec rhs);

        /// @brief 2 つのカーネル仕様の積を構築する。
        /// @details k_prod(x, x') = lhs(x, x') * rhs(x, x') を不変な二項 AST ノードとして合成する。
        /// @param[in] lhs 左辺の乗算カーネル。
        /// @param[in] rhs 右辺の乗算カーネル。
        /// @return lhs * rhs を表す合成 KernelSpec。
        [[nodiscard]] static KernelSpec product(KernelSpec lhs, KernelSpec rhs);

        /// @brief ツリー内の対数空間ハイパーパラメータの総数を返す。
        /// @details 式ツリー内の全リーフにわたるパラメータ数を合計する。
        /// @return カーネルハイパーパラメータの総数。
        [[nodiscard]] std::size_t num_params() const noexcept;

        /// @brief 深さ優先・左から右のリーフ順で平坦化された対数空間ハイパーパラメータを書き込む。
        /// @details out を埋める前に out.size() == num_params() を検証する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、長さ不一致またはリーフ問い合わせエラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params から全リーフのパラメータをアトミックに更新する。
        /// @details 検証済みの式ツリーのコピーを再構築し、すべてのリーフがパラメータスライスを
        /// 受け入れた場合にのみ *this を置換する。エラー発生時は *this を変更しない。
        /// @param[in] params 長さ num_params() の制約なし対数空間パラメータの入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・範囲違反時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != num_params() の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかの対数空間パラメータが NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかの値がリーフの区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 深さ優先・左から右のリーフ順で平坦化された開区間を書き込む。
        /// @details 順序は get_params() および set_params() と一致する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、長さ不一致またはリーフ問い合わせエラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 深さ優先・左から右の順で平坦化されたパラメータとリーフのバインディングを返す。
        /// @details 各 ParameterBinding は平坦化パラメータインデックスを所属リーフとローカルスロットへ対応付ける。
        /// @return 長さ num_params() の ParameterBinding 記述子ベクタ。
        [[nodiscard]] std::vector<ParameterBinding> parameter_bindings() const;

        /// @brief ツリーが必要とする入力座標モードを返す。
        /// @details 和および積にわたってリーフの CoordMode 値を再帰的に結合する。
        /// @return 式ツリー全体の集約 CoordMode。
        [[nodiscard]] CoordMode coord_mode() const noexcept;

        /// @brief この仕様をスカラ型 T 用の結合則平坦化済み実行カーネルへコンパイルする。
        /// @details CompiledKernel<T>::from_spec(*this) を呼び出す。
        /// @tparam T カーネル評価のスカラ型（double または float）。
        /// @return コンパイル済み実行レイヤの CompiledKernel<T>。
        template <KernelScalarConcept T> [[nodiscard]] CompiledKernel<T> compile() const;

        /// @brief 2 つのカーネル仕様を加算で合成する。
        /// @details KernelSpec::sum(lhs, rhs) と等価。
        /// @param[in] lhs 左辺の加算カーネル。
        /// @param[in] rhs 右辺の加算カーネル。
        /// @return 合成された和の KernelSpec。
        friend KernelSpec operator+(KernelSpec lhs, KernelSpec rhs);

        /// @brief 2 つのカーネル仕様を乗算で合成する。
        /// @details KernelSpec::product(lhs, rhs) と等価。
        /// @param[in] lhs 左辺の乗算カーネル。
        /// @param[in] rhs 右辺の乗算カーネル。
        /// @return 合成された積の KernelSpec。
        friend KernelSpec operator*(KernelSpec lhs, KernelSpec rhs);

    private:
        /// @brief lhs + rhs を表す内部 AST ノード。
        /// @details 両方の子仕様への共有不変ポインタを保持する。
        struct SumNode
        {
            /// @brief 左辺の加算部分木。
            mutable std::shared_ptr<const KernelSpec> lhs;
            /// @brief 右辺の加算部分木。
            mutable std::shared_ptr<const KernelSpec> rhs;
        };

        /// @brief lhs * rhs を表す内部 AST ノード。
        /// @details 両方の子仕様への共有不変ポインタを保持する。
        struct ProductNode
        {
            /// @brief 左辺の乗算部分木。
            mutable std::shared_ptr<const KernelSpec> lhs;
            /// @brief 右辺の乗算部分木。
            mutable std::shared_ptr<const KernelSpec> rhs;
        };

        /// @brief 内部合成ノード構築を区別するための空タグ。
        struct InternalTag
        {
        };

        /// @brief リーフノード、和ノード、または積ノードの判別共用体。
        using NodeVariant = std::variant<KernelLeaf, SumNode, ProductNode>;

        /// @brief 合成 SumNode または ProductNode を初期化する非公開コンストラクタ。
        /// @details 内部ファクトリメソッド向けに InternalTag で区別される。
        /// @param[in] node 構築済みの NodeVariant ペイロード。
        KernelSpec(InternalTag, NodeVariant node) noexcept : node_(std::move(node)) {}

        /// @brief 格納された AST variant ノード（リーフ、和、または積）。
        NodeVariant node_;

        template <KernelScalarConcept T> friend class CompiledKernel;
        friend struct KernelSpecAccess;
        friend struct KernelSpecPersistAccess;
        friend struct DistanceKernelAccess;
    };

    /// @brief 2 つのカーネル仕様を加算で合成する。
    /// @details KernelSpec::sum(lhs, rhs) と等価。
    /// @param[in] lhs 左辺の加算カーネル。
    /// @param[in] rhs 右辺の加算カーネル。
    /// @return 合成された和の KernelSpec。
    [[nodiscard]] KernelSpec operator+(KernelSpec lhs, KernelSpec rhs);

    /// @brief 2 つのカーネル仕様を乗算で合成する。
    /// @details KernelSpec::product(lhs, rhs) と等価。
    /// @param[in] lhs 左辺の乗算カーネル。
    /// @param[in] rhs 右辺の乗算カーネル。
    /// @return 合成された積の KernelSpec。
    [[nodiscard]] KernelSpec operator*(KernelSpec lhs, KernelSpec rhs);

}  // namespace cxxgpr
