// SPDX-License-Identifier: Apache-2.0
/// @file distance.hpp
/// @brief 外部提供二乗距離カーネル式ツリー、スロット記述子、および検証済みストア。
/// @details 任意の tidy 検証・修復付きで呼び出し側提供の二乗距離テーブルをゼロアロケーション評価するための
/// DistanceOnly / WithPoints モードタグ、SlotId / SlotDescriptor、ScalarDistance / ArdDistance スロットファクトリ、
/// DistanceKernel<Mode>、DistanceSource、CheckedDistanceStore<T>、および CompiledDistanceKernel<T> を
/// 宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/kernel/spec.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief 外部提供二乗距離（および Constant / White）のみを読み取る距離カーネルを示すタグ。
    /// @details DistanceKernel<DistanceOnly> 式ではすべての距離依存リーフが DistanceSource スロットを
    /// 読み取るため、評価時に点座標行列 x を必要としない。
    struct DistanceOnly
    {
    };

    /// @brief 外部提供二乗距離と座標リーフを混在させ得る距離カーネルを示すタグ。
    /// @details DistanceKernel<WithPoints> は外部提供距離リーフと、点座標 x から直接評価される
    /// KernelSpec 部分木の混在を許容する。
    struct WithPoints
    {
    };

    /// @brief DistanceKernel で有効なモードタグを制約するコンセプト。
    /// @details DistanceOnly および WithPoints のみが満たす。
    /// @tparam C 候補となる距離モードタグ型。
    template <typename C>
    concept DistanceModeConcept = std::same_as<C, DistanceOnly> || std::same_as<C, WithPoints>;

    /// @brief 外部提供二乗距離スロットのプロセス一意な識別子。
    /// @details 合成カーネルツリー全体で外部提供距離テーブルを一意にバインドできるよう、
    /// ScalarDistance および ArdDistance によりアトミックカウンタから単調生成される。
    class SlotId
    {
    public:
        /// @brief 数値識別子値を返す。
        /// @details 診断出力や連想コンテナの検索キーに有用。
        /// @return プロセス一意な 64 ビットスロット識別子。
        [[nodiscard]] constexpr std::uint64_t value() const noexcept { return value_; }

        /// @brief 2 つのスロット識別子の等価性を比較する。
        /// @details 基盤となる数値スロット識別子を比較する。
        /// @param[in] lhs 左辺の SlotId オペランド。
        /// @param[in] rhs 右辺の SlotId オペランド。
        /// @return 両 SlotId インスタンスが同一スロットを指す場合は true。
        [[nodiscard]] friend constexpr bool operator==(const SlotId& lhs, const SlotId& rhs) noexcept = default;

        /// @brief 2 つのスロット識別子間の三方比較を行う。
        /// @details 数値識別子値により SlotId インスタンスを決定的に順序付ける。
        /// @param[in] lhs 左辺の SlotId オペランド。
        /// @param[in] rhs 右辺の SlotId オペランド。
        /// @return 数値の比較に基づく強順序結果。
        [[nodiscard]] friend constexpr auto operator<=>(const SlotId& lhs, const SlotId& rhs) noexcept = default;

    private:
        friend class ScalarDistance;
        friend class ArdDistance;

        /// @brief 割り当てられた一意の整数値をラップして SlotId を構築する。
        /// @details 呼び出し側が ScalarDistance または ArdDistance 経由でのみ SlotId を取得できるよう非公開。
        /// @param[in] value 単調に割り当てられたプロセス一意な識別子。
        explicit constexpr SlotId(std::uint64_t value) noexcept : value_(value) {}

        /// @brief 単調増加するプロセス一意な数値識別子。
        std::uint64_t value_ = 0;
    };

    /// @brief DistanceKernel に登録された 1 つの距離スロットを深さ優先初出順で記述する。
    /// @details 一意の SlotId、任意の ARD 特徴量数、およびスカラスロット（ard_dims == std::nullopt）と
    /// ARD スロットで個別に割り振られた 0 始まりのテーブルインデックス `at` を記録する。
    struct SlotDescriptor
    {
        /// @brief ScalarDistance または ArdDistance ハンドルと一致する一意のスロット識別子。
        SlotId id;
        /// @brief ARD スロットの特徴量次元数、またはスカラスロットの場合は std::nullopt。
        std::optional<std::size_t> ard_dims;
        /// @brief 同一形状（スカラまたは ARD）のスロット内における 0 始まりインデックス。
        std::size_t at = 0;

        /// @brief 2 つの SlotDescriptor インスタンス間の値等価性を判定する。
        /// @details id、ard_dims、および形状ローカルインデックス at を比較する。
        /// @param[in] lhs 左辺の SlotDescriptor オペランド。
        /// @param[in] rhs 右辺の SlotDescriptor オペランド。
        /// @return すべてのフィールドが一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const SlotDescriptor& lhs, const SlotDescriptor& rhs
        ) noexcept = default;
    };

    /// @brief 宣言レイヤの距離カーネル式ツリーの前方宣言。
    /// @details DistanceModeConcept（DistanceOnly または WithPoints）でパラメータ化される。
    /// @tparam Mode 距離カーネルモードタグ。
    template <DistanceModeConcept Mode> class DistanceKernel;

    /// @brief 実行レイヤのコンパイル済み距離カーネルの前方宣言。
    /// @details 検証済みの CheckedDistanceStore<T> テーブル（および任意の座標リーフ）を評価する。
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class CompiledDistanceKernel;

    /// @brief 等方性の組み込みまたはカスタムカーネルリーフをバインドする外部提供等方性二乗距離スロット。
    /// @details 各 ScalarDistance インスタンスは固有の SlotId を所有し、そのスカラ距離テーブルを読み取る
    /// 単一リーフ DistanceKernel<DistanceOnly> 式のファクトリとして機能する。
    class ScalarDistance
    {
    public:
        /// @brief プロセス一意な SlotId を持つ新しいスカラ距離スロットを生成する。
        /// @details グローバルスロットカウンタから新しい識別子をアトミックに割り当てる。
        ScalarDistance();

        /// @brief スロット識別子を返す。
        /// @details DistanceSource::bind_scalar() と組み合わせて、このスロット用の n x n または n x m
        /// 行列を提供するために使用する。
        /// @return このスカラ距離スロットのプロセス一意な SlotId。
        [[nodiscard]] constexpr SlotId slot() const noexcept { return id_; }

        /// @brief 等方性 RBF リーフをこのスカラ距離スロットにバインドする。
        /// @details 提供された二乗距離 d^2 上で exp(-d^2 / (2 * l^2)) を評価する。
        /// @param[in] leaf 設定済みの RbfKernel リーフ。
        /// @return このスロットを読み取る単一リーフ DistanceKernel<DistanceOnly>。
        [[nodiscard]] DistanceKernel<DistanceOnly> rbf(RbfKernel leaf) const;

        /// @brief 等方性 Matern リーフをこのスカラ距離スロットにバインドする。
        /// @details 提供された二乗距離の平方根 sqrt(d^2) 上で Matern(nu) を評価する。
        /// @param[in] leaf 設定済みの MaternKernel リーフ。
        /// @return このスロットを読み取る単一リーフ DistanceKernel<DistanceOnly>。
        [[nodiscard]] DistanceKernel<DistanceOnly> matern(MaternKernel leaf) const;

        /// @brief 等方性 Periodic リーフをこのスカラ距離スロットにバインドする。
        /// @details 提供された二乗距離上で exp(-2 * sin^2(pi * sqrt(d^2) / p) / l^2) を評価する。
        /// @param[in] leaf 設定済みの PeriodicKernel リーフ。
        /// @return このスロットを読み取る単一リーフ DistanceKernel<DistanceOnly>。
        [[nodiscard]] DistanceKernel<DistanceOnly> periodic(PeriodicKernel leaf) const;

        /// @brief 等方性 RationalQuadratic リーフをこのスカラ距離スロットにバインドする。
        /// @details 提供された二乗距離上で (1 + d^2 / (2 * alpha * l^2))^(-alpha) を評価する。
        /// @param[in] leaf 設定済みの RationalQuadraticKernel リーフ。
        /// @return このスロットを読み取る単一リーフ DistanceKernel<DistanceOnly>。
        [[nodiscard]] DistanceKernel<DistanceOnly> rational_quadratic(RationalQuadraticKernel leaf) const;

    private:
        /// @brief 割り当てられたプロセス一意なスロット識別子。
        SlotId id_;
    };

    /// @brief ARD 組み込みカーネルリーフをバインドする外部提供 ARD 次元別二乗距離スロット。
    /// @details バインドされるすべての ARD リーフの次元数が dims() と一致することを強制する。
    class ArdDistance
    {
    public:
        /// @brief dims > 0 次元用の ARD 距離スロットを生成する。
        /// @details dims == 0 を EmptyInput で拒否し、新しいプロセス一意な SlotId を割り当てる。
        /// @param[in] dims 期待される次元別二乗距離テーブルの個数。
        /// @return 検証済みの ArdDistance ハンドル、または dims == 0 の場合は GprError。
        /// @retval GprErrorCode::EmptyInput dims == 0 の場合。
        [[nodiscard]] static std::expected<ArdDistance, GprError> create(std::size_t dims);

        /// @brief スロット識別子を返す。
        /// @details DistanceSource::bind_ard() と組み合わせて dims 個の次元別距離テーブルを提供するために使用する。
        /// @return この ARD 距離スロットのプロセス一意な SlotId。
        [[nodiscard]] constexpr SlotId slot() const noexcept { return id_; }

        /// @brief このスロットが期待する特徴量次元数を返す。
        /// @details バインドされるすべての ARD リーフおよび提供される DistanceSource
        /// 配列はこの個数と一致する必要がある。
        /// @return 正の特徴量次元数 dims_。
        [[nodiscard]] constexpr std::size_t dims() const noexcept { return dims_; }

        /// @brief 次元数が dims() と一致する ARD RBF リーフをバインドする。
        /// @details 長さスケールの個数が dims() と異なるリーフは拒否する。
        /// @param[in] leaf 設定済みの RbfArdKernel リーフ。
        /// @return 単一リーフ DistanceKernel<DistanceOnly>、または次元不一致時は GprError。
        /// @retval GprErrorCode::DimensionMismatch leaf.num_params() != dims() の場合。
        [[nodiscard]] std::expected<DistanceKernel<DistanceOnly>, GprError> rbf_ard(RbfArdKernel leaf) const;

        /// @brief 次元数が dims() と一致する ARD Matern リーフをバインドする。
        /// @details 長さスケールの個数が dims() と異なるリーフは拒否する。
        /// @param[in] leaf 設定済みの MaternArdKernel リーフ。
        /// @return 単一リーフ DistanceKernel<DistanceOnly>、または次元不一致時は GprError。
        /// @retval GprErrorCode::DimensionMismatch leaf.num_params() != dims() の場合。
        [[nodiscard]] std::expected<DistanceKernel<DistanceOnly>, GprError> matern_ard(MaternArdKernel leaf) const;

        /// @brief 次元数が dims() と一致する ARD RationalQuadratic リーフをバインドする。
        /// @details 長さスケールの個数が dims() と異なるリーフは拒否する。
        /// @param[in] leaf 設定済みの RationalQuadraticArdKernel リーフ。
        /// @return 単一リーフ DistanceKernel<DistanceOnly>、または次元不一致時は GprError。
        /// @retval GprErrorCode::DimensionMismatch leaf.lengthscales().size() != dims() の場合。
        [[nodiscard]] std::expected<DistanceKernel<DistanceOnly>, GprError> rational_quadratic_ard(
            RationalQuadraticArdKernel leaf
        ) const;

    private:
        /// @brief 検証済みの SlotId と次元数から ArdDistance ハンドルを構築する。
        /// @details dims > 0 の検証後に ArdDistance::create() から呼び出される。
        /// @param[in] id 割り当てられたプロセス一意な SlotId。
        /// @param[in] dims 正の特徴量次元数。
        ArdDistance(SlotId id, std::size_t dims) noexcept : id_(id), dims_(dims) {}

        /// @brief 割り当てられたプロセス一意なスロット識別子。
        SlotId id_;
        /// @brief 必要な次元別二乗距離ブロックの個数。
        std::size_t dims_ = 0;
    };

    /// @brief 外部提供二乗距離スロットをサポートする宣言レイヤのカーネル式。
    /// @details 外部提供距離リーフ、ConstantKernel、WhiteKernel、および（WithPoints モードでは）
    /// 座標評価 KernelSpec 部分木を合成し、アトミックな対数空間更新および CompiledDistanceKernel<T> への
    /// コンパイルを提供する。
    /// @tparam Mode 距離モードタグ（DistanceOnly または WithPoints）。
    template <DistanceModeConcept Mode = DistanceOnly> class DistanceKernel
    {
    public:
        /// @brief DistanceKernel をコピー構築する。
        /// @details 基盤となる不変 AST ルートノードを共有する。
        DistanceKernel(const DistanceKernel&) = default;

        /// @brief DistanceKernel をコピー代入する。
        /// @details 基盤となる不変 AST ルートノードを共有する。
        /// @return この DistanceKernel への参照。
        DistanceKernel& operator=(const DistanceKernel&) = default;

        /// @brief DistanceKernel をムーブ構築する。
        /// @details ルートノードポインタの所有権を移転する。
        DistanceKernel(DistanceKernel&&) noexcept = default;

        /// @brief DistanceKernel をムーブ代入する。
        /// @details ルートノードポインタの所有権を移転する。
        /// @return この DistanceKernel への参照。
        DistanceKernel& operator=(DistanceKernel&&) noexcept = default;

        /// @brief 深いツリーでスタックオーバーフローを起こさないよう DistanceKernel を反復的に破棄する。
        /// @details 共有 AST ノード参照を解放する。
        ~DistanceKernel() noexcept;

        /// @brief ConstantKernel リーフから DistanceKernel を構築する。
        /// @details ConstantKernel は外部提供距離も座標も必要としないため、DistanceOnly と WithPoints の
        /// 両モードで利用できる。
        /// @param[in] leaf ConstantKernel 振幅リーフ。
        /* implicit */ DistanceKernel(ConstantKernel leaf);

        /// @brief WhiteKernel リーフから DistanceKernel を構築する。
        /// @details WhiteKernel は正方学習対角成分のみに適用されるため、DistanceOnly と WithPoints の
        /// 両モードで利用できる。
        /// @param[in] leaf WhiteKernel ノイズリーフ。
        /* implicit */ DistanceKernel(WhiteKernel leaf);

        /// @brief DistanceKernel<DistanceOnly> を DistanceKernel<WithPoints> へ昇格する。
        /// @details 内部 AST ノードを WithPoints 特殊化へ深く変換する。
        /// @param[in] other 変換元の DistanceOnly 距離カーネル式。
        /* implicit */ DistanceKernel(const DistanceKernel<DistanceOnly>& other)
            requires std::same_as<Mode, WithPoints>;

        /// @brief 座標ベースの KernelSpec から DistanceKernel<WithPoints> を構築する。
        /// @details coord_spec 内の全リーフを座標評価部分木としてラップする。
        /// @param[in] coord_spec 座標評価のカーネル式ツリー。
        /* implicit */ DistanceKernel(const KernelSpec& coord_spec)
            requires std::same_as<Mode, WithPoints>;

        /// @brief このカーネルを WithPoints モードへ昇格する。
        /// @details すでに WithPoints モードであればコピーを返し、DistanceOnly であれば昇格する。
        /// @return DistanceKernel<WithPoints> 型として表される等価なカーネル式。
        [[nodiscard]] DistanceKernel<WithPoints> with_points() const;

        /// @brief ツリー内の対数空間ハイパーパラメータの総数を返す。
        /// @details すべての外部提供距離リーフおよび座標リーフのパラメータ数を合計する。
        /// @return ハイパーパラメータの総数。
        [[nodiscard]] std::size_t num_params() const noexcept;

        /// @brief 深さ優先・左から右の順で平坦化された対数空間ハイパーパラメータを書き込む。
        /// @details ツリーを走査する前に out.size() == num_params() を検証する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、長さ不一致またはリーフエラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params から全リーフのパラメータをアトミックに更新する。
        /// @details 検証済みの不変 AST を再構築し、全リーフが成功した場合にのみ root_ を入れ替えるため、
        /// 失敗時は *this を変更しない。
        /// @param[in] params 長さ num_params() の制約なし対数空間パラメータの入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限値・範囲エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != num_params() の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかの対数空間パラメータが NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかの値がリーフの境界外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 深さ優先・左から右の順で平坦化された開区間を書き込む。
        /// @details 順序は get_params() および set_params() と一致する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、長さ不一致またはリーフエラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 深さ優先・左から右の順で平坦化されたパラメータとリーフのバインディングを返す。
        /// @details 各平坦化パラメータインデックスを深さ優先リーフ ID とリーフローカルスロットへ対応付ける。
        /// @return 長さ num_params() の ParameterBinding 記述子ベクタ。
        [[nodiscard]] std::vector<ParameterBinding> parameter_bindings() const;

        /// @brief このカーネルが参照する一意の距離スロットを深さ優先初出順で返す。
        /// @details 同一 SlotId への重複参照を排除しつつ、スカラスロットと ARD スロットで個別の 0 始まり
        /// インデックス `at` を割り当てる。
        /// @return 一意な SlotDescriptor エントリのベクタ。
        [[nodiscard]] std::vector<SlotDescriptor> slots() const;

        /// @brief このカーネルが参照するスカラ距離スロットの個数を返す。
        /// @details slots() 内で ard_dims が std::nullopt であるエントリを数える。
        /// @return 一意なスカラ距離スロットの個数。
        [[nodiscard]] std::size_t num_scalar_slots() const;

        /// @brief このカーネルが参照する ARD 距離スロットの個数を返す。
        /// @details slots() 内で ard_dims が値を持つエントリを数える。
        /// @return 一意な ARD 距離スロットの個数。
        [[nodiscard]] std::size_t num_ard_slots() const;

        /// @brief この仕様を実行レイヤの CompiledDistanceKernel<T> へコンパイルする。
        /// @details 和と積を結合則に従って平坦化し、ARD 長さスケールをキャッシュし、一意な
        /// SlotDescriptor マッピングを記録する。
        /// @tparam T カーネル評価のスカラ型（double または float）。
        /// @return コンパイル済み実行レイヤの CompiledDistanceKernel<T>。
        template <KernelScalarConcept T> [[nodiscard]] CompiledDistanceKernel<T> compile() const;

    private:
        /// @brief 内部不変 AST ノードの variant（外部提供スカラ、外部提供 ARD、座標リーフ、和、積）。
        struct InternalNode;

        /// @brief 共有不変ルートノードから DistanceKernel を初期化する非公開コンストラクタ。
        /// @details ファクトリ、合成演算子、および昇格コンストラクタで内部的に使用される。
        /// @param[in] root 共有不変ルート AST ノード。
        explicit DistanceKernel(std::shared_ptr<const InternalNode> root) noexcept : root_(std::move(root)) {}

        /// @brief 距離カーネル AST の共有不変ルートノード。
        std::shared_ptr<const InternalNode> root_;

        friend class ScalarDistance;
        friend class ArdDistance;
        template <DistanceModeConcept OtherMode> friend class DistanceKernel;
        template <KernelScalarConcept T> friend class CompiledDistanceKernel;
        friend struct DistanceKernelAccess;
    };

    /// @brief 2 つの DistanceOnly カーネルを加算で合成する。
    /// @details DistanceOnly モードの合成和ノード k_lhs + k_rhs を生成する。
    /// @param[in] lhs 左辺の DistanceOnly 加算項。
    /// @param[in] rhs 右辺の DistanceOnly 加算項。
    /// @return 合成された DistanceKernel<DistanceOnly>。
    [[nodiscard]] DistanceKernel<DistanceOnly> operator+(
        DistanceKernel<DistanceOnly> lhs, DistanceKernel<DistanceOnly> rhs
    );

    /// @brief 2 つの DistanceOnly カーネルを乗算で合成する。
    /// @details DistanceOnly モードの合成積ノード k_lhs * k_rhs を生成する。
    /// @param[in] lhs 左辺の DistanceOnly 乗算因子。
    /// @param[in] rhs 右辺の DistanceOnly 乗算因子。
    /// @return 合成された DistanceKernel<DistanceOnly>。
    [[nodiscard]] DistanceKernel<DistanceOnly> operator*(
        DistanceKernel<DistanceOnly> lhs, DistanceKernel<DistanceOnly> rhs
    );

    /// @brief 2 つの WithPoints カーネルを加算で合成する。
    /// @details WithPoints モードの合成和ノード k_lhs + k_rhs を生成する。
    /// @param[in] lhs 左辺の WithPoints 加算項。
    /// @param[in] rhs 右辺の WithPoints 加算項。
    /// @return 合成された DistanceKernel<WithPoints>。
    [[nodiscard]] DistanceKernel<WithPoints> operator+(DistanceKernel<WithPoints> lhs, DistanceKernel<WithPoints> rhs);

    /// @brief 2 つの WithPoints カーネルを乗算で合成する。
    /// @details WithPoints モードの合成積ノード k_lhs * k_rhs を生成する。
    /// @param[in] lhs 左辺の WithPoints 乗算因子。
    /// @param[in] rhs 右辺の WithPoints 乗算因子。
    /// @return 合成された DistanceKernel<WithPoints>。
    [[nodiscard]] DistanceKernel<WithPoints> operator*(DistanceKernel<WithPoints> lhs, DistanceKernel<WithPoints> rhs);

    /// @brief DistanceKernel と座標 KernelSpec を WithPoints モードで加算合成する。
    /// @details 加算前に lhs を昇格し rhs を WithPoints 部分木へ変換する。
    /// @param[in] lhs 外部提供距離カーネルの加算項。
    /// @param[in] rhs 座標評価 KernelSpec の加算項。
    /// @return 合成された DistanceKernel<WithPoints>。
    [[nodiscard]] DistanceKernel<WithPoints> operator+(const DistanceKernel<DistanceOnly>& lhs, const KernelSpec& rhs);

    /// @brief 座標 KernelSpec と DistanceKernel を WithPoints モードで加算合成する。
    /// @details 加算前に lhs を変換し rhs を WithPoints 部分木へ昇格する。
    /// @param[in] lhs 座標評価 KernelSpec の加算項。
    /// @param[in] rhs 外部提供距離カーネルの加算項。
    /// @return 合成された DistanceKernel<WithPoints>。
    [[nodiscard]] DistanceKernel<WithPoints> operator+(const KernelSpec& lhs, const DistanceKernel<DistanceOnly>& rhs);

    /// @brief DistanceKernel と座標 KernelSpec を WithPoints モードで乗算合成する。
    /// @details 乗算前に lhs を昇格し rhs を WithPoints 部分木へ変換する。
    /// @param[in] lhs 外部提供距離カーネルの乗算因子。
    /// @param[in] rhs 座標評価 KernelSpec の乗算因子。
    /// @return 合成された DistanceKernel<WithPoints>。
    [[nodiscard]] DistanceKernel<WithPoints> operator*(const DistanceKernel<DistanceOnly>& lhs, const KernelSpec& rhs);

    /// @brief 座標 KernelSpec と DistanceKernel を WithPoints モードで乗算合成する。
    /// @details 乗算前に lhs を変換し rhs を WithPoints 部分木へ昇格する。
    /// @param[in] lhs 座標評価 KernelSpec の乗算因子。
    /// @param[in] rhs 外部提供距離カーネルの乗算因子。
    /// @return 合成された DistanceKernel<WithPoints>。
    [[nodiscard]] DistanceKernel<WithPoints> operator*(const KernelSpec& lhs, const DistanceKernel<DistanceOnly>& rhs);

    /// @brief 単一の準備呼び出しに向けて、呼び出し側提供の二乗距離テーブルをスロットへバインドする。
    /// @details CheckedDistanceStore 準備前に、SlotId と対になる非所有の倍精度または単精度 MatrixRef ビューと
    /// 任意の tidy 許容誤差または検証スキップ制御を収集する。
    class DistanceSource
    {
    public:
        /// @brief 単一の倍精度スカラ二乗距離テーブル（正方時は n x n、相互時は n x m）をバインドする。
        /// @details 後続の prepare_square() または prepare_cross()
        /// 時に検証されるスカラスロットバインディングを追加する。
        /// @param[in] slot ScalarDistance::slot() から取得した対象スカラ SlotId。
        /// @param[in] d2 倍精度の列優先二乗距離行列ビュー。
        /// @return フルーエントなチェーン呼び出しのための *this への参照。
        DistanceSource& bind_scalar(SlotId slot, MatrixRef<double> d2);

        /// @brief 単一の単精度スカラ二乗距離テーブル（正方時は n x n、相互時は n x m）をバインドする。
        /// @details RFP コレスキー分解用に float で格納され、反復改良および予測時には double へ拡張される。
        /// @param[in] slot ScalarDistance::slot() から取得した対象スカラ SlotId。
        /// @param[in] d2 単精度の列優先二乗距離行列ビュー。
        /// @return フルーエントなチェーン呼び出しのための *this への参照。
        DistanceSource& bind_scalar(SlotId slot, MatrixRef<float> d2);

        /// @brief 次元別の倍精度 ARD 二乗距離テーブル（長さ dims）をスロットにバインドする。
        /// @details MatrixRef<double> ビューのスパンを内部エントリストレージへコピーする。
        /// @param[in] slot ArdDistance::slot() から取得した対象 ARD SlotId。
        /// @param[in] d2_per_dim ARD 次元ごとに 1 つずつ用意された倍精度列優先二乗距離行列のスパン。
        /// @return フルーエントなチェーン呼び出しのための *this への参照。
        DistanceSource& bind_ard(SlotId slot, std::span<const MatrixRef<double>> d2_per_dim);

        /// @brief 次元別の単精度 ARD 二乗距離テーブル（長さ dims）をスロットにバインドする。
        /// @details RFP コレスキー分解用に float で格納され、反復改良および予測時には double へ拡張される。
        /// @param[in] slot ArdDistance::slot() から取得した対象 ARD SlotId。
        /// @param[in] d2_per_dim ARD 次元ごとに 1 つずつ用意された単精度列優先二乗距離行列のスパン。
        /// @return フルーエントなチェーン呼び出しのための *this への参照。
        DistanceSource& bind_ard(SlotId slot, std::span<const MatrixRef<float>> d2_per_dim);

        /// @brief 相対許容誤差内の軽微な負値・対角誤差・非対称違反の修復を有効化する。
        /// @details 負要素 >= -rel_tol * max_abs、対角 |d2(i,i)| <= rel_tol * max_abs、および
        /// 非対称性 |d2(i,j) - d2(j,i)| <= rel_tol * max_abs を許容し、負値を 0 にクランプ、正方対角を 0 に設定、
        /// 非対角ペアを平均化して対称化する。assume_valid(true) との併用は不可。
        ///
        /// @param[in] rel_tol max_abs に対する非負の有限相対許容誤差乗数。
        /// @return フルーエントなチェーン呼び出しのための *this への参照。
        DistanceSource& tidy(double rel_tol);

        /// @brief 呼び出し側がテーブルの妥当性を保証する場合に要素レベルの値検証スキップを選択する。
        /// @details 要素スキャン（有限性、非負性、ゼロ対角、対称性、および格納範囲チェック）のみをスキップし、
        /// すべての O(1) スロット・空チェック・長さ・次元チェックは維持する。
        /// assume_valid(true) と tidy() の併用は GprErrorCode::InvalidConfig で拒否される。
        /// @param[in] skip 要素レベル検証をスキップする場合は true、有効のままにする場合は false。
        /// @return フルーエントなチェーン呼び出しのための *this への参照。
        DistanceSource& assume_valid(bool skip = true) noexcept;

        /// @brief 設定されている tidy 相対許容誤差を返す（有効な場合）。
        /// @details 厳密な検証が有効な場合は std::nullopt を返す。
        /// @return 設定された相対許容誤差または std::nullopt。
        [[nodiscard]] std::optional<double> tidy_tolerance() const noexcept { return tidy_rel_tol_; }

        /// @brief assume_valid() により要素レベル検証がスキップされている場合に true を返す。
        /// @details assumes_valid() が true の場合でも構造・スロット・長さ・次元チェックは実行される。
        /// @return このソースで assume_valid(true) が設定されている場合は true。
        [[nodiscard]] bool assumes_valid() const noexcept { return assume_valid_; }

    private:
        /// @brief 1 つのスカラスロット ID と提供された double または float
        /// 二乗距離ビューを関連付けるバインディングエントリ。
        struct ScalarEntry
        {
            /// @brief バインドされたスカラスロット識別子。
            SlotId slot;
            /// @brief 倍精度または単精度の外部提供二乗距離への非所有列優先ビュー。
            std::variant<MatrixRef<double>, MatrixRef<float>> d2;
        };

        /// @brief 1 つの ARD スロット ID と次元別の double または float
        /// 二乗距離ビューを関連付けるバインディングエントリ。
        struct ArdEntry
        {
            /// @brief バインドされた ARD スロット識別子。
            SlotId slot;
            /// @brief 倍精度または単精度の次元別非所有二乗距離ビュー。
            std::variant<std::vector<MatrixRef<double>>, std::vector<MatrixRef<float>>> d2_per_dim;
        };

        /// @brief 登録済みのスカラスロットバインディング。
        std::vector<ScalarEntry> scalars_;
        /// @brief 登録済みの ARD スロットバインディング。
        std::vector<ArdEntry> ards_;
        /// @brief ストア準備時の tidy 修復を有効化する任意の相対許容誤差。
        std::optional<double> tidy_rel_tol_;
        /// @brief 呼び出し側が要素レベルの値検証スキップを選択している場合は true。
        bool assume_valid_{false};

        friend struct DistanceStoreBuilder;
    };

    /// @brief ゼロアロケーション評価の準備が整った検証済み（および任意修復済み）外部提供二乗距離ストア。
    /// @details スカラ型 T のパック済み下三角または借用スカラ・ARD
    /// 二乗距離テーブルを保持する不変な内部ペイロードを共有する。 コピーは $O(1)$
    /// であり、不変の検証済み状態を安全に共有する。
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class CheckedDistanceStore
    {
    public:
        /// @brief 不変の内部ストレージを $O(1)$ で共有して検証済み距離ストアをコピー構築する。
        /// @param[in] other 状態を共有する元の CheckedDistanceStore インスタンス。
        CheckedDistanceStore(const CheckedDistanceStore& other) noexcept;

        /// @brief 不変の内部ストレージを $O(1)$ で共有して検証済み距離ストアをコピー代入する。
        /// @param[in] other 状態を共有する元の CheckedDistanceStore インスタンス。
        /// @return この CheckedDistanceStore への参照。
        CheckedDistanceStore& operator=(const CheckedDistanceStore& other) noexcept;

        /// @brief 検証済み距離ストアをムーブ構築する。
        /// @details 内部の検証済みストア状態の所有権を移転する。std::expected からムーブできるよう、
        /// 実装型が完全となるアウトオブラインで定義される。
        /// @param[in] other ムーブ元の CheckedDistanceStore インスタンス。
        CheckedDistanceStore(CheckedDistanceStore&& other) noexcept;

        /// @brief 検証済み距離ストアをムーブ代入する。
        /// @details 内部の検証済みストア状態の所有権を移転する。実装型が完全となる
        /// アウトオブラインで定義される。
        /// @param[in] other ムーブ元の CheckedDistanceStore インスタンス。
        /// @return この CheckedDistanceStore への参照。
        CheckedDistanceStore& operator=(CheckedDistanceStore&& other) noexcept;

        /// @brief 検証済み距離ストアを破棄する。
        /// @details Impl が完全型となるアウトオブラインで共有内部距離ストアを解放する。
        ~CheckedDistanceStore();

        /// @brief 各距離ブロックの行数を返す。
        /// @details 正方ストアでは学習点数、相互ストアではクエリ行数、
        /// ムーブ済みストアでは 0 と等しい。
        /// @return ブロックの行数。
        [[nodiscard]] std::size_t rows() const noexcept;

        /// @brief 各距離ブロックの列数を返す。
        /// @details 正方ストアでは rows()、相互ストアでは対象点数、
        /// ムーブ済みストアでは 0 と等しい。
        /// @return ブロックの列数。
        [[nodiscard]] std::size_t cols() const noexcept;

        /// @brief このストアが（相互ブロックではなく）正方学習ブロックを保持している場合に true を返す。
        /// @details prepare_square() で生成されたストアと prepare_cross() のものを区別する。ムーブ済みでは
        /// false を返す。
        /// @return 正方学習距離ストアの場合は true、矩形相互ストアの場合は false。
        [[nodiscard]] bool is_square() const noexcept;

    private:
        /// @brief 検証済みスカラブロック、パック/矩形 ARD ブロック、およびスロットレイアウトを保持する Pimpl 状態。
        struct Impl;

        /// @brief 構築済み Impl 状態の所有権を取得する非公開コンストラクタ。
        /// @details 検証成功後に DistanceStoreBuilder から呼び出される。
        /// @param[in] impl 参照カウント管理された検証済みストア状態。
        explicit CheckedDistanceStore(std::shared_ptr<Impl> impl) noexcept;

        /// @brief 検証済み距離ストア実装への参照カウントポインタ。
        std::shared_ptr<Impl> impl_;

        template <KernelScalarConcept U> friend class CompiledDistanceKernel;
        friend struct DistanceStoreBuilder;
        friend struct DistanceStoreExport;
    };

    /// @brief 検証済み DistanceSource スロット（および任意の点座標）を読み取る平坦化済み実行レイヤカーネル。
    /// @details DistanceKernel<Mode> を結合則平坦化済みの実行ツリーへコンパイルし、
    /// 距離のみおよび距離・座標混在のグラム・交差・対角評価をサポートする。
    /// @tparam T カーネル評価のスカラ型（double または float）。
    template <KernelScalarConcept T> class CompiledDistanceKernel
    {
    public:
        /// @brief 独立した可変リーフ状態を持つコンパイル済み距離カーネルをコピー構築する。
        /// @details 平坦化実行 AST、リーフ、スロット記述子、およびキャッシュ済み長さスケールをディープコピーする。
        /// @param[in] other コピー元の CompiledDistanceKernel インスタンス。
        CompiledDistanceKernel(const CompiledDistanceKernel& other);

        /// @brief 独立した可変リーフ状態を持つコンパイル済み距離カーネルをコピー代入する。
        /// @details 自己代入でない場合に平坦化実行 AST とリーフをディープコピーする。
        /// @param[in] other コピー元の CompiledDistanceKernel インスタンス。
        /// @return この CompiledDistanceKernel への参照。
        CompiledDistanceKernel& operator=(const CompiledDistanceKernel& other);

        /// @brief コンパイル済み距離カーネルをムーブ構築する。
        /// @details 内部のコンパイル済み実装ポインタの所有権を移転する。compile() からムーブできるよう、
        /// 実装型が完全となるアウトオブラインで定義される。
        /// @param[in] other ムーブ元の CompiledDistanceKernel インスタンス。
        CompiledDistanceKernel(CompiledDistanceKernel&& other) noexcept;

        /// @brief コンパイル済み距離カーネルをムーブ代入する。
        /// @details 内部のコンパイル済み実装ポインタの所有権を移転する。実装型が完全となる
        /// アウトオブラインで定義される。
        /// @param[in] other ムーブ元の CompiledDistanceKernel インスタンス。
        /// @return この CompiledDistanceKernel への参照。
        CompiledDistanceKernel& operator=(CompiledDistanceKernel&& other) noexcept;

        /// @brief コンパイル済み距離カーネルを破棄する。
        /// @details Impl が完全型となるアウトオブラインで内部 Pimpl 状態を解放する。
        ~CompiledDistanceKernel();

        /// @brief 対数空間ハイパーパラメータの総数を返す。
        /// @details parameter_bindings().size() と等しい。
        /// @return 全リーフにわたるハイパーパラメータの総数。
        [[nodiscard]] std::size_t num_params() const noexcept;

        /// @brief 深さ優先・左から右の順におけるリーフノードの個数を返す。
        /// @details 外部提供スカラ/ARD リーフおよび任意の座標または Constant / White リーフを含む。
        /// @return 平坦化ツリー内のリーフ数。
        [[nodiscard]] std::size_t num_leaves() const noexcept;

        /// @brief カーネルが座標依存（非外部提供）リーフを含む場合に true を返す。
        /// @details true の場合、評価呼び出しには有効な点行列 x（相互評価では x1 / x2）が必要。
        /// @return 座標評価リーフが存在する場合は true。
        [[nodiscard]] bool requires_points() const noexcept;

        /// @brief ツリー評価に必要なネスト中間バッファの階層数を返す。
        /// @details make_nested_buffers() により NestedBuffers<T> へ渡される depth と一致する。
        /// @return 必要な NestedBuffers の深度。
        [[nodiscard]] std::size_t nested_depth() const noexcept;

        /// @brief このカーネルおよび形状 rows x cols の出力行列向けにサイズ設定された NestedBuffers を確保する。
        /// @details 形状 rows x cols の中間行列を nested_depth() 個確保する。
        /// @param[in] rows 対象行列の行数。
        /// @param[in] cols 対象行列の列数。
        /// @return ゼロアロケーションの評価呼び出しに使用可能な事前サイズ済み NestedBuffers<T>。
        [[nodiscard]] NestedBuffers<T> make_nested_buffers(std::size_t rows, std::size_t cols) const;

        /// @brief 次数 `order` の通常下三角 RFP 評価向けにサイズ設定された再利用可能な `NestedBuffers<T>`
        /// プールを確保する。
        /// @details RFP 階層数を `nested_depth()` に設定する。
        /// @param[in] order 行列次数 `n`。
        /// @return RFP 呼び出し向けに事前サイズ設定された `NestedBuffers<T>` ワークスペース。
        [[nodiscard]] NestedBuffers<T> make_rfp_nested_buffers(std::size_t order) const;

        /// @brief 平坦化された対数空間ハイパーパラメータを out へ書き込む。
        /// @details 深さ優先・左から右の順でリーフを走査する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params から全リーフのパラメータをアトミックに更新する。
        /// @details コミット前に全リーフ更新をステージングしキャッシュ済み ARD 長さスケールを更新する。
        /// 更新に失敗した場合、パラメータは変更されない。
        /// @param[in] params 長さ num_params() の制約なし対数空間パラメータの入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・範囲エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != num_params() の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータが NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval 指数変換後のいずれかの値がリーフの区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 平坦化された開区間を out へ書き込む。
        /// @details 深さ優先・左から右のパラメータ順で区間を格納する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 平坦化されたパラメータとリーフのバインディングを返す。
        /// @details get_params() および set_params() と同一の順序で並ぶ。
        /// @return ParameterBinding 記述子ベクタへの const 参照。
        [[nodiscard]] const std::vector<ParameterBinding>& parameter_bindings() const noexcept;

        /// @brief このカーネルが参照する一意の距離スロットを深さ優先順で返す。
        /// @details prepare_square() および prepare_cross() が要求するスロット記述子と一致する。
        /// @return SlotDescriptor エントリのベクタへの const 参照。
        [[nodiscard]] const std::vector<SlotDescriptor>& slots() const noexcept;

        /// @brief 正方学習距離の供給を検証（および任意で tidy 修復）し、ARD テーブルをパックする。
        /// @details スロット網羅性、形状、有限性、非負性、ゼロ対角、および対称性を検証し、
        /// 正方 ARD ブロックを下三角順にパックしてスカラ型 T へ変換する。
        /// @param[in] source バインドされた DistanceSource テーブルと任意の tidy 相対許容誤差。
        /// @return 検証済みの CheckedDistanceStore<T>、またはスロット・形状・距離が不正な場合は GprError。
        /// @retval GprErrorCode::InvalidConfig tidy 相対許容誤差が負または非有限の場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation source
        /// が未知スロットをバインドしている、またはカーネルにスロットがない場合。
        /// @retval GprErrorCode::DistanceSlot スロットの欠落、重複、または種別不一致（スカラ対 ARD）がある場合。
        /// @retval GprErrorCode::EmptyInput 供給されたいずれかの行列または ARD スパンが空の場合。
        /// @retval GprErrorCode::LengthMismatch 距離ブロックが正方でない、または形状が一致しない場合。
        /// @retval GprErrorCode::DimensionMismatch ARD テーブル数がスロットの ard_dims と異なる場合。
        /// @retval GprErrorCode::InvalidDistance 値が非有限・負・非対称・非ゼロ対角、
        /// または float 精度をオーバーフローする場合。
        /// @retval GprErrorCode::SizeOverflow パック済みバッファサイズが std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<CheckedDistanceStore<T>, GprError> prepare_square(
            const DistanceSource& source
        ) const;

        /// @brief 矩形相互距離の供給を検証（および任意で tidy 修復）する。
        /// @details スロット網羅性、一致する n1 x n2 ブロック形状、有限性、および非負性
        /// （任意の tidy クランプ付き）を検証し、ブロックをスカラ型 T へ変換する。
        /// @param[in] source バインドされた DistanceSource テーブルと任意の tidy 相対許容誤差。
        /// @return 検証済みの矩形 CheckedDistanceStore<T>、または不正なソース時は GprError。
        /// @retval GprErrorCode::InvalidConfig tidy 相対許容誤差が負または非有限の場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation source
        /// が未知スロットをバインドしている、またはカーネルにスロットがない場合。
        /// @retval GprErrorCode::DistanceSlot スロットの欠落、重複、または種別不一致（スカラ対 ARD）がある場合。
        /// @retval GprErrorCode::EmptyInput 供給されたいずれかの行列または ARD スパンが空の場合。
        /// @retval GprErrorCode::LengthMismatch バインドされたスロット間でブロック形状が異なる場合。
        /// @retval GprErrorCode::DimensionMismatch ARD テーブル数がスロットの ard_dims と異なる場合。
        /// @retval GprErrorCode::InvalidDistance 値が非有限、許容誤差を超える負値、
        /// または float 精度をオーバーフローする場合。
        /// @retval GprErrorCode::SizeOverflow バッファサイズが std::size_t をオーバーフローする場合。
        [[nodiscard]] std::expected<CheckedDistanceStore<T>, GprError> prepare_cross(
            const DistanceSource& source
        ) const;

        /// @brief 対称学習グラム行列を通常下三角 RFP ストレージへ直接評価する。
        /// @details 全行列パディングを行わず、呼び出し側提供の RFP スクラッチと事前確保済み RFP
        /// ネストバッファを使用する。
        /// @param[in] store このカーネルのスロットと一致する事前検証済み正方 `CheckedDistanceStore`。
        /// @param[in] x 任意の点座標行列（`requires_points()` が true の場合に必須）。
        /// @param[out] out 次数 `store.rows()` の通常下三角 RFP 出力先グラム行列ビュー。
        /// @param[in,out] scratch 次数 `store.rows()` の非エイリアスな RFP スクラッチビュー。
        /// @param[in,out] nested `resize_rfp(nested_depth(), n)` でサイズ設定済みの事前確保 NestedBuffers。
        /// @return 成功時は空の expected、検証またはバッファ失敗時は構造化された `GprError`。
        [[nodiscard]] std::expected<void, GprError> apply(
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x,
            RfpMut<T> out,
            RfpMut<T> scratch,
            NestedBuffers<T>& nested
        ) const;

        /// @brief 一時ネストバッファを用いて対称学習グラム行列を RFP ストレージへ評価する。
        /// @details `make_rfp_nested_buffers()` で一時 NestedBuffers を確保する簡易オーバーロード。
        /// @param[in] store このカーネルのスロットと一致する事前検証済み正方 `CheckedDistanceStore`。
        /// @param[in] x 任意の点座標行列（`requires_points()` が true の場合に必須）。
        /// @param[out] out 次数 `store.rows()` の通常下三角 RFP 出力先グラム行列ビュー。
        /// @param[in,out] scratch 次数 `store.rows()` の非エイリアスな RFP スクラッチビュー。
        /// @return 成功時は空の expected、検証またはバッファ失敗時は構造化された `GprError`。
        [[nodiscard]] std::expected<void, GprError> apply(
            const CheckedDistanceStore<T>& store, std::optional<MatrixRef<T>> x, RfpMut<T> out, RfpMut<T> scratch
        ) const;

        /// @brief 検証済み矩形ストアから相互共分散行列を評価する。
        /// @details ゼロアロケーション実行のため、呼び出し側提供のスクラッチおよびネストバッファを使用する。
        /// @param[in] store このカーネルのスロットと一致する検証済み矩形 CheckedDistanceStore<T>。
        /// @param[in] x1 任意の n1 x d 第 1 点行列（requires_points() が true の場合に必須）。
        /// @param[in] x2 任意の n2 x d 第 2 点行列（requires_points() が true の場合に必須）。
        /// @param[out] out 列優先の n1 x n2 出力先相互共分散行列。
        /// @param[in,out] scratch 非エイリアスな n1 x n2 スクラッチ行列バッファ。
        /// @param[in,out] nested depth >= nested_depth() かつ形状 >= n1 x n2 の事前確保済み NestedBuffers。
        /// @return 成功時は空の expected、ストア・点・バッファ検証失敗時は GprError。
        /// @retval GprErrorCode::WorkspaceTooSmall scratch または nested バッファのサイズが不足している場合。
        /// @retval GprErrorCode::InvalidConfig scratch が out とエイリアスしている場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation ストアのスロット/モードが不一致、または x1/x2
        /// が欠落している場合。
        /// @retval GprErrorCode::EmptyInput store、x1、または x2 が空の場合。
        /// @retval GprErrorCode::LengthMismatch out または点の行数が store と一致しない場合。
        /// @retval GprErrorCode::DimensionMismatch x1/x2 の列数が互いに不一致、または座標 ARD 次元数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x1 または x2 のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> apply_cross(
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            MatrixMut<T> out,
            MatrixMut<T> scratch,
            NestedBuffers<T>& nested
        ) const;

        /// @brief 検証済み矩形ストアから相互共分散行列を評価する。
        /// @details make_nested_buffers() により一時的な NestedBuffers を確保する簡易オーバーロード。
        /// @param[in] store このカーネルのスロットと一致する検証済み矩形 CheckedDistanceStore<T>。
        /// @param[in] x1 任意の n1 x d 第 1 点行列（requires_points() が true の場合に必須）。
        /// @param[in] x2 任意の n2 x d 第 2 点行列（requires_points() が true の場合に必須）。
        /// @param[out] out 列優先の n1 x n2 出力先相互共分散行列。
        /// @param[in,out] scratch 非エイリアスな n1 x n2 スクラッチ行列バッファ。
        /// @return 成功時は空の expected、ストア・点・バッファ検証失敗時は GprError。
        /// @retval GprErrorCode::WorkspaceTooSmall scratch のサイズが不足している場合。
        /// @retval GprErrorCode::InvalidConfig scratch が out とエイリアスしている場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation ストアのスロット/モードが不一致、または x1/x2
        /// が欠落している場合。
        /// @retval GprErrorCode::EmptyInput store、x1、または x2 が空の場合。
        /// @retval GprErrorCode::LengthMismatch out または点の行数が store と一致しない場合。
        /// @retval GprErrorCode::DimensionMismatch x1/x2 の列数が互いに不一致、または座標 ARD 次元数と一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x1 または x2 のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> apply_cross(
            const CheckedDistanceStore<T>& store,
            std::optional<MatrixRef<T>> x1,
            std::optional<MatrixRef<T>> x2,
            MatrixMut<T> out,
            MatrixMut<T> scratch
        ) const;

        /// @brief n 点に対する対角要素 k(x_i, x_i) を計算する。
        /// @details 座標リーフが存在する場合は x を必要とする。外部提供の定常リーフは
        /// CheckedDistanceStore を必要とせず距離 0 で評価される。
        /// @param[in] n 評価する対角要素の個数。
        /// @param[in] x 任意の n x d 座標行列（requires_points() が true の場合に必須）。
        /// @param[out] out k(x_i, x_i) を受け取る長さ n の出力先スパン。
        /// @return 成功時は空の expected、不正な個数・x の欠落・不正な座標時は GprError。
        /// @retval GprErrorCode::EmptyInput n == 0 または x が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != n または x.rows() != n の場合。
        /// @retval GprErrorCode::UnsupportedKernelOperation requires_points() が true かつ x が std::nullopt の場合。
        /// @retval GprErrorCode::DimensionMismatch x.cols() が座標 ARD リーフと一致しない場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が非有限の場合。
        [[nodiscard]] std::expected<void, GprError> fill_diag(
            std::size_t n, std::optional<MatrixRef<T>> x, std::span<T> out
        ) const;

    private:
        /// @brief 平坦化実行 AST、リーフ、スロット記述子、およびバインディングを保持する Pimpl 状態。
        struct Impl;

        /// @brief コンパイル済み Impl 状態の所有権を取得する非公開コンストラクタ。
        /// @details DistanceKernel<Mode>::compile<T>() から呼び出される。
        /// @param[in] impl ヒープ確保されたコンパイル済み距離カーネル実装。
        explicit CompiledDistanceKernel(std::unique_ptr<Impl> impl) noexcept;

        /// @brief コンパイル済み距離カーネル実装への所有ポインタ。
        std::unique_ptr<Impl> impl_;

        template <DistanceModeConcept Mode> friend class DistanceKernel;
        friend struct DistanceStoreBuilder;
    };

    extern template class DistanceKernel<DistanceOnly>;
    extern template class DistanceKernel<WithPoints>;
    extern template class CheckedDistanceStore<double>;
    extern template class CheckedDistanceStore<float>;
    extern template class CompiledDistanceKernel<double>;
    extern template class CompiledDistanceKernel<float>;

}  // namespace cxxgpr
