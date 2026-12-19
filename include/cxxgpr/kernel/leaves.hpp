// SPDX-License-Identifier: Apache-2.0
/// @file leaves.hpp
/// @brief 組み込み共分散カーネルリーフ型および有界ハイパーパラメータ記述子。
/// @details MaternNu、および制約なし対数空間の最適化アクセサとアトミックな有界更新を備えた
/// 全 10 種の組み込み正パラメータ化カーネルリーフ値型（RbfKernel、RbfArdKernel、MaternKernel、
/// MaternArdKernel、PeriodicKernel、RationalQuadraticKernel、RationalQuadraticArdKernel、
/// ConstantKernel、LinearKernel、および WhiteKernel）を宣言する。
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

/// @brief cxxgpr ガウス過程回帰ライブラリのルート名前空間。
namespace cxxgpr
{

    /// @brief カーネルリーフ用の内部実装ヘルパ。
    namespace detail
    {
        /// @brief ヒープ確保なしで ARD リーフの長さスケールを読み取る内部 friend アクセサ。
        struct ArdLengthscaleAccess;
    }  // namespace detail

    /// @brief 等方性および ARD Matern カーネルの滑らかさパラメータ nu。
    /// @details サンプルパスの微分可能性を制御する半整数次数を選択する。
    enum class MaternNu : std::uint8_t
    {
        /// @brief 指数（Matern-1/2）カーネル: k(r) = exp(-r / l)。
        OneHalf,
        /// @brief 1 階微分可能な Matern-3/2 カーネル: k(r) = (1 + sqrt(3) * r / l) * exp(-sqrt(3) * r / l)。
        ThreeHalves,
        /// @brief 2 階微分可能な Matern-5/2 カーネル: k(r) = (1 + u + u^2 / 3) * exp(-u), u = sqrt(5) * r / l。
        FiveHalves,
    };

    /// @brief 等方性二乗指数（RBF）カーネル: k(d) = exp(-d^2 / (2 * lengthscale^2))。
    /// @details 開区間 Interval で有界化された厳密に正の長さスケールパラメータを保持し、
    /// 制約なし対数空間では log(lengthscale) として公開する。
    class RbfKernel
    {
    public:
        /// @brief Interval::default_positive() 内の長さスケールで RBF カーネルを構築する。
        /// @details lengthscale が (1e-5, 1e5) の厳密な内部にあることを要求する。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @return 検証済みの RbfKernel、または lengthscale が範囲外の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval lengthscale が非有限またはデフォルト境界外の場合。
        [[nodiscard]] static std::expected<RbfKernel, GprError> create(double lengthscale);

        /// @brief 指定された正の開区間内の長さスケールで RBF カーネルを構築する。
        /// @details interval が厳密に正（0 < lo < hi）であり、lengthscale を含むことを検証する。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @param[in] interval lengthscale を制限する厳密に正の開区間。
        /// @return 検証済みの RbfKernel、または不正な区間・範囲外の値時は GprError。
        /// @retval GprErrorCode::InvalidInterval interval が不正、または lengthscale を含まない場合。
        [[nodiscard]] static std::expected<RbfKernel, GprError> create(double lengthscale, Interval interval);

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 等方性 RBF では常に 1 を返す。
        /// @return パラメータ数（1）。
        [[nodiscard]] static constexpr std::size_t num_params() noexcept { return 1; }

        /// @brief ユーザー単位系の長さスケール値を返す。
        /// @details 格納値は厳密に正かつ interval() 内部にあることが保証される。
        /// @return 現在の長さスケール。
        [[nodiscard]] double lengthscale() const noexcept { return lengthscale_.value(); }

        /// @brief 長さスケールを制限する開区間を返す。
        /// @details 端点は厳密な正値性および最適化制約を定義する。
        /// @return 有界化開区間 Interval。
        [[nodiscard]] Interval interval() const noexcept { return lengthscale_.interval(); }

        /// @brief log(lengthscale) を out[0] へ書き込む。
        /// @details 最適化向けに制約なし対数空間パラメータ表現を公開する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params[0] から長さスケールを更新する（範囲外の場合はアトミックに失敗）。
        /// @details exp(params[0]) を評価し、検証失敗時は状態を変更しない。
        /// @param[in] params log(lengthscale) を含む長さ 1 の入力スパン。
        /// @return 成功時は空の expected、個数不正・非有限入力・境界違反時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 1 の場合。
        /// @retval GprErrorCode::NonFiniteInput params[0] が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval exp(params[0]) がオーバーフローまたは interval() 外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 開区間を out[0] へ書き込む。
        /// @details パラメータインデックス 0 に対応するユーザー単位系の Interval を格納する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの RbfKernel インスタンス間の値等価性を判定する。
        /// @details 格納された長さスケール値と有界化区間を比較する。
        /// @param[in] lhs 左辺の RbfKernel オペランド。
        /// @param[in] rhs 右辺の RbfKernel オペランド。
        /// @return 両カーネルが同一の長さスケールと区間を共有する場合は true。
        [[nodiscard]] friend constexpr bool operator==(const RbfKernel& lhs, const RbfKernel& rhs) noexcept = default;

    private:
        /// @brief 検証済みの正の長さスケールパラメータから RbfKernel を構築する。
        /// @details 正の区間検証後に create() ファクトリから呼び出される。
        /// @param[in] lengthscale 検証済みの有界長さスケールパラメータ。
        explicit constexpr RbfKernel(BoundedParam lengthscale) noexcept : lengthscale_(lengthscale) {}

        /// @brief 開有界区間を伴う厳密に正の長さスケールパラメータ。
        BoundedParam lengthscale_;
    };

    /// @brief ARD 二乗指数（RBF）カーネル: k(x, x') = exp(-0.5 * sum_k ((x_k - x'_k) / l_k)^2)。
    /// @details 入力特徴量次元ごとに 1 つの厳密に正な BoundedParam 長さスケールを保持し、
    /// 対数空間で全次元をアトミックに更新する。
    class RbfArdKernel
    {
    public:
        /// @brief Interval::default_positive() 内の正の長さスケールで ARD RBF カーネルを構築する。
        /// @details lengthscales が非空であり、すべての要素が (1e-5, 1e5) の厳密な内部にあることを要求する。
        /// @param[in] lengthscales ユーザー単位系の次元別正の長さスケール。
        /// @return 検証済みの RbfArdKernel、または空・範囲外入力時は GprError。
        /// @retval GprErrorCode::EmptyInput lengthscales が空の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの長さスケールが非有限またはデフォルト境界外の場合。
        [[nodiscard]] static std::expected<RbfArdKernel, GprError> create(std::span<const double> lengthscales);

        /// @brief 次元別の開区間を指定して ARD RBF カーネルを構築する。
        /// @details 非空かつ長さが一致するスパンと、各次元に対する厳密に正な有効区間を要求する。
        /// @param[in] lengthscales ユーザー単位系の次元別正の長さスケール。
        /// @param[in] intervals 次元別の厳密に正の開区間。
        /// @return 検証済みの RbfArdKernel、または空・不一致・不正入力時は GprError。
        /// @retval GprErrorCode::EmptyInput lengthscales が空の場合。
        /// @retval GprErrorCode::LengthMismatch intervals.size() != lengthscales.size() の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が厳密な正値性/包含条件を満たさない場合。
        [[nodiscard]] static std::expected<RbfArdKernel, GprError> create(
            std::span<const double> lengthscales, std::span<const Interval> intervals
        );

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 入力特徴量次元数と等しい。
        /// @return 長さスケールパラメータの個数。
        [[nodiscard]] std::size_t num_params() const noexcept { return lengthscales_.size(); }

        /// @brief ユーザー単位系の長さスケール値を返す。
        /// @details 特徴量次元順に並んだベクタを確保して返す。
        /// @return 現在の正の長さスケール値のベクタ。
        [[nodiscard]] std::vector<double> lengthscales() const;

        /// @brief 各長さスケールを制限する開区間を返す。
        /// @details 順序は lengthscales() および対数空間パラメータスロットと一致する。
        /// @return 有界化開区間 Interval 記述子のベクタ。
        [[nodiscard]] std::vector<Interval> intervals() const;

        /// @brief log(lengthscales) を out へ書き込む。
        /// @details k in [0, num_params()) に対して out[k] = log(lengthscale_k) を格納する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間パラメータから全長さスケールをアトミックに更新する。
        /// @details 内部状態を置換する前に全要素を一時ベクタで検証するため、失敗時は
        /// すべての長さスケールが変更されない。
        /// @param[in] params 長さ num_params() の対数空間長さスケールの入力スパン。
        /// @return 成功時は空の expected、個数不正・非有限値・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != num_params() の場合。
        /// @retval GprErrorCode::NonFiniteInput params のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの exp(params[k]) がオーバーフローまたは区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 次元別の開区間を out へ書き込む。
        /// @details 各次元 k の interval_k を out[k] へコピーする。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの RbfArdKernel インスタンス間の値等価性を判定する。
        /// @details 全次元の長さスケール値と区間を要素ごとに比較する。
        /// @param[in] lhs 左辺の RbfArdKernel オペランド。
        /// @param[in] rhs 右辺の RbfArdKernel オペランド。
        /// @return 両カーネルの次元数、長さスケール、および区間が同一の場合は true。
        [[nodiscard]] friend bool operator==(const RbfArdKernel& lhs, const RbfArdKernel& rhs) noexcept = default;

    private:
        /// @brief 検証済みの有界長さスケールパラメータから RbfArdKernel を構築する。
        /// @details 次元別検証の成功後に create() ファクトリから呼び出される。
        /// @param[in] lengthscales 検証済みの正の BoundedParam 長さスケールの非空ベクタ。
        explicit RbfArdKernel(std::vector<BoundedParam> lengthscales) noexcept : lengthscales_(std::move(lengthscales))
        {
        }

        /// @brief 次元別の厳密に正の長さスケールパラメータ。
        std::vector<BoundedParam> lengthscales_;
        friend struct detail::ArdLengthscaleAccess;
    };

    /// @brief nu in {1/2, 3/2, 5/2} に対する等方性 Matern カーネル。
    /// @details 単一の正の長さスケールハイパーパラメータを用いて、u = sqrt(2 * nu) * d / lengthscale の
    /// 閉形式 Matern 多項式・指数表現により k(d) を評価する。
    class MaternKernel
    {
    public:
        /// @brief Interval::default_positive() 内の長さスケールで Matern カーネルを構築する。
        /// @details 滑らかさ次数 nu は構築時に固定され、最適化パラメータではない。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @param[in] nu 離散 Matern 滑らかさ次数。
        /// @return 検証済みの MaternKernel、または lengthscale が範囲外の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval lengthscale が非有限またはデフォルト境界外の場合。
        [[nodiscard]] static std::expected<MaternKernel, GprError> create(double lengthscale, MaternNu nu);

        /// @brief 指定された正の開区間内の長さスケールで Matern カーネルを構築する。
        /// @details interval が厳密に正（0 < lo < hi）であり、lengthscale を含むことを検証する。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @param[in] nu 離散 Matern 滑らかさ次数。
        /// @param[in] interval lengthscale を制限する厳密に正の開区間。
        /// @return 検証済みの MaternKernel、または不正な区間・範囲外の値時は GprError。
        /// @retval GprErrorCode::InvalidInterval interval が不正、または lengthscale を含まない場合。
        [[nodiscard]] static std::expected<MaternKernel, GprError> create(
            double lengthscale, MaternNu nu, Interval interval
        );

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 常に 1 を返す（滑らかさ次数 nu は離散固定値）。
        /// @return パラメータ数（1）。
        [[nodiscard]] static constexpr std::size_t num_params() noexcept { return 1; }

        /// @brief ユーザー単位系の長さスケール値を返す。
        /// @details 格納値は厳密に正かつ interval() 内部にある。
        /// @return 現在の長さスケール。
        [[nodiscard]] double lengthscale() const noexcept { return lengthscale_.value(); }

        /// @brief 離散滑らかさ次数 nu を返す。
        /// @details Matern-1/2、3/2、または 5/2 の多項式係数を選択する。
        /// @return 設定された MaternNu 列挙値。
        [[nodiscard]] constexpr MaternNu nu() const noexcept { return nu_; }

        /// @brief 長さスケールを制限する開区間を返す。
        /// @details 厳密な正値性および最適化制約を定義する。
        /// @return 有界化開区間 Interval。
        [[nodiscard]] Interval interval() const noexcept { return lengthscale_.interval(); }

        /// @brief log(lengthscale) を out[0] へ書き込む。
        /// @details 最適化向けに制約なし対数空間パラメータ表現を公開する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params[0] から長さスケールを更新する（範囲外の場合はアトミックに失敗）。
        /// @details 検証失敗時は内部状態を変更しない。
        /// @param[in] params log(lengthscale) を含む長さ 1 の入力スパン。
        /// @return 成功時は空の expected、個数不正・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 1 の場合。
        /// @retval GprErrorCode::NonFiniteInput params[0] が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval exp(params[0]) がオーバーフローまたは interval() 外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 開区間を out[0] へ書き込む。
        /// @details パラメータインデックス 0 の有界化 Interval を格納する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの MaternKernel インスタンス間の値等価性を判定する。
        /// @details 長さスケール、有界化区間、および滑らかさ次数 nu を比較する。
        /// @param[in] lhs 左辺の MaternKernel オペランド。
        /// @param[in] rhs 右辺の MaternKernel オペランド。
        /// @return 長さスケール、区間、および nu が一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const MaternKernel& lhs, const MaternKernel& rhs
        ) noexcept = default;

    private:
        /// @brief 検証済みの長さスケールおよび滑らかさ次数から MaternKernel を構築する。
        /// @details 正の区間検証後に create() ファクトリから呼び出される。
        /// @param[in] lengthscale 検証済みの有界長さスケールパラメータ。
        /// @param[in] nu 離散 Matern 滑らかさ次数。
        constexpr MaternKernel(BoundedParam lengthscale, MaternNu nu) noexcept : lengthscale_(lengthscale), nu_(nu) {}

        /// @brief 開有界区間を伴う厳密に正の長さスケールパラメータ。
        BoundedParam lengthscale_;
        /// @brief nu in {1/2, 3/2, 5/2} の固定半整数滑らかさ次数。
        MaternNu nu_{MaternNu::FiveHalves};
    };

    /// @brief nu in {1/2, 3/2, 5/2} に対する次元別長さスケール付き ARD Matern カーネル。
    /// @details 特徴量次元ごとに 1 つの正の長さスケールを用いて、u = sqrt(2 * nu * sum_k ((x_k - x'_k) / l_k)^2)
    /// 上で Matern 関数を評価する。
    class MaternArdKernel
    {
    public:
        /// @brief Interval::default_positive() 内の長さスケールで ARD Matern カーネルを構築する。
        /// @details 非空の lengthscales がすべて (1e-5, 1e5) の内部にあることを要求する。
        /// @param[in] lengthscales ユーザー単位系の次元別正の長さスケール。
        /// @param[in] nu 離散 Matern 滑らかさ次数。
        /// @return 検証済みの MaternArdKernel、または空・範囲外入力時は GprError。
        /// @retval GprErrorCode::EmptyInput lengthscales が空の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの長さスケールが非有限またはデフォルト境界外の場合。
        [[nodiscard]] static std::expected<MaternArdKernel, GprError> create(
            std::span<const double> lengthscales, MaternNu nu
        );

        /// @brief 次元別の開区間を指定して ARD Matern カーネルを構築する。
        /// @details lengthscales と長さが一致する厳密に正の区間を検証する。
        /// @param[in] lengthscales ユーザー単位系の次元別正の長さスケール。
        /// @param[in] nu 離散 Matern 滑らかさ次数。
        /// @param[in] intervals 次元別の厳密に正の開区間。
        /// @return 検証済みの MaternArdKernel、または空・不一致・不正入力時は GprError。
        /// @retval GprErrorCode::EmptyInput lengthscales が空の場合。
        /// @retval GprErrorCode::LengthMismatch intervals.size() != lengthscales.size() の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が検証に失敗した場合。
        [[nodiscard]] static std::expected<MaternArdKernel, GprError> create(
            std::span<const double> lengthscales, MaternNu nu, std::span<const Interval> intervals
        );

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 入力特徴量次元数と等しい。
        /// @return 長さスケールパラメータの個数。
        [[nodiscard]] std::size_t num_params() const noexcept { return lengthscales_.size(); }

        /// @brief ユーザー単位系の長さスケール値を返す。
        /// @details 特徴量次元順に並んだベクタを確保して返す。
        /// @return 現在の正の長さスケール値のベクタ。
        [[nodiscard]] std::vector<double> lengthscales() const;

        /// @brief 離散滑らかさ次数 nu を返す。
        /// @details Matern-1/2、3/2、または 5/2 の多項式係数を選択する。
        /// @return 設定された MaternNu 列挙値。
        [[nodiscard]] constexpr MaternNu nu() const noexcept { return nu_; }

        /// @brief 各長さスケールを制限する開区間を返す。
        /// @details 順序は lengthscales() および対数空間パラメータスロットと一致する。
        /// @return 有界化開区間 Interval 記述子のベクタ。
        [[nodiscard]] std::vector<Interval> intervals() const;

        /// @brief log(lengthscales) を out へ書き込む。
        /// @details k in [0, num_params()) に対して out[k] = log(lengthscale_k) を格納する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間パラメータから全長さスケールをアトミックに更新する。
        /// @details コミット前に全値をステージングベクタで検証するため、部分的な失敗でも
        /// カーネルは変更されない。
        /// @param[in] params 長さ num_params() の対数空間長さスケールの入力スパン。
        /// @return 成功時は空の expected、個数不正・非有限値・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != num_params() の場合。
        /// @retval GprErrorCode::NonFiniteInput params のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの exp(params[k]) がオーバーフローまたは区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 次元別の開区間を out へ書き込む。
        /// @details 各次元の有界化 Interval を out へコピーする。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの MaternArdKernel インスタンス間の値等価性を判定する。
        /// @details 長さスケールベクタおよび滑らかさ次数 nu を比較する。
        /// @param[in] lhs 左辺の MaternArdKernel オペランド。
        /// @param[in] rhs 右辺の MaternArdKernel オペランド。
        /// @return 次元数、長さスケール、区間、および nu が一致する場合は true。
        [[nodiscard]] friend bool operator==(const MaternArdKernel& lhs, const MaternArdKernel& rhs) noexcept = default;

    private:
        /// @brief 検証済みの長さスケールおよび滑らかさ次数から MaternArdKernel を構築する。
        /// @details 次元別検証の成功後に create() ファクトリから呼び出される。
        /// @param[in] lengthscales 検証済みの BoundedParam 長さスケールの非空ベクタ。
        /// @param[in] nu 離散 Matern 滑らかさ次数。
        MaternArdKernel(std::vector<BoundedParam> lengthscales, MaternNu nu) noexcept :
            lengthscales_(std::move(lengthscales)),
            nu_(nu)
        {
        }

        /// @brief 次元別の厳密に正の長さスケールパラメータ。
        std::vector<BoundedParam> lengthscales_;
        /// @brief nu in {1/2, 3/2, 5/2} の固定半整数滑らかさ次数。
        MaternNu nu_{MaternNu::FiveHalves};
        friend struct detail::ArdLengthscaleAccess;
    };

    /// @brief 等方性周期カーネル: k(d) = exp(-2 * sin^2(pi * d / period) / lengthscale^2)。
    /// @details 制約なし対数空間においてパラメータインデックス 0 に lengthscale、インデックス 1 に period を
    /// 配置する。
    class PeriodicKernel
    {
    public:
        /// @brief デフォルト正区間を用いて周期カーネルを構築する。
        /// @details lengthscale と period の両方が Interval::default_positive() の厳密な内部にあることを要求する。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @param[in] period ユーザー単位系の正の空間周期。
        /// @return 検証済みの PeriodicKernel、または範囲外パラメータ時は GprError。
        /// @retval GprErrorCode::InvalidInterval lengthscale または period がデフォルト境界外の場合。
        [[nodiscard]] static std::expected<PeriodicKernel, GprError> create(double lengthscale, double period);

        /// @brief lengthscale と period の明示的区間を指定して周期カーネルを構築する。
        /// @details 両区間とも厳密に正（0 < lo < hi）であり、それぞれの値を含む必要がある。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @param[in] period ユーザー単位系の正の空間周期。
        /// @param[in] lengthscale_interval lengthscale 用の厳密に正の開区間。
        /// @param[in] period_interval period 用の厳密に正の開区間。
        /// @return 検証済みの PeriodicKernel、または不正な区間・範囲外パラメータ時は GprError。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が検証に失敗した場合。
        [[nodiscard]] static std::expected<PeriodicKernel, GprError> create(
            double lengthscale, double period, Interval lengthscale_interval, Interval period_interval
        );

        /// @brief ハイパーパラメータの個数を返す。
        /// @details [log(lengthscale), log(period)] に対応し常に 2 を返す。
        /// @return パラメータ数（2）。
        [[nodiscard]] static constexpr std::size_t num_params() noexcept { return 2; }

        /// @brief ユーザー単位系の長さスケール値を返す。
        /// @details 格納値は lengthscale_interval() の厳密な内部にある。
        /// @return 現在の長さスケール。
        [[nodiscard]] double lengthscale() const noexcept { return lengthscale_.value(); }

        /// @brief ユーザー単位系の周期値を返す。
        /// @details 格納値は period_interval() の厳密な内部にある。
        /// @return 現在の周期。
        [[nodiscard]] double period() const noexcept { return period_.value(); }

        /// @brief 長さスケールを制限する開区間を返す。
        /// @details パラメータインデックス 0 の厳密な正値性および最適化制約を定義する。
        /// @return lengthscale 用の有界化開区間 Interval。
        [[nodiscard]] Interval lengthscale_interval() const noexcept { return lengthscale_.interval(); }

        /// @brief 周期を制限する開区間を返す。
        /// @details パラメータインデックス 1 の厳密な正値性および最適化制約を定義する。
        /// @return period 用の有界化開区間 Interval。
        [[nodiscard]] Interval period_interval() const noexcept { return period_.interval(); }

        /// @brief [log(lengthscale), log(period)] を out へ書き込む。
        /// @details out[0] に log(lengthscale)、out[1] に log(period) を格納する。
        /// @param[out] out 長さ 2 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 2 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間パラメータから lengthscale と period をアトミックに更新する。
        /// @details いずれのメンバも更新する前に params[0] と params[1] の両方を検証する。
        /// @param[in] params [log(lengthscale), log(period)] 順の長さ 2 の入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 2 の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータが NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval exp(param) がオーバーフローまたは開区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief [lengthscale_interval, period_interval] を out へ書き込む。
        /// @details パラメータ順に out[0] と out[1] を格納する。
        /// @param[out] out 長さ 2 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 2 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの PeriodicKernel インスタンス間の値等価性を判定する。
        /// @details lengthscale と period の値およびそれぞれの有界化区間を比較する。
        /// @param[in] lhs 左辺の PeriodicKernel オペランド。
        /// @param[in] rhs 右辺の PeriodicKernel オペランド。
        /// @return 両パラメータおよび区間が一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const PeriodicKernel& lhs, const PeriodicKernel& rhs
        ) noexcept = default;

    private:
        /// @brief 検証済みの lengthscale および period パラメータから PeriodicKernel を構築する。
        /// @details 正の区間検証後に create() ファクトリから呼び出される。
        /// @param[in] lengthscale 検証済みの有界長さスケールパラメータ。
        /// @param[in] period 検証済みの有界周期パラメータ。
        constexpr PeriodicKernel(BoundedParam lengthscale, BoundedParam period) noexcept :
            lengthscale_(lengthscale),
            period_(period)
        {
        }

        /// @brief 厳密に正の長さスケールパラメータ（インデックス 0）。
        BoundedParam lengthscale_;
        /// @brief 厳密に正の周期パラメータ（インデックス 1）。
        BoundedParam period_;
    };

    /// @brief 等方性有理二次カーネル: k(d) = (1 + d^2 / (2 * alpha * lengthscale^2))^(-alpha)。
    /// @details [log(lengthscale), log(alpha)] でパラメータ化された RBF カーネルのスケール混合。
    class RationalQuadraticKernel
    {
    public:
        /// @brief デフォルト正区間を用いて等方性 RQ カーネルを構築する。
        /// @details lengthscale と alpha の両方が Interval::default_positive() の厳密な内部にあることを要求する。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @param[in] alpha 正のスケール混合形状パラメータ。
        /// @return 検証済みの RationalQuadraticKernel、または範囲外パラメータ時は GprError。
        /// @retval GprErrorCode::InvalidInterval lengthscale または alpha がデフォルト境界外の場合。
        [[nodiscard]] static std::expected<RationalQuadraticKernel, GprError> create(double lengthscale, double alpha);

        /// @brief lengthscale と alpha の明示的区間を指定して等方性 RQ カーネルを構築する。
        /// @details 両区間とも厳密に正（0 < lo < hi）であり、それぞれの値を含む必要がある。
        /// @param[in] lengthscale ユーザー単位系の正の長さスケール。
        /// @param[in] alpha 正のスケール混合形状パラメータ。
        /// @param[in] lengthscale_interval lengthscale 用の厳密に正の開区間。
        /// @param[in] alpha_interval alpha 用の厳密に正の開区間。
        /// @return 検証済みの RationalQuadraticKernel、または不正な区間・値時は GprError。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が検証に失敗した場合。
        [[nodiscard]] static std::expected<RationalQuadraticKernel, GprError> create(
            double lengthscale, double alpha, Interval lengthscale_interval, Interval alpha_interval
        );

        /// @brief ハイパーパラメータの個数を返す。
        /// @details [log(lengthscale), log(alpha)] に対応し常に 2 を返す。
        /// @return パラメータ数（2）。
        [[nodiscard]] static constexpr std::size_t num_params() noexcept { return 2; }

        /// @brief ユーザー単位系の長さスケール値を返す。
        /// @details 格納値は lengthscale_interval() の厳密な内部にある。
        /// @return 現在の長さスケール。
        [[nodiscard]] double lengthscale() const noexcept { return lengthscale_.value(); }

        /// @brief ユーザー単位系のスケール混合形状パラメータ alpha を返す。
        /// @details 格納値は alpha_interval() の厳密な内部にある。
        /// @return 現在の形状パラメータ alpha。
        [[nodiscard]] double alpha() const noexcept { return alpha_.value(); }

        /// @brief 長さスケールを制限する開区間を返す。
        /// @details パラメータインデックス 0 の厳密な正値性および最適化制約を定義する。
        /// @return lengthscale 用の有界化開区間 Interval。
        [[nodiscard]] Interval lengthscale_interval() const noexcept { return lengthscale_.interval(); }

        /// @brief alpha を制限する開区間を返す。
        /// @details パラメータインデックス 1 の厳密な正値性および最適化制約を定義する。
        /// @return alpha 用の有界化開区間 Interval。
        [[nodiscard]] Interval alpha_interval() const noexcept { return alpha_.interval(); }

        /// @brief [log(lengthscale), log(alpha)] を out へ書き込む。
        /// @details out[0] に log(lengthscale)、out[1] に log(alpha) を格納する。
        /// @param[out] out 長さ 2 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 2 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間パラメータから lengthscale と alpha をアトミックに更新する。
        /// @details いずれのメンバも書き換える前に両パラメータを検証する。
        /// @param[in] params [log(lengthscale), log(alpha)] 順の長さ 2 の入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 2 の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータが NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval exp(param) がオーバーフローまたは開区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief [lengthscale_interval, alpha_interval] を out へ書き込む。
        /// @details パラメータ順に out[0] と out[1] を格納する。
        /// @param[out] out 長さ 2 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 2 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの RationalQuadraticKernel インスタンス間の値等価性を判定する。
        /// @details lengthscale、alpha、およびそれぞれの有界化区間を比較する。
        /// @param[in] lhs 左辺の RationalQuadraticKernel オペランド。
        /// @param[in] rhs 右辺の RationalQuadraticKernel オペランド。
        /// @return 両パラメータおよび区間が一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const RationalQuadraticKernel& lhs, const RationalQuadraticKernel& rhs
        ) noexcept = default;

    private:
        /// @brief 検証済みの lengthscale および alpha パラメータから RationalQuadraticKernel を構築する。
        /// @details 正の区間検証後に create() ファクトリから呼び出される。
        /// @param[in] lengthscale 検証済みの有界長さスケールパラメータ。
        /// @param[in] alpha 検証済みの有界 alpha パラメータ。
        constexpr RationalQuadraticKernel(BoundedParam lengthscale, BoundedParam alpha) noexcept :
            lengthscale_(lengthscale),
            alpha_(alpha)
        {
        }

        /// @brief 厳密に正の長さスケールパラメータ（インデックス 0）。
        BoundedParam lengthscale_;
        /// @brief 厳密に正のスケール混合形状パラメータ alpha（インデックス 1）。
        BoundedParam alpha_;
    };

    /// @brief 次元別長さスケールと形状パラメータ alpha を持つ ARD 有理二次カーネル。
    /// @details [log(lengthscales)..., log(alpha)] 順の dims + 1 個のハイパーパラメータで
    /// k(x, x') = (1 + (sum_k ((x_k - x'_k) / l_k)^2) / (2 * alpha))^(-alpha) を評価する。
    class RationalQuadraticArdKernel
    {
    public:
        /// @brief デフォルト正区間を用いて ARD RQ カーネルを構築する。
        /// @details 非空の lengthscales と alpha がすべて Interval::default_positive()
        /// の厳密な内部にあることを要求する。
        /// @param[in] lengthscales ユーザー単位系の次元別正の長さスケール。
        /// @param[in] alpha 正のスケール混合形状パラメータ。
        /// @return 検証済みの RationalQuadraticArdKernel、または空・範囲外入力時は GprError。
        /// @retval GprErrorCode::EmptyInput lengthscales が空の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの長さスケールまたは alpha がデフォルト境界外の場合。
        [[nodiscard]] static std::expected<RationalQuadraticArdKernel, GprError> create(
            std::span<const double> lengthscales, double alpha
        );

        /// @brief lengthscales と alpha の明示的区間を指定して ARD RQ カーネルを構築する。
        /// @details lengthscales に対する厳密に正の区間と一致するスパン長を検証する。
        /// @param[in] lengthscales ユーザー単位系の次元別正の長さスケール。
        /// @param[in] alpha 正のスケール混合形状パラメータ。
        /// @param[in] lengthscale_intervals 各長さスケール用の厳密に正の開区間。
        /// @param[in] alpha_interval alpha 用の厳密に正の開区間。
        /// @return 検証済みの RationalQuadraticArdKernel、または空・不一致・不正入力時は GprError。
        /// @retval GprErrorCode::EmptyInput lengthscales が空の場合。
        /// @retval GprErrorCode::LengthMismatch lengthscale_intervals.size() != lengthscales.size() の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が検証に失敗した場合。
        [[nodiscard]] static std::expected<RationalQuadraticArdKernel, GprError> create(
            std::span<const double> lengthscales,
            double alpha,
            std::span<const Interval> lengthscale_intervals,
            Interval alpha_interval
        );

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 特徴量次元数に alpha 分の 1 を加えた数（dims + 1）に等しい。
        /// @return 総パラメータ数（lengthscales.size() + 1）。
        [[nodiscard]] std::size_t num_params() const noexcept { return lengthscales_.size() + 1; }

        /// @brief ユーザー単位系の長さスケール値を返す。
        /// @details 特徴量次元順に並んだベクタを確保して返す。
        /// @return 現在の正の長さスケールのベクタ。
        [[nodiscard]] std::vector<double> lengthscales() const;

        /// @brief ユーザー単位系のスケール混合形状パラメータ alpha を返す。
        /// @details 格納値は alpha_interval() の厳密な内部にある。
        /// @return 現在の形状パラメータ alpha。
        [[nodiscard]] double alpha() const noexcept { return alpha_.value(); }

        /// @brief 各長さスケールを制限する開区間を返す。
        /// @details 順序は lengthscales() および先頭 dims 個のパラメータスロットと一致する。
        /// @return 長さスケール用の有界化開区間 Interval 記述子のベクタ。
        [[nodiscard]] std::vector<Interval> lengthscale_intervals() const;

        /// @brief alpha を制限する開区間を返す。
        /// @details インデックス num_params() - 1 の末尾パラメータスロットに対応する。
        /// @return alpha 用の有界化開区間 Interval。
        [[nodiscard]] Interval alpha_interval() const noexcept { return alpha_.interval(); }

        /// @brief [log(lengthscales)..., log(alpha)] を out へ書き込む。
        /// @details out[0..dims-1] に log 長さスケール、out[dims] に log(alpha) を格納する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間パラメータから lengthscales と alpha をアトミックに更新する。
        /// @details lengthscales_ または alpha_ へ変更をコミットする前に全 dims + 1 個のパラメータを検証する。
        /// @param[in] params [log(lengthscales)..., log(alpha)] 順の長さ num_params() の入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != num_params() の場合。
        /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータが NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの exp(param) がオーバーフローまたは開区間外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief [lengthscale_intervals..., alpha_interval] を out へ書き込む。
        /// @details パラメータ順に out[0..dims-1] と out[dims] を格納する。
        /// @param[out] out 長さ num_params() の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != num_params() の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの RationalQuadraticArdKernel インスタンス間の値等価性を判定する。
        /// @details 次元別長さスケール、alpha、およびすべての有界化区間を比較する。
        /// @param[in] lhs 左辺の RationalQuadraticArdKernel オペランド。
        /// @param[in] rhs 右辺の RationalQuadraticArdKernel オペランド。
        /// @return すべてのパラメータおよび区間が一致する場合は true。
        [[nodiscard]] friend bool operator==(
            const RationalQuadraticArdKernel& lhs, const RationalQuadraticArdKernel& rhs
        ) noexcept = default;

    private:
        /// @brief 検証済みの lengthscales および alpha から RationalQuadraticArdKernel を構築する。
        /// @details 次元別検証と alpha 検証の成功後に create() ファクトリから呼び出される。
        /// @param[in] lengthscales 検証済みの BoundedParam 長さスケールの非空ベクタ。
        /// @param[in] alpha 検証済みの有界 alpha パラメータ。
        RationalQuadraticArdKernel(std::vector<BoundedParam> lengthscales, BoundedParam alpha) noexcept :
            lengthscales_(std::move(lengthscales)),
            alpha_(alpha)
        {
        }

        /// @brief 次元別の厳密に正の長さスケールパラメータ（インデックス [0, dims)）。
        std::vector<BoundedParam> lengthscales_;
        /// @brief 厳密に正のスケール混合形状パラメータ alpha（インデックス dims）。
        BoundedParam alpha_;
        friend struct detail::ArdLengthscaleAccess;
    };

    /// @brief 定数カーネル: k(x, x') = constant。
    /// @details 対数空間において正の出力信号分散乗数または定数事前オフセットをモデル化する。
    class ConstantKernel
    {
    public:
        /// @brief Interval::default_positive() 内の値で定数カーネルを構築する。
        /// @details constant が (1e-5, 1e5) の厳密な内部にあることを要求する。
        /// @param[in] constant ユーザー単位系の正の定数振幅。
        /// @return 検証済みの ConstantKernel、または constant が範囲外の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval constant が非有限またはデフォルト境界外の場合。
        [[nodiscard]] static std::expected<ConstantKernel, GprError> create(double constant);

        /// @brief 指定された正の開区間内の値で定数カーネルを構築する。
        /// @details interval が厳密に正（0 < lo < hi）であり、constant を含むことを検証する。
        /// @param[in] constant ユーザー単位系の正の定数振幅。
        /// @param[in] interval constant を制限する厳密に正の開区間。
        /// @return 検証済みの ConstantKernel、または不正な区間・範囲外の値時は GprError。
        /// @retval GprErrorCode::InvalidInterval interval が不正、または constant を含まない場合。
        [[nodiscard]] static std::expected<ConstantKernel, GprError> create(double constant, Interval interval);

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 常に 1 を返す。
        /// @return パラメータ数（1）。
        [[nodiscard]] static constexpr std::size_t num_params() noexcept { return 1; }

        /// @brief ユーザー単位系の定数振幅値を返す。
        /// @details 格納値は interval() の厳密な内部にある。
        /// @return 現在の定数振幅。
        [[nodiscard]] double constant() const noexcept { return constant_.value(); }

        /// @brief 定数値を制限する開区間を返す。
        /// @details 厳密な正値性および最適化制約を定義する。
        /// @return 有界化開区間 Interval。
        [[nodiscard]] Interval interval() const noexcept { return constant_.interval(); }

        /// @brief log(constant) を out[0] へ書き込む。
        /// @details 最適化向けに制約なし対数空間パラメータ表現を公開する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params[0] から定数を更新する（範囲外の場合はアトミックに失敗）。
        /// @details exp(params[0]) を評価し、検証失敗時は状態を変更しない。
        /// @param[in] params log(constant) を含む長さ 1 の入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 1 の場合。
        /// @retval GprErrorCode::NonFiniteInput params[0] が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval exp(params[0]) がオーバーフローまたは interval() 外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 開区間を out[0] へ書き込む。
        /// @details パラメータインデックス 0 の有界化 Interval を格納する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの ConstantKernel インスタンス間の値等価性を判定する。
        /// @details 定数値および有界化区間を比較する。
        /// @param[in] lhs 左辺の ConstantKernel オペランド。
        /// @param[in] rhs 右辺の ConstantKernel オペランド。
        /// @return constant と interval が一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const ConstantKernel& lhs, const ConstantKernel& rhs
        ) noexcept = default;

    private:
        /// @brief 検証済みの有界定数パラメータから ConstantKernel を構築する。
        /// @details 正の区間検証後に create() ファクトリから呼び出される。
        /// @param[in] constant 検証済みの有界定数パラメータ。
        explicit constexpr ConstantKernel(BoundedParam constant) noexcept : constant_(constant) {}

        /// @brief 開有界区間を伴う厳密に正の定数振幅パラメータ。
        BoundedParam constant_;
    };

    /// @brief 線形内積カーネル: k(x, x') = variance * (x . x')。
    /// @details 厳密に正の分散乗数により入力座標の線形トレンドをモデル化する。
    class LinearKernel
    {
    public:
        /// @brief Interval::default_positive() 内の分散で線形カーネルを構築する。
        /// @details variance が (1e-5, 1e5) の厳密な内部にあることを要求する。
        /// @param[in] variance ユーザー単位系の正の傾き分散乗数。
        /// @return 検証済みの LinearKernel、または variance が範囲外の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval variance が非有限またはデフォルト境界外の場合。
        [[nodiscard]] static std::expected<LinearKernel, GprError> create(double variance);

        /// @brief 指定された正の開区間内の分散で線形カーネルを構築する。
        /// @details interval が厳密に正（0 < lo < hi）であり、variance を含むことを検証する。
        /// @param[in] variance ユーザー単位系の正の傾き分散乗数。
        /// @param[in] interval variance を制限する厳密に正の開区間。
        /// @return 検証済みの LinearKernel、または不正な区間・範囲外の値時は GprError。
        /// @retval GprErrorCode::InvalidInterval interval が不正、または variance を含まない場合。
        [[nodiscard]] static std::expected<LinearKernel, GprError> create(double variance, Interval interval);

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 常に 1 を返す。
        /// @return パラメータ数（1）。
        [[nodiscard]] static constexpr std::size_t num_params() noexcept { return 1; }

        /// @brief ユーザー単位系の分散乗数を返す。
        /// @details 格納値は interval() の厳密な内部にある。
        /// @return 現在の分散乗数。
        [[nodiscard]] double variance() const noexcept { return variance_.value(); }

        /// @brief 分散乗数を制限する開区間を返す。
        /// @details 厳密な正値性および最適化制約を定義する。
        /// @return 有界化開区間 Interval。
        [[nodiscard]] Interval interval() const noexcept { return variance_.interval(); }

        /// @brief log(variance) を out[0] へ書き込む。
        /// @details 最適化向けに制約なし対数空間パラメータ表現を公開する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params[0] から分散を更新する（範囲外の場合はアトミックに失敗）。
        /// @details exp(params[0]) を評価し、検証失敗時は状態を変更しない。
        /// @param[in] params log(variance) を含む長さ 1 の入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 1 の場合。
        /// @retval GprErrorCode::NonFiniteInput params[0] が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval exp(params[0]) がオーバーフローまたは interval() 外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 開区間を out[0] へ書き込む。
        /// @details パラメータインデックス 0 の有界化 Interval を格納する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの LinearKernel インスタンス間の値等価性を判定する。
        /// @details 分散乗数および有界化区間を比較する。
        /// @param[in] lhs 左辺の LinearKernel オペランド。
        /// @param[in] rhs 右辺の LinearKernel オペランド。
        /// @return variance と interval が一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const LinearKernel& lhs, const LinearKernel& rhs
        ) noexcept = default;

    private:
        /// @brief 検証済みの有界分散パラメータから LinearKernel を構築する。
        /// @details 正の区間検証後に create() ファクトリから呼び出される。
        /// @param[in] variance 検証済みの有界分散乗数パラメータ。
        explicit constexpr LinearKernel(BoundedParam variance) noexcept : variance_(variance) {}

        /// @brief 開有界区間を伴う厳密に正の分散乗数パラメータ。
        BoundedParam variance_;
    };

    /// @brief 独立ホワイトノイズカーネル: 学習グラム行列上でのみ k(x_i, x_j) = variance * delta_{i, j}。
    /// @details 正方学習グラム行列および学習対角クエリの対角成分に variance を寄与し、
    /// 異なる点集合間の矩形相互共分散には 0 を寄与する。
    class WhiteKernel
    {
    public:
        /// @brief Interval::default_positive() 内の分散でホワイトノイズカーネルを構築する。
        /// @details variance が (1e-5, 1e5) の厳密な内部にあることを要求する。
        /// @param[in] variance ユーザー単位系の正のホワイトノイズ分散。
        /// @return 検証済みの WhiteKernel、または variance が範囲外の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval variance が非有限またはデフォルト境界外の場合。
        [[nodiscard]] static std::expected<WhiteKernel, GprError> create(double variance);

        /// @brief 指定された正の開区間内の分散でホワイトノイズカーネルを構築する。
        /// @details interval が厳密に正（0 < lo < hi）であり、variance を含むことを検証する。
        /// @param[in] variance ユーザー単位系の正のホワイトノイズ分散。
        /// @param[in] interval variance を制限する厳密に正の開区間。
        /// @return 検証済みの WhiteKernel、または不正な区間・範囲外の値時は GprError。
        /// @retval GprErrorCode::InvalidInterval interval が不正、または variance を含まない場合。
        [[nodiscard]] static std::expected<WhiteKernel, GprError> create(double variance, Interval interval);

        /// @brief ハイパーパラメータの個数を返す。
        /// @details 常に 1 を返す。
        /// @return パラメータ数（1）。
        [[nodiscard]] static constexpr std::size_t num_params() noexcept { return 1; }

        /// @brief ユーザー単位系のノイズ分散を返す。
        /// @details 格納値は interval() の厳密な内部にある。
        /// @return 現在のホワイトノイズ分散。
        [[nodiscard]] double variance() const noexcept { return variance_.value(); }

        /// @brief ノイズ分散を制限する開区間を返す。
        /// @details 厳密な正値性および最適化制約を定義する。
        /// @return 有界化開区間 Interval。
        [[nodiscard]] Interval interval() const noexcept { return variance_.interval(); }

        /// @brief log(variance) を out[0] へ書き込む。
        /// @details 最適化向けに制約なし対数空間パラメータ表現を公開する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief 対数空間の params[0] から分散を更新する（範囲外の場合はアトミックに失敗）。
        /// @details exp(params[0]) を評価し、検証失敗時は状態を変更しない。
        /// @param[in] params log(variance) を含む長さ 1 の入力スパン。
        /// @return 成功時は空の expected、個数不一致・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch params.size() != 1 の場合。
        /// @retval GprErrorCode::NonFiniteInput params[0] が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidInterval exp(params[0]) がオーバーフローまたは interval() 外となる場合。
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief 開区間を out[0] へ書き込む。
        /// @details パラメータインデックス 0 の有界化 Interval を格納する。
        /// @param[out] out 長さ 1 の出力先スパン。
        /// @return 成功時は空の expected、スパン長不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch out.size() != 1 の場合。
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief 2 つの WhiteKernel インスタンス間の値等価性を判定する。
        /// @details ノイズ分散および有界化区間を比較する。
        /// @param[in] lhs 左辺の WhiteKernel オペランド。
        /// @param[in] rhs 右辺の WhiteKernel オペランド。
        /// @return variance と interval が一致する場合は true。
        [[nodiscard]] friend constexpr bool operator==(
            const WhiteKernel& lhs, const WhiteKernel& rhs
        ) noexcept = default;

    private:
        /// @brief 検証済みの有界ノイズ分散パラメータから WhiteKernel を構築する。
        /// @details 正の区間検証後に create() ファクトリから呼び出される。
        /// @param[in] variance 検証済みの有界ホワイトノイズ分散パラメータ。
        explicit constexpr WhiteKernel(BoundedParam variance) noexcept : variance_(variance) {}

        /// @brief 開有界区間を伴う厳密に正のホワイトノイズ分散パラメータ。
        BoundedParam variance_;
    };

}  // namespace cxxgpr
