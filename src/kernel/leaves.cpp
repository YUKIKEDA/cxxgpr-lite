// SPDX-License-Identifier: Apache-2.0
/// @file leaves.cpp
/// @brief 組み込み共分散カーネルリーフのファクトリおよびパラメータアクセサの実装。
/// @details 全10種の組み込みリーフにわたり、正の区間検証、無制約対数空間パラメータ取得、
/// およびロールバック安全なステージングを伴うアトミックな有界パラメータ更新を実装します。
#include "cxxgpr/kernel/leaves.hpp"

#include "cxxgpr/core/checked.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

namespace cxxgpr
{

    namespace
    {

        /// @brief 開区間が厳密に正（0 < lo < hi）であることを検証します。
        /// @details (lo, hi) 上で log(value) が常に適切に定義されるよう Interval::positive() に委譲します。
        /// @param[in] interval 検証対象の候補区間。
        /// @return 厳密に正の Interval、または非正・逆転境界の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval lo <= 0、lo >= hi、またはいずれかの端点が非有限の場合。
        [[nodiscard]] std::expected<Interval, GprError> require_positive_interval(Interval interval)
        {
            return Interval::positive(interval.lo(), interval.hi());
        }

        /// @brief 指定された正の区間内に収まる厳密に正の BoundedParam を構築します。
        /// @details `value` の開区間内包判定を行う前に不正な区間を拒否します。
        /// @param[in] value ユーザー単位の候補パラメータ値。
        /// @param[in] interval 候補の境界区間。
        /// @return 検証済みの BoundedParam、または不正区間・範囲外値の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval 区間が非正または `value` を含まない場合。
        [[nodiscard]] std::expected<BoundedParam, GprError> make_positive_param(double value, Interval interval)
        {
            // value の開区間内包判定を行う前に厳密な正値性（lo > 0）を検証します。
            auto pos_iv = require_positive_interval(interval);
            if (!pos_iv.has_value())
            {
                return std::unexpected(std::move(pos_iv).error());
            }
            return BoundedParam::create(value, *pos_iv);
        }

        /// @brief 正の値のベクタと対応する開区間群を検証してラップします。
        /// @details 各 BoundedParam を構築する前に、`values` が非空かつ `intervals` と等長であることを要求します。
        /// @param[in] values ユーザー単位のパラメータ値。
        /// @param[in] intervals 対応する開境界区間。
        /// @return 検証済み BoundedParam のベクタ、または最初の不正要素で GprError。
        /// @retval GprErrorCode::EmptyInput `values` が空の場合。
        /// @retval GprErrorCode::LengthMismatch `intervals.size() != values.size()` の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が厳密正値検証に失敗した場合。
        [[nodiscard]] std::expected<std::vector<BoundedParam>, GprError> make_positive_params(
            std::span<const double> values, std::span<const Interval> intervals
        )
        {
            // 要素ごとの検証を行う前に、ベクタの非空性と長さ一致を確認します。
            if (auto ne = require_nonempty(values.size()); !ne.has_value())
            {
                return std::unexpected(std::move(ne).error());
            }
            if (auto cnt = require_count(intervals.size(), values.size(), "intervals"); !cnt.has_value())
            {
                return std::unexpected(std::move(cnt).error());
            }
            std::vector<BoundedParam> out;
            out.reserve(values.size());
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                auto param = make_positive_param(values[i], intervals[i]);
                if (!param.has_value())
                {
                    return std::unexpected(std::move(param).error());
                }
                out.push_back(*param);
            }
            return out;
        }

        /// @brief 正のパラメータ値を Interval::default_positive() に対して検証してラップします。
        /// @details 非空の値スパンを要求し、すべての要素を (1e-5, 1e5) に対して検証します。
        /// @param[in] values ユーザー単位のパラメータ値。
        /// @return 検証済み BoundedParam のベクタ、または空入力・範囲外入力の場合は GprError。
        /// @retval GprErrorCode::EmptyInput `values` が空の場合。
        /// @retval GprErrorCode::InvalidInterval いずれかの値が (1e-5, 1e5) の範囲外にある場合。
        [[nodiscard]] std::expected<std::vector<BoundedParam>, GprError> make_default_positive_params(
            std::span<const double> values
        )
        {
            if (auto ne = require_nonempty(values.size()); !ne.has_value())
            {
                return std::unexpected(std::move(ne).error());
            }
            std::vector<BoundedParam> out;
            out.reserve(values.size());
            for (double val : values)
            {
                auto param = BoundedParam::default_positive(val);
                if (!param.has_value())
                {
                    return std::unexpected(std::move(param).error());
                }
                out.push_back(*param);
            }
            return out;
        }

        /// @brief 無制約の対数空間最適化パラメータをユーザー単位へ逆変換し、境界を検証します。
        /// @details `log_value` の有限性を検証し、`exp(log_value)` の +infinity へのオーバーフローを防いだ上で、
        /// `current` を変更せずに `current.interval()` への厳密な内包を検証します。
        /// @param[in] current 対象の開区間を保持する既存の BoundedParam。
        /// @param[in] log_value 自然対数空間での候補パラメータ。
        /// @return 値 `exp(log_value)` を持つ新しい BoundedParam、または失敗時は GprError。
        /// @retval GprErrorCode::NonFiniteInput `log_value` がNaNまたは無限大の場合。
        /// @retval GprErrorCode::InvalidInterval `exp(log_value)` がオーバーフローするか `current.interval()`
        /// の範囲外にある場合。
        [[nodiscard]] std::expected<BoundedParam, GprError> update_param_from_log(
            const BoundedParam& current, double log_value
        )
        {
            // 非有限な最適化ステップと、有限だが exp() が境界を超えるステップを区別します。
            if (!std::isfinite(log_value))
            {
                return std::unexpected(GprError::non_finite_input());
            }
            const double val = std::exp(log_value);
            if (!std::isfinite(val))
            {
                return std::unexpected(
                    GprError::invalid_interval_out_of_range(val, current.interval().lo(), current.interval().hi())
                );
            }
            return current.with_value(val);
        }

        /// @brief 未使用要素のゼロ埋めを伴わずに検証済み `BoundedParam` をスタック保持するスロット。
        union StagedBoundedParamSlot
        {
            /// @brief 未初期化状態を表すダミーバイト。
            char uninit;
            /// @brief 検証済みの有界パラメータ値。
            BoundedParam param;

            /// @brief スタック配列全体のゼロ初期化を避ける空コンストラクタ。
            // NOLINTNEXTLINE(modernize-use-equals-default)
            StagedBoundedParamSlot() noexcept {}
        };

        static_assert(std::is_trivially_copyable_v<BoundedParam>);
        static_assert(std::is_trivially_destructible_v<BoundedParam>);

        /// @brief ヒープ確保ゼロかつ単一パスの `std::exp`・境界検証で ARD
        /// 長さスケール（および任意の追加パラメータ）をアトミックに更新します。
        /// @details `d <= 256` では未初期化スタックスロットの先頭 `d` 要素のみへ検証済み `BoundedParam`
        /// を 1 パス構築してから `with_value()` 再検証なしで一括コピーし、`d > 256`
        /// でもヒープ確保ゼロでロールバック安全性を維持します。
        /// @param[in,out] lengthscales 更新対象の次元別有界長さスケールベクタ。
        /// @param[in] log_ls 長さ `lengthscales.size()` の対数空間長さスケールスパン。
        /// @param[in,out] extra 更新対象の任意追加パラメータ（RQ-ARD の `alpha_` など、不要時は `nullptr`）。
        /// @param[in] extra_log `extra != nullptr` のときに適用する対数空間値。
        /// @return 成功時は空の `expected`、非有限値または範囲外エラー時は元の状態を一切変更せず `GprError`。
        [[nodiscard]] std::expected<void, GprError> set_ard_params_from_log(
            std::vector<BoundedParam>& lengthscales,
            std::span<const double> log_ls,
            BoundedParam* extra = nullptr,
            double extra_log = 0.0
        )
        {
            constexpr std::size_t k_stack_cap = 256U;
            const std::size_t d = lengthscales.size();
            if (d <= k_stack_cap)
            {
                std::array<StagedBoundedParamSlot, k_stack_cap> staged;
                for (std::size_t i = 0U; i < d; ++i)
                {
                    auto next = update_param_from_log(lengthscales[i], log_ls[i]);
                    if (!next.has_value())
                    {
                        return std::unexpected(std::move(next).error());
                    }
                    std::construct_at(&staged[i].param, *next);
                }
                std::optional<BoundedParam> next_extra;
                if (extra != nullptr)
                {
                    auto res = update_param_from_log(*extra, extra_log);
                    if (!res.has_value())
                    {
                        return std::unexpected(std::move(res).error());
                    }
                    next_extra = *res;
                }
                for (std::size_t i = 0U; i < d; ++i)
                {
                    lengthscales[i] = staged[i].param;
                }
                if (extra != nullptr && next_extra.has_value())
                {
                    *extra = *next_extra;
                }
                return {};
            }
            for (std::size_t i = 0U; i < d; ++i)
            {
                if (auto next = update_param_from_log(lengthscales[i], log_ls[i]); !next.has_value())
                {
                    return std::unexpected(std::move(next).error());
                }
            }
            std::optional<BoundedParam> next_extra;
            if (extra != nullptr)
            {
                auto res = update_param_from_log(*extra, extra_log);
                if (!res.has_value())
                {
                    return std::unexpected(std::move(res).error());
                }
                next_extra = *res;
            }
            for (std::size_t i = 0U; i < d; ++i)
            {
                lengthscales[i] = *update_param_from_log(lengthscales[i], log_ls[i]);
            }
            if (extra != nullptr && next_extra.has_value())
            {
                *extra = *next_extra;
            }
            return {};
        }

        /// @brief 単一の BoundedParam の自然対数を長さ1のスパンへ書き込みます。
        /// @details `param.ln()` を書き込む前に `out.size() == 1` を検証します。
        /// @param[in] param 元の有界パラメータ。
        /// @param[out] out 長さ1の出力先スパン。
        /// @return 成功時は空の `expected`、長さ不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
        [[nodiscard]] std::expected<void, GprError> get_single_param(const BoundedParam& param, std::span<double> out)
        {
            if (auto cnt = require_count(out.size(), 1U, "out"); !cnt.has_value())
            {
                return std::unexpected(std::move(cnt).error());
            }
            out[0] = param.ln();
            return {};
        }

        /// @brief 長さ1の対数空間スパンから単一の BoundedParam をアトミックに更新します。
        /// @details `param` へ代入する前に置換用の BoundedParam を計算・検証します。
        /// @param[in,out] param 成功時に更新される対象の有界パラメータ。
        /// @param[in] params 候補の対数空間パラメータを格納した長さ1の入力スパン。
        /// @return 成功時は空の `expected`、要素数不正・非有限入力・境界エラー時は GprError。
        /// @retval GprErrorCode::LengthMismatch `params.size() != 1` の場合。
        /// @retval GprErrorCode::NonFiniteInput `params[0]` がNaNまたは無限大の場合。
        /// @retval GprErrorCode::InvalidInterval `exp(params[0])` がオーバーフローするか `param.interval()`
        /// の範囲外に出た場合。
        [[nodiscard]] std::expected<void, GprError> set_single_param(
            BoundedParam& param, std::span<const double> params
        )
        {
            if (auto cnt = require_count(params.size(), 1U, "params"); !cnt.has_value())
            {
                return std::unexpected(std::move(cnt).error());
            }
            // 失敗時に param を変更せずに済むよう、一時変数へ検証します。
            auto next = update_param_from_log(param, params[0]);
            if (!next.has_value())
            {
                return std::unexpected(std::move(next).error());
            }
            param = *next;
            return {};
        }

        /// @brief 単一の BoundedParam の開区間を長さ1のスパンへ書き込みます。
        /// @details `param.interval()` を書き込む前に `out.size() == 1` を検証します。
        /// @param[in] param 元の有界パラメータ。
        /// @param[out] out 長さ1の出力先スパン。
        /// @return 成功時は空の `expected`、長さ不一致時は GprError。
        /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
        [[nodiscard]] std::expected<void, GprError> get_single_bound(const BoundedParam& param, std::span<Interval> out)
        {
            if (auto cnt = require_count(out.size(), 1U, "out"); !cnt.has_value())
            {
                return std::unexpected(std::move(cnt).error());
            }
            out[0] = param.interval();
            return {};
        }

        /// @brief BoundedParam スパンからユーザー単位のスカラー値を抽出します。
        /// @details ARDカーネルアクセサ向けに次元順序を維持します。
        /// @param[in] params 元の有界パラメータスパン。
        /// @return ユーザー単位の値のベクタ。
        [[nodiscard]] std::vector<double> extract_values(std::span<const BoundedParam> params)
        {
            std::vector<double> values;
            values.reserve(params.size());
            for (const auto& param : params)
            {
                values.push_back(param.value());
            }
            return values;
        }

        /// @brief BoundedParam スパンから開境界区間を抽出します。
        /// @details ARDカーネルアクセサ向けに次元順序を維持します。
        /// @param[in] params 元の有界パラメータスパン。
        /// @return 開区間 Interval 記述子のベクタ。
        [[nodiscard]] std::vector<Interval> extract_intervals(std::span<const BoundedParam> params)
        {
            std::vector<Interval> intervals;
            intervals.reserve(params.size());
            for (const auto& param : params)
            {
                intervals.push_back(param.interval());
            }
            return intervals;
        }

    }  // namespace

    // --- RbfKernel ---

    /// @brief Interval::default_positive() 内の長さスケールを持つRBFカーネルを構築します。
    /// @details Interval::default_positive() を渡して create(double, Interval) に委譲します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @return 検証済みの RbfKernel、または範囲外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `lengthscale` が非有限または (1e-5, 1e5) の範囲外の場合。
    std::expected<RbfKernel, GprError> RbfKernel::create(double lengthscale)
    {
        return create(lengthscale, Interval::default_positive());
    }

    /// @brief 指定された正の区間内に厳密に収まる長さスケールを持つRBFカーネルを構築します。
    /// @details `interval` の厳密正値性と `lengthscale` の開区間内包を検証します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @param[in] interval 厳密に正の開境界区間。
    /// @return 検証済みの RbfKernel、または不正区間・値の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `interval` が非正または `lengthscale` を含まない場合。
    std::expected<RbfKernel, GprError> RbfKernel::create(double lengthscale, Interval interval)
    {
        auto param = make_positive_param(lengthscale, interval);
        if (!param.has_value())
        {
            return std::unexpected(std::move(param).error());
        }
        return RbfKernel(*param);
    }

    /// @brief `log(lengthscale)` を `out[0]` に書き込みます。
    /// @details `get_single_param()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> RbfKernel::get_params(std::span<double> out) const
    {
        return get_single_param(lengthscale_, out);
    }

    /// @brief 対数空間 `params[0]` から `lengthscale` を更新し、範囲外の場合はアトミックに失敗します。
    /// @details 検証失敗時に `lengthscale_` が変更されないよう `set_single_param()` に委譲します。
    /// @param[in] params `log(lengthscale)` を格納した長さ1の入力スパン。
    /// @return 成功時は空の `expected`、失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != 1` の場合。
    /// @retval GprErrorCode::NonFiniteInput `params[0]` がNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval `exp(params[0])` がオーバーフローするか `interval()` の範囲外に出た場合。
    std::expected<void, GprError> RbfKernel::set_params(std::span<const double> params)
    {
        return set_single_param(lengthscale_, params);
    }

    /// @brief 開区間を `out[0]` に書き込みます。
    /// @details `get_single_bound()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> RbfKernel::bounds_into(std::span<Interval> out) const
    {
        return get_single_bound(lengthscale_, out);
    }

    // --- RbfArdKernel ---

    /// @brief Interval::default_positive() 内の正の長さスケールを持つARD RBFカーネルを構築します。
    /// @details すべての次元を (1e-5, 1e5) に対して検証します。
    /// @param[in] lengthscales ユーザー単位の次元ごとの長さスケールの非空スパン。
    /// @return 検証済みの RbfArdKernel、または空入力・不正入力時は GprError。
    /// @retval GprErrorCode::EmptyInput `lengthscales` が空の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの長さスケールがデフォルト境界外にある場合。
    std::expected<RbfArdKernel, GprError> RbfArdKernel::create(std::span<const double> lengthscales)
    {
        auto params = make_default_positive_params(lengthscales);
        if (!params.has_value())
        {
            return std::unexpected(std::move(params).error());
        }
        return RbfArdKernel(std::move(*params));
    }

    /// @brief 次元ごとの開区間を持つARD RBFカーネルを構築します。
    /// @details 非空かつ等長のスパンと各区間の厳密正値性を検証します。
    /// @param[in] lengthscales ユーザー単位の次元ごとの長さスケールの非空スパン。
    /// @param[in] intervals 対応する厳密に正の開区間スパン。
    /// @return 検証済みの RbfArdKernel、または空・不一致・不正入力時は GprError。
    /// @retval GprErrorCode::EmptyInput `lengthscales` が空の場合。
    /// @retval GprErrorCode::LengthMismatch `intervals.size() != lengthscales.size()` の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの区間または長さスケールが検証に失敗した場合。
    std::expected<RbfArdKernel, GprError> RbfArdKernel::create(
        std::span<const double> lengthscales, std::span<const Interval> intervals
    )
    {
        auto params = make_positive_params(lengthscales, intervals);
        if (!params.has_value())
        {
            return std::unexpected(std::move(params).error());
        }
        return RbfArdKernel(std::move(*params));
    }

    /// @brief ユーザー単位の長さスケール値を返します。
    /// @details 現在の値を次元順に抽出します。
    /// @return 長さスケール値のベクタ。
    std::vector<double> RbfArdKernel::lengthscales() const
    {
        return extract_values(lengthscales_);
    }

    /// @brief 各長さスケールを制限する開区間を返します。
    /// @details 境界区間を次元順に抽出します。
    /// @return 開区間 Interval 記述子のベクタ。
    std::vector<Interval> RbfArdKernel::intervals() const
    {
        return extract_intervals(lengthscales_);
    }

    /// @brief `log(lengthscales)` を `out` に書き込みます。
    /// @details スパン長を検証後、`out[i] = log(lengthscale_i)` を設定します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> RbfArdKernel::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), lengthscales_.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        for (std::size_t i = 0; i < lengthscales_.size(); ++i)
        {
            out[i] = lengthscales_[i].ln();
        }
        return {};
    }

    /// @brief 対数空間パラメータから全長さスケールをアトミックに更新します。
    /// @details いずれかの検証エラー時に部分変更せずロールバックできるよう、`lengthscales_` を更新する前に
    /// すべての要素を検証します。
    /// @param[in] params 長さ `num_params()` の対数空間長さスケール入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != num_params()` の場合。
    /// @retval GprErrorCode::NonFiniteInput `params` のいずれかの要素がNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの `exp(params[i])` がオーバーフローするか区間外に出た場合。
    std::expected<void, GprError> RbfArdKernel::set_params(std::span<const double> params)
    {
        if (auto cnt = require_count(params.size(), lengthscales_.size(), "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        return set_ard_params_from_log(lengthscales_, params);
    }

    /// @brief 次元ごとの開区間を `out` に書き込みます。
    /// @details スパン長を確認後、`out[i]` を設定します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> RbfArdKernel::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), lengthscales_.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        for (std::size_t i = 0; i < lengthscales_.size(); ++i)
        {
            out[i] = lengthscales_[i].interval();
        }
        return {};
    }

    // --- MaternKernel ---

    /// @brief Interval::default_positive() 内の長さスケールを持つMaternカーネルを構築します。
    /// @details Interval::default_positive() を渡して create(double, MaternNu, Interval) に委譲します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @param[in] nu 離散Matern平滑度次数。
    /// @return 検証済みの MaternKernel、または `lengthscale` が範囲外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `lengthscale` が非有限または (1e-5, 1e5) の範囲外の場合。
    std::expected<MaternKernel, GprError> MaternKernel::create(double lengthscale, MaternNu nu)
    {
        return create(lengthscale, nu, Interval::default_positive());
    }

    /// @brief 指定された正の区間内に収まる長さスケールを持つMaternカーネルを構築します。
    /// @details `interval` の厳密正値性と `lengthscale` の開区間内包を検証します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @param[in] nu 離散Matern平滑度次数。
    /// @param[in] interval 厳密に正の開境界区間。
    /// @return 検証済みの MaternKernel、または不正区間・値の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `interval` が非正または `lengthscale` を含まない場合。
    std::expected<MaternKernel, GprError> MaternKernel::create(double lengthscale, MaternNu nu, Interval interval)
    {
        auto param = make_positive_param(lengthscale, interval);
        if (!param.has_value())
        {
            return std::unexpected(std::move(param).error());
        }
        return MaternKernel(*param, nu);
    }

    /// @brief `log(lengthscale)` を `out[0]` に書き込みます。
    /// @details `get_single_param()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> MaternKernel::get_params(std::span<double> out) const
    {
        return get_single_param(lengthscale_, out);
    }

    /// @brief 対数空間 `params[0]` から `lengthscale` を更新し、範囲外の場合はアトミックに失敗します。
    /// @details `set_single_param()` に委譲します。
    /// @param[in] params `log(lengthscale)` を格納した長さ1の入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != 1` の場合。
    /// @retval GprErrorCode::NonFiniteInput `params[0]` がNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval `exp(params[0])` がオーバーフローするか `interval()` の範囲外に出た場合。
    std::expected<void, GprError> MaternKernel::set_params(std::span<const double> params)
    {
        return set_single_param(lengthscale_, params);
    }

    /// @brief 開区間を `out[0]` に書き込みます。
    /// @details `get_single_bound()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> MaternKernel::bounds_into(std::span<Interval> out) const
    {
        return get_single_bound(lengthscale_, out);
    }

    // --- MaternArdKernel ---

    /// @brief Interval::default_positive() 内の長さスケールを持つARD Maternカーネルを構築します。
    /// @details すべての次元を (1e-5, 1e5) に対して検証します。
    /// @param[in] lengthscales ユーザー単位の次元ごとの長さスケールの非空スパン。
    /// @param[in] nu 離散Matern平滑度次数。
    /// @return 検証済みの MaternArdKernel、または空入力・不正入力時は GprError。
    /// @retval GprErrorCode::EmptyInput `lengthscales` が空の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの長さスケールがデフォルト境界外にある場合。
    std::expected<MaternArdKernel, GprError> MaternArdKernel::create(std::span<const double> lengthscales, MaternNu nu)
    {
        auto params = make_default_positive_params(lengthscales);
        if (!params.has_value())
        {
            return std::unexpected(std::move(params).error());
        }
        return MaternArdKernel(std::move(*params), nu);
    }

    /// @brief 次元ごとの開区間を持つARD Maternカーネルを構築します。
    /// @details 非空かつ等長のスパンと各区間の厳密正値性を検証します。
    /// @param[in] lengthscales ユーザー単位の次元ごとの長さスケールの非空スパン。
    /// @param[in] nu 離散Matern平滑度次数。
    /// @param[in] intervals 対応する厳密に正の開区間スパン。
    /// @return 検証済みの MaternArdKernel、または空・不一致・不正入力時は GprError。
    /// @retval GprErrorCode::EmptyInput `lengthscales` が空の場合。
    /// @retval GprErrorCode::LengthMismatch `intervals.size() != lengthscales.size()` の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの区間または長さスケールが検証に失敗した場合。
    std::expected<MaternArdKernel, GprError> MaternArdKernel::create(
        std::span<const double> lengthscales, MaternNu nu, std::span<const Interval> intervals
    )
    {
        auto params = make_positive_params(lengthscales, intervals);
        if (!params.has_value())
        {
            return std::unexpected(std::move(params).error());
        }
        return MaternArdKernel(std::move(*params), nu);
    }

    /// @brief ユーザー単位の長さスケール値を返します。
    /// @details 現在の値を次元順に抽出します。
    /// @return 長さスケール値のベクタ。
    std::vector<double> MaternArdKernel::lengthscales() const
    {
        return extract_values(lengthscales_);
    }

    /// @brief 各長さスケールを制限する開区間を返します。
    /// @details 境界区間を次元順に抽出します。
    /// @return 開区間 Interval 記述子のベクタ。
    std::vector<Interval> MaternArdKernel::intervals() const
    {
        return extract_intervals(lengthscales_);
    }

    /// @brief `log(lengthscales)` を `out` に書き込みます。
    /// @details スパン長を検証後、`out[i] = log(lengthscale_i)` を設定します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> MaternArdKernel::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), lengthscales_.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        for (std::size_t i = 0; i < lengthscales_.size(); ++i)
        {
            out[i] = lengthscales_[i].ln();
        }
        return {};
    }

    /// @brief 対数空間パラメータから全長さスケールをアトミックに更新します。
    /// @details `lengthscales_` を更新する前に、すべての更新値の妥当性を検証します。
    /// @param[in] params 長さ `num_params()` の対数空間長さスケール入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != num_params()` の場合。
    /// @retval GprErrorCode::NonFiniteInput `params` のいずれかの要素がNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの `exp(params[i])` がオーバーフローするか区間外に出た場合。
    std::expected<void, GprError> MaternArdKernel::set_params(std::span<const double> params)
    {
        if (auto cnt = require_count(params.size(), lengthscales_.size(), "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        return set_ard_params_from_log(lengthscales_, params);
    }

    /// @brief 次元ごとの開区間を `out` に書き込みます。
    /// @details スパン長を確認後、`out[i]` を設定します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> MaternArdKernel::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), lengthscales_.size(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        for (std::size_t i = 0; i < lengthscales_.size(); ++i)
        {
            out[i] = lengthscales_[i].interval();
        }
        return {};
    }

    // --- PeriodicKernel ---

    /// @brief デフォルトの正区間を用いて周期カーネルを構築します。
    /// @details `lengthscale` と `period` の双方を Interval::default_positive() に対して検証します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @param[in] period ユーザー単位の正の空間周期。
    /// @return 検証済みの PeriodicKernel、または範囲外パラメータの場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `lengthscale` または `period` が (1e-5, 1e5) の範囲外の場合。
    std::expected<PeriodicKernel, GprError> PeriodicKernel::create(double lengthscale, double period)
    {
        return create(lengthscale, period, Interval::default_positive(), Interval::default_positive());
    }

    /// @brief 長さスケールおよび周期に明示的な区間を指定して周期カーネルを構築します。
    /// @details 両区間の厳密正値性と両値の内包を検証します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @param[in] period ユーザー単位の正の空間周期。
    /// @param[in] lengthscale_interval `lengthscale` 用の厳密に正の開区間。
    /// @param[in] period_interval `period` 用の厳密に正の開区間。
    /// @return 検証済みの PeriodicKernel、または不正区間・値の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が検証に失敗した場合。
    std::expected<PeriodicKernel, GprError> PeriodicKernel::create(
        double lengthscale, double period, Interval lengthscale_interval, Interval period_interval
    )
    {
        auto ls = make_positive_param(lengthscale, lengthscale_interval);
        if (!ls.has_value())
        {
            return std::unexpected(std::move(ls).error());
        }
        auto p = make_positive_param(period, period_interval);
        if (!p.has_value())
        {
            return std::unexpected(std::move(p).error());
        }
        return PeriodicKernel(*ls, *p);
    }

    /// @brief `[log(lengthscale), log(period)]` を `out` に書き込みます。
    /// @details 対数空間値を設定する前に `out.size() == 2` を検証します。
    /// @param[out] out 長さ2の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 2` の場合。
    std::expected<void, GprError> PeriodicKernel::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), 2U, "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        out[0] = lengthscale_.ln();
        out[1] = period_.ln();
        return {};
    }

    /// @brief 対数空間パラメータから `lengthscale` と `period` をアトミックに更新します。
    /// @details いずれかのメンバへ反映する前に、両対数パラメータを一時変数で検証します。
    /// @param[in] params `[log(lengthscale), log(period)]` 順の長さ2の入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != 2` の場合。
    /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータがNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの `exp(param)` がオーバーフローするか区間外に出た場合。
    std::expected<void, GprError> PeriodicKernel::set_params(std::span<const double> params)
    {
        if (auto cnt = require_count(params.size(), 2U, "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        // 不正な period によって lengthscale が途中変更されないよう、反映前に両パラメータを検証します。
        auto next_ls = update_param_from_log(lengthscale_, params[0]);
        if (!next_ls.has_value())
        {
            return std::unexpected(std::move(next_ls).error());
        }
        auto next_p = update_param_from_log(period_, params[1]);
        if (!next_p.has_value())
        {
            return std::unexpected(std::move(next_p).error());
        }
        lengthscale_ = *next_ls;
        period_ = *next_p;
        return {};
    }

    /// @brief `[lengthscale_interval, period_interval]` を `out` に書き込みます。
    /// @details 区間を書き込む前に `out.size() == 2` を検証します。
    /// @param[out] out 長さ2の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 2` の場合。
    std::expected<void, GprError> PeriodicKernel::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), 2U, "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        out[0] = lengthscale_.interval();
        out[1] = period_.interval();
        return {};
    }

    // --- RationalQuadraticKernel ---

    /// @brief デフォルトの正区間を用いて等方性RQカーネルを構築します。
    /// @details `lengthscale` と `alpha` の双方を Interval::default_positive() に対して検証します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @param[in] alpha 正のスケール混合形状パラメータ。
    /// @return 検証済みの RationalQuadraticKernel、または範囲外パラメータの場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `lengthscale` または `alpha` が (1e-5, 1e5) の範囲外の場合。
    std::expected<RationalQuadraticKernel, GprError> RationalQuadraticKernel::create(double lengthscale, double alpha)
    {
        return create(lengthscale, alpha, Interval::default_positive(), Interval::default_positive());
    }

    /// @brief 長さスケールおよび `alpha` に明示的な区間を指定して等方性RQカーネルを構築します。
    /// @details 両区間の厳密正値性と両値の内包を検証します。
    /// @param[in] lengthscale ユーザー単位の正の長さスケール。
    /// @param[in] alpha 正のスケール混合形状パラメータ。
    /// @param[in] lengthscale_interval `lengthscale` 用の厳密に正の開区間。
    /// @param[in] alpha_interval `alpha` 用の厳密に正の開区間。
    /// @return 検証済みの RationalQuadraticKernel、または不正区間・値の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が検証に失敗した場合。
    std::expected<RationalQuadraticKernel, GprError> RationalQuadraticKernel::create(
        double lengthscale, double alpha, Interval lengthscale_interval, Interval alpha_interval
    )
    {
        auto ls = make_positive_param(lengthscale, lengthscale_interval);
        if (!ls.has_value())
        {
            return std::unexpected(std::move(ls).error());
        }
        auto a = make_positive_param(alpha, alpha_interval);
        if (!a.has_value())
        {
            return std::unexpected(std::move(a).error());
        }
        return RationalQuadraticKernel(*ls, *a);
    }

    /// @brief `[log(lengthscale), log(alpha)]` を `out` に書き込みます。
    /// @details 対数空間値を設定する前に `out.size() == 2` を検証します。
    /// @param[out] out 長さ2の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 2` の場合。
    std::expected<void, GprError> RationalQuadraticKernel::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), 2U, "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        out[0] = lengthscale_.ln();
        out[1] = alpha_.ln();
        return {};
    }

    /// @brief 対数空間パラメータから `lengthscale` と `alpha` をアトミックに更新します。
    /// @details いずれかのメンバへ反映する前に、両対数パラメータを一時変数で検証します。
    /// @param[in] params `[log(lengthscale), log(alpha)]` 順の長さ2の入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != 2` の場合。
    /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータがNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの `exp(param)` がオーバーフローするか区間外に出た場合。
    std::expected<void, GprError> RationalQuadraticKernel::set_params(std::span<const double> params)
    {
        if (auto cnt = require_count(params.size(), 2U, "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        // いずれのフィールドも変更する前に lengthscale と alpha の双方を検証します。
        auto next_ls = update_param_from_log(lengthscale_, params[0]);
        if (!next_ls.has_value())
        {
            return std::unexpected(std::move(next_ls).error());
        }
        auto next_a = update_param_from_log(alpha_, params[1]);
        if (!next_a.has_value())
        {
            return std::unexpected(std::move(next_a).error());
        }
        lengthscale_ = *next_ls;
        alpha_ = *next_a;
        return {};
    }

    /// @brief `[lengthscale_interval, alpha_interval]` を `out` に書き込みます。
    /// @details 区間を書き込む前に `out.size() == 2` を検証します。
    /// @param[out] out 長さ2の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 2` の場合。
    std::expected<void, GprError> RationalQuadraticKernel::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), 2U, "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        out[0] = lengthscale_.interval();
        out[1] = alpha_.interval();
        return {};
    }

    // --- RationalQuadraticArdKernel ---

    /// @brief デフォルトの正区間を用いてARD RQカーネルを構築します。
    /// @details 非空の `lengthscales` および `alpha` を Interval::default_positive() に対して検証します。
    /// @param[in] lengthscales ユーザー単位の次元ごとの長さスケールの非空スパン。
    /// @param[in] alpha 正のスケール混合形状パラメータ。
    /// @return 検証済みの RationalQuadraticArdKernel、または空・範囲外入力の場合は GprError。
    /// @retval GprErrorCode::EmptyInput `lengthscales` が空の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの長さスケールまたは `alpha` がデフォルト境界外にある場合。
    std::expected<RationalQuadraticArdKernel, GprError> RationalQuadraticArdKernel::create(
        std::span<const double> lengthscales, double alpha
    )
    {
        auto ls = make_default_positive_params(lengthscales);
        if (!ls.has_value())
        {
            return std::unexpected(std::move(ls).error());
        }
        auto a = BoundedParam::default_positive(alpha);
        if (!a.has_value())
        {
            return std::unexpected(std::move(a).error());
        }
        return RationalQuadraticArdKernel(std::move(*ls), *a);
    }

    /// @brief 長さスケールおよび `alpha` に明示的な区間を指定してARD RQカーネルを構築します。
    /// @details 非空かつ等長の長さスケールスパンと全区間の厳密正値性を検証します。
    /// @param[in] lengthscales ユーザー単位の次元ごとの長さスケールの非空スパン。
    /// @param[in] alpha 正のスケール混合形状パラメータ。
    /// @param[in] lengthscale_intervals 対応する厳密に正の開区間スパン。
    /// @param[in] alpha_interval `alpha` 用の厳密に正の開区間。
    /// @return 検証済みの RationalQuadraticArdKernel、または空・不一致・不正入力時は GprError。
    /// @retval GprErrorCode::EmptyInput `lengthscales` が空の場合。
    /// @retval GprErrorCode::LengthMismatch `lengthscale_intervals.size() != lengthscales.size()` の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの区間または値が検証に失敗した場合。
    std::expected<RationalQuadraticArdKernel, GprError> RationalQuadraticArdKernel::create(
        std::span<const double> lengthscales,
        double alpha,
        std::span<const Interval> lengthscale_intervals,
        Interval alpha_interval
    )
    {
        auto ls = make_positive_params(lengthscales, lengthscale_intervals);
        if (!ls.has_value())
        {
            return std::unexpected(std::move(ls).error());
        }
        auto a = make_positive_param(alpha, alpha_interval);
        if (!a.has_value())
        {
            return std::unexpected(std::move(a).error());
        }
        return RationalQuadraticArdKernel(std::move(*ls), *a);
    }

    /// @brief ユーザー単位の長さスケール値を返します。
    /// @details 現在の値を次元順に抽出します。
    /// @return 長さスケール値のベクタ。
    std::vector<double> RationalQuadraticArdKernel::lengthscales() const
    {
        return extract_values(lengthscales_);
    }

    /// @brief 各長さスケールを制限する開区間を返します。
    /// @details 境界区間を次元順に抽出します。
    /// @return 開区間 Interval 記述子のベクタ。
    std::vector<Interval> RationalQuadraticArdKernel::lengthscale_intervals() const
    {
        return extract_intervals(lengthscales_);
    }

    /// @brief `[log(lengthscales)..., log(alpha)]` を `out` に書き込みます。
    /// @details 対数長さスケールを設定した後、インデックス `lengthscales_.size()` に `log(alpha)` を設定します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> RationalQuadraticArdKernel::get_params(std::span<double> out) const
    {
        if (auto cnt = require_count(out.size(), num_params(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        for (std::size_t i = 0; i < lengthscales_.size(); ++i)
        {
            out[i] = lengthscales_[i].ln();
        }
        out[lengthscales_.size()] = alpha_.ln();
        return {};
    }

    /// @brief 対数空間パラメータから `lengthscales` と `alpha` をアトミックに更新します。
    /// @details 不正な `alpha` や長さスケールがあった場合でも従来のカーネルパラメータを変更せずに保持できるよう、
    /// 反映前にすべての長さスケールと `alpha` を検証します。
    /// @param[in] params `[log(lengthscales)..., log(alpha)]` 順の長さ `num_params()` の入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != num_params()` の場合。
    /// @retval GprErrorCode::NonFiniteInput いずれかのパラメータがNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval いずれかの `exp(param)` がオーバーフローするか区間外に出た場合。
    std::expected<void, GprError> RationalQuadraticArdKernel::set_params(std::span<const double> params)
    {
        if (auto cnt = require_count(params.size(), num_params(), "params"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        return set_ard_params_from_log(
            lengthscales_, params.first(lengthscales_.size()), &alpha_, params[lengthscales_.size()]
        );
    }

    /// @brief `[lengthscale_intervals..., alpha_interval]` を `out` に書き込みます。
    /// @details 長さスケール区間を設定した後、インデックス `lengthscales_.size()` に `alpha_interval` を設定します。
    /// @param[out] out 長さ `num_params()` の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != num_params()` の場合。
    std::expected<void, GprError> RationalQuadraticArdKernel::bounds_into(std::span<Interval> out) const
    {
        if (auto cnt = require_count(out.size(), num_params(), "out"); !cnt.has_value())
        {
            return std::unexpected(std::move(cnt).error());
        }
        for (std::size_t i = 0; i < lengthscales_.size(); ++i)
        {
            out[i] = lengthscales_[i].interval();
        }
        out[lengthscales_.size()] = alpha_.interval();
        return {};
    }

    // --- ConstantKernel ---

    /// @brief Interval::default_positive() 内の値を持つ定数カーネルを構築します。
    /// @details Interval::default_positive() を渡して create(double, Interval) に委譲します。
    /// @param[in] constant ユーザー単位の正の定数振幅。
    /// @return 検証済みの ConstantKernel、または範囲外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `constant` が非有限または (1e-5, 1e5) の範囲外の場合。
    std::expected<ConstantKernel, GprError> ConstantKernel::create(double constant)
    {
        return create(constant, Interval::default_positive());
    }

    /// @brief 指定された正の区間内に収まる値を持つ定数カーネルを構築します。
    /// @details `interval` の厳密正値性と `constant` の開区間内包を検証します。
    /// @param[in] constant ユーザー単位の正の定数振幅。
    /// @param[in] interval 厳密に正の開境界区間。
    /// @return 検証済みの ConstantKernel、または不正区間・値の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `interval` が非正または `constant` を含まない場合。
    std::expected<ConstantKernel, GprError> ConstantKernel::create(double constant, Interval interval)
    {
        auto param = make_positive_param(constant, interval);
        if (!param.has_value())
        {
            return std::unexpected(std::move(param).error());
        }
        return ConstantKernel(*param);
    }

    /// @brief `log(constant)` を `out[0]` に書き込みます。
    /// @details `get_single_param()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> ConstantKernel::get_params(std::span<double> out) const
    {
        return get_single_param(constant_, out);
    }

    /// @brief 対数空間 `params[0]` から `constant` を更新し、範囲外の場合はアトミックに失敗します。
    /// @details `set_single_param()` に委譲します。
    /// @param[in] params `log(constant)` を格納した長さ1の入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != 1` の場合。
    /// @retval GprErrorCode::NonFiniteInput `params[0]` がNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval `exp(params[0])` がオーバーフローするか `interval()` の範囲外に出た場合。
    std::expected<void, GprError> ConstantKernel::set_params(std::span<const double> params)
    {
        return set_single_param(constant_, params);
    }

    /// @brief 開区間を `out[0]` に書き込みます。
    /// @details `get_single_bound()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> ConstantKernel::bounds_into(std::span<Interval> out) const
    {
        return get_single_bound(constant_, out);
    }

    // --- LinearKernel ---

    /// @brief Interval::default_positive() 内の分散を持つ線形カーネルを構築します。
    /// @details Interval::default_positive() を渡して create(double, Interval) に委譲します。
    /// @param[in] variance ユーザー単位の正の傾き分散乗数。
    /// @return 検証済みの LinearKernel、または範囲外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `variance` が非有限または (1e-5, 1e5) の範囲外の場合。
    std::expected<LinearKernel, GprError> LinearKernel::create(double variance)
    {
        return create(variance, Interval::default_positive());
    }

    /// @brief 指定された正の区間内に収まる分散を持つ線形カーネルを構築します。
    /// @details `interval` の厳密正値性と `variance` の開区間内包を検証します。
    /// @param[in] variance ユーザー単位の正の傾き分散乗数。
    /// @param[in] interval 厳密に正の開境界区間。
    /// @return 検証済みの LinearKernel、または不正区間・値の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `interval` が非正または `variance` を含まない場合。
    std::expected<LinearKernel, GprError> LinearKernel::create(double variance, Interval interval)
    {
        auto param = make_positive_param(variance, interval);
        if (!param.has_value())
        {
            return std::unexpected(std::move(param).error());
        }
        return LinearKernel(*param);
    }

    /// @brief `log(variance)` を `out[0]` に書き込みます。
    /// @details `get_single_param()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> LinearKernel::get_params(std::span<double> out) const
    {
        return get_single_param(variance_, out);
    }

    /// @brief 対数空間 `params[0]` から `variance` を更新し、範囲外の場合はアトミックに失敗します。
    /// @details `set_single_param()` に委譲します。
    /// @param[in] params `log(variance)` を格納した長さ1の入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != 1` の場合。
    /// @retval GprErrorCode::NonFiniteInput `params[0]` がNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval `exp(params[0])` がオーバーフローするか `interval()` の範囲外に出た場合。
    std::expected<void, GprError> LinearKernel::set_params(std::span<const double> params)
    {
        return set_single_param(variance_, params);
    }

    /// @brief 開区間を `out[0]` に書き込みます。
    /// @details `get_single_bound()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> LinearKernel::bounds_into(std::span<Interval> out) const
    {
        return get_single_bound(variance_, out);
    }

    // --- WhiteKernel ---

    /// @brief Interval::default_positive() 内の分散を持つ白色ノイズカーネルを構築します。
    /// @details Interval::default_positive() を渡して create(double, Interval) に委譲します。
    /// @param[in] variance ユーザー単位の正のノイズ分散。
    /// @return 検証済みの WhiteKernel、または範囲外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `variance` が非有限または (1e-5, 1e5) の範囲外の場合。
    std::expected<WhiteKernel, GprError> WhiteKernel::create(double variance)
    {
        return create(variance, Interval::default_positive());
    }

    /// @brief 指定された正の区間内に収まる分散を持つ白色ノイズカーネルを構築します。
    /// @details `interval` の厳密正値性と `variance` の開区間内包を検証します。
    /// @param[in] variance ユーザー単位の正のノイズ分散。
    /// @param[in] interval 厳密に正の開境界区間。
    /// @return 検証済みの WhiteKernel、または不正区間・値の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval `interval` が非正または `variance` を含まない場合。
    std::expected<WhiteKernel, GprError> WhiteKernel::create(double variance, Interval interval)
    {
        auto param = make_positive_param(variance, interval);
        if (!param.has_value())
        {
            return std::unexpected(std::move(param).error());
        }
        return WhiteKernel(*param);
    }

    /// @brief `log(variance)` を `out[0]` に書き込みます。
    /// @details `get_single_param()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> WhiteKernel::get_params(std::span<double> out) const
    {
        return get_single_param(variance_, out);
    }

    /// @brief 対数空間 `params[0]` から `variance` を更新し、範囲外の場合はアトミックに失敗します。
    /// @details `set_single_param()` に委譲します。
    /// @param[in] params `log(variance)` を格納した長さ1の入力スパン。
    /// @return 成功時は空の `expected`、検証失敗時は GprError。
    /// @retval GprErrorCode::LengthMismatch `params.size() != 1` の場合。
    /// @retval GprErrorCode::NonFiniteInput `params[0]` がNaNまたは無限大の場合。
    /// @retval GprErrorCode::InvalidInterval `exp(params[0])` がオーバーフローするか `interval()` の範囲外に出た場合。
    std::expected<void, GprError> WhiteKernel::set_params(std::span<const double> params)
    {
        return set_single_param(variance_, params);
    }

    /// @brief 開区間を `out[0]` に書き込みます。
    /// @details `get_single_bound()` に委譲します。
    /// @param[out] out 長さ1の出力先スパン。
    /// @return 成功時は空の `expected`、長さ不一致時は GprError。
    /// @retval GprErrorCode::LengthMismatch `out.size() != 1` の場合。
    std::expected<void, GprError> WhiteKernel::bounds_into(std::span<Interval> out) const
    {
        return get_single_bound(variance_, out);
    }

}  // namespace cxxgpr
