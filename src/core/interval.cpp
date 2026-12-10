// SPDX-License-Identifier: Apache-2.0
/// @file interval.cpp
/// @brief 開区間 Interval および BoundedParam 検証ヘルパーの実装。
/// @details 有限性、端点順序、開区間内部への包含、および対数変換を検証する。

#include "cxxgpr/core/interval.hpp"

#include <cmath>
#include <expected>

namespace cxxgpr
{

    /// @brief lo < hi かつ両端点が有限であることを要求する有限開区間を構築する。
    /// @details いずれかの端点が非有限または lo >= hi の場合、InvalidBounds 付きの InvalidInterval を返す。
    /// @param[in] lo 排他的下界。
    /// @param[in] hi 排他的上界。
    /// @return 検証済み Interval、または境界不正時の GprError。
    /// @retval GprErrorCode::InvalidInterval lo または hi が非有限、あるいは lo >= hi の場合。
    std::expected<Interval, GprError> Interval::create(double lo, double hi)
    {
        // NaN、+/-Inf、空区間 (lo == hi)、および逆転境界 (lo > hi) を拒否する。
        if (std::isfinite(lo) && std::isfinite(hi) && lo < hi)
        {
            return Interval{lo, hi};
        }
        return std::unexpected(GprError::invalid_interval_bounds(lo, hi));
    }

    /// @brief 0 < lo < hi を要求する狭義正の有限開区間を構築する。
    /// @details 有限性と厳密な端点順序に加えて lo > 0.0 を強制する。
    /// @param[in] lo 排他的な正の下界。
    /// @param[in] hi 排他的上界。
    /// @return 検証済みの狭義正 Interval、または境界不正時の GprError。
    /// @retval GprErrorCode::InvalidInterval lo または hi が非有限、lo <= 0、あるいは lo >= hi の場合。
    std::expected<Interval, GprError> Interval::positive(double lo, double hi)
    {
        // 正の区間では (lo, hi) 内で log(x) が有限となるよう、狭義正の下界を要求する。
        if (std::isfinite(lo) && std::isfinite(hi) && lo > 0.0 && lo < hi)
        {
            return Interval{lo, hi};
        }
        return std::unexpected(GprError::invalid_interval_bounds(lo, hi));
    }

    /// @brief value が有限かつ開区間 (lo, hi) に厳密に含まれる場合に true を返す。
    /// @details 開区間境界を厳密に判定する (lo_ < value < hi_)。
    /// @param[in] value 判定対象のスカラー値。
    /// @return value が有限かつ lo_ と hi_ の間に厳密に含まれる場合に限り true。
    bool Interval::contains(double value) const noexcept
    {
        // 開区間は端点 lo_・hi_ および NaN/Inf を除外する。
        return std::isfinite(value) && value > lo_ && value < hi_;
    }

    /// @brief interval 内に厳密に収まるパラメータを構築する。
    /// @details 開区間外の値を InvalidInterval (OutOfRange) で拒否する。
    /// @param[in] value ユーザー単位系での候補パラメータ値。
    /// @param[in] interval 境界となる開区間。
    /// @return 検証済み BoundedParam、または value が範囲外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval interval.contains(value) が false の場合。
    std::expected<BoundedParam, GprError> BoundedParam::create(double value, Interval interval)
    {
        // BoundedParam でラップする前に厳密な内部所属を検証する。
        if (interval.contains(value))
        {
            return BoundedParam{value, interval};
        }
        return std::unexpected(GprError::invalid_interval_out_of_range(value, interval.lo(), interval.hi()));
    }

    /// @brief Interval::default_positive() 内に厳密に収まるパラメータを構築する。
    /// @details Interval::default_positive() を用いて create() に委譲する。
    /// @param[in] value ユーザー単位系での候補正値パラメータ。
    /// @return 検証済み BoundedParam、またはデフォルト境界外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval value が (1e-5, 1e5) の範囲外の場合。
    std::expected<BoundedParam, GprError> BoundedParam::default_positive(double value)
    {
        return create(value, Interval::default_positive());
    }

    /// @brief 最適化器の無制約対数パラメータ化向けに log(value) を返す。
    /// @details 境界の再検証を行わずに std::log(value_) を計算する。
    /// @return value_ の自然対数。
    double BoundedParam::ln() const noexcept
    {
        return std::log(value_);
    }

    /// @brief 既存の区間に対して新しい値でこのパラメータを再構築する。
    /// @details *this を変更せずに interval_ に対して value を検証する。
    /// @param[in] value 置換候補のスカラー値。
    /// @return 値が更新された新しい BoundedParam、または範囲違反時の GprError。
    /// @retval GprErrorCode::InvalidInterval value が interval_ の範囲外の場合。
    std::expected<BoundedParam, GprError> BoundedParam::with_value(double value) const
    {
        return create(value, interval_);
    }

    /// @brief 現在の値が内部に留まることを確認した上で、新しい区間でこのパラメータを再構築する。
    /// @details *this を変更せずに置換区間に対して value_ を検証する。
    /// @param[in] interval 置換用の境界区間。
    /// @return 区間が更新された新しい BoundedParam、または value_ が範囲外の場合は GprError。
    /// @retval GprErrorCode::InvalidInterval value_ が interval の範囲外の場合。
    std::expected<BoundedParam, GprError> BoundedParam::with_interval(Interval interval) const
    {
        return create(value_, interval);
    }

}  // namespace cxxgpr
