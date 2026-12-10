// SPDX-License-Identifier: Apache-2.0
/// @file interval.hpp
/// @brief ユーザー単位系における検証済み開区間および有界パラメータ型。
/// @details ハイパーパラメータとノイズ分散が常に厳密に有効となるよう、構築時に有限性、
/// 狭義順序 lo < hi、および開区間内部への所属を強制する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <expected>

/// @brief cxxgpr ガウス過程回帰ライブラリのトップレベル名前空間。
namespace cxxgpr
{

    /// @brief ユーザーパラメータ単位系で lo < hi を満たす有限開区間 (lo, hi) を表す。
    /// @details 検証付きファクトリ関数経由でのみ構築させることで、無効または退化した
    /// 区間の直接構築を防ぐ。
    class Interval
    {
    public:
        /// @brief 正のハイパーパラメータおよびノイズ分散向けの既定開区間 (1e-5, 1e5) を返す。
        /// @details モデルの既定値として使用される標準的な広域正値探索範囲を提供する。
        /// @return 開区間 Interval(1e-5, 1e5)。
        [[nodiscard]] static constexpr Interval default_positive() noexcept { return {1e-5, 1e5}; }

        /// @brief 両端点が有限かつ lo < hi を満たす有限開区間を構築する。
        /// @details 両端点が有限かつ lo < hi である限り、負または 0 の下限も許可する。
        /// @param[in] lo 排他的下限。
        /// @param[in] hi 排他的上限。
        /// @return 検証済み Interval。境界が無効な場合は GprError。
        /// @retval GprErrorCode::InvalidInterval lo または hi が非有限、あるいは lo >= hi の場合。
        [[nodiscard]] static std::expected<Interval, GprError> create(double lo, double hi);

        /// @brief 0 < lo < hi を満たす厳密に正の有限開区間を構築する。
        /// @details 非有限や逆転した端点に加え、0 以下の下限も拒否する。
        /// @param[in] lo 排他的下限（0 より大きいこと）。
        /// @param[in] hi 排他的上限（lo より大きいこと）。
        /// @return 検証済みの厳密に正の Interval。境界が無効な場合は GprError。
        /// @retval GprErrorCode::InvalidInterval lo または hi が非有限、lo <= 0、あるいは lo >= hi の場合。
        [[nodiscard]] static std::expected<Interval, GprError> positive(double lo, double hi);

        /// @brief 排他的下限端点を返す。
        /// @details 有限であり hi() より厳密に小さいことが保証される。
        /// @return 下限 lo。
        [[nodiscard]] constexpr double lo() const noexcept { return lo_; }

        /// @brief 排他的上限端点を返す。
        /// @details 有限であり lo() より厳密に大きいことが保証される。
        /// @return 上限 hi。
        [[nodiscard]] constexpr double hi() const noexcept { return hi_; }

        /// @brief 区間幅 hi - lo を返す。
        /// @details 有効な Interval であれば常に厳密に正となる。
        /// @return 差 hi_ - lo_。
        [[nodiscard]] constexpr double width() const noexcept { return hi_ - lo_; }

        /// @brief value が有限かつ (lo, hi) の厳密な内部にある場合 true を返す。
        /// @details 開区間であるため、端点 lo および hi 自体は除外される。
        /// @param[in] value 判定対象のスカラー値。
        /// @return std::isfinite(value) && value > lo_ && value < hi_ を満たす場合に限り true。
        [[nodiscard]] bool contains(double value) const noexcept;

        /// @brief 2 つの開区間の値等価性を比較する。
        /// @details 端点 lo_ と hi_ を直接比較する。
        /// @param[in] other 比較対象の Interval インスタンス。
        /// @return 両端点が一致すれば true。
        [[nodiscard]] constexpr bool operator==(const Interval& other) const noexcept = default;

    private:
        /// @brief 検証済み端点から Interval を構築する。
        /// @details すべての公開インスタンスが有限性と lo < hi の不変条件を満たすよう非公開としている。
        /// @param[in] lo 検証済み下限。
        /// @param[in] hi 検証済み上限。
        constexpr Interval(double lo, double hi) noexcept : lo_(lo), hi_(hi) {}

        /// @brief 開区間の排他的下限。
        double lo_;
        /// @brief 開区間の排他的上限。
        double hi_;
    };

    /// @brief 開区間 Interval の厳密な内部に位置することが保証されたユーザー単位系パラメータ。
    /// @details 対数空間への変換と境界チェック付き更新のため、検証済みスカラー値と
    /// 境界 Interval を対にして保持する。
    class BoundedParam
    {
    public:
        /// @brief interval の厳密な内部にあるパラメータを構築する。
        /// @details interval.contains(value) によって value を検証する。
        /// @param[in] value ユーザー単位系の候補パラメータ値。
        /// @param[in] interval 境界となる開区間。
        /// @return 検証済み BoundedParam。範囲外の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval value が非有限または interval の厳密な内部にない場合。
        [[nodiscard]] static std::expected<BoundedParam, GprError> create(double value, Interval interval);

        /// @brief Interval::default_positive() の厳密な内部にあるパラメータを構築する。
        /// @details create(value, Interval::default_positive()) と等価である。
        /// @param[in] value ユーザー単位系の正の候補パラメータ値。
        /// @return 検証済み BoundedParam。(1e-5, 1e5) の範囲外の場合は GprError。
        /// @retval GprErrorCode::InvalidInterval value が非有限または Interval::default_positive() の範囲外の場合。
        [[nodiscard]] static std::expected<BoundedParam, GprError> default_positive(double value);

        /// @brief ユーザー単位系でのパラメータ値を返す。
        /// @details 有限かつ interval() の厳密な内部にあることが保証される。
        /// @return 保持されているパラメータスカラー値。
        [[nodiscard]] constexpr double value() const noexcept { return value_; }

        /// @brief このパラメータを制約する開区間を返す。
        /// @details value() を厳密な内部に含む。
        /// @return 境界 Interval。
        [[nodiscard]] constexpr Interval interval() const noexcept { return interval_; }

        /// @brief 最適化器の無制約対数パラメータ化向けに log(value) を返す。
        /// @details 正のハイパーパラメータおよび尤度区間に対して value_ > 0 を前提とする。
        /// @return 自然対数 std::log(value_)。
        [[nodiscard]] double ln() const noexcept;

        /// @brief 既存の区間に対して新しい値でこのパラメータを再構築する。
        /// @details *this は変更せず、新しい検証済み BoundedParam またはエラーを返す。
        /// @param[in] value ユーザー単位系の新しい候補値。
        /// @return 更新された BoundedParam。value が interval() の範囲外なら GprError。
        /// @retval GprErrorCode::InvalidInterval value が interval() の厳密な内部にない場合。
        [[nodiscard]] std::expected<BoundedParam, GprError> with_value(double value) const;

        /// @brief 現在値が内部に留まることを確認したうえで、新しい区間でこのパラメータを再構築する。
        /// @details *this は変更せず、新しい検証済み BoundedParam またはエラーを返す。
        /// @param[in] interval 新しい境界開区間。
        /// @return 更新された BoundedParam。value() が interval の範囲外なら GprError。
        /// @retval GprErrorCode::InvalidInterval value() が interval の厳密な内部にない場合。
        [[nodiscard]] std::expected<BoundedParam, GprError> with_interval(Interval interval) const;

        /// @brief 2 つの有界パラメータの値等価性を比較する。
        /// @details 保持値と境界区間の両方を比較する。
        /// @param[in] other 比較対象の BoundedParam インスタンス。
        /// @return 値と区間がともに一致すれば true。
        [[nodiscard]] constexpr bool operator==(const BoundedParam& other) const noexcept = default;

    private:
        /// @brief 検証済みの値と区間から BoundedParam を構築する。
        /// @details すべての公開 BoundedParam が value in (lo, hi) を維持するよう非公開としている。
        /// @param[in] value 検証済みスカラー値。
        /// @param[in] interval 境界開区間。
        constexpr BoundedParam(double value, Interval interval) noexcept : value_(value), interval_(interval) {}

        /// @brief ユーザー単位系のパラメータスカラー値。
        double value_;
        /// @brief value_ を厳密に内部に含む開区間。
        Interval interval_;
    };

}  // namespace cxxgpr
