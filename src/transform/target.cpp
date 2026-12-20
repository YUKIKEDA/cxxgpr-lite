// SPDX-License-Identifier: Apache-2.0
/// @file target.cpp
/// @brief 組み込みターゲット変数変換およびヤコビアンスケーリング規則の実装。
/// @details IdentityTarget、StandardizeTarget、MinMaxTarget、それぞれの学習済み版、および基底クラスの
/// アウトオブプレース変換・永続化ヘルパーを実装する。

#include "cxxgpr/transform/target.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "transform/detail.hpp"

namespace cxxgpr::transform
{

    namespace
    {

        /// @brief ターゲットまたは予測スパンを検証し、要素ごとに fn をインプレース適用する。
        /// @details 各要素 v = fn(v) を更新する前に正規のベクトル検証を強制する。
        /// @tparam Fn double -> double へ写像する呼び出し可能型。
        /// @param[in,out] values インプレース更新される可変スパン。
        /// @param[in] fn 要素ごとのスカラー変換呼び出し可能オブジェクト。
        /// @return 成功時は空の expected、空または非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput values が空の場合。
        /// @retval GprErrorCode::NonFiniteInput values のいずれかの要素が NaN または無限大の場合。
        template <typename Fn> std::expected<void, GprError> apply_vec_in_place(std::span<double> values, Fn&& fn)
        {
            if (auto check = detail::validate_target_vector(values); !check)
            {
                return check;
            }
            for (double& v : values)
            {
                v = fn(v);
            }
            return {};
        }

        /// @brief ターゲットスパンと出力スパンを検証し、fn(values[i]) を out[i] へ書き込む。
        /// @details 要素ごとの評価の前に出力長一致を含む正規のベクトル検証を強制する。
        /// @tparam Fn double -> double へ写像する呼び出し可能型。
        /// @param[in] values 読み取り専用の入力スパン。
        /// @param[out] out 一致する長さの事前確保済み可変出力スパン。
        /// @param[in] fn 要素ごとのスカラー変換呼び出し可能オブジェクト。
        /// @return 成功時は空の expected、不正な長さまたは非有限値時は GprError。
        /// @retval GprErrorCode::EmptyInput values が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != values.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput values のいずれかの要素が NaN または無限大の場合。
        template <typename Fn>
        std::expected<void, GprError> apply_vec_into(std::span<const double> values, std::span<double> out, Fn&& fn)
        {
            if (auto check = detail::validate_target_vector(values, out.size()); !check)
            {
                return check;
            }
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                out[i] = fn(values[i]);
            }
            return {};
        }

    }  // namespace

    /// @brief 順変換を事前確保済みの出力バッファへ適用する。
    /// @details 入力および出力サイズを検証し、エイリアスしていなければ y をコピーして transform(out) へ委譲する。
    /// @param[in] y ターゲット値の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedTargetTransform::transform_into(
        std::span<const double> y, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_target_vector(y, out.size()); !check)
        {
            return check;
        }
        // out がすでに y とエイリアスしている場合は自己コピーを回避する。
        if (out.data() != y.data())
        {
            std::ranges::copy(y, out.begin());
        }
        return transform(out);
    }

    /// @brief 予測平均を元のターゲットスケールへ戻して out へ書き込む。
    /// @details 入力および出力サイズを検証し、エイリアスしていなければ mean をコピーして
    /// inverse_transform_mean(out) へ委譲する。
    /// @param[in] mean 変換済み予測平均の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedTargetTransform::inverse_transform_mean_into(
        std::span<const double> mean, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_target_vector(mean, out.size()); !check)
        {
            return check;
        }
        if (out.data() != mean.data())
        {
            std::ranges::copy(mean, out.begin());
        }
        return inverse_transform_mean(out);
    }

    /// @brief 予測分散を元のターゲットスケールへ戻して out へ書き込む。
    /// @details 入力および出力サイズを検証し、エイリアスしていなければ var をコピーして
    /// inverse_transform_variance(out) へ委譲する。
    /// @param[in] var 変換済み予測分散の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedTargetTransform::inverse_transform_variance_into(
        std::span<const double> var, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_target_vector(var, out.size()); !check)
        {
            return check;
        }
        if (out.data() != var.data())
        {
            std::ranges::copy(var, out.begin());
        }
        return inverse_transform_variance(out);
    }

    /// @brief クエリ間共分散行列を変換後空間から元のスケールへ戻す。
    /// @details アフィンターゲット変換 y = a * z + b では、すべての共分散要素が定数の二乗ヤコビアン
    /// (dy/dz)^2 = a^2 倍されるため、inverse_transform_variance と一致する。
    /// @param[in,out] cov インプレース更新される平坦化済み m x m 共分散バッファ。
    /// @return 成功時は空の expected、空または非有限入力時は GprError。
    /// @retval GprErrorCode::EmptyInput cov が空の場合。
    /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedTargetTransform::inverse_transform_covariance(std::span<double> cov) const
    {
        // アフィン写像 y = a*z + b では Cov(y_i, y_j) = a^2 * Cov(z_i, z_j)
        // となり、要素ごとの分散スケーリングと一致する。
        return inverse_transform_variance(cov);
    }

    /// @brief クエリ間共分散行列を元のスケールへ戻して out へ書き込む。
    /// @details inverse_transform_variance_into(cov, out) へ委譲する（アフィンターゲット変換では厳密）。
    /// @param[in] cov 読み取り専用の平坦化済み m x m 変換後共分散バッファ。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput cov が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != cov.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedTargetTransform::inverse_transform_covariance_into(
        std::span<const double> cov, std::span<double> out
    ) const
    {
        return inverse_transform_variance_into(cov, out);
    }

    /// @brief persist_id と対になる JSON 状態文字列を返す。
    /// @details カスタム JSON シリアライズを持たないターゲット変換に対して NotPersistable を返す基底フォールバック。
    /// @return PersistErrorKind::NotPersistable を持つ unexpected GprErrorCode::PersistFailed。
    /// @retval GprErrorCode::PersistFailed 永続化可能なサブクラスでオーバーライドされない限り常に返される。
    std::expected<std::string, GprError> FittedTargetTransform::persist_state_json() const
    {
        return std::unexpected(
            GprError::persist_failed(
                PersistErrorKind::NotPersistable, "this target transform does not implement persist_state"
            )
        );
    }

    /// @brief persist_id と対になる JSON 状態文字列を返す。
    /// @details カスタム JSON シリアライズを持たないターゲット変換に対して NotPersistable を返す基底フォールバック。
    /// @return PersistErrorKind::NotPersistable を持つ unexpected GprErrorCode::PersistFailed。
    /// @retval GprErrorCode::PersistFailed 永続化可能なサブクラスでオーバーライドされない限り常に返される。
    std::expected<std::string, GprError> UnfittedTargetTransform::persist_state_json() const
    {
        return std::unexpected(
            GprError::persist_failed(
                PersistErrorKind::NotPersistable, "this target transform does not implement persist_state"
            )
        );
    }

    // --- IdentityTarget / FittedIdentityTarget ---

    /// @brief y を変更せずに非空性と有限性を検証する。
    /// @details detail::validate_target_vector へ委譲する。
    /// @param[in,out] y インプレース検証されるターゲット値の可変スパン。
    /// @return 成功時は空の expected、空または非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityTarget::transform(std::span<double> y) const
    {
        return detail::validate_target_vector(y);
    }

    /// @brief 非空性と有限性を検証し、y を out へコピーする。
    /// @details コピー前に out.data() != y.data() でエイリアシングをガードする。
    /// @param[in] y ターゲット値の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityTarget::transform_into(
        std::span<const double> y, std::span<double> out
    ) const
    {
        if (auto check = detail::validate_target_vector(y, out.size()); !check)
        {
            return check;
        }
        if (out.data() != y.data())
        {
            std::ranges::copy(y, out.begin());
        }
        return {};
    }

    /// @brief mean を変更せずに非空性と有限性を検証する。
    /// @details detail::validate_target_vector へ委譲する。
    /// @param[in,out] mean インプレース検証される予測平均の可変スパン。
    /// @return 成功時は空の expected、空または非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityTarget::inverse_transform_mean(std::span<double> mean) const
    {
        return detail::validate_target_vector(mean);
    }

    /// @brief 非空性と有限性を検証し、mean を out へコピーする。
    /// @details transform_into(mean, out) へ直接委譲する。
    /// @param[in] mean 予測平均の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityTarget::inverse_transform_mean_into(
        std::span<const double> mean, std::span<double> out
    ) const
    {
        return transform_into(mean, out);
    }

    /// @brief var を変更せずに非空性と有限性を検証する。
    /// @details detail::validate_target_vector へ委譲する。
    /// @param[in,out] var インプレース検証される予測分散の可変スパン。
    /// @return 成功時は空の expected、空または非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityTarget::inverse_transform_variance(std::span<double> var) const
    {
        return detail::validate_target_vector(var);
    }

    /// @brief 非空性と有限性を検証し、var を out へコピーする。
    /// @details transform_into(var, out) へ直接委譲する。
    /// @param[in] var 予測分散の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedIdentityTarget::inverse_transform_variance_into(
        std::span<const double> var, std::span<double> out
    ) const
    {
        return transform_into(var, out);
    }

    /// @brief この学習済み恒等ターゲット変換の多相ディープコピーを返す。
    /// @details 新しい FittedIdentityTarget のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<FittedTargetTransform> FittedIdentityTarget::clone() const
    {
        return std::make_unique<FittedIdentityTarget>(*this);
    }

    /// @brief 非空性と有限性を検証し、型付きの学習済み恒等変換を返す。
    /// @details 状態を持たない FittedIdentityTarget を返す前に学習ターゲットを検証する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時は FittedIdentityTarget、不正な学習ターゲット時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<FittedIdentityTarget, GprError> IdentityTarget::fit_typed(std::span<const double> y) const
    {
        if (auto check = detail::validate_target_vector(y); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        return FittedIdentityTarget{};
    }

    /// @brief 非空性と有限性を検証し、ボックス化された学習済み恒等変換を返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時はボックス化された FittedIdentityTarget、不正な学習ターゲット時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<std::unique_ptr<FittedTargetTransform>, GprError> IdentityTarget::fit(std::span<const double> y) const
    {
        auto typed = fit_typed(y);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedIdentityTarget>(std::move(*typed));
    }

    /// @brief この未学習恒等ターゲット変換の多相ディープコピーを返す。
    /// @details 新しい IdentityTarget のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedTargetTransform> IdentityTarget::clone() const
    {
        return std::make_unique<IdentityTarget>(*this);
    }

    // --- StandardizeTarget / FittedStandardizeTarget ---

    /// @brief 有限の mean と正の有限 std から FittedStandardizeTarget を構築する。
    /// @details std > 0 を検査する前に両パラメータの有限性を強制する。
    /// @param[in] mean 有限のターゲット平均オフセット。
    /// @param[in] std 厳密に正の有限ターゲットスケール除数。
    /// @return 成功時は検証済み FittedStandardizeTarget、不正なパラメータ時は GprError。
    /// @retval GprErrorCode::NonFiniteInput mean または std が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidHyperparameter std <= 0 の場合。
    std::expected<FittedStandardizeTarget, GprError> FittedStandardizeTarget::from_parts(double mean, double std)
    {
        // スケールの厳密な正値性を検査する前に非有限パラメータを拒否する。
        if (!std::isfinite(mean) || !std::isfinite(std))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        if (std <= 0.0)
        {
            return std::unexpected(
                GprError::invalid_hyperparameter(
                    std::format("fitted standardize target scale must be positive, got std={}", std)
                )
            );
        }
        return FittedStandardizeTarget(mean, std);
    }

    /// @brief ターゲットをインプレースで標準化する: (y - mean) / std。
    /// @details アフィン中心化およびスケーリングを要素ごとにインプレース適用する。
    /// @param[in,out] y インプレース更新されるターゲット値の可変スパン。
    /// @return 成功時は空の expected、空または非有限入力時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeTarget::transform(std::span<double> y) const
    {
        const double m = mean_;
        const double s = std_;
        return apply_vec_in_place(y, [m, s](double v) noexcept { return (v - m) / s; });
    }

    /// @brief ターゲットを標準化して out へ書き込む: (y - mean) / std。
    /// @details メモリ確保を行わずに標準化済みターゲットを直接 out へ書き込む。
    /// @param[in] y ターゲット値の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeTarget::transform_into(
        std::span<const double> y, std::span<double> out
    ) const
    {
        const double m = mean_;
        const double s = std_;
        return apply_vec_into(y, out, [m, s](double v) noexcept { return (v - m) / s; });
    }

    /// @brief 予測平均をインプレースで復元する: mean + std * z。
    /// @details 変換済み予測平均に対して標準化の逆変換をインプレース適用する。
    /// @param[in,out] mean インプレース更新される標準化済み予測平均の可変スパン。
    /// @return 成功時は空の expected、空または非有限入力時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeTarget::inverse_transform_mean(std::span<double> mean) const
    {
        const double m = mean_;
        const double s = std_;
        return apply_vec_in_place(mean, [m, s](double v) noexcept { return m + (s * v); });
    }

    /// @brief 予測平均を復元して out へ書き込む: mean + std * z。
    /// @details メモリ確保を行わずに逆スケーリング済み予測平均を直接 out へ書き込む。
    /// @param[in] mean 標準化済み予測平均の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeTarget::inverse_transform_mean_into(
        std::span<const double> mean, std::span<double> out
    ) const
    {
        const double m = mean_;
        const double s = std_;
        return apply_vec_into(mean, out, [m, s](double v) noexcept { return m + (s * v); });
    }

    /// @brief 予測分散をインプレースで std^2 倍にスケーリングする。
    /// @details y = mean + std * z に対して、Var(y) = (dy/dz)^2 * Var(z) = std^2 * Var(z) となる。
    /// @param[in,out] var インプレース更新される標準化済み予測分散の可変スパン。
    /// @return 成功時は空の expected、空または非有限入力時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeTarget::inverse_transform_variance(std::span<double> var) const
    {
        // 逆ヤコビアン dy/dz = std_ であるため、予測分散は (dy/dz)^2 = std_^2 倍される。
        const double scale2 = std_ * std_;
        return apply_vec_in_place(var, [scale2](double v) noexcept { return v * scale2; });
    }

    /// @brief 予測分散を std^2 倍にスケーリングして out へ書き込む。
    /// @details メモリ確保を行わずに元のスケールの予測分散を直接 out へ書き込む。
    /// @param[in] var 標準化済み予測分散の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedStandardizeTarget::inverse_transform_variance_into(
        std::span<const double> var, std::span<double> out
    ) const
    {
        // 逆ヤコビアン dy/dz = std_ であるため、予測分散は (dy/dz)^2 = std_^2 倍される。
        const double scale2 = std_ * std_;
        return apply_vec_into(var, out, [scale2](double v) noexcept { return v * scale2; });
    }

    /// @brief この学習済み標準化ターゲット変換の多相ディープコピーを返す。
    /// @details 保持している平均および標準偏差を保ったコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<FittedTargetTransform> FittedStandardizeTarget::clone() const
    {
        return std::make_unique<FittedStandardizeTarget>(*this);
    }

    /// @brief 学習平均および母標準偏差を推定する（定数ターゲットの場合は 1.0 を使用）。
    /// @details 2 パス母統計量を計算する前に y を検証する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時は FittedStandardizeTarget、不正なターゲット時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<FittedStandardizeTarget, GprError> StandardizeTarget::fit_typed(std::span<const double> y) const
    {
        if (auto check = detail::validate_target_vector(y); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        const auto [mean, std_dev] = detail::compute_mean_and_population_std(y);
        return FittedStandardizeTarget::from_parts(mean, std_dev);
    }

    /// @brief 学習平均および母標準偏差を推定し、ボックス化された学習済み変換を返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時はボックス化された FittedStandardizeTarget、不正なターゲット時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<std::unique_ptr<FittedTargetTransform>, GprError> StandardizeTarget::fit(
        std::span<const double> y
    ) const
    {
        auto typed = fit_typed(y);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedStandardizeTarget>(std::move(*typed));
    }

    /// @brief この未学習標準化ターゲット変換の多相ディープコピーを返す。
    /// @details 新しい StandardizeTarget のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedTargetTransform> StandardizeTarget::clone() const
    {
        return std::make_unique<StandardizeTarget>(*this);
    }

    // --- MinMaxTarget / FittedMinMaxTarget ---

    /// @brief 検証済みの極値と有限範囲 [range_lo, range_hi] から FittedMinMaxTarget を構築する。
    /// @details まず出力区間境界を検証し、続いて極値の有限性と順序 data_min <= data_max を検証する。
    /// @param[in] data_min 学習ターゲットの最小値。
    /// @param[in] data_max 学習ターゲットの最大値（>= data_min でなければならない）。
    /// @param[in] range_lo ターゲット区間の有限下端。
    /// @param[in] range_hi ターゲット区間の有限上端（range_lo より大きくなければならない）。
    /// @return 成功時は検証済み FittedMinMaxTarget、不正な範囲または極値時は GprError。
    /// @retval GprErrorCode::InvalidConfig range_lo または range_hi が非有限、または range_hi <= range_lo の場合。
    /// @retval GprErrorCode::NonFiniteInput data_min または data_max が NaN または無限大の場合。
    /// @retval GprErrorCode::InvalidHyperparameter data_min > data_max の場合。
    std::expected<FittedMinMaxTarget, GprError> FittedMinMaxTarget::from_parts(
        double data_min, double data_max, double range_lo, double range_hi
    )
    {
        // 検証順序を強制する: ターゲット区間範囲 -> 極値の有限性 -> data_min <= data_max。
        if (auto range_res = detail::validate_feature_range(range_lo, range_hi); !range_res)
        {
            return std::unexpected(std::move(range_res).error());
        }
        if (!std::isfinite(data_min) || !std::isfinite(data_max))
        {
            return std::unexpected(GprError::non_finite_input());
        }
        if (data_min > data_max)
        {
            return std::unexpected(
                GprError::invalid_hyperparameter(
                    std::format("fitted min-max target needs data_min <= data_max, got {} > {}", data_min, data_max)
                )
            );
        }
        return FittedMinMaxTarget(data_min, data_max, range_lo, range_hi);
    }

    /// @brief 安全な学習データスパン（data_max_ - data_min_、定数時は 1.0）を返す。
    /// @details ゼロスパンのターゲットでゼロ除算が起きないよう detail::safe_span へ委譲する。
    /// @return 正の有限データスパン。
    double FittedMinMaxTarget::data_span() const noexcept
    {
        return detail::safe_span(data_max_, data_min_);
    }

    /// @brief 設定された出力区間幅 range_hi_ - range_lo_ を返す。
    /// @details 構築時に range_hi_ > range_lo_ が検証されているため厳密に正。
    /// @return 正の区間幅。
    double FittedMinMaxTarget::out_span() const noexcept
    {
        return range_hi_ - range_lo_;
    }

    /// @brief ターゲットを [range_lo, range_hi] 上へインプレーススケーリングする。
    /// @details range_lo + out_span * (y - data_min) / data_span を要素ごとにインプレース適用する。
    /// @param[in,out] y インプレース更新されるターゲット値の可変スパン。
    /// @return 成功時は空の expected、空または非有限入力時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxTarget::transform(std::span<double> y) const
    {
        const double min_v = data_min_;
        const double span = data_span();
        const double lo = range_lo_;
        const double out_s = out_span();
        return apply_vec_in_place(y, [min_v, span, lo, out_s](double v) noexcept {
            return lo + (out_s * (v - min_v) / span);
        });
    }

    /// @brief ターゲットを [range_lo, range_hi] 上へスケーリングして out へ書き込む。
    /// @details メモリ確保を行わずにスケーリング済みターゲットを直接 out へ書き込む。
    /// @param[in] y ターゲット値の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxTarget::transform_into(
        std::span<const double> y, std::span<double> out
    ) const
    {
        const double min_v = data_min_;
        const double span = data_span();
        const double lo = range_lo_;
        const double out_s = out_span();
        return apply_vec_into(y, out, [min_v, span, lo, out_s](double v) noexcept {
            return lo + (out_s * (v - min_v) / span);
        });
    }

    /// @brief 予測平均を元のターゲットスケールへインプレース復元する。
    /// @details data_min + data_span * (z - range_lo) / out_span を要素ごとにインプレース適用する。
    /// @param[in,out] mean インプレース更新される変換済み予測平均の可変スパン。
    /// @return 成功時は空の expected、空または非有限入力時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxTarget::inverse_transform_mean(std::span<double> mean) const
    {
        const double min_v = data_min_;
        const double span = data_span();
        const double lo = range_lo_;
        const double out_s = out_span();
        return apply_vec_in_place(mean, [min_v, span, lo, out_s](double v) noexcept {
            return min_v + (span * (v - lo) / out_s);
        });
    }

    /// @brief 予測平均を元のターゲットスケールへ復元して out へ書き込む。
    /// @details メモリ確保を行わずに元のスケールの予測平均を直接 out へ書き込む。
    /// @param[in] mean 変換済み予測平均の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput mean が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxTarget::inverse_transform_mean_into(
        std::span<const double> mean, std::span<double> out
    ) const
    {
        const double min_v = data_min_;
        const double span = data_span();
        const double lo = range_lo_;
        const double out_s = out_span();
        return apply_vec_into(mean, out, [min_v, span, lo, out_s](double v) noexcept {
            return min_v + (span * (v - lo) / out_s);
        });
    }

    /// @brief 予測分散をインプレースで (data_span / (range_hi - range_lo))^2 倍にスケーリングする。
    /// @details y = data_min + (data_span / out_span) * (z - range_lo) に対して、二乗ヤコビアン係数は (dy/dz)^2 =
    /// (data_span / out_span)^2 となる。
    /// @param[in,out] var インプレース更新される変換済み予測分散の可変スパン。
    /// @return 成功時は空の expected、空または非有限入力時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxTarget::inverse_transform_variance(std::span<double> var) const
    {
        // 逆ヤコビアン dy/dz = data_span() / out_span() であるため、分散は (dy/dz)^2 倍される。
        const double scale = data_span() / out_span();
        const double scale2 = scale * scale;
        return apply_vec_in_place(var, [scale2](double v) noexcept { return v * scale2; });
    }

    /// @brief 予測分散を元のターゲットスケールへスケーリングして out へ書き込む。
    /// @details (dy/dz)^2 を用いてメモリ確保を行わずに元のスケールの予測分散を直接 out へ書き込む。
    /// @param[in] var 変換済み予測分散の読み取り専用スパン。
    /// @param[out] out 一致する長さの事前確保済み可変出力バッファ。
    /// @return 成功時は空の expected、空入力・長さ不一致・非有限値時は GprError。
    /// @retval GprErrorCode::EmptyInput var が空の場合。
    /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
    /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
    std::expected<void, GprError> FittedMinMaxTarget::inverse_transform_variance_into(
        std::span<const double> var, std::span<double> out
    ) const
    {
        // 逆ヤコビアン dy/dz = data_span() / out_span() であるため、分散は (dy/dz)^2 倍される。
        const double scale = data_span() / out_span();
        const double scale2 = scale * scale;
        return apply_vec_into(var, out, [scale2](double v) noexcept { return v * scale2; });
    }

    /// @brief この学習済み最小最大ターゲット変換の多相ディープコピーを返す。
    /// @details 保持している極値とターゲット区間境界を保ったコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<FittedTargetTransform> FittedMinMaxTarget::clone() const
    {
        return std::make_unique<FittedMinMaxTarget>(*this);
    }

    /// @brief [lo, hi] へ写像する MinMaxTarget を生成する（非有限境界または hi <= lo は拒否）。
    /// @details detail::validate_feature_range によりターゲット区間境界を検証する。
    /// @param[in] lo ターゲット出力区間の有限下端。
    /// @param[in] hi ターゲット出力区間の有限上端（lo より大きくなければならない）。
    /// @return 成功時は検証済み MinMaxTarget、不正な境界時は GprErrorCode::InvalidConfig。
    /// @retval GprErrorCode::InvalidConfig lo または hi が非有限、または hi <= lo の場合。
    std::expected<MinMaxTarget, GprError> MinMaxTarget::create(double lo, double hi)
    {
        if (auto range_res = detail::validate_feature_range(lo, hi); !range_res)
        {
            return std::unexpected(std::move(range_res).error());
        }
        return MinMaxTarget(lo, hi);
    }

    /// @brief 学習データの最小値と最大値を推定し、型付きの学習済み変換を返す。
    /// @details std::ranges::minmax_element でターゲット極値を求める前に y を検証する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時は FittedMinMaxTarget、不正な学習ターゲット時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<FittedMinMaxTarget, GprError> MinMaxTarget::fit_typed(std::span<const double> y) const
    {
        if (auto check = detail::validate_target_vector(y); !check)
        {
            return std::unexpected(std::move(check).error());
        }
        // 検証済み学習スパン全体からターゲットの最小・最大極値を記録する。
        const auto [min_it, max_it] = std::ranges::minmax_element(y);
        return FittedMinMaxTarget::from_parts(*min_it, *max_it, range_lo_, range_hi_);
    }

    /// @brief 学習データの最小値と最大値を推定し、ボックス化された学習済み変換を返す。
    /// @details fit_typed へ委譲し、型付き結果をボックス化する。
    /// @param[in] y 学習ターゲット値の読み取り専用スパン。
    /// @return 成功時はボックス化された FittedMinMaxTarget、不正な学習ターゲット時は GprError。
    /// @retval GprErrorCode::EmptyInput y が空の場合。
    /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
    std::expected<std::unique_ptr<FittedTargetTransform>, GprError> MinMaxTarget::fit(std::span<const double> y) const
    {
        auto typed = fit_typed(y);
        if (!typed)
        {
            return std::unexpected(std::move(typed).error());
        }
        return std::make_unique<FittedMinMaxTarget>(std::move(*typed));
    }

    /// @brief この未学習最小最大ターゲット変換の多相ディープコピーを返す。
    /// @details feature_range() を保った新しい MinMaxTarget のコピーを確保する。
    /// @return *this のコピーを所有する unique_ptr。
    std::unique_ptr<UnfittedTargetTransform> MinMaxTarget::clone() const
    {
        return std::make_unique<MinMaxTarget>(*this);
    }

}  // namespace cxxgpr::transform
