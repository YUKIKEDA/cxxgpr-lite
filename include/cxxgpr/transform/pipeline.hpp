// SPDX-License-Identifier: Apache-2.0
/// @file pipeline.hpp
/// @brief 逐次合成可能な入力および目的変数変換パイプライン。
/// @details 順方向適用、逆順逆変換、および段階的学習を提供する Pipeline、FittedPipeline、
/// TargetPipeline、および FittedTargetPipeline を定義する。

#pragma once

#include "cxxgpr/transform/input.hpp"
#include "cxxgpr/transform/target.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <vector>

/// @brief 特徴量および目的変数の前処理変換と合成可能パイプライン。
namespace cxxgpr::transform
{

    /// @brief 反復的なパイプライン走査および破棄処理のための内部 friend アクセサ。
    struct PipelineAccess;

    /// @brief 入力特徴量変換の学習済み逐次合成。
    /// @details apply / apply_into では学習済み入力変換を順方向に実行し、
    /// inverse_apply / inverse_apply_into では逆順に実行する。
    class FittedPipeline final : public FittedInputTransform
    {
    public:
        /// @brief 空の学習済み入力パイプラインを構築する（恒等変換と等価）。
        /// @details apply および inverse_apply 呼び出しにおいて FittedIdentityInput と同一に振る舞う。
        FittedPipeline() noexcept = default;

        /// @brief 学習済みステップの順序付きリストから学習済み入力パイプラインを構築する。
        /// @details 渡された順方向適用順のステップ列の所有権を取得する。
        /// @param[in] steps 学習済み入力変換ステップの順序付きベクタ。
        explicit FittedPipeline(std::vector<std::unique_ptr<FittedInputTransform>> steps) noexcept;

        /// @brief 学習済み入力パイプラインをディープコピーする。
        /// @details 順方向順序を保ったまま非 null の各ステップをクローンする。
        /// @param[in] other コピー元の FittedPipeline。
        FittedPipeline(const FittedPipeline& other);

        /// @brief 学習済み入力パイプラインをディープコピー代入する。
        /// @details 自己代入を防御しつつ、所有するステップを other のステップのディープクローンで置換する。
        /// @param[in] other コピー元の FittedPipeline。
        /// @return *this への参照。
        FittedPipeline& operator=(const FittedPipeline& other);

        /// @brief 学習済み入力パイプラインをムーブ構築する。
        /// @details クローンを行わずにステップの所有権を移転する。
        FittedPipeline(FittedPipeline&&) noexcept = default;

        /// @brief 学習済み入力パイプラインをムーブ代入する。
        /// @details クローンを行わずにステップの所有権を移転する。
        /// @return *this への参照。
        FittedPipeline& operator=(FittedPipeline&&) noexcept = default;

        /// @brief 学習済み入力パイプラインと所有するステップを破棄する。
        /// @details FittedInputTransform
        /// の仮想デストラクタをオーバーライドし、ネストされたパイプラインを反復的に破棄する。
        ~FittedPipeline() override;

        /// @brief 変換ステップの個数を返す。
        /// @details 0 は恒等パイプラインを示す。
        /// @return パイプラインステップの個数。
        [[nodiscard]] std::size_t size() const noexcept { return steps_.size(); }

        /// @brief パイプラインにステップが 1 つもない場合に true を返す。
        /// @details size() == 0 と等価。
        /// @return パイプラインが恒等変換として動作する場合は true。
        [[nodiscard]] bool empty() const noexcept { return steps_.empty(); }

        /// @brief 順方向適用順における学習済みステップへの読み取り専用ビューを返す。
        /// @details 逆変換メソッドはこのスパンを逆順に走査する。
        /// @return 学習済み入力ステップへの unique_ptr の読み取り専用スパン。
        [[nodiscard]] std::span<const std::unique_ptr<FittedInputTransform>> steps() const noexcept { return steps_; }

        /// @brief 全ステップを順方向に x へインプレース適用する。
        /// @details 空の場合は FittedIdentityInput に委譲し、それ以外はステップ 0..k-1 を順次インプレース実行する。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、検証失敗・null ステップ・ステップ実行エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 全ステップを順方向にメモリ確保なしで x から out へ適用する。
        /// @details ステップ 0 を apply_into(x, ..., out) で適用し、後続のステップ 1..k-1 を out
        /// 上でインプレース実行する。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗・null ステップ・ステップ実行エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief 全ステップを逆順に適用して変換をインプレースで反転する。
        /// @details 空の場合は FittedIdentityInput に委譲し、それ以外はステップ k-1..0 を順次インプレース実行する。
        /// @param[in,out] x サイズ n_rows * n_cols の可変列優先変換済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は空の expected、検証失敗・null ステップ・ステップ実行エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief 全ステップを逆順にメモリ確保なしで x から out へ逆適用する。
        /// @details 最終ステップを inverse_apply_into で out へ出力し、それ以前のステップを out
        /// 上でインプレース実行する。
        /// @param[in] x サイズ n_rows * n_cols の読み取り専用列優先変換済み特徴量バッファ。
        /// @param[in] n_rows サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @param[out] out サイズ n_rows * n_cols の事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、検証失敗・null ステップ・ステップ実行エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() または out.size() が n_rows * n_cols と異なる場合。
        /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
        /// @retval GprErrorCode::NonFiniteInput x のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_apply_into(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols, std::span<double> out
        ) const override;

        /// @brief この学習済み入力パイプラインの多態的ディープコピーを返す。
        /// @details すべてのステップを順方向にクローンする。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedInputTransform> clone() const override;

    private:
        /// @brief 平坦化実行計画のエントリ。リーフ変換またはネストされたパイプライン境界を表す。
        struct FlatStep
        {
            /// @brief 非所有のリーフ変換ポインタ（is_boundary が true の場合は未使用。それ以外で nullptr の場合は
            /// null ステップを意味する）。
            const FittedInputTransform* step{nullptr};
            /// @brief このエントリがネストされた FittedPipeline の検証境界を示す場合は true。
            bool is_boundary{false};
        };

        /// @brief steps_ から flat_steps_ を反復的に再構築する。
        void rebuild_flat_steps() noexcept;

        /// @brief apply() 時に順方向適用される学習済み入力変換の順序付き列。
        std::vector<std::unique_ptr<FittedInputTransform>> steps_;
        /// @brief 順方向適用順に並んだ平坦化済みの非所有リーフステップおよびネスト検証境界。
        std::vector<FlatStep> flat_steps_;
        /// @brief メモリ確保失敗により flat_steps_ を実体化できなかった場合は false。
        bool flat_steps_ready_{true};
        friend struct PipelineAccess;
    };

    /// @brief 入力特徴量変換の未学習逐次合成。
    /// @details 先行ステップが生成した変換済み出力上で各ステップを順次学習する。
    class Pipeline final : public UnfittedInputTransform
    {
    public:
        /// @brief 空の入力パイプラインを構築する（ステップが追加されるまで恒等変換として動作）。
        /// @details 空の Pipeline を学習すると空の FittedPipeline が得られる。
        Pipeline() noexcept = default;

        /// @brief 未学習ステップの順序付きリストから入力パイプラインを構築する。
        /// @details 渡された順方向適用順のステップ列の所有権を取得する。
        /// @param[in] steps 未学習入力変換ステップの順序付きベクタ。
        explicit Pipeline(std::vector<std::unique_ptr<UnfittedInputTransform>> steps) noexcept;

        /// @brief 未学習入力パイプラインをディープコピーする。
        /// @details 順方向順序を保ったまま非 null の各ステップをクローンする。
        /// @param[in] other コピー元の Pipeline。
        Pipeline(const Pipeline& other);

        /// @brief 未学習入力パイプラインをディープコピー代入する。
        /// @details 自己代入を防御しつつ、所有するステップを other のステップのディープクローンで置換する。
        /// @param[in] other コピー元の Pipeline。
        /// @return *this への参照。
        Pipeline& operator=(const Pipeline& other);

        /// @brief 未学習入力パイプラインをムーブ構築する。
        /// @details クローンを行わずにステップの所有権を移転する。
        Pipeline(Pipeline&&) noexcept = default;

        /// @brief 未学習入力パイプラインをムーブ代入する。
        /// @details クローンを行わずにステップの所有権を移転する。
        /// @return *this への参照。
        Pipeline& operator=(Pipeline&&) noexcept = default;

        /// @brief 未学習入力パイプラインと所有するステップを破棄する。
        /// @details UnfittedInputTransform
        /// の仮想デストラクタをオーバーライドし、ネストされたパイプラインを反復的に破棄する。
        ~Pipeline() override;

        /// @brief ステップをクローンしてこのパイプラインの末尾に追加する。
        /// @details 名前付き Pipeline 変数上でのチェーン呼び出しに対応する左辺値オーバーロード。
        /// @param[in] step クローンして追加する未学習入力変換。
        /// @return *this への参照。
        Pipeline& then(const UnfittedInputTransform& step) &;

        /// @brief ステップをクローンしてこの右辺値パイプラインの末尾に追加する。
        /// @details フルーエントな構築式に対応する右辺値オーバーロード。
        /// @param[in] step クローンして追加する未学習入力変換。
        /// @return *this への右辺値参照。
        Pipeline&& then(const UnfittedInputTransform& step) &&;

        /// @brief 所有権付きステップをこのパイプラインの末尾に追加する。
        /// @details 空スロットを格納せず、null ポインタは無視する。
        /// @param[in] step 追加する所有権付き未学習入力変換。
        /// @return *this への参照。
        Pipeline& then(std::unique_ptr<UnfittedInputTransform> step) &;

        /// @brief 所有権付きステップをこの右辺値パイプラインの末尾に追加する。
        /// @details 空スロットを格納せず、null ポインタは無視する。
        /// @param[in] step 追加する所有権付き未学習入力変換。
        /// @return *this への右辺値参照。
        Pipeline&& then(std::unique_ptr<UnfittedInputTransform> step) &&;

        /// @brief 変換ステップの個数を返す。
        /// @details 0 は恒等パイプラインを示す。
        /// @return 設定されたパイプラインステップの個数。
        [[nodiscard]] std::size_t size() const noexcept { return steps_.size(); }

        /// @brief パイプラインにステップが 1 つもない場合に true を返す。
        /// @details size() == 0 と等価。
        /// @return 設定されたステップが 0 個の場合は true。
        [[nodiscard]] bool empty() const noexcept { return steps_.empty(); }

        /// @brief 順方向順における未学習ステップへの読み取り専用ビューを返す。
        /// @details 順序は逐次学習および順方向適用順と一致する。
        /// @return 未学習入力ステップへの unique_ptr の読み取り専用スパン。
        [[nodiscard]] std::span<const std::unique_ptr<UnfittedInputTransform>> steps() const noexcept { return steps_; }

        /// @brief 先行ステップの出力上で各ステップを順次学習する。
        /// @details x を可変作業バッファへコピーし、次のステップを学習する前に各学習済みステップで
        /// 変換する。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時は FittedPipeline、検証失敗・null ステップ・ステップ学習エラー時は GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
        /// @retval GprErrorCode::NonFiniteInput x または中間出力のいずれかの要素が非有限の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<FittedPipeline, GprError> fit_typed(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const;

        /// @brief 各ステップを順次学習し、ボックス化された学習済みパイプラインを返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedInputTransform> にボックス化する。
        /// @param[in] x 読み取り専用の列優先学習特徴量行列。
        /// @param[in] n_rows 学習サンプル行数。
        /// @param[in] n_cols 特徴量列数。
        /// @return 成功時はボックス化された FittedPipeline、検証失敗・null ステップ・ステップ学習エラー時は
        /// GprError。
        /// @retval GprErrorCode::EmptyInput x、n_rows、または n_cols が空または 0 の場合。
        /// @retval GprErrorCode::SizeOverflow n_rows * n_cols が std::size_t をオーバーフローする場合。
        /// @retval GprErrorCode::LengthMismatch x.size() != n_rows * n_cols の場合。
        /// @retval GprErrorCode::DimensionMismatch いずれかのステップが n_cols を拒否した場合。
        /// @retval GprErrorCode::NonFiniteInput x または中間出力のいずれかの要素が非有限の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override;

        /// @brief この未学習入力パイプラインの多態的ディープコピーを返す。
        /// @details すべての未学習ステップを順方向にクローンする。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedInputTransform> clone() const override;

    private:
        /// @brief fit() 時に段階的に学習される未学習入力変換の順序付き列。
        std::vector<std::unique_ptr<UnfittedInputTransform>> steps_;
        friend struct PipelineAccess;
    };

    /// @brief 目的変数変換の学習済み逐次合成。
    /// @details 連鎖したヤコビアンスケーリングが正確に合成されるよう、transform() では学習済み目的変数ステップを
    /// 順方向に実行し、inverse_transform_* 呼び出しでは逆順に実行する。
    class FittedTargetPipeline final : public FittedTargetTransform
    {
    public:
        /// @brief 空の学習済み目的変数パイプラインを構築する（恒等変換と等価）。
        /// @details transform および逆変換呼び出しにおいて FittedIdentityTarget と同一に振る舞う。
        FittedTargetPipeline() noexcept = default;

        /// @brief 学習済みステップの順序付きリストから学習済み目的変数パイプラインを構築する。
        /// @details 渡された順方向適用順のステップ列の所有権を取得する。
        /// @param[in] steps 学習済み目的変数変換ステップの順序付きベクタ。
        explicit FittedTargetPipeline(std::vector<std::unique_ptr<FittedTargetTransform>> steps) noexcept;

        /// @brief 学習済み目的変数パイプラインをディープコピーする。
        /// @details 順方向順序を保ったまま非 null の各ステップをクローンする。
        /// @param[in] other コピー元の FittedTargetPipeline。
        FittedTargetPipeline(const FittedTargetPipeline& other);

        /// @brief 学習済み目的変数パイプラインをディープコピー代入する。
        /// @details 自己代入を防御しつつ、所有するステップを other のステップのディープクローンで置換する。
        /// @param[in] other コピー元の FittedTargetPipeline。
        /// @return *this への参照。
        FittedTargetPipeline& operator=(const FittedTargetPipeline& other);

        /// @brief 学習済み目的変数パイプラインをムーブ構築する。
        /// @details クローンを行わずにステップの所有権を移転する。
        FittedTargetPipeline(FittedTargetPipeline&&) noexcept = default;

        /// @brief 学習済み目的変数パイプラインをムーブ代入する。
        /// @details クローンを行わずにステップの所有権を移転する。
        /// @return *this への参照。
        FittedTargetPipeline& operator=(FittedTargetPipeline&&) noexcept = default;

        /// @brief 学習済み目的変数パイプラインと所有するステップを破棄する。
        /// @details FittedTargetTransform
        /// の仮想デストラクタをオーバーライドし、ネストされたパイプラインを反復的に破棄する。
        ~FittedTargetPipeline() override;

        /// @brief 目的変数変換ステップの個数を返す。
        /// @details 0 は恒等目的変数パイプラインを示す。
        /// @return 目的変数パイプラインステップの個数。
        [[nodiscard]] std::size_t size() const noexcept { return steps_.size(); }

        /// @brief 目的変数パイプラインにステップが 1 つもない場合に true を返す。
        /// @details size() == 0 と等価。
        /// @return パイプラインが恒等変換として動作する場合は true。
        [[nodiscard]] bool empty() const noexcept { return steps_.empty(); }

        /// @brief 順方向適用順における学習済みステップへの読み取り専用ビューを返す。
        /// @details 逆変換メソッドはこのスパンを逆順に走査する。
        /// @return 学習済み目的変数ステップへの unique_ptr の読み取り専用スパン。
        [[nodiscard]] std::span<const std::unique_ptr<FittedTargetTransform>> steps() const noexcept { return steps_; }

        /// @brief 全ステップを順方向に y へインプレース適用する。
        /// @details 空の場合は FittedIdentityTarget に委譲し、それ以外はステップ 0..k-1 を順次インプレース実行する。
        /// @param[in,out] y インプレースで更新される目的変数値の可変スパン。
        /// @return 成功時は空の expected、空・非有限入力または null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> transform(std::span<double> y) const override;

        /// @brief 全ステップを順方向にメモリ確保なしで y から out へ適用する。
        /// @details ステップ 0 を transform_into(y, out) で適用し、後続のステップ 1..k-1 を out
        /// 上でインプレース実行する。
        /// @param[in] y 目的変数値の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な入力・長さ不一致・null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != y.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput y のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> transform_into(
            std::span<const double> y, std::span<double> out
        ) const override;

        /// @brief 予測平均の逆変換を逆順にインプレース適用する。
        /// @details 空の場合は FittedIdentityTarget に委譲し、それ以外はステップ k-1..0 を順次インプレース実行する。
        /// @param[in,out] mean インプレースで更新される変換済み予測平均の可変スパン。
        /// @return 成功時は空の expected、空・非有限入力または null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean(std::span<double> mean) const override;

        /// @brief 予測平均の逆変換を逆順にメモリ確保なしで mean から out へ適用する。
        /// @details 最終ステップを out へ出力し、それ以前のステップを逆順に out 上でインプレース実行する。
        /// @param[in] mean 変換済み予測平均の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な入力・長さ不一致・null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput mean が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != mean.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput mean のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_mean_into(
            std::span<const double> mean, std::span<double> out
        ) const override;

        /// @brief 予測分散の逆変換を逆順にインプレース適用する。
        /// @details ステップ k-1 から 0 に向かって全ステップの二乗導関数スケーリングを合成する。
        /// @param[in,out] var インプレースで更新される変換済み予測分散の可変スパン。
        /// @return 成功時は空の expected、空・非有限入力または null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance(std::span<double> var) const override;

        /// @brief 予測分散の逆変換を逆順にメモリ確保なしで var から out へ適用する。
        /// @details 最終ステップを out へ出力し、それ以前のステップを逆順に out 上でインプレース実行する。
        /// @param[in] var 変換済み予測分散の読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な入力・長さ不一致・null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput var が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != var.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput var のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_variance_into(
            std::span<const double> var, std::span<double> out
        ) const override;

        /// @brief 共分散の逆変換を逆順にインプレース適用する。
        /// @details ステップ k-1 から 0 に向かって共分散スケーリングをインプレースで合成する。
        /// @param[in,out] cov インプレースで更新される平坦化 m x m 共分散バッファの可変スパン。
        /// @return 成功時は空の expected、空・非有限入力または null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput cov が空の場合。
        /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_covariance(std::span<double> cov) const override;

        /// @brief 共分散の逆変換を逆順にメモリ確保なしで cov から out へ適用する。
        /// @details 最終ステップを out へ出力し、それ以前のステップを逆順に out 上でインプレース実行する。
        /// @param[in] cov 平坦化 m x m 変換済み共分散バッファの読み取り専用スパン。
        /// @param[out] out 同じ長さの事前確保済み可変出力バッファ。
        /// @return 成功時は空の expected、不正な入力・長さ不一致・null ステップ時は GprError。
        /// @retval GprErrorCode::EmptyInput cov が空の場合。
        /// @retval GprErrorCode::LengthMismatch out.size() != cov.size() の場合。
        /// @retval GprErrorCode::NonFiniteInput cov のいずれかの要素が NaN または無限大の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<void, GprError> inverse_transform_covariance_into(
            std::span<const double> cov, std::span<double> out
        ) const override;

        /// @brief この学習済み目的変数パイプラインの多態的ディープコピーを返す。
        /// @details すべての学習済み目的変数ステップを順方向にクローンする。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<FittedTargetTransform> clone() const override;

    private:
        /// @brief 平坦化実行計画のエントリ。リーフ変換またはネストされたパイプライン境界を表す。
        struct FlatStep
        {
            /// @brief 非所有のリーフ変換ポインタ（is_boundary が true の場合は未使用。それ以外で nullptr の場合は
            /// null ステップを意味する）。
            const FittedTargetTransform* step{nullptr};
            /// @brief このエントリがネストされた FittedTargetPipeline の検証境界を示す場合は true。
            bool is_boundary{false};
        };

        /// @brief steps_ から flat_steps_ を反復的に再構築する。
        void rebuild_flat_steps() noexcept;

        /// @brief transform() 時に順方向適用される学習済み目的変数変換の順序付き列。
        std::vector<std::unique_ptr<FittedTargetTransform>> steps_;
        /// @brief 順方向適用順に並んだ平坦化済みの非所有リーフステップおよびネスト検証境界。
        std::vector<FlatStep> flat_steps_;
        /// @brief メモリ確保失敗により flat_steps_ を実体化できなかった場合は false。
        bool flat_steps_ready_{true};
        friend struct PipelineAccess;
    };

    /// @brief 目的変数変換の未学習逐次合成。
    /// @details 先行ステップが生成した変換済み目的変数値上で各目的変数ステップを順次学習する。
    class TargetPipeline final : public UnfittedTargetTransform
    {
    public:
        /// @brief 空の目的変数パイプラインを構築する（ステップが追加されるまで恒等変換として動作）。
        /// @details 空の TargetPipeline を学習すると空の FittedTargetPipeline が得られる。
        TargetPipeline() noexcept = default;

        /// @brief 未学習ステップの順序付きリストから目的変数パイプラインを構築する。
        /// @details 渡された順方向適用順のステップ列の所有権を取得する。
        /// @param[in] steps 未学習目的変数変換ステップの順序付きベクタ。
        explicit TargetPipeline(std::vector<std::unique_ptr<UnfittedTargetTransform>> steps) noexcept;

        /// @brief 未学習目的変数パイプラインをディープコピーする。
        /// @details 順方向順序を保ったまま非 null の各ステップをクローンする。
        /// @param[in] other コピー元の TargetPipeline。
        TargetPipeline(const TargetPipeline& other);

        /// @brief 未学習目的変数パイプラインをディープコピー代入する。
        /// @details 自己代入を防御しつつ、所有するステップを other のステップのディープクローンで置換する。
        /// @param[in] other コピー元の TargetPipeline。
        /// @return *this への参照。
        TargetPipeline& operator=(const TargetPipeline& other);

        /// @brief 未学習目的変数パイプラインをムーブ構築する。
        /// @details クローンを行わずにステップの所有権を移転する。
        TargetPipeline(TargetPipeline&&) noexcept = default;

        /// @brief 未学習目的変数パイプラインをムーブ代入する。
        /// @details クローンを行わずにステップの所有権を移転する。
        /// @return *this への参照。
        TargetPipeline& operator=(TargetPipeline&&) noexcept = default;

        /// @brief 未学習目的変数パイプラインと所有するステップを破棄する。
        /// @details UnfittedTargetTransform
        /// の仮想デストラクタをオーバーライドし、ネストされたパイプラインを反復的に破棄する。
        ~TargetPipeline() override;

        /// @brief ステップをクローンしてこの目的変数パイプラインの末尾に追加する。
        /// @details 名前付き TargetPipeline 変数上でのチェーン呼び出しに対応する左辺値オーバーロード。
        /// @param[in] step クローンして追加する未学習目的変数変換。
        /// @return *this への参照。
        TargetPipeline& then(const UnfittedTargetTransform& step) &;

        /// @brief ステップをクローンしてこの右辺値目的変数パイプラインの末尾に追加する。
        /// @details フルーエントな構築式に対応する右辺値オーバーロード。
        /// @param[in] step クローンして追加する未学習目的変数変換。
        /// @return *this への右辺値参照。
        TargetPipeline&& then(const UnfittedTargetTransform& step) &&;

        /// @brief 所有権付きステップをこの目的変数パイプラインの末尾に追加する。
        /// @details 空スロットを格納せず、null ポインタは無視する。
        /// @param[in] step 追加する所有権付き未学習目的変数変換。
        /// @return *this への参照。
        TargetPipeline& then(std::unique_ptr<UnfittedTargetTransform> step) &;

        /// @brief 所有権付きステップをこの右辺値目的変数パイプラインの末尾に追加する。
        /// @details 空スロットを格納せず、null ポインタは無視する。
        /// @param[in] step 追加する所有権付き未学習目的変数変換。
        /// @return *this への右辺値参照。
        TargetPipeline&& then(std::unique_ptr<UnfittedTargetTransform> step) &&;

        /// @brief 目的変数変換ステップの個数を返す。
        /// @details 0 は恒等目的変数パイプラインを示す。
        /// @return 設定された目的変数パイプラインステップの個数。
        [[nodiscard]] std::size_t size() const noexcept { return steps_.size(); }

        /// @brief 目的変数パイプラインにステップが 1 つもない場合に true を返す。
        /// @details size() == 0 と等価。
        /// @return 設定されたステップが 0 個の場合は true。
        [[nodiscard]] bool empty() const noexcept { return steps_.empty(); }

        /// @brief 順方向順における未学習ステップへの読み取り専用ビューを返す。
        /// @details 順序は逐次学習および順方向適用順と一致する。
        /// @return 未学習目的変数ステップへの unique_ptr の読み取り専用スパン。
        [[nodiscard]] std::span<const std::unique_ptr<UnfittedTargetTransform>> steps() const noexcept
        {
            return steps_;
        }

        /// @brief 先行ステップの出力上で各ステップを順次学習する。
        /// @details y を可変作業バッファへコピーし、後続のステップを学習する前に各学習済みステップで
        /// 変換する。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時は FittedTargetPipeline、不正な目的変数・null ステップ・ステップ学習失敗時は GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y または中間出力のいずれかの要素が非有限の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<FittedTargetPipeline, GprError> fit_typed(std::span<const double> y) const;

        /// @brief 各ステップを順次学習し、ボックス化された学習済み目的変数パイプラインを返す。
        /// @details fit_typed に委譲し、結果を std::unique_ptr<FittedTargetTransform> にボックス化する。
        /// @param[in] y 学習用目的変数値の読み取り専用スパン。
        /// @return 成功時はボックス化された FittedTargetPipeline、不正な目的変数・null ステップ・ステップ学習失敗時は
        /// GprError。
        /// @retval GprErrorCode::EmptyInput y が空の場合。
        /// @retval GprErrorCode::NonFiniteInput y または中間出力のいずれかの要素が非有限の場合。
        /// @retval GprErrorCode::InvalidConfig いずれかのパイプラインステップポインタが null の場合。
        [[nodiscard]] std::expected<std::unique_ptr<FittedTargetTransform>, GprError> fit(
            std::span<const double> y
        ) const override;

        /// @brief この未学習目的変数パイプラインの多態的ディープコピーを返す。
        /// @details すべての未学習目的変数ステップを順方向にクローンする。
        /// @return *this のディープコピーを所有する unique_ptr。
        [[nodiscard]] std::unique_ptr<UnfittedTargetTransform> clone() const override;

    private:
        /// @brief fit() 時に段階的に学習される未学習目的変数変換の順序付き列。
        std::vector<std::unique_ptr<UnfittedTargetTransform>> steps_;
        friend struct PipelineAccess;
    };

}  // namespace cxxgpr::transform
