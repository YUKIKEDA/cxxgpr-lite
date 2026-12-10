// SPDX-License-Identifier: Apache-2.0
/// @file main.cpp
/// @brief FMA、Neumaier 加算、コレスキー LLT、libm、PRNG を検証するスタンドアロン IEEE-754 数値カナリア。
/// @details 算術演算、線形代数、初等関数、SplitMix64 演算にわたる 16 進浮動小数点（`%a`）プローブ結果を出力し、
/// プラットフォーム間のベースラインで数値ドリフトを検出できるようにする。

#include "cxxgpr/core/build_info.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{

    /// @brief 名前付き IEEE-754 プローブ値を正確な C++ 16 進浮動小数点表記で出力する。
    /// @param[in] name プローブ識別キー。
    /// @param[in] value `std::format("{:a}")` で整形されるスカラー浮動小数点結果。
    void emit(std::string_view name, double value)
    {
        std::cout << std::format("{} {:a}\n", name, value);
    }

    /// @brief 積和演算の無誤差変換 `fma(a, b, -(a * b))` をプローブする。
    /// @details 非自明な binary64 積の正確な丸め残差を取得し、
    /// ハードウェア／ソフトウェアの IEEE-754 FMA 動作を検証する。
    void two_product()
    {
        constexpr double a = 1.0 + 0x1.0p-27;
        constexpr double b = 1.0 + 0x1.0p-26;
        // FMA が中間丸めなしで実行される場合、正確な積の残差は 2^(-53) に一致する必要がある。
        const double product = a * b;
        const double err_fma = std::fma(a, b, -product);
        emit("two_product.product", product);
        emit("two_product.err_fma", err_fma);
    }

    /// @brief 極端なダイナミックレンジの桁落ちに対する Neumaier 補償加算をプローブする。
    /// @details +1e16、-1e16、1e-16 にまたがる項を累積し、補償丸めによって
    /// 絶対値の小さい被加数が保持されることを確認する。
    void neumaier_sums()
    {
        constexpr std::array<double, 8> terms = {1e16, 1.0, 0.5, -1e16, 0.25, -1e-16, 0.125, 1e-16};
        double sum = 0.0;
        double comp = 0.0;
        // |sum| と |x| が大きく異なる場合でも、下位ビットの丸め誤差を別途追跡する。
        for (const double x : terms)
        {
            const double t = sum + x;
            if (std::abs(sum) >= std::abs(x))
            {
                comp += (sum - t) + x;
            }
            else
            {
                comp += (x - t) + sum;
            }
            sum = t;
        }
        emit("neumaier.sum", sum + comp);
    }

    /// @brief 4x4 RBF 行列に対する下三角コレスキー分解、対数行列式、連立一次方程式の求解をプローブする。
    /// @details 対角ジッタ 1e-6 を持つ等方性 RBF グラム行列を構成して下三角コレスキー分解を計算し、
    /// half_log_det、alpha(0)、alpha の二乗ノルムを 16 進浮動小数点カナリアダイジェストとして出力する。
    void exact_gpr_cholesky()
    {
        constexpr std::size_t n = 4U;
        const std::array<double, n> xs = {-1.5, -0.4, 0.7, 1.8};
        const std::array<double, n> y = {0.9, -0.3, 0.6, -1.1};

        std::array<std::array<double, n>, n> l{};
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                const double diff = xs[i] - xs[j];
                double sum = std::exp(-0.5 * diff * diff) + (i == j ? 1e-6 : 0.0);
                for (std::size_t k = 0; k < j; ++k)
                {
                    sum -= l[i][k] * l[j][k];
                }
                if (i == j)
                {
                    if (!(sum > 0.0))
                    {
                        throw std::runtime_error("Cholesky decomposition failed in numeric canary");
                    }
                    l[i][j] = std::sqrt(sum);
                }
                else
                {
                    l[i][j] = sum / l[j][j];
                }
            }
        }

        double half_log_det = 0.0;
        std::array<double, n> z{};
        for (std::size_t i = 0; i < n; ++i)
        {
            half_log_det += std::log(l[i][i]);
            double sum = y[i];
            for (std::size_t k = 0; k < i; ++k)
            {
                sum -= l[i][k] * z[k];
            }
            z[i] = sum / l[i][i];
        }
        std::array<double, n> alpha{};
        double alpha_norm2 = 0.0;
        for (std::size_t i = n; i-- > 0;)
        {
            double sum = z[i];
            for (std::size_t k = i + 1U; k < n; ++k)
            {
                sum -= l[k][i] * alpha[k];
            }
            alpha[i] = sum / l[i][i];
            alpha_norm2 += alpha[i] * alpha[i];
        }

        emit("cholesky_llt.half_log_det", half_log_det);
        emit("cholesky_llt.alpha0", alpha[0]);
        emit("cholesky_llt.alpha_norm2", alpha_norm2);
    }

    /// @brief 固定の binary64 入力に対する標準 libm 初等関数をプローブする。
    /// @details sin、cos、exp、log、pow、sqrt、erfc の結果を正確な 16 進浮動小数点形式で出力する。
    void math_library()
    {
        // カーネル、境界、MLL で使用される標準的な初等関数プリミティブを評価する。
        emit("libm.sin", std::sin(1.2345678901234567));
        emit("libm.cos", std::cos(1.2345678901234567));
        emit("libm.exp", std::exp(-0.75));
        emit("libm.log", std::log(2.5));
        emit("libm.pow", std::pow(1.3, 4.2));
        emit("libm.sqrt", std::sqrt(5.0));
        emit("libm.erfc", std::erfc(1.5));
    }

    /// @brief 決定論的 SplitMix64 ビット混合、[0, 1) 変換、および std::bit_cast をプローブする。
    /// @details 64 ビット符号なし混合シフト、上位 53 ビットの double 変換、および
    /// std::bit_cast による `1.0 + 2^(-52)` の正確な IEEE-754 表現を検証する。
    void prng_step()
    {
        // 黄金比の状態シードから SplitMix64 混合ステップを 1 回実行し、[0, 1) に射影する。
        std::uint64_t state = 0x9e3779b97f4a7c15ULL;
        state ^= state >> 30U;
        state *= 0xbf58476d1ce4e5b9ULL;
        state ^= state >> 27U;
        state *= 0x94d049bb133111ebULL;
        state ^= state >> 31U;
        const std::uint64_t upper53 = state >> 11U;
        const double u01 = static_cast<double>(upper53) * 0x1.0p-53;
        emit("prng.splitmix_u01", u01);
        emit("prng.bitcast_check", std::bit_cast<double>(UINT64_C(0x3ff0000000000001)));
    }

    /// @brief すべての数値カナリアプローブを実行し、プラットフォームのビルドメタデータを出力する。
    /// @details platform_key と uncommitted_changes の状態に続いて算術演算、LLT、
    /// libm、PRNG プローブを出力し、標準例外を捕捉して失敗を適切に報告する。
    /// @return 成功時は 0、例外送出時は 1。
    int run()
    {
        try
        {
            // 16 進浮動小数点プローブ結果を出力する前に、環境来歴ヘッダを出力する。
            const auto info = cxxgpr::build_info();
            std::cout << "platform " << info.platform_key << '\n';
            std::cout << "uncommitted_changes " << (info.uncommitted_changes ? "true" : "false") << '\n';
            two_product();
            neumaier_sums();
            exact_gpr_cholesky();
            math_library();
            prng_step();
            return 0;
        }
        catch (const std::exception& error)
        {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }

}  // namespace

/// @brief スタンドアロン数値カナリアプローブスイートを呼び出すプログラムエントリポイント。
/// @details 非標準例外でも安全に終了できるよう、run() を全例外捕捉ガードでラップする。
/// @return 成功時は終了コード 0、エラー時は 1。
int main()
{
    try
    {
        // すべてのプローブ実行と標準例外のログ出力を run() に委譲する。
        return run();
    }
    catch (...)
    {
        return 1;
    }
}
