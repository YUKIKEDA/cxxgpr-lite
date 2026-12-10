// SPDX-License-Identifier: Apache-2.0
// ハウツー: 10 種類の組込みカーネル葉をそれぞれ生成し、手計算の式と値を照合する。
#include <cxxgpr/kernel/kernel.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace
{

    // std::expected を取り出し、エラー時はライブラリのエラーメッセージを出して終了する。
    template <typename T> T unwrap(std::expected<T, cxxgpr::GprError> result)
    {
        if (!result)
        {
            std::cerr << "error: " << result.error().message() << '\n';
            std::exit(1);
        }
        return std::move(*result);
    }

    // 戻り値のない操作が失敗した場合、ライブラリのエラーメッセージを出して終了する。
    void check(const std::expected<void, cxxgpr::GprError>& result)
    {
        if (!result)
        {
            std::cerr << "error: " << result.error().message() << '\n';
            std::exit(1);
        }
    }

    // 2 次元の 2 点（列優先、2 行 2 列）:
    //   p0 = (0.5, 1.0), p1 = (1.5, 3.0) なので p1 - p0 = (1, 2)、|p1 - p0|^2 = 5。
    constexpr std::array<double, 4> k_points{0.5, 1.5, 1.0, 3.0};

    struct Pair
    {
        double diagonal;  // k(p0, p0)
        double off_diag;  // k(p0, p1)
    };

    // [evaluate-pair]
    // 上記の 2 点に対して 1 つの葉を評価し、k(p0, p0) と k(p0, p1) を返す。
    Pair evaluate_pair(const cxxgpr::KernelLeaf& leaf)
    {
        const cxxgpr::KernelSpec spec(leaf);
        const auto compiled = spec.compile<double>();
        std::array<double, 3> gram{};
        std::array<double, 3> scratch{};
        const cxxgpr::MatrixRef<double> x(k_points.data(), 2, 2);
        const cxxgpr::RfpMut<double> out(gram.data(), 2);
        const cxxgpr::RfpMut<double> work(scratch.data(), 2);
        check(compiled.apply_points(x, out, work));
        return {out(0, 0), out(1, 0)};  // RFP 下三角の要素 (0, 0) と (1, 0)
    }
    // [end]

    bool all_ok = true;

    void report(const std::string& name, const Pair& got, double expected_diag, double expected_off)
    {
        const bool ok = std::abs(got.diagonal - expected_diag) < 1e-12 && std::abs(got.off_diag - expected_off) < 1e-12;
        all_ok = all_ok && ok;
        std::cout << std::left << std::setw(28) << name << std::right << std::setw(12) << got.diagonal
                  << std::setw(12) << got.off_diag << std::setw(12) << expected_off << (ok ? "   ok" : "   MISMATCH")
                  << '\n';
    }

}  // namespace

int main()
{
    using namespace cxxgpr;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << std::left << std::setw(28) << "kernel" << std::right << std::setw(12) << "k(p0,p0)" << std::setw(12)
              << "k(p0,p1)" << std::setw(12) << "expected" << '\n';

    const double r2 = 5.0;  // 2 点間の二乗距離
    const double r = std::sqrt(r2);

    // [create-leaves]
    const auto rbf = unwrap(RbfKernel::create(1.5));
    const auto rbf_ard = unwrap(RbfArdKernel::create(std::array<double, 2>{1.0, 2.0}));
    const auto m12 = unwrap(MaternKernel::create(1.5, MaternNu::OneHalf));
    const auto m32 = unwrap(MaternKernel::create(1.5, MaternNu::ThreeHalves));
    const auto m52 = unwrap(MaternKernel::create(1.5, MaternNu::FiveHalves));
    const auto m52_ard = unwrap(MaternArdKernel::create(std::array<double, 2>{1.0, 2.0}, MaternNu::FiveHalves));
    const auto periodic = unwrap(PeriodicKernel::create(0.8, 3.0));
    const auto rq = unwrap(RationalQuadraticKernel::create(1.5, 2.0));
    const auto rq_ard = unwrap(RationalQuadraticArdKernel::create(std::array<double, 2>{1.0, 2.0}, 2.0));
    const auto constant = unwrap(ConstantKernel::create(2.0));
    const auto linear = unwrap(LinearKernel::create(0.5));
    const auto white = unwrap(WhiteKernel::create(0.1));
    // [end]

    // 二乗指数（RBF）: exp(-r^2 / (2 l^2))。
    report("RbfKernel", evaluate_pair(rbf), 1.0, std::exp(-r2 / (2.0 * 1.5 * 1.5)));

    // ARD: スケール済み二乗距離 s = (1/1)^2 + (2/2)^2 = 2 なので exp(-s / 2) = exp(-1)。
    report("RbfArdKernel", evaluate_pair(rbf_ard), 1.0, std::exp(-1.0));

    // l = 1.5 の Matern 族。
    report("MaternKernel (1/2)", evaluate_pair(m12), 1.0, std::exp(-r / 1.5));
    const double u3 = std::sqrt(3.0) * r / 1.5;
    report("MaternKernel (3/2)", evaluate_pair(m32), 1.0, (1.0 + u3) * std::exp(-u3));
    const double u5 = std::sqrt(5.0) * r / 1.5;
    report("MaternKernel (5/2)", evaluate_pair(m52), 1.0, (1.0 + u5 + u5 * u5 / 3.0) * std::exp(-u5));

    // ARD Matern-5/2: スケール済み距離 sqrt(s) = sqrt(2)。
    const double ua = std::sqrt(5.0) * std::sqrt(2.0);
    report("MaternArdKernel (5/2)", evaluate_pair(m52_ard), 1.0, (1.0 + ua + ua * ua / 3.0) * std::exp(-ua));

    // 周期カーネル: exp(-2 sin^2(pi r / p) / l^2)。
    const double s = std::sin(std::numbers::pi * r / 3.0);
    report("PeriodicKernel", evaluate_pair(periodic), 1.0, std::exp(-2.0 * s * s / (0.8 * 0.8)));

    // 有理二次カーネル: (1 + r^2 / (2 alpha l^2))^(-alpha)。
    report("RationalQuadraticKernel", evaluate_pair(rq), 1.0, std::pow(1.0 + r2 / (2.0 * 2.0 * 1.5 * 1.5), -2.0));
    report("RationalQuadraticArdKernel", evaluate_pair(rq_ard), 1.0, std::pow(1.0 + 2.0 / (2.0 * 2.0), -2.0));

    // 定数カーネル: 至る所 k = c。線形カーネル: k = v * (p0 . p1)（p0 . p1 = 0.75 + 3 = 3.75、p0 . p0 = 1.25）。
    report("ConstantKernel", evaluate_pair(constant), 2.0, 2.0);
    report("LinearKernel", evaluate_pair(linear), 0.5 * 1.25, 0.5 * 3.75);

    // 白色ノイズ: 学習グラム行列の対角線上に分散が乗り、異なる点間では 0。
    report("WhiteKernel", evaluate_pair(white), 0.1, 0.0);

    // パラメータは対数空間に格納され、get_params() で読み戻す。
    std::array<double, 2> theta{};
    check(periodic.get_params(theta));
    std::cout << "\nPeriodicKernel log-parameters: [" << theta[0] << ", " << theta[1] << "]  (log 0.8, log 3.0)\n";
    all_ok = all_ok && std::abs(theta[0] - std::log(0.8)) < 1e-15 && std::abs(theta[1] - std::log(3.0)) < 1e-15;

    // すべての葉は開区間境界を公開しており、既定値は (1e-5, 1e5) である。
    std::array<Interval, 2> bounds{Interval::default_positive(), Interval::default_positive()};
    check(periodic.bounds_into(bounds));
    std::cout << "default bounds of the period: (" << bounds[1].lo() << ", " << bounds[1].hi() << ")\n";

    // 区間外の値は InvalidInterval で拒否される。
    const auto bad = RbfKernel::create(1e6);
    std::cout << "RbfKernel::create(1e6) -> " << (bad ? "ok" : std::string(bad.error().message())) << '\n';
    all_ok = all_ok && !bad && bad.error().code() == GprErrorCode::InvalidInterval;

    // [custom-bounds]
    // 既定より狭い境界を設定すると、最適化器が退化した長さスケールに陥るのを防げる。
    const Interval narrow = unwrap(Interval::create(0.1, 10.0));
    const auto bounded = unwrap(RbfKernel::create(1.0, narrow));
    const auto too_small = RbfKernel::create(0.05, narrow);  // 0.05 は (0.1, 10) の範囲外
    // [end]
    std::cout << "bounded lengthscale in (" << bounded.interval().lo() << ", " << bounded.interval().hi()
              << "); create(0.05, narrow) -> " << (too_small ? "ok" : std::string(too_small.error().message())) << '\n';
    all_ok = all_ok && !too_small && too_small.error().code() == GprErrorCode::InvalidInterval;

    // 葉は対数空間で更新でき、拒否された更新は何も変更しない。
    auto mutable_rbf = bounded;
    const std::array<double, 1> good{std::log(2.5)};
    const std::array<double, 1> bad_value{std::log(50.0)};
    check(mutable_rbf.set_params(good));
    const auto refused = mutable_rbf.set_params(bad_value);
    std::cout << "after set_params: lengthscale = " << mutable_rbf.lengthscale() << ", second update "
              << (refused ? "accepted" : "refused") << ", lengthscale still " << mutable_rbf.lengthscale() << '\n';
    all_ok = all_ok && std::abs(mutable_rbf.lengthscale() - 2.5) < 1e-12 && !refused;
    all_ok = all_ok && mutable_rbf != bounded && bounded == unwrap(RbfKernel::create(1.0, narrow));

    return all_ok ? 0 : 1;
}
