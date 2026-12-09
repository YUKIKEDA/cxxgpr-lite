// SPDX-License-Identifier: Apache-2.0
// How-to: compose kernels with + and *, inspect the parameter vector, evaluate RFP Gram matrices,
// and hand the kernel to Gpr. Every printed value is checked against a formula written out by hand.
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/transform/target.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace
{

    template <typename T> T unwrap(std::expected<T, cxxgpr::GprError> result)
    {
        if (!result)
        {
            std::cerr << "error: " << result.error().message() << '\n';
            std::exit(1);
        }
        return std::move(*result);
    }

    void check(const std::expected<void, cxxgpr::GprError>& result)
    {
        if (!result)
        {
            std::cerr << "error: " << result.error().message() << '\n';
            std::exit(1);
        }
    }

    bool all_ok = true;

    void expect(bool condition, std::string_view what)
    {
        all_ok = all_ok && condition;
        if (!condition)
        {
            std::cout << "CHECK FAILED: " << what << '\n';
        }
    }

    std::string_view to_string(cxxgpr::CoordMode mode)
    {
        switch (mode)
        {
        case cxxgpr::CoordMode::Dist:
            return "Dist";
        case cxxgpr::CoordMode::Points:
            return "Points";
        case cxxgpr::CoordMode::Either:
            return "Either";
        case cxxgpr::CoordMode::Mixed:
            return "Mixed";
        }
        return "?";
    }

}  // namespace

int main()
{
    using namespace cxxgpr;

    // [compose]
    // k(x, x') = 2.0 * RBF(l = 1.5) + 0.1 * delta(x, x')
    const auto signal = unwrap(ConstantKernel::create(2.0));
    const auto rbf = unwrap(RbfKernel::create(1.5));
    const auto white = unwrap(WhiteKernel::create(0.1));
    KernelSpec spec = KernelSpec(signal) * KernelSpec(rbf) + KernelSpec(white);
    // [end]

    // The same tree through the named factories: sum(product(signal, rbf), white).
    const KernelSpec same = KernelSpec::sum(KernelSpec::product(KernelSpec(signal), KernelSpec(rbf)), KernelSpec(white));
    std::array<double, 3> theta{};
    std::array<double, 3> theta_same{};
    check(spec.get_params(theta));
    check(same.get_params(theta_same));
    expect(theta == theta_same, "operators and factories build the same tree");

    // [parameters]
    std::cout << "num_params = " << spec.num_params() << '\n';
    std::cout << "log-parameters = [" << theta[0] << ", " << theta[1] << ", " << theta[2] << "]\n";
    for (const ParameterBinding& b : spec.parameter_bindings())
    {
        std::cout << "  parameter " << b.index << " -> leaf " << b.leaf_id << ", local slot " << b.local_index << '\n';
    }
    std::array<Interval, 3> bounds{Interval::default_positive(), Interval::default_positive(),
                                   Interval::default_positive()};
    check(spec.bounds_into(bounds));
    std::cout << "coord_mode = " << to_string(spec.coord_mode()) << '\n';
    // [end]
    expect(spec.num_params() == 3, "three parameters");
    expect(std::abs(theta[0] - std::log(2.0)) < 1e-15 && std::abs(theta[1] - std::log(1.5)) < 1e-15 &&
               std::abs(theta[2] - std::log(0.1)) < 1e-15,
           "parameters are stored as logarithms in depth-first order");
    expect(spec.coord_mode() == CoordMode::Dist, "constant * rbf + white needs only distances");

    // set_params is atomic: log(0.1) -> 100 pushes the white variance to e^100, far outside (1e-5, 1e5).
    const std::array<double, 3> bad{std::log(3.0), std::log(1.5), 100.0};
    const auto rejected = spec.set_params(bad);
    std::array<double, 3> after{};
    check(spec.get_params(after));
    std::cout << "set_params(bad) -> " << (rejected ? "ok" : std::string(rejected.error().message())) << '\n';
    expect(!rejected && rejected.error().code() == GprErrorCode::InvalidInterval && after == theta,
           "failed set_params leaves every leaf unchanged");

    // Compile for double precision and look at the execution-layer properties.
    // [compile]
    CompiledKernel<double> kernel = spec.compile<double>();
    std::cout << "leaves = " << kernel.num_leaves() << ", nested_depth = " << kernel.nested_depth()
              << ", reads_distances = " << std::boolalpha << kernel.reads_distances()
              << ", needs_ard_sq_diff = " << kernel.needs_ard_sq_diff() << '\n';
    // [end]
    expect(kernel.num_leaves() == 3 && kernel.reads_distances() && !kernel.needs_ard_sq_diff(), "compiled properties");

    // Three one-dimensional training points and their pairwise squared distances.
    const std::array<double, 3> x_data{0.0, 1.0, 2.0};
    const std::array<double, 9> d2_data{0, 1, 4, 1, 0, 1, 4, 1, 0};
    const MatrixRef<double> x(x_data.data(), 3, 1);
    const MatrixRef<double> d2(d2_data.data(), 3, 3);

    // [gram]
    std::vector<double> gram_rfp(rfp_size(3), 0.0);
    std::vector<double> scratch_rfp(rfp_size(3), 0.0);
    const RfpMut<double> gram_mut(gram_rfp.data(), 3);
    const RfpMut<double> scratch_mut(scratch_rfp.data(), 3);
    check(kernel.apply(d2, gram_mut, scratch_mut));
    // The same matrix from coordinates instead of precomputed distances.
    std::vector<double> gram_pts_rfp(rfp_size(3), 0.0);
    check(kernel.apply_points(x, RfpMut<double>(gram_pts_rfp.data(), 3), scratch_mut));
    std::cout << "K(0,0) = " << gram_mut.as_ref()(0, 0) << "  K(1,0) = " << gram_mut.as_ref()(1, 0)
              << "  K(2,0) = " << gram_mut.as_ref()(2, 0) << '\n';
    // [end]
    const double k10 = 2.0 * std::exp(-1.0 / (2.0 * 1.5 * 1.5));
    const double k20 = 2.0 * std::exp(-4.0 / (2.0 * 1.5 * 1.5));
    expect(std::abs(gram_mut.as_ref()(0, 0) - 2.1) < 1e-6, "diagonal = 2.0 + 0.1");
    expect(std::abs(gram_mut.as_ref()(1, 0) - k10) < 1e-5 && std::abs(gram_mut.as_ref()(2, 0) - k20) < 1e-5,
           "off-diagonal = 2 exp(-d2 / 2l^2)");
    expect(gram_rfp == gram_pts_rfp, "distance and coordinate paths agree");

    // Cross-covariance with two query points: white noise contributes nothing between distinct point sets.
    const std::array<double, 2> q_data{0.5, 1.5};
    std::array<double, 6> cross{};
    std::array<double, 6> cross_scratch{};
    check(kernel.apply_cross_points(MatrixRef<double>(q_data.data(), 2, 1), x, MatrixMut<double>(cross.data(), 2, 3),
                                    MatrixMut<double>(cross_scratch.data(), 2, 3)));
    // Column-major 2 x 3: cross(i, j) = cross[i + 2 j]; entry (0, 0) is k(0.5, 0).
    expect(std::abs(cross[0] - 2.0 * std::exp(-0.25 / 4.5)) < 1e-5, "cross-covariance k(0.5, 0)");
    expect(std::abs(cross[1] - 2.0 * std::exp(-2.25 / 4.5)) < 1e-5, "cross-covariance k(1.5, 0)");

    // Prior variance at the training points: signal + noise.
    std::array<double, 3> diag{};
    check(kernel.fill_diag(x, diag));
    expect(diag[0] == diag[1] && std::abs(diag[0] - 2.1) < 1e-14, "fill_diag");

    // A tree that needs coordinates: an ARD leaf makes the kernel Points-only, so apply() with distances fails.
    const auto ard = unwrap(RbfArdKernel::create(std::array<double, 3>{1.0, 2.0, 3.0}));
    const KernelSpec ard_spec(ard);
    const auto ard_kernel = ard_spec.compile<double>();
    const auto no_dist = ard_kernel.apply(d2, gram_mut, scratch_mut);
    std::cout << "ARD kernel coord_mode = " << to_string(ard_kernel.coord_mode())
              << ", apply(distances) -> " << (no_dist ? "ok" : std::string(no_dist.error().message())) << '\n';
    expect(!no_dist && no_dist.error().code() == GprErrorCode::UnsupportedKernelOperation, "ARD needs coordinates");
    // x has one column, the ARD leaf three lengthscales.
    const auto wrong_dims = ard_kernel.apply_points(x, gram_mut, scratch_mut);
    expect(!wrong_dims && wrong_dims.error().code() == GprErrorCode::DimensionMismatch, "ARD dimension check");

    // Single precision: the same tree compiled for float agrees closely.
    const auto kernel_f = spec.compile<float>();
    const std::array<float, 3> xf_data{0.0F, 1.0F, 2.0F};
    std::vector<float> gram_f(rfp_size(3), 0.0F);
    std::vector<float> scratch_f(rfp_size(3), 0.0F);
    const RfpMut<float> gram_f_mut(gram_f.data(), 3);
    check(kernel_f.apply_points(MatrixRef<float>(xf_data.data(), 3, 1), gram_f_mut,
                                RfpMut<float>(scratch_f.data(), 3)));
    expect(std::abs(static_cast<double>(gram_f_mut.as_ref()(1, 0)) - k10) < 1e-4, "float kernel");

    // [leaf-level]
    // Inspect which leaf owns each parameter and recombine RFP leaf matrices.
    const std::size_t owner = unwrap(kernel.leaf_index_for_param(2));
    std::cout << "parameter 2 belongs to leaf " << owner << '\n';
    // [end]
    expect(owner == 2, "leaf_index_for_param identifies the white-noise leaf");

    // [fit]
    // Hand the composite to a trainer: Gpr adds its own observation noise, so the white leaf is left out here.
    const KernelSpec model_kernel = KernelSpec(unwrap(ConstantKernel::create(1.0))) *
                                    KernelSpec(unwrap(RbfKernel::create(1.0)));
    std::vector<double> x_train;
    std::vector<double> y_train;
    for (int i = 0; i < 12; ++i)
    {
        x_train.push_back(0.5 * i);
        y_train.push_back(std::sin(0.5 * i));
    }
    const auto likelihood = unwrap(GaussianLikelihood::create(1e-3).and_then(
        [](const GaussianLikelihood& lik) { return lik.with_bounds(Interval::positive(1e-4, 1.0).value()); }
    ));
    auto trainer = Gpr<optimizer::NelderMead>(model_kernel)
                       .with_target_transform(transform::StandardizeTarget{})
                       .with_likelihood(likelihood);
    auto fitted = unwrap(trainer.fit(x_train, 12, 1, y_train));
    const std::array<double, 2> x_query{1.25, 3.75};
    const auto prediction = unwrap(fitted.predict(x_query, 2, 1));
    std::cout << "predict(1.25) = " << prediction.mean[0] << " (sin = " << std::sin(1.25) << ")\n";
    std::cout << "predict(3.75) = " << prediction.mean[1] << " (sin = " << std::sin(3.75) << ")\n";
    // [end]
    expect(std::abs(prediction.mean[0] - std::sin(1.25)) < 0.05 && std::abs(prediction.mean[1] - std::sin(3.75)) < 0.05,
           "the fitted model reproduces sin(x) between training points");

    return all_ok ? 0 : 1;
}
