# cxxgpr-lite

日本語版 README: [README.ja.md](README.ja.md)

`cxxgpr-lite` is a focused, maintainable C++23 Exact Gaussian Process Regression subset derived from [YUKIKEDA/cxxgpr](https://github.com/YUKIKEDA/cxxgpr) (`e8f2af1`). It preserves the full core modeling, supplied-distance GPR, input/target transforms, and JSON + Safetensors persistence workflow while removing unused backends, derivative paths, and legacy storage layouts.

## Scope & Pruned Architecture

| Area | Kept in `cxxgpr-lite` | Removed from upstream `cxxgpr` |
| --- | --- | --- |
| **Optimizers** | `Fixed`, `NelderMead`, `FastSimulatedAnnealing` (derivative-free) | `Lbfgs`, `TrustRegion`, `Differentiable`, `TwiceDifferentiable`, `EvalCache`, analytical `grad`/`hess` |
| **Linear Algebra** | Intel oneMKL (`dpftrf`/`spftrf`, `dtfsm`/`stfsm`, `dpftri`/`spftri`, `syrk`, `gemm`) | BuiltIn SIMD microkernels, OpenBLAS, Eigen Cholesky/BLAS fallbacks |
| **Precision** | fixed mixed precision (`float` Cholesky + `double` refinement) (float RFP Cholesky + double kernel re-evaluation/refinement/prediction + double RFP fallback) | `DoublePrecision`, `SinglePrecision`, `MixedPrecision<PromoteStorage>` |
| **Matrix Layout** | Rectangular Full Packed (RFP) lower triangular | Dense square Gram/Cholesky (`dense.*`, `cholesky.*`) |
| **Exponential Math** | `FastApprox` (fast SIMD/vectorized exp) | `KernelExp::Accurate`, `KernelExp` runtime enum |
| **Distance Store** | Owned packed lower-triangular (`CheckedDistanceStore`) | Zero-copy borrowed distance views |
| **Prediction** | Mean + diagonal variance (`Observation` / `Latent`) + closed-form LOO-CV | Full posterior covariance (`predict_covariance`), posterior sampling (`sample`) |
| **Kernels** | All built-in isotropic, ARD, periodic, linear, RQ, constant, white, and supplied-distance kernels + `+`/`*` composition | `CustomKernel`, `CustomKernelFactory` |
| **Jitter** | Direct Cholesky factorization + automatic double RFP fallback | `JitterPolicy`, `JitterSchedule`, adaptive jitter retry loops |
| **Platforms** | Windows MSVC + Intel oneMKL (primary), Linux Clang + Intel oneMKL (CI/verification) | Non-MKL cross-platform BLAS/ABI branches |

### Code Size Comparison (`scc`)

| Scope | Upstream `cxxgpr` | `cxxgpr-lite` | Reduction |
| --- | --- | --- | --- |
| Library (`include/` + `src/`) | 110 files, 67,828 SLOC | 93 files, 38,433 SLOC | **-43.3%** (-29,395 SLOC) |
| Tests (`tests/`) | 43 files, 24,610 SLOC | 39 files, 7,035 SLOC | **-71.4%** (-17,575 SLOC) |

## Prerequisites

- **Compiler**: C++23 compiler (MSVC 2022+ on Windows, or Clang 18+ with `libc++` on Linux)
- **CMake**: 3.25+ and Ninja
- **Intel oneMKL**: Required (`find_package(MKL CONFIG REQUIRED)`)
- **Dependencies**: Eigen3 (headers), `nlohmann_json` (>= 3.12), OpenMP, GoogleTest (for tests)

## Build & Test

### Windows (MSVC + vcpkg + Intel oneMKL)

Run from a **x64 Native Tools Command Prompt for VS** with `VCPKG_ROOT` set (vcpkg installs `intel-mkl`, `eigen3`, and `nlohmann-json` automatically from `vcpkg.json`; a standalone Intel oneAPI installation via `MKLROOT` is also supported as a fallback):

```powershell
cmake --preset windows-msvc
cmake --build --preset windows-release
ctest --preset windows-release
```

### Linux (Clang + Intel oneMKL)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCXXGPR_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Quickstart

```cpp
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/persist/persist.hpp"

#include <vector>

int main() {
    const std::vector<double> x{0.0, 0.5, 1.0, 1.5, 2.0};
    const std::vector<double> y{0.0, 0.48, 0.84, 1.00, 0.91};
    const cxxgpr::MatrixRef<double> x_ref(x.data(), x.size(), 1U, x.size());

    const auto kernel = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
        * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());

    auto fitted = cxxgpr::Gpr(kernel)
        .with_optimizer(cxxgpr::optimizer::NelderMead{}.with_restarts(2U, 42ULL).with_max_iterations(200U))
        .with_input_transform(cxxgpr::transform::StandardizeInput{})
        .with_target_transform(cxxgpr::transform::StandardizeTarget{})
        .with_noise_variance(0.05).value()
        .fit(x_ref, y).value();

    const std::vector<double> xq{0.25, 1.25};
    auto pred = fitted.predict(cxxgpr::MatrixRef<double>(xq.data(), xq.size(), 1U, xq.size())).value();
    auto loo  = fitted.loo_predict().value();

    (void)cxxgpr::persist::save(fitted, "model_checkpoint");
    auto loaded = cxxgpr::persist::LoadedGpr::load("model_checkpoint").value();
}
```

## Documentation

- [Sphinx Documentation (English)](docs/en/index.md)
- [Sphinx Documentation (Japanese)](docs/ja/index.md)
- [Runnable Examples](docs/examples/)
- [Changelog](CHANGELOG.md)

## License

Apache-2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
