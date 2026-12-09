# Changelog

## 0.1.0-lite (Initial Subset Cut)

Derived from `YUKIKEDA/cxxgpr` (`e8f2af1`) with the following focused subset changes:

- **Optimizers**: Retained `Fixed`, `NelderMead`, and `FastSimulatedAnnealing`. Removed `Lbfgs`, `TrustRegion`, `Differentiable`, `TwiceDifferentiable`, `EvalCache`, and all analytical gradient/Hessian computation paths.
- **Linear Algebra**: Standardized on Intel oneMKL (`dpftrf`/`spftrf`, `dtfsm`/`stfsm`, `dpftri`/`spftri`, `syrk`, `gemm`) with RFP-only storage. Removed BuiltIn SIMD microkernels, OpenBLAS, Eigen Cholesky/BLAS fallbacks, and dense square Gram/Cholesky modules.
- **Precision**: Standardized on `MixedPrecision<ReevaluateKernel>` with automatic double-precision RFP fallback. Removed `DoublePrecision`, `SinglePrecision`, and `MixedPrecision<PromoteStorage>`.
- **Kernels & Exponential**: Standardized on `FastApprox` exponential evaluation and built-in kernels (coordinate and supplied-distance). Removed `KernelExp::Accurate` and `CustomKernel`.
- **Distance Store**: Retained owned packed lower-triangular `CheckedDistanceStore`; removed zero-copy borrowed views.
- **Inference**: Retained posterior mean, diagonal variance (`Observation` / `Latent`), and closed-form LOO-CV. Removed `predict_covariance` and `sample`.
- **Jitter**: Removed `JitterPolicy`, `JitterSchedule`, and adaptive jitter retry loops.
- **Verification**: All 32 CTest suites updated and passing with `-Wall -Wextra -Wpedantic -Werror` under Clang 22 (C++23) + Intel oneMKL 2026.2.0.
