# cxxgpr-lite design specification (Exact GPR)

This specification is the canonical source of the requirements (`REQ-01` to `REQ-12`) and design decisions (`DES-01` to `DES-21`) for the **Exact GPR** model implemented by the C++23 static library `cxxgpr` (`cxxgpr-lite` streamlined subset). The details of the persistence format are defined in [docs/internal/persist-format.md](persist-format.md), and the dependency boundaries between modules in [docs/internal/architecture.md](architecture.md).

---

## 1. Product requirements (REQ-01 to REQ-12)

| ID | Title | Requirement |
|---|---|---|
| REQ-01 | Exact GPR scope | Provide `Gpr` / `FittedGpr`, the supplied-distance models `DistanceGpr` / `FittedDistanceGpr` (DES-21, [ADR 0003](adr/0003-supplied-distance-models.md)), all 10 built-in kernel leaves, `+`/`*` composition, supplied squared distances `DistanceKernel`, preprocessing transforms, fixed mixed-precision (`float` RFP Cholesky + `double` kernel-reevaluating iterative refinement with automatic `double` RFP fallback), fast inline SIMD `exp`, the 3 derivative-free optimizers (`Fixed`, `NelderMead`, `FastSimulatedAnnealing`), and `persist`. `Sgpr`/`Svgp`/`OnlineGpr` and inducing-point coordinate derivatives are out of scope |
| REQ-02 | C++23 non-throwing, value-returning API | Do not throw exceptions across the API boundary; return `[[nodiscard]] std::expected<T, GprError>`. `Gpr::fit(...)` and `Gpr::factor(...)` are `const` members and, on failure, leave `*this` and output arguments unchanged |
| REQ-03 | Column-major input and input validation order | Matrix input is column-major `std::span<const double>` (`x`, `n_rows`, `n_cols`). Empty input, dimension overflow, array length mismatch, dimension mismatch, non-finite values (`NaN`/`±∞`), and insufficient data are detected in a deterministic order and returned as `GprError` |
| REQ-04 | Kernel system and composition | Provide the 10 built-in kernel leaves (Isotropic/ARD variants of RBF, Matérn, and RQ; Periodic; Constant; Linear; White), `+`/`*` flattening composition, and depth-first left-to-right $\theta$ binding |
| REQ-05 | Supplied squared distances | Provide `ScalarDistance` / `ArdDistance` / `DistanceKernel<DistanceOnly | WithPoints>` with `tidy(rel_tol)`, strict validation, and slot-misuse detection. Must be neither slower than nor allocate more than a `Cached` coordinate model under the same conditions. Models trained on supplied distances (`DistanceGpr` / `FittedDistanceGpr`, DES-21) are part of this requirement |
| REQ-06 | Observation noise and unshifted factorization | Represent the log observation noise $\theta_{\text{noise}} = \log(\sigma_n^2)$ over an `Interval` without adaptive jitter retry loops: factorize $A = K + \sigma_n^2 I$ directly in `float` RFP and fall back automatically to `double` RFP on failure or slow refinement contraction |
| REQ-07 | Fixed mixed precision and IR | Standardize on `float` RFP Cholesky storage with `double` kernel-reevaluating stationary iterative refinement on $\alpha$, falling back directly to an `f64` RFP Cholesky solve (`n(n+1)/2` storage, without Krylov/FGMRES-IR) on `float` factor failure or slow contraction / non-convergence |
| REQ-08 | MLL and LOO | Implement the negative marginal log likelihood (MLL) and closed-form Leave-One-Out inference of GPML §5.4.2 according to the exact formulas |
| REQ-09 | In-house derivative-free optimizers | Without relying on external solvers, implement `NelderMead`, `FastSimulatedAnnealing` (Cauchy/Metropolis/Ingber + `LeafCache` incremental evaluation), `Fixed`, the logit interval transform, and deterministic restarts |
| REQ-10 | Preprocessing pipeline | Provide `Identity`, `Standardize`, `MinMax`, `Pipeline`, `ColumnwiseInput`, `TargetPipeline`, and custom transforms, and map the predictive mean, variance, and covariance back to the original scale with a closed-form affine inverse transform |
| REQ-11 | Zero allocation, deterministic parallelism, boundaries | The hot paths (objective MLL evaluation and `predict_into` after warm-up) perform zero new allocations. OpenMP parallelism keeps deterministic evaluation independent of the thread count. Intel oneMKL, `nlohmann/json`, and OpenMP are not exposed in `include/cxxgpr/` |
| REQ-12 | Persistence, random numbers, independent verification | Provide `config.json` + `model.safetensors` saving, `mmap` loading, and `PersistRegistry`; perform deterministic sampling with `Xoshiro256++`; and compare numerically against analytic solutions and frozen reference-implementation output |

---

## 2. Architecture and type contracts (DES-01 to DES-02)

### DES-01 Type design, construction contracts, and the public boundary

The public namespace is `cxxgpr`, with `cxxgpr::kernel`, `cxxgpr::transform`, `cxxgpr::optimizer`, and `cxxgpr::persist` beneath it (internal types live in `cxxgpr::detail`). Public headers are placed in `include/cxxgpr/<module>/` and never `#include` `<mkl.h>`, `<cblas.h>`, `<nlohmann/...>`, or `<omp.h>` ([architecture.md](architecture.md)).

1. **Separation of construction and validation**:
   - Types whose validation cannot fail (default-valued configurations such as `Gpr`, `DistanceGpr`, `NelderMead`, `FastSimulatedAnnealing`, `Fixed`, `IdentityInput`, `StandardizeInput`, `MinMaxInput`, and non-empty default settings) are built with ordinary constructors.
   - Types that can fail on input ranges or constraints (`RbfKernel`, `RbfArdKernel`, `MaternKernel`, `MaternArdKernel`, `PeriodicKernel`, `RationalQuadraticKernel`, `RationalQuadraticArdKernel`, `ConstantKernel`, `LinearKernel`, `WhiteKernel`, `GaussianLikelihood`, `Interval`, `MinMaxInput::create(lo, hi)`, etc.) make the constructor private and expose only a `[[nodiscard]] static std::expected<T, GprError> create(...)` factory.
2. **Separate types for unfitted and fitted**:
   - The unfitted trainer `Gpr<O>` has no `predict`, `loo_predict`, or `save`.
   - Both `fit(...)` and `factor(...)` are **`const` member functions** returning `[[nodiscard]] std::expected<FittedGpr<O>, GprError>`. On failure, `*this` is never modified.
   - Preprocessing likewise separates types into `UnfittedInputTransform` / `FittedInputTransform` and `UnfittedTargetTransform` / `FittedTargetTransform`. An unfitted `apply` / `transform` cannot be called, by type.
3. **Extensible and closed enumerations**:
   - Code that exhaustively handles the error classification of `GprError` or extension tags that may grow in the future is expected to have a default branch for unknown values, whereas `Triangle` (`Lower`, `Upper`, `Full`), `MaternNu` (`Nu1_2`, `Nu3_2`, `Nu5_2`), and `VarianceKind` (`Latent`, `Observation`) are closed enumerations.
4. **Matrix and RFP views (`MatrixRef<T>` / `MatrixMut<T>` and `RfpRef<T>` / `RfpMut<T>`)**:
   - `MatrixRef<T>` / `MatrixMut<T>` are non-owning column-major views storing a pointer, `rows`, `cols`, and `col_stride`. Pointer constructors are `noexcept` and unchecked; spans are wrapped exclusively through `MatrixRef<T>::from_span` / `MatrixMut<T>::from_span`, which validate `EmptyInput` → `SizeOverflow` → `LengthMismatch` in DES-02 order without inspecting element values or allocating memory.
   - `RfpRef<T>` and `RfpMut<T>` (`include/cxxgpr/core/views.hpp`) provide matching non-owning views over normal lower Rectangular Full Packed storage (`TRANSR='N'`, `UPLO='L'`, length $n(n+1)/2$), exposing checked `from_span(span, order)` factories (`EmptyInput` / `SizeOverflow` / `LengthMismatch`), `order()`, `size()`, `is_empty()`, `data()`, `as_span()`, `operator()(row, col)` ($\text{row} \ge \text{col}$), `at_symmetric(row, col)`, and `RfpRef<T>::unpack_lower(MatrixMut<T>)`.

### DES-02 Error type `GprError` and the input validation contract

There is no `NotFitted`. All failures of numerical computation, input, and persistence are returned as the value type `GprError`.

| Error code (`GprErrorCode`) | Main conditions and attached information |
|---|---|
| `EmptyInput` | $n = 0$ or $d = 0$ (except for `DistanceOnly`), or an empty length-scale array |
| `SizeOverflow` | A size product such as `n_rows * n_cols` or $n(n+1)/2$ exceeds the `std::size_t` limit |
| `LengthMismatch` | `x.size() != n_rows * n_cols`, `y.size() != n_rows`, `out.size() != p`, etc. |
| `DimensionMismatch` | Mismatch of the number of features $d$ in prediction, query, or transform application |
| `IndexOutOfRange` | Parameter index `i >= p`, or a coordinate not designated changed in an incremental update |
| `InsufficientData` | $n$ is below the minimum number of points of the kernel / model |
| `NonFiniteInput` | `NaN` / `±∞` in `x`, `y`, the parameters $\theta$, or configured floating-point values |
| `NonFiniteKernelValue` | A kernel evaluation, or a quantity derived from it (the marginal likelihood, a latent predictive variance before its clamp at $0$, a LOO reciprocal/mean/variance, an inverse-scaled moment), became non-finite |
| `InvalidHyperparameter` | Domain violation of $\ell, \sigma^2, \alpha, p$, etc. (non-positive, non-finite, or outside the interval) |
| `InvalidNoiseVariance` | $\sigma_n^2 \le 0$ or non-finite in `GaussianLikelihood` |
| `InvalidInterval` | `Interval` lower bound $\ge$ upper bound, non-positive (for positive intervals), or non-finite |
| `InvalidConfig` | Invalid optimizer settings, `tidy` tolerance, or `ColumnwiseInput` configuration |
| `InvalidDistance` | Supplied squared distance that is non-finite, negative, has a non-zero diagonal, or violates symmetry (`slot`, `dim`, `pair`, `reason`) |
| `DistanceSlot` | Missing, duplicate, or unknown slot (`SlotErrorKind`, `slot`) |
| `UnsupportedKernelOperation` | Passing a supply meant for another kernel, performing a coordinate operation on a `DistanceOnly` kernel, etc. |
| `CholeskyFailed` | Cholesky factorization failure (`matrix_size`, `CholeskyStage::{Fit, Predict}`) |
| `NonPositiveDefiniteMatrix` | Failure for a matrix that is not positive definite |
| `OptimizationNotConverged` | A user-defined optimizer gave up (elapsed `iterations`). The built-in optimizers never return it: non-convergence is reported as success with `OptimizerResult::converged == false` (DES-19) |
| `WorkspaceTooSmall` | Insufficient external or pre-allocated buffer |
| `PersistFailed` | Persistence errors: I/O, JSON configuration, tensor validation, wrong model, unregistered ID, etc. (`PersistErrorKind`) |
| `UnsupportedPersistVersion` | `format_version != 1` (`found`, `supported`) |

**Principle of validation order**: when several validation violations hold at the same time, the first `GprError` that applies in the following strict total order is returned:
`EmptyInput` → `SizeOverflow` → `LengthMismatch` → `DimensionMismatch` → `NonFiniteInput` → `InsufficientData`. IEEE 754 subnormal numbers are processed as valid finite values, and MXCSR / FPCR are not manipulated.

---

## 3. Linear algebra, noise, and mixed precision (DES-03 to DES-05)

### DES-03 Linear algebra backend (Intel oneMKL RFP + OpenMP)

Internal linear algebra is standardized on Intel oneMKL (`LAPACKE_dpftrf`/`LAPACKE_spftrf`, `LAPACKE_dpftri`/`LAPACKE_spftri`, `cblas_dtfsm`/`cblas_stfsm`, `cblas_dsyrk`/`cblas_ssyrk`, `cblas_dgemm`/`cblas_sgemm`) with no Eigen, OpenBLAS, or BuiltIn fallback ([ADR 0004](adr/0004-external-blas-and-fmath.md), [ADR 0005](adr/0005-rfp-storage-and-krylov-free-mixed.md)).

- **Storage order**: public rectangular matrices (`X`, query blocks, covariances, and samples) are column-major, whereas symmetric model and workspace storage (`k_matrix`, `exp_buf`, `LeafCache` leaf Grams, and fitted/loaded `l_factor`) uses normal lower Rectangular Full Packed layout (`TRANSR='N'`, `UPLO='L'`, length $n(n+1)/2$).
- **Header isolation & allocation detection**: `<mkl.h>` remains strictly inside `src/linalg/blas_backend.cpp`. Global `operator new` auditing in `NoAllocationScope` enforces zero hot-path heap allocations.
- **Floating-point and SIMD policy**: MSVC `/fp:precise` and GCC/Clang `-fno-fast-math` are imposed, keeping IEEE 754 `NaN`/`Inf` checks valid while enabling vectorized kernels under `CXXGPR_X86_ISA` (default `AVX2`; `AVX512` / `AVX2` / `SSE2`).

### DES-04 Observation noise `GaussianLikelihood`

- **`GaussianLikelihood`**: a concrete class holding the log-space $\theta_{\text{noise}} = \log(\sigma_n^2)$ over an `Interval` (default `(1e-5, 1e5)`).
- **Direct unshifted factorization**: `cxxgpr-lite` omits adaptive jitter retry policies on training systems. Training always attempts the lower-triangular `float` RFP Cholesky factorization of $A = K + \sigma_n^2 I$ directly; if `float` RFP Cholesky fails (`RefinementStatus::FloatFactorFailed`) or stationary iterative refinement contracts too slowly, it falls back directly to the `double` RFP Cholesky factorization of the same unshifted system $K_{\text{f64}} + \sigma_n^2 I$ (DES-05). Only if that `double` RFP Cholesky itself fails is `CholeskyFailed` returned. Posterior `sample()` retains a small adaptive diagonal stabilization strictly for positive-semidefinite predictive covariance draws.

### DES-05 Fixed mixed-precision iterative refinement (IR)

`cxxgpr-lite` standardizes on a single fixed mixed-precision pipeline equivalent to `MixedPrecision<ReevaluateKernel>` (`Storage = float`, `Refine = double`; [ADR 0005](adr/0005-rfp-storage-and-krylov-free-mixed.md)):

- During hyperparameter optimization, `K + σn²I` is evaluated and factorized in normal lower RFP `float` (`n(n+1)/2` scalars).
- Once final hyperparameters are chosen, prediction weights $\alpha \in \mathbb{R}^n$ are refined using `double` residuals $r_k = b - B_{\text{f64}} w_k$ evaluated in width-`32` column blocks without materializing an $n \times n$ `double` matrix:
  - Maximum stationary correction iterations: `10` (`max_refinement_corrections = 10`).
  - Stopping criterion: $\|B\|_\infty \|w_k\|_\infty + \|b\|_\infty > 0$ and $\|r_k\|_\infty / (\|B\|_\infty \|w_k\|_\infty + \|b\|_\infty) < 10 \cdot n \cdot \varepsilon_{64}$.
  - If unshifted `float` RFP Cholesky fails (`RefinementStatus::FloatFactorFailed`) or stationary IR contracts too slowly (`r_inf / prev_r_inf > 0.25`) or stagnates, transient `float` buffers are released and the system is solved via direct `double` RFP Cholesky (`n(n+1)/2` `double`s), **retaining `L_f64` directly** (`uses_f64_factor() == true`, `l_factor_f64()`, while `l_factor()` is empty).
  - During prediction (`predict`, `predict_into`, `predict_covariance`, `sample`, `loo_predict`), whenever `uses_f64_factor()` is `true`, all moments use `L_f64` and `CompiledKernel<double>` / `CompiledDistanceKernel<double>`; otherwise posterior mean $\mu_* = K_{*,\text{f64}}^\top \alpha$ uses width-`32` streamed `double` kernel blocks while variance/covariance/LOO use `l_f32` RFP with zero post-warmup heap allocations in `predict_into`.

---

## 4. Kernels, distance caches, and supplied squared distances (DES-06 to DES-12, DES-21)

### DES-06 `KernelSpec` (declaration layer) and `CompiledKernel<T>` (execution layer)

`KernelSpec` holds the parameters and the tree structure in `double` and is composed with the operators `+` (sum) and `*` (product). `compile<T>()` flattens `Sum` and `Product` according to associativity and compiles to `CompiledKernel<T>` (`double` or `float`) for static dispatch at run time.

- **Parameter binding (`ParameterBinding`)**: the optimization vector $\theta$ of the whole model is `[kernel_params | theta_noise]`, assigned flatly in depth-first, left-to-right leaf order.
- **Atomicity of `set_params`**: if an out-of-range or non-finite value is detected in any leaf, all leaves remain unchanged.
- **`CoordMode`**: classified as `Dist`, `Points`, `Either`, or `Mixed`.
- **`nested_depth` and scratch estimation**: required intermediate RFP (`n(n+1)/2`) or cross (`n×m`) buffers are precomputed from the tree depth so tree evaluation performs zero dynamic allocation.

### DES-07 Mathematical definitions and intervals of all 10 built-in kernel leaves

Every positive parameter $v > 0$ uses $\theta = \log(v)$ as the optimization space, with default interval `Interval::DEFAULT_POSITIVE = (1e-5, 1e5)`. Write $r = \|x - x'\|_2$, $d^2 = \|x - x'\|_2^2$, and $s^2 = \sum_{k=1}^d (x_k - x'_k)^2 / \ell_k^2$.

| Kernel leaf class | Formula $k(x, x')$ | Optimization parameters $\theta$ |
|---|---|---|
| `RbfKernel` | $\exp\!\left(-\frac{d^2}{2\ell^2}\right)$ | $[\log \ell]$ |
| `RbfArdKernel` | $\exp\!\left(-\frac{1}{2}\sum_k \frac{(x_k - x'_k)^2}{\ell_k^2}\right)$ | $[\log \ell_0, \dots, \log \ell_{d-1}]$ |
| `MaternKernel` ($\nu = 1/2$) | $\exp\!\left(-\frac{r}{\ell}\right)$ | $[\log \ell]$ |
| `MaternKernel` ($\nu = 3/2$) | $\left(1 + \frac{\sqrt{3}\,r}{\ell}\right)\exp\!\left(-\frac{\sqrt{3}\,r}{\ell}\right)$ | $[\log \ell]$ |
| `MaternKernel` ($\nu = 5/2$) | $\left(1 + \frac{\sqrt{5}\,r}{\ell} + \frac{5 r^2}{3\ell^2}\right)\exp\!\left(-\frac{\sqrt{5}\,r}{\ell}\right)$ | $[\log \ell]$ |
| `MaternArdKernel` | The same $1/2, 3/2, 5/2$ radial functions as above, applied to $u = \sqrt{s^2}$ | $[\log \ell_0, \dots, \log \ell_{d-1}]$ |
| `PeriodicKernel` | $\exp\!\left(-\frac{2\sin^2(\pi r / p)}{\ell^2}\right)$ | $[\log \ell, \log p]$ |
| `RationalQuadraticKernel` | $\left(1 + \frac{d^2}{2\alpha\ell^2}\right)^{-\alpha}$ | $[\log \ell, \log \alpha]$ |
| `RationalQuadraticArdKernel` | $\left(1 + \frac{s^2}{2\alpha}\right)^{-\alpha}$ | $[\log \ell_0, \dots, \log \ell_{d-1}, \log \alpha]$ |
| `ConstantKernel` | $c$ | $[\log c]$ |
| `LinearKernel` | $\sigma^2 x^\top x'$ | $[\log \sigma^2]$ |
| `WhiteKernel` | $\sigma_w^2 \delta_{x, x'}$ (non-zero only on the training Gram diagonal; cross-covariance 0) | $[\log \sigma_w^2]$ |

### DES-08 User-defined kernel extension (omitted in `cxxgpr-lite`)

User-defined virtual `Custom` kernel leaves are intentionally omitted in `cxxgpr-lite` so all kernel evaluations operate directly on normal lower RFP storage via static `std::variant` dispatch without virtual dense-matrix bounce buffers. Saved `config.json` files containing `"custom"` kernel nodes are rejected cleanly on load (`PersistFailed`).

### DES-09 Distance cache policy (`DistanceCachePolicy`)

`DistanceCachePolicy::{Cached, Uncached}` is held as a run-time enumeration (default `Cached`, configurable via `with_distance_cache`, `with_prefer_speed`, or `with_prefer_memory`).

- **`Cached`**: precomputes pairwise isotropic squared distances (RFP `n(n+1)/2`) and per-dimension packed ARD squared differences (`dims * n(n+1)/2`) once at the start of `fit`/`factor` when required by the compiled kernel.
- **`Uncached`**: omits distance cache allocations and evaluates leaves directly from coordinates `X`.

### DES-10 Supplied squared distances (`ScalarDistance` / `ArdDistance` / `DistanceKernel<C>`)

Kernels are evaluated from squared-distance tables supplied by the caller (`ScalarDistance` and `ArdDistance(dims)` composed into `DistanceKernel<DistanceOnly | WithPoints>`).

- **Slots and bindings**: unique slot IDs in depth-first order; `DistanceSource::bind_scalar` and `bind_ard` accept both `MatrixRef<double>` and `MatrixRef<float>`. Foreign slots fail with `UnsupportedKernelOperation`; missing or duplicate slots fail with `DistanceSlot`.
- **Validation, `tidy(rel_tol)`, and `assume_valid()`**: validates finiteness, non-negativity, zero diagonal, and symmetry in parallel (`InvalidDistance` on violation). `tidy(rel_tol)` repairs small numerical violations within tolerance; `assume_valid(true)` skips only the $O(n^2)$ / $O(nm)$ value scan while retaining all $O(1)$ structural checks (combining `assume_valid(true)` and `tidy` fails with `InvalidConfig`).
- **Zero-copy borrowing, packed lower-triangle storage, and `CheckedDistanceStore<T>`**: transient paths borrow compatible caller matrices without copying; owned square tables pack lower triangles into $n(n+1)/2$ elements per block; `CheckedDistanceStore<T>` shares immutable validated storage in $O(1)$ across calls.

### DES-11 Incremental update support (`LeafCache` and non-destructive trial isolation)

When `OptimizerTraits<O>::uses_change_indices` holds (`FastSimulatedAnnealing`) during `fit` (`cfg.optimize == true`), `GprObjective` and `DistanceObjective` maintain per-leaf RFP Gram matrices, dynamic $O(d)$ ARD lengthscale snapshots, and per-ARD-leaf packed $s^2$ caches inside `LeafCache<S>` (skipped completely for `factor()` where no optimization proposals run).

- `value_at_changes(params, indices)` verifies unchanged coordinates bitwise via `std::bit_cast<std::uint64_t>` (`IndexOutOfRange` on undeclared mutations or bad indices) and recomputes only dirty leaves (using fused $O(n^2)$ delta-$s^2$ radial updates for ARD leaves).
- Proposal evaluations run with `commit_immediately = false` and commit or discard in $O(1)$ via `Objective::notify_candidate_accepted(bool)`.

### DES-12 Inline SIMD exponential evaluation

Built-in kernels evaluate $\exp$ via a self-contained, 1–2 ULP range-reduced Estrin minimax polynomial inline SIMD implementation (`src/kernel/exp_simd.hpp`: degree 11 for `double`, degree 6 for `float`, Cody–Waite reduction, AVX-512 / AVX2+FMA / SSE2, with exact IEEE-754 boundary guards for `0`, underflow, overflow, and `NaN`; [ADR 0004](adr/0004-external-blas-and-fmath.md)). Parameter space transforms continue to use `std::exp`.

---

### DES-21 Supplied-distance models (`DistanceGpr` / `FittedDistanceGpr`)

`DistanceGpr<O = optimizer::NelderMead, C = DistanceOnly>` and `FittedDistanceGpr<O, C>` (`C` in `{DistanceOnly, WithPoints}`) mirror the lifecycle, validation order (DES-02), fixed mixed-precision refinement and `double` RFP fallback (DES-05), zero-allocation `predict_into` contract (REQ-11), and persistence (`FMT-07`) of `Gpr` / `FittedGpr`.

- **Builder methods**: `with_likelihood`, `with_noise_variance`, `with_target_transform`, `with_optimizer`, `with_retain_distances(bool)` (default `true`; when `false`, inference and `refit` work without retaining training tables while `save` / `save_with_factor` returns `PersistFailed(NotPersistable)`), and `with_input_transform` (for `C = WithPoints`).
- **Inputs & queries**: `fit`, `factor`, `refit`, `predict`, `predict_into`, `predict_covariance`, `sample`, and `loo_predict` accept `DistanceSource` or pre-validated `CheckedDistanceStore<float>` (plus `double` or `float` targets `y` and `WithPoints` coordinates `x` / `xq`).

## 5. Exact GPR numerical algorithms, buffers, and inference (DES-13 to DES-17)

### DES-13 Marginal log likelihood evaluation

The negative log marginal likelihood minimized during training is ($A = K + \sigma_n^2 I = L L^\top$, $\alpha = A^{-1} y$):

$$
\mathcal{L}(\theta) = \frac{1}{2} y^\top A^{-1} y + \frac{1}{2} \log |A| + \frac{n}{2} \log(2\pi), \qquad
\log |A| = 2 \sum_{i=0}^{n-1} \log L_{ii}
$$

1. Build $A = K + \sigma_n^2 I$ in normal lower RFP layout in `k_matrix` (`n(n+1)/2` scalars).
2. Factorize `k_matrix` in place via normal lower RFP Cholesky (`?pftrf`) to obtain RFP $L$.
3. Accumulate $\log |A|$ from the RFP diagonal and solve $\alpha = L^{-\top} L^{-1} y$ via RFP triangular solve (`?tfsm`). Analytic first derivatives (`weighted_grads` / `W`) are omitted in `cxxgpr-lite`.

### DES-14 Analytic Hessian (omitted in `cxxgpr-lite`)

Analytic second derivatives and `HessianScratch` are intentionally omitted in `cxxgpr-lite` because all retained built-in optimizers (`Fixed`, `NelderMead`, `FastSimulatedAnnealing`) are value-only (`Objective`).

### DES-15 Memory / speed preference (`with_prefer_speed` / `with_prefer_memory`)

- **Speed preference (`with_prefer_speed()`, default)**: sets `DistanceCachePolicy::Cached` so pairwise and ARD training distances are cached across optimization iterations.
- **Memory preference (`with_prefer_memory()`)**: sets `DistanceCachePolicy::Uncached` so training distance caches are omitted and kernel evaluations stream directly from coordinates.

### DES-16 Inference API, covariance, sampling, `float` boundary inputs, and LOO

A fitted model `FittedGpr<O>` holds RFP `L` (`l_factor()` in `float`, or `l_factor_f64()` in `double` after fallback), `alpha` (`double`), training coordinates, compiled kernel, likelihood, and fitted transforms:

- **`float` matrix and target overloads**: `Gpr`, `FittedGpr`, `LoadedGpr`, `DistanceGpr`, `FittedDistanceGpr`, and `LoadedDistanceGpr` accept both `double` and `float` spans / `MatrixRef`s; `predict_into` widens `MatrixRef<float>` into monotonically grown `QueryWorkspace` storage with zero post-warmup allocations (`REQ-11`).
- `predict` / `predict_with` / `predict_into` / `predict_with_into`: compute posterior mean $\mu_* = K_*^\top \alpha$ and variance $v_* = \max(0, \operatorname{diag}(K_{**}) - \|L^{-1} K_*\|_2^2)$ (plus $\sigma_n^2$ for `VarianceKind::Observation`), rejecting `NaN`/`±∞` latent variance before clamping with `NonFiniteKernelValue`, and applying closed-form affine inverse target scaling.
- `predict_covariance` / `predict_covariance_with` and `sample` / `sample_with`: return full $m \times m$ posterior covariance and deterministic posterior draws via `Xoshiro256++` + Box–Muller normals.
- `loo_predict` / `loo_predict_with` (GPML §5.4.2):

$$
\tilde{\mu}_{\text{LOO}, i} = \tilde{y}_i - \frac{\alpha_i}{Q_{ii}}, \qquad
\tilde{\sigma}_{\text{LOO}, \text{obs}, i}^2 = \frac{1}{Q_{ii}}, \qquad
\tilde{\sigma}_{\text{LOO}, \text{lat}, i}^2 = \max\!\left(0,\; \frac{1}{Q_{ii}} - \sigma_n^2\right)
$$

### DES-17 Workspace structure and lifecycle

```mermaid
flowchart LR
  FITSTART["fit start: n, d fixed, bulk allocation"] --> DIST["DistanceCache first build (when Cached)"]
  DIST --> LOOP["optimization loop: RFP MLL reuse, zero allocation"]
  LOOP -->|"done + mixed IR"| FITTED["FittedGpr: keeps L, alpha, X, QueryWorkspace"]
  FITTED --> PRED["predict_into: 1st call allocates Query, 2nd and later zero allocation"]
```

- `WorkspaceCore<Storage>`: `k_matrix` (RFP `n(n+1)/2`), `exp_buf` (RFP `n(n+1)/2`), `rhs` (`n`), and `nested` (RFP `n(n+1)/2` pools).
- `FitBuffers<Storage>`: `WorkspaceCore<Storage>` + optional `DistanceCache<Storage>`, released before `fit` returns.
- `QueryWorkspace<Storage>`: owned by fitted models and grown monotonically for zero-allocation `predict_into`.

---

## 6. Preprocessing, optimizers, random numbers, and parallelism (DES-18 to DES-20)

### DES-18 Preprocessing class hierarchy (`cxxgpr::transform`)

All preprocessing is applied in `double`:

- **Input transforms (`UnfittedInputTransform` / `FittedInputTransform`)**: `IdentityInput`, `StandardizeInput`, `MinMaxInput`, `Pipeline`, `ColumnwiseInput`, and custom bases, all providing `inverse_apply`.
- **Target transforms (`UnfittedTargetTransform` / `FittedTargetTransform`)**: `IdentityTarget`, `StandardizeTarget`, `MinMaxTarget`, `TargetPipeline`, and custom bases, mapping variances and covariances by $s^2$.

### DES-19 In-house optimizers (`cxxgpr::optimizer`)

`Objective` provides value-only evaluations (`value`, `value_at_changes`, `notify_candidate_accepted`, `fill_intervals`):

- **Interval mapping (logit transform)**: `NelderMead` maps $\theta \in (\log a, \log b)$ smoothly to unconstrained $z \in \mathbb{R}$ with unit midpoint Jacobian.
- **Built-in solvers**:
  - `NelderMead`: reflection, expansion, contraction, and shrink simplex method over unconstrained logit coordinates.
  - `FastSimulatedAnnealing`: searches log-$\theta$ directly using Cauchy proposals, Metropolis acceptance, Ingber cooling (`initial_temperature = 1.0`, `cooling_rate = 3.0`, `seed = 0`, `BoundaryPolicy::Clamp | Reflect`), `value_at_changes` single-coordinate incremental evaluation, and `notify_candidate_accepted` trial isolation.
  - `Fixed`: marker for `factor()` without hyperparameter optimization (`iterations == 0`, `converged == true`).
- **`with_restarts(n, seed)`**: runs $n$ additional deterministic starts drawn log-uniformly via `Xoshiro256++` and retains the best objective value.
- **Non-convergence is not an error**: reaching `max_iterations` before the simplex tolerance holds returns the best evaluated point with `converged == false` rather than `GprError`. Custom user optimizers implementing `optimize(Objective&, std::span<const double>)` may return `GprError::optimization_not_converged(iterations)` if desired.

### DES-20 Deterministic random numbers (`Xoshiro256++`) and OpenMP parallelism

- **`Xoshiro256++`**: expands `seed` via SplitMix64 into a 256-bit state and produces identical `uint64_t`, uniform $[0, 1)$, and Box–Muller normal draws across Windows and Linux.
- **OpenMP & Intel oneMKL parallelism**: lower-triangular column blocks are partitioned across OpenMP workers by equalized triangle area (`lower_block_start`) without shared writes or inside-region allocations, and Linux GNU toolchains link oneMKL's `gnu_thread` layer (`libgomp`) to avoid dual OpenMP runtimes.
