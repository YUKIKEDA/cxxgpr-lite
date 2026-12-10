# Numerical stability

Gaussian process regression is a sequence of linear-algebra operations on a matrix that is mathematically positive definite and numerically often barely so. This page explains how cxxgpr-lite keeps the computation trustworthy: how observation noise and direct RFP Cholesky factorization with automatic `double` fallback work, what mixed-precision refinement (`MixedPrecision<ReevaluateKernel>`) does and does not guarantee, how non-finite values are rejected, and where compensated summation is used. For recipes see {doc}`../how-to/optimize-performance` and {doc}`../how-to/use-low-level-building-blocks`; for the error codes see {doc}`../reference/error-codes`.

## Why the covariance matrix is hard to factor

With training inputs $X$, kernel $k$ and observation noise variance $\sigma_n^2$, the system matrix is

$$
A = K + \sigma_n^2 I, \qquad K_{ij} = k(x_i, x_j).
$$

The Gram matrix $K$ is positive semi-definite for a valid kernel. For smooth kernels such as the squared exponential its eigenvalues decay very fast, so $K$ is close to singular whenever points are close together or the length scale is large. Rounding errors of size $u\,\lVert K\rVert$ (with unit roundoff $u$) can then push a tiny eigenvalue below zero, and the Cholesky factorization $A = LL^\top$ fails because it meets a non-positive pivot. The noise term helps: all eigenvalues of $A$ are at least $\sigma_n^2$, so the condition number is bounded by

$$
\kappa(A) \le \frac{\lambda_{\max}(K) + \sigma_n^2}{\sigma_n^2}.
$$

A small noise variance, a large length scale, duplicated inputs, or single-precision rounding can push the factorization toward failure.

## Observation noise and direct RFP factorization

**Observation noise** $\sigma_n^2$ is part of the model. It lives in `GaussianLikelihood`, is a hyperparameter that the optimizer learns (as $\theta_{\text{noise}} = \log\sigma_n^2$, the last entry of the parameter vector), is bounded by an interval (by default $(10^{-5}, 10^{5})$), and appears in the marginal likelihood and, for `VarianceKind::Observation`, in predictive variances.

cxxgpr-lite does not add an adaptive jitter retry loop on top of $\sigma_n^2$. Instead, every factorization directly factors $A = K + \sigma_n^2 I$ in Rectangular Full Packed (RFP) lower-triangular layout via Intel oneMKL (`spftrf` in `float`, with automatic fallback to `dpftrf` in `double` if single-precision factorization or iterative refinement fails).

```{mermaid}
flowchart TD
  A["Factor A in float RFP (spftrf)"] -->|success| R["Iterative refinement in double<br/>(ReevaluateKernel)"]
  A -->|"CholeskyFailed"| D["Automatic fallback:<br/>Factor A in double RFP (dpftrf)"]
  R -->|converged| Done["Keep float RFP factor + double weights"]
  R -->|"stagnated / max corrections"| D
  D -->|success| DoneD["Keep double RFP factor + double weights"]
  D -->|"CholeskyFailed"| F["Return CholeskyFailed<br/>(matrix size, stage)"]
```

### What a Cholesky failure tells you

`CholeskyFailed` carries the matrix size (`matrix_size()`) and the stage (`cholesky_stage()`). If `float` RFP factorization fails, `MixedPrecision<ReevaluateKernel>` automatically retries the exact same system in `double` RFP (`RefinementStatus::FloatFactorFailed`); `CholeskyFailed` is returned to the caller only if even the `double` RFP factorization encounters a non-positive pivot. The triangular solves report a different code: `NonPositiveDefiniteMatrix` means that a *given* factor has a non-positive diagonal entry.

On failure `Gpr::fit` and `Gpr::factor` leave the trainer unchanged.

## Mixed-precision iterative refinement

`MixedPrecision` stores the matrix and its Cholesky factor in `float` (roughly half the memory and time) and then repairs the loss of accuracy in the weights $\alpha$ with a few cheap iterations in `double`. This is classical iterative refinement.

Let $B = K + (\sigma_n^2 + j)I$ be the system to solve, $b$ the (transformed) targets and $\tilde L$ the `float` Cholesky factor, so that $\tilde L \tilde L^\top \approx B$. The initial iterate $w_0$ is the `float` solution widened to `double`. Each step computes the residual in double precision and solves for a correction with the cheap factor:

$$
r_k = b - B\,w_k, \qquad \tilde L \tilde L^\top d_k = r_k \ (\text{in float}), \qquad w_{k+1} = w_k + d_k.
$$

The error contracts by about a factor $\kappa(B)\,u_{32}$ per step, with $u_{32} \approx 6 \times 10^{-8}$ the unit roundoff of `float`. The iteration therefore converges quickly for moderately conditioned problems and not at all when $\kappa(B)\,u_{32} \gtrsim 1$.

### Stopping, stagnation and fallback

With $\varepsilon_{64} = 2^{-52}$ and $n$ the number of training points, the loop stops successfully when the scaled residual is below the tolerance

$$
\frac{\lVert r_k\rVert_\infty}{\lVert B\rVert_\infty \lVert w_k\rVert_\infty + \lVert b\rVert_\infty} < 10\, n\, \varepsilon_{64}.
$$

It gives up and re-solves the system with a full double-precision Cholesky factorization if

- the residual norm fails to drop below 0.9 times its previous value in two consecutive steps, or becomes non-finite (`Stagnated`),
- ten corrections have not been enough (`MaxCorrectionsReached`), or
- the initial `float` RFP Cholesky factorization itself failed (`FloatFactorFailed`).

The fallback is an error-free path: no `GprError` is returned for it, and `FittedGpr::refinement_summary()` records the outcome (`Converged` or one of the fallback reasons), together with the number of corrections and the final residual.

### Block-wise kernel re-evaluation (`ReevaluateKernel`)

`MixedPrecision<ReevaluateKernel>` computes each residual $r_k = b - A\,w_k$ by re-evaluating the kernel in `double` precision column block by column block (never materializing a full `double` Gram matrix unless fallback is triggered). Because the residual is measured against the true `double` kernel, converged iterates satisfy the strict double-precision tolerance $10\,n\,\varepsilon_{64}$.

### Small residual is not small error

Refinement controls the residual. The error in the solution can be much larger when $B$ is ill conditioned:

$$
\frac{\lVert w - B^{-1}b\rVert}{\lVert B^{-1}b\rVert} \lesssim \kappa(B)\,\frac{\lVert r\rVert}{\lVert B\rVert\,\lVert w\rVert}.
$$

In the example of {doc}`../how-to/optimize-performance`, the converged `ReevaluateKernel` residual is at the level of $10^{-13}$, yet the weights differ from the double-precision weights by $2 \times 10^{-6}$, because $\kappa(B)$ is of the order $10^{7}$ there. This is not a defect; it is the conditioning of the problem. The predictions are less sensitive than the weights.

### What refinement does not improve

Refinement improves $\alpha$ only. The training Gram matrix and its factor remain `float`, and so does the cross-covariance $K_*$ and the triangular solve $L^{-1}K_*$ that give the predictive variance. The predictive mean therefore improves by far less than the weights do. The marginal likelihood and its gradient during training also use the `float` factor.

## Non-finite values are rejected, not propagated

A `NaN` or infinity in a Gram matrix would silently poison every number after it. cxxgpr checks at the boundaries instead:

| Where | What is checked | Error |
|---|---|---|
| Training and query inputs, targets | Every entry is finite | `NonFiniteInput` |
| Hyperparameters, bounds, noise | Finite and inside the allowed interval | `InvalidHyperparameter`, `InvalidNoiseVariance`, `InvalidInterval` |
| Objective, prediction, refinement and inverse scaling | The marginal likelihood value, the latent predictive variance before it is clamped at zero, the kernel entries re-evaluated during refinement, and the inverse-scaled predictive moments are finite | `NonFiniteKernelValue` |
| Supplied squared distances | Finite, non-negative, symmetric, zero diagonal | `InvalidDistance` |
| Factorization input | Lower triangle finite; pivots finite and positive | `NonFiniteInput`, `CholeskyFailed` |
| Triangular solves | Factor finite with positive diagonal, right-hand side finite | `NonFiniteInput`, `NonPositiveDefiniteMatrix` |
| Reductions | Dot products and Frobenius products check their inputs | `NonFiniteInput` |

Subnormal numbers are valid finite values and are processed normally; the library does not change the floating-point control registers. The library is compiled without fast-math (`/fp:precise` on MSVC, `-fno-fast-math` elsewhere), because fast-math would allow the compiler to assume that `NaN` and infinity never occur and optimize these checks away.

## Compensated summation

Adding many numbers of different size loses low-order digits. cxxgpr uses Neumaier's compensated summation in two places, where sums collect many terms and an order must be fixed:

1. `linalg::log_det_from_l` and `half_log_det_from_l` sum $2\log L_{ii}$ over all pivots.
2. `linalg::parallel_lower_reduce_cols` sums the per-column contributions of gradient and Hessian terms after they have been computed in parallel.

For a running sum $s$ with compensation $c$ and a new term $x$:

$$
t = s + x, \qquad c \leftarrow c + \begin{cases} (s - t) + x & \lvert s\rvert \ge \lvert x\rvert \\ (x - t) + s & \text{otherwise,} \end{cases} \qquad s \leftarrow t,
$$

and the result is $s + c$. The term $c$ collects the rounding error of each addition exactly, so the final error is almost independent of the number of terms.

Other reductions are plain `double` accumulations in a fixed ascending order: `linalg::dot`, `linalg::frobenius_lower`, `linalg::matvec_columns`, the diagonal of the inverse, and the stored-matrix products of the refinement residual. They accumulate in `double` even for `float` inputs, which already removes most of the error, and the fixed order makes them deterministic. They are not compensated.

## Signals the library gives you

You do not have to guess whether a fit was numerically comfortable. A fitted model reports `factor_jitter()` (zero means the plain factorization worked), `refinement_summary()` for mixed precision (status, corrections, final residual), the optimizer result, and the negative log marginal likelihood. Errors identify the stage, the matrix size and the last jitter tried. Together with {doc}`determinism-and-performance`, which explains why these numbers are reproducible, they let you tell a numerical problem from a modelling problem.
