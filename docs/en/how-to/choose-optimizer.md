# How to choose and configure an optimizer

A `Gpr` trainer chooses its kernel hyperparameters and noise variance by minimizing the negative log marginal likelihood. This guide shows how to pick one of the five built-in optimizers, configure it, read its result, make multi-start runs reproducible, drive an optimizer on your own objective, and plug in an optimizer you wrote. For why there are five and how each one works, see {doc}`../explanation/optimizers`.

The programs behind this page are `optimizers.cpp` (everything except the first table) and `transforms.cpp`. Include `cxxgpr/optimizer/optimizer.hpp` to get every class named here.

## Know what is being optimized

The optimizer minimizes one scalar function of $\theta$, the vector of **natural logarithms** of all hyperparameters: the kernel parameters in the order of `KernelSpec::get_params`, then the noise variance last. The function is the negative log marginal likelihood (NLML), evaluated on the transformed data. Each parameter has an open interval in user units, for example `(1e-5, 1e5)` by default; the optimizer works strictly inside it.

Three consequences matter in practice:

- **The starting point is your kernel.** The values you passed to `RbfKernel::create(1.0)` or `with_noise_variance(1e-2)` are where the optimizer starts. A start far from a sensible scale can end in a poor local optimum (see the warning below).
- **Bounds decide what is reachable.** Pass an `Interval` to the kernel `create` overloads to keep a length scale out of regions you know are wrong.
- **Lower is better.** `FittedGpr::log_marginal_likelihood()` returns the final value of the *negative* log marginal likelihood, and so does `OptimizerResult::value`.

## Choose an optimizer

cxxgpr-lite provides three self-contained derivative-free optimizers (in namespace `cxxgpr::optimizer`):

| Optimizer | Method | Best for | Typical cost per step |
|---|---|---|---|
| `NelderMead` | downhill simplex in unconstrained $z$-space | default; smooth local refinement with low to moderate parameter count | one or two NLML evaluations |
| `FastSimulatedAnnealing` | Cauchy coordinate proposals with Ingber cooling in $\theta$-space | multimodal surfaces, sum kernels, global exploration | one NLML evaluation (incremental via `uses_change_indices`) |
| `Fixed` | no search; single evaluation at initial point | known hyperparameters | one NLML evaluation |

Start with `NelderMead` (adding restarts with `with_restarts` if different starts reach different optima), or use `FastSimulatedAnnealing` for global exploration on rough or multimodal surfaces.

## Compare them on one problem

On a 1-D synthetic regression problem (3 parameters: signal variance, length scale, observation noise), `NelderMead` converges cleanly to the local minimum, `FastSimulatedAnnealing` explores globally across the parameter bounds, and `Fixed` evaluates the starting point directly. Adding deterministic restarts via `with_restarts(count, seed)` helps escape poor local basins on multimodal objectives, and you can compare `log_marginal_likelihood()` across runs.

## Configure an optimizer

Each optimizer is a small value type. Its `with_*` methods return a modified copy; the original is untouched and none of them can fail. Validation happens in `optimize` (and so inside `fit`), which returns `GprErrorCode::InvalidConfig` for a bad setting.

### `NelderMead`

| Setting | Method | Accessor | Default | Valid |
|---|---|---|---|---|
| iterations per start | `with_max_iterations` | `max_iterations` | 100 | any |
| convergence tolerance (value spread and simplex size) | `with_tolerance` | `tolerance` | $\sqrt{\varepsilon}$ | finite, $\ge 0$ |
| restarts | `with_restarts` | `restarts` | none | — |

### `FastSimulatedAnnealing`

| Setting | Method | Accessor | Default | Valid |
|---|---|---|---|---|
| iterations per start (also the cooling horizon) | `with_max_iterations` | `max_iterations` | 100 | any |
| initial temperature $T_0$ | `with_initial_temperature` | `initial_temperature` | 1.0 | finite, $> 0$ |
| cooling rate $c$ | `with_cooling_rate` | `cooling_rate` | 3.0 | finite, $\ge 0$ |
| random seed | `with_seed` | `seed` | 0 | any |
| out-of-bounds proposals | `with_boundary_policy` | `boundary_policy` | `BoundaryPolicy::Clamp` | `Clamp` or `Reflect` |
| restarts | `with_restarts` | `restarts` | none | — |

`BoundaryPolicy::Clamp` places an out-of-bounds proposal at the nearest point strictly inside the interval; `BoundaryPolicy::Reflect` folds it back across the boundary. The iteration count is also the length of the cooling schedule, so more iterations means slower, gentler cooling rather than just a longer tail. Unlike the others, `FastSimulatedAnnealing` has its own `with_seed`, and its restarts add the run index to that seed.

### `Fixed`

`Fixed` has no settings. Use it as the optimizer type, `Gpr<optimizer::Fixed>`, when the hyperparameters are known, or call `Gpr::factor` on any trainer to factor at the current hyperparameters without optimizing.

### Tolerance and iteration budget

The iteration limit applies per start. When an optimizer stops at the limit without meeting its tolerance, `OptimizerResult::converged` is `false`, the best point found is still returned (`converged` always describes the returned parameters), and `fit` succeeds. It does not fail with `GprErrorCode::OptimizationNotConverged`. Check `FittedGpr::optimizer_result()` if you care:

```cpp
const auto& r = model->optimizer_result();   // OptimizerResult
// r.params: best log-space parameters, r.value: NLML there,
// r.iterations: iterations of the best run, r.converged: stopping test met
```

## Make restarts reproducible

Local optimizers can end in different local minima from different starts. `with_restarts(count, seed)` runs the optimizer from the initial point and from `count` extra points drawn uniformly (in log space) inside the bounds, and returns the best result. The extra points come from a seeded `Xoshiro256PlusPlus` generator, so a given `(count, seed)` always produces the same sequence:

```{literalinclude} /../examples/optimizers.cpp
:language: cpp
:start-after: // [restarts]
:end-before: // [end]
:dedent: 4
```

```{code-block} text
restarts with the same seed give bit-identical results: yes
```

`RestartConfig` is the plain struct that stores the pair (`count` and `seed`); `restarts()` returns it, and it has `operator==`. Restarts cost `count + 1` times as much, so use a small `count`. Changing the seed gives a different, equally reproducible set of extra starting points.

## Use an optimizer on your own objective

The optimizers are not tied to Gaussian processes. They minimize any function that implements the `Objective` interface:

| Interface | Required methods | Works with |
|---|---|---|
| `Objective` | `dim()`, `value(params)` (optionally `value_at_changes`, `notify_candidate_accepted`, `fill_intervals`) | `NelderMead`, `FastSimulatedAnnealing`, `Fixed` |

`value_at_changes` defaults to calling `value`; override it only to exploit the single-coordinate updates that `FastSimulatedAnnealing` makes.

### Errors from `optimize`

| Code | Cause |
|---|---|
| `GprErrorCode::InvalidConfig` | negative or non-finite tolerance, `history_size == 0`, bad radii, non-positive temperature, negative cooling rate |
| `GprErrorCode::EmptyInput` | `obj.dim() == 0` or empty `initial_params` |
| `GprErrorCode::LengthMismatch` | `initial_params.size() != obj.dim()` |
| `GprErrorCode::NonFiniteInput` | non-finite start, value, gradient or Hessian |
| `GprErrorCode::InvalidInterval` | an interval is not `0 < lo < hi`, or the start lies outside it |

Any error returned by your own `value` or derivative functions is passed through unchanged.

## Work with bounds directly

`LogBounds` is the coordinate map shared by the optimizers. It converts the open intervals into log space, and maps between the bounded log parameters $\theta$ and an unconstrained vector $z$ in which the optimizers move.

```{literalinclude} /../examples/optimizers.cpp
:language: cpp
:start-after: // [log-bounds]
:end-before: // [end]
:dedent: 4
```

```{code-block} text
z = (0.6985, -0.6985, -0.0000); round trip error = 0.0000
```

The midpoint of an interval maps to $z = 0$, which is why the last component above is zero (the start $\log 1 = 0$ is the midpoint of $(\log 0.01, \log 100)$). `LogBounds` is created with `LogBounds::from_objective(obj)` or `LogBounds::from_intervals(intervals)`, which fail with `GprErrorCode::EmptyInput` or `GprErrorCode::InvalidInterval`. Its members are:

| Member | Purpose |
|---|---|
| `dim` | number of parameters |
| `lo_log`, `hi_log` | the log-space bounds |
| `validate_log_params` | check that $\theta$ is finite and strictly inside the bounds |
| `to_unconstrained` | $\theta \to z$ (fails if $\theta$ is outside the bounds) |
| `to_constrained` | $z \to \theta$ (never fails, result stays strictly inside) |
| `to_constrained_with_jacobian` | also returns $d\theta/dz$ |
| `to_constrained_with_derivatives` | also returns $d^2\theta/dz^2$ |
| `chain_gradient`, `chain_hessian` | convert a gradient or Hessian from $\theta$ to $z$ |
| `sample_log_uniform` | draw a deterministic random point strictly inside the bounds |

## Write your own optimizer

`Gpr<O>` accepts any copyable type `O` that provides

- `static constexpr bool uses_change_indices` (read through `OptimizerTraits<O>::uses_change_indices`); set it to `true` only if your optimizer calls `value_at_changes` with the indices of the coordinates it changed, which lets the model reuse cached kernel matrices, and
- `std::expected<OptimizerResult, GprError> optimize(Objective& obj, std::span<const double> initial_params) const`.

The model hands you the same objective the built-in optimizers see. The one below perturbs the best point and keeps improvements, using `LogBounds`, `Xoshiro256PlusPlus` and `OptimizerResult`:

```{literalinclude} /../examples/optimizers.cpp
:language: cpp
:start-after: // [custom-optimizer]
:end-before: // [end]
:dedent: 4
```

It reaches an NLML of $-14.49$ in the comparison table above, close to the $-14.56$ of the gradient-based optimizers. Use it like a built-in: `Gpr<RandomSearch>(kernel, RandomSearch{})`.

:::{note}
The model passes your optimizer a value-only `Objective` (`value` and `value_at_changes`).
:::

To report that your optimizer stopped before meeting its own stopping test but still found a usable point, return the best point with `converged = false`, as the built-in optimizers do; `fit` then succeeds. To make `fit` fail instead, return `std::unexpected(GprError::optimization_not_converged(iterations))` (or any other `GprError`); `fit` returns that error unchanged, see {doc}`handle-errors`.

Check the points your optimizer proposes with `LogBounds::validate_log_params` (or draw them with `sample_log_uniform`) so they stay strictly inside the open bounds; a point outside them is rejected by the objective with an error such as `GprErrorCode::InvalidInterval`.

## API summary

| Symbol | Purpose |
|---|---|
| `NelderMead` | simplex search; `with_max_iterations`, `with_tolerance`, `with_restarts`, accessors, `optimize`, `operator==` |
| `FastSimulatedAnnealing` | annealing; `with_max_iterations`, `with_initial_temperature`, `with_cooling_rate`, `with_seed`, `with_boundary_policy`, `with_restarts`, accessors, `optimize`, `operator==` |
| `BoundaryPolicy` | `Clamp` or `Reflect` for out-of-bounds annealing proposals |
| `Fixed` | evaluates once; `optimize`, `operator==` |
| `Objective` | value-only objective interface: `dim`, `value`, `value_at_changes`, `notify_candidate_accepted`, `fill_intervals` |
| `OptimizerResult` | `params`, `value`, `iterations`, `converged`, `operator==` |
| `RestartConfig` | `count`, `seed`, `operator==` |
| `OptimizerTraits` | `uses_change_indices` of an optimizer type |
| `LogBounds` | log-space bounds and the $\theta \leftrightarrow z$ map (members in the table above) |

The generated reference is in [the optimizer API reference](../reference/api/optimizer.md).
