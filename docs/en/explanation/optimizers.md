# How the optimizers work

This page explains what cxxgpr-lite's optimizers are asked to solve, how the problem is reshaped so that unconstrained algorithms can solve it, and how each of the three derivative-free optimizers works, at the level you need to predict their behaviour and choose between them. It does not tell you how to configure them; {doc}`../how-to/choose-optimizer` does. The likelihood itself is derived in {doc}`gaussian-processes`.

## The problem

Fitting a Gaussian process means choosing hyperparameters $\boldsymbol\phi$, which collect the kernel parameters and the noise variance $\sigma_n^2$. cxxgpr chooses them by maximum marginal likelihood, which is the same as minimizing the negative log marginal likelihood

$$
\mathcal{L}(\boldsymbol\phi) = \tfrac12\,\mathbf{y}^\top K_y^{-1}\mathbf{y} + \tfrac12\log\lvert K_y\rvert + \tfrac n2\log 2\pi,
\qquad K_y = K_{\boldsymbol\phi} + \sigma_n^2 I.
$$

Three properties of $\mathcal{L}$ shape every design decision below.

- **It is expensive.** Each evaluation factors an $n \times n$ matrix, which costs $O(n^3)$. An optimizer that needs fewer evaluations or skips unchanged kernel terms is worth more than one that is cheap per step.
- **It is smooth but not convex.** Different starting points can lead to different local minima, for example one that explains the data with a long length scale and low noise and another with a short length scale and high noise. No local method can promise the global minimum.
- **Its parameters are positive and span orders of magnitude.** Length scales, signal variances and noise variances are all positive, and the useful values range from $10^{-3}$ to $10^{3}$.

cxxgpr-lite evaluates the exact negative log marginal likelihood $\mathcal{L}$ without computing analytical gradients or Hessians, pairing it with self-contained derivative-free optimizers.

## Reshaping the problem: two coordinate changes

The optimizers do not search the positive orthant directly. The parameters pass through two changes of variable, so that the solvers see an unconstrained problem whose axes have comparable scale.

```{mermaid}
flowchart LR
    A["user parameters<br/>p in (lo, hi)"] -- "log" --> B["log parameters<br/>theta in (log lo, log hi)"]
    B -- "bounded logit" --> C["unconstrained<br/>z in R^d"]
    C -- "optimizer works here" --> C
```

**Logarithm.** The objective is a function of $\theta_i = \log p_i$. Positivity is automatic, and a step of a given size means the same *relative* change whatever the scale of the parameter. Gradients with respect to $\theta_i$ are the natural sensitivities for scale parameters.

**Bounded logit.** Each parameter has an open interval $(lo_i, hi_i)$ in user units. In log space this is $(\ell_i, u_i)$ with $\ell_i = \log lo_i$, $u_i = \log hi_i$ and width $w_i = u_i - \ell_i$. `NelderMead` operates on an unconstrained variable, so $\theta_i$ is written as a scaled sigmoid of $z_i$:

$$
\theta_i = \ell_i + w_i\,s_i, \qquad s_i = \frac{1}{1 + e^{-4 z_i / w_i}}, \qquad
z_i = \frac{w_i}{4}\log\frac{p_i}{1 - p_i},\quad p_i = \frac{\theta_i - \ell_i}{w_i}.
$$

The factor $4/w_i$ is chosen so that the map has unit slope at the midpoint of the interval:

$$
\frac{d\theta_i}{dz_i} = 4 s_i (1 - s_i), \qquad \left.\frac{d\theta_i}{dz_i}\right|_{z_i = 0} = 1.
$$

Near the middle of each interval, a step of length one in $z$ is a step of length one in $\theta$, regardless of how wide the interval is. Without that normalization a very wide interval such as $(10^{-5}, 10^5)$ would make the sigmoid nearly flat and the problem badly scaled. Close to a bound the slope tends to zero, so the optimizer is slowed down before it can reach the boundary, and the result is always strictly inside the interval.

`LogBounds` implements these forward and inverse coordinate maps between $\theta$ and $z$.

Two optimizers deviate: `FastSimulatedAnnealing` works directly in $\theta$ and handles the interval itself, and `Fixed` does not move at all.

## Nelder–Mead

`NelderMead` is derivative-free: it uses only values of $\mathcal{L}$. It maintains a simplex of $d + 1$ points in $z$-space, the vertices of a $d$-dimensional triangle. In each iteration it reflects the worst vertex through the centroid of the others, and depending on how the new point compares it expands further, contracts toward the centroid, or shrinks the whole simplex toward the best vertex. cxxgpr uses the standard coefficients: reflection 1, expansion 2, contraction 0.5 and shrink 0.5. The first simplex is built around the start by moving each coordinate by 5% (or by $0.25$ for a coordinate near zero). It stops when the spread of values across the simplex and the simplex diameter are both below the tolerance. Its `converged` therefore means that the simplex has collapsed, not that the gradient is small: in a scan of 3000 starts on a three-parameter problem, 2 converged runs had a projected gradient of about $1.5 \times 10^{-4}$.

What to expect: robust, simple, and requires only function evaluations, making it well suited to low- to moderate-dimensional hyperparameter spaces. The evaluation count grows with the number of parameters, and it is still a local method: the result depends on the starting simplex.

## Fast simulated annealing

`FastSimulatedAnnealing` is stochastic and global in intent. It works in the log parameters $\theta$ directly. In iteration $k$ it cycles to one coordinate and proposes a heavy-tailed move,

$$
\theta_j' = \theta_j + T_k \tan\bigl(\pi(u - \tfrac12)\bigr), \qquad u \sim \mathcal{U}(0, 1),
$$

a Cauchy step whose scale is the current temperature $T_k$. The Cauchy distribution has heavy tails, so most steps are small but occasional steps are large; that is what lets the search leave a local basin. A proposal outside the interval is clamped to just inside it (`BoundaryPolicy::Clamp`) or reflected back (`BoundaryPolicy::Reflect`). The move is accepted by the Metropolis rule: always if it lowers $\mathcal{L}$, and with probability $e^{-\Delta\mathcal{L}/T_k}$ if it raises it. The temperature follows Ingber's exponential schedule

$$
T_k = T_0\,\exp\!\bigl(-c\,(k/K)^{1/d}\bigr),
$$

where $K$ is the iteration budget, $d$ the number of parameters, $T_0$ the initial temperature and $c$ the cooling rate. Early on, uphill moves are accepted often and the search explores; as $T_k$ falls it behaves more and more like a descent. The optimizer returns the best point it visited, not the last one. A proposal whose evaluation fails or is not finite is skipped.

Because each proposal changes exactly one coordinate, the optimizer reports which coordinates changed through `Objective::value_at_changes`. The GP objective uses this to recompute only the kernel terms affected by the change, which makes a sum kernel much cheaper per proposal. This is the reason `FastSimulatedAnnealing` declares `uses_change_indices = true`.

What to expect: it uses its whole budget, lands near the minimum rather than on it, and needs hundreds to thousands of evaluations. It has no convergence test, so `converged` is `true` once the budget is spent. It is a good first stage for a rough surface, or a source of a starting point for a local optimizer.

## Fixed

`Fixed` runs no search. It validates the bounds and the starting point, evaluates the objective once, and returns the starting point with zero iterations. It exists so the same `Gpr` code path serves a model whose hyperparameters you already know.

## Restarts and determinism

Every optimizer except `Fixed` can restart. After the run from your starting point, it draws `count` further starting points uniformly in the log-space box,

$$
\theta_i \sim \mathcal{U}(\ell_i, u_i),
$$

from a seeded `Xoshiro256PlusPlus` generator, runs from each, and returns the run with the lowest finite objective. A run that fails is skipped. Because the generator is seeded and the solvers are deterministic, the whole procedure is reproducible, including bit for bit: the same seed gives identical results. `FastSimulatedAnnealing` also draws its own random numbers, seeded by `with_seed`; each run adds its run index to the seed so that restarts explore different trajectories yet remain reproducible.

Restarts cost proportionally more and help most when the likelihood has several basins. They do not help when the problem is a plateau; a better start does.

## Why three optimizers

No single derivative-free algorithm dominates, because the trade-offs are real:

| | Global exploration | Incremental term cache | Typical evaluations | Best for |
|---|---|---|---|---|
| `NelderMead` | no (add restarts) | no | tens to hundreds | Local refinement with low to moderate parameter count |
| `FastSimulatedAnnealing` | yes | yes (`uses_change_indices`) | hundreds to thousands | Multi-modal surfaces, sum kernels, global exploration |
| `Fixed` | no | n/a | one | Evaluating/factoring known hyperparameters |

```{mermaid}
flowchart TD
    Q{"Hyperparameters known?"} -- yes --> F["Fixed"]
    Q -- no --> G{"Many local minima or rough surface?"}
    G -- no --> N["NelderMead (with optional restarts)"]
    G -- yes --> FSA["FastSimulatedAnnealing (optionally polish with NelderMead)"]
```

The library keeps all three self-contained so that none of them depends on an external optimization package, and so that an optimizer's behaviour is the same on every platform.

## Limits worth knowing

- **Local minima are real.** The reported optimum is a local one unless restarts or annealing found a better basin. Compare the final negative log marginal likelihood across runs.
- **`converged` is the algorithm's own test.** For `NelderMead` it means that the simplex collapsed within the tolerance; `FastSimulatedAnnealing` and `Fixed` always report `true`. A run that exhausts its budget reports `false` but still returns the best point found.
- **Noise can be driven to its lower bound.** On noise-free data the optimizer may push $\sigma_n^2$ to the lower end of its interval. That is a property of the data, not a failure; widen or fix the interval if you need a floor.
- **The bounds are a model assumption.** A minimum that lies outside an interval cannot be found. If a fitted parameter sits at an interval end, widen the interval or reconsider the kernel.
