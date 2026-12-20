# Architecture and module dependency boundaries

This document defines the layered structure of `cxxgpr` (`cxxgpr-lite`) and the permitted dependency directions between modules. The static architecture check (`just arch-check` / `tools/qa/arch_check.py`) treats the table below as the canonical source and verifies the `#include` graph against it.

## Layer diagram

```mermaid
flowchart TB
  CORE["core (errors, views, rng, intervals, likelihood, build_info)"]
  PREC["precision (mixed-precision IR engine)"]
  LIN["linalg (oneMKL RFP Cholesky, solves, OpenMP helpers)"]
  XFM["transform (input/target maps, pipelines)"]
  KERN["kernel (10 leaves, Spec/Compiled, Distance slots, SIMD exp)"]
  WS["workspace (WorkspaceCore, FitBuffers, QueryWorkspace, LeafCache)"]
  OPT["optimizer (Objective, NelderMead, FSA, Fixed)"]
  GPR["gpr (Gpr, FittedGpr, DistanceGpr, MLL, predict, LOO)"]
  PER["persist (config.json, model.safetensors, mmap, PersistRegistry)"]

  CORE --> PREC
  CORE --> LIN
  PREC --> LIN
  CORE --> XFM
  CORE --> KERN
  PREC --> KERN
  LIN --> KERN
  CORE --> WS
  PREC --> WS
  LIN --> WS
  KERN --> WS
  CORE --> OPT
  CORE --> GPR
  PREC --> GPR
  LIN --> GPR
  XFM --> GPR
  KERN --> GPR
  WS --> GPR
  OPT --> GPR
  CORE --> PER
  PREC --> PER
  LIN --> PER
  XFM --> PER
  KERN --> PER
  WS --> PER
  OPT --> PER
  GPR --> PER
```

An arrow `A --> B` means "B may depend on A". The graph is a DAG; cycles and reverse references are forbidden.

## Permitted dependency matrix

`tools/qa/arch_check.py` reads the `ARCH-MODULE-DEPS` table below and checks that every public and internal `#include "cxxgpr/<dep>/..."` of each module is within its permitted set.

| Module | Permitted direct dependencies | Description |
|---|---|---|
| `core` | (none) | Lowest layer. Error types, view types, checked arithmetic, random numbers, `GaussianLikelihood`, build information |
| `precision` | `core` | Mixed-precision iterative-refinement convergence test and `RefineSystem` engine |
| `linalg` | `core`, `precision` | Intel oneMKL RFP Cholesky factorization, triangular solves, OpenMP helpers |
| `transform` | `core` | Pre-fit and post-fit transforms for inputs and targets, and custom bases |
| `kernel` | `core`, `precision`, `linalg` | Kernel specifications, compiled trees, supplied squared-distance slots, inline SIMD exponential |
| `workspace` | `core`, `precision`, `linalg`, `kernel` | Pre-allocated RFP buffers, distance caches, leaf caches, MLL & inference |
| `optimizer` | `core` | Value-only objective interface, logit transform, and derivative-free optimization solvers |
| `gpr` | `core`, `precision`, `linalg`, `transform`, `kernel`, `workspace`, `optimizer` | Exact GPR and supplied-distance GPR fitting, prediction, NLML, and LOO integration |
| `persist` | `core`, `precision`, `linalg`, `transform`, `kernel`, `workspace`, `optimizer`, `gpr` | Model serialization and deserialization, and `mmap` loading |

## Third-party header isolation boundaries

A file that violates any of the following boundaries fails `just arch-check` immediately.

1. **Public-header non-exposure boundary (`include/cxxgpr/**`)**:
   - Must not `#include` external BLAS/LAPACK headers (`<cblas.h>`, `<mkl.h>`, `<mkl_*.h>`), `<Eigen/...>`, `<nlohmann/...>`, or `<omp.h>`.
   - User-defined persistent state goes through a lightweight JSON string or a dedicated abstraction, and `nlohmann::json` types never appear in the public API.
   - Must not `#include` non-public headers under `detail/` or files on the `src/` side.
2. **Internal implementation layer (`src/<module>/**`)**:
   - `<Eigen/...>` headers are prohibited across the entire repository.
   - Only the implementation `.cpp` files of `linalg`, `kernel`, `workspace`, and `gpr` (and private headers inside `src/`) may use OpenMP (`<omp.h>`).
   - Only the implementation `.cpp` files of `linalg` (specifically `src/linalg/blas_backend.cpp`) may include `<cblas.h>` / `<mkl.h>` / `<mkl_*.h>`.
   - Only the implementation `.cpp` files of `persist` (and private headers inside `src/persist/`) may use `<nlohmann/json.hpp>`. The one exception is `src/core/build_info.cpp`, which is allowed to do so for the provenance JSON output of `QA-06`.
3. **Tests and benchmarks (`tests/**`, `benchmarks/**`)**:
   - `tests/` exercises the public product API in principle. Files such as `tests/support/allocation_audit.hpp` audit C++ heap allocations (`operator new`) inside hot-path scopes.
