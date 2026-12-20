---
name: publish-review
description: >-
  Review cxxgpr-lite's Japanese README, public C++23 headers, Japanese Doxygen
  comments, and third-party license notices before release tagging or packaging.
---

# Publish review

Run this review before creating a release tag or distributing a package (`REL-2`), and whenever `include/cxxgpr/**/*.hpp`, `README.md`, or `THIRD_PARTY_NOTICES.md` changes for public release.

Require all repository quality gates to pass before approving:

- `just gate`
- `just format-check`
- `just lint`
- `just lint-python`
- `just trace-check`
- `just arch-check`
- `just doc-check`
- `just docs`
- `just docs-coverage`
- `just results-check`

## Read first

- `.agents/rules/publish.mdc`
- `.agents/rules/dev-docs.mdc`
- `.agents/rules/api-contract.mdc`
- `docs/internal/quality/quality-plan.md` (`QA-09`)
- `.agents/skills/natural-japanese/SKILL.md` (`score` mode, for inspecting Japanese prose in `README.md` and `docs/ja/`)

Do not restate those rules here; audit every public surface directly against them.

## Surfaces to audit

1. `README.md` (Japanese entry point) and `docs/ja/`
2. `LICENSE` (Apache-2.0) and `THIRD_PARTY_NOTICES.md` against `vcpkg.json` and `CMakeLists.txt`
3. Every public header under `include/cxxgpr/**/*.hpp` and its Doxygen comments

Internal planning and specification documents (`docs/internal/design.md`, `docs/internal/persist-format.md`, `docs/internal/roadmap.md`, `docs/internal/adr/`, `docs/internal/quality/`) and `detail` implementation symbols are excluded from the external-reader restrictions below.

## Fail criteria

Read as a C++23 library user who only sees the repository landing page, build files, and `include/cxxgpr/` headers without opening the issue tracker. Reject the release review if any of the following holds:

1. **Third-party or internal header leakage**: Any file under `include/cxxgpr/**/*.hpp` includes `<mkl.h>`, `<cblas.h>`, `<Eigen/...>`, `<nlohmann/...>`, `<omp.h>`, any `detail/` header, or any path under `src/`.
2. **Internal tracking IDs or local paths exposed**: Public Doxygen comments in `include/cxxgpr/**/*.hpp` or `README.md` contain internal spec/roadmap/issue identifiers (`REQ-*`, `DES-*`, `FMT-*`, `QA-*`, `M*-*`, `#N`) or hardcoded local filesystem paths (`C:\Users\...`, `/home/...`).
3. **Missing or commandless Doxygen comments**: Any C++ file (`include/cxxgpr/**/*.hpp`, `src/**/*.{hpp,cpp}`, `tests/**/*.{hpp,cpp}`, `benchmarks/**/*.cpp`, `qa/**/*.cpp`) lacks `/// @file` / `/// @brief`, or any type, enum, enumerator, member, function, or test lacks `///` Doxygen documentation with `@brief` (plus `@tparam`, `@param[in]`/`@param[out]`/`@param[in,out]` with explicit direction tags, and `@return` where applicable).
4. **API contract inaccuracy**: Documentation contradicts actual API signatures or contracts, including:
   - Column-major (`column-major`) storage layout for matrices passed via `std::span<const double>` (`x`, `n_rows`, `n_cols`);
   - `Gpr::fit(...)` and `Gpr::factor(...)` being `const` member functions returning `[[nodiscard]] std::expected<FittedGpr<O>, GprError>` without throwing exceptions across the API boundary and leaving `*this` and output arguments unchanged on failure;
   - `GaussianLikelihood` noise variance handling and `0.x` pre-1.0 API stability expectations.
5. **Out-of-scope claims**: `README.md`, `docs/ja/`, or public headers claim support for out-of-scope models (`Sgpr`, `Svgp`, `OnlineGpr`) or omitted full-`cxxgpr` components (`Lbfgs`, `TrustRegion`, `CustomKernel`, `DoublePrecision`/`SinglePrecision`, `OpenBLAS`/`Eigen`) as if shipped in `cxxgpr-lite`.
6. **README drift or unnatural Japanese**: `README.md` or `docs/ja/` diverges from actual build steps or code examples; relative links are broken; unverified benchmark/accuracy claims appear without source attribution; or Japanese prose fails the `natural-japanese` skill criteria.
7. **License and notice mismatch**: `LICENSE` is not Apache-2.0, or `THIRD_PARTY_NOTICES.md` disagrees with the dependencies in `vcpkg.json` and `CMakeLists.txt`.

## Report

For each failure, state the file path, the offending text, the violated rule, and why an external C++ user is misled or blocked. Fix all findings before tagging or packaging a release.
