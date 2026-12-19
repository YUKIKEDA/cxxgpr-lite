# 0001: Rename legacy `eigen_llt.*` keys to `cholesky_llt.*` in the `numeric-canary` MSVC baseline

- Date: 2026-12-19
- Issue: N/A
- Pull request: #4
- Cause category: bug fix
- Specification IDs: QA-04, QA-06
- Approval: YUKIKEDA (2026-12-19)

## Cause

When the Eigen dependency was removed and `qa/numeric_canary/main.cpp` switched its standalone $5 \times 5$ Cholesky probe metric names from `eigen_llt.{half_log_det,alpha0,alpha_norm2}` to `cholesky_llt.{half_log_det,alpha0,alpha_norm2}`, the certified Windows baseline file `qa/baselines/numeric-canary/windows-x64-msvc19.51.json` retained the old `eigen_llt.*` keys. As a result, `tools/qa/results.py check --case numeric-canary` reported three missing and three unexpected keys even though the IEEE-754 hexfloat values themselves were bit-for-bit identical.

## Impact

| Case | Platform | Quantity | Before | After | Relative change |
|---|---|---|---|---|---|
| `numeric-canary` | `windows-x64-msvc19.51` | `cholesky_llt.half_log_det` (renamed from `eigen_llt.half_log_det`) | `-0x1.46826908b20c6p-1` | `-0x1.46826908b20c6p-1` | `0` (0 ULP, key rename only) |
| `numeric-canary` | `windows-x64-msvc19.51` | `cholesky_llt.alpha0` (renamed from `eigen_llt.alpha0`) | `0x1.3fad4f0ce04e8p+1` | `0x1.3fad4f0ce04e8p+1` | `0` (0 ULP, key rename only) |
| `numeric-canary` | `windows-x64-msvc19.51` | `cholesky_llt.alpha_norm2` (renamed from `eigen_llt.alpha_norm2`) | `0x1.554d904a7c1ffp+5` | `0x1.554d904a7c1ffp+5` | `0` (0 ULP, key rename only) |

## Tolerance comparison and validity against the numerical budget

All 15 IEEE-754 binary64 hexfloat values in `numeric-canary` are unchanged (`0` ULP difference). Only the three metric key names were aligned with `qa/numeric_canary/main.cpp`.

## Impact on shipped versions and existing models

None. `numeric-canary` is an internal toolchain qualification probe (`QA-06`) and does not alter library numerical outputs or persisted `config.json` / `model.safetensors` artifacts.

## What was verified

- Verified that `qa/numeric_canary/main.cpp` emits `cholesky_llt.half_log_det`, `cholesky_llt.alpha0`, and `cholesky_llt.alpha_norm2` with identical arithmetic.
- Verified `tools/qa/results.py --self-test` and baseline schema/key agreement.
