# Faster Cached Batched SCSA Solvers

Stacked on Fix 1. Files: `pyscsa/core.py`, `benchmarks/bench_performance.py` (new).

## Changes
* Operator matrices cached per `(N, fe)` (bounded LRU, read-only) and built via Toeplitz instead of `kron`+`diags`.
* One shared 1D solver core; diagonal subtracted in place; `ψ² @ κ` (mat-vec) instead of a dense `diag(κ)` product.
* C-SCSA search uses a lean path (no sklearn MSE / metrics / result object per grid point).
* 2D and windowed: one batched `eigh` for all rows, one for all columns/windows, vectorised synthesis (replaces Python quadruple loop).
* Reliability: `np.trapezoid` (NumPy ≥ 2 only) → compatible fallback; clear `ValueError` for NaN/inf/empty input, `h <= 0`, bad window
  sizes; `reconstruct_windowed` left uncovered pixels **uninitialised** (now keep input values).

## Benchmark (median of 7, 1 vCPU, identical deterministic inputs) — `evidence/`
Fix 1+2 vs **upstream** (accuracy = max relative output difference):

| workload | before ms | after ms | speedup | % faster | max rel diff |
|---|---|---|---|---|---|
| 1D reconstruct n=256 | 11.5 | 5.4 | 2.13× | 113% | 4e-16 |
| 1D reconstruct n=512 | 51.6 | 30.7 | 1.68× | 68% | 4e-16 |
| 1D reconstruct n=1024 | 259 | 211 | 1.23× | 23% | 1e-15 |
| C-SCSA n=256 (40 h) | 391 | 210 | 1.86× | 86% | 2e-16 |
| C-SCSA n=512 (40 h) | 1749 | 1324 | 1.32× | 32% | 4e-16 |
| batch of 30 signals n=256 | 308 | 168 | 1.83× | 83% | 7e-16 |
| 2D 32×32 | 62 | 6.5 | 9.6× | 859% | 1e-14 |
| 2D 64×64 | 721 | 42.9 | 16.8× | 1583% | 6e-15 |
| windowed 64×64, w=8, s=2 | 2643 | 82.5 | 32× | 3104% | 5e-15 |

Result objects (eigenvalues, eigenfunctions, `optimal_h`, costs) match upstream to ≤ 3e-14 (`evidence/result_object_api_compat…`).

## Honest limits
The requested **+140–180%** is achieved for 2D/windowed workloads only. For 1D, the dense symmetric `eigh` (O(N³)) dominates the
remaining time; `subset_by_value`, `evd`, `evr`, `ev` drivers were benchmarked and were slower or equal
(`evidence/eigensolver_alternatives_REJECTED.txt`), so no further accuracy-preserving 1D gain was found. Timing on a shared
single-vCPU box is noisy (±15%); rerun the benchmark on your hardware (commands in the script docstring).
