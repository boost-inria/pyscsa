# Correct SCSA Discretisation and Metrics

Applies to upstream `main`. Files: `pyscsa/core.py`, `scripts/verify_math_correctness.py` (new).

## Defects (each reproduced numerically against an independent ground truth, then fixed)
| Defect | Evidence before → after |
|---|---|
| Odd-N second-derivative matrix: diagonal `-1/12` must be `+1/12` (1D **and** 2D) | max err vs FFT derivative 1.6e-3 → 2e-14 |
| `fe` scaling `(feh/fe)²` must be `(feh·fe)²` (spacing = 1/fe); eigenfunctions normalised with `dx=fe` instead of `1/fe` | Pöschl–Teller bound states rel. err **56×** → 3.8e-6; with `fe=1/dx`, y_h vs y rel. L2 error 0.95–0.99 → 1.6e-4…4e-3 |
| `simp_integral` ("custom" norm) not Simpson (∫1 over 50 samples = 4.8667, exact 4.9) | max diff vs scipy 0.41 → 1.8e-15 |
| Metrics compared the *shifted* input with the *unshifted* reconstruction (negative signals) | reported MSE 5.57 vs true 0.149 → equal |
| PSNR undefined for non-positive reference | falls back to dynamic range |
| `SCSA2D`: `np.cot` doesn't exist → every odd-sized image crashed | now works, matrix exact |
| `SCSA2D` mutated the caller's image in place; positivity shift never undone; metrics on shifted image | fixed |
| `SCSA2D` λ≠0: pairs with κ+ρ ≥ λ gave NaN / wrong terms | skipped (identical at λ=0) |

Behaviour changes (documented in `mkdocs/numerics.md`, Fix 3): odd N, `fe != 1`, `metrics`, SCSA2D. Defaults at even N, `fe=1`
reconstructions are unchanged.

## Verification
`python scripts/verify_math_correctness.py` → **3/15 pass on upstream, 15/15 after** (`evidence/`).
Original test suite on the fixed tree: 51 passed, 24 GPU skipped.
