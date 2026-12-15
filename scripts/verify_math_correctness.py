#!/usr/bin/env python
"""
Independent numerical verification of the SCSA discretisation and metrics.

Every check compares the library against a *ground truth that does not come
from the library*: an FFT-based spectral derivative, closed-form Simpson
integrals, and the analytic spectrum of the Poschl-Teller potential
(-h^2 psi'' - A sech^2(x) psi = lambda psi,  lambda_n = -h^2 (l - n)^2 with
l(l+1) = A/h^2).

Run:  python scripts/verify_math_correctness.py
Exit status is non-zero if any check fails.
"""
import sys
import warnings

import numpy as np
from scipy.integrate import simpson

from pyscsa import SCSA1D, SCSA2D
from pyscsa.core import simp_integral

warnings.simplefilter("ignore")
results = []


def check(name, fn):
    try:
        passed, detail = fn()
    except Exception as exc:                       # a crash is a failed check
        passed, detail = False, f"raised {type(exc).__name__}: {exc}"
    results.append(passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}  [{detail}]")


def fft_second_derivative_matrix(n):
    """Exact periodic spectral d^2/dk^2 matrix with respect to the sample index."""
    k = np.fft.fftfreq(n, d=1.0 / n)
    if n % 2 == 0:
        k[n // 2] = n // 2
    F = np.fft.fft(np.eye(n), axis=0)
    return np.real(np.fft.ifft(-(k[:, None] ** 2) * F, axis=0)) * (2 * np.pi / n) ** 2


def poschl_teller(h, A):
    l = 0.5 * (-1 + np.sqrt(1 + 4 * A / h ** 2))
    return np.sort([-h ** 2 * (l - n) ** 2 for n in range(int(np.ceil(l))) if l - n > 0])


# 1. quadrature ---------------------------------------------------------------
def _simpson_vs_scipy():
    rng = np.random.default_rng(0)
    worst = max(np.max(np.abs(simp_integral(y, 0.1) - simpson(y, dx=0.1, axis=0)))
                for y in (rng.random((n, 3)) for n in range(2, 60)))
    return worst < 1e-12, f"max |diff| over n=2..59: {worst:.2e}"


def _simpson_constant():
    val = simp_integral(np.ones((50, 1)), 0.1)[0]
    return abs(val - 4.9) < 1e-12, f"integral of 1 over 50 samples = {val:.10f} (exact 4.9)"


check("simp_integral agrees with scipy.integrate.simpson", _simpson_vs_scipy)
check("simp_integral integrates a constant exactly", _simpson_constant)

# 2. discretised operator ----------------------------------------------------
for n in (64, 65, 100, 101):
    def _d2(n=n):
        err = np.max(np.abs(SCSA1D()._create_delta_matrix(n, 1.0) - fft_second_derivative_matrix(n)))
        return err < 1e-10, f"max |D2 - exact| = {err:.2e}"
    check(f"second-derivative matrix exact for n={n} ({'odd' if n % 2 else 'even'})", _d2)

for M in (16, 17, 33):
    def _d2_2d(M=M):
        err = np.max(np.abs(SCSA2D()._create_diff_matrix_2d(M) - fft_second_derivative_matrix(M)))
        return err < 1e-10, f"max |D2 - exact| = {err:.2e}"
    check(f"2D difference matrix exact for M={M} ({'odd' if M % 2 else 'even'})", _d2_2d)

# 3. physics: bound-state spectrum with a non-trivial sampling frequency ----------
for N in (512, 513):
    def _spectrum(N=N):
        L = 40.0
        dx = L / N
        x = (np.arange(N) - N // 2) * dx
        A, h = 2.0, 0.5
        s = SCSA1D(fe=1.0 / dx)
        D = s._create_delta_matrix(N, fe=1.0 / dx)
        ev = np.sort(np.linalg.eigvalsh(-(h ** 2) * D - np.diag(A / np.cosh(x) ** 2)))
        ex = poschl_teller(h, A)
        ev = ev[ev < 0][: len(ex)]
        if len(ev) < len(ex):
            return False, f"found {len(ev)} bound states, expected {len(ex)}"
        err = np.max(np.abs(ev - ex) / np.abs(ex))
        return err < 1e-4, f"max relative eigenvalue error = {err:.2e}"
    check(f"Poschl-Teller bound states, fe=1/dx, N={N}", _spectrum)

# 4. metrics ------------------------------------------------------------------
def _metrics_1d():
    x = np.linspace(-10, 10, 200)
    sig = -2 / np.cosh(x) ** 2
    r = SCSA1D().reconstruct(sig, h=0.3)
    true = np.mean((sig - r.reconstructed) ** 2)
    return abs(r.metrics["mse"] - true) < 1e-14, f"reported MSE {r.metrics['mse']:.4g}, true {true:.4g}"


check("1D metrics measured against the caller's (unshifted) signal", _metrics_1d)

# 5. 2D ------------------------------------------------------------------------
def _odd2d():
    im = np.random.default_rng(1).random((11, 11))
    return SCSA2D(gmma=2.0).reconstruct(im, h=0.5).reconstructed.shape == (11, 11), "11x11 image"


def _mutation():
    im = np.random.default_rng(1).random((12, 12)) - 0.5
    im0 = im.copy()
    SCSA2D(gmma=2.0).reconstruct(im, h=0.5)
    return np.array_equal(im, im0), "input array unchanged"


def _shift():
    im = np.random.default_rng(1).random((12, 12)) - 0.3      # min is about -0.3
    ref = im.copy()                                            # keep a pristine reference
    r = SCSA2D(gmma=2.0).reconstruct(im, h=0.3)
    err = abs(r.reconstructed.mean() - ref.mean())
    return err < 0.15, f"|mean(recon) - mean(input)| = {err:.3f} (positivity shift was {-ref.min():.3f})"


check("2D reconstruction works for odd image size", _odd2d)
check("2D reconstruction does not mutate its input", _mutation)
check("2D reconstruction restores the positivity shift", _shift)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
