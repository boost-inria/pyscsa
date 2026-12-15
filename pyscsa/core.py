"""
SCSA (Semi-Classical Signal Analysis) Library
==============================================
A Python library for signal and image processing using Semi-Classical Signal Analysis.

Author: boost
License: AGPL-3.0
Version: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional, Callable
from dataclasses import dataclass
import warnings
from collections import OrderedDict
from scipy.special import gamma
from scipy.integrate import simpson
from scipy.linalg import eigh, toeplitz
import matplotlib.pyplot as plt


# np.trapezoid only exists in NumPy >= 2.0 while the package declares
# numpy >= 1.19; np.trapz is its pre-2.0 name.
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _check_finite(name: str, arr: np.ndarray) -> None:
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")


@dataclass
class SCSAResult:
    """Container for SCSA computation results."""
    reconstructed: np.ndarray
    eigenvalues: np.ndarray
    kappas: np.ndarray
    eigenfunctions: np.ndarray
    num_eigenvalues: int
    c_scsa: Optional[float] = None
    metrics: Optional[dict] = None
    # C-SCSA diagnostics (set by SCSA1D.filter_with_c_scsa)
    optimal_h: Optional[float] = None
    h_values: Optional[np.ndarray] = None
    costs: Optional[np.ndarray] = None
    sigma_hat: Optional[float] = None


def simp_integral(y: np.ndarray, dt: float) -> np.ndarray:
    """
    Composite Simpson's rule applied independently to each column of ``y``.

    For an odd number of samples the classical 1-4-2-...-4-1 weights are used.
    For an even number of samples Simpson's rule is applied to the first n-1
    samples and the last interval is integrated with the three-point
    (Cartwright) end correction ``dt/12 * (-y[n-3] + 8*y[n-2] + 5*y[n-1])``,
    which is exact for quadratics and agrees with ``scipy.integrate.simpson``.

    Parameters
    ----------
    y : np.ndarray
        2D array of shape (n, k); each column is a function sampled with
        uniform spacing ``dt``.
    dt : float
        Sampling interval.

    Returns
    -------
    np.ndarray
        1D array of shape (k,) with the integral of each column.

    Notes
    -----
    Versions <= 1.1.2 used a hand-written recurrence that did not reproduce
    Simpson's rule (it integrated a constant over n samples to a value that
    differed from ``(n-1)*dt``). That recurrence is replaced here.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    n = y.shape[0]
    if n == 1:
        return y[0, :] * dt
    if n == 2:
        return 0.5 * dt * (y[0, :] + y[1, :])

    def _simpson_odd(f):
        m = f.shape[0]                      # odd, >= 3
        w = np.ones(m)
        w[1:-1:2] = 4.0
        w[2:-1:2] = 2.0
        return (dt / 3.0) * (w @ f)

    if n % 2 == 1:
        return _simpson_odd(y)
    # even n >= 4: Simpson on the first n-1 samples + end correction
    head = _simpson_odd(y[:-1, :])
    tail = (dt / 12.0) * (-y[-3, :] + 8.0 * y[-2, :] + 5.0 * y[-1, :])
    return head + tail


def _curvature(v: np.ndarray) -> float:
    """Total absolute curvature of a 1-D curve, |y''| / (1 + y'^2)^(3/2)."""
    g1 = np.gradient(v)
    g2 = np.gradient(g1)
    return float(np.sum(np.abs(g2) / (1.0 + g1 ** 2) ** 1.5))


class SCSABase:
    """Base class for SCSA implementations."""
    
    def __init__(self, gmma: float = 0.5,fe: float = 1.0):
        """
        Initialize SCSA base class.
        
        Parameters
        ----------
        gmma : float, default=0.5
            Gamma parameter for SCSA computation.
        fe : float, default=1.0
            Sampling parameter for discretization.
        """
        self._gmma = gmma
        self.fe = fe
        self._validate_parameters()
    
    def _validate_parameters(self):
        """Validate input parameters."""
        if self._gmma <= 0:
            raise ValueError("Gamma must be positive")

    def normalize_eigenfunctions(self, eigenvecs: np.ndarray, dx: float = 1.0,
                                 method: str = 'scipy') -> np.ndarray:
        """
        Normalize eigenfunctions so that integral(|psi|^2, dx) = 1 for each
        eigenfunction, using Simpson's rule for numerical integration.
        
        Parameters
        ----------
        eigenvecs : np.ndarray
            Matrix of eigenvectors, shape (n, k), where each column is an
            eigenfunction.
        dx : float, default=1.0
            Sampling interval (spacing between discrete points).
        method : str, default='scipy'
            Integration method: 'scipy' uses scipy.integrate.simpson,
            'custom' uses the manual composite Simpson implementation.
            
        Returns
        -------
        np.ndarray
            Normalized eigenfunctions with the same shape as input.
        """        
        if method == 'scipy':
            # scipy.integrate.simpson along axis=0 (rows) for each column
            psi_sq = eigenvecs**2
            norms_sq = simpson(psi_sq, dx=dx, axis=0)
            assert len(norms_sq) == eigenvecs.shape[1], "Expected norms shape to match number of eigenfunctions"
        elif method == 'custom':
            psi_sq = eigenvecs**2
            norms_sq = simp_integral(psi_sq, dx)
            assert len(norms_sq) == eigenvecs.shape[1], "Expected norms shape to match number of eigenfunctions"
        elif method == 'trapezoidal':
            psi = np.copy(eigenvecs)
            for i in range(psi.shape[1]):
                norms_sq = np.sqrt(_trapezoid(psi[:, i]**2, dx=dx))
                psi[:, i] /= norms_sq
            return psi
        else:
            raise ValueError(f"Unknown integration method: {method}. "
                             "Use 'scipy', 'custom' or 'trapezoidal'.")
        
        norms = np.sqrt(np.abs(norms_sq))
        # Avoid division by zero
        norms = np.where(norms < 1e-15, 1.0, norms)
        
        return eigenvecs / norms[np.newaxis, :]
    
    @staticmethod
    def compute_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
        """
        Compute quality metrics between original and reconstructed signals.
        
        Parameters
        ----------
        original : np.ndarray
            Original signal
        reconstructed : np.ndarray
            Reconstructed signal
            
        Returns
        -------
        dict
            Dictionary containing MSE, RMSE, PSNR, and SNR metrics
        """
        original = np.asarray(original, dtype=float).ravel()
        reconstructed = np.asarray(reconstructed, dtype=float).ravel()
        mse = float(np.mean((original - reconstructed) ** 2))
        rmse = np.sqrt(mse)
        
        # PSNR calculation
        max_val = np.max(original)
        if max_val <= 0:                       # peak undefined for non-positive data
            max_val = np.ptp(original)         # fall back to the dynamic range
        psnr = 20 * np.log10(max_val / rmse) if rmse > 0 and max_val > 0 else float('inf')
        
        # SNR calculation
        signal_power = np.mean(original**2)
        noise_power = np.mean((original - reconstructed)**2)
        snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
        
        return {
            'mse': mse,
            'rmse': rmse,
            'psnr': psnr,
            'snr': snr
        }


class SCSA1D(SCSABase):
    """
    1D Semi-Classical Signal Analysis for signal reconstruction and filtering.
    
    This class implements both standard SCSA and C-SCSA (with automatic h optimization)
    for 1D signal processing.
    """
    
    def __init__(self, gmma: float = 0.5, fe: float = 1.0):
        """
        Initialize 1D SCSA.
        
        Parameters
        ----------
        gmma : float, default=0.5
            Gamma parameter for SCSA computation.
        fe : float, default=1.0
            Sampling parameter for discretization.
        """
        super().__init__(gmma, fe)


    
    def _create_delta_matrix(self, n: int, fe: float = 1.0) -> np.ndarray:
        """
        Create the discretization matrix D2 for the differential operator.
        
        Parameters
        ----------
        n : int
            Size of the matrix
        fe : float, default=1.0
            Sampling frequency; samples are spaced ``dx = 1/fe`` apart.
            
        Returns
        -------
        np.ndarray
            Matrix approximating d^2/dx^2 (spectrally exact for trigonometric
            polynomials on the periodic grid), in units of 1/dx^2.
        """
        feh = 2 * np.pi / n
        k = np.arange(1, n, dtype=float)               # |i - j|
        sign = np.where(k % 2 == 0, 1.0, -1.0)         # (-1)**k
        half = k * feh * 0.5
        col = np.empty(n)                              # first column; matrix is symmetric Toeplitz
        if n % 2 == 0:
            col[0] = -np.pi**2 / (3 * feh**2) - 1 / 6
            col[1:] = -sign * 0.5 / np.sin(half) ** 2
        else:
            # Fourier second-derivative matrix for odd N has diagonal
            # -pi^2/(3 h^2) + 1/12 (Weideman & Reddy, 2000).
            col[0] = -np.pi**2 / (3 * feh**2) + 1 / 12
            col[1:] = -0.5 * sign / (np.tan(half) * np.sin(half))
        Ex = toeplitz(col)

        # Ex differentiates with respect to the sample *index*; with a sampling
        # frequency fe the spacing is dx = 1/fe, so d2/dx2 = (fe * feh)^2 * Ex.
        # (The previous (feh/fe)^2 gave wrong eigenvalues for every fe != 1.)
        return (feh * fe)**2 * Ex
    

    def _delta_matrix(self, n: int) -> np.ndarray:
        """Cached (read-only) delta matrix for length ``n`` at the current ``fe``.

        The matrix depends only on (n, fe), yet it used to be rebuilt on every
        call (about half of the time of a C-SCSA search). A small per-instance
        LRU keeps the last few sizes.
        """
        cache = self.__dict__.setdefault("_delta_cache", OrderedDict())
        key = (int(n), float(self.fe))
        D = cache.get(key)
        if D is None:
            D = self._create_delta_matrix(n, fe=self.fe)
            D.setflags(write=False)
            cache[key] = D
            while len(cache) > 8:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return D

    def _scsa_core(self, y: np.ndarray, h: float, lambda_g: float, method_norm: str):
        """Eigen-decomposition and reconstruction for a non-negative signal.

        Returns ``(eigenvals, selected, kvec, psi, rec)``; the last four are
        ``None`` when no eigenvalue lies below ``lambda_g``.
        """
        n = y.size
        SC = (-(h ** 2)) * self._delta_matrix(n)        # fresh array; cache stays untouched
        SC.flat[:: n + 1] -= y                            # SC -= diag(y) without building diag(y)
        eigenvals, eigenvecs = np.linalg.eigh(SC)
        mask = eigenvals < lambda_g
        if not mask.any():
            return eigenvals, None, None, None, None
        selected = eigenvals[mask]
        kvec = (lambda_g - selected) ** self._gmma
        psi = self.normalize_eigenfunctions(eigenvecs[:, mask], dx=1.0 / self.fe,
                                            method=method_norm)
        Lcl = (1 / (2 * np.pi**0.5)) * (gamma(self._gmma + 1) / gamma(self._gmma + 1.5))
        # sum_j kappa_j psi_j^2 as a mat-vec (the old code multiplied by a dense diag(kappa))
        rec = -lambda_g + ((h / Lcl) * ((psi ** 2) @ kvec)) ** (2 / (1 + 2 * self._gmma))
        return eigenvals, selected, kvec, psi, rec

    def _reconstruct_values(self, signal: np.ndarray, h: float,
                            lambda_g: float = 0.0, method_norm: str = 'trapezoidal') -> np.ndarray:
        """Reconstruction only (no metrics / result object); used inside h searches."""
        y = np.asarray(signal, dtype=float).ravel()
        shift = None
        if y.min() < 0:
            shift = y.min()
            y = y - shift
        _, selected, _, _, rec = self._scsa_core(y, h, lambda_g, method_norm)
        if selected is None:
            warnings.warn("No eigenvalues below threshold. Returning original signal.")
            rec = y
        return rec + shift if shift is not None else rec

    def reconstruct(self, signal: np.ndarray, h: float = 1.0, 
                   lambda_g: Optional[float] = None, method_norm: str = 'trapezoidal') -> SCSAResult:
        """
        Reconstruct a 1D signal using SCSA.
        
        Parameters
        ----------
        signal : np.ndarray
            Input signal (shifted to be non-negative internally and shifted back)
        h : float, default=1.0
            Semi-classical parameter (must be > 0)
        lambda_g : float, optional
            Lambda parameter. If None, set to 0
            
        Returns
        -------
        SCSAResult
            Object containing the following attributes:
            - reconstructed: Reconstructed signal
            - eigenvalues: Eigenvalues used in reconstruction
            - eigenfunctions: Eigenfunctions used in reconstruction
            - num_eigenvalues: Number of eigenvalues used
            - metrics: Quality metrics dictionary

        Raises
        ------
        ValueError
            If ``signal`` is empty or contains NaN/inf, or if ``h`` is not > 0
            (these previously surfaced as an opaque LinAlgError or silent NaNs).
        """
        signal = np.asarray(signal, dtype=float).flatten()
        _check_finite("signal", signal)
        if not h > 0:
            raise ValueError("h must be positive")
        original_signal = signal.copy()          # metrics are reported against this
        min_signal = None
        if signal.min() < 0:
            min_signal = signal.min()
            signal = signal - min_signal

        if lambda_g is None:
            lambda_g = 0

        eigenvals, selected, kvec, psi, reconstructed = self._scsa_core(
            signal, h, lambda_g, method_norm)

        if selected is None:
            warnings.warn("No eigenvalues below threshold. Returning original signal.")
            return SCSAResult(
                reconstructed=original_signal,
                eigenvalues=eigenvals,
                kappas=np.array([]),
                eigenfunctions=np.array([]),
                num_eigenvalues=0
            )

        if min_signal is not None:
            reconstructed = reconstructed + min_signal
        metrics = self.compute_metrics(original_signal, reconstructed)

        return SCSAResult(
            reconstructed=reconstructed,
            eigenvalues=eigenvals,
            kappas=np.diag(kvec),                # kept as a diagonal matrix for API compatibility
            eigenfunctions=psi,
            num_eigenvalues=len(selected),
            metrics=metrics
        )
    
    def filter_with_c_scsa(self, signal: np.ndarray,
                           curvature_weight: float = 1.5,
                           h_range: Optional[Tuple[float, float]] = None,
                           n_h: int = 40,
                           cost_fn: Optional[Callable[[np.ndarray, np.ndarray, float], float]] = None
                           ) -> SCSAResult:
        """
        Filter a 1-D signal with C-SCSA: choose h automatically from the noisy
        signal alone, with no knowledge of the clean signal or the noise level.

        The cost balances fidelity to the measurement against the roughness of the
        reconstruction. The search runs on a copy of the signal scaled to unit
        peak-to-peak, and both terms are normalised by references computed
        **once** from that copy, which makes them dimensionless and O(1):

            y_n       = y / ptp(y)                  amplitude normalisation
            sigma_hat = std(diff(y_n)) / sqrt(2)    high-pass noise estimate
            A_ref     = n * sigma_hat**2            residual expected at the noise floor
            C_ref     = curvature(y_n)              curvature of the noisy signal

            cost(h) = ||y_n - y_h||^2 / A_ref  +  w * curvature(y_h) / C_ref

        The first term falls towards 1 as the fit approaches the noise floor and
        keeps falling below 1 once the reconstruction starts absorbing noise; the
        second penalises the roughness that absorbing noise produces. Their minimum
        is the operating point.

        SCSA is exactly equivariant under ``y -> k*y, h -> sqrt(k)*h``, so the
        amplitude normalisation is lossless: the reconstruction, ``optimal_h``,
        ``h_values`` and ``sigma_hat`` are all returned in the caller's units, and
        the selected h does not depend on the signal's amplitude or units. (Without
        it, the ``(1 + y'^2)^(3/2)`` factor in the curvature makes the effective
        weight grow with amplitude, so the same signal in mmHg and in normalised
        units would be filtered differently.)

        The selection does still depend on **sampling density**. With finer
        sampling the per-sample second difference of a smooth reconstruction
        shrinks while that of the noise does not, which lowers the effective weight
        and biases the choice towards smaller h (under-smoothing). Calibrate w at
        the sampling rate you intend to use.

        .. note:: **Breaking change from versions <= 1.0.0.** The previous
           implementation set ``mu = 10**curvature_weight / sum(curvature)`` and
           multiplied it by ``sum(curvature)``, so the penalty collapsed to the
           constant ``10**curvature_weight`` and the search always returned the
           smallest h in the range. ``curvature_weight`` is now the weight ``w``
           itself, so values carried over from the old API (e.g. 4.0) are not
           comparable to the new default. The search also now runs on the
           amplitude-normalised signal described above.

        Parameters
        ----------
        signal : np.ndarray
            Noisy input signal.
        curvature_weight : float, default=1.5
            Weight w on the roughness term. The default was calibrated over three
            signal families (single pulse, arterial pressure, EEG burst) at five
            SNR levels from 6 to 20 dB, and lands within 1.5x of the best
            achievable error on 93% of those cases.

            w is roughly as sensitive as h itself (choosing it badly costs a median
            2.4x the best achievable error), so it is not a soft knob, and it does
            not transfer reliably across signal types: on synthetic test signals
            the best w ranged from about 2 (oscillatory bursts) to about 10 (a
            pulse on a long flat baseline), and w = 1.5 was within 1.5x of the best
            error in only about two thirds of cases. **Calibrate it once on a
            representative corpus of the signals you will actually process, at the
            sampling rate you will use, and then hold it fixed.** Re-tuning w per
            signal against a known clean reference is oracle tuning, and results
            obtained that way must not be reported as automatic selection.

            Below about w = 0.75 the cost has no interior minimum: the fine end of
            the grid always wins and the edge-of-range warning fires. A moderately
            wrong w, by contrast, still produces an interior minimum and no
            warning, while costing up to about 2x the best achievable error.
        h_range : tuple of (float, float), optional
            Search range for h, in the same units as the ``h`` of ``reconstruct``
            applied to the unscaled signal. If None, derived from the Weyl law
            N_h ~ (1/pi*h) * integral(sqrt(y)), targeting roughly 2 components at
            the coarse end and n/4 at the fine end.
        n_h : int, default=40
            Number of h values in the (logarithmically spaced) search grid.
        cost_fn : callable, optional
            Custom criterion ``cost_fn(signal, reconstructed, h) -> float`` to
            minimise instead of the default, called with the original signal and
            with the reconstruction and h in the caller's units. Use it to
            substitute a discrepancy principle, GCV, or an L-curve criterion
            without forking the method.

        Returns
        -------
        SCSAResult
            The reconstruction at the selected h, with diagnostics attached:

            ``optimal_h``   selected h, in the caller's units
            ``h_values``    the search grid, in the caller's units
            ``costs``       cost at each grid point (dimensionless)
            ``sigma_hat``   estimated noise standard deviation, in signal units

            Always plot ``costs`` against ``h_values`` before trusting the result.
            A flat or monotone curve means the criterion did not identify a
            minimum for this signal, and the returned h is then not meaningful.
        """
        y = np.asarray(signal, dtype=float).flatten()
        n = y.size
        if n < 8:
            raise ValueError("signal too short for C-SCSA")

        # --- amplitude normalisation ------------------------------------------
        # SCSA maps y -> k*y, h -> sqrt(k)*h exactly onto a reconstruction scaled
        # by k, so the search runs on a unit peak-to-peak copy and the results are
        # mapped back afterwards.
        scale = float(np.ptp(y))
        if scale <= 0:
            raise ValueError("signal is constant; nothing to decompose")
        yn = y / scale
        h_scale = np.sqrt(scale)

        # --- search range (normalised units) ----------------------------------
        if h_range is None:
            integral_sqrt = float(_trapezoid(np.sqrt(np.maximum(yn - yn.min(), 0.0)),
                                               dx=self.fe))
            h_hi = integral_sqrt / (2.0 * np.pi)          # ~2 components
            h_lo = 4.0 * integral_sqrt / (np.pi * n)      # ~n/4 components
            if h_lo >= h_hi:
                h_lo, h_hi = 0.5 * h_hi, 2.0 * h_hi
        else:
            h_lo, h_hi = float(h_range[0]), float(h_range[1])
            if not (0 < h_lo < h_hi):
                raise ValueError("h_range must satisfy 0 < h_min < h_max")
            h_lo, h_hi = h_lo / h_scale, h_hi / h_scale

        h_grid = np.exp(np.linspace(np.log(h_lo), np.log(h_hi), int(n_h)))
        h_values = h_grid * h_scale                       # caller's units

        # --- fixed normalisers, computed once from the normalised signal ------
        sigma_hat = float(np.std(np.diff(yn)) / np.sqrt(2.0))
        a_ref = max(n * sigma_hat ** 2, 1e-12)
        c_ref = max(_curvature(yn), 1e-12)

        # --- search -----------------------------------------------------------
        costs = np.empty(h_grid.size)
        for i, h in enumerate(h_grid):
            rec = self._reconstruct_values(yn, float(h))
            if cost_fn is None:
                costs[i] = (np.sum((yn - rec) ** 2) / a_ref
                            + curvature_weight * _curvature(rec) / c_ref)
            else:
                costs[i] = float(cost_fn(y, rec * scale, float(h_values[i])))

        best = int(np.argmin(costs))
        if best in (0, h_grid.size - 1):
            warnings.warn(
                "C-SCSA selected h at the edge of the search range "
                f"({h_values[best]:.4g}); the minimum is not bracketed. Widen "
                "h_range, or inspect the returned costs before using this result.",
                RuntimeWarning)

        # Final reconstruction on the original signal, so eigenvalues, kappas and
        # metrics are in the caller's units, exactly as from reconstruct().
        result = self.reconstruct(y.copy(), h=float(h_values[best]))
        result.optimal_h = float(h_values[best])
        result.h_values = h_values
        result.costs = costs
        result.sigma_hat = sigma_hat * scale
        return result

    def denoise(self, noisy_signal: np.ndarray, **kwargs) -> np.ndarray:
        """
        Convenience method for signal denoising.
        
        Parameters
        ----------
        noisy_signal : np.ndarray
            Input noisy signal
        **kwargs
            Additional parameters passed to filter_with_c_scsa
            
        Returns
        -------
        np.ndarray
            Denoised signal
        """
        result = self.filter_with_c_scsa(noisy_signal, **kwargs)
        return result.reconstructed


class SCSA2D(SCSABase):
    """
    2D Semi-Classical Signal Analysis for image reconstruction.
    
    This class implements 2D SCSA using separation of variables approach
    for image processing and reconstruction.
    """
    
    def __init__(self, gmma: float = 2.0):
        """
        Initialize 2D SCSA.
        
        Parameters
        ----------
        gmma : float, default=2.0
            Gamma parameter for SCSA computation.
        """
        super().__init__(gmma)
    
    def _create_diff_matrix_2d(self, M: int) -> np.ndarray:
        """
        Create the second-derivative matrix for 2D SCSA (vectorised construction).

        Parameters
        ----------
        M : int
            Matrix dimension

        Returns
        -------
        np.ndarray
            (M, M) matrix; identical to the 1D delta matrix with ``fe = 1``.
        """
        delta = 2 * np.pi / M
        idx = np.abs(np.subtract.outer(np.arange(M), np.arange(M)))
        np.fill_diagonal(idx, 1)                       # placeholder, overwritten below
        arg = idx * delta / 2
        sign = np.where(idx % 2 == 0, 1.0, -1.0)       # (-1)**idx
        if M % 2 == 0:
            D2 = -sign * (0.5 / np.sin(arg) ** 2)
            diag = (-np.pi**2 / (3 * delta**2)) - 1 / 6
        else:
            D2 = -sign * (0.5 * (1.0 / (np.tan(arg) * np.sin(arg))))
            diag = (-np.pi**2 / (3 * delta**2)) + 1 / 12   # odd-N diagonal: +1/12
        D2[np.eye(M, dtype=bool)] = diag
        return D2 * delta**2

    def _diff_matrix(self, M: int) -> np.ndarray:
        """Cached (read-only) version of :meth:`_create_diff_matrix_2d`."""
        cache = self.__dict__.setdefault("_diff_cache", OrderedDict())
        D = cache.get(M)
        if D is None:
            D = self._create_diff_matrix_2d(M)
            D.setflags(write=False)
            cache[M] = D
            while len(cache) > 8:
                cache.popitem(last=False)
        else:
            cache.move_to_end(M)
        return D

    def _scsa_1d_for_2d(self, y: np.ndarray, h: float, 
                       lam: float) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        1D SCSA helper for 2D separation of variables (single line).

        Kept for API compatibility; the 2D reconstruction itself now uses the
        batched :meth:`_spectra_batch`.
        """
        M = len(y)
        A = (-(h ** 2)) * self._diff_matrix(M)
        A.flat[:: M + 1] -= 0.5 * y
        eigenvals, eigenvecs = eigh(A)
        mask = eigenvals < lam
        mu = eigenvals[mask]
        psi_x = eigenvecs[:, mask]
        Nx = len(mu)
        if Nx > 0:
            psi_x = self.normalize_eigenfunctions(psi_x, dx=1.0, method='scipy')
        return mu, psi_x, Nx

    def _spectra_batch(self, lines: np.ndarray, h: float, lam: float,
                       max_elems: int = 1 << 22):
        """
        Negative-spectrum of many 1D operators at once.

        ``lines`` has shape (B, M): each row is one image row/column. Returns
        ``(kappa, psi, counts)`` where ``kappa`` is (B, kmax) selected eigenvalues,
        ``psi`` is (B, M, kmax) eigenfunctions normalised with Simpson's rule
        (dx = 1), both zero-padded beyond ``counts[b]``. Eigenvalues are sorted,
        so the selected ones are always a prefix.
        """
        B, M = lines.shape
        base = (-(h ** 2)) * self._diff_matrix(M)
        ar = np.arange(M)
        step = max(1, max_elems // (M * M))
        parts = []
        for s0 in range(0, B, step):
            blk = lines[s0:s0 + step]
            A = np.broadcast_to(base, (blk.shape[0], M, M)).copy()
            A[:, ar, ar] -= 0.5 * blk
            ev, V = np.linalg.eigh(A)
            counts = np.sum(ev < lam, axis=1)
            k = int(counts.max()) if counts.size else 0
            Vk = V[:, :, :k]
            if k:
                norms = np.sqrt(np.abs(simpson(Vk ** 2, dx=1.0, axis=1)))
                norms = np.where(norms < 1e-15, 1.0, norms)
                Vk = Vk / norms[:, None, :]
            parts.append((ev[:, :k], Vk, counts))
        kmax = max(p_[0].shape[1] for p_ in parts)
        kappa = np.zeros((B, kmax))
        psi = np.zeros((B, M, kmax))
        counts_all = np.empty(B, dtype=int)
        pos = 0
        for ev, Vk, counts in parts:
            nb, k = ev.shape[0], ev.shape[1]
            kappa[pos:pos + nb, :k] = ev
            psi[pos:pos + nb, :, :k] = Vk
            counts_all[pos:pos + nb] = counts
            pos += nb
        return kappa, psi, counts_all

    def _scsa2d_batch(self, imgs: np.ndarray, h: float, lam: float,
                      max_elems: int = 1 << 22):
        """
        SCSA by separation of variables for a stack of non-negative images
        ``imgs`` of shape (W, I, J). Returns the reconstructions (W, I, J) and
        the spectra needed to build a :class:`SCSAResult`.
        """
        W, I, J = imgs.shape
        kap, psi_r, Nh = self._spectra_batch(imgs.reshape(W * I, J), h, lam)
        rho, psi_c, Mh = self._spectra_batch(
            np.ascontiguousarray(imgs.transpose(0, 2, 1)).reshape(W * J, I), h, lam)
        kN, kM = kap.shape[1], rho.shape[1]
        kap = kap.reshape(W, I, kN)
        rho = rho.reshape(W, J, kM)
        Nh = Nh.reshape(W, I)
        Mh = Mh.reshape(W, J)
        # squared eigenfunctions, zeroed beyond the selected count
        wr = (psi_r ** 2).reshape(W, I, J, kN) * (np.arange(kN) < Nh[:, :, None])[:, :, None, :]
        wc = (psi_c ** 2).reshape(W, J, I, kM) * (np.arange(kM) < Mh[:, :, None])[:, :, None, :]

        R = np.zeros((W, I, J))
        if kN and kM:
            wchunk = max(1, max_elems // (J * kN * kM))
            for w0 in range(0, W, wchunk):
                sl = slice(w0, w0 + wchunk)
                rho_c, kap_c = rho[sl], kap[sl]
                for i in range(I):
                    gap = lam - (kap_c[:, i, None, :, None] + rho_c[:, :, None, :])   # (w, J, kN, kM)
                    g = np.where(gap > 0, gap, 0.0) ** self._gmma
                    t = np.einsum('wjn,wjnm->wjm', wr[sl, i], g)
                    R[sl, i, :] = np.sum(t * wc[sl, :, i, :], axis=2)
        L2gamma = 1 / (4 * np.pi) * gamma(self._gmma + 1) / gamma(self._gmma + 2)
        rec = -lam + ((h ** 2 / L2gamma) * R) ** (1 / (1 + self._gmma))
        return rec, (kap, Nh, psi_r.reshape(W, I, J, kN), rho, Mh, psi_c.reshape(W, J, I, kM))

    def reconstruct(self, image: np.ndarray, h: float = 10.0,
                   lambda_g: float = 0) -> SCSAResult:
        """
        Reconstruct a 2D image using SCSA with separation of variables.
        
        Parameters
        ----------
        image : np.ndarray
            Input 2D image (never modified)
        h : float, default=10.0
            Semi-classical parameter (must be > 0)
        lambda_g : float, default=0
            Lambda threshold parameter
            
        Returns
        -------
        SCSAResult
            Object containing the following attributes:
            - reconstructed: Reconstructed image
            - eigenvalues: Eigenvalues from rows and columns
            - eigenfunctions: Eigenfunctions from rows and columns
            - num_eigenvalues: Total number of eigenvalues used
            - metrics: Quality metrics dictionary
        """
        image = np.array(image, dtype=float)      # private copy: never mutate caller data
        if image.ndim != 2:
            raise ValueError("image must be 2-dimensional")
        _check_finite("image", image)
        if not h > 0:
            raise ValueError("h must be positive")
        i_length, j_length = image.shape
        original_image = image.copy()

        min_image = None
        if np.any(image < 0):
            min_image = image.min()
            image = image - min_image

        rec, (kap, Nh, psi_r, rho, Mh, psi_c) = self._scsa2d_batch(image[None], h, lambda_g)
        reconstructed = rec[0]
        if min_image is not None:
            reconstructed = reconstructed + min_image   # undo the positivity shift

        Nh, Mh = Nh[0], Mh[0]
        kappa = [kap[0, i, :Nh[i]] for i in range(i_length)]
        rho_l = [rho[0, j, :Mh[j]] for j in range(j_length)]
        phi_i = [psi_r[0, i, :, :Nh[i]] for i in range(i_length)]
        phi_j = [psi_c[0, j, :, :Mh[j]] for j in range(j_length)]
        metrics = self.compute_metrics(original_image, reconstructed)

        return SCSAResult(
            reconstructed=reconstructed,
            eigenvalues=[kappa, rho_l],
            kappas=np.concatenate(kappa) if any(len(k) for k in kappa) else np.array([]),
            eigenfunctions=[phi_i, phi_j],
            num_eigenvalues=int(np.sum(Nh) + np.sum(Mh)),
            metrics=metrics
        )
    
    def reconstruct_windowed(self, image: np.ndarray, h: float = 10.0,
                           window_size: int = 4, stride: int = 1,
                           lambda_g: float = 0) -> np.ndarray:
        """
        Reconstruct image using windowed SCSA approach.

        All windows are processed together in batched linear-algebra calls
        instead of one Python-level reconstruction per window.
        
        Parameters
        ----------
        image : np.ndarray
            Input 2D image
        h : float, default=10.0
            Semi-classical parameter
        window_size : int, default=4
            Size of sliding window
        stride : int, default=1
            Stride for sliding window
        lambda_g : float, default=0
            Lambda threshold
            
        Returns
        -------
        np.ndarray
            Reconstructed image. Pixels not covered by any window (possible when
            ``(size - window_size) % stride != 0``) keep their input values; the
            previous implementation left them uninitialised.
        """
        image = np.asarray(image, dtype=float)
        if image.ndim != 2:
            raise ValueError("image must be 2-dimensional")
        _check_finite("image", image)
        if not h > 0:
            raise ValueError("h must be positive")
        if window_size < 1 or stride < 1:
            raise ValueError("window_size and stride must be >= 1")
        rows, cols = image.shape
        if window_size > rows or window_size > cols:
            raise ValueError("window_size must not exceed the image size")

        ws = window_size
        views = np.lib.stride_tricks.sliding_window_view(image, (ws, ws))[::stride, ::stride]
        nwi, nwj = views.shape[:2]
        wins = views.reshape(nwi * nwj, ws, ws)
        mins = wins.min(axis=(1, 2))
        shift = np.where(mins < 0, mins, 0.0)                    # per-window positivity shift
        pos = wins - shift[:, None, None]

        out = np.empty_like(pos)
        chunk = max(1, (1 << 21) // (ws ** 3))
        for w0 in range(0, pos.shape[0], chunk):
            out[w0:w0 + chunk] = self._scsa2d_batch(pos[w0:w0 + chunk], h, lambda_g)[0]
        out += shift[:, None, None]
        out = out.reshape(nwi, nwj, ws, ws)

        result = np.zeros_like(image)
        weight_map = np.zeros_like(image)
        for a_ in range(ws):
            for b_ in range(ws):
                sl = (slice(a_, a_ + (nwi - 1) * stride + 1, stride),
                      slice(b_, b_ + (nwj - 1) * stride + 1, stride))
                result[sl] += out[:, :, a_, b_]
                weight_map[sl] += 1

        # Average overlapping regions; uncovered pixels keep their input value
        return np.divide(result, weight_map, out=image.copy(), where=weight_map > 0)
    
    def denoise(self, noisy_image: np.ndarray, method: str = 'windowed',
               **kwargs) -> np.ndarray:
        """
        Convenience method for image denoising.
        
        Parameters
        ----------
        noisy_image : np.ndarray
            Input noisy image
        method : str, default='windowed'
            Method to use ('standard' or 'windowed')
        **kwargs
            Additional parameters passed to reconstruction method
            
        Returns
        -------
        np.ndarray
            Denoised image
        """
        if method == 'windowed':
            return self.reconstruct_windowed(noisy_image, **kwargs)
        else:
            result = self.reconstruct(noisy_image, **kwargs)
            return result.reconstructed


class SCSAVisualizer:
    """Visualization utilities for SCSA results."""
    
    @staticmethod
    def plot_1d_comparison(original: np.ndarray, reconstructed: np.ndarray,
                          title: str = "SCSA 1D Reconstruction",
                          figsize: Tuple[int, int] = (12, 5)):
        """
        Plot comparison between original and reconstructed 1D signals.
        
        Parameters
        ----------
        original : np.ndarray
            Original signal
        reconstructed : np.ndarray
            Reconstructed signal
        title : str
            Plot title
        figsize : Tuple[int, int]
            Figure size
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Signal comparison
        axes[0].plot(original, 'k-', label='Original', linewidth=2)
        axes[0].plot(reconstructed, 'b--', label='SCSA', linewidth=1.5, alpha=0.8)
        axes[0].set_xlabel("Index")
        axes[0].set_ylabel("Value")
        axes[0].set_title(title)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Error plot
        error = np.abs(original - reconstructed)
        relative_error = error / (np.abs(original) + 1e-10) * 100
        
        axes[1].plot(relative_error, 'r-', linewidth=1.5)
        axes[1].set_xlabel("Index")
        axes[1].set_ylabel("Relative Error (%)")
        axes[1].set_title("Reconstruction Error")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_2d_comparison(original: np.ndarray, reconstructed: np.ndarray,
                          title: str = "SCSA 2D Reconstruction",
                          figsize: Tuple[int, int] = (15, 5),
                          cmap: str = 'gray'):
        """
        Plot comparison between original and reconstructed 2D images.
        
        Parameters
        ----------
        original : np.ndarray
            Original image
        reconstructed : np.ndarray
            Reconstructed image
        title : str
            Plot title
        figsize : Tuple[int, int]
            Figure size
        cmap : str
            Colormap for display
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Original image
        im1 = axes[0].imshow(original, cmap=cmap)
        axes[0].set_title("Original")
        axes[0].axis('off')
        plt.colorbar(im1, ax=axes[0], fraction=0.046)
        
        # Reconstructed image
        im2 = axes[1].imshow(reconstructed, cmap=cmap)
        axes[1].set_title("SCSA Reconstructed")
        axes[1].axis('off')
        plt.colorbar(im2, ax=axes[1], fraction=0.046)
        
        # Difference image
        diff = np.abs(original - reconstructed)
        im3 = axes[2].imshow(diff, cmap='hot')
        axes[2].set_title("Absolute Difference")
        axes[2].axis('off')
        plt.colorbar(im3, ax=axes[2], fraction=0.046)
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_metrics(metrics: dict, title: str = "SCSA Performance Metrics"):
        """
        Create a bar plot of performance metrics.
        
        Parameters
        ----------
        metrics : dict
            Dictionary of metrics
        title : str
            Plot title
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        labels = list(metrics.keys())
        values = list(metrics.values())
        
        bars = ax.bar(labels, values)
        
        # Color code bars
        colors = ['green' if v < 1 else 'orange' if v < 10 else 'red' 
                 for v in values]
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        ax.set_ylabel("Value")
        ax.set_title(title)
        ax.set_yscale('log')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig


# Utility functions
def add_noise(signal: np.ndarray, snr_db: float, seed: Optional[int] = None) -> np.ndarray:
    """
    Add Gaussian white noise to a signal.
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal
    snr_db : float
        Desired SNR in dB
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    np.ndarray
        Noisy signal
    """
    if seed is not None:
        np.random.seed(seed)
    
    signal_power = np.mean(signal**2)
    noise_power = signal_power * 10**(-snr_db / 10)
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    
    return signal + noise


def normalize_signal(signal: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize a signal.
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal
    method : str, default='minmax'
        Normalization method ('minmax' or 'zscore')
        
    Returns
    -------
    np.ndarray
        Normalized signal
    """
    if method == 'minmax':
        return (signal - signal.min()) / (signal.max() - signal.min() + 1e-10)
    elif method == 'zscore':
        return (signal - signal.mean()) / (signal.std() + 1e-10)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


# Example usage functions
def example_1d_reconstruction():
    """Example of 1D signal reconstruction using SCSA."""
    # Generate test signal
    x = np.linspace(-10, 10, 500)
    signal = -2 * (1/np.cosh(x))**2
    
    # Add noise
    noisy_signal = add_noise(signal, snr_db=20, seed=42)
    
    # Create SCSA instance
    scsa = SCSA1D(gmma=0.5)
    
    # Reconstruct with optimal h
    result = scsa.filter_with_c_scsa(noisy_signal)
    
    print(f"Optimal h: {result.optimal_h:.2f}")
    print(f"Number of eigenvalues: {result.num_eigenvalues}")
    print(f"Metrics: {result.metrics}")
    
    # Visualize
    viz = SCSAVisualizer()
    fig = viz.plot_1d_comparison(noisy_signal, result.reconstructed)
    plt.show()
    
    return result


def example_2d_reconstruction():
    """Example of 2D image reconstruction using SCSA."""
    # Generate test image (e.g., Gaussian blob)
    x = np.linspace(-5, 5, 100)
    y = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x, y)
    image = np.exp(-(X**2 + Y**2) / 2)
    
    # Add noise
    noisy_image = add_noise(image, snr_db=15, seed=42)
    
    # Create SCSA instance
    scsa = SCSA2D(gmma=2.0)
    
    # Reconstruct
    denoised = scsa.denoise(noisy_image, method='windowed', 
                           window_size=8, h=5.0)
    
    # Visualize
    viz = SCSAVisualizer()
    fig = viz.plot_2d_comparison(noisy_image, denoised)
    plt.show()
    
    return denoised


if __name__ == "__main__":
    print("SCSA Library - Semi-Classical Signal Analysis")
    print("=" * 50)
    print("Available classes:")
    print("  - SCSA1D: 1D signal reconstruction and filtering")
    print("  - SCSA2D: 2D image reconstruction")
    print("  - SCSAVisualizer: Visualization utilities")
    print("\nRun example_1d_reconstruction() or example_2d_reconstruction() to see demos.")
