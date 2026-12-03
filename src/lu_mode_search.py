# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

import math

# I have friends who like saying "num-pee" instead of "num-pie," which I
# think is very amusing. Yes, I will leave this comment every time. :D
import numpy as np
from loguru import logger

# I decided coding up the LU factorization and power method (plus all
# the other sophisticated decisions made throughout the codebase) was
# enough for the purposes of the project, so I elected to just directly
# call scipy for bisection and Brent's method
from scipy.optimize import bisect, brent

from lu import lu_factor  # *This* one was hand-coded by me!
from power_methods import power_method  # And this!
from surface_waves import RayleighLayer, make_rayleigh_stiff_mat

SPEED_STEP = 5.0
START_FRAC = 0.9
NEWTON_START_FRAC = 0.95
N_NEWTON_STEPS = 5

# A speed is accepted as belonging to a mode if `residual` is at most
# `ACCEPT_TOL` times the size of `K` (i.e., its largest-magnitude
# eigenvalue). I initially used a default of `n` times machine epsilon
# (where `n` is the size of `K`) from `numpy.linalg.matrix_rank`, but
# this worked much better (the other option missed some valid speeds).
#
# Meanwhile, two accepted speeds closer than `MERGE_TOL` times their
# size count as the same speed (this is also the precision to which
# disba refines its speeds).
#
# Finally, `BISECT_TOL` is the smallest positive float, which
# `scipy.optimize.bisect` officially recommends when its default
# tolerance fails to suffice.
ACCEPT_TOL = 1.0e-10
MERGE_TOL = 1.0e-6
BISECT_TOL = 5e-324


def find_speeds_lu(
    freq: float, layers: list[RayleighLayer], speed_grid: list[float]
) -> list[float]:
    r"""Find the Rayleigh-wave speeds of a soil profile using LU.

    At each speed, we create the stiffness matrix `K`, then LU plus the
    inverse power method give the smallest-magnitude eigenvalue `lam`,
    as well as a measure of how close `K` is to singular (i.e.,
    `residual`). Possible speeds are then found by bisection wherever
    `lam` changes sign between neighbouring grid speeds, and by Brent's
    method wherever `residual` dips (i.e., is smaller than at both
    neighbouring grid speeds). Each possible speed is then checked and,
    if applicable, merged with nearby found speeds.

    Parameters
    ----------
    freq : float
        The frequency `freq`, in Hz.
    layers : list[RayleighLayer]
        The layers from top to bottom (with the half-space necessarily
        last).
    speed_grid : list[float]
        The speeds at which to evaluate `K`, in m/s (see
        `make_speed_grid`).

    Returns
    -------
    speeds : list[float]
        The speeds found, in m/s, from slowest to fastest.

    See Also
    --------
    make_speed_grid
    measure_singularity

    Notes
    -----
    The grid has the same start and step as disba's search (see
    `make_speed_grid`).[1]_

    A check of determinant (or similar) sign alone, as in disba, misses
    any two speeds that fall within the same step in the grid (the sign
    then changes twice and returns back to its original parity). In my
    method, `residual` still dips between two such speeds, so my search
    can find these missed speeds.

    When such a dip is detected, we try Brent's method to locate the
    speed at which `residual` is minimized. However, it is not precise
    enough, so we apply bisection as well after Brent's method to refine
    speeds (specifically, any sign change in `lam` among the speeds that
    Brent's method tries in the intermediate steps is bisected).

    A possible speed is confirmed only if `residual` (which bounds how
    far `K` is from singular) is sufficiently small relative to the
    largest-magnitude eigenvalue of `K` (which we obtain via the plain
    power method). This check is needed because `lam` can also change
    sign without `K` becoming singular (in particular, when `lam` is
    actually different eigenvalues in the spectrum at different points -
    that is, when the smallest-magnitude eigenvalue differs between
    speeds).

    References
    ----------
    .. [1] Keurfon Luu. *disba: Numba-accelerated computation of surface
       wave dispersion*. Version 0.7.0. Zenodo, 2024.
       doi:10.5281/zenodo.14534395.
    """
    stopped_flags = []

    # Wrap the `measure_singularity` function to make it consistent with
    # the interfaces of `scipy.optimize.bisect` and
    # `scipy.optimize.brent`
    def measure(c: float) -> tuple[float, float]:
        lam, residual, stopped = measure_singularity(c, freq, layers)

        if stopped is not None:
            stopped_flags.append(stopped)

        return lam, residual

    def measure_lam(c: float) -> float:
        return measure(c)[0]

    def measure_residual(c: float, tried: list[tuple[float, float]]) -> float:
        lam, residual = measure(c)
        tried.append((c, lam))

        return residual

    lams = []
    residuals = []
    candidates = []

    for c in speed_grid:
        lam, residual = measure(c)
        lams.append(lam)
        residuals.append(residual)

        if lam == 0.0:
            candidates.append(c)

    # Bisect each sign change in `lam` between neighbouring grid speeds
    for idx in range(len(speed_grid) - 1):
        if lams[idx] * lams[idx + 1] < 0.0:
            c = bisect(
                measure_lam, speed_grid[idx], speed_grid[idx + 1], xtol=BISECT_TOL
            )
            candidates.append(c)

    # Search each dip in `residual`. The first and last grid speeds are
    # excluded because they have only one neighbour each.
    for idx in range(1, len(speed_grid) - 1):
        if residuals[idx] < residuals[idx - 1] and residuals[idx] < residuals[idx + 1]:
            tried = [
                (speed_grid[idx - 1], lams[idx - 1]),
                (speed_grid[idx], lams[idx]),
                (speed_grid[idx + 1], lams[idx + 1]),
            ]
            c_brent = brent(
                measure_residual,
                args=(tried,),
                brack=(speed_grid[idx - 1], speed_grid[idx], speed_grid[idx + 1]),
            )
            candidates.append(c_brent)
            tried.sort()

            for c, lam in tried:
                if lam == 0.0:
                    candidates.append(c)

            for idx_tried in range(len(tried) - 1):
                c_low, lam_low = tried[idx_tried]
                c_high, lam_high = tried[idx_tried + 1]

                if lam_low * lam_high < 0.0:
                    c = bisect(measure_lam, c_low, c_high, xtol=BISECT_TOL)
                    candidates.append(c)

    # Keep only the possible speeds where `K` is close to singular
    accepted = []

    for c in candidates:
        residual = measure(c)[1]

        if residual == 0.0:
            accepted.append(c)
        else:
            K = make_rayleigh_stiff_mat(c, freq, layers)
            largest = power_method(K)
            stopped_flags.append(largest[2])

            if residual <= ACCEPT_TOL * abs(largest[0]):
                accepted.append(c)

    # Merge speeds within `MERGE_TOL` (relatively) of the previous one
    speeds = []

    for c in sorted(accepted):
        if len(speeds) == 0 or c - speeds[-1] >= MERGE_TOL * c:
            speeds.append(c)

    num_stopped = sum(stopped_flags)

    if num_stopped > 0:
        logger.warning(
            "{} Hz: {} of {} power method runs reached the maximum number of iterations",
            freq,
            num_stopped,
            len(stopped_flags),
        )

    logger.info("{} Hz: {} speeds found by my search", freq, len(speeds))

    return speeds


def make_speed_grid(layers: list[RayleighLayer]) -> list[float]:
    r"""Make the grid of speeds at which to evaluate the profile.

    This grid has the same start and step as disba's default search,[1]_
    starting at `START_FRAC` times a Newton's method estimate of the
    slowest (in terms of `v_s`) layer's Rayleigh-wave speed. It then
    proceeds in steps of `SPEED_STEP` (i.e., 5 m/s) up to the
    half-space's `v_s`.

    Parameters
    ----------
    layers : list[RayleighLayer]
        The layers from top to bottom (with the half-space necessarily
        last).

    Returns
    -------
    speed_grid : list[float]
        The speeds, in m/s, from slowest to fastest, ending exactly at
        the half-space's `v_s`.

    See Also
    --------
    estimate_rayleigh_speed

    Notes
    -----
    The grid ends at the half-space's `v_s` because above it, the
    half-space's part of `K` is no longer real (see `surface_waves`).

    References
    ----------
    .. [1] Keurfon Luu. *disba: Numba-accelerated computation of surface
       wave dispersion*. Version 0.7.0. Zenodo, 2024.
       doi:10.5281/zenodo.14534395.
    """
    slowest = layers[0]

    for layer in layers:
        if layer.v_s < slowest.v_s:
            slowest = layer

    start = START_FRAC * estimate_rayleigh_speed(slowest.v_p, slowest.v_s)
    end = layers[-1].v_s
    speed_grid = []
    c = start

    while c < end:
        speed_grid.append(c)
        c += SPEED_STEP

    speed_grid.append(end)

    return speed_grid


def estimate_rayleigh_speed(v_p: float, v_s: float) -> float:
    r"""Estimate the Rayleigh-wave speed of a single uniform half-space.

    This takes `N_NEWTON_STEPS` (i.e., 5) steps of Newton's method on
    the Rayleigh equation, starting from `NEWTON_START_FRAC` (i.e.,
    0.95) times `v_s`, as disba does.[1]_

    Parameters
    ----------
    v_p : float
        The `v_p` of the half-space (in practice, of the slowest layer),
        in m/s (see `surface_waves.RayleighLayer`).
    v_s : float
        The `v_s` of the half-space (in practice, of the slowest layer),
        in m/s (see `surface_waves.RayleighLayer`).

    Returns
    -------
    c : float
        The estimated speed, in m/s.

    See Also
    --------
    make_speed_grid

    References
    ----------
    .. [1] Keurfon Luu. *disba: Numba-accelerated computation of surface
       wave dispersion*. Version 0.7.0. Zenodo, 2024.
       doi:10.5281/zenodo.14534395.
    """
    c = NEWTON_START_FRAC * v_s
    gamma = v_s / v_p

    for _ in range(N_NEWTON_STEPS):
        kappa = c / v_s

        # These are how quickly the waves decay with depth, as per the
        # Kausel and Roësset 1981 paper
        r = math.sqrt(1.0 - (gamma * kappa) ** 2)
        s = math.sqrt(1.0 - kappa**2)

        func = (2.0 - kappa**2) ** 2 - 4.0 * r * s
        deriv = -4.0 * (2.0 - kappa**2) * kappa
        deriv += 4.0 * s * gamma**2 * kappa / r
        deriv += 4.0 * r * kappa / s
        deriv /= v_s
        c -= func / deriv

    return c


def measure_singularity(
    c: float, freq: float, layers: list[RayleighLayer]
) -> tuple[float, float, bool | None]:
    r"""Measure how close the stiffness matrix is to singular at `c`.

    Parameters
    ----------
    c : float
        The speed `c`, in m/s.
    freq : float
        The frequency `freq`, in Hz.
    layers : list[RayleighLayer]
        The layers from top to bottom (with the half-space necessarily
        last).

    Returns
    -------
    lam : float
        (An estimate of) the eigenvalue of `K` closest to zero.
    residual : float
        How far the corresponding eigenvector `x` is from being mapped
        to the zero vector (i.e., the norm of `Kx` divided by the norm
        of `x`).
    stopped : bool | None
        `True` if the inverse power method reached its pass limit;
        `False` if it did not; `None` if it was never run (i.e., if a
        zero pivot showed `K` to be exactly singular, so `lam` and
        `residual` are both zero).

    See Also
    --------
    surface_waves.make_rayleigh_stiff_mat
    lu.lu_factor
    power_methods.power_method
    """
    K = make_rayleigh_stiff_mat(c, freq, layers)
    factors, perm, zero_pivot = lu_factor(K)

    if zero_pivot:
        lam = 0.0
        residual = 0.0
        stopped = None
    else:
        lam_inv, x, stopped = power_method(K, factors, perm, inverse=True)
        lam = 1.0 / lam_inv
        residual = float(np.linalg.norm(K @ x) / np.linalg.norm(x))

    return lam, residual, stopped
