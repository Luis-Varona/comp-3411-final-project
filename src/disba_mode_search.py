# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

# I have friends who like saying "num-pee" instead of "num-pie," which I
# think is very amusing. Yes, I will leave this comment every time. :D
import numpy as np
from disba import PhaseDispersion
from loguru import logger

from surface_waves import RayleighLayer

# disba expects thicknesses in km, speeds in km/s, and densities in
# g/cm^3, whereas the rest of this project uses SI units
METERS_PER_KM = 1000.0
KG_PER_M3_PER_G_PER_CM3 = 1000.0
WAVE_TYPE = "rayleigh"


def find_speeds_disba(freq: float, layers: list[RayleighLayer]) -> list[float]:
    r"""Find the Rayleigh-wave speeds of a soil profile using disba.

    These are the reference speeds against which those found by my own
    LU-based search are compared. (The goal for this project is to find
    speeds that disba misses, and my future work will be to improve upon
    my method to recover the speeds that disba finds but I currently
    miss.)

    See the disba package itself.[1]_

    Parameters
    ----------
    freq : float
        The frequency `freq`, in Hz.
    layers : list[RayleighLayer]
        The layers from top to bottom (with the half-space necessarily
        last).

    Returns
    -------
    speeds : list[float]
        The speeds found, in m/s (one per mode, from the slowest mode
        upward).

    See Also
    --------
    surface_waves.RayleighLayer

    Notes
    -----
    I elected to apply disba's default settings (most saliently here,
    its speed step of 5 m/s). Like my own search, disba implicitly
    treats the last layer as the half-space, ignoring its thickness (as
    it theoretically extends down infinitely).

    I call disba one frequency at a time (just like my own search),
    rather than having it follow each mode from one frequency to the
    next as its maintainers officially recommend. This actually makes
    the comparison fairer to disba in a sense - mode-following
    implicitly assumes that each frequency has only one speed for each
    mode (i.e., dispersion curve), so it loses track of "S-shaped" bends
    in the curves.[2]_ This way, the comparison to my LU-based search is
    fairer (to disba), although it is true that mode-following is
    somewhat faster. (I haven't tested how *much* faster - I only know
    that it is.)

    It is worth noting that disba is much faster than my own code as it
    stands (under 5 seconds versus 21ish minutes for all 1000
    frequencies on the Model 1 profile[3]_). This is partially because
    disba uses numba to compile Python loops, while my code runs as
    plain Python. (To adhere to the spirit of the project, as mentioned
    elsewhere, I also hand-coded my own LU factorization and solver
    rather than calling scipy's.) Another reason is that, at each trial
    speed, disba only computes a single scalar function, whereas my code
    (for reasons that do prove useful, as discussed elsewhere) computes
    a full LU factorization followed by the inverse power method.

    References
    ----------
    .. [1] Keurfon Luu. *disba: Numba-accelerated computation of surface
       wave dispersion*. Version 0.7.0. Zenodo, 2024.
       doi:10.5281/zenodo.14534395.
    .. [2] Thomas Forbriger, Lingli Gao, Peter Malischewsky, Matthias
       Ohrnberger, and Yudi Pan. A single Rayleigh mode may exist with
       multiple values of phase-velocity at one frequency. *Geophysical
       Journal International*, 222(1):582–594, 2020.
    .. [3] Lei Pan, Jiannan Wang, and Xiaofei Chen. Surface-wave
       dispersion curve computation and inversion: A framework
       integrating quadratic extrema interpolation and randomized
       layering with multiple initial models. *Bulletin of the
       Seismological Society of America*, 116(3):902–922, 2026.
    """
    h = []
    v_p = []
    v_s = []
    rho = []

    for layer in layers:
        h.append(layer.h / METERS_PER_KM)
        v_p.append(layer.v_p / METERS_PER_KM)
        v_s.append(layer.v_s / METERS_PER_KM)
        rho.append(layer.rho / KG_PER_M3_PER_G_PER_CM3)

    dispersion = PhaseDispersion(h, v_p, v_s, rho)
    period = np.array([1.0 / freq])
    speeds = []
    mode = 0
    velocity = dispersion(period, mode, WAVE_TYPE).velocity

    # An empty result at any point means that the mode (a whole curve,
    # not a single frequency-speed combination) in question does not
    # exist at the frequency in question
    while len(velocity) > 0:
        speeds.append(METERS_PER_KM * float(velocity[0]))
        mode += 1
        velocity = dispersion(period, mode, WAVE_TYPE).velocity

    logger.info("{} Hz: {} speeds found by disba", freq, len(speeds))

    return speeds
