# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

from dataclasses import dataclass

# I have friends who like saying "num-pee" instead of "num-pie," which I
# think is very amusing. Yes, I will leave this comment every time. :D
import numpy as np

N_DISP_PER_BDRY = 2
N_BDRY_PER_LAYER = 2

# I abandoned math research for computer science and political science
# 2ish years ago (although even when I was a "pure math" research
# assistant, all I *really* did was code, hehe). But I still love the
# Pauli matrices! So I named it `PAULI_1` instead of whatever else I
# might've - the Kausel and Roësset 1981 paper never labelled it.
PAULI_1 = np.array([[0.0, 1.0], [1.0, 0.0]])


@dataclass(frozen=True)
class RayleighLayer:
    r"""A layer in a geophysical soil profile with Rayleigh waves.

    The half-space also counts as a "layer" here; more on that below.

    Attributes
    ----------
    h : float
        The thickness, in m (ignored for the half-space).
    v_p : float
        The speed of the horizontally oscillating wave, in m/s.
    v_s : float
        The speed of the vertically oscillating wave, in m/s.
    rho : float
        The density of the layer, in kg/m^3.

    Notes
    -----
    The half-space is the bottom-most layer in a geophysical profile,
    extending "forever" downward. It is, as far as I understand it, an
    acceptable simplification that avoids modelling more of the
    subsurface than geophysicists care to investigate.

    Also, I considered making an abstract `Layer` class for different
    types of layers, but I figured it would just be complete
    overengineering for a one-off final project like this.
    """

    h: float
    v_p: float
    v_s: float
    rho: float


def make_rayleigh_stiff_mat(
    c: float, freq: float, layers: list[RayleighLayer]
) -> np.ndarray:
    r"""Make the stiffness matrix of a soil profile with Rayleigh waves.

    Each layer contributes a 4×4 block, and the half-space contributes
    a 2×2 block. There are two rows/columns of overlap between each pair
    of neighbouring layers (thus representing forces that occur at the
    shared boundary).

    I derived the formulation here from Table 1 of the cited paper.[1]_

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
    K : np.ndarray
        The stiffness matrix of the profile from the surface down to the
        top of the half-space.

    See Also
    --------
    RayleighLayer
    make_rayleigh_layer_stiff_mat
    make_rayleigh_half_space_stiff_mat

    Notes
    -----
    Here goes my understanding of the physical intuition underlying this
    system - note that I am not a physicist, so I could be missing
    something here! (I'm not even a science student ... this is my first
    "physics" class in 7ish years.)

    The stiffness matrix `K` represents the relationship between forces
    and displacements at the boundaries of the layers in the geophysical
    soil profile. In particular, if `u` is a vector of displacements at
    the boundaries between layers, `Ku = F` gives the vector `F` of
    forces that occur at the boundaries.

    Rayleigh waves involve both a back-and-forth horizontal motion and
    an up-and-down vertical motion, so the stiffness matrix must account
    for both types of displacement (and, consequently, the forces
    associated with them). Thus, each layer contributes 1 row for each
    type of displacement at its top boundary, and 2 more at its bottom
    boundary, for a 4×4 block all in all. We only care about the top
    boundary of the half-space (i.e., how the penultimate layer
    interacts with the half-space), so the half-space contributes only a
    2×2 block.

    Finding a "mode" (a speed-frequency combination, or rather a curve
    of speeds as a function of frequency) where the system can sustain
    Rayleigh waves corresponds to `K` matrices that are singular. This
    is because waves are sustainable when there is no "resistance"
    (i.e., nonzero forces at the boundaries), so `K` needs to send a
    nonzero displacement vector to a zero force vector.

    Note also that `K` here can technically be complex because of
    negative square roots that appear in the formulation. However, for
    math-y reasons presented in Table 1 of the cited paper,[1]_ the
    imaginary components cancel out to real numbers for all possible
    speeds, so taking only the real part with the `.real` method in the
    helper functions below is solely to make Python happy (it doesn't
    lose any information at all).

    References
    ----------
    .. [1] Eduardo Kausel and José Manuel Roësset. Stiffness matrices
       for layered soils. *Bulletin of the Seismological Society of
       America*, 71(6):1743–1761, 1981.
    """
    omega = 2.0 * np.pi * freq
    k = omega / c
    n = N_DISP_PER_BDRY * len(layers)
    n_layer = N_DISP_PER_BDRY * N_BDRY_PER_LAYER
    K = np.zeros((n, n))

    for idx_layer in range(len(layers) - 1):
        idx_top = N_DISP_PER_BDRY * idx_layer
        idx_bottom = idx_top + n_layer
        block = make_rayleigh_layer_stiff_mat(c, k, layers[idx_layer])
        K[idx_top:idx_bottom, idx_top:idx_bottom] += block

    idx_last = n - N_DISP_PER_BDRY
    K[idx_last:, idx_last:] += make_rayleigh_half_space_stiff_mat(c, k, layers[-1])

    return K


def make_rayleigh_layer_stiff_mat(
    c: float, k: float, layer: RayleighLayer
) -> np.ndarray:
    r"""Make the 4×4 stiffness matrix of one layer with Rayleigh waves.

    I derived the formulation here from Table 1 of the cited paper.[1]_

    Parameters
    ----------
    c : float
        The speed `c`, in m/s.
    k : float
        The angular frequency of the wave divided by its speed, in
        rad/m.
    layer : RayleighLayer
        The layer (which cannot be the half-space).

    Returns
    -------
    np.ndarray
        The stiffness submatrix/block of the layer, with the two
        displacements of its top boundary first and those of its bottom
        boundary second.

    See Also
    --------
    RayleighLayer
    make_rayleigh_stiff_mat

    References
    ----------
    .. [1] Eduardo Kausel and José Manuel Roësset. Stiffness matrices
       for layered soils. *Bulletin of the Seismological Society of
       America*, 71(6):1743–1761, 1981.
    """
    shear = layer.rho * layer.v_s**2
    r = np.emath.sqrt(1.0 - (c / layer.v_p) ** 2)
    s = np.emath.sqrt(1.0 - (c / layer.v_s) ** 2)
    rs = r * s

    phase_r = k * r * layer.h
    phase_s = k * s * layer.h
    cosh_r = np.cosh(phase_r)
    sinh_r = np.sinh(phase_r)
    cosh_s = np.cosh(phase_s)
    sinh_s = np.sinh(phase_s)

    denom = 2.0 * (1.0 - cosh_r * cosh_s) + (1.0 / rs + rs) * sinh_r * sinh_s
    coef = (1.0 - s**2) / (2.0 * denom)

    diag_11 = (cosh_r * sinh_s - rs * cosh_s * sinh_r) / s
    diag_22 = (cosh_s * sinh_r - rs * cosh_r * sinh_s) / r
    off_diag = -(1.0 - cosh_r * cosh_s + rs * sinh_r * sinh_s)
    K11 = (
        coef * np.array([[diag_11, off_diag], [off_diag, diag_22]])
        - (1.0 + s**2) / 2.0 * PAULI_1
    )
    K22 = np.array([[K11[0, 0], -K11[0, 1]], [-K11[1, 0], K11[1, 1]]])
    K12 = coef * np.array(
        [
            [(rs * sinh_r - sinh_s) / s, -(cosh_r - cosh_s)],
            [cosh_r - cosh_s, (rs * sinh_s - sinh_r) / r],
        ]
    )

    blocks = np.block([[K11, K12], [K12.T, K22]])

    return (2.0 * k * shear * blocks).real


def make_rayleigh_half_space_stiff_mat(
    c: float, k: float, layer: RayleighLayer
) -> np.ndarray:
    r"""Make the half-space's 2×2 stiffness matrix with Rayleigh waves.

    I derived the formulation here from Table 1 of the cited paper.[1]_

    Parameters
    ----------
    c : float
        The speed `c`, in m/s.
    k : float
        The angular frequency of the wave divided by its speed, in
        rad/m.
    layer : RayleighLayer
        The half-space.

    Returns
    -------
    np.ndarray
        The stiffness matrix of the half-space, for the two
        displacements of its top boundary.

    See Also
    --------
    RayleighLayer
    make_rayleigh_stiff_mat

    References
    ----------
    .. [1] Eduardo Kausel and José Manuel Roësset. Stiffness matrices
       for layered soils. *Bulletin of the Seismological Society of
       America*, 71(6):1743–1761, 1981.
    """
    shear = layer.rho * layer.v_s**2
    r = np.emath.sqrt(1.0 - (c / layer.v_p) ** 2)
    s = np.emath.sqrt(1.0 - (c / layer.v_s) ** 2)
    rs = r * s

    coef = (1.0 - s**2) / (2.0 * (1.0 - rs))
    blocks = coef * np.array([[r, 1.0], [1.0, s]]) - PAULI_1

    return (2.0 * k * shear * blocks).real
