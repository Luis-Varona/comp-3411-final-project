# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

# I have friends who like saying "num-pee" instead of "num-pie," which I
# think is very amusing. Yes, I will leave this comment every time. :D
import numpy as np

from lu import lu_solve

# `TOL` is a reasonable default (the square root of the usual machine
# epsilon) taken from `scipy.optimize.fsolve`.
#
# Meanwhile, `N_ITER_PER_DIM` is another reasonable default I copied
# over from `scipy.sparse.linalg.eigsh`. I initially used `100(n + 1)`
# iterations (also from `scipy.optimize.fsolve`) for `n` dimensions, but
# I found that it took a while for barely any further speeds, so I
# switched to `10n` as below.
TOL = 1.49012e-08
N_ITER_PER_DIM = 10


def power_method(
    A: np.ndarray,
    factors: np.ndarray | None = None,
    perm: np.ndarray | None = None,
    inverse: bool = False,
) -> tuple[float, np.ndarray, bool]:
    r"""Compute smallest/largest eigenvalues using the power method.

    If the highest-magnitude eigenvalue is desired, set `inverse=False`
    and do not provide LU factorization outputs.

    If the smallest-magnitude eigenvalue (or rather, its multiplicative
    inverse) is desired, set `inverse=True` and provide LU factorization
    outputs.

    See Section 9.3 of the course textbook.[1]_

    Parameters
    ----------
    A : np.ndarray
        The square matrix whose eigenvalues are of interest.

    Optional Parameters
    -------------------
    factors : np.ndarray | None = None
        The LU factors of `A` (required if `inverse=True`).
    perm : np.ndarray | None = None
        The row order of the LU factorization of `A` (required if
        `inverse=True`).
    inverse : bool = False
        `False` if the largest-magnitude eigenvalue is desired; `True`
        if the (inverse of the) smallest-magnitude eigenvalue is
        desired.

    Returns
    -------
    lam : float
        (An estimate of) the largest-magnitude eigenvalue if
        `inverse=False`; (an estimate of) the multiplicative inverse of
        the smallest-magnitude eigenvalue if `inverse=True`.
    x : np.ndarray
        The corresponding eigenvector (estimate), scaled so that its
        largest-magnitude entry is 1.
    stopped : bool
        `True` if the pass limit was reached before the estimate
        converged; otherwise, `False`.

    See Also
    --------
    lu_factor
    lu_solve

    References
    ----------
    .. [1] Richard L. Burden, J. Douglas Faires, and Annette M. Burden.
       *Numerical Analysis*. Cengage Learning, tenth edition, 2016.
    """
    if inverse and (factors is None or perm is None):
        raise ValueError(
            "LU factors and row order must be provided to use the inverse power method"
        )

    if not inverse and (factors is not None or perm is not None):
        raise ValueError(
            "LU factors and row order are not relevant when using the plain power method"
        )

    n = A.shape[0]
    max_iter = N_ITER_PER_DIM * n
    x = np.ones(n)
    idx_largest = 0  # Any arbitrary starting index works here

    lam = 0.0
    error = np.inf
    zero_vector = False
    num_passes = 0

    while num_passes < max_iter and error >= TOL and not zero_vector:
        if inverse:
            y = lu_solve(factors, perm, x)
        else:
            y = A @ x

        # The previous largest entry of `x` was 1, so `y[idx_largest]`
        # (as `x` is used to approximate an eigenvector) is an estimate
        # of the eigenvalue corresponding to that eigenvector
        lam = float(y[idx_largest])
        idx_largest = int(np.argmax(np.abs(y)))

        # If `y` is the zero vector, then `A` is singular, so we stop.
        # By construction, this is impossible when applying the
        # *inverse* power method, since solving a nonsingular matrix
        # never gives zero.
        if y[idx_largest] == 0.0:
            zero_vector = True
        else:
            y_scaled = y / y[idx_largest]
            # `error` measures how much our eigenvector estimate `x`
            # changes from one iteration to the next
            error = float(np.max(np.abs(x - y_scaled)))
            x = y_scaled

        num_passes += 1

    stopped = error >= TOL and not zero_vector

    return lam, x, stopped
