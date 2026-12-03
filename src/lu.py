# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

# I have friends who like saying "num-pee" instead of "num-pie," which I
# think is very amusing. Yes, I will leave this comment every time. :D
import numpy as np


def lu_factor(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    r"""Factorize a square matrix `A` as `PA = LU`.

    Here, `P` is a permutation matrix, `L` is lower triangular, and `U`
    is upper triangular.

    See Section 6.2 of the course textbook.[1]_

    Parameters
    ----------
    A : np.ndarray
        The square matrix to factorize.

    Returns
    -------
    factors : np.ndarray
        A 2D array of the LU factors (`L + U` minus the identity,
        pre-multiplied by the inverse of `P`).
    perm : np.ndarray
        The permutation of the rows of `A` to which `P` corresponds.
    zero_pivot : bool
        `True` if a zero pivot was encountered during factorization;
        otherwise, `False`.

    See Also
    --------
    lu_solve

    Notes
    -----
    I know I said initially that I would implement a banded LU (or
    banded RRQR, which has been an algorithm I've been working on for
    some time). However, in the interest of time (I'm taking 7 courses
    this term, and RAing for 3 professors, which I *know* was a bad
    decision! Everyone keeps telling me!!!), I decided to just implement
    a standard LU factorization.

    Indeed, the geophysical profiles being processed in the rest of the
    codebase are (represented by matrices that are) small enough to not
    require the bells-and-whistles of banded LU/RRQR. (Also, I could've
    just called `scipy.linalg.lu_factor`, but I felt like that defeated
    the purpose of the project.)

    References
    ----------
    .. [1] Richard L. Burden, J. Douglas Faires, and Annette M. Burden.
       *Numerical Analysis*. Cengage Learning, tenth edition, 2016.
    """
    n = A.shape[0]
    factors = A.copy()
    perm = np.arange(n)  # Start from the identity permutation
    zero_pivot = False
    idx_col = 0

    # Stop pivoting when all columns have been processed or a column is
    # encountered whose diagonal-and-below entries are all zero
    while idx_col < n - 1 and not zero_pivot:
        idx_pivot = idx_col

        for idx_row in range(idx_col + 1, n):
            candidate = abs(factors[perm[idx_row], idx_col])
            largest = abs(factors[perm[idx_pivot], idx_col])

            if candidate > largest:
                idx_pivot = idx_row

        # `idx_pivot` is the position of the highest-magnitude entry in
        # column `idx_col`, so if the entry here is zero, we know that
        # everything below is zero as well
        if factors[perm[idx_pivot], idx_col] == 0.0:
            zero_pivot = True
        else:
            perm[idx_col], perm[idx_pivot] = perm[idx_pivot], perm[idx_col]
            pivot = factors[perm[idx_col], idx_col]
            pivot_row = factors[perm[idx_col], idx_col + 1 :]

            for idx_row in range(idx_col + 1, n):
                multiplier = factors[perm[idx_row], idx_col] / pivot
                factors[perm[idx_row], idx_col + 1 :] -= multiplier * pivot_row
                factors[perm[idx_row], idx_col] = multiplier

        idx_col += 1

    if not zero_pivot and factors[perm[n - 1], n - 1] == 0.0:
        zero_pivot = True

    return factors, perm, zero_pivot


def lu_solve(factors: np.ndarray, perm: np.ndarray, b: np.ndarray) -> np.ndarray:
    r"""Solve the system `Ax = b` using the LU factorization `PA = LU`.

    This cannot be used when the LU factorization of `A` suffers from a
    zero pivot.

    See Section 6.5 of the course textbook.[1]_

    Parameters
    ----------
    factors : np.ndarray
        The LU factors of (the square matrix) `A`.
    perm : np.ndarray
        The permutation array from the LU factorization.
    b : np.ndarray
        The right-hand side vector.

    Returns
    -------
    x : np.ndarray
        The solution vector.

    See Also
    --------
    lu_factor

    Notes
    -----
    As noted in the docstring of `lu_factor`, I could've just called
    `scipy.linalg.lu_solve`, but that probably would've run counter to
    the spirit of the project (which, overall, has been really fun!).
    (It really would've made the code much faster, but I asked my best
    friend and she said she didn't think it was a good idea.)

    References
    ----------
    .. [1] Richard L. Burden, J. Douglas Faires, and Annette M. Burden.
       *Numerical Analysis*. Cengage Learning, tenth edition, 2016.
    """
    n = factors.shape[0]
    y = np.empty(n)
    x = np.empty(n)

    for i in range(n):
        y[i] = b[perm[i]] - factors[perm[i], :i] @ y[:i]

    for i in range(n):
        idx = n - 1 - i
        residual = y[idx] - factors[perm[idx], idx + 1 :] @ x[idx + 1 :]
        x[idx] = residual / factors[perm[idx], idx]

    return x
