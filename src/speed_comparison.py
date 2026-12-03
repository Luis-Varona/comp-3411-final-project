# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

from dataclasses import dataclass

from lu_mode_search import MERGE_TOL


@dataclass(frozen=True)
class SpeedComparison:
    r"""The speeds found at one frequency, sorted by method invoked.

    Attributes
    ----------
    both : list[float]
        The speeds found by both my search and disba, in m/s (as found
        by my search - the two numerical methods ultimately find very
        close but nonetheless unequal speeds).
    only_lu : list[float]
        The speeds found only by my search, in m/s.
    only_disba : list[float]
        The speeds found only by disba, in m/s.
    last_cell_lu : list[float]
        The speeds found by my search in the last cell, in m/s.
    last_cell_disba : list[float]
        The speeds found by disba in the last cell, in m/s.

    See Also
    --------
    compare_speeds

    Notes
    -----
    The "last cell" is the bit between the last two speeds in my
    search's speed grid, ending exactly at the half-space's `v_s`.
    Speeds in it are not compared to disba's (see `compare_speeds` for
    precisely why).
    """

    both: list[float]
    only_lu: list[float]
    only_disba: list[float]
    last_cell_lu: list[float]
    last_cell_disba: list[float]


def compare_speeds(
    speeds_lu: list[float], speeds_disba: list[float], last_cell_start: float
) -> SpeedComparison:
    r"""Compare the speeds found at one frequency by both methods.

    Two speeds count as the same if they differ by less than
    `MERGE_TOL` times disba's speed (which, given that disba is the
    established method, is used as the baseline over my found speeds).

    Parameters
    ----------
    speeds_lu : list[float]
        The speeds found by my search, in m/s.
    speeds_disba : list[float]
        The speeds found by disba, in m/s.
    last_cell_start : float
        The penultimate speed on my search's speed grid, in m/s.

    Returns
    -------
    SpeedComparison
        The speeds, sorted by method invoked.

    See Also
    --------
    SpeedComparison

    Notes
    -----
    I deliberately excluded the last cell from the comparison because my
    search ends exactly at the half-space's `v_s`, whereas disba's last
    5 m/s step crosses it. disba can therefore miss a speed just below
    `v_s` that mine finds, making the comparison unfair.

    `MERGE_TOL` (1e-6, defined in the `lu_mode_search` module) is also
    the precision to which disba refines its speeds, so any two speeds
    closer than that cannot be disambiguated reliably.
    """
    speeds_lu_below = []
    last_cell_lu = []
    speeds_disba_below = []
    last_cell_disba = []

    for c in speeds_lu:
        if c > last_cell_start:
            last_cell_lu.append(c)
        else:
            speeds_lu_below.append(c)

    for c in speeds_disba:
        if c > last_cell_start:
            last_cell_disba.append(c)
        else:
            speeds_disba_below.append(c)

    close_pairs = []

    # Compare all speeds below the last cell from both methods
    for idx_lu in range(len(speeds_lu_below)):
        for idx_disba in range(len(speeds_disba_below)):
            c_lu = speeds_lu_below[idx_lu]
            c_disba = speeds_disba_below[idx_disba]
            diff = abs(c_lu - c_disba)

            if diff < MERGE_TOL * c_disba:
                close_pairs.append((diff, idx_lu, idx_disba))

    # Each speed can only be matched to one speed from the other method.
    # Thus, we compare closest pairs first, to ensure that each speed is
    # truly matched to its closest counterpart (if any exists).
    close_pairs.sort()
    matched_lu = [False] * len(speeds_lu_below)
    matched_disba = [False] * len(speeds_disba_below)
    both = []

    for pair in close_pairs:
        idx_lu = pair[1]
        idx_disba = pair[2]

        if not matched_lu[idx_lu] and not matched_disba[idx_disba]:
            matched_lu[idx_lu] = True
            matched_disba[idx_disba] = True
            both.append(speeds_lu_below[idx_lu])

    both.sort()
    only_lu = []
    only_disba = []

    for idx_lu in range(len(speeds_lu_below)):
        if not matched_lu[idx_lu]:
            only_lu.append(speeds_lu_below[idx_lu])

    for idx_disba in range(len(speeds_disba_below)):
        if not matched_disba[idx_disba]:
            only_disba.append(speeds_disba_below[idx_disba])

    return SpeedComparison(both, only_lu, only_disba, last_cell_lu, last_cell_disba)
