# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

import csv
from pathlib import Path

from lu_mode_search import find_speeds_lu, make_speed_grid
from profile_loading import load_profile

DATA_DIR = Path(__file__).parent / "test_profiles"
PROFILE_PATH = DATA_DIR / "FGM+20_loh.csv"
PRINTED_PATH = DATA_DIR / "FGM+20_fig7.csv"
HEADER = ["freq", "slowness"]

# The Forbriger et al. 2020 source prints its slownesses to 4 decimal
# places, so I've elected to use a relative error tolerance of 4
# significant figures in validating my method
PRINTED_TOL = 5.0e-4


def test_printed_slownesses() -> None:
    r"""Validate my search against Figure 7 of the cited paper.[1]_

    For each printed slowness (i.e., the multiplicative inverse of a
    speed, in s/m), at least one slowness found by my search at the same
    frequency must match it to a relative error within `PRINTED_TOL`.

    Notes
    -----
    The figure prints slownesses in s/km; I converted them to s/m in the
    CSV file so that everything in this project is in SI units.

    Additionally, the inherent comparison to disba in the main program
    already serves as validation of a sort, as disba is a widely used
    and trusted method for this type of work. However, it is not a
    perfect oracle (indeed, much of the point of my project is finding
    ways in which to improve upon it) - this is where the printed
    slowness values from the cited paper come in.[1]_ As such, this
    serves as an additional sanity check and layer (pun intended) of
    validation.

    References
    ----------
    .. [1] Thomas Forbriger, Lingli Gao, Peter Malischewsky, Matthias
       Ohrnberger, and Yudi Pan. A single Rayleigh mode may exist with
       multiple values of phase-velocity at one frequency. *Geophysical
       Journal International*, 222(1):582–594, 2020.
    """
    layers = load_profile(PROFILE_PATH)
    speed_grid = make_speed_grid(layers)

    with PRINTED_PATH.open(newline="") as file:
        rows = list(csv.reader(file))

    assert rows[0] == HEADER

    speeds_by_freq = {}

    for idx_row in range(1, len(rows)):
        freq = float(rows[idx_row][0])
        printed = float(rows[idx_row][1])

        if freq not in speeds_by_freq:
            speeds_by_freq[freq] = find_speeds_lu(freq, layers, speed_grid)

        rel_diffs = []

        for c in speeds_by_freq[freq]:
            rel_diffs.append(abs(1.0 / c - printed) / printed)

        assert min(rel_diffs) <= PRINTED_TOL
