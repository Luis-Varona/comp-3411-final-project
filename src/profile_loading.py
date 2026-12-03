# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

import csv
from pathlib import Path

from surface_waves import RayleighLayer

HEADER = ["h", "v_p", "v_s", "rho"]


def load_profile(path: Path) -> list[RayleighLayer]:
    r"""Load a geophysical soil profile from a CSV file.

    The input file must start with the header row `HEADER`, followed by
    one row per layer from top to bottom (with the half-space last).
    Otherwise, a `ValueError` is raised.

    Parameters
    ----------
    path : Path
        The path to the CSV file.

    Returns
    -------
    layers : list[RayleighLayer]
        The layers from top to bottom (with the half-space last).

    See Also
    --------
    surface_waves.RayleighLayer

    Notes
    -----
    All values are in SI units (m, m/s, and kg/m^3). The half-space's
    thickness is ignored, so 0 is used as an arbitrary value.
    """
    with path.open(newline="") as file:
        rows = list(csv.reader(file))

    if len(rows) < 2 or rows[0] != HEADER:
        raise ValueError(
            f"The input file {path} must have the header {','.join(HEADER)} and at least one layer row"
        )

    layers = []

    for idx_row in range(1, len(rows)):  # Skip the header row
        row = rows[idx_row]

        if len(row) != len(HEADER):
            # Show the 1-indexed line number as a CSV viewer would
            raise ValueError(f"{path}, line {idx_row + 1}: expected 4 values")

        h = float(row[0])
        v_p = float(row[1])
        v_s = float(row[2])
        rho = float(row[3])

        if v_p <= 0.0 or v_s <= 0.0 or rho <= 0.0:
            raise ValueError(
                f"{path}, line {idx_row + 1}: speeds and density must be positive"
            )

        # Soil layers are, by physical necessity, of positive thickness!
        # (How would that even work otherwise? I'm sure some quantum
        # physicist out there will say something I'll completely fail to
        # comprehend about negative/imaginary length, or something ...)
        if idx_row < len(rows) - 1 and h <= 0.0:
            raise ValueError(f"{path}, line {idx_row + 1}: thickness must be positive")

        layers.append(RayleighLayer(h, v_p, v_s, rho))

    return layers
