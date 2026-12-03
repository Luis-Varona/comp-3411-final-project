# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied,
# modified, or distributed except according to those terms.

import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt

# I have friends who like saying "num-pee" instead of "num-pie," which I
# think is very amusing. Yes, I will leave this comment every time. :D
import numpy as np
import seaborn as sns
from loguru import logger

from disba_mode_search import find_speeds_disba
from lu_mode_search import find_speeds_lu, make_speed_grid
from profile_loading import load_profile
from speed_comparison import compare_speeds

LOG_LEVEL = "INFO"
DPI = 300
HEADER = ["freq", "speed", "category"]

ROOT_DIR = Path(__file__).resolve().parent.parent
PROFILE_PATH = ROOT_DIR / "data" / "PWC26_model1.csv"
RESULTS_DIR = ROOT_DIR / "results"
FIGS_DIR = ROOT_DIR / "figures"
LOGS_DIR = ROOT_DIR / "logs"
FREQ_LOW = 1.0
FREQ_HIGH = 100.0
N_FREQS = 1000

LABELS = {
    "both": "Both methods",
    "only_lu": "LU method only",
    "only_disba": "disba only",
    "last_cell_lu": "Last cell (not compared)",
    "last_cell_disba": "Last cell (not compared)",
}
PLOT_LABELS = [
    "Both methods",
    "LU method only",
    "disba only",
    "Last cell (not compared)",
]
# Accessibility :)
COLOURS = dict(zip(PLOT_LABELS, sns.color_palette("colorblind")))

# This close-up shows the pair of speeds near 19.7 Hz that my search
# finds but disba misses (on the Pan et al. 2026 profile used in my run)
CLOSEUP_FREQS = (17.0, 23.0)
CLOSEUP_SPEEDS = (240.0, 300.0)

DOT_SIZE = 4
CLOSEUP_DOT_SIZE = 16

ILLUS_ROOT = 0.2
ILLUS_TRIED = 0.8
ILLUS_N_POINTS = 1_000


def main() -> None:
    r"""Compare my search against disba, and save the results and plots.

    In particular, this program produces four plots: an illustration of
    where my method might beat disba in theory, the actual dispersion
    curves found by both methods, a close-up of the pair of speeds near
    19.7 Hz that my search finds but disba misses, and the total number
    of speeds found by each method.

    Notes
    -----
    My run uses 1000 evenly spaced frequencies from 1 to 100 Hz - the
    same sampling that the cited paper uses to benchmark its own
    method.[1]_

    References
    ----------
    .. [1] Lei Pan, Jiannan Wang, and Xiaofei Chen. Surface-wave
       dispersion curve computation and inversion: A framework
       integrating quadratic extrema interpolation and randomized
       layering with multiple initial models. *Bulletin of the
       Seismological Society of America*, 116(3):902–922, 2026.
    """
    name = PROFILE_PATH.stem

    for directory in [RESULTS_DIR, FIGS_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # Remove pesky debug-level messages (e.g., from other libraries),
    # then add back error and info messages
    logger.remove()
    logger.add(sys.stderr, level=LOG_LEVEL)
    logger.add(LOGS_DIR / f"{name}_speeds.log", level=LOG_LEVEL, mode="w")

    # Load the profile and prepare the frequencies/speeds to test
    layers = load_profile(PROFILE_PATH)
    freqs = np.linspace(FREQ_LOW, FREQ_HIGH, N_FREQS).tolist()
    speed_grid = make_speed_grid(layers)

    time_lu = 0.0
    time_disba = 0.0
    rows = []

    for freq in freqs:
        start = time.perf_counter()
        speeds_lu = find_speeds_lu(freq, layers, speed_grid)
        time_lu += time.perf_counter() - start

        start = time.perf_counter()
        speeds_disba = find_speeds_disba(freq, layers)
        time_disba += time.perf_counter() - start

        comparison = compare_speeds(speeds_lu, speeds_disba, speed_grid[-2])

        for c in comparison.both:
            rows.append([freq, c, "both"])

        for c in comparison.only_lu:
            rows.append([freq, c, "only_lu"])

        for c in comparison.only_disba:
            rows.append([freq, c, "only_disba"])

        for c in comparison.last_cell_lu:
            rows.append([freq, c, "last_cell_lu"])

        for c in comparison.last_cell_disba:
            rows.append([freq, c, "last_cell_disba"])

        logger.info(
            "{} Hz: {} speeds found by both, {} speeds found only by my search, {} speeds found only by disba; "
            "last cell: {} speeds found by my search, {} speeds found by disba",
            freq,
            len(comparison.both),
            len(comparison.only_lu),
            len(comparison.only_disba),
            len(comparison.last_cell_lu),
            len(comparison.last_cell_disba),
        )

    totals = {}

    for category in LABELS:
        totals[category] = 0

    for row in rows:
        totals[row[2]] += 1

    # I am logging the time taken by each method so I can compare their
    # performances in README.md (and in my presentation), even though
    # it's not necessary for the output data or figures
    logger.info("Total time taken by my search: {} s", time_lu)
    logger.info("Total time taken by disba: {} s", time_disba)
    logger.info(
        "Totals: {} speeds found by both, {} speeds found only by my search, {} speeds found only by disba; "
        "last cell: {} speeds found by my search, {} speeds found by disba",
        totals["both"],
        totals["only_lu"],
        totals["only_disba"],
        totals["last_cell_lu"],
        totals["last_cell_disba"],
    )

    # The output CSV file data will be similarly named to the input file
    output_path = RESULTS_DIR / f"{name}_speeds.csv"

    with output_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        writer.writerows(rows)

    logger.info("Wrote {} rows to {}", len(rows), output_path)

    plot_speeds(
        FIGS_DIR / f"{name}_speeds.png",
        rows,
        "Speeds found by each method",
        None,
        None,
        DOT_SIZE,
    )
    plot_speeds(
        FIGS_DIR / f"{name}_closeup.png",
        rows,
        "Speeds found by each method (close-up)",
        CLOSEUP_FREQS,
        CLOSEUP_SPEEDS,
        CLOSEUP_DOT_SIZE,
    )
    plot_totals(FIGS_DIR / f"{name}_totals.png", totals)
    plot_illustration(FIGS_DIR / "illustration.png")
    logger.info("Saved the plots to {}", FIGS_DIR)


def plot_speeds(
    path: Path,
    rows: list[list[float | str]],
    title: str,
    freq_lims: tuple[float, float] | None,
    speed_lims: tuple[float, float] | None,
    dot_size: float,
) -> None:
    r"""Plot every speed found against its frequency, coloured by label.

    Parameters
    ----------
    path : Path
        The path of the output plot file.
    rows : list[list[float | str]]
        The data rows (one per speed, with frequency, the speed itself,
        and category).
    title : str
        The plot title.
    freq_lims : tuple[float, float] | None
        The range of frequencies to show, in Hz (or `None` to show all).
    speed_lims : tuple[float, float] | None
        The range of speeds to show, in m/s (or `None` to show all).
    dot_size : float
        The size of each dot.
    """
    freqs = []
    speeds = []
    labels = []

    # Only the speeds within the limits (if any) are kept
    for freq, c, category in rows:
        in_freqs = freq_lims is None or freq_lims[0] <= freq <= freq_lims[1]
        in_speeds = speed_lims is None or speed_lims[0] <= c <= speed_lims[1]

        if in_freqs and in_speeds:
            freqs.append(freq)
            speeds.append(c)
            labels.append(LABELS[category])

    hue_order = []

    for label in PLOT_LABELS:
        if label in labels:
            hue_order.append(label)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    sns.scatterplot(
        x=freqs,
        y=speeds,
        hue=labels,
        hue_order=hue_order,
        palette=COLOURS,
        s=dot_size,
        linewidth=0,
        ax=ax,
    )

    if freq_lims is not None:
        ax.set_xlim(freq_lims)

    if speed_lims is not None:
        ax.set_ylim(speed_lims)

    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Speed (m/s)")
    sns.move_legend(
        ax, "upper left", bbox_to_anchor=(1.0, 1.0), markerscale=2.0, title=None
    )
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_totals(path: Path, totals: dict[str, int]) -> None:
    r"""Plot the number of speeds found by each method.

    The last cell is excluded, since speeds there are not compared
    between the two methods (see `speed_comparison.compare_speeds`).

    Parameters
    ----------
    path : Path
        The path of the output plot file.
    totals : dict[str, int]
        The number of speeds in each category.
    """
    labels = [LABELS["both"], LABELS["only_lu"], LABELS["only_disba"]]
    counts = [totals["both"], totals["only_lu"], totals["only_disba"]]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    sns.barplot(x=labels, y=counts, hue=labels, palette=COLOURS, legend=False, ax=ax)

    # Write each count just above the corresponding bar
    for idx in range(len(counts)):
        ax.text(
            idx,
            counts[idx],
            f"{counts[idx]:,}",
            ha="center",
            va="bottom",
            # It was going above the top horizontal separator
            fontsize="small",
        )

    ax.set_title("Speeds found by each method (last cell excluded)")
    ax.set_xlabel("")
    ax.set_ylabel("Number of speeds")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_illustration(path: Path) -> None:
    r"""Plot an example of where my method might beat disba in theory.

    This illustration is a "mockup" (just some synthetic data not even
    from an actual matrix, just normal high-school functions) with no
    scale. It shows an example of an interval with endpoints at
    `-ILLUS_TRIED` and `ILLUS_TRIED`, and the two speeds (found by my
    method but missed by determinant scanning) at `-ILLUS_ROOT` and
    `ILLUS_ROOT`.

    Parameters
    ----------
    path : Path
        The path of the output plot file.
    """
    xs = np.linspace(-1.0, 1.0, ILLUS_N_POINTS)
    dets = xs**2 - ILLUS_ROOT**2
    lams = np.where(xs < 0.0, -xs - ILLUS_ROOT, ILLUS_ROOT - xs)
    xs_tried = np.array([-ILLUS_TRIED, ILLUS_TRIED])
    dets_tried = xs_tried**2 - ILLUS_ROOT**2
    lams_tried = np.where(xs_tried < 0.0, -xs_tried - ILLUS_ROOT, ILLUS_ROOT - xs_tried)
    colours = sns.color_palette("colorblind")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))

    axes[0].plot(xs, dets, color=colours[0])
    axes[0].scatter(xs_tried, dets_tried, color=colours[3], zorder=3)
    axes[0].set_ylabel("Determinant")

    axes[1].plot(xs, lams, color=colours[2], label="Smallest-magnitude eigenvalue")
    axes[1].plot(xs, np.abs(lams), color=colours[7], label="Absolute value")
    axes[1].scatter(xs_tried, lams_tried, color=colours[3], zorder=3)
    axes[1].set_ylabel("Smallest-magnitude eigenvalue")
    axes[1].legend(loc="lower left")

    for ax in axes:
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xlabel("Speed")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Determinant scanning vs. LU-based method")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
