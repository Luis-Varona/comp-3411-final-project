# COMP 3411 Final Project

![License: MIT](https://img.shields.io/badge/License-MIT-pink.svg)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-rebeccapurple.svg)](https://github.com/astral-sh/ruff)

This is my (Luis M. B. Varona) Fall 2026 final project for *COMP/MATH/PHYS 3411: Numerical Analysis* with Dr. Catherine Lovekin at Mount Allison University. I use an eigenvalue/LU-based numerical method to find modes in geophysical soil profiles with Rayleigh waves, comparing against the `disba` package's standard determinant scanning method.

By the way, Dr. Lovekin, I really hope you enjoy all the humorous comments *dispersed* (pun intended) throughout this codebase. :)

The slides (including LaTeX source code) used in my project presentation are available, quite predictably, in `slides/`.

## Project overview

A geophysical soil profile is a stack of horizontal layers (idealized so that they are flat in this formulation) sitting on a "half-space" that extends downward forever. At any given frequency, Rayleigh waves (or any types of waves, really, but I have chosen Rayleigh waves) can only sustain themselves propagating through the profile at certain speeds. I describe the profile with a stiffness matrix that is a function of frequency and speed,[^KR81] and a frequency-speed pair works if and only if the associated stiffness matrix is singular.

Usually, determinant scanning is used to find the frequencies and speeds at which the stiffness matrix becomes singular. (Technically, a more complicated implementation - that I do not fully understand - is used that computes a scalar function in lieu of the actual determinant and matrix, as in the commonly used `disba` package.[^Luu24]) I have devised my own (preliminary, to be improved upon later) method using methods primarily from the course textbook.[^BFB16] In particular, I use an LU factorization and the inverse power method to find the closest eigenvalue to zero and measure that instead.

Approaches that similarly track how close the stiffness matrix is to singular (or the size of some scalar function, which is often used in lieu of such a matrix) have precedent.[^Low95]<sup>,</sup>[^Kes96]<sup>,</sup>[^PWC26] Their (and my) advantage over disba/determinant scanning is that a sign check of the determinant/function misses pairs of speeds that fall within the same step - that is, the function whose sign is evaluated changes sign twice and ends up back where it started, all within a small enough interval that the valid speeds are missed altogether. Methods that track size rather than just sign, on the other hand, can still detect "dips" in those intervals and thus avoid missing valid speeds.[^PWC26]

I first validate my method against a small single-layer profile with existing published values,[^FGM+20] then compare it against `disba` on a published profile[^PWC26] at 1000 frequencies from 1 to 100 Hz. My method found 525 speeds that `disba` missed, although `disba` did find 3,768 speeds that my method missed. (No approach, regardless of type, seems to avoid missing speeds entirely.[^HQLC15]) Furthermore, `disba` was significantly faster (under 5 seconds versus my method's 21ish minutes) - much of this was because I hand-coded my algorithms in pure Python for the sake of the course, though.

I suspect that most of my misses come from tracking only the eigenvalue closest to zero - consider a scenario where over some interval [*c*, *c* + step], the smallest eigenvalue at the endpoints remains far from zero throughout the whole interval, but the second-smallest eigenvalue at the endpoints crosses zero within the interval (which my method refrains from tracking). Counting how many eigenvalues are negative at each grid speed would catch this, since it changes whenever any eigenvalue crosses zero.[^WW71] (`disba` has the advantage of already effectively doing this via its sign-tracking, although it misses instances where multiple eigenvalues cross zero within the same step.)

As mentioned above, methods do exist that already use this size-tracking (cf. sign-tracking) idea. My goal with this project is truly to create something that can compete with these existing methods as something qualitatively different, improving in at least some way on their shortcomings. I have made a (non-exhaustive, and not too in-depth) table summarizing how, once I improve my method further, I expect it to compare against these existing approaches.

| Method | Measure evaluated | My method's advantage |
|---|---|---|
| Global matrix method[^Low95] | Absolute value of the determinant | For larger matrices, the absolute value of the determinant can be blown up by many large eigenvalues even when one eigenvalue is close to zero, which my method does not suffer from |
| Boundary integral–normal mode method[^Kes96] | Smallest singular value (how close a matrix is to singular, as a number that is never negative) | I track both sign and size, so I can (once improved) track both sign changes and dips (they track only dips) |
| Reciprocal condition number method[^Hal23] | Reciprocal condition number (one over the 1-norm of the matrix times the 1-norm of its inverse) | Same as above |
| Quadratic extrema interpolation[^PWC26] | A very complicated scalar function I do not fully understand yet | Unclear (need to read it further - this is also the paper whose profile model I used, by the way) |

Finally, I will note that a banded LU routine would outperform the current plain LU implementation in every way with no drawbacks, but I did not implement it here and now because I saw no need to for the sake of the course project. (Also, the current matrices are not nearly large enough to require it.) That (plus coding this all up in a more performant language, or even just calling `scipy` directly rather than hand-coding my own routines) would help close the speed gap to `disba`.

## Usage

Assuming one has `uv` installed, one can simply run `bash final_project.sh` to execute environment setup, automated (validation) testing, and the main program (which writes some data and logs, and produces select plots). If not, the `requirements.txt` and `requirements-dev.txt` files allow one to run analogous commands using `pip` to set up the environment first (in contrast to the `uv`-based setup in `final_project.sh`).

The input data is in `data/`, the output data from my run is in `results/`, the logs from my run are in `logs/`, and the plots from my run are in `figures/`. The source code itself, of course, is in `src/`.

## References

[^BFB16]: Richard L. Burden, J. Douglas Faires, and Annette M. Burden. *Numerical Analysis*. Cengage Learning, tenth edition, 2016.
[^FGM+20]: Thomas Forbriger, Lingli Gao, Peter Malischewsky, Matthias Ohrnberger, and Yudi Pan. A single Rayleigh mode may exist with multiple values of phase-velocity at one frequency. *Geophysical Journal International*, 222(1):582–594, 2020.
[^Hal23]: Halliburton Energy Services. US Patent 11,567,228 B2, 2023.
[^HQLC15]: F. Hernando Quintanilla, M. J. S. Lowe, and R. V. Craster. Modeling guided elastic waves in generally anisotropic media using a spectral collocation method. *The Journal of the Acoustical Society of America*, 137(3):1180–1194, 2015.
[^Kes96]: Ronald T. Kessel. *Scattering of Elastic Waves in Layered Media: A Boundary Integral—Normal Mode Method*. PhD thesis, University of Victoria, 1996. http://hdl.handle.net/1828/6333.
[^KR81]: Eduardo Kausel and José Manuel Roësset. Stiffness matrices for layered soils. *Bulletin of the Seismological Society of America*, 71(6):1743–1761, 1981.
[^Low95]: Michael J. S. Lowe. Matrix techniques for modeling ultrasonic waves in multilayered media. *IEEE Transactions on Ultrasonics, Ferroelectrics and Frequency Control*, 42(4):525–542, 1995.
[^Luu24]: Keurfon Luu. *disba: Numba-accelerated computation of surface wave dispersion*. Version 0.7.0. Zenodo, 2024. doi:10.5281/zenodo.14534395.
[^PWC26]: Lei Pan, Jiannan Wang, and Xiaofei Chen. Surface-wave dispersion curve computation and inversion: A framework integrating quadratic extrema interpolation and randomized layering with multiple initial models. *Bulletin of the Seismological Society of America*, 116(3):902–922, 2026.
[^WW71]: W. H. Wittrick and F. W. Williams. A general algorithm for computing natural frequencies of elastic structures. *The Quarterly Journal of Mechanics and Applied Mathematics*, 24(3):263–284, 1971.
