"""Synthetic generators of the mechanism protocol (docs/project/03-data.md, R20).

twonorm, threenorm and ringnorm follow the definitions in R20 (02-literature.md);
waveform follows ``waveform.c`` of the UCI repository (D. Aha, 1988, "Waveform Database
Generator (Version 1)"), which implements the CART book's 21-attribute problem.

Every generator takes ``(n, rng)`` and returns ``(X float32 (n, d), y intp (n,))`` with
equiprobable classes drawn at random, as in R20 and in ``waveform.c``.
"""

import numpy as np

D = 20  # attributes of twonorm, threenorm and ringnorm


def twonorm(n, rng):
    """Two normals with identity covariance and means +-(a, ..., a), a = 2/sqrt(20)."""
    a = 2 / np.sqrt(D)
    y = rng.integers(0, 2, n)
    sign = np.where(y == 0, 1.0, -1.0)[:, None]
    X = rng.normal(size=(n, D)) + sign * a
    return X.astype(np.float32), y.astype(np.intp)


def threenorm(n, rng):
    """Class 0: equal mixture of normals at +-(a, ..., a); class 1: normal at (a, -a, a, ...).

    Identity covariance, a = 2/sqrt(20).
    """
    a = 2 / np.sqrt(D)
    y = rng.integers(0, 2, n)
    mixture_sign = np.where(rng.integers(0, 2, n) == 0, 1.0, -1.0)[:, None]
    alternating = a * np.where(np.arange(D) % 2 == 0, 1.0, -1.0)
    means = np.where((y == 0)[:, None], mixture_sign * a, alternating)
    X = rng.normal(size=(n, D)) + means
    return X.astype(np.float32), y.astype(np.intp)


def ringnorm(n, rng):
    """Class 0: normal at 0 with covariance 4 I; class 1: normal at (a, ..., a), cov I, a = 1/sqrt(20)."""
    a = 1 / np.sqrt(D)
    y = rng.integers(0, 2, n)
    Z = rng.normal(size=(n, D))
    X = np.where((y == 0)[:, None], 2.0 * Z, Z + a)
    return X.astype(np.float32), y.astype(np.intp)


def _waveform_bases():
    """The three base waves h of ``waveform.c`` (21 points each, triangles of height 6)."""
    h = np.zeros((3, 21))
    h[0, 1:7] = np.arange(1, 7)  # i = 1..6 -> 1..6
    h[0, 7:12] = np.arange(5, 0, -1)  # i = 7..11 -> 5..1
    h[1, 9:15] = np.arange(1, 7)  # i = 9..14 -> 1..6
    h[1, 15:20] = np.arange(5, 0, -1)  # i = 15..19 -> 5..1
    h[2, 5:11] = np.arange(1, 7)  # i = 5..10 -> 1..6
    h[2, 11:16] = np.arange(5, 0, -1)  # i = 11..15 -> 5..1
    return h


WAVEFORM_BASES = _waveform_bases()
WAVEFORM_PAIRS = np.array([[0, 1], [0, 2], [1, 2]])  # class c mixes these two bases


def waveform(n, rng):
    """u * h_i + (1 - u) * h_j + N(0, 1) noise, u uniform on {0, 0.001, ..., 1}."""
    y = rng.integers(0, 3, n)
    u = rng.integers(0, 1001, n)[:, None] / 1000
    first, second = WAVEFORM_PAIRS[y].T
    X = u * WAVEFORM_BASES[first] + (1 - u) * WAVEFORM_BASES[second]
    X = X + rng.normal(size=(n, 21))
    return X.astype(np.float32), y.astype(np.intp)


GENERATORS = {
    "twonorm": twonorm,
    "threenorm": threenorm,
    "ringnorm": ringnorm,
    "waveform": waveform,
}
