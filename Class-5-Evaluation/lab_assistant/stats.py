"""Statistics for repeated runs, judges and canary deployments."""

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import binom, norm


def wilson_interval(passes: ArrayLike, runs: int, confidence: float = 0.95) -> tuple:
    """Return the Wilson score interval (low, high) of a pass rate; accepts arrays."""
    z = norm.ppf(0.5 + confidence / 2)
    rate = np.asarray(passes) / runs
    centre = (rate + z**2 / (2 * runs)) / (1 + z**2 / runs)
    half = z / (1 + z**2 / runs) * np.sqrt(rate * (1 - rate) / runs + z**2 / (4 * runs**2))
    return centre - half, centre + half


def wald_interval(passes: ArrayLike, runs: int, confidence: float = 0.95) -> tuple:
    """Return the textbook interval, rate +- z * standard error; accepts arrays."""
    z = norm.ppf(0.5 + confidence / 2)
    rate = np.asarray(passes) / runs
    half = z * np.sqrt(rate * (1 - rate) / runs)
    return rate - half, rate + half


def coverage(interval, true_rate: float, runs: int) -> float:
    """Return the exact probability that `interval` contains `true_rate`."""
    passes = np.arange(runs + 1)
    low, high = interval(passes, runs)
    inside = (low <= true_rate) & (true_rate <= high)
    return float(binom.pmf(passes, runs, true_rate)[inside].sum())


def total_sample_size(
    rate_old: float,
    rate_new: float,
    new_fraction: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """Return the runs needed, over both versions, to detect a change in success rate.

    Normal approximation for the z-test of two proportions, with a share `new_fraction` of
    the runs on the new version and the rest on the old one.
    """
    if rate_old == rate_new or not 0 < new_fraction < 1:
        raise ValueError("The rates must differ and the fraction must lie between 0 and 1.")
    f = new_fraction
    pooled = f * rate_new + (1 - f) * rate_old
    sd_null = math.sqrt(pooled * (1 - pooled) * (1 / f + 1 / (1 - f)))
    sd_alternative = math.sqrt(
        rate_new * (1 - rate_new) / f + rate_old * (1 - rate_old) / (1 - f)
    )
    z_alpha = norm.ppf(1 - alpha / (2 if two_sided else 1))
    root = (z_alpha * sd_null + norm.ppf(power) * sd_alternative) / abs(rate_old - rate_new)
    return math.ceil(root**2)


def two_proportion_z(
    passes_old: ArrayLike, runs_old: ArrayLike, passes_new: ArrayLike, runs_new: ArrayLike
) -> np.ndarray:
    """Return the pooled z statistic, positive when the new version does worse.

    It is 0 where all the runs passed or all failed, since there is then no evidence of a
    difference. Accepts arrays.
    """
    pooled = (np.asarray(passes_old) + passes_new) / (np.asarray(runs_old) + runs_new)
    variance = pooled * (1 - pooled) * (1 / np.asarray(runs_old) + 1 / np.asarray(runs_new))
    drop = np.asarray(passes_old) / runs_old - np.asarray(passes_new) / runs_new
    return np.divide(drop, np.sqrt(variance), out=np.zeros_like(drop), where=variance > 0)


def cohen_kappa(labels_a: ArrayLike, labels_b: ArrayLike) -> float:
    """Return Cohen's kappa of two sets of labels: agreement beyond chance."""
    a, b = np.asarray(labels_a), np.asarray(labels_b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Both judges must label the same non-empty set of items.")
    observed = np.mean(a == b)
    chance = sum(np.mean(a == label) * np.mean(b == label) for label in np.union1d(a, b))
    if chance == 1:
        raise ValueError("Kappa is undefined when both judges always give the same label.")
    return float((observed - chance) / (1 - chance))


def position_bias(first_in_ab: ArrayLike, first_in_ba: ArrayLike) -> tuple[float, float]:
    """Estimate the position bias of a pairwise judge and its standard error.

    Args:
        first_in_ab: For each pair, whether the judge chose the answer shown first when the
            order was (A, B).
        first_in_ba: The same for the order (B, A).

    Returns:
        The share of pairs where the first position won in both orders minus the share where
        the second did, and the standard error of that difference.
    """
    score = np.asarray(first_in_ab, dtype=float) + np.asarray(first_in_ba, dtype=float) - 1
    return float(score.mean()), float(score.std(ddof=1) / math.sqrt(score.size))
