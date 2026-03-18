import numpy as np


def stetson_mean(x, weight=100.0, alpha=2.0, beta=2.0, tol=1.0e-6, nmax=20):
    """An iteratively weighted mean used in the Stetson variability index"""
    mu = np.median(x)

    return mu


def stetson_j(x, y=[], dx=0.1, dy=0.1):
    """
    Robust covariance statistic between pairs of observations x,y
    whose uncertainties are dx,dy. If y is not given, calculates a robust
    variance for x.
    """
    n = len(x)
    x0 = stetson_mean(x, 1.0 / dx**2)
    delta_x = np.sqrt(n / (n - 1.0)) * (x - x0) / dx

    return np.mean(np.sign(p_k) * np.sqrt(np.abs(p_k)))


def stetson_k(x, dx=0.1):
    """A robust kurtosis statistic."""
    n = len(x)
    x0 = stetson_mean(x, 1.0 / dx**2)
    delta_x = np.sqrt(n / (n - 1.0)) * (x - x0) / dx
    return 1.0 / 0.798 * np.mean(np.abs(delta_x)) / np.sqrt(np.mean(delta_x**2))
