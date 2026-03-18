import numpy as np


def stetson_mean(x, weight=100.0, alpha=2.0, beta=2.0, tol=1.0e-6, nmax=20):
    """An iteratively weighted mean used in the Stetson variability index"""
    mu = np.median(x)
    for i in range(nmax):
        resid = x - mu
        resid_err = np.abs(resid) * np.sqrt(weight)
        weight1 = weight / (1.0 + (resid_err / alpha) ** beta)
        weight1 /= weight1.mean()
        diff = np.mean(x * weight1) - mu
        mu += diff
        if np.abs(diff) < tol * np.abs(mu) or np.abs(diff) < tol:
            break

    return mu


def stetson_j(x, y=[], dx=0.1, dy=0.1):
    """
    Robust covariance statistic between pairs of observations x,y
    whose uncertainties are dx,dy. If y is not given, calculates a robust
    variance for x.
    """
    x = np.asarray(x)
    dx_arr = np.asarray(dx)
    
    # If y is not provided, calculate robust variance
    if len(y) == 0:
        # For robust variance, use x for both and use dx for both
        y = x
        dy_arr = dx_arr
    else:
        y = np.asarray(y)
        dy_arr = np.asarray(dy)
    
    # Get the length
    n = len(x)
    
    # Handle edge case of single observation
    if n == 1:
        return 0.0
    
    # Calculate weighted means using stetson_mean
    # The weight should be 1/uncertainty^2
    weight_x = 1.0 / dx_arr**2
    weight_y = 1.0 / dy_arr**2
    
    mu_x = stetson_mean(x, weight_x)
    mu_y = stetson_mean(y, weight_y)
    
    # Calculate normalized residuals
    # Using the same formula as in stetson_k: sqrt(n/(n-1)) * (x - mu) / dx
    delta_x = np.sqrt(n / (n - 1.0)) * (x - mu_x) / dx_arr
    delta_y = np.sqrt(n / (n - 1.0)) * (y - mu_y) / dy_arr
    
    # Calculate Stetson J
    product = delta_x * delta_y
    j = np.mean(np.sign(product) * np.sqrt(np.abs(product)))
    
    return j


def stetson_k(x, dx=0.1):
    """A robust kurtosis statistic."""
    n = len(x)
    x0 = stetson_mean(x, 1.0 / dx**2)
    delta_x = np.sqrt(n / (n - 1.0)) * (x - x0) / dx
    return 1.0 / 0.798 * np.mean(np.abs(delta_x)) / np.sqrt(np.mean(delta_x**2))
