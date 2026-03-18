import numpy as np


def stetson_mean(x, weight=100.0, alpha=2.0, beta=2.0, tol=1e-06, nmax=20):
    """An iteratively weighted mean used in the Stetson variability index"""
    x = np.asarray(x)
    n = len(x)
    
    # Handle weight - can be scalar or array
    if np.isscalar(weight):
        weight = np.full(n, weight)
    else:
        weight = np.asarray(weight, dtype=float)
    
    # Initial weighted mean
    mean = np.sum(weight * x) / np.sum(weight)
    
    for iteration in range(nmax):
        # Compute residuals
        residuals = x - mean
        
        # Robust scale estimate (MAD)
        mad = np.median(np.abs(residuals))
        
        # Avoid division by zero - if MAD is zero, data is constant
        if mad < 1e-10:
            return mean
        
        # Scale MAD to be consistent with Gaussian sigma
        sigma = 1.4826 * mad
        
        # Compute standardized residuals for weighting
        u = np.abs(residuals) / (alpha * sigma)
        
        # Biweight (Tukey) weight function
        # w = weight * (1 - u^alpha)^beta for u < 1, else 0
        w = weight * np.where(u < 1, (1.0 - u**alpha)**beta, 0.0)
        
        # Compute new weighted mean
        sum_w = np.sum(w)
        if sum_w > 0:
            new_mean = np.sum(w * x) / sum_w
        else:
            new_mean = mean
        
        # Check for convergence
        if np.abs(new_mean - mean) < tol:
            return new_mean
        
        mean = new_mean
    
    return mean


def stetson_j(x, y=[], dx=0.1, dy=0.1):
    """
    Robust covariance statistic between pairs of observations x,y
    whose uncertainties are dx,dy. If y is not given, calculates a robust
    variance for x.
    """
    n = len(x)
    x0 = stetson_mean(x, 1.0 / dx**2)
    delta_x = np.sqrt(n / (n - 1.0)) * (x - x0) / dx

    if len(y) > 0:
        y0 = stetson_mean(y, 1.0 / dy**2)
        delta_y = np.sqrt(n / (n - 1.0)) * (y - y0) / dy
        p_k = delta_x * delta_y
    else:
        p_k = delta_x**2 - 1.0

    return np.mean(np.sign(p_k) * np.sqrt(np.abs(p_k)))


def stetson_k(x, dx=0.1):
    """A robust kurtosis statistic."""
    n = len(x)
    x0 = stetson_mean(x, 1.0 / dx**2)
    delta_x = np.sqrt(n / (n - 1.0)) * (x - x0) / dx
    return 1.0 / 0.798 * np.mean(np.abs(delta_x)) / np.sqrt(np.mean(delta_x**2))
