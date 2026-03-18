from . import common_functions as cf


def scatter_res_raw(t, m, e, lomb_model):
    """From arXiv 1101_2406v1 Dubath 20110112 paper.

    Scatter: res/raw
    Median absolute deviation (MAD) of the residuals (obtained by subtracting
    model values from the raw light curve) divided by the MAD of the raw
    light-curve values around the median.
    """
    # Compute residuals: raw - model
    residuals = [mi - li for mi, li in zip(m, lomb_model)]

    # Helper function to compute median of a list
    def _median(data):
        s = sorted(data)
        n = len(s)
        if n == 0:
            raise ValueError("No data")
        if n % 2 == 1:
            return s[n // 2]
        else:
            return (s[n // 2 - 1] + s[n // 2]) / 2

    # Median of raw light curve
    median_raw = _median(m)

    # MAD of raw light curve
    mad_raw = _median([abs(val - median_raw) for val in m])

    # Median of residuals
    median_res = _median(residuals)

    # MAD of residuals
    mad_res = _median([abs(val - median_res) for val in residuals])

    # Avoid division by zero
    if mad_raw == 0:
        return float('inf')

    return mad_res / mad_raw
