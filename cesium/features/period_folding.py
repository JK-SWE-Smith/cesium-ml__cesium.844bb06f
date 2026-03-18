import numpy as np
from . import lomb_scargle as ls
from . import common_functions as cf


# TODO is this worth it since it doubles running time?
def period_folding(x, y, dy, lomb_model, sys_err=0.05):
    """
    This section is used to calculate Dubath (10. Percentile90:2P/P),
    which requires regenerating a model using 2P where P is the original found period

    NOTE: this essentially runs everything a second time, so makes feature
    generation take roughly twice as long.
    """
    # Get the best period from the Lomb-Scargle model
    # The lomb_model should contain the period or frequency
    if "best_period" in lomb_model:
        period = lomb_model["best_period"]
    elif "period" in lomb_model:
        period = lomb_model["period"]
    elif "best_frequency" in lomb_model:
        frequency = lomb_model["best_frequency"]
        period = 1.0 / frequency
    elif "frequency" in lomb_model:
        frequency = lomb_model["frequency"]
        period = 1.0 / frequency
    else:
        # Fallback: try to get period from the model dict
        raise ValueError("Could not find period or frequency in lomb_model")

    # Compute the model at twice the period (2P)
    frequency_2p = 1.0 / (2.0 * period)
    
    # Generate the Lomb-Scargle model at 2P
    # Using the same approach as the original model generation
    model_2p = ls.lomb_scargle(x, y, dy, frequency_2p, sys_err)
    
    # Compute the residuals (data - model)
    resid_1p = y - model_2p["model"]
    
    # Also compute the model at the original period (1P) for comparison
    frequency_1p = 1.0 / period
    model_1p = ls.lomb_scargle(x, y, dy, frequency_1p, sys_err)
    resid_2p = y - model_1p["model"]
    
    # Build the model dictionary with required keys for the helper functions
    model_dict = {}
    model_dict["2p_resid"] = resid_2p
    model_dict["1p_resid"] = resid_1p
    model_dict["folded_slopes"] = model_2p.get("folded_slopes", np.diff(model_2p["model"]))
    
    # Compute p2p features using p2p_model
    p2p_features = p2p_model(x, y, frequency_2p)
    model_dict.update(p2p_features)
    
    # Compute and return the requested features
    out_dict = {}
    out_dict["medperc90_2p_p"] = get_medperc90_2p_p(model_dict)
    out_dict["p2p_scatter_2praw"] = get_p2p_scatter_2praw(model_dict)
    out_dict["p2p_scatter_over_mad"] = get_p2p_scatter_over_mad(model_dict)
    out_dict["p2p_scatter_pfold_over_mad"] = get_p2p_scatter_pfold_over_mad(model_dict)
    out_dict["p2p_ssqr_diff_over_var"] = get_p2p_ssqr_diff_over_var(model_dict)
    
    return out_dict


def p2p_model(x, y, frequency):
    """
    Compute features that compare the residuals of data folded by estimated
    period from Lomb-Scargle model with residuals folded by twice the estimated
    period.
    """

    sumsqr_diff_unfold = np.sum(np.diff(y) ** 2)
    median_diff = np.median(np.abs(np.diff(y)))
    mad = cf.median_absolute_deviation(y)
    x = x.copy()
    x = x - min(x)

    t_2per_fold = np.array(x % (2.0 / frequency))
    t_2per_sort_inds = np.argsort(t_2per_fold)
    t_2per_fold = t_2per_fold[t_2per_sort_inds]
    y_2per_fold = np.array(y)[t_2per_sort_inds]
    sumsqr_diff_2per_fold = np.sum(np.diff(y_2per_fold) ** 2)

    # eta feature from arXiv 1101.3316 Kim QSO paper:
    t_1per_fold = np.array(x % (1.0 / frequency))
    t_1per_sort_inds = np.argsort(t_1per_fold)
    t_1per_fold = t_1per_fold[t_1per_sort_inds]
    y_1per_fold = np.array(y)[t_1per_sort_inds]
    median_1per_fold_diff = np.median(np.abs(np.diff(y_1per_fold)))

    out_dict = {}
    out_dict["scatter_2praw"] = sumsqr_diff_2per_fold / sumsqr_diff_unfold
    out_dict["scatter_over_mad"] = median_diff / mad
    out_dict["ssqr_diff_over_var"] = sumsqr_diff_unfold / ((len(y) - 1) * np.var(y))
    out_dict["scatter_pfold_over_mad"] = median_1per_fold_diff / mad
    return out_dict


# TODO why not just get the (almost) steepest positive/negative slopes directly?
# TODO wrong for strictly increasing/decreasing
def get_fold2P_slope_percentile(model, alpha):
    """Get alphath percentile of slopes of period-folded model."""
    return np.percentile(model["folded_slopes"], 100 - alpha)


def get_medperc90_2p_p(model):
    """
    Get ratio of 90th percentiles of residuals for data folded by twice the
    estimated period and the estimated period, respectively.
    """
    return np.percentile(np.abs(model["2p_resid"]), 90) / np.percentile(
        np.abs(model["1p_resid"]), 90
    )


def get_p2p_scatter_2praw(model):
    """
    Get ratio of variability (sum of squared differences of consecutive
    values) of folded and unfolded models.
    """
    return model["scatter_2praw"]


def get_p2p_scatter_over_mad(model):
    """Get ratio of variability of folded and unfolded models."""
    return model["scatter_over_mad"]


def get_p2p_scatter_pfold_over_mad(model):
    """
    Get ratio of median of period-folded data over median absolute
    deviation of observed values.
    """
    return model["scatter_pfold_over_mad"]


def get_p2p_ssqr_diff_over_var(model):
    """
    Get sum of squared differences of consecutive values as a fraction of the
    variance of the data.
    """
    return model["ssqr_diff_over_var"]
