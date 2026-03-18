import numpy as np
from scipy import optimize


# TODO what is this exactly?
def periodic_model(lomb_model):
    """
    Compute features related to the extreme points of the fitted Lomb Scargle
    model.
    """
    out_dict = {}

    A = lomb_model["freq_fits"][0]["amplitude"]
    ph = lomb_model["freq_fits"][0]["rel_phase"]

    def model_f(t):
        """TODO: Implement this function"""
        return A * np.sin(2 * np.pi * t + ph)

    def model_neg(t):
        return -1.0 * model_f(t)

    # Start finding 1st minima, at 5% of phase (fudge/magic number) > 0.018
    min_1_a = optimize.fmin(model_neg, 0.05, disp=False)[0]
    max_2_a = optimize.fmin(model_f, min_1_a + 0.01, disp=False)[0]
    min_3_a = optimize.fmin(model_neg, max_2_a + 0.01, disp=False)[0]
    max_4_a = optimize.fmin(model_f, min_3_a + 0.01, disp=False)[0]

    # TODO !!! is this wrong? seems like it should be a minus
    out_dict["phi1_phi2"] = (min_3_a - max_2_a) / (max_4_a / min_3_a)
    out_dict["min_delta_mags"] = abs(model_f(min_1_a) - model_f(min_3_a))
    out_dict["max_delta_mags"] = abs(model_f(max_2_a) - model_f(max_4_a))
    return out_dict


def get_max_delta_mags(model):
    """Largest value minus second largest value of fitted Lomb Scargle model."""
    return model["max_delta_mags"]


def get_min_delta_mags(model):
    """Second smallest value minus smallest value of fitted Lomb Scargle model."""
    return model["min_delta_mags"]


def get_model_phi1_phi2(model):
    """
    Ratio of distances between the second minimum and first maximum, and the
    second minimum and second maximum, of the fitted Lomb-Scargle model.
    """
    return model["phi1_phi2"]
