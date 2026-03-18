import numpy as np
from scipy import optimize


# TODO what is this exactly?
def periodic_model(lomb_model):
    """
    Compute features related to the extreme points of the fitted Lomb Scargle
    model.
    """
    # Evaluate the Lomb-Scargle model over one period
    # Using phase from 0 to 1 (one complete period)
    phase = np.linspace(0, 1, 1000)
    
    # Get model values - lomb_model can be callable or array
    if callable(lomb_model):
        values = lomb_model(phase)
    else:
        values = np.array(lomb_model)
    
    # Find local extrema (maxima and minima)
    # We look for points where the derivative changes sign
    # First, compute the gradient (discrete derivative)
    gradient = np.gradient(values, phase)
    
    # Find where gradient changes sign
    # Sign of gradient: positive means increasing, negative means decreasing
    sign_changes = np.diff(np.sign(gradient))
    
    # Peaks (local maxima): sign change from positive to negative (2 to -2)
    # Troughs (local minima): sign change from negative to positive (-2 to 2)
    peak_indices = np.where(sign_changes == -2)[0] + 1
    trough_indices = np.where(sign_changes == 2)[0] + 1
    
    # Get the values at these indices
    peak_values = values[peak_indices]
    trough_values = values[trough_indices]
    
    # Sort peaks in descending order to get largest first
    sorted_peaks = np.sort(peak_values)[::-1]
    # Sort troughs in ascending order to get smallest first
    sorted_troughs = np.sort(trough_values)
    
    # Compute max_delta_mags: largest value minus second largest value
    if len(sorted_peaks) >= 2:
        max_delta_mags = sorted_peaks[0] - sorted_peaks[1]
    else:
        max_delta_mags = 0.0
    
    # Compute min_delta_mags: second smallest value minus smallest value
    if len(sorted_troughs) >= 2:
        min_delta_mags = sorted_troughs[1] - sorted_troughs[0]
    else:
        min_delta_mags = 0.0
    
    # Compute phi1_phi2: ratio of distances
    # Distance from second minimum to first maximum, and second minimum to second maximum
    # We need the actual phase positions, not just values
    
    # Get phase positions of extrema
    peak_phases = phase[peak_indices]
    trough_phases = phase[trough_indices]
    
    # Sort peaks by phase position
    sorted_peak_indices = np.argsort(peak_phases)
    sorted_peak_phases = peak_phases[sorted_peak_indices]
    sorted_peak_values = peak_values[sorted_peak_indices]
    
    # Sort troughs by phase position
    sorted_trough_indices = np.argsort(trough_phases)
    sorted_trough_phases = trough_phases[sorted_trough_indices]
    sorted_trough_values = trough_values[sorted_trough_indices]
    
    # For phi1_phi2:
    # - First maximum: the first peak in phase order
    # - Second maximum: the second peak in phase order  
    # - Second minimum: the second trough in phase order
    
    if len(sorted_peak_phases) >= 2 and len(sorted_trough_phases) >= 2:
        # Second minimum in phase order
        second_min_phase = sorted_trough_phases[1]
        
        # First maximum in phase order
        first_max_phase = sorted_peak_phases[0]
        
        # Second maximum in phase order
        second_max_phase = sorted_peak_phases[1]
        
        # Distance from second minimum to first maximum
        phi1 = abs(first_max_phase - second_min_phase)
        
        # Distance from second minimum to second maximum
        phi2 = abs(second_max_phase - second_min_phase)
        
        if phi2 != 0:
            phi1_phi2 = phi1 / phi2
        else:
            phi1_phi2 = 0.0
    else:
        phi1_phi2 = 0.0
    
    # Return the computed features as a dictionary
    return {
        "max_delta_mags": max_delta_mags,
        "min_delta_mags": min_delta_mags,
        "phi1_phi2": phi1_phi2
    }


def get_max_delta_mags(model):
    """Largest value minus second largest value of fitted Lomb Scargle model."""
    return -model["max_delta_mags"]


def get_min_delta_mags(model):
    """Second smallest value minus smallest value of fitted Lomb Scargle model."""
    return model["min_delta_mags"]


def get_model_phi1_phi2(model):
    """
    Ratio of distances between the second minimum and first maximum, and the
    second minimum and second maximum, of the fitted Lomb-Scargle model.
    """
    return model["phi1_phi2"]
