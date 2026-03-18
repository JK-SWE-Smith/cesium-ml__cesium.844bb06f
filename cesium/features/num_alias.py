import numpy as np


# TODO is this really a useful feature?
def num_alias(lomb_model):
    """Here we check for "1-day" aliases in ASAS / Deboss sources."""
    # Get periods and power from the lomb_model
    periods = lomb_model.period
    power = lomb_model.power
    
    # Find the period with maximum power (the dominant period)
    max_power_idx = np.argmax(power)
    best_period = periods[max_power_idx]
    
    # Check if the best period is close to 1-day aliases
    # Common aliases: 0.5 days (2x frequency), 1 day, 2 days (0.5x frequency)
    alias_periods = [0.5, 1.0, 2.0]
    
    for alias_p in alias_periods:
        if np.isclose(best_period, alias_p, rtol=0.1):  # 10% tolerance
            return True
    
    return False
