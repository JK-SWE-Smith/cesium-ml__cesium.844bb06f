import gatspy


def lomb_scargle_fast_period(t, m, e):
    """Fits a simple sinuosidal model

        y(t) = A sin(2*pi*w*t + phi) + c

    and returns the estimated period 1/w. Much faster than fitting the
    full multi-frequency model used by `features.lomb_scargle`.
    """
    model = gatspy.LombScargleFast()
    model.fit(t, m, e)
    period = model.autoperiod()
    return period
