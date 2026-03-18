import numpy as np
import scipy.stats as stats
from ._lomb_scargle import lomb_scargle


def lomb_scargle_model(
    time,
    signal,
    error,
    sys_err=0.05,
    nharm=8,
    nfreq=3,
    tone_control=5.0,
    normalize=False,
    default_order=1,
    freq_grid=None,
):
    """Simultaneous fit of a sum of sinusoids by weighted least squares.

    y(t) = Sum_k Ck*t^k + Sum_i Sum_j A_ij sin(2*pi*j*fi*(t-t0)+phi_j),
    i=[1,nfreq], j=[1,nharm]

    Parameters
    ----------
    time : array_like
        Array containing time values.

    signal : array_like
        Array containing data values.

    error : array_like
        Array containing measurement error values.

    sys_err : float, optional
        Defaults to 0.05

    nharm : int, optional
        Number of harmonics to fit for each frequency. Defaults to 8.

    nfreq : int, optional
        Number of frequencies to fit. Defaults to 3.

    tone_control : float, optional
        Defaults to 5.0

    normalize : boolean, optional
        Normalize the timeseries before fitting? This can
        help with instabilities seen at large values of `nharm`
        Defaults to False.

    detrend_order : int, optional
        Order of polynomial to fit to the data while
        fitting the dominant frequency. Defaults to 1.

    freq_grid : dict or None, optional
        Grid parameters to use. If None, then calculate the frequency
        grid automatically. To supply the grid, keys
        ["f0", "fmax"] are expected. "f0" is the smallest frequency
        in the grid and "df" is the difference between grid points. If
        ""df" is given (grid spacing) then the number of frequencies
        is calculated. if "numf" is given then "df" is inferred.

    Returns
    -------
    dict
        Dictionary containing fitted parameter values. Parameters specific to
        a specific fitted frequency are stored in a list of dicts at
        model_dict['freq_fits'], each of which contains the output of
        fit_lomb_scargle(...)

    """
    time = time.copy() - min(time)  # speeds up lomb_scargle code to have min(time)==0
    signal = signal.copy()

    # Normalization
    mmean = np.nanmean(signal)
    mscale = np.nanstd(signal)
    if normalize:
        signal = (signal - mmean) / mscale
        error = error / mscale

    dy0 = np.sqrt(error**2 + sys_err**2)
    wt = 1.0 / dy0**2
    chi0 = np.dot(signal**2, wt)
    if freq_grid is None:
        f0 = 1.0 / max(time)
        df = 0.8 / max(time)  # 20120202 :    0.1/Xmax
        fmax = 33.0  # pre 20120126: 10. # 25
        numf = int((fmax - f0) / df) + 1
    else:
        f0 = freq_grid["f0"]
        fmax = freq_grid["fmax"]
        df = freq_grid.get("df")
        tmp_numf = freq_grid.get("numf")
        if df is not None:
            # calculate numf
            numf = int((fmax - f0) / df) + 1
        elif tmp_numf is not None:
            df = (fmax - f0) / (tmp_numf - 1)
            numf = tmp_numf
        else:
            raise Exception("Both df and numf cannot be None.")

    if f0 >= fmax:
        raise Exception(f"f0 {f0} should be smaller than fmax {fmax}")

    model_dict = {"freq_fits": []}
    lambda0_range = [
        -np.log10(len(time)),
        8,
    ]  # these numbers "fix" the strange-amplitude effect
    for i in range(nfreq):
        fit = fit_lomb_scargle(
            time,
            signal,
            dy0,
            f0,
            df,
            numf,
            tone_control=tone_control,
            lambda0_range=lambda0_range,
            nharm=nharm,
            detrend_order=default_order if i == 0 else 0,
        )
        if i == 0:
            model_dict["trend"] = fit["trend_coef"][1]

        # remove current model from the (unscaled) signal
        # so that the next iteration fits to the residual
        norm_residual = signal - fit["model"]
        signal = norm_residual

        # store results for the current estimated frequency
        # store the rescaled model if user requested normalization
        # and it's the first dominant frequency
        current_fit = (
            rescale_lomb_model(fit, mmean, mscale) if (normalize & (i == 0)) else fit
        )
        model_dict["freq_fits"].append(current_fit)
        model_dict["freq_fits"][-1]["resid"] = norm_residual

        if normalize & (i == 0):
            model_dict["freq_fits"][-1]["resid"] *= mscale

        if i == 0:
            model_dict["varrat"] = (
                np.dot(norm_residual**2, wt) / chi0
            )  # no need to rescale

    model_dict["nfreq"] = nfreq
    model_dict["nharm"] = nharm
    model_dict["chi2"] = current_fit["chi2"]
    model_dict["f0"] = f0
    model_dict["fmax"] = fmax
    model_dict["df"] = df
    model_dict["numf"] = numf

    return model_dict


def rescale_lomb_model(norm_model, mmean, mscale):
    """Rescale Lomb-Scargle model if compiled on normalized data.

    Parameters
    ----------
    norm_model : dict
        Lomb-Scargle model computed on normalized data

    mmean : float64
        mean of input_signal

    mscale : float64
        standard-deviation of input_signal

    Returns
    -------
    rescaled_model: dict
        rescaled Lomb-Scargle model (in adequacy with the input_signal)

    """
    rescaled_model = norm_model.copy()
    # unchanged : 'psd', 'chi0', 'freq', 'chi2', 'trace', 'nu0', 'nu', 'npars',
    #             'rel_phase', 'rel_phase_error', 'time0', 'signif'
    for param in ["s0", "lambda"]:
        rescaled_model[param] /= mscale**2
    for param in [
        "model",
        "model_error",
        "trend",
        "trend_error",
        "trend_coef",
        "amplitude",
        "amplitude_error",
        "y_offset",
    ]:
        rescaled_model[param] *= mscale
    for param in ["model", "trend", "trend_coef"]:
        rescaled_model[param] += mmean

    return rescaled_model


def lprob2sigma(lprob):
    """Translate a log_e(probability) to units of Gaussian sigmas."""
    if lprob > -36.0:
        sigma = stats.norm.ppf(1.0 - 0.5 * np.exp(lprob))
    else:
        sigma = np.sqrt(np.log(2.0 / np.pi) - 2.0 * np.log(8.2) - 2.0 * lprob)
        f = 0.5 * np.log(2.0 / np.pi) - 0.5 * sigma**2 - np.log(sigma) - lprob
        sigma += f / (sigma + 1.0 / sigma)
    return sigma


def fit_lomb_scargle(time, signal, error, f0, df, numf, nharm=8, psdmin=6.0,
    detrend_order=0, freq_zoom=10.0, tone_control=5.0, lambda0=1.0,
    lambda0_range=[-8, 6]):
    """Calls C implementation of Lomb Scargle sinusoid fitting, which fits a
    single frequency with nharm harmonics to the data. Called repeatedly by
    lomb_scargle_model in order to produce a fit with multiple distinct
    frequencies.

    Parameters
    ----------
    time : array_like
        Array containing time values.

    signal : array_like
        Array containing data values.

    error : array_like
        Array containing measurement error values.

    f0 : float
        Smallest frequency value to consider.

    df : float
        Step size for frequency grid search.

    numf : int
        Number of frequencies for frequency grid search.

    nharm : int
        Number of harmonics to fit.

    detrend_order : int
        Order of polynomial detrending.

    psdmin : int
        Refine periodogram values with larger psd using multi-harmonic fit

    nharm : int
        Number of harmonics to use in refinement

    lambda0 : float
        Typical value for regularization parameter

    lambda0_range : [float, float]
        Allowable range for log10 of regularization parameter

    Returns
    -------
    dict
        Dictionary describing various parameters of the multiharmonic fit at
        the best-fit frequency
    """
    # Convert inputs to numpy arrays
    time = np.asarray(time, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    
    # Generate frequency grid
    freqs = f0 + df * np.arange(numf)
    
    # Initialize arrays to store PSD values and fit results
    psd_vector = np.zeros(numf)
    best_psd = -np.inf
    best_freq_idx = 0
    
    # Grid search: compute Lomb-Scargle periodogram at each frequency
    for i in range(numf):
        freq = freqs[i]
        
        # Call the C implementation for multi-harmonic Lomb-Scargle
        # The C function returns a dictionary with fit parameters
        result = lomb_scargle(
            time, signal, error, freq, nharm, detrend_order,
            tone_control, lambda0, lambda0_range
        )
        
        psd_vector[i] = result.get('psd', -np.inf)
        
        # Keep track of best frequency
        if psd_vector[i] > best_psd:
            best_psd = psd_vector[i]
            best_freq_idx = i
    
    # Get the best frequency
    best_freq = freqs[best_freq_idx]
    
    # Refine the best frequency using freq_zoom
    # Perform a finer search around the best frequency
    if freq_zoom > 1.0:
        df_zoom = df / freq_zoom
        numf_zoom = int(freq_zoom * 2)  # Search around best_freq
        freqs_zoom = best_freq - df * freq_zoom / 2 + df_zoom * np.arange(numf_zoom)
        
        for freq in freqs_zoom:
            if freq <= 0:
                continue
            
            result_zoom = lomb_scargle(
                time, signal, error, freq, nharm, detrend_order,
                tone_control, lambda0, lambda0_range
            )
            
            if result_zoom.get('psd', -np.inf) > best_psd:
                best_psd = result_zoom.get('psd', best_psd)
                best_freq = freq
                result = result_zoom
    
    # If PSD is below psdmin threshold, refine with more harmonics
    if best_psd < psdmin:
        # Use multi-harmonic refinement
        result = lomb_scargle(
            time, signal, error, best_freq, nharm, detrend_order,
            tone_control, lambda0, lambda0_range
        )
    else:
        # Use the best result from grid search
        result = lomb_scargle(
            time, signal, error, best_freq, nharm, detrend_order,
            tone_control, lambda0, lambda0_range
        )
    
    # Build the output dictionary
    # Calculate chi2
    model = result.get('model', np.zeros_like(time))
    chi2 = np.sum(((signal - model) / error) ** 2)
    
    # Number of parameters: nharm*2 (amplitude and phase for each harmonic) + detrend_order + 1 (y_offset)
    npars = nharm * 2 + detrend_order + 1
    
    # Degrees of freedom
    nu0 = len(time) - 1
    nu = len(time) - npars
    
    # Calculate significance (in sigma)
    # Using the PSD value to compute probability
    if best_psd > 0:
        # Convert PSD to probability
        prob = np.exp(best_psd)
        signif = lprob2sigma(np.log(prob)) if prob < 1 else lprob2sigma(best_psd)
    else:
        signif = 0.0
    
    # Build output dictionary with all required fields
    output = {
        'psd': best_psd,
        'freq': best_freq,
        'model': model,
        'model_error': result.get('model_error', np.zeros_like(time)),
        'chi2': chi2,
        'chi0': np.sum((signal / error) ** 2),
        'amplitude': result.get('amplitude', np.zeros(nharm)),
        'amplitude_error': result.get('amplitude_error', np.zeros(nharm)),
        'rel_phase': result.get('rel_phase', np.zeros(nharm)),
        'rel_phase_error': result.get('rel_phase_error', np.zeros(nharm)),
        'y_offset': result.get('y_offset', 0.0),
        'lambda': result.get('lambda', lambda0),
        'signif': signif,
        'npars': npars,
        'nu0': nu0,
        'nu': nu,
        'trace': result.get('trace', 0.0),
        's0': result.get('s0', 0.0),
        'trend': result.get('trend', 0.0),
        'trend_error': result.get('trend_error', 0.0),
        'trend_coef': result.get('trend_coef', np.zeros(detrend_order + 1)),
        'freqs_vector': freqs,
        'psd_vector': psd_vector,
    }
    
    return output


def get_lomb_frequency(lomb_model, i):
    """Get the ith frequency from a fitted Lomb-Scargle model."""
    return lomb_model["freq_fits"][i - 1]["freq"]


def get_lomb_amplitude(lomb_model, i, j):
    """
    Get the amplitude of the jth harmonic of the ith frequency from a fitted
    Lomb-Scargle model.
    """
    return lomb_model["freq_fits"][i - 1]["amplitude"][j - 1]


def get_lomb_rel_phase(lomb_model, i, j):
    """
    Get the relative phase of the jth harmonic of the ith frequency from a
    fitted Lomb-Scargle model.
    """
    return lomb_model["freq_fits"][i - 1]["rel_phase"][j - 1]


def get_lomb_amplitude_ratio(lomb_model, i):
    """
    Get the ratio of the amplitudes of the first harmonic for the ith and first
    frequencies from a fitted Lomb-Scargle model.
    """
    return (
        lomb_model["freq_fits"][i - 1]["amplitude"][0]
        / lomb_model["freq_fits"][0]["amplitude"][0]
    )


def get_lomb_frequency_ratio(lomb_model, i):
    """
    Get the ratio of the ith and first frequencies from a fitted Lomb-Scargle
    model.
    """
    return lomb_model["freq_fits"][i - 1]["freq"] / lomb_model["freq_fits"][0]["freq"]


def get_lomb_signif_ratio(lomb_model, i):
    """
    Get the ratio of the significances (in sigmas) of the ith and first
    frequencies from a fitted Lomb-Scargle model.
    """
    return (
        lomb_model["freq_fits"][i - 1]["signif"] / lomb_model["freq_fits"][0]["signif"]
    )


def get_lomb_lambda(lomb_model):
    """Get the regularization parameter of a fitted Lomb-Scargle model."""
    return lomb_model["freq_fits"][0]["lambda"]


def get_lomb_signif(lomb_model):
    """
    Get the significance (in sigmas) of the first frequency from a fitted
    Lomb-Scargle model.
    """
    return lomb_model["freq_fits"][0]["signif"]


def get_lomb_varrat(lomb_model):
    """
    Get the fraction of the variance explained by the first frequency of a
    fitted Lomb-Scargle model.
    """
    return lomb_model["varrat"]


def get_lomb_trend(lomb_model):
    """Get the linear trend of a fitted Lomb-Scargle model."""
    return lomb_model["trend"]


def get_lomb_y_offset(lomb_model):
    """Get the y-intercept of a fitted Lomb-Scargle model."""
    return lomb_model["freq_fits"][0]["y_offset"]


def get_lomb_psd(lomb_model):
    """
    Get the power spectrum of a fitted Lomb-Scargle model per fitted frequency.
    """
    dict_psd = {}
    for i in range(lomb_model["nfreq"]):
        dict_psd[i] = {
            "freqs_vector": lomb_model["freq_fits"][i]["freqs_vector"],
            "psd_vector": lomb_model["freq_fits"][i]["psd_vector"],
        }
    return dict_psd
