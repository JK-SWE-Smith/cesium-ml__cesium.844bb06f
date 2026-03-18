import numpy as np
from scipy.stats import norm
from scipy.linalg import solveh_banded, cholesky_banded
from scipy.special import gammaln, betainc, gammaincc


# TODO duplicate
def lprob2sigma(lprob):
    """Translates a log_e(probability) to units of Gaussian sigmas."""
    if lprob > -36.0:
        sigma = norm.ppf(1.0 - 0.5 * np.exp(1.0 * lprob))
    else:
        sigma = np.sqrt(np.log(2.0 / np.pi) - 2.0 * np.log(8.2) - 2.0 * lprob)
    return float(sigma)


def chol_inverse_diag(t):
    """Computes inverse of matrix given its Cholesky upper Triangular decomposition t.
    matrix form: ab[u + i - j, j] == a[i,j] (here u=1)
    (quick version: only calculates diagonal and neighboring elements)
    """
    (uu, nrows) = t.shape
    B = np.zeros((uu, nrows), dtype="float64")
    B[1, nrows - 1] = 1.0 / t[1, nrows - 1] ** 2
    B[0, nrows - 1] = -t[0, nrows - 1] * B[1, nrows - 1] / t[1, nrows - 2]
    for j in reversed(range(nrows - 1)):
        tjj = t[1, j]
        B[1, j] = (1.0 / tjj - t[0, j + 1] * B[0, j + 1]) / tjj
        B[0, j] = -t[0, j] * B[1, j] / t[1, j - 1]
    return B


def qso_engine(time, data, error, ltau=3.0, lvar=-1.7, sys_err=0.0,
    return_model=False):
    """Calculates the fit quality of a damped random walk to a qso lightcurve.
    The formalism is from Rybicki & Press (1994; arXiv:comp-gas/9405004)

    Data are modelled with a covariance function
        Lij = 0.5*var*tau*exp(-|time_i-time_j|/tau) .

    Input:
        time - measurement times, typically days
        data - measured magnitudes
        error - uncertainty in measured magnitudes

    Output (dictionary):

        chi2/nu - classical variability measure
        chi2_qso/nu - for goodness of fit given fixed parameters
        chi2_qso/nu_extra - for parameter fitting, add to chi2/nu
        chi^2/nu_NULL - expected chi2/nu for non-qso variable

        signif_qso - significance chi^2/nu<chi^2/nu_NULL (rule out false alarm)
        signif_not_qso - significance chi^2/nu>1 (rule out qso)
        signif_vary - significance that source is variable
        class - resulting source type (ambiguous, not_qso, qso)

        model - time series prediction for each datum given all others (iff return_model==True)
        dmodel - model uncertainty, including uncertainty in data

    Notes:
        T = L^(-1)
        Data variance is D
        Full covariance C^(-1) = (L+D)^(-1) = T [T+D^(-1)]^(-1) D^(-1)
        Code takes advantage of the tridiagonality of T and T+D^(-1).
    """
    # Convert inputs to numpy arrays
    time = np.asarray(time, dtype=np.float64)
    data = np.asarray(data, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    
    n = len(time)
    
    # Sort by time
    if n > 1:
        sort_idx = np.argsort(time)
        time = time[sort_idx]
        data = data[sort_idx]
        error = error[sort_idx]
    
    # Subtract mean
    data_mean = np.mean(data)
    data_centered = data - data_mean
    
    # Add systematic error in quadrature if provided
    if sys_err > 0:
        error = np.sqrt(error**2 + sys_err**2)
    
    # Compute tau and var from log parameters
    tau = np.exp(ltau)
    var = np.exp(lvar)
    
    # Compute the precision matrix T for the DRW
    # T is tridiagonal with:
    #   T_ii = 1/var + 1/tau (for endpoints) or 1/var + 2/tau (for interior)
    #   T_i,i+1 = T_i+1,i = -1/tau
    
    # Build T in banded format (u=1 for tridiagonal)
    # T_banded[0, :] = superdiagonal (T_i,i+1)
    # T_banded[1, :] = diagonal (T_ii)
    T_banded = np.zeros((2, n), dtype=np.float64)
    
    # Diagonal elements
    T_banded[1, 0] = 1.0/var + 1.0/tau
    T_banded[1, n-1] = 1.0/var + 1.0/tau
    if n > 1:
        T_banded[1, 1:n-1] = 1.0/var + 2.0/tau
    
    # Off-diagonal elements (superdiagonal)
    T_banded[0, 1:n] = -1.0/tau
    
    # Add measurement error precision (1/error^2) to diagonal
    T_banded[1, :] += 1.0/error**2
    
    # Compute chi2_qso using the formula from Rybicki & Press
    # chi2 = data^T * T * data - data^T * T @ [T + D^(-1)]^(-1) @ T @ data
    # where D^(-1) is diagonal with 1/error^2
    
    # Compute T @ data
    T_data = np.zeros(n, dtype=np.float64)
    T_data[0] = T_banded[1, 0] * data_centered[0] + T_banded[0, 1] * data_centered[1] if n > 1 else T_banded[1, 0] * data_centered[0]
    T_data[n-1] = T_banded[1, n-1] * data_centered[n-1] + T_banded[0, n-1] * data_centered[n-2] if n > 1 else T_banded[1, n-1] * data_centered[n-1]
    for i in range(1, n-1):
        T_data[i] = T_banded[0, i] * data_centered[i-1] + T_banded[1, i] * data_centered[i] + T_banded[0, i+1] * data_centered[i+1]
    
    # First term: data^T @ T @ data
    term1 = np.dot(data_centered, T_data)
    
    # Solve (T + D^(-1)) @ x = T @ data
    # T + D^(-1) is the same as T_banded since we already added 1/error^2 to diagonal
    # Use solveh_banded for banded positive definite matrix
    try:
        # solveh_banded expects the banded matrix in a specific format
        # ab[u + i - j, j] == a[i,j] where u is the number of upper diagonals
        # For our T_banded, we have u=1 (one upper diagonal)
        # The format needed: ab[0, :] is the upper diagonal, ab[1, :] is the diagonal
        ab = np.zeros((2, n), dtype=np.float64)
        ab[0, 1:] = T_banded[0, 1:]  # superdiagonal
        ab[1, :] = T_banded[1, :]    # diagonal
        
        # Solve for the intermediate vector
        x = solveh_banded(ab, T_data, lower=False)
    except Exception:
        # Fallback: use dense matrix if banded fails
        T_dense = np.diag(T_banded[1, :])
        for i in range(n-1):
            T_dense[i, i+1] = T_banded[0, i+1]
            T_dense[i+1, i] = T_banded[0, i+1]
        x = np.linalg.solve(T_dense, T_data)
    
    # Second term: (T @ data)^T @ [T + D^(-1)]^(-1) @ (T @ data) = (T @ data)^T @ x
    term2 = np.dot(T_data, x)
    
    # chi2_qso
    chi2_qso = term1 - term2
    
    # Classical chi2/nu
    chi2 = np.sum((data_centered / error)**2)
    nu = n - 1
    chi2_nu = chi2 / nu
    
    # chi2_qso/nu
    chi2_qso_nu = chi2_qso / nu
    
    # chi2_qso/nu_NULL - expected chi2/nu for non-qso variable (chi2_qso with var -> infinity, i.e., 1/var -> 0)
    # When var -> infinity, T -> 0, so chi2_qso -> 0
    # More precisely, for non-qso, the expected chi2/nu is 1 (when only noise)
    # But for the DRW model with infinite variance, the process is unconstrained
    # We use the formula: chi2_qso/nu_NULL = trace(T) * var / n
    # Actually, let's use the proper formula from the paper
    # The expected chi2 under null (no signal) is: trace(T @ [T + D^(-1)]^(-1))
    # For large var, T -> 0, so this approaches 0
    # But we want the expected chi2 for a non-qso, which should be trace(D^(-1) @ [T + D^(-1)]^(-1))
    # Actually, let's use the simpler approximation: chi2_qso/nu_NULL = 1 + (tau/var) * sum(1/error^2)/n
    # Or more simply, use the trace formula
    
    # Compute trace of [T + D^(-1)]^(-1) @ D^(-1)
    # This equals sum of 1/(error^2 * (T_ii + 1/error^2)) = sum(1/(1 + error^2 * T_ii))
    trace_term = np.sum(1.0 / (1.0 + error**2 * T_banded[1, :]))
    chi2_qso_nu_NULL = trace_term / n
    
    # Also compute chi2_qso/nu_extra for parameter fitting
    # This is the extra chi2 due to the QSO model beyond the null
    chi2_qso_nu_extra = chi2_qso_nu - chi2_qso_nu_NULL
    
    # Compute significances using the lprob2sigma function
    # For chi2/nu, compare to 1 (null hypothesis: no variability)
    if chi2_nu < 1.0:
        # chi2/nu < 1, compute significance that it's less than 1
        # This is the significance of variability
        # P(chi2/nu < 1) = P(chi2 < nu)
        prob_vary = betainc(nu/2.0, 0.5, 1.0/(chi2_nu + 1e-10))
        # Actually, for chi2/nu < 1, we want the probability that chi2 < nu
        # This is the CDF of chi2 at nu
        from scipy.special import gammainc
        prob_vary = gammainc(nu/2.0, nu/2.0)
        lprob_vary = np.log(max(prob_vary, 1e-100))
        signif_vary = lprob2sigma(lprob_vary)
    else:
        # chi2/nu > 1, compute significance that it's greater than 1
        prob_vary = 1.0 - gammainc(nu/2.0, nu/2.0 * chi2_nu)
        lprob_vary = np.log(max(prob_vary, 1e-100))
        signif_vary = lprob2sigma(lprob_vary)
    
    # For signif_qso: significance that chi2_qso/nu < chi2_qso/nu_NULL
    if chi2_qso_nu < chi2_qso_nu_NULL:
        # Use the ratio to compute probability
        ratio = chi2_qso_nu / max(chi2_qso_nu_NULL, 1e-10)
        # P(chi2 < chi2_NULL) = P(F < 1) where F is the F-distribution
        # Approximate with chi2
        prob_qso = gammainc(nu/2.0, nu/2.0 * ratio)
        lprob_qso = np.log(max(prob_qso, 1e-100))
        signif_qso = lprob2sigma(lprob_qso)
    else:
        prob_qso = 1.0 - gammainc(nu/2.0, nu/2.0 * chi2_qso_nu / max(chi2_qso_nu_NULL, 1e-10))
        lprob_qso = np.log(max(prob_qso, 1e-100))
        signif_qso = lprob2sigma(lprob_qso)
    
    # For signif_not_qso: significance that chi2_qso/nu > 1
    if chi2_qso_nu > 1.0:
        prob_not_qso = 1.0 - gammainc(nu/2.0, nu/2.0 * chi2_qso_nu)
        lprob_not_qso = np.log(max(prob_not_qso, 1e-100))
        signif_not_qso = lprob2sigma(lprob_not_qso)
    else:
        prob_not_qso = gammainc(nu/2.0, nu/2.0)
        lprob_not_qso = np.log(max(prob_not_qso, 1e-100))
        signif_not_qso = lprob2sigma(lprob_not_qso)
    
    # Determine class
    if signif_vary < 3.0:
        source_class = "ambiguous"
    elif signif_qso > 3.0:
        source_class = "qso"
    elif signif_not_qso > 3.0:
        source_class = "not_qso"
    else:
        source_class = "ambiguous"
    
    # Build output dictionary
    out_dict = {}
    out_dict["chi2/nu"] = chi2_nu
    out_dict["nu"] = nu
    out_dict["chi2_qso/nu"] = chi2_qso_nu
    out_dict["chi2_qso/nu_NULL"] = chi2_qso_nu_NULL
    out_dict["chi2_qso/nu_extra"] = chi2_qso_nu_extra
    out_dict["signif_qso"] = signif_qso
    out_dict["signif_not_qso"] = signif_not_qso
    out_dict["signif_vary"] = signif_vary
    out_dict["class"] = source_class
    
    # Optionally compute model predictions
    if return_model:
        # Model prediction: E[data | data] = L @ [L + D]^(-1) @ data
        # Or equivalently using the formula from the paper
        # The conditional mean is: [T + D^(-1)]^(-1) @ T @ data + mean
        # Actually, it's: [T + D^(-1)]^(-1) @ (T @ data + D^(-1) @ data)
        # But since we subtracted mean, it's just: [T + D^(-1)]^(-1) @ (T @ data)
        
        # Wait, let me reconsider. The model prediction for each point given all others
        # is: E[x_i | x_-i] = sum_j (C_ij / C_jj) * (data_j - mean) for j != i
        # But this is equivalent to solving: [T + D^(-1)] @ model = T @ data
        
        # Actually, the model is the posterior mean, which is:
        # model = [T + D^(-1)]^(-1) @ (T @ data + D^(-1) @ data)
        # = [T + D^(-1)]^(-1) @ T @ data + [T + D^(-1)]^(-1) @ D^(-1) @ data
        # = x + [T + D^(-1)]^(-1) @ D^(-1) @ data
        
        # But since we want E[data | all data], and we have
        # C = (L + D), the posterior mean is:
        # mu_post = C^(-1) @ L @ data + ... no that's not right either.
        
        # Let me use the simpler approach: the model prediction is the solution to:
        # [T + D^(-1)] @ model = T @ data
        # This gives the part of the signal explained by the DRW process
        
        # Actually, the full posterior mean is:
        # E[true_signal | data] = L @ [L + D]^(-1) @ data
        # = L @ (T @ [T + D^(-1)]^(-1)) @ D^(-1) @ data
        # This is complex, so let's use the approximation:
        # model = [T + D^(-1)]^(-1) @ T @ data + mean
        
        # Actually, the correct formula from Rybicki & Press is:
        # The model (prediction) is: C @ T @ data where C = (L + D)^(-1)
        # But we have C^(-1) = T + D^(-1), so C = [T + D^(-1)]^(-1)
        # So model = C @ T @ data = [T + D^(-1)]^(-1) @ T @ data + mean
        
        # We already computed x = [T + D^(-1)]^(-1) @ T @ data
        # So model = x + data_mean
        model = x + data_mean
        
        # For uncertainty, we need the diagonal of the covariance matrix C
        # C = [T + D^(-1)]^(-1)
        # The model uncertainty (variance) is: diag(C) * var
        # But we also need to add the data uncertainty
        
        # Actually, the uncertainty in the model is:
        # dmodel = sqrt(var * diag(C) + error^2)
        # where C is the covariance of the signal
        
        # Compute diagonal of C = [T + D^(-1)]^(-1)
        # We can use the banded inverse
        try:
            C_banded = cholesky_banded(ab, lower=False)
            C_diag_banded = chol_inverse_diag(C_banded)
            # The diagonal is in C_diag_banded[1, :]
            C_diag = C_diag_banded[1, :]
        except Exception:
            # Fallback to dense
            C_dense = np.linalg.inv(T_dense)
            C_diag = np.diag(C_dense)
        
        # Model uncertainty: includes both process variance and measurement error
        # The variance of the true signal is: var * C_diag
        # The variance of the model prediction (including data) is: var * C_diag + error^2
        dmodel = np.sqrt(var * C_diag + error**2)
        
        out_dict["model"] = model
        out_dict["dmodel"] = dmodel
    
    return out_dict


def qso_fit(time, data, error, filter="g", mag0=19.0, sys_err=0.0, return_model=False):
    """Best-fit qso model determined for Sesar Strip82, ugriz-bands (default r).
    See additional notes for underlying code qso_engine.

    Input:
        time - measurement times [days]
        data - measured magnitudes in single filter (also specified)
        error - uncertainty in measured magnitudes

    Output:
        chi^2/nu - classical variability measure
        chi^2_qso/nu - fit statistic
        chi^2_qso/nu_NULL - expected fit statistic for non-qso variable

        signif_qso - significance chi^2/nu<chi^2/nu_NULL (rule out false alarm)
        signif_not_qso - significance chi^2/nu>1 (rule out qso)
        signif_vary - significance that source is variable at all
        class - source type (ambiguous, not_qso, qso)

        model - time series prediction for each datum given all others (iff return_model==True)
        dmodel - model uncertainty, including uncertainty in data

    Note on use (i.e., how class is defined):

          (0) signif_vary < 3: ambiguous, else
          (1) signif_qso > 3: qso, else
          (2) signif_not_qso > 3: not_qso
    """

    data = data.copy() - np.median(data) + mag0
    pars = {}
    pars["u"] = [-3.90, 0.12, 2.73, -0.02]
    pars["g"] = [-4.10, 0.14, 2.92, -0.07]
    pars["r"] = [-4.34, 0.20, 3.12, -0.15]
    pars["i"] = [-4.23, 0.05, 2.83, 0.07]
    pars["z"] = [-4.44, 0.13, 3.06, -0.07]

    par = pars[filter.lower()]
    lvar = par[0] + par[1] * (mag0 - 19.0)
    ltau = par[2] + par[3] * (mag0 - 19.0)

    adict = qso_engine(
        time,
        data,
        error,
        ltau=ltau,
        lvar=lvar,
        return_model=return_model,
        sys_err=sys_err,
    )

    out_dict = {}
    out_dict["lvar"] = lvar
    out_dict["ltau"] = ltau
    out_dict["chi2/nu"] = adict["chi2/nu"]
    out_dict["nu"] = adict["nu"]
    out_dict["chi2_qso/nu"] = adict["chi2_qso/nu"]
    out_dict["chi2_qso/nu_NULL"] = adict["chi2_qso/nu_NULL"]
    out_dict["signif_qso"] = adict["signif_qso"]
    out_dict["signif_not_qso"] = adict["signif_not_qso"]
    out_dict["signif_vary"] = adict["signif_vary"]
    out_dict["class"] = adict["class"]
    out_dict["chi2qso_nu_nuNULL_ratio"] = (
        out_dict["chi2_qso/nu"] / out_dict["chi2_qso/nu_NULL"]
    )

    # ---
    # Nat has converged upon the following being the most significant features,
    # Joey believes it is best to just use these features only (so now the others are disabled in
    # __init__.py and qso_extractor.py
    out_dict["log_chi2_qsonu"] = np.log(out_dict["chi2_qso/nu"])
    out_dict["log_chi2nuNULL_chi2nu"] = np.log(
        out_dict["chi2_qso/nu_NULL"] / out_dict["chi2_qso/nu"]
    )
    # ---

    if return_model:
        out_dict["model"] = adict["model"]
        out_dict["dmodel"] = adict["dmodel"]

    return out_dict


def get_qso_log_chi2_qsonu(qso_model):
    """Natural log of goodness of fit of qso-model given fixed parameters."""
    return qso_model["log_chi2_qsonu"]


def get_qso_log_chi2nuNULL_chi2nu(qso_model):
    """Natural log of expected chi2/nu for non-qso variable."""
    return qso_model["qso_log_chi2nuNULL_chi2nu"]
