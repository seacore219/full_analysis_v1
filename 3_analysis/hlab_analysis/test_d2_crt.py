import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
import glob
import os
import os.path as op
from scipy import stats
from scipy.signal import welch
from scipy.stats import mstats
from statsmodels.tsa.arima_process import ArmaProcess
import statsmodels.api as sm
from scipy.stats import zscore
from scipy.stats import normaltest
# from scipy.stats import anderson
# from scipy.stats import shapiro
# import matplotlib
# plt.switch_backend('Agg')


def get_npy_files(folder_name):
    """
    Get a list of all .npy files in the specified folder.

    Args:
        folder_name (str): Path to the folder containing .npy files

    Returns:
        list: List of full file paths to .npy files
    """
    return glob.glob(os.path.join(folder_name, '*.npy'))


def autocorr_lags(x, max_lag):
    """
    Compute autocorrelation only for lags 0 to max_lag.
    """
    x = x - np.mean(x)
    var = np.var(x)
    result = np.empty(max_lag + 1)
    for lag in range(max_lag + 1):
        result[lag] = np.dot(x[:-lag or None], x[lag:]) / (len(x) - lag) / var
    return result


def autocorr_fft(x):
    """
    Fast autocorrelation using FFT (normalized).
    """
    x = x - np.mean(x)
    n = len(x)
    f = np.fft.fft(x, n=2*n)
    psd = f * np.conjugate(f)
    result = np.fft.ifft(psd).real[:n]
    result /= result[0]  # Normalize by zero lag (variance)
    return result


def autocorr(x):
    """
    Calculate autocorrelation of a time series.

    Args:
        x (np.ndarray): Input time series

    Returns:
        np.ndarray: Autocorrelation values
    """
    # result = np.correlate(x - np.mean(x), x - np.mean(x), mode='full')
    # return result[result.size // 2:] / (np.var(x) * np.arange(len(x), 0, -1))
    # Compute autocorrelation using NumPy's correlate function
    signal = x
    autocorr = np.correlate(signal, signal, mode='full')
    autocorr = autocorr[autocorr.size // 2:]  # Keep the positive lags
    # Normalize the autocorrelation
    autocorr /= np.max(autocorr)
    return autocorr


def calc_kern_loc(sig, order):
    """
    Calculate Kernel and noise variance for AR model.

    Args:
        sig (np.ndarray): Input time series
        order (int): AR model order

    Returns:
        tuple: (Kernel values, noise variance)
    """
    # print(f'sig {sig[0:10]}')
    # acf = autocorr_lags(sig, order)
    # acf = autocorr_fft(sig)[:order+1]
    acf = autocorr(sig)[:order+1]
    # print(f'acf {acf}')
    # acf_rounded = np.round(acf, 4)  # Round to 4 decimal places
    # print(acf_rounded)

    # sys.exit()
    order_lag_acf = acf[-1]
    # print(f'order_lag_acf {order_lag_acf}')
    acf = acf[1:-1]
    # print(f'acf {acf}')
    try:
        if acf.shape[0] < acf.shape[1]:
            acf = acf.T
    except Exception:  # as e:
        # print(f"{e}: no T")
        pass
    # print(f'acf_f {acf}')

    # Construct correlation matrix
    r = np.concatenate([acf[::-1], [1], acf])
    # print(f'r {r}')
    R = np.zeros((order, order))
    # print(f'R {R}')

    # for i in range(order):
    for i in range(0, order):
        idx = 1 - i - (1 - order) - 1  # + 1
        # print("i")
        # print(i)
        # print('idx')
        # print(idx)
        # print(idx+order)
        # Correct indexing to ensure we get a full column
        R[:, i] = r[idx:idx+order]
    # print(f'R {R}')

    kern = np.linalg.solve(R, np.concatenate([r[order:], [order_lag_acf]]))
    var_noise = 1 - np.dot(np.concatenate([acf, [order_lag_acf]]), kern)
    # print(f'kern {kern} var_noise {var_noise}')

    return kern, var_noise


def calc_d2v1_loc(sig, order, lsm=0):
    """
    Calculate d2v1 metric.

    Args:
        sig (np.ndarray): Input time series
        order (int): AR model order
        lsm (bool): 1 use statsmodel, default 0

    Returns:
        float: d2v1 value
    """

    if lsm:
        kern, _ = sm.regression.yule_walker(sig, order=order, method="mle")
    else:
        kern, _ = calc_kern_loc(sig, order)
    return (1 - np.sum(kern)) / np.sqrt(order)


def g_helper(kernel, w_list):
    kernel_w = np.zeros(np.shape(w_list), dtype=complex)
    for t in range(len(kernel)):
        kernel_w += kernel[t] * np.exp(-1j * w_list * (t + 1))
    return np.abs(1 - kernel_w)**2


def calc_sdC(g, gc, w_list):
    return np.sqrt(np.trapz(1 / (2 * np.pi) * gc / g, w_list))


def KLr(kernel, kernelc):
    w_list = np.linspace(start=-np.pi, stop=np.pi, num=10000)
    g = g_helper(kernel, w_list)
    gc = g_helper(kernelc, w_list)
    sdC = calc_sdC(g, gc, w_list)
    f = 1 / (4 * np.pi) * (np.log(g * (sdC**2) / gc) + gc / (g * (sdC**2)) - 1)
    return np.trapz(f, w_list)


def calc_d2_KLr_new(sig, order):
    # Replace with your implementation of kernel estimation
    kernel, _ = calc_kern_loc(sig, order)
    # print(f'kernel {kernel}')

    if order > 1:
        def cost(kernelc_m):
            kernelc = np.append(kernelc_m, 1 - np.sum(kernelc_m))
            return KLr(kernel, kernelc)

        # Initial guess: perturb original kernel, remove last element
        x0 = kernel + (np.ones(np.shape(kernel)) / np.sqrt(order)) * (1 - np.sum(kernel)) / np.sqrt(order)
        x0 = x0[:-1]

        # Unconstrained optimization
        # result = minimize(cost, x0, method='BFGS')
        # or method='SLSQP' with constraints if needed
        result = minimize(cost, x0, method='BFGS', options={
            'gtol': 1e-8,  # Gradient norm tolerance
            'disp': False,  # True  # Print convergence messages
            'maxiter': 100000
        })
        # Actual number of iterations
        # print("result.nit ", result.nit)
        # True if converged
        # print(f"converged {result.success} {result.nit}")
        # Message like "Optimization terminated successfully"
        # print("result.message ", result.message)
        # Optimized parameters
        # print("x:", result.x)
        # Check how small the gradient is
        # print("grad norm:", np.linalg.norm(result.jac))
        # print("result.fun ", result.fun)

        if result.success:
            d2 = result.fun
        else:
            return 1000
    else:
        d2 = KLr(kernel, np.ones(1))

    return np.log2(np.e) * d2  # convert from nats to bits


def getAvalanches_loc(timeSeries, quant, above_thresh):
    """Identify avalanches in the time series"""
    if not (above_thresh == 0 or above_thresh == 1):
        print('Warning. Invalid value of above_thresh')
    print(f'above_thresh {above_thresh}')

    timeSeries = np.asarray(timeSeries).flatten()
    print(f'timeSeries {timeSeries[0:10]}')
    print(f'min {min(timeSeries)}')
    print(f'max {max(timeSeries)}')
    print(f'std {np.std(timeSeries)}')

    thresh = np.quantile(timeSeries, quant)
    # print(f'thresh {thresh}')
    # Default in NumPy
    # thresh = np.quantile(timeSeries, quant, method='linear')
    # print(f'linear thresh {thresh}')
    # Another possibility
    # thresh = np.quantile(timeSeries, quant, method='midpoint')
    # print(f'mid thresh {thresh}')
    thresh = mstats.mquantiles(timeSeries, prob=quant)[0]  # More MATLAB-like
    print(f'matlablike thresh {thresh}')

    below = np.where(timeSeries <= thresh)[0]
    print(f'below {below}')

    sizes = []
    durations = []

    for i in range(len(below) - 1):
        lower = below[i]
        upper = below[i + 1]

        if (upper - lower) > 1:
            avalanche_segment = timeSeries[(lower + 1):(upper)]
            size = np.sum(avalanche_segment - above_thresh * thresh)
            duration = upper - lower - 1

            sizes.append(size)
            durations.append(duration)

    return np.array(sizes), np.array(durations)


def DFA_loc(sig, lengths):
    """Detrended Fluctuation Analysis"""
    sig = np.asarray(sig)
    sig = sig - np.mean(sig)

    # Make sure sig is a column vector
    if sig.ndim > 1:
        if sig.shape[1] > sig.shape[0]:
            sig = sig.T
        sig = sig.flatten()

    sig = np.cumsum(sig)
    F = np.zeros(len(lengths))

    for i, curr_length in enumerate(lengths):
        # Create bins with 50% overlap
        start = np.arange(0, len(sig) - curr_length,
                          round(curr_length / 2), dtype=int)

        if len(start) == 0:
            continue

        curr_F = np.zeros(len(start))

        for j, start_idx in enumerate(start):
            curr_sig = sig[start_idx:start_idx + curr_length]

            # Linear fit
            x = np.arange(len(curr_sig))
            lin_fit_param = np.polyfit(x, curr_sig, 1)
            lin_fit = x * lin_fit_param[0] + lin_fit_param[1]

            # Detrended signal
            curr_sig_detr = curr_sig - lin_fit

            # Calculate standard deviation
            curr_F[j] = np.std(curr_sig_detr)

        F[i] = np.mean(curr_F)

    return F


def loglogDist_loc(temp, color='blue', marker='o', marker_size=6, dashed=False,
                   dashed2=False, mm=float('-inf'), MM=float('inf'), shift=1,
                   plotOrNot=True, num_bins_per_dec=5, alpha=0.7):
    """Calculate and optionally plot log-log distribution"""
    temp = np.asarray(temp)

    # Ensure temp is a row vector
    if temp.ndim > 1:
        if temp.shape[0] > temp.shape[1]:
            temp = temp.T
        temp = temp.flatten()

    # Create logarithmically spaced bins
    bins = np.logspace(np.log10(np.min(temp)), np.log10(np.max(temp)),
                       num_bins_per_dec * round(np.log10(np.max(temp) /
                                                         np.min(temp))))

    # Compute histogram
    counts, bin_edges = np.histogram(temp, bins=bins)
    probdens = counts / np.diff(bins) / len(temp)
    bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2

    # Filter out bins with zero counts
    mask = counts > 0
    bin_centers = bin_centers[mask]
    probdens = probdens[mask]

    if plotOrNot:
        plt.xscale('log')
        plt.yscale('log')

        if dashed:
            line = plt.plot(bin_centers, shift * probdens, color=color,
                            linewidth=1.33, linestyle='--')
            # Adjust alpha (not directly translatable from MATLAB)
            plt.setp(line, alpha=alpha)
        elif dashed2:
            plt.plot(bin_centers, shift * probdens, color=color, linewidth=1.5)
        else:
            pass
            # Splitting plotting based on value ranges
            # in_range = (mm <= bin_centers) & (bin_centers < MM)
            # out_range = ~in_range
            # plt.plot(bin_centers[in_range], shift * probdens[in_range],
            #          color=color,
            #          linestyle='none', marker=marker,
            #          markersize=marker_size, markerfacecolor=color)
            # plt.plot(bin_centers[out_range], shift * probdens[out_range],
            #          color=color,
            #          linestyle='none', marker=marker,
            #          markersize=marker_size, markerfacecolor='none')

    return bin_centers, probdens


def loglog_dist_loc(temp, plot_or_not=True, color='g', marker='.',
                    marker_size=12, num_bins_per_dec=10, shift=1):
    """
    Calculate log-log distribution.

    Args:
        temp (np.ndarray): Input data
        plot_or_not (bool): Whether to plot
        color (str): Plot color
        marker (str): Plot marker style
        marker_size (int): Marker size
        num_bins_per_dec (int): Number of bins per decade
        shift (int): Vertical shift for plotting

    Returns:
        tuple: (bin centers, probability density)
    """
    bins = np.logspace(np.log10(np.min(temp)), np.log10(np.max(temp)),
                       num_bins_per_dec * int(np.log10(np.max(temp) / np.min(temp))))

    counts, _ = np.histogram(temp, bins)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    probdens = counts / np.diff(bins) / len(temp)

    valid_indices = counts > 0
    bin_centers = bin_centers[valid_indices]
    probdens = probdens[valid_indices]

    if plot_or_not:
        plt.loglog(bin_centers, shift * probdens, color=color,
                   marker=marker, markersize=marker_size, linestyle='None')

    return bin_centers, probdens


def simAR_loc(varphi, varNoise, T):
    """Simulate an AR process similar to MATLAB's arima.simulate"""

    # Convert AR coefficients to statsmodels format (negative sign convention)
    ar_params = np.r_[1, -np.array(varphi)]  # Add leading 1 and negate

    # Create ARMA process (only AR part)
    ar_process = ArmaProcess(ar_params, ma=[1])  # MA=[1] means no MA terms

    # Generate samples
    sigAR = ar_process.generate_sample(nsample=T, scale=np.sqrt(varNoise))

    return sigAR


def getARstats_loc(sig, quant, order, spec_props_also, num_steps_welch, DT):
    """AR model fitting and analysis"""
    print(f'sig {sig[0:10]}')
    varphi, varNoise = calc_kern_loc(sig, order)

    # avalanche distributions
    sigAR = simAR_loc(varphi, varNoise, len(sig))
    sizesAR, durationsAR = getAvalanches_loc(sigAR.flatten(), quant, 1)

    sizes, durations = getAvalanches_loc(stats.zscore(sig.flatten()), quant, 1)

    # Filter sizesAR and durationsAR
    mask = sizesAR >= np.min(sizes)
    durationsAR = DT * durationsAR[mask]
    sizesAR = sizesAR[mask]

    durations = DT * durations

    # spectral properties
    if spec_props_also:
        lengths = np.round(np.logspace(np.log10(4), np.log10(num_steps_welch),
                                       10 * round(np.log10(num_steps_welch / 4)))).astype(int)
        F = DFA_loc(stats.zscore(sig), lengths)
        FAR = DFA_loc(sigAR, lengths)

        # Power spectral density using Welch's method
        # f, pxx = \
        #     signal.welch(stats.zscore(sig), fs=1/DT, nperseg=num_steps_welch)
        # f_ar, pxxAR = signal.welch(sigAR, fs=1/DT, nperseg=num_steps_welch)
        f, pxx = welch(stats.zscore(sig), fs=1/DT, nperseg=num_steps_welch)
        f_ar, pxxAR = welch(sigAR, fs=1/DT, nperseg=num_steps_welch)

        # Create log-spaced frequency bins
        freq_bins = np.logspace(np.log10(f[1]), np.log10(f[-1]),
                                round(10 * np.log10(f[-1] / f[1])))

        pxx_resamp = np.zeros(len(freq_bins) - 1)
        pxxAR_resamp = np.zeros(len(freq_bins) - 1)

        for i in range(len(freq_bins) - 1):
            mask_f = (freq_bins[i] <= f) & (f < freq_bins[i + 1])
            if np.any(mask_f):
                pxx_resamp[i] = np.mean(pxx[mask_f])

            mask_f_ar = (freq_bins[i] <= f_ar) & (f_ar < freq_bins[i + 1])
            if np.any(mask_f_ar):
                pxxAR_resamp[i] = np.mean(pxxAR[mask_f_ar])

        freq = (freq_bins[1:] + freq_bins[:-1]) / 2
    else:
        lengths = np.nan
        F = np.nan
        FAR = np.nan
        freq = np.nan
        pxx_resamp = np.nan
        pxxAR_resamp = np.nan

    return sizes, durations, sizesAR, durationsAR, lengths, F, \
        FAR, freq, pxx_resamp, pxxAR_resamp, varphi, varNoise


def calc_d2v1_with_plots(sig, order, check_fit, quant, num_steps_welch, DT,
                         output_dir, basename, lsm, n_cells,
                         flat_tol=0.1, wn_tol=0.1):

    """
    Python implementation of calc_d2v1_with_plots MATLAB function

    Parameters:
    sig: a time series
    order: the order of the AR model
    check_fit: if True, generates a plot comparing the
                 avalanche distributions,
                power spectra, DFA fluctuation functions,
                and activity distributions
                of the AR fit and the experimental data
    quant: avalanche threshold
    num_steps_welch: number of time steps per window in Welch's method
    DT: time between consecutive points in sig
    output_dir: directory to save output
    basename: base filename for output
    lsm: Default 0,  1 to use statsmodel
    n_cells: Default None, only use if you give
               signal = np.sum(n_spiketimes, axis=0)
               here n_cells is shape[0] of n_spiketimes from all cells
    flat_tol: Default 0.1, flat signal check tolerance
    wn_tol: Default 0.1, white noise check tolerance
    """

    d2v1 = skew_sig = kurtosis_sig = mean_sig = std_sig = median_sig = None
    n_unique = None

    if n_cells is not None:
        n_unique = len(np.unique(sig))
        if n_unique < n_cells:
            print("\tWARNING:")
            print(f"\t\tSignal's unique values{n_unique} < n_ cells {n_cells}")

    # check length is > 2 * order
    len_sig = len(sig)
    if len_sig < (2 * order):
        print("\tERROR:")
        print(f"\t\tSignal is shorter than 2*order {2*order}")
        raise ValueError(f"\tERROR:Signal is shorter than 2*order {2*order}")
    # check length is > 10 * order
    if len_sig < (10 * order):
        print("\tWARNING:")
        print(f"\t\tSignal is shorter than 10*order {10*order}")

    # check flat signal
    std_val = np.std(sig)
    # flat_tol = 0.1  # tolerance
    if std_val < flat_tol:    # threshold depends on your data scale
        print("\tWARNING:")
        print(f"\t\tthreshold {flat_tol}")
        print(f"\t\tSignal is flat (approx) standard deviation {std_val}")
    del std_val

    # How much of the data is zero
    zero_frac = np.mean(np.isclose(sig, 0))

    # Check whether a signal is Gaussian
    # D'Agostino-Pearson Test
    n_stat, n_pval = normaltest(sig)
    if n_pval < 0.05:
        print("\tWARNING:")
        print("\t\tSignal is not Gaussian")
        print("\t\tMethod: D'Agostino-Pearson")
        print(f"\t\tStatistic: {n_stat:.4f}, p-value: {n_pval:.4f}")

    # Print results
    mean_sig = np.mean(stats.zscore(sig))
    print(f"\tMean: {mean_sig:.4f}")
    median_sig = np.median(stats.zscore(sig))
    print(f"\tMedian: {median_sig:.4f}")
    std_sig = np.std(stats.zscore(sig))
    print(f"\tStd Dev: {std_sig:.4f}")
    skew_sig = stats.skew(stats.zscore(sig))
    print(f"\tSkewness: {skew_sig:.4f}")
    kurtosis_sig = stats.kurtosis(stats.zscore(sig), fisher=True)
    print(f"\tKurtosis: {kurtosis_sig:.4f}")

    # Calculate d2v1
    d2v1 = calc_d2v1_loc(sig, order, lsm=lsm)
    print(f"\td2v1({order}) : {d2v1}")

    # check close to white noise
    white_noise = 1 / np.sqrt(order)
    # print(f'white noise {white_noise}')
    # wn_tol = 0.1  # tolerance
    if np.abs(d2v1 - white_noise) < wn_tol:
        print("\tWARNING:")
        print(f"\t\tthreshold {wn_tol}")
        print(f"\t\td2v1 {d2v1} is close to whitenoise {white_noise}")
    # del white_noise
    # del wn_tol

    # d2v2 = calc_d2_KLr_new(sig, order)
    d2v2 = None
    # print(f'd2v2 {d2v2}')

    if check_fit:
        # You would need to call your existing getARstats_loc function here
        sizes, durations, sizesAR, durationsAR, lengths, \
            F, FAR, freq, pxx_resamp, pxxAR_resamp, varphi, \
            varNoise = getARstats_loc(sig, quant, order,
                                      True, num_steps_welch, DT)
        print(f'sizes {sizes}')
        print(f'durations {durations}')

        # Create a figure with subplots (invisible initially)
        fig, axs = plt.subplots(2, 3, figsize=(15, 10))
        plt.ioff()  # Turn off interactive mode

        # Subplot 1: Avalanche sizes
        # Call to your existing loglogDist_loc function
        # Set log-log scale for specific subplots
        axs[0, 0].set_xscale('log')
        axs[0, 0].set_yscale('log')

        bin_centers, probdens = \
            loglogDist_loc(sizes, 'g', '.', 12, False, False, 0, 0, 1,
                           True, 10, 1)
        # , ax=axs[0, 0])
        axs[0, 0].plot(bin_centers, probdens, 'g.', markersize=20)
        bin_centers, probdens = \
            loglogDist_loc(sizesAR, 'k', '.', 12, False, False, 0, 0, 1,
                           True, 10, 1)
        # , ax=axs[0, 0])
        axs[0, 0].plot(bin_centers, probdens, 'k.', markersize=20)
        # plt.plot(bin_centers[in_range], shift * probdens[in_range],
        #          color=color,
        #          linestyle='none', marker=marker,
        #          markersize=marker_size, markerfacecolor=color)
        # plt.plot(bin_centers[out_range], shift * probdens[out_range],
        #          color=color,
        #          linestyle='none', marker=marker,
        #          markersize=marker_size, markerfacecolor='none')

        # Set log-log scale for specific subplots
        axs[1, 0].set_xscale('log')
        axs[1, 0].set_yscale('log')

        # axs[0,0].plot(sizes, 'g.')
        # axs[0,0].plot(sizesAR, 'k.')
        axs[0, 0].legend(['Experiment', 'AR Fit'])
        axs[0, 0].set_xlabel('Avalanche Size, S')
        axs[0, 0].set_ylabel('Probability Density, P(S)')
        axs[0, 0].spines['top'].set_visible(False)
        axs[0, 0].spines['right'].set_visible(False)

        # Subplot 4: Avalanche durations
        bin_centers, probdens = \
            loglogDist_loc(durations, 'g', '.', 12, False, False, 0, 0, 1,
                           True, 10, 1)
        #  , ax=axs[1, 0])
        axs[1, 0].plot(bin_centers, probdens, 'g.', markersize=20)
        bin_centers, probdens = \
            loglogDist_loc(durationsAR, 'k', '.', 12, False, False, 0, 0, 1,
                           True, 10, 1)
        #  , ax=axs[1, 0])
        axs[1, 0].plot(bin_centers, probdens, 'k.', markersize=20)

        # axs[1,0].plot(durations, 'g.')
        # axs[1,0].plot(durationsAR, 'k.')
        axs[1, 0].set_xlabel('Avalanche Duration, T')
        axs[1, 0].set_ylabel('Probability Density, P(T)')
        axs[1, 0].spines['top'].set_visible(False)
        axs[1, 0].spines['right'].set_visible(False)

        # Subplot 2: Power spectrum
        axs[0, 1].plot(freq, pxx_resamp, '.g', markersize=12)
        axs[0, 1].plot(freq, pxxAR_resamp, '.k', markersize=12)
        axs[0, 1].set_xlabel('Frequency (Hz)')
        axs[0, 1].set_ylabel('Power Spectral Density')
        axs[0, 1].set_xscale('log')
        axs[0, 1].set_yscale('log')
        axs[0, 1].spines['top'].set_visible(False)
        axs[0, 1].spines['right'].set_visible(False)

        # Subplot 5: DFA
        axs[1, 1].plot(lengths, F, '.g', markersize=12)
        axs[1, 1].plot(lengths, FAR, '.k', markersize=12)
        axs[1, 1].set_xlabel('Window Length w (s)')
        axs[1, 1].set_ylabel('F(w)')
        axs[1, 1].set_xscale('log')
        axs[1, 1].set_yscale('log')
        axs[1, 1].spines['top'].set_visible(False)
        axs[1, 1].spines['right'].set_visible(False)

        # Subplot 3: Activity histogram
        # Simulate AR model in same windows as experimental data
        sigAR = simAR_loc(varphi, varNoise, len(sig))
        axs[0, 2].hist(sigAR, bins=20, color='k', alpha=0.5,
                       histtype='stepfilled', edgecolor=None)
        axs[0, 2].hist(stats.zscore(sig), bins=20, color='g', alpha=0.5,
                       histtype='stepfilled', edgecolor=None)
        axs[0, 2].set_xlabel('Activity')
        axs[0, 2].set_ylabel('Count')
        axs[0, 2].spines['top'].set_visible(False)
        axs[0, 2].spines['right'].set_visible(False)

        # Print results
        skew_sig = stats.skew(stats.zscore(sig))
        kurtosis_sig = stats.kurtosis(stats.zscore(sig), fisher=True)
        mean_sig = np.mean(stats.zscore(sig))
        std_sig = np.std(stats.zscore(sig))
        median_sig = np.median(stats.zscore(sig))
        print(f"Z-scored sig - Skewness: {skew_sig:.4f}")
        print(f"Z-scored sig - Kurtosis: {kurtosis_sig:.4f}")
        print(f"Z-scored sig - Mean: {mean_sig:.4f}")
        print(f"Z-scored sig - Median: {median_sig:.4f}")
        print(f"Z-scored sig - Std Dev: {std_sig:.4f}")

        axs[1, 2].plot(2, d2v1, 'g.', markersize=40)
        axs[1, 2].set_xlabel(f'{order}')
        axs[1, 2].set_ylabel('d2')
        # Add text to the plot
        stats_text = (
            f"Skew: {skew_sig:.2f}\n"
            f"Kurt: {kurtosis_sig:.2f}\n"
            f"Mean: {mean_sig:.2f}\n"
            f"Std: {std_sig:.2f}\n"
            f"Median: {median_sig:.2f}"
        )
        axs[1, 2].text(2.5, d2v1, stats_text, fontsize=10,
                       verticalalignment='top')

        # Adjust layout and save figure
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{basename}.png"))
        plt.close(fig)

    return d2v1, d2v2, skew_sig, kurtosis_sig, mean_sig, std_sig, median_sig, \
        n_unique, len_sig, \
        zero_frac, \
        n_stat, n_pval, \
        white_noise, wn_tol, flat_tol


if __name__ == "__main__":
    # Parameters
    quant = 0.1
    DT = 1
    num_steps_welch = 70
    order = 10
    lzscore = 1  # zscore signal or not
    output_dir = '/home/kbn/d2results/'
    lsm = 0  # lsm (bool): 1 use statsmodel, default 0

    try:
        fl = '/home/kbn/signal.npy'
        full_basename = op.splitext(op.basename(fl))[0]
        indx = 0
        print(f'{indx} {fl} {full_basename}')

        sig = np.load(fl, allow_pickle=True)
        if lzscore:
            sig = zscore(sig)

        d2v1 = d2v2 = skew_sig = kurtosis_sig = mean_sig = \
            std_sig = median_sig = \
            n_unique = len_sig = \
            zero_frac = \
            n_stat = n_pval = \
            white_noise = wn_tol = flat_tol = None

        # print(f"order: {order} d2v1: {d2v1}", flush=True)
        d2v1, d2v2, skew_sig, kurtosis_sig, mean_sig, std_sig, median_sig, \
            n_unique, len_sig, \
            zero_frac, \
            n_stat, n_pval, \
            white_noise, wn_tol, flat_tol = \
            calc_d2v1_with_plots(sig, order,
                                 check_fit=False,
                                 quant=quant,
                                 num_steps_welch=num_steps_welch,
                                 DT=DT,
                                 output_dir=output_dir,
                                 basename=full_basename,
                                 lsm=lsm,
                                 n_cells=None,
                                 flat_tol=0.1,
                                 wn_tol=0.1)
        print(f"\torder: {order} d2v1: {d2v1}", flush=True)
    except Exception as e:
        print(f'Error : {e}')
