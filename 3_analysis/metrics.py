"""
Every metric, as one small function each. Used by run_analysis.py (transponder loop) and 5_kinouchi/analyze_kinouchi.py.

No-kick metrics (input: a list of runs, each a 1-D array of population spike counts per time bin)
  mr_m        Priesemann multistep-regression branching ratio, exponential fit (criticality_tumbleweed, unchanged)
  d2          Sooter d2 (lab code calc_d2_KLr_new, unchanged), one value per run, z-scored; median and IQR over runs
Loop kick-run metrics (input: runs from load_data.load_run)
  causal_m    fraction of loop spikes whose recorded cause is a loop spike (= spikes caused per spike, in steady state)
  mi_over_lag     MI between kick size and the loop spike count at each lag after the kick (bits)
  integrated_mi   sum over lags of the MI (Miller-Madow corrected) between kick size and the loop spike count, times the bin (bits*ns)
  lda_accuracy    which single node was kicked, decoded from the loop's spike counts after the kick (LDA, 5-fold CV)
  relaxation      Leandro's event-aligned relaxation: z-scored mean trace and PL / EXP / PLC fits compared by BIC
"""
import contextlib, io, logging, os, sys, warnings
import numpy as np
if not hasattr(np, "trapz"): np.trapz = np.trapezoid            # numpy 2 renamed it; the lab d2 code uses trapz
from scipy.ndimage import gaussian_filter1d
from scipy.stats import zscore
import matplotlib; matplotlib.use("Agg"); import matplotlib.legend
if not hasattr(matplotlib.legend.Legend, "legendHandles"):     # matplotlib >= 3.9 renamed it; mrestimator 0.1.8 uses the old name
    matplotlib.legend.Legend.legendHandles = property(lambda self: self.legend_handles)
import criticality_tumbleweed as crt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "hlab_analysis"))
from test_d2_crt import calc_d2_KLr_new                        # Sooter d2, lab code, unchanged
import load_data as L
logging.getLogger("mrestimator").setLevel(logging.ERROR)

D2_ORDER = 10        # tumbleweed test_d2_crt.py uses order 10
MR_KMAX = 50         # MR lags (bins), as in SORN_NRP


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*a, **k)


# ------------------------------ no-kick metrics ------------------------------
def mr_m(count_runs):
    """MR branching ratio m (exp fit) on the runs joined end to end (crt sums rows as neurons, so runs can't be rows)."""
    x = np.concatenate(count_runs).astype(float)
    if x.std() == 0:
        return np.nan
    try:
        br = quiet(crt.calculate_branching_ratio, x, k_max=MR_KMAX, name="m", fitfuncs=["exp"], plot_targetdir=None, lreturn_tau=0)
        return float(br[1])
    except (ValueError, RuntimeError):     # mrestimator refuses saturated or constant series
        return np.nan


def d2(count_runs):
    """Sooter d2 (bits) per run -> (median, 25th, 75th percentile, runs where the fit failed)."""
    v = []
    for x in count_runs:
        x = np.asarray(x, float)
        r = calc_d2_KLr_new(zscore(x), D2_ORDER) if x.std() > 0 else np.nan
        v.append(np.nan if r == 1000 else r)          # the lab code returns 1000 when the fit does not converge
    v = np.array(v); ok = v[np.isfinite(v)]
    q = np.percentile(ok, [50, 25, 75]) if len(ok) else [np.nan] * 3
    return float(q[0]), float(q[1]), float(q[2]), int(len(v) - len(ok))


# ------------------------------ loop helpers ------------------------------
def loop_counts(run, bin_ns=3.0, t0_ns=100.0):
    """Network (non-forced) loop spikes per bin, from t0_ns to the end of the run."""
    sp = np.concatenate([run["net_spikes"][n] for n in L.LOOP]) / L.NS
    return np.histogram(sp, np.arange(t0_ns, float(run["tmax"]) + 1e-9, bin_ns))[0]


def causal_m(kick_runs, t0_ns=100.0):
    """Fraction of loop spikes (after t0_ns) with at least one loop spike among their recorded causes."""
    n_sp = n_child = 0
    for r in kick_runs:
        for n in L.LOOP:
            for t, parents in zip(np.asarray(r["spikes"][n], float) / L.NS, r["parents"][n]):
                if t >= t0_ns:
                    n_sp += 1
                    n_child += any(int(q[0]) in L.LOOP for q in parents)
    return n_child / n_sp if n_sp else np.nan


# ------------------------------ kick metrics ------------------------------
def _entropy(x):
    p = np.bincount(x) / len(x); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mi(s, x, miller_madow=True):
    """Mutual information I(S; X) = H(X) - H(X | S), bits, from counts. miller_madow subtracts the standard analytic
    small-sample bias by adding (cells used - 1) / (2 N ln 2) to each entropy; without it, summing ~100 lags of plug-in MI
    from a few hundred kicks adds a few bits*ns of pure bias."""
    def H(v):
        h = _entropy(v)
        return h + (len(np.unique(v)) - 1) / (2 * len(v) * np.log(2)) if miller_madow else h   # plug-in H is biased low
    return H(x) - sum((s == v).mean() * H(x[s == v]) for v in np.unique(s))


def mi_over_lag(kick_runs, max_lag_ns=300.0, bin_ns=3.0):
    """I(kick size; loop spike count in [kick + lag, kick + lag + bin)) at each lag 0, 3, ... < max_lag_ns.
    Kicks of size 1-3 only (no sham); Miller-Madow bias correction (see mi). Returns (lags in ns, MI in bits)."""
    lags = np.arange(0.0, max_lag_ns, bin_ns); S, X = [], []
    for r in kick_runs:
        sp = np.sort(np.concatenate([r["net_spikes"][n] for n in L.LOOP])) / L.NS
        for t0, s in zip(r["pulse_times"] / L.NS, r["pulse_sizes"]):
            if s > 0:
                lo = t0 + lags; S.append(int(s)); X.append(np.searchsorted(sp, lo + bin_ns) - np.searchsorted(sp, lo))
    if not S:
        return lags, np.full(len(lags), np.nan)
    S, X = np.array(S), np.array(X)
    return lags, np.array([mi(S, X[:, j]) for j in range(len(lags))])


def integrated_mi(kick_runs, max_lag_ns=300.0, bin_ns=3.0):
    """Area under mi_over_lag: sum of MI over lags 0..max_lag times bin_ns (bits*ns)."""
    return float(np.sum(mi_over_lag(kick_runs, max_lag_ns, bin_ns)[1]) * bin_ns)


def lda_accuracy(kick_runs, max_lag_ns=300.0, win_ns=30.0, step_ns=15.0):
    """Which single node (t4, t5 or t6) was kicked, decoded from t4/t5/t6 spike counts in 30 ns windows every 15 ns
    after the kick. LDA, 5-fold stratified cross-validated accuracy; chance = 1/3."""
    starts = np.arange(0.0, max_lag_ns, step_ns); y, F = [], []
    for r in kick_runs:
        kicked = [np.round(np.asarray(r["kick_spike_times"][n], float) / L.NS, 1) for n in L.LOOP]
        sp = [np.sort(np.asarray(r["net_spikes"][n])) / L.NS for n in L.LOOP]
        for t0 in np.round(r["pulse_times"] / L.NS, 1):
            which = [np.any(np.abs(k - t0) < 1.0) for k in kicked]
            if sum(which) == 1:
                y.append(int(np.argmax(which)))
                F.append([np.searchsorted(s, t0 + a + win_ns) - np.searchsorted(s, t0 + a) for a in starts for s in sp])
    y, F = np.array(y), np.array(F, float)
    if len(y) == 0 or np.bincount(y, minlength=3).min() < 5:
        return np.nan
    F = F[:, F.std(0) > 0]
    if F.shape[1] == 0:
        return np.nan
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for clf in (LinearDiscriminantAnalysis(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")):
        try:      # plain LDA fails when a fold is almost silent; shrinkage LDA is the standard fix
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return float(cross_val_score(clf, F, y, cv=cv).mean())
        except (ValueError, np.linalg.LinAlgError):
            continue
    return np.nan


# ------------------------------ relaxation (Leandro) ------------------------------
# Basic version of hlab_analysis/relaxation_fit_single_csv.ipynb, as run on the loop by the old 3_run_relaxation.py:
# population rate in 3 ns bins (5 ns Gaussian smoothing), event = largest rate within 50 ns after each kick (size 1-3),
# keep events >= 3 SD above the run mean whose first 10 post-event bins are all non-zero, z-score each 201-bin snippet
# by its early baseline (own mean, SD pooled over events: the loop's baseline can be silent), average, fit bins 2-100.
RELAX = dict(bin_ns=3.0, smooth_ns=5.0, L=100, align_ns=50.0, threshold_sd=3.0, min_pos_post=10, fit_kmin=2, fit_kmax=100)


def relaxation_events(kick_runs, bin_ns=3.0, smooth_ns=5.0, L_bins=100, align_ns=50.0, threshold_sd=3.0, min_pos_post=10):
    snips = []
    for r in kick_runs:
        sp = np.concatenate([np.concatenate([r["net_spikes"][n], r["kick_spikes"][n]]) for n in L.LOOP]) / L.NS
        A = np.histogram(sp, np.arange(0.0, float(r["tmax"]) + 1e-9, bin_ns))[0] / (len(L.LOOP) * bin_ns * 1e-9)
        if smooth_ns:
            A = gaussian_filter1d(A.astype(float), smooth_ns / bin_ns)
        mu, sd = A.mean(), A.std(ddof=1)
        for t0, s in zip(r["pulse_times"] / L.NS, r["pulse_sizes"]):
            if s < 1:
                continue
            k0 = int(t0 // bin_ns); k = k0 + int(np.argmax(A[k0:k0 + int(align_ns / bin_ns) + 1]))
            if k - L_bins < 0 or k + L_bins >= len(A) or not sd > 0 or (A[k] - mu) / sd < threshold_sd:
                continue
            x = A[k - L_bins:k + L_bins + 1]
            if np.all(x[L_bins + 1:L_bins + 1 + min_pos_post] != 0):
                snips.append(x)
    if len(snips) < 20:                                   # Leandro's minimum
        return None
    V = np.array(snips); base = V[:, :L_bins // 2 + 1]     # y_m100 ... y_m50
    bmean = base.mean(1); pooled = float((base - bmean[:, None]).std(ddof=1))
    if not pooled > 0:
        return None
    Z = (V - bmean[:, None]) / pooled
    t = np.arange(-L_bins, L_bins + 1) * bin_ns; post = t >= 0
    return dict(t=t[post], mean=Z.mean(0)[post], sem=Z.std(0, ddof=1)[post] / np.sqrt(len(Z)), n_events=len(Z))


def fit_models(t, mean, sem, eps=1e-12):
    """Leandro's fit: PL, EXP and PLC fitted to log(mean) by weighted least squares, weights (mean/SEM)^2; BIC."""
    ok = np.isfinite(t) & np.isfinite(mean) & np.isfinite(sem) & (t > 0) & (mean > eps) & (sem > 0)
    t, mean, sem = t[ok], mean[ok], sem[ok]
    if len(t) < 10:
        return None
    y = np.log(mean); w = (mean / sem) ** 2; sw = np.sqrt(w)
    designs = {"PL": np.column_stack((np.ones_like(t), np.log(t))), "EXP": np.column_stack((np.ones_like(t), t)),
               "PLC": np.column_stack((np.ones_like(t), np.log(t), t))}
    out = dict(t=t)
    for m, X in designs.items():
        beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        rss = float(np.sum(w * (y - X @ beta) ** 2)); n, k = len(t), X.shape[1]
        out[m] = dict(bic=float(n * np.log(rss / n) + k * np.log(n)) if rss > 0 else np.nan, curve=np.exp(X @ beta),
                      alpha=-float(beta[1]) if m != "EXP" else np.nan, tau_ns=(-1 / float(beta[-1])) if m != "PL" and beta[-1] < 0 else np.nan)
    out["best"] = min(("PL", "EXP", "PLC"), key=lambda m: out[m]["bic"] if np.isfinite(out[m]["bic"]) else np.inf)
    return out


def relaxation(kick_runs):
    """Mean z-scored post-event trace and the three fits (None if fewer than 20 usable events)."""
    p = RELAX
    ev = relaxation_events(kick_runs, p["bin_ns"], p["smooth_ns"], p["L"], p["align_ns"], p["threshold_sd"], p["min_pos_post"])
    if ev is None:
        return None
    k = np.arange(len(ev["t"])); fit_m = (k >= p["fit_kmin"]) & (k <= p["fit_kmax"])
    ev["fit"] = fit_models(ev["t"][fit_m], ev["mean"][fit_m], ev["sem"][fit_m])
    return ev
