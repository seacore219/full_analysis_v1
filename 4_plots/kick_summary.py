"""
Kick responses against the swept parameter: relaxation curves (Leandro's event-aligned mean, best of PL/EXP/PLC dashed),
mutual information over time after the kick (one curve per value), integrated MI, and which-node LDA decoding. Reads results/<name>/ from 3_analysis/run_analysis.py.
From the repo root:  python3 4_plots/kick_summary.py      Writes results/<name>/kick_summary.png.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_helpers as P

# ------------------------------- SETTINGS -------------------------------
RESULTS = "sweep_ib1"     # results/<RESULTS>/
X = "auto"                # x-axis: "auto" = the first setting that varies; or name one (ib1, ib2, delays, temp)
CURVES = "ends_best"      # curve panels (relaxation, MI vs time): "all" values, or "ends_best" = lowest, best and highest
BEST_BY = "d2"            # "best" = lowest value of this metrics.csv column (e.g. "d2"); or highest of "integrated_mi" etc.
BEST_IS_MIN = True
# -------------------------------------------------------------------------

rows, relax, folder = P.load(RESULTS)
x, by = P.axes_of(rows, X)
milag = P.load_json(folder, "mi_lag.json")
fig, ax = plt.subplots(1, 4, figsize=(21, 4.6), gridspec_kw=dict(width_ratios=[1.3, 1.2, 1, 1]))

# relaxation: one curve per setting, colored by the swept value
key = lambda r: tuple(r[c] for c in ["ib1", "ib2", "delays", "temp", "sw_noise"])
xkey = lambda r: sum(map(float, r[x].split("/"))) if isinstance(r[x], str) else r[x]


def pick(rs):
    """rows whose curves are drawn: all, or the lowest, best (by BEST_BY) and highest swept value."""
    rs = sorted(rs, key=xkey)
    if CURVES == "all" or len(rs) <= 3:
        return rs
    ok = [r for r in rows if np.isfinite(r.get(BEST_BY, np.nan))]
    best = (min if BEST_IS_MIN else max)(ok, key=lambda r: r[BEST_BY]) if ok else None
    keep = [rs[0], rs[-1]] + ([best] if best is not None and best in rs else [])
    return sorted({id(r): r for r in keep}.values(), key=xkey)


def tag(r):
    lab = f"{x} = {r[x]:g}" if isinstance(r[x], float) else f"{x} = {r[x]}"
    return lab + (f" (best {BEST_BY})" if CURVES != "all" and np.isfinite(r.get(BEST_BY, np.nan)) and r[BEST_BY] ==
                  (min if BEST_IS_MIN else max)(v[BEST_BY] for v in rows if np.isfinite(v.get(BEST_BY, np.nan))) else "")


have = [r for r in rows if key(r) in relax]
order = pick(have)
for r, c in zip(order, P.colors(len(order))):
    d = relax[key(r)]; t, m = np.array(d["t"]), np.array(d["mean"]); ok = (t > 0) & (m > 0)
    ax[0].plot(t[ok], m[ok], "o", ms=2.5, color=c, alpha=0.8, label=f"{tag(r)}: {d['n_events']} events, fit {d['fit']['best'] if d['fit'] else '-'}")
    if d["fit"]:
        ax[0].plot(d["fit"]["t"], d["fit"][d["fit"]["best"]], "--", lw=1.2, color=c)
ax[0].set(xscale="log", yscale="log", xlabel="ns after event peak", ylabel="mean z-scored rate")
ax[0].set_title("Relaxation after kicks (dashed = best fit by BIC)", loc="left", fontsize=10)
ax[0].legend(frameon=False, fontsize=7)
if len(have) < len(rows):
    ax[0].text(0.02, 0.02, f"{len(rows) - len(have)} setting(s) with < 20 usable events have no curve", transform=ax[0].transAxes, fontsize=8, color="0.4")

# MI over time after the kick: one curve per setting, same colors as the relaxation panel
order_mi = pick([r for r in rows if key(r) in milag])
for r, c in zip(order_mi, P.colors(len(order_mi))):
    d = milag[key(r)]
    ax[1].plot(d["lag_ns"], [np.nan if v is None else v for v in d["mi"]], lw=1.2, color=c, label=tag(r))
ax[1].set(xlabel="ns after kick", ylabel="MI (bits)"); ax[1].set_title("MI (kick size; loop spikes in 3 ns bin) vs time", loc="left", fontsize=10)
ax[1].legend(frameon=False, fontsize=7)

P.panel(ax[2], rows, x, by, "integrated_mi", "Integrated MI (kick size; loop activity), 0-300 ns", "bits × ns")
P.panel(ax[3], rows, x, by, "lda_accuracy", "Which-node decoding (LDA, 5-fold CV)", "accuracy", hline=(1 / 3, "chance (1/3)"))
ax[3].set_ylim(0, 1); ax[3].legend(frameon=False, fontsize=8)
fig.suptitle(f"{RESULTS}: kick responses vs {P.LABELS.get(x, x)}", x=0.01, ha="left")
fig.tight_layout(); out = os.path.join(folder, "kick_summary.png")
fig.savefig(out, dpi=150, bbox_inches="tight"); print("wrote", os.path.relpath(out, P.ROOT))
