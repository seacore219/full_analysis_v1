"""
Activity, MR branching ratio, causal branching ratio and Sooter d2 against the swept parameter.
Works for any results/<name>/metrics.csv: the transponder loop (3_analysis/run_analysis.py) or the Kinouchi model
(5_kinouchi/analyze_kinouchi.py). From the repo root:  python3 4_plots/criticality_summary.py
Writes results/<name>/criticality_summary.png.
"""
import os, sys
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_helpers as P

# ------------------------------- SETTINGS -------------------------------
RESULTS = "sweep_ib1"     # results/<RESULTS>/metrics.csv
X = "auto"                # x-axis: "auto" = the first setting that varies (ib1, ib2, delays, temp, ...); or name one
# -------------------------------------------------------------------------

rows, _, folder = P.load(RESULTS)
x, by = P.axes_of(rows, X)
loop = "ib1" in rows[0]
fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
P.panel(ax[0], rows, x, by, "activity", "Activity", "spikes per µs per node" if loop else "spikes per neuron per step")
P.panel(ax[1], rows, x, by, "mr_m", "MR branching ratio m (exp fit)", "m per 3 ns bin" if loop else "m per step", hline=(1, "m = 1"))
P.panel(ax[2], rows, x, by, "causal_m", "Causal branching ratio", "spikes caused per spike", hline=(1, "m = 1"))
P.panel(ax[3], rows, x, by, "d2", "Sooter d2 (median over runs, band = IQR)", "d2 (bits)", band=("d2_q25", "d2_q75"))
if loop:
    ax[2].set_title("Causal branching ratio (kick runs)", loc="left", fontsize=10)
if "W_over_WC" in rows[0]:     # Kinouchi: mark the large-N critical point
    for a in ax:
        a.axvline(rows[0]["W"] / rows[0]["W_over_WC"], color="0.4", ls=":", lw=1)
handles, labels = ax[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
fig.suptitle(f"{RESULTS}: criticality metrics vs {P.LABELS.get(x, x)}", x=0.01, ha="left")
fig.tight_layout(); out = os.path.join(folder, "criticality_summary.png")
fig.savefig(out, dpi=150, bbox_inches="tight"); print("wrote", os.path.relpath(out, P.ROOT))
