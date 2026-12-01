"""
All metrics for one sweep of the transponder loop. Edit SETTINGS, then from the repo root:
    python3 3_analysis/run_analysis.py
Finds every manifest.json under the sweep folder(s), groups runs by setting (Ib1, Ib2, delays, global noise,
threshold noise) and writes results/<NAME>/:
    metrics.csv       one row per setting: the settings, then activity, MR m, causal m, d2, integrated MI, LDA accuracy,
                      relaxation best model
    relaxation.json   per setting: mean z-scored post-event trace and the PL / EXP / PLC fit curves
    mi_lag.json       per setting: MI between kick size and loop activity at each lag after the kick
Plots: 4_plots/criticality_summary.py and 4_plots/kick_summary.py.
"""
import csv, json, os, re, sys, time
from multiprocessing import Pool
import numpy as np

# ------------------------------- SETTINGS -------------------------------
SWEEPS = ["data/<NAME>"]     # folder(s) to analyze; every manifest.json below them is used (kicks/ and nokicks/)
NAME = None                     # results/<NAME>/; None = name of the first folder
BIN_NS = 3.0                    # bin for activity counts, MR and d2 (3 ns = refractory period)
T0_NS = 100.0                   # start of each run that is ignored
WORKERS = max(1, (os.cpu_count() or 2) - 1)
# -------------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "3_analysis"))
import load_data as L, metrics as M
COLS = ["ib1", "ib2", "delays", "temp", "sw_noise"]


def setting_of(m):
    d = re.search(r"--loop_delays ([\d.]+) ([\d.]+) ([\d.]+)", m["command"])
    delays = "/".join(f"{float(x):g}" for x in d.groups()) if d else "5/5/5"
    return (float(m["ib1_value"]), float(m["ib2"][0]), delays, float(m.get("temp", 0.0)), float(m["sw_noise"]))


def find_runs(folders):
    """{setting: {"kicks": [file paths], "nokicks": [file paths]}} from every manifest.json under the folders."""
    S = {}
    for top in folders:
        for dirpath, _, files in os.walk(os.path.join(ROOT, top), followlinks=True):   # join keeps absolute paths as they are
            if "manifest.json" in files:
                for m in L.load_manifest(dirpath):
                    S.setdefault(setting_of(m), {"kicks": [], "nokicks": []})["kicks" if m["kicks"] else "nokicks"].append(m["path"])
    return dict(sorted(S.items()))


def analyze(item):
    setting, paths = item; t = time.time()
    row = dict(zip(COLS, setting)) | dict(n_nokick_runs=len(paths["nokicks"]), n_kick_runs=len(paths["kicks"]))
    relax = milag = None
    if paths["nokicks"]:
        runs = [L.load_run(p) for p in paths["nokicks"]]
        counts = [M.loop_counts(r, BIN_NS, T0_NS) for r in runs]
        dur_us = sum(len(c) for c in counts) * BIN_NS * 1e-3
        row["activity"] = sum(c.sum() for c in counts) / dur_us / len(L.LOOP)          # network spikes per us per node
        row["mr_m"] = M.mr_m(counts)
        row["d2"], row["d2_q25"], row["d2_q75"], row["d2_failed"] = M.d2(counts)
    if paths["kicks"]:
        runs = [L.load_run(p) for p in paths["kicks"]]
        row["causal_m"] = M.causal_m(runs, T0_NS)
        lags, mis = M.mi_over_lag(runs)
        row["integrated_mi"] = float(np.nansum(mis) * (lags[1] - lags[0]))
        milag = dict(lag_ns=lags.tolist(), mi=[None if not np.isfinite(v) else float(v) for v in mis])
        row["lda_accuracy"] = M.lda_accuracy(runs)
        rx = M.relaxation(runs)
        if rx is not None:
            row["relax_events"] = rx["n_events"]
            if rx["fit"]:
                row["relax_best"] = rx["fit"]["best"]
                row |= {f"relax_bic_{m}": rx["fit"][m]["bic"] for m in ("PL", "EXP", "PLC")}
            relax = dict(t=rx["t"].tolist(), mean=rx["mean"].tolist(), sem=rx["sem"].tolist(), n_events=rx["n_events"],
                         fit=None if not rx["fit"] else dict(t=rx["fit"]["t"].tolist(), best=rx["fit"]["best"],
                                                            **{m: rx["fit"][m]["curve"].tolist() for m in ("PL", "EXP", "PLC")}))
    print(f"  {setting}: {time.time() - t:.0f} s", flush=True)
    return row, relax, milag


if __name__ == "__main__":
    S = find_runs(SWEEPS)
    if not S:
        sys.exit(f"no manifest.json found under {SWEEPS}")
    out = os.path.join(ROOT, "results", NAME or os.path.basename(os.path.normpath(SWEEPS[0]))); os.makedirs(out, exist_ok=True)
    print(f"{len(S)} settings -> {os.path.relpath(out, ROOT)}", flush=True)
    with Pool(min(WORKERS, len(S))) as p:
        res = p.map(analyze, list(S.items()))
    keys = list(dict.fromkeys(k for r, _, _ in res for k in r))
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(r for r, _, _ in res)
    json.dump({json.dumps([r[c] for c in COLS]): rx for r, rx, _ in res if rx}, open(os.path.join(out, "relaxation.json"), "w"))
    json.dump({json.dumps([r[c] for c in COLS]): ml for r, _, ml in res if ml}, open(os.path.join(out, "mi_lag.json"), "w"))
    print(f"wrote {os.path.relpath(out, ROOT)}/metrics.csv, relaxation.json and mi_lag.json")
