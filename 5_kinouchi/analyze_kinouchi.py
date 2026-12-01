import csv, glob, os, sys
from multiprocessing import Pool
import numpy as np

# settings
DATA = "data/kinouchi"         # written by KinouchiLIF.py
NAME = "kinouchi"              # results/<NAME>/metrics.csv
BURN = 10                      # first steps of each run dropped (the network starts silent)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "3_analysis"))
import metrics as M


def analyze(path):
    d = np.load(path); n, rec = d["n"][:, BURN:], d["rec"][:, BURN:]; N = int(d["N"])
    row = dict(W=float(d["W"]), N=N, mu=float(d["mu"]), h_total=float(d["h_total"]), W_over_WC=float(d["W"]) / float(d["W_C"]),
               activity=n.mean() / N, causal_m=rec[:, 1:].sum() / max(n[:, :-1].sum(), 1), mr_m=M.mr_m(list(n)))
    row["d2"], row["d2_q25"], row["d2_q75"], row["d2_failed"] = M.d2(list(n))
    return row


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(ROOT, DATA, "counts_*.npz")))
    if not files:
        sys.exit(f"no files in {DATA}; run 5_kinouchi/KinouchiLIF.py first")
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        rows = sorted(p.map(analyze, files), key=lambda r: (r["N"], r["W"]))
    out = os.path.join(ROOT, "results", NAME); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} files -> results/{NAME}/metrics.csv. Plot: set RESULTS = \"{NAME}\" in 4_plots/criticality_summary.py")
