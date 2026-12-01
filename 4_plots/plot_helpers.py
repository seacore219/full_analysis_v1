"""Shared by the plot scripts: read results/<name>/metrics.csv, pick the x-axis (the swept parameter), draw one panel."""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# setting columns, in the order the x-axis is chosen from when X = "auto"; the rest that vary become separate lines
SETTINGS = ["ib1", "ib2", "delays", "temp", "sw_noise", "W", "N", "mu", "h_total"]
LABELS = {"ib1": "Ib1 (µA)", "ib2": "Ib2 (µA)", "delays": "loop delays t4-t5/t4-t6/t5-t6 (ns)", "temp": "global noise f",
          "sw_noise": "input-threshold noise (µA)", "W": "coupling W", "N": "neurons N", "mu": "leak μ", "h_total": "drive per step"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load(name):
    folder = os.path.join(ROOT, "results", name)
    with open(os.path.join(folder, "metrics.csv")) as f:
        rows = [{k: num(v) if v != "" else np.nan for k, v in r.items()} for r in csv.DictReader(f)]
    return rows, load_json(folder, "relaxation.json"), folder


def load_json(folder, name):
    """{setting tuple: data} from relaxation.json or mi_lag.json ({} if the file is missing)."""
    f = os.path.join(folder, name)
    return {tuple(num(v) for v in json.loads(k)): v for k, v in json.load(open(f)).items()} if os.path.exists(f) else {}


def axes_of(rows, X="auto"):
    """x column and the other setting columns that vary (one line per combination of those)."""
    varying = [c for c in SETTINGS if c in rows[0] and len({str(r[c]) for r in rows}) > 1]
    x = varying[0] if X == "auto" and varying else (X if X != "auto" else SETTINGS[0])
    return x, [c for c in varying if c != x]


def groups(rows, x, by):
    """[(label, rows sorted by x)], one per combination of the 'by' columns."""
    G = {}
    for r in rows:
        G.setdefault(tuple(r[c] for c in by), []).append(r)
    key = lambda r: sum(map(float, r[x].split("/"))) if isinstance(r[x], str) else r[x]
    return [(", ".join(f"{c} = {v:g}" if isinstance(v, float) else f"{c} = {v}" for c, v in zip(by, k)), sorted(G[k], key=key))
            for k in sorted(G, key=lambda k: [(0, v, "") if isinstance(v, float) else (1, 0, str(v)) for v in k])]


def xvalues(rows_sorted, x, ticks):
    """numeric x; categorical settings (delays) go at integer positions recorded in 'ticks'."""
    out = []
    for r in rows_sorted:
        v = r[x]
        if isinstance(v, str):
            ticks.setdefault(v, len(ticks)); v = ticks[v]
        out.append(v)
    return np.array(out, float)


def colors(n):
    return [plt.cm.viridis(v) for v in (np.linspace(0.1, 0.85, n) if n > 1 else [0.35])]


def panel(ax, rows, x, by, y, title, ylabel, band=None, hline=None):
    """One metric against x, one line per group; optional (low, high) columns for a shaded band and a reference line."""
    ticks = {}
    G = groups(rows, x, by)
    for (lab, rs), c in zip(G, colors(len(G))):
        xv, yv = xvalues(rs, x, ticks), np.array([r.get(y, np.nan) for r in rs], float)
        ax.plot(xv, yv, "o-", ms=4, lw=1.5, color=c, label=lab or None)
        if band:
            ax.fill_between(xv, [r.get(band[0], np.nan) for r in rs], [r.get(band[1], np.nan) for r in rs], color=c, alpha=0.15, lw=0)
    if hline is not None:
        ax.axhline(hline[0], color="0.5", ls="--", lw=1, label=hline[1])
    if ticks:
        ax.set_xticks(list(ticks.values()), list(ticks), rotation=30)
    ax.set_title(title, loc="left", fontsize=10); ax.set_xlabel(LABELS.get(x, x)); ax.set_ylabel(ylabel)
