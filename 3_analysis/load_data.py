"""
-Loads toy_example.py output (.npz from --save_spikes) and group runs by setting.
-Forced kick spikes are the stimulus, not the network's response, so load_run() separates them
("kick_spikes") from the spikes the network produced itself ("net_spikes"); forced spikes will be flagged 
as such in future sims, but this wasn't integrated into the code until after I generated last week's results.
"""
import json
import os
import numpy as np

LOOP = [5, 6, 7]   # t4, t5, t6
NS = 1e-9
KICK_TOL = 2e-11   # older files only: forced spikes sit <= 0.01 ns from their kick; a kick ignores refractoriness, so a network spike can fall ~0.04 ns before it (13-13.5 uA)


def load_run(path): ### creates dictionary for each ib1 value, each seed
    d = np.load(path, allow_pickle=True)
    run = {k: d[k] for k in d.files}
    run["path"] = path
    run["spikes"] = [np.asarray(s, float) for s in run["spikes"]]
    run["pulse_times"] = np.asarray(run.get("pulse_times", []), float)
    run["pulse_sizes"] = np.asarray(run.get("pulse_sizes", []), int)
    pt, kst = run["pulse_times"], run.get("kick_spike_times")
    flags = run.get("forced")  # forced/network flag per spike, saved by newer toy_example.py
    run["net_spikes"], run["kick_spikes"] = [], []
    for i, s in enumerate(run["spikes"]): 
        if flags is not None:
            is_kick = np.asarray(flags[i], bool)
        else:  ### older files: match to the recorded forced-spike times
            ref = np.asarray(kst[i], float) if kst is not None else pt 
            if len(s) and len(ref):
                is_kick = np.min(np.abs(s[:, None] - ref[None, :]), axis=1) < KICK_TOL ### finds closest reference time within kick_tol range of time
            else:
                is_kick = np.zeros(len(s), bool)
        run["net_spikes"].append(s[~is_kick])
        run["kick_spikes"].append(s[is_kick])
    return run


def same_command(a, b):
    """True if two toy_example.py commands use the same settings, ignoring the script path and --save_spikes
    (so files stay valid after the folder is moved or fetched from NRP)."""
    def norm(c):
        t = c.split()
        if t and t[0].endswith(".py"):
            t = t[1:]
        if "--save_spikes" in t:
            i = t.index("--save_spikes")
            del t[i:i + 2]
        return t
    return norm(a) == norm(b)


def load_manifest(folder): 
    """manifest.json written by 1_sim/sweep.py -> list of dicts, each with "path" = folder + file name (existing files only).
    Also a safeguard: stops with an error if a file can't be opened or was made with different settings than the manifest says."""
    with open(os.path.join(folder, "manifest.json")) as f:
        man = json.load(f)
    keep, bad = [], []
    for m in man:
        m["path"] = os.path.join(folder, m["file"])
        if not os.path.exists(m["path"]):
            continue
        try:
            with np.load(m["path"], allow_pickle=False) as d:
                cmd = str(d["command"]) if "command" in d.files else ""
        except Exception as e:
            bad.append(f"{m['file']}: unreadable ({type(e).__name__})")
            continue
        if cmd and not same_command(cmd, m["command"]):
            bad.append(f"{m['file']}: made with different settings than manifest.json")
            continue
        keep.append(m)
    if bad:
        raise RuntimeError(f"{len(bad)} file(s) in {folder} don't match manifest.json; rerun 1_sim/sweep.py with the "
                           "same settings and it redoes them:\n  " + "\n  ".join(bad[:10]))
    return keep


def group_by_setting(manifest, key=("split", "ib1_value")):
    """pools all seeds from one setting (split, Ib1)"""
    if any(m.get(k) is None for m in manifest for k in key):
        raise ValueError(f"some runs have no {key} (random --samples runs?); group them with key=('setting',)")
    groups = {}
    for m in manifest:
        groups.setdefault(tuple(m[k] for k in key), []).append(m)
    return dict(sorted(groups.items()))


def kicks_on_ongoing_activity(run, pre_ns=30.0, nodes=LOOP):
    """For old batches, making sure forced spikes are not counted as spontaneous activity"""
    net = np.sort(np.concatenate([run["net_spikes"][n] for n in nodes]))
    pre = pre_ns * NS
    return np.array([np.any((net >= k - pre) & (net < k - KICK_TOL)) for k in run["pulse_times"]])