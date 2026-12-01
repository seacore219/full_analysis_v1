"""
Make a sweep of ONE control parameter (Ib1, Ib2, loop delays or global noise) with everything else fixed.
Edit SETTINGS, then from the repo root:
    python3 2_nrp/make_sweep.py            # writes 2_nrp/jobs/<NAME>.yaml for the NRP (then ./2_nrp/launch.sh 2_nrp/jobs/<NAME>.yaml)
    python3 2_nrp/make_sweep.py local      # runs the same sweep on this computer instead (writes data/<NAME>/)
Each value gets its own folder <NAME>/<param>_<value>/ with kicks/ (kick runs) and nokicks/ (no-kick runs);
3_analysis/run_analysis.py reads that folder layout.
"""
import os, subprocess, sys

# ------------------------------- SETTINGS -------------------------------
NAME = "sweep_ib1"                    # folder name: /data/<NAME> on the NRP disk, data/<NAME> locally
PARAM = "ib1"                         # the swept parameter: "ib1", "ib2", "delays" or "temp"
VALUES = [12.0, 12.2, 12.4, 12.6, 12.8, 13.0]   # its values (uA for ib1/ib2; (d45, d46, d56) in ns for delays; f for temp)

IB1 = 12.4                            # fixed values of the parameters NOT being swept
IB2 = 19.0
DELAYS = (5, 6, 7)                    # loop delays t4-t5, t4-t6, t5-t6 (ns)
TEMP = 0.003                          # global noise fraction f (input + output thresholds, amplitudes, delays); 0 = off
SW_NOISE = 0.5                        # input-threshold noise SD (uA), used when TEMP = 0
SPLIT, DRIVE = 0.7, 0.0005            # input split and pulser drive (clicks per ns)

KICK_RUNS, KICK_US = 20, 15.0         # kick runs per value, length of each (us); one kick every PERIOD_NS
NOKICK_RUNS, NOKICK_US = 10, 22.1     # no-kick runs per value, length of each (us)
PERIOD_NS = 700
MAX_PODS = 1000                       # NRP pods at once
MIN_PER_US = 11.0                     # NRP wall-clock minutes per simulated us per pod (median of the v8 runs)
# -------------------------------------------------------------------------


def label(v):
    return f"{PARAM}_" + ("_".join(f"{d:g}" for d in v) if PARAM == "delays" else f"{v:g}")      # e.g. ib1_12.4, delays_5_6_7


def args_for(v):
    """sweep.py arguments for one value of the swept parameter (everything except kicks / run length / output)."""
    ib1, ib2, delays, temp = IB1, IB2, DELAYS, TEMP
    if PARAM == "ib1": ib1 = v
    elif PARAM == "ib2": ib2 = v
    elif PARAM == "delays": delays = v
    elif PARAM == "temp": temp = v
    else: sys.exit(f"PARAM must be ib1, ib2, delays or temp, not {PARAM!r}")
    a = (f"--splits {SPLIT:g} --drive_rate {DRIVE:g} --ib1_values {ib1:g} --fixed_bias {ib1:g} {ib2:g} {SW_NOISE:g} "
         f"--loop_delays {' '.join(f'{d:g}' for d in delays)}")
    return a + (f" --temp {temp:g}" if temp > 0 else "")


def runs():
    """(job name, number of runs, us per run, sweep.py arguments, output folder relative to the data root)"""
    out = []
    for v in VALUES:
        lab, base = label(v), args_for(v)
        tag = f"{NAME}-{lab}".replace("_", "-").replace(".", "p").lower()
        out.append((f"{tag}-k", KICK_RUNS, KICK_US, f"{base} --period {PERIOD_NS:g} --tmax {KICK_US * 1000:g} --runs {KICK_RUNS}", f"{NAME}/{lab}/kicks"))
        out.append((f"{tag}-nk", NOKICK_RUNS, NOKICK_US, f"{base} --no_kicks --tmax {NOKICK_US * 1000:g} --runs {NOKICK_RUNS}", f"{NAME}/{lab}/nokicks"))
    return out


JOB = """---
apiVersion: batch/v1
kind: Job
metadata:
  name: {name}
  namespace: anl-spcnc
spec:
  completionMode: Indexed
  completions: {n}
  parallelism: {par}
  backoffLimit: 60
  template:
    spec:
      restartPolicy: Never
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
              - matchExpressions:
                  - {{key: feature.node.kubernetes.io/pci-10de.present, operator: NotIn, values: ["true"]}}
      containers:
        - name: sim
          image: python:3.12-slim
          command: ["sh", "-c"]
          args:
            - >-
              pip install --quiet --no-cache-dir numpy scipy matplotlib &&
              cd /data/code/sim &&
              python sweep.py {args} --workers 1 --index $JOB_COMPLETION_INDEX --out /data/{folder}
          env:
            - {{name: OMP_NUM_THREADS, value: "1"}}
            - {{name: MPLBACKEND, value: Agg}}
            - {{name: PYTHONUNBUFFERED, value: "1"}}
          resources:
            requests: {{cpu: "1", memory: 750Mi}}
            limits: {{cpu: "1", memory: 750Mi}}
          volumeMounts:
            - {{name: data, mountPath: /data}}
      volumes:
        - name: data
          persistentVolumeClaim: {{claimName: loop-data}}
"""

if __name__ == "__main__":
    R = runs()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) > 1 and sys.argv[1] == "local":
        for name, n, us, args, folder in R:
            cmd = f"{sys.executable} sweep.py {args} --out {root}/data/{folder}"      # sweep.py runs toy_example.py from 1_sim/
            print(">>", cmd, flush=True); subprocess.run(cmd.split(), check=True, cwd=os.path.join(root, "1_sim"))
        sys.exit()
    work = sum(n * us for _, n, us, _, _ in R); total = sum(n for _, n, _, _, _ in R)
    docs = [f"# {NAME}: {PARAM} = {VALUES}; {total} pods"]
    for name, n, us, args, folder in R:
        par = n if total <= MAX_PODS else max(1, min(n, round(MAX_PODS * n * us / work)))
        docs.append(JOB.format(name=name, n=n, par=par, args=args, folder=folder))
        print(f"  {name:36s} {n:4d} pods x {us:g} us, {par} at once, ~{-(-n // par) * us * MIN_PER_US / 60:.1f} h")
    os.makedirs(os.path.join(root, "2_nrp", "jobs"), exist_ok=True)
    out = os.path.join(root, "2_nrp", "jobs", f"{NAME}.yaml")
    open(out, "w").write("\n".join(docs))
    print(f"wrote {os.path.relpath(out, root)}: {total} pods. Next: ./2_nrp/launch.sh 2_nrp/jobs/{NAME}.yaml, then ./2_nrp/fetch.sh {NAME}")
