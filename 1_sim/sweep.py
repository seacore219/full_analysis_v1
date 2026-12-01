"""
- Simulation-only sweep driver for the t4-t5-t6 loop: runs toy_example.py and saves the spike times,
total sim time, delay matrix, pulse times, kick sizes, and (kick runs only) the causal links between spikes.

- Writes manifest.json: a file saving the parameters of each run

Main Args:
  --save_currents: t and y (solver time points and state: i_nw, i_loop per node) are also saved.
  --ib1_values 12 12.5 ... : bias sweep: the same Ib1 on all three loop nodes, one setting per value (needs --splits;
                             with several splits, one setting per (split, Ib1) pair for a 2D sweep)
  --splits 0.5 0.6 ... :     sweeps splits instead of biases
  --samples N :              random bias samples for each transponder
  --no_kicks --splits ... :  no kicks, only switching noise to see spontaneous activity
"""
import argparse, json, os, subprocess, sys
from multiprocessing import get_context  # "fork": macOS defaults to "spawn", which re-runs this script in every worker
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--samples', type=int, default=32, help='random 6-bias settings; sample 0 is the SPICE ratio for all six')
p.add_argument('--splits', type=float, nargs='+', default=None, help='split sweep: one setting per value')
p.add_argument('--no_kicks', action='store_true', help='no kicks: noise-driven runs (needs --splits)')
p.add_argument('--ib1_values', type=float, nargs='+', default=None,
               help='bias sweep: Ib1 of all loop nodes (uA); with --splits, one setting per (split, Ib1) pair')
p.add_argument('--runs', type=int, default=4, help='independent runs (seeds 0..runs-1) per setting')
p.add_argument('--tmax', type=float, default=10000, help='ns per run')
p.add_argument('--period', type=float, default=200, help='ns between kicks')
p.add_argument('--loop', type=int, nargs='+', default=[5, 6, 7], help='rows of the loop nodes (t4, t5, t6)')
p.add_argument('--silence', type=int, nargs='+', default=[0, 1, 2, 3, 4], help='rows given Ib1 = 0 (i1, i2, t1, t2, t3)')
p.add_argument('--ib1_range', type=float, nargs=2, default=[0.79 * 0.8 * 14, 0.79 * 1.2 * 14])
p.add_argument('--ib2_range', type=float, nargs=2, default=[0.84 * 0.8 * 20, 19.9])
p.add_argument('--noise_range', type=float, nargs=2, default=[0.2, 0.8])
p.add_argument('--fixed', default=None, help='toy_example.py flags held fixed (defaults as in the original scripts)')
p.add_argument('--fixed_bias', type=float, nargs=3, default=[13, 19, 0.3], help='Ib1, Ib2 (all loop nodes) and sw_noise')
p.add_argument('--seed', type=int, default=0, help='seed for drawing the random bias samples')
p.add_argument('--loop_delays', type=float, nargs=3, default=None, help='t4-t5, t4-t6, t5-t6 delays in ns (default: all 5)')
p.add_argument('--kick_jitter', type=float, default=0.0, help='ns: kicked nodes fire at kick + uniform(0, jitter) (default 0: simultaneous)')
p.add_argument('--kick_burst', type=int, default=1, help='forced spikes per kicked node per kick (1 = single spike, as before)')
p.add_argument('--burst_dt', type=float, default=5.0, help='ns between forced spikes in a burst (>= 5: 3 ns refractory + 2 ns pulse)')
p.add_argument('--temp', type=float, default=0.0, help='global noise fraction f passed to toy_example.py --temp (0 = off)')
p.add_argument('--temp_terms', default=None, help='passed to toy_example.py --temp_terms (default: all terms)')
p.add_argument('--drive_rate', type=float, default=0.0, help='Poisson clicks per ns from each pulser (i1 -> t5, i2 -> t6); 0 = no drive')
p.add_argument('--save_currents', action='store_true', help='also save solver time points and currents (much larger files)')
p.add_argument('--out', required=True)
p.add_argument('--workers', type=int, default=os.cpu_count())
p.add_argument('--index', type=int, default=None,
               help='run only job number INDEX (0-based, ordered setting by setting, seed by seed); for cluster array jobs')
a = p.parse_args() ### holding only what args are passed
os.makedirs(a.out, exist_ok=True)
if (a.no_kicks or a.ib1_values) and not a.splits:
    p.error('--no_kicks and --ib1_values need --splits')
if a.fixed is None:  
    a.fixed = ('--Ib1init 12 --Ib2init 19 --I1sw 14 --I2sw 20 --noise_dt 3 --max_step 5e-3' if a.no_kicks else
               '--Ib1init 12 --Ib2init 19 --I1sw 14 --I2sw 20 --split 0.24 --noise_dt 3 --max_step 5e-3')
extra = (['--save_currents'] if a.save_currents else []) + (['--loop_delays', *map(str, a.loop_delays)] if a.loop_delays else []) + (['--kick_jitter', str(a.kick_jitter)] if a.kick_jitter and not a.no_kicks else [])
extra += ['--kick_burst', str(a.kick_burst), '--burst_dt', f'{a.burst_dt:g}'] if a.kick_burst > 1 and not a.no_kicks else []  # only when bursting, so older commands still match
extra += ['--temp', f'{a.temp:g}'] if a.temp > 0 else []  # only when used, so older commands still match
extra += ['--temp_terms', a.temp_terms] if a.temp_terms else []
extra += ['--rate', str(a.drive_rate)] if a.drive_rate > 0 else (['--pulse_period', '1e9'] if a.no_kicks else [])  # drive on, or (no-kick, no drive) Whit's two fixed clicks off

### bias values 
rng = np.random.default_rng(a.seed)
B = np.column_stack([rng.uniform(*a.ib1_range, (a.samples, 3)), rng.uniform(*a.ib2_range, (a.samples, 3)),
                     rng.uniform(*a.noise_range, a.samples)]) ### [Ib1_t4, Ib1_t5, Ib1_t6, Ib2_t4, Ib2_t5, Ib2_t6, sw_noise]
B[0] = [0.79 * 14] * 3 + [0.84 * 20] * 3 + [np.mean(a.noise_range)]  ### SPICE values
if a.splits:  ### one setting per split if splits are swept, or per (split, Ib1) pair for a 2D sweep
    SET = [(sp, v) for sp in a.splits for v in (a.ib1_values or [a.fixed_bias[0]])] ### [split, Ib1]
    a.samples = len(SET)
    B = np.array([[v] * 3 + [a.fixed_bias[1]] * 3 + [a.fixed_bias[2]] for sp, v in SET])

### File-name stem of split setting s: split0.5, or split0.5_ib1_13.25 in a bias sweep.
def tag(s):
    sp, v = SET[s]
    return f'split{sp:g}' + (f'_ib1_{v:g}' if a.ib1_values else '')

### File name and toy_example.py command for setting s, seed (verbatim from the two sweep scripts).
def job_cmd(s, seed):
    if a.no_kicks:  
        sp = SET[s][0]; ib1, ib2, noise = SET[s][1], a.fixed_bias[1], a.fixed_bias[2]
        f = f'{a.out}/{tag(s)}_seed{seed}.npz'
        nodes = [x for n in a.silence for x in ('--ib1', str(n), '0')]
        nodes += [x for n in a.loop for x in ('--ib1', str(n), str(ib1), '--ib2', str(n), str(ib2))]
        cmd = [sys.executable, 'toy_example.py', *a.fixed.split(), *nodes, '--sw_noise', str(noise), '--split', str(sp),
               '--tmax', str(a.tmax), '--seed', str(seed), '--save_spikes', f, '--no_plots', *extra]
    else:  
        f = f'{a.out}/{tag(s)}_seed{seed}.npz' if a.splits else f'{a.out}/sample{s}_seed{seed}.npz'
        nodes = [x for n in a.silence for x in ('--ib1', str(n), '0')]
        nodes += [x for k, n in enumerate(a.loop) for x in ('--ib1', str(n), f'{B[s, k]:.3f}', '--ib2', str(n), f'{B[s, 3 + k]:.3f}')]
        cmd = [sys.executable, 'toy_example.py', *a.fixed.split(), *nodes, '--kick_nodes', *map(str, a.loop),
               '--sw_noise', f'{B[s, 6]:.3f}', *(['--split', str(SET[s][0])] if a.splits else []), '--pulse_period', str(a.period),
               '--tmax', str(a.tmax), '--seed', str(seed), '--save_spikes', f, '--no_plots', '--record_parents', *extra]
    return f, cmd


def same_command(a, b):  # same rule as same_command in 3_analysis/load_data.py (copied, because only 1_sim/ goes to NRP)
    """True if two toy_example.py commands use the same settings, ignoring the script path and --save_spikes."""
    def norm(c):
        t = c.split()
        if t and t[0].endswith('.py'):
            t = t[1:]
        if '--save_spikes' in t:
            i = t.index('--save_spikes')
            del t[i:i + 2]
        return t
    return norm(a) == norm(b)


def done_already(f, cmd):
    """True if f exists, opens, and was made with the same settings (files without a stored command are trusted)."""
    if not os.path.exists(f):
        return False
    try:
        with np.load(f, allow_pickle=False) as d:
            stored = str(d['command']) if 'command' in d.files else None
    except Exception:  # unreadable, e.g. half-written by an older toy_example.py: redo it
        print(f'redoing unreadable {os.path.basename(f)}', flush=True)
        return False
    if stored is None or same_command(stored, ' '.join(cmd[1:])):
        return True
    print(f'redoing {os.path.basename(f)}: it was made with different settings', flush=True)
    return False


def simulate(job):  # skipped if a complete file with the same settings exists, so a sweep resumes and reuses old runs
    f, cmd = job_cmd(*job)
    if not done_already(f, cmd):
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return f


jobs = [(s, r) for s in range(a.samples) for r in range(a.runs)] ### makes job list for all (settings, seeds)
manifest = [] ### saves setting, seed values
for s, r in jobs:
    f, cmd = job_cmd(s, r)
    manifest.append(dict(file=os.path.basename(f), setting=s, seed=r, split=SET[s][0] if a.splits else None,
                         ib1_value=float(B[s, 0]),
                         ib1=B[s, :3].round(3).tolist(), ib2=B[s, 3:6].round(3).tolist(), sw_noise=round(float(B[s, 6]), 3),
                         kicks=not a.no_kicks, temp=a.temp, temp_terms=a.temp_terms or 'in,out,amp,delay', kick_burst=a.kick_burst, burst_dt=a.burst_dt, drive_rate=a.drive_rate, tmax_ns=a.tmax, command=' '.join(cmd[1:])))
import socket, uuid  ### unique temp name per pod to prevent same names for simultaneous runs
tmp = f'{a.out}/.manifest.{socket.gethostname()}.{uuid.uuid4().hex}.tmp'
json.dump(manifest, open(tmp, 'w'), indent=1)
os.replace(tmp, f'{a.out}/manifest.json')  
if a.index is not None:  ### one job per cluster task 
    if not 0 <= a.index < len(jobs):
        sys.exit(f'--index {a.index} out of range: this sweep has {len(jobs)} jobs (0..{len(jobs) - 1})')
    print(f'{a.index}/{len(jobs)} {os.path.basename(simulate(jobs[a.index]))}', flush=True)
    sys.exit(0)
with get_context('fork').Pool(a.workers) as pool:
    for i, f in enumerate(pool.imap_unordered(simulate, jobs), 1):
        print(f'{i}/{len(jobs)} {os.path.basename(f)}', flush=True)