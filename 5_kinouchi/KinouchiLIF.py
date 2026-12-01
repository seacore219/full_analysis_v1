import os, time
import numpy as np

# settings
MU = 0.0                   # leak: 0 = memoryless (exact W_C); > 0 = leaky integration (per-neuron simulation, slower)
GAMMA = 1.0                # neuronal gain
N_LIST = [3, 5, 10, 25, 50, 100, 1000]                   # network sizes
W_REL = np.round(np.arange(0.8, 3.0001, 0.05), 3)        # couplings as multiples of W_C (small N peak well above W_C)
H_TOTAL = 0.03             # expected spontaneous spikes per step in the whole network: h = H_TOTAL / N, so total drive is
                           # the same at every N (with a fixed h per neuron, small networks barely fire)
RUNS, STEPS = 10, 2_000    # like the loop: 10 no-kick runs of ~2,000 generations (22 us / ~11 ns per loop trip)
SEED = 1
OUT = "data/kinouchi"

W_C = (1 - MU) / GAMMA


def simulate_binomial(N, W, h, steps, rng):
    """MU = 0: only the number of neurons firing matters."""
    n = np.zeros(steps, np.int64); rec = np.zeros(steps, np.int64); cur = 0
    for t in range(1, steps):
        p_rec = min(1.0, GAMMA * W * cur / (N - 1)); p = 1 - (1 - h) * (1 - p_rec)
        cur = rng.binomial(N - cur, p); n[t] = cur                        # neurons that just fired can't fire
        rec[t] = rng.binomial(cur, min(1.0, p_rec / p)) if cur else 0     # of those, how many the network caused
    return n, rec


def simulate_neurons(N, W, h, steps, rng):
    """MU > 0: every neuron keeps its own potential."""
    w = W / (N - 1); V = np.zeros(N); X = np.zeros(N, bool)
    n = np.zeros(steps, np.int64); rec = np.zeros(steps, np.int64)
    for t in range(1, steps):
        V = np.where(X, 0.0, MU * V + w * int(X.sum()))
        p_rec = np.minimum(1.0, GAMMA * V); p = 1 - (1 - h) * (1 - p_rec)
        u = rng.random(N); X = ~X & (u < p)                               # fires if u < p; network-caused if u < p_rec
        n[t] = X.sum(); rec[t] = (X & (u < p_rec)).sum()
    return n, rec


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = os.path.join(root, OUT)
    os.makedirs(out, exist_ok=True); t_all = time.time()
    for N in N_LIST:
        h = H_TOTAL / N; t0 = time.time()
        for wr in W_REL:
            W = float(np.round(wr * W_C, 6)); n = np.zeros((RUNS, STEPS), np.int64); rec = np.zeros_like(n)
            for r in range(RUNS):
                rng = np.random.default_rng([SEED, N, int(round(W * 1e6)), r])
                n[r], rec[r] = (simulate_binomial if MU == 0 else simulate_neurons)(N, W, h, STEPS, rng)
            np.savez_compressed(os.path.join(out, f"counts_N{N}_W{W:g}.npz"), n=n, rec=rec, N=N, W=W, W_C=W_C, mu=MU,
                                gamma=GAMMA, h=h, h_total=H_TOTAL)
        print(f"N = {N}: {len(W_REL)} couplings ({time.time() - t0:.0f} s)", flush=True)
    print(f"done in {time.time() - t_all:.0f} s -> {OUT}/")
