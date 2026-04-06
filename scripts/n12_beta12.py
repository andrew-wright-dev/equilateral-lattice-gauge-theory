#!/usr/bin/env python3
"""FCC N=12, beta=12 ONLY. The single most important number."""

import numpy as np
from scipy.spatial import cKDTree
import json, time, os
from datetime import datetime

N_TOTAL = 30000
N_THERM = 12000
BETA = 12

print(f"[{datetime.now().strftime('%H:%M:%S')}] FCC N=12, beta={BETA}, {N_TOTAL} sweeps", flush=True)
print(f"[{datetime.now().strftime('%H:%M:%S')}] Building FCC N=12...", flush=True)

# Build lattice
a = 1.0
basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
ix, iy, iz = np.mgrid[0:12, 0:12, 0:12]
o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
pos = np.vstack([o + b for b in basis])
nn = len(pos)
box = 12.0

tree = cKDTree(pos, boxsize=box)
nd = a / np.sqrt(2)
anb = tree.query_ball_point(pos, nd * 1.05)
nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
nb_sets = [set(nb) for nb in nbs]

# Links
link_list = []
link_idx = {}
for i in range(nn):
    for j in nbs[i]:
        if i < j:
            idx = len(link_list)
            link_list.append((i, j))
            link_idx[(i, j)] = idx
            link_idx[(j, i)] = idx
Nl = len(link_list)

# Triangular plaquettes
plaquettes = []
ps = set()
for i in range(nn):
    for j in nbs[i]:
        if j <= i: continue
        for k in (nb_sets[i] & nb_sets[j]):
            if k <= j: continue
            t = (i, j, k)
            if t not in ps:
                ps.add(t)
                plaquettes.append(t)

# Plaquette link data
plaq_links = []
for tri in plaquettes:
    i, j, k = tri
    links = []
    for a_n, b_n in [(i, j), (j, k), (k, i)]:
        li = link_idx.get((a_n, b_n))
        if li is None:
            links = []
            break
        sign = 1.0 if a_n < b_n else -1.0
        links.append((li, sign))
    if len(links) == 3:
        plaq_links.append(links)

N_plaq = len(plaq_links)

# For each link: which plaquettes contain it
link_plaq = [[] for _ in range(Nl)]
for pi, pl in enumerate(plaq_links):
    for li, sign in pl:
        link_plaq[li].append((pi, sign))

print(f"[{datetime.now().strftime('%H:%M:%S')}] {nn} nodes, {Nl} links, {N_plaq} plaquettes", flush=True)

# Initialise
rng = np.random.RandomState(42)
theta = rng.uniform(-np.pi, np.pi, Nl)
delta = 0.01  # START SMALL for high beta
n_acc = 0
n_tot = 0
measurements = []
t0 = time.time()

for sweep in range(N_TOTAL):
    # Sweep all links
    for li in range(Nl):
        # Action from plaquettes containing this link
        old_S = 0.0
        for pi, sign in link_plaq[li]:
            flux = sum(s * theta[l] for l, s in plaq_links[pi])
            old_S -= BETA * np.cos(flux)

        old_th = theta[li]
        theta[li] += rng.uniform(-delta, delta)
        theta[li] = (theta[li] + np.pi) % (2 * np.pi) - np.pi

        new_S = 0.0
        for pi, sign in link_plaq[li]:
            flux = sum(s * theta[l] for l, s in plaq_links[pi])
            new_S -= BETA * np.cos(flux)

        if new_S - old_S < 0 or rng.random() < np.exp(-(new_S - old_S)):
            n_acc += 1
        else:
            theta[li] = old_th
        n_tot += 1

    # Tune delta during thermalisation — every 200 sweeps
    if sweep < N_THERM and sweep > 0 and sweep % 200 == 0:
        ar = n_acc / n_tot
        if ar > 0.55:
            delta *= 1.1
        elif ar < 0.45:
            delta *= 0.9
        n_acc = 0
        n_tot = 0

    # Measure plaquette
    if sweep >= N_THERM:
        plaq_sum = 0.0
        for pl in plaq_links:
            flux = sum(s * theta[l] for l, s in pl)
            plaq_sum += np.cos(flux)
        avg_plaq = plaq_sum / N_plaq
        measurements.append(avg_plaq)

    # Progress every 500 sweeps
    if sweep % 500 == 0:
        # Quick plaquette sample (every 500 sweeps even during therm)
        sample_sum = 0.0
        for pl in plaq_links[:1000]:
            flux = sum(s * theta[l] for l, s in pl)
            sample_sum += np.cos(flux)
        sample_plaq = sample_sum / min(1000, N_plaq)

        ar = n_acc / n_tot if n_tot > 0 else 0
        elapsed = time.time() - t0
        print(f"[sweep {sweep:>5}/{N_TOTAL}] <plaq>={sample_plaq:.6f} "
              f"acc={ar*100:.1f}% delta={delta:.4f} ({elapsed/60:.1f}min)",
              flush=True)

    if sweep == N_THERM:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] "
              f"THERMALISATION COMPLETE, beginning measurement", flush=True)

# Final results
elapsed = time.time() - t0
meas = np.array(measurements)
avg = float(np.mean(meas))
std = float(np.std(meas))

# Jackknife error
n_blocks = 20
block_size = len(meas) // n_blocks
block_avgs = [float(np.mean(meas[i*block_size:(i+1)*block_size]))
              for i in range(n_blocks)]
jack_err = float(np.sqrt((n_blocks - 1) * np.var(block_avgs)))

# Thermalisation check
half = len(meas) // 2
avg_1st = float(np.mean(meas[:half]))
avg_2nd = float(np.mean(meas[half:]))

g2 = 2 * (1 - avg)
alpha = g2 / (4 * np.pi)
inv_alpha = 1 / alpha if alpha > 0 else float('inf')

# Error propagation: d(1/alpha) = 4*pi / g2^2 * d(g2) = 4*pi/(g2^2) * 2 * jack_err
g2_err = 2 * jack_err
inv_alpha_err = 4 * np.pi / (g2**2) * g2_err if g2 > 0 else 0

print(f"\n{'='*60}", flush=True)
print(f"FINAL RESULTS: FCC N=12, beta={BETA}", flush=True)
print(f"{'='*60}", flush=True)
print(f"  Sweeps: {N_TOTAL} ({N_THERM} therm + {N_TOTAL-N_THERM} meas)", flush=True)
print(f"  Measurements: {len(meas)}", flush=True)
print(f"  Time: {elapsed/60:.1f} min", flush=True)
print(f"  Final acceptance: {n_acc/n_tot*100:.1f}%", flush=True)
print(f"  Final delta: {delta:.4f}", flush=True)
print(f"", flush=True)
print(f"  <plaq>     = {avg:.8f} +/- {jack_err:.8f}", flush=True)
print(f"  g^2        = {g2:.8f} +/- {g2_err:.8f}", flush=True)
print(f"  1/alpha    = {inv_alpha:.4f} +/- {inv_alpha_err:.4f}", flush=True)
print(f"", flush=True)
print(f"  1st half:  <plaq> = {avg_1st:.8f}", flush=True)
print(f"  2nd half:  <plaq> = {avg_2nd:.8f}", flush=True)
print(f"  Difference: {abs(avg_1st-avg_2nd):.8f} ({abs(avg_1st-avg_2nd)/jack_err:.1f} sigma)", flush=True)
print(f"  Thermalised: {'YES' if abs(avg_1st-avg_2nd) < 3*jack_err else 'NO'}", flush=True)

# Save
os.makedirs('results', exist_ok=True)
output = {
    'metadata': {
        'date': datetime.now().isoformat(),
        'lattice': 'FCC', 'N': 12,
        'nodes': nn, 'links': Nl, 'plaquettes': N_plaq,
        'beta': BETA,
        'n_total': N_TOTAL, 'n_therm': N_THERM,
        'elapsed_minutes': round(elapsed / 60, 1),
    },
    'results': {
        'avg_plaq': avg, 'jackknife_err': jack_err,
        'avg_1st_half': avg_1st, 'avg_2nd_half': avg_2nd,
        'thermalised': bool(abs(avg_1st - avg_2nd) < 3 * jack_err),
        'g_sq': g2, 'g_sq_err': g2_err,
        'alpha': float(alpha),
        'one_over_alpha': inv_alpha,
        'one_over_alpha_err': inv_alpha_err,
        'acceptance': float(n_acc / n_tot),
        'delta': float(delta),
        'n_measurements': len(meas),
    },
}
with open('results/n12_beta12.json', 'w') as f:
    json.dump(output, f, indent=2)
print(f"\nSaved to results/n12_beta12.json", flush=True)
