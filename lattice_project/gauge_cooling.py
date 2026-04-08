#!/usr/bin/env python3
"""Gauge-coupled cooling simulation on FCC N=8."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, os, time
from datetime import datetime

pi = np.pi
DT = 0.01
LAM = -pi**2
MU = 0.005 * pi**2 / 6.875
BETA_GAUGE = 861.0 / (4 * pi**2)

def log(msg): print(msg, flush=True)

log("=" * 65)
log("GAUGE-COUPLED COOLING SIMULATION")
log("=" * 65)
log(f"  lambda={LAM:.4f}, mu={MU:.6f}, beta_gauge={BETA_GAUGE:.4f}")
log(f"  dt={DT}")

os.makedirs("results", exist_ok=True)
os.makedirs("results/cooling_snapshots", exist_ok=True)

# ── BUILD FCC N=8 ──
log("\nBuilding FCC N=8...")
a = 1.0; basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
ix, iy, iz = np.mgrid[0:8, 0:8, 0:8]
o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
pos = np.vstack([o + b for b in basis])
nn = len(pos); box = 8.0
tree = cKDTree(pos, boxsize=box); nd = a / np.sqrt(2)
anb = tree.query_ball_point(pos, nd * 1.05)
nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
nb_sets = [set(nb) for nb in nbs]

# Links
link_list = []; link_idx = {}
for i in range(nn):
    for j in nbs[i]:
        if i < j:
            idx = len(link_list); link_list.append((i, j))
            link_idx[(i, j)] = idx; link_idx[(j, i)] = idx
Nl = len(link_list)

# Triangular plaquettes
tri_plaq = []; tri_set = set()
for i in range(nn):
    for j in nbs[i]:
        if j <= i: continue
        for k in (nb_sets[i] & nb_sets[j]):
            if k <= j: continue
            t = (i, j, k)
            if t not in tri_set: tri_set.add(t); tri_plaq.append(t)

plaq_links = []
for tri in tri_plaq:
    i, j, k = tri
    links = []
    for a_n, b_n in [(i,j),(j,k),(k,i)]:
        li = link_idx.get((a_n, b_n))
        if li is None: links = []; break
        sign = 1.0 if a_n < b_n else -1.0
        links.append((li, sign))
    if len(links) == 3: plaq_links.append(links)

link_plaq = [[] for _ in range(Nl)]
for pi_idx, pl in enumerate(plaq_links):
    for li, sign in pl: link_plaq[li].append((pi_idx, sign))

log(f"  {nn} nodes, {Nl} links, {len(plaq_links)} plaquettes")

# ── INITIALISE ──
rng = np.random.RandomState(42)
phi = np.full(nn, 0.5)           # matter field (real scalar)
phi_prev = phi.copy()             # for Verlet
theta = rng.uniform(-pi, pi, Nl)  # gauge links (hot start)
delta_mc = 0.05                   # MC step size

# Pre-compute distances for spatial correlation
centre_node = nn // 2
dx_all = pos - pos[centre_node]
dx_all -= box * np.round(dx_all / box)
r_all = np.sqrt(np.sum(dx_all**2, axis=1))

# Plain Laplacian for reference
L_plain = lil_matrix((nn, nn), dtype=np.float64)
for i in range(nn):
    L_plain[i, i] = -len(nbs[i])
    for j in nbs[i]: L_plain[i, j] = 1.0
L_plain = csr_matrix(L_plain)


def gauge_covariant_laplacian(phi_field, theta_field):
    """Compute D^2 phi using gauge links."""
    result = np.zeros(nn)
    for i in range(nn):
        s = -len(nbs[i]) * phi_field[i]
        for j in nbs[i]:
            li = link_idx.get((i, j))
            if li is None: continue
            sign = 1.0 if i < j else -1.0
            phase = sign * theta_field[li]
            s += np.cos(phase) * phi_field[j]  # real part of U_ij * phi_j
        result[i] = s
    return result


def matter_step(phi_curr, phi_p, theta_f, damping, dt):
    """One Verlet step for matter field with gauge-covariant Laplacian."""
    lap = gauge_covariant_laplacian(phi_curr, theta_f)
    phi_sq = phi_curr * phi_curr
    nl = LAM * phi_sq * phi_curr + MU * phi_sq * phi_sq * phi_curr
    acc = lap + nl
    phi_next = (2 * phi_curr - phi_p + dt*dt * acc - damping * dt * (phi_curr - phi_p)) / (1 + damping * dt)
    return phi_next


def gauge_sweep(theta_f, n_acc_total, n_tot_total):
    """One full Metropolis sweep of gauge links."""
    n_acc = 0; n_tot = 0
    for li in range(Nl):
        old_S = 0.0
        for pi_idx, sign in link_plaq[li]:
            flux = sum(s * theta_f[l] for l, s in plaq_links[pi_idx])
            old_S -= BETA_GAUGE * np.cos(flux)
        old_th = theta_f[li]
        theta_f[li] += rng.uniform(-delta_mc, delta_mc)
        theta_f[li] = (theta_f[li] + pi) % (2*pi) - pi
        new_S = 0.0
        for pi_idx, sign in link_plaq[li]:
            flux = sum(s * theta_f[l] for l, s in plaq_links[pi_idx])
            new_S -= BETA_GAUGE * np.cos(flux)
        if new_S - old_S < 0 or rng.random() < np.exp(-(new_S - old_S)):
            n_acc += 1
        else:
            theta_f[li] = old_th
        n_tot += 1
    return theta_f, n_acc, n_tot


def measure_plaquette(theta_f):
    s = sum(np.cos(sum(sg * theta_f[l] for l, sg in pl)) for pl in plaq_links)
    return s / len(plaq_links)


def take_snapshot(phi_f, theta_f, step_label):
    """Full snapshot analysis."""
    snap = {'step': step_label}

    # Basic stats
    amp = np.abs(phi_f)
    snap['avg_amp'] = float(np.mean(amp))
    snap['max_amp'] = float(np.max(amp))
    snap['std_amp'] = float(np.std(amp))

    # Amplitude histogram
    hist, bin_edges = np.histogram(amp, bins=50, range=(0, max(np.max(amp), 0.01)))
    snap['amp_histogram'] = {'counts': hist.tolist(),
                             'bin_edges': bin_edges.tolist()}

    # Spatial autocorrelation
    r_targets = [1.0, 2.0, 3.0, 5.0]
    corr = {}
    for r_t in r_targets:
        mask = (r_all > r_t - 0.2) & (r_all < r_t + 0.2)
        if np.sum(mask) > 0:
            corr[f"r={r_t:.0f}"] = float(np.mean(phi_f[centre_node] * phi_f[mask]))
        else:
            corr[f"r={r_t:.0f}"] = 0.0
    snap['correlation'] = corr

    # Gauge-covariant eigenvalues (smallest 10)
    L_cov = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L_cov[i, i] = -len(nbs[i])
        for j in nbs[i]:
            li = link_idx.get((i, j))
            if li is None: continue
            sign = 1.0 if i < j else -1.0
            phase = sign * theta_f[li]
            L_cov[i, j] = np.cos(phase)
    L_cov = csr_matrix(L_cov)
    evals = eigsh(-L_cov.astype(float), k=10, which='SM', return_eigenvectors=False)
    evals = np.sort(evals)
    snap['covariant_eigenvalues'] = evals.tolist()
    pos_ev = evals[evals > 0.01]
    snap['charged_masses'] = [float(np.sqrt(e)) for e in pos_ev[:5]]

    # Plaquette
    snap['avg_plaq'] = float(measure_plaquette(theta_f))

    # Save snapshot
    with open(f"results/cooling_snapshots/snap_{step_label}.json", "w") as f:
        json.dump(snap, f, indent=2)
    log(f"  Snapshot at {step_label}: avg_amp={snap['avg_amp']:.4f}, "
        f"masses={[f'{m:.4f}' for m in snap['charged_masses'][:3]]}")
    return snap


# ═══════════════════════════════════════════════════════════════════
# STEP 2: HOT EQUILIBRATION
# ═══════════════════════════════════════════════════════════════════
log(f"\n{'='*65}")
log("STEP 2: HOT EQUILIBRATION (20,000 steps, no damping)")
log("=" * 50)

snapshots = []
t0 = time.time()
n_acc_g = 0; n_tot_g = 0

for step in range(20000):
    phi_next = matter_step(phi, phi_prev, theta, 0.0, DT)
    phi_prev = phi; phi = phi_next

    # Stability check
    if step > 0 and step % 1000 == 0:
        mx = np.max(np.abs(phi))
        if np.isnan(mx) or mx > 100:
            log(f"  UNSTABLE at step {step}, max={mx}")
            break

    # Gauge sweep every 100 matter steps
    if step % 100 == 0:
        theta, na, nt = gauge_sweep(theta, n_acc_g, n_tot_g)
        n_acc_g += na; n_tot_g += nt
        if step > 0 and step % 500 == 0:
            ar = n_acc_g / max(n_tot_g, 1)
            if ar > 0.55: delta_mc *= 1.05
            elif ar < 0.45: delta_mc *= 0.95
            n_acc_g = 0; n_tot_g = 0

    if step % 5000 == 0:
        amp = np.abs(phi)
        plaq = measure_plaquette(theta)
        acc = n_acc_g / max(n_tot_g, 1) * 100
        e_node = float(np.mean(0.5 * ((phi - phi_prev)/DT)**2 + 0.5 * amp**2))
        log(f"  [step {step:>5}/20000 HOT] avg_amp={np.mean(amp):.4f} "
            f"max_amp={np.max(amp):.4f} E/node={e_node:.4f} "
            f"<plaq>={plaq:.4f} acc={acc:.0f}%")

log(f"  Hot phase complete: {time.time()-t0:.0f}s")

# Snapshot at start of cooling
snapshots.append(take_snapshot(phi, theta, "cool_start"))

# ═══════════════════════════════════════════════════════════════════
# STEP 3: COOLING PHASE
# ═══════════════════════════════════════════════════════════════════
log(f"\n{'='*65}")
log("STEP 3: COOLING PHASE (100,000 steps)")
log("=" * 50)

damping_phases = [
    (0, 25000, 0.0002, "A"),
    (25000, 50000, 0.002, "B"),
    (50000, 75000, 0.01, "C"),
    (75000, 100000, 0.05, "D"),
]

snapshot_steps = [10000, 25000, 50000, 75000, 100000]
n_acc_g = 0; n_tot_g = 0

for phase_start, phase_end, damping, phase_name in damping_phases:
    log(f"\n  Phase {phase_name}: steps {phase_start}-{phase_end}, damping={damping}")
    t_phase = time.time()

    for step in range(phase_start, phase_end):
        phi_next = matter_step(phi, phi_prev, theta, damping, DT)
        phi_prev = phi; phi = phi_next

        if step > 0 and step % 1000 == 0:
            mx = np.max(np.abs(phi))
            if np.isnan(mx) or mx > 100:
                log(f"  UNSTABLE at step {step}, max={mx}")
                break

        if step % 100 == 0:
            theta, na, nt = gauge_sweep(theta, n_acc_g, n_tot_g)
            n_acc_g += na; n_tot_g += nt
            if step % 500 == 0 and n_tot_g > 0:
                ar = n_acc_g / n_tot_g
                if ar > 0.55: delta_mc *= 1.02
                elif ar < 0.45: delta_mc *= 0.98
                n_acc_g = 0; n_tot_g = 0

        if step % 5000 == 0 and step > 0:
            amp = np.abs(phi)
            plaq = measure_plaquette(theta)
            n_loc = int(np.sum(amp > 10 * np.mean(amp)))
            log(f"  [step {step:>6}/100000 COOL phase={phase_name}] "
                f"avg_amp={np.mean(amp):.4f} max_amp={np.max(amp):.4f} "
                f"E/node={float(np.mean(0.5*((phi-phi_prev)/DT)**2)):.4f} "
                f"<plaq>={plaq:.4f} n_loc={n_loc}")

        if step + 1 in snapshot_steps:
            snapshots.append(take_snapshot(phi, theta, f"cool_{step+1}"))

    log(f"  Phase {phase_name} done: {time.time()-t_phase:.0f}s")

    # Save intermediate
    with open("results/gauge_cooling_simulation.json", "w") as f:
        json.dump({
            "metadata": {"date": datetime.now().isoformat(),
                         "phase_completed": phase_name},
            "snapshots": snapshots,
        }, f, indent=2)

# ═══════════════════════════════════════════════════════════════════
# STEP 5: FINAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════
log(f"\n{'='*65}")
log("STEP 5: FINAL STATE ANALYSIS")
log("=" * 50)

amp_final = np.abs(phi)
E_vac_ref = 1.7066

log(f"  Average amplitude: {np.mean(amp_final):.6f}")
log(f"  Max amplitude: {np.max(amp_final):.6f}")
log(f"  Nodes above 10x avg: {int(np.sum(amp_final > 10*np.mean(amp_final)))}")
log(f"  Final <plaq>: {measure_plaquette(theta):.6f}")

# Energy
v = (phi - phi_prev) / DT
KE = 0.5 * np.mean(v**2)
PE_h = -0.5 * np.mean(phi * L_plain.dot(phi))
phi_sq = phi**2
PE_nl = np.mean(LAM/4 * phi_sq**2 + MU/6 * phi_sq**3)
E_total = KE + PE_h + PE_nl
log(f"  E/node = {E_total:.6f} (vacuum ref: {E_vac_ref})")
log(f"    KE={KE:.6f}, PE_harm={PE_h:.6f}, PE_nl={PE_nl:.6f}")

# Mass spectrum from snapshots
log(f"\n  MASS SPECTRUM EVOLUTION:")
log(f"  {'Step':>12} {'m1':>8} {'m2':>8} {'m3':>8} {'avg_amp':>10}")
log(f"  {'-'*50}")
for snap in snapshots:
    masses = snap.get('charged_masses', [])
    m1 = f"{masses[0]:.4f}" if len(masses) > 0 else "---"
    m2 = f"{masses[1]:.4f}" if len(masses) > 1 else "---"
    m3 = f"{masses[2]:.4f}" if len(masses) > 2 else "---"
    log(f"  {snap['step']:>12} {m1:>8} {m2:>8} {m3:>8} {snap['avg_amp']:>10.4f}")

# Final save
with open("results/gauge_cooling_simulation.json", "w") as f:
    json.dump({
        "metadata": {"date": datetime.now().isoformat(),
                     "status": "complete",
                     "lambda": float(LAM), "mu": float(MU),
                     "beta_gauge": float(BETA_GAUGE)},
        "snapshots": snapshots,
        "final": {
            "avg_amp": float(np.mean(amp_final)),
            "max_amp": float(np.max(amp_final)),
            "E_per_node": float(E_total),
            "avg_plaq": float(measure_plaquette(theta)),
        },
    }, f, indent=2)
log("\nSaved to results/gauge_cooling_simulation.json")
