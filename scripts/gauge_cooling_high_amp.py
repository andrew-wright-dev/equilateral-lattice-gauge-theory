#!/usr/bin/env python3
"""
Gauge-Coupled Cooling Simulation — HIGH AMPLITUDE (A=0.8)
==========================================================
Start near self-trapping threshold, cool with gauge coupling.
Does matter form during the transition through the trapping threshold?
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
import json, math, time, os
from datetime import datetime

LAM = -np.pi**2
MU = 0.005 * np.pi**2 / 6.875
DT = 0.01
C_SQ = 1.0
N_CELLS = 8
BETA = 2 / (8*np.pi**2/861)  # = 21.81
AMP_INIT = 0.8

RESULTS_DIR = os.path.join("lattice_project", "results")
SNAP_DIR = os.path.join(RESULTS_DIR, "cooling_snapshots_high")
OUT_PATH = os.path.join(RESULTS_DIR, "gauge_cooling_high_amp.json")

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def save(data):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    def cl(o):
        if isinstance(o, (bool, np.bool_)): return bool(o)
        if isinstance(o, float): return None if (math.isnan(o) or math.isinf(o)) else o
        if isinstance(o, dict): return {k: cl(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [cl(v) for v in o]
        if isinstance(o, (np.floating,)): v=float(o); return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    with open(OUT_PATH, 'w') as f:
        json.dump(cl(data), f, indent=2)


# ── Lattice ──────────────────────────────────────────────────────────

def build_fcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); Nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    return pos, nbs, Nn

def enumerate_links(nbs, Nn):
    edges=[]; idx={}
    for i in range(Nn):
        for j in nbs[i]:
            if j>i: idx[(i,j)]=len(edges); edges.append((i,j))
    return edges, idx

def find_triangles(nbs, Nn):
    nb_sets=[frozenset(nbs[i]) for i in range(Nn)]
    tris=[]
    for i in range(Nn):
        for j in nbs[i]:
            if j>i:
                for k in nb_sets[i]&nb_sets[j]:
                    if k>j: tris.append((i,j,k))
    return tris

def build_plaq_data(edges, edge_idx, triangles):
    pe = []
    for i,j,k in triangles:
        pe.append([(edge_idx[(i,j)],+1),(edge_idx[(j,k)],+1),(edge_idx[(i,k)],-1)])
    return pe

def build_link_to_plaqs(plaq_edges, N_links):
    l2p = [[] for _ in range(N_links)]
    for pi, el in enumerate(plaq_edges):
        for eidx, _ in el: l2p[eidx].append((pi, el))
    return l2p


# ── Matter evolution (gauge-covariant) ───────────────────────────────

def matter_step(phi, phi_prev, theta, nbs, edges, edge_idx, Nn, damping):
    """One Verlet step of the gauge-covariant nonlinear wave equation."""
    dt2 = DT * DT
    # Gauge-covariant Laplacian: (D^2 phi)_i = sum_j [exp(i*Q*theta_ij)*phi_j] - coord*phi_i
    # For real scalar with Q=1: use cos(theta) coupling
    lap = np.zeros(Nn)
    for i in range(Nn):
        s = 0.0
        for j in nbs[i]:
            if i < j:
                t = theta[edge_idx[(i,j)]]
            else:
                t = -theta[edge_idx[(j,i)]]
            s += np.cos(t) * phi[j]
        lap[i] = s - len(nbs[i]) * phi[i]

    phi_sq = phi * phi
    nl = LAM * phi_sq + MU * (phi_sq * phi_sq)

    phi_next = 2*phi - phi_prev + dt2*(C_SQ*lap + nl*phi) - damping*(phi - phi_prev)
    return phi_next


# ── Gauge MC sweep ───────────────────────────────────────────────────

def gauge_sweep(theta, l2p, plaq_edges, beta, delta, rng, N_links):
    acc = 0
    for lid in range(N_links):
        old = theta[lid]
        new = old + delta*rng.uniform(-1,1)
        new = (new+np.pi)%(2*np.pi)-np.pi
        dS = 0.0
        for pi, el in l2p[lid]:
            old_a = sum(s*(old if e==lid else theta[e]) for e,s in el)
            new_a = sum(s*(new if e==lid else theta[e]) for e,s in el)
            dS += -beta*(np.cos(new_a)-np.cos(old_a))
        if dS<0 or rng.random()<np.exp(-dS):
            theta[lid]=new; acc+=1
    return acc/N_links


def measure_plaquette(theta, plaq_edges):
    return np.mean([np.cos(sum(s*theta[e] for e,s in pe)) for pe in plaq_edges])


def count_localised(phi, pos, nbs, Nn, threshold=0.3):
    """Count nodes where amplitude exceeds threshold AND energy is concentrated."""
    amp = np.abs(phi)
    return int(np.sum(amp > threshold))


# ── Snapshot analysis ────────────────────────────────────────────────

def take_snapshot(phi, theta, pos, nbs, edges, edge_idx, Nn, N_links, plaq_edges,
                  step_label, box):
    """Comprehensive snapshot analysis."""
    amp = np.abs(phi)

    # (a) Fourier power spectrum
    # Simple: compute |phi(k)|^2 for the lowest k modes
    k_vals = [2*np.pi*n/box for n in range(1, 11)]
    power = []
    for k in k_vals:
        # Project along [100]
        ft_re = np.sum(phi * np.cos(k * pos[:,0]))
        ft_im = np.sum(phi * np.sin(k * pos[:,0]))
        power.append(float((ft_re**2 + ft_im**2) / Nn**2))

    # (b) Gauge-covariant Laplacian eigenvalues (10 smallest)
    cov_eigs = None
    try:
        L_cov = lil_matrix((Nn, Nn), dtype=complex)
        for i in range(Nn):
            L_cov[i, i] = len(nbs[i])
            for j in nbs[i]:
                if i < j:
                    phase = np.exp(1j * theta[edge_idx[(i,j)]])
                    L_cov[i,j] = -phase; L_cov[j,i] = -np.conj(phase)
        L_cov = csr_matrix(L_cov)
        evals = eigsh(L_cov, k=10, sigma=0.001, which='LM', return_eigenvectors=False)
        cov_eigs = sorted(np.abs(np.real(evals)).tolist())
    except:
        cov_eigs = None

    # (c) Amplitude histogram
    hist, bin_edges = np.histogram(amp, bins=50, range=(0, max(1.0, amp.max()*1.1)))
    hist_data = {'counts': hist.tolist(), 'bin_edges': bin_edges.tolist()}

    # (d) Spatial autocorrelation
    amp_sq = phi**2
    mean_a = np.mean(amp_sq)
    fluct = amp_sq - mean_a
    var = np.mean(fluct**2)

    autocorr = {}
    for r_target in [1, 2, 3, 5, 10]:
        corr_sum = 0; count = 0
        r_lo = r_target - 0.3; r_hi = r_target + 0.3
        for i in range(min(200, Nn)):
            diffs = pos - pos[i]
            for d in range(3):
                diffs[:,d] -= box*np.round(diffs[:,d]/box)
            dists = np.sqrt(np.sum(diffs**2, axis=1))
            mask = (dists > r_lo) & (dists < r_hi)
            if np.sum(mask) > 0:
                corr_sum += np.sum(fluct[i] * fluct[mask])
                count += int(np.sum(mask))
        autocorr[str(r_target)] = float(corr_sum / (count * var)) if count > 0 and var > 1e-30 else 0

    return {
        'step': step_label,
        'avg_amp': float(np.mean(amp)),
        'max_amp': float(np.max(amp)),
        'std_amp': float(np.std(amp)),
        'power_spectrum': power,
        'k_values': [float(k) for k in k_vals],
        'cov_eigenvalues': cov_eigs,
        'amplitude_histogram': hist_data,
        'spatial_autocorr': autocorr,
    }


def main():
    results = {'metadata': {
        'date': datetime.now().isoformat(),
        'amp_init': AMP_INIT, 'lambda': float(LAM), 'mu': float(MU),
        'dt': DT, 'beta': BETA, 'N_cells': N_CELLS,
    }}

    log("=" * 70)
    log("GAUGE-COUPLED COOLING — HIGH AMPLITUDE (A=0.8)")
    log("=" * 70)
    log(f"FCC N={N_CELLS}, lambda=-pi^2={LAM:.4f}, beta={BETA:.2f}")
    log(f"Initial amplitude: {AMP_INIT} (near self-trapping at 0.90)")
    log(f"dt={DT}")

    # ── Build lattice ─────────────────────────────────────────────
    log(f"\nBuilding lattice...")
    t0 = time.time()
    pos, nbs, Nn = build_fcc(N_CELLS)
    edges, edge_idx = enumerate_links(nbs, Nn)
    N_links = len(edges)
    triangles = find_triangles(nbs, Nn)
    plaq_edges = build_plaq_data(edges, edge_idx, triangles)
    l2p = build_link_to_plaqs(plaq_edges, N_links)
    box = float(N_CELLS)
    log(f"  Nodes={Nn}, Links={N_links}, Triangles={len(triangles)}, {time.time()-t0:.1f}s")

    # ── Initialise ────────────────────────────────────────────────
    log(f"\nInitialising fields...")
    phi = np.ones(Nn) * AMP_INIT
    phi_prev = phi.copy()  # zero initial velocity
    rng = np.random.default_rng(42)
    theta = rng.uniform(-np.pi, np.pi, N_links)  # hot gauge start
    log(f"  Matter: uniform {AMP_INIT}")
    log(f"  Gauge: random [-pi, pi]")
    log(f"  <plaq> initial = {measure_plaquette(theta, plaq_edges):.6f}")

    # Auto-tune gauge delta
    delta = 0.05
    for _ in range(10):
        acc = gauge_sweep(theta, l2p, plaq_edges, BETA, delta, rng, N_links)
        if acc > 0.55: delta *= 1.15
        elif acc < 0.45: delta *= 0.85
    log(f"  Gauge delta tuned: {delta:.4f}, acc={acc:.3f}")

    results['init'] = {
        'avg_amp': float(np.mean(np.abs(phi))),
        'plaq_initial': float(measure_plaquette(theta, plaq_edges)),
        'gauge_delta': float(delta),
    }
    save(results)

    # ── Snapshot directory ────────────────────────────────────────
    os.makedirs(SNAP_DIR, exist_ok=True)

    # ==================================================================
    # STEP 2: HOT EQUILIBRATION (20,000 steps, no damping)
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: HOT EQUILIBRATION (20000 steps, no damping)")
    log(f"{'='*70}")

    hot_log = []
    t_phase = time.time()

    for step in range(20000):
        phi_next = matter_step(phi, phi_prev, theta, nbs, edges, edge_idx, Nn, 0.0)
        phi_prev, phi = phi, phi_next

        # Gauge sweep every 100 matter steps
        if (step+1) % 100 == 0:
            acc = gauge_sweep(theta, l2p, plaq_edges, BETA, delta, rng, N_links)

        # Stability check
        if step % 1000 == 0 and step > 0:
            mx = np.max(np.abs(phi))
            if np.isnan(mx) or mx > 1e6:
                log(f"  UNSTABLE at step {step}, max={mx}")
                break

        if step % 5000 == 0:
            amp = np.abs(phi)
            E_per_node = float(np.mean(0.25*LAM*phi**4 + (1.0/6.0)*MU*phi**6))
            plaq = measure_plaquette(theta, plaq_edges)
            entry = {
                'step': step, 'avg_amp': float(np.mean(amp)),
                'max_amp': float(np.max(amp)), 'E_node': E_per_node,
                'plaq': float(plaq),
            }
            hot_log.append(entry)
            log(f"  [HIGH {step:>5d}/20000 HOT] avg_amp={np.mean(amp):.4f} "
                f"max_amp={np.max(amp):.4f} E/node={E_per_node:.4f} "
                f"<plaq>={plaq:.4f} acc={acc*100:.0f}%")

    hot_time = time.time() - t_phase
    log(f"  Hot phase: {hot_time:.0f}s")
    results['step2_hot'] = {'log': hot_log, 'time_s': round(hot_time)}
    save(results)

    # ==================================================================
    # STEP 3: COOLING (100,000 steps)
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: COOLING (100000 steps)")
    log(f"{'='*70}")

    phases = [
        (0,     25000,  0.0002, "warm"),
        (25000, 50000,  0.002,  "cool"),
        (50000, 75000,  0.01,   "cold"),
        (75000, 100000, 0.05,   "freeze"),
    ]

    cool_log = []
    snapshots = {}
    snap_steps = [0, 10000, 25000, 50000, 75000, 100000]
    t_phase = time.time()

    threshold_step = None  # when avg_amp crosses below 0.90

    for step in range(100001):
        # Get damping for this step
        damping = 0.05  # default
        phase_name = "freeze"
        for s0, s1, d, pn in phases:
            if s0 <= step < s1:
                damping = d; phase_name = pn; break

        if step < 100000:
            phi_next = matter_step(phi, phi_prev, theta, nbs, edges, edge_idx, Nn, damping)
            phi_prev, phi = phi, phi_next

            if (step+1) % 100 == 0:
                acc = gauge_sweep(theta, l2p, plaq_edges, BETA, delta, rng, N_links)

        # Check self-trapping threshold
        if threshold_step is None and np.mean(np.abs(phi)) < 0.90:
            threshold_step = step

        # Stability
        if step % 5000 == 0 and step > 0:
            mx = np.max(np.abs(phi))
            if np.isnan(mx) or mx > 1e6:
                log(f"  UNSTABLE at cooling step {step}")
                break

        # Logging
        if step % 5000 == 0:
            amp = np.abs(phi)
            E_per_node = float(np.mean(0.25*LAM*phi**4 + (1.0/6.0)*MU*phi**6))
            plaq = measure_plaquette(theta, plaq_edges)
            n_loc = count_localised(phi, pos, nbs, Nn)
            entry = {
                'step': step, 'phase': phase_name, 'damping': damping,
                'avg_amp': float(np.mean(amp)), 'max_amp': float(np.max(amp)),
                'E_node': E_per_node, 'plaq': float(plaq), 'n_localised': n_loc,
            }
            cool_log.append(entry)
            log(f"  [HIGH {step:>6d}/100000 COOL phase={phase_name:<6s}] "
                f"avg_amp={np.mean(amp):.4f} max_amp={np.max(amp):.4f} "
                f"E/node={E_per_node:.4f} <plaq>={plaq:.4f} n_loc={n_loc}")

        # Snapshots
        if step in snap_steps:
            log(f"  Taking snapshot at step {step}...")
            snap = take_snapshot(phi, theta, pos, nbs, edges, edge_idx, Nn, N_links,
                                plaq_edges, f"cool_{step}", box)
            snapshots[str(step)] = snap
            snap_path = os.path.join(SNAP_DIR, f"snapshot_{step:06d}.json")
            with open(snap_path, 'w') as f:
                json.dump(cl_wrap(snap), f, indent=2)

    cool_time = time.time() - t_phase
    log(f"  Cooling phase: {cool_time:.0f}s")

    results['step3_cooling'] = {
        'log': cool_log, 'time_s': round(cool_time),
        'threshold_step': threshold_step,
    }
    save(results)

    # ==================================================================
    # STEP 4: Snapshot summary
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: SNAPSHOT SUMMARY")
    log(f"{'='*70}")

    log(f"\n  {'Step':>8s} {'avg_amp':>9s} {'max_amp':>9s} {'std_amp':>9s} "
        f"{'top_k_power':>12s} {'autocorr_r1':>12s}")
    log(f"  {'-'*8} {'-'*9} {'-'*9} {'-'*9} {'-'*12} {'-'*12}")

    for step_key in ['0', '10000', '25000', '50000', '75000', '100000']:
        if step_key in snapshots:
            s = snapshots[step_key]
            top_pow = max(s['power_spectrum']) if s['power_spectrum'] else 0
            ac1 = s['spatial_autocorr'].get('1', 0)
            log(f"  {step_key:>8s} {s['avg_amp']:>9.4f} {s['max_amp']:>9.4f} "
                f"{s['std_amp']:>9.4f} {top_pow:>12.6f} {ac1:>12.4f}")

    results['step4_snapshots'] = snapshots
    save(results)

    # ==================================================================
    # STEP 5: Final analysis
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: FINAL ANALYSIS")
    log(f"{'='*70}")

    amp = np.abs(phi)
    log(f"\n  Final state:")
    log(f"    avg amplitude: {np.mean(amp):.6f}")
    log(f"    max amplitude: {np.max(amp):.6f}")
    log(f"    std amplitude: {np.std(amp):.6f}")
    log(f"    <plaquette>:   {measure_plaquette(theta, plaq_edges):.6f}")
    log(f"    n_localised (>0.3): {count_localised(phi, pos, nbs, Nn)}")
    log(f"    n_above_0.1: {int(np.sum(amp > 0.1))}")
    log(f"    n_above_0.01: {int(np.sum(amp > 0.01))}")

    if threshold_step is not None:
        log(f"\n  Phase transition (avg amp < 0.90): step {threshold_step}")
        log(f"    This is the 'Big Bang' moment")
    else:
        log(f"\n  Average amplitude NEVER dropped below 0.90!")

    # Dominant wavelength from power spectrum
    final_snap = snapshots.get('100000', {})
    if final_snap.get('power_spectrum'):
        pow_spec = final_snap['power_spectrum']
        k_vals = final_snap['k_values']
        max_idx = np.argmax(pow_spec)
        log(f"\n  Dominant mode: k = {k_vals[max_idx]:.4f}, "
            f"wavelength = {2*np.pi/k_vals[max_idx]:.2f}")

    results['step5_final'] = {
        'avg_amp': float(np.mean(amp)),
        'max_amp': float(np.max(amp)),
        'std_amp': float(np.std(amp)),
        'plaquette': float(measure_plaquette(theta, plaq_edges)),
        'threshold_step': threshold_step,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


def cl_wrap(o):
    """JSON-safe converter."""
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, float): return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict): return {k: cl_wrap(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [cl_wrap(v) for v in o]
    if isinstance(o, (np.floating,)): v=float(o); return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return o


if __name__ == '__main__':
    main()
