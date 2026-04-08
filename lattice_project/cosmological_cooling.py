#!/usr/bin/env python3
"""
Cosmological Cooling Test
==========================
Start from Planck density (amplitude=1 everywhere), cool via increasing damping.
Track energy per node down to vacuum energy level.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

LAM = -np.pi**2
MU = 0.005 * np.pi**2 / 6.875
DT = 0.005
C_SQ = 1.0
N_CELLS = 10
RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "cosmological_cooling.json")

# Damping schedule: (start_step, end_step, damping)
PHASES = [
    (0,     10000,  0.001,  "hot"),
    (10000, 30000,  0.01,   "cooling"),
    (30000, 60000,  0.05,   "cold"),
    (60000, 100000, 0.1,    "freezeout"),
]
TOTAL_STEPS = 100000
RECORD_EVERY = 2000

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
        if isinstance(o, np.ndarray): return obj.tolist()
        return o
    with open(OUT_PATH, 'w') as f:
        json.dump(cl(data), f, indent=2)

def build_fcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); Nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    return pos, nbs, Nn

def build_laplacian(nbs, Nn):
    L=lil_matrix((Nn,Nn),dtype=float)
    for i in range(Nn):
        n=len(nbs[i]); L[i,i]=-n
        for j in nbs[i]: L[i,j]=1.0
    return csr_matrix(L)

def compute_energy_per_node(u, u_prev, L, dt):
    """Energy per node: kinetic + potential + spring."""
    v = (u - u_prev) / dt
    KE = 0.5 * v**2
    # Potential: V = (1/2)*m^2*u^2 + (1/4)*lam*u^4 + (1/6)*mu*u^6
    # With m from mass gap ~ 0.0917, but we use the full nonlinear potential
    PE = 0.25 * LAM * u**4 + (1.0/6.0) * MU * u**6
    # Spring energy from Laplacian: -(1/2)*c^2*u*(L@u)
    spring = -0.5 * C_SQ * u * L.dot(u)
    return KE + PE + spring

def get_damping(step):
    for s0, s1, d, _ in PHASES:
        if s0 <= step < s1:
            return d
    return PHASES[-1][2]

def get_phase_name(step):
    for s0, s1, _, name in PHASES:
        if s0 <= step < s1:
            return name
    return PHASES[-1][3]


def main():
    results = {'metadata': {
        'date': datetime.now().isoformat(),
        'lambda': float(LAM), 'mu': float(MU),
        'dt': DT, 'c_sq': C_SQ, 'N_cells': N_CELLS,
        'damping_schedule': [(s0,s1,d,n) for s0,s1,d,n in PHASES],
    }}

    log("=" * 70)
    log("COSMOLOGICAL COOLING TEST")
    log("=" * 70)
    log(f"FCC N={N_CELLS}, O(1) scalar, lambda=-pi^2={LAM:.4f}, mu={MU:.6f}")
    log(f"Damping schedule: hot(0.001) -> cooling(0.01) -> cold(0.05) -> freeze(0.1)")
    log("")

    # Build lattice
    pos, nbs, Nn = build_fcc(N_CELLS)
    L = build_laplacian(nbs, Nn)
    log(f"Lattice: {Nn} nodes, nnz={L.nnz}")

    # ==================================================================
    # STEP 1: PLANCK INITIAL STATE
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 1: PLANCK INITIAL STATE")
    log(f"{'='*70}")

    u = np.ones(Nn) * 1.0       # amplitude = 1 everywhere (Planck)
    u_prev = u.copy()            # zero initial velocity
    dt2 = DT * DT

    E_per_node = compute_energy_per_node(u, u_prev, L, DT)
    E_init_mean = float(np.mean(E_per_node))
    E_init_total = float(np.sum(E_per_node))

    # For uniform u=1: spring energy = -0.5*c^2*u*(L@u) = -0.5*1*(-12*1) = 6.0 per node (FCC coord 12)
    # Actually L@u for uniform u: L has row sum 0, so L@u = 0!
    # So spring = 0 for uniform field. PE = 0.25*lam + mu/6 = -2.467 + 0.0012 = -2.466
    # KE = 0 (zero velocity). Total E = -2.466 per node.

    log(f"  Initial amplitude: {np.mean(np.abs(u)):.4f} (all nodes = 1.0)")
    log(f"  E/node: mean={E_init_mean:.6f}")
    log(f"    KE = 0 (zero velocity)")
    log(f"    PE = lam/4 + mu/6 = {0.25*LAM + MU/6:.6f}")
    log(f"    Spring = 0 (uniform field, L@u=0)")
    log(f"  Total energy: {E_init_total:.2f}")
    log(f"  Compare to Planck: |V(1)| = {abs(0.25*LAM + MU/6):.4f}")
    log("")

    results['step1'] = {
        'initial_amplitude': 1.0,
        'E_per_node_initial': E_init_mean,
        'E_total_initial': E_init_total,
        'PE_per_node': float(0.25*LAM + MU/6),
    }
    save(results)

    # ==================================================================
    # STEP 2: COOLING VIA DAMPING
    # ==================================================================
    log(f"{'='*70}")
    log("STEP 2: COOLING EVOLUTION")
    log(f"{'='*70}")
    log("")
    log(f"  {'step':>7s} {'phase':>10s} {'damp':>8s} {'avg_amp':>9s} {'max_amp':>9s} "
        f"{'E/node':>10s} {'>0.1':>7s} {'>0.01':>7s}")
    log(f"  {'-'*7} {'-'*10} {'-'*8} {'-'*9} {'-'*9} {'-'*10} {'-'*7} {'-'*7}")

    snapshots = []
    threshold_step = None  # step where avg amp crosses below 0.90
    energy_removed = 0.0   # track energy removed by damping

    t0 = time.time()

    for step in range(TOTAL_STEPS):
        damping = get_damping(step)
        u_sq = u * u
        nl = LAM * u_sq + MU * (u_sq * u_sq)
        u_next = 2*u - u_prev + dt2*(C_SQ*L.dot(u) + nl*u) - damping*(u - u_prev)

        # Track energy removed by damping: dE = -damping * v^2 * dt per node per step
        v = (u - u_prev) / DT
        energy_removed += float(damping * np.sum(v**2) * DT)

        u_prev, u = u, u_next

        # Check for self-trapping threshold crossing
        if threshold_step is None and np.mean(np.abs(u)) < 0.90:
            threshold_step = step

        # Record every RECORD_EVERY steps
        if step % RECORD_EVERY == 0:
            amp = np.abs(u)
            E_nodes = compute_energy_per_node(u, u_prev, L, DT)
            avg_amp = float(np.mean(amp))
            max_amp = float(np.max(amp))
            E_mean = float(np.mean(E_nodes))
            frac_01 = float(np.mean(amp > 0.1) * 100)
            frac_001 = float(np.mean(amp > 0.01) * 100)
            phase = get_phase_name(step)

            log(f"  {step:>7d} {phase:>10s} {damping:>8.3f} {avg_amp:>9.4f} {max_amp:>9.4f} "
                f"{E_mean:>10.4f} {frac_01:>6.1f}% {frac_001:>6.1f}%")

            snapshots.append({
                'step': step, 'phase': phase, 'damping': damping,
                'avg_amp': avg_amp, 'max_amp': max_amp,
                'E_per_node': E_mean,
                'frac_above_0.1': frac_01,
                'frac_above_0.01': frac_001,
            })

        # Stability check
        if step % 10000 == 0 and step > 0:
            mx = np.max(np.abs(u))
            if np.isnan(mx) or mx > 1e6:
                log(f"  UNSTABLE at step {step}!")
                break

    elapsed = time.time() - t0
    log(f"\n  Evolution: {elapsed:.1f}s ({TOTAL_STEPS/elapsed:.0f} steps/s)")

    results['step2'] = {'snapshots': snapshots, 'elapsed_s': round(elapsed, 1)}
    save(results)

    # ==================================================================
    # STEP 3: FINAL STATE ANALYSIS
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: FINAL STATE (step 100000)")
    log(f"{'='*70}")

    E_final = compute_energy_per_node(u, u_prev, L, DT)
    E_final_mean = float(np.mean(E_final))
    E_final_std = float(np.std(E_final))
    E_vac_target = 1.7066  # eigenvalue vacuum energy

    log(f"  a) Energy per node:")
    log(f"     Mean E/node:  {E_final_mean:.6f}")
    log(f"     E_vac target: {E_vac_target:.6f}")
    log(f"     Ratio:        {E_final_mean/E_vac_target:.4f}")
    log("")

    log(f"  b) Energy uniformity:")
    log(f"     std(E) / mean(|E|): {E_final_std / abs(E_final_mean):.4f}")
    log(f"     {'UNIFORM' if E_final_std / abs(E_final_mean) < 0.3 else 'CLUMPED'}")
    log("")

    log(f"  c) Maximum amplitude: {np.max(np.abs(u)):.6f}")
    log(f"     Self-trapping threshold: 0.90")
    log(f"     Above threshold? {'YES' if np.max(np.abs(u)) > 0.90 else 'NO'}")
    log("")

    # Spatial autocorrelation
    amp_field = u**2  # energy-like
    amp_mean = np.mean(amp_field)
    amp_fluct = amp_field - amp_mean

    # At distance 1 (nearest neighbours)
    corr_1 = 0.0; count_1 = 0
    # At distance ~5
    corr_5 = 0.0; count_5 = 0
    box = float(N_CELLS)

    for i in range(min(500, Nn)):  # sample 500 nodes
        for j in nbs[i]:
            corr_1 += amp_fluct[i] * amp_fluct[j]
            count_1 += 1
    corr_1 /= max(count_1, 1)
    var = np.mean(amp_fluct**2)
    autocorr_1 = corr_1 / var if var > 1e-30 else 0

    # Distance 5: find nodes at distance ~5 from first 100 nodes
    for i in range(min(100, Nn)):
        diffs = pos - pos[i]
        for d in range(3):
            diffs[:, d] -= box * np.round(diffs[:, d] / box)
        dists = np.sqrt(np.sum(diffs**2, axis=1))
        mask5 = (dists > 4.5) & (dists < 5.5)
        if np.sum(mask5) > 0:
            corr_5 += np.sum(amp_fluct[i] * amp_fluct[mask5])
            count_5 += int(np.sum(mask5))
    corr_5 /= max(count_5, 1)
    autocorr_5 = corr_5 / var if var > 1e-30 else 0

    log(f"  d) Spatial autocorrelation:")
    log(f"     At distance 1 (NN):  {autocorr_1:.4f}")
    log(f"     At distance 5:       {autocorr_5:.4f}")
    log(f"     {'CORRELATED' if autocorr_1 > 0.3 else 'UNCORRELATED'} at NN scale")

    results['step3'] = {
        'E_per_node_final': E_final_mean,
        'E_vac_target': E_vac_target,
        'ratio_to_Evac': E_final_mean / E_vac_target,
        'uniformity': E_final_std / abs(E_final_mean),
        'max_amplitude': float(np.max(np.abs(u))),
        'above_trapping': bool(np.max(np.abs(u)) > 0.90),
        'autocorr_dist1': autocorr_1,
        'autocorr_dist5': autocorr_5,
    }
    save(results)

    # ==================================================================
    # STEP 4: THE PHASE TRANSITION
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: THE PHASE TRANSITION (lattice Big Bang)")
    log(f"{'='*70}")

    if threshold_step is not None:
        threshold_damping = get_damping(threshold_step)
        threshold_phase = get_phase_name(threshold_step)
        log(f"  Average amplitude crosses below 0.90 at step {threshold_step}")
        log(f"  Damping at transition: {threshold_damping}")
        log(f"  Phase: {threshold_phase}")
        log(f"  Time: {threshold_step * DT:.1f} lattice time units")
        log("")
        log(f"  INTERPRETATION: At damping={threshold_damping} ({threshold_phase} phase),")
        log(f"  the field drops below the self-trapping threshold.")
        log(f"  Localised Planck-density excitations release into delocalised radiation.")
    else:
        log(f"  Average amplitude NEVER dropped below 0.90!")
        log(f"  The field remained above the self-trapping threshold throughout.")

    results['step4'] = {
        'threshold_step': threshold_step,
        'threshold_damping': get_damping(threshold_step) if threshold_step else None,
        'threshold_phase': get_phase_name(threshold_step) if threshold_step else None,
    }
    save(results)

    # ==================================================================
    # STEP 5: ENERGY ACCOUNTING
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: ENERGY ACCOUNTING")
    log(f"{'='*70}")

    E_final_total = float(np.sum(E_final))
    frac_retained = E_final_total / E_init_total if E_init_total != 0 else 0

    log(f"  Initial total energy:  {E_init_total:.4f} ({E_init_mean:.6f}/node)")
    log(f"  Final total energy:    {E_final_total:.4f} ({E_final_mean:.6f}/node)")
    log(f"  Energy removed (damp): {energy_removed:.4f}")
    log(f"  Fraction retained:     {frac_retained:.6f}")
    log(f"  Energy balance check:  init - removed = {E_init_total - energy_removed:.4f} "
        f"(vs final {E_final_total:.4f})")
    log("")

    # Compare to geometric ratios
    log(f"  Geometric comparisons for retained fraction ({frac_retained:.6f}):")
    candidates = [
        ("E_vac/|V(1)|", E_vac_target / abs(E_init_mean)),
        ("2/3 (polarisation)", 2.0/3.0),
        ("1/pi^2", 1.0/np.pi**2),
        ("1/12 (coordination)", 1.0/12),
        ("1/8 (P_action)", 1.0/8),
        ("1/4pi", 1.0/(4*np.pi)),
    ]
    for name, val in candidates:
        log(f"    {name:<25s} = {val:.6f}  (ratio to retained: {frac_retained/val:.4f})")

    results['step5'] = {
        'E_total_initial': E_init_total,
        'E_total_final': E_final_total,
        'energy_removed_by_damping': energy_removed,
        'fraction_retained': frac_retained,
    }
    save(results)

    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
