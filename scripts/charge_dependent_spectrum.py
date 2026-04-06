#!/usr/bin/env python3
"""
Charge-Dependent Gauge-Covariant Spectrum on FCC
==================================================
Compute the gauge-covariant Laplacian eigenvalues for charges Q=1/3, 2/3, 1.
Test whether eigenvalue ratios reproduce generation mass ratios.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, math, time, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "charge_dependent_spectrum.json")
N_CELLS = 6   # Reduced from 10 for complex eigsh tractability
BETA = 2 / (8*np.pi**2/861)  # = 21.81

# Physical mass ratios
MASS_RATIOS = {
    'mu/e': 206.768,
    'tau/mu': 16.818,
    'tau/e': 3477.48,
    'c/u': 587.65,     # charm/up ~ 1275/2.17
    't/c': 136.08,     # top/charm ~ 173000/1275
    's/d': 20.22,      # strange/down ~ 93.4/4.62
    'b/s': 44.78,      # bottom/strange ~ 4183/93.4
    'c/mu': 12.06,     # charm/muon ~ 1275/105.66
}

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
    plaq_edges = []
    for i,j,k in triangles:
        plaq_edges.append([
            (edge_idx[(i,j)], +1), (edge_idx[(j,k)], +1), (edge_idx[(i,k)], -1),
        ])
    return plaq_edges


def build_link_to_plaqs(plaq_edges, N_links):
    l2p = [[] for _ in range(N_links)]
    for pi, el in enumerate(plaq_edges):
        for eidx, _ in el:
            l2p[eidx].append((pi, el))
    return l2p


def mc_sweep(theta, l2p, plaq_edges, beta, delta, rng, N_links):
    acc = 0
    for lid in range(N_links):
        old = theta[lid]
        new = old + delta * rng.uniform(-1, 1)
        new = (new + np.pi) % (2*np.pi) - np.pi
        dS = 0.0
        for pi, el in l2p[lid]:
            old_a = sum(s*(old if e==lid else theta[e]) for e,s in el)
            new_a = sum(s*(new if e==lid else theta[e]) for e,s in el)
            dS += -beta * (np.cos(new_a) - np.cos(old_a))
        if dS < 0 or rng.random() < np.exp(-dS):
            theta[lid] = new; acc += 1
    return acc / N_links


def build_covariant_laplacian(nbs, Nn, edges, edge_idx, theta, Q):
    """Build gauge-covariant Laplacian for charge Q.
    (-D^2 phi)_i = coord*phi_i - sum_j exp(i*Q*theta_ij)*phi_j
    Returns a complex sparse matrix."""
    coord = len(nbs[0])
    L = lil_matrix((Nn, Nn), dtype=complex)
    for i in range(Nn):
        L[i, i] = coord
        for j in nbs[i]:
            if i < j:
                phase = np.exp(1j * Q * theta[edge_idx[(i,j)]])
                L[i, j] = -phase
                L[j, i] = -np.conj(phase)
            # i > j case handled by symmetry above
    return csr_matrix(L)


def main():
    results = {'metadata': {'date': datetime.now().isoformat(), 'beta': BETA}}

    log("=" * 70)
    log("CHARGE-DEPENDENT GAUGE-COVARIANT SPECTRUM ON FCC")
    log("=" * 70)

    # Build lattice
    log(f"\nBuilding FCC N={N_CELLS}...")
    pos, nbs, Nn = build_fcc(N_CELLS)
    edges, edge_idx = enumerate_links(nbs, Nn)
    N_links = len(edges)
    triangles = find_triangles(nbs, Nn)
    log(f"  Nodes={Nn}, Links={N_links}, Triangles={len(triangles)}")

    # ==================================================================
    # Generate gauge configurations
    # ==================================================================
    log(f"\n{'='*70}")
    log("GENERATING GAUGE CONFIGURATIONS")
    log(f"{'='*70}")
    log(f"  beta = {BETA:.4f}")

    plaq_edges = build_plaq_data(edges, edge_idx, triangles)
    l2p = build_link_to_plaqs(plaq_edges, N_links)

    rng = np.random.default_rng(42)
    theta = np.zeros(N_links)
    delta = 0.3
    for _ in range(10):
        acc = mc_sweep(theta, l2p, plaq_edges, BETA, delta, rng, N_links)
        if acc > 0.55: delta *= 1.1
        elif acc < 0.45: delta *= 0.9
    log(f"  Tuned delta={delta:.4f}, acc={acc:.3f}")

    # Thermalise
    log(f"  Thermalising (3000 sweeps)...")
    t0 = time.time()
    for sw in range(3000):
        mc_sweep(theta, l2p, plaq_edges, BETA, delta, rng, N_links)
        if sw % 500 == 0:
            pv = sum(np.cos(sum(s*theta[e] for e,s in pe)) for pe in plaq_edges[:200])/200
            log(f"    Sweep {sw}: <plaq>={pv:.6f}")
    log(f"  Thermalisation: {time.time()-t0:.0f}s")

    # Collect 10 configs (enough for averaging at N=6)
    log(f"  Collecting 10 configurations (5000 sweeps)...")
    configs = []
    for sw in range(5000):
        mc_sweep(theta, l2p, plaq_edges, BETA, delta, rng, N_links)
        if (sw+1) % 500 == 0:
            configs.append(theta.copy())
    log(f"  Collected {len(configs)} configs")

    results['gauge'] = {'n_configs': len(configs), 'beta': BETA}
    save(results)

    # ==================================================================
    # STEP 3: Compute eigenvalues for each charge
    # ==================================================================
    charges = [1.0/3, 2.0/3, 1.0]
    charge_labels = ['Q=1/3', 'Q=2/3', 'Q=1']

    # Also compute free (theta=0) spectrum for reference
    log(f"\n{'='*70}")
    log("FREE SPECTRUM (theta=0)")
    log(f"{'='*70}")

    L_free = build_covariant_laplacian(nbs, Nn, edges, edge_idx,
                                        np.zeros(N_links), 1.0)
    # Convert to real for free case (no phases)
    evals_free = eigsh(L_free.real.astype(float), k=30, sigma=0.001, which='LM',
                       return_eigenvectors=False)
    evals_free = np.sort(np.abs(evals_free))
    nonzero_free = evals_free[evals_free > 1e-8]
    log(f"  Free spectrum (20 lowest non-zero):")
    for i in range(min(20, len(nonzero_free))):
        r = nonzero_free[i]/nonzero_free[0] if nonzero_free[0] > 0 else 0
        log(f"    {i+1:>3d}: {nonzero_free[i]:>12.8f}  ratio={r:.6f}")

    results['free_spectrum'] = [float(x) for x in nonzero_free[:20]]
    save(results)

    # ==================================================================
    # Gauge-covariant spectra for each Q
    # ==================================================================
    all_spectra = {}

    for Q, qlabel in zip(charges, charge_labels):
        log(f"\n{'='*70}")
        log(f"CHARGE {qlabel}")
        log(f"{'='*70}")

        # Average eigenvalues over configs
        all_evals = []
        for ci, cfg in enumerate(configs):
            L_cov = build_covariant_laplacian(nbs, Nn, edges, edge_idx, cfg, Q)
            # Hermitian matrix: use eigsh on real and imaginary parts
            # Actually, the covariant Laplacian is Hermitian, so eigenvalues are real.
            # Convert to dense for the Hermitian eigenvalue solver
            # For 4000x4000 complex matrix, this is 256 MB. Use sparse eigsh instead.
            try:
                evals = eigsh(L_cov, k=30, sigma=0.001, which='LM',
                              return_eigenvectors=False)
                evals = np.sort(np.abs(np.real(evals)))
            except:
                # Fallback
                evals = eigsh(L_cov, k=30, which='SM',
                              return_eigenvectors=False)
                evals = np.sort(np.abs(np.real(evals)))

            nonzero = evals[evals > 1e-8]
            all_evals.append(nonzero[:20])

            if (ci+1) % 5 == 0:
                log(f"  Config {ci+1}/{len(configs)}: {len(nonzero)} non-zero, "
                    f"min={nonzero[0]:.6f}" if len(nonzero) > 0 else f"  Config {ci+1}: no non-zero")

        # Average across configs
        min_len = min(len(e) for e in all_evals)
        if min_len == 0:
            log(f"  WARNING: No non-zero eigenvalues for {qlabel}!")
            all_spectra[qlabel] = {'eigenvalues': [], 'ratios': []}
            continue

        avg_evals = np.mean([e[:min_len] for e in all_evals], axis=0)
        std_evals = np.std([e[:min_len] for e in all_evals], axis=0)

        n_show = min(20, min_len)
        log(f"\n  Averaged spectrum ({qlabel}, {len(configs)} configs):")
        log(f"  {'n':>4s} {'eigenvalue':>14s} {'std':>10s} {'ratio':>10s} {'sqrt_ratio':>12s}")
        log(f"  {'-'*4} {'-'*14} {'-'*10} {'-'*10} {'-'*12}")

        ratios = []
        for i in range(n_show):
            r = avg_evals[i]/avg_evals[0] if avg_evals[0] > 0 else 0
            sr = np.sqrt(r)
            log(f"  {i+1:>4d} {avg_evals[i]:>14.8f} {std_evals[i]:>10.6f} "
                f"{r:>10.6f} {sr:>12.6f}")
            ratios.append({'n': i+1, 'eigenvalue': float(avg_evals[i]),
                           'std': float(std_evals[i]),
                           'ratio': float(r), 'sqrt_ratio': float(sr)})

        all_spectra[qlabel] = {
            'eigenvalues': [float(x) for x in avg_evals[:n_show]],
            'ratios': ratios,
        }

    results['spectra'] = all_spectra
    save(results)

    # ==================================================================
    # STEP 4: Compare ratios to generation masses
    # ==================================================================
    log(f"\n{'='*70}")
    log("GENERATION MASS RATIOS vs EIGENVALUE RATIOS")
    log(f"{'='*70}")

    # For each charge sector, compare 2nd/1st eigenvalue ratio to mass ratio
    gen_comparison = {}
    log(f"\n  WITHIN-FAMILY (generation step):")
    log(f"  {'Charge':>8s} {'Eig lam2/lam1':>14s} {'sqrt':>8s} {'Target ratio':>14s} {'Match':>8s}")
    log(f"  {'-'*8} {'-'*14} {'-'*8} {'-'*14} {'-'*8}")

    sector_targets = [
        ('Q=1/3', 's/d', MASS_RATIOS['s/d']),
        ('Q=2/3', 'c/u', MASS_RATIOS['c/u']),
        ('Q=1',   'mu/e', MASS_RATIOS['mu/e']),
    ]

    for qlabel, target_name, target_val in sector_targets:
        spec = all_spectra.get(qlabel, {})
        evals = spec.get('eigenvalues', [])
        if len(evals) >= 2:
            r = evals[1] / evals[0]
            sr = np.sqrt(r)
            err = abs(r - target_val) / target_val
            err_s = abs(sr - target_val) / target_val
            best_err = min(err, err_s)
            best_r = r if err < err_s else sr
            log(f"  {qlabel:>8s} {r:>14.6f} {sr:>8.4f} {target_val:>14.4f} "
                f"{best_err*100:>7.1f}%")
            gen_comparison[qlabel] = {
                'ratio': float(r), 'sqrt_ratio': float(sr),
                'target': target_name, 'target_val': target_val,
                'best_match': float(best_r), 'error_pct': float(best_err*100),
            }
        else:
            log(f"  {qlabel:>8s} {'N/A':>14s} {'':>8s} {target_val:>14.4f} {'N/A':>8s}")

    # Cross-family comparison
    log(f"\n  CROSS-FAMILY (charm/muon = 12?):")
    q1_evals = all_spectra.get('Q=1', {}).get('eigenvalues', [])
    q23_evals = all_spectra.get('Q=2/3', {}).get('eigenvalues', [])
    q13_evals = all_spectra.get('Q=1/3', {}).get('eigenvalues', [])

    if q1_evals and q23_evals:
        cross = q23_evals[0] / q1_evals[0]
        log(f"  Q=2/3 lam1 / Q=1 lam1 = {cross:.6f}")
        log(f"  Target c/mu = {MASS_RATIOS['c/mu']:.4f}")
        log(f"  Ratio = {cross/MASS_RATIOS['c/mu']:.4f}")

    if q1_evals and q13_evals:
        cross13 = q13_evals[0] / q1_evals[0]
        log(f"  Q=1/3 lam1 / Q=1 lam1 = {cross13:.6f}")

    # Q-dependence
    log(f"\n  Q-DEPENDENCE OF GROUND STATE:")
    for qlabel in charge_labels:
        evals = all_spectra.get(qlabel, {}).get('eigenvalues', [])
        if evals:
            log(f"  {qlabel}: lam1 = {evals[0]:.8f}")
    if q1_evals and q23_evals and q13_evals:
        log(f"  Ratios: Q=2/3 / Q=1 = {q23_evals[0]/q1_evals[0]:.6f}")
        log(f"          Q=1/3 / Q=1 = {q13_evals[0]/q1_evals[0]:.6f}")
        log(f"  If lam ~ Q^n: n = {np.log(q23_evals[0]/q1_evals[0]) / np.log(2/3):.4f} "
            f"(from Q=2/3 vs Q=1)")

    results['step4'] = gen_comparison
    save(results)

    # ==================================================================
    # STEP 5: Summary
    # ==================================================================
    log(f"\n{'='*70}")
    log("SUMMARY")
    log(f"{'='*70}")

    log(f"\n  The gauge-covariant Laplacian eigenvalues at different charges:")
    log(f"  Q=1 (leptons):   lam2/lam1 = {all_spectra.get('Q=1',{}).get('eigenvalues',[0,0])[1]/all_spectra.get('Q=1',{}).get('eigenvalues',[1])[0]:.4f}" if len(all_spectra.get('Q=1',{}).get('eigenvalues',[])) >= 2 else "  Q=1: N/A")
    log(f"  Q=2/3 (up-type): lam2/lam1 = {all_spectra.get('Q=2/3',{}).get('eigenvalues',[0,0])[1]/all_spectra.get('Q=2/3',{}).get('eigenvalues',[1])[0]:.4f}" if len(all_spectra.get('Q=2/3',{}).get('eigenvalues',[])) >= 2 else "  Q=2/3: N/A")
    log(f"  Q=1/3 (dn-type): lam2/lam1 = {all_spectra.get('Q=1/3',{}).get('eigenvalues',[0,0])[1]/all_spectra.get('Q=1/3',{}).get('eigenvalues',[1])[0]:.4f}" if len(all_spectra.get('Q=1/3',{}).get('eigenvalues',[])) >= 2 else "  Q=1/3: N/A")
    log(f"\n  Target generation ratios:")
    log(f"    mu/e = {MASS_RATIOS['mu/e']:.1f}")
    log(f"    c/u = {MASS_RATIOS['c/u']:.1f}")
    log(f"    s/d = {MASS_RATIOS['s/d']:.1f}")

    any_close = any(
        v.get('error_pct', 100) < 10
        for v in gen_comparison.values()
    )
    log(f"\n  Any eigenvalue ratio within 10% of a mass ratio? {'YES' if any_close else 'NO'}")

    if not any_close:
        log(f"  The free-field eigenvalue ratios (with gauge background)")
        log(f"  are O(1-3), not O(20-600) as needed for generation masses.")
        log(f"  The charge Q modifies the spectrum but not by enough to")
        log(f"  produce the observed mass hierarchy.")
        log(f"  Generation masses likely require the NONLINEAR dynamics")
        log(f"  (soliton formation, frequency locking) not just the")
        log(f"  linear gauge-covariant spectrum.")

    results['summary'] = {'any_match_10pct': any_close}
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
