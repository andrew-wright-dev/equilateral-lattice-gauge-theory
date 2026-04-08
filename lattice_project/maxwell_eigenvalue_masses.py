#!/usr/bin/env python3
"""
Maxwell Eigenvalue Mass Ratios
================================
Compute eigenvalues of the FCC Maxwell operator (link Laplacian)
and node Laplacian. Compare ratios to charged lepton mass ratios.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, math, time, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "maxwell_eigenvalue_masses.json")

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


def build_incidence(edges, edge_idx, triangles):
    """Build incidence matrix D: plaquettes x links."""
    Np = len(triangles); Nl = len(edges)
    D = lil_matrix((Np, Nl), dtype=float)
    for p, (i,j,k) in enumerate(triangles):
        D[p, edge_idx[(i,j)]] = +1.0
        D[p, edge_idx[(j,k)]] = +1.0
        D[p, edge_idx[(i,k)]] = -1.0
    return csr_matrix(D)


def build_node_laplacian(nbs, Nn):
    L = lil_matrix((Nn, Nn), dtype=float)
    for i in range(Nn):
        n = len(nbs[i]); L[i,i] = -n
        for j in nbs[i]: L[i,j] = 1.0
    return csr_matrix(L)


# Physical mass ratios
M_MUON_ELECTRON = 206.7682830
M_TAU_ELECTRON = 3477.48
M_TAU_MUON = M_TAU_ELECTRON / M_MUON_ELECTRON  # 16.817


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("MAXWELL EIGENVALUE MASS RATIOS")
    log("=" * 70)

    N = 10
    log(f"\nBuilding FCC N={N}...")
    t0 = time.time()
    pos, nbs, Nn = build_fcc(N)
    log(f"  Nodes: {Nn}")

    edges, edge_idx = enumerate_links(nbs, Nn)
    N_links = len(edges)
    log(f"  Links: {N_links}")

    triangles = find_triangles(nbs, Nn)
    N_tri = len(triangles)
    log(f"  Triangles: {N_tri}")
    log(f"  Build time: {time.time()-t0:.1f}s")

    # ==================================================================
    # STEP 1: Build Maxwell operator M = D^T D
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 1: BUILD MAXWELL OPERATOR")
    log(f"{'='*70}")

    log(f"  Building incidence matrix D ({N_tri} x {N_links})...")
    t0 = time.time()
    D = build_incidence(edges, edge_idx, triangles)
    log(f"  D: nnz={D.nnz}, {time.time()-t0:.1f}s")

    log(f"  Computing M = D^T D ({N_links} x {N_links})...")
    t0 = time.time()
    M = D.T @ D
    log(f"  M: nnz={M.nnz}, {time.time()-t0:.1f}s")

    results['step1'] = {
        'Nn': Nn, 'N_links': N_links, 'N_tri': N_tri,
        'M_shape': list(M.shape), 'M_nnz': M.nnz,
    }
    save(results)

    # ==================================================================
    # STEP 2: Lowest eigenvalues of Maxwell operator
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: MAXWELL OPERATOR EIGENVALUES")
    log(f"{'='*70}")

    # The Maxwell operator has a large null space (pure gauge modes).
    # Use shift-invert with sigma=0.15 to target the smallest NON-ZERO eigenvalues.
    # From N=5 data, the smallest non-zero was ~0.196; at N=10 it will be smaller.
    n_eig = 60
    sigma = 0.10  # above zero modes, below first non-zero

    log(f"  Computing {n_eig} eigenvalues near sigma={sigma} (shift-invert)...")
    log(f"  (M has ~{Nn+2} zero modes from gauge invariance)")
    t0 = time.time()
    try:
        evals_M = eigsh(M.astype(float), k=n_eig, sigma=sigma, which='LM',
                        return_eigenvectors=False)
        evals_M = np.sort(np.abs(evals_M))
        log(f"  Done in {time.time()-t0:.1f}s")
    except Exception as e:
        log(f"  sigma={sigma} failed: {e}")
        log(f"  Trying sigma=0.05...")
        try:
            evals_M = eigsh(M.astype(float), k=n_eig, sigma=0.05, which='LM',
                            return_eigenvectors=False)
            evals_M = np.sort(np.abs(evals_M))
            log(f"  Done in {time.time()-t0:.1f}s")
        except Exception as e2:
            log(f"  Also failed: {e2}")
            log(f"  Falling back to dense computation on smaller lattice...")
            # Fall back: use N=5 (3000 links, manageable for dense)
            log(f"  Building FCC N=5 for dense computation...")
            _, nbs5, Nn5 = build_fcc(5)
            e5, ei5 = enumerate_links(nbs5, Nn5)
            t5 = find_triangles(nbs5, Nn5)
            D5 = build_incidence(e5, ei5, t5)
            M5 = (D5.T @ D5).toarray()
            evals_M = np.sort(np.linalg.eigvalsh(M5))
            log(f"  Dense N=5: {len(evals_M)} eigenvalues")

    # Filter non-zero
    threshold = 1e-8
    nonzero_M = evals_M[evals_M > threshold]
    n_zero_M = np.sum(evals_M <= threshold)

    log(f"  Total eigenvalues computed: {len(evals_M)}")
    log(f"  Zero eigenvalues (< {threshold}): {n_zero_M}")
    log(f"  Non-zero eigenvalues: {len(nonzero_M)}")

    # Report first 20 non-zero
    n_report = min(20, len(nonzero_M))
    log(f"\n  Lowest {n_report} non-zero Maxwell eigenvalues:")
    log(f"  {'n':>4s} {'mu_n':>14s} {'mu_n/mu_1':>14s} {'sqrt(mu_n/mu_1)':>16s}")
    log(f"  {'-'*4} {'-'*14} {'-'*14} {'-'*16}")

    maxwell_ratios = []
    for i in range(n_report):
        mu = nonzero_M[i]
        ratio = mu / nonzero_M[0] if nonzero_M[0] > 0 else 0
        sqrt_ratio = np.sqrt(ratio)
        log(f"  {i+1:>4d} {mu:>14.8f} {ratio:>14.6f} {sqrt_ratio:>16.6f}")
        maxwell_ratios.append({'n': i+1, 'eigenvalue': float(mu),
                               'ratio_to_first': float(ratio),
                               'sqrt_ratio': float(sqrt_ratio)})

    results['step2_maxwell'] = {
        'n_zero': int(n_zero_M),
        'eigenvalues': maxwell_ratios,
    }
    save(results)

    # ==================================================================
    # STEP 3: Compare Maxwell ratios to mass ratios
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: COMPARE MAXWELL RATIOS TO LEPTON MASSES")
    log(f"{'='*70}")

    targets = [
        ("muon/electron", M_MUON_ELECTRON),
        ("tau/electron", M_TAU_ELECTRON),
        ("tau/muon", M_TAU_MUON),
    ]

    log(f"\n  Target mass ratios:")
    for name, val in targets:
        log(f"    {name} = {val:.4f}")

    log(f"\n  Searching Maxwell eigenvalue ratios mu_j/mu_i for matches...")
    log(f"  (Both direct ratios and sqrt ratios, since mass ~ sqrt(eigenvalue))")

    best_matches = []
    if n_report < 2:
        log(f"  Not enough non-zero eigenvalues to compute ratios!")
        for tname, tval in targets:
            best_matches.append({'target': tname, 'target_val': tval,
                                 'i': 0, 'j': 0, 'ratio': 0, 'error': 1.0, 'type': 'none'})
    else:
        for tname, tval in targets:
            best = None
            for i in range(n_report):
                for j in range(i+1, n_report):
                    r = nonzero_M[j] / nonzero_M[i]
                    for rtype, rval in [('direct', r), ('sqrt', np.sqrt(r)), ('squared', r**2)]:
                        err = abs(rval - tval) / tval
                        if best is None or err < best['error']:
                            best = {'target': tname, 'target_val': tval,
                                    'i': i+1, 'j': j+1, 'ratio': float(rval),
                                    'error': float(err), 'type': rtype}
            best_matches.append(best)
            log(f"  {tname} = {tval:.4f}: best = mu_{best['j']}/mu_{best['i']} "
                f"({best['type']}) = {best['ratio']:.4f}, error = {best['error']*100:.2f}%")

    results['step3_maxwell_matches'] = best_matches
    save(results)

    # ==================================================================
    # STEP 4: Node Laplacian eigenvalues
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: NODE LAPLACIAN EIGENVALUES")
    log(f"{'='*70}")

    log(f"  Building node Laplacian ({Nn} x {Nn})...")
    L_node = build_node_laplacian(nbs, Nn)

    log(f"  Computing lowest 50 eigenvalues of -L...")
    t0 = time.time()
    neg_L = -L_node
    try:
        evals_L = eigsh(neg_L.astype(float), k=50, sigma=0.001, which='LM',
                        return_eigenvectors=False)
        evals_L = np.sort(np.abs(evals_L))
    except:
        evals_L = eigsh(neg_L.astype(float), k=50, which='SM',
                        return_eigenvectors=False)
        evals_L = np.sort(np.abs(evals_L))
    log(f"  Done in {time.time()-t0:.1f}s")

    nonzero_L = evals_L[evals_L > threshold]
    n_zero_L = np.sum(evals_L <= threshold)

    n_report_L = min(20, len(nonzero_L))
    log(f"\n  Lowest {n_report_L} non-zero node Laplacian eigenvalues:")
    log(f"  {'n':>4s} {'omega_n^2':>14s} {'ratio':>14s} {'sqrt(ratio)':>14s}")
    log(f"  {'-'*4} {'-'*14} {'-'*14} {'-'*14}")

    node_ratios = []
    for i in range(n_report_L):
        lam = nonzero_L[i]
        ratio = lam / nonzero_L[0] if nonzero_L[0] > 0 else 0
        log(f"  {i+1:>4d} {lam:>14.8f} {ratio:>14.6f} {np.sqrt(ratio):>14.6f}")
        node_ratios.append({'n': i+1, 'eigenvalue': float(lam),
                            'ratio': float(ratio), 'sqrt_ratio': float(np.sqrt(ratio))})

    # Search for mass ratio matches in node eigenvalues
    log(f"\n  Searching node Laplacian ratios for mass matches...")
    node_matches = []
    for tname, tval in targets:
        best = None
        for i in range(n_report_L):
            for j in range(i+1, n_report_L):
                r = nonzero_L[j] / nonzero_L[i]
                for rtype, rval in [('direct', r), ('sqrt', np.sqrt(r)), ('squared', r**2)]:
                    err = abs(rval - tval) / tval
                    if best is None or err < best['error']:
                        best = {'target': tname, 'target_val': tval,
                                'i': i+1, 'j': j+1, 'ratio': float(rval),
                                'error': float(err), 'type': rtype}
        node_matches.append(best)
        log(f"  {tname} = {tval:.4f}: best = lam_{best['j']}/lam_{best['i']} "
            f"({best['type']}) = {best['ratio']:.4f}, error = {best['error']*100:.2f}%")

    results['step4_node'] = {
        'n_zero': int(n_zero_L),
        'eigenvalues': node_ratios,
        'matches': node_matches,
    }
    save(results)

    # ==================================================================
    # STEP 5: Summary
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: SUMMARY")
    log(f"{'='*70}")

    log(f"\n  MAXWELL OPERATOR (link Laplacian, {N_links}x{N_links}):")
    log(f"  Zero modes: {n_zero_M} (pure gauge)")
    log(f"  Lowest non-zero: mu_1 = {nonzero_M[0]:.8f}")
    if n_report >= 2:
        log(f"  mu_2/mu_1 = {nonzero_M[1]/nonzero_M[0]:.6f}")
    if n_report >= 3:
        log(f"  mu_3/mu_1 = {nonzero_M[2]/nonzero_M[0]:.6f}")
    log(f"  Range: [{nonzero_M[0]:.6f}, {nonzero_M[min(19,len(nonzero_M)-1)]:.6f}]")

    log(f"\n  NODE LAPLACIAN ({Nn}x{Nn}):")
    log(f"  Zero modes: {n_zero_L}")
    log(f"  Lowest non-zero: lam_1 = {nonzero_L[0]:.8f}")

    log(f"\n  MASS RATIO MATCHES:")
    log(f"  {'Target':<20s} {'Maxwell best':>15s} {'Node best':>15s}")
    log(f"  {'-'*20} {'-'*15} {'-'*15}")
    for mm, nm in zip(best_matches, node_matches):
        log(f"  {mm['target']:<20s} {mm['ratio']:>10.2f} ({mm['error']*100:>4.1f}%) "
            f"{nm['ratio']:>10.2f} ({nm['error']*100:>4.1f}%)")

    any_match = any(m['error'] < 0.05 for m in best_matches + node_matches)
    log(f"\n  ANY ratio within 5% of a mass ratio? {'YES' if any_match else 'NO'}")
    if any_match:
        for m in best_matches + node_matches:
            if m['error'] < 0.05:
                log(f"    {m['target']}: {m['ratio']:.4f} ({m['type']}, "
                    f"modes {m['i']},{m['j']}, error {m['error']*100:.2f}%)")
    else:
        log(f"  The geometric eigenvalue ratios do NOT directly reproduce")
        log(f"  the charged lepton mass hierarchy.")
        log(f"  The ratios are O(1-10), not O(100-1000) as needed.")

    # Check degeneracy structure
    log(f"\n  DEGENERACY STRUCTURE (Maxwell):")
    if len(nonzero_M) >= 10:
        # Group by approximate value
        groups = []
        tol = 0.001
        current = [nonzero_M[0]]
        for i in range(1, min(20, len(nonzero_M))):
            if abs(nonzero_M[i] - current[0]) / current[0] < tol:
                current.append(nonzero_M[i])
            else:
                groups.append(current)
                current = [nonzero_M[i]]
        groups.append(current)

        for gi, g in enumerate(groups[:10]):
            log(f"    Level {gi+1}: mu = {g[0]:.8f}, degeneracy = {len(g)}")

    results['step5'] = {
        'any_match_5pct': any_match,
        'maxwell_mu1': float(nonzero_M[0]) if len(nonzero_M) > 0 else None,
        'node_lam1': float(nonzero_L[0]) if len(nonzero_L) > 0 else None,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
