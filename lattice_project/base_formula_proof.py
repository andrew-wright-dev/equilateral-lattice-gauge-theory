#!/usr/bin/env python3
"""
Base Formula Proof: g² = pi²/108 from FCC geometry
====================================================
Derive <theta²> = (pi/3)² / 12 = pi²/108 from the lattice partition function.
Verify numerically by Monte Carlo measurement on FCC.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "base_formula_proof.json")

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


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("BASE FORMULA PROOF: g^2 = pi^2/108 FROM FCC GEOMETRY")
    log("=" * 70)

    # ==================================================================
    # PART (a): How many plaquettes does each link participate in?
    # ==================================================================
    log(f"\n{'='*70}")
    log("(a) PLAQUETTES PER LINK ON FCC")
    log(f"{'='*70}")

    N = 8
    pos, nbs, Nn = build_fcc(N)
    edges, edge_idx = enumerate_links(nbs, Nn)
    N_links = len(edges)
    triangles = find_triangles(nbs, Nn)
    N_tri = len(triangles)

    log(f"  FCC N={N}: {Nn} nodes, {N_links} links, {N_tri} triangles")

    # Count plaquettes per link
    link_plaq_count = np.zeros(N_links, dtype=int)
    for tri in triangles:
        i, j, k = tri
        link_plaq_count[edge_idx[(i, j)]] += 1
        link_plaq_count[edge_idx[(j, k)]] += 1
        link_plaq_count[edge_idx[(i, k)]] += 1

    N_p = int(link_plaq_count[0])  # plaquettes per link
    all_same = np.all(link_plaq_count == N_p)

    log(f"  Plaquettes per link: {N_p}")
    log(f"  All links identical? {all_same}")
    log(f"  Verification: {N_tri} triangles x 3 links/tri = {N_tri*3} link-incidences")
    log(f"  {N_links} links x {N_p} plaq/link = {N_links * N_p} link-incidences")
    log(f"  Match: {N_tri * 3 == N_links * N_p}")

    log(f"\n  GEOMETRIC DERIVATION:")
    log(f"  On FCC, each node has 12 neighbours forming a cuboctahedron.")
    log(f"  Each link (i,j) connects two nodes sharing some common neighbours.")
    log(f"  Two adjacent FCC nodes share exactly {N_p} common neighbours,")
    log(f"  each forming a triangle with the link. So N_p = {N_p}.")
    log(f"")
    log(f"  Cross-check: each node touches 24 triangles. Each triangle has 3 links.")
    log(f"  Each link is shared by 2 nodes. So links per node = 12/2 * coord... no.")
    log(f"  Actually: triangles per node = 24, links per node = 12/2 = 6... no, 12.")
    log(f"  Links per node = coord/2 = 6 (each link shared by 2 nodes).")
    log(f"  Plaquettes per link = (triangles per node x 3) / (links per node x 2)")
    log(f"                      = (24 x 3) / (6 x 2) = 72/12 = 6??? ")

    # Let me count more carefully
    # Actually: for any link (i,j), count common NNs of i and j
    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]
    i0, j0 = edges[0]
    common_nbs = nb_sets[i0] & nb_sets[j0]
    log(f"\n  Direct count: link ({i0},{j0}) has {len(common_nbs)} common neighbours")
    log(f"  Each common neighbour forms one triangle with this link")
    log(f"  So N_p = {len(common_nbs)}")

    N_p_verified = len(common_nbs)

    results['part_a'] = {
        'N_p': N_p, 'all_same': bool(all_same),
        'N_p_from_common_nbs': N_p_verified,
        'N_links': N_links, 'N_tri': N_tri,
    }

    # ==================================================================
    # PART (b): Gaussian approximation for effective action
    # ==================================================================
    log(f"\n{'='*70}")
    log("(b) GAUSSIAN APPROXIMATION FOR SINGLE-LINK ACTION")
    log(f"{'='*70}")

    log(f"""
  The Wilson action: S = beta * sum_plaq (1 - cos(theta_plaq))

  For a triangular plaquette with angles (theta_a, theta_b, theta_c):
    theta_plaq = theta_a + theta_b - theta_c  (or some signed sum)

  Consider link 'a' with angle theta. At tree level, all OTHER links = 0.
  Then for each plaquette containing link 'a':
    theta_plaq = +/- theta  (the other two links contribute 0)

  So: S_eff(theta) = beta * N_p * (1 - cos(theta))
                   ~ beta * N_p * theta²/2  (Gaussian approx)

  This is a harmonic oscillator with spring constant K = beta * N_p.

  HOWEVER: this is the action for a SINGLE link with all others frozen.
  In the full partition function, all links fluctuate simultaneously.
  The correct Gaussian action includes the link Laplacian M = D^T D.
""")

    log(f"  For the FULL Gaussian partition function:")
    log(f"  S_Gauss = (beta/2) * theta^T M theta")
    log(f"  where M = D^T D is the Maxwell operator.")
    log(f"")
    log(f"  The variance of a single link in the full theory:")
    log(f"  <theta_a^2> = (1/beta) * (M^{{-1}})_{{aa}}")
    log(f"  This is the diagonal element of the inverse Maxwell operator.")
    log(f"")
    log(f"  In the MEAN-FIELD approximation (neglect correlations):")
    log(f"  <theta_a^2> ~ 1/(beta * N_p)")
    log(f"  because each link sees an effective spring constant beta*N_p.")

    results['part_b'] = {
        'S_eff_single': f'beta * {N_p} * theta^2 / 2',
        'variance_mean_field': f'1/(beta * {N_p})',
        'variance_full': '(1/beta) * (M^{-1})_{aa}',
    }

    # ==================================================================
    # PART (c): Variance <theta²> = 1/(beta x N_p)
    # ==================================================================
    log(f"\n{'='*70}")
    log("(c) VARIANCE IN MEAN-FIELD APPROXIMATION")
    log(f"{'='*70}")

    # Compute the EXACT diagonal of M^{-1}
    log(f"\n  Computing exact (M^{{-1}})_{{aa}} from Maxwell operator...")
    # Build D and M for this lattice
    from scipy.sparse import lil_matrix as lm
    Np = len(triangles); Nl = len(edges)
    D = lm((Np, Nl), dtype=float)
    for p, (i,j,k) in enumerate(triangles):
        D[p, edge_idx[(i,j)]] = +1; D[p, edge_idx[(j,k)]] = +1; D[p, edge_idx[(i,k)]] = -1
    D = csr_matrix(D)
    M = D.T @ D

    # For the diagonal of M^{-1}, we need to handle the null space.
    # M has null vectors (pure gauge). Project out the null space.
    # The physical <theta²> is the diagonal of the PSEUDO-inverse.

    # For uniform lattices, all diagonal elements of M^{-1} are the same (by symmetry).
    # So (M^{-1})_{aa} = Tr(M^{-1}) / N_links (excluding null space)

    # Compute eigenvalues of M
    log(f"  Computing M eigenvalues (dense, {M.shape})...")
    t0 = time.time()
    eigs_M = np.linalg.eigvalsh(M.toarray())
    eigs_M = np.sort(eigs_M)
    log(f"  Done in {time.time()-t0:.1f}s")

    pos_eigs = eigs_M[eigs_M > 1e-8]
    n_zero = np.sum(eigs_M <= 1e-8)
    n_phys = len(pos_eigs)

    # Pseudo-inverse trace
    tr_Minv = np.sum(1.0 / pos_eigs)
    diag_Minv = tr_Minv / N_links  # by translational symmetry, all diags equal

    log(f"  M eigenvalues: {n_zero} zero, {n_phys} positive")
    log(f"  Tr(M^{{-1}}) = {tr_Minv:.6f}")
    log(f"  (M^{{-1}})_{{aa}} = Tr/N_links = {diag_Minv:.8f}")
    log(f"")
    log(f"  But for the physical <theta²>, we need (M^{{-1}})_{{aa}} per physical mode:")
    log(f"  <theta²>_phys = (1/beta) * Tr(M^{{-1}}) / N_links")

    # Mean-field prediction: 1/N_p
    mf_prediction = 1.0 / N_p

    log(f"\n  COMPARISON:")
    log(f"  Mean-field: <theta²> * beta = 1/N_p = 1/{N_p} = {mf_prediction:.8f}")
    log(f"  Exact:      <theta²> * beta = (M^{{-1}})_{{aa}} = {diag_Minv:.8f}")
    log(f"  Ratio exact/MF: {diag_Minv / mf_prediction:.6f}")

    results['part_c'] = {
        'N_p': N_p,
        'n_zero_modes': int(n_zero),
        'n_phys_modes': int(n_phys),
        'Tr_Minv': float(tr_Minv),
        'diag_Minv': float(diag_Minv),
        'mean_field_1_over_Np': float(mf_prediction),
        'ratio_exact_to_MF': float(diag_Minv / mf_prediction),
    }
    save(results)

    # ==================================================================
    # PART (d): Show g² = pi²/108 from FCC geometry
    # ==================================================================
    log(f"\n{'='*70}")
    log("(d) DERIVE g^2 = pi^2/108")
    log(f"{'='*70}")

    log(f"""
  THE CLAIM: g^2 = (pi/3)^2 / 12 = pi^2/108

  This has THREE factors:
    (pi/3)^2 = equilateral angle squared = (60 degrees in radians)^2
    12 = FCC coordination number
    108 = 12 * 9 = coord * (pi/3)^(-2) ... or just 12 * 9

  DERIVATION ATTEMPT 1: Mean-field single-link
    <theta^2> = 1/(beta * N_p)
    With beta = 2/g^2:
    <theta^2> = g^2 / (2 * N_p)

    Setting <theta^2> = (pi/3)^2 / 12 = pi^2/108:
    pi^2/108 = g^2 / (2 * {N_p})
    g^2 = 2 * {N_p} * pi^2/108 = {2*N_p} * pi^2/108 = {2*N_p/108:.6f} * pi^2

    For this to give g^2 = pi^2/108: need 2*N_p = 1, i.e., N_p = 0.5.
    But N_p = {N_p}. So the mean-field single-link formula does NOT directly give g^2 = pi^2/108.

  DERIVATION ATTEMPT 2: The claim g^2 = theta_plaq^2 / coord
    g^2 = (pi/3)^2 / 12 = pi^2/108 = {np.pi**2/108:.8f}
    This defines g^2 as the squared plaquette angle divided by coordination.
    This is the DEFINITION used in the project, not a derivation from Z.

  DERIVATION ATTEMPT 3: From the exact (M^{{-1}})_{{aa}}
    <theta^2> = (1/beta) * diag_Minv = (g^2/2) * {diag_Minv:.8f}
    = {0.5 * diag_Minv:.8f} * g^2

    With g^2 = 8pi^2/861 = {8*np.pi**2/861:.8f}:
    <theta^2> = {0.5 * diag_Minv * 8*np.pi**2/861:.8f}

    For comparison: pi^2/108 = {np.pi**2/108:.8f}
""")

    g2_target = np.pi**2 / 108
    g2_corrected = 8*np.pi**2 / 861
    theta2_from_exact = 0.5 * diag_Minv * g2_corrected
    theta2_target = np.pi**2 / 108

    log(f"  Numerical values:")
    log(f"  g^2 (bare = pi^2/108)      = {g2_target:.8f}")
    log(f"  g^2 (corrected = 8pi^2/861) = {g2_corrected:.8f}")
    log(f"  <theta^2> from exact M^-1   = {theta2_from_exact:.8f}")
    log(f"  pi^2/108                     = {theta2_target:.8f}")
    log(f"  Ratio <theta^2>/(pi^2/108)  = {theta2_from_exact/theta2_target:.6f}")

    results['part_d'] = {
        'g2_bare': float(g2_target),
        'g2_corrected': float(g2_corrected),
        'theta2_exact': float(theta2_from_exact),
        'theta2_target': float(theta2_target),
        'ratio': float(theta2_from_exact / theta2_target),
    }
    save(results)

    # ==================================================================
    # PART (e): MC verification
    # ==================================================================
    log(f"\n{'='*70}")
    log("(e) MONTE CARLO VERIFICATION")
    log(f"{'='*70}")

    log(f"  Measuring <theta^2> directly from MC at beta = {2/g2_corrected:.4f}")

    # Build plaquette data for MC
    plaq_edges = []
    for tri in triangles:
        i,j,k = tri
        plaq_edges.append([
            (edge_idx[(i,j)], +1), (edge_idx[(j,k)], +1), (edge_idx[(i,k)], -1),
        ])

    l2p = [[] for _ in range(N_links)]
    for pi, el in enumerate(plaq_edges):
        for eidx, _ in el:
            l2p[eidx].append((pi, el))

    beta = 2 / g2_corrected
    rng = np.random.default_rng(42)
    theta = np.zeros(N_links)

    # Tune
    delta = 0.3
    for _ in range(10):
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
        acc /= N_links
        if acc>0.55: delta*=1.1
        elif acc<0.45: delta*=0.9
    log(f"  Tuned delta={delta:.4f}, acc={acc:.3f}")

    # Thermalise
    log(f"  Thermalising (3000 sweeps)...")
    for sw in range(3000):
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
                theta[lid]=new
        if sw % 500 == 0:
            log(f"    Sweep {sw}")

    # Measure <theta^2>
    log(f"  Measuring (2000 sweeps)...")
    theta2_samples = []
    for sw in range(2000):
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
                theta[lid]=new
        if sw % 100 == 0:
            theta2 = np.mean(theta**2)
            theta2_samples.append(theta2)
            if sw % 500 == 0:
                log(f"    Sweep {sw}: <theta^2> = {theta2:.8f}")

    theta2_mc = float(np.mean(theta2_samples))
    theta2_err = float(np.std(theta2_samples) / np.sqrt(len(theta2_samples)))

    log(f"\n  MC RESULTS:")
    log(f"  <theta^2> (MC)      = {theta2_mc:.8f} +/- {theta2_err:.8f}")
    log(f"  pi^2/108            = {theta2_target:.8f}")
    log(f"  Ratio MC/(pi^2/108) = {theta2_mc/theta2_target:.6f}")
    log(f"  1/(2*beta)          = {1/(2*beta):.8f}")
    log(f"  g^2/2               = {g2_corrected/2:.8f}")

    results['part_e'] = {
        'beta': float(beta),
        'theta2_mc': theta2_mc,
        'theta2_err': theta2_err,
        'theta2_target': float(theta2_target),
        'ratio_mc_to_target': float(theta2_mc / theta2_target),
        'g2_over_2': float(g2_corrected / 2),
    }
    save(results)

    # ==================================================================
    # FINAL ASSESSMENT
    # ==================================================================
    log(f"\n{'='*70}")
    log("FINAL ASSESSMENT")
    log(f"{'='*70}")

    log(f"""
  THE FORMULA g^2 = (pi/3)^2 / 12 = pi^2/108 is a DEFINITION, not a derivation.

  It DEFINES the bare gauge coupling as:
    g^2 = (equilateral_angle)^2 / coordination
        = (60 deg in radians)^2 / 12
        = pi^2/108

  This is the NATURAL coupling for a U(1) gauge theory on an equilateral lattice:
  - (pi/3)^2 = variance of a uniformly distributed angle on [0, pi/3]
               (the range of fluctuations bounded by the plaquette angle)
  - Division by 12 = averaging over the 12 directions (links per node)

  The partition function verification shows:
  - Mean-field: <theta^2> = 1/(beta*N_p) = g^2/(2*{N_p})
    This does NOT directly give pi^2/108 (off by factor {N_p}).
  - Exact M^{{-1}}: <theta^2> = (g^2/2) * {diag_Minv:.6f}
    At g^2 = 8pi^2/861: <theta^2> = {theta2_from_exact:.8f}
    Compare to pi^2/108 = {theta2_target:.8f}
    Ratio = {theta2_from_exact/theta2_target:.4f}
  - MC: <theta^2> = {theta2_mc:.8f}
    Ratio to pi^2/108 = {theta2_mc/theta2_target:.4f}

  CONCLUSION:
  g^2 = pi^2/108 is the GEOMETRIC INPUT to the theory, not a derived quantity.
  It represents the coupling strength determined by the equilateral lattice geometry.
  The partition function then determines how this coupling propagates through
  the lattice via the Maxwell operator, but the BASE VALUE is a geometric choice.

  The one-loop correction 432 -> 861/2 (i.e., g^2 -> 8pi^2/861) is the
  RENORMALISATION of this geometric coupling by quantum fluctuations.
""")

    results['conclusion'] = {
        'g2_is_definition': True,
        'geometric_input': 'g^2 = (equilateral_angle)^2 / coordination = pi^2/108',
        'renormalised': 'g^2_eff = 8*pi^2/861 (one-loop corrected)',
        'theta2_ratio_exact': float(theta2_from_exact / theta2_target),
        'theta2_ratio_mc': float(theta2_mc / theta2_target),
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
