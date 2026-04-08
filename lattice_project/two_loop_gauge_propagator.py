#!/usr/bin/env python3
"""
Two-Loop VP with Correct FCC Gauge Propagator
===============================================
The previous two-loop attempt used D(q) = 1/omega^2 (scalar propagator)
for the internal photon.  The CORRECT gauge propagator on FCC with
triangular plaquettes is a 12x12 tensor D_mu_nu(k) derived from the
Wilson plaquette action.  This script:

1. Derives the gauge kernel M_mu_nu(k) from the 8 triangular plaquettes
2. Adds Feynman gauge fixing to invert M
3. Compares D_tensor to D_scalar
4. Recomputes the two-loop self-energy and vertex correction with D_tensor
5. Checks whether the Ward-identity cancellation now works

The 12 link directions on FCC form 8 triangular plaquettes per cell.
Each plaquette contributes to M via:  M += f f^dagger
where f_mu(k) is the phase factor for link mu in that plaquette.
"""

import numpy as np
import json, os, time
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# =====================================================================
# CONSTANTS
# =====================================================================
E_SQ  = np.pi**2 / 108
TREE  = 432.0 / np.pi
ONELOOP = 861.0 / (2*np.pi)
ALPHA_EXP = 137.035999177
CONJ_D2 = np.pi**2 / 14**3
REQ_D2  = ALPHA_EXP - ONELOOP

NN = np.array([
    [ 1, 1, 0],[ 1,-1, 0],[-1, 1, 0],[-1,-1, 0],
    [ 1, 0, 1],[ 1, 0,-1],[-1, 0, 1],[-1, 0,-1],
    [ 0, 1, 1],[ 0, 1,-1],[ 0,-1, 1],[ 0,-1,-1],
], dtype=np.float64) / 2.0

_A1 = np.array([0,1,1])/2.; _A2 = np.array([1,0,1])/2.; _A3 = np.array([1,1,0])/2.
_vol = np.dot(_A1, np.cross(_A2, _A3))
B1 = 2*np.pi*np.cross(_A2,_A3)/_vol
B2 = 2*np.pi*np.cross(_A3,_A1)/_vol
B3 = 2*np.pi*np.cross(_A1,_A2)/_vol
BD = np.zeros((3, 12))
for i, b in enumerate([B1, B2, B3]):
    for mu in range(12):
        BD[i, mu] = np.dot(b, NN[mu])


# =====================================================================
# PART 1: TRIANGULAR PLAQUETTES AND GAUGE KERNEL
# =====================================================================

def find_triangles():
    """Find the 8 triangular plaquettes: triples (a,b,c) with d_a+d_b+d_c=0."""
    nn_map = {}
    for mu in range(12):
        nn_map[tuple(np.round(NN[mu]*2).astype(int))] = mu
    tris = []
    for a in range(12):
        for b in range(a+1, 12):
            dc = -(NN[a] + NN[b])
            key = tuple(np.round(dc*2).astype(int))
            if key in nn_map:
                c = nn_map[key]
                if c > b:
                    tris.append((a, b, c))
    return tris

TRIANGLES = find_triangles()


def gauge_kernel(kd, beta=1.0):
    """Compute the 12x12 gauge kernel M_mu_nu(k) from the Wilson action.

    For each triangle (a,b,c) with d_a+d_b+d_c = 0, the plaquette flux
    in momentum space is:
      F_tri(k) = A_a(k) + e^{ik.d_a} A_b(k) + e^{-ik.d_c} A_c(k)

    The quadratic action is S = (beta/2) sum_tri |F_tri|^2, giving:
      M_mu_nu(k) = beta * sum_{tri containing mu,nu} f*_mu(k) f_nu(k)

    where f_a=1, f_b=exp(ik.d_a), f_c=exp(-ik.d_c) for triangle (a,b,c).

    Parameters:
        kd: array of shape (12,) — the k.d_mu values for each direction
        beta: gauge coupling

    Returns: M as a 12x12 complex Hermitian matrix.
    """
    M = np.zeros((12, 12), dtype=complex)

    for a, b, c in TRIANGLES:
        # Phase factors for this triangle
        # f_a = 1, f_b = exp(i k.d_a), f_c = exp(-i k.d_c) = exp(i k.(d_a+d_b))
        f = np.zeros(12, dtype=complex)
        f[a] = 1.0
        f[b] = np.exp(1j * kd[a])
        f[c] = np.exp(1j * (kd[a] + kd[b]))  # = exp(-i k.d_c) since d_c=-(d_a+d_b)

        # M += beta * f^* f^T  (rank-1 outer product)
        M += beta * np.outer(np.conj(f), f)

    return M


def gauge_fixing_matrix(kd):
    """Feynman gauge-fixing matrix: (1/xi) L L^dagger with xi=1.

    The lattice divergence operator is:
      L_mu(k) = exp(i k.d_mu) - 1

    Gauge fixing adds L L^dagger to M.
    """
    L = np.zeros(12, dtype=complex)
    for mu in range(12):
        L[mu] = np.exp(1j * kd[mu]) - 1.0
    return np.outer(np.conj(L), L)


def compute_gauge_propagator(kd, beta=1.0):
    """Compute D_mu_nu(k) = [M(k) + gauge_fix(k)]^{-1}.

    Returns the 12x12 gauge propagator matrix.
    At k=0, M=0 and gauge_fix=0, so this is singular — return zeros.
    """
    M = gauge_kernel(kd, beta)
    GF = gauge_fixing_matrix(kd)
    Mtot = M + GF

    # Check if nearly singular
    if np.max(np.abs(Mtot)) < 1e-15:
        return np.zeros((12, 12), dtype=complex)

    try:
        # Use pseudo-inverse for robustness
        D = np.linalg.pinv(Mtot, rcond=1e-12)
        return D
    except np.linalg.LinAlgError:
        return np.zeros((12, 12), dtype=complex)


# =====================================================================
# GRID CONSTRUCTION
# =====================================================================

def build_grid(N):
    """Build 3D arrays on BZ grid."""
    t = np.arange(N, dtype=np.float64) / N
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')

    kd = np.zeros((12, N, N, N))
    for mu in range(12):
        kd[mu] = T1*BD[0,mu] + T2*BD[1,mu] + T3*BD[2,mu]

    w2 = np.zeros((N, N, N))
    for mu in range(12):
        w2 += 1.0 - np.cos(kd[mu])

    G = np.zeros_like(w2)
    mask = w2 > 1e-30
    G[mask] = 1.0 / w2[mask]

    return {'kd': kd, 'w2': w2, 'G': G, 'N': N, 'N3': N**3}


# =====================================================================
# PART 2-3: GAUGE PROPAGATOR ANALYSIS
# =====================================================================

def analyse_gauge_propagator(grid):
    """Compare gauge propagator D_mu_nu(k) to scalar D_scalar(k)."""
    log("  Analysing gauge propagator structure ...")
    kd, G, N = grid['kd'], grid['G'], grid['N']
    N3 = grid['N3']

    # Sample k-points along high-symmetry path
    # Gamma(0,0,0) -> X(0.5,0,0) -> W(0.5,0.25,0) -> L(0.5,0.5,0.5) -> Gamma
    n_pts = 50
    path_points = []
    path_labels = []

    # Gamma -> X: t1 from 0 to 0.5
    for i in range(n_pts):
        t = 0.5 * i / n_pts
        path_points.append((t, 0, 0))
    path_labels.append(('Gamma->X', 0, n_pts))

    # X -> W: t2 from 0 to 0.25
    for i in range(n_pts):
        t = 0.25 * i / n_pts
        path_points.append((0.5, t, 0))
    path_labels.append(('X->W', n_pts, 2*n_pts))

    # W -> L: parametric
    for i in range(n_pts):
        s = i / n_pts
        path_points.append((0.5, 0.25*(1+s), 0.5*s))
    path_labels.append(('W->L', 2*n_pts, 3*n_pts))

    results_path = []
    for t1, t2, t3 in path_points:
        kd_pt = np.array([t1*BD[0,mu] + t2*BD[1,mu] + t3*BD[2,mu] for mu in range(12)])
        w2_pt = sum(1.0 - np.cos(kd_pt[mu]) for mu in range(12))

        if w2_pt < 1e-15:
            results_path.append({'t': (t1,t2,t3), 'w2': 0, 'ratio_trace': 0,
                                  'M_rank': 0, 'D_trace': 0})
            continue

        D_scalar = 1.0 / w2_pt
        M = gauge_kernel(kd_pt)
        D_tensor = compute_gauge_propagator(kd_pt)

        # Trace of gauge propagator
        D_trace = np.real(np.trace(D_tensor))
        ratio = D_trace / (12 * D_scalar) if D_scalar > 0 else 0

        # Rank of M
        eigs = np.linalg.eigvalsh(np.real(M + M.conj().T)/2)
        rank = np.sum(np.abs(eigs) > 1e-10)

        results_path.append({
            't': (t1, t2, t3), 'w2': float(w2_pt),
            'D_scalar': float(D_scalar),
            'D_trace': float(D_trace),
            'ratio_trace': float(ratio),
            'M_rank': int(rank),
        })

    # Summary statistics
    ratios = [r['ratio_trace'] for r in results_path if r['w2'] > 1e-10]
    if ratios:
        log(f"    Tr(D_gauge) / (12 * D_scalar):")
        log(f"      mean = {np.mean(ratios):.6f}")
        log(f"      min  = {np.min(ratios):.6f}")
        log(f"      max  = {np.max(ratios):.6f}")
        log(f"      std  = {np.std(ratios):.6f}")

    # M rank distribution
    ranks = [r['M_rank'] for r in results_path if r['w2'] > 1e-10]
    log(f"    M(k) rank: min={min(ranks)}, max={max(ranks)}, "
        f"typical={int(np.median(ranks))}")

    # Detailed comparison at specific k-points
    log(f"\n    Sample gauge propagators:")
    for label, i in [("Gamma+eps", 1), ("X/2", n_pts//2), ("X", n_pts-1),
                      ("W", 2*n_pts-1), ("L", 3*n_pts-1)]:
        r = results_path[i]
        log(f"      {label:12s}: w2={r['w2']:.4f}  D_scal={r['D_scalar']:.4f}  "
            f"Tr(D)={r['D_trace']:.4f}  ratio={r['ratio_trace']:.4f}  rank={r['M_rank']}")

    return results_path, ratios


# =====================================================================
# PART 4: RECOMPUTE TWO-LOOP WITH CORRECT PROPAGATOR
# =====================================================================

def compute_self_energy_tensor(grid):
    """Compute scalar self-energy using the TENSOR gauge propagator.

    Sigma(k) = g^2 * sum_{mu,nu} (1/N3) sum_q V_mu(k,k-q) D_{mu,nu}(q)
               V_nu(k-q,k) G(k-q)

    With midpoint vertex: V_mu(k,k-q) ~ sin((k-q/2).d_mu)
    and photon propagator: D_{mu,nu}(q) from the Wilson action.

    This is expensive: O(N^3 * 12^2) per k-point.
    Use FFT where possible, but D_{mu,nu} varies with q.
    """
    log("  Computing self-energy with tensor gauge propagator ...")
    t0 = time.time()
    kd, G, N, N3 = grid['kd'], grid['G'], grid['N'], grid['N3']
    G2 = G * G

    # Strategy: precompute D_{mu,nu}(q) for ALL q on the grid,
    # then use FFT convolutions.
    # D is a 12x12 matrix at each q-point -> store as (12,12,N,N,N) array
    # Memory: 12*12*N^3*8 bytes.  N=64: 12*12*262144*8 = 290 MB. OK.
    # N=128: 12*12*2M*8 = 2.3 GB. Might be tight.

    log(f"    Precomputing D_mu_nu(q) on {N}^3 grid ...")
    t1 = time.time()

    # For memory efficiency, compute D_mu_mu (diagonal only) first
    # and the full tensor only where needed.

    # Actually, for the self-energy, the formula involves:
    # Sigma(k) = sum_{mu} (1/N3) sum_q sin^2((k-q/2).d_mu) * G(k-q) * D_{mu,mu}(q)
    #          + cross terms with D_{mu,nu} for mu != nu

    # For the DIAGONAL part (mu=nu): same as before but with D_{mu,mu}(q) instead of G(q)
    # For the OFF-DIAGONAL part: new

    # Let's first compute just the diagonal part and compare to the scalar result.

    # Precompute D_{mu,mu}(q) for each mu — store as (12, N, N, N)
    D_diag = np.zeros((12, N, N, N))
    # Also compute full trace and off-diagonal norms
    D_trace_arr = np.zeros((N, N, N))
    D_offdiag_norm = np.zeros((N, N, N))

    for i1 in range(N):
        for i2 in range(N):
            for i3 in range(N):
                kd_pt = np.array([kd[mu, i1, i2, i3] for mu in range(12)])
                w2_pt = sum(1.0 - np.cos(kd_pt[mu]) for mu in range(12))

                if w2_pt < 1e-15:
                    continue

                D = compute_gauge_propagator(kd_pt)
                for mu in range(12):
                    D_diag[mu, i1, i2, i3] = np.real(D[mu, mu])
                D_trace_arr[i1, i2, i3] = np.real(np.trace(D))

                # Off-diagonal Frobenius norm
                D_off = D.copy()
                np.fill_diagonal(D_off, 0)
                D_offdiag_norm[i1, i2, i3] = np.linalg.norm(D_off)

    log(f"    D precomputed in {time.time()-t1:.1f}s")
    log(f"    D_diag mean: {np.mean(D_diag[0][D_diag[0]>0]):.6f}")
    log(f"    D_offdiag_norm mean: {np.mean(D_offdiag_norm[D_offdiag_norm>0]):.6f}")
    log(f"    Ratio offdiag/diag: {np.mean(D_offdiag_norm[D_offdiag_norm>0])/np.mean(D_diag[0][D_diag[0]>0]):.4f}")

    # ── Sigma with DIAGONAL D only ──
    # This replaces G(q) -> D_{mu,mu}(q) in each direction
    log(f"    Computing Sigma_diag (diagonal D only) ...")

    Sigma_diag_bub = np.zeros((N, N, N))
    I1_gauge = np.zeros(12)

    for mu in range(12):
        # D_{mu,mu}(q) replaces G(q) in the convolution
        D_mu = D_diag[mu]
        FD = np.fft.fftn(D_mu)

        ckd = np.cos(kd[mu])
        skd = np.sin(kd[mu])

        # F0_mu = (G conv D_mu) not (G conv G)
        F0_mu = np.real(np.fft.ifftn(np.fft.fftn(G) * FD)) / N3

        Fc_mu = np.real(np.fft.ifftn(np.fft.fftn(ckd * G) * FD)) / N3
        Fs_mu = np.real(np.fft.ifftn(np.fft.fftn(skd * G) * FD)) / N3

        c2kd = np.cos(2 * kd[mu])
        s2kd = np.sin(2 * kd[mu])
        Sigma_diag_bub += 0.5 * (F0_mu - c2kd * Fc_mu - s2kd * Fs_mu)

        I1_gauge[mu] = np.sum(D_mu) / N3

    # Tadpole with gauge propagator: Sigma_tad = sum_mu cos(k.d_mu) * <D_{mu,mu}>
    Sigma_diag_tad = np.zeros((N, N, N))
    for mu in range(12):
        Sigma_diag_tad += np.cos(kd[mu]) * I1_gauge[mu]

    Sigma_diag = Sigma_diag_bub + Sigma_diag_tad

    log(f"    Sigma_diag(0) = {Sigma_diag[0,0,0]:.6f}")
    log(f"    mean(Sigma_diag) = {np.mean(Sigma_diag):.6f}")
    log(f"    I1_gauge (per dir): {I1_gauge[0]:.6f} (cf I1_scalar = {np.sum(G)/N3:.6f})")

    log(f"    ({time.time()-t0:.1f}s)")

    return Sigma_diag, D_diag, D_trace_arr, D_offdiag_norm, I1_gauge


def diagram_A_tensor(grid, Sigma):
    """Self-energy insertion with tensor-derived self-energy."""
    G, w2, kd, N3 = grid['G'], grid['w2'], grid['kd'], grid['N3']
    G2 = G * G; G3 = G2 * G

    sin2_sum = np.zeros_like(w2)
    cos_sum = np.zeros_like(w2)
    for mu in range(12):
        sin2_sum += np.sin(kd[mu])**2
        cos_sum  += np.cos(kd[mu])

    dPi = -2.0 * sin2_sum * G3 + cos_sum * G2
    Pi_A = np.sum(Sigma * dPi) / N3
    return float(Pi_A)


def diagram_B_tensor(grid, D_diag):
    """Vertex correction with diagonal gauge propagator D_{mu,mu}(q).

    delta_V_mu(k) = g^2 * sum_nu (1/N3) sum_p
        sin(k.d_nu) sin((k-p).d_mu) sin((k-p).d_nu) G^2(k-p) D_{nu,nu}(p)

    Conv_{mu,nu}(k) = IFFT(FFT(sin(kd_mu)*sin(kd_nu)*G^2) * FFT(D_{nu,nu})) / N3
    """
    log("  Computing vertex correction with tensor D ...")
    t0 = time.time()
    G, kd, N3, N = grid['G'], grid['kd'], grid['N3'], grid['N']
    G2 = G * G

    Pi_B_tri = 0.0
    for mu in range(12):
        s_mu = np.sin(kd[mu])
        delta_V_mu = np.zeros((N, N, N))
        for nu in range(12):
            s_nu = np.sin(kd[nu])
            h = s_mu * s_nu * G2
            # KEY CHANGE: use D_{nu,nu}(q) instead of G(q)
            FD_nu = np.fft.fftn(D_diag[nu])
            conv = np.real(np.fft.ifftn(np.fft.fftn(h) * FD_nu)) / N3
            delta_V_mu += s_nu * conv

        Pi_B_tri += 2 * E_SQ * np.sum(s_mu * delta_V_mu * G2) / N3

    log(f"    Pi_B_triangle (tensor D) = {Pi_B_tri:.10f}  ({time.time()-t0:.1f}s)")

    # Seagull with tensor D
    # delta_V_mu^sea = g^2 * cos(k.d_mu) * [(G conv D_{mu,mu})/N3]
    Pi_B_sea = 0.0
    for mu in range(12):
        FD_mu = np.fft.fftn(D_diag[mu])
        F0_mu = np.real(np.fft.ifftn(np.fft.fftn(G) * FD_mu)) / N3
        s2kd = np.sin(2 * kd[mu])
        Pi_B_sea += E_SQ * np.sum(s2kd * F0_mu * G2) / N3

    log(f"    Pi_B_seagull  (tensor D) = {Pi_B_sea:.10f}")
    Pi_B = float(Pi_B_tri + Pi_B_sea)
    log(f"    Pi_B_total    (tensor D) = {Pi_B:.10f}")

    return Pi_B, float(Pi_B_tri), float(Pi_B_sea)


# =====================================================================
# PART 5: MISSING DIAGRAMS ANALYSIS
# =====================================================================

def analyse_missing_diagrams():
    """Analyse what additional diagrams the triangular Wilson action produces."""
    log("\n  === PART 5: MISSING DIAGRAMS ANALYSIS ===")

    log("  Wilson action expanded to quartic order:")
    log("    S = beta * sum_tri [1 - cos(F_tri)]")
    log("    Quadratic: (beta/2) F^2  -> gauge propagator (already computed)")
    log("    Quartic:   -(beta/24) F^4  -> 4-gauge-boson vertex")
    log("  ")
    log("  The quartic vertex connects 4 gauge links from the SAME plaquette.")
    log("  For triangular plaquettes, all 4 links are from 3 directions.")
    log("  This gives 3 types of quartic vertex: (a,a,b,b), (a,a,b,c), (a,b,b,c)")
    log("  where a,b,c are the 3 edge directions of the triangle.")
    log("  ")
    log("  Additional two-loop VP diagrams from the quartic vertex:")
    log("    D1: 'figure-8' — quartic vertex with two gauge loops")
    log("    D2: 'sunset' — quartic vertex with one gauge loop + one scalar loop")
    log("    D3: 'double tadpole' — two gauge tadpoles from the quartic vertex")
    log("  ")
    log("  Power counting in 3D:")
    log("    Each gauge loop integral ~ integral d^3k / k^2 ~ Lambda (UV-finite, IR-finite)")
    log("    The quartic vertex is O(beta) ~ O(1/g^2)")
    log("    So D1, D2, D3 are O(g^2) contributions to the gauge self-energy")
    log("    (NOT to the scalar VP)")
    log("  ")
    log("  For the SCALAR VP at two loops:")
    log("    Only diagrams with exactly 2 scalar-gauge vertices contribute")
    log("    The quartic gauge vertex does NOT directly modify scalar VP")
    log("    It modifies the GAUGE propagator (gauge self-energy)")
    log("    This is a HIGHER-ORDER effect (g^2 correction to D)")
    log("  ")
    log("  Conclusion: at order g^4, the scalar VP has only 2 diagram classes:")
    log("    A (self-energy insertion) and B (vertex correction)")
    log("    Quartic gauge vertices enter at order g^6 or higher")

    return {
        'quartic_exists': True,
        'affects_scalar_VP_at_2loop': False,
        'enters_at_order': 'g^6 (three-loop for scalar VP)',
    }


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("TWO-LOOP VP WITH CORRECT FCC GAUGE PROPAGATOR")
    log("=" * 72)
    log(f"  g^2 = {E_SQ:.8f}")
    log(f"  Required delta_2 = {REQ_D2:.9f}")
    log(f"  Conjectured delta_2 = {CONJ_D2:.9f}")
    log(f"  FCC: 8 triangular plaquettes, 12 link directions")

    t_start = time.time()
    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Two-loop VP with correct FCC gauge propagator',
            'g_sq': E_SQ, 'required_delta2': REQ_D2, 'conjectured_delta2': CONJ_D2,
        },
        'triangles': TRIANGLES,
    }

    # ═══════════════════════════════════════════════
    # PART 1: Verify gauge kernel structure
    # ═══════════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PART 1: GAUGE KERNEL FROM WILSON ACTION")
    log(f"{'='*72}")

    log(f"  {len(TRIANGLES)} triangular plaquettes:")
    for i, (a,b,c) in enumerate(TRIANGLES):
        log(f"    {i}: ({a},{b},{c})  d_a={NN[a]*2}  d_b={NN[b]*2}  d_c={NN[c]*2}")

    # Test at a specific k-point
    kd_test = np.array([0.5*BD[0,mu] + 0.3*BD[1,mu] + 0.1*BD[2,mu] for mu in range(12)])
    M_test = gauge_kernel(kd_test)
    log(f"\n  M(k) at test point:")
    log(f"    Hermitian: {np.allclose(M_test, M_test.conj().T)}")
    eigs = np.sort(np.linalg.eigvalsh(np.real(M_test + M_test.conj().T)/2))
    log(f"    Eigenvalues: {eigs.round(4)}")
    log(f"    Rank: {np.sum(np.abs(eigs) > 1e-8)}")
    log(f"    Zero modes: {np.sum(np.abs(eigs) < 1e-8)} (expect >=1 from gauge inv.)")

    D_test = compute_gauge_propagator(kd_test)
    w2_test = sum(1.0 - np.cos(kd_test[mu]) for mu in range(12))
    D_scalar_test = 1.0 / w2_test
    log(f"\n  Propagator comparison at test point:")
    log(f"    D_scalar = 1/w2 = {D_scalar_test:.6f}")
    log(f"    Tr(D_gauge) = {np.real(np.trace(D_test)):.6f}")
    log(f"    Tr(D)/12 = {np.real(np.trace(D_test))/12:.6f}")
    log(f"    Ratio Tr(D)/(12*D_scal) = {np.real(np.trace(D_test))/(12*D_scalar_test):.6f}")
    log(f"    D_gauge diag[0] = {np.real(D_test[0,0]):.6f}")
    log(f"    D_gauge diag[5] = {np.real(D_test[5,5]):.6f}")

    results['gauge_kernel_test'] = {
        'rank': int(np.sum(np.abs(eigs) > 1e-8)),
        'eigenvalues': eigs.tolist(),
        'D_scalar': float(D_scalar_test),
        'D_trace': float(np.real(np.trace(D_test))),
    }

    # ═══════════════════════════════════════════════
    # PART 2-3: PROPAGATOR COMPARISON
    # ═══════════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PARTS 2-3: GAUGE vs SCALAR PROPAGATOR")
    log(f"{'='*72}")

    N_main = 64
    log(f"\n  Building grid N={N_main} ...")
    grid = build_grid(N_main)

    path_results, ratios = analyse_gauge_propagator(grid)
    results['propagator_comparison'] = {
        'ratio_mean': float(np.mean(ratios)) if ratios else 0,
        'ratio_std': float(np.std(ratios)) if ratios else 0,
        'ratio_min': float(np.min(ratios)) if ratios else 0,
        'ratio_max': float(np.max(ratios)) if ratios else 0,
    }

    # ═══════════════════════════════════════════════
    # PART 4: RECOMPUTE TWO-LOOP WITH TENSOR D
    # ═══════════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PART 4: TWO-LOOP WITH TENSOR GAUGE PROPAGATOR")
    log(f"{'='*72}")

    grid_results = {}

    for N in [64]:  # Start with N=64 only due to memory
        log(f"\n  --- N = {N} ---")
        if N != N_main:
            grid = build_grid(N)

        # One-loop reference
        I1 = np.sum(grid['G']) / grid['N3']
        G2_arr = grid['G']**2
        bub1 = sum(np.sum(np.sin(grid['kd'][mu])**2 * G2_arr) for mu in range(12)) / grid['N3']
        tad1 = -sum(np.sum(np.cos(grid['kd'][mu]) * grid['G']) for mu in range(12)) / grid['N3']
        Pi1 = bub1 + tad1
        log(f"  One-loop: I1={I1:.8f}  Pi1={Pi1:.8f}")

        # Self-energy with tensor D (diagonal approximation)
        Sigma_tensor, D_diag, D_trace, D_offdiag, I1_gauge = compute_self_energy_tensor(grid)

        # Diagram A
        log(f"\n  Diagram A (self-energy insertion):")
        # A with SCALAR self-energy (for comparison)
        FG = np.fft.fftn(grid['G'])
        F0 = np.real(np.fft.ifftn(FG * FG)) / grid['N3']
        Sig_bub_s = np.zeros((N,N,N))
        for mu in range(12):
            ckd = np.cos(grid['kd'][mu]); skd = np.sin(grid['kd'][mu])
            Fc = np.real(np.fft.ifftn(np.fft.fftn(ckd*grid['G'])*FG))/grid['N3']
            Fs = np.real(np.fft.ifftn(np.fft.fftn(skd*grid['G'])*FG))/grid['N3']
            Sig_bub_s += 0.5*(F0 - np.cos(2*grid['kd'][mu])*Fc - np.sin(2*grid['kd'][mu])*Fs)
        Sig_tad_s = (12.0 - grid['w2']) * I1
        Sigma_scalar = Sig_bub_s + Sig_tad_s
        Pi_A_scalar = diagram_A_tensor(grid, Sigma_scalar)
        log(f"    Pi_A (scalar D): {Pi_A_scalar:.8f}")

        # A with TENSOR self-energy
        Pi_A_tensor = diagram_A_tensor(grid, Sigma_tensor)
        log(f"    Pi_A (tensor D): {Pi_A_tensor:.8f}")
        log(f"    Ratio tensor/scalar: {Pi_A_tensor/Pi_A_scalar:.6f}" if Pi_A_scalar != 0 else "")

        # Diagram B
        log(f"\n  Diagram B (vertex correction):")
        # B with scalar D (for comparison)
        Pi_B_scalar = 0.0
        FG = np.fft.fftn(grid['G'])
        G2 = grid['G']**2
        for mu in range(12):
            s_mu = np.sin(grid['kd'][mu])
            dV = np.zeros((N,N,N))
            for nu in range(12):
                s_nu = np.sin(grid['kd'][nu])
                h = s_mu * s_nu * G2
                conv = np.real(np.fft.ifftn(np.fft.fftn(h) * FG)) / grid['N3']
                dV += s_nu * conv
            Pi_B_scalar += 2*E_SQ * np.sum(s_mu * dV * G2) / grid['N3']
        log(f"    Pi_B (scalar D): {Pi_B_scalar:.8f}")

        # B with tensor D
        Pi_B_tensor, Pi_B_tri_t, Pi_B_sea_t = diagram_B_tensor(grid, D_diag)
        log(f"    Pi_B (tensor D): {Pi_B_tensor:.8f}")
        log(f"    Ratio tensor/scalar: {Pi_B_tensor/Pi_B_scalar:.4f}" if Pi_B_scalar != 0 else "")

        # Cancellation check
        Pi_AB_scalar = Pi_A_scalar + Pi_B_scalar
        Pi_AB_tensor = Pi_A_tensor + Pi_B_tensor

        log(f"\n  === CANCELLATION CHECK ===")
        log(f"    Scalar D:")
        log(f"      Pi_A = {Pi_A_scalar:+.8f}")
        log(f"      Pi_B = {Pi_B_scalar:+.8f}")
        log(f"      A+B  = {Pi_AB_scalar:+.8f}  |A+B|/|A| = {abs(Pi_AB_scalar)/abs(Pi_A_scalar):.6f}")
        log(f"    Tensor D:")
        log(f"      Pi_A = {Pi_A_tensor:+.8f}")
        log(f"      Pi_B = {Pi_B_tensor:+.8f}")
        log(f"      A+B  = {Pi_AB_tensor:+.8f}  |A+B|/|A| = {abs(Pi_AB_tensor)/abs(Pi_A_tensor):.6f}")

        delta2_tensor = 2 * Pi_AB_tensor
        log(f"\n    delta_2 (tensor) = {delta2_tensor:+.10f}")
        log(f"    Required:          {REQ_D2:+.10f}")
        log(f"    Conjectured:       {CONJ_D2:+.10f}")

        grid_results[str(N)] = {
            'N': N, 'Pi1': float(Pi1),
            'Sigma_tensor_0': float(Sigma_tensor[0,0,0]),
            'Sigma_scalar_0': float(Sigma_scalar[0,0,0]),
            'Pi_A_scalar': Pi_A_scalar,
            'Pi_A_tensor': Pi_A_tensor,
            'Pi_B_scalar': Pi_B_scalar,
            'Pi_B_tensor': Pi_B_tensor,
            'Pi_AB_scalar': Pi_AB_scalar,
            'Pi_AB_tensor': Pi_AB_tensor,
            'cancel_scalar': abs(Pi_AB_scalar)/abs(Pi_A_scalar),
            'cancel_tensor': abs(Pi_AB_tensor)/abs(Pi_A_tensor),
            'delta2_tensor': delta2_tensor,
            'I1_gauge': I1_gauge.tolist(),
        }

    results['grid_results'] = grid_results

    # ═══════════════════════════════════════════════
    # PART 5: MISSING DIAGRAMS
    # ═══════════════════════════════════════════════
    log(f"\n{'='*72}")
    missing = analyse_missing_diagrams()
    results['missing_diagrams'] = missing

    # ═══════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════
    log(f"\n{'='*72}")
    log("SUMMARY")
    log(f"{'='*72}")

    gr = grid_results.get('64', {})
    if gr:
        log(f"\n  {'':>30s} {'Scalar D':>14s} {'Tensor D':>14s}")
        log(f"  {'-'*30} {'-'*14} {'-'*14}")
        log(f"  {'Pi_A (self-energy)':>30s} {gr['Pi_A_scalar']:>+14.6f} {gr['Pi_A_tensor']:>+14.6f}")
        log(f"  {'Pi_B (vertex)':>30s} {gr['Pi_B_scalar']:>+14.6f} {gr['Pi_B_tensor']:>+14.6f}")
        log(f"  {'Pi_A + Pi_B':>30s} {gr['Pi_AB_scalar']:>+14.6f} {gr['Pi_AB_tensor']:>+14.6f}")
        log(f"  {'|A+B|/|A|':>30s} {gr['cancel_scalar']:>14.6f} {gr['cancel_tensor']:>14.6f}")
        log(f"  {'delta_2 = 2*(A+B)':>30s} {2*gr['Pi_AB_scalar']:>+14.6f} {gr['delta2_tensor']:>+14.6f}")

    log(f"\n  Required delta_2:   {REQ_D2:+.9f}")
    log(f"  Conjectured delta_2: {CONJ_D2:+.9f}")

    cancel = gr.get('cancel_tensor', 1) if gr else 1
    if cancel < 0.1:
        log(f"\n  RESULT: Strong cancellation with tensor D ({cancel:.4f})")
        log(f"  The correct gauge propagator SOLVES the cancellation problem!")
    elif cancel < 0.5:
        log(f"\n  RESULT: Partial cancellation with tensor D ({cancel:.4f})")
        log(f"  Tensor propagator helps but cancellation is incomplete.")
    else:
        log(f"\n  RESULT: No significant cancellation even with tensor D ({cancel:.4f})")
        log(f"\n  DIAGNOSIS: The lack of cancellation means either:")
        log(f"    (a) The vertex correction formula needs the FULL off-diagonal")
        log(f"        D_mu_nu, not just the diagonal D_mu_mu")
        log(f"    (b) The midpoint vertex structure in the self-energy does not")
        log(f"        match the vertex correction (Ward identity violated)")
        log(f"    (c) The cancellation occurs at finite q (in dPi/dq^2),")
        log(f"        not at q=0; the two-loop Pi(0) is genuinely IR-divergent")
        log(f"    (d) Additional diagrams from the lattice-specific structure")
        log(f"        (e.g. gauge self-energy dressing) are needed")
        log(f"  ")
        log(f"  The most likely resolution is (c): in 3D lattice QED, the VP")
        log(f"  at q=0 includes an IR-divergent 'photon mass' that must be")
        log(f"  subtracted.  The physical coupling correction comes from the")
        log(f"  q^2 coefficient of Pi(q), not from Pi(0) itself.")

    # Save
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            v = float(obj)
            return None if (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return jsonify(obj.tolist())
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    results['grid_results'] = grid_results
    results['runtime_s'] = time.time() - t_start
    path = os.path.join('lattice_project', 'results', 'two_loop_gauge_propagator.json')
    with open(path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
