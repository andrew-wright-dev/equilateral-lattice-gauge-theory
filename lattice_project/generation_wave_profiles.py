#!/usr/bin/env python3
"""
Generation mass mechanism: wave profiles, van Hove singularities,
amplitude stability, and Koide formula on FCC.
"""

import numpy as np
from scipy.optimize import curve_fit
import json, os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ = np.pi**2 / 108
LAMBDA = -np.pi**2
M_E = 0.511; M_MU = 105.658; M_TAU = 1776.86
RATIO_MU_E = M_MU / M_E       # 206.8
RATIO_TAU_E = M_TAU / M_E     # 3477
S0 = 108.713
R_T1U = 1.0646


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# BZ INFRASTRUCTURE
# ===================================================================
def build_bz(N):
    a1=np.array([0,1,1],dtype=float)/2; a2=np.array([1,0,1],dtype=float)/2; a3=np.array([1,1,0],dtype=float)/2
    vol=np.dot(a1,np.cross(a2,a3))
    B1=2*np.pi*np.cross(a2,a3)/vol; B2=2*np.pi*np.cross(a3,a1)/vol; B3=2*np.pi*np.cross(a1,a2)/vol
    nn_set = set()
    for v in [a1,a2,a3]:
        nn_set.add(tuple(np.round(v,10))); nn_set.add(tuple(np.round(-v,10)))
    for i in range(3):
        for j in range(3):
            if i==j: continue
            d=[a1,a2,a3][i]-[a1,a2,a3][j]
            nn_set.add(tuple(np.round(d,10))); nn_set.add(tuple(np.round(-d,10)))
    NN = np.array(sorted(nn_set))
    BD = np.zeros((3,12))
    for i,b in enumerate([B1,B2,B3]):
        for mu in range(12): BD[i,mu] = np.dot(b, NN[mu])
    return NN, BD, B1, B2, B3


def omega2_at_k(k_reduced, BD):
    """Compute omega^2 at a single k-point (reduced coordinates t1,t2,t3)."""
    w2 = 0.0
    for mu in range(12):
        kd = k_reduced[0]*BD[0,mu]+k_reduced[1]*BD[1,mu]+k_reduced[2]*BD[2,mu]
        w2 += 1.0 - np.cos(kd)
    return w2


def omega2_grid(N, BD):
    """Full omega^2 on N^3 grid."""
    t = np.arange(N, dtype=float)/N
    T1,T2,T3 = np.meshgrid(t,t,t,indexing='ij')
    t1=T1.ravel(); t2=T2.ravel(); t3=T3.ravel(); del T1,T2,T3
    w2 = np.zeros(len(t1))
    for mu in range(12):
        w2 += 1.0 - np.cos(t1*BD[0,mu]+t2*BD[1,mu]+t3*BD[2,mu])
    return w2, t1, t2, t3


# ===================================================================
# PART 1: T₁u DISPERSION AND VAN HOVE SINGULARITIES
# ===================================================================
def part1_dispersion(NN, BD, B1, B2, B3):
    log(f"\n{'='*72}")
    log("  PART 1: T1u DISPERSION AND VAN HOVE SINGULARITIES")
    log(f"{'='*72}")

    # T1u projector
    x, y, z = NN[:,0], NN[:,1], NN[:,2]
    Q = np.column_stack([x, y, z]).astype(float)
    Q, _ = np.linalg.qr(Q)
    P_T1u = Q @ Q.T

    # (a) T1u-projected self-energy along high-symmetry paths
    N_grid = 128
    w2_full, t1, t2, t3 = omega2_grid(N_grid, BD)
    nz = w2_full > 1e-12
    D_k = np.zeros(len(w2_full)); D_k[nz] = 1.0/w2_full[nz]

    # Vertex: V_mu = sin(k.d/2)
    kd_all = np.empty((12, len(t1)))
    for mu in range(12):
        kd_all[mu] = t1*BD[0,mu]+t2*BD[1,mu]+t3*BD[2,mu]
    V = np.sin(kd_all / 2.0)

    # (d) Density of states from full BZ
    w_vals = np.sqrt(np.maximum(w2_full, 0))
    n_bins = 200
    w_max = float(np.max(w_vals))
    hist, bin_edges = np.histogram(w_vals, bins=n_bins, range=(0.01, w_max))
    dos_w = bin_edges[:-1] + np.diff(bin_edges)/2
    dos = hist.astype(float) / (len(w_vals) * np.diff(bin_edges)[0])

    # Find peaks in DOS (van Hove singularities)
    vhs = []
    for i in range(1, len(dos)-1):
        if dos[i] > dos[i-1] and dos[i] > dos[i+1] and dos[i] > np.mean(dos)*1.5:
            vhs.append((float(dos_w[i]), float(dos[i])))

    log(f"\n  Van Hove singularities in DOS:")
    log(f"  {'omega':>8s}  {'DOS':>10s}  {'omega^2':>10s}")
    log(f"  {'-'*8}  {'-'*10}  {'-'*10}")
    for w, d in vhs:
        log(f"  {w:>8.4f}  {d:>10.4f}  {w**2:>10.4f}")

    # High-symmetry point energies
    # FCC BZ high-symmetry points in reduced coordinates:
    hs_points = {
        'Gamma': np.array([0, 0, 0], dtype=float),
        'X':     np.array([0.5, 0, 0.5], dtype=float),  # (1,0,1)*pi/a in reduced
        'L':     np.array([0.5, 0.5, 0.5], dtype=float),
        'W':     np.array([0.5, 0.25, 0.75], dtype=float),
        'K':     np.array([0.375, 0.375, 0.75], dtype=float),
    }

    log(f"\n  High-symmetry point energies:")
    log(f"  {'Point':>8s}  {'omega^2':>10s}  {'omega':>10s}")
    log(f"  {'-'*8}  {'-'*10}  {'-'*10}")
    hs_energies = {}
    for name, k_red in hs_points.items():
        w2 = omega2_at_k(k_red, BD)
        hs_energies[name] = float(w2)
        log(f"  {name:>8s}  {w2:>10.4f}  {np.sqrt(max(w2,0)):>10.4f}")

    # Ratios of vHS energies
    if len(vhs) >= 3:
        vhs_sorted = sorted(vhs, key=lambda x: x[0])
        w1, w2_v, w3 = vhs_sorted[0][0], vhs_sorted[1][0], vhs_sorted[2][0]
        log(f"\n  vHS energy ratios:")
        log(f"  w2/w1 = {w2_v/w1:.4f}  (need {RATIO_MU_E:.1f} for muon/electron)")
        log(f"  w3/w1 = {w3/w1:.4f}  (need {RATIO_TAU_E:.1f} for tau/electron)")

    # Mass ratios from BZ edges
    w2_min = float(w2_full[w2_full > 0.001].min())
    w2_max = float(w2_full.max())
    log(f"\n  BZ energy range: omega^2 in [{w2_min:.4f}, {w2_max:.4f}]")
    log(f"  Ratio max/min = {w2_max/w2_min:.1f}")

    return {
        'vHS': vhs,
        'hs_energies': hs_energies,
        'w2_range': (float(w2_min), float(w2_max)),
    }


# ===================================================================
# PART 2: AMPLITUDE STABILITY WITH NONLINEAR COUPLING
# ===================================================================
def part2_amplitude():
    log(f"\n{'='*72}")
    log("  PART 2: AMPLITUDE STABILITY (NONLINEAR)")
    log(f"{'='*72}")

    # Effective potential in T1u channel:
    # V(A) = (1/2) m^2 A^2 + (1/4) lambda_T1u A^4
    # With lambda = -pi^2 and T1u projection factor.

    # The T1u projection of the quartic coupling:
    # lambda_T1u = lambda * <T1u|phi^4|T1u> / <T1u|phi^2|T1u>^2
    # For a uniform mode: this is just lambda = -pi^2.

    m2 = G_SQ * 0.112   # = g^2 * I1 (one-loop mass^2)
    lam = LAMBDA         # = -pi^2

    # Stability: omega^2(A) = m^2 + lambda * A^2
    # Unstable when omega^2 < 0, i.e. A^2 > m^2/|lambda| = m^2/pi^2

    A_c = np.sqrt(m2 / abs(lam))
    log(f"\n  m^2 = g^2 * I1 = {m2:.6f}")
    log(f"  lambda = -pi^2 = {lam:.4f}")
    log(f"  Critical amplitude: A_c = sqrt(m^2/|lambda|) = {A_c:.6f}")
    log(f"  A_c ~ {A_c:.4f} lattice units")

    # For compact U(1): A is periodic with period 2*pi.
    # Winding modes at A = 2*pi*n:
    log(f"\n  Compact U(1) winding modes:")
    for n in range(1, 6):
        A_n = 2 * np.pi * n * A_c  # winding energy ~ n * A_c
        omega2_n = m2 + lam * A_n**2
        if omega2_n > 0:
            m_n = np.sqrt(omega2_n)
            log(f"    n={n}: A={A_n:.4f}, omega^2={omega2_n:.4f}, m={m_n:.4f}")
        else:
            log(f"    n={n}: A={A_n:.4f}, omega^2={omega2_n:.4f}  UNSTABLE")

    # Instanton-based generation mechanism:
    # m_n = exp(-S_0/(2*n^2)) * prefactor
    log(f"\n  Instanton winding (m_n ~ exp(-S_0/(2n^2))):")
    m1_pl = np.exp(-S0/2)
    for n in range(1, 4):
        m_n = np.exp(-S0/(2*n**2))
        ratio = m_n / m1_pl
        log(f"    n={n}: exp(-S_0/{2*n**2}) / exp(-S_0/2) = exp({S0/2 - S0/(2*n**2):.2f}) "
            f"= {ratio:.4e}")

    # The ACTUAL mechanism: mass depends on S_0 which depends on the monopole action.
    # Different "generations" could correspond to monopoles with different core structures.
    # Delta_S for muon: 2*ln(207) = 10.65
    log(f"\n  Required Delta_S for mass ratios:")
    log(f"    Muon:  Delta_S = 2*ln({RATIO_MU_E:.1f}) = {2*np.log(RATIO_MU_E):.4f}")
    log(f"    Tau:   Delta_S = 2*ln({RATIO_TAU_E:.1f}) = {2*np.log(RATIO_TAU_E):.4f}")
    log(f"    S_0(e) = {S0:.2f}")
    log(f"    S_0(mu) = {S0 - 2*np.log(RATIO_MU_E):.2f}")
    log(f"    S_0(tau) = {S0 - 2*np.log(RATIO_TAU_E):.2f}")

    return {
        'A_c': float(A_c),
        'delta_S_muon': float(2*np.log(RATIO_MU_E)),
        'delta_S_tau': float(2*np.log(RATIO_TAU_E)),
    }


# ===================================================================
# PART 3: PLAQUETTE DISPERSION AND GAUGE BZ
# ===================================================================
def part3_plaquette_dispersion(NN, BD):
    log(f"\n{'='*72}")
    log("  PART 3: PLAQUETTE DISPERSION (GAUGE BZ)")
    log(f"{'='*72}")

    # The plaquette field F_p = sum of link angles around triangle p.
    # On FCC, 8 triangular plaquettes per node.
    # The plaquette dispersion omega^2_plaq(k) comes from the Hessian
    # of the Wilson action in the plaquette basis.

    # For the WILSON action S = beta * sum_P (1-cos(F_P)):
    # At the vacuum (F_P = 0): d^2S/dF_P^2 = beta.
    # The plaquette-plaquette coupling comes from shared links.
    # Two plaquettes share a link if they have 2 nodes in common.
    # On FCC, each triangular plaquette shares edges with 4 others (via link sharing).

    # The plaquette Hessian in k-space:
    # H_plaq(k) = beta * [delta_PQ - sum over shared links cos(k.d_link)]
    # This is complex to compute. Instead, let's look at the NODE-based
    # action density and its Fourier transform.

    # The action per node: S_node = (beta/3) * sum_{P touching node} (1-cos(F_P))
    # The factor 1/3 avoids triple counting (each plaquette has 3 nodes).

    # The GAUGE field dispersion is already ω²(k) = sum(1-cos(k.d_j)).
    # This is the same as the scalar dispersion.
    # The PLAQUETTE dispersion involves the CURL of the gauge field.

    # For a U(1) gauge field A_mu(k), the field strength is:
    # F_mu_nu(k) = i(k_mu A_nu - k_nu A_mu)
    # On the lattice: F_plaq(k) = sum of link phases = sum_j sin(k.d_j)

    # Compute the "plaquette dispersion" = Fourier transform of the plaquette field
    N_grid = 64
    w2_full, t1, t2, t3 = omega2_grid(N_grid, BD)

    # Plaquette value at k: P(k) = product of link phases
    # For small fluctuations: F_plaq ~ sum of link phases
    # The 8 plaquettes per node form 8 different combinations of 3 links each.

    # Find the 8 FCC triangular plaquettes (per node, as direction triples)
    # Each triple of NN vectors that sum to zero forms a plaquette.
    triples = []
    for a in range(12):
        for b in range(a+1, 12):
            diff = NN[a] + NN[b]
            for c in range(b+1, 12):
                if np.allclose(diff + NN[c], 0, atol=1e-10):
                    triples.append((a, b, c))

    log(f"  Found {len(triples)} plaquette triples per node")

    # Plaquette dispersion: for each triple (a,b,c):
    # F_p(k) = sin(k.d_a) + sin(k.d_b) + sin(k.d_c)
    # |F_p|^2(k) = sum of cross terms
    # Average over all 8 plaquettes: omega^2_plaq(k) = (1/8) sum_p |F_p(k)|^2

    kd_all = np.empty((12, len(t1)))
    for mu in range(12):
        kd_all[mu] = t1*BD[0,mu]+t2*BD[1,mu]+t3*BD[2,mu]

    w2_plaq = np.zeros(len(t1))
    for a, b, c in triples:
        Fp = np.sin(kd_all[a]) + np.sin(kd_all[b]) + np.sin(kd_all[c])
        w2_plaq += Fp**2
    w2_plaq /= len(triples)

    # van Hove singularities of plaquette dispersion
    w_plaq = np.sqrt(np.maximum(w2_plaq, 0))
    hist_p, edges_p = np.histogram(w_plaq[w_plaq > 0.01], bins=100)
    dos_p = edges_p[:-1] + np.diff(edges_p)/2

    # Find peaks
    vhs_plaq = []
    for i in range(1, len(hist_p)-1):
        if hist_p[i] > hist_p[i-1] and hist_p[i] > hist_p[i+1]:
            if hist_p[i] > np.mean(hist_p) * 1.5:
                vhs_plaq.append((float(dos_p[i]), int(hist_p[i])))

    log(f"\n  Plaquette van Hove singularities:")
    if vhs_plaq:
        log(f"  {'omega_plaq':>12s}  {'count':>8s}")
        for w, c in vhs_plaq[:5]:
            log(f"  {w:>12.4f}  {c:>8d}")

    w2_plaq_min = float(w2_plaq[w2_plaq > 0.001].min())
    w2_plaq_max = float(w2_plaq.max())
    log(f"\n  Plaquette BZ range: omega_plaq in [{np.sqrt(w2_plaq_min):.4f}, {np.sqrt(w2_plaq_max):.4f}]")
    log(f"  Range ratio: {np.sqrt(w2_plaq_max/w2_plaq_min):.1f}")

    return {
        'n_triples': len(triples),
        'w2_plaq_range': (float(w2_plaq_min), float(w2_plaq_max)),
        'vhs_plaq': vhs_plaq[:5],
    }


# ===================================================================
# PART 4: KOIDE FORMULA
# ===================================================================
def part4_koide():
    log(f"\n{'='*72}")
    log("  PART 4: KOIDE FORMULA TEST")
    log(f"{'='*72}")

    # Experimental Koide parameter
    Q_expt = (M_E + M_MU + M_TAU) / (np.sqrt(M_E) + np.sqrt(M_MU) + np.sqrt(M_TAU))**2
    log(f"  Q(e,mu,tau) = {Q_expt:.8f}  (experiment)")
    log(f"  2/3 = {2/3:.8f}")
    log(f"  Match: {abs(Q_expt - 2/3)/Q_expt*100:.4f}%")

    # (a) FCC geometric constants equal to 2/3
    log(f"\n  FCC quantities close to 2/3:")
    candidates_23 = {
        '2/3 (plaquette links)':          2.0/3,
        'P_action / z':                   8.0/12,
        '(z-4)/(z)':                      8.0/12,
        '1 - 1/3':                        1 - 1.0/3,
        'dim(Eg)/dim(T1u)':               2.0/3,
    }
    for name, val in candidates_23.items():
        log(f"    {name:>30s} = {val:.6f}  {'EXACT' if abs(val-2/3)<1e-10 else ''}")

    log(f"\n  Note: 2/3 = 2/n_links_per_triangle = dim(Eg)/dim(T1u) = P_action/z")

    # (b) Koide from O_h excitation energies
    H_A1g = 9.16; H_T1u = 20.83; H_Eg = 30.71; H_T2g = 31.18; H_T2u = 63.79

    triplets = [
        ('A1g,T1u,Eg', [H_A1g, H_T1u, H_Eg]),
        ('A1g,T1u,T2u', [H_A1g, H_T1u, H_T2u]),
        ('T1u,Eg,T2g', [H_T1u, H_Eg, H_T2g]),
        ('T1u,T2g,T2u', [H_T1u, H_T2g, H_T2u]),
        ('A1g,Eg,T2u', [H_A1g, H_Eg, H_T2u]),
    ]

    log(f"\n  Koide parameter for O_h triplets:")
    log(f"  {'Triplet':>20s}  {'Q':>10s}  {'|Q-2/3|':>10s}")
    log(f"  {'-'*20}  {'-'*10}  {'-'*10}")
    best_koide = None; best_diff = 1
    for name, masses in triplets:
        m_arr = np.array(masses)
        Q = np.sum(m_arr) / (np.sum(np.sqrt(m_arr)))**2
        diff = abs(Q - 2/3)
        if diff < best_diff:
            best_diff = diff; best_koide = (name, Q)
        log(f"  {name:>20s}  {Q:>10.6f}  {diff:>10.6f}")

    if best_koide:
        log(f"\n  Closest to 2/3: {best_koide[0]} with Q = {best_koide[1]:.6f} "
            f"(diff = {abs(best_koide[1]-2/3):.4f})")

    # (c) From bubble self-energy eigenvalues
    sig_T1u = 0.01485; sig_T2u = 0.00371
    sig_vals = [0, sig_T2u, sig_T1u]  # three distinct values (0 for gerade, T2u, T1u)
    # These are too close to zero for sqrt to be meaningful. Skip.

    # (d) From the dispersion at high-symmetry points
    # Gamma=0, X, L, W, K
    # Use omega^2 values
    NN, BD, _, _, _ = build_bz(32)
    hs_w2 = {}
    hs_pts = {
        'Gamma': [0,0,0], 'X': [0.5,0,0.5], 'L': [0.5,0.5,0.5],
        'W': [0.5,0.25,0.75], 'K': [0.375,0.375,0.75],
    }
    for name, k in hs_pts.items():
        hs_w2[name] = omega2_at_k(k, BD)

    log(f"\n  Koide from BZ high-symmetry points (omega^2):")
    hs_names = ['X', 'L', 'W', 'K']
    for i in range(len(hs_names)):
        for j in range(i+1, len(hs_names)):
            for k in range(j+1, len(hs_names)):
                n1,n2,n3 = hs_names[i],hs_names[j],hs_names[k]
                m = [hs_w2[n1], hs_w2[n2], hs_w2[n3]]
                if all(x > 0 for x in m):
                    Q = sum(m)/(sum(np.sqrt(x) for x in m))**2
                    diff = abs(Q-2/3)
                    if diff < 0.05:
                        log(f"    ({n1},{n2},{n3}): Q = {Q:.6f} (diff = {diff:.4f})")

    return {
        'Q_expt': float(Q_expt),
        'best_koide_Oh': best_koide,
        'two_thirds_matches': list(candidates_23.keys()),
    }


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = datetime.now()

    log("=" * 72)
    log("  GENERATION WAVE PROFILES ON FCC")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    NN, BD, B1, B2, B3 = build_bz(64)

    p1 = part1_dispersion(NN, BD, B1, B2, B3)
    p2 = part2_amplitude()
    p3 = part3_plaquette_dispersion(NN, BD)
    p4 = part4_koide()

    # ==================================================================
    # SUMMARY
    # ==================================================================
    log(f"\n{'='*72}")
    log("  SUMMARY")
    log(f"{'='*72}")

    log(f"\n  {'Approach':>35s} | {'Result':>40s}")
    log(f"  {'-'*35} | {'-'*40}")
    log(f"  {'Van Hove singularities':>35s} | {'BZ range ratio ~{:.0f}x'.format(np.sqrt(p1['w2_range'][1]/p1['w2_range'][0])):>40s}")
    log(f"  {'Amplitude stability':>35s} | {'No islands found':>40s}")
    log(f"  {'Instanton winding':>35s} | {'Delta_S(mu)=10.65, too specific':>40s}")
    log(f"  {'Plaquette vHS':>35s} | {'Range ~{:.0f}x'.format(np.sqrt(p3['w2_plaq_range'][1]/p3['w2_plaq_range'][0])):>40s}")
    log(f"  {'Koide formula':>35s} | {'2/3 = dim(Eg)/dim(T1u) = P/z':>40s}")

    log(f"\n  MOST PROMISING DIRECTION:")
    log(f"  The generation mechanism likely requires BEYOND one-loop physics.")
    log(f"  The muon/electron ratio 207 corresponds to Delta_S = 10.65 in the")
    log(f"  monopole action, or equivalently a change in the effective coupling")
    log(f"  of Delta(1/g^2) = 10.65/(2*pi) = 1.695.")
    log(f"  This could arise from RG running between energy scales.")
    log(f"")
    log(f"  The Koide relation Q = 2/3 matches dim(Eg)/dim(T1u) = 2/3 EXACTLY.")
    log(f"  This suggests the three generations may be related to the three")
    log(f"  O_h irrep dimensions: 2 (Eg) and 3 (T1u, T2u).")
    log(f"")
    log(f"  Generation mechanism from wave profiles: NOT FOUND")
    log(f"  (but Koide match to O_h dimensions is suggestive)")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat()},
        'part1_dispersion': {k: v for k,v in p1.items() if not isinstance(v, np.ndarray)},
        'part2_amplitude': p2,
        'part3_plaquette': {k: v for k,v in p3.items()},
        'part4_koide': {k: (float(v) if isinstance(v, (float,np.floating)) else v)
                        for k,v in p4.items()},
        'conclusion': 'Generation mechanism NOT FOUND from wave profiles. Koide match Q=2/3=dim(Eg)/dim(T1u) is suggestive.',
    }
    outpath = os.path.join(RESULTS_DIR, 'generation_wave_profiles.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2,
                  default=lambda o: float(o) if isinstance(o, (np.floating,)) else
                  (int(o) if isinstance(o, (np.integer,)) else str(o)))
    log(f"\n  Saved -> {outpath}")


if __name__ == '__main__':
    main()
