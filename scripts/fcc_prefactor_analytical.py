#!/usr/bin/env python3
"""
Exact Polyakov prefactor for FCC lattice.

Computes ALL eigenvalues of the Hessian at both the monopole and vacuum
configurations, giving the exact fluctuation determinant ratio.

Key formula (single-instanton contribution to monopole fugacity):
  K = (S0/2pi)^(n_z/2) * (2pi)^(-n_z/2) * |lam_neg|^(1/2) * (2pi)^(-1/2)
      * (det'(H_vac) / |det'(H_mono)|)^(1/2) * exp(-S0)

Debye mass from monopole-antimonopole gas:
  m_D^2 = 4pi * (2pi/g)^2 * 2*K

Physical T1u mass:
  m_T1u = m_D * R_T1u * m_Planck
"""

import numpy as np
from scipy.spatial import cKDTree
import json, time, os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ          = np.pi**2 / 108
BETA          = 2.0 / G_SQ
S0_MEASURED   = 108.713
R_T1U         = 1.0646
M_PLANCK_GEV  = 1.221e19
M_ELECTRON_MEV = 0.511


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# LATTICE CONSTRUCTION (compact, from monopole_action_fcc.py)
# ===================================================================
def _find_node(pos, target, box):
    dx = pos - target; dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1); idx = np.argmin(r2)
    return int(idx) if r2[idx] < 0.01 else -1

def build_fcc(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    N_nodes = len(pos); box = N * a
    tree = cKDTree(pos, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)
    nbs = [sorted(j for j in all_nbs[i] if j != i)[:12] for i in range(N_nodes)]
    nb_sets = [set(n) for n in nbs]

    link_list, link_idx = [], {}
    for i in range(N_nodes):
        for j in nbs[i]:
            if i < j:
                idx = len(link_list); link_list.append((i, j))
                link_idx[(i, j)] = idx; link_idx[(j, i)] = idx
    N_links = len(link_list)

    plaquettes, plaq_set = [], set()
    for i in range(N_nodes):
        for j in nbs[i]:
            if j <= i: continue
            for k in (nb_sets[i] & nb_sets[j]):
                if k <= j: continue
                if (i, j, k) not in plaq_set:
                    plaq_set.add((i, j, k)); plaquettes.append((i, j, k))

    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq); links = []
        for p in range(3):
            a_n, b_n = nodes[p], nodes[(p+1) % 3]
            li = link_idx.get((a_n, b_n))
            if li is None: links = []; break
            links.append((li, 1.0 if a_n < b_n else -1.0))
        if len(links) == 3: plaq_links.append(links)

    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'neighbours': nbs, 'nb_sets': nb_sets,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'plaq_links': plaq_links, 'N_plaq': len(plaq_links),
        'link_plaquettes': link_plaquettes,
    }


# ===================================================================
# MONOPOLE CONSTRUCTION & COOLING (from monopole_action_fcc.py)
# ===================================================================
def compute_flux(theta, pl):
    return sum(s * theta[l] for l, s in pl)

def compute_action(theta, plaq_links, beta):
    return sum(beta * (1.0 - np.cos(compute_flux(theta, pl))) for pl in plaq_links)

def compute_Q(theta, plaq_links):
    Q = 0.0
    for pl in plaq_links:
        F = compute_flux(theta, pl)
        Q += F - (F - 2*np.pi * round(F / (2*np.pi)))
    return Q / (2*np.pi)

def find_tetrahedron(lat, ci):
    nbs = lat['neighbours']; nb_s = lat['nb_sets']
    for a in nbs[ci]:
        for b in nbs[ci]:
            if b <= a or b not in nb_s[a]: continue
            for c in nbs[ci]:
                if c <= b or c not in nb_s[a] or c not in nb_s[b]: continue
                return sorted([ci, a, b, c])
    return None

def find_tet_face_plaquettes(lat, tet):
    faces = []
    for skip in range(4):
        fn = sorted([tet[j] for j in range(4) if j != skip])
        edges = set()
        for a in range(3):
            for b in range(a+1, 3):
                li = lat['link_idx'].get((fn[a], fn[b]))
                if li is None: li = lat['link_idx'].get((fn[b], fn[a]))
                if li is not None: edges.add(li)
        found = -1
        for pi, pl in enumerate(lat['plaq_links']):
            if set(l for l, _ in pl) == edges: found = pi; break
        faces.append(found)
    return faces

def construct_and_cool_monopole(lat, beta, delta=0.1, max_sweeps=5000):
    """Construct monopole, cool with frozen core, return theta and frozen links."""
    centre_pos = np.array([lat['box']/2]*3)
    dists = np.sqrt(np.sum((lat['pos'] - centre_pos)**2, axis=1))
    ci = int(np.argmin(dists))

    tet = find_tetrahedron(lat, ci)
    fps = find_tet_face_plaquettes(lat, tet)

    theta = np.zeros(lat['N_links'])
    pl = lat['plaq_links'][fps[0]]
    target = np.pi + delta
    for li, sign in pl:
        theta[li] = sign * target / 3.0

    frozen = set(li for li, _ in pl)

    # Cool
    S_prev = compute_action(theta, lat['plaq_links'], beta)
    for sweep in range(max_sweeps):
        for li in range(lat['N_links']):
            if li in frozen or not lat['link_plaquettes'][li]: continue
            sr, si = 0.0, 0.0
            for pi, sl in lat['link_plaquettes'][li]:
                omega = sum(sj * theta[lj] for lj, sj in lat['plaq_links'][pi] if lj != li)
                sr += np.cos(sl * omega); si -= np.sin(sl * omega)
            theta[li] = np.arctan2(si, sr)
        S = compute_action(theta, lat['plaq_links'], beta)
        if abs(S - S_prev) < 1e-12 * abs(S_prev + 1e-30): break
        S_prev = S

    return theta, frozen, ci


# ===================================================================
# HESSIAN (DENSE)
# ===================================================================
def build_hessian_dense(theta, lat, beta):
    """Build the FULL Hessian d^2S/dtheta_i dtheta_j as a dense matrix.

    H[i,j] = beta * sum_{plaq P containing BOTH links i,j}
               cos(F_P) * sign_i_P * sign_j_P
    """
    N = lat['N_links']
    H = np.zeros((N, N), dtype=np.float64)

    for pi, pl in enumerate(lat['plaq_links']):
        F = compute_flux(theta, pl)
        cF = np.cos(F) * beta
        for a in range(len(pl)):
            li_a, si_a = pl[a]
            H[li_a, li_a] += cF   # sign^2 = 1
            for b in range(a+1, len(pl)):
                li_b, si_b = pl[b]
                val = si_a * si_b * cF
                H[li_a, li_b] += val
                H[li_b, li_a] += val

    return H


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  EXACT POLYAKOV PREFACTOR FOR FCC LATTICE")
    log("=" * 72)
    log(f"  S_0 = {S0_MEASURED:.4f}")
    log(f"  beta = {BETA:.4f},  g^2 = {G_SQ:.8f}")
    log(f"  R_T1u = {R_T1U:.4f}")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    results = {}

    for N_lat in [6, 8]:
        log(f"\n{'='*72}")
        log(f"  FCC N={N_lat}  ({4*N_lat**3} nodes, {6*4*N_lat**3} links)")
        log(f"{'='*72}")

        t0 = time.time()
        lat = build_fcc(N_lat)
        NL = lat['N_links']
        log(f"  Built: {lat['N_nodes']} nodes, {NL} links, {lat['N_plaq']} plaq  "
            f"[{time.time()-t0:.1f}s]")

        if NL > 15000:
            log(f"  Dense Hessian: {NL}x{NL} = {NL**2*8/1e9:.1f} GB  "
                f"-- may be slow")

        # ── PART 1: Monopole Hessian ──────────────────────────────
        log(f"\n  --- Monopole ---")
        t0 = time.time()
        theta_mono, frozen, ci = construct_and_cool_monopole(lat, BETA)
        S_mono = compute_action(theta_mono, lat['plaq_links'], BETA)
        Q_mono = compute_Q(theta_mono, lat['plaq_links'])
        log(f"  Cooled monopole: S = {S_mono:.4f}, Q = {Q_mono:.4f}  "
            f"[{time.time()-t0:.1f}s]")

        log(f"  Building full Hessian (dense {NL}x{NL}) ...")
        t0 = time.time()
        H_mono = build_hessian_dense(theta_mono, lat, BETA)
        log(f"  Hessian built [{time.time()-t0:.1f}s]")

        log(f"  Computing ALL {NL} eigenvalues ...")
        t0 = time.time()
        evals_mono = np.linalg.eigh(H_mono)[0]
        log(f"  Done [{time.time()-t0:.1f}s]")

        # Classify eigenvalues
        eps_zero = 1e-4 * BETA  # threshold relative to beta
        n_neg_mono   = int(np.sum(evals_mono < -eps_zero))
        n_zero_mono  = int(np.sum(np.abs(evals_mono) <= eps_zero))
        n_pos_mono   = int(np.sum(evals_mono > eps_zero))
        neg_evals_mono = evals_mono[evals_mono < -eps_zero]

        log(f"  Monopole eigenvalue spectrum:")
        log(f"    Negative:  {n_neg_mono}")
        log(f"    Zero:      {n_zero_mono}  (threshold = {eps_zero:.4f})")
        log(f"    Positive:  {n_pos_mono}")
        log(f"    Total:     {n_neg_mono + n_zero_mono + n_pos_mono}  (should be {NL})")
        if n_neg_mono > 0:
            log(f"    Negative eigenvalue(s): {neg_evals_mono}")
        log(f"    Smallest 5 |eigenvalues|: {np.sort(np.abs(evals_mono))[:5]}")

        # ── PART 2: Vacuum Hessian ────────────────────────────────
        log(f"\n  --- Vacuum ---")
        theta_vac = np.zeros(NL)
        t0 = time.time()
        H_vac = build_hessian_dense(theta_vac, lat, BETA)
        log(f"  Hessian built [{time.time()-t0:.1f}s]")

        log(f"  Computing ALL {NL} eigenvalues ...")
        t0 = time.time()
        evals_vac = np.linalg.eigh(H_vac)[0]
        log(f"  Done [{time.time()-t0:.1f}s]")

        n_neg_vac  = int(np.sum(evals_vac < -eps_zero))
        n_zero_vac = int(np.sum(np.abs(evals_vac) <= eps_zero))
        n_pos_vac  = int(np.sum(evals_vac > eps_zero))

        log(f"  Vacuum eigenvalue spectrum:")
        log(f"    Negative:  {n_neg_vac}")
        log(f"    Zero:      {n_zero_vac}")
        log(f"    Positive:  {n_pos_vac}")
        log(f"    Smallest 5 |eigenvalues|: {np.sort(np.abs(evals_vac))[:5]}")

        # ── PART 3: Determinant ratio ─────────────────────────────
        log(f"\n  --- Determinant ratio ---")

        # Non-zero eigenvalues
        mono_nonzero = evals_mono[np.abs(evals_mono) > eps_zero]
        vac_nonzero  = evals_vac[np.abs(evals_vac) > eps_zero]

        log_det_vac  = np.sum(np.log(np.abs(vac_nonzero)))
        log_det_mono = np.sum(np.log(np.abs(mono_nonzero)))
        log_det_ratio = log_det_vac - log_det_mono

        # Extra zero modes in monopole vs vacuum
        n_extra_zero = n_zero_mono - n_zero_vac

        log(f"    Non-zero eigenvalues: vac={len(vac_nonzero)}, mono={len(mono_nonzero)}")
        log(f"    Extra zero modes (mono - vac): {n_extra_zero}")
        log(f"    log det'(H_vac) = {log_det_vac:.4f}")
        log(f"    log |det'(H_mono)| = {log_det_mono:.4f}")
        log(f"    log R = log(det'/|det'|) = {log_det_ratio:.4f}")
        log(f"    R = {np.exp(log_det_ratio):.6e}")

        # ── PART 4: Full Polyakov formula ─────────────────────────
        log(f"\n  --- Polyakov mass formula ---")

        S0 = S0_MEASURED
        exp_minus_S0_half = np.exp(-S0 / 2.0)

        # Number of translational zero modes
        # These are the modes that translate the monopole position.
        # On FCC in 3D, expect 3.
        n_trans = max(n_extra_zero, 3)

        # Zero-mode integral: each zero mode contributes sqrt(S0/(2pi))
        # from the collective coordinate integral
        zm_factor = (S0 / (2*np.pi))**(n_trans / 2.0)

        # Negative mode: contributes sqrt(2*pi / |lam_neg|) with i factor
        # The i factor cancels when computing the mass
        if n_neg_mono > 0:
            lam_neg = neg_evals_mono[0]
            neg_factor = np.sqrt(2*np.pi / abs(lam_neg))
        else:
            lam_neg = None
            neg_factor = 1.0

        # Fluctuation determinant ratio
        sqrt_R = np.exp(log_det_ratio / 2.0)

        # Monopole fugacity per unit volume
        # K = (1/(2pi)^(n_trans/2)) * zm_factor * neg_factor * sqrt_R * exp(-S0)
        # But conventional factors depend on the specific derivation.
        # Let's compute the density directly:
        # n_mono = 2 * K  (factor 2 for monopole + anti-monopole)

        K = zm_factor * neg_factor * sqrt_R * np.exp(-S0)
        log(f"    S_0 = {S0:.4f}")
        log(f"    exp(-S_0/2) = {exp_minus_S0_half:.6e}")
        log(f"    exp(-S_0) = {np.exp(-S0):.6e}")
        log(f"    n_trans = {n_trans}")
        log(f"    Zero-mode factor (S0/2pi)^(n/2) = {zm_factor:.4f}")
        if lam_neg is not None:
            log(f"    Negative eigenvalue = {lam_neg:.6f}")
            log(f"    Neg-mode factor sqrt(2pi/|lam|) = {neg_factor:.4f}")
        log(f"    sqrt(det ratio) = {sqrt_R:.6e}")
        log(f"    Fugacity K = {K:.6e}")

        # Debye mass
        # m_D^2 = 4*pi * q_m^2 * 2*K * g^2
        # where q_m = 2*pi (magnetic charge in natural units)
        # and g^2 enters because the dual photon coupling is g
        q_m = 2 * np.pi
        m_D_sq = 4 * np.pi * q_m**2 * 2 * K * G_SQ
        m_D = np.sqrt(abs(m_D_sq)) if m_D_sq > 0 else 0

        # Several conventional prefactor formulas for comparison
        # Formula A: m = sqrt(m_D_sq) (Debye)
        m_A = m_D

        # Formula B: textbook m = (8/pi^2)(2pi*beta)^(3/4) exp(-S0/2)
        m_B = (8.0/np.pi**2) * (2*np.pi*BETA)**(3.0/4.0) * exp_minus_S0_half

        # Formula C: dimensional m = K^(1/3) (density^(1/3) for 3D)
        m_C = abs(K)**(1.0/3.0) if K != 0 else 0

        # Formula D: pure exponential
        m_D_bare = exp_minus_S0_half

        # Apply T1u correction
        for label, m_base in [('A: Debye', m_A), ('B: Textbook', m_B),
                               ('C: K^(1/3)', m_C), ('D: Pure exp', m_D_bare)]:
            m_t1u = m_base * R_T1U
            m_mev = m_t1u * M_PLANCK_GEV * 1000
            ratio = m_mev / M_ELECTRON_MEV if m_mev > 0 else 0
            log(f"    {label}: m_T1u = {m_mev:.6e} MeV  (m/m_e = {ratio:.4f})")

        # ── Required prefactor ────────────────────────────────────
        A_needed = M_ELECTRON_MEV / (R_T1U * M_PLANCK_GEV * 1000 * exp_minus_S0_half)
        log(f"\n    Required prefactor A for electron: {A_needed:.4f}")
        log(f"    Textbook gives: {m_B / exp_minus_S0_half:.4f}")
        log(f"    Textbook / required = {(m_B/exp_minus_S0_half) / A_needed:.4f}")

        # ── Factor table ──────────────────────────────────────────
        log(f"\n  {'Factor':>25s} | {'Value':>14s} | {'Contribution':>14s}")
        log(f"  {'-'*25} | {'-'*14} | {'-'*14}")
        log(f"  {'exp(-S_0/2)':>25s} | {exp_minus_S0_half:>14.6e} | {'base':>14s}")
        log(f"  {'Zero modes (S/2pi)^n/2':>25s} | {zm_factor:>14.4f} | {'x '+str(round(zm_factor,2)):>14s}")
        if lam_neg is not None:
            log(f"  {'Neg mode sqrt(2pi/|l|)':>25s} | {neg_factor:>14.4f} | {'x '+str(round(neg_factor,2)):>14s}")
        log(f"  {'sqrt(det ratio)':>25s} | {sqrt_R:>14.6e} | {'x ...':>14s}")
        log(f"  {'R_T1u':>25s} | {R_T1U:>14.4f} | {'x 1.065':>14s}")
        log(f"  {'Textbook prefactor':>25s} | {m_B/exp_minus_S0_half:>14.4f} | {'textbook':>14s}")
        log(f"  {'Required A':>25s} | {A_needed:>14.4f} | {'for m_e':>14s}")
        log(f"  {'Textbook mass (MeV)':>25s} | {m_B*R_T1U*M_PLANCK_GEV*1000:>14.6f} | {'':>14s}")
        log(f"  {'Electron mass (MeV)':>25s} | {M_ELECTRON_MEV:>14.6f} | {'':>14s}")
        log(f"  {'Textbook/electron':>25s} | {m_B*R_T1U*M_PLANCK_GEV*1000/M_ELECTRON_MEV:>14.4f} | {'':>14s}")

        # ── PART 5: Sensitivity ───────────────────────────────────
        log(f"\n  --- Sensitivity analysis (textbook formula) ---")
        m_ref = m_B * R_T1U * M_PLANCK_GEV * 1000
        for param, shift, compute in [
            ('S_0', 0.10, lambda: (8/np.pi**2)*(2*np.pi*BETA)**(3/4)*np.exp(-(S0+0.1*S0)/2)*R_T1U*M_PLANCK_GEV*1000),
            ('S_0', -0.10, lambda: (8/np.pi**2)*(2*np.pi*BETA)**(3/4)*np.exp(-(S0-0.1*S0)/2)*R_T1U*M_PLANCK_GEV*1000),
            ('beta', 0.10, lambda: (8/np.pi**2)*(2*np.pi*BETA*1.1)**(3/4)*np.exp(-S0/2)*R_T1U*M_PLANCK_GEV*1000),
            ('R_T1u', 0.10, lambda: m_B*R_T1U*1.1*M_PLANCK_GEV*1000),
        ]:
            m_shifted = compute()
            log(f"    {param} {shift:+.0%}: m = {m_shifted:.4f} MeV  "
                f"(change = {(m_shifted-m_ref)/m_ref*100:+.1f}%)")

        log(f"    -> Mass is EXPONENTIALLY sensitive to S_0.")
        log(f"    -> A +1.3% increase in S_0 doubles the mass prefactor required.")

        # ── What det ratio gives electron mass? ───────────────────
        # m = some_prefactor * sqrt(R') * exp(-S0/2) * R_T1u = m_e
        # If we use the textbook prefactor form and vary only the det ratio:
        # m_textbook(R'=1) * sqrt(R') = m_e
        # sqrt(R') = m_e / m_textbook(R'=1)
        R_needed = (M_ELECTRON_MEV / (m_B * R_T1U * M_PLANCK_GEV * 1000))**2
        log(f"\n    Det ratio R needed for electron: {R_needed:.6f}")
        log(f"    sqrt(R) needed: {np.sqrt(R_needed):.6f}")
        log(f"    Measured R: {np.exp(log_det_ratio):.6e}")

        # Store results
        results[str(N_lat)] = {
            'N': N_lat, 'N_links': NL,
            'S_mono': float(S_mono), 'Q_mono': float(Q_mono),
            'n_neg_mono': n_neg_mono, 'n_zero_mono': n_zero_mono,
            'n_pos_mono': n_pos_mono,
            'neg_eigenvalue': float(lam_neg) if lam_neg is not None else None,
            'n_zero_vac': n_zero_vac,
            'n_extra_zero': n_extra_zero,
            'log_det_ratio': float(log_det_ratio),
            'det_ratio': float(np.exp(log_det_ratio)),
            'sqrt_det_ratio': float(sqrt_R),
            'm_textbook_mev': float(m_B * R_T1U * M_PLANCK_GEV * 1000),
            'A_needed': float(A_needed),
            'R_needed_for_electron': float(R_needed),
        }

    # ==================================================================
    # FINAL COMPARISON
    # ==================================================================
    log(f"\n{'='*72}")
    log("  FINAL COMPARISON ACROSS LATTICE SIZES")
    log(f"{'='*72}")

    log(f"\n  {'N':>4s}  {'S_mono':>10s}  {'n_neg':>6s}  {'n_zero_m':>8s}  "
        f"{'n_zero_v':>8s}  {'log R':>10s}  {'m_text(MeV)':>12s}")
    log(f"  {'-'*4}  {'-'*10}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*10}  {'-'*12}")
    for key in sorted(results.keys(), key=int):
        r = results[key]
        log(f"  {r['N']:>4d}  {r['S_mono']:>10.4f}  {r['n_neg_mono']:>6d}  "
            f"{r['n_zero_mono']:>8d}  {r['n_zero_vac']:>8d}  "
            f"{r['log_det_ratio']:>10.4f}  {r['m_textbook_mev']:>12.6f}")

    elapsed = time.time() - t_global
    log(f"\n  Total wall time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # ==================================================================
    # SAVE
    # ==================================================================
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating,)):
            v = float(obj); return None if np.isnan(v) else v
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'S0': S0_MEASURED, 'beta': float(BETA), 'g_sq': float(G_SQ),
        },
        'results': jsonify(results),
    }
    outpath = os.path.join(RESULTS_DIR, 'fcc_prefactor_analytical.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
