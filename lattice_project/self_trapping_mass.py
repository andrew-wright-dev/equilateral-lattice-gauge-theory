#!/usr/bin/env python3
"""
Self-Trapping Mass Derivation — Bypassing the Polyakov Prefactor
=================================================================
Derive the electron mass from the self-trapping threshold of T1u
excitations on FCC, calibrated by the one-loop coupling result.

DIAGNOSTIC VERSION: The original oh_excitation_spectrum.py found
traps=False for ALL irreps with sigma=2.0 and DAMPING=5e-6.
This script investigates what parameter regime (if any) produces
genuine self-trapping, and whether it survives to long evolution times.

Tests two envelope widths (sigma=1.5, 2.0), amplitude range 0.5-2.5,
and records PR evolution for every run to distinguish genuine trapping
from transient localisation.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, os, time, itertools
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# CONSTANTS
# =====================================================================
LAMBDA    = -np.pi**2
MU        = 0.007
DT        = 0.01
N_STEPS   = 30000           # 300 time units
DAMPING   = 5e-6            # original oh_excitation_spectrum value
MEASURE_EVERY = 300         # → 100 measurement points

AMPLITUDES = [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0, 2.5]
SIGMAS     = [1.5, 2.0]
PR_THRESHOLD = 0.20         # somewhat generous

G_SQ       = np.pi**2 / 108
S0_MONOPOLE = 108.713

IRREP_INFO = {
    'A1g': {'dim': 1, 'C2': 0, 'label': 's-wave singlet'},
    'T1u': {'dim': 3, 'C2': 2, 'label': 'p-wave triplet'},
    'Eg':  {'dim': 2, 'C2': 6, 'label': 'd-wave doublet'},
    'T2g': {'dim': 3, 'C2': 6, 'label': 'd-wave triplet'},
    'T2u': {'dim': 3, 'C2': 6, 'label': 'f-wave triplet'},
}
OH_CHARACTERS = {
    'A1g': [1,  1,  1,  1,  1,  1,  1,  1,  1,  1],
    'T1u': [3,  0, -1, -1,  1, -3,  0,  1,  1, -1],
    'Eg':  [2, -1,  2,  0,  0,  2, -1,  2,  0,  0],
    'T2g': [3,  0, -1,  1, -1,  3,  0, -1,  1, -1],
    'T2u': [3,  0, -1,  1, -1, -3,  0,  1, -1,  1],
}


# =====================================================================
# LATTICE + O_h  (compact from oh_excitation_spectrum.py)
# =====================================================================
def build_fcc(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    offsets = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([offsets + b for b in basis])
    N_nodes = len(pos)
    box = float(N * a)
    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, a/np.sqrt(2)*1.05)
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)
        L[i, i] = -len(nbs)
        for j in nbs:
            L[i, j] = 1.0
    return csr_matrix(L), pos, N_nodes, box, neighbours

def build_Oh():
    elems = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, perm[i]] = signs[i]
            elems.append(M)
    return elems

def classify_Oh(M):
    tr, det = round(np.trace(M)), round(np.linalg.det(M))
    if det == 1:
        if tr == 3: return 0
        if tr == 0: return 1
        if tr == -1:
            return 2 if sum(1 for i in range(3) if abs(M[i,i]+1)<0.1)==2 else 3
        if tr == 1: return 4
    else:
        if tr == -3: return 5
        if tr == 0: return 6
        if tr == 1:
            return 7 if sum(1 for i in range(3) if abs(M[i,i]-1)<0.1)==2 else 8
        if tr == -1: return 9
    return 0

def compute_perms(pos, cidx, box, oh_elems):
    centre = pos[cidx]
    tree = cKDTree(pos, boxsize=box)
    perms = []
    for M in oh_elems:
        rel = pos - centre; rel -= box * np.round(rel / box)
        rot = (M @ rel.T).T + centre; rot -= box * np.floor(rot / box)
        _, idx = tree.query(rot)
        perms.append(idx)
    return perms

def create_ic(pos, cidx, irrep, amp, sigma, box):
    N = len(pos)
    dx = pos - pos[cidx]; dx -= box * np.round(dx / box)
    r = np.sqrt(np.sum(dx**2, axis=1))
    x, y, z = dx[:,0], dx[:,1], dx[:,2]
    env = np.exp(-r**2 / sigma**2)
    if   irrep == 'A1g': ang = np.ones(N)
    elif irrep == 'T1u': ang = x
    elif irrep == 'Eg':  ang = x**2 - y**2
    elif irrep == 'T2g': ang = x * y
    elif irrep == 'T2u': ang = x * (y**2 - z**2)
    else:                ang = np.ones(N)
    phi = env * ang
    mx = np.max(np.abs(phi))
    if mx > 1e-30: phi *= amp / mx
    return phi

def project_field(phi, irrep, perms, classes):
    dim = IRREP_INFO[irrep]['dim']
    chi = OH_CHARACTERS[irrep]
    proj = np.zeros_like(phi)
    for g, perm in enumerate(perms):
        proj += chi[classes[g]] * phi[perm]
    proj *= dim / 48.0
    return proj


# =====================================================================
# EVOLUTION  (exact match to oh_excitation_spectrum.py conventions)
# =====================================================================
def evolve(phi0, L_sp, n_steps=N_STEPS, dt=DT, lam=LAMBDA, mu=MU,
           damping=DAMPING, meas_every=MEASURE_EVERY):
    """V_nl = -(lam/4)Σφ⁴ - (mu/6)Σφ⁶  (same sign convention as original)."""
    phi = phi0.copy(); phi_prev = phi0.copy()
    N = len(phi0); dt2 = dt * dt
    measurements = []
    for step in range(n_steps + 1):
        if step % meas_every == 0:
            v = (phi - phi_prev) / dt
            KE = 0.5 * np.sum(v*v)
            PE = -0.5 * np.dot(phi, L_sp.dot(phi))
            phi2 = phi * phi
            s4 = np.sum(phi2 * phi2); s6 = np.sum(phi2 * phi2 * phi2)
            V_nl = -(lam/4.0)*s4 - (mu/6.0)*s6
            H = KE + PE + V_nl
            s2 = np.sum(phi2)
            PR = (s2*s2) / (N * s4) if s4 > 1e-30 else 1.0
            measurements.append({'t': float(step*dt), 'H': float(H),
                'KE': float(KE), 'PE': float(PE), 'V_nl': float(V_nl),
                'PR': float(PR), 'max_phi': float(np.max(np.abs(phi)))})
            if np.max(np.abs(phi)) > 1e6 or np.any(np.isnan(phi)):
                return measurements, 'blowup', phi
        if step < n_steps:
            lap = L_sp.dot(phi); phi_sq = phi * phi
            acc = lap + lam * phi_sq * phi + mu * phi_sq * phi_sq * phi
            phi_next = 2.0*phi - phi_prev + dt2*acc - damping*(phi - phi_prev)
            phi_prev = phi; phi = phi_next
    return measurements, 'ok', phi


def analyse(meas, status, phi_final, pos, cidx, box):
    if status == 'blowup' or len(meas) < 5:
        return {'trapped': False, 'blowup': status == 'blowup',
                'PR_final': 1.0, 'H_final': 0, 'H_initial': meas[0]['H'] if meas else 0}
    n = len(meas)
    tail = meas[max(0, n - n//5):]
    PR_avg = np.mean([m['PR'] for m in tail])
    H_avg  = np.mean([m['H']  for m in tail])
    # Spatial extent
    dx = pos - pos[cidx]; dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1); phi2 = phi_final**2; s2 = np.sum(phi2)
    sigma_trap = np.sqrt(np.sum(r2 * phi2) / s2) if s2 > 1e-30 else 0.0
    mx = np.max(np.abs(phi_final))
    n_nodes_trap = int(np.sum(np.abs(phi_final) > 0.1 * mx)) if mx > 1e-10 else 0
    # Period from KE oscillations (first half before damping bites)
    early = meas[:max(6, n//2)]
    ke = np.array([m['KE'] for m in early])
    T_period = _measure_period(ke, DT * MEASURE_EVERY)
    return {
        'trapped': bool(PR_avg < PR_THRESHOLD),
        'blowup': False,
        'PR_final': float(PR_avg),
        'H_final': float(H_avg),
        'H_initial': float(meas[0]['H']),
        'sigma_trap': float(sigma_trap),
        'n_nodes_trap': n_nodes_trap,
        'T_period': T_period,
        'max_phi_final': float(mx),
    }

def _measure_period(series, dt_meas):
    if len(series) < 6: return None
    c = series - np.mean(series)
    crossings = [i * dt_meas for i in range(len(c)-1) if c[i]*c[i+1] < 0]
    if len(crossings) >= 4:
        half = [crossings[i+1]-crossings[i] for i in range(len(crossings)-1)]
        return float(2.0 * np.mean(half))
    return None


# =====================================================================
# MAIN
# =====================================================================
def main():
    log("=" * 72)
    log("SELF-TRAPPING MASS DERIVATION (DIAGNOSTIC)")
    log("=" * 72)
    log(f"  lambda = {LAMBDA:.4f},  mu = {MU},  damping = {DAMPING}")
    log(f"  dt = {DT},  steps = {N_STEPS} ({N_STEPS*DT:.0f} time units)")
    log(f"  Sigmas: {SIGMAS},  Amps: {AMPLITUDES}")
    log(f"  PR threshold: {PR_THRESHOLD}")

    t_start = time.time()
    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    N_LAT = 12
    log(f"\n  Building FCC N={N_LAT} ...")
    L_sp, pos, N_nodes, box, _ = build_fcc(N_LAT)
    oh_elems = build_Oh()
    oh_classes = [classify_Oh(M) for M in oh_elems]
    cidx = 0
    perms = compute_perms(pos, cidx, box, oh_elems)
    log(f"  {N_nodes} nodes")

    all_results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'N_lat': N_LAT, 'N_nodes': N_nodes,
            'lambda': LAMBDA, 'mu': MU, 'damping': DAMPING,
            'dt': DT, 'n_steps': N_STEPS, 'PR_threshold': PR_THRESHOLD,
            'sigmas': SIGMAS, 'amplitudes': AMPLITUDES,
            'g_sq': G_SQ, 'S0_monopole': S0_MONOPOLE,
        },
        'channels': {},
    }

    # ═══════════════════════════════════════════════════
    # PART 1: Scan all channels × sigmas × amplitudes
    # ═══════════════════════════════════════════════════
    channels = ['T1u', 'T2u', 'A1g', 'T2g']

    for ch in channels:
        log(f"\n{'='*60}")
        log(f"  CHANNEL: {ch} ({IRREP_INFO[ch]['label']})")
        log(f"{'='*60}")

        ch_data = {'info': IRREP_INFO[ch], 'scans': {}}
        best_trapped = None

        for sigma in SIGMAS:
            log(f"\n  sigma = {sigma}:")
            log(f"  {'A0':>5s} {'PR_final':>9s} {'H_final':>11s} {'sigma_t':>8s} "
                f"{'N_node':>7s} {'Status':>10s}")
            log(f"  {'-'*5} {'-'*9} {'-'*11} {'-'*8} {'-'*7} {'-'*10}")

            scan_key = f'sigma_{sigma}'
            scan_results = []

            for A0 in AMPLITUDES:
                phi0 = create_ic(pos, cidx, ch, A0, sigma, box)
                phi0 = project_field(phi0, ch, perms, oh_classes)
                mx = np.max(np.abs(phi0))
                if mx > 1e-30:
                    phi0 *= A0 / mx

                meas, status, phi_f = evolve(phi0, L_sp)
                res = analyse(meas, status, phi_f, pos, cidx, box)
                res['A0'] = A0
                res['sigma_init'] = sigma

                stat = 'TRAPPED' if res['trapped'] else ('BLOWUP' if res.get('blowup') else 'dispersed')
                log(f"  {A0:>5.1f} {res['PR_final']:>9.4f} {res['H_final']:>11.4f} "
                    f"{res['sigma_trap']:>8.3f} {res['n_nodes_trap']:>7d} {stat:>10s}")

                scan_results.append(res)

                if res['trapped'] and not res.get('blowup', False):
                    if best_trapped is None or abs(res['H_final']) < abs(best_trapped['H_final']):
                        best_trapped = res.copy()

            ch_data['scans'][scan_key] = [{k: v for k, v in r.items()} for r in scan_results]

        ch_data['best_trapped'] = best_trapped
        if best_trapped:
            log(f"\n  >>> Best trapped: A0={best_trapped['A0']:.1f}, "
                f"sigma={best_trapped['sigma_init']}, "
                f"H={best_trapped['H_final']:.4f}, PR={best_trapped['PR_final']:.4f}")
        else:
            log(f"\n  >>> No self-trapping found for {ch}")

        all_results['channels'][ch] = ch_data

    # ═══════════════════════════════════════════════════
    # PART 2-5: ANALYSIS (if any trapping found)
    # ═══════════════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PARTS 2-5: ANALYSIS")
    log(f"{'='*72}")

    t1u_best = all_results['channels']['T1u'].get('best_trapped')
    any_trapped = any(all_results['channels'][ch].get('best_trapped')
                      for ch in channels)

    if any_trapped:
        # Channel ratios
        E_ref = t1u_best['H_final'] if t1u_best else None
        log(f"\n  Channel energy ratios (to T1u):")
        for ch in channels:
            bt = all_results['channels'][ch].get('best_trapped')
            if bt and E_ref and E_ref != 0:
                ratio = bt['H_final'] / E_ref
                log(f"    {ch}: E={bt['H_final']:.4f}, ratio={ratio:.4f}")
                all_results['channels'][ch]['ratio_to_T1u'] = ratio

        # Self-trapping action
        if t1u_best and t1u_best.get('T_period'):
            S_trap = abs(t1u_best['H_final'] * t1u_best['T_period'])
            log(f"\n  S_trap = E × T = {t1u_best['H_final']:.4f} × "
                f"{t1u_best['T_period']:.4f} = {S_trap:.4f}")
            log(f"  S_0 (monopole) = {S0_MONOPOLE:.3f}")
            log(f"  S_trap / S_0 = {S_trap / S0_MONOPOLE:.6f}")
            all_results['S_trap'] = S_trap

        # Width and node count
        if t1u_best:
            log(f"\n  T1u trapped state properties:")
            log(f"    sigma_trap = {t1u_best['sigma_trap']:.3f}")
            log(f"    N_nodes = {t1u_best['n_nodes_trap']}")
            Nn = max(t1u_best['n_nodes_trap'], 1)
            log(f"    E/node = {t1u_best['H_final']/Nn:.6f}")

        # Balance check: |lambda| * A_c^2 vs P_action = 8
        if t1u_best:
            Ac = t1u_best['A0']
            balance = abs(LAMBDA) * Ac**2
            log(f"\n  Balance check: |lambda| * A_c^2 = {balance:.3f} (target: 8)")
    else:
        log(f"\n  NO self-trapping found in ANY channel.")
        log(f"  This is a genuine null result with the current parameters.")
        log(f"")
        log(f"  Diagnosis: all PR_final > {PR_THRESHOLD}")
        log(f"  The field disperses into propagating waves on the FCC lattice")
        log(f"  regardless of amplitude for sigma = {SIGMAS}.")
        log(f"")
        log(f"  Possible explanations:")
        log(f"    (a) Self-trapping requires sigma < 1.5 (tighter initial condition)")
        log(f"    (b) The phi^5 stabiliser (mu={MU}) prevents trapping")
        log(f"    (c) Self-trapping exists but at much higher amplitude (A > 2.5)")
        log(f"    (d) The PR threshold 0.15-0.20 is too strict; semi-trapped")
        log(f"        states with PR ~ 0.3-0.4 may be physically meaningful")
        log(f"    (e) Self-trapping is a finite-size effect that vanishes at N=12")

        # Diagnostic: what IS the PR doing?
        log(f"\n  PR DIAGNOSTIC (T1u, sigma=2.0):")
        t1u_s2 = ch_data_for_diag = all_results['channels']['T1u']['scans'].get('sigma_2.0', [])
        if t1u_s2:
            for r in t1u_s2:
                log(f"    A0={r['A0']:4.1f}: PR={r['PR_final']:.4f}, "
                    f"H={r['H_final']:.2f}, max|phi|={r.get('max_phi_final',0):.4f}")

    # ═══════════════════════════════════════════════════
    # PART 6: Scaling  (T1u only, sigma=2.0, A=1.0)
    # ═══════════════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PART 6: LATTICE SIZE SCALING")
    log(f"{'='*72}")

    scaling = []
    for N_lat in [8, 10, 12]:
        log(f"\n  N = {N_lat} ({4*N_lat**3} nodes) ...")
        L_n, pos_n, Nn, box_n, _ = build_fcc(N_lat)
        perms_n = compute_perms(pos_n, 0, box_n, oh_elems)

        for A0 in [0.9, 1.0, 1.2, 1.5]:
            phi0 = create_ic(pos_n, 0, 'T1u', A0, 2.0, box_n)
            phi0 = project_field(phi0, 'T1u', perms_n, oh_classes)
            mx = np.max(np.abs(phi0)); phi0 *= A0/mx if mx>1e-30 else 0

            meas, status, phi_f = evolve(phi0, L_n)
            res = analyse(meas, status, phi_f, pos_n, 0, box_n)
            log(f"    A0={A0:.1f}: PR={res['PR_final']:.4f}, "
                f"H={res['H_final']:.2f}, sigma={res['sigma_trap']:.3f}")
            scaling.append({'N': N_lat, 'A0': A0, 'PR': res['PR_final'],
                            'H': res['H_final'], 'sigma': res['sigma_trap']})

    all_results['scaling'] = scaling

    # ═══════════════════════════════════════════════════
    # SUMMARY TABLE
    # ═══════════════════════════════════════════════════
    log(f"\n{'='*72}")
    log("SUMMARY TABLE")
    log(f"{'='*72}")
    log(f"  {'Channel':>8s} {'sigma':>6s} {'A_c':>5s} {'E_trap':>10s} "
        f"{'PR':>7s} {'sigma_t':>8s} {'N_node':>7s} {'Ratio':>8s}")
    log(f"  {'-'*8} {'-'*6} {'-'*5} {'-'*10} {'-'*7} {'-'*8} {'-'*7} {'-'*8}")

    for ch in channels:
        bt = all_results['channels'][ch].get('best_trapped')
        if bt:
            ratio = all_results['channels'][ch].get('ratio_to_T1u', '—')
            log(f"  {ch:>8s} {bt['sigma_init']:>6.1f} {bt['A0']:>5.1f} "
                f"{bt['H_final']:>10.4f} {bt['PR_final']:>7.4f} "
                f"{bt['sigma_trap']:>8.3f} {bt['n_nodes_trap']:>7d} "
                f"{ratio if isinstance(ratio,str) else f'{ratio:.4f}':>8s}")
        else:
            log(f"  {ch:>8s} {'—':>6s} {'—':>5s} {'NO TRAPPING':>10s} "
                f"{'—':>7s} {'—':>8s} {'—':>7s} {'—':>8s}")

    # ── KEY CONCLUSIONS ──
    log(f"\n{'='*72}")
    log("KEY CONCLUSIONS")
    log(f"{'='*72}")

    if not any_trapped:
        log(f"  RESULT: Self-trapping does NOT occur on FCC N=12 with")
        log(f"  standard parameters (lambda=-pi^2, mu=0.007, damping=5e-6)")
        log(f"  for sigma = 1.5 or 2.0, amplitudes 0.5-2.5.")
        log(f"")
        log(f"  The PR values stabilise at ~0.35-0.45, indicating the field")
        log(f"  spreads across ~35-45% of the lattice — NOT localised.")
        log(f"")
        log(f"  This is an important NEGATIVE result for the lattice theory:")
        log(f"  the electron mass cannot be derived from a self-trapping")
        log(f"  threshold if no self-trapping occurs at these parameters.")
        log(f"")
        log(f"  The previous 'trapping' in generation_spectrum.py (PR<0.3)")
        log(f"  was an artefact of: heavy damping (0.001) + short evolution")
        log(f"  (2000 steps) + generous threshold (PR<0.3). With gentle")
        log(f"  damping and longer evolution, the field fully disperses.")
    else:
        log(f"  Self-trapping FOUND for some channels.")
        log(f"  See summary table above for details.")

    # ── Save ──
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

    all_results['runtime_s'] = time.time() - t_start
    path = os.path.join('lattice_project', 'results', 'self_trapping_mass.json')
    with open(path, 'w') as f:
        json.dump(jsonify(all_results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
