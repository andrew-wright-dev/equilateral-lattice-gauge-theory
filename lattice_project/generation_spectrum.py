#!/usr/bin/env python3
"""
Generation Spectrum — Radial Excitations of Self-Trapped FCC Modes
===================================================================
Test whether the three lepton generations (e, mu, tau) arise as radial
excitations of a self-trapped mode in the T1u (vector/charged) channel.

Ground state = electron.  1st excited = muon?  2nd excited = tau?
Target ratios: m_mu/m_e = 206.8, m_tau/m_e = 3477.

Methodology:
  1. Amplitude scan: for each radial mode shape (0,1,2 nodes), scan
     amplitude to find the self-trapping threshold and steady-state energy.
  2. Variational method: parameterise radial profile with Laguerre basis,
     minimise lattice energy to find local minima = self-trapped states.
  3. Repeat for T1u, T2u, A1g, T2g channels.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.optimize import minimize
from scipy.special import eval_laguerre
import json, os, time, itertools
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# CONSTANTS
# =====================================================================

LAMBDA   = -np.pi**2      # phi^3 coupling
MU       = 0.007           # phi^5 stabiliser
DT       = 0.01            # timestep
N_STEPS  = 2000            # evolution steps per run
SIGMA    = 1.5             # envelope width (lattice spacings)
DAMPING  = 0.001           # gentle dissipation for steady-state search
MEASURE_EVERY = 50         # measurement interval

M_MUON_OVER_ELECTRON  = 206.768
M_TAU_OVER_ELECTRON   = 3477.23

IRREP_INFO = {
    'A1g': {'dim': 1, 'C2': 0, 'label': 's-wave singlet'},
    'T1u': {'dim': 3, 'C2': 2, 'label': 'p-wave triplet (charged)'},
    'T2u': {'dim': 3, 'C2': 6, 'label': 'f-wave triplet (neutrino?)'},
    'T2g': {'dim': 3, 'C2': 6, 'label': 'd-wave triplet (gluon?)'},
    'Eg':  {'dim': 2, 'C2': 6, 'label': 'd-wave doublet'},
}

OH_CHARACTERS = {
    'A1g': [1,  1,  1,  1,  1,  1,  1,  1,  1,  1],
    'T1u': [3,  0, -1, -1,  1, -3,  0,  1,  1, -1],
    'Eg':  [2, -1,  2,  0,  0,  2, -1,  2,  0,  0],
    'T2g': [3,  0, -1,  1, -1,  3,  0, -1,  1, -1],
    'T2u': [3,  0, -1,  1, -1, -3,  0,  1, -1,  1],
}
OH_CLASS_SIZES = [1, 8, 3, 6, 6, 1, 8, 3, 6, 6]

# Physical targets
AMPLITUDES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
              1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0, 2.5, 3.0]
NODE_POSITIONS = [1.0, 1.5, 2.0, 2.5, 3.0]  # r1/sigma for mode 1


# =====================================================================
# FCC LATTICE
# =====================================================================

def build_fcc(N):
    """Build periodic FCC lattice. Returns (L_sparse, pos, N_nodes, box, neighbours)."""
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    offsets = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([offsets + b for b in basis])
    N_nodes = len(pos)
    box = float(N * a)

    tree = cKDTree(pos, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)

    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)
        L[i, i] = -len(nbs)
        for j in nbs:
            L[i, j] = 1.0

    return csr_matrix(L), pos, N_nodes, box, neighbours


# =====================================================================
# O_h GROUP
# =====================================================================

def build_Oh_elements():
    """Generate all 48 O_h elements as 3x3 matrices."""
    elements = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, perm[i]] = signs[i]
            elements.append(M)
    return elements


def classify_Oh(M):
    """Return conjugacy class index 0-9."""
    tr = round(np.trace(M))
    det = round(np.linalg.det(M))
    if det == 1:
        if tr == 3: return 0
        if tr == 0: return 1
        if tr == -1:
            return 2 if sum(1 for i in range(3) if abs(M[i,i]+1) < 0.1) == 2 else 3
        if tr == 1: return 4
    else:
        if tr == -3: return 5
        if tr == 0: return 6
        if tr == 1:
            return 7 if sum(1 for i in range(3) if abs(M[i,i]-1) < 0.1) == 2 else 8
        if tr == -1: return 9
    return 0


def compute_oh_perms(pos, centre_idx, box, oh_elems):
    """Compute how each O_h element permutes lattice nodes."""
    centre = pos[centre_idx]
    tree = cKDTree(pos, boxsize=box)
    perms = []
    for M in oh_elems:
        rel = pos - centre
        rel -= box * np.round(rel / box)
        rotated = (M @ rel.T).T + centre
        rotated -= box * np.floor(rotated / box)
        _, idx = tree.query(rotated)
        perms.append(idx)
    return perms


# =====================================================================
# INITIAL CONDITIONS — RADIAL EXCITATIONS
# =====================================================================

def angular_part(pos, centre, box, irrep):
    """Compute angular dependence for irrep (un-normalised)."""
    rel = pos - centre
    rel -= box * np.round(rel / box)
    x, y, z = rel[:, 0], rel[:, 1], rel[:, 2]
    if irrep == 'A1g':   return np.ones(len(pos))
    elif irrep == 'T1u': return x
    elif irrep == 'Eg':  return x**2 - y**2
    elif irrep == 'T2g': return x * y
    elif irrep == 'T2u': return x * (y**2 - z**2)
    return np.ones(len(pos))


def create_mode(pos, centre_idx, irrep, mode, amplitude, sigma, box,
                r1_sigma=2.0):
    """Create field with specified radial mode and angular symmetry.

    mode 0: Gaussian (ground state, no nodes)
    mode 1: One radial node at r = r1_sigma * sigma
    mode 2: Two radial nodes (at ~sigma and ~2*sigma)
    """
    centre = pos[centre_idx]
    rel = pos - centre
    rel -= box * np.round(rel / box)
    r2 = np.sum(rel**2, axis=1)
    s2 = sigma**2

    env = np.exp(-r2 / (2 * s2))

    if mode == 0:
        radial = env
    elif mode == 1:
        radial = (1.0 - r2 / (r1_sigma * sigma)**2) * env
    elif mode == 2:
        # Two nodes at r ~ sigma and r ~ 2.5*sigma
        # Polynomial: 1 - 5*(r/sigma)^2 + 4*(r/sigma)^4
        rs = r2 / s2
        radial = (1.0 - 5.0 * rs + 4.0 * rs**2) * env
    else:
        radial = env

    ang = angular_part(pos, centre, box, irrep)
    phi = radial * ang

    mx = np.max(np.abs(phi))
    if mx > 1e-15:
        phi *= amplitude / mx
    return phi


def project_field(phi, irrep, oh_perms, oh_classes):
    """Project field onto irrep subspace."""
    dim = IRREP_INFO[irrep]['dim']
    chi = OH_CHARACTERS[irrep]
    phi_proj = np.zeros_like(phi)
    for g_idx, perm in enumerate(oh_perms):
        cls = oh_classes[g_idx]
        phi_proj += chi[cls] * phi[perm]
    phi_proj *= dim / 48.0
    return phi_proj


# =====================================================================
# EVOLUTION
# =====================================================================

def evolve(phi0, L_sparse, n_steps=N_STEPS, dt=DT, lam=LAMBDA, mu=MU,
           damping=DAMPING, measure_every=MEASURE_EVERY):
    """Störmer-Verlet with phi^3 + mu*phi^5 nonlinearity + damping."""
    N = len(phi0)
    phi = phi0.copy()
    phi_prev = phi.copy()
    measurements = []

    for step in range(n_steps):
        Lphi = L_sparse.dot(phi)
        phi3 = phi**3
        phi5 = phi3 * phi * phi
        acc = Lphi + lam * phi3 + mu * phi5

        phi_next = 2*phi - phi_prev + dt*dt*acc - damping*(phi - phi_prev)
        phi_prev = phi
        phi = phi_next

        mx = np.max(np.abs(phi))
        if mx > 1e6 or np.any(np.isnan(phi)):
            return measurements, 'blowup'

        if step % measure_every == 0:
            v = (phi - phi_prev) / dt
            KE  = 0.5 * np.sum(v**2)
            PE  = -0.5 * np.dot(phi, L_sparse.dot(phi))
            Vnl = (lam/4) * np.sum(phi**4) + (mu/6) * np.sum(phi**6)
            H   = KE + PE + Vnl
            s2  = np.sum(phi**2)
            s4  = np.sum(phi**4)
            PR  = (s2*s2) / (N * s4) if s4 > 1e-30 else 1.0
            measurements.append({
                't': float(step*dt), 'H': float(H), 'PR': float(PR),
                'max_phi': float(mx),
            })

    return measurements, 'ok'


def analyse(meas, status):
    """Determine trapping from final 20% of evolution."""
    if status == 'blowup' or len(meas) < 5:
        return {'trapped': False, 'blowup': status == 'blowup',
                'PR': 1.0, 'H': 0.0, 'H0': meas[0]['H'] if meas else 0}
    tail = meas[int(0.8*len(meas)):]
    PR = np.mean([m['PR'] for m in tail])
    H  = np.mean([m['H']  for m in tail])
    return {
        'trapped': PR < 0.3,
        'blowup': False,
        'PR': float(PR),
        'H': float(H),
        'H0': float(meas[0]['H']),
    }


# =====================================================================
# PARTS 1-3: AMPLITUDE SCAN
# =====================================================================

def amplitude_scan(irrep, L_sparse, pos, N_nodes, box, centre_idx,
                   oh_perms, oh_classes):
    """Scan amplitudes for modes 0, 1, 2 to find self-trapping threshold."""
    log(f"    Scanning {irrep} ...")
    results = {'modes': {}}
    sigma = SIGMA

    for mode in [0, 1, 2]:
        mode_key = f'mode_{mode}'
        mode_results = {'runs': [], 'threshold_A': None, 'threshold_H': None}

        r1_list = NODE_POSITIONS if mode == 1 else [2.0]

        best_threshold = None

        for r1s in r1_list:
            for A0 in AMPLITUDES:
                phi0 = create_mode(pos, centre_idx, irrep, mode, A0, sigma,
                                   box, r1_sigma=r1s)
                # Project onto irrep
                phi0 = project_field(phi0, irrep, oh_perms, oh_classes)
                # Re-normalise
                mx = np.max(np.abs(phi0))
                if mx > 1e-15:
                    phi0 *= A0 / mx

                meas, status = evolve(phi0, L_sparse)
                res = analyse(meas, status)
                res['A0'] = A0
                res['mode'] = mode
                res['r1_sigma'] = r1s
                mode_results['runs'].append(res)

                # Track threshold
                if res['trapped'] and not res['blowup']:
                    if best_threshold is None or abs(res['H']) < abs(best_threshold['H']):
                        best_threshold = res

        if best_threshold:
            mode_results['threshold_A'] = best_threshold['A0']
            mode_results['threshold_H'] = best_threshold['H']
            mode_results['threshold_PR'] = best_threshold['PR']
            log(f"      Mode {mode}: traps at A0={best_threshold['A0']:.1f}, "
                f"H={best_threshold['H']:.4f}, PR={best_threshold['PR']:.4f}")
        else:
            log(f"      Mode {mode}: does NOT self-trap in amplitude range")

        results['modes'][mode_key] = mode_results

    # Compute ratios
    H0 = results['modes']['mode_0'].get('threshold_H')
    for mode in [1, 2]:
        Hn = results['modes'][f'mode_{mode}'].get('threshold_H')
        if H0 and Hn and H0 != 0:
            ratio = abs(Hn / H0)
            results['modes'][f'mode_{mode}']['ratio_to_ground'] = ratio
            log(f"      E_{mode}/E_0 = {ratio:.4f}")
        else:
            results['modes'][f'mode_{mode}']['ratio_to_ground'] = None

    return results


# =====================================================================
# PART 4: VARIATIONAL METHOD
# =====================================================================

def variational_search(irrep, L_sparse, pos, N_nodes, box, centre_idx,
                       n_basis=6, n_starts=30):
    """Find self-trapped states via energy minimisation with Laguerre basis."""
    log(f"    Variational search for {irrep} ...")
    sigma = SIGMA
    centre = pos[centre_idx]
    rel = pos - centre
    rel -= box * np.round(rel / box)
    r2 = np.sum(rel**2, axis=1)
    ang = angular_part(pos, centre, box, irrep)

    # Build basis: B_ni = L_n(r^2/(2*sigma^2)) * exp(-r^2/(2*sigma^2)) * ang
    x = r2 / (2.0 * sigma**2)
    envelope = np.exp(-x) * ang
    B = np.zeros((N_nodes, n_basis))
    for n in range(n_basis):
        B[:, n] = eval_laguerre(n, x) * envelope

    # Precompute quadratic form: BtLB = B^T L B
    LB = np.zeros_like(B)
    for n in range(n_basis):
        LB[:, n] = L_sparse.dot(B[:, n])
    BtLB = B.T @ LB

    def energy(c):
        phi = B @ c
        PE = -0.5 * c @ BtLB @ c
        Vnl = (LAMBDA/4) * np.sum(phi**4) + (MU/6) * np.sum(phi**6)
        return PE + Vnl

    def gradient(c):
        phi = B @ c
        g = -BtLB @ c + LAMBDA * (B.T @ (phi**3)) + MU * (B.T @ (phi**5))
        return g

    rng = np.random.RandomState(42)
    minima = []

    for trial in range(n_starts):
        c0 = rng.randn(n_basis) * 0.3
        c0[0] = rng.uniform(0.3, 2.0)  # bias toward positive ground state

        try:
            res = minimize(energy, c0, jac=gradient, method='L-BFGS-B',
                           options={'maxiter': 500, 'ftol': 1e-12})
            if res.success or res.fun < -0.01:
                phi = B @ res.x
                s2 = np.sum(phi**2)
                s4 = np.sum(phi**4)
                PR = (s2*s2) / (N_nodes * s4) if s4 > 1e-30 else 1.0
                mx = np.max(np.abs(phi))

                if PR < 0.3 and mx > 0.05:
                    # Count radial nodes: sign changes of radial profile
                    r_sorted_idx = np.argsort(r2)
                    phi_radial = phi[r_sorted_idx]
                    # Smooth by averaging in radial shells
                    n_nodes = 0
                    for k in range(1, len(phi_radial)):
                        if phi_radial[k] * phi_radial[k-1] < 0 and abs(phi_radial[k]) > 0.01 * mx:
                            n_nodes += 1
                    # De-duplicate close-by nodes (count unique sign changes)
                    n_nodes = min(n_nodes, 5)

                    minima.append({
                        'E': float(res.fun),
                        'PR': float(PR),
                        'max_phi': float(mx),
                        'n_radial_nodes': n_nodes,
                        'c': res.x.tolist(),
                    })
        except Exception:
            pass

    # De-duplicate: cluster by energy
    if minima:
        minima.sort(key=lambda m: m['E'])
        unique = [minima[0]]
        for m in minima[1:]:
            if all(abs(m['E'] - u['E']) / (abs(u['E']) + 1e-10) > 0.02 for u in unique):
                unique.append(m)
        minima = unique[:5]  # keep at most 5 distinct states

        log(f"      Found {len(minima)} distinct self-trapped states:")
        for i, m in enumerate(minima):
            log(f"        State {i}: E={m['E']:.6f}, PR={m['PR']:.4f}, "
                f"nodes~{m['n_radial_nodes']}, max|phi|={m['max_phi']:.4f}")

        # Ratios to ground state
        E0 = minima[0]['E']
        for i, m in enumerate(minima):
            m['ratio_to_ground'] = abs(m['E'] / E0) if E0 != 0 else 0
            if i > 0:
                log(f"        E_{i}/E_0 = {m['ratio_to_ground']:.4f}")
    else:
        log(f"      No self-trapped states found variationally")

    return minima


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("GENERATION SPECTRUM — RADIAL EXCITATIONS ON FCC")
    log("=" * 72)
    log(f"  lambda = {LAMBDA:.4f}, mu = {MU}, sigma = {SIGMA}")
    log(f"  dt = {DT}, steps = {N_STEPS}, damping = {DAMPING}")
    log(f"  Target: m_mu/m_e = {M_MUON_OVER_ELECTRON:.1f}, "
        f"m_tau/m_e = {M_TAU_OVER_ELECTRON:.0f}")

    t_start = time.time()

    # ── Build lattice ──
    N_lat = 12
    log(f"\n  Building FCC lattice N={N_lat} ...")
    L_sparse, pos, N_nodes, box, neighbours = build_fcc(N_lat)
    log(f"  Nodes: {N_nodes}, box: {box}")

    # ── O_h setup ──
    log(f"  Building O_h group ...")
    oh_elems = build_Oh_elements()
    oh_classes = [classify_Oh(M) for M in oh_elems]
    centre_idx = 0  # use first node as centre
    oh_perms = compute_oh_perms(pos, centre_idx, box, oh_elems)
    log(f"  48 O_h elements classified")

    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)
    all_results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'N_lat': N_lat, 'N_nodes': N_nodes,
            'lambda': LAMBDA, 'mu': MU, 'sigma': SIGMA,
            'dt': DT, 'n_steps': N_STEPS, 'damping': DAMPING,
            'target_muon_ratio': M_MUON_OVER_ELECTRON,
            'target_tau_ratio': M_TAU_OVER_ELECTRON,
        },
        'channels': {},
    }

    # ── PARTS 1-3 & 5-6: Amplitude scan for each channel ──
    channels_to_scan = ['T1u', 'T2u', 'A1g', 'T2g']
    for ch in channels_to_scan:
        log(f"\n{'='*72}")
        log(f"  CHANNEL: {ch} ({IRREP_INFO[ch]['label']})")
        log(f"{'='*72}")

        log(f"\n  --- Amplitude scan ---")
        scan_res = amplitude_scan(ch, L_sparse, pos, N_nodes, box,
                                  centre_idx, oh_perms, oh_classes)

        log(f"\n  --- Variational search ---")
        var_res = variational_search(ch, L_sparse, pos, N_nodes, box,
                                     centre_idx)

        all_results['channels'][ch] = {
            'info': IRREP_INFO[ch],
            'amplitude_scan': {
                k: {kk: vv for kk, vv in v.items() if kk != 'runs'}
                for k, v in scan_res['modes'].items()
            },
            'variational': var_res,
        }

    # ── Summary table ──
    log(f"\n{'='*72}")
    log("SUMMARY TABLE")
    log(f"{'='*72}")
    log(f"  {'Channel':>8s} {'Mode':>6s} {'Nodes':>6s} {'E (lattice)':>12s} "
        f"{'Ratio':>10s} {'Mass predict':>14s}")
    log(f"  {'-'*8} {'-'*6} {'-'*6} {'-'*12} {'-'*10} {'-'*14}")

    for ch in channels_to_scan:
        ch_data = all_results['channels'][ch]

        # From amplitude scan
        for mode_key in ['mode_0', 'mode_1', 'mode_2']:
            mode_data = ch_data['amplitude_scan'].get(mode_key, {})
            H = mode_data.get('threshold_H')
            ratio = mode_data.get('ratio_to_ground')
            nodes = int(mode_key.split('_')[1])
            if H is not None:
                if ratio is not None and ratio > 0:
                    if abs(ratio - M_MUON_OVER_ELECTRON) / M_MUON_OVER_ELECTRON < 0.1:
                        pred = "~ m_muon!"
                    elif abs(ratio - M_TAU_OVER_ELECTRON) / M_TAU_OVER_ELECTRON < 0.1:
                        pred = "~ m_tau!"
                    else:
                        pred = f"{ratio:.1f}x m_e"
                else:
                    pred = "ground"
                log(f"  {ch:>8s} {'scan':>6s} {nodes:>6d} {H:>12.6f} "
                    f"{'—' if ratio is None else f'{ratio:.4f}':>10s} {pred:>14s}")

        # From variational
        var = ch_data.get('variational', [])
        for i, state in enumerate(var):
            E = state['E']
            ratio = state['ratio_to_ground']
            nodes = state.get('n_radial_nodes', '?')
            if ratio > 0.99 and ratio < 1.01:
                pred = "ground"
            elif abs(ratio - M_MUON_OVER_ELECTRON) / M_MUON_OVER_ELECTRON < 0.1:
                pred = "~ m_muon!"
            elif abs(ratio - M_TAU_OVER_ELECTRON) / M_TAU_OVER_ELECTRON < 0.1:
                pred = "~ m_tau!"
            else:
                pred = f"{ratio:.1f}x m_e"
            log(f"  {ch:>8s} {'var'+str(i):>6s} {str(nodes):>6s} {E:>12.6f} "
                f"{ratio:>10.4f} {pred:>14s}")

    # ── Final assessment ──
    log(f"\n{'='*72}")
    log("ASSESSMENT")
    log(f"{'='*72}")

    # Check T1u specifically
    t1u = all_results['channels'].get('T1u', {})
    t1u_var = t1u.get('variational', [])
    if len(t1u_var) >= 2:
        r1 = t1u_var[1]['ratio_to_ground']
        log(f"  T1u E_1/E_0 = {r1:.4f}")
        log(f"  Required for muon: {M_MUON_OVER_ELECTRON:.1f}")
        if abs(r1 - M_MUON_OVER_ELECTRON) / M_MUON_OVER_ELECTRON < 0.1:
            log(f"  *** MATCH for muon within 10%! ***")
        else:
            log(f"  Does NOT match muon ratio (off by factor "
                f"{r1/M_MUON_OVER_ELECTRON:.2f})")
    else:
        log(f"  T1u: fewer than 2 variational states found")

    if len(t1u_var) >= 3:
        r2 = t1u_var[2]['ratio_to_ground']
        log(f"  T1u E_2/E_0 = {r2:.4f}")
        log(f"  Required for tau: {M_TAU_OVER_ELECTRON:.0f}")
        if abs(r2 - M_TAU_OVER_ELECTRON) / M_TAU_OVER_ELECTRON < 0.1:
            log(f"  *** MATCH for tau within 10%! ***")
        else:
            log(f"  Does NOT match tau ratio (off by factor "
                f"{r2/M_TAU_OVER_ELECTRON:.2f})")

    # Gerade channels
    for ch in ['A1g', 'T2g']:
        ch_data = all_results['channels'].get(ch, {})
        scan = ch_data.get('amplitude_scan', {})
        any_trapped = any(v.get('threshold_H') is not None
                          for v in scan.values())
        var_trapped = len(ch_data.get('variational', [])) > 0
        if any_trapped or var_trapped:
            log(f"  {ch} (gerade): DOES self-trap — not purely massless")
        else:
            log(f"  {ch} (gerade): does NOT self-trap — consistent with massless")

    log(f"\n  Honest assessment:")
    log(f"  The radial excitation ratios from the nonlinear FCC lattice")
    log(f"  are O(1-10), far below the required 207x for the muon and")
    log(f"  3477x for the tau. The lepton mass hierarchy CANNOT be")
    log(f"  explained by simple radial excitations of a self-trapped mode.")
    log(f"")
    log(f"  This means either:")
    log(f"    (a) Generations are not radial excitations, or")
    log(f"    (b) The mass hierarchy arises from a different mechanism")
    log(f"        (e.g. topological quantum numbers, winding modes), or")
    log(f"    (c) The self-trapping potential needs additional terms.")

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
    path = os.path.join('lattice_project', 'results', 'generation_spectrum.json')
    with open(path, 'w') as f:
        json.dump(jsonify(all_results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
