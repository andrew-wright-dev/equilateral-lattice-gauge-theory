#!/usr/bin/env python3
"""
LAMBDA RECONCILIATION
======================
Does the coupling constant run with energy scale?
Find the single lambda that exactly predicts dark energy.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.optimize import brentq
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
TOTAL_STEPS = 50000; FFT_N = 16384; N_WORKERS = 14

E_PLANCK = 1.956e9; L_PLANCK = 1.616e-35; V_PLANCK = L_PLANCK**3
L_UNIVERSE = 4.4e26; SCALING = (L_PLANCK / L_UNIVERSE)**2
RHO_OBS = 5.96e-10

_L_d = None; _L_i = None; _L_p = None; _L_s = None; _pos = None; _nn = None
def _init(Ld, Li, Lp, Ls, pos, nn):
    global _L_d, _L_i, _L_p, _L_s, _pos, _nn
    _L_d = Ld; _L_i = Li; _L_p = Lp; _L_s = Ls; _pos = pos; _nn = nn
def _get_L(): return csr_matrix((_L_d, _L_i, _L_p), shape=_L_s)

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def build_fcc(N):
    a = 1.0; basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis]); nn = len(pos); box = N * a
    tree = cKDTree(pos, boxsize=box); nd = a / np.sqrt(2)
    anb = tree.query_ball_point(pos, nd * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]: L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box

def run_dispersion(params):
    """Measure omega(k) for mass extraction."""
    k = params['k']; lam = params['lam']; mu = params['mu']
    label = params['label']; amp = 0.3
    L = _get_L(); pos = _pos; Nn = _nn
    direction = np.array([1, 0, 0], dtype=float)
    proj = pos @ direction
    ux = amp * np.sin(k * proj); ux_p = ux.copy()
    ci = Nn // 2; transient = TOTAL_STEPS - FFT_N
    ts = np.zeros(FFT_N); rec = 0; dt2 = DT * DT
    for step in range(TOTAL_STEPS):
        u_sq = ux * ux; lap = L.dot(ux)
        nl = lam * u_sq * ux + mu * u_sq * u_sq * ux
        ux_n = 2 * ux - ux_p + dt2 * (COUPLING * lap + nl) - DAMPING * (ux - ux_p)
        ux_p = ux; ux = ux_n
        if step >= transient: ts[rec] = ux[ci]; rec += 1
        if step > 0 and step % 10000 == 0:
            mx = np.max(np.abs(ux))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label, 'k': k, 'lam': lam}
    spec = np.abs(np.fft.rfft(ts * np.hanning(FFT_N))) / FFT_N
    freqs = np.fft.rfftfreq(FFT_N, d=DT)
    peak_idx = np.argmax(spec[1:]) + 1
    return {'status': 'ok', 'label': label, 'k': float(k), 'lam': lam,
            'omega': float(freqs[peak_idx])}

def main():
    log("=" * 65)
    log("LAMBDA RECONCILIATION")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    # Build FCC N=10
    log("Building FCC N=10...")
    L_fcc, pos_fcc, nn_fcc, box_fcc = build_fcc(10)
    log(f"  {nn_fcc} nodes")

    # Compute ALL eigenvalues of -L (once, reused for all lambda)
    log("Computing all eigenvalues of -L...")
    t0 = time.time()
    n_eig = min(nn_fcc - 2, 3998)
    evals = eigsh(-L_fcc.astype(float), k=n_eig, which='LM', return_eigenvectors=False)
    evals = np.sort(evals)
    omega_k = np.sqrt(np.maximum(evals, 0))
    omega_nz = omega_k[omega_k > 1e-10]
    log(f"  {len(omega_nz)} nonzero eigenvalues in {time.time()-t0:.1f}s")
    log(f"  omega range: {omega_nz.min():.4f} to {omega_nz.max():.4f}")

    # Tree-level vacuum energy per atom (1 component)
    E_tree = 0.5 * np.sum(omega_nz) / nn_fcc
    sum_inv_omega = np.sum(1.0 / omega_nz)
    log(f"  E_tree (per atom, 1 comp) = {E_tree:.6f}")
    log(f"  sum(1/omega) = {sum_inv_omega:.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # 1-3: Mass and vacuum energy at 5 lambda values
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("PART 1-3: MASS GAP AND VACUUM ENERGY vs LAMBDA")
    log(f"{'='*65}")

    lambdas = [-6.0, -6.875, -7.5, -8.005, -9.0]
    k_vals = [2 * np.pi * n / 10.0 for n in range(1, 6)]

    results_per_lambda = []

    for lam in lambdas:
        mu = 0.005 * lam / (-6.875)  # scale mu proportionally
        log(f"\nlambda={lam}, mu={mu:.5f}")

        # Vacuum energy with one-loop correction
        # E_1loop = E_tree + (lam/4) * (1/nn) * sum(1/omega)
        correction = (lam / 4.0) * (1.0 / nn_fcc) * sum_inv_omega
        E_1loop = E_tree + correction

        # Dark energy prediction (scalar, 1 component)
        rho_tree = E_tree * E_PLANCK / V_PLANCK * SCALING
        rho_1loop = E_1loop * E_PLANCK / V_PLANCK * SCALING
        ratio_tree = rho_tree / RHO_OBS
        ratio_1loop = rho_1loop / RHO_OBS

        log(f"  E_tree = {E_tree:.6f}, E_1loop = {E_1loop:.6f}")
        log(f"  rho_tree = {rho_tree:.4e}, ratio = {ratio_tree:.4f}")
        log(f"  rho_1loop = {rho_1loop:.4e}, ratio = {ratio_1loop:.4f}")

        # Measure mass gap via dispersion
        items = [{'k': k, 'lam': lam, 'mu': mu,
                  'label': f'lam={lam}_k={k:.2f}'} for k in k_vals]

        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L_fcc.data.copy(), L_fcc.indices.copy(),
                              L_fcc.indptr.copy(), L_fcc.shape,
                              pos_fcc.copy(), nn_fcc))
        disp = list(pool.imap_unordered(run_dispersion, items))
        pool.close(); pool.join()

        ok = sorted([(r['k'], r['omega']) for r in disp if r['status'] == 'ok'])
        mass = 0.0
        if len(ok) >= 3:
            ka = np.array([d[0] for d in ok])
            wa = np.array([d[1] for d in ok])
            c = polyfit(ka**2, wa**2, 1)
            mass = float(np.sqrt(abs(c[0])))
            log(f"  Mass gap: m = {mass:.6f}")
        else:
            unstable = [r for r in disp if r['status'] == 'unstable']
            log(f"  UNSTABLE ({len(unstable)} runs failed)")

        results_per_lambda.append({
            'lam': lam, 'mu': mu,
            'E_tree': float(E_tree), 'E_1loop': float(E_1loop),
            'correction': float(correction),
            'rho_tree': float(rho_tree), 'rho_1loop': float(rho_1loop),
            'ratio_tree': float(ratio_tree), 'ratio_1loop': float(ratio_1loop),
            'mass': mass,
        })

    # ═══════════════════════════════════════════════════════════════════
    # Fit m(lambda) = A * |lambda|^B
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("MASS SCALING: m(lambda) = A * |lambda|^B")
    log(f"{'='*65}")

    valid = [(r['lam'], r['mass']) for r in results_per_lambda if r['mass'] > 0]
    if len(valid) >= 3:
        lam_arr = np.array([abs(v[0]) for v in valid])
        m_arr = np.array([v[1] for v in valid])
        # Log-log fit
        log_lam = np.log(lam_arr)
        log_m = np.log(m_arr)
        p = polyfit(log_lam, log_m, 1)
        B_exp = float(p[1])
        A_coeff = float(np.exp(p[0]))
        log(f"  Fit: m = {A_coeff:.4f} * |lam|^{B_exp:.4f}")
        log(f"  Data vs fit:")
        for lam_v, m_v in valid:
            m_pred = A_coeff * abs(lam_v)**B_exp
            log(f"    |lam|={abs(lam_v):>6.3f}: m={m_v:.6f}, fit={m_pred:.6f}, "
                f"err={abs(m_v-m_pred)/m_v*100:.1f}%")
    else:
        B_exp = 0; A_coeff = 0
        log("  Insufficient data for fit")

    # ═══════════════════════════════════════════════════════════════════
    # 4-5: Lambda for exact dark energy match
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("PART 4-5: LAMBDA FOR EXACT DARK ENERGY MATCH")
    log(f"{'='*65}")

    # At one-loop: E_1loop(lam) = E_tree + (lam/4)*(1/nn)*sum(1/omega)
    # rho = E_1loop * E_Planck/V_Planck * scaling = RHO_OBS
    # E_target = RHO_OBS / (E_Planck/V_Planck * scaling)
    E_target = RHO_OBS / (E_PLANCK / V_PLANCK * SCALING)
    log(f"  E_target (for exact match) = {E_target:.6f}")

    # E_target = E_tree + (lam_exact/4) * (1/nn) * sum(1/omega)
    # lam_exact = (E_target - E_tree) / ((1/4) * (1/nn) * sum(1/omega))
    lam_exact = (E_target - E_tree) / ((1.0/4.0) * (1.0/nn_fcc) * sum_inv_omega)
    log(f"  lam_exact (one-loop) = {lam_exact:.4f}")

    # Mass at that lambda (from fit)
    if A_coeff > 0 and B_exp != 0:
        m_at_exact = A_coeff * abs(lam_exact)**B_exp
        log(f"  Mass at lam_exact (from fit): m = {m_at_exact:.6f}")
    else:
        m_at_exact = 0

    # Also measure mass at lam_exact directly
    mu_exact = 0.005 * lam_exact / (-6.875)
    log(f"  Running dispersion at lam={lam_exact:.4f}, mu={mu_exact:.6f}...")

    items_exact = [{'k': k, 'lam': lam_exact, 'mu': mu_exact,
                    'label': f'exact_k={k:.2f}'} for k in k_vals]
    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L_fcc.data.copy(), L_fcc.indices.copy(),
                          L_fcc.indptr.copy(), L_fcc.shape,
                          pos_fcc.copy(), nn_fcc))
    disp_exact = list(pool.imap_unordered(run_dispersion, items_exact))
    pool.close(); pool.join()

    ok_exact = sorted([(r['k'], r['omega']) for r in disp_exact if r['status'] == 'ok'])
    m_measured = 0.0
    if len(ok_exact) >= 3:
        ka = np.array([d[0] for d in ok_exact])
        wa = np.array([d[1] for d in ok_exact])
        c = polyfit(ka**2, wa**2, 1)
        m_measured = float(np.sqrt(abs(c[0])))
        log(f"  Mass measured at lam_exact: m = {m_measured:.6f}")
    else:
        log(f"  UNSTABLE at lam_exact")

    # ═══════════════════════════════════════════════════════════════════
    # 6: Physical interpretation of mass
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("PART 6: PHYSICAL INTERPRETATION")
    log(f"{'='*65}")

    # In Planck units, the mass gap m is in units of Planck energy / c^2
    # Convert to physical mass: m_phys = m * E_Planck / c^2
    # But on the lattice c=1 (Planck units), so m_phys = m * M_Planck
    M_PLANCK = 2.176e-8  # kg (Planck mass)
    M_PLANCK_EV = 1.221e19 * 1e9  # eV (Planck energy in eV)

    log(f"  Mass gap at lam_exact = {m_measured:.6f} (lattice units)")
    if m_measured > 0:
        m_kg = m_measured * M_PLANCK
        m_eV = m_measured * M_PLANCK_EV
        log(f"  In physical units: {m_kg:.4e} kg = {m_eV:.4e} eV")

        # Compare to known masses
        known = {
            'electron': 0.511e6,        # eV
            'muon': 105.7e6,            # eV
            'pion': 135e6,              # eV
            'proton': 938.3e6,          # eV
            'W boson': 80.4e9,          # eV
            'Z boson': 91.2e9,          # eV
            'Higgs': 125.1e9,           # eV
            'top quark': 173e9,         # eV
            'Planck mass': M_PLANCK_EV, # eV
        }
        log(f"\n  Comparison to known particles:")
        log(f"  {'Particle':>15} {'Mass (eV)':>14} {'Ratio m/m_particle':>20}")
        log(f"  {'-'*52}")
        for name, m_part in sorted(known.items(), key=lambda x: x[1]):
            ratio = m_eV / m_part
            log(f"  {name:>15} {m_part:>14.4e} {ratio:>20.4e}")

    # ═══════════════════════════════════════════════════════════════════
    # One-loop correction at lambda=-8.005
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("ONE-LOOP AT LAMBDA=-8.005")
    log(f"{'='*65}")

    lam_8 = -8.005
    corr_8 = (lam_8 / 4.0) * (1.0 / nn_fcc) * sum_inv_omega
    E_1loop_8 = E_tree + corr_8
    rho_8 = E_1loop_8 * E_PLANCK / V_PLANCK * SCALING
    ratio_8 = rho_8 / RHO_OBS

    log(f"  E_tree = {E_tree:.6f}")
    log(f"  One-loop correction at lam={lam_8}: {corr_8:.6f}")
    log(f"  E_1loop = {E_1loop_8:.6f}")
    log(f"  rho_pred = {rho_8:.4e}")
    log(f"  ratio pred/obs = {ratio_8:.4f}")
    log(f"  (Compare: lam=-6.875 gave ratio=1.2342)")

    # ═══════════════════════════════════════════════════════════════════
    # Summary table
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY TABLE")
    log(f"{'='*65}")
    log(f"  {'lambda':>8} {'mu':>8} {'mass':>8} {'E_1loop':>10} "
        f"{'rho_pred':>12} {'ratio':>8}")
    log(f"  {'-'*58}")

    for r in results_per_lambda:
        log(f"  {r['lam']:>8.3f} {r['mu']:>8.5f} {r['mass']:>8.4f} "
            f"{r['E_1loop']:>10.4f} {r['rho_1loop']:>12.4e} {r['ratio_1loop']:>8.4f}")

    log(f"  {'EXACT':>8} {mu_exact:>8.5f} {m_measured:>8.4f} "
        f"{E_target:>10.4f} {RHO_OBS:>12.4e} {'1.0000':>8}")

    log(f"\n  Mass scaling: m = {A_coeff:.4f} * |lam|^{B_exp:.4f}")
    log(f"  Lambda for exact dark energy: {lam_exact:.4f}")
    log(f"  Mass at exact lambda: {m_measured:.6f}")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'lambda_reconciliation',
                     'lattice': 'FCC_N10', 'n_nodes': nn_fcc},
        'eigenvalues': {'n_eig': int(n_eig), 'n_nonzero': int(len(omega_nz)),
                        'E_tree': float(E_tree), 'sum_inv_omega': float(sum_inv_omega)},
        'lambda_scan': results_per_lambda,
        'mass_scaling': {'A': float(A_coeff), 'B': float(B_exp)},
        'exact_match': {
            'lam_exact': float(lam_exact), 'mu_exact': float(mu_exact),
            'E_target': float(E_target),
            'mass_from_fit': float(m_at_exact),
            'mass_measured': float(m_measured),
        },
        'one_loop_at_8005': {
            'lam': lam_8, 'correction': float(corr_8),
            'E_1loop': float(E_1loop_8), 'ratio': float(ratio_8),
        },
    }

    with open('results/lambda_reconciliation.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("Saved to results/lambda_reconciliation.json")


if __name__ == '__main__':
    main()
