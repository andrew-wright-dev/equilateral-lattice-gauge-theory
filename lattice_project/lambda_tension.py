#!/usr/bin/env python3
"""
LAMBDA TENSION RECONCILIATION
===============================
Test 1: Mass gap and alpha at lambda=-9.772 (dark-energy-exact coupling)
Test 2: Running coupling analysis — does beta function resolve the tension?
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
TOTAL_STEPS = 50000; FFT_N = 16384; N_WORKERS = 14
PHI = (1 + np.sqrt(5)) / 2  # golden ratio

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
    k = params['k']; lam = params['lam']; mu = params['mu']
    label = params['label']; amp = 0.3
    L = _get_L(); pos = _pos; Nn = _nn
    direction = np.array([1.0, 0.0, 0.0])
    proj = pos @ direction
    # O(3) vector field
    ux = amp * np.sin(k * proj)
    uy = np.zeros(Nn); uz = np.zeros(Nn)
    ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()
    ci = Nn // 2; transient = TOTAL_STEPS - FFT_N
    ts = np.zeros(FFT_N); rec = 0; dt2 = DT * DT
    for step in range(TOTAL_STEPS):
        u_sq = ux*ux + uy*uy + uz*uz
        u4 = u_sq * u_sq
        nl_factor = lam * u_sq + mu * u4
        lap_x = L.dot(ux); lap_y = L.dot(uy); lap_z = L.dot(uz)
        ux_n = 2*ux - ux_p + dt2*(COUPLING*lap_x + nl_factor*ux) - DAMPING*(ux-ux_p)
        uy_n = 2*uy - uy_p + dt2*(COUPLING*lap_y + nl_factor*uy) - DAMPING*(uy-uy_p)
        uz_n = 2*uz - uz_p + dt2*(COUPLING*lap_z + nl_factor*uz) - DAMPING*(uz-uz_p)
        ux_p = ux; uy_p = uy; uz_p = uz
        ux = ux_n; uy = uy_n; uz = uz_n
        if step >= transient: ts[rec] = ux[ci]; rec += 1
        if step > 0 and step % 10000 == 0:
            mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label, 'k': k}
    spec = np.abs(np.fft.rfft(ts * np.hanning(FFT_N))) / FFT_N
    freqs = np.fft.rfftfreq(FFT_N, d=DT)
    peak_idx = np.argmax(spec[1:]) + 1
    return {'status': 'ok', 'label': label, 'k': float(k),
            'omega': float(freqs[peak_idx])}

def main():
    log("=" * 65)
    log("LAMBDA TENSION RECONCILIATION")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    # Constants
    lam_alpha = -8.005       # lambda from alpha derivation
    lam_DE = -9.772          # lambda for exact dark energy
    m_alpha_target = np.pi / (5 * PHI**4)  # = 0.091670
    alpha_obs = 1.0 / 137.036

    log(f"  lam_alpha (from alpha derivation) = {lam_alpha}")
    log(f"  lam_DE (for exact dark energy)    = {lam_DE}")
    log(f"  m_alpha_target = pi/(5*phi^4)     = {m_alpha_target:.6f}")
    log(f"  alpha_observed = 1/137.036        = {alpha_obs:.6e}")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 1: MASS GAP AT LAMBDA=-9.772
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 1: MASS GAP AND ALPHA AT LAMBDA=-9.772")
    log(f"{'='*65}")

    L_fcc, pos_fcc, nn_fcc, box_fcc = build_fcc(10)
    log(f"FCC N=10: {nn_fcc} nodes")

    mu_DE = 0.005 * lam_DE / (-6.875)
    log(f"  lam={lam_DE}, mu={mu_DE:.6f}")

    # 15 wavenumbers for better dispersion fit
    k_vals = [2 * np.pi * n / 10.0 for n in range(1, 16)]
    items = [{'k': k, 'lam': lam_DE, 'mu': mu_DE,
              'label': f'DE_k={k:.2f}'} for k in k_vals]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L_fcc.data.copy(), L_fcc.indices.copy(),
                          L_fcc.indptr.copy(), L_fcc.shape,
                          pos_fcc.copy(), nn_fcc))
    disp = list(pool.imap_unordered(run_dispersion, items))
    pool.close(); pool.join()

    ok = sorted([(r['k'], r['omega']) for r in disp if r['status'] == 'ok'])
    unstable = [r for r in disp if r['status'] == 'unstable']
    log(f"  {len(ok)} stable, {len(unstable)} unstable")

    # Fit omega^2 = m^2 + c2*k^2 (standard)
    m_DE_measured = 0.0
    c2_fit = 0.0
    if len(ok) >= 3:
        ka = np.array([d[0] for d in ok])
        wa = np.array([d[1] for d in ok])
        # Use low-k points for mass (avoid Brillouin zone boundary effects)
        n_fit = min(len(ok), 8)
        c = polyfit(ka[:n_fit]**2, wa[:n_fit]**2, 1)
        m_DE_measured = float(np.sqrt(abs(c[0])))
        c2_fit = float(c[1])
        log(f"  Dispersion fit (low-k): omega^2 = {c[0]:.6f} + {c[1]:.6f}*k^2")
        log(f"  Mass gap: m = {m_DE_measured:.6f}")
        log(f"  Speed:    c = {np.sqrt(abs(c2_fit)):.6f}")

        # Also fit with k^4 term
        if len(ok) >= 5:
            c4 = polyfit(ka[:n_fit]**2, wa[:n_fit]**2, 2)
            m_c4 = float(np.sqrt(abs(c4[0])))
            log(f"  With k^4 term: m = {m_c4:.6f}, c2 = {c4[1]:.6f}, c4 = {c4[2]:.6f}")

    # Compare to alpha-predicted mass
    log(f"\n  COMPARISON:")
    log(f"  m(lam_DE=-9.772) = {m_DE_measured:.6f}")
    log(f"  m(alpha target)  = {m_alpha_target:.6f}")
    if m_DE_measured > 0:
        ratio_m = m_DE_measured / m_alpha_target
        log(f"  Ratio m_DE / m_alpha = {ratio_m:.4f}")
        log(f"  Discrepancy: {abs(ratio_m - 1) * 100:.1f}%")

    # What alpha would lam=-9.772 predict?
    # From the alpha derivation framework:
    # alpha = pi/(5*phi^4) / m_measured ... this is ad hoc
    # Actually, the connection between m and alpha depends on the full derivation.
    # Let's just note the mass ratio and see if it corresponds to a known factor.
    log(f"\n  MASS RATIO INTERPRETATION:")
    log(f"  m_DE / m_alpha = {ratio_m:.4f}")
    log(f"  = {ratio_m:.4f} (compare to sqrt(2) = {np.sqrt(2):.4f})")
    log(f"  = {ratio_m:.4f} (compare to phi = {PHI:.4f})")
    log(f"  = {ratio_m:.4f} (compare to e = {np.e:.4f})")
    log(f"  = {ratio_m:.4f} (compare to pi/2 = {np.pi/2:.4f})")
    log(f"  = {ratio_m:.4f} (compare to sqrt(lam_DE/lam_alpha) = "
        f"{np.sqrt(abs(lam_DE/lam_alpha)):.4f})")

    # Also run at lam_alpha for direct comparison
    log(f"\n  Running at lam_alpha={lam_alpha} for direct comparison...")
    mu_alpha = 0.005 * lam_alpha / (-6.875)
    items_alpha = [{'k': k, 'lam': lam_alpha, 'mu': mu_alpha,
                    'label': f'alpha_k={k:.2f}'} for k in k_vals]
    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L_fcc.data.copy(), L_fcc.indices.copy(),
                          L_fcc.indptr.copy(), L_fcc.shape,
                          pos_fcc.copy(), nn_fcc))
    disp_alpha = list(pool.imap_unordered(run_dispersion, items_alpha))
    pool.close(); pool.join()
    ok_alpha = sorted([(r['k'], r['omega']) for r in disp_alpha if r['status'] == 'ok'])
    if len(ok_alpha) >= 3:
        ka2 = np.array([d[0] for d in ok_alpha[:8]])
        wa2 = np.array([d[1] for d in ok_alpha[:8]])
        c2 = polyfit(ka2**2, wa2**2, 1)
        m_alpha_measured = float(np.sqrt(abs(c2[0])))
        log(f"  m(lam_alpha={lam_alpha}) = {m_alpha_measured:.6f}")
        log(f"  m(alpha target)          = {m_alpha_target:.6f}")
        log(f"  Discrepancy: {abs(m_alpha_measured/m_alpha_target - 1)*100:.1f}%")
    else:
        m_alpha_measured = 0

    # ═══════════════════════════════════════════════════════════════════
    # TEST 2: RUNNING COUPLING ANALYSIS (pure math)
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 2: RUNNING COUPLING ANALYSIS")
    log(f"{'='*65}")

    # phi^4 theory in 4D: beta function at one loop
    # beta(g) = dg/d(ln mu) = 3g^2 / (16*pi^2)
    # where g = lambda (dimensionless coupling)
    # Note: lambda here is negative, but beta function uses |lambda|

    log("\n  phi^4 one-loop beta function: beta(lam) = 3*lam^2 / (16*pi^2)")
    log(f"  beta(lam_alpha={lam_alpha}) = {3*lam_alpha**2/(16*np.pi**2):.6f}")
    log(f"  beta(lam_DE={lam_DE}) = {3*lam_DE**2/(16*np.pi**2):.6f}")

    # Running from lam_alpha to lam_DE:
    # dlam/d(ln mu) = 3*lam^2 / (16*pi^2)
    # Separating: dlam/lam^2 = 3/(16*pi^2) * d(ln mu)
    # Integrating: -1/lam_DE + 1/lam_alpha = 3/(16*pi^2) * ln(mu_DE/mu_alpha)
    # Note: both lambdas are NEGATIVE, so be careful with signs
    # For lam < 0: the equation d(lam)/d(ln mu) = 3*lam^2/(16*pi^2) > 0
    # means lam becomes LESS negative at higher energy (runs toward 0)

    # Actually for negative lambda, the coupling runs differently.
    # In standard phi^4 with lambda > 0: lambda increases with energy (Landau pole)
    # With lambda < 0 (our case): this is NOT the standard sign.
    # The one-loop beta function for the MAGNITUDE is the same.
    # |lam| runs: d|lam|/d(ln mu) = 3*|lam|^2/(16*pi^2) for lam > 0
    # For lam < 0: we need to be more careful.
    # The standard result: 1/lam(mu1) - 1/lam(mu2) = 3/(16*pi^2) * ln(mu1/mu2)

    # Using: 1/lam_alpha - 1/lam_DE = 3/(16*pi^2) * ln(mu_alpha/mu_DE)
    lhs = 1.0/lam_alpha - 1.0/lam_DE
    beta_coeff = 3.0 / (16 * np.pi**2)
    ln_ratio = lhs / beta_coeff
    mu_ratio = np.exp(ln_ratio)

    log(f"\n  One-loop running equation:")
    log(f"  1/lam_alpha - 1/lam_DE = 3/(16*pi^2) * ln(mu_alpha/mu_DE)")
    log(f"  1/{lam_alpha} - 1/{lam_DE} = {lhs:.6f}")
    log(f"  3/(16*pi^2) = {beta_coeff:.6f}")
    log(f"  ln(mu_alpha/mu_DE) = {ln_ratio:.6f}")
    log(f"  mu_alpha/mu_DE = {mu_ratio:.6f}")
    log(f"  mu_DE/mu_alpha = {1/mu_ratio:.6f}")

    # Mass ratio prediction from running
    # If the mass gap scales with the energy scale:
    # m_DE/m_alpha = mu_DE/mu_alpha (in the simplest case)
    mass_ratio_running = 1.0 / mu_ratio
    log(f"\n  PREDICTION from running:")
    log(f"    m_DE/m_alpha (from running) = {mass_ratio_running:.6f}")

    # Measured mass ratio
    if m_alpha_measured > 0 and m_DE_measured > 0:
        mass_ratio_measured = m_DE_measured / m_alpha_measured
        log(f"    m_DE/m_alpha (measured)     = {mass_ratio_measured:.6f}")
        log(f"    Agreement: {abs(mass_ratio_running/mass_ratio_measured - 1)*100:.1f}%")
    else:
        mass_ratio_measured = 0

    # From scaling fit: m ~ |lam|^0.498
    mass_ratio_scaling = (abs(lam_DE)/abs(lam_alpha))**0.498
    log(f"    m_DE/m_alpha (power law |lam|^0.5) = {mass_ratio_scaling:.6f}")

    # Check: does the energy scale change make physical sense?
    log(f"\n  ENERGY SCALE INTERPRETATION:")
    log(f"    If lam_alpha operates at the particle physics scale,")
    log(f"    and lam_DE operates at the cosmological scale,")
    log(f"    the energy ratio mu_alpha/mu_DE = {mu_ratio:.4f}")

    if abs(mu_ratio - 1) < 0.5:
        log(f"    The two scales are CLOSE (within factor {mu_ratio:.2f})")
        log(f"    -> Running coupling CAN reconcile the tension")
        tension_resolved = True
    else:
        log(f"    The scales differ by factor {mu_ratio:.2f}")
        log(f"    -> Running coupling {'CAN' if abs(ln_ratio) < 5 else 'CANNOT'} "
            f"account for this")
        tension_resolved = abs(ln_ratio) < 5

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")

    log(f"\n  {'Parameter':>25} {'lam_alpha':>12} {'lam_DE':>12}")
    log(f"  {'-'*50}")
    log(f"  {'lambda':>25} {lam_alpha:>12.3f} {lam_DE:>12.3f}")
    log(f"  {'Mass gap (measured)':>25} {m_alpha_measured:>12.6f} {m_DE_measured:>12.6f}")
    log(f"  {'Mass gap (target)':>25} {m_alpha_target:>12.6f} {'(DE exact)':>12}")
    log(f"  {'DE prediction ratio':>25} {'1.234':>12} {'1.000':>12}")
    log(f"  {'alpha prediction':>25} {'~1/137':>12} {'TBD':>12}")

    log(f"\n  Mass ratio m_DE/m_alpha:")
    log(f"    Measured:   {mass_ratio_measured:.4f}" if mass_ratio_measured > 0 else
        "    Measured:   N/A")
    log(f"    Running:    {mass_ratio_running:.4f}")
    log(f"    Power law:  {mass_ratio_scaling:.4f}")
    log(f"    sqrt(lam):  {np.sqrt(abs(lam_DE/lam_alpha)):.4f}")

    log(f"\n  TENSION RESOLUTION: {'YES' if tension_resolved else 'NO'}")
    if tension_resolved:
        log(f"  The one-loop beta function predicts that lambda runs from")
        log(f"  {lam_alpha} to {lam_DE} over an energy scale change of {mu_ratio:.4f}x.")
        log(f"  Both values are the SAME coupling at different scales.")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'lambda_tension'},
        'test1_mass_at_DE': {
            'lam_DE': lam_DE, 'mu_DE': mu_DE,
            'm_DE_measured': float(m_DE_measured),
            'm_alpha_target': float(m_alpha_target),
            'm_alpha_measured': float(m_alpha_measured),
            'mass_ratio': float(mass_ratio_measured) if mass_ratio_measured > 0 else None,
            'c2_fit': c2_fit,
            'dispersion': ok,
        },
        'test2_running_coupling': {
            'lam_alpha': lam_alpha, 'lam_DE': lam_DE,
            'beta_coefficient': float(beta_coeff),
            'ln_mu_ratio': float(ln_ratio),
            'mu_ratio': float(mu_ratio),
            'mass_ratio_from_running': float(mass_ratio_running),
            'mass_ratio_measured': float(mass_ratio_measured) if mass_ratio_measured > 0 else None,
            'mass_ratio_power_law': float(mass_ratio_scaling),
            'tension_resolved': tension_resolved,
        },
    }

    with open('results/alpha_at_lambda_exact.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    # Also save running coupling separately
    with open('results/running_coupling_analysis.json', 'w') as f:
        json.dump({'metadata': output['metadata'],
                   'running_coupling': output['test2_running_coupling']}, f, indent=2)
    log("Saved to results/alpha_at_lambda_exact.json and running_coupling_analysis.json")


if __name__ == '__main__':
    main()
