#!/usr/bin/env python3
"""
Dark Energy Scaling Test: Discrete vs Continuous Mode Sum on Periodic FCC
=========================================================================
All lattices are PERIODIC.  No surface effects.  Every node has exactly
12 neighbours at every N.  The finite-size correction arises purely from
mode discreteness: on a finite periodic lattice only discrete k-values
are allowed.

We compute:
  delta_E(N) = E_vac(N) - E_vac(infinity)

and fit delta_E = A * N^(-p).  The dark energy prediction requires p = 2.

Method: k-space decomposition of the FCC graph Laplacian.  The conventional
cell has 4 atoms, giving a 4x4 Hermitian dynamical matrix D(k) at each
k-point.  This is O(N^3) instead of O(N^9) for real-space eigvalsh,
enabling N up to 100+.
"""

import numpy as np
from scipy.optimize import curve_fit
import json, os, time, math
from datetime import datetime


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# k-SPACE VACUUM ENERGY ON PERIODIC FCC
# =====================================================================
#
# FCC conventional cell: 4 atoms at
#   s0 = (0, 0, 0)      s1 = (1/2, 1/2, 0)
#   s2 = (1/2, 0, 1/2)  s3 = (0, 1/2, 1/2)
#
# Graph Laplacian in Bloch basis: D(k) = 12*I_4 - H(k)
# where H_ab(k) = sum_R exp(ik.R) for R connecting sublattice a->b.
#
# Derived hopping elements (see derivation in prompt):
#   H_01 = (1+e^{-ikx})(1+e^{-iky})    s0 <-> s1
#   H_02 = (1+e^{-ikx})(1+e^{-ikz})    s0 <-> s2
#   H_03 = (1+e^{-iky})(1+e^{-ikz})    s0 <-> s3
#   H_12 = (1+e^{+iky})(1+e^{-ikz})    s1 <-> s2
#   H_13 = (1+e^{+ikx})(1+e^{-ikz})    s1 <-> s3
#   H_23 = (1+e^{+ikx})(1+e^{-iky})    s2 <-> s3
#   H_ba = conj(H_ab)   (Hermiticity)
#
# Verification: at k=0, all H_ab = 4, so D(0) = 16*I - 4*ones.
#   Eigenvalues: 0 (once), 16 (three times).  Matches real-space.
#

def compute_E_vac_kspace(N, return_omega2=False):
    """
    Compute vacuum energy per node on periodic FCC via k-space.

    k = 2*pi*n/N  for n = 0, ..., N-1  in each direction.
    Total: N^3 k-points x 4 bands = 4*N^3 modes = N_nodes.

    Returns: (E_vac, n_positive, N_nodes[, all_omega2])
    """
    ks = 2 * np.pi * np.arange(N) / N

    # 3D k-grid  --  meshgrid + ravel
    KX, KY, KZ = np.meshgrid(ks, ks, ks, indexing='ij')
    kx = KX.ravel();  ky = KY.ravel();  kz = KZ.ravel()
    nk = len(kx)                        # N^3

    # Phase factors (nk,)
    emx = np.exp(-1j * kx)
    emy = np.exp(-1j * ky)
    emz = np.exp(-1j * kz)
    ex  = np.exp( 1j * kx)
    ey  = np.exp( 1j * ky)

    # Hopping elements (nk,)
    H01 = (1 + emx) * (1 + emy)
    H02 = (1 + emx) * (1 + emz)
    H03 = (1 + emy) * (1 + emz)
    H12 = (1 + ey)  * (1 + emz)
    H13 = (1 + ex)  * (1 + emz)
    H23 = (1 + ex)  * (1 + emy)

    # Build (nk, 4, 4) dynamical matrices
    D = np.zeros((nk, 4, 4), dtype=complex)
    D[:, 0, 0] = D[:, 1, 1] = D[:, 2, 2] = D[:, 3, 3] = 12.0

    D[:, 0, 1] = -H01;  D[:, 1, 0] = -H01.conj()
    D[:, 0, 2] = -H02;  D[:, 2, 0] = -H02.conj()
    D[:, 0, 3] = -H03;  D[:, 3, 0] = -H03.conj()
    D[:, 1, 2] = -H12;  D[:, 2, 1] = -H12.conj()
    D[:, 1, 3] = -H13;  D[:, 3, 1] = -H13.conj()
    D[:, 2, 3] = -H23;  D[:, 3, 2] = -H23.conj()

    # Eigenvalues  (nk, 4)  -- all real, >= 0
    omega2 = np.linalg.eigvalsh(D)      # omega^2 values

    # Vacuum energy  (use math.fsum for high-precision summation)
    flat = omega2.ravel()
    pos_mask = flat > 1e-10
    n_pos = int(np.sum(pos_mask))
    N_nodes = 4 * N**3

    half_omega = 0.5 * np.sqrt(flat[pos_mask])
    E_vac = math.fsum(half_omega) / N_nodes

    if return_omega2:
        return E_vac, n_pos, N_nodes, omega2
    return E_vac, n_pos, N_nodes


# =====================================================================
# SCALING FITS
# =====================================================================

def power_law(N, A, p):
    return A * np.power(N, -p)


def fit_scaling(N_vals, dE_vals):
    """Fit delta_E = A * N^(-p).  Free fit + fixed p = 1,2,3,4."""
    Na = np.array(N_vals, dtype=float)
    dE = np.array(dE_vals, dtype=float)
    results = {}

    # --- Free two-parameter fit (try several starting points) ---
    best = None
    for p0 in [[dE[0]*Na[0], 1.0], [-1.0, 2.0], [-1.0, 4.0], [1.0, 3.0]]:
        try:
            popt, pcov = curve_fit(power_law, Na, dE, p0=p0,
                                   bounds=([-np.inf, 0.01], [np.inf, 10]),
                                   maxfev=50000)
            A, p = popt
            res = dE - power_law(Na, A, p)
            chi2 = float(np.sum(res**2))
            if best is None or chi2 < best['chi2']:
                ss_tot = float(np.sum((dE - np.mean(dE))**2))
                perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) \
                    else [np.inf, np.inf]
                best = {'A': float(A), 'p': float(p),
                        'A_err': float(perr[0]), 'p_err': float(perr[1]),
                        'R2': 1 - chi2/ss_tot if ss_tot else 0, 'chi2': chi2}
        except Exception:
            pass
    results['free_fit'] = best or {'error': 'all guesses failed'}

    # --- Fixed-p fits ---
    for pf in [1, 2, 3, 4]:
        try:
            mdl = lambda N, A, _p=pf: A * N**(-_p)
            po, pc = curve_fit(mdl, Na, dE, p0=[1.0], maxfev=10000)
            fitted = mdl(Na, po[0])
            chi2 = float(np.sum((dE - fitted)**2))
            ss_tot = float(np.sum((dE - np.mean(dE))**2))
            results[f'p={pf}'] = {
                'A': float(po[0]), 'p': pf,
                'R2': 1 - chi2/ss_tot if ss_tot else 0, 'chi2': chi2}
        except Exception as e:
            results[f'p={pf}'] = {'error': str(e)}

    # --- Log-log linear regression ---
    try:
        sgn = np.sign(dE[0])
        if np.all(np.sign(dE) == sgn):
            c = np.polyfit(np.log(Na), np.log(np.abs(dE)), 1)
            p_ll = -c[0]
            A_ll = float(np.exp(c[1]) * sgn)
            fitted = A_ll * Na**(-p_ll)
            chi2 = float(np.sum((dE - fitted)**2))
            ss_tot = float(np.sum((dE - np.mean(dE))**2))
            results['log_log'] = {'p': float(p_ll), 'A': A_ll,
                                  'R2': 1-chi2/ss_tot if ss_tot else 0,
                                  'chi2': chi2}
    except Exception:
        pass

    # --- Local exponents between consecutive pairs ---
    local = []
    for i in range(len(Na) - 1):
        if dE[i] != 0 and dE[i+1] != 0 and np.sign(dE[i]) == np.sign(dE[i+1]):
            pl = -(np.log(abs(dE[i+1]) / abs(dE[i])) /
                   np.log(Na[i+1] / Na[i]))
            local.append({'N1': int(Na[i]), 'N2': int(Na[i+1]),
                          'p_local': float(pl)})
    if local:
        results['local_exponents'] = local

    return results


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 70)
    log("DARK ENERGY SCALING TEST")
    log("Discrete vs Continuous Mode Sum on Periodic FCC")
    log("=" * 70)

    RESULTS_DIR = os.path.join("lattice_project", "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==================================================================
    # STEP 1  --  E_vac(N) for many periodic lattice sizes
    # ==================================================================
    log("\nSTEP 1: E_vac(N) on periodic FCC  (k-space, all nodes have 12 neighbours)")

    N_values = [4, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50, 60, 80, 100]

    data = {}
    log(f"\n  {'N':>4s}  {'N_nodes':>9s}  {'E_vac':>18s}  {'n_pos':>8s}  {'time':>8s}")
    log(f"  {'-'*4}  {'-'*9}  {'-'*18}  {'-'*8}  {'-'*8}")

    for N in N_values:
        t0 = time.time()
        Ev, npos, Nn = compute_E_vac_kspace(N)
        dt = time.time() - t0
        data[N] = {'N': N, 'N_nodes': Nn, 'E_vac': Ev,
                   'n_positive': npos, 'time_s': round(dt, 3)}
        log(f"  {N:>4d}  {Nn:>9d}  {Ev:>18.12f}  {npos:>8d}  {dt:>7.3f}s")

    # -- Cross-check against real-space results from Computation B --
    log("\n  Cross-check vs real-space (Computation B):")
    ref = {4: 1.70580923, 6: 1.70646293, 8: 1.70657316,
           10: 1.70660331, 12: 1.70661414, 14: 1.70661879, 16: 1.70662104}
    for N, Eref in ref.items():
        Eksp = data[N]['E_vac']
        diff = abs(Eksp - Eref)
        ok = "MATCH" if diff < 1e-6 else f"MISMATCH (diff={diff:.2e})"
        log(f"    N={N:2d}: k-space={Eksp:.8f}  real-space={Eref:.8f}  {ok}")

    # ==================================================================
    # STEP 2  --  E_vac(infinity) estimation
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: Estimating E_vac(infinity)")
    log(f"{'='*70}")

    Nmax = max(N_values)
    E_inf = data[Nmax]['E_vac']
    log(f"  Direct from N={Nmax}: E_vac(inf) ~ {E_inf:.14f}")

    # Richardson extrapolation using pairs of large N
    log("\n  Richardson extrapolation (E = E_inf + c/N^p):")
    for p_try in [2, 3, 4, 5]:
        for N1, N2 in [(60, 80), (80, 100), (60, 100)]:
            E1, E2 = data[N1]['E_vac'], data[N2]['E_vac']
            Er = (N2**p_try * E2 - N1**p_try * E1) / (N2**p_try - N1**p_try)
            log(f"    p={p_try}, N=({N1},{N2}):  E_inf = {Er:.14f}")

    # Three-point Richardson to solve for p simultaneously
    # Using N=60,80,100:  E(N) = E_inf + c*N^{-p}
    # Ratio method:  [E(60)-E(80)] / [E(80)-E(100)] = [80^{-p}-60^{-p}] / [100^{-p}-80^{-p}]  ... only if additive correction
    # Actually simpler: fit E(N) = E_inf + c*N^{-p} using the 3 largest points
    log("\n  Three-point fit for E_inf and p (using N=60,80,100):")
    try:
        from scipy.optimize import minimize
        N3 = np.array([60.0, 80.0, 100.0])
        E3 = np.array([data[60]['E_vac'], data[80]['E_vac'], data[100]['E_vac']])

        def residual_3pt(params):
            Ei, c, p = params
            return np.sum((E3 - (Ei + c * N3**(-p)))**2)

        best3 = None
        for p0 in [2, 3, 4, 5]:
            r = minimize(residual_3pt, [E_inf, -0.1, p0],
                         method='Nelder-Mead',
                         options={'xatol': 1e-15, 'fatol': 1e-30, 'maxiter': 100000})
            if best3 is None or r.fun < best3.fun:
                best3 = r

        Einf_3pt, c_3pt, p_3pt = best3.x
        log(f"    E_inf = {Einf_3pt:.14f}")
        log(f"    c     = {c_3pt:.10f}")
        log(f"    p     = {p_3pt:.6f}")
        log(f"    Using this E_inf for delta_E computation")
        E_inf = Einf_3pt
    except Exception as e:
        log(f"    Three-point fit failed: {e}")
        log(f"    Falling back to E_vac(N={Nmax})")

    log(f"\n  ==> E_vac(infinity) = {E_inf:.14f}")

    # ==================================================================
    # STEP 3  --  Finite-size correction scaling
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: Finite-size correction  delta_E(N) = E_vac(N) - E_vac(inf)")
    log(f"{'='*70}")

    # Exclude the data points used to estimate E_inf (N>=60 may be biased)
    # Use N = 4..50 for fitting,  N=60..100 for validation
    N_fit = [N for N in N_values if N <= 50]
    dE_fit = [data[N]['E_vac'] - E_inf for N in N_fit]

    N_val = [N for N in N_values if N > 50]
    dE_val = [data[N]['E_vac'] - E_inf for N in N_val]

    log(f"\n  Fit data (N <= 50):")
    log(f"  {'N':>4s}  {'delta_E':>20s}  {'|delta_E|':>14s}")
    log(f"  {'-'*4}  {'-'*20}  {'-'*14}")
    for N, dE in zip(N_fit, dE_fit):
        log(f"  {N:>4d}  {dE:>+20.14f}  {abs(dE):>14.6e}")

    log(f"\n  Validation data (N > 50):")
    for N, dE in zip(N_val, dE_val):
        log(f"  {N:>4d}  {dE:>+20.14f}  {abs(dE):>14.6e}")

    # Fit
    scaling = fit_scaling(N_fit, dE_fit)

    # Report
    log(f"\n  {'Fit':>12s}  {'p':>10s}  {'A':>14s}  {'R^2':>14s}  {'chi^2':>14s}")
    log(f"  {'-'*12}  {'-'*10}  {'-'*14}  {'-'*14}  {'-'*14}")
    for key in ['free_fit', 'p=1', 'p=2', 'p=3', 'p=4', 'log_log']:
        s = scaling.get(key, {})
        if 'error' in s or 'p' not in s:
            continue
        pv = s['p']
        ps = f"{pv:.6f}" if isinstance(pv, float) else str(pv)
        log(f"  {key:>12s}  {ps:>10s}  {s['A']:>14.6f}  {s['R2']:>14.10f}  {s['chi2']:>14.2e}")

    local = scaling.get('local_exponents', [])
    if local:
        log(f"\n  Local exponents (consecutive pairs):")
        for e in local:
            log(f"    N={e['N1']:3d}->{e['N2']:3d}:  p_local = {e['p_local']:.6f}")

    # ==================================================================
    # STEP 4  --  Critical test
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: THE CRITICAL TEST")
    log(f"{'='*70}")

    ff = scaling.get('free_fit', {})
    if 'p' in ff:
        p_best = ff['p']
        p_err  = ff.get('p_err', 0)
        log(f"\n  Best-fit exponent:  p = {p_best:.6f} +/- {p_err:.6f}")
        log(f"  R^2 = {ff['R2']:.12f}")

        # Compare fixed-p R^2 values
        log(f"\n  Fixed-p comparison:")
        best_fixed = None
        for pf in [1, 2, 3, 4]:
            s = scaling.get(f'p={pf}', {})
            if 'R2' in s:
                tag = ""
                if best_fixed is None or s['R2'] > best_fixed:
                    best_fixed = s['R2']
                    tag = "  <-- BEST fixed"
                log(f"    p={pf}:  R^2 = {s['R2']:.12f}  chi^2 = {s['chi2']:.4e}{tag}")

        # Verdict
        log(f"\n  " + "=" * 50)
        if abs(p_best - 2) < max(3 * p_err, 0.15):
            log(f"  VERDICT:  p = {p_best:.4f} ~ 2")
            log(f"  The eps^2 mechanism is CONFIRMED.")
            log(f"  Dark energy prediction STANDS.")
        elif abs(p_best - 1) < max(3 * p_err, 0.15):
            log(f"  VERDICT:  p = {p_best:.4f} ~ 1")
            log(f"  Surface/volume scaling even on periodic lattice.")
            log(f"  eps^2 mechanism FAILS.")
        elif abs(p_best - 4) < max(3 * p_err, 0.3):
            log(f"  VERDICT:  p = {p_best:.4f} ~ 4  (Casimir-type, d+1)")
            log(f"  The correction from the omega(k)~|k| cusp at k=0 gives")
            log(f"  1/N^(d+1) = 1/N^4 in d=3 dimensions.")
            log(f"  Dark energy prediction undershoots by ~10^122.")
        elif abs(p_best - 3) < max(3 * p_err, 0.3):
            log(f"  VERDICT:  p = {p_best:.4f} ~ 3  (d=3 scaling)")
            log(f"  Dark energy prediction undershoots by ~10^61.")
        else:
            log(f"  VERDICT:  p = {p_best:.4f}  (unexpected value)")
        log(f"  " + "=" * 50)

    # ==================================================================
    # STEP 5  --  Physical interpretation
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: PHYSICAL INTERPRETATION")
    log(f"{'='*70}")

    if 'p' in ff:
        p_best = ff['p']

        if abs(p_best - 2) < 0.5:
            log("\n  p ~ 2:  Euler-Maclaurin / second-order perturbation theory.")
            log("  The discrete sum over periodic k-points approximates the BZ")
            log("  integral.  The first-order correction (1/N) vanishes by the")
            log("  lattice's translational symmetry.  The leading correction is")
            log("  therefore 1/N^2 = eps^2.")
            log("")
            log("  This confirms the dark energy mechanism:")
            log("    rho_DE = eps^2 * E_Planck/V_Planck")
            log("           = (L_Planck/L_Universe)^2 * E_Planck/V_Planck")
            log("           ~ 10^{-10} J/m^3  (vs observed ~ 6 x 10^{-10} J/m^3)")

        elif abs(p_best - 4) < 0.5:
            log("\n  p ~ 4 = d+1  (where d=3 is the spatial dimension)")
            log("")
            log("  Origin: the acoustic branch has omega(k) ~ |k| near k=0.")
            log("  This cusp (non-analyticity) in the integrand spoils the")
            log("  exponential convergence that smooth periodic functions enjoy")
            log("  via Poisson summation.  In d dimensions, a |k|-type cusp")
            log("  produces Fourier coefficients decaying as |G|^{-(d+1)},")
            log("  giving corrections ~ 1/N^{d+1} = 1/N^4 in 3D.")
            log("")
            log("  The Euler-Maclaurin argument for p=2 assumes a SMOOTH")
            log("  integrand.  The |k| cusp at k=0 changes the exponent.")
            log("")
            log("  Dark energy implication (if p=4):")
            log("    rho_DE ~ eps^4 * E_Planck/V_Planck")
            log("           = (L_Planck/L_Universe)^4 * ...")
            log("           ~ 10^{-244} J/m^3")
            log("  This undershoots observed dark energy by ~10^{122}.")
            log("")
            log("  Possible resolutions:")
            log("    1. The physical argument may involve squared frequencies")
            log("       (sum of omega^2, not omega), which has no cusp.")
            log("    2. Gauge interactions may modify the dispersion cusp.")
            log("    3. The relevant comparison may be topological, not modal.")

        else:
            log(f"\n  p ~ {p_best:.2f}: See analysis above for closest integer.")

    # ==================================================================
    # STEP 6  --  One-loop corrected dispersion
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 6: ONE-LOOP CORRECTED DISPERSION")
    log(f"{'='*70}")

    LAMBDA = -np.pi**2
    log(f"  lambda = -pi^2 = {LAMBDA:.6f}")

    # Compute <phi^2> = <1/(2*omega)> from large-N eigenvalues
    log(f"  Computing <1/(2*omega)> from N={Nmax} dispersion...")
    _, _, _, omega2_ref = compute_E_vac_kspace(Nmax, return_omega2=True)
    flat_ref = omega2_ref.ravel()
    pos_ref = flat_ref[flat_ref > 1e-10]
    omega_ref = np.sqrt(pos_ref)
    phi2_vac = float(np.mean(1.0 / (2.0 * omega_ref)))

    log(f"  <phi^2> = <1/(2*omega)> = {phi2_vac:.10f}")
    del omega2_ref, flat_ref, pos_ref, omega_ref

    # --- (a) Multiplicative correction (user's formula) ---
    alpha_mult = LAMBDA * phi2_vac
    log(f"\n  (a) MULTIPLICATIVE correction:  omega^2_corr = omega^2 * (1 + lambda*<phi^2>)")
    log(f"      1 + lambda*<phi^2> = {1 + alpha_mult:.10f}")

    if 1 + alpha_mult <= 0:
        log(f"      WARNING: correction factor <= 0, ALL modes tachyonic!")
        log(f"      Multiplicative correction is unphysical.  Skipping.")
        do_mult = False
    else:
        do_mult = True
        log(f"      Scale factor = sqrt({1+alpha_mult:.10f}) = {np.sqrt(1+alpha_mult):.10f}")
        log(f"      This is a UNIFORM rescaling -> p does NOT change.")
        log(f"      E_vac_corr(N) = sqrt(1+alpha) * E_vac(N)")
        log(f"      delta_E_corr(N) = sqrt(1+alpha) * delta_E(N)")
        log(f"      => Scaling exponent p is IDENTICAL (only amplitude A changes)")

    # --- (b) Additive correction (standard phi^4 one-loop mass shift) ---
    delta_m2 = LAMBDA * phi2_vac
    log(f"\n  (b) ADDITIVE correction:  omega^2_corr = omega^2 + lambda*<phi^2>")
    log(f"      delta_m^2 = {delta_m2:.10f}")
    log(f"      |delta_m| = {np.sqrt(abs(delta_m2)):.10f} ({'tachyonic' if delta_m2 < 0 else 'real mass'})")

    log(f"\n  Computing corrected E_vac(N) with additive mass shift...")
    log(f"  {'N':>4s}  {'E_vac_corr':>18s}  {'n_tachyonic':>12s}")
    log(f"  {'-'*4}  {'-'*18}  {'-'*12}")

    data_corr = {}
    for N in N_values:
        _, _, Nn, om2 = compute_E_vac_kspace(N, return_omega2=True)
        corr = om2.ravel() + delta_m2
        pos_c = corr[corr > 1e-10]
        n_tach = int(np.sum(corr < -1e-10))
        Ev_c = math.fsum(0.5 * np.sqrt(pos_c)) / Nn
        data_corr[N] = {'N': N, 'E_vac_corr': Ev_c, 'n_tachyonic': n_tach}
        tag = f"  ({n_tach} tachyonic)" if n_tach else ""
        log(f"  {N:>4d}  {Ev_c:>18.12f}  {n_tach:>12d}{tag}")
        del om2

    # Fit corrected scaling
    E_inf_c = data_corr[Nmax]['E_vac_corr']

    # Also do three-point fit for corrected E_inf
    try:
        E3c = np.array([data_corr[60]['E_vac_corr'],
                        data_corr[80]['E_vac_corr'],
                        data_corr[100]['E_vac_corr']])
        def res_3c(params):
            Ei, c, p = params
            return np.sum((E3c - (Ei + c * N3**(-p)))**2)
        best3c = None
        for p0 in [2, 3, 4, 5]:
            r = minimize(res_3c, [E_inf_c, -0.1, p0],
                         method='Nelder-Mead',
                         options={'xatol': 1e-15, 'fatol': 1e-30, 'maxiter': 100000})
            if best3c is None or r.fun < best3c.fun:
                best3c = r
        E_inf_c = best3c.x[0]
        log(f"\n  Corrected E_inf (3-point fit): {E_inf_c:.14f}  (p_est={best3c.x[2]:.4f})")
    except Exception:
        pass

    N_fit_c = [N for N in N_values if N <= 50]
    dE_fit_c = [data_corr[N]['E_vac_corr'] - E_inf_c for N in N_fit_c]
    scaling_corr = fit_scaling(N_fit_c, dE_fit_c)

    ff_c = scaling_corr.get('free_fit', {})
    if 'p' in ff_c:
        log(f"\n  Corrected free fit:  p = {ff_c['p']:.6f} +/- {ff_c.get('p_err',0):.6f}")
        log(f"  Corrected R^2 = {ff_c['R2']:.12f}")
    if 'p' in ff and 'p' in ff_c:
        dp = abs(ff['p'] - ff_c['p'])
        log(f"\n  Uncorrected p = {ff['p']:.6f}")
        log(f"  Corrected   p = {ff_c['p']:.6f}")
        log(f"  Difference    = {dp:.6f}")
        if dp < 0.1:
            log(f"  -> One-loop correction does NOT change the scaling exponent.")
        else:
            log(f"  -> One-loop correction CHANGES the scaling exponent!")

    # Local exponents for corrected
    lc = scaling_corr.get('local_exponents', [])
    if lc:
        log(f"\n  Corrected local exponents:")
        for e in lc:
            log(f"    N={e['N1']:3d}->{e['N2']:3d}:  p_local = {e['p_local']:.6f}")

    # ==================================================================
    # SAVE
    # ==================================================================
    def ser(obj):
        if isinstance(obj, dict):
            return {str(k): ser(v) for k, v in obj.items()}
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, list):
            return [ser(x) for x in obj]
        return obj

    output = ser({
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Dark energy scaling: discrete vs continuous mode sum, periodic FCC',
            'method': 'k-space dynamical matrix (4x4 Bloch Hamiltonian)',
            'formula': 'E_vac = (1/N_nodes) * sum_{k,b>0} (1/2) * sqrt(omega2(k,b))',
        },
        'E_vac_values': {str(k): v for k, v in data.items()},
        'E_vac_infinity': E_inf,
        'corrections': {str(N): {'N': N, 'delta_E': dE}
                        for N, dE in zip(N_fit, dE_fit)},
        'scaling_fits': scaling,
        'one_loop': {
            'lambda': LAMBDA,
            'phi2_vac': phi2_vac,
            'delta_m2': delta_m2,
            'multiplicative_factor': 1 + alpha_mult if do_mult else None,
            'corrected_E_inf': E_inf_c,
            'corrected_values': {str(k): v for k, v in data_corr.items()},
            'corrected_scaling': scaling_corr,
        },
    })

    path = os.path.join(RESULTS_DIR, 'dark_energy_scaling_test.json')
    with open(path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\n  Saved: {path}")

    log(f"\n{'='*70}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*70}")


if __name__ == '__main__':
    main()
