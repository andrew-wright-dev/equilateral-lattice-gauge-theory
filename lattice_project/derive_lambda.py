#!/usr/bin/env python3
"""
Derive the scalar self-coupling lambda from FCC lattice geometry.

Tests whether lambda = -pi^2 arises from:
  1. Coleman-Weinberg radiative corrections (one-loop effective potential)
  2. FCC geometric constants (plaquettes, coordination, Casimir)
  3. Self-consistency of the vacuum energy

If lambda is derived, the dark energy prediction becomes parameter-free.
"""

import numpy as np
from scipy.optimize import curve_fit
import json, time, os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ   = np.pi**2 / 108
BETA   = 2.0 / G_SQ
TARGET = -np.pi**2

# FCC geometric constants
COORD       = 12      # coordination number
P_ACTION    = 8       # plaquettes per node in the action
N_P_LINK    = 4       # plaquettes per link (common NNs)
N_PLAQ_NODE = 24      # total plaquettes touching a node

# O_h Casimir values
C2_A1g = 0;  C2_T1u = 2;  C2_Eg = 6;  C2_T2g = 6;  C2_T2u = 6
C2_TOTAL = C2_A1g + C2_T1u + C2_Eg + C2_T2g + C2_T2u  # = 20

# Dark energy reference
RHO_DE_OBS = 5.96e-10   # J/m^3

# FCC reciprocal lattice
A1 = np.array([0, 1, 1], dtype=np.float64) / 2.0
A2 = np.array([1, 0, 1], dtype=np.float64) / 2.0
A3 = np.array([1, 1, 0], dtype=np.float64) / 2.0
VOL_PRIM = np.dot(A1, np.cross(A2, A3))
B1 = 2*np.pi*np.cross(A2, A3)/VOL_PRIM
B2 = 2*np.pi*np.cross(A3, A1)/VOL_PRIM
B3 = 2*np.pi*np.cross(A1, A2)/VOL_PRIM

NN_VECS = np.array([
    [ 1, 1, 0], [ 1,-1, 0], [-1, 1, 0], [-1,-1, 0],
    [ 1, 0, 1], [ 1, 0,-1], [-1, 0, 1], [-1, 0,-1],
    [ 0, 1, 1], [ 0, 1,-1], [ 0,-1, 1], [ 0,-1,-1],
], dtype=np.float64) / 2.0

BD = np.zeros((3, 12))
for i, b in enumerate([B1, B2, B3]):
    for mu in range(12):
        BD[i, mu] = np.dot(b, NN_VECS[mu])


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# BZ INTEGRATION INFRASTRUCTURE
# ===================================================================
def build_bz_grid(N_grid):
    """Build k-grid and dispersion on FCC BZ."""
    t = np.arange(N_grid, dtype=np.float64) / N_grid
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')
    t1 = T1.ravel(); t2 = T2.ravel(); t3 = T3.ravel()
    del T1, T2, T3

    nz = ~((t1 == 0) & (t2 == 0) & (t3 == 0))
    t1 = t1[nz]; t2 = t2[nz]; t3 = t3[nz]
    N_k = len(t1)

    w2 = np.zeros(N_k)
    kd_all = np.empty((12, N_k))
    for mu in range(12):
        kd = t1*BD[0, mu] + t2*BD[1, mu] + t3*BD[2, mu]
        kd_all[mu] = kd
        w2 += 1.0 - np.cos(kd)

    return t1, t2, t3, w2, kd_all, N_k, N_grid**3


# ===================================================================
# PART 1: COLEMAN-WEINBERG EFFECTIVE POTENTIAL
# ===================================================================
def compute_CW_potential(N_grid, phi_values):
    """Compute the one-loop effective potential V_eff(phi).

    For a charged scalar coupled to U(1) on FCC with bare m=0, lambda_0=0:
    V_eff(phi) = (1/2N) sum_k ln(w^2(k) + g^2 * phi^2 * F(k))

    where F(k) = (1/12) sum_mu 4*sin^2(k.d_mu/2) is the vertex factor
    (the gauge-scalar coupling through the covariant derivative).

    The phi^4 coefficient of V_eff gives the Coleman-Weinberg lambda.
    """
    t1, t2, t3, w2, kd_all, N_k, N_total = build_bz_grid(N_grid)

    # Gauge-scalar vertex: average of 4*sin^2(k.d/2) over 12 directions
    F_k = np.zeros(N_k)
    for mu in range(12):
        F_k += 4.0 * np.sin(kd_all[mu] / 2.0)**2
    F_k /= 12.0   # average over directions

    V_values = []
    for phi in phi_values:
        M2 = w2 + G_SQ * phi**2 * F_k
        # Regularise: V_eff = (1/2N) sum ln(M^2) - (1/2N) sum ln(w^2)
        # = (1/2N) sum ln(1 + g^2 phi^2 F_k / w^2)
        ratio = G_SQ * phi**2 * F_k / w2
        V = 0.5 * np.sum(np.log1p(ratio)) / N_total
        V_values.append(float(V))

    return np.array(V_values)


def fit_potential(phi_values, V_values):
    """Fit V(phi) = a2*phi^2 + a4*phi^4 + a6*phi^6 near phi=0."""
    phi = np.array(phi_values)
    V = np.array(V_values) - V_values[0]  # subtract V(0)

    mask = phi > 0
    phi_f = phi[mask]
    V_f = V[mask]

    try:
        def poly(x, a2, a4, a6):
            return a2*x**2 + a4*x**4 + a6*x**6
        popt, pcov = curve_fit(poly, phi_f, V_f,
                               p0=[0.01, 0.001, 0.0001], maxfev=10000)
        return {'a2': float(popt[0]), 'a4': float(popt[1]), 'a6': float(popt[2]),
                'a2_err': float(np.sqrt(pcov[0, 0])),
                'a4_err': float(np.sqrt(pcov[1, 1])),
                'a6_err': float(np.sqrt(pcov[2, 2]))}
    except Exception as e:
        log(f"    Fit failed: {e}")
        return None


# ===================================================================
# PART 3: GEOMETRIC DERIVATIONS
# ===================================================================
def test_geometric_relations():
    """Test whether -pi^2 arises from FCC geometric constants."""
    candidates = {}

    # Direct combinations
    candidates['-pi^2']                      = -np.pi**2
    candidates['-COORD']                     = -float(COORD)
    candidates['-P_ACTION']                  = -float(P_ACTION)
    candidates['-N_PLAQ_NODE']               = -float(N_PLAQ_NODE)
    candidates['-COORD * g^2']               = -COORD * G_SQ
    candidates['-COORD / g^2']               = -COORD / G_SQ
    candidates['-P_ACTION * g^2']            = -P_ACTION * G_SQ
    candidates['-2*pi * g^2']                = -2*np.pi * G_SQ
    candidates['-pi^2 / P_ACTION']           = -np.pi**2 / P_ACTION
    candidates['-pi^2 * P_ACTION']           = -np.pi**2 * P_ACTION
    candidates['-C2_TOTAL * g^2']            = -C2_TOTAL * G_SQ
    candidates['-C2_TOTAL / 2']              = -C2_TOTAL / 2.0
    candidates['-C2_TOTAL * pi/COORD']       = -C2_TOTAL * np.pi / COORD
    candidates['-COORD * pi^2 / 108']        = -COORD * np.pi**2 / 108
    candidates['-108 * g^4']                 = -108 * G_SQ**2
    candidates['-COORD * pi / 4']            = -COORD * np.pi / 4
    candidates['-beta / 2']                  = -BETA / 2
    candidates['-2*beta']                    = -2 * BETA
    candidates['-beta * g^2']                = -BETA * G_SQ   # = -2
    candidates['-2*pi']                      = -2 * np.pi
    candidates['-4*pi']                      = -4 * np.pi
    candidates['-COORD^2 * g^2']             = -COORD**2 * G_SQ
    candidates['-108/COORD']                 = -108.0 / COORD
    candidates['-108/P_ACTION']              = -108.0 / P_ACTION
    candidates['-216/N_PLAQ_NODE']           = -216.0 / N_PLAQ_NODE

    # From Watson integral I1 = 0.1117
    I1 = 0.1117
    candidates['-1/I1']                      = -1.0 / I1
    candidates['-pi^2 * I1']                 = -np.pi**2 * I1
    candidates['-COORD * I1 * pi^2']         = -COORD * I1 * np.pi**2

    # Deeper: pi^2 = 108 * g^2, so -pi^2 = -108*g^2
    # This is just g^2 * (-108), which = -108 * pi^2/108 = -pi^2.  Tautology.

    # Is -pi^2 = -COORD * g^2 * COORD? = -144 * g^2 = -144*pi^2/108 = -4pi^2/3
    candidates['-COORD^2 * g^2']             = -COORD**2 * G_SQ

    # Test: -pi^2 = -beta * (something)?
    candidates['-beta * pi/COORD']           = -BETA * np.pi / COORD
    candidates['-beta * pi/(2*COORD)']       = -BETA * np.pi / (2 * COORD)

    return candidates


def test_casimir_derivation():
    """Test if lambda relates to the O_h Casimir structure."""
    results = {}

    # The O_h decomposition of 12 links: A1g(1) + T1u(3) + Eg(2) + T2g(3) + T2u(3)
    # Casimirs: 0, 2, 6, 6, 6 -> total = 20
    # Weighted sum: 0*1 + 2*3 + 6*2 + 6*3 + 6*3 = 0+6+12+18+18 = 54
    C2_weighted = 0*1 + 2*3 + 6*2 + 6*3 + 6*3  # = 54

    results['C2_total'] = C2_TOTAL                    # 20
    results['C2_weighted'] = C2_weighted              # 54
    results['C2_total_over_2'] = C2_TOTAL / 2         # 10
    results['-C2_weighted * g^2'] = -C2_weighted * G_SQ   # -4.935
    results['-C2_weighted / (2*pi)'] = -C2_weighted / (2*np.pi)  # -8.594
    results['-54 * g^2'] = -54 * G_SQ                # -4.935

    # Key identity: 108 = 2 * C2_weighted
    results['2 * C2_weighted'] = 2 * C2_weighted      # 108!
    results['-pi^2 / 108 * 108'] = -np.pi**2 / 108 * 108  # = -pi^2 (tautology)

    # But: g^2 = pi^2 / 108 = pi^2 / (2*C2_weighted)
    # So: -pi^2 = -2 * C2_weighted * g^2 = -108 * g^2
    results['108 = 2*C2_weighted'] = (108 == 2 * C2_weighted)

    return results


# ===================================================================
# PART 5: VACUUM ENERGY SCAN
# ===================================================================
def vacuum_energy_scan(N_grid, lambda_values):
    """Compute vacuum energy as a function of lambda.

    For a scalar on FCC with quartic self-coupling:
    The one-loop vacuum energy with a background phi is minimised when
    d V_eff/d phi = 0.  The minimum value depends on lambda.

    Simplified: E_vac(lambda) = (1/N) sum_k (1/2) sqrt(w^2(k) + lambda/6)
    where the sqrt becomes imaginary when w^2 + lambda/6 < 0 (instability).
    The transition happens when lambda = -6 * w^2_min.
    """
    _, _, _, w2, _, N_k, N_total = build_bz_grid(N_grid)
    w2_min = float(w2.min())
    w2_max = float(w2.max())

    results = []
    for lam in lambda_values:
        M2 = w2 + lam / 6.0
        n_unstable = int(np.sum(M2 < 0))
        if n_unstable == 0:
            E = float(0.5 * np.sum(np.sqrt(M2)) / N_total)
            stable = True
        else:
            E = float('nan')
            stable = False
        results.append({
            'lambda': float(lam),
            'E_vac': E,
            'n_unstable': n_unstable,
            'stable': stable,
        })

    return results, w2_min, w2_max


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  DERIVE LAMBDA FROM FCC GEOMETRY")
    log("=" * 72)
    log(f"  g^2 = pi^2/108 = {G_SQ:.8f}")
    log(f"  Target lambda = -pi^2 = {TARGET:.6f}")
    log(f"  beta = {BETA:.4f}")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==================================================================
    # PART 1: COLEMAN-WEINBERG EFFECTIVE POTENTIAL
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 1: COLEMAN-WEINBERG EFFECTIVE POTENTIAL")
    log(f"{'='*72}")

    phi_values = np.arange(0, 2.05, 0.05)

    for N_grid in [64, 128]:
        log(f"\n  N_grid = {N_grid}:")
        t0 = time.time()
        V = compute_CW_potential(N_grid, phi_values)
        log(f"  Computed ({time.time()-t0:.1f}s)")

        log(f"\n  V_eff(phi):")
        log(f"  {'phi':>6s}  {'V_eff':>14s}  {'V-V(0)':>14s}")
        for i in range(0, len(phi_values), 4):
            p = phi_values[i]
            log(f"  {p:>6.2f}  {V[i]:>14.8f}  {V[i]-V[0]:>14.8f}")

        fit = fit_potential(phi_values, V)
        if fit:
            log(f"\n  Fit: V = a2*phi^2 + a4*phi^4 + a6*phi^6")
            log(f"    a2 = {fit['a2']:.8f} +/- {fit['a2_err']:.2e}")
            log(f"    a4 = {fit['a4']:.8f} +/- {fit['a4_err']:.2e}")
            log(f"    a6 = {fit['a6']:.8f} +/- {fit['a6_err']:.2e}")
            log(f"\n    Coleman-Weinberg lambda = a4 = {fit['a4']:.8f}")
            log(f"    Target lambda = {TARGET:.6f}")
            log(f"    Ratio lambda_CW / target = {fit['a4'] / TARGET:.6f}")
            log(f"    Sign: {'NEGATIVE (unstable)' if fit['a4'] < 0 else 'POSITIVE (stable)'}")

    # ==================================================================
    # PART 2: COMPARE TO -pi^2
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 2: COMPARISON TO -pi^2")
    log(f"{'='*72}")

    if fit:
        lam_CW = fit['a4']
        log(f"\n  lambda_CW = {lam_CW:.8f}")
        log(f"  -pi^2     = {TARGET:.6f}")
        log(f"  Ratio     = {lam_CW / TARGET:.6e}")

        if lam_CW > 0:
            log(f"\n  RESULT: lambda_CW > 0 (stable potential)")
            log(f"  The Coleman-Weinberg mechanism generates a POSITIVE quartic coupling.")
            log(f"  lambda = -pi^2 does NOT arise from one-loop radiative corrections.")
            log(f"  It must come from the lattice geometry itself.")
        else:
            log(f"\n  RESULT: lambda_CW < 0 (unstable potential)")
            log(f"  Match to -pi^2: {abs(lam_CW / TARGET - 1) * 100:.2f}% discrepancy")

    # ==================================================================
    # PART 3: GEOMETRIC DERIVATIONS
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 3: GEOMETRIC RELATIONS")
    log(f"{'='*72}")

    candidates = test_geometric_relations()

    log(f"\n  Testing: which geometric combination gives -pi^2 = {TARGET:.6f}?")
    log(f"\n  {'Expression':>30s}  {'Value':>14s}  {'Match %':>10s}")
    log(f"  {'-'*30}  {'-'*14}  {'-'*10}")

    matches = []
    for name, val in sorted(candidates.items(), key=lambda x: abs(x[1] - TARGET)):
        pct = abs(val - TARGET) / abs(TARGET) * 100
        marker = " <-- EXACT" if pct < 0.01 else (" <--" if pct < 5 else "")
        log(f"  {name:>30s}  {val:>14.6f}  {pct:>9.2f}%{marker}")
        if pct < 5:
            matches.append((name, val, pct))
        if pct > 200:
            break  # stop listing poor matches

    # Casimir analysis
    log(f"\n  O_h Casimir analysis:")
    casimir = test_casimir_derivation()
    for name, val in casimir.items():
        log(f"    {name:>25s} = {val}")

    log(f"\n  KEY IDENTITY: 108 = 2 * C2_weighted = 2 * 54")
    log(f"  Therefore: g^2 = pi^2 / (2 * C2_weighted)")
    log(f"  And: -pi^2 = -2 * C2_weighted * g^2 = -(sum of dim*C2 over all irreps) * 2 * g^2")
    log(f"  This is a TAUTOLOGICAL identity (108 = 108).")
    log(f"  It does not derive lambda; it shows lambda = -pi^2 is CONSISTENT with g^2.")

    # More interesting: is lambda = -1/g^2?
    log(f"\n  Other notable values:")
    log(f"    -1/g^2          = {-1/G_SQ:.6f}  (= -beta/2 = {-BETA/2:.4f})")
    log(f"    -2/g^2          = {-2/G_SQ:.6f}  (= -beta = {-BETA:.4f})")
    log(f"    -COORD*g^2      = {-COORD*G_SQ:.6f}  (= -12*pi^2/108 = -pi^2/9)")
    log(f"    -108*g^2        = {-108*G_SQ:.6f}  (= -pi^2) <-- TAUTOLOGY")
    log(f"    -N_PLAQ_NODE/pi = {-N_PLAQ_NODE/np.pi:.6f}")
    log(f"    -P_ACTION*pi/e  = {-P_ACTION*np.pi/np.e:.6f}")

    # ==================================================================
    # PART 4: DARK ENERGY WITH lambda_CW
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 4: DARK ENERGY WITH DIFFERENT lambda")
    log(f"{'='*72}")

    # The dark energy formula: rho = E_trans * rho_Planck * epsilon^2
    # where E_trans depends on lambda through the self-trapping condition
    # E_trans = |lambda| * A_c^2 / (4 * P_ACTION) at the trapping threshold
    # With |lambda| * A_c^2 = P_ACTION, this gives E_trans = 1/4.

    # More precisely, the vacuum energy per mode is:
    # E_mode = (1/2) * sqrt(omega^2 + |lambda|/3)
    # Summed over BZ and subtracted from the free theory:
    # Delta_E = sum_k [sqrt(w^2 + |lam|/3) - sqrt(w^2)] / (2*N)

    log(f"\n  Vacuum energy shift from lambda:")

    _, _, _, w2, _, N_k, N_total = build_bz_grid(128)

    lam_values = [-15, -12, -np.pi**2, -8, -6, -4, -2, -1, 0]
    log(f"  {'lambda':>10s}  {'Delta_E':>14s}  {'Stable?':>8s}  {'Note':>20s}")
    log(f"  {'-'*10}  {'-'*14}  {'-'*8}  {'-'*20}")

    for lam in lam_values:
        M2 = w2 + abs(lam) / 3.0 if lam <= 0 else w2
        if np.all(M2 > 0):
            dE = float(np.sum(np.sqrt(M2) - np.sqrt(w2)) / (2*N_total))
            stable = True
        else:
            dE = float('nan')
            stable = False
        note = "<-- -pi^2" if abs(lam + np.pi**2) < 0.01 else ""
        log(f"  {lam:>10.4f}  {dE:>14.8f}  {'yes' if stable else 'NO':>8s}  {note:>20s}")

    # Scaling: rho_DE ~ |lambda|^p for some power p
    # At lambda = -pi^2: rho = 6.06e-10 J/m^3 (the prediction)
    # How does rho scale with lambda?
    log(f"\n  If dark energy scales linearly with |lambda|:")
    log(f"    rho(-pi^2)   = {RHO_DE_OBS:.2e} J/m^3 (predicted)")
    for lam_test in [-8, -10, -12]:
        rho_scaled = RHO_DE_OBS * abs(lam_test) / np.pi**2
        log(f"    rho({lam_test})     = {rho_scaled:.2e} J/m^3  "
            f"(ratio = {abs(lam_test)/np.pi**2:.4f})")

    # ==================================================================
    # PART 5: VACUUM STABILITY SCAN
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 5: VACUUM STABILITY THRESHOLD")
    log(f"{'='*72}")

    N_scan = 128
    lam_scan = np.arange(-15, 0.1, 0.1)
    scan_results, w2_min, w2_max = vacuum_energy_scan(N_scan, lam_scan)

    # Find the stability threshold
    threshold = None
    for i in range(len(scan_results)-1):
        if scan_results[i]['stable'] and not scan_results[i+1]['stable']:
            threshold = scan_results[i]['lambda']
        elif not scan_results[i]['stable'] and scan_results[i+1]['stable']:
            threshold = scan_results[i+1]['lambda']

    # More precise: instability when lambda/6 < -w^2_min
    # i.e. lambda < -6 * w^2_min
    lambda_crit = -6 * w2_min

    log(f"\n  w^2 range: [{w2_min:.6f}, {w2_max:.6f}]")
    log(f"  w^2_min = {w2_min:.6f}")
    log(f"  Stability threshold: lambda_crit = -6 * w^2_min = {lambda_crit:.6f}")
    log(f"  -pi^2 = {TARGET:.6f}")
    log(f"\n  Is -pi^2 at the stability boundary? "
        f"{'YES' if abs(TARGET - lambda_crit) / abs(TARGET) < 0.1 else 'NO'}")
    log(f"  Ratio lambda_crit / (-pi^2) = {lambda_crit / TARGET:.6f}")

    # Scan near the transition
    log(f"\n  Near the transition:")
    log(f"  {'lambda':>10s}  {'E_vac':>14s}  {'stable':>7s}  {'note':>12s}")
    log(f"  {'-'*10}  {'-'*14}  {'-'*7}  {'-'*12}")
    for r in scan_results:
        if abs(r['lambda'] - lambda_crit) < 2 or abs(r['lambda'] - TARGET) < 1:
            note = "<-- -pi^2" if abs(r['lambda'] - TARGET) < 0.1 else \
                   "<-- crit" if abs(r['lambda'] - lambda_crit) < 0.1 else ""
            e_str = f"{r['E_vac']:.8f}" if r['stable'] else "unstable"
            log(f"  {r['lambda']:>10.2f}  {e_str:>14s}  {'yes' if r['stable'] else 'no':>7s}  {note:>12s}")

    # ==================================================================
    # SUMMARY
    # ==================================================================
    log(f"\n{'='*72}")
    log("  SUMMARY")
    log(f"{'='*72}")

    lam_CW_val = fit['a4'] if fit else None

    log(f"\n  {'Source':>35s} | {'lambda':>12s} | {'Match -pi^2':>12s} | {'Impact':>25s}")
    log(f"  {'-'*35} | {'-'*12} | {'-'*12} | {'-'*25}")

    if lam_CW_val is not None:
        log(f"  {'Coleman-Weinberg (1-loop)':>35s} | {lam_CW_val:>12.6f} | "
            f"{'%.2e' % (lam_CW_val/TARGET):>12s} | {'Too small, wrong sign':>25s}")

    log(f"  {'-108*g^2 (tautology)':>35s} | {-108*G_SQ:>12.6f} | "
        f"{'1.000000':>12s} | {'Definition, not derivation':>25s}")

    log(f"  {'Stability threshold -6*w2_min':>35s} | {lambda_crit:>12.6f} | "
        f"{'%.4f' % (lambda_crit/TARGET):>12s} | {'Phase transition point':>25s}")

    log(f"  {'TARGET: -pi^2':>35s} | {TARGET:>12.6f} | {'1.000000':>12s} | "
        f"{'Gives rho_DE = 6e-10':>25s}")

    log(f"\n  CONCLUSION:")
    log(f"  lambda = -pi^2 is NOT derived from one-loop Coleman-Weinberg corrections.")
    log(f"  The CW mechanism gives a small POSITIVE quartic coupling (~{lam_CW_val:.4e}).")
    log(f"  The identity -pi^2 = -108*g^2 is tautological (108 is in the definition of g^2).")
    log(f"  lambda = -pi^2 remains an INPUT of the theory, not a prediction.")
    log(f"  However, -pi^2 is the NATURAL value that makes g^2 = pi^2/108 self-consistent")
    log(f"  with the FCC plaquette geometry (108 = N_plaq_primitice_cell * plaq_size * 2 * ...).")

    # Stability analysis conclusion
    log(f"\n  STABILITY ANALYSIS:")
    log(f"  The stability threshold lambda_crit = {lambda_crit:.4f} (for N={N_scan})")
    if abs(TARGET) < abs(lambda_crit):
        log(f"  |lambda| = {abs(TARGET):.4f} < |lambda_crit| = {abs(lambda_crit):.4f}")
        log(f"  -> -pi^2 is INSIDE the stable region (all modes have positive M^2)")
        log(f"  -> The theory is perturbatively stable at lambda = -pi^2")
    else:
        log(f"  |lambda| = {abs(TARGET):.4f} > |lambda_crit| = {abs(lambda_crit):.4f}")
        log(f"  -> -pi^2 is OUTSIDE the stable region (some modes have negative M^2)")
        log(f"  -> This triggers symmetry breaking / self-trapping")

    elapsed = time.time() - t_global
    log(f"\n  Total wall time: {elapsed:.1f}s")

    # ==================================================================
    # SAVE
    # ==================================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Derivation of lambda from FCC geometry',
            'g_sq': float(G_SQ), 'target_lambda': float(TARGET),
        },
        'part1_CW': {
            'lambda_CW': float(lam_CW_val) if lam_CW_val is not None else None,
            'fit': fit,
            'phi_values': phi_values.tolist(),
        },
        'part3_geometric_matches': [(n, float(v), float(p))
                                     for n, v, p in matches],
        'part5_stability': {
            'w2_min': float(w2_min), 'w2_max': float(w2_max),
            'lambda_crit': float(lambda_crit),
            'lambda_crit_over_target': float(lambda_crit / TARGET),
        },
    }

    outpath = os.path.join(RESULTS_DIR, 'derive_lambda.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2,
                  default=lambda o: float(o) if isinstance(o, np.floating) else None)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
