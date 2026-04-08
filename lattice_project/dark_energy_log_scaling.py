#!/usr/bin/env python3
"""
Dark Energy Scaling: Log-Determinant and Smooth Quantities
==========================================================
Test whether the finite-size scaling exponent depends on WHICH mode sum
we compute.  The previous test showed p=4 for sum(omega), where
omega(k)~|k| has a cusp at k=0.  But in QFT the fundamental quantity
is the effective action = (1/2) sum ln(omega^2), which is smooth at k=0.

We test FOUR quantities on periodic FCC:
  Q1 = (1/N) sum omega        -- cusp at k=0    (KNOWN: p=4)
  Q2 = (1/N) sum omega^2      -- smooth (trace)
  Q3 = (1/N) sum ln(omega)    -- log singularity at k=0
  Q4 = (1/N) sum ln(omega^2)  -- = 2*Q3

All sums exclude the single zero mode (acoustic branch at k=0).
All lattices periodic.  Every node has exactly 12 neighbours.
"""

import numpy as np
from scipy.optimize import curve_fit, minimize
import json, os, time, math
from datetime import datetime


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# k-SPACE EIGENVALUES ON PERIODIC FCC
# =====================================================================

def get_omega2(N):
    """
    Return ALL omega^2 eigenvalues (flat array, length 4*N^3) for
    periodic FCC at lattice size N, via the 4x4 Bloch dynamical matrix.
    """
    ks = 2 * np.pi * np.arange(N) / N
    KX, KY, KZ = np.meshgrid(ks, ks, ks, indexing='ij')
    kx, ky, kz = KX.ravel(), KY.ravel(), KZ.ravel()
    nk = len(kx)

    emx, emy, emz = np.exp(-1j*kx), np.exp(-1j*ky), np.exp(-1j*kz)
    ex, ey = np.exp(1j*kx), np.exp(1j*ky)

    H01 = (1+emx)*(1+emy)
    H02 = (1+emx)*(1+emz)
    H03 = (1+emy)*(1+emz)
    H12 = (1+ey)*(1+emz)
    H13 = (1+ex)*(1+emz)
    H23 = (1+ex)*(1+emy)

    D = np.zeros((nk, 4, 4), dtype=complex)
    D[:, 0, 0] = D[:, 1, 1] = D[:, 2, 2] = D[:, 3, 3] = 12.0
    D[:,0,1] = -H01;  D[:,1,0] = -H01.conj()
    D[:,0,2] = -H02;  D[:,2,0] = -H02.conj()
    D[:,0,3] = -H03;  D[:,3,0] = -H03.conj()
    D[:,1,2] = -H12;  D[:,2,1] = -H12.conj()
    D[:,1,3] = -H13;  D[:,3,1] = -H13.conj()
    D[:,2,3] = -H23;  D[:,3,2] = -H23.conj()

    return np.linalg.eigvalsh(D).ravel()      # (4*N^3,)


def compute_quantities(omega2_flat):
    """
    From the full eigenvalue array, compute Q1--Q4 per node.
    Returns dict with Q1..Q4, n_zero, N_nodes.
    """
    N_nodes = len(omega2_flat)
    pos = omega2_flat > 1e-10
    n_zero = int(N_nodes - np.sum(pos))
    w2 = omega2_flat[pos]
    w  = np.sqrt(w2)

    Q1 = math.fsum(w)          / N_nodes   # sum omega
    Q2 = math.fsum(w2)         / N_nodes   # sum omega^2
    Q3 = math.fsum(np.log(w))  / N_nodes   # sum ln(omega)
    Q4 = math.fsum(np.log(w2)) / N_nodes   # sum ln(omega^2)

    return {'Q1': Q1, 'Q2': Q2, 'Q3': Q3, 'Q4': Q4,
            'n_zero': n_zero, 'N_nodes': N_nodes}


# =====================================================================
# SCALING FITS
# =====================================================================

def power_law(N, A, p):
    return A * np.power(N, -p)


def fit_scaling(N_vals, dQ_vals):
    """Fit delta_Q = A * N^(-p). Free + fixed p=1,2,3,4."""
    Na = np.array(N_vals, dtype=float)
    dQ = np.array(dQ_vals, dtype=float)
    if np.all(np.abs(dQ) < 1e-14):
        return {'note': 'delta_Q is zero to machine precision'}
    results = {}

    # --- Free fit (multiple starting points) ---
    best = None
    for p0 in [[dQ[0]*Na[0], 1], [1, 2], [-1, 2], [1, 4], [-1, 4], [1, 3]]:
        try:
            po, pc = curve_fit(power_law, Na, dQ, p0=p0,
                               bounds=([-np.inf, 0.01], [np.inf, 10]),
                               maxfev=50000)
            A, p = po
            chi2 = float(np.sum((dQ - power_law(Na, A, p))**2))
            if best is None or chi2 < best['chi2']:
                ss = float(np.sum((dQ - np.mean(dQ))**2))
                pe = np.sqrt(np.diag(pc)) if np.all(np.isfinite(pc)) \
                     else [np.inf, np.inf]
                best = {'A': float(A), 'p': float(p),
                        'A_err': float(pe[0]), 'p_err': float(pe[1]),
                        'R2': 1-chi2/ss if ss else 0, 'chi2': chi2}
        except Exception:
            pass
    results['free_fit'] = best or {'error': 'failed'}

    # --- Fixed p ---
    for pf in [1, 2, 3, 4]:
        try:
            mdl = lambda N, A, _p=pf: A * N**(-_p)
            po, pc = curve_fit(mdl, Na, dQ, p0=[1.0], maxfev=10000)
            fitted = mdl(Na, po[0])
            chi2 = float(np.sum((dQ - fitted)**2))
            ss = float(np.sum((dQ - np.mean(dQ))**2))
            results[f'p={pf}'] = {'A': float(po[0]), 'p': pf,
                                  'R2': 1-chi2/ss if ss else 0, 'chi2': chi2}
        except Exception as e:
            results[f'p={pf}'] = {'error': str(e)}

    # --- Log-log ---
    try:
        sgn = np.sign(dQ[0])
        if sgn != 0 and np.all(np.sign(dQ) == sgn):
            c = np.polyfit(np.log(Na), np.log(np.abs(dQ)), 1)
            p_ll = -c[0];  A_ll = float(np.exp(c[1])*sgn)
            fitted = A_ll * Na**(-p_ll)
            chi2 = float(np.sum((dQ-fitted)**2))
            ss = float(np.sum((dQ-np.mean(dQ))**2))
            results['log_log'] = {'p': float(p_ll), 'A': A_ll,
                                  'R2': 1-chi2/ss if ss else 0, 'chi2': chi2}
    except Exception:
        pass

    # --- Local exponents ---
    loc = []
    for i in range(len(Na)-1):
        if dQ[i] != 0 and dQ[i+1] != 0 and np.sign(dQ[i]) == np.sign(dQ[i+1]):
            pl = -(np.log(abs(dQ[i+1])/abs(dQ[i])) /
                   np.log(Na[i+1]/Na[i]))
            loc.append({'N1': int(Na[i]), 'N2': int(Na[i+1]),
                        'p_local': float(pl)})
    if loc:
        results['local_exponents'] = loc
    return results


def richardson_3pt(vals_dict, N_triple):
    """
    Three-point fit:  Q(N) = Q_inf + c * N^{-p}
    using Nelder-Mead on the three given N values.
    Returns (Q_inf, c, p).
    """
    Ns = np.array(N_triple, dtype=float)
    Qs = np.array([vals_dict[n] for n in N_triple], dtype=float)
    best = None
    for p0 in [2, 3, 4, 5, 6]:
        try:
            r = minimize(lambda x: np.sum((Qs - (x[0]+x[1]*Ns**(-x[2])))**2),
                         [Qs[-1], -0.1, p0], method='Nelder-Mead',
                         options={'xatol': 1e-15, 'fatol': 1e-30,
                                  'maxiter': 200000})
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            pass
    return best.x if best else (Qs[-1], 0, 0)


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 70)
    log("DARK ENERGY LOG-DETERMINANT SCALING TEST")
    log("Q1=sum(omega), Q2=sum(omega^2), Q3=sum(ln omega), Q4=sum(ln omega^2)")
    log("=" * 70)

    RESULTS_DIR = os.path.join("lattice_project", "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # N values for fitting + larger N for E_inf estimation
    N_fit_list  = [4, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50]
    N_inf_list  = [60, 80, 100]
    N_all = N_fit_list + N_inf_list

    # ==================================================================
    # STEP 1: Compute Q1-Q4 at every N
    # ==================================================================
    log("\nSTEP 1: Computing Q1-Q4 for periodic FCC at each N")
    log(f"  {'N':>4s}  {'N_nodes':>9s}  {'Q1(sum w)':>14s}  {'Q2(sum w2)':>14s}"
        f"  {'Q3(sum lnw)':>14s}  {'Q4(sum lnw2)':>14s}  {'n0':>3s}  {'t':>6s}")
    log(f"  {'-'*4}  {'-'*9}  {'-'*14}  {'-'*14}  {'-'*14}  {'-'*14}  {'-'*3}  {'-'*6}")

    data = {}
    for N in N_all:
        t0 = time.time()
        w2 = get_omega2(N)
        q = compute_quantities(w2)
        dt = time.time() - t0
        data[N] = q
        log(f"  {N:>4d}  {q['N_nodes']:>9d}  {q['Q1']:>14.10f}  {q['Q2']:>14.10f}"
            f"  {q['Q3']:>14.10f}  {q['Q4']:>14.10f}  {q['n_zero']:>3d}  {dt:>5.2f}s")
        del w2

    # -- Verify Q4 = 2*Q3 --
    log("\n  Sanity check Q4 = 2*Q3:")
    for N in [4, 10, 50]:
        diff = abs(data[N]['Q4'] - 2*data[N]['Q3'])
        log(f"    N={N:3d}:  |Q4 - 2*Q3| = {diff:.2e}  {'OK' if diff < 1e-10 else 'FAIL'}")

    # -- Verify Q2 = 12 (trace identity) --
    log("\n  Sanity check Q2 = Tr(L)/N_nodes = 12:")
    for N in [4, 10, 50, 100]:
        diff = abs(data[N]['Q2'] - 12.0)
        log(f"    N={N:3d}:  Q2 = {data[N]['Q2']:.14f}  |Q2-12| = {diff:.2e}"
            f"  {'OK' if diff < 1e-8 else 'NONZERO'}")

    # ==================================================================
    # STEP 2: Estimate Q(infinity) for each quantity
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: Estimating Q(infinity) via Richardson extrapolation")
    log(f"{'='*70}")

    Q_names = ['Q1', 'Q2', 'Q3', 'Q4']
    Q_labels = {'Q1': 'sum(omega)', 'Q2': 'sum(omega^2)',
                'Q3': 'sum(ln omega)', 'Q4': 'sum(ln omega^2)'}
    Q_inf = {}

    for qn in Q_names:
        vals = {N: data[N][qn] for N in N_all}

        if qn == 'Q2':
            # Trace identity: Q2 = 12 exactly
            Q_inf[qn] = 12.0
            log(f"\n  {qn} ({Q_labels[qn]}):  Q_inf = 12.000000000000 (trace identity, exact)")
            continue

        # Three-point Richardson using N=60,80,100
        Qi, c, p = richardson_3pt(vals, [60, 80, 100])
        log(f"\n  {qn} ({Q_labels[qn]}):")
        log(f"    3-point fit (N=60,80,100):  Q_inf = {Qi:.14f}  c = {c:.10f}  p = {p:.4f}")

        # Cross-check with different triples
        Qi2, c2, p2 = richardson_3pt(vals, [40, 50, 100])
        log(f"    3-point fit (N=40,50,100):  Q_inf = {Qi2:.14f}  c = {c2:.10f}  p = {p2:.4f}")

        Q_inf[qn] = Qi
        log(f"    ==> Using Q_inf = {Qi:.14f}")

    # ==================================================================
    # STEP 3-6: Finite-size correction and scaling for each quantity
    # ==================================================================

    all_scaling = {}

    for qn in Q_names:
        log(f"\n{'='*70}")
        log(f"SCALING ANALYSIS: {qn} = {Q_labels[qn]}")
        log(f"{'='*70}")

        Qinf = Q_inf[qn]

        # delta_Q values for fit range
        dQ = [(data[N][qn] - Qinf) for N in N_fit_list]

        log(f"\n  delta_{qn}(N) = {qn}(N) - {qn}(inf)")
        log(f"  {'N':>4s}  {'delta_Q':>20s}  {'|delta_Q|':>14s}")
        log(f"  {'-'*4}  {'-'*20}  {'-'*14}")
        for N, d in zip(N_fit_list, dQ):
            log(f"  {N:>4d}  {d:>+20.14f}  {abs(d):>14.6e}")

        if qn == 'Q2':
            log(f"\n  Q2 = Tr(L)/N = 12 exactly at every N.  delta_Q2 = 0.")
            log(f"  No finite-size correction.  Scaling analysis not applicable.")
            all_scaling[qn] = {'note': 'zero by trace identity'}
            continue

        # Fit
        sc = fit_scaling(N_fit_list, dQ)
        all_scaling[qn] = sc

        # Report
        log(f"\n  {'Fit':>12s}  {'p':>10s}  {'A':>14s}  {'R^2':>14s}  {'chi^2':>14s}")
        log(f"  {'-'*12}  {'-'*10}  {'-'*14}  {'-'*14}  {'-'*14}")
        for key in ['free_fit', 'p=1', 'p=2', 'p=3', 'p=4', 'log_log']:
            s = sc.get(key, {})
            if 'error' in s or 'p' not in s:
                continue
            pv = s['p']
            ps = f"{pv:.6f}" if isinstance(pv, float) else str(pv)
            log(f"  {key:>12s}  {ps:>10s}  {s['A']:>14.6f}  {s['R2']:>14.10f}  {s['chi2']:>14.2e}")

        lp = sc.get('local_exponents', [])
        if lp:
            log(f"\n  Local exponents:")
            for e in lp:
                log(f"    N={e['N1']:3d}->{e['N2']:3d}:  p = {e['p_local']:.6f}")

    # ==================================================================
    # CRITICAL SUMMARY TABLE
    # ==================================================================
    log(f"\n{'='*70}")
    log("CRITICAL SUMMARY TABLE")
    log(f"{'='*70}")

    log(f"\n  {'Quantity':>12s}  {'Smooth?':>10s}  {'Fitted p':>10s}  {'p_err':>8s}"
        f"  {'R^2':>12s}  {'p=2 R^2':>10s}  {'p=4 R^2':>10s}")
    log(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*12}  {'-'*10}  {'-'*10}")

    smooth_map = {'Q1': 'NO (cusp)', 'Q2': 'YES(trace)', 'Q3': 'log sing.', 'Q4': 'log sing.'}

    for qn in Q_names:
        sc = all_scaling.get(qn, {})
        smooth = smooth_map[qn]

        if 'note' in sc:
            log(f"  {qn+' '+Q_labels[qn]:>12s}  {smooth:>10s}  {'N/A':>10s}  {'N/A':>8s}"
                f"  {'N/A':>12s}  {'N/A':>10s}  {'N/A':>10s}  (zero correction)")
            continue

        ff = sc.get('free_fit', {})
        p_str = f"{ff['p']:.4f}" if 'p' in ff else '?'
        pe_str = f"{ff.get('p_err',0):.4f}"
        r2_str = f"{ff['R2']:.8f}" if 'R2' in ff else '?'

        r2_p2 = sc.get('p=2', {}).get('R2')
        r2_p4 = sc.get('p=4', {}).get('R2')
        r2_p2s = f"{r2_p2:.6f}" if r2_p2 is not None else 'N/A'
        r2_p4s = f"{r2_p4:.6f}" if r2_p4 is not None else 'N/A'

        log(f"  {qn:>12s}  {smooth:>10s}  {p_str:>10s}  {pe_str:>8s}"
            f"  {r2_str:>12s}  {r2_p2s:>10s}  {r2_p4s:>10s}")

    # ==================================================================
    # VERDICT
    # ==================================================================
    log(f"\n{'='*70}")
    log("VERDICT")
    log(f"{'='*70}")

    # Check Q3 (the effective action quantity)
    sc3 = all_scaling.get('Q3', {})
    ff3 = sc3.get('free_fit', {})
    if 'p' in ff3:
        p3 = ff3['p']
        p3e = ff3.get('p_err', 0)
        log(f"\n  Q3 = sum(ln omega) -- the effective action quantity")
        log(f"  Best-fit p = {p3:.6f} +/- {p3e:.6f}")

        if abs(p3 - 2) < max(3*p3e, 0.2):
            log(f"\n  *** p ~ 2 for the log-determinant! ***")
            log(f"  The eps^2 dark energy mechanism is RESCUED.")
            log(f"  The correct QFT quantity (effective action = sum ln omega)")
            log(f"  has the scaling required by the dark energy prediction.")
        elif abs(p3 - 4) < max(3*p3e, 0.3):
            log(f"\n  p ~ 4 even for the log-determinant.")
            log(f"  The dark energy mechanism is NOT rescued by using ln(omega).")
        elif abs(p3 - 3) < max(3*p3e, 0.3):
            log(f"\n  p ~ 3 for the log-determinant.")
            log(f"  Intermediate scaling -- not the hoped-for p=2.")
        else:
            log(f"\n  p = {p3:.4f} for the log-determinant (unexpected).")

        # Dark energy prediction if p~2
        if abs(p3 - 2) < 0.5:
            log(f"\n  --- Dark energy prediction with Q3 scaling ---")
            A3 = ff3['A']
            L_Planck = 1.616e-35
            L_Universe = 4.4e26
            N_universe = L_Universe / L_Planck
            E_Planck = 1.956e9  # Joules
            V_Planck = L_Planck**3

            delta_Q3_universe = A3 / N_universe**p3
            log(f"  A = {A3:.6e}")
            log(f"  N_universe = L_u/L_p = {N_universe:.3e}")
            log(f"  delta_Q3(N_universe) = A/N^p = {delta_Q3_universe:.6e}")
            log(f"  (This is the fractional correction to the effective action)")

    # Also check Q1 as cross-reference
    sc1 = all_scaling.get('Q1', {})
    ff1 = sc1.get('free_fit', {})
    if 'p' in ff1:
        log(f"\n  Q1 = sum(omega) -- cross-check")
        log(f"  Best-fit p = {ff1['p']:.6f} +/- {ff1.get('p_err',0):.6f}  (expected ~4)")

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
            'description': 'Log-determinant and smooth quantity scaling on periodic FCC',
        },
        'quantities': {str(N): data[N] for N in N_all},
        'Q_infinity': Q_inf,
        'scaling': all_scaling,
    })

    path = os.path.join(RESULTS_DIR, 'dark_energy_log_scaling.json')
    with open(path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\n  Saved: {path}")

    log(f"\n{'='*70}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*70}")


if __name__ == '__main__':
    main()
