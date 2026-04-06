#!/usr/bin/env python3
"""
Cubic Log-Determinant Scaling
==============================
Same computation as dark_energy_log_scaling.py but on SIMPLE CUBIC lattice.

Simple cubic: N^3 nodes, degree 6, periodic boundaries.
Dispersion: omega^2(k) = 2(3 - cos kx - cos ky - cos kz)

KEY QUESTION: Does cubic also give p=2 for sum(ln omega)?
If yes -> epsilon-squared scaling is universal (geometry-independent).
If no  -> it is FCC-specific.
"""

import numpy as np
from scipy.optimize import curve_fit, minimize
import json, os, time, math
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# k-SPACE EIGENVALUES ON PERIODIC SIMPLE CUBIC
# =====================================================================

def get_omega2_cubic(N):
    """
    All omega^2 eigenvalues (flat array, length N^3) for periodic
    simple cubic lattice.  Analytic: omega^2 = 2(3 - cos kx - cos ky - cos kz).
    """
    ks = 2 * np.pi * np.arange(N) / N
    KX, KY, KZ = np.meshgrid(ks, ks, ks, indexing='ij')
    omega2 = 2.0 * (3.0 - np.cos(KX) - np.cos(KY) - np.cos(KZ))
    return omega2.ravel()


def compute_quantities(omega2_flat):
    """Compute Q1..Q4 per node, excluding zero modes."""
    N_nodes = len(omega2_flat)
    pos = omega2_flat > 1e-10
    n_zero = int(N_nodes - np.sum(pos))
    w2 = omega2_flat[pos]
    w = np.sqrt(w2)

    Q1 = math.fsum(w)          / N_nodes   # sum omega
    Q2 = math.fsum(w2)         / N_nodes   # sum omega^2
    Q3 = math.fsum(np.log(w))  / N_nodes   # sum ln(omega)
    Q4 = math.fsum(np.log(w2)) / N_nodes   # sum ln(omega^2)

    return {'Q1': Q1, 'Q2': Q2, 'Q3': Q3, 'Q4': Q4,
            'n_zero': n_zero, 'N_nodes': N_nodes}


# =====================================================================
# SCALING FITS  (identical to dark_energy_log_scaling.py)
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

    # Free fit (multiple starting points)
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

    # Fixed p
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

    # Log-log
    try:
        sgn = np.sign(dQ[0])
        if sgn != 0 and np.all(np.sign(dQ) == sgn):
            c = np.polyfit(np.log(Na), np.log(np.abs(dQ)), 1)
            p_ll = -c[0]; A_ll = float(np.exp(c[1])*sgn)
            fitted = A_ll * Na**(-p_ll)
            chi2 = float(np.sum((dQ-fitted)**2))
            ss = float(np.sum((dQ-np.mean(dQ))**2))
            results['log_log'] = {'p': float(p_ll), 'A': A_ll,
                                  'R2': 1-chi2/ss if ss else 0, 'chi2': chi2}
    except Exception:
        pass

    # Local exponents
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
    """Three-point fit: Q(N) = Q_inf + c * N^{-p}."""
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
    log("SIMPLE CUBIC LOG-DETERMINANT SCALING")
    log("Degree 6, periodic, analytic dispersion")
    log("Q1=sum(omega), Q3=sum(ln omega)")
    log("=" * 70)

    os.makedirs(os.path.join(SCRIPT_DIR, 'results'), exist_ok=True)

    N_fit_list = [4, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50]
    N_inf_list = [60, 80, 100]
    N_all = N_fit_list + N_inf_list

    # ==================================================================
    # STEP 1: Compute Q1-Q4 at every N
    # ==================================================================
    log(f"\nSTEP 1: Q1-Q4 for periodic simple cubic")
    log(f"  {'N':>4}  {'nodes':>9}  {'Q1(sum w)':>14}  {'Q2(sum w2)':>14}"
        f"  {'Q3(sum lnw)':>14}  {'n0':>3}  {'t':>6}")
    log(f"  {'-'*4}  {'-'*9}  {'-'*14}  {'-'*14}  {'-'*14}  {'-'*3}  {'-'*6}")

    data = {}
    for N in N_all:
        t0 = time.time()
        w2 = get_omega2_cubic(N)
        q = compute_quantities(w2)
        dt = time.time() - t0
        data[N] = q
        log(f"  {N:>4d}  {q['N_nodes']:>9d}  {q['Q1']:>14.10f}  {q['Q2']:>14.10f}"
            f"  {q['Q3']:>14.10f}  {q['n_zero']:>3d}  {dt:>5.2f}s")

    # Sanity: Q2 = 6 (trace identity for degree-6)
    log(f"\n  Sanity: Q2 = Tr(L)/N = 6:")
    for N in [4, 10, 50, 100]:
        diff = abs(data[N]['Q2'] - 6.0)
        log(f"    N={N:3d}:  Q2 = {data[N]['Q2']:.14f}  |Q2-6| = {diff:.2e}"
            f"  {'OK' if diff < 1e-8 else 'NONZERO'}")

    # ==================================================================
    # STEP 2: Estimate Q(infinity) via Richardson
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: Q(infinity) via Richardson extrapolation")
    log(f"{'='*70}")

    Q_inf = {}
    for qn in ['Q1', 'Q2', 'Q3', 'Q4']:
        vals = {N: data[N][qn] for N in N_all}
        if qn == 'Q2':
            Q_inf[qn] = 6.0
            log(f"\n  {qn}: Q_inf = 6.000000000000 (trace identity)")
            continue
        Qi, c, p = richardson_3pt(vals, [60, 80, 100])
        Qi2, c2, p2 = richardson_3pt(vals, [40, 50, 100])
        log(f"\n  {qn}:")
        log(f"    3pt (60,80,100): Q_inf = {Qi:.14f}  c = {c:.10f}  p = {p:.4f}")
        log(f"    3pt (40,50,100): Q_inf = {Qi2:.14f}  c = {c2:.10f}  p = {p2:.4f}")
        Q_inf[qn] = Qi
        log(f"    Using Q_inf = {Qi:.14f}")

    # ==================================================================
    # STEP 3: Scaling fits for Q1 and Q3
    # ==================================================================
    all_scaling = {}
    for qn in ['Q1', 'Q3']:
        log(f"\n{'='*70}")
        log(f"SCALING: {qn}")
        log(f"{'='*70}")

        Qinf = Q_inf[qn]
        dQ = [(data[N][qn] - Qinf) for N in N_fit_list]

        log(f"\n  {'N':>4}  {'delta_Q':>20}  {'|delta_Q|':>14}")
        for N, d in zip(N_fit_list, dQ):
            log(f"  {N:>4d}  {d:>+20.14f}  {abs(d):>14.6e}")

        sc = fit_scaling(N_fit_list, dQ)
        all_scaling[qn] = sc

        log(f"\n  {'Fit':>12}  {'p':>10}  {'A':>14}  {'R^2':>14}  {'chi^2':>14}")
        log(f"  {'-'*12}  {'-'*10}  {'-'*14}  {'-'*14}  {'-'*14}")
        for key in ['free_fit', 'p=1', 'p=2', 'p=3', 'p=4', 'log_log']:
            s = sc.get(key, {})
            if 'error' in s or 'p' not in s: continue
            pv = s['p']
            ps = f"{pv:.6f}" if isinstance(pv, float) else str(pv)
            log(f"  {key:>12}  {ps:>10}  {s['A']:>14.6f}  {s['R2']:>14.10f}  {s['chi2']:>14.2e}")

        lp = sc.get('local_exponents', [])
        if lp:
            log(f"\n  Local exponents:")
            for e in lp:
                log(f"    N={e['N1']:3d}->{e['N2']:3d}:  p = {e['p_local']:.6f}")

    # ==================================================================
    # STEP 4: Load FCC results for comparison
    # ==================================================================
    fcc_path = os.path.join(SCRIPT_DIR, 'results', 'dark_energy_log_scaling.json')
    fcc_data = None
    if os.path.exists(fcc_path):
        with open(fcc_path) as f:
            fcc_data = json.load(f)

    # ==================================================================
    # COMPARISON TABLE
    # ==================================================================
    log(f"\n{'='*70}")
    log("COMPARISON: FCC vs CUBIC")
    log(f"{'='*70}")

    log(f"\n  {'':>12}  {'FCC (degree 12, triangular)':>30}  {'Cubic (degree 6, square)':>30}")
    log(f"  {'':>12}  {'-'*30}  {'-'*30}")

    # Q1
    ff1 = all_scaling.get('Q1', {}).get('free_fit', {})
    fcc_q1 = fcc_data['scaling']['Q1']['free_fit'] if fcc_data else {}
    log(f"  {'Q1 sum(w)':>12}  p = {fcc_q1.get('p',0):>8.4f} +/- {fcc_q1.get('p_err',0):.4f}"
        f"  R2={fcc_q1.get('R2',0):.6f}"
        f"     p = {ff1.get('p',0):>8.4f} +/- {ff1.get('p_err',0):.4f}"
        f"  R2={ff1.get('R2',0):.6f}")

    # Q3
    ff3 = all_scaling.get('Q3', {}).get('free_fit', {})
    fcc_q3 = fcc_data['scaling']['Q3']['free_fit'] if fcc_data else {}
    log(f"  {'Q3 sum(lnw)':>12}  p = {fcc_q3.get('p',0):>8.4f} +/- {fcc_q3.get('p_err',0):.4f}"
        f"  R2={fcc_q3.get('R2',0):.6f}"
        f"     p = {ff3.get('p',0):>8.4f} +/- {ff3.get('p_err',0):.4f}"
        f"  R2={ff3.get('R2',0):.6f}")

    # ==================================================================
    # VERDICT
    # ==================================================================
    log(f"\n{'='*70}")
    log("VERDICT")
    log(f"{'='*70}")

    p3_cubic = ff3.get('p', None)
    p3_err = ff3.get('p_err', 0)
    p3_fcc = fcc_q3.get('p', None)

    if p3_cubic is not None:
        log(f"\n  Cubic Q3 = sum(ln omega):  p = {p3_cubic:.6f} +/- {p3_err:.6f}")
        if p3_fcc is not None:
            log(f"  FCC   Q3 = sum(ln omega):  p = {p3_fcc:.6f} +/- {fcc_q3.get('p_err',0):.6f}")

        if abs(p3_cubic - 2) < max(3*p3_err, 0.3):
            log(f"\n  CUBIC ALSO GIVES p ~ 2 for sum(ln omega).")
            if p3_fcc is not None and abs(p3_fcc - 2) < 0.5:
                log(f"  ==> epsilon-squared scaling is UNIVERSAL (geometry-independent).")
                log(f"  Both FCC and cubic lattices produce p=2 for the log-determinant.")
            else:
                log(f"  ==> p=2 holds on cubic but FCC result was p={p3_fcc:.2f} -- mixed.")
        elif abs(p3_cubic - p3_fcc) < max(p3_err + fcc_q3.get('p_err',0), 0.3) if p3_fcc else False:
            log(f"\n  Cubic and FCC give SAME exponent (within errors).")
            log(f"  ==> Scaling exponent is universal.")
        else:
            log(f"\n  Cubic p = {p3_cubic:.4f}, FCC p = {p3_fcc:.4f}" if p3_fcc else
                f"\n  Cubic p = {p3_cubic:.4f}")
            if abs(p3_cubic - 2) > 0.5:
                log(f"  ==> p=2 does NOT hold on cubic.  Scaling is geometry-dependent.")

    p1_cubic = ff1.get('p', None)
    if p1_cubic is not None:
        log(f"\n  Cross-check Q1 = sum(omega):")
        log(f"  Cubic p = {p1_cubic:.6f}   (FCC p = {fcc_q1.get('p',0):.6f})")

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
            'description': 'Log-determinant scaling on periodic simple cubic',
            'lattice': 'simple_cubic',
            'degree': 6,
        },
        'quantities': {str(N): data[N] for N in N_all},
        'Q_infinity': Q_inf,
        'scaling': all_scaling,
        'comparison_with_fcc': {
            'fcc_Q1_p': fcc_q1.get('p') if fcc_data else None,
            'fcc_Q3_p': fcc_q3.get('p') if fcc_data else None,
            'cubic_Q1_p': ff1.get('p'),
            'cubic_Q3_p': ff3.get('p'),
        },
    })

    out = os.path.join(SCRIPT_DIR, 'results', 'cubic_log_scaling.json')
    with open(out, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nSaved: {out}")


if __name__ == '__main__':
    main()
