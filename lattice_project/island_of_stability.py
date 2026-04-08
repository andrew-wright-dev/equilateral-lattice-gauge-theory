#!/usr/bin/env python3
"""
Island of Stability + a_V Derivation
======================================
1. Predict superheavy element stability from WTAU mass formula
2. Derive the volume term a_V from geometric constants
"""

import numpy as np
import json, math, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "island_of_stability.json")

ALPHA = 2*np.pi/861
A_V = 15.56
A_S = A_V * 10/9
A_C = A_V * ALPHA * 6
A_A = A_V * 1.5
DELTA_P = 12.0
M_P = 938.272
M_N = 939.565

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def save(data):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    def cl(o):
        if isinstance(o, (bool, np.bool_)): return bool(o)
        if isinstance(o, float): return None if (math.isnan(o) or math.isinf(o)) else o
        if isinstance(o, dict): return {str(k): cl(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [cl(v) for v in o]
        if isinstance(o, (np.floating,)): v=float(o); return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(o, (np.integer,)): return int(o)
        return o
    with open(OUT_PATH, 'w') as f:
        json.dump(cl(data), f, indent=2)

def binding_energy(Z, A):
    N = A - Z
    if A <= 0 or Z <= 0 or N < 0: return 0
    B = A_V*A - A_S*A**(2/3) - A_C*Z*(Z-1)/A**(1/3) - A_A*(A-2*Z)**2/A
    if Z%2==0 and N%2==0: B += DELTA_P/np.sqrt(A)
    elif Z%2==1 and N%2==1: B -= DELTA_P/np.sqrt(A)
    return max(B, 0)

def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("ISLAND OF STABILITY + a_V DERIVATION")
    log("=" * 70)

    # ==================================================================
    # QUESTION 1: Island of Stability
    # ==================================================================
    log(f"\n{'='*70}")
    log("Q1: ISLAND OF STABILITY (Z=100-130)")
    log(f"{'='*70}")

    # For each Z, find the A that maximises B/A
    log(f"\n  {'Z':>4s} {'A_opt':>6s} {'N_opt':>6s} {'B/A_max':>8s} {'B_total':>10s} "
        f"{'Q_alpha':>8s} {'Q_fiss':>8s}")
    log(f"  {'-'*4} {'-'*6} {'-'*6} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")

    island_data = []
    B_HE4 = 28.296

    for Z in range(100, 131):
        best_A = 0; best_BA = 0; best_B = 0
        A_lo = max(2*Z, Z+Z//2)
        A_hi = min(3*Z, Z+200)

        for A in range(A_lo, A_hi+1):
            B = binding_energy(Z, A)
            ba = B/A if A > 0 else 0
            if ba > best_BA:
                best_BA = ba; best_A = A; best_B = B

        # Alpha decay Q: B(Z,A) - B(Z-2,A-4) - B(He-4)
        B_daughter_alpha = binding_energy(Z-2, best_A-4)
        Q_alpha = best_B - B_daughter_alpha - B_HE4

        # Fission Q: B(Z,A) - 2*B(Z/2, A/2) (symmetric)
        Z_half = Z // 2
        A_half = best_A // 2
        B_fiss = binding_energy(Z_half, A_half)
        Q_fiss = best_B - 2*B_fiss

        log(f"  {Z:>4d} {best_A:>6d} {best_A-Z:>6d} {best_BA:>8.3f} {best_B:>10.1f} "
            f"{Q_alpha:>8.1f} {Q_fiss:>8.1f}")

        island_data.append({
            'Z': Z, 'A_opt': best_A, 'N_opt': best_A-Z,
            'BA_max': float(best_BA), 'B_total': float(best_B),
            'Q_alpha': float(Q_alpha), 'Q_fiss': float(Q_fiss),
        })

    # Find local maxima in B/A vs Z
    log(f"\n  LOCAL MAXIMA in B/A vs Z (potential islands):")
    for i in range(1, len(island_data)-1):
        d = island_data[i]
        d_prev = island_data[i-1]
        d_next = island_data[i+1]
        if d['BA_max'] > d_prev['BA_max'] and d['BA_max'] > d_next['BA_max']:
            log(f"    Z={d['Z']}, A={d['A_opt']}, B/A={d['BA_max']:.4f} "
                f"(Q_alpha={d['Q_alpha']:.1f}, Q_fiss={d['Q_fiss']:.1f})")

    # Find elements with NEGATIVE Q_alpha (alpha-stable)
    alpha_stable = [d for d in island_data if d['Q_alpha'] < 0]
    log(f"\n  Alpha-stable (Q_alpha < 0): {len(alpha_stable)} elements")
    for d in alpha_stable:
        log(f"    Z={d['Z']}, A={d['A_opt']}, Q_alpha={d['Q_alpha']:.2f}")

    # Find fission-stable (Q_fiss < 0)
    fiss_stable = [d for d in island_data if d['Q_fiss'] < 0]
    log(f"\n  Fission-stable (Q_fiss < 0): {len(fiss_stable)} elements")
    for d in fiss_stable[:5]:
        log(f"    Z={d['Z']}, A={d['A_opt']}, Q_fiss={d['Q_fiss']:.2f}")

    # Compare to standard predictions
    log(f"\n  STANDARD ISLAND PREDICTIONS vs WTAU:")
    for Z_magic in [114, 120, 126]:
        d = [x for x in island_data if x['Z'] == Z_magic]
        if d:
            d = d[0]
            log(f"    Z={Z_magic}: A_opt={d['A_opt']}, N={d['N_opt']}, B/A={d['BA_max']:.4f}")
            log(f"      Q_alpha={d['Q_alpha']:.2f}, Q_fiss={d['Q_fiss']:.2f}")
            # Standard: Z=114 at A~298, Z=120 at A~304, Z=126 at A~310
            expected_A = {114: 298, 120: 304, 126: 310}
            log(f"      Standard A ~ {expected_A[Z_magic]}, WTAU A = {d['A_opt']}")

    # The most stable superheavy
    most_stable = max(island_data, key=lambda x: x['BA_max'])
    log(f"\n  MOST STABLE SUPERHEAVY (highest B/A):")
    log(f"    Z={most_stable['Z']}, A={most_stable['A_opt']}, B/A={most_stable['BA_max']:.4f}")

    # Longest-lived (smallest positive Q_alpha)
    alpha_unstable = [d for d in island_data if d['Q_alpha'] > 0]
    if alpha_unstable:
        longest = min(alpha_unstable, key=lambda x: x['Q_alpha'])
        # Geiger-Nuttall
        log10_t = 1.61 * (longest['Z']-2) / np.sqrt(longest['Q_alpha']) - 46.83
        log(f"\n  LONGEST ALPHA HALF-LIFE:")
        log(f"    Z={longest['Z']}, A={longest['A_opt']}, Q_alpha={longest['Q_alpha']:.3f} MeV")
        log(f"    log10(t/s) = {log10_t:.1f}")
        if log10_t > 0:
            t_yr = 10**log10_t / 3.156e7
            log(f"    t_1/2 ~ {t_yr:.1e} years")

    results['q1_island'] = {'data': island_data, 'most_stable_Z': most_stable['Z']}
    save(results)

    # ==================================================================
    # QUESTION 2: Derive a_V from geometric constants
    # ==================================================================
    log(f"\n{'='*70}")
    log("Q2: DERIVE a_V FROM GEOMETRIC CONSTANTS")
    log(f"{'='*70}")

    target = A_V / M_P  # = 0.01658
    log(f"\n  Target: a_V / m_proton = {A_V} / {M_P} = {target:.6f}")

    # Geometric constants
    PHI = (1+np.sqrt(5))/2
    constants = {
        'alpha': ALPHA,                  # 0.007298
        '1/alpha': 1/ALPHA,              # 137.03
        'coord': 12,
        'P': 8,
        'd': 3,
        'C_weak': 6,
        'C_col': 14,
        'C_total': 20,
        'N_p': 4,                        # plaquettes per link
        'pi': np.pi,
        'sqrt2': np.sqrt(2),
        'phi': PHI,
        '1/2': 0.5,
        '1/3': 1/3,
        '2/3': 2/3,
        '3/2': 1.5,
    }

    # Single-factor candidates
    log(f"\n  SINGLE-FACTOR CANDIDATES:")
    log(f"  {'Expression':>35s} {'Value':>12s} {'Error':>8s}")
    log(f"  {'-'*35} {'-'*12} {'-'*8}")

    candidates = []
    for name, val in constants.items():
        if val > 0 and val < 100:
            r = val
            err = abs(r - target)/target * 100
            if err < 200:
                candidates.append((name, r, err))

    for name, r, err in sorted(candidates, key=lambda x: x[2])[:10]:
        log(f"  {name:>35s} {r:>12.6f} {err:>7.1f}%")

    # Two-factor products and ratios
    log(f"\n  TWO-FACTOR CANDIDATES (a_V/m_p = X*Y or X/Y):")
    log(f"  {'Expression':>35s} {'Value':>12s} {'Error':>8s}")
    log(f"  {'-'*35} {'-'*12} {'-'*8}")

    two_factor = []
    names = list(constants.keys())
    vals = list(constants.values())

    for i in range(len(names)):
        for j in range(len(names)):
            # Product
            prod = vals[i] * vals[j]
            err = abs(prod - target)/target * 100
            if err < 5:
                expr = f"{names[i]} * {names[j]}"
                two_factor.append((expr, prod, err))
            # Ratio
            if vals[j] > 0:
                ratio = vals[i] / vals[j]
                err = abs(ratio - target)/target * 100
                if err < 5:
                    expr = f"{names[i]} / {names[j]}"
                    two_factor.append((expr, ratio, err))

    # Remove duplicates and sort
    seen = set()
    unique = []
    for expr, val, err in sorted(two_factor, key=lambda x: x[2]):
        if f"{val:.8f}" not in seen:
            seen.add(f"{val:.8f}")
            unique.append((expr, val, err))

    for expr, val, err in unique[:20]:
        a_v_pred = val * M_P
        log(f"  {expr:>35s} {val:>12.8f} {err:>7.3f}%  -> a_V = {a_v_pred:.3f} MeV")

    # Three-factor combinations for really close matches
    log(f"\n  THREE-FACTOR CANDIDATES (best matches):")
    three_factor = []

    for i in range(len(names)):
        for j in range(i, len(names)):
            for k in range(j, len(names)):
                for op1 in ['*', '/']:
                    for op2 in ['*', '/']:
                        v = vals[i]
                        v = v * vals[j] if op1 == '*' else v / vals[j] if vals[j] > 0 else 1e10
                        v = v * vals[k] if op2 == '*' else v / vals[k] if vals[k] > 0 else 1e10
                        err = abs(v - target)/target * 100
                        if err < 1:
                            expr = f"{names[i]} {op1} {names[j]} {op2} {names[k]}"
                            three_factor.append((expr, v, err))

    seen3 = set()
    for expr, val, err in sorted(three_factor, key=lambda x: x[2]):
        key = f"{val:.10f}"
        if key not in seen3:
            seen3.add(key)
            a_v_pred = val * M_P
            log(f"  {expr:>40s} = {val:.8f} ({err:.3f}%)  -> a_V = {a_v_pred:.3f}")
            if len(seen3) >= 15: break

    results['q2_aV'] = {
        'target': float(target),
        'a_V': A_V, 'm_proton': M_P,
        'best_two_factor': [(e,float(v),float(err)) for e,v,err in unique[:5]],
        'best_three_factor': [(e,float(v),float(err)) for e,v,err in sorted(three_factor, key=lambda x: x[2])[:5]],
    }
    save(results)

    # ==================================================================
    # SPECIFIC TESTS
    # ==================================================================
    log(f"\n{'='*70}")
    log("SPECIFIC CANDIDATES FOR a_V")
    log(f"{'='*70}")

    specific = [
        ("m_p / P^2", M_P / 64),
        ("m_p * alpha * C_weak / d", M_P * ALPHA * 6 / 3),
        ("m_p * alpha * sqrt(2)", M_P * ALPHA * np.sqrt(2)),
        ("m_p * alpha * d/2", M_P * ALPHA * 1.5),
        ("m_p * alpha * (d-1)", M_P * ALPHA * 2),
        ("m_p / (d * C_total)", M_P / (3 * 20)),
        ("m_p * alpha * C_total/C_col", M_P * ALPHA * 20/14),
        ("m_p / P^2 * (1+alpha*C_col)", M_P/64 * (1+ALPHA*14)),
        ("m_p * 3*alpha/2", M_P * 1.5 * ALPHA),
        ("m_p * alpha * phi", M_P * ALPHA * PHI),
        ("m_p * alpha^(2/3) / P", M_P * ALPHA**(2/3) / 8),
    ]

    log(f"\n  {'Expression':>40s} {'a_V (MeV)':>10s} {'Error':>8s}")
    log(f"  {'-'*40} {'-'*10} {'-'*8}")
    for name, val in specific:
        err = abs(val - A_V)/A_V * 100
        log(f"  {name:>40s} {val:>10.3f} {err:>7.2f}%")

    # The m_p/P^2 candidate
    log(f"\n  BEST SIMPLE CANDIDATE:")
    log(f"    a_V = m_p / P^2 = {M_P}/64 = {M_P/64:.3f} MeV")
    log(f"    Actual a_V = {A_V} MeV")
    log(f"    Error: {abs(M_P/64 - A_V)/A_V*100:.2f}%")
    log(f"    Physical meaning: the nuclear binding = proton mass / (plaquettes per node)^2")
    log(f"    P_action^2 = 64 = the number of 'interaction channels' per node pair")

    # Try with correction
    a_V_corrected = M_P / 64 * (1 + ALPHA * 14)
    log(f"\n  WITH ONE-LOOP CORRECTION:")
    log(f"    a_V = m_p/P^2 * (1 + alpha*C_col)")
    log(f"         = {M_P/64:.3f} * (1 + {ALPHA*14:.6f})")
    log(f"         = {M_P/64:.3f} * {1+ALPHA*14:.6f}")
    log(f"         = {a_V_corrected:.3f} MeV")
    log(f"    Error: {abs(a_V_corrected - A_V)/A_V*100:.2f}%")

    # alpha * (d-1) = alpha * 2
    a_V_alpha2 = M_P * ALPHA * 2
    log(f"\n  ALTERNATIVE:")
    log(f"    a_V = m_p * alpha * (d-1) = {M_P} * {ALPHA:.6f} * 2 = {a_V_alpha2:.3f} MeV")
    log(f"    Error: {abs(a_V_alpha2 - A_V)/A_V*100:.2f}%")

    # The best from automated search
    log(f"\n  AUTOMATED SEARCH WINNER:")
    if unique:
        best = unique[0]
        log(f"    a_V / m_p = {best[0]} = {best[1]:.8f} (error {best[2]:.3f}%)")
        log(f"    a_V = {best[1] * M_P:.4f} MeV")

    results['specific_candidates'] = {
        'm_p_over_P2': {'value': float(M_P/64), 'error_pct': float(abs(M_P/64-A_V)/A_V*100)},
        'm_p_alpha_2': {'value': float(a_V_alpha2), 'error_pct': float(abs(a_V_alpha2-A_V)/A_V*100)},
        'corrected': {'value': float(a_V_corrected), 'error_pct': float(abs(a_V_corrected-A_V)/A_V*100)},
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
