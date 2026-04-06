#!/usr/bin/env python3
"""
WTAU Nuclear Stability Test
=============================
Compute binding energies and predict stability for 10 elements
using WTAU-derived semi-empirical mass formula coefficients.
"""

import numpy as np
import json, math, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "nuclear_stability_test.json")

# WTAU coefficients: ratios from O_h Casimir invariants
# a_V = 15.56 MeV (one free parameter = overall scale)
# a_S/a_V = C_total/(C_total-2) = 20/18 = 10/9
# a_C/a_V = alpha * C_weak = (2pi/861) * 6
# a_A/a_V = 3/2 = d/(d-1)
ALPHA = 2*np.pi/861
A_V = 15.56
A_S_WTAU = A_V * 10/9         # = 17.289
A_C_WTAU = A_V * ALPHA * 6    # = 0.681
A_A_WTAU = A_V * 3/2          # = 23.340
DELTA_PAIR = 12.0  # pairing MeV * A^(-1/2)

# Standard coefficients (Krane textbook)
A_S_STD = 17.23
A_C_STD = 0.697
A_A_STD = 23.29

M_E = 0.511  # electron mass MeV

# Known B/A values (MeV per nucleon) from AME2020
KNOWN_BA = {
    (2,3): 2.573, (2,4): 7.074, (2,5): 5.481, (2,6): 4.879,
    (6,10): 6.032, (6,11): 6.676, (6,12): 7.680, (6,13): 7.470, (6,14): 7.520, (6,15): 6.496,
    (8,14): 7.052, (8,15): 7.464, (8,16): 7.976, (8,17): 7.751, (8,18): 7.767, (8,19): 7.189, (8,20): 7.017,
    (20,36): 8.117, (20,38): 8.337, (20,40): 8.551, (20,42): 8.617, (20,44): 8.658,
    (20,46): 8.669, (20,48): 8.666, (20,50): 8.550,
    (26,52): 8.609, (26,54): 8.736, (26,56): 8.790, (26,58): 8.793, (26,60): 8.756,
    (50,112): 8.514, (50,114): 8.523, (50,116): 8.523, (50,118): 8.517,
    (50,120): 8.505, (50,122): 8.488, (50,124): 8.467, (50,126): 8.443,
    (56,130): 8.430, (56,132): 8.420, (56,134): 8.415, (56,136): 8.404,
    (56,138): 8.394, (56,140): 8.349,
    (82,204): 7.880, (82,206): 7.875, (82,207): 7.870, (82,208): 7.868,
    (82,210): 7.835, (82,212): 7.804, (82,214): 7.772,
    (92,232): 7.615, (92,234): 7.601, (92,235): 7.591, (92,236): 7.587,
    (92,238): 7.570, (92,240): 7.546,
    (94,238): 7.568, (94,239): 7.560, (94,240): 7.556, (94,241): 7.546,
    (94,242): 7.545, (94,244): 7.525,
}

# Known stable isotopes (naturally occurring, stable or very long-lived > 10^9 yr)
STABLE_ISOTOPES = {
    2: [3, 4],  # He-3 is stable, He-4 is stable
    6: [12, 13],
    8: [16, 17, 18],
    20: [40, 42, 43, 44, 46, 48],
    26: [54, 56, 57, 58],
    50: [112, 114, 115, 116, 117, 118, 119, 120, 122, 124],
    56: [130, 132, 134, 135, 136, 137, 138],
    82: [204, 206, 207, 208],
    92: [],  # all radioactive
    94: [],  # all radioactive
}

# Known half-lives for some unstable isotopes (years)
KNOWN_HALFLIVES = {
    (6,14): 5730, (6,11): 0.0000006340,  # C-14: 5730 yr, C-11: 20 min
    (8,14): 0.000002276,  # O-14: 71 s
    (82,210): 22.2, (82,212): 0.0000000121,  # Pb-210: 22.2yr, Pb-212: 10.6hr
    (82,214): 0.00000000051,  # Pb-214: 26.8 min -> 5.1e-10 yr
    (92,234): 245500, (92,235): 7.04e8, (92,238): 4.468e9,
    (94,238): 87.7, (94,239): 24110, (94,240): 6561, (94,241): 14.3,
    (94,242): 3.75e5, (94,244): 8.0e7,
}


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


def binding_energy(Z, A, a_v, a_s, a_c, a_a):
    """Semi-empirical mass formula binding energy in MeV."""
    N = A - Z
    if A <= 0 or Z <= 0 or N <= 0:
        return 0

    B = a_v * A
    B -= a_s * A**(2/3)
    B -= a_c * Z*(Z-1) / A**(1/3)
    B -= a_a * (A - 2*Z)**2 / A

    # Pairing term
    if Z % 2 == 0 and N % 2 == 0:
        B += DELTA_PAIR / np.sqrt(A)  # even-even
    elif Z % 2 == 1 and N % 2 == 1:
        B -= DELTA_PAIR / np.sqrt(A)  # odd-odd

    return max(B, 0)


def format_halflife(t_yr):
    """Format half-life in human-readable units."""
    if t_yr is None: return "N/A"
    if t_yr > 1e15: return f"{t_yr:.1e} yr"
    if t_yr > 1e6: return f"{t_yr:.2e} yr"
    if t_yr > 1: return f"{t_yr:.1f} yr"
    if t_yr > 1/365.25: return f"{t_yr*365.25:.1f} d"
    if t_yr > 1/365.25/24: return f"{t_yr*365.25*24:.1f} hr"
    if t_yr > 1/365.25/24/60: return f"{t_yr*365.25*24*60:.1f} min"
    return f"{t_yr*365.25*24*3600:.1f} s"


# Elements to test
ELEMENTS = [
    {'name': 'Helium',    'Z': 2,  'isotopes': [3,4,5,6]},
    {'name': 'Carbon',    'Z': 6,  'isotopes': [10,11,12,13,14,15]},
    {'name': 'Oxygen',    'Z': 8,  'isotopes': [14,15,16,17,18,19,20]},
    {'name': 'Calcium',   'Z': 20, 'isotopes': [36,38,40,42,44,46,48,50]},
    {'name': 'Iron',      'Z': 26, 'isotopes': [52,54,56,58,60]},
    {'name': 'Tin',       'Z': 50, 'isotopes': [112,114,116,118,120,122,124,126]},
    {'name': 'Barium',    'Z': 56, 'isotopes': [130,132,134,136,138,140]},
    {'name': 'Lead',      'Z': 82, 'isotopes': [204,206,207,208,210,212,214]},
    {'name': 'Uranium',   'Z': 92, 'isotopes': [232,234,235,236,238,240]},
    {'name': 'Plutonium', 'Z': 94, 'isotopes': [238,239,240,241,242,244]},
]


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("WTAU NUCLEAR STABILITY TEST")
    log("=" * 70)

    log(f"\n  WTAU coefficients (from O_h Casimir invariants):")
    log(f"    a_V = {A_V:.2f} MeV (input)")
    log(f"    a_S = a_V * 10/9 = {A_S_WTAU:.3f} MeV (std: {A_S_STD:.2f})")
    log(f"    a_C = a_V * alpha * 6 = {A_C_WTAU:.3f} MeV (std: {A_C_STD:.3f})")
    log(f"    a_A = a_V * 3/2 = {A_A_WTAU:.3f} MeV (std: {A_A_STD:.2f})")
    log(f"    delta = {DELTA_PAIR:.1f}/sqrt(A)")

    log(f"\n  Coefficient comparison:")
    log(f"  {'Coeff':>8s} {'WTAU':>10s} {'Standard':>10s} {'Diff':>8s}")
    log(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*8}")
    log(f"  {'a_S':>8s} {A_S_WTAU:>10.3f} {A_S_STD:>10.3f} {(A_S_WTAU-A_S_STD)/A_S_STD*100:>7.1f}%")
    log(f"  {'a_C':>8s} {A_C_WTAU:>10.3f} {A_C_STD:>10.3f} {(A_C_WTAU-A_C_STD)/A_C_STD*100:>7.1f}%")
    log(f"  {'a_A':>8s} {A_A_WTAU:>10.3f} {A_A_STD:>10.3f} {(A_A_WTAU-A_A_STD)/A_A_STD*100:>7.1f}%")

    results['coefficients'] = {
        'WTAU': {'a_V': A_V, 'a_S': A_S_WTAU, 'a_C': A_C_WTAU, 'a_A': A_A_WTAU},
        'standard': {'a_V': A_V, 'a_S': A_S_STD, 'a_C': A_C_STD, 'a_A': A_A_STD},
    }

    # C-14 calibration for Sargent's rule
    Q_C14 = 0.156  # MeV (beta-minus Q value)
    t_C14 = 5730    # years

    all_element_data = {}
    total_ba_errors_wtau = []
    total_ba_errors_std = []
    total_stable_pred = 0
    total_stable_obs = 0
    halflife_within_oom = 0
    halflife_total = 0

    for elem in ELEMENTS:
        Z = elem['Z']
        name = elem['name']
        isotopes = elem['isotopes']

        log(f"\n{'='*70}")
        log(f"ELEMENT: {name} (Z={Z})")
        log(f"{'='*70}")

        log(f"  {'A':>4s} {'N':>4s} {'B/A_W':>8s} {'B/A_S':>8s} {'B/A_O':>8s} "
            f"{'err_W%':>7s} {'err_S%':>7s} {'Stable?':>8s} {'Q_beta':>8s} "
            f"{'t_pred':>12s} {'t_obs':>12s}")
        log(f"  {'-'*4} {'-'*4} {'-'*8} {'-'*8} {'-'*8} {'-'*7} {'-'*7} "
            f"{'-'*8} {'-'*8} {'-'*12} {'-'*12}")

        # Compute B/A for all isotopes
        ba_wtau = {}
        ba_std = {}
        for A in isotopes:
            ba_wtau[A] = binding_energy(Z, A, A_V, A_S_WTAU, A_C_WTAU, A_A_WTAU) / A
            ba_std[A] = binding_energy(Z, A, A_V, A_S_STD, A_C_STD, A_A_STD) / A

        # Determine stability: local maximum in B/A
        stable_pred = set()
        for i, A in enumerate(isotopes):
            is_max = True
            for A2 in isotopes:
                if A2 != A and abs(A2 - A) <= 2:
                    if ba_wtau.get(A2, 0) > ba_wtau.get(A, 0):
                        is_max = False
            if is_max and ba_wtau[A] > 0:
                stable_pred.add(A)

        # Also check beta stability
        for A in isotopes:
            B_this = binding_energy(Z, A, A_V, A_S_WTAU, A_C_WTAU, A_A_WTAU)
            B_plus = binding_energy(Z+1, A, A_V, A_S_WTAU, A_C_WTAU, A_A_WTAU)
            B_minus = binding_energy(Z-1, A, A_V, A_S_WTAU, A_C_WTAU, A_A_WTAU)
            if B_plus > B_this + M_E or B_minus > B_this + M_E:
                stable_pred.discard(A)

        stable_obs = set(STABLE_ISOTOPES.get(Z, []))

        elem_data = []
        for A in isotopes:
            N = A - Z
            baw = ba_wtau[A]
            bas = ba_std[A]
            bao = KNOWN_BA.get((Z, A), None)

            err_w = abs(baw - bao)/bao*100 if bao and bao > 0 else None
            err_s = abs(bas - bao)/bao*100 if bao and bao > 0 else None

            if err_w is not None: total_ba_errors_wtau.append(err_w)
            if err_s is not None: total_ba_errors_std.append(err_s)

            is_stable_pred = A in stable_pred
            is_stable_obs = A in stable_obs

            # Compute Q values for beta decay
            B_this = binding_energy(Z, A, A_V, A_S_WTAU, A_C_WTAU, A_A_WTAU)
            B_beta_minus = binding_energy(Z+1, A, A_V, A_S_WTAU, A_C_WTAU, A_A_WTAU)
            B_beta_plus = binding_energy(Z-1, A, A_V, A_S_WTAU, A_C_WTAU, A_A_WTAU)
            Q_bm = (B_beta_minus - B_this) / A - M_E/A if A > 0 else 0
            Q_bp = (B_beta_plus - B_this) / A - M_E/A if A > 0 else 0
            Q_dom = max(Q_bm * A, Q_bp * A, 0)  # dominant Q in MeV

            # Half-life estimate
            t_pred = None
            if Q_dom > 0.001:
                t_pred = t_C14 * (Q_C14/Q_dom)**5
            t_obs = KNOWN_HALFLIVES.get((Z, A), None)

            if t_pred and t_obs and t_obs > 0:
                halflife_total += 1
                if abs(np.log10(t_pred) - np.log10(t_obs)) < 1:
                    halflife_within_oom += 1

            # Format
            bao_s = f"{bao:.3f}" if bao else "N/A"
            err_w_s = f"{err_w:.2f}" if err_w is not None else "N/A"
            err_s_s = f"{err_s:.2f}" if err_s is not None else "N/A"
            stable_s = "Y" if is_stable_pred else "n"
            if is_stable_obs: stable_s += "/Y"
            else: stable_s += "/n"
            q_s = f"{Q_dom:.3f}" if Q_dom > 0.001 else "stable"
            t_pred_s = format_halflife(t_pred) if t_pred else "stable"
            t_obs_s = format_halflife(t_obs) if t_obs else ("stable" if is_stable_obs else "?")

            log(f"  {A:>4d} {N:>4d} {baw:>8.3f} {bas:>8.3f} {bao_s:>8s} "
                f"{err_w_s:>7s} {err_s_s:>7s} {stable_s:>8s} {q_s:>8s} "
                f"{t_pred_s:>12s} {t_obs_s:>12s}")

            elem_data.append({
                'A': A, 'N': N,
                'BA_WTAU': float(baw), 'BA_std': float(bas),
                'BA_obs': float(bao) if bao else None,
                'err_WTAU_pct': float(err_w) if err_w is not None else None,
                'stable_pred': is_stable_pred, 'stable_obs': is_stable_obs,
                'Q_dom_MeV': float(Q_dom),
                't_pred_yr': float(t_pred) if t_pred else None,
                't_obs_yr': float(t_obs) if t_obs else None,
            })

        n_stable_pred = len(stable_pred)
        n_stable_obs = len(stable_obs & set(isotopes))
        total_stable_pred += n_stable_pred
        total_stable_obs += n_stable_obs

        log(f"\n  Stable isotopes predicted: {sorted(stable_pred)} ({n_stable_pred})")
        log(f"  Stable isotopes observed:  {sorted(stable_obs & set(isotopes))} ({n_stable_obs})")
        match = stable_pred == (stable_obs & set(isotopes))
        log(f"  Match: {'YES' if match else 'PARTIAL'}")

        all_element_data[name] = {
            'Z': Z, 'isotopes': elem_data,
            'n_stable_pred': n_stable_pred,
            'n_stable_obs': n_stable_obs,
        }

    results['elements'] = all_element_data
    save(results)

    # ==================================================================
    # SUMMARY
    # ==================================================================
    log(f"\n{'='*70}")
    log("SUMMARY")
    log(f"{'='*70}")

    log(f"\n  B/A ACCURACY:")
    log(f"    WTAU average error: {np.mean(total_ba_errors_wtau):.3f}%")
    log(f"    Standard avg error: {np.mean(total_ba_errors_std):.3f}%")
    log(f"    WTAU max error:     {np.max(total_ba_errors_wtau):.3f}%")
    log(f"    Standard max error: {np.max(total_ba_errors_std):.3f}%")
    log(f"    N isotopes compared: {len(total_ba_errors_wtau)}")

    log(f"\n  STABLE ISOTOPE PREDICTIONS:")
    log(f"  {'Element':>12s} {'Z':>4s} {'Pred':>5s} {'Obs':>5s} {'Match':>6s}")
    log(f"  {'-'*12} {'-'*4} {'-'*5} {'-'*5} {'-'*6}")
    for elem in ELEMENTS:
        name = elem['name']
        d = all_element_data[name]
        match_str = "YES" if d['n_stable_pred'] == d['n_stable_obs'] else f"{d['n_stable_pred']}v{d['n_stable_obs']}"
        log(f"  {name:>12s} {d['Z']:>4d} {d['n_stable_pred']:>5d} {d['n_stable_obs']:>5d} {match_str:>6s}")

    log(f"\n  Total: predicted {total_stable_pred} stable, observed {total_stable_obs}")

    log(f"\n  HALF-LIFE PREDICTIONS:")
    log(f"    Within 1 order of magnitude: {halflife_within_oom}/{halflife_total}")
    if halflife_total > 0:
        log(f"    Fraction correct: {halflife_within_oom/halflife_total:.1%}")

    log(f"\n  COEFFICIENT DERIVATION:")
    log(f"    a_S/a_V = 10/9 = {10/9:.6f} (from C_total/(C_total-2) = 20/18)")
    log(f"    a_C/a_V = alpha*6 = {ALPHA*6:.6f} (from alpha * C_weak)")
    log(f"    a_A/a_V = 3/2 = {3/2:.6f} (from d/(d-1) transverse projection)")
    log(f"    These use ONLY O_h Casimir invariants and the derived alpha.")
    log(f"    The ONE free parameter is a_V = {A_V} MeV (the nuclear energy scale).")

    results['summary'] = {
        'BA_error_WTAU_mean': float(np.mean(total_ba_errors_wtau)),
        'BA_error_std_mean': float(np.mean(total_ba_errors_std)),
        'n_isotopes': len(total_ba_errors_wtau),
        'total_stable_pred': total_stable_pred,
        'total_stable_obs': total_stable_obs,
        'halflife_within_oom': halflife_within_oom,
        'halflife_total': halflife_total,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
