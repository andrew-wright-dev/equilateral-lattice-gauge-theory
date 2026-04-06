#!/usr/bin/env python3
"""
WTAU Nuclear Stability: Full Isobaric Analysis
================================================
Complete computation of stable isotopes and half-lives for Z=1..94
using WTAU-derived semi-empirical mass formula coefficients.
"""

import numpy as np
from multiprocessing import Pool
import json, math, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "nuclear_stability_full.json")
N_WORKERS = 12

# WTAU coefficients
ALPHA = 2*np.pi/861
A_V = 15.56
A_S = A_V * 10/9
A_C = A_V * ALPHA * 6
A_A = A_V * 1.5
DELTA_P = 12.0
M_P = 938.272  # MeV
M_N = 939.565
M_E = 0.511
B_HE4 = 28.296  # He-4 binding energy MeV

# Sargent's rule calibration from neutron decay
# neutron: t = 614.6 s, Q = m_n - m_p - m_e = 0.782 MeV
K_SARGENT = 614.6 * 0.782**5  # s * MeV^5

# Geiger-Nuttall constants (log10(t/s) = a*Z/sqrt(Q) + b)
GN_A = 1.61
GN_B = -46.83

# Observed stable isotope counts per element (Z=1 to 83)
OBS_STABLE_COUNT = {
    1:2, 2:2, 3:2, 4:1, 5:2, 6:2, 7:2, 8:3, 9:1, 10:3,
    11:1, 12:3, 13:1, 14:3, 15:1, 16:4, 17:2, 18:3, 19:3, 20:5,
    21:1, 22:5, 23:1, 24:4, 25:1, 26:4, 27:1, 28:5, 29:2, 30:5,
    31:2, 32:4, 33:1, 34:5, 35:2, 36:5, 37:1, 38:4, 39:1, 40:4,
    41:1, 42:6, 43:0, 44:7, 45:1, 46:6, 47:2, 48:6, 49:1, 50:10,
    51:2, 52:6, 53:1, 54:7, 55:1, 56:6, 57:1, 58:4, 59:1, 60:5,
    61:0, 62:5, 63:1, 64:6, 65:1, 66:7, 67:1, 68:6, 69:1, 70:7,
    71:1, 72:5, 73:1, 74:4, 75:1, 76:5, 77:2, 78:5, 79:1, 80:6,
    81:2, 82:4, 83:1,
}

# Selected observed half-lives: (Z, A) -> (t_seconds, mode, Q_obs_MeV)
OBS_HALFLIVES = {
    (6,11): (20.4*60, 'b+', 1.982), (6,14): (5730*3.156e7, 'b-', 0.156),
    (6,15): (2.45, 'b-', 9.772),
    (8,14): (70.6, 'b+', 5.143), (8,15): (122, 'b+', 2.754),
    (8,19): (26.9, 'b-', 4.820), (8,20): (13.5, 'b-', 3.814),
    (20,45): (163*86400, 'b-', 0.257), (20,47): (4.54*86400, 'b-', 1.992),
    (26,55): (2.74*3.156e7, 'EC', 0.231), (26,59): (44.5*86400, 'b-', 1.565),
    (26,60): (2.6e6*3.156e7, 'b-', 0.237),
    (50,121): (27*3600, 'b-', 0.388), (50,126): (2.3e5*3.156e7, 'b-', 0.380),
    (82,210): (22.3*3.156e7, 'b-', 0.064), (82,212): (10.6*3600, 'b-', 0.574),
    (82,214): (26.8*60, 'b-', 1.024),
    (92,235): (7.04e8*3.156e7, 'a', 4.679), (92,238): (4.47e9*3.156e7, 'a', 4.270),
    (94,239): (2.41e4*3.156e7, 'a', 5.244), (94,241): (14.3*3.156e7, 'b-', 0.021),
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


def binding_energy(Z, A):
    """WTAU binding energy in MeV."""
    N = A - Z
    if A <= 0 or Z <= 0 or N < 0: return 0
    B = A_V*A - A_S*A**(2/3) - A_C*Z*(Z-1)/A**(1/3) - A_A*(A-2*Z)**2/A
    if Z%2==0 and N%2==0: B += DELTA_P/np.sqrt(A)
    elif Z%2==1 and N%2==1: B -= DELTA_P/np.sqrt(A)
    return max(B, 0)


def atomic_mass(Z, A):
    """Atomic mass excess in MeV (M = Z*m_p + N*m_n - B)."""
    return Z*M_P + (A-Z)*M_N - binding_energy(Z, A)


def find_stable_isobars(A):
    """For mass number A, find all beta-stable Z values."""
    if A < 1: return []
    Z_min = max(1, int(A/2) - 20)
    Z_max = min(A, int(A/2) + 20)

    masses = {}
    for Z in range(Z_min, Z_max+1):
        N = A - Z
        if N < 0: continue
        masses[Z] = atomic_mass(Z, A)

    stable = []
    for Z in range(Z_min+1, Z_max):
        if Z not in masses: continue
        M = masses[Z]
        M_minus = masses.get(Z-1, float('inf'))
        M_plus = masses.get(Z+1, float('inf'))
        if M < M_minus and M < M_plus:
            stable.append(Z)

    # Edge cases for A=1,2
    if A == 1 and 1 in masses: stable = [1]
    if A == 2 and 1 in masses: stable = [1]

    return stable


def compute_halflife(Z, A, mode='auto'):
    """Estimate half-life for an unstable isotope."""
    M_this = atomic_mass(Z, A)

    # Beta-minus: (Z,A) -> (Z+1,A) + e- + nu
    Q_bm = M_this - atomic_mass(Z+1, A) - M_E
    # Beta-plus/EC: (Z,A) -> (Z-1,A) + e+ + nu
    Q_bp = M_this - atomic_mass(Z-1, A) - M_E

    # Alpha: (Z,A) -> (Z-2,A-4) + He-4
    Q_alpha = None
    if Z >= 4 and A >= 8:
        M_daughter = atomic_mass(Z-2, A-4)
        M_he4 = 2*M_P + 2*M_N - B_HE4
        Q_alpha = M_this - M_daughter - M_he4

    # Determine dominant mode
    t_beta = float('inf')
    t_alpha = float('inf')
    dom_Q = 0
    dom_mode = 'stable'

    if Q_bm > 0:
        t_bm = K_SARGENT / Q_bm**5
        if t_bm < t_beta:
            t_beta = t_bm; dom_Q = Q_bm; dom_mode = 'b-'
    if Q_bp > 0:
        t_bp = K_SARGENT / Q_bp**5
        if t_bp < t_beta:
            t_beta = t_bp; dom_Q = Q_bp; dom_mode = 'b+/EC'

    if Q_alpha is not None and Q_alpha > 0 and Z > 82:
        log10_t = GN_A * (Z-2) / np.sqrt(Q_alpha) + GN_B
        if log10_t < 30:
            t_alpha = 10**log10_t

    if t_alpha < t_beta:
        return t_alpha, 'alpha', Q_alpha if Q_alpha else 0
    elif t_beta < float('inf'):
        return t_beta, dom_mode, dom_Q
    return None, 'stable', 0


def format_time(t_s):
    if t_s is None: return "stable"
    if t_s > 3.156e7 * 1e15: return f"{t_s/3.156e7:.1e} yr"
    if t_s > 3.156e7: return f"{t_s/3.156e7:.2g} yr"
    if t_s > 86400: return f"{t_s/86400:.1f} d"
    if t_s > 3600: return f"{t_s/3600:.1f} hr"
    if t_s > 60: return f"{t_s/60:.1f} min"
    return f"{t_s:.1f} s"


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("WTAU NUCLEAR STABILITY: FULL ISOBARIC ANALYSIS")
    log("=" * 70)
    log(f"  a_V={A_V}, a_S={A_S:.3f}, a_C={A_C:.3f}, a_A={A_A:.3f}")

    # ==================================================================
    # STEP 2: Find all beta-stable isobars for A=1..260
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: ISOBARIC STABILITY (A=1 to 260)")
    log(f"{'='*70}")

    log(f"  Computing stable isobars using {N_WORKERS} workers...")
    t0 = time.time()

    with Pool(N_WORKERS) as pool:
        all_stable = pool.map(find_stable_isobars, range(261))

    log(f"  Done in {time.time()-t0:.1f}s")

    # Build: for each Z, which A values are stable?
    stable_by_Z = {}
    for A in range(261):
        for Z in all_stable[A]:
            if Z not in stable_by_Z: stable_by_Z[Z] = []
            stable_by_Z[Z].append(A)

    # ==================================================================
    # STEP 3: Count stable isotopes per element
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: STABLE ISOTOPE COUNT (Z=1 to 94)")
    log(f"{'='*70}")

    log(f"\n  {'Z':>4s} {'Elem':>4s} {'Pred':>5s} {'Obs':>5s} {'Diff':>5s} {'Pred isotopes'}")
    log(f"  {'-'*4} {'-'*4} {'-'*5} {'-'*5} {'-'*5} {'-'*30}")

    elem_symbols = [
        '','H','He','Li','Be','B','C','N','O','F','Ne',
        'Na','Mg','Al','Si','P','S','Cl','Ar','K','Ca',
        'Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn',
        'Ga','Ge','As','Se','Br','Kr','Rb','Sr','Y','Zr',
        'Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd','In','Sn',
        'Sb','Te','I','Xe','Cs','Ba','La','Ce','Pr','Nd',
        'Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb',
        'Lu','Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg',
        'Tl','Pb','Bi','Po','At','Rn','Fr','Ra','Ac','Th',
        'Pa','U','Np','Pu',
    ]

    stability_data = []
    pred_counts = []
    obs_counts = []

    for Z in range(1, 95):
        pred = sorted(stable_by_Z.get(Z, []))
        n_pred = len(pred)
        n_obs = OBS_STABLE_COUNT.get(Z, 0)
        diff = n_pred - n_obs
        sym = elem_symbols[Z] if Z < len(elem_symbols) else f"Z{Z}"

        pred_str = ','.join(str(a) for a in pred[:8])
        if len(pred) > 8: pred_str += '...'

        log(f"  {Z:>4d} {sym:>4s} {n_pred:>5d} {n_obs:>5d} {diff:>+5d} {pred_str}")

        stability_data.append({
            'Z': Z, 'symbol': sym,
            'n_predicted': n_pred, 'n_observed': n_obs,
            'predicted_A': pred,
        })
        if n_obs > 0:
            pred_counts.append(n_pred)
            obs_counts.append(n_obs)

    # Correlation
    pred_arr = np.array(pred_counts)
    obs_arr = np.array(obs_counts)
    correlation = np.corrcoef(pred_arr, obs_arr)[0, 1]
    mean_abs_error = np.mean(np.abs(pred_arr - obs_arr))

    log(f"\n  Correlation (predicted vs observed): {correlation:.4f}")
    log(f"  Mean absolute error: {mean_abs_error:.2f} isotopes")
    log(f"  Total predicted: {sum(pred_counts)}, Total observed: {sum(obs_counts)}")

    results['step3'] = {
        'stability': stability_data,
        'correlation': float(correlation),
        'mean_abs_error': float(mean_abs_error),
    }
    save(results)

    # ==================================================================
    # STEP 4: Detailed analysis for 10 selected elements
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: DETAILED ANALYSIS (10 ELEMENTS)")
    log(f"{'='*70}")

    selected = [
        (2, 'He', range(3,9)),
        (6, 'C', range(9,17)),
        (8, 'O', range(13,22)),
        (20, 'Ca', range(36,52)),
        (26, 'Fe', range(50,63)),
        (50, 'Sn', range(108,131)),
        (56, 'Ba', range(126,143)),
        (82, 'Pb', range(200,216)),
        (92, 'U', range(228,243)),
        (94, 'Pu', range(236,247)),
    ]

    selected_data = {}
    halflife_results = []

    for Z, sym, A_range in selected:
        pred_stable = set(stable_by_Z.get(Z, []))

        log(f"\n  {sym} (Z={Z}): predicted stable = {sorted(pred_stable & set(A_range))}")

        log(f"  {'A':>4s} {'N':>4s} {'B/A':>7s} {'Stable':>7s} {'Mode':>6s} "
            f"{'Q(MeV)':>8s} {'t_pred':>12s} {'t_obs':>12s}")
        log(f"  {'-'*4} {'-'*4} {'-'*7} {'-'*7} {'-'*6} {'-'*8} {'-'*12} {'-'*12}")

        for A in A_range:
            N = A - Z
            if N < 0: continue
            B = binding_energy(Z, A)
            ba = B/A if A > 0 else 0
            is_stable = A in pred_stable

            if is_stable:
                mode = 'stable'; Q = 0; t_pred = None
            else:
                t_pred, mode, Q = compute_halflife(Z, A)

            # Look up observed
            obs = OBS_HALFLIVES.get((Z, A))
            t_obs_s = obs[0] if obs else None
            t_obs_str = format_time(t_obs_s) if t_obs_s else ("stable" if A in pred_stable else "?")

            t_pred_str = format_time(t_pred)

            log(f"  {A:>4d} {N:>4d} {ba:>7.3f} {'Y' if is_stable else 'n':>7s} "
                f"{mode:>6s} {Q:>8.3f} {t_pred_str:>12s} {t_obs_str:>12s}")

            # Track half-life accuracy
            if t_pred is not None and t_obs_s is not None and t_pred > 0 and t_obs_s > 0:
                log10_ratio = abs(np.log10(t_pred) - np.log10(t_obs_s))
                halflife_results.append({
                    'Z': Z, 'A': A, 'mode': mode,
                    'Q_pred': float(Q),
                    't_pred_s': float(t_pred),
                    't_obs_s': float(t_obs_s),
                    'log10_ratio': float(log10_ratio),
                })

        selected_data[sym] = {'Z': Z, 'predicted_stable': sorted(pred_stable & set(A_range))}

    results['step4'] = selected_data
    save(results)

    # ==================================================================
    # STEP 6: Summary statistics
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 6: SUMMARY STATISTICS")
    log(f"{'='*70}")

    # a) Stable isotope counts
    log(f"\n  a) STABLE ISOTOPE COUNTS:")
    log(f"     Correlation: {correlation:.4f}")
    log(f"     Mean abs error: {mean_abs_error:.2f}")
    log(f"     Total predicted: {sum(pred_counts)} vs observed: {sum(obs_counts)}")

    # b) Half-life predictions
    if halflife_results:
        log10_ratios = [h['log10_ratio'] for h in halflife_results]
        within_1 = sum(1 for r in log10_ratios if r < 1)
        within_2 = sum(1 for r in log10_ratios if r < 2)
        within_3 = sum(1 for r in log10_ratios if r < 3)
        n_total = len(log10_ratios)

        log(f"\n  b) HALF-LIFE PREDICTIONS ({n_total} compared):")
        log(f"     Within 1 order of magnitude: {within_1}/{n_total} ({within_1/n_total*100:.0f}%)")
        log(f"     Within 2 orders: {within_2}/{n_total} ({within_2/n_total*100:.0f}%)")
        log(f"     Within 3 orders: {within_3}/{n_total} ({within_3/n_total*100:.0f}%)")
        log(f"     Mean |log10(pred/obs)|: {np.mean(log10_ratios):.2f}")

        log(f"\n     {'Z':>4s} {'A':>4s} {'Mode':>6s} {'Q':>6s} {'t_pred':>12s} {'t_obs':>12s} {'log10 err':>10s}")
        log(f"     {'-'*4} {'-'*4} {'-'*6} {'-'*6} {'-'*12} {'-'*12} {'-'*10}")
        for h in sorted(halflife_results, key=lambda x: x['log10_ratio']):
            log(f"     {h['Z']:>4d} {h['A']:>4d} {h['mode']:>6s} {h['Q_pred']:>6.3f} "
                f"{format_time(h['t_pred_s']):>12s} {format_time(h['t_obs_s']):>12s} "
                f"{h['log10_ratio']:>10.2f}")

    # c) Odd-even staggering
    log(f"\n  c) ODD-EVEN STAGGERING:")
    even_Z_pred = [pred_counts[i] for i in range(len(obs_counts)) if (i+1)%2==0]
    odd_Z_pred = [pred_counts[i] for i in range(len(obs_counts)) if (i+1)%2==1]
    even_Z_obs = [obs_counts[i] for i in range(len(obs_counts)) if (i+1)%2==0]
    odd_Z_obs = [obs_counts[i] for i in range(len(obs_counts)) if (i+1)%2==1]

    log(f"     Even-Z: avg predicted = {np.mean(even_Z_pred):.2f}, avg observed = {np.mean(even_Z_obs):.2f}")
    log(f"     Odd-Z:  avg predicted = {np.mean(odd_Z_pred):.2f}, avg observed = {np.mean(odd_Z_obs):.2f}")
    log(f"     Even/Odd ratio (pred): {np.mean(even_Z_pred)/np.mean(odd_Z_pred):.2f}")
    log(f"     Even/Odd ratio (obs):  {np.mean(even_Z_obs)/np.mean(odd_Z_obs):.2f}")
    log(f"     Pairing effect reproduces even>odd? {'YES' if np.mean(even_Z_pred) > np.mean(odd_Z_pred) else 'NO'}")

    results['step6'] = {
        'correlation': float(correlation),
        'mean_abs_error': float(mean_abs_error),
        'halflife_within_1oom': within_1 if halflife_results else 0,
        'halflife_total': len(halflife_results),
        'even_Z_avg_pred': float(np.mean(even_Z_pred)),
        'odd_Z_avg_pred': float(np.mean(odd_Z_pred)),
        'even_Z_avg_obs': float(np.mean(even_Z_obs)),
        'odd_Z_avg_obs': float(np.mean(odd_Z_obs)),
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


import time as time
if __name__ == '__main__':
    main()
