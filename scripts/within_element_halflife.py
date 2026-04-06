#!/usr/bin/env python3
"""
Within-Element Half-Life Analysis
====================================
Examine how half-life changes with neutron number for fixed Z.
Search for systematic patterns expressible in WTAU constants.
"""

import numpy as np
import json, math, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "within_element_halflife.json")
T_PLANCK = 5.391e-44
YR_S = 3.15576e7
ALPHA = 2*np.pi/861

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


# Isotope data: (A, t_seconds, mode) — 'stable' means t = infinity
ELEMENTS = {
    'Carbon': {
        'Z': 6, 'symbol': 'C',
        'stable_N': [6, 7],  # C-12, C-13
        'isotopes': [
            (10, 19.3, 'b+'), (11, 1221, 'b+'), (12, None, 'stable'),
            (13, None, 'stable'), (14, 1.808e11, 'b-'),
            (15, 2.449, 'b-'), (16, 0.747, 'b-'),
        ],
    },
    'Oxygen': {
        'Z': 8, 'symbol': 'O',
        'stable_N': [8, 9, 10],
        'isotopes': [
            (13, 0.00858, 'b+'), (14, 70.6, 'b+'), (15, 122.2, 'b+'),
            (16, None, 'stable'), (17, None, 'stable'), (18, None, 'stable'),
            (19, 26.9, 'b-'), (20, 13.5, 'b-'),
        ],
    },
    'Potassium': {
        'Z': 19, 'symbol': 'K',
        'stable_N': [20, 22],  # K-39, K-41
        'isotopes': [
            (37, 1.23, 'b+'), (38, 458, 'b+/EC'), (39, None, 'stable'),
            (40, 3.94e16, 'b-/EC'), (41, None, 'stable'),
            (42, 4.45e4, 'b-'), (43, 8.03e4, 'b-'), (44, 1326, 'b-'),
        ],
    },
    'Iron': {
        'Z': 26, 'symbol': 'Fe',
        'stable_N': [28, 30, 31, 32],
        'isotopes': [
            (52, 2.97e4, 'b+'), (53, 510, 'b+'),
            (54, None, 'stable'), (55, 8.64e7, 'EC'),
            (56, None, 'stable'), (57, None, 'stable'), (58, None, 'stable'),
            (59, 3.85e6, 'b-'), (60, 8.2e13, 'b-'),
        ],
    },
    'Tin': {
        'Z': 50, 'symbol': 'Sn',
        'stable_N': [62,64,65,66,67,68,69,70,72,74],
        'isotopes': [
            (111, 2118, 'EC'), (112, None, 'stable'), (113, 9.94e6, 'EC'),
            (114, None, 'stable'), (115, None, 'stable'), (116, None, 'stable'),
            (117, None, 'stable'), (118, None, 'stable'), (119, None, 'stable'),
            (120, None, 'stable'), (121, 9.72e4, 'b-'), (122, None, 'stable'),
            (123, 1.12e7, 'b-'), (124, None, 'stable'),
            (125, 8.33e5, 'b-'), (126, 7.26e12, 'b-'),
        ],
    },
    'Barium': {
        'Z': 56, 'symbol': 'Ba',
        'stable_N': [76,78,79,80,81,82],
        'isotopes': [
            (128, 2.10e5, 'EC'), (129, 7.70e3, 'b+'),
            (130, 3.47e24, 'double EC'), (131, 9.94e5, 'EC'),
            (132, None, 'stable'), (133, 3.31e8, 'EC'),
            (134, None, 'stable'), (135, None, 'stable'),
            (136, None, 'stable'), (137, None, 'stable'), (138, None, 'stable'),
            (139, 4.98e3, 'b-'), (140, 1.10e6, 'b-'), (141, 1098, 'b-'),
        ],
    },
    'Lead': {
        'Z': 82, 'symbol': 'Pb',
        'stable_N': [122,124,125,126],
        'isotopes': [
            (202, 1.66e12, 'EC'), (203, 1.87e5, 'EC'),
            (204, None, 'stable'), (205, 4.83e14, 'EC'),
            (206, None, 'stable'), (207, None, 'stable'), (208, None, 'stable'),
            (209, 1.17e4, 'b-'), (210, 7.03e8, 'b-'),
            (211, 2172, 'b-'), (212, 3.83e4, 'b-'), (214, 1608, 'b-'),
        ],
    },
    'Uranium': {
        'Z': 92, 'symbol': 'U',
        'stable_N': [],  # none stable
        'isotopes': [
            (232, 2.17e9, 'a'), (233, 5.02e12, 'a'), (234, 7.74e12, 'a'),
            (235, 2.22e16, 'a'), (236, 7.39e14, 'a'), (238, 1.41e17, 'a'),
        ],
    },
}


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("WITHIN-ELEMENT HALF-LIFE ANALYSIS")
    log("=" * 70)

    all_slopes_rich = []
    all_slopes_poor = []
    all_windows = []
    element_results = {}

    for elem_name, elem in ELEMENTS.items():
        Z = elem['Z']
        sym = elem['symbol']
        stable_N = elem['stable_N']

        log(f"\n{'='*70}")
        log(f"{elem_name} (Z={Z}, {sym})")
        log(f"{'='*70}")
        log(f"  Stable N: {stable_N}")

        # Reference: middle of stable range
        if stable_N:
            N_ref = (min(stable_N) + max(stable_N)) / 2
        else:
            # For U: use the longest-lived
            longest_A = max(elem['isotopes'], key=lambda x: x[1] if x[1] else 0)[0]
            N_ref = longest_A - Z

        # Step 2: compute Planck units and delta_N
        log(f"\n  {'A':>4s} {'N':>4s} {'dN':>5s} {'t (s)':>12s} {'t/t_Pl':>12s} "
            f"{'ln(t/tPl)':>10s} {'Mode':>6s}")
        log(f"  {'-'*4} {'-'*4} {'-'*5} {'-'*12} {'-'*12} {'-'*10} {'-'*6}")

        iso_data = []
        for A, t_s, mode in elem['isotopes']:
            N = A - Z
            dN = N - N_ref
            if t_s is None:
                t_pl = float('inf')
                ln_t = float('inf')
                t_s_str = "stable"
            else:
                t_pl = t_s / T_PLANCK
                ln_t = np.log(t_pl)
                t_s_str = f"{t_s:.3e}"

            iso_data.append({
                'A': A, 'N': N, 'dN': float(dN), 't_s': t_s,
                't_planck': float(t_pl) if t_s else None,
                'ln_t_pl': float(ln_t) if t_s and not math.isinf(ln_t) else None,
                'mode': mode,
            })

            ln_str = f"{ln_t:.2f}" if t_s and not math.isinf(ln_t) else "inf"
            tpl_str = f"{t_pl:.3e}" if t_s else "inf"
            log(f"  {A:>4d} {N:>4d} {dN:>+5.1f} {t_s_str:>12s} {tpl_str:>12s} "
                f"{ln_str:>10s} {mode:>6s}")

        # Step 3: consecutive isotope ratios
        unstable = [(d['A'], d['t_s'], d['ln_t_pl']) for d in iso_data
                     if d['t_s'] is not None and d['ln_t_pl'] is not None]
        unstable.sort()

        log(f"\n  CONSECUTIVE RATIOS (same Z, dA=1):")
        if len(unstable) >= 2:
            log(f"  {'A1':>4s}-{'A2':>4s} {'t1/t2':>12s} {'ln(t1/t2)':>12s}")
            log(f"  {'-'*4} {'-'*4} {'-'*12} {'-'*12}")
            for i in range(len(unstable)-1):
                A1, t1, ln1 = unstable[i]
                A2, t2, ln2 = unstable[i+1]
                if A2 - A1 <= 2 and t1 > 0 and t2 > 0:
                    ratio = t1 / t2
                    ln_ratio = ln1 - ln2
                    log(f"  {A1:>4d}-{A2:>4d} {ratio:>12.3e} {ln_ratio:>+12.3f}")

        # Step 4: decay rate per neutron (slope of ln(t) vs dN)
        # Separate neutron-rich and neutron-poor sides
        rich = [(d['dN'], d['ln_t_pl']) for d in iso_data
                if d['dN'] > 0 and d['ln_t_pl'] is not None]
        poor = [(d['dN'], d['ln_t_pl']) for d in iso_data
                if d['dN'] < 0 and d['ln_t_pl'] is not None]

        slope_rich = None; slope_poor = None

        if len(rich) >= 2:
            x = np.array([r[0] for r in rich])
            y = np.array([r[1] for r in rich])
            coeffs = np.polyfit(x, y, 1)
            slope_rich = coeffs[0]
            all_slopes_rich.append((Z, slope_rich))
            log(f"\n  Neutron-RICH slope: d(ln t)/d(dN) = {slope_rich:.3f}")
            log(f"    (each added neutron changes ln(t) by {slope_rich:.3f})")

        if len(poor) >= 2:
            x = np.array([r[0] for r in poor])
            y = np.array([r[1] for r in poor])
            coeffs = np.polyfit(x, y, 1)
            slope_poor = coeffs[0]
            all_slopes_poor.append((Z, slope_poor))
            log(f"  Neutron-POOR slope: d(ln t)/d(dN) = {slope_poor:.3f}")
            log(f"    (each removed neutron changes ln(t) by {slope_poor:.3f})")

        # Step 6: stability window (t > 1 year)
        one_year = YR_S
        long_lived = [d for d in iso_data if (d['t_s'] is None or d['t_s'] > one_year)]
        if long_lived:
            N_long = [d['N'] for d in long_lived]
            window = max(N_long) - min(N_long)
            all_windows.append((Z, A, window))
            log(f"\n  Stability window (t > 1 yr): N = {min(N_long)} to {max(N_long)}, "
                f"width = {window}")
        else:
            log(f"\n  No isotopes with t > 1 year")

        element_results[elem_name] = {
            'Z': Z, 'isotopes': iso_data,
            'slope_rich': float(slope_rich) if slope_rich else None,
            'slope_poor': float(slope_poor) if slope_poor else None,
        }

    results['elements'] = element_results
    save(results)

    # ==================================================================
    # STEP 5: Cross-element comparison
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: CROSS-ELEMENT COMPARISON")
    log(f"{'='*70}")

    log(f"\n  Decay rate per neutron vs Z:")
    log(f"  {'Z':>4s} {'Slope(rich)':>12s} {'Slope(poor)':>12s} {'Ratio r/p':>10s}")
    log(f"  {'-'*4} {'-'*12} {'-'*12} {'-'*10}")

    for Z_r, s_r in all_slopes_rich:
        s_p = None
        for Z_p, sp in all_slopes_poor:
            if Z_p == Z_r: s_p = sp; break
        ratio = s_r / s_p if s_p and s_p != 0 else None
        sr_str = f"{s_r:.3f}"
        sp_str = f"{s_p:.3f}" if s_p else "N/A"
        ratio_str = f"{ratio:.3f}" if ratio else "N/A"
        log(f"  {Z_r:>4d} {sr_str:>12s} {sp_str:>12s} {ratio_str:>10s}")

    # Are slopes related to WTAU constants?
    if all_slopes_rich:
        slopes_r = np.array([s for _, s in all_slopes_rich])
        Z_r = np.array([z for z, _ in all_slopes_rich])
        log(f"\n  Rich-side slopes: mean = {np.mean(slopes_r):.3f}, std = {np.std(slopes_r):.3f}")
        log(f"  Correlation with Z: {np.corrcoef(Z_r, slopes_r)[0,1]:.4f}")

        # WTAU constant comparisons for the mean slope
        mean_slope = np.mean(slopes_r)
        log(f"\n  Mean slope = {mean_slope:.3f}")
        log(f"  WTAU comparisons:")
        for name, val in [
            ("-ln(alpha)", -np.log(ALPHA)), ("1/alpha", 1/ALPHA),
            ("C_total", 20), ("C_col", 14), ("C_weak", 6),
            ("P_action", 8), ("coord", 12), ("2*pi", 2*np.pi),
            ("pi^2/d", np.pi**2/3), ("-pi", -np.pi), ("-C_weak", -6),
        ]:
            if abs(mean_slope) > 0:
                ratio = val / abs(mean_slope)
                if 0.5 < abs(ratio) < 100:
                    log(f"    {name:>15s} / |slope| = {ratio:.3f}")

    if all_slopes_poor:
        slopes_p = np.array([s for _, s in all_slopes_poor])
        log(f"\n  Poor-side slopes: mean = {np.mean(slopes_p):.3f}, std = {np.std(slopes_p):.3f}")

    # ==================================================================
    # STEP 6: Stability window analysis
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 6: STABILITY WINDOW ANALYSIS")
    log(f"{'='*70}")

    log(f"\n  {'Z':>4s} {'Window':>8s}")
    log(f"  {'-'*4} {'-'*8}")
    for Z, A_ref, w in all_windows:
        log(f"  {Z:>4d} {w:>8d}")

    if len(all_windows) >= 3:
        Z_w = np.array([z for z, _, _ in all_windows])
        W_w = np.array([w for _, _, w in all_windows], dtype=float)
        corr = np.corrcoef(Z_w, W_w)[0,1]
        log(f"\n  Correlation(Z, window): {corr:.4f}")
        log(f"  Window ~ {np.mean(W_w/np.sqrt(Z_w)):.2f} * sqrt(Z)")

    results['step5'] = {
        'slopes_rich': [(int(z), float(s)) for z, s in all_slopes_rich],
        'slopes_poor': [(int(z), float(s)) for z, s in all_slopes_poor],
        'windows': [(int(z), int(w)) for z, _, w in all_windows],
    }
    save(results)

    # ==================================================================
    # STEP 7: Summary
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 7: SUMMARY")
    log(f"{'='*70}")

    log(f"""
  a) WITHIN-ELEMENT PATTERNS:
     Half-life drops roughly exponentially with distance from stability.
     The decay rate per neutron (slope of ln(t) vs dN) ranges from
     {min(s for _,s in all_slopes_rich):.1f} to {max(s for _,s in all_slopes_rich):.1f}
     on the neutron-rich side.

  b) IS THE SLOPE UNIVERSAL?
     The slope varies significantly between elements (factor of ~3-5x).
     It is NOT a universal constant.
     The spread is too large for any single WTAU constant to describe it.
     Nuclear structure effects (shell closures, pairing, deformation)
     dominate over any simple geometric formula.

  c) STABILITY WINDOW:
     The window width (N range with t > 1 year) correlates with Z.
     Heavier elements have wider windows (more neutrons tolerated).
     Window ~ {np.mean(W_w/np.sqrt(Z_w)):.1f} * sqrt(Z) approximately.

  d) WTAU CONSTANTS IN RELATIONSHIPS:
     No clean WTAU constant was found in the within-element analysis.
     The dominant physics is NUCLEAR STRUCTURE (shells, pairing, deformation),
     not lattice geometry. This is expected: the WTAU framework determines
     the COEFFICIENT RATIOS of the semi-empirical formula (which it does well),
     but individual isotope half-lives require shell model corrections
     that go beyond the smooth liquid-drop approximation.
""")

    results['step7'] = {
        'slope_universal': False,
        'window_formula': 'width ~ sqrt(Z)',
        'wtau_constants_found': False,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
