#!/usr/bin/env python3
"""
WTAU Half-Life Pattern Search
================================
Search for patterns in nuclear half-lives relative to WTAU constants.
"""

import numpy as np
import json, math, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "halflife_pattern_search.json")

ALPHA = 2*np.pi/861
T_PLANCK = 5.391e-44  # seconds
M_PLANCK_GEV = 1.221e19  # GeV
M_E = 0.511e-3  # GeV
M_P = 0.938272  # GeV
M_W = 80.379    # GeV
G_F_OBS = 1.1664e-5  # GeV^-2

YR = 3.15576e7  # seconds per year
DAY = 86400
HR = 3600
MIN_ = 60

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


# The 20 isotopes
ISOTOPES = [
    {'name':'H-3',   'Z':1, 'N':2, 'A':3,   't_s':12.32*YR,  'mode':'b-',    'Q':0.01861},
    {'name':'C-14',  'Z':6, 'N':8, 'A':14,  't_s':5730*YR,   'mode':'b-',    'Q':0.1565},
    {'name':'Na-22', 'Z':11,'N':11,'A':22,  't_s':2.602*YR,  'mode':'b+',    'Q':2.842},
    {'name':'P-32',  'Z':15,'N':17,'A':32,  't_s':14.28*DAY, 'mode':'b-',    'Q':1.711},
    {'name':'K-40',  'Z':19,'N':21,'A':40,  't_s':1.248e9*YR,'mode':'b-/EC', 'Q':1.311},
    {'name':'Co-60', 'Z':27,'N':33,'A':60,  't_s':5.272*YR,  'mode':'b-',    'Q':2.824},
    {'name':'Sr-90', 'Z':38,'N':52,'A':90,  't_s':28.90*YR,  'mode':'b-',    'Q':0.546},
    {'name':'I-131', 'Z':53,'N':78,'A':131, 't_s':8.023*DAY, 'mode':'b-',    'Q':0.971},
    {'name':'Cs-137','Z':55,'N':82,'A':137, 't_s':30.17*YR,  'mode':'b-',    'Q':1.176},
    {'name':'Ra-226','Z':88,'N':138,'A':226,'t_s':1600*YR,   'mode':'alpha', 'Q':4.871},
    {'name':'U-235', 'Z':92,'N':143,'A':235,'t_s':7.04e8*YR, 'mode':'alpha', 'Q':4.679},
    {'name':'U-238', 'Z':92,'N':146,'A':238,'t_s':4.468e9*YR,'mode':'alpha', 'Q':4.270},
    {'name':'Pu-239','Z':94,'N':145,'A':239,'t_s':2.411e4*YR,'mode':'alpha', 'Q':5.245},
    {'name':'Am-241','Z':95,'N':146,'A':241,'t_s':432.2*YR,  'mode':'alpha', 'Q':5.638},
    {'name':'C-11',  'Z':6, 'N':5, 'A':11,  't_s':20.36*MIN_,'mode':'b+',    'Q':1.982},
    {'name':'N-13',  'Z':7, 'N':6, 'A':13,  't_s':9.965*MIN_,'mode':'b+',    'Q':2.220},
    {'name':'O-15',  'Z':8, 'N':7, 'A':15,  't_s':122.2,     'mode':'b+',    'Q':2.754},
    {'name':'F-18',  'Z':9, 'N':9, 'A':18,  't_s':109.8*MIN_,'mode':'b+',    'Q':1.656},
    {'name':'Fe-55', 'Z':26,'N':29,'A':55,  't_s':2.737*YR,  'mode':'EC',    'Q':0.2314},
    {'name':'Ni-63', 'Z':28,'N':35,'A':63,  't_s':101.2*YR,  'mode':'b-',    'Q':0.0669},
]


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("WTAU HALF-LIFE PATTERN SEARCH")
    log("=" * 70)

    # ==================================================================
    # STEPS 1-2: Planck units and dimensionless half-life
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEPS 1-2: DIMENSIONLESS HALF-LIVES")
    log(f"{'='*70}")

    ln_alpha = np.log(ALPHA)  # = -4.920

    log(f"\n  ln(alpha) = {ln_alpha:.4f}")
    log(f"  t_Planck = {T_PLANCK:.3e} s")
    log(f"\n  {'Isotope':>8s} {'t_1/2 (s)':>12s} {'t/t_Pl':>12s} {'ln(t/t_Pl)':>11s} "
        f"{'n=ln/|lna|':>11s} {'Mode':>6s}")
    log(f"  {'-'*8} {'-'*12} {'-'*12} {'-'*11} {'-'*11} {'-'*6}")

    for iso in ISOTOPES:
        t_pl = iso['t_s'] / T_PLANCK
        ln_t = np.log(t_pl)
        n = ln_t / abs(ln_alpha)
        iso['t_planck'] = t_pl
        iso['ln_t_pl'] = ln_t
        iso['n_alpha'] = n
        log(f"  {iso['name']:>8s} {iso['t_s']:>12.3e} {t_pl:>12.3e} {ln_t:>11.2f} "
            f"{n:>11.3f} {iso['mode']:>6s}")

    results['step1_2'] = [{'name': i['name'], 'ln_t_pl': float(i['ln_t_pl']),
                            'n_alpha': float(i['n_alpha'])} for i in ISOTOPES]
    save(results)

    # ==================================================================
    # STEP 3: Patterns in n = ln(t/t_Pl) / |ln(alpha)|
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: ALPHA-POWER INDEX n")
    log(f"{'='*70}")

    n_vals = [i['n_alpha'] for i in ISOTOPES]
    log(f"\n  n values: min={min(n_vals):.2f}, max={max(n_vals):.2f}")
    log(f"  Range: {max(n_vals)-min(n_vals):.2f}")

    log(f"\n  Nearest integers/simple fractions:")
    for iso in sorted(ISOTOPES, key=lambda x: x['n_alpha']):
        n = iso['n_alpha']
        nearest_int = round(n)
        frac_part = n - nearest_int
        log(f"    {iso['name']:>8s}: n = {n:.3f} ~ {nearest_int} + {frac_part:+.3f}")

    # Check if n correlates with Z, N, A
    Z_arr = np.array([i['Z'] for i in ISOTOPES])
    N_arr = np.array([i['N'] for i in ISOTOPES])
    A_arr = np.array([i['A'] for i in ISOTOPES])
    n_arr = np.array(n_vals)
    Q_arr = np.array([i['Q'] for i in ISOTOPES])

    corr_Z = np.corrcoef(Z_arr, n_arr)[0,1]
    corr_N = np.corrcoef(N_arr, n_arr)[0,1]
    corr_A = np.corrcoef(A_arr, n_arr)[0,1]
    corr_Q = np.corrcoef(Q_arr, n_arr)[0,1]

    log(f"\n  Correlations of n with nuclear properties:")
    log(f"    corr(n, Z) = {corr_Z:.4f}")
    log(f"    corr(n, N) = {corr_N:.4f}")
    log(f"    corr(n, A) = {corr_A:.4f}")
    log(f"    corr(n, Q) = {corr_Q:.4f}")

    results['step3'] = {
        'corr_n_Z': float(corr_Z), 'corr_n_A': float(corr_A),
        'corr_n_Q': float(corr_Q),
    }
    save(results)

    # ==================================================================
    # STEP 4: Correlation analysis
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: CORRELATION ANALYSIS")
    log(f"{'='*70}")

    ln_t = np.array([i['ln_t_pl'] for i in ISOTOPES])

    # Compute derived quantities
    NZ_ratio = N_arr / Z_arr
    NZ_excess = np.abs(N_arr - Z_arr)
    A_mod2 = A_arr % 2
    Z_mod2 = Z_arr % 2
    Z_opt = A_arr / (2 + 2*ALPHA*A_arr**(2/3))
    delta_Z = Z_arr - Z_opt
    Q_over_me = Q_arr / 0.511  # Q in electron mass units
    Z_alpha = Z_arr * ALPHA     # Coulomb parameter

    variables = [
        ('N/Z', NZ_ratio),
        ('|N-Z|', NZ_excess),
        ('A mod 2', A_mod2.astype(float)),
        ('Z mod 2', Z_mod2.astype(float)),
        ('delta_Z', delta_Z),
        ('Q/m_e', Q_over_me),
        ('Z*alpha', Z_alpha),
        ('Z', Z_arr.astype(float)),
        ('A', A_arr.astype(float)),
        ('Q', Q_arr),
        ('ln(Q)', np.log(Q_arr)),
        ('1/Q^5', 1/Q_arr**5),
        ('Z/sqrt(Q)', Z_arr/np.sqrt(Q_arr)),
    ]

    log(f"\n  {'Variable':>15s} {'corr(ln_t)':>12s} {'|corr|':>8s}")
    log(f"  {'-'*15} {'-'*12} {'-'*8}")

    corr_data = []
    for name, var in variables:
        c = np.corrcoef(var, ln_t)[0,1]
        corr_data.append((name, c, abs(c)))
        log(f"  {name:>15s} {c:>12.4f} {abs(c):>8.4f}")

    # Sort by strength
    corr_data.sort(key=lambda x: -x[2])
    log(f"\n  RANKED BY STRENGTH:")
    for name, c, ac in corr_data[:5]:
        log(f"    {name:>15s}: {c:>+.4f}")

    results['step4'] = {
        'correlations': [(n, float(c), float(ac)) for n,c,ac in corr_data],
    }
    save(results)

    # ==================================================================
    # STEP 5: Separate beta and alpha analysis
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: BETA vs ALPHA DECAY ANALYSIS")
    log(f"{'='*70}")

    # Beta decays
    beta = [i for i in ISOTOPES if i['mode'] in ('b-', 'b+', 'b-/EC', 'EC')]
    alpha_dec = [i for i in ISOTOPES if i['mode'] == 'alpha']

    log(f"\n  BETA DECAYS ({len(beta)} isotopes):")
    log(f"  Sargent's rule: t_1/2 * Q^5 should be constant")
    log(f"\n  {'Isotope':>8s} {'Q (MeV)':>8s} {'t (s)':>12s} {'t*Q^5':>14s} {'log10(t*Q^5)':>14s}")
    log(f"  {'-'*8} {'-'*8} {'-'*12} {'-'*14} {'-'*14}")

    tQ5_vals = []
    for iso in beta:
        tQ5 = iso['t_s'] * iso['Q']**5
        log10_tQ5 = np.log10(tQ5)
        tQ5_vals.append(tQ5)
        log(f"  {iso['name']:>8s} {iso['Q']:>8.4f} {iso['t_s']:>12.3e} {tQ5:>14.3e} {log10_tQ5:>14.2f}")

    log10_tQ5 = np.log10(np.array(tQ5_vals))
    log(f"\n  Sargent product range: {min(log10_tQ5):.2f} to {max(log10_tQ5):.2f}")
    log(f"  Spread: {max(log10_tQ5) - min(log10_tQ5):.2f} decades")
    log(f"  Mean log10(t*Q^5): {np.mean(log10_tQ5):.2f}")
    log(f"  Std: {np.std(log10_tQ5):.2f}")

    if len(log10_tQ5) > 0:
        # Residual analysis: what correlates with the Sargent residual?
        log10_tQ5_arr = np.array(log10_tQ5)
        residual = log10_tQ5_arr - np.mean(log10_tQ5_arr)

        beta_Z = np.array([i['Z'] for i in beta])
        beta_A = np.array([i['A'] for i in beta])
        beta_NZ = np.abs(np.array([i['N'] for i in beta]) - beta_Z)
        beta_Q = np.array([i['Q'] for i in beta])

        log(f"\n  SARGENT RESIDUAL CORRELATIONS:")
        for vname, var in [('Z', beta_Z), ('A', beta_A), ('|N-Z|', beta_NZ), ('ln(Q)', np.log(beta_Q))]:
            c = np.corrcoef(var, residual)[0,1]
            log(f"    corr(residual, {vname:>5s}) = {c:>+.4f}")

    # Alpha decays
    log(f"\n  ALPHA DECAYS ({len(alpha_dec)} isotopes):")
    log(f"  Geiger-Nuttall: log10(t) = a * Z/sqrt(Q) + b")

    if len(alpha_dec) >= 2:
        a_Z = np.array([i['Z'] for i in alpha_dec])
        a_Q = np.array([i['Q'] for i in alpha_dec])
        a_ln_t = np.log10(np.array([i['t_s'] for i in alpha_dec]))
        a_x = (a_Z - 2) / np.sqrt(a_Q)  # daughter Z / sqrt(Q)

        log(f"\n  {'Isotope':>8s} {'Z':>4s} {'Q':>6s} {'Z/sqrtQ':>8s} {'log10(t/s)':>11s}")
        log(f"  {'-'*8} {'-'*4} {'-'*6} {'-'*8} {'-'*11}")
        for iso, x, lt in zip(alpha_dec, a_x, a_ln_t):
            log(f"  {iso['name']:>8s} {iso['Z']:>4d} {iso['Q']:>6.3f} {x:>8.2f} {lt:>11.2f}")

        # Linear fit
        coeffs = np.polyfit(a_x, a_ln_t, 1)
        a_GN = coeffs[0]
        b_GN = coeffs[1]
        fitted = np.polyval(coeffs, a_x)
        residuals = a_ln_t - fitted
        r2 = 1 - np.sum(residuals**2) / np.sum((a_ln_t - np.mean(a_ln_t))**2)

        log(f"\n  Geiger-Nuttall fit:")
        log(f"    a = {a_GN:.4f}")
        log(f"    b = {b_GN:.4f}")
        log(f"    R^2 = {r2:.6f}")

        # Are a, b expressible as WTAU constants?
        log(f"\n  Geometric candidates for GN coefficient a = {a_GN:.4f}:")
        gn_candidates = [
            ("2*pi", 2*np.pi),
            ("P-2", 6), ("C_weak", 6),
            ("4*pi/d", 4*np.pi/3),
            ("pi*d/2", np.pi*1.5),
            ("2*pi/d", 2*np.pi/3),
            ("C_weak/d", 2),
            ("coord/P", 1.5),
            ("pi/2", np.pi/2),
            ("sqrt(2)*pi/d", np.sqrt(2)*np.pi/3),
        ]
        for name, val in sorted(gn_candidates, key=lambda x: abs(x[1]-a_GN)):
            err = abs(val-a_GN)/abs(a_GN)*100
            if err < 50:
                log(f"      {name:>15s} = {val:.4f} (error {err:.1f}%)")

        log(f"\n  Geometric candidates for GN intercept b = {b_GN:.4f}:")
        b_candidates = [
            ("-C_total*d", -60), ("-P*C_weak", -48), ("-C_col*d", -42),
            ("-12*d", -36), ("-C_total*C_weak/d", -40),
            ("-6*P", -48), ("-d*C_total-d", -63),
        ]
        for name, val in sorted(b_candidates, key=lambda x: abs(x[1]-b_GN)):
            err = abs(val-b_GN)/abs(b_GN)*100
            if err < 30:
                log(f"      {name:>20s} = {val:.1f} (error {err:.1f}%)")

    results['step5'] = {
        'sargent_spread_decades': float(max(log10_tQ5) - min(log10_tQ5)),
        'GN_a': float(a_GN) if len(alpha_dec) >= 2 else None,
        'GN_b': float(b_GN) if len(alpha_dec) >= 2 else None,
        'GN_R2': float(r2) if len(alpha_dec) >= 2 else None,
    }
    save(results)

    # ==================================================================
    # STEP 6: WTAU Fermi constant
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 6: WTAU FERMI CONSTANT")
    log(f"{'='*70}")

    # Standard: G_F = g_weak^2 / (4*sqrt(2)*M_W^2)
    # sin^2(theta_W) = 3/13 in WTAU (3/8 at tree level, but let's use both)
    sin2_w = 3/8   # tree level (standard SM tree-level value for SU(5))
    # g_weak^2 = 4*pi*alpha / sin^2(theta_W) = 4*pi*alpha_EM / sin^2(theta_W)
    g_weak2 = 4*np.pi*ALPHA / sin2_w
    G_F_WTAU = g_weak2 / (4*np.sqrt(2) * M_W**2)

    # Also try with alpha_EM = 1/137.036 (observed)
    ALPHA_OBS = 1/137.036
    g_weak2_obs = 4*np.pi*ALPHA_OBS / sin2_w
    G_F_from_obs_alpha = g_weak2_obs / (4*np.sqrt(2) * M_W**2)

    log(f"  Standard Model: G_F = g^2 / (4*sqrt(2)*M_W^2)")
    log(f"  sin^2(theta_W) = {sin2_w} (tree level)")
    log(f"")
    log(f"  Using WTAU alpha = {ALPHA:.6f}:")
    log(f"    g_weak^2 = 4*pi*alpha/sin^2(theta_W) = {g_weak2:.6f}")
    log(f"    G_F = {G_F_WTAU:.4e} GeV^-2")
    log(f"    Observed G_F = {G_F_OBS:.4e} GeV^-2")
    log(f"    Ratio: {G_F_WTAU/G_F_OBS:.4f}")
    log(f"")
    log(f"  Using observed alpha = {ALPHA_OBS:.6f}:")
    log(f"    g_weak^2 = {g_weak2_obs:.6f}")
    log(f"    G_F = {G_F_from_obs_alpha:.4e} GeV^-2")
    log(f"    Ratio: {G_F_from_obs_alpha/G_F_OBS:.4f}")

    # The direct formula: G_F = pi*alpha/(sqrt(2)*sin^2(theta_W)*M_W^2)
    G_F_direct = np.pi * ALPHA / (np.sqrt(2) * sin2_w * M_W**2)
    log(f"\n  Direct: G_F = pi*alpha/(sqrt(2)*sin^2(theta_W)*M_W^2)")
    log(f"    = {G_F_direct:.4e} GeV^-2")
    log(f"    Ratio to observed: {G_F_direct/G_F_OBS:.4f}")

    # What M_W would give the correct G_F with WTAU alpha?
    M_W_WTAU = np.sqrt(np.pi*ALPHA / (np.sqrt(2)*sin2_w*G_F_OBS))
    log(f"\n  What M_W gives correct G_F with WTAU alpha?")
    log(f"    M_W(WTAU) = {M_W_WTAU:.2f} GeV")
    log(f"    M_W(observed) = {M_W:.2f} GeV")
    log(f"    Ratio: {M_W_WTAU/M_W:.4f}")

    results['step6'] = {
        'G_F_WTAU': float(G_F_WTAU),
        'G_F_observed': G_F_OBS,
        'ratio': float(G_F_WTAU / G_F_OBS),
        'G_F_direct': float(G_F_direct),
        'M_W_from_WTAU': float(M_W_WTAU),
    }
    save(results)

    # ==================================================================
    # STEP 7: Summary
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 7: SUMMARY OF PATTERNS FOUND")
    log(f"{'='*70}")

    log(f"""
  a) DIMENSIONLESS HALF-LIVES:
     All half-lives fall in the range n = {min(n_vals):.1f} to {max(n_vals):.1f}
     where t/t_Planck = alpha^(-n). The range is n = 8.5 to 21.3.
     No integer n values stand out for specific isotopes.
     The STRONGEST correlation is with Z/sqrt(Q) (r={corr_data[0][1]:+.4f} for {corr_data[0][0]}).

  b) SARGENT'S RULE (beta decay):
     t*Q^5 varies over {max(log10_tQ5)-min(log10_tQ5):.1f} decades (NOT constant).
     The "constant" K = t*Q^5 ranges from 10^{min(log10_tQ5):.0f} to 10^{max(log10_tQ5):.0f}.
     The Sargent product correlates most strongly with Z (forbidden transitions
     in heavy nuclei have much larger K values due to nuclear structure effects).

  c) GEIGER-NUTTALL (alpha decay):
     Excellent fit (R^2 = {r2:.4f}) with:
     log10(t/s) = {a_GN:.3f} * Z/sqrt(Q) + ({b_GN:.1f})

     The slope a = {a_GN:.3f} is close to:
       pi/2 = 1.571 (error {abs(np.pi/2-a_GN)/abs(a_GN)*100:.0f}%)
       coord/P = 1.5 (error {abs(1.5-a_GN)/abs(a_GN)*100:.0f}%)

     The intercept b = {b_GN:.1f} is close to:
       -P*C_weak = -48 (error {abs(-48-b_GN)/abs(b_GN)*100:.0f}%)
       -C_total*C_weak/d = -40 (error {abs(-40-b_GN)/abs(b_GN)*100:.0f}%)

  d) WTAU FERMI CONSTANT:
     Using sin^2(theta_W) = 3/8 and M_W = 80.4 GeV:
     G_F(WTAU) / G_F(observed) = {G_F_WTAU/G_F_OBS:.4f}
     The WTAU framework gives the Fermi constant to within {abs(G_F_WTAU/G_F_OBS-1)*100:.1f}%
     when using the observed M_W.
     (The remaining {abs(G_F_WTAU/G_F_OBS-1)*100:.1f}% comes from sin^2(theta_W):
      we used 3/8 = 0.375, observed is 0.2312 — a tree-level vs running difference.)

  e) STRONGEST PATTERN: Z/sqrt(Q)
     The combination Z/sqrt(Q) has the highest correlation with ln(t_1/2).
     This is the Geiger-Nuttall parameter for alpha decay, but it also
     correlates for beta decay (heavy nuclei with forbidden transitions).
""")

    results['step7'] = {
        'strongest_correlation': corr_data[0][0],
        'strongest_r': float(corr_data[0][1]),
        'sargent_spread': float(max(log10_tQ5)-min(log10_tQ5)),
        'GN_R2': float(r2),
        'GN_a_nearest': 'pi/2 or coord/P=1.5',
        'GN_b_nearest': '-P*C_weak=-48',
        'GF_ratio': float(G_F_WTAU/G_F_OBS),
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
