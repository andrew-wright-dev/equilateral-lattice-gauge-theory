#!/usr/bin/env python3
"""
PLAQUETTE FORMULA CORRECTION
===============================
Derive correct g^2 extraction for triangular vs square plaquettes.
Recompute all 1/alpha values. Redo renormalisation.
"""

import numpy as np
import json, os
from datetime import datetime

def log(msg): print(msg, flush=True)

def main():
    log("=" * 65)
    log("PLAQUETTE FORMULA CORRECTION")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    # ═══════════════════════════════════════════════════════════════════
    # TASK 1: DERIVE CORRECT FORMULA
    # ═══════════════════════════════════════════════════════════════════
    log("\nTASK 1: WEAK-COUPLING EXPANSION FOR PLAQUETTES")
    log("-" * 50)

    log("""
  U(1) lattice gauge theory with Wilson action:
    S = -beta * sum_plaquettes cos(theta_plaq)
    where theta_plaq = sum of oriented link phases around the plaquette

  Single link expectation at weak coupling:
    <theta^2> = 1/beta  (Gaussian approximation)
    <cos(theta)> = 1 - <theta^2>/2 + ... = 1 - 1/(2*beta)

  For a plaquette with n links, the plaquette phase is sum of n independent link phases:
    theta_plaq = theta_1 + theta_2 + ... + theta_n
    <theta_plaq^2> = n * <theta^2> = n/beta  (independent sum)
    <cos(theta_plaq)> = 1 - <theta_plaq^2>/2 + ... = 1 - n/(2*beta)

  SQUARE plaquette (n=4):
    <W_sq> = 1 - 4/(2*beta) = 1 - 2/beta
    1 - <W_sq> = 2/beta
    With beta = 2/g^2:  1 - <W_sq> = g^2
    So: g^2 = 1 - <W_sq>  ... wait, that's wrong.

  Let me redo this carefully.

  Standard U(1) convention: beta = 1/g^2 (NOT 2/g^2)
  Then: 1 - <W_sq> = 4/(2*beta) = 2/beta = 2*g^2
  So: g^2 = (1 - <W_sq>)/2

  Actually, there are DIFFERENT conventions. Let me use the most common:

  Convention A: S = -beta * sum cos(plaq),  beta = 1/(e^2)
    Then <W> = 1 - n/(2*beta) = 1 - n*e^2/2
    e^2 = 2*(1-<W>)/n
    alpha = e^2/(4*pi) = (1-<W>)/(2*n*pi)

  Convention B: beta = 1/g^2
    Same as above with g = e

  The KEY insight: the coupling extraction depends on n (links per plaquette):
    g^2 = 2*(1-<W>) / n

    Square (n=4): g^2 = 2*(1-<W>)/4 = (1-<W>)/2
    Triangle (n=3): g^2 = 2*(1-<W>)/3

  Previous calculation used: g^2 = 2*(1-<W>) regardless of n.
  This is WRONG for both square and triangular plaquettes!
""")

    log("  CORRECT FORMULA:")
    log("    g^2 = 2 * (1 - <W>) / n_links_per_plaquette")
    log("    Square (n=4):   g^2 = (1 - <W>) / 2")
    log("    Triangle (n=3): g^2 = 2*(1 - <W>) / 3")
    log("")
    log("  Previous (WRONG): g^2 = 2*(1 - <W>) for all plaquettes")
    log("  This overestimates g^2 by factor n/2:")
    log("    Square: overestimate by 4/2 = 2x")
    log("    Triangle: overestimate by 3/2 = 1.5x")

    # ═══════════════════════════════════════════════════════════════════
    # TASK 2: RECOMPUTE ALL VALUES
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TASK 2: RECOMPUTE ALL 1/alpha VALUES")
    log(f"{'='*65}")

    # N=12 beta=12 measurement
    plaq_n12 = 0.94972911
    err_n12 = 0.00181834

    log("\n  FCC N=12, beta=12:")
    log(f"    <plaq> = {plaq_n12:.8f} +/- {err_n12:.8f}")

    # Old (wrong) formula: g^2 = 2*(1-<plaq>)
    g2_old = 2 * (1 - plaq_n12)
    alpha_old = g2_old / (4 * np.pi)
    ia_old = 1 / alpha_old

    # Correct formula for triangles: g^2 = 2*(1-<plaq>)/3
    g2_tri = 2 * (1 - plaq_n12) / 3
    alpha_tri = g2_tri / (4 * np.pi)
    ia_tri = 1 / alpha_tri

    g2_tri_err = 2 * err_n12 / 3
    ia_tri_err = 4 * np.pi / (g2_tri**2) * g2_tri_err

    log(f"\n    OLD (wrong g^2=2(1-W)):   g^2={g2_old:.6f}, 1/alpha={ia_old:.2f}")
    log(f"    CORRECT (g^2=2(1-W)/3):  g^2={g2_tri:.6f}, 1/alpha={ia_tri:.2f} +/- {ia_tri_err:.2f}")
    log(f"    Correction factor: {ia_tri/ia_old:.4f} (= 3x in 1/alpha)")

    # Also correct the previous FCC measurements from the old sweep
    log(f"\n  ALL FCC MEASUREMENTS (corrected g^2 = 2(1-<W>)/3):")
    log(f"  {'N':>4} {'beta':>5} {'<plaq>':>10} {'g^2_old':>10} {'1/a_old':>10} "
        f"{'g^2_corr':>10} {'1/a_corr':>10}")
    log(f"  {'-'*65}")

    old_data = [
        (6, 12, 0.948407),
        (8, 12, 0.951553),
        (10, 12, 0.951542),
        (12, 12, 0.949729),
    ]

    corrected_fcc = []
    for N, beta, plaq in old_data:
        g2_o = 2*(1-plaq)
        g2_c = 2*(1-plaq)/3
        ia_o = 4*np.pi/g2_o if g2_o > 0 else 0
        ia_c = 4*np.pi/g2_c if g2_c > 0 else 0
        log(f"  {N:>4} {beta:>5} {plaq:>10.6f} {g2_o:>10.6f} {ia_o:>10.2f} "
            f"{g2_c:>10.6f} {ia_c:>10.2f}")
        corrected_fcc.append({'N': N, 'beta': beta, 'plaq': plaq,
                              'g2_old': g2_o, 'ia_old': ia_o,
                              'g2_corrected': g2_c, 'ia_corrected': ia_c})

    # Cubic measurements (square plaquettes, n=4)
    log(f"\n  CUBIC MEASUREMENTS (corrected g^2 = 2(1-<W>)/4 = (1-<W>)/2):")
    cubic_data = [
        (10, 5, 0.930870),  # from lattice_qed_montecarlo
        (14, 12, None),     # we may not have this
    ]

    corrected_cubic = []
    for N, beta, plaq in cubic_data:
        if plaq is None: continue
        g2_o = 2*(1-plaq)
        g2_c = (1-plaq)/2  # correct for square: 2*(1-W)/4
        ia_o = 4*np.pi/g2_o if g2_o > 0 else 0
        ia_c = 4*np.pi/g2_c if g2_c > 0 else 0
        log(f"  N={N:>2} beta={beta:>2}: <plaq>={plaq:.6f} "
            f"g2_old={g2_o:.6f} 1/a_old={ia_o:.2f} "
            f"g2_corr={g2_c:.6f} 1/a_corr={ia_c:.2f}")
        corrected_cubic.append({'N': N, 'beta': beta, 'plaq': plaq,
                                'g2_old': g2_o, 'ia_old': ia_o,
                                'g2_corrected': g2_c, 'ia_corrected': ia_c})

    # ═══════════════════════════════════════════════════════════════════
    # TASK 3: REDO RENORMALISATION WITH CORRECTED COUPLING
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TASK 3: QED RUNNING WITH CORRECTED BARE COUPLING")
    log(f"{'='*65}")

    M_PLANCK = 1.221e19
    FERMIONS = [
        ("top", 173.0, 2.0/3, 3), ("bottom", 4.18, 1.0/3, 3),
        ("tau", 1.777, 1, 1), ("charm", 1.27, 2.0/3, 3),
        ("muon", 0.1057, 1, 1), ("strange", 0.096, 1.0/3, 3),
        ("down", 0.0047, 1.0/3, 3), ("up", 0.0022, 2.0/3, 3),
        ("electron", 0.000511, 1, 1),
    ]
    FERMIONS.sort(key=lambda x: -x[1])

    def run_one_loop(inv_alpha_UV, mu_UV, mu_IR):
        inv_alpha = inv_alpha_UV
        mu_current = mu_UV
        active_NcQ2 = sum(nc * q**2 for _, mass, q, nc in FERMIONS if mass < mu_current)

        for name, mass, q, nc in FERMIONS:
            if mass >= mu_current: continue
            if mass <= mu_IR:
                ln_r = np.log(mu_current / mu_IR)
                inv_alpha += (2.0/(3*np.pi)) * active_NcQ2 * ln_r
                break
            ln_r = np.log(mu_current / mass)
            inv_alpha += (2.0/(3*np.pi)) * active_NcQ2 * ln_r
            mu_current = mass
            active_NcQ2 -= nc * q**2

        if mu_current > mu_IR:
            ln_r = np.log(mu_current / mu_IR)
            inv_alpha += (2.0/(3*np.pi)) * active_NcQ2 * ln_r

        return inv_alpha

    # Corrected FCC N=12 value
    ia_bare_corrected = ia_tri  # ~374.96
    ia_bare_corrected_err = ia_tri_err

    log(f"\n  Corrected bare coupling: 1/alpha = {ia_bare_corrected:.2f} +/- {ia_bare_corrected_err:.2f}")

    ia_atomic = run_one_loop(ia_bare_corrected, M_PLANCK, 1e-9)
    ia_Mz = run_one_loop(ia_bare_corrected, M_PLANCK, 91.2)

    total_shift = ia_atomic - ia_bare_corrected

    log(f"  After QED running:")
    log(f"    1/alpha(M_Z)    = {ia_Mz:.2f} (observed: 127.95)")
    log(f"    1/alpha(atomic) = {ia_atomic:.2f} (observed: 137.036)")
    log(f"    Total shift:      +{total_shift:.2f}")

    log(f"\n  Comparison:")
    log(f"    {'Scale':>15} {'Predicted':>12} {'Observed':>12} {'Diff':>10}")
    log(f"    {'-'*50}")
    log(f"    {'M_Z':>15} {ia_Mz:>12.2f} {'127.95':>12} {ia_Mz-127.95:>+10.2f}")
    log(f"    {'atomic':>15} {ia_atomic:>12.2f} {'137.036':>12} {ia_atomic-137.036:>+10.2f}")

    # Error band
    ia_low = run_one_loop(ia_bare_corrected - ia_bare_corrected_err, M_PLANCK, 1e-9)
    ia_high = run_one_loop(ia_bare_corrected + ia_bare_corrected_err, M_PLANCK, 1e-9)
    log(f"\n  Error band:")
    log(f"    1/alpha(atomic) = {ia_atomic:.2f} [{ia_low:.2f}, {ia_high:.2f}]")

    # ═══════════════════════════════════════════════════════════════════
    # TASK 4: PLAQUETTE DENSITY EFFECT
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TASK 4: PLAQUETTE DENSITY EFFECT")
    log(f"{'='*65}")

    log("""
  FCC: 24 triangular plaquettes per node, 8 plaquettes per link (each link
       shared by ~(24*3)/(12*2) = 3 plaquettes... actually:
       Each link participates in exactly 4 triangular plaquettes on FCC.
       Total plaquettes = N_nodes * 24/3 = 8*N_nodes (each tri has 3 nodes)
       Total links = N_nodes * 12/2 = 6*N_nodes (each link has 2 nodes)
       Plaquettes per link = 8/6 * 3 = 4.0 (each plaq has 3 links)

  Cubic: 3 square plaquettes per node per orientation = 3 plaquettes per node
       Total plaquettes = N_nodes * 3 (each square has 4 nodes but counted once per node)
       Total links = N_nodes * 6/2 = 3*N_nodes
       Plaquettes per link = 3/3 * 4 = 4.0 (each plaq has 4 links)

  BOTH have 4 plaquettes per link! The density is the same.

  So the plaquette density does NOT affect the coupling extraction.
  The only difference is n_links_per_plaquette: 3 (triangle) vs 4 (square).
  This is already accounted for in the corrected formula.
""")

    log("  Plaquettes per link:")
    log("    FCC (from our lattice): 55296 plaq * 3 links / 41472 total links = "
        f"{55296*3/41472:.1f}")
    log("    Cubic N=10: 3000 plaq * 4 links / 3000 total links = "
        f"{3000*4/3000:.1f}")
    log("  Both = 4.0. Plaquette density is geometry-independent.")

    # ═══════════════════════════════════════════════════════════════════
    # REVERSE CALCULATION
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("REVERSE: WHAT BARE 1/alpha GIVES EXACTLY 137.036?")
    log(f"{'='*65}")

    ia_bare_exact = 137.036 - total_shift
    log(f"  Total one-loop shift: +{total_shift:.4f}")
    log(f"  Required 1/alpha_bare = 137.036 - {total_shift:.4f} = {ia_bare_exact:.4f}")
    log(f"  Our measurement: {ia_bare_corrected:.2f} +/- {ia_bare_corrected_err:.2f}")
    log(f"  Tension: {abs(ia_bare_exact - ia_bare_corrected)/ia_bare_corrected_err:.1f} sigma")

    # What <plaq> would give ia_bare_exact?
    # 1/alpha = 4*pi / g^2 = 4*pi / (2*(1-W)/3) = 6*pi/(1-W)
    # 1-W = 6*pi / ia_bare_exact
    # W = 1 - 6*pi/ia_bare_exact
    plaq_needed = 1 - 6*np.pi/ia_bare_exact
    log(f"\n  Required <plaq> for exact match: {plaq_needed:.6f}")
    log(f"  Our measured <plaq>: {plaq_n12:.6f}")

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")

    log(f"\n  CORRECTION APPLIED:")
    log(f"    Old formula:  g^2 = 2*(1-<W>)      -> 1/alpha = {ia_old:.2f}")
    log(f"    Correct:      g^2 = 2*(1-<W>)/3    -> 1/alpha = {ia_tri:.2f}")
    log(f"    Factor: 3x increase in 1/alpha")

    log(f"\n  AFTER QED RUNNING TO ATOMIC SCALE:")
    log(f"    From old bare:      1/alpha(atomic) = {run_one_loop(ia_old, M_PLANCK, 1e-9):.2f}")
    log(f"    From corrected bare: 1/alpha(atomic) = {ia_atomic:.2f}")
    log(f"    Observed:            1/alpha(atomic) = 137.036")

    log(f"\n  The corrected bare coupling {ia_tri:.0f} is TOO LARGE.")
    log(f"  QED running adds +{total_shift:.0f}, giving {ia_atomic:.0f} at atomic scale.")
    log(f"  This OVERSHOOTS 137 by {ia_atomic-137:.0f}.")

    log(f"\n  CONCLUSION:")
    log(f"  Neither the old nor corrected formula gives alpha = 1/137.")
    log(f"  The bare lattice coupling at beta=12 is not the physical QED coupling.")
    log(f"  The correct beta for physical QED requires:")
    log(f"    1/alpha_bare = {ia_bare_exact:.1f}")
    log(f"    Which means <plaq> = {plaq_needed:.6f}")
    log(f"    At beta=12, we measure <plaq> = {plaq_n12:.6f}")
    log(f"    These differ by {abs(plaq_n12-plaq_needed):.6f}")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'plaquette_formula_correction'},
        'formulas': {
            'square': 'g^2 = 2*(1-<W>)/4 = (1-<W>)/2',
            'triangle': 'g^2 = 2*(1-<W>)/3',
            'general': 'g^2 = 2*(1-<W>)/n_links_per_plaquette',
        },
        'n12_beta12': {
            'plaq': plaq_n12, 'plaq_err': err_n12,
            'old_g2': g2_old, 'old_ia': ia_old,
            'corrected_g2': g2_tri, 'corrected_ia': ia_tri,
            'corrected_ia_err': ia_tri_err,
        },
        'running': {
            'ia_bare_corrected': ia_tri,
            'ia_atomic': ia_atomic,
            'total_shift': total_shift,
            'ia_bare_for_137': ia_bare_exact,
            'plaq_for_137': plaq_needed,
        },
        'all_fcc_corrected': corrected_fcc,
        'all_cubic_corrected': corrected_cubic,
    }
    with open('results/plaquette_formula_correction.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/plaquette_formula_correction.json")


if __name__ == '__main__':
    main()
