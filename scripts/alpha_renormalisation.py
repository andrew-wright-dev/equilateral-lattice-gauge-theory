#!/usr/bin/env python3
"""
QED RENORMALISATION GROUP RUNNING
===================================
Run 1/alpha from the Planck/lattice scale down to atomic scale.
Compare lattice-measured bare coupling to physical alpha.
"""

import numpy as np
import json, os
from datetime import datetime

def log(msg): print(msg, flush=True)

# ── Physical constants ──
M_PLANCK = 1.221e19  # GeV (Planck mass / energy)

# Particle masses in GeV
THRESHOLDS = [
    ("top",     173.0,    2.0/3, 3),   # (name, mass_GeV, |charge|, N_colors)
    ("Higgs",    125.1,   0,     0),    # not a fermion, skip
    ("Z",         91.2,   0,     0),    # not a fermion, skip
    ("W",         80.4,   0,     0),    # not a fermion, skip
    ("bottom",     4.18,  1.0/3, 3),
    ("tau",        1.777,  1,     1),
    ("charm",      1.27,  2.0/3, 3),
    ("strange",    0.096, 1.0/3, 3),
    ("muon",       0.1057, 1,    1),
    ("up",         0.0022, 2.0/3, 3),
    ("down",       0.0047, 1.0/3, 3),
    ("electron",   0.000511, 1,   1),
]

# Only fermions with nonzero charge contribute to running
FERMION_THRESHOLDS = [(name, mass, q, nc) for name, mass, q, nc in THRESHOLDS if q > 0]
# Sort by mass descending (we run DOWN from Planck scale)
FERMION_THRESHOLDS.sort(key=lambda x: -x[1])

def main():
    log("=" * 65)
    log("QED RENORMALISATION GROUP RUNNING")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    # ═══════════════════════════════════════════════════════════════════
    # STEP 0: List active fermions and their contributions
    # ═══════════════════════════════════════════════════════════════════
    log("\nFERMION THRESHOLDS (sorted by mass, descending):")
    log(f"  {'Name':>10} {'Mass (GeV)':>12} {'|Q|':>6} {'N_c':>4} {'N_c*Q^2':>8}")
    log(f"  {'-'*44}")

    total_NcQ2 = 0
    for name, mass, q, nc in FERMION_THRESHOLDS:
        ncq2 = nc * q**2
        total_NcQ2 += ncq2
        log(f"  {name:>10} {mass:>12.4f} {q:>6.3f} {nc:>4} {ncq2:>8.4f}")
    log(f"  {'TOTAL':>10} {'':>12} {'':>6} {'':>4} {total_NcQ2:>8.4f}")
    log(f"  (Expected: 3 leptons x 1 + 6 quarks x 3 colors x Q^2 = 3 + 5 = 8)")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 1: One-loop QED running
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 1: ONE-LOOP QED RUNNING")
    log(f"{'='*65}")

    log("\nQED one-loop beta function:")
    log("  d(1/alpha)/d(ln mu) = -(2/(3*pi)) * sum_active N_c * Q^2")
    log("  Running DOWN: 1/alpha increases as energy decreases")
    log("  1/alpha(mu_low) = 1/alpha(mu_high) + (2/(3*pi)) * sum [N_c*Q^2 * ln(mu_high/mu_low)]")

    def run_alpha_one_loop(inv_alpha_UV, mu_UV, mu_IR, label=""):
        """Run 1/alpha from mu_UV down to mu_IR at one loop."""
        inv_alpha = inv_alpha_UV
        mu_current = mu_UV

        log(f"\n  Starting: 1/alpha = {inv_alpha:.4f} at mu = {mu_current:.4e} GeV  {label}")
        log(f"  {'Threshold':>12} {'mu_from':>12} {'mu_to':>12} "
            f"{'N_c*Q^2':>8} {'ln(ratio)':>10} {'Delta':>8} {'1/alpha':>10}")
        log(f"  {'-'*78}")

        steps = []

        # Build list of thresholds between mu_UV and mu_IR
        active_NcQ2 = sum(nc * q**2 for _, mass, q, nc in FERMION_THRESHOLDS
                          if mass < mu_current)

        # Step through each threshold
        for name, mass, q, nc in FERMION_THRESHOLDS:
            if mass >= mu_current:
                continue  # above current scale, already decoupled
            if mass <= mu_IR:
                # Run from current scale to mu_IR with current active content
                ln_ratio = np.log(mu_current / mu_IR)
                delta = (2.0 / (3 * np.pi)) * active_NcQ2 * ln_ratio
                inv_alpha += delta
                log(f"  {'-> IR':>12} {mu_current:>12.4e} {mu_IR:>12.4e} "
                    f"{active_NcQ2:>8.4f} {ln_ratio:>10.4f} {delta:>8.4f} {inv_alpha:>10.4f}")
                steps.append({'from': float(mu_current), 'to': float(mu_IR),
                              'NcQ2': float(active_NcQ2), 'delta': float(delta),
                              'inv_alpha': float(inv_alpha)})
                mu_current = mu_IR
                break

            # Run from current scale down to this threshold
            ln_ratio = np.log(mu_current / mass)
            delta = (2.0 / (3 * np.pi)) * active_NcQ2 * ln_ratio
            inv_alpha += delta
            log(f"  {name:>12} {mu_current:>12.4e} {mass:>12.4e} "
                f"{active_NcQ2:>8.4f} {ln_ratio:>10.4f} {delta:>8.4f} {inv_alpha:>10.4f}")
            steps.append({'threshold': name, 'from': float(mu_current), 'to': float(mass),
                          'NcQ2': float(active_NcQ2), 'delta': float(delta),
                          'inv_alpha': float(inv_alpha)})
            mu_current = mass
            # Remove this fermion from active content
            active_NcQ2 -= nc * q**2

        # If we haven't reached mu_IR yet (all thresholds above mu_IR)
        if mu_current > mu_IR:
            ln_ratio = np.log(mu_current / mu_IR)
            delta = (2.0 / (3 * np.pi)) * active_NcQ2 * ln_ratio
            inv_alpha += delta
            log(f"  {'-> IR':>12} {mu_current:>12.4e} {mu_IR:>12.4e} "
                f"{active_NcQ2:>8.4f} {ln_ratio:>10.4f} {delta:>8.4f} {inv_alpha:>10.4f}")
            steps.append({'from': float(mu_current), 'to': float(mu_IR),
                          'NcQ2': float(active_NcQ2), 'delta': float(delta),
                          'inv_alpha': float(inv_alpha)})

        log(f"  FINAL: 1/alpha({mu_IR:.4e} GeV) = {inv_alpha:.4f}")
        return inv_alpha, steps

    # Run from Planck scale to atomic scale (1 eV = 1e-9 GeV)
    inv_alpha_bare = 125.0  # our measurement

    log("\n" + "=" * 40)
    log("CENTRAL VALUE: 1/alpha_bare = 125.0")
    log("=" * 40)

    inv_alpha_Mz, steps_Mz = run_alpha_one_loop(inv_alpha_bare, M_PLANCK, 91.2, "(to M_Z)")
    inv_alpha_me, steps_me = run_alpha_one_loop(inv_alpha_bare, M_PLANCK, 0.000511, "(to m_e)")
    inv_alpha_atom, steps_atom = run_alpha_one_loop(inv_alpha_bare, M_PLANCK, 1e-9, "(to atomic)")

    results_central = {
        'inv_alpha_bare': inv_alpha_bare,
        'inv_alpha_Mz': inv_alpha_Mz,
        'inv_alpha_me': inv_alpha_me,
        'inv_alpha_atomic': inv_alpha_atom,
    }

    # ═══════════════════════════════════════════════════════════════════
    # STEP 2: Two-loop correction
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 2: TWO-LOOP CORRECTION")
    log(f"{'='*65}")

    log("\nTwo-loop beta function adds: beta_2 = alpha^2/(2*pi^2) * sum_active N_c*Q^4")
    log("This is a small correction. Estimate its magnitude:")

    # At alpha ~ 1/125, the two-loop correction is:
    # Delta(1/alpha) ~ (alpha/(2*pi^2)) * sum(N_c*Q^4) * ln(M_Planck/m_e)
    alpha_bare = 1.0 / inv_alpha_bare
    sum_NcQ4 = sum(nc * q**4 for _, _, q, nc in FERMION_THRESHOLDS)
    ln_total = np.log(M_PLANCK / 0.000511)
    two_loop_correction = alpha_bare / (2 * np.pi**2) * sum_NcQ4 * ln_total

    log(f"  alpha_bare = {alpha_bare:.6f}")
    log(f"  sum(N_c*Q^4) = {sum_NcQ4:.4f}")
    log(f"  ln(M_Planck/m_e) = {ln_total:.2f}")
    log(f"  Two-loop correction to 1/alpha: {two_loop_correction:.4f}")
    log(f"  (This is {two_loop_correction/inv_alpha_atom*100:.2f}% of the one-loop result)")

    inv_alpha_atom_2loop = inv_alpha_atom + two_loop_correction
    log(f"\n  1/alpha(atomic) one-loop:  {inv_alpha_atom:.4f}")
    log(f"  1/alpha(atomic) two-loop:  {inv_alpha_atom_2loop:.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 3: Comparison to experiment
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 3: COMPARISON TO EXPERIMENT")
    log(f"{'='*65}")

    exp_Mz = 127.95
    exp_atom = 137.036

    log(f"\n  {'Scale':>15} {'Predicted':>12} {'Observed':>12} {'Difference':>12} {'Sigma':>8}")
    log(f"  {'-'*62}")

    err = 4.52  # from lattice measurement

    for name, pred, obs, mu in [
        ("M_Z (91 GeV)", inv_alpha_Mz, exp_Mz, 91.2),
        ("m_e (0.5 MeV)", inv_alpha_me, None, 0.000511),
        ("atomic (1 eV)", inv_alpha_atom, exp_atom, 1e-9),
        ("atomic 2-loop", inv_alpha_atom_2loop, exp_atom, 1e-9),
    ]:
        if obs is not None:
            diff = pred - obs
            sigma = abs(diff) / err
            log(f"  {name:>15} {pred:>12.4f} {obs:>12.4f} {diff:>+12.4f} {sigma:>8.1f}")
        else:
            log(f"  {name:>15} {pred:>12.4f} {'—':>12}")

    # Error band
    log(f"\n  WITH ERROR BARS (1/alpha_bare = 125.0 +/- 4.5):")
    for inv_a_bare, label in [(120.5, "lower"), (125.0, "central"), (129.5, "upper")]:
        inv_a_atom, _ = run_alpha_one_loop(inv_a_bare, M_PLANCK, 1e-9, f"({label})")
        log(f"    {label:>8}: 1/alpha_bare={inv_a_bare:.1f} -> "
            f"1/alpha(atomic)={inv_a_atom:.2f} (obs: 137.036)")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 4: Reverse calculation
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 4: REVERSE — WHAT BARE 1/alpha GIVES EXACTLY 137.036?")
    log(f"{'='*65}")

    # Total one-loop shift from Planck to atomic:
    # Delta = (2/(3*pi)) * sum over thresholds of [N_c*Q^2 * ln(mu_high/mu_low)]
    # We already computed this: it's inv_alpha_atom - inv_alpha_bare
    total_shift = inv_alpha_atom - inv_alpha_bare
    log(f"\n  Total one-loop shift (Planck -> atomic): +{total_shift:.4f}")

    inv_alpha_bare_exact = exp_atom - total_shift
    log(f"  For 1/alpha(atomic) = 137.036:")
    log(f"  Required 1/alpha_bare = 137.036 - {total_shift:.4f} = {inv_alpha_bare_exact:.4f}")
    log(f"\n  Our measurement: 1/alpha_bare = 125.0 +/- 4.5")
    log(f"  Required:        1/alpha_bare = {inv_alpha_bare_exact:.4f}")
    log(f"  Difference: {inv_alpha_bare_exact - 125.0:+.4f}")
    log(f"  Tension: {abs(inv_alpha_bare_exact - 125.0) / 4.5:.1f} sigma")

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")

    log(f"\n  FCC lattice bare coupling (N=12, beta=12):")
    log(f"    1/alpha_bare = 125.0 +/- 4.5")
    log(f"")
    log(f"  After QED running to atomic scale (one-loop):")
    log(f"    1/alpha(atomic) = {inv_alpha_atom:.2f}")
    log(f"    Observed:         137.036")
    log(f"    Discrepancy:      {abs(inv_alpha_atom - 137.036):.2f} ({abs(inv_alpha_atom - 137.036)/4.5:.1f} sigma)")
    log(f"")
    log(f"  The bare coupling required for exact match:")
    log(f"    1/alpha_bare = {inv_alpha_bare_exact:.2f}")
    log(f"    Our measurement: 125.0 +/- 4.5")
    log(f"    Required value is {abs(inv_alpha_bare_exact - 125.0)/4.5:.1f} sigma from measurement")

    if abs(inv_alpha_atom - 137.036) < 2 * err:
        log(f"\n  *** CONSISTENT WITHIN 2 SIGMA ***")
    elif abs(inv_alpha_atom - 137.036) < 3 * err:
        log(f"\n  ** MARGINAL: within 3 sigma **")
    else:
        log(f"\n  Tension at {abs(inv_alpha_atom - 137.036)/err:.1f} sigma level")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'alpha_renormalisation'},
        'input': {
            'inv_alpha_bare': inv_alpha_bare,
            'inv_alpha_bare_err': 4.52,
            'mu_UV': M_PLANCK,
        },
        'one_loop': {
            'inv_alpha_Mz': float(inv_alpha_Mz),
            'inv_alpha_me': float(inv_alpha_me),
            'inv_alpha_atomic': float(inv_alpha_atom),
            'total_shift': float(total_shift),
        },
        'two_loop': {
            'correction': float(two_loop_correction),
            'inv_alpha_atomic_2loop': float(inv_alpha_atom_2loop),
        },
        'comparison': {
            'observed_Mz': exp_Mz,
            'observed_atomic': exp_atom,
            'predicted_atomic': float(inv_alpha_atom),
            'tension_sigma': float(abs(inv_alpha_atom - exp_atom) / err),
        },
        'reverse': {
            'required_bare': float(inv_alpha_bare_exact),
            'tension_from_measured': float(abs(inv_alpha_bare_exact - 125.0) / 4.5),
        },
    }
    with open('results/alpha_renormalisation.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/alpha_renormalisation.json")


if __name__ == '__main__':
    main()
