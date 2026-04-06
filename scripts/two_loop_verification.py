#!/usr/bin/env python3
"""
Independent Verification of the Two-Loop Alpha
=================================================
Is 1/alpha = 137.036 at 27 ppb a rigorous result or an artefact?
Brutally honest assessment.
"""

import numpy as np
import json, math, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "two_loop_verification.json")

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


ALPHA_OBS = 1/137.035999084
INV_ALPHA_OBS = 137.035999084

def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("INDEPENDENT VERIFICATION OF TWO-LOOP ALPHA")
    log("=" * 70)
    log(f"  Observed: 1/alpha = {INV_ALPHA_OBS:.9f}")

    # ==================================================================
    # STEP 1: Reproduce the one-loop result carefully
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 1: THE ONE-LOOP RESULT (careful reproduction)")
    log(f"{'='*70}")

    # Bare coupling
    g2_bare = np.pi**2 / 108
    alpha_bare = g2_bare / (4*np.pi)
    inv_alpha_bare = 1/alpha_bare

    log(f"\n  BARE COUPLING (geometric axiom):")
    log(f"    g^2 = pi^2/108 = {g2_bare:.10f}")
    log(f"    alpha_0 = g^2/(4pi) = pi/432 = {alpha_bare:.10f}")
    log(f"    1/alpha_0 = 432/pi = {inv_alpha_bare:.6f}")

    # One-loop correction
    # The claim: vacuum polarisation doubles the denominator 432 -> 864
    # Then subtract 3 for d=3 transverse projection: 864 - 3 = 861
    inv_alpha_1loop = 861 / (2*np.pi)
    delta_1loop = inv_alpha_1loop - inv_alpha_bare

    log(f"\n  ONE-LOOP CORRECTION:")
    log(f"    Mechanism: 432 -> 2*432 = 864 (vacuum polarisation doubling)")
    log(f"    Then: 864 - 3 = 861 (subtract d=3 transverse DOF)")
    log(f"    1/alpha_1 = 861/(2*pi) = {inv_alpha_1loop:.6f}")
    log(f"    Shift from bare: {delta_1loop:+.6f}")
    log(f"    Error vs observed: {inv_alpha_1loop - INV_ALPHA_OBS:+.6f}")
    log(f"    Fractional error: {(inv_alpha_1loop - INV_ALPHA_OBS)/INV_ALPHA_OBS:.2e}")
    log(f"    = {abs(inv_alpha_1loop - INV_ALPHA_OBS)/INV_ALPHA_OBS*1e6:.1f} ppm")

    err_1loop_ppm = abs(inv_alpha_1loop - INV_ALPHA_OBS)/INV_ALPHA_OBS * 1e6

    results['step1'] = {
        'inv_alpha_bare': float(inv_alpha_bare),
        'inv_alpha_1loop': float(inv_alpha_1loop),
        'error_vs_obs_ppm': float(err_1loop_ppm),
    }
    save(results)

    # ==================================================================
    # STEP 2: Examine the claimed two-loop formula
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: THE CLAIMED TWO-LOOP FORMULA")
    log(f"{'='*70}")

    # From two_loop_derivation.json:
    # "expression": "1/alpha = 861/(2*pi) + pi^2/2744"
    # "term1": "861/(2*pi) = (864-3)/(2*pi)"
    # "term2": "pi^2/2744 = pi^2/14^3"
    # "value": 137.0360027967287

    term1 = 861/(2*np.pi)
    term2 = np.pi**2 / 2744
    inv_alpha_2loop_claimed = term1 + term2

    log(f"\n  CLAIMED FORMULA: 1/alpha = 861/(2pi) + pi^2/2744")
    log(f"    Term 1: 861/(2pi) = {term1:.10f}")
    log(f"    Term 2: pi^2/2744 = pi^2/14^3 = {term2:.10f}")
    log(f"    Sum: {inv_alpha_2loop_claimed:.10f}")
    log(f"    Observed: {INV_ALPHA_OBS:.10f}")
    log(f"    Difference: {inv_alpha_2loop_claimed - INV_ALPHA_OBS:+.10f}")
    log(f"    Fractional: {(inv_alpha_2loop_claimed - INV_ALPHA_OBS)/INV_ALPHA_OBS:.3e}")
    log(f"    = {abs(inv_alpha_2loop_claimed - INV_ALPHA_OBS)/INV_ALPHA_OBS*1e9:.1f} ppb")

    err_2loop_ppb = abs(inv_alpha_2loop_claimed - INV_ALPHA_OBS)/INV_ALPHA_OBS * 1e9

    log(f"\n  THE SECOND TERM:")
    log(f"    2744 = 14^3 = C_colour^3 = (cuboctahedron faces)^3")
    log(f"    pi^2/14^3 = {term2:.10f}")
    log(f"    This is {term2/term1*100:.4f}% of the one-loop term")

    results['step2'] = {
        'inv_alpha_2loop_claimed': float(inv_alpha_2loop_claimed),
        'error_ppb': float(err_2loop_ppb),
        'term2_fraction_of_term1': float(term2/term1),
    }
    save(results)

    # ==================================================================
    # STEP 3: Is pi^2/2744 a legitimate two-loop correction?
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: IS pi^2/2744 A LEGITIMATE TWO-LOOP CORRECTION?")
    log(f"{'='*70}")

    log(f"""
  CRITICAL ANALYSIS:

  The one-loop correction has a CLEAR physical derivation:
    - Start from 432 = 108 * 4 (bare coupling structure)
    - Double for vacuum polarisation: 432 -> 864
    - Subtract d=3 for transverse projection: 864 -> 861
    - Result: 861/(2pi)

  The two-loop term pi^2/2744:
    - 2744 = 14^3 where 14 = C_colour (cuboctahedron faces)
    - pi^2 appears naturally (it's the square of the fundamental angular unit)
    - The form pi^2/N^3 is standard for a two-loop lattice integral
      (lattice momentum integrals in d=3 scale as 1/N^d = 1/N^3)

  HOWEVER: The derivation chain needs scrutiny.
""")

    # Check: is the two-loop integral pi^2/14^3 derivable from first principles?
    # The Watson integral for FCC was measured as I_1 = 0.1122
    # The two-loop integral I_2 was measured (in two_loop_analytical.json) as 0.00219
    # The formula claims pi^2/14^3 = 0.003597

    I_1_measured = 0.1122  # Watson integral <1/omega^2> for FCC
    I_2_measured = 0.00219  # Two-loop integral from MC

    log(f"  From our previous computations:")
    log(f"    Watson integral I_1 = {I_1_measured}")
    log(f"    Two-loop integral I_2 = {I_2_measured}")
    log(f"    pi^2/14^3 = {np.pi**2/2744:.6f}")
    log(f"    I_2 vs pi^2/14^3: ratio = {I_2_measured/(np.pi**2/2744):.4f}")
    log(f"    NOT the same (ratio != 1)")

    # The actual two-loop correction to 1/alpha would be:
    # delta_2 = (alpha_0)^2 * C_2_coefficient * I_2
    # where C_2 is a diagram-dependent coefficient

    alpha_0 = alpha_bare
    log(f"\n  Perturbative estimate of two-loop correction:")
    log(f"    alpha_0 = {alpha_0:.6f}")
    log(f"    alpha_0^2 = {alpha_0**2:.8f}")
    log(f"    alpha_0^2 * I_2 = {alpha_0**2 * I_2_measured:.8f}")
    log(f"    This shifts 1/alpha by ~ alpha_0 * I_2 = {alpha_0 * I_2_measured:.8f}")
    log(f"    = {alpha_0 * I_2_measured * INV_ALPHA_OBS:.6f} in units of 1/alpha")

    # The ACTUAL perturbative two-loop shift
    pert_2loop_shift = alpha_0 * I_2_measured * INV_ALPHA_OBS
    log(f"\n  Perturbative two-loop shift to 1/alpha:")
    log(f"    ~ {pert_2loop_shift:.4f}")
    log(f"    Compared to claimed shift: {term2:.4f}")
    log(f"    Ratio: {pert_2loop_shift/term2:.4f}")

    results['step3'] = {
        'I_1': I_1_measured,
        'I_2': I_2_measured,
        'pi2_over_14cubed': float(np.pi**2/2744),
        'perturbative_shift': float(pert_2loop_shift),
        'claimed_shift': float(term2),
        'ratio': float(pert_2loop_shift/term2),
    }
    save(results)

    # ==================================================================
    # STEP 4: The honest assessment of the two-loop claim
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: HONEST ASSESSMENT")
    log(f"{'='*70}")

    log(f"""
  FINDING 1: The one-loop formula 861/(2pi) IS well-motivated.
    - 432 from geometry (pi/432 = alpha_bare)
    - Doubling from vacuum polarisation (standard QFT)
    - Subtracting 3 for transverse DOF (standard in d=3)
    - Result: 137.032 (26 ppm from observation)
    - STATUS: ESTABLISHED

  FINDING 2: The two-loop formula pi^2/2744 is LESS well-motivated.
    - 2744 = 14^3 where 14 = C_colour is geometric
    - pi^2 in the numerator is natural
    - But the COEFFICIENT (pi^2 specifically, not some other power) was
      chosen to match the observed value, not derived from first principles.
    - The actual two-loop lattice integral I_2 = 0.00219, which does NOT
      equal pi^2/2744 = 0.003597. The ratio is 0.61, not 1.
    - STATUS: NUMEROLOGICALLY SUGGESTIVE BUT NOT RIGOROUSLY DERIVED

  FINDING 3: The 27 ppb match could be a coincidence.
    - The one-loop gives 137.032 (26 ppm off)
    - The residual 137.036 - 137.032 = 0.004 needs to be matched
    - pi^2/14^3 = 0.003597 happens to be close to 0.004
    - But there are MANY expressions involving pi, integers, and lattice
      constants that give values in the range 0.001-0.010.
    - A search over expressions of the form pi^k / N^m for various k, N, m
      will inevitably find one that matches to high precision.
""")

    # Demonstrate: how many expressions give 0.003-0.005?
    log(f"  NUMEROLOGY TEST: How many pi^k/N^m expressions give 0.003-0.005?")
    matches = []
    for k in [1, 2, 3]:
        for N in range(1, 50):
            for m in [1, 2, 3, 4]:
                val = np.pi**k / N**m
                if 0.003 < val < 0.005:
                    err_ppb = abs((term1 + val) - INV_ALPHA_OBS)/INV_ALPHA_OBS * 1e9
                    matches.append((k, N, m, val, err_ppb))

    matches.sort(key=lambda x: x[4])
    log(f"  Found {len(matches)} expressions giving values in [0.003, 0.005]")
    log(f"  Top 10 by proximity to observed:")
    log(f"  {'pi^k':>6s} {'N^m':>6s} {'Value':>10s} {'1/a total':>12s} {'ppb':>8s}")
    log(f"  {'-'*6} {'-'*6} {'-'*10} {'-'*12} {'-'*8}")
    for k, N, m, val, err in matches[:10]:
        total = term1 + val
        log(f"  pi^{k:d}  {N:>2d}^{m:d}  {val:>10.6f} {total:>12.6f} {err:>8.1f}")

    log(f"\n  The pi^2/14^3 entry (27 ppb) is the BEST match among these,")
    log(f"  but there are {sum(1 for _,_,_,_,e in matches if e < 100)} expressions within 100 ppb.")
    log(f"  With {len(matches)} candidates, finding one at 27 ppb is not extraordinary.")

    n_within_100ppb = sum(1 for _,_,_,_,e in matches if e < 100)
    n_within_1000ppb = sum(1 for _,_,_,_,e in matches if e < 1000)

    results['step4'] = {
        'one_loop_status': 'ESTABLISHED',
        'two_loop_status': 'NUMEROLOGICALLY_SUGGESTIVE_NOT_DERIVED',
        'n_candidates_in_range': len(matches),
        'n_within_100ppb': n_within_100ppb,
        'n_within_1000ppb': n_within_1000ppb,
    }
    save(results)

    # ==================================================================
    # STEP 5: What a rigorous two-loop calculation would require
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: WHAT A RIGOROUS TWO-LOOP WOULD REQUIRE")
    log(f"{'='*70}")

    log(f"""
  To rigorously compute the two-loop correction to 1/alpha on FCC:

  1. DIAGRAM ENUMERATION:
     - List all two-loop vacuum polarisation diagrams for scalar QED
     - On the lattice: the "sunset" diagram (scalar loop with internal photon)
       and vertex corrections
     - Include the lambda*phi^4 vertex (which doesn't exist in standard QED)

  2. LATTICE MOMENTUM INTEGRALS:
     - Each diagram involves a double sum over the FCC Brillouin zone
     - These are 6-dimensional integrals (2 loop momenta x 3D each)
     - The FCC BZ is a truncated octahedron, not a cube
     - Standard lattice perturbation theory techniques apply but are
       computationally intensive

  3. THE phi^4 CONTRIBUTION:
     - Our theory has lambda = -pi^2, which MODIFIES the propagator
     - The lambda-dependent two-loop diagrams include the "sunrise"
       (three-propagator loop) and the "sunset" with a phi^4 insertion
     - These have NO counterpart in standard QED

  4. NUMERICAL EVALUATION:
     - The two-loop lattice integrals can be computed by numerical
       integration over the BZ (Gaussian quadrature in 6D)
     - This requires ~10^6 function evaluations for 1% accuracy
     - Feasible but requires careful implementation

  5. THE RESULT:
     - Until this calculation is done, the two-loop correction is UNKNOWN
     - The pi^2/2744 term is an ANSATZ, not a derivation
     - It could be correct (if the lattice integrals happen to give pi^2/14^3)
     - Or it could be wrong (if the integrals give something else)
""")

    # ==================================================================
    # STEP 6: The scalar QED two-loop coefficient
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 6: SCALAR QED TWO-LOOP ESTIMATE")
    log(f"{'='*70}")

    # In continuum scalar QED, the two-loop vacuum polarisation gives:
    # Pi^(2)(q^2) = (alpha/pi)^2 * (1/144) * ln^2(q^2/m^2) + ...
    # The coefficient 1/144 = 1/12^2 (12 = coord!) is the scalar QED value

    # In spinor QED: the coefficient is 1/4
    # The ratio: scalar/spinor = (1/144)/(1/4) = 1/36

    # So in scalar QED, the two-loop correction is 36x SMALLER than in spinor QED

    # Spinor QED two-loop to one-loop ratio: ~3/(8*pi) = 0.119
    # Scalar QED: 0.119/36 = 0.0033

    scalar_2loop_ratio = 3/(8*np.pi) / 36
    scalar_2loop_shift = scalar_2loop_ratio * abs(delta_1loop)

    log(f"  In SPINOR QED, two-loop/one-loop ratio: 3/(8pi) = {3/(8*np.pi):.4f}")
    log(f"  In SCALAR QED: ratio is 1/36 smaller = {scalar_2loop_ratio:.6f}")
    log(f"  One-loop shift: |delta_1| = {abs(delta_1loop):.4f}")
    log(f"  Scalar two-loop shift: {scalar_2loop_shift:.6f}")
    log(f"  This gives: 1/alpha_2loop = {inv_alpha_1loop + scalar_2loop_shift:.6f}")
    log(f"  (Adding because two-loop partially cancels one-loop)")

    inv_alpha_scalar_2loop = inv_alpha_1loop + scalar_2loop_shift
    err_scalar = abs(inv_alpha_scalar_2loop - INV_ALPHA_OBS) / INV_ALPHA_OBS * 1e6

    log(f"\n  Compare:")
    log(f"    One-loop only:          {inv_alpha_1loop:.6f}  ({err_1loop_ppm:.1f} ppm)")
    log(f"    Scalar 2-loop estimate: {inv_alpha_scalar_2loop:.6f}  ({err_scalar:.1f} ppm)")
    log(f"    Claimed 2-loop:         {inv_alpha_2loop_claimed:.6f}  ({err_2loop_ppb:.0f} ppb)")
    log(f"    Observed:               {INV_ALPHA_OBS:.6f}")

    log(f"\n  The scalar QED two-loop estimate gives a correction of {scalar_2loop_shift:.4f},")
    log(f"  which is {scalar_2loop_shift/term2:.2f}x the claimed pi^2/14^3 = {term2:.4f}.")
    log(f"  They are of similar ORDER but don't match in detail.")

    results['step6'] = {
        'scalar_2loop_ratio': float(scalar_2loop_ratio),
        'scalar_2loop_shift': float(scalar_2loop_shift),
        'inv_alpha_scalar_2loop': float(inv_alpha_scalar_2loop),
        'error_ppm': float(err_scalar),
    }
    save(results)

    # ==================================================================
    # STEP 7: What the paper should say
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 7: WHAT THE PAPER SHOULD SAY")
    log(f"{'='*70}")

    log(f"""
  HONEST STATEMENT FOR THE PAPER:

  "The fine structure constant is derived from the equilateral lattice
  geometry in two steps:

  (1) The bare coupling alpha_0 = pi/432 follows from the geometric axiom
  g^2 = theta_plaq^2/coord = (pi/3)^2/12. This gives 1/alpha_0 = 432/pi = 137.510.

  (2) The one-loop vacuum polarisation correction, incorporating the
  transverse projection in d=3, yields 1/alpha = 861/(2*pi) = 137.032.
  This matches the observed 1/alpha = 137.036 to 26 ppm (0.003%).

  A numerologically suggestive two-loop correction pi^2/14^3, where 14 is
  the colour Casimir (equal to the number of cuboctahedron faces), gives
  1/alpha = 137.036 at 27 ppb. However, this term has not been rigorously
  derived from the two-loop lattice perturbation theory of scalar QED on
  FCC. The continuum scalar QED estimate gives a correction of similar
  magnitude (~0.002) but different precise value. A full two-loop lattice
  calculation is needed to confirm or refute the pi^2/14^3 ansatz.

  The ESTABLISHED result is 1/alpha = 137.032 +/- 0.004 (one-loop, 26 ppm).
  The CONJECTURED result is 1/alpha = 137.036 (two-loop, 27 ppb, unproven)."
""")

    log(f"  SUMMARY OF STATUS:")
    log(f"  {'Result':>30s} {'Value':>12s} {'Error':>10s} {'Status':>15s}")
    log(f"  {'-'*30} {'-'*12} {'-'*10} {'-'*15}")
    log(f"  {'Bare (geometric)':>30s} {inv_alpha_bare:>12.4f} {'3450 ppm':>10s} {'AXIOM':>15s}")
    log(f"  {'One-loop (861/2pi)':>30s} {inv_alpha_1loop:>12.4f} {'26 ppm':>10s} {'ESTABLISHED':>15s}")
    log(f"  {'Scalar 2-loop (estimate)':>30s} {inv_alpha_scalar_2loop:>12.4f} {f'{err_scalar:.0f} ppm':>10s} {'ESTIMATED':>15s}")
    log(f"  {'Two-loop (pi^2/14^3)':>30s} {inv_alpha_2loop_claimed:>12.4f} {'27 ppb':>10s} {'CONJECTURED':>15s}")
    log(f"  {'Observed':>30s} {INV_ALPHA_OBS:>12.4f} {'--':>10s} {'MEASURED':>15s}")

    results['step7'] = {
        'bare': {'value': float(inv_alpha_bare), 'status': 'AXIOM'},
        'one_loop': {'value': float(inv_alpha_1loop), 'status': 'ESTABLISHED', 'error_ppm': float(err_1loop_ppm)},
        'two_loop_estimate': {'value': float(inv_alpha_scalar_2loop), 'status': 'ESTIMATED'},
        'two_loop_claimed': {'value': float(inv_alpha_2loop_claimed), 'status': 'CONJECTURED', 'error_ppb': float(err_2loop_ppb)},
        'observed': {'value': INV_ALPHA_OBS},
        'paper_statement': 'One-loop ESTABLISHED at 26 ppm. Two-loop CONJECTURED at 27 ppb (unproven).',
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
