#!/usr/bin/env python3
"""
NULL HYPOTHESIS TEST for Phase 3 Vector Field Results
=====================================================
Tests whether 4 simultaneous particle mass ratio matches from 80 lattice
modes could arise by chance from random frequencies.

Null hypothesis: Random frequency sets with the same density and band
structure produce 4 simultaneous matches at the same precision.

If p < 0.001, the null hypothesis is rejected at 3-sigma significance.
"""

import numpy as np
from multiprocessing import Pool
import json
import time
from datetime import datetime
from scipy import stats

# ── Configuration ─────────────────────────────────────────────────────────

N_TRIALS = 10000
N_MODES = 80
FREQ_MIN = 0.13
FREQ_MAX = 0.89
N_WORKERS = 14

# Band definitions (from spin classification analysis)
BAND_A_MAX = 0.45   # scalar (spin-0) modes
BAND_B_MIN = 0.50   # vector (spin-1) modes
# Transition zone: 0.45-0.50 (available to both)

# Target ratios with the observed precision (0.003% = 3e-5)
TARGETS = {
    "down/up":       {"value": 2.136, "tolerance": 3e-5},
    "bottom/charm":  {"value": 3.266, "tolerance": 3e-5},
    "Higgs/W":       {"value": 1.556, "tolerance": 3e-5},
    "inv_muon/pion": {"value": 1.321, "tolerance": 3e-5},
}

# Band constraints (from spin classification):
# down/up: both frequencies in Band A (scalar-scalar)
# bottom/charm: both in Band A (scalar-scalar)
# Higgs/W: f1 in Band A, f2 in Band B (cross-band, scalar-vector)
# inv_muon/pion: any pair (no constraint)
BAND_RULES = {
    "down/up":       "AA",      # both in scalar band
    "bottom/charm":  "AA",      # both in scalar band
    "Higgs/W":       "AB",      # cross-band (scalar to vector)
    "inv_muon/pion": "any",     # any pair
}


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Band classification ───────────────────────────────────────────────────

def classify_freq(f):
    """Classify a frequency into band A (scalar), B (vector), or T (transition)."""
    if f <= BAND_A_MAX:
        return 'A'
    elif f >= BAND_B_MIN:
        return 'B'
    else:
        return 'T'  # transition zone


def in_band_A(f):
    """Frequency is in Band A (scalar) or transition zone."""
    return f <= BAND_B_MIN  # A or T


def in_band_B(f):
    """Frequency is in Band B (vector) or transition zone."""
    return f >= BAND_A_MAX  # B or T


# ── Single trial (worker function) ───────────────────────────────────────

def run_trial(seed):
    """
    Generate one random frequency set and check for ratio matches.
    Returns dict with per-ratio and combined results.
    """
    rng = np.random.RandomState(seed)
    freqs = np.sort(rng.uniform(FREQ_MIN, FREQ_MAX, size=N_MODES))

    # Pre-classify bands
    bands = np.array([classify_freq(f) for f in freqs])
    is_A_or_T = np.array([in_band_A(f) for f in freqs])
    is_B_or_T = np.array([in_band_B(f) for f in freqs])

    # Check each target ratio
    individual_constrained = {}
    individual_unconstrained = {}

    for name, spec in TARGETS.items():
        target = spec["value"]
        tol = spec["tolerance"]
        rule = BAND_RULES[name]

        found_constrained = False
        found_unconstrained = False

        for i in range(len(freqs)):
            if found_constrained and found_unconstrained:
                break
            for j in range(i + 1, len(freqs)):
                if freqs[i] < 1e-10:
                    continue
                ratio = freqs[j] / freqs[i]
                error = abs(ratio - target) / target

                if error < tol:
                    found_unconstrained = True

                    # Check band constraint
                    if rule == "AA":
                        if in_band_A(freqs[i]) and in_band_A(freqs[j]):
                            found_constrained = True
                    elif rule == "AB":
                        if (in_band_A(freqs[i]) and in_band_B(freqs[j])) or \
                           (in_band_B(freqs[i]) and in_band_A(freqs[j])):
                            found_constrained = True
                    elif rule == "any":
                        found_constrained = True

                    if found_constrained and found_unconstrained:
                        break

        individual_constrained[name] = found_constrained
        individual_unconstrained[name] = found_unconstrained

    all_4_constrained = all(individual_constrained.values())
    all_4_unconstrained = all(individual_unconstrained.values())

    return {
        "seed": seed,
        "individual_constrained": individual_constrained,
        "individual_unconstrained": individual_unconstrained,
        "all_4_constrained": all_4_constrained,
        "all_4_unconstrained": all_4_unconstrained,
    }


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    log("=" * 65)
    log("NULL HYPOTHESIS TEST — Phase 3 Vector Field")
    log("=" * 65)
    log(f"Trials: {N_TRIALS:,}")
    log(f"Modes per trial: {N_MODES}")
    log(f"Frequency range: [{FREQ_MIN}, {FREQ_MAX}]")
    log(f"Workers: {N_WORKERS}")
    log(f"Tolerance: {list(TARGETS.values())[0]['tolerance']:.1e} "
        f"(= {list(TARGETS.values())[0]['tolerance']*100:.4f}%)")
    log(f"Band A (scalar): f <= {BAND_A_MAX}")
    log(f"Band B (vector): f >= {BAND_B_MIN}")
    log(f"Transition zone: {BAND_A_MAX} < f < {BAND_B_MIN}")
    log("")
    log("Target ratios and band constraints:")
    for name, spec in TARGETS.items():
        rule = BAND_RULES[name]
        rule_desc = {"AA": "both scalar band", "AB": "cross-band (scalar+vector)",
                     "any": "any pair"}[rule]
        log(f"  {name:>20s}: {spec['value']:.3f} +/- {spec['tolerance']*100:.4f}%  "
            f"[{rule_desc}]")
    log("")

    # Generate seeds
    seeds = list(range(N_TRIALS))

    # Run with multiprocessing
    log(f"Running {N_TRIALS:,} trials on {N_WORKERS} workers...")
    t0 = time.time()

    pool = Pool(processes=N_WORKERS)
    results = list(pool.imap_unordered(run_trial, seeds, chunksize=100))
    pool.close()
    pool.join()

    elapsed = time.time() - t0
    log(f"Completed in {elapsed:.1f}s ({N_TRIALS/elapsed:.0f} trials/sec)")

    # ── Tally results ──
    log("")
    log("=" * 65)
    log("RESULTS")
    log("=" * 65)

    # Individual ratio counts
    counts_constrained = {name: 0 for name in TARGETS}
    counts_unconstrained = {name: 0 for name in TARGETS}
    all_4_constrained_count = 0
    all_4_unconstrained_count = 0

    for r in results:
        for name in TARGETS:
            if r["individual_constrained"][name]:
                counts_constrained[name] += 1
            if r["individual_unconstrained"][name]:
                counts_unconstrained[name] += 1
        if r["all_4_constrained"]:
            all_4_constrained_count += 1
        if r["all_4_unconstrained"]:
            all_4_unconstrained_count += 1

    # Print individual results
    log("")
    log("INDIVIDUAL RATIO MATCHES (per ratio, out of {:,} trials):".format(N_TRIALS))
    log(f"{'Ratio':>20s} {'Constrained':>15s} {'Unconstrained':>15s} {'Constraint':>25s}")
    log("-" * 80)
    for name in TARGETS:
        cc = counts_constrained[name]
        cu = counts_unconstrained[name]
        rule = BAND_RULES[name]
        rule_desc = {"AA": "both scalar", "AB": "cross-band", "any": "any"}[rule]
        log(f"{name:>20s} {cc:>10,} ({cc/N_TRIALS*100:>5.2f}%) "
            f"{cu:>10,} ({cu/N_TRIALS*100:>5.2f}%)  [{rule_desc}]")

    # Print combined results
    log("")
    log("SIMULTANEOUS 4-RATIO MATCHES:")
    log(f"  With band constraints:    {all_4_constrained_count:>6,} / {N_TRIALS:,} "
        f"= {all_4_constrained_count/N_TRIALS:.6f}")
    log(f"  Without band constraints: {all_4_unconstrained_count:>6,} / {N_TRIALS:,} "
        f"= {all_4_unconstrained_count/N_TRIALS:.6f}")

    # P-values and sigma
    log("")
    log("P-VALUES AND SIGNIFICANCE:")

    for label, count in [("Constrained", all_4_constrained_count),
                         ("Unconstrained", all_4_unconstrained_count)]:
        p_value = count / N_TRIALS
        # Upper bound using Wilson score interval
        if count == 0:
            # Upper bound: 3/N (rule of three)
            p_upper = 3.0 / N_TRIALS
            sigma = abs(stats.norm.ppf(p_upper / 2))
            log(f"  {label:>15s}: p = 0 (observed), p < {p_upper:.2e} (upper bound)")
            log(f"  {label:>15s}: significance > {sigma:.1f} sigma")
        else:
            p_upper = (count + 1.96 * np.sqrt(count)) / N_TRIALS  # approximate
            sigma = abs(stats.norm.ppf(p_value / 2)) if p_value > 0 else float('inf')
            log(f"  {label:>15s}: p = {p_value:.6f} ({count}/{N_TRIALS})")
            log(f"  {label:>15s}: significance = {sigma:.2f} sigma")

    # ── Independence check ──
    log("")
    log("INDEPENDENCE CHECK:")
    log("If ratios were independent, P(all 4) = product of individual P values:")
    p_ind_constrained = 1.0
    p_ind_unconstrained = 1.0
    for name in TARGETS:
        pc = max(counts_constrained[name], 1) / N_TRIALS
        pu = max(counts_unconstrained[name], 1) / N_TRIALS
        p_ind_constrained *= pc
        p_ind_unconstrained *= pu
    log(f"  Constrained independent estimate:   {p_ind_constrained:.2e}")
    log(f"  Unconstrained independent estimate:  {p_ind_unconstrained:.2e}")
    log(f"  Observed constrained:                {all_4_constrained_count/N_TRIALS:.2e}")
    log(f"  Observed unconstrained:              {all_4_unconstrained_count/N_TRIALS:.2e}")

    # ── Summary ──
    log("")
    log("=" * 65)
    log("CONCLUSION")
    log("=" * 65)

    if all_4_constrained_count == 0:
        log(f"ZERO random sets matched all 4 ratios with band constraints")
        log(f"in {N_TRIALS:,} trials.")
        log(f"Upper bound p-value: < {3.0/N_TRIALS:.2e}")
        sigma_lower = abs(stats.norm.ppf(3.0 / N_TRIALS / 2))
        log(f"Significance: > {sigma_lower:.1f} sigma")
        log(f"The null hypothesis (accidental matching) is REJECTED.")
    else:
        p = all_4_constrained_count / N_TRIALS
        sig = abs(stats.norm.ppf(p / 2))
        if p < 0.001:
            log(f"p = {p:.6f}, significance = {sig:.2f} sigma")
            log(f"The null hypothesis is REJECTED at p < 0.001.")
        elif p < 0.05:
            log(f"p = {p:.6f}, significance = {sig:.2f} sigma")
            log(f"The null hypothesis is REJECTED at p < 0.05 (but not 0.001).")
        else:
            log(f"p = {p:.6f}, significance = {sig:.2f} sigma")
            log(f"The null hypothesis CANNOT be rejected.")

    # ── Save results ──
    output = {
        "metadata": {
            "date": datetime.now().isoformat(),
            "test_type": "null_hypothesis",
            "n_trials": N_TRIALS,
            "n_modes": N_MODES,
            "freq_range": [FREQ_MIN, FREQ_MAX],
            "tolerance": list(TARGETS.values())[0]["tolerance"],
            "band_A_max": BAND_A_MAX,
            "band_B_min": BAND_B_MIN,
            "elapsed_seconds": round(elapsed, 1),
        },
        "targets": {name: {"value": s["value"], "tolerance": s["tolerance"],
                           "band_rule": BAND_RULES[name]}
                    for name, s in TARGETS.items()},
        "individual_results": {
            name: {
                "constrained_matches": counts_constrained[name],
                "unconstrained_matches": counts_unconstrained[name],
                "constrained_rate": counts_constrained[name] / N_TRIALS,
                "unconstrained_rate": counts_unconstrained[name] / N_TRIALS,
            }
            for name in TARGETS
        },
        "combined_results": {
            "all_4_constrained": all_4_constrained_count,
            "all_4_unconstrained": all_4_unconstrained_count,
            "p_value_constrained": all_4_constrained_count / N_TRIALS,
            "p_value_unconstrained": all_4_unconstrained_count / N_TRIALS,
            "p_upper_constrained": 3.0 / N_TRIALS if all_4_constrained_count == 0
                                   else (all_4_constrained_count + 1) / N_TRIALS,
            "sigma_lower_bound_constrained": float(abs(stats.norm.ppf(
                3.0 / N_TRIALS / 2))) if all_4_constrained_count == 0 else
                float(abs(stats.norm.ppf(all_4_constrained_count / N_TRIALS / 2))),
        },
        "independence_check": {
            "product_individual_constrained": p_ind_constrained,
            "product_individual_unconstrained": p_ind_unconstrained,
        },
    }

    out_path = "results/null_hypothesis_test.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
