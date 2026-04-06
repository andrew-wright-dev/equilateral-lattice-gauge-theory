#!/usr/bin/env python3
"""Look-elsewhere analysis for Casimir mass ratio matches."""

import numpy as np
from scipy import stats
from itertools import combinations_with_replacement, product
import json, os
from datetime import datetime

def log(msg): print(msg, flush=True)

pi = np.pi
alpha_inv = 861 / (2 * pi)
sqrt2 = np.sqrt(2)

log("=" * 65)
log("LOOK-ELSEWHERE ANALYSIS")
log("=" * 65)
os.makedirs("results", exist_ok=True)

# ===================================================================
log("\nSTEP 1: GENERATE CANDIDATE EXPRESSION POOL")
log("=" * 50)

# Building blocks
blocks = {
    '14': 14, '6': 6, '20': 20, '3': 3, '2': 2, '8': 8, '12': 12,
    'sqrt2': sqrt2, 'pi': pi, '1/a': alpha_inv, '1': 1, '4': 4,
    '15': 15, '24': 24, '36': 36, '432': 432, '861': 861,
}

# Generate expressions with 1, 2, or 3 building blocks and basic operations
candidates = set()
candidate_formulas = {}

# Single values
for name, val in blocks.items():
    if 1 <= val <= 10000:
        candidates.add(round(val, 6))
        candidate_formulas[round(val, 6)] = name
    if val > 0:
        v2 = val**2
        if 1 <= v2 <= 10000:
            candidates.add(round(v2, 6))
            candidate_formulas[round(v2, 6)] = f"{name}^2"
        vs = val**0.5
        if 1 <= vs <= 10000:
            candidates.add(round(vs, 6))
            candidate_formulas[round(vs, 6)] = f"sqrt({name})"

# Two building blocks: a op b
block_list = list(blocks.items())
for (n1, v1), (n2, v2) in product(block_list, repeat=2):
    for op_name, op_func in [('+', lambda a,b: a+b), ('-', lambda a,b: a-b),
                              ('*', lambda a,b: a*b), ('/', lambda a,b: a/b if b!=0 else 0)]:
        try:
            val = op_func(v1, v2)
            if 1 <= val <= 10000 and not np.isnan(val) and not np.isinf(val):
                rv = round(val, 6)
                candidates.add(rv)
                if rv not in candidate_formulas:
                    candidate_formulas[rv] = f"{n1}{op_name}{n2}"
        except:
            pass

# Three building blocks: (a op b) op c
for (n1, v1), (n2, v2), (n3, v3) in product(block_list, repeat=3):
    for (op1_n, op1), (op2_n, op2) in product(
            [('+',lambda a,b:a+b),('-',lambda a,b:a-b),
             ('*',lambda a,b:a*b),('/',lambda a,b:a/b if b!=0 else 0)], repeat=2):
        try:
            val = op2(op1(v1, v2), v3)
            if 1 <= val <= 10000 and not np.isnan(val) and not np.isinf(val):
                rv = round(val, 4)
                candidates.add(rv)
                if rv not in candidate_formulas:
                    candidate_formulas[rv] = f"({n1}{op1_n}{n2}){op2_n}{n3}"
        except:
            pass

# Also add specific compound expressions
special = [
    ("(3/2)/alpha", (3/2)/alpha_inv * alpha_inv**2),  # wait, (3/2)/alpha = (3/2)*alpha_inv
    ("(3/2)*1/a", 1.5 * alpha_inv),
    ("3*14^2", 3*196),
    ("3*(14+1)", 45),
    ("12*sqrt2", 12*sqrt2),
]
for name, val in special:
    if 1 <= val <= 10000:
        rv = round(val, 6)
        candidates.add(rv)
        candidate_formulas[rv] = name

N_candidates = len(candidates)
candidate_list = sorted(candidates)
log(f"  Building blocks: {len(blocks)}")
log(f"  Total candidate expressions in [1, 10000]: {N_candidates}")
log(f"  Sample values: {sorted(candidate_list)[:10]}...")
log(f"  ...{sorted(candidate_list)[-10:]}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 2: TARGETS")
log("=" * 50)

targets = {
    's/d': (20.0, 3.0),
    'c/u': (588.0, 50.0),
    'b/s': (44.75, 3.0),
    'mu/e': (206.768, 0.1),
    't/c': (136.03, 1.5),
    'tau/mu': (16.817, 0.01),
}

log(f"  6 within-family mass ratios:")
for name, (val, err) in targets.items():
    log(f"    {name:>6}: {val:.3f} +/- {err:.3f}")

# For each target, find best match in candidate pool
log(f"\n  Best matches from candidate pool:")
our_errors = []
for name, (target_val, _) in targets.items():
    best_err = float('inf')
    best_match = 0
    best_formula = ""
    for cand in candidate_list:
        err = abs(cand - target_val) / target_val
        if err < best_err:
            best_err = err
            best_match = cand
            best_formula = candidate_formulas.get(round(cand, 6),
                           candidate_formulas.get(round(cand, 4), "?"))
    our_errors.append(best_err * 100)
    log(f"    {name:>6}: target={target_val:.3f}, match={best_match:.3f} "
        f"({best_formula}), error={best_err*100:.3f}%")

max_error = max(our_errors)
log(f"\n  Maximum error across 6 matches: {max_error:.3f}%")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 3: MONTE CARLO — RANDOM MATCHING")
log("=" * 50)

N_TRIALS = 100000
threshold = max_error / 100  # our worst match as the threshold

log(f"  Trials: {N_TRIALS}")
log(f"  Threshold: {threshold*100:.3f}% (our worst match)")
log(f"  Drawing 6 random targets log-uniform in [1, 10000]")

rng = np.random.RandomState(42)

# For each candidate, pre-compute for fast matching
cand_array = np.array(candidate_list)

counts = {k: 0 for k in range(7)}  # counts[k] = number of trials with k matches

for trial in range(N_TRIALS):
    # Draw 6 log-uniform random values in [1, 10000]
    log_targets = rng.uniform(0, 4, 6)  # log10 in [0, 4] -> [1, 10000]
    random_targets = 10**log_targets

    n_matches = 0
    for rt in random_targets:
        # Find closest candidate
        idx = np.searchsorted(cand_array, rt)
        best_err = float('inf')
        for ii in [max(idx-1, 0), min(idx, len(cand_array)-1)]:
            err = abs(cand_array[ii] - rt) / rt
            if err < best_err:
                best_err = err
        if best_err < threshold:
            n_matches += 1

    counts[n_matches] += 1

log(f"\n  Results ({N_TRIALS} trials, random log-uniform targets):")
log(f"  {'Matches':>8} {'Count':>8} {'Fraction':>12}")
log(f"  {'-'*30}")
for k in range(7):
    frac = counts[k] / N_TRIALS
    log(f"  {k:>8} {counts[k]:>8} {frac:>12.6f}")

p_6 = counts[6] / N_TRIALS
p_5plus = (counts[5] + counts[6]) / N_TRIALS
log(f"\n  P(6/6 matches) = {p_6:.6f} = {counts[6]}/{N_TRIALS}")
log(f"  P(5+/6 matches) = {p_5plus:.6f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 4: COMPARE TO OUR RESULTS")
log("=" * 50)

if p_6 > 0:
    sigma_6 = abs(stats.norm.ppf(p_6/2))
    log(f"  Our result: 6/6 matches within {max_error:.2f}%")
    log(f"  p-value: {p_6:.6f}")
    log(f"  Sigma: {sigma_6:.2f}")
else:
    # Upper bound using rule of 3
    p_upper = 3.0 / N_TRIALS
    sigma_lower = abs(stats.norm.ppf(p_upper/2))
    log(f"  Our result: 6/6 matches within {max_error:.2f}%")
    log(f"  p-value: 0 observed (upper bound < {p_upper:.2e})")
    log(f"  Sigma: > {sigma_lower:.1f}")
    p_6 = p_upper  # for summary
    sigma_6 = sigma_lower

# ===================================================================
log(f"\n{'='*65}")
log("STEP 5: SM MASS RATIO DISTRIBUTION")
log("=" * 50)

# All 9 charged fermion masses (MeV)
masses = [0.511, 2.16, 4.67, 93.4, 105.658, 1270, 1776.86, 4180, 172760]
all_ratios = []
for i in range(len(masses)):
    for j in range(i+1, len(masses)):
        all_ratios.append(masses[j] / masses[i])
all_ratios = sorted(all_ratios)

log(f"  45 mass ratios from 9 charged fermions:")
log(f"  Range: {all_ratios[0]:.2f} to {all_ratios[-1]:.2f}")
log(f"  Our 6 targets are a SPECIFIC subset (within-family, adjacent generations)")

N_TRIALS_SM = 100000
counts_sm = {k: 0 for k in range(7)}

for trial in range(N_TRIALS_SM):
    # Draw 6 random ratios from the 45
    chosen = rng.choice(all_ratios, size=6, replace=False)

    n_matches = 0
    for rt in chosen:
        if rt < 1 or rt > 10000: continue
        idx = np.searchsorted(cand_array, rt)
        best_err = float('inf')
        for ii in [max(idx-1, 0), min(idx, len(cand_array)-1)]:
            err = abs(cand_array[ii] - rt) / rt
            if err < best_err:
                best_err = err
        if best_err < threshold:
            n_matches += 1

    counts_sm[n_matches] += 1

log(f"\n  Results ({N_TRIALS_SM} trials, random SM mass ratios):")
log(f"  {'Matches':>8} {'Count':>8} {'Fraction':>12}")
log(f"  {'-'*30}")
for k in range(7):
    frac = counts_sm[k] / N_TRIALS_SM
    log(f"  {k:>8} {counts_sm[k]:>8} {frac:>12.6f}")

p_6_sm = counts_sm[6] / N_TRIALS_SM
if p_6_sm > 0:
    sigma_6_sm = abs(stats.norm.ppf(p_6_sm/2))
else:
    p_6_sm = 3.0 / N_TRIALS_SM
    sigma_6_sm = abs(stats.norm.ppf(p_6_sm/2))

log(f"\n  P(6/6 from SM ratios) = {counts_sm[6]}/{N_TRIALS_SM} = {counts_sm[6]/N_TRIALS_SM:.6f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 6: SUMMARY")
log("=" * 50)

log(f"""
  EXPRESSION POOL SIZE: {N_candidates} candidate values
  (from {len(blocks)} building blocks with up to 3 terms and 2 operations)

  OUR RESULT: 6/6 within-family mass ratios match at < {max_error:.2f}%

  NULL HYPOTHESIS TESTS:

  Test 1 (random targets, log-uniform [1, 10000]):
    P(6/6 within {max_error:.2f}%) = {p_6:.2e}
    Sigma: {sigma_6:.1f}

  Test 2 (random SM mass ratios):
    P(6/6 within {max_error:.2f}%) = {counts_sm[6]/N_TRIALS_SM:.2e}
    Sigma: {'>{:.1f}'.format(sigma_6_sm) if counts_sm[6]==0 else '{:.1f}'.format(sigma_6_sm)}

  INTERPRETATION:
""")

if sigma_6 > 5:
    log(f"  EXCEEDS 5 SIGMA. The probability of 6/6 matches by chance is < {p_6:.2e}.")
    log(f"  The matches are statistically significant beyond discovery threshold.")
elif sigma_6 > 3:
    log(f"  EXCEEDS 3 SIGMA (evidence level). p = {p_6:.2e}.")
    log(f"  Suggestive but not conclusive.")
else:
    log(f"  BELOW 3 SIGMA. p = {p_6:.2e}.")
    log(f"  Could plausibly be chance with a large enough expression pool.")

log(f"\n  CRITICAL CAVEAT:")
log(f"  The expression pool ({N_candidates} values) is LARGE.")
log(f"  With {N_candidates} candidates, the chance of matching any single")
log(f"  target within {max_error:.1f}% is roughly {N_candidates}*2*{max_error/100:.3f} = "
    f"{N_candidates*2*max_error/100:.1f}%")
log(f"  (density of candidates * tolerance window)")
log(f"  The significance comes from ALL 6 matching simultaneously.")

# Save
output = {
    "metadata": {"date": datetime.now().isoformat()},
    "pool_size": N_candidates,
    "threshold_pct": float(max_error),
    "random_test": {
        "n_trials": N_TRIALS,
        "counts": {str(k): v for k, v in counts.items()},
        "p_6_of_6": float(p_6),
        "sigma": float(sigma_6),
    },
    "sm_test": {
        "n_trials": N_TRIALS_SM,
        "counts": {str(k): v for k, v in counts_sm.items()},
        "p_6_of_6": float(counts_sm[6] / N_TRIALS_SM),
    },
}
with open("results/look_elsewhere_analysis.json", "w") as f:
    json.dump(output, f, indent=2)
log("\nSaved to results/look_elsewhere_analysis.json")
