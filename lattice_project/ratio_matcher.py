"""Particle mass ratio matching and Koide formula verification."""

import numpy as np
from itertools import combinations

# Known particle mass ratios (targets)
TARGET_RATIOS = {
    "down/up": 2.136,
    "bottom/charm": 3.266,
    "charm/strange": 13.47,
    "strange/down": 20.21,
    "top/bottom": 41.41,
    "strange/up": 43.18,
    "W/proton": 85.67,
    "muon/electron": 206.77,
    "charm/up": 581.8,
    "proton/electron": 1836.15,
    "tau/electron": 3477.2,
}

# Koide formula target: (me + mmu + mtau) / (sqrt(me) + sqrt(mmu) + sqrt(mtau))^2 = 2/3
KOIDE_TARGET = 2.0 / 3.0  # 0.666666...


def score_ratios(stable_modes, targets=None, max_error=0.10):
    """
    Score how well lattice frequency ratios match target particle mass ratios.

    Computes all pairwise frequency ratios from stable modes and checks each
    against the target table. A match is counted if the relative error < max_error (10%).

    Args:
        stable_modes: list of (freq, amp, consistency) tuples
        targets: dict of {name: ratio_value}, defaults to TARGET_RATIOS
        max_error: maximum relative error for a match (0.10 = 10%)

    Returns:
        matches: list of dicts with keys:
            name, target, measured, error, f1, f2
    """
    if targets is None:
        targets = TARGET_RATIOS

    # Extract frequencies above noise floor
    freqs = sorted([float(f) for f, a, c in stable_modes if f > 0.001])

    matches = []
    seen = set()  # avoid duplicate matches for the same target

    for i in range(len(freqs)):
        for j in range(i + 1, len(freqs)):
            ratio = freqs[j] / freqs[i]
            for name, target in targets.items():
                error = abs(ratio - target) / target
                if error < max_error:
                    # Keep best match per target
                    key = name
                    match = {
                        "name": name,
                        "target": float(target),
                        "measured": float(ratio),
                        "error": float(error),
                        "f1": float(freqs[i]),
                        "f2": float(freqs[j]),
                    }
                    if key not in seen:
                        matches.append(match)
                        seen.add(key)
                    else:
                        # Replace if this match has smaller error
                        for k, existing in enumerate(matches):
                            if existing["name"] == name and error < existing["error"]:
                                matches[k] = match
                                break

    # Sort by error (best matches first)
    matches.sort(key=lambda m: m["error"])
    return matches


def check_koide(stable_modes, tolerance=0.01):
    """
    Check all triplets of stable frequencies for the Koide formula.

    Koide formula: (f1 + f2 + f3) / (sqrt(f1) + sqrt(f2) + sqrt(f3))^2 = 2/3

    Args:
        stable_modes: list of (freq, amp, consistency) tuples
        tolerance: maximum absolute deviation from 2/3

    Returns:
        koide_triplets: list of dicts with keys:
            f1, f2, f3, koide, error
    """
    freqs = sorted([float(f) for f, a, c in stable_modes if f > 0.001])

    if len(freqs) < 3:
        return []

    koide_triplets = []

    for f1, f2, f3 in combinations(freqs, 3):
        sqrt_sum = np.sqrt(f1) + np.sqrt(f2) + np.sqrt(f3)
        if sqrt_sum < 1e-15:
            continue
        koide = (f1 + f2 + f3) / (sqrt_sum ** 2)
        error = abs(koide - KOIDE_TARGET)
        if error < tolerance:
            koide_triplets.append({
                "f1": float(f1),
                "f2": float(f2),
                "f3": float(f3),
                "koide": float(koide),
                "error": float(error),
            })

    # Sort by error (best first)
    koide_triplets.sort(key=lambda k: k["error"])
    return koide_triplets
