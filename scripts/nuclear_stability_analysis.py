#!/usr/bin/env python3
"""
Nuclear Stability Analysis — FCC Lattice Geometry Connections
=============================================================
Exploratory data analysis: search for ratios and relationships between
nuclear stability data and FCC lattice geometric constants.

Uses hardcoded nuclear data for all ~290 stable nuclides (Z=1..83)
plus key long-lived radioactive isotopes (Th-232, U-235, U-238, etc.).
Binding energies from AME2020 evaluation.
"""

import numpy as np
from scipy.optimize import curve_fit
import json, os, math
from datetime import datetime
from collections import defaultdict


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# PART 1: NUCLEAR DATA
# =====================================================================
# Format: (Z, A, B/A in MeV, half_life in seconds or None for stable)
# B/A values from AME2020 / NUBASE2020 evaluation
# Half-lives: None = stable, value = seconds

HOUR = 3600.0
DAY = 86400.0
YEAR = 365.25 * DAY
GYR = 1e9 * YEAR

# fmt: off
NUCLIDE_DATA = [
    # Z=1 Hydrogen
    (1, 1, 0.000, None),      # H-1 (proton BE=0 by convention)
    (1, 2, 1.112, None),      # H-2 (deuterium)
    # Z=2 Helium
    (2, 3, 2.573, None),      # He-3
    (2, 4, 7.074, None),      # He-4
    # Z=3 Lithium
    (3, 6, 5.332, None),
    (3, 7, 5.606, None),
    # Z=4 Beryllium
    (4, 9, 6.463, None),
    # Z=5 Boron
    (5, 10, 6.475, None),
    (5, 11, 6.928, None),
    # Z=6 Carbon
    (6, 12, 7.680, None),
    (6, 13, 7.470, None),
    (6, 14, 7.520, 5730*YEAR),   # C-14 (long-lived)
    # Z=7 Nitrogen
    (7, 14, 7.476, None),
    (7, 15, 7.699, None),
    # Z=8 Oxygen
    (8, 16, 7.976, None),
    (8, 17, 7.751, None),
    (8, 18, 7.767, None),
    # Z=9 Fluorine
    (9, 19, 7.779, None),
    # Z=10 Neon
    (10, 20, 8.032, None),
    (10, 21, 7.972, None),
    (10, 22, 8.081, None),
    # Z=11 Sodium
    (11, 23, 8.112, None),
    # Z=12 Magnesium
    (12, 24, 8.261, None),
    (12, 25, 8.223, None),
    (12, 26, 8.334, None),
    # Z=13 Aluminium
    (13, 27, 8.332, None),
    # Z=14 Silicon
    (14, 28, 8.448, None),
    (14, 29, 8.449, None),
    (14, 30, 8.521, None),
    # Z=15 Phosphorus
    (15, 31, 8.481, None),
    # Z=16 Sulfur
    (16, 32, 8.493, None),
    (16, 33, 8.498, None),
    (16, 34, 8.584, None),
    (16, 36, 8.575, None),
    # Z=17 Chlorine
    (17, 35, 8.520, None),
    (17, 37, 8.570, None),
    # Z=18 Argon
    (18, 36, 8.520, None),
    (18, 38, 8.614, None),
    (18, 40, 8.595, None),
    # Z=19 Potassium
    (19, 39, 8.557, None),
    (19, 40, 8.538, 1.248e9*YEAR),  # K-40
    (19, 41, 8.576, None),
    # Z=20 Calcium
    (20, 40, 8.551, None),
    (20, 42, 8.617, None),
    (20, 43, 8.601, None),
    (20, 44, 8.658, None),
    (20, 46, 8.669, None),
    (20, 48, 8.666, 6.4e19*YEAR),  # Ca-48 (double beta)
    # Z=21 Scandium
    (21, 45, 8.619, None),
    # Z=22 Titanium
    (22, 46, 8.656, None),
    (22, 47, 8.661, None),
    (22, 48, 8.723, None),
    (22, 49, 8.711, None),
    (22, 50, 8.756, None),
    # Z=23 Vanadium
    (23, 50, 8.696, 1.5e17*YEAR),  # V-50
    (23, 51, 8.742, None),
    # Z=24 Chromium
    (24, 50, 8.701, None),
    (24, 52, 8.776, None),
    (24, 53, 8.760, None),
    (24, 54, 8.778, None),
    # Z=25 Manganese
    (25, 55, 8.765, None),
    # Z=26 Iron
    (26, 54, 8.736, None),
    (26, 56, 8.790, None),     # Fe-56: maximum B/A
    (26, 57, 8.770, None),
    (26, 58, 8.792, None),
    # Z=27 Cobalt
    (27, 59, 8.768, None),
    # Z=28 Nickel
    (28, 58, 8.732, None),
    (28, 60, 8.781, None),
    (28, 61, 8.765, None),
    (28, 62, 8.795, None),     # Ni-62: true maximum B/A
    (28, 64, 8.777, None),
    # Z=29 Copper
    (29, 63, 8.752, None),
    (29, 65, 8.757, None),
    # Z=30 Zinc
    (30, 64, 8.736, None),
    (30, 66, 8.760, None),
    (30, 67, 8.735, None),
    (30, 68, 8.768, None),
    (30, 70, 8.730, None),
    # Z=31 Gallium
    (31, 69, 8.724, None),
    (31, 71, 8.718, None),
    # Z=32 Germanium
    (32, 70, 8.711, None),
    (32, 72, 8.732, None),
    (32, 73, 8.706, None),
    (32, 74, 8.734, None),
    (32, 76, 8.706, 1.8e21*YEAR),  # Ge-76
    # Z=33 Arsenic
    (33, 75, 8.701, None),
    # Z=34 Selenium
    (34, 74, 8.690, None),
    (34, 76, 8.711, None),
    (34, 77, 8.686, None),
    (34, 78, 8.717, None),
    (34, 80, 8.711, None),
    (34, 82, 8.672, 8.7e19*YEAR),  # Se-82
    # Z=35 Bromine
    (35, 79, 8.695, None),
    (35, 81, 8.696, None),
    # Z=36 Krypton
    (36, 78, 8.670, None),
    (36, 80, 8.698, None),
    (36, 82, 8.712, None),
    (36, 83, 8.694, None),
    (36, 84, 8.717, None),
    (36, 86, 8.712, None),
    # Z=37 Rubidium
    (37, 85, 8.697, None),
    (37, 87, 8.711, 4.97e10*YEAR),  # Rb-87
    # Z=38 Strontium
    (38, 84, 8.676, None),
    (38, 86, 8.708, None),
    (38, 87, 8.700, None),
    (38, 88, 8.733, None),
    # Z=39 Yttrium
    (39, 89, 8.714, None),
    # Z=40 Zirconium
    (40, 90, 8.710, None),
    (40, 91, 8.694, None),
    (40, 92, 8.695, None),
    (40, 94, 8.667, None),
    (40, 96, 8.635, 2.0e19*YEAR),  # Zr-96
    # Z=41 Niobium
    (41, 93, 8.664, None),
    # Z=42 Molybdenum
    (42, 92, 8.658, None),
    (42, 94, 8.665, None),
    (42, 95, 8.649, None),
    (42, 96, 8.654, None),
    (42, 97, 8.635, None),
    (42, 98, 8.636, None),
    (42, 100, 8.604, 7.1e18*YEAR),  # Mo-100
    # Z=43 Technetium — no stable isotopes; skip
    # Z=44 Ruthenium
    (44, 96, 8.630, None),
    (44, 98, 8.622, None),
    (44, 99, 8.608, None),
    (44, 100, 8.620, None),
    (44, 101, 8.601, None),
    (44, 102, 8.607, None),
    (44, 104, 8.578, None),
    # Z=45 Rhodium
    (45, 103, 8.584, None),
    # Z=46 Palladium
    (46, 102, 8.571, None),
    (46, 104, 8.573, None),
    (46, 105, 8.556, None),
    (46, 106, 8.563, None),
    (46, 108, 8.547, None),
    (46, 110, 8.525, None),
    # Z=47 Silver
    (47, 107, 8.544, None),
    (47, 109, 8.532, None),
    # Z=48 Cadmium
    (48, 106, 8.539, None),
    (48, 108, 8.537, None),
    (48, 110, 8.531, None),
    (48, 111, 8.519, None),
    (48, 112, 8.525, None),
    (48, 113, 8.514, 7.7e15*YEAR),  # Cd-113
    (48, 114, 8.519, None),
    (48, 116, 8.498, 3.1e19*YEAR),  # Cd-116
    # Z=49 Indium
    (49, 113, 8.523, None),
    (49, 115, 8.517, 4.4e14*YEAR),  # In-115
    # Z=50 Tin
    (50, 112, 8.514, None),
    (50, 114, 8.523, None),
    (50, 115, 8.514, None),
    (50, 116, 8.523, None),
    (50, 117, 8.510, None),
    (50, 118, 8.517, None),
    (50, 119, 8.500, None),
    (50, 120, 8.505, None),
    (50, 122, 8.483, None),
    (50, 124, 8.457, None),
    # Z=51 Antimony
    (51, 121, 8.484, None),
    (51, 123, 8.472, None),
    # Z=52 Tellurium
    (52, 120, 8.477, None),
    (52, 122, 8.478, None),
    (52, 123, 8.464, None),
    (52, 124, 8.474, None),
    (52, 125, 8.457, None),
    (52, 126, 8.462, None),
    (52, 128, 8.439, 2.2e24*YEAR),  # Te-128
    (52, 130, 8.410, 7.9e20*YEAR),  # Te-130
    # Z=53 Iodine
    (53, 127, 8.446, None),
    # Z=54 Xenon
    (54, 124, 8.443, 1.8e22*YEAR),  # Xe-124
    (54, 126, 8.446, None),
    (54, 128, 8.444, None),
    (54, 129, 8.432, None),
    (54, 130, 8.438, None),
    (54, 131, 8.424, None),
    (54, 132, 8.428, None),
    (54, 134, 8.410, None),
    (54, 136, 8.388, 2.2e21*YEAR),  # Xe-136
    # Z=55 Caesium
    (55, 133, 8.410, None),
    (55, 135, 8.401, 2.3e6*YEAR),   # Cs-135
    # Z=56 Barium
    (56, 130, 8.413, None),
    (56, 132, 8.414, None),
    (56, 134, 8.411, None),
    (56, 135, 8.399, None),
    (56, 136, 8.403, None),
    (56, 137, 8.388, None),
    (56, 138, 8.394, None),
    # Z=57 Lanthanum
    (57, 138, 8.376, 1.02e11*YEAR),  # La-138
    (57, 139, 8.378, None),
    # Z=58 Cerium
    (58, 136, 8.372, None),
    (58, 138, 8.376, None),
    (58, 140, 8.376, None),
    (58, 142, 8.355, 5.0e16*YEAR),  # Ce-142
    # Z=59 Praseodymium
    (59, 141, 8.354, None),
    # Z=60 Neodymium
    (60, 142, 8.346, None),
    (60, 143, 8.331, None),
    (60, 144, 8.327, 2.29e15*YEAR),  # Nd-144
    (60, 145, 8.309, None),
    (60, 146, 8.308, None),
    (60, 148, 8.279, None),
    (60, 150, 8.245, 7.9e18*YEAR),  # Nd-150
    # Z=61 Promethium — no stable isotopes; skip
    # Z=62 Samarium
    (62, 144, 8.302, None),
    (62, 147, 8.260, 1.06e11*YEAR),  # Sm-147
    (62, 148, 8.258, 7.0e15*YEAR),   # Sm-148
    (62, 149, 8.239, None),
    (62, 150, 8.244, None),
    (62, 152, 8.225, None),
    (62, 154, 8.199, None),
    # Z=63 Europium
    (63, 151, 8.216, None),
    (63, 153, 8.203, None),
    # Z=64 Gadolinium
    (64, 152, 8.207, 1.08e14*YEAR),  # Gd-152
    (64, 154, 8.199, None),
    (64, 155, 8.180, None),
    (64, 156, 8.186, None),
    (64, 157, 8.168, None),
    (64, 158, 8.173, None),
    (64, 160, 8.151, None),
    # Z=65 Terbium
    (65, 159, 8.153, None),
    # Z=66 Dysprosium
    (66, 156, 8.148, None),
    (66, 158, 8.145, None),
    (66, 160, 8.142, None),
    (66, 161, 8.126, None),
    (66, 162, 8.133, None),
    (66, 163, 8.117, None),
    (66, 164, 8.122, None),
    # Z=67 Holmium
    (67, 165, 8.108, None),
    # Z=68 Erbium
    (68, 162, 8.106, None),
    (68, 164, 8.103, None),
    (68, 166, 8.099, None),
    (68, 167, 8.083, None),
    (68, 168, 8.088, None),
    (68, 170, 8.069, None),
    # Z=69 Thulium
    (69, 169, 8.069, None),
    # Z=70 Ytterbium
    (70, 168, 8.063, None),
    (70, 170, 8.061, None),
    (70, 171, 8.045, None),
    (70, 172, 8.050, None),
    (70, 173, 8.035, None),
    (70, 174, 8.039, None),
    (70, 176, 8.018, None),
    # Z=71 Lutetium
    (71, 175, 8.025, None),
    (71, 176, 8.014, 3.76e10*YEAR),  # Lu-176
    # Z=72 Hafnium
    (72, 174, 8.017, 2.0e15*YEAR),   # Hf-174
    (72, 176, 8.013, None),
    (72, 177, 7.998, None),
    (72, 178, 8.002, None),
    (72, 179, 7.988, None),
    (72, 180, 7.991, None),
    # Z=73 Tantalum
    (73, 180, 7.980, 4.5e16*YEAR),   # Ta-180m
    (73, 181, 7.976, None),
    # Z=74 Tungsten
    (74, 180, 7.973, 1.8e18*YEAR),   # W-180
    (74, 182, 7.971, None),
    (74, 183, 7.957, None),
    (74, 184, 7.962, None),
    (74, 186, 7.943, None),
    # Z=75 Rhenium
    (75, 185, 7.946, None),
    (75, 187, 7.937, 4.12e10*YEAR),  # Re-187
    # Z=76 Osmium
    (76, 184, 7.940, None),
    (76, 186, 7.932, 2.0e15*YEAR),   # Os-186
    (76, 187, 7.919, None),
    (76, 188, 7.926, None),
    (76, 189, 7.912, None),
    (76, 190, 7.918, None),
    (76, 192, 7.905, None),
    # Z=77 Iridium
    (77, 191, 7.904, None),
    (77, 193, 7.896, None),
    # Z=78 Platinum
    (78, 190, 7.899, 4.5e11*YEAR),   # Pt-190
    (78, 192, 7.893, None),
    (78, 194, 7.888, None),
    (78, 195, 7.876, None),
    (78, 196, 7.879, None),
    (78, 198, 7.862, None),
    # Z=79 Gold
    (79, 197, 7.869, None),
    # Z=80 Mercury
    (80, 196, 7.866, None),
    (80, 198, 7.861, None),
    (80, 199, 7.848, None),
    (80, 200, 7.854, None),
    (80, 201, 7.840, None),
    (80, 202, 7.845, None),
    (80, 204, 7.828, None),
    # Z=81 Thallium
    (81, 203, 7.831, None),
    (81, 205, 7.822, None),
    # Z=82 Lead
    (82, 204, 7.827, None),
    (82, 206, 7.825, None),
    (82, 207, 7.810, None),
    (82, 208, 7.868, None),     # Pb-208: doubly magic
    # Z=83 Bismuth
    (83, 209, 7.848, 2.01e19*YEAR),  # Bi-209
    # Long-lived actinides
    (90, 232, 7.615, 1.40e10*YEAR),  # Th-232
    (92, 234, 7.601, 2.46e5*YEAR),   # U-234
    (92, 235, 7.591, 7.04e8*YEAR),   # U-235
    (92, 238, 7.570, 4.47e9*YEAR),   # U-238
    (93, 237, 7.575, 2.14e6*YEAR),   # Np-237
    (94, 239, 7.560, 2.41e4*YEAR),   # Pu-239
    (94, 244, 7.526, 8.00e7*YEAR),   # Pu-244
]
# fmt: on


# =====================================================================
# FCC GEOMETRIC CONSTANTS
# =====================================================================

FCC_CONSTANTS = {
    'z_coord':       (12,        "FCC coordination number"),
    'P_action':      (8,         "Plaquettes per node (Wilson action)"),
    'Oh_order':      (48,        "Order of O_h symmetry group"),
    'pi_over_3':     (np.pi/3,   "pi/3 bond angle (rad)"),
    'g2':            (np.pi**2/108, "Lattice coupling g^2 = pi^2/108"),
    'inv_alpha_tree': (432/np.pi, "Tree-level 1/alpha = 432/pi"),
    'sublattice':    (4,         "FCC sublattice count"),
    'plaq_total':    (24,        "Total oriented plaquettes per node"),
    'sqrt2':         (np.sqrt(2), "NN distance ratio sqrt(2)"),
    'nn_dist':       (1/np.sqrt(2), "NN distance a/sqrt(2)"),
    'kissing_12':    (12,        "Kissing number in 3D"),
    'tri_per_edge':  (2,         "Triangles per edge on FCC"),
    'pi':            (np.pi,     "pi"),
    'pi2':           (np.pi**2,  "pi^2"),
    '2pi':           (2*np.pi,   "2*pi"),
    '432':           (432,       "Numerator of tree-level coupling"),
    '108':           (108,       "Denominator group: 108 = |O_h|/48 * 432/4..."),
    '3':             (3,         "Triangle edge count / spatial dimension"),
    '6':             (6,         "Half-coordination = pairs of opposite NNs"),
}

MAGIC_NUMBERS = [2, 8, 20, 28, 50, 82, 126]
MAGIC_GAPS = [MAGIC_NUMBERS[i+1] - MAGIC_NUMBERS[i]
              for i in range(len(MAGIC_NUMBERS)-1)]
# Gaps: 6, 12, 8, 22, 32, 44


# =====================================================================
# BUILD PROCESSED DATA
# =====================================================================

def build_nuclide_table():
    """Process raw data into structured records."""
    nuclides = []
    for Z, A, BA, half_life in NUCLIDE_DATA:
        N = A - Z
        nuclides.append({
            'Z': Z, 'N': N, 'A': A,
            'B_over_A': BA,
            'half_life': half_life,
            'stable': half_life is None,
            'N_over_Z': N / Z if Z > 0 else 0,
            'A_over_Z': A / Z if Z > 0 else 0,
        })
    return nuclides


# =====================================================================
# PART 2: COMPUTE RATIOS
# =====================================================================

def compute_ratios(nuclides):
    """Compute N/Z, A/Z, B/A and neutron spacings."""
    log("\n  === PART 2: RATIOS FOR ALL NUCLIDES ===")
    log(f"  Total nuclides: {len(nuclides)}")
    stable = [n for n in nuclides if n['stable']]
    log(f"  Stable: {len(stable)}")

    # N/Z distribution
    nz_vals = [n['N_over_Z'] for n in stable if n['Z'] >= 2]
    log(f"  N/Z range (stable, Z>=2): [{min(nz_vals):.4f}, {max(nz_vals):.4f}]")
    log(f"  N/Z mean: {np.mean(nz_vals):.4f}")
    log(f"  N/Z median: {np.median(nz_vals):.4f}")

    # B/A peak
    ba_vals = [(n['B_over_A'], n['Z'], n['A']) for n in nuclides if n['B_over_A'] > 0]
    ba_max = max(ba_vals, key=lambda x: x[0])
    log(f"  Max B/A: {ba_max[0]:.3f} MeV at Z={ba_max[1]}, A={ba_max[2]}")

    # Neutron spacings for each element
    by_Z = defaultdict(list)
    for n in stable:
        by_Z[n['Z']].append(n['N'])
    spacings = []
    for Z in sorted(by_Z.keys()):
        ns = sorted(by_Z[Z])
        for i in range(len(ns)-1):
            spacings.append(ns[i+1] - ns[i])

    if spacings:
        from collections import Counter
        sp_count = Counter(spacings)
        log(f"  Neutron spacings (Delta_N) between adjacent stable isotopes:")
        for dn, count in sorted(sp_count.items()):
            log(f"    Delta_N = {dn}: {count} occurrences")

    return {
        'n_total': len(nuclides),
        'n_stable': len(stable),
        'NZ_min': float(min(nz_vals)),
        'NZ_max': float(max(nz_vals)),
        'NZ_mean': float(np.mean(nz_vals)),
        'NZ_median': float(np.median(nz_vals)),
        'BA_max': {'value': ba_max[0], 'Z': ba_max[1], 'A': ba_max[2]},
        'neutron_spacing_counts': {str(k): v for k, v in sorted(Counter(spacings).items())}
                                  if spacings else {},
    }


# =====================================================================
# PART 3: FCC CONSTANT SEARCHES
# =====================================================================

def search_fcc_constants(nuclides):
    """Search for FCC geometric constants in nuclear data."""
    log("\n  === PART 3: FCC CONSTANT SEARCHES ===")
    stable = [n for n in nuclides if n['stable']]
    results = {}

    # (a) N/Z matching FCC constants
    log("\n  (a) Nuclides with N/Z matching FCC constants (within 1%):")
    nz_matches = {}
    for name, (val, desc) in FCC_CONSTANTS.items():
        if val <= 0 or val > 3:
            continue
        matches = []
        for n in stable:
            if n['Z'] < 2:
                continue
            nz = n['N_over_Z']
            if abs(nz - val) / val < 0.01:
                matches.append({'Z': n['Z'], 'A': n['A'], 'N_over_Z': round(nz, 5),
                                'pct_err': round(abs(nz-val)/val*100, 3)})
        if matches:
            log(f"    {name} = {val:.6f} ({desc}):")
            for m in matches:
                log(f"      Z={m['Z']:3d} A={m['A']:3d}  N/Z={m['N_over_Z']:.5f}  "
                    f"err={m['pct_err']:.3f}%")
            nz_matches[name] = matches
    results['nz_matches'] = nz_matches

    # (b) Magic numbers and FCC constants
    log("\n  (b) Magic numbers vs FCC constants:")
    magic_fcc = []
    for M in MAGIC_NUMBERS:
        for name, (val, desc) in FCC_CONSTANTS.items():
            if val == 0:
                continue
            ratio = M / val
            # Check if ratio is close to a simple integer or half-integer
            for target in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 0.5, 1.5, 2.5]:
                if abs(ratio - target) < 0.02 * target and target > 0:
                    entry = {'magic': M, 'fcc_const': name, 'fcc_val': float(val),
                             'ratio': float(ratio), 'target_ratio': target,
                             'pct_err': float(abs(ratio-target)/target*100)}
                    magic_fcc.append(entry)
                    log(f"    {M} / {name}({val:.4g}) = {ratio:.4f} ~ {target} "
                        f"(err {entry['pct_err']:.2f}%)")
    results['magic_fcc_relations'] = magic_fcc

    # (c) Magic gaps and FCC numbers
    log(f"\n  (c) Gaps between magic numbers: {MAGIC_GAPS}")
    gap_matches = []
    for i, gap in enumerate(MAGIC_GAPS):
        for name, (val, desc) in FCC_CONSTANTS.items():
            if isinstance(val, (int, float)) and val > 0:
                ratio = gap / val
                for target in [1, 2, 3, 4, 0.5, 1.5, 2.5, 6, 8]:
                    if abs(ratio - target) < 0.02 * max(target, 0.1):
                        entry = {'gap': gap, 'gap_idx': i,
                                 'from': MAGIC_NUMBERS[i], 'to': MAGIC_NUMBERS[i+1],
                                 'fcc_const': name, 'fcc_val': float(val),
                                 'ratio': float(ratio), 'target': target}
                        gap_matches.append(entry)
                        log(f"    gap {gap} ({MAGIC_NUMBERS[i]}->{MAGIC_NUMBERS[i+1]})"
                            f" / {name}({val:.4g}) = {ratio:.4f} ~ {target}")
    results['magic_gap_matches'] = gap_matches

    # (d) Maximum B/A and FCC constants
    log("\n  (d) Max B/A in terms of FCC constants:")
    ba_max_val = 8.795  # Ni-62 (true max), Fe-56 is 8.790
    ba_fe56 = 8.790
    ba_matches = []
    for name, (val, desc) in FCC_CONSTANTS.items():
        if val == 0:
            continue
        ratio = ba_fe56 / val
        # Check common simple forms
        for mult_name, mult in [("", 1), ("pi*", np.pi), ("2pi*", 2*np.pi),
                                ("/pi", 1/np.pi), ("/2", 0.5), ("*2", 2),
                                ("*3", 3), ("/3", 1/3)]:
            test = ratio * mult
            r = round(test)
            if r > 0 and abs(test - r) / r < 0.01:
                entry = {'BA': ba_fe56, 'fcc_const': name, 'fcc_val': float(val),
                         'expression': f"B/A = {r} * {mult_name}{name}" if mult_name
                                       else f"B/A = {r} * {name}",
                         'ratio': float(ratio), 'multiplier': mult_name,
                         'int_part': r, 'pct_err': float(abs(test-r)/r*100)}
                ba_matches.append(entry)
    # Also try B/A directly
    for simple_name, simple_expr in [
        ("pi^2/108 * 96", np.pi**2/108 * 96),
        ("48 * g^2", 48 * np.pi**2/108),
        ("24 * pi/3 / pi", 24 * (np.pi/3) / np.pi),
        ("12 * pi/3 / (pi/4)", 12 * (np.pi/3) / (np.pi/4)),
        ("2*pi^2 / (8*pi/12)", 2*np.pi**2 / (8*np.pi/12)),
    ]:
        if abs(simple_expr) > 0:
            pct = abs(ba_fe56 - simple_expr) / ba_fe56 * 100
            if pct < 5:
                ba_matches.append({'expression': simple_name,
                                   'value': float(simple_expr),
                                   'pct_err': float(pct)})
                log(f"    {simple_name} = {simple_expr:.4f}  (B/A={ba_fe56}, "
                    f"err={pct:.2f}%)")

    if ba_matches:
        ba_matches.sort(key=lambda x: x.get('pct_err', 100))
        for entry in ba_matches[:10]:
            log(f"    {entry.get('expression','?')} -> "
                f"err={entry.get('pct_err',0):.2f}%")
    results['ba_max_fcc'] = ba_matches[:10]

    # (e) N/Z asymptote for heavy nuclei
    log("\n  (e) N/Z asymptote for heavy stable nuclides:")
    heavy = [n for n in stable if n['Z'] >= 60]
    if heavy:
        nz_heavy = [n['N_over_Z'] for n in heavy]
        log(f"    N/Z for Z>=60: mean={np.mean(nz_heavy):.4f}, "
            f"range=[{min(nz_heavy):.4f}, {max(nz_heavy):.4f}]")
        # Compare to FCC constants
        mean_nz_heavy = np.mean(nz_heavy)
        for name, (val, desc) in FCC_CONSTANTS.items():
            if 1.0 < val < 2.0:
                pct = abs(mean_nz_heavy - val) / val * 100
                if pct < 10:
                    log(f"    mean N/Z(heavy) vs {name}={val:.6f}: err={pct:.2f}%")

    # Bi-209 (heaviest "stable"): N/Z
    bi209 = [n for n in nuclides if n['Z'] == 83 and n['A'] == 209]
    if bi209:
        nz_bi = bi209[0]['N_over_Z']
        log(f"    Bi-209 N/Z = {nz_bi:.6f} = 126/83")
        for name, (val, desc) in FCC_CONSTANTS.items():
            if 1.0 < val < 2.0:
                pct = abs(nz_bi - val) / val * 100
                if pct < 5:
                    log(f"      vs {name} = {val:.6f}: err = {pct:.2f}%")

    results['nz_heavy_mean'] = float(np.mean(nz_heavy)) if heavy else None
    return results


# =====================================================================
# PART 4: STABILITY LINE FIT
# =====================================================================

def fit_stability_line(nuclides):
    """Fit the line of nuclear stability."""
    log("\n  === PART 4: STABILITY LINE ===")
    stable = [n for n in nuclides if n['stable'] and n['Z'] >= 2]

    # For each Z, take the most abundant (highest B/A) isotope
    best_by_Z = {}
    for n in stable:
        Z = n['Z']
        if Z not in best_by_Z or n['B_over_A'] > best_by_Z[Z]['B_over_A']:
            best_by_Z[Z] = n

    Z_arr = np.array(sorted(best_by_Z.keys()), dtype=float)
    N_arr = np.array([best_by_Z[int(z)]['N'] for z in Z_arr], dtype=float)

    # Fit 1: N = a*Z + b*Z^(2/3) + c  (Bethe-Weizsäcker form)
    def bw_model(Z, a, b, c):
        return a * Z + b * np.power(Z, 2.0/3.0) + c

    try:
        popt_bw, pcov_bw = curve_fit(bw_model, Z_arr, N_arr, p0=[1.0, 0.5, 0])
        a, b, c = popt_bw
        N_fit_bw = bw_model(Z_arr, *popt_bw)
        resid_bw = N_arr - N_fit_bw
        rms_bw = float(np.sqrt(np.mean(resid_bw**2)))
        log(f"  Bethe-Weizsäcker fit: N = {a:.6f}*Z + {b:.6f}*Z^(2/3) + {c:.6f}")
        log(f"  RMS residual: {rms_bw:.3f} neutrons")
    except Exception as e:
        log(f"  BW fit failed: {e}")
        a, b, c, rms_bw = 0, 0, 0, 999
        popt_bw = [0, 0, 0]

    # Fit 2: Simple polynomial N = a*Z + b*Z^2
    def poly2(Z, a, b):
        return a * Z + b * Z**2

    try:
        popt_p2, _ = curve_fit(poly2, Z_arr, N_arr, p0=[1.0, 0.005])
        N_fit_p2 = poly2(Z_arr, *popt_p2)
        rms_p2 = float(np.sqrt(np.mean((N_arr - N_fit_p2)**2)))
        log(f"  Polynomial fit: N = {popt_p2[0]:.6f}*Z + {popt_p2[1]:.8f}*Z^2")
        log(f"  RMS residual: {rms_p2:.3f}")
    except Exception as e:
        log(f"  Poly fit failed: {e}")
        popt_p2 = [0, 0]
        rms_p2 = 999

    # Compare fit coefficients to FCC constants
    log("\n  Fit coefficient analysis:")
    results = {
        'bw_fit': {'a': float(a), 'b': float(b), 'c': float(c), 'rms': rms_bw},
        'poly_fit': {'a': float(popt_p2[0]), 'b': float(popt_p2[1]), 'rms': rms_p2},
        'coefficient_matches': [],
    }

    for coeff_name, coeff_val in [('BW_a', a), ('BW_b', b), ('BW_c', c),
                                   ('Poly_a', popt_p2[0]), ('Poly_b', popt_p2[1])]:
        if abs(coeff_val) < 1e-10:
            continue
        for name, (val, desc) in FCC_CONSTANTS.items():
            if val == 0:
                continue
            ratio = coeff_val / val
            for target in [1, 2, 3, 4, 0.5, 0.25, 1.5, -1, -2]:
                if target == 0:
                    continue
                if abs(ratio - target) / abs(target) < 0.03:
                    entry = {'coeff': coeff_name, 'coeff_val': float(coeff_val),
                             'fcc_const': name, 'fcc_val': float(val),
                             'ratio': float(ratio), 'target': target,
                             'pct_err': float(abs(ratio - target) / abs(target) * 100)}
                    results['coefficient_matches'].append(entry)
                    log(f"    {coeff_name} = {coeff_val:.6f} ~ "
                        f"{target}*{name}({val:.4g})  err={entry['pct_err']:.2f}%")

    # Asymptotic N/Z
    log("\n  Asymptotic N/Z for heavy nuclei:")
    if a != 0:
        # From BW: N/Z = a + b*Z^(-1/3) + c/Z -> asymptote = a
        log(f"    BW asymptote: N/Z -> {a:.6f} as Z -> inf")
        # For Z=82 (Pb): N/Z = a + b/82^(1/3) + c/82
        nz_82 = a + b / 82**(1.0/3) + c / 82
        log(f"    BW at Z=82: N/Z = {nz_82:.6f}")

        # Compare asymptote to FCC constants
        for name, (val, desc) in FCC_CONSTANTS.items():
            if 0.5 < val < 2.0:
                pct = abs(a - val) / val * 100
                if pct < 15:
                    log(f"    BW_a = {a:.6f} vs {name} = {val:.6f}: err = {pct:.1f}%")

    # Polynomial: N/Z = a + b*Z -> diverges; asymptote is the slope
    if abs(popt_p2[1]) > 1e-10:
        log(f"    Poly: dN/dZ at Z=82 = {popt_p2[0] + 2*popt_p2[1]*82:.4f}")

    results['asymptotic_NZ'] = float(a)
    return results


# =====================================================================
# PART 5: DRIP LINES
# =====================================================================

def analyse_drip_lines(nuclides):
    """Approximate neutron and proton drip lines."""
    log("\n  === PART 5: DRIP LINES ===")

    # For each Z, find max N and min N among known bound nuclides
    by_Z = defaultdict(list)
    for n in nuclides:
        by_Z[n['Z']].append(n)

    Z_list = sorted(by_Z.keys())
    max_N = {Z: max(n['N'] for n in by_Z[Z]) for Z in Z_list}
    min_N = {Z: min(n['N'] for n in by_Z[Z]) for Z in Z_list}

    # The neutron drip line (from our limited data) is max_N vs Z
    Z_drip = np.array(Z_list, dtype=float)
    N_drip = np.array([max_N[Z] for Z in Z_list], dtype=float)

    # Fit neutron drip line: N_max = a*Z + b*Z^(2/3) + c
    def drip_model(Z, a, b, c):
        return a * Z + b * np.power(Z, 2.0/3.0) + c

    results = {}
    try:
        popt, _ = curve_fit(drip_model, Z_drip, N_drip, p0=[1.5, 0.5, 0])
        a, b, c = popt
        N_pred = drip_model(Z_drip, *popt)
        rms = float(np.sqrt(np.mean((N_drip - N_pred)**2)))
        log(f"  Neutron drip fit: N_max = {a:.4f}*Z + {b:.4f}*Z^(2/3) + {c:.4f}")
        log(f"  RMS: {rms:.2f}")

        # Drip ratio asymptote
        log(f"  Drip asymptote N_max/Z -> {a:.4f}")

        # Compare to FCC
        for name, (val, desc) in FCC_CONSTANTS.items():
            if 1.0 < val < 3.0:
                pct = abs(a - val) / val * 100
                if pct < 15:
                    log(f"    drip asymptote vs {name}={val:.4f}: err={pct:.1f}%")

        results['neutron_drip_fit'] = {
            'a': float(a), 'b': float(b), 'c': float(c), 'rms': rms
        }
    except Exception as e:
        log(f"  Drip fit failed: {e}")

    # Ratio of drip N to stable N
    stable_by_Z = {}
    for n in nuclides:
        if n['stable']:
            Z = n['Z']
            if Z not in stable_by_Z or n['B_over_A'] > stable_by_Z[Z]['B_over_A']:
                stable_by_Z[Z] = n

    ratios = []
    for Z in Z_list:
        if Z in stable_by_Z and Z >= 10:
            n_stable = stable_by_Z[Z]['N']
            n_max = max_N[Z]
            if n_stable > 0:
                ratios.append(n_max / n_stable)

    if ratios:
        log(f"\n  N_drip / N_stable ratio (Z>=10):")
        log(f"    mean = {np.mean(ratios):.4f}")
        log(f"    Our data is too limited for true drip line (only stable+long-lived)")
        results['drip_to_stable_ratio'] = float(np.mean(ratios))

    return results


# =====================================================================
# PART 6: COMPREHENSIVE SUMMARY
# =====================================================================

def compute_look_elsewhere(n_constants, n_observables, tolerance):
    """Rough look-elsewhere factor."""
    # Number of independent comparisons
    n_trials = n_constants * n_observables
    # Probability of at least one match by chance at given tolerance
    p_single = 2 * tolerance  # uniform prior
    p_none = (1 - p_single) ** n_trials
    p_at_least_one = 1 - p_none
    return n_trials, p_at_least_one


def generate_summary(nuclides, ratios_result, fcc_result, stability_result, drip_result):
    """Generate final summary with honesty assessment."""
    log(f"\n{'='*72}")
    log("PART 6: COMPREHENSIVE SUMMARY")
    log(f"{'='*72}")

    findings = []

    # 1. Neutron spacing = 2 (dominant)
    sp = ratios_result.get('neutron_spacing_counts', {})
    if '2' in sp:
        total_sp = sum(int(v) for v in sp.values())
        pct_2 = int(sp['2']) / total_sp * 100
        findings.append({
            'finding': 'Dominant neutron spacing Delta_N = 2',
            'detail': f'{sp["2"]}/{total_sp} = {pct_2:.1f}% of spacings',
            'fcc_connection': 'FCC has 2 triangles per edge',
            'strength': 'WEAK — Delta_N=2 follows from nuclear pairing, not geometry',
            'coincidence_likely': True,
        })
        log(f"\n  1. Delta_N = 2 is dominant ({pct_2:.0f}%) — explained by nuclear pairing")

    # 2. Gap of 12 in magic numbers
    if 12 in MAGIC_GAPS:
        findings.append({
            'finding': 'Magic gap 20-8 = 12 = FCC coordination',
            'detail': 'Gap between 2nd and 3rd magic numbers equals z=12',
            'fcc_connection': 'z = 12 is the FCC coordination number',
            'strength': 'WEAK — magic numbers arise from spin-orbit coupling',
            'coincidence_likely': True,
        })
        log(f"  2. Magic gap 12 = FCC coordination z — likely coincidence")

    # 3. Gap of 8 in magic numbers
    if 8 in MAGIC_GAPS:
        findings.append({
            'finding': 'Magic gap 28-20 = 8 = FCC plaquettes per node',
            'detail': 'Gap equals P_action = 8',
            'fcc_connection': 'Wilson action has 8 plaquettes per node on FCC',
            'strength': 'WEAK — number 8 is very common; explained by shell structure',
            'coincidence_likely': True,
        })
        log(f"  3. Magic gap 8 = plaquettes per node — likely coincidence")

    # 4. N/Z asymptote
    asymp = stability_result.get('asymptotic_NZ', 0)
    if asymp > 0:
        # Check if close to any FCC constant
        best_match = None
        for name, (val, desc) in FCC_CONSTANTS.items():
            if 0.5 < val < 2.0:
                pct = abs(asymp - val) / val * 100
                if best_match is None or pct < best_match[2]:
                    best_match = (name, val, pct)
        if best_match and best_match[2] < 15:
            findings.append({
                'finding': f'BW fit asymptote a = {asymp:.4f}',
                'detail': f'Closest FCC: {best_match[0]} = {best_match[1]:.4f} '
                          f'(err {best_match[2]:.1f}%)',
                'fcc_connection': f'{best_match[0]}',
                'strength': 'MODERATE' if best_match[2] < 5 else 'WEAK',
                'coincidence_likely': best_match[2] > 3,
            })
            log(f"  4. BW asymptote = {asymp:.4f}, closest FCC = "
                f"{best_match[0]}={best_match[1]:.4f} (err {best_match[2]:.1f}%)")

    # 5. Max B/A analysis
    ba_max = 8.790  # Fe-56
    # Try FCC-motivated expressions
    fcc_ba_attempts = [
        ("48*g^2 = 48*pi^2/108", 48 * np.pi**2 / 108),
        ("8*pi/3 + 1/(4*pi)", 8*np.pi/3 + 1/(4*np.pi)),
        ("sqrt(2)*2*pi", np.sqrt(2)*2*np.pi),
        ("12*pi/3 - pi/4", 12*np.pi/3 - np.pi/4),
        ("3*pi - 0.64", 3*np.pi - 0.64),
        ("pi^2 - 1.08", np.pi**2 - 1.08),
        ("432/(48+pi)", 432/(48+np.pi)),
    ]
    best_ba = None
    for expr, val in fcc_ba_attempts:
        pct = abs(ba_max - val) / ba_max * 100
        if best_ba is None or pct < best_ba[2]:
            best_ba = (expr, val, pct)
    if best_ba:
        findings.append({
            'finding': f'Max B/A = {ba_max:.3f} MeV (Fe-56)',
            'detail': f'Best FCC expression: {best_ba[0]} = {best_ba[1]:.4f} '
                      f'(err {best_ba[2]:.2f}%)',
            'fcc_connection': best_ba[0],
            'strength': 'WEAK' if best_ba[2] > 1 else 'MODERATE',
            'coincidence_likely': True,
        })
        log(f"  5. B/A(Fe-56) = {ba_max}, best FCC: {best_ba[0]} = "
            f"{best_ba[1]:.4f} (err {best_ba[2]:.2f}%)")

    # 6. Pb-208 (doubly magic Z=82, N=126)
    log(f"\n  6. Pb-208 analysis (doubly magic):")
    log(f"     Z=82, N=126, A=208")
    log(f"     N/Z = {126/82:.6f}")
    log(f"     126 = 2 * 63 = 2 * 7 * 9")
    log(f"     82 = 2 * 41")
    log(f"     208 = 16 * 13")
    log(f"     126/82 = 63/41 = 1.53659...")
    findings.append({
        'finding': 'Pb-208 N/Z = 126/82 = 1.53659',
        'detail': 'Heaviest doubly-magic stable nucleus',
        'fcc_connection': f'Compare sqrt(2)={np.sqrt(2):.5f} (err {abs(126/82-np.sqrt(2))/np.sqrt(2)*100:.1f}%), '
                          f'pi/2={np.pi/2:.5f} (err {abs(126/82-np.pi/2)/(np.pi/2)*100:.1f}%)',
        'strength': 'WEAK',
        'coincidence_likely': True,
    })

    # 7. Magic numbers as products/sums of FCC constants
    log(f"\n  7. Magic numbers from FCC arithmetic:")
    magic_decomp = [
        (2, "2 = tri_per_edge"),
        (8, "8 = P_action (plaquettes per node)"),
        (20, "20 = 8 + 12 = P_action + z_coord"),
        (28, "28 = 4 * 7 (no clean FCC form)"),
        (50, "50 = 48 + 2 = |O_h| + 2 (weak)"),
        (82, "82 = no clean FCC form"),
        (126, "126 = 48 + 78 (no clean form); or 126 = (12+6)^2/2 - 36 (contrived)"),
    ]
    for M, decomp in magic_decomp:
        log(f"    {decomp}")
    findings.append({
        'finding': 'Magic numbers 2,8,20 have FCC interpretations',
        'detail': '2=edges/tri, 8=plaquettes, 20=8+12',
        'fcc_connection': 'P_action + z_coord = 20 (3rd magic)',
        'strength': 'WEAK — small numbers have many decompositions',
        'coincidence_likely': True,
    })

    # Look-elsewhere analysis
    log(f"\n  === LOOK-ELSEWHERE ANALYSIS ===")
    n_fcc = len(FCC_CONSTANTS)
    n_obs = 7 + len(MAGIC_NUMBERS) + len(MAGIC_GAPS)  # ratios + magics + gaps
    n_trials, p_chance = compute_look_elsewhere(n_fcc, n_obs, 0.01)
    log(f"  FCC constants tested: {n_fcc}")
    log(f"  Nuclear observables tested: {n_obs}")
    log(f"  Total trials: {n_trials}")
    log(f"  At 1% tolerance: P(at least 1 match by chance) = {p_chance:.3f}")
    log(f"  At 5% tolerance: P = "
        f"{1-(1-0.10)**n_trials:.3f}")
    log(f"  Verdict: With {n_trials} trials and ~20 FCC constants, finding")
    log(f"           several 1-5% matches is EXPECTED by chance.")

    # Final summary table
    log(f"\n  {'='*72}")
    log(f"  RELATIONSHIP SUMMARY TABLE")
    log(f"  {'='*72}")
    log(f"  {'Finding':50s} {'Error':>8s} {'Likely coincidence?':>20s}")
    log(f"  {'-'*50} {'-'*8} {'-'*20}")

    for f in findings:
        err_str = '—'
        if 'detail' in f and 'err' in f['detail']:
            # Extract error percentage
            import re
            m = re.search(r'err\s+([\d.]+)%', f['detail'])
            if m:
                err_str = f"{float(m.group(1)):.1f}%"
        coinc = 'YES' if f['coincidence_likely'] else 'NO'
        log(f"  {f['finding'][:50]:50s} {err_str:>8s} {coinc:>20s}")

    return findings


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("NUCLEAR STABILITY ANALYSIS — FCC LATTICE CONNECTIONS")
    log("=" * 72)

    # Build data
    nuclides = build_nuclide_table()
    log(f"\nLoaded {len(nuclides)} nuclides")
    log(f"Stable: {sum(1 for n in nuclides if n['stable'])}")
    log(f"Long-lived: {sum(1 for n in nuclides if not n['stable'])}")
    log(f"Z range: {min(n['Z'] for n in nuclides)} to {max(n['Z'] for n in nuclides)}")

    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    # Part 2: Ratios
    ratios_result = compute_ratios(nuclides)

    # Part 3: FCC constant search
    fcc_result = search_fcc_constants(nuclides)

    # Part 4: Stability line
    stability_result = fit_stability_line(nuclides)

    # Part 5: Drip lines
    drip_result = analyse_drip_lines(nuclides)

    # Part 6: Summary
    findings = generate_summary(nuclides, ratios_result, fcc_result,
                                stability_result, drip_result)

    # ── Overall verdict ──
    log(f"\n  {'='*72}")
    log(f"  OVERALL VERDICT")
    log(f"  {'='*72}")
    log(f"  No strong, non-trivial connections found between nuclear stability")
    log(f"  data and FCC lattice geometry. The matches that appear (gap=12,")
    log(f"  gap=8, Delta_N=2) are all explainable by well-understood nuclear")
    log(f"  physics (spin-orbit coupling, pairing force). With {len(FCC_CONSTANTS)} FCC")
    log(f"  constants and ~30 nuclear observables, the look-elsewhere effect")
    log(f"  predicts ~{len(FCC_CONSTANTS)*30*0.02:.0f} matches at 1% by pure chance.")
    log(f"")
    log(f"  This null result is informative: if the FCC lattice theory produces")
    log(f"  the correct fine-structure constant, the mechanism likely acts at")
    log(f"  the level of QED coupling rather than nuclear structure.")

    # ── Save ──
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [jsonify(x) for x in obj]
        if isinstance(obj, tuple):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    output = jsonify({
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Nuclear stability analysis — FCC connections',
            'n_nuclides': len(nuclides),
            'n_stable': sum(1 for n in nuclides if n['stable']),
        },
        'fcc_constants': {name: {'value': float(val), 'description': desc}
                          for name, (val, desc) in FCC_CONSTANTS.items()},
        'magic_numbers': MAGIC_NUMBERS,
        'magic_gaps': MAGIC_GAPS,
        'ratios': ratios_result,
        'fcc_search': fcc_result,
        'stability_line': stability_result,
        'drip_lines': drip_result,
        'findings': findings,
    })

    save_path = os.path.join('lattice_project', 'results',
                             'nuclear_stability_analysis.json')
    with open(save_path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\n  Saved: {save_path}")

    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
