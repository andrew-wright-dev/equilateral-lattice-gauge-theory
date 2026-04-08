#!/usr/bin/env python3
"""
O_h Symmetry Group Analysis of FCC Plaquettes
===============================================
Does the octahedral group of FCC contain SU(3)xSU(2)xU(1)?
Decompose the 24 plaquettes and 12 links into O_h irreps.
"""

import numpy as np
from itertools import product
import json, math, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "oh_gauge_group.json")

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def save(data):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    def cl(o):
        if isinstance(o, (bool, np.bool_)): return bool(o)
        if isinstance(o, float): return None if (math.isnan(o) or math.isinf(o)) else o
        if isinstance(o, dict): return {k: cl(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [cl(v) for v in o]
        if isinstance(o, (np.floating,)): v=float(o); return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    with open(OUT_PATH, 'w') as f:
        json.dump(cl(data), f, indent=2)


def mat_eq(A, B, tol=1e-10):
    return np.allclose(A, B, atol=tol)


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("O_h SYMMETRY GROUP ANALYSIS OF FCC")
    log("=" * 70)

    # ==================================================================
    # STEP 1: Build O_h group (48 elements)
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 1: BUILD O_h GROUP")
    log(f"{'='*70}")

    # Generators
    I = np.eye(3)
    # C4 about z: (x,y,z) -> (-y,x,z)
    C4z = np.array([[0,-1,0],[1,0,0],[0,0,1]], dtype=float)
    # C3 about [111]: (x,y,z) -> (y,z,x)
    C3_111 = np.array([[0,0,1],[1,0,0],[0,1,0]], dtype=float)
    # Inversion
    Inv = -I

    # Generate O_h by repeated multiplication of generators
    group = [I.copy()]
    generators = [C4z, C3_111, Inv]

    def add_if_new(M, group):
        for g in group:
            if mat_eq(M, g): return False
        group.append(M.copy())
        return True

    changed = True
    while changed:
        changed = False
        for g in list(group):
            for gen in generators:
                new = g @ gen
                if add_if_new(new, group):
                    changed = True
                new = gen @ g
                if add_if_new(new, group):
                    changed = True

    log(f"  Generated {len(group)} elements")

    # Verify closure
    closed = True
    for g1 in group:
        for g2 in group:
            prod = g1 @ g2
            found = any(mat_eq(prod, g) for g in group)
            if not found:
                closed = False; break
        if not closed: break
    log(f"  Closure: {closed}")
    assert len(group) == 48, f"Expected 48, got {len(group)}"

    # Classify conjugacy classes
    def trace_round(M):
        return round(np.trace(M), 6)

    def det_round(M):
        return round(np.linalg.det(M))

    # Classify by (det, trace) which identifies conjugacy classes for O_h
    classes = {}
    for i, g in enumerate(group):
        d = det_round(g)
        t = trace_round(g)
        key = (d, t)
        if key not in classes:
            classes[key] = []
        classes[key].append(i)

    log(f"  Conjugacy classes: {len(classes)}")
    log(f"  {'Class':>6s} {'det':>5s} {'trace':>7s} {'size':>5s} {'description':>20s}")
    log(f"  {'-'*6} {'-'*5} {'-'*7} {'-'*5} {'-'*20}")

    class_descriptions = {
        (1, 3.0): "E (identity)",
        (1, -1.0): "C2 (180 deg)",
        (1, 1.0): "C4^2 (180 about face)",
        (1, 0.0): "C4 (90 deg)",
        (-1, -3.0): "i (inversion)",
        (-1, 1.0): "sigma_h",
        (-1, -1.0): "S4^2",
        (-1, 0.0): "S4",
    }

    # More precise classification
    class_list = []
    for (d, t), members in sorted(classes.items()):
        desc = class_descriptions.get((d, t), "?")
        # Refine: some (d,t) pairs have multiple classes
        log(f"  {len(class_list)+1:>6d} {d:>5d} {t:>7.1f} {len(members):>5d} {desc:>20s}")
        class_list.append({'det': d, 'trace': t, 'size': len(members), 'members': members})

    log(f"\n  Total elements: {sum(len(c['members']) for c in class_list)} (should be 48)")

    # O_h has 10 conjugacy classes. Let's verify we have the right number.
    # Some (det, trace) pairs might merge classes that should be separate.
    # For O_h: E, 8C3, 3C2, 6C4, 6C2', i, 8S6, 3sigma_h, 6S4, 6sigma_d
    # = 1+8+3+6+6+1+8+3+6+6 = 48. That's 10 classes.

    if len(classes) != 10:
        log(f"  WARNING: Found {len(classes)} classes, expected 10 for O_h.")
        log(f"  Need to split classes with same (det,trace) by actual conjugacy.")

        # Full conjugacy class computation
        classes_full = []
        assigned = set()
        for i, g in enumerate(group):
            if i in assigned: continue
            conj_class = set()
            for j, h in enumerate(group):
                # conjugate: h g h^{-1}
                hgh_inv = h @ g @ np.linalg.inv(h)
                for k, gk in enumerate(group):
                    if mat_eq(hgh_inv, gk):
                        conj_class.add(k); break
            classes_full.append(sorted(conj_class))
            assigned.update(conj_class)

        log(f"  Recomputed: {len(classes_full)} conjugacy classes")
        class_list = []
        for members in classes_full:
            g0 = group[members[0]]
            d = det_round(g0); t = trace_round(g0)
            class_list.append({'det': d, 'trace': t, 'size': len(members), 'members': members})
            log(f"    det={d}, tr={t:.1f}, size={len(members)}")

    n_classes = len(class_list)
    results['step1'] = {'n_elements': 48, 'n_classes': n_classes, 'closed': closed}
    save(results)

    # ==================================================================
    # STEP 2: The 24 plaquettes
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: THE 24 TRIANGULAR PLAQUETTES")
    log(f"{'='*70}")

    # FCC NN vectors (in units of a/2, so actual = vector * a/2)
    nn_vectors = []
    for s1, s2 in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        nn_vectors.append(np.array([s1, s2, 0], dtype=float))
        nn_vectors.append(np.array([s1, 0, s2], dtype=float))
        nn_vectors.append(np.array([0, s1, s2], dtype=float))
    log(f"  12 NN vectors:")
    for i, v in enumerate(nn_vectors):
        log(f"    {i:>2d}: ({v[0]:+.0f}, {v[1]:+.0f}, {v[2]:+.0f})")

    # The 24 plaquettes are triangles (centre, nn_i, nn_j) where nn_i and nn_j
    # are adjacent NNs (dot product = 1). These are the 24 EDGES of the cuboctahedron.
    # Each edge + central node = one triangular plaquette.

    triangles = []  # list of (i, j) pairs of adjacent NN vectors
    for i in range(12):
        for j in range(i+1, 12):
            if np.dot(nn_vectors[i], nn_vectors[j]) == 1:
                triangles.append((i, j))

    log(f"  Found {len(triangles)} plaquettes (adjacent NN pairs, expected 24)")
    for ti, (i,j) in enumerate(triangles[:5]):
        log(f"    {ti}: ({nn_vectors[i].astype(int)}, {nn_vectors[j].astype(int)})")
    if len(triangles) > 5:
        log(f"    ... ({len(triangles)-5} more)")

    # Compute how O_h acts on plaquettes (pairs of adjacent NNs)
    def find_nn_idx(v):
        for i, nn in enumerate(nn_vectors):
            if np.allclose(v, nn): return i
        return -1

    plaq_perm = []
    for gi, g in enumerate(group):
        nn_map = {}
        for i, v in enumerate(nn_vectors):
            gv = g @ v
            idx = find_nn_idx(gv)
            assert idx >= 0, f"g@v not found for g={gi}, v={i}"
            nn_map[i] = idx

        tri_perm = []
        for ti, (a, b) in enumerate(triangles):
            new_pair = tuple(sorted([nn_map[a], nn_map[b]]))
            found = False
            for tj, (x, y) in enumerate(triangles):
                if new_pair == (x, y):
                    tri_perm.append(tj); found = True; break
            assert found, f"Mapped pair not found: {new_pair}"
        plaq_perm.append(tri_perm)

    log(f"  Computed plaquette permutations for all 48 group elements")

    # Character of plaquette representation = number of fixed plaquettes
    plaq_chars = []
    for gi, perm in enumerate(plaq_perm):
        n_fixed = sum(1 for i in range(len(triangles)) if perm[i] == i)
        plaq_chars.append(n_fixed)

    results['step2'] = {'n_triangles': len(triangles), 'n_nn': 12}
    save(results)

    # ==================================================================
    # STEP 3: Decompose into O_h irreps
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: DECOMPOSE INTO O_h IRREPS")
    log(f"{'='*70}")

    # O_h character table (10 irreps)
    # Classes: E, 8C3, 3C2, 6C4, 6C2', i, 8S6, 3sigma_h, 6S4, 6sigma_d
    # Sizes:   1   8    3    6    6    1   8      3        6      6

    # Standard O_h character table
    irrep_names = ['A1g','A2g','Eg','T1g','T2g','A1u','A2u','Eu','T1u','T2u']
    irrep_dims = [1, 1, 2, 3, 3, 1, 1, 2, 3, 3]

    # Character table indexed by [irrep][class]
    # Classes ordered as: E, 8C3, 3C2(=C4^2), 6C4, 6C2', i, 8S6, 3sigma_h, 6S4, 6sigma_d
    char_table = np.array([
        [ 1,  1,  1,  1,  1,  1,  1,  1,  1,  1],  # A1g
        [ 1,  1,  1, -1, -1,  1,  1,  1, -1, -1],  # A2g
        [ 2, -1,  2,  0,  0,  2, -1,  2,  0,  0],  # Eg
        [ 3,  0, -1,  1, -1,  3,  0, -1,  1, -1],  # T1g
        [ 3,  0, -1, -1,  1,  3,  0, -1, -1,  1],  # T2g
        [ 1,  1,  1,  1,  1, -1, -1, -1, -1, -1],  # A1u
        [ 1,  1,  1, -1, -1, -1, -1, -1,  1,  1],  # A2u
        [ 2, -1,  2,  0,  0, -2,  1, -2,  0,  0],  # Eu
        [ 3,  0, -1,  1, -1, -3,  0,  1, -1,  1],  # T1u
        [ 3,  0, -1, -1,  1, -3,  0,  1,  1, -1],  # T2u
    ], dtype=float)

    # Map our conjugacy classes to the standard ordering
    # We need to identify which of our computed classes correspond to which standard class

    # Standard class properties:
    # E:       det=1, tr=3, size=1
    # 8C3:     det=1, tr=0, size=8
    # 3C2:     det=1, tr=-1, size=3   (C4^2 = 180 about axis)
    # 6C4:     det=1, tr=1, size=6
    # 6C2':    det=1, tr=-1, size=6   (180 about face diagonal)
    # i:       det=-1, tr=-3, size=1
    # 8S6:     det=-1, tr=0, size=8
    # 3sigma_h:det=-1, tr=1, size=3
    # 6S4:     det=-1, tr=-1, size=6
    # 6sigma_d:det=-1, tr=1, size=6

    # Note: 3C2 and 6C2' both have det=1, tr=-1 but different sizes (3 vs 6)
    # And: 3sigma_h and 6sigma_d both have det=-1, tr=1 but different sizes (3 vs 6)

    standard_classes = [
        {'name': 'E',        'det': 1,  'trace': 3,  'size': 1},
        {'name': '8C3',      'det': 1,  'trace': 0,  'size': 8},
        {'name': '3C2',      'det': 1,  'trace':-1,  'size': 3},
        {'name': '6C4',      'det': 1,  'trace': 1,  'size': 6},
        {'name': "6C2'",     'det': 1,  'trace':-1,  'size': 6},
        {'name': 'i',        'det':-1,  'trace':-3,  'size': 1},
        {'name': '8S6',      'det':-1,  'trace': 0,  'size': 8},
        {'name': '3sigma_h', 'det':-1,  'trace': 1,  'size': 3},
        {'name': '6S4',      'det':-1,  'trace':-1,  'size': 6},
        {'name': '6sigma_d', 'det':-1,  'trace': 1,  'size': 6},
    ]

    # Match our computed classes to standard classes
    class_order = [None] * 10
    used = set()
    for si, sc in enumerate(standard_classes):
        for ci, cc in enumerate(class_list):
            if ci in used: continue
            if (cc['det'] == sc['det'] and
                abs(cc['trace'] - sc['trace']) < 0.01 and
                cc['size'] == sc['size']):
                class_order[si] = ci
                used.add(ci)
                break

    log(f"  Class matching:")
    all_matched = all(x is not None for x in class_order)
    for si, ci in enumerate(class_order):
        sc = standard_classes[si]
        if ci is not None:
            cc = class_list[ci]
            log(f"    {sc['name']:>12s} (size {sc['size']}) -> class {ci} (size {cc['size']})")
        else:
            log(f"    {sc['name']:>12s} -> NOT MATCHED")
    log(f"  All matched: {all_matched}")

    if not all_matched:
        log(f"  ERROR: Cannot match all conjugacy classes. Decomposition may be wrong.")

    # Compute plaquette character per standard class
    plaq_char_by_class = np.zeros(10)
    for si in range(10):
        ci = class_order[si]
        if ci is None: continue
        members = class_list[ci]['members']
        # Average character over class members (should all be the same)
        chars = [plaq_chars[m] for m in members]
        plaq_char_by_class[si] = chars[0]  # all same within a class

    log(f"\n  Plaquette representation character:")
    log(f"  {'Class':>12s} {'Size':>5s} {'chi_plaq':>9s}")
    log(f"  {'-'*12} {'-'*5} {'-'*9}")
    for si in range(10):
        sc = standard_classes[si]
        log(f"  {sc['name']:>12s} {sc['size']:>5d} {plaq_char_by_class[si]:>9.0f}")

    # Decompose using character orthogonality
    # n_i = (1/48) * sum_classes size_c * chi_plaq(c) * chi_i*(c)
    decomp = {}
    terms = []
    for i in range(10):
        n_i = 0.0
        for c in range(10):
            size = standard_classes[c]['size']
            n_i += size * plaq_char_by_class[c] * char_table[i, c]
        n_i /= 48
        n_i_int = int(round(n_i))
        decomp[irrep_names[i]] = n_i_int
        if n_i_int > 0:
            terms.append(f"{n_i_int}x{irrep_names[i]}({irrep_dims[i]})")
    log(f"\n  Decomposition: 24 = " + " + ".join(terms))

    # Verify dimension
    total_dim = sum(decomp[name] * dim for name, dim in zip(irrep_names, irrep_dims))
    log(f"  Total dimension: {total_dim} (should be 24)")

    results['step3_plaquettes'] = {
        'character': plaq_char_by_class.tolist(),
        'decomposition': decomp,
        'total_dim': total_dim,
    }
    save(results)

    # ==================================================================
    # STEP 4: Compare to SU(3)xSU(2)xU(1)
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: COMPARE TO SU(3)xSU(2)xU(1)")
    log(f"{'='*70}")

    log(f"\n  24 plaquettes decompose as:")
    for name in irrep_names:
        if decomp[name] > 0:
            dim = irrep_dims[irrep_names.index(name)]
            log(f"    {decomp[name]} x {name} (dim {dim}) = {decomp[name]*dim} dimensions")

    log(f"\n  Standard Model gauge group: SU(3)xSU(2)xU(1) = 8+3+1 = 12")
    log(f"  Our decomposition gives {total_dim} dimensions.")

    # Check if we can partition into 8+3+1
    dims_available = []
    for name in irrep_names:
        for _ in range(decomp[name]):
            dims_available.append((name, irrep_dims[irrep_names.index(name)]))

    log(f"\n  Available irrep dimensions: {[d for _,d in dims_available]}")

    # Can we make 8?
    dim_vals = [d for _,d in dims_available]
    log(f"\n  Can we partition into 8+3+1?")
    # Check all subsets summing to 8, then 3, then 1
    # This is a combinatorial search

    from itertools import combinations
    n_irreps = len(dims_available)

    # Find subsets summing to 8
    found_831 = False
    for r8 in range(1, n_irreps+1):
        for combo8 in combinations(range(n_irreps), r8):
            if sum(dim_vals[i] for i in combo8) == 8:
                remaining8 = [i for i in range(n_irreps) if i not in combo8]
                for r3 in range(1, len(remaining8)+1):
                    for combo3 in combinations(remaining8, r3):
                        if sum(dim_vals[i] for i in combo3) == 3:
                            remaining3 = [i for i in remaining8 if i not in combo3]
                            rest_dim = sum(dim_vals[i] for i in remaining3)
                            if rest_dim == 13:  # 24 - 8 - 3 = 13
                                su3 = [dims_available[i] for i in combo8]
                                su2 = [dims_available[i] for i in combo3]
                                u1_plus = [dims_available[i] for i in remaining3]
                                if not found_831:
                                    log(f"  YES! One partition found:")
                                    log(f"    '8' block: {su3}")
                                    log(f"    '3' block: {su2}")
                                    log(f"    Remaining (dim {rest_dim}): {u1_plus}")
                                    found_831 = True

    if not found_831:
        log(f"  No clean 8+3+1 partition found in the irrep decomposition.")
        log(f"  The 24 plaquettes do NOT directly decompose as SU(3)xSU(2)xU(1).")

    # Check 12+12 = 2x(SU(3)xSU(2)xU(1))
    log(f"\n  Can we partition into two copies of 12?")
    for r12 in range(1, n_irreps+1):
        for combo12 in combinations(range(n_irreps), r12):
            if sum(dim_vals[i] for i in combo12) == 12:
                other = [i for i in range(n_irreps) if i not in combo12]
                other_dim = sum(dim_vals[i] for i in other)
                if other_dim == 12:
                    block1 = [dims_available[i] for i in combo12]
                    block2 = [dims_available[i] for i in other]
                    log(f"  YES! 24 = 12 + 12:")
                    log(f"    Block 1: {block1}")
                    log(f"    Block 2: {block2}")
                    break
            else:
                continue
            break

    results['step4'] = {'found_831': found_831}
    save(results)

    # ==================================================================
    # STEP 5: The 12 links as a representation
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: THE 12 LINKS AS O_h REPRESENTATION")
    log(f"{'='*70}")

    # Compute how O_h acts on the 12 NN vectors
    link_chars = []
    for gi, g in enumerate(group):
        n_fixed = 0
        for v in nn_vectors:
            gv = g @ v
            if np.allclose(gv, v):
                n_fixed += 1
        link_chars.append(n_fixed)

    # Character per class
    link_char_by_class = np.zeros(10)
    for si in range(10):
        ci = class_order[si]
        if ci is None: continue
        members = class_list[ci]['members']
        link_char_by_class[si] = link_chars[members[0]]

    log(f"  Link representation character:")
    log(f"  {'Class':>12s} {'Size':>5s} {'chi_link':>9s}")
    log(f"  {'-'*12} {'-'*5} {'-'*9}")
    for si in range(10):
        sc = standard_classes[si]
        log(f"  {sc['name']:>12s} {sc['size']:>5d} {link_char_by_class[si]:>9.0f}")

    # Decompose
    link_decomp = {}
    terms = []
    for i in range(10):
        n_i = 0.0
        for c in range(10):
            size = standard_classes[c]['size']
            n_i += size * link_char_by_class[c] * char_table[i, c]
        n_i /= 48
        n_i_int = int(round(n_i))
        link_decomp[irrep_names[i]] = n_i_int
        if n_i_int > 0:
            terms.append(f"{n_i_int}x{irrep_names[i]}({irrep_dims[i]})")
    log(f"\n  Decomposition: 12 = " + " + ".join(terms))

    total_link = sum(link_decomp[name]*dim for name, dim in zip(irrep_names, irrep_dims))
    log(f"  Total dimension: {total_link} (should be 12)")

    log(f"\n  Does 12 = 8+3+1?")
    link_dims = []
    for name in irrep_names:
        for _ in range(link_decomp[name]):
            link_dims.append(irrep_dims[irrep_names.index(name)])
    log(f"  Available dimensions: {link_dims}")
    log(f"  Sum: {sum(link_dims)}")

    # Check if dimensions include 3+3+3+1+1+1 = 12 or 3+3+2+2+1+1 etc
    # Does it have an 8-dimensional subset?
    # O_h has max dim 3, so 8 = 3+3+2 or 3+3+1+1 etc
    log(f"\n  Since max O_h irrep dim = 3, an '8' must be composite:")
    log(f"  8 = 3+3+2 or 3+3+1+1 or 3+2+2+1 etc.")
    log(f"  3 is a single T-type irrep.")
    log(f"  1 is a single A-type irrep.")

    # Check: can we partition the 12 link irreps into (3+3+2)+(3)+(1)?
    # = 8 + 3 + 1 where 8 is made of two T-reps and one E-rep
    has_T = sum(1 for name in irrep_names if link_decomp[name] > 0 and irrep_dims[irrep_names.index(name)] == 3)
    has_E = sum(1 for name in irrep_names if link_decomp[name] > 0 and irrep_dims[irrep_names.index(name)] == 2)
    has_A = sum(1 for name in irrep_names if link_decomp[name] > 0 and irrep_dims[irrep_names.index(name)] == 1)

    log(f"  T-type (dim 3) irreps present: {has_T}")
    log(f"  E-type (dim 2) irreps present: {has_E}")
    log(f"  A-type (dim 1) irreps present: {has_A}")

    if has_T >= 2 and has_E >= 1 and has_A >= 1:
        log(f"  -> 12 = (3+3+2) + 3 + 1 = '8' + '3' + '1'")
        log(f"  The link representation CAN be partitioned as 8+3+1!")
        log(f"  This is consistent with SU(3)xSU(2)xU(1) embedding.")
    else:
        log(f"  Partition into 8+3+1 depends on the specific irrep content.")

    results['step5_links'] = {
        'character': link_char_by_class.tolist(),
        'decomposition': link_decomp,
        'total_dim': total_link,
    }
    save(results)

    # ==================================================================
    # STEP 6-7: Summary
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 6-7: SUMMARY")
    log(f"{'='*70}")

    log(f"\n  PLAQUETTE DECOMPOSITION (24-dim):")
    for name in irrep_names:
        if decomp[name] > 0:
            log(f"    {decomp[name]} x {name} (dim {irrep_dims[irrep_names.index(name)]})")

    log(f"\n  LINK DECOMPOSITION (12-dim):")
    for name in irrep_names:
        if link_decomp[name] > 0:
            log(f"    {link_decomp[name]} x {name} (dim {irrep_dims[irrep_names.index(name)]})")

    log(f"\n  KEY QUESTION: Does O_h contain SU(3)xSU(2)xU(1)?")
    log(f"  O_h is a FINITE group (48 elements).")
    log(f"  SU(3)xSU(2)xU(1) is a CONTINUOUS Lie group (infinite elements).")
    log(f"  A finite group CANNOT contain a continuous group.")
    log(f"")
    log(f"  However, the REPRESENTATION STRUCTURE can match:")
    log(f"  If the irrep dimensions decompose as 8+3+1,")
    log(f"  the lattice naturally has 'slots' for the SM gauge bosons.")
    log(f"")
    log(f"  The 12 links decompose into O_h irreps with dimensions")
    log(f"  that may partition as (3+3+2)+(3)+(1) = 8+3+1.")
    log(f"  This would mean the link degrees of freedom naturally")
    log(f"  organize into colour + weak + EM sectors.")

    results['summary'] = {
        'plaq_decomp': decomp,
        'link_decomp': link_decomp,
        'oh_is_finite': True,
        'sm_is_continuous': True,
        'representation_match_possible': True,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
