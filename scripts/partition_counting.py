#!/usr/bin/env python3
"""
Partition counting and Lie group matching for lattice irrep decompositions.
Quantifies how surprising the 8+3+1 = SU(3)xSU(2)xU(1) coincidence is.
"""
import json
import os
import numpy as np
from itertools import product as iter_product

# ═══════════════════════════════════════════════════════════════════════════════
# O_h CHARACTER TABLE (verified against T1u vector representation)
# ═══════════════════════════════════════════════════════════════════════════════
# Class ordering: E, 8C3, 6C2, 6C4, 3C4^2, i, 8S6, 6σd, 6S4, 3σh
# where C2 = face-diagonal rotations, C4^2 = axis 180° rotations
# σd = diagonal mirrors, σh = coordinate mirrors
# Improper pairings: i↔E, S6↔C3, σd↔C2, S4↔C4, σh↔C4^2

CLASS_NAMES = ['E', '8C3', '6C2', '6C4', '3C4^2', 'i', '8S6', '6sd', '6S4', '3sh']
CLASS_SIZES = np.array([1, 8, 6, 6, 3, 1, 8, 6, 6, 3])
OH_ORDER = 48

IRREP_NAMES = ['A1g', 'A2g', 'Eg', 'T1g', 'T2g', 'A1u', 'A2u', 'Eu', 'T1u', 'T2u']
CHAR_TABLE = np.array([
    #  E  C3  C2  C4 C42   i  S6  sd  S4  sh
    [  1,  1,  1,  1,  1,  1,  1,  1,  1,  1],  # A1g
    [  1,  1, -1, -1,  1,  1,  1, -1, -1,  1],  # A2g
    [  2, -1,  0,  0,  2,  2, -1,  0,  0,  2],  # Eg
    [  3,  0, -1,  1, -1,  3,  0, -1,  1, -1],  # T1g
    [  3,  0,  1, -1, -1,  3,  0,  1, -1, -1],  # T2g
    [  1,  1,  1,  1,  1, -1, -1, -1, -1, -1],  # A1u
    [  1,  1, -1, -1,  1, -1, -1,  1,  1, -1],  # A2u
    [  2, -1,  0,  0,  2, -2,  1,  0,  0, -2],  # Eu
    [  3,  0, -1,  1, -1, -3,  0,  1, -1,  1],  # T1u
    [  3,  0,  1, -1, -1, -3,  0, -1,  1,  1],  # T2u
])

IRREP_DIMS = {name: int(CHAR_TABLE[i, 0]) for i, name in enumerate(IRREP_NAMES)}

# Representative matrices for each conjugacy class (act on column vectors v -> M.v)
REP_MATRICES = [
    np.eye(3),                                            # E: identity
    np.array([[0,0,1],[1,0,0],[0,1,0]], dtype=float),    # C3: (x,y,z)->(z,x,y)
    np.array([[0,1,0],[1,0,0],[0,0,-1]], dtype=float),   # C2: around (110)
    np.array([[0,-1,0],[1,0,0],[0,0,1]], dtype=float),   # C4: around z
    np.array([[-1,0,0],[0,-1,0],[0,0,1]], dtype=float),  # C4^2: around z
    -np.eye(3),                                           # i: inversion
    np.array([[0,0,-1],[-1,0,0],[0,-1,0]], dtype=float), # S6 = i.C3
    np.array([[0,1,0],[1,0,0],[0,0,1]], dtype=float),    # sd: mirror x=y
    np.array([[0,-1,0],[1,0,0],[0,0,-1]], dtype=float),  # S4 = sh.C4
    np.array([[1,0,0],[0,1,0],[0,0,-1]], dtype=float),   # sh: mirror z=0
]


def verify_character_table():
    """Verify representatives give correct T1u characters (trace of 3x3 matrix)."""
    t1u_idx = IRREP_NAMES.index('T1u')
    for i, M in enumerate(REP_MATRICES):
        tr = np.trace(M)
        expected = CHAR_TABLE[t1u_idx, i]
        assert abs(tr - expected) < 1e-10, \
            f"T1u check failed for class {CLASS_NAMES[i]}: trace={tr}, expected={expected}"


def decompose_oh(perm_char):
    """Decompose permutation representation into O_h irreps."""
    perm_char = np.array(perm_char, dtype=float)
    result = {}
    for i, name in enumerate(IRREP_NAMES):
        mult = np.sum(CLASS_SIZES * CHAR_TABLE[i] * perm_char) / OH_ORDER
        m = int(round(mult))
        assert abs(mult - m) < 1e-6, f"Non-integer multiplicity {mult:.6f} for {name}"
        if m > 0:
            result[name] = m
    total = sum(m * IRREP_DIMS[n] for n, m in result.items())
    assert total == int(perm_char[0]), f"Dim check: {total} != {int(perm_char[0])}"
    return result


def compute_perm_character(vectors):
    """Compute O_h permutation-representation character for a set of vectors."""
    vecs = [np.array(v, dtype=float) for v in vectors]
    return [sum(1 for v in vecs if np.allclose(M @ v, v, atol=1e-10))
            for M in REP_MATRICES]


# ═══════════════════════════════════════════════════════════════════════════════
# LATTICE NEAREST NEIGHBOURS
# ═══════════════════════════════════════════════════════════════════════════════
def fcc_neighbors():
    """12 FCC nearest neighbours: all permutations of (+-1, +-1, 0)."""
    nbrs = []
    for i in range(3):
        for s1 in [1, -1]:
            for s2 in [1, -1]:
                v = [0, 0, 0]
                axes = [j for j in range(3) if j != i]
                v[axes[0]], v[axes[1]] = s1, s2
                nbrs.append(v)
    return nbrs

def sc_neighbors():
    """6 simple-cubic nearest neighbours: +-x, +-y, +-z."""
    nbrs = []
    for i in range(3):
        for s in [1, -1]:
            v = [0, 0, 0]; v[i] = s; nbrs.append(v)
    return nbrs

def bcc_neighbors():
    """8 BCC nearest neighbours: (+-1, +-1, +-1)."""
    return [[s1,s2,s3] for s1 in [1,-1] for s2 in [1,-1] for s3 in [1,-1]]


# ═══════════════════════════════════════════════════════════════════════════════
# MULTISET PARTITION ENUMERATION
# ═══════════════════════════════════════════════════════════════════════════════
def enumerate_partitions(elements, k):
    """All distinct partitions of a multiset into k non-empty groups.
    Groups are unordered; elements within groups are unordered."""
    n = len(elements)
    seen = set()
    for assignment in iter_product(range(k), repeat=n):
        groups = [[] for _ in range(k)]
        for idx, g in enumerate(assignment):
            groups[g].append(elements[idx])
        if any(len(g) == 0 for g in groups):
            continue
        canon = tuple(sorted(tuple(sorted(g)) for g in groups))
        seen.add(canon)
    return sorted(seen)


# ═══════════════════════════════════════════════════════════════════════════════
# LIE GROUP ADJOINT DIMENSIONS
# ═══════════════════════════════════════════════════════════════════════════════
# Compact simple Lie groups and their adjoint-representation dimensions
ADJOINT_DIMS = {
    1:  ['U(1)'],
    3:  ['SU(2)'],       # A1
    8:  ['SU(3)'],       # A2
    10: ['SO(5)'],       # B2 = C2
    14: ['G2'],
    15: ['SU(4)'],       # A3
    21: ['SO(7)'],       # B3
    24: ['SU(5)'],       # A4
    28: ['SO(8)'],       # D4
    35: ['SU(6)'],       # A5
    36: ['SO(9)'],       # B4
    45: ['SO(10)'],      # D5
    48: ['SU(7)'],       # A6
    52: ['F4'],
    55: ['SO(11)'],      # B5
    63: ['SU(8)'],       # A7
    66: ['SO(12)'],      # D6
    78: ['E6'],
}


def check_lie_match(partition):
    """Check if each group's sum matches a simple/abelian Lie group adjoint dim."""
    dims = tuple(sorted((sum(g) for g in partition), reverse=True))
    factors = []
    ok = True
    for d in dims:
        gs = ADJOINT_DIMS.get(d)
        if gs is None:
            ok = False; factors.append(None)
        else:
            factors.append(gs[0])
    gauge = ' x '.join(f for f in factors if f) if ok else None
    return {'dims': list(dims), 'match': ok, 'factors': factors, 'gauge': gauge}


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    verify_character_table()

    print("=" * 72)
    print("  PARTITION ANALYSIS: O_h LATTICE IRREPS vs GAUGE GROUPS")
    print("=" * 72)

    # ── 1. O_h decompositions ─────────────────────────────────────────────
    print("\n  S1. O_h DECOMPOSITIONS BY LATTICE TYPE\n")
    lattices = [
        ('Simple Cubic', sc_neighbors()),
        ('BCC',          bcc_neighbors()),
        ('FCC',          fcc_neighbors()),
    ]
    lattice_data = {}

    for name, nbrs in lattices:
        char = compute_perm_character(nbrs)
        decomp = decompose_oh(char)
        dims = sorted([IRREP_DIMS[ir] for ir in decomp for _ in range(decomp[ir])])
        parts = []
        for ir, m in sorted(decomp.items()):
            for _ in range(m):
                parts.append(f"{ir}({IRREP_DIMS[ir]})")
        print(f"  {name:>14s} (z={len(nbrs):>2d}):  {' + '.join(parts)}")
        print(f"  {'':>14s}         dims = {dims}\n")
        lattice_data[name] = {'z': len(nbrs), 'char': char, 'decomp': decomp, 'dims': dims}

    # ── 2. FCC partition table ────────────────────────────────────────────
    print("=" * 72)
    print("  S2. ALL 3-PARTITIONS OF FCC IRREPS {1, 2, 3, 3, 3}")
    print("=" * 72, "\n")

    fcc_dims = [1, 2, 3, 3, 3]
    parts = enumerate_partitions(fcc_dims, 3)

    print(f"  {'#':>2}  {'Partition (irrep dims in each group)':<38} {'Sums':>9}  Lie match")
    print("  " + "-" * 68)

    table = []
    matches = []
    for i, p in enumerate(parts, 1):
        info = check_lie_match(p)
        gstr = '  |  '.join('{' + ','.join(str(x) for x in g) + '}' for g in p)
        dstr = ' + '.join(str(d) for d in info['dims'])
        mstr = info['gauge'] if info['match'] else '-'
        marker = '  <--' if info['match'] else ''
        print(f"  {i:>2}  {gstr:<38} {dstr:>9}  {mstr}{marker}")
        entry = {'partition': [list(g) for g in p], 'dims': info['dims'],
                 'lie_match': info['match'], 'gauge': info['gauge']}
        table.append(entry)
        if info['match']:
            matches.append(entry)

    # ── 3. Summary statistics ─────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("  S3. STATISTICS")
    print(f"{'='*72}\n")

    N, M = len(parts), len(matches)
    print(f"  Total distinct 3-partitions of {{1,2,3,3,3}}:   {N}")
    print(f"  Partitions matching Lie group products:       {M}")
    print(f"  Match probability:  {M}/{N} = {M/N:.4f}")

    if matches:
        print(f"\n  The matching partition(s):")
        for m in matches:
            print(f"    dims {m['dims']}  -->  {m['gauge']}")

    sm_unique = (M == 1 and matches[0]['dims'] == [8, 3, 1])
    print(f"\n  8+3+1 = SU(3)xSU(2)xU(1) is the ONLY match: {sm_unique}")

    # Check all valid adjoint-dim triples that sum to 12
    print(f"\n  All adjoint-dim triples (a >= b >= c > 0, a+b+c = 12):")
    valid = sorted(d for d in ADJOINT_DIMS if d <= 12)
    found_triples = []
    for a in valid:
        for b in valid:
            if b > a: continue
            c = 12 - a - b
            if c < 1 or c > b or c not in ADJOINT_DIMS: continue
            realizable = any(
                tuple(sorted((sum(g) for g in p), reverse=True)) == (a, b, c) for p in parts
            )
            gs = f"{ADJOINT_DIMS[a][0]} x {ADJOINT_DIMS[b][0]} x {ADJOINT_DIMS[c][0]}"
            tag = "REALIZABLE" if realizable else "not realizable from {1,2,3,3,3}"
            print(f"    ({a}, {b}, {c})  =  {gs:30s}  [{tag}]")
            found_triples.append({'triple': [a,b,c], 'group': gs, 'realizable': realizable})

    # ── 4. Cross-lattice comparison ───────────────────────────────────────
    print(f"\n{'='*72}")
    print("  S4. CROSS-LATTICE: CAN OTHER LATTICES PRODUCE 8+3+1?")
    print(f"{'='*72}\n")

    cross = {}
    for name, data in lattice_data.items():
        dims = data['dims']
        z = data['z']
        total = sum(dims)
        if len(dims) < 3:
            print(f"  {name} (z={z}): only {len(dims)} irreps, cannot form 3 groups")
            cross[name] = {'dims': dims, 'can_partition': False, 'has_831': False}
            continue

        lp = enumerate_partitions(dims, 3)
        dim_sets = [tuple(sorted((sum(g) for g in p), reverse=True)) for p in lp]
        has_831 = (8, 3, 1) in dim_sets
        lmatches = [p for p in lp if check_lie_match(p)['match']]

        print(f"  {name} (z={z}): irreps = {dims},  total = {total}")
        print(f"    Distinct 3-partitions: {len(lp)}")
        print(f"    Contains 8+3+1:        {has_831}")
        print(f"    Lie group matches:     {len(lmatches)}")
        if lmatches:
            for p in lmatches:
                info = check_lie_match(p)
                print(f"      {info['dims']}  -->  {info['gauge']}")
        if not has_831 and total < 12:
            print(f"    (Sum of dims = {total} < 12, so 8+3+1 = 12 is impossible)")
        print()

        cross[name] = {
            'irrep_dims': dims, 'total_dim': total,
            'num_3_partitions': len(lp), 'has_831': has_831,
            'num_lie_matches': len(lmatches),
            'lie_match_details': [
                {'dims': check_lie_match(p)['dims'], 'gauge': check_lie_match(p)['gauge']}
                for p in lmatches
            ],
        }

    # ── 5. Interpretation ─────────────────────────────────────────────────
    print(f"{'='*72}")
    print("  S5. INTERPRETATION")
    print(f"{'='*72}")
    print(f"""
  The FCC lattice (z=12) is UNIQUE among common cubic lattice types.
  Its O_h decomposition gives irrep dimensions {{1, 2, 3, 3, 3}}.

  Of the {N} distinct ways to group these 5 irreps into 3 non-empty sets:
    - Exactly {M} has ALL group-sums matching a simple Lie adjoint dimension
    - That unique partition is  8 + 3 + 1  =  SU(3) x SU(2) x U(1)
    - This IS the Standard Model gauge group

  The partition 8+3+1 arises from grouping:
    {{2, 3, 3}} (sum=8)  |  {{3}} (sum=3)  |  {{1}} (sum=1)
    i.e. Eg + T2g + T2u (or T1u) -> 8,   T1u (or T2u) -> 3,   A1g -> 1

  Why is this unique?
    - Only two adjoint-dim triples sum to 12: (8,3,1) and (10,1,1)
    - (10,1,1) requires two groups summing to 1, but only one dim-1 irrep exists
    - So (8,3,1) is the ONLY possibility even in principle

  Neither SC (z=6, total=6) nor BCC (z=8, total=8) can reach sum=12.
  Only FCC provides the requisite 12 degrees of freedom.

  Coincidence probability: {M}/{N} = {100*M/N:.1f}%
""")

    # ── Save ──────────────────────────────────────────────────────────────
    results = {
        'lattice_decompositions': {
            name: {
                'coordination_number': d['z'],
                'permutation_character': [int(x) for x in d['char']],
                'oh_irreps': d['decomp'],
                'irrep_dimensions': d['dims'],
            } for name, d in lattice_data.items()
        },
        'fcc_partition_analysis': {
            'input_irrep_dims': fcc_dims,
            'total_3_partitions': N,
            'partition_table': table,
            'lie_group_matches': matches,
            'num_matches': M,
            'match_probability': round(M / N, 6),
            'sm_is_unique_match': sm_unique,
        },
        'valid_adjoint_triples_sum12': found_triples,
        'cross_lattice_comparison': cross,
        'adjoint_dims_up_to_12': {str(d): g for d, g in ADJOINT_DIMS.items() if d <= 12},
    }

    outdir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, 'partition_analysis.json')
    with open(outpath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {outpath}")


if __name__ == '__main__':
    main()
