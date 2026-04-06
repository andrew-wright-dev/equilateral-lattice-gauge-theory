#!/usr/bin/env python3
"""
Independent Verification of Two Key Results
=============================================
Part A: O_h decomposition from scratch (different method)
Part B: Zero-monopole result from scratch (different size, seed, algorithm)
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "independent_verification.json")
BETA = 2 / (8*np.pi**2/861)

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
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    with open(OUT_PATH, 'w') as f:
        json.dump(cl(data), f, indent=2)


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("INDEPENDENT VERIFICATION OF KEY RESULTS")
    log("=" * 70)

    # ==================================================================
    # PART A: O_h DECOMPOSITION FROM SCRATCH
    # ==================================================================
    log(f"\n{'='*70}")
    log("PART A: INDEPENDENT O_h DECOMPOSITION")
    log("Method: build 24 proper rotations of cube, then add inversion")
    log(f"{'='*70}")

    # Build 24 proper rotations of the cube by composing axis rotations
    # The rotation group O has 24 elements:
    # 1 identity, 6 face rotations (C4, C4^3), 3 face rotations (C4^2=C2),
    # 8 vertex rotations (C3, C3^2), 6 edge rotations (C2)

    def rot_x(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1,0,0],[0,c,-s],[0,s,c]])

    def rot_y(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c,0,s],[0,1,0],[-s,0,c]])

    def rot_z(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c,-s,0],[s,c,0],[0,0,1]])

    # Generate all 24 proper rotations by composing face/vertex/edge rotations
    proper = []

    # Identity
    proper.append(np.eye(3))

    # 6 face rotations (90 and 270 about each axis)
    for ax_func in [rot_x, rot_y, rot_z]:
        proper.append(ax_func(np.pi/2))
        proper.append(ax_func(-np.pi/2))

    # 3 face rotations (180 about each axis)
    for ax_func in [rot_x, rot_y, rot_z]:
        proper.append(ax_func(np.pi))

    # 8 vertex rotations (120 and 240 about body diagonals)
    for sx in [1, -1]:
        for sy in [1, -1]:
            for sz in [1, -1]:
                # Rotation by 120 about (sx,sy,sz)/sqrt(3)
                # R(120, n) where n = (sx,sy,sz)/sqrt(3)
                # Using Rodrigues formula
                axis = np.array([sx, sy, sz], dtype=float) / np.sqrt(3)
                for angle in [2*np.pi/3, 4*np.pi/3]:
                    c = np.cos(angle); s = np.sin(angle)
                    K = np.array([[0, -axis[2], axis[1]],
                                  [axis[2], 0, -axis[0]],
                                  [-axis[1], axis[0], 0]])
                    R = np.eye(3) + s*K + (1-c)*(K@K)
                    # Check if already in list
                    already = False
                    for p in proper:
                        if np.allclose(R, p, atol=1e-10):
                            already = True; break
                    if not already:
                        proper.append(R)

    # 6 edge rotations (180 about edge midpoints: axes like (1,1,0)/sqrt(2))
    edge_axes = [
        [1,1,0], [1,-1,0], [1,0,1], [1,0,-1], [0,1,1], [0,1,-1]
    ]
    for ax in edge_axes:
        axis = np.array(ax, dtype=float) / np.linalg.norm(ax)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + 0*K + 2*(K@K)  # cos(pi)=-1, sin(pi)=0: R = I + 2K^2
        R = -np.eye(3) + 2*np.outer(axis, axis)  # simpler: R = 2nn^T - I
        already = False
        for p in proper:
            if np.allclose(R, p, atol=1e-10):
                already = True; break
        if not already:
            proper.append(R)

    log(f"  Proper rotations generated: {len(proper)} (expected 24)")

    # Full O_h = proper rotations + improper (proper * inversion)
    inv = -np.eye(3)
    full_oh = []
    for R in proper:
        full_oh.append(R.copy())
    for R in proper:
        IR = inv @ R
        already = False
        for g in full_oh:
            if np.allclose(IR, g, atol=1e-10):
                already = True; break
        if not already:
            full_oh.append(IR)

    log(f"  Full O_h generated: {len(full_oh)} (expected 48)")

    # The 12 FCC NN vectors
    nn = []
    for s1 in [1,-1]:
        for s2 in [1,-1]:
            nn.append(np.array([s1,s2,0], dtype=float))
            nn.append(np.array([s1,0,s2], dtype=float))
            nn.append(np.array([0,s1,s2], dtype=float))

    log(f"  NN vectors: {len(nn)}")

    # Compute the permutation of NN vectors under each O_h element
    def find_nn(v):
        for i, n in enumerate(nn):
            if np.allclose(v, n, atol=1e-10): return i
        return -1

    # Character = number of fixed points (NN vectors mapped to themselves)
    chars_12 = []
    for g in full_oh:
        n_fixed = sum(1 for v in nn if np.allclose(g @ v, v, atol=1e-10))
        chars_12.append(n_fixed)

    # Conjugacy classes
    def conj_class_key(g):
        return (round(np.linalg.det(g)), round(np.trace(g), 6))

    classes_dict = {}
    for i, g in enumerate(full_oh):
        key = conj_class_key(g)
        if key not in classes_dict:
            classes_dict[key] = []
        classes_dict[key].append(i)

    # Need to split classes with same (det, trace) but different conjugacy
    # Do full conjugacy computation
    conj_classes = []
    assigned = set()
    for i, g in enumerate(full_oh):
        if i in assigned: continue
        cc = set()
        for j, h in enumerate(full_oh):
            conj = h @ g @ np.linalg.inv(h)
            for k, gk in enumerate(full_oh):
                if np.allclose(conj, gk, atol=1e-10):
                    cc.add(k); break
        conj_classes.append(sorted(cc))
        assigned.update(cc)

    log(f"  Conjugacy classes: {len(conj_classes)} (expected 10)")
    log(f"  Class sizes: {sorted(len(c) for c in conj_classes)}")

    # Standard O_h classes: sizes 1,1,3,3,6,6,6,6,8,8
    # Map our classes to standard ordering
    standard_order = [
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

    class_map = [None]*10
    used = set()
    for si, sc in enumerate(standard_order):
        for ci, cc in enumerate(conj_classes):
            if ci in used: continue
            g0 = full_oh[cc[0]]
            d = round(np.linalg.det(g0))
            t = round(np.trace(g0), 4)
            if d == sc['det'] and abs(t - sc['trace']) < 0.01 and len(cc) == sc['size']:
                class_map[si] = ci; used.add(ci); break

    all_mapped = all(x is not None for x in class_map)
    log(f"  All classes mapped: {all_mapped}")

    # Character of 12-dim representation per standard class
    char_12_by_class = []
    for si in range(10):
        ci = class_map[si]
        rep = conj_classes[ci][0]  # representative element
        char_12_by_class.append(chars_12[rep])

    log(f"  12-dim character: {char_12_by_class}")

    # O_h character table
    irrep_names = ['A1g','A2g','Eg','T1g','T2g','A1u','A2u','Eu','T1u','T2u']
    irrep_dims =  [1, 1, 2, 3, 3, 1, 1, 2, 3, 3]
    char_table = np.array([
        [ 1,  1,  1,  1,  1,  1,  1,  1,  1,  1],
        [ 1,  1,  1, -1, -1,  1,  1,  1, -1, -1],
        [ 2, -1,  2,  0,  0,  2, -1,  2,  0,  0],
        [ 3,  0, -1,  1, -1,  3,  0, -1,  1, -1],
        [ 3,  0, -1, -1,  1,  3,  0, -1, -1,  1],
        [ 1,  1,  1,  1,  1, -1, -1, -1, -1, -1],
        [ 1,  1,  1, -1, -1, -1, -1, -1,  1,  1],
        [ 2, -1,  2,  0,  0, -2,  1, -2,  0,  0],
        [ 3,  0, -1,  1, -1, -3,  0,  1, -1,  1],
        [ 3,  0, -1, -1,  1, -3,  0,  1,  1, -1],
    ], dtype=float)
    class_sizes = [1, 8, 3, 6, 6, 1, 8, 3, 6, 6]

    # Decompose
    decomp = {}
    for i in range(10):
        n_i = sum(class_sizes[c] * char_12_by_class[c] * char_table[i,c]
                  for c in range(10)) / 48
        decomp[irrep_names[i]] = int(round(n_i))

    total_dim = sum(decomp[n]*d for n,d in zip(irrep_names, irrep_dims))
    decomp_str = " + ".join(f"{decomp[n]}x{n}({d})" for n,d in zip(irrep_names, irrep_dims) if decomp[n] > 0)

    log(f"\n  DECOMPOSITION: 12 = {decomp_str}")
    log(f"  Total dimension: {total_dim}")

    # Compare to expected
    expected = {'A1g':1, 'A2g':0, 'Eg':1, 'T1g':0, 'T2g':1,
                'A1u':0, 'A2u':0, 'Eu':0, 'T1u':1, 'T2u':1}
    match = all(decomp.get(k,0) == v for k,v in expected.items())

    log(f"\n  Expected: A1g(1) + Eg(2) + T2g(3) + T1u(3) + T2u(3)")
    log(f"  Match: {'YES - CONFIRMED' if match else 'NO - DISCREPANCY!'}")

    if match:
        log(f"  The 8+3+1 decomposition is INDEPENDENTLY VERIFIED.")
        log(f"    '8' = Eg(2) + T2g(3) + T1u(3) = SU(3) colour sector")
        log(f"    '3' = T2u(3) = SU(2) weak sector")
        log(f"    '1' = A1g(1) = U(1) electromagnetic sector")

    results['part_a'] = {
        'n_oh_elements': len(full_oh),
        'n_classes': len(conj_classes),
        'decomposition': decomp,
        'total_dim': total_dim,
        'matches_expected': match,
        'character': char_12_by_class,
    }
    save(results)

    # ==================================================================
    # PART B: INDEPENDENT ZERO-MONOPOLE VERIFICATION
    # ==================================================================
    log(f"\n{'='*70}")
    log("PART B: INDEPENDENT ZERO-MONOPOLE VERIFICATION")
    log("Method: FCC N=6 (different from N=8), different seed, different 3-cell finder")
    log(f"{'='*70}")

    # Build FCC N=6
    N = 6
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz = np.mgrid[0:N,0:N,0:N]
    o = np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos = np.vstack([o+b for b in basis])
    Nn = len(pos); box = N*a
    tree = cKDTree(pos, boxsize=box)
    nd = a/np.sqrt(2)
    anb = tree.query_ball_point(pos, nd*1.05)
    nbs = [sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]

    edges = []; edge_idx = {}
    for i in range(Nn):
        for j in nbs[i]:
            if j>i: edge_idx[(i,j)]=len(edges); edges.append((i,j))
    N_links = len(edges)

    log(f"  FCC N={N}: {Nn} nodes, {N_links} links")

    # Find tetrahedra using DIFFERENT algorithm: for each triangle, find the 4th vertex
    log(f"  Finding tetrahedra (different algorithm: triangle-based)...")
    t0 = time.time()
    triangles = []
    for i in range(Nn):
        for j in nbs[i]:
            if j>i:
                for k in nb_sets[i] & nb_sets[j]:
                    if k>j:
                        triangles.append((i,j,k))

    # For each triangle, find vertices connected to ALL 3 triangle vertices
    tets = set()
    for i,j,k in triangles:
        common = nb_sets[i] & nb_sets[j] & nb_sets[k]
        for l in common:
            tet = tuple(sorted([i,j,k,l]))
            tets.add(tet)
    tets = sorted(tets)
    log(f"  Tetrahedra: {len(tets)} ({time.time()-t0:.1f}s)")

    # Find octahedra using DIFFERENT algorithm: NNN pairs with 4 common NNs
    log(f"  Finding octahedra (NNN pair method)...")
    t0 = time.time()
    nnn_pairs = tree.query_pairs(a*1.05)
    octs = set()
    for i,j in nnn_pairs:
        if i>=Nn or j>=Nn: continue
        if j in nb_sets[i]: continue  # skip NNs
        common = nb_sets[i] & nb_sets[j]
        if len(common) == 4:
            verts = tuple(sorted([i,j]+sorted(common)))
            if len(verts) == 6:
                octs.add(verts)
    octs = sorted(octs)
    log(f"  Octahedra: {len(octs)} ({time.time()-t0:.1f}s)")

    N_3cells = len(tets) + len(octs)
    log(f"  Total 3-cells: {N_3cells}")
    log(f"  Per node: {len(tets)*4/Nn:.1f} tet-vertices, {len(octs)*6/Nn:.1f} oct-vertices")

    # Get faces for each 3-cell
    def tet_faces(tet):
        i,j,k,l = tet
        return [(i,j,k),(i,j,l),(i,k,l),(j,k,l)]

    def oct_faces(verts):
        faces = []
        vs = list(verts)
        for a in range(6):
            for b in range(a+1,6):
                for c in range(b+1,6):
                    va,vb,vc = vs[a],vs[b],vs[c]
                    if vb in nb_sets[va] and vc in nb_sets[va] and vc in nb_sets[vb]:
                        faces.append(tuple(sorted([va,vb,vc])))
        return faces

    # Verify tiling
    face_count = {}
    for tet in tets:
        for f in tet_faces(tet):
            key = tuple(sorted(f))
            face_count[key] = face_count.get(key,0) + 1
    for oct_v in octs:
        for f in oct_faces(oct_v):
            key = tuple(sorted(f))
            face_count[key] = face_count.get(key,0) + 1

    n_with_2 = sum(1 for v in face_count.values() if v==2)
    n_total_faces = len(face_count)
    log(f"  Tiling check: {n_with_2}/{n_total_faces} faces shared by exactly 2 cells")
    log(f"  Triangles: {len(triangles)}")
    tiling_ok = n_with_2 == len(triangles) and n_total_faces == len(triangles)
    log(f"  Tiling complete: {tiling_ok}")

    # Build gauge MC structures
    plaq_edges = []
    for i,j,k in triangles:
        plaq_edges.append([(edge_idx[(i,j)],+1),(edge_idx[(j,k)],+1),(edge_idx[(i,k)],-1)])

    l2p = [[] for _ in range(N_links)]
    for pi, el in enumerate(plaq_edges):
        for eidx, _ in el:
            l2p[eidx].append((pi, el))

    # Generate gauge configs with DIFFERENT seed (seed=12345)
    log(f"\n  Generating gauge configurations (seed=12345, different from previous)...")
    rng = np.random.default_rng(12345)
    theta = np.zeros(N_links)
    delta = 0.3

    # Tune
    for _ in range(8):
        acc = 0
        for lid in range(N_links):
            old = theta[lid]
            new = old + delta*rng.uniform(-1,1)
            new = (new+np.pi)%(2*np.pi)-np.pi
            dS = 0.0
            for pi, el in l2p[lid]:
                oa = sum(s*(old if e==lid else theta[e]) for e,s in el)
                na = sum(s*(new if e==lid else theta[e]) for e,s in el)
                dS += -BETA*(np.cos(na)-np.cos(oa))
            if dS<0 or rng.random()<np.exp(-dS):
                theta[lid]=new; acc+=1
        acc /= N_links
        if acc>0.55: delta*=1.1
        elif acc<0.45: delta*=0.9
    log(f"  Tuned delta={delta:.4f}")

    # Thermalise
    log(f"  Thermalising (5000 sweeps)...")
    t0 = time.time()
    for sw in range(5000):
        for lid in range(N_links):
            old = theta[lid]
            new = old + delta*rng.uniform(-1,1)
            new = (new+np.pi)%(2*np.pi)-np.pi
            dS = 0.0
            for pi, el in l2p[lid]:
                oa = sum(s*(old if e==lid else theta[e]) for e,s in el)
                na = sum(s*(new if e==lid else theta[e]) for e,s in el)
                dS += -BETA*(np.cos(na)-np.cos(oa))
            if dS<0 or rng.random()<np.exp(-dS):
                theta[lid]=new
        if sw % 1000 == 0:
            pv = np.mean([np.cos(sum(s*theta[e] for e,s in pe)) for pe in plaq_edges[:200]])
            log(f"    Sweep {sw}: <plaq>={pv:.6f}")
    log(f"  Thermalised in {time.time()-t0:.0f}s")

    # Collect 100 configs and measure monopoles
    log(f"  Collecting 100 configs and measuring monopoles...")
    n_configs = 100
    total_monopoles = 0
    configs_with_mono = 0

    def plaq_angle(theta_arr, tri):
        i,j,k = sorted(tri)
        return theta_arr[edge_idx[(i,j)]] + theta_arr[edge_idx[(j,k)]] - theta_arr[edge_idx[(i,k)]]

    for ci in range(n_configs):
        # 100 sweeps between configs
        for _ in range(100):
            for lid in range(N_links):
                old = theta[lid]
                new = old + delta*rng.uniform(-1,1)
                new = (new+np.pi)%(2*np.pi)-np.pi
                dS = 0.0
                for pi, el in l2p[lid]:
                    oa = sum(s*(old if e==lid else theta[e]) for e,s in el)
                    na = sum(s*(new if e==lid else theta[e]) for e,s in el)
                    dS += -BETA*(np.cos(na)-np.cos(oa))
                if dS<0 or rng.random()<np.exp(-dS):
                    theta[lid]=new

        # Count monopoles in all 3-cells
        n_mono_this = 0

        # Tetrahedra
        for tet in tets:
            flux = 0.0
            for face in tet_faces(tet):
                raw = plaq_angle(theta, face)
                proj = raw - 2*np.pi*np.round(raw/(2*np.pi))
                flux += proj
            Q = int(np.round(flux/(2*np.pi)))
            if Q != 0: n_mono_this += 1

        # Octahedra
        for oct_v in octs:
            flux = 0.0
            for face in oct_faces(oct_v):
                raw = plaq_angle(theta, face)
                proj = raw - 2*np.pi*np.round(raw/(2*np.pi))
                flux += proj
            Q = int(np.round(flux/(2*np.pi)))
            if Q != 0: n_mono_this += 1

        total_monopoles += n_mono_this
        if n_mono_this > 0: configs_with_mono += 1

        if (ci+1) % 20 == 0:
            log(f"    Config {ci+1}/{n_configs}: monopoles in this config = {n_mono_this}, "
                f"cumulative = {total_monopoles}")

    log(f"\n  MONOPOLE RESULTS (N={N}, seed=12345):")
    log(f"    Total monopoles found: {total_monopoles}")
    log(f"    Configs with monopoles: {configs_with_mono}/{n_configs}")
    log(f"    Monopole density: {total_monopoles/(n_configs*N_3cells):.8f}")

    zero_confirmed = total_monopoles == 0
    log(f"\n    ZERO MONOPOLES: {'CONFIRMED' if zero_confirmed else 'NOT CONFIRMED!'}")

    if zero_confirmed:
        log(f"    The zero-monopole result is INDEPENDENTLY VERIFIED.")
        log(f"    Different lattice size (N=6 vs N=8), different random seed (12345 vs 42),")
        log(f"    different 3-cell finding algorithm (triangle-based vs direct enumeration).")
        log(f"    100 gauge configs, {N_3cells} 3-cells each = {n_configs*N_3cells} checks. All zero.")
    else:
        log(f"    DISCREPANCY: {total_monopoles} monopoles found. Investigate!")

    results['part_b'] = {
        'N': N, 'Nn': Nn, 'N_links': N_links,
        'N_tets': len(tets), 'N_octs': len(octs), 'N_3cells': N_3cells,
        'tiling_complete': tiling_ok,
        'seed': 12345,
        'n_configs': n_configs,
        'total_monopoles': total_monopoles,
        'configs_with_monopoles': configs_with_mono,
        'zero_confirmed': zero_confirmed,
    }
    save(results)

    # ==================================================================
    # FINAL VERDICT
    # ==================================================================
    log(f"\n{'='*70}")
    log("FINAL VERIFICATION VERDICT")
    log(f"{'='*70}")

    log(f"\n  PART A: O_h decomposition of 12 FCC links")
    log(f"    Method: 24 proper rotations + inversion (different from previous)")
    log(f"    Result: {decomp_str}")
    log(f"    Matches expected: {match}")
    log(f"    STATUS: {'INDEPENDENTLY CONFIRMED' if match else 'DISCREPANCY'}")

    log(f"\n  PART B: Zero monopoles on FCC proper dual lattice")
    log(f"    Method: N=6 (vs N=8), seed=12345 (vs 42), triangle-based 3-cell finder")
    log(f"    Result: {total_monopoles} monopoles in {n_configs*N_3cells} cell-checks")
    log(f"    STATUS: {'INDEPENDENTLY CONFIRMED' if zero_confirmed else 'DISCREPANCY'}")

    both_confirmed = match and zero_confirmed
    log(f"\n  OVERALL: {'BOTH RESULTS INDEPENDENTLY VERIFIED' if both_confirmed else 'VERIFICATION INCOMPLETE'}")

    results['verdict'] = {
        'oh_confirmed': match,
        'monopole_confirmed': zero_confirmed,
        'both_confirmed': both_confirmed,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
