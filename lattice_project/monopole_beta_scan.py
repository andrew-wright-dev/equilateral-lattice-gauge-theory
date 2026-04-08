#!/usr/bin/env python3
"""
Monopole beta scan: compact U(1) MC on FCC and Cubic lattices.
FCC: triangular Wilson action, tetrahedral-octahedral dual monopoles.
Cubic: square Wilson action, cube-based DeGrand-Toussaint monopoles.
"""

import numpy as np
from scipy.spatial import cKDTree
from multiprocessing import Pool
import json, time, os, math
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
N_WORKERS = 14
N_THERM = 5000
N_CONFIGS = 100
MEAS_EVERY = 20


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Lattice builders ─────────────────────────────────────────────────

def build_fcc(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    Nn = len(pos); box = N * a
    tree = cKDTree(pos, boxsize=box)
    anb = tree.query_ball_point(pos, a / np.sqrt(2) * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(Nn)]
    return pos, nbs, Nn, box


def build_cubic(N):
    pos = np.array([[float(x), float(y), float(z)]
                    for x in range(N) for y in range(N) for z in range(N)])
    Nn = len(pos); box = float(N)
    tree = cKDTree(pos, boxsize=box)
    anb = tree.query_ball_point(pos, 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:6] for i in range(Nn)]
    return pos, nbs, Nn, box


def enum_links(nbs, Nn):
    edges, idx = [], {}
    for i in range(Nn):
        for j in nbs[i]:
            if j > i:
                idx[(i, j)] = len(edges); edges.append((i, j))
    return edges, idx


# ── FCC geometry ─────────────────────────────────────────────────────

def find_triangles(nbs, Nn):
    nbs_s = [frozenset(nbs[i]) for i in range(Nn)]
    tris = []
    for i in range(Nn):
        for j in nbs[i]:
            if j <= i: continue
            for k in nbs_s[i] & nbs_s[j]:
                if k > j: tris.append((i, j, k))
    return tris


def find_tetrahedra(nbs, Nn):
    nbs_s = [frozenset(nbs[i]) for i in range(Nn)]
    tets = set()
    for i in range(Nn):
        for j in nbs[i]:
            if j <= i: continue
            cij = nbs_s[i] & nbs_s[j]
            for k in cij:
                if k <= j: continue
                for l in cij & nbs_s[k]:
                    if l > k: tets.add((i, j, k, l))
    return sorted(tets)


def find_octahedra(nbs, Nn, pos, box):
    nbs_s = [frozenset(nbs[i]) for i in range(Nn)]
    tree = cKDTree(pos, boxsize=box)
    pairs = tree.query_pairs(1.05)  # NNN distance = a = 1.0
    octs = set()
    for i, j in pairs:
        if j in nbs_s[i]: continue
        c = nbs_s[i] & nbs_s[j]
        if len(c) == 4:
            v = tuple(sorted([i, j] + sorted(c)))
            if len(v) == 6: octs.add(v)
    return sorted(octs)


def face_orient(face, cell_verts, pos, box):
    """Return +1 if sorted-vertex circulation gives outward normal, else -1."""
    i, j, k = face  # already sorted
    pi = pos[i]
    dpj = pos[j] - pi; dpj -= box * np.round(dpj / box)
    dpk = pos[k] - pi; dpk -= box * np.round(dpk / box)
    normal = np.cross(dpj, dpk)
    # Cell centroid relative to pi
    ctr = np.zeros(3)
    for v in cell_verts:
        d = pos[v] - pi; d -= box * np.round(d / box)
        ctr += d
    ctr /= len(cell_verts)
    # Face centroid relative to pi
    fc = (dpj + dpk) / 3.0
    # Outward means normal points away from cell centroid
    return -1.0 if np.dot(normal, ctr - fc) > 0 else 1.0


def build_cell_faces(tets, octs, nbs, Nn, pos, box):
    """Build oriented face lists for all 3-cells (tets + octs)."""
    nbs_s = [frozenset(nbs[i]) for i in range(Nn)]
    cells = []
    for tet in tets:
        vl = list(tet); i, j, k, l = tet
        raw = [(i,j,k), (i,j,l), (i,k,l), (j,k,l)]
        cells.append([(face_orient(f, vl, pos, box), f) for f in raw])
    for ov in octs:
        vl = list(ov); fs = []
        for a in range(6):
            for b in range(a+1, 6):
                for c in range(b+1, 6):
                    va, vb, vc = vl[a], vl[b], vl[c]
                    if vb in nbs_s[va] and vc in nbs_s[va] and vc in nbs_s[vb]:
                        fs.append(tuple(sorted([va, vb, vc])))
        cells.append([(face_orient(f, vl, pos, box), f) for f in fs])
    return cells


# ── Cubic geometry ───────────────────────────────────────────────────

def find_squares(nbs, Nn):
    nbs_s = [frozenset(nbs[i]) for i in range(Nn)]
    seen = set(); sqs = []
    for i in range(Nn):
        for j in nbs[i]:
            for k in nbs[j]:
                if k == i or k in nbs_s[i]: continue
                for l in nbs_s[k] & nbs_s[i]:
                    if l == j: continue
                    c = tuple(sorted([i, j, k, l]))
                    if c not in seen:
                        seen.add(c); sqs.append((i, j, k, l))
    return sqs


def build_cubes(N, eidx):
    """Build cube face data with DeGrand-Toussaint orientation signs."""
    def ni(x, y, z):
        return ((x % N) * N + (y % N)) * N + (z % N)

    def ed(a, b):
        return (eidx[(min(a, b), max(a, b))], +1 if a < b else -1)

    cubes = []
    for x in range(N):
        for y in range(N):
            for z in range(N):
                v = {(dx, dy, dz): ni(x+dx, y+dy, z+dz)
                     for dx in range(2) for dy in range(2) for dz in range(2)}
                # 6 faces: (sign, circulation vertices)
                # Signs from consistent outward normals via cross-product convention
                specs = [
                    (-1, [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]),  # xy at z,   norm -z
                    (+1, [(0,0,1),(1,0,1),(1,1,1),(0,1,1)]),  # xy at z+1, norm +z
                    (+1, [(0,0,0),(1,0,0),(1,0,1),(0,0,1)]),  # xz at y,   norm -y
                    (-1, [(0,1,0),(1,1,0),(1,1,1),(0,1,1)]),  # xz at y+1, norm +y
                    (-1, [(0,0,0),(0,1,0),(0,1,1),(0,0,1)]),  # yz at x,   norm -x
                    (+1, [(1,0,0),(1,1,0),(1,1,1),(1,0,1)]),  # yz at x+1, norm +x
                ]
                cf = []
                for s, corners in specs:
                    ns = [v[c] for c in corners]
                    cf.append((s, [ed(ns[i], ns[(i+1) % 4]) for i in range(4)]))
                cubes.append(cf)
    return cubes


# ── Plaquette data for Wilson action ─────────────────────────────────

def build_tri_plaq(eidx, tris):
    pd = []
    for i, j, k in tris:
        pd.append([
            (eidx[(min(i,j), max(i,j))], +1 if i < j else -1),
            (eidx[(min(j,k), max(j,k))], +1 if j < k else -1),
            (eidx[(min(i,k), max(i,k))], -1 if i < k else +1)])
    return pd


def build_sq_plaq(eidx, sqs):
    pd = []
    for i, j, k, l in sqs:
        pd.append([(eidx[(min(a,b), max(a,b))], +1 if a < b else -1)
                    for a, b in [(i,j), (j,k), (k,l), (l,i)]])
    return pd


def build_l2p(pd, Nl):
    l2p = [[] for _ in range(Nl)]
    for pi, es in enumerate(pd):
        for ei, _ in es:
            l2p[ei].append((pi, es))
    return l2p


# ── MC sweep ─────────────────────────────────────────────────────────

def mc_sweep(theta, l2p, beta, delta, rng, Nl):
    acc = 0
    for lid in range(Nl):
        old = theta[lid]
        new = old + delta * rng.uniform(-1, 1)
        new = (new + np.pi) % (2 * np.pi) - np.pi
        dS = 0.0
        for _, el in l2p[lid]:
            oa = sum(s * (old if e == lid else theta[e]) for e, s in el)
            na = sum(s * (new if e == lid else theta[e]) for e, s in el)
            dS -= beta * (np.cos(na) - np.cos(oa))
        if dS < 0 or rng.random() < np.exp(-dS):
            theta[lid] = new; acc += 1
    return acc / Nl


# ── Monopole detection ───────────────────────────────────────────────

def count_mono_fcc(theta, eidx, cells):
    """Count monopoles in oriented tet-oct 3-cells."""
    n = 0
    for cell in cells:
        total = 0.0
        for sign, (i, j, k) in cell:
            raw = theta[eidx[(i,j)]] + theta[eidx[(j,k)]] - theta[eidx[(i,k)]]
            total += sign * (raw - 2 * np.pi * round(raw / (2 * np.pi)))
        if abs(round(total / (2 * np.pi))) >= 1:
            n += 1
    return n


def count_mono_cubic(theta, cubes):
    """Count monopoles via cube-based DeGrand-Toussaint."""
    n = 0
    for cf in cubes:
        total = 0.0
        for sign, edges in cf:
            raw = sum(s * theta[e] for e, s in edges)
            total += sign * (raw - 2 * np.pi * round(raw / (2 * np.pi)))
        if abs(round(total / (2 * np.pi))) >= 1:
            n += 1
    return n


# ── Worker functions ─────────────────────────────────────────────────

def fcc_worker(args):
    beta, N, seed = args
    t0 = time.time()

    # Build lattice and geometry
    pos, nbs, Nn, box = build_fcc(N)
    _, eidx = enum_links(nbs, Nn)
    Nl = len(eidx)
    tris = find_triangles(nbs, Nn)
    pd = build_tri_plaq(eidx, tris)
    l2p = build_l2p(pd, Nl)

    # 3-cells for monopole detection
    tets = find_tetrahedra(nbs, Nn)
    octs = find_octahedra(nbs, Nn, pos, box)
    cells = build_cell_faces(tets, octs, nbs, Nn, pos, box)
    Nc = len(cells)

    # MC with adaptive step size — cold start thermalises faster at high beta
    rng = np.random.default_rng(seed)
    theta = np.zeros(Nl)
    delta = min(1.0, np.sqrt(2.0 / max(beta * 6, 1.0)))

    # Pre-tune: 50 fast sweeps to find good delta
    for _ in range(50):
        a = mc_sweep(theta, l2p, beta, delta, rng, Nl)
        if a > 0.55: delta *= 1.15
        elif a < 0.35: delta *= 0.85

    # Thermalise with continued tuning
    asum, an = 0.0, 0
    for sw in range(N_THERM):
        a = mc_sweep(theta, l2p, beta, delta, rng, Nl)
        asum += a; an += 1
        if sw < 4000 and (sw + 1) % 100 == 0:
            r = asum / an
            if r > 0.55: delta *= 1.1
            elif r < 0.35: delta *= 0.9
            asum, an = 0.0, 0

    # Measurement phase
    pvals, mvals, accs = [], [], []
    for _ in range(N_CONFIGS):
        for _ in range(MEAS_EVERY):
            accs.append(mc_sweep(theta, l2p, beta, delta, rng, Nl))
        pv = sum(np.cos(sum(s * theta[e] for e, s in pe)) for pe in pd) / len(pd)
        pvals.append(pv)
        mvals.append(count_mono_fcc(theta, eidx, cells))

    return {
        'beta': float(beta),
        'avg_plaq': float(np.mean(pvals)),
        'std_plaq': float(np.std(pvals)),
        'monopole_density': float(np.mean(mvals)) / Nc,
        'std_mono_density': float(np.std([m / Nc for m in mvals])),
        'acceptance': float(np.mean(accs)),
        'N_cells': Nc, 'N_tet': len(tets), 'N_oct': len(octs),
        'N_links': Nl, 'N_plaq': len(pd),
        'elapsed': time.time() - t0,
    }


def cubic_worker(args):
    beta, N, seed = args
    t0 = time.time()

    # Build lattice and geometry
    _, nbs, Nn, _ = build_cubic(N)
    _, eidx = enum_links(nbs, Nn)
    Nl = len(eidx)
    sqs = find_squares(nbs, Nn)
    pd = build_sq_plaq(eidx, sqs)
    l2p = build_l2p(pd, Nl)
    cubes = build_cubes(N, eidx)
    Nc = len(cubes)

    # MC - cold start, each cubic link touches ~4 square plaquettes
    rng = np.random.default_rng(seed)
    theta = np.zeros(Nl)
    delta = min(1.0, np.sqrt(2.0 / max(beta * 4, 1.0)))

    for _ in range(50):
        a = mc_sweep(theta, l2p, beta, delta, rng, Nl)
        if a > 0.55: delta *= 1.15
        elif a < 0.35: delta *= 0.85

    asum, an = 0.0, 0
    for sw in range(N_THERM):
        a = mc_sweep(theta, l2p, beta, delta, rng, Nl)
        asum += a; an += 1
        if sw < 4000 and (sw + 1) % 100 == 0:
            r = asum / an
            if r > 0.55: delta *= 1.1
            elif r < 0.35: delta *= 0.9
            asum, an = 0.0, 0

    pvals, mvals, accs = [], [], []
    for _ in range(N_CONFIGS):
        for _ in range(MEAS_EVERY):
            accs.append(mc_sweep(theta, l2p, beta, delta, rng, Nl))
        pv = sum(np.cos(sum(s * theta[e] for e, s in pe)) for pe in pd) / len(pd)
        pvals.append(pv)
        mvals.append(count_mono_cubic(theta, cubes))

    return {
        'beta': float(beta),
        'avg_plaq': float(np.mean(pvals)),
        'std_plaq': float(np.std(pvals)),
        'monopole_density': float(np.mean(mvals)) / Nc,
        'std_mono_density': float(np.std([m / Nc for m in mvals])),
        'acceptance': float(np.mean(accs)),
        'N_cubes': Nc, 'N_links': Nl, 'N_plaq': len(pd),
        'elapsed': time.time() - t0,
    }


# ── Main ─────────────────────────────────────────────────────────────

def clean(o):
    if isinstance(o, (np.floating,)):
        v = float(o); return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    return o


def main():
    log("MONOPOLE BETA SCAN — Compact U(1)")
    log("=" * 65)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    fcc_betas = [1.0, 2.0, 4.0, 6.0, 10.0, 15.0, 21.8]
    cubic_betas = [0.5, 1.0, 2.0, 4.0]

    fcc_args = [(b, 8, 1000 + i) for i, b in enumerate(fcc_betas)]
    cub_args = [(b, 10, 2000 + i) for i, b in enumerate(cubic_betas)]

    log(f"FCC N=8: beta = {fcc_betas}")
    log(f"Cubic N=10: beta = {cubic_betas}")
    log(f"Workers={N_WORKERS}, therm={N_THERM}, configs={N_CONFIGS}, "
        f"meas_every={MEAS_EVERY}")
    t0 = time.time()

    with Pool(N_WORKERS) as pool:
        ff = [pool.apply_async(fcc_worker, (a,)) for a in fcc_args]
        cf = [pool.apply_async(cubic_worker, (a,)) for a in cub_args]
        fcc_res = sorted([f.get() for f in ff], key=lambda r: r['beta'])
        cub_res = sorted([f.get() for f in cf], key=lambda r: r['beta'])

    # Print tables
    hdr = f"  {'beta':>6}  {'<plaq>':>10}  {'mono_dens':>12}  {'accept':>8}  {'time':>6}"
    sep = f"  {'---':>6}  {'---':>10}  {'---':>12}  {'---':>8}  {'---':>6}"

    def row(r):
        return (f"  {r['beta']:6.1f}  {r['avg_plaq']:10.6f}  "
                f"{r['monopole_density']:12.6f}  {r['acceptance']:8.3f}  "
                f"{r['elapsed']:5.0f}s")

    log(f"\n{'='*65}")
    log("FCC N=8 — Triangular plaquettes, tet-oct dual monopoles")
    log(f"{'='*65}")
    log(hdr); log(sep)
    for r in fcc_res: log(row(r))

    log(f"\n{'='*65}")
    log("Cubic N=10 — Square plaquettes, cube-based monopoles")
    log(f"{'='*65}")
    log(hdr); log(sep)
    for r in cub_res: log(row(r))

    # Save results
    for fn, lat, N, res in [
        ('monopole_beta_scan_fcc.json', 'FCC', 8, fcc_res),
        ('monopole_beta_scan_cubic.json', 'Cubic', 10, cub_res),
    ]:
        out = {
            'metadata': {
                'date': datetime.now().isoformat(),
                'lattice': lat, 'N': N,
                'n_therm': N_THERM, 'n_configs': N_CONFIGS,
                'meas_interval': MEAS_EVERY,
            },
            'results': clean(res),
        }
        path = os.path.join(RESULTS_DIR, fn)
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        log(f"Saved {path}")

    log(f"\nTotal wall time: {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
