#!/usr/bin/env python3
"""
Proper Monopole Action on FCC via Tetrahedral-Octahedral Dual Lattice
======================================================================
The FCC lattice tiles space with tetrahedra and octahedra.
Monopoles live inside these 3-cells, detected via projected flux through faces.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, math, time, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "proper_monopole_action.json")
N_WORKERS = 12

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


# ── Lattice ──────────────────────────────────────────────────────────

def build_fcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); Nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    return pos, nbs, Nn

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    Nn=len(pos); box=float(N)
    tree=cKDTree(pos,boxsize=box); anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(Nn)]
    return pos, nbs, Nn

def enumerate_links(nbs, Nn):
    edges=[]; idx={}
    for i in range(Nn):
        for j in nbs[i]:
            if j>i: idx[(i,j)]=len(edges); edges.append((i,j))
    return edges, idx

def find_triangles(nbs, Nn):
    nb_sets=[frozenset(nbs[i]) for i in range(Nn)]
    tris=[]
    for i in range(Nn):
        for j in nbs[i]:
            if j>i:
                for k in nb_sets[i]&nb_sets[j]:
                    if k>j: tris.append((i,j,k))
    return tris


# ── 3-Cell identification ────────────────────────────────────────────

def find_tetrahedra(nbs, Nn):
    """Find all tetrahedra: 4 mutually connected nodes."""
    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]
    tets = set()
    for i in range(Nn):
        for j in nbs[i]:
            if j <= i: continue
            common_ij = nb_sets[i] & nb_sets[j]
            for k in common_ij:
                if k <= j: continue
                # i,j,k are mutual NNs. Find l that is NN of all three.
                common_ijk = common_ij & nb_sets[k]
                for l in common_ijk:
                    if l <= k: continue
                    tets.add((i,j,k,l))
    return [list(t) for t in sorted(tets)]


def find_octahedra(nbs, Nn, pos, box):
    """Find all octahedra in FCC. Each octahedron has 6 vertices where
    opposite pairs are connected by distance a (lattice constant), and
    adjacent pairs by a/sqrt(2) (NN distance).

    On FCC, octahedra have vertices at 6 nodes: the octahedral holes.
    Each octahedral void centre is at a position like (0.5, 0, 0) in the
    conventional cell. The 6 vertices are the 6 NNs of that void centre.

    Strategy: find all sets of 6 nodes forming a regular octahedron.
    An octahedron on FCC has: 12 edges of length a/sqrt(2) (NN bonds)
    and 3 diagonals of length a (next-NN). Each vertex connects to 4
    others by NN bonds.
    """
    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]

    # Octahedra: find 6-node sets where each node has exactly 4 NN bonds
    # within the set. Approach: for each edge (i,j), find the 4 common
    # NNs. If those 4 common NNs split into 2 pairs that are NOT mutual
    # NNs, they form an octahedron with i and j on opposite vertices.

    octs = set()

    # For each pair of nodes at NNN distance (= lattice constant a):
    # they are OPPOSITE vertices of an octahedron.
    # Their 4 common NNs form the equatorial square.
    a = 1.0
    nnn_dist = a  # next-nearest neighbour distance
    tree = cKDTree(pos, boxsize=box)
    nnn_pairs = tree.query_pairs(nnn_dist * 1.05)

    for i, j in nnn_pairs:
        if i >= Nn or j >= Nn: continue
        # Check they are NOT NNs (NNN, not NN)
        if j in nb_sets[i]: continue

        # Find common NNs
        common = nb_sets[i] & nb_sets[j]
        if len(common) != 4: continue

        # The 4 common NNs + i + j form an octahedron
        verts = tuple(sorted([i, j] + sorted(common)))
        if len(verts) == 6:
            octs.add(verts)

    return [list(o) for o in sorted(octs)]


def get_tet_faces(tet):
    """4 triangular faces of a tetrahedron (i,j,k,l)."""
    i,j,k,l = tet
    return [(i,j,k), (i,j,l), (i,k,l), (j,k,l)]


def get_oct_faces(oct_verts, nb_sets):
    """8 triangular faces of an octahedron.
    Vertices: 6 nodes. Faces: triangles where all 3 are mutual NNs."""
    faces = []
    verts = list(oct_verts)
    for a in range(6):
        for b in range(a+1, 6):
            for c in range(b+1, 6):
                va, vb, vc = verts[a], verts[b], verts[c]
                if vb in nb_sets[va] and vc in nb_sets[va] and vc in nb_sets[vb]:
                    faces.append(tuple(sorted([va, vb, vc])))
    return faces


# ── Gauge MC (same as before but optimised) ──────────────────────────

def build_plaq_data(edges, edge_idx, triangles):
    """For each triangle, store (edge_indices, signs)."""
    plaq_edges = []
    for tri in triangles:
        i,j,k = tri
        plaq_edges.append([
            (edge_idx[(min(i,j),max(i,j))], +1 if i<j else -1),
            (edge_idx[(min(j,k),max(j,k))], +1 if j<k else -1),
            (edge_idx[(min(i,k),max(i,k))], -1 if i<k else +1),
        ])
    return plaq_edges


def build_link_to_plaqs(plaq_edges, N_links):
    l2p = [[] for _ in range(N_links)]
    for pi, edges_in_plaq in enumerate(plaq_edges):
        for eidx, _ in edges_in_plaq:
            l2p[eidx].append((pi, edges_in_plaq))
    return l2p


def mc_sweep(theta, link_to_plaqs, plaq_edges, beta, delta, rng, N_links):
    acc = 0
    for lid in range(N_links):
        old = theta[lid]
        new = old + delta * rng.uniform(-1, 1)
        new = (new + np.pi) % (2*np.pi) - np.pi
        dS = 0.0
        for pi, edge_list in link_to_plaqs[lid]:
            old_a = sum(s*(old if e==lid else theta[e]) for e,s in edge_list)
            new_a = sum(s*(new if e==lid else theta[e]) for e,s in edge_list)
            dS += -beta * (np.cos(new_a) - np.cos(old_a))
        if dS < 0 or rng.random() < np.exp(-dS):
            theta[lid] = new; acc += 1
    return acc / N_links


# ── Monopole detection (parallelisable) ──────────────────────────────

def compute_plaq_angle(theta, edge_idx, tri):
    """Compute oriented plaquette angle for triangle (i,j,k) with i<j<k."""
    i,j,k = sorted(tri)
    return theta[edge_idx[(i,j)]] + theta[edge_idx[(j,k)]] - theta[edge_idx[(i,k)]]


def detect_monopoles_in_cells(args):
    """Worker: detect monopoles in a list of 3-cells for one gauge config."""
    theta, edge_idx, cells, cell_type = args
    results = []
    for cell in cells:
        if cell_type == 'tet':
            faces = get_tet_faces(cell)
        elif cell_type == 'cube':
            # Cubic: 6 square faces
            faces = cell  # pre-computed faces passed in
        else:
            continue

        flux_sum = 0.0
        for face in faces:
            raw = compute_plaq_angle(theta, edge_idx, face)
            projected = raw - 2*np.pi * np.round(raw / (2*np.pi))
            flux_sum += projected

        Q = flux_sum / (2*np.pi)
        Q_int = int(np.round(Q))
        results.append(Q_int)

    return results


# ── Cubic dual (cubes) ───────────────────────────────────────────────

def find_cubes_and_faces(nbs, Nn, edge_idx):
    """Find all unit cubes on simple cubic lattice. Each cube has 6 square faces."""
    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]
    cubes = []
    # Each cube is anchored at a node (i) and extends in +x, +y, +z
    # The 8 vertices: i, i+x, i+y, i+z, i+xy, i+xz, i+yz, i+xyz
    # Use NN structure to find them
    for i in range(Nn):
        for j in nbs[i]:
            if j <= i: continue
            for k in nbs[i]:
                if k <= j: continue
                if k in nb_sets[j]: continue  # k-j are NNs = triangle, skip
                # i,j,k form two edges from i at 90 degrees
                # Find the 4th corner: l = NN of both j and k, not i
                common_jk = nb_sets[j] & nb_sets[k]
                for l in common_jk:
                    if l == i: continue
                    if l in nb_sets[i]: continue  # l is NN of i
                    # i,j,k,l form a square face. This is one face of a cube.
                    # We only need the faces for monopole detection.
                    face = tuple(sorted([i,j,l,k]))
                    cubes.append(face)

    # Remove duplicates
    cubes = list(set(cubes))
    # Group into cubes: each cube has 6 faces sharing 8 vertices
    # For simplicity, just return the square plaquettes (faces)
    # and detect monopoles per CUBE (group of 6 coplanar faces)

    # Actually for cubic monopole detection, group faces by cube centres.
    # Cube centre = average position of 8 vertices. But we found faces, not cubes.
    # Simpler approach: use the standard DeGrand-Toussaint on cubic
    # where each dual site (cube centre) has 6 oriented faces.

    # Return just the square plaquettes for now
    return cubes


# ── Main ─────────────────────────────────────────────────────────────

def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("PROPER MONOPOLE ACTION VIA DUAL LATTICE")
    log("=" * 70)

    # ==================================================================
    # STEP 1: Build FCC and identify 3-cells
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 1: BUILD FCC N=8 AND IDENTIFY 3-CELLS")
    log(f"{'='*70}")

    N_FCC = 8
    pos, nbs, Nn = build_fcc(N_FCC)
    box = float(N_FCC)
    coord = int(np.mean([len(nbs[i]) for i in range(Nn)]))
    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]
    log(f"  FCC N={N_FCC}: {Nn} nodes, coord={coord}")

    edges, edge_idx = enumerate_links(nbs, Nn)
    N_links = len(edges)
    log(f"  Links: {N_links}")

    triangles = find_triangles(nbs, Nn)
    N_tri = len(triangles)
    log(f"  Triangular plaquettes: {N_tri}")
    log(f"  Triangles per node: {N_tri * 3 / Nn:.1f}")

    # Find tetrahedra
    log(f"  Finding tetrahedra (4 mutual NNs)...")
    t0 = time.time()
    tets = find_tetrahedra(nbs, Nn)
    N_tet = len(tets)
    log(f"  Tetrahedra: {N_tet} ({time.time()-t0:.1f}s)")
    log(f"  Tetrahedra per node: {N_tet * 4 / Nn:.2f}")

    # Find octahedra
    log(f"  Finding octahedra (NNN pairs + 4 common NNs)...")
    t0 = time.time()
    octs = find_octahedra(nbs, Nn, pos, box)
    N_oct = len(octs)
    log(f"  Octahedra: {N_oct} ({time.time()-t0:.1f}s)")
    log(f"  Octahedra per node: {N_oct * 6 / Nn:.2f}")

    # Get faces for each 3-cell
    tet_faces_list = [get_tet_faces(t) for t in tets]
    oct_faces_list = [get_oct_faces(o, nb_sets) for o in octs]

    # Verify face counts
    n_tet_faces = sum(len(f) for f in tet_faces_list)
    n_oct_faces = sum(len(f) for f in oct_faces_list)
    log(f"  Total tet faces: {n_tet_faces} (expect {N_tet}*4 = {N_tet*4})")
    log(f"  Total oct faces: {n_oct_faces} (expect {N_oct}*8 = {N_oct*8})")

    # Verify tiling: each triangle should be a face of exactly 2 cells
    tri_set = set(tuple(sorted(t)) for t in triangles)
    face_count = {}
    for faces in tet_faces_list:
        for f in faces:
            key = tuple(sorted(f))
            face_count[key] = face_count.get(key, 0) + 1
    for faces in oct_faces_list:
        for f in faces:
            key = tuple(sorted(f))
            face_count[key] = face_count.get(key, 0) + 1

    faces_with_2 = sum(1 for v in face_count.values() if v == 2)
    faces_with_1 = sum(1 for v in face_count.values() if v == 1)
    faces_with_other = sum(1 for v in face_count.values() if v not in [1,2])
    total_faces_found = len(face_count)

    log(f"\n  TILING VERIFICATION:")
    log(f"  Unique triangular faces in 3-cells: {total_faces_found}")
    log(f"  Total triangular plaquettes: {N_tri}")
    log(f"  Faces shared by exactly 2 cells: {faces_with_2}")
    log(f"  Faces shared by exactly 1 cell: {faces_with_1}")
    log(f"  Faces shared by other count: {faces_with_other}")
    log(f"  Coverage: {total_faces_found}/{N_tri} = {total_faces_found/N_tri*100:.1f}%")
    complete = faces_with_2 == N_tri and faces_with_1 == 0
    log(f"  Tiling complete? {'YES' if complete else 'NO'}")

    N_3cells = N_tet + N_oct
    log(f"\n  SUMMARY: {N_tet} tetrahedra + {N_oct} octahedra = {N_3cells} 3-cells")

    results['step1'] = {
        'Nn': Nn, 'N_links': N_links, 'N_triangles': N_tri,
        'N_tetrahedra': N_tet, 'N_octahedra': N_oct,
        'tet_per_node': N_tet*4/Nn, 'oct_per_node': N_oct*6/Nn,
        'tiling_complete': complete,
        'faces_with_2_cells': faces_with_2,
        'faces_with_1_cell': faces_with_1,
    }
    save(results)

    # ==================================================================
    # STEP 2: Generate gauge configurations
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: GENERATE GAUGE CONFIGURATIONS")
    log(f"{'='*70}")

    g2 = 8*np.pi**2/861
    beta = 2/g2
    log(f"  beta = {beta:.4f}, g^2 = {g2:.6f}")

    plaq_edges = build_plaq_data(edges, edge_idx, triangles)
    link_to_plaqs = build_link_to_plaqs(plaq_edges, N_links)

    rng = np.random.default_rng(42)
    theta = np.zeros(N_links)

    # Auto-tune delta
    delta = 0.3
    for _ in range(10):
        acc = mc_sweep(theta, link_to_plaqs, plaq_edges, beta, delta, rng, N_links)
        if acc > 0.55: delta *= 1.1
        elif acc < 0.45: delta *= 0.9
    log(f"  Tuned delta={delta:.4f}, acc={acc:.3f}")

    # Thermalisation
    n_therm = 20000
    log(f"  Thermalising ({n_therm} sweeps)...")
    t0 = time.time()
    for sw in range(n_therm):
        acc = mc_sweep(theta, link_to_plaqs, plaq_edges, beta, delta, rng, N_links)
        if sw % 2000 == 0:
            plaq_val = sum(np.cos(sum(s*theta[e] for e,s in pe)) for pe in plaq_edges) / N_tri
            log(f"    Sweep {sw}: acc={acc:.3f}, <plaq>={plaq_val:.6f}")
    therm_time = time.time() - t0
    log(f"  Thermalisation: {therm_time:.0f}s")

    # Measurement
    n_meas = 20000
    save_every = 100
    n_configs = n_meas // save_every
    log(f"  Collecting {n_configs} configurations ({n_meas} sweeps, every {save_every})...")

    configs = []
    for sw in range(n_meas):
        acc = mc_sweep(theta, link_to_plaqs, plaq_edges, beta, delta, rng, N_links)
        if (sw+1) % save_every == 0:
            configs.append(theta.copy())
            ci = len(configs)
            if ci % 40 == 0:
                plaq_val = sum(np.cos(sum(s*theta[e] for e,s in pe)) for pe in plaq_edges) / N_tri
                log(f"    Config {ci}/{n_configs}: acc={acc:.3f}, <plaq>={plaq_val:.6f}")

    log(f"  Collected {len(configs)} configurations")
    results['step2'] = {'beta': beta, 'n_configs': len(configs)}
    save(results)

    # ==================================================================
    # STEP 3-4: Measure monopoles in 3-cells (parallelised)
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3-4: MONOPOLE DETECTION IN 3-CELLS")
    log(f"{'='*70}")

    tet_monopoles = []  # monopole count per config
    oct_monopoles = []
    total_monopoles = []
    tet_densities = []
    oct_densities = []

    for ci, cfg in enumerate(configs):
        # Tetrahedra
        n_mono_tet = 0
        for ti, tet in enumerate(tets):
            faces = tet_faces_list[ti]
            flux_sum = 0.0
            for face in faces:
                raw = compute_plaq_angle(cfg, edge_idx, face)
                projected = raw - 2*np.pi * np.round(raw / (2*np.pi))
                flux_sum += projected
            Q = int(np.round(flux_sum / (2*np.pi)))
            if Q != 0:
                n_mono_tet += 1

        # Octahedra
        n_mono_oct = 0
        for oi, oct_v in enumerate(octs):
            faces = oct_faces_list[oi]
            flux_sum = 0.0
            for face in faces:
                raw = compute_plaq_angle(cfg, edge_idx, face)
                projected = raw - 2*np.pi * np.round(raw / (2*np.pi))
                flux_sum += projected
            Q = int(np.round(flux_sum / (2*np.pi)))
            if Q != 0:
                n_mono_oct += 1

        n_total = n_mono_tet + n_mono_oct
        tet_monopoles.append(n_mono_tet)
        oct_monopoles.append(n_mono_oct)
        total_monopoles.append(n_total)
        tet_densities.append(n_mono_tet / max(N_tet, 1))
        oct_densities.append(n_mono_oct / max(N_oct, 1))

        if (ci+1) % 20 == 0:
            log(f"    Config {ci+1}/{len(configs)}: tet_mono={n_mono_tet}, "
                f"oct_mono={n_mono_oct}, total={n_total}")

    # Statistics
    avg_tet_mono = float(np.mean(tet_monopoles))
    avg_oct_mono = float(np.mean(oct_monopoles))
    avg_total = float(np.mean(total_monopoles))
    rho_tet = float(np.mean(tet_densities))
    rho_oct = float(np.mean(oct_densities))
    rho_total = avg_total / N_3cells if N_3cells > 0 else 0

    std_rho_tet = float(np.std(tet_densities) / np.sqrt(len(configs)))
    std_rho_oct = float(np.std(oct_densities) / np.sqrt(len(configs)))
    std_rho_total = float(np.std([t/N_3cells for t in total_monopoles]) / np.sqrt(len(configs)))

    S_tet = -np.log(rho_tet) if rho_tet > 0 else float('inf')
    S_oct = -np.log(rho_oct) if rho_oct > 0 else float('inf')
    S_total = -np.log(rho_total) if rho_total > 0 else float('inf')

    log(f"\n  MONOPOLE RESULTS (FCC):")
    log(f"  {'':>20s} {'Count':>10s} {'Density':>12s} {'S=-ln(rho)':>12s}")
    log(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*12}")
    log(f"  {'Tetrahedra':<20s} {avg_tet_mono:>10.2f} {rho_tet:>12.6f} {S_tet:>12.4f}")
    log(f"  {'Octahedra':<20s} {avg_oct_mono:>10.2f} {rho_oct:>12.6f} {S_oct:>12.4f}")
    log(f"  {'Total':<20s} {avg_total:>10.2f} {rho_total:>12.6f} {S_total:>12.4f}")
    log(f"  N_tetrahedra = {N_tet}, N_octahedra = {N_oct}")
    log(f"  Configs with 0 total monopoles: {sum(1 for t in total_monopoles if t==0)}/{len(configs)}")
    log(f"  c_tet = S_tet/beta = {S_tet/beta:.6f}" if not math.isinf(S_tet) else "  c_tet = inf")
    log(f"  c_oct = S_oct/beta = {S_oct/beta:.6f}" if not math.isinf(S_oct) else "  c_oct = inf")
    log(f"  c_total = S_total/beta = {S_total/beta:.6f}" if not math.isinf(S_total) else "  c_total = inf")

    results['step3_4_fcc'] = {
        'N_tet': N_tet, 'N_oct': N_oct, 'N_3cells': N_3cells,
        'avg_tet_mono': avg_tet_mono, 'avg_oct_mono': avg_oct_mono,
        'rho_tet': rho_tet, 'rho_oct': rho_oct, 'rho_total': rho_total,
        'std_rho_tet': std_rho_tet, 'std_rho_oct': std_rho_oct,
        'S_tet': float(S_tet) if not math.isinf(S_tet) else None,
        'S_oct': float(S_oct) if not math.isinf(S_oct) else None,
        'S_total': float(S_total) if not math.isinf(S_total) else None,
        'c_total': float(S_total/beta) if not math.isinf(S_total) else None,
    }
    save(results)

    # ==================================================================
    # STEP 5: Electron mass prediction
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: ELECTRON MASS PREDICTION")
    log(f"{'='*70}")

    M_PLANCK = 1.221e19  # GeV
    m_e_GeV = 0.000511
    m_e_planck = m_e_GeV / M_PLANCK
    log(f"  m_electron = {m_e_planck:.4e} M_Planck")
    log(f"  ln(m_e/M_Pl) = {np.log(m_e_planck):.4f}")
    log(f"  Required S/2 = {-np.log(m_e_planck):.4f}")

    for label, S in [("S_tet", S_tet), ("S_oct", S_oct), ("S_total", S_total)]:
        if math.isinf(S):
            log(f"  {label} = inf -> infinite mass (confinement)")
            continue
        prefactor = beta**(-7.0/4.0) * 2*np.pi**2
        m_pred = prefactor * np.exp(-S/2)
        log(f"  {label} = {S:.4f}:")
        log(f"    exp(-S/2) = {np.exp(-S/2):.6e}")
        log(f"    m_pred = {m_pred:.6e} (lattice units)")
        log(f"    m_e/M_Pl = {m_e_planck:.6e}")
        log(f"    -S/2 = {-S/2:.4f} (need {np.log(m_e_planck):.4f})")

    results['step5'] = {
        'm_e_planck': m_e_planck,
        'ln_me_Mpl': float(np.log(m_e_planck)),
        'required_S_over_2': float(-np.log(m_e_planck)),
    }
    save(results)

    # ==================================================================
    # STEP 6: Cubic comparison
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 6: CUBIC COMPARISON")
    log(f"{'='*70}")

    N_CUB = 10
    pos_c, nbs_c, Nn_c = build_cubic(N_CUB)
    edges_c, eidx_c = enumerate_links(nbs_c, Nn_c)
    N_links_c = len(edges_c)
    nb_sets_c = [frozenset(nbs_c[i]) for i in range(Nn_c)]

    # Find square plaquettes for gauge action
    from itertools import combinations
    squares = []
    seen_sq = set()
    for i in range(Nn_c):
        for j in nbs_c[i]:
            if j==i: continue
            for k in nbs_c[j]:
                if k==i or k in nb_sets_c[i]: continue
                for l in nb_sets_c[k] & nb_sets_c[i]:
                    if l==j: continue
                    c = tuple(sorted([i,j,k,l]))
                    if c not in seen_sq:
                        seen_sq.add(c); squares.append((i,j,k,l))
    N_sq = len(squares)
    log(f"  Cubic N={N_CUB}: {Nn_c} nodes, {N_links_c} links, {N_sq} squares")

    # Build gauge MC structures for cubic
    sq_edges = []
    for sq in squares:
        i,j,k,l = sq
        el = []
        for a,b in [(i,j),(j,k),(k,l),(l,i)]:
            if a<b and (a,b) in eidx_c: el.append((eidx_c[(a,b)], +1))
            elif b<a and (b,a) in eidx_c: el.append((eidx_c[(b,a)], -1))
        sq_edges.append(el)
    l2p_c = [[] for _ in range(N_links_c)]
    for pi, el in enumerate(sq_edges):
        for eidx, _ in el:
            l2p_c[eidx].append((pi, el))

    g2_c = 8*np.pi**2/189
    beta_c = 2/g2_c
    log(f"  beta_cubic = {beta_c:.4f}")

    rng_c = np.random.default_rng(123)
    theta_c = np.zeros(N_links_c)
    delta_c = 0.6
    for _ in range(10):
        acc = mc_sweep(theta_c, l2p_c, sq_edges, beta_c, delta_c, rng_c, N_links_c)
        if acc > 0.55: delta_c *= 1.1
        elif acc < 0.45: delta_c *= 0.9
    log(f"  Tuned delta_c={delta_c:.4f}")

    # Thermalise
    log(f"  Thermalising cubic (5000 sweeps)...")
    for sw in range(5000):
        mc_sweep(theta_c, l2p_c, sq_edges, beta_c, delta_c, rng_c, N_links_c)
        if sw % 1000 == 0:
            pv = sum(np.cos(sum(s*theta_c[e] for e,s in pe)) for pe in sq_edges)/N_sq
            log(f"    Sweep {sw}: <plaq>={pv:.6f}")

    # Collect configs and measure monopoles using standard DeGrand-Toussaint
    # On cubic: each cube has 6 faces. Dual sites = cube centres.
    # For each unit cube, sum projected flux through 6 faces.

    # Identify cubes: each node (i) anchors a cube at (i, i+x, i+y, i+z, i+xy, ...)
    # Use periodic structure
    log(f"  Collecting 100 cubic configs and measuring monopoles...")
    configs_c = []
    for sw in range(10000):
        mc_sweep(theta_c, l2p_c, sq_edges, beta_c, delta_c, rng_c, N_links_c)
        if (sw+1) % 100 == 0:
            configs_c.append(theta_c.copy())

    # Cubic monopole detection: for each node, sum projected flux of 12 adjacent plaquettes
    # (same as our previous node-based method, which IS correct for cubic)
    node_to_sq = [[] for _ in range(Nn_c)]
    for si, sq in enumerate(squares):
        for v in sq:
            node_to_sq[v].append(si)

    cub_mono_counts = []
    for ci, cfg in enumerate(configs_c):
        n_mono = 0
        for i in range(Nn_c):
            flux_sum = 0.0
            for si in node_to_sq[i]:
                raw = sum(s*cfg[e] for e,s in sq_edges[si])
                projected = raw - 2*np.pi*np.round(raw/(2*np.pi))
                flux_sum += projected
            Q = int(np.round(flux_sum/(2*np.pi)))
            if Q != 0: n_mono += 1
        cub_mono_counts.append(n_mono)
        if (ci+1) % 20 == 0:
            log(f"    Config {ci+1}: monopoles={n_mono}")

    avg_cub_mono = float(np.mean(cub_mono_counts))
    rho_cub = avg_cub_mono / Nn_c
    S_cub = -np.log(rho_cub) if rho_cub > 0 else float('inf')
    c_cub = S_cub / beta_c if not math.isinf(S_cub) else None

    log(f"\n  CUBIC RESULTS:")
    log(f"  <monopoles> = {avg_cub_mono:.2f}, density = {rho_cub:.6f}")
    log(f"  S_cubic = {S_cub:.4f}")
    log(f"  c_cubic = S/beta = {c_cub:.6f}" if c_cub else "  c_cubic = N/A")

    results['step6_cubic'] = {
        'Nn': Nn_c, 'beta': beta_c,
        'avg_monopoles': avg_cub_mono, 'density': rho_cub,
        'S_monopole': float(S_cub) if not math.isinf(S_cub) else None,
        'c_coefficient': c_cub,
    }

    # Comparison
    log(f"\n  COMPARISON:")
    log(f"  {'':>15s} {'FCC':>15s} {'Cubic':>15s}")
    log(f"  {'-'*15} {'-'*15} {'-'*15}")
    log(f"  {'beta':<15s} {beta:>15.4f} {beta_c:>15.4f}")
    log(f"  {'density':<15s} {rho_total:>15.6f} {rho_cub:>15.6f}")
    s_f = f"{S_total:.4f}" if not math.isinf(S_total) else "inf"
    s_c = f"{S_cub:.4f}" if not math.isinf(S_cub) else "inf"
    log(f"  {'S_monopole':<15s} {s_f:>15s} {s_c:>15s}")
    if not math.isinf(S_total) and not math.isinf(S_cub):
        log(f"  {'S ratio':<15s} {S_total/S_cub:>15.4f}")
        log(f"  {'c = S/beta':<15s} {S_total/beta:>15.6f} {S_cub/beta_c:>15.6f}")
        log(f"  {'c ratio':<15s} {(S_total/beta)/(S_cub/beta_c):>15.4f}")
        log(f"  {'1/pi':<15s} {1/np.pi:>15.6f}")

    results['comparison'] = {
        'S_fcc': float(S_total) if not math.isinf(S_total) else None,
        'S_cubic': float(S_cub) if not math.isinf(S_cub) else None,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
