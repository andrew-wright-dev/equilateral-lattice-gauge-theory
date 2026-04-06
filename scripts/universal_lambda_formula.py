#!/usr/bin/env python3
"""
Universal Lambda Formula Test
===============================
Test lambda = -8*pi^2 / P_action on FCC, HCP, BCC, Simple Cubic.
Count actual plaquettes, compute dark energy for each.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

E_PLANCK = 1.956e9
L_PLANCK = 1.616e-35
V_PLANCK = L_PLANCK**3
L_UNIVERSE = 4.4e26
RHO_DE_OBS = 5.96e-10
POL = 2.0/3.0
SCALING = E_PLANCK / V_PLANCK * (L_PLANCK / L_UNIVERSE)**2
RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "universal_lambda_formula.json")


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


# ── Lattice builders ─────────────────────────────────────────────────

def build_fcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); Nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    return pos, nbs, Nn

def build_hcp(N):
    a=1.0; a1=np.array([a,0,0]); a2=np.array([a/2,a*np.sqrt(3)/2,0])
    c=a*np.sqrt(8.0/3.0); shift_B=np.array([a/2,a*np.sqrt(3)/6,c/2])
    positions=[]
    for iz in range(N):
        for iy in range(N):
            for ix in range(N):
                pA=ix*a1+iy*a2+np.array([0,0,iz*c])
                positions.append(pA); positions.append(pA+shift_B)
    pos=np.array(positions); Nn=len(pos)
    bx=N*a; by=N*a*np.sqrt(3)/2; bz=N*c; boxsize=np.array([bx,by,bz])
    for d in range(3): pos[:,d]=pos[:,d]%boxsize[d]
    tree=cKDTree(pos,boxsize=boxsize)
    anb=tree.query_ball_point(pos,a*1.15)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    return pos, nbs, Nn

def build_bcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); Nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=np.sqrt(3)/2*a
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:8] for i in range(Nn)]
    return pos, nbs, Nn

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    Nn=len(pos); box=float(N)
    tree=cKDTree(pos,boxsize=box); anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(Nn)]
    return pos, nbs, Nn

def build_laplacian(nbs, Nn):
    L=lil_matrix((Nn,Nn),dtype=float)
    for i in range(Nn):
        n=len(nbs[i]); L[i,i]=-n
        for j in nbs[i]: L[i,j]=1.0
    return csr_matrix(L)


# ── Plaquette counting ───────────────────────────────────────────────

def count_plaquettes(nbs, Nn):
    """Count triangular and square (4-cycle) plaquettes from nearest-neighbour bonds."""
    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]

    # TRIANGLES: for each edge (i,j) with i<j, count common NNs
    log(f"      Counting triangles...")
    tri_count = 0
    for i in range(Nn):
        for j in nbs[i]:
            if j > i:
                tri_count += len(nb_sets[i] & nb_sets[j])
    n_tri = tri_count // 3  # each triangle counted 3 times (once per edge)
    tri_per_node = 3 * n_tri / Nn  # each triangle touches 3 nodes

    # 4-CYCLES (squares): for each node, count i->j->k->l->i
    # where j is NN of i, k is NN of j but NOT of i, l is NN of k AND of i
    log(f"      Counting 4-cycles...")
    sq_per_node_arr = np.zeros(Nn, dtype=int)
    for i in range(Nn):
        c = 0
        for j in nbs[i]:
            for k in nbs[j]:
                if k == i or k in nb_sets[i]:
                    continue
                c += len((nb_sets[k] & nb_sets[i]) - {j})
        sq_per_node_arr[i] = c // 2  # forward + backward
    sq_per_node = float(np.mean(sq_per_node_arr))
    n_sq = int(np.sum(sq_per_node_arr)) // 4  # each square has 4 nodes

    return {
        'n_triangles': int(n_tri),
        'n_squares': int(n_sq),
        'tri_per_node': float(tri_per_node),
        'sq_per_node': sq_per_node,
        'sq_per_node_std': float(np.std(sq_per_node_arr)),
    }


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("UNIVERSAL LAMBDA FORMULA TEST")
    log("lambda = -8*pi^2 / P_action")
    log("=" * 70)

    lattices = {
        'FCC':   {'builder': lambda: build_fcc(10),   'plaq_type': 'triangle', 'nodes_per_plaq': 3},
        'HCP':   {'builder': lambda: build_hcp(10),   'plaq_type': 'triangle', 'nodes_per_plaq': 3},
        'BCC':   {'builder': lambda: build_bcc(10),   'plaq_type': 'square',   'nodes_per_plaq': 4},
        'Cubic': {'builder': lambda: build_cubic(10),  'plaq_type': 'square',   'nodes_per_plaq': 4},
    }

    all_data = {}

    for name, cfg in lattices.items():
        log(f"\n{'='*70}")
        log(f"LATTICE: {name}")
        log(f"{'='*70}")

        # ── STEP 1: Build and count plaquettes ────────────────────────
        log(f"  Building lattice...")
        t0 = time.time()
        pos, nbs, Nn = cfg['builder']()
        coord = int(np.mean([len(nbs[i]) for i in range(Nn)]))
        coord_min = min(len(nbs[i]) for i in range(Nn))
        coord_max = max(len(nbs[i]) for i in range(Nn))
        log(f"    Nodes: {Nn}, coord: {coord} [{coord_min}-{coord_max}], build: {time.time()-t0:.1f}s")

        log(f"  Counting plaquettes...")
        t0 = time.time()
        plaq = count_plaquettes(nbs, Nn)
        log(f"    Triangles: {plaq['n_triangles']} total, {plaq['tri_per_node']:.1f}/node")
        log(f"    4-cycles:  {plaq['n_squares']} total, {plaq['sq_per_node']:.1f}/node (std={plaq['sq_per_node_std']:.1f})")
        log(f"    Counting time: {time.time()-t0:.1f}s")

        # Determine P_action from the MINIMAL plaquettes
        if plaq['n_triangles'] > 0:
            plaq_per_node = plaq['tri_per_node']
            nodes_per_plaq = 3
            plaq_type = 'triangle'
        else:
            plaq_per_node = plaq['sq_per_node']
            nodes_per_plaq = 4
            plaq_type = 'square'

        P_action = plaq_per_node / nodes_per_plaq
        log(f"    Minimal plaquette type: {plaq_type}")
        log(f"    Plaquettes per node: {plaq_per_node:.1f}")
        log(f"    Nodes per plaquette: {nodes_per_plaq}")
        log(f"    P_action = {plaq_per_node:.1f}/{nodes_per_plaq} = {P_action:.4f}")

        # ── STEP 2: Lambda from formula ───────────────────────────────
        lam = -8 * np.pi**2 / P_action
        log(f"  lambda = -8*pi^2 / {P_action:.4f} = {lam:.6f}")

        # ── STEP 3: Dark energy prediction ────────────────────────────
        log(f"  Computing dark energy prediction...")
        L = build_laplacian(nbs, Nn)
        eigs = np.sort(np.linalg.eigvalsh(-L.toarray()))
        pos_eigs = eigs[eigs > 1e-10]

        E_vac = float(np.sum(0.5 * np.sqrt(pos_eigs)) / Nn)
        I1 = float(np.sum(1.0 / pos_eigs) / Nn)  # <1/omega^2>

        E_corr = E_vac + (lam / 4) * I1
        E_eff = E_corr * POL
        rho_DE = E_eff * SCALING
        ratio = rho_DE / RHO_DE_OBS
        err_pct = abs(ratio - 1) * 100

        log(f"    E_vac         = {E_vac:.6f}")
        log(f"    I1 <1/w^2>    = {I1:.6f}")
        log(f"    lam/4 * I1    = {(lam/4)*I1:.6f} ({(lam/4)*I1/E_vac*100:.1f}% of E_vac)")
        log(f"    E_corrected   = {E_corr:.6f}")
        log(f"    E_eff = E*2/3 = {E_eff:.6f}")
        log(f"    rho_DE pred   = {rho_DE:.6e} J/m^3")
        log(f"    rho_DE obs    = {RHO_DE_OBS:.6e} J/m^3")
        log(f"    Ratio         = {ratio:.6f}")
        log(f"    Error         = {err_pct:.4f}%")

        positive = E_corr > 0
        log(f"    E_corrected {'POSITIVE' if positive else '*** NEGATIVE ***'}")

        all_data[name] = {
            'N_nodes': Nn, 'coord': coord, 'coord_range': [coord_min, coord_max],
            'plaquettes': plaq,
            'plaq_type': plaq_type,
            'plaq_per_node': plaq_per_node,
            'nodes_per_plaq': nodes_per_plaq,
            'P_action': P_action,
            'lambda': lam,
            'E_vac': E_vac, 'I1': I1,
            'E_corrected': E_corr, 'E_eff': E_eff,
            'rho_DE': rho_DE, 'ratio': ratio, 'error_pct': err_pct,
            'positive_vacuum': positive,
            'eigenvalue_range': [float(eigs[0]), float(eigs[-1])],
        }

    results['lattices'] = all_data

    # ── STEP 4: Discrimination table ─────────────────────────────────
    log(f"\n{'='*70}")
    log("DISCRIMINATION TABLE")
    log(f"{'='*70}")
    log("")
    log(f"  {'Lattice':<8s} {'PlaqType':<10s} {'P_act':>7s} {'lambda':>10s} {'E_corr':>9s} "
        f"{'rho_DE':>12s} {'Ratio':>8s} {'Err%':>8s} {'OK':>4s}")
    log(f"  {'-'*8} {'-'*10} {'-'*7} {'-'*10} {'-'*9} {'-'*12} {'-'*8} {'-'*8} {'-'*4}")

    for name in ['FCC', 'HCP', 'BCC', 'Cubic']:
        d = all_data[name]
        ok = 'YES' if d['positive_vacuum'] and d['error_pct'] < 10 else 'NO'
        log(f"  {name:<8s} {d['plaq_type']:<10s} {d['P_action']:>7.2f} {d['lambda']:>10.4f} "
            f"{d['E_corrected']:>9.4f} {d['rho_DE']:>12.4e} {d['ratio']:>8.4f} "
            f"{d['error_pct']:>8.2f} {ok:>4s}")

    log(f"\n  Observed rho_DE = {RHO_DE_OBS:.4e} J/m^3")

    # ── KEY QUESTIONS ─────────────────────────────────────────────────
    log(f"\n{'='*70}")
    log("KEY QUESTIONS")
    log(f"{'='*70}")

    # a) FCC vs HCP
    f, h = all_data['FCC'], all_data['HCP']
    log(f"\n  a) Do FCC and HCP give identical results?")
    log(f"     FCC P_action = {f['P_action']:.4f}, HCP P_action = {h['P_action']:.4f}")
    log(f"     FCC lambda = {f['lambda']:.6f}, HCP lambda = {h['lambda']:.6f}")
    log(f"     FCC E_corr = {f['E_corrected']:.6f}, HCP E_corr = {h['E_corrected']:.6f}")
    log(f"     FCC error = {f['error_pct']:.4f}%, HCP error = {h['error_pct']:.4f}%")
    fcc_hcp_same = abs(f['P_action'] - h['P_action']) < 0.01
    log(f"     {'YES - identical local geometry' if fcc_hcp_same else 'NO - they differ!'}")

    # b) Only FCC/HCP positive?
    log(f"\n  b) Does ONLY FCC/HCP give positive vacuum energy?")
    for name in ['FCC', 'HCP', 'BCC', 'Cubic']:
        d = all_data[name]
        log(f"     {name}: E_corrected = {d['E_corrected']:.4f} -> {'POSITIVE' if d['positive_vacuum'] else 'NEGATIVE'}")

    # c) BCC
    b = all_data['BCC']
    log(f"\n  c) What does BCC give?")
    log(f"     BCC has {b['plaquettes']['n_triangles']} triangles, {b['plaquettes']['n_squares']} squares")
    log(f"     BCC plaquette type: {b['plaq_type']}, P_action = {b['P_action']:.4f}")
    log(f"     BCC lambda = {b['lambda']:.4f}, error = {b['error_pct']:.2f}%")

    # d) Universal formula?
    log(f"\n  d) Does lambda = -8pi^2/P_action hold universally?")
    log(f"     The formula DEFINES lambda for each lattice. The question is:")
    log(f"     does it give correct dark energy for ALL lattices, or only equilateral?")
    log(f"     FCC:   {f['error_pct']:.2f}% error -> {'PASS' if f['error_pct'] < 2 else 'FAIL'}")
    log(f"     HCP:   {h['error_pct']:.2f}% error -> {'PASS' if h['error_pct'] < 2 else 'FAIL'}")
    log(f"     BCC:   {b['error_pct']:.2f}% error -> {'PASS' if b['error_pct'] < 2 else 'FAIL'}")
    c = all_data['Cubic']
    log(f"     Cubic: {c['error_pct']:.2f}% error -> {'PASS' if c['error_pct'] < 2 else 'FAIL'}")

    results['questions'] = {
        'fcc_hcp_same': fcc_hcp_same,
        'positive_only_equilateral': f['positive_vacuum'] and h['positive_vacuum']
            and not b['positive_vacuum'] and not c['positive_vacuum'],
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
