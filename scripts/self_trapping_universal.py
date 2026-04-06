#!/usr/bin/env python3
"""
Self-Trapping Universality Test
=================================
Test whether |lambda| * A_c^2 = P_action on FCC, Cubic, BCC.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

DT = 0.005; C_SQ = 1.0; TEST_STEPS = 5000
RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "self_trapping_universal.json")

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

def build_bcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); Nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=np.sqrt(3)/2*a
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:8] for i in range(Nn)]
    return pos, nbs, Nn

def build_laplacian(nbs, Nn):
    L=lil_matrix((Nn,Nn),dtype=float)
    for i in range(Nn):
        n=len(nbs[i]); L[i,i]=-n
        for j in nbs[i]: L[i,j]=1.0
    return csr_matrix(L)


def test_self_trapping(L, pos, Nn, nbs, lam, mu, amplitudes, lat_name):
    """Test self-trapping at multiple amplitudes. Returns list of results."""
    dt2 = DT * DT
    damping = 5e-6

    # Find centre node
    centre = np.mean(pos, axis=0)
    dists = np.sqrt(np.sum((pos - centre)**2, axis=1))
    ci = int(np.argmin(dists))

    log(f"    Centre node: {ci}, coord: {len(nbs[ci])}")
    results = []

    for amp in amplitudes:
        u = np.zeros(Nn); u[ci] = amp
        u_p = u.copy()
        E0 = np.sum(u**2)

        unstable = False
        for step in range(TEST_STEPS):
            u_sq = u * u
            nl = lam * u_sq + mu * (u_sq * u_sq)
            u_n = 2*u - u_p + dt2*(C_SQ*L.dot(u) + nl*u) - damping*(u - u_p)
            u_p, u = u, u_n
            if step % 1000 == 0 and step > 0:
                mx = np.max(np.abs(u))
                if np.isnan(mx) or mx > 1e6:
                    unstable = True; break

        if unstable:
            log(f"    A={amp:.2f}: UNSTABLE")
            results.append({'amplitude': amp, 'status': 'unstable'})
            continue

        E_centre = u[ci]**2
        E_total = np.sum(u**2)
        frac = E_centre / E_total if E_total > 1e-30 else 0

        # Energy within radius 2 of centre
        box = np.max(pos[:,0]) - np.min(pos[:,0]) + 1
        d_from_c = pos - pos[ci]
        for dim in range(3):
            d_from_c[:, dim] -= box * np.round(d_from_c[:, dim] / box)
        r = np.sqrt(np.sum(d_from_c**2, axis=1))
        E_near = np.sum(u[r < 2.0]**2)
        frac_near = E_near / E_total if E_total > 1e-30 else 0

        # r50: radius containing 50% of energy
        sorted_idx = np.argsort(r)
        cum_E = np.cumsum(u[sorted_idx]**2)
        if E_total > 1e-30:
            r50_idx = np.searchsorted(cum_E / E_total, 0.5)
            r50 = r[sorted_idx[min(r50_idx, Nn-1)]]
        else:
            r50 = 0

        localised = frac > 0.1 and r50 < 2.0

        log(f"    A={amp:.2f}: centre_frac={frac:.4f}, near_frac={frac_near:.4f}, "
            f"r50={r50:.2f}, max={np.max(np.abs(u)):.4f} -> {'TRAPPED' if localised else 'SPREAD'}")

        results.append({
            'amplitude': amp, 'status': 'ok',
            'frac_centre': float(frac),
            'frac_near_r2': float(frac_near),
            'r50': float(r50),
            'max_u': float(np.max(np.abs(u))),
            'localised': localised,
        })

    return results


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("SELF-TRAPPING UNIVERSALITY TEST")
    log("|lambda| * A_c^2 = P_action ?")
    log("=" * 70)

    # Lattice definitions
    lattices = [
        {
            'name': 'FCC', 'builder': lambda: build_fcc(10),
            'coord': 12, 'P_action': 8,
            'lam': -np.pi**2,
        },
        {
            'name': 'Cubic', 'builder': lambda: build_cubic(10),
            'coord': 6, 'P_action': 3,
            'lam': -8*np.pi**2/3,
        },
        {
            'name': 'BCC', 'builder': lambda: build_bcc(10),
            'coord': 8, 'P_action': 12,
            'lam': -8*np.pi**2/12,
        },
    ]

    amplitudes = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Also test finer grid near expected thresholds
    # FCC: A_c ~ 0.9, Cubic: A_c ~ sqrt(3/26.3) = 0.34, BCC: A_c ~ sqrt(12/6.58) = 1.35
    fine_amps = {
        'FCC': [0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94],
        'Cubic': [0.24, 0.28, 0.32, 0.34, 0.36, 0.38, 0.42, 0.46, 0.50],
        'BCC': [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
    }

    all_data = {}

    for lat_cfg in lattices:
        name = lat_cfg['name']
        lam = lat_cfg['lam']
        P = lat_cfg['P_action']
        mu = 0.005 * abs(lam) / 6.875

        log(f"\n{'='*70}")
        log(f"LATTICE: {name}")
        log(f"{'='*70}")
        log(f"  lambda = {lam:.6f}, |lambda| = {abs(lam):.6f}")
        log(f"  mu = {mu:.6f}")
        log(f"  P_action = {P}")
        log(f"  Predicted A_c = sqrt(P/|lam|) = {np.sqrt(P/abs(lam)):.4f}")
        log("")

        pos, nbs, Nn = lat_cfg['builder']()
        L = build_laplacian(nbs, Nn)
        coord = int(np.mean([len(nbs[i]) for i in range(Nn)]))
        log(f"  Nodes: {Nn}, coord: {coord}")

        # Coarse sweep
        log(f"\n  COARSE SWEEP (amplitudes {amplitudes[0]}-{amplitudes[-1]}):")
        coarse = test_self_trapping(L, pos, Nn, nbs, lam, mu, amplitudes, name)

        # Fine sweep near threshold
        log(f"\n  FINE SWEEP (near expected threshold):")
        fine = test_self_trapping(L, pos, Nn, nbs, lam, mu, fine_amps[name], name)

        # Combine and find A_c
        all_trials = coarse + fine
        all_trials.sort(key=lambda x: x['amplitude'])

        trapped = [t for t in all_trials if t.get('localised', False)]
        spread = [t for t in all_trials if t.get('status') == 'ok' and not t.get('localised', False)]

        if trapped:
            A_c = min(t['amplitude'] for t in trapped)
            product = abs(lam) * A_c**2
            log(f"\n  RESULT:")
            log(f"    A_c (first trapped) = {A_c:.4f}")
            log(f"    |lambda| * A_c^2    = {product:.4f}")
            log(f"    P_action            = {P}")
            log(f"    Ratio prod/P        = {product/P:.4f}")
            log(f"    Match: {'YES' if abs(product/P - 1) < 0.15 else 'NO'} "
                f"(within {abs(product/P - 1)*100:.1f}%)")
        else:
            A_c = None
            product = None
            log(f"\n  RESULT: NO self-trapping observed at any tested amplitude")
            if name == 'BCC':
                log(f"    Expected: A_c = sqrt({P}/{abs(lam):.2f}) = {np.sqrt(P/abs(lam)):.2f} > max tested")

        all_data[name] = {
            'lambda': float(lam), 'abs_lambda': float(abs(lam)),
            'mu': float(mu), 'P_action': P, 'coord': coord, 'Nn': Nn,
            'predicted_Ac': float(np.sqrt(P/abs(lam))),
            'measured_Ac': float(A_c) if A_c else None,
            'product': float(product) if product else None,
            'ratio_to_P': float(product/P) if product else None,
            'trials': all_trials,
        }

    results['lattices'] = all_data
    save(results)

    # ==================================================================
    # SUMMARY TABLE
    # ==================================================================
    log(f"\n{'='*70}")
    log("SUMMARY TABLE")
    log(f"{'='*70}")
    log("")
    log(f"  {'Lattice':<8s} {'|lam|':>8s} {'P_act':>6s} {'A_c pred':>9s} "
        f"{'A_c meas':>9s} {'|l|*Ac^2':>9s} {'P_act':>6s} {'Match':>6s}")
    log(f"  {'-'*8} {'-'*8} {'-'*6} {'-'*9} {'-'*9} {'-'*9} {'-'*6} {'-'*6}")

    for name in ['FCC', 'Cubic', 'BCC']:
        d = all_data[name]
        pred = d['predicted_Ac']
        meas = d['measured_Ac']
        prod = d['product']
        P = d['P_action']
        meas_s = f"{meas:.4f}" if meas else "N/A"
        prod_s = f"{prod:.4f}" if prod else "N/A"
        match_s = ""
        if prod:
            match_s = f"{abs(prod/P-1)*100:.1f}%"
        log(f"  {name:<8s} {d['abs_lambda']:>8.4f} {P:>6d} {pred:>9.4f} "
            f"{meas_s:>9s} {prod_s:>9s} {P:>6d} {match_s:>6s}")

    log("")

    # Universality verdict
    fcc_ok = all_data['FCC']['product'] and abs(all_data['FCC']['product']/8 - 1) < 0.2
    cub_ok = all_data['Cubic']['product'] and abs(all_data['Cubic']['product']/3 - 1) < 0.2

    log(f"  FCC:   |lam|*Ac^2 {'= ' + format(all_data['FCC']['product'],'.2f') if all_data['FCC']['product'] else 'N/A'} "
        f"vs P_action=8  -> {'PASS' if fcc_ok else 'FAIL'}")
    log(f"  Cubic: |lam|*Ac^2 {'= ' + format(all_data['Cubic']['product'],'.2f') if all_data['Cubic']['product'] else 'N/A'} "
        f"vs P_action=3  -> {'PASS' if cub_ok else 'FAIL'}")

    if fcc_ok and cub_ok:
        log(f"\n  VERDICT: UNIVERSAL! |lambda| * A_c^2 = P_action on both lattices.")
        log(f"  Self-trapping threshold is determined by local plaquette geometry.")
    elif fcc_ok:
        log(f"\n  VERDICT: PARTIAL — FCC matches, Cubic does not.")
    else:
        log(f"\n  VERDICT: The formula |lambda| * A_c^2 = P_action is NOT universal.")

    results['verdict'] = {
        'FCC_match': bool(fcc_ok),
        'Cubic_match': bool(cub_ok),
        'universal': bool(fcc_ok and cub_ok),
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
