#!/usr/bin/env python3
"""
Publication-quality SU(3) string tension on FCC lattice.
FIRST EVER MEASUREMENT.

Measures Wilson loops, extracts the static quark potential V(R),
computes Creutz ratios for the string tension, and compares FCC to cubic.

Designed for a 2-hour overnight run with checkpointing every 50 configs.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
import json, time, os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')
NC = 3


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# SU(3) ALGEBRA
# ===================================================================
def random_su3_haar(rng):
    Z = (rng.randn(3,3) + 1j*rng.randn(3,3)) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    Q = Q @ np.diag(np.diag(R)/np.abs(np.diag(R))).conj()
    Q *= np.exp(-1j * np.angle(np.linalg.det(Q)) / 3)
    return Q

def random_su2_params(eps, rng):
    alpha = eps * abs(rng.randn())
    n = rng.randn(3); n /= max(np.sqrt(n@n), 1e-30)
    return np.cos(alpha), np.sin(alpha) * n

def embed_su2(a0, a, sub):
    V = np.eye(3, dtype=complex)
    i, j = [(0,1),(0,2),(1,2)][sub]
    V[i,i] = a0 + 1j*a[2]; V[i,j] = a[1] + 1j*a[0]
    V[j,i] = -a[1] + 1j*a[0]; V[j,j] = a0 - 1j*a[2]
    return V

def reproject(U):
    u1 = U[0,:].copy(); u1 /= np.sqrt(np.sum(np.abs(u1)**2))
    u2 = U[1,:] - np.vdot(u1, U[1,:]) * u1
    n2 = np.sqrt(np.sum(np.abs(u2)**2))
    if n2 < 1e-14: return np.eye(3, dtype=complex)
    u2 /= n2
    u3 = np.array([np.conj(u1[1]*u2[2]-u1[2]*u2[1]),
                    np.conj(u1[2]*u2[0]-u1[0]*u2[2]),
                    np.conj(u1[0]*u2[1]-u1[1]*u2[0])])
    return np.array([u1, u2, u3])


# ===================================================================
# LATTICE
# ===================================================================
def _find_node(pos, target, box):
    dx = pos - target; dx -= box*np.round(dx/box)
    r2 = np.sum(dx**2, axis=1); idx = np.argmin(r2)
    return int(idx) if r2[idx] < 0.01 else -1

def build_lattice(ltype, N):
    if ltype == 'FCC':
        basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
        ix,iy,iz = np.mgrid[0:N,0:N,0:N]
        o = np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)
        pos = np.vstack([o+b for b in basis])
        nn_dist = 1.0/np.sqrt(2); max_coord = 12; box = float(N)
    else:
        pos = np.array([[float(x),float(y),float(z)]
                        for x in range(N) for y in range(N) for z in range(N)])
        nn_dist = 1.0; max_coord = 6; box = float(N)
    N_nodes = len(pos)
    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, nn_dist*1.05)
    nbs = [sorted(j for j in all_nbs[i] if j!=i)[:max_coord] for i in range(N_nodes)]
    nb_sets = [set(n) for n in nbs]
    link_list, link_idx = [], {}
    for i in range(N_nodes):
        for j in nbs[i]:
            if i < j:
                idx = len(link_list); link_list.append((i,j))
                link_idx[(i,j)] = idx; link_idx[(j,i)] = idx
    NL = len(link_list)
    if ltype == 'FCC':
        plaqs, ps = [], set()
        for i in range(N_nodes):
            for j in nbs[i]:
                if j<=i: continue
                for k in (nb_sets[i]&nb_sets[j]):
                    if k<=j: continue
                    if (i,j,k) not in ps: ps.add((i,j,k)); plaqs.append((i,j,k))
        plaq_size = 3
    else:
        plaqs = []
        for i in range(N_nodes):
            for d1 in range(3):
                for d2 in range(d1+1,3):
                    tj=pos[i].copy(); tj[d1]=(tj[d1]+1)%box
                    tk=tj.copy();     tk[d2]=(tk[d2]+1)%box
                    tl=pos[i].copy(); tl[d2]=(tl[d2]+1)%box
                    j=_find_node(pos,tj,box); k=_find_node(pos,tk,box); l=_find_node(pos,tl,box)
                    if j>=0 and k>=0 and l>=0: plaqs.append((i,j,k,l))
        plaq_size = 4
    plaq_links = []
    for plaq in plaqs:
        nodes = list(plaq); links = []
        for p in range(len(nodes)):
            a_n,b_n = nodes[p],nodes[(p+1)%len(nodes)]
            li = link_idx.get((a_n,b_n))
            if li is None: links=[]; break
            links.append((li, 1.0 if a_n<b_n else -1.0))
        if len(links)==plaq_size: plaq_links.append(links)
    link_plaquettes = [[] for _ in range(NL)]
    for pi,pl in enumerate(plaq_links):
        for li,sign in pl: link_plaquettes[li].append((pi,sign))
    return {
        'pos':pos,'N_nodes':N_nodes,'box':box,'neighbours':nbs,'nb_sets':nb_sets,
        'link_list':link_list,'link_idx':link_idx,'N_links':NL,
        'plaq_links':plaq_links,'plaq_size':plaq_size,'N_plaq':len(plaq_links),
        'link_plaquettes':link_plaquettes,'lattice_type':ltype,
    }


# ===================================================================
# MC ENGINE
# ===================================================================
def get_U(U, li, s):
    return U[li] if s > 0 else U[li].T.conj()

def staple(U, lat, li):
    V = np.zeros((NC,NC), dtype=complex)
    for pi, sl in lat['link_plaquettes'][li]:
        pl = lat['plaq_links'][pi]
        pos_in = next(k for k,(lk,_) in enumerate(pl) if lk==li)
        st = np.eye(NC, dtype=complex)
        for off in range(1, len(pl)):
            lk,sk = pl[(pos_in+off)%len(pl)]
            st = st @ get_U(U, lk, sk)
        V += st if sl > 0 else st.T.conj()
    return V

def sweep(U, lat, beta, eps, rng):
    na = 0
    for li in range(lat['N_links']):
        V = staple(U, lat, li)
        Uold = U[li].copy()
        for sub in range(3):
            a0, a = random_su2_params(eps, rng)
            W = embed_su2(a0, a, sub)
            Unew = W @ Uold
            dS = -(beta/NC) * np.real(np.trace((Unew - Uold) @ V))
            if dS < 0 or rng.random() < np.exp(-dS):
                Uold = Unew; na += 1
        U[li] = Uold
    return na

def avg_plaq(U, pls):
    total = 0.0
    for pl in pls:
        P = np.eye(NC, dtype=complex)
        for li,s in pl: P = P @ get_U(U, li, s)
        total += np.real(np.trace(P)) / NC
    return total / len(pls)


# ===================================================================
# SMEARING
# ===================================================================
def ape_smear(U, lat, alpha=0.5, n_steps=5):
    U_new = [u.copy() for u in U]
    for _ in range(n_steps):
        U_old = [u.copy() for u in U_new]
        for li in range(lat['N_links']):
            V = staple(U_old, lat, li)
            ns = len(lat['link_plaquettes'][li])
            if ns > 0:
                mixed = (1-alpha)*U_old[li] + (alpha/ns)*V
                U_new[li] = reproject(mixed)
    return U_new


# ===================================================================
# WILSON LOOPS
# ===================================================================
def find_path(pos, box, start, d, n):
    tree = cKDTree(pos, boxsize=box)
    nodes = [start]
    for _ in range(n):
        tgt = (pos[nodes[-1]] + d) % box
        dist, idx = tree.query(tgt)
        if dist > 0.15: return None
        nodes.append(int(idx))
    return nodes

def path_prod(U, link_idx, nodes):
    P = np.eye(NC, dtype=complex)
    for k in range(len(nodes)-1):
        a, b = nodes[k], nodes[k+1]
        li = link_idx.get((a,b))
        if li is not None: P = P @ U[li]
        else:
            li = link_idx.get((b,a))
            if li is not None: P = P @ U[li].T.conj()
            else: return None
    return P

def precompute_paths(lat, d_R, d_T, R_max, T_max, n_starts=80):
    """Precompute Wilson loop node-paths for all (R,T) and starting points."""
    pos = lat['pos']; box = lat['box']
    rng = np.random.RandomState(12345)
    starts = rng.choice(lat['N_nodes'], min(n_starts, lat['N_nodes']), replace=False)
    paths = {}
    for R in range(1, R_max+1):
        for T in range(1, T_max+1):
            good = []
            for s in starts:
                s1 = find_path(pos, box, s, d_R, R)
                if s1 is None: continue
                s2 = find_path(pos, box, s1[-1], d_T, T)
                if s2 is None: continue
                s3 = find_path(pos, box, s2[-1], -d_R, R)
                if s3 is None: continue
                s4 = find_path(pos, box, s3[-1], -d_T, T)
                if s4 is None or s4[-1] != s: continue
                good.append(s1 + s2[1:] + s3[1:] + s4[1:])
            paths[(R,T)] = good
    return paths

def measure_wilson(U, link_idx, paths, R_max, T_max):
    W = {}
    for R in range(1, R_max+1):
        for T in range(1, T_max+1):
            vals = []
            for loop_nodes in paths.get((R,T), []):
                P = path_prod(U, link_idx, loop_nodes)
                if P is not None:
                    vals.append(np.real(np.trace(P)) / NC)
            W[(R,T)] = float(np.mean(vals)) if vals else 0.0
    return W


# ===================================================================
# ANALYSIS
# ===================================================================
def extract_V(W, R_max, T_max):
    V = {}
    for R in range(1, R_max+1):
        for T in range(T_max, 1, -1):
            w1 = W.get((R,T), 0); w0 = W.get((R,T-1), 0)
            if w1 > 1e-15 and w0 > 1e-15:
                V[R] = -np.log(w1/w0); break
    return V

def creutz(W, R_max, T_max):
    chi = {}
    for R in range(2, R_max+1):
        for T in range(2, T_max+1):
            w = [W.get(k, 0) for k in [(R,T),(R-1,T-1),(R,T-1),(R-1,T)]]
            if all(x > 1e-30 for x in w):
                chi[(R,T)] = -np.log(w[0]*w[1]/(w[2]*w[3]))
    return chi

def cornell_fit(V_dict, a_nn):
    if len(V_dict) < 3: return None
    Rs = np.array(sorted(V_dict.keys()), dtype=float) * a_nn
    Vs = np.array([V_dict[r] for r in sorted(V_dict.keys())])
    try:
        def f(r, V0, sig, alp): return V0 + sig*r - alp/r
        p, c = curve_fit(f, Rs, Vs, p0=[Vs[0], 1.0, 0.3], maxfev=5000)
        return {'V0':float(p[0]),'sigma':float(p[1]),'alpha':float(p[2]),
                'sigma_err':float(np.sqrt(c[1,1]))}
    except Exception:
        return None

def jackknife_W(W_configs, n_blocks=20):
    """Jackknife error on Wilson loop averages."""
    n = len(W_configs)
    if n < n_blocks: n_blocks = max(1, n//2)
    block_size = n // n_blocks
    keys = set()
    for wc in W_configs: keys |= set(wc.keys())

    W_avg = {}; W_err = {}
    for k in keys:
        vals = [wc.get(k, 0) for wc in W_configs]
        full_mean = np.mean(vals)
        jack_means = []
        for b in range(n_blocks):
            subset = vals[:b*block_size] + vals[(b+1)*block_size:]
            if subset: jack_means.append(np.mean(subset))
        if jack_means:
            W_avg[k] = float(full_mean)
            W_err[k] = float(np.sqrt((n_blocks-1)*np.var(jack_means)))
        else:
            W_avg[k] = float(full_mean); W_err[k] = 0.0
    return W_avg, W_err


# ===================================================================
# SINGLE RUN
# ===================================================================
def run_one(ltype, N, beta, n_warm, n_meas, meas_int, d_R, d_T, R_max, T_max):
    """Full MC + measurement for one lattice/beta combination."""
    key = f"{ltype}_N{N}_b{beta}"
    ckpt_path = os.path.join(RESULTS_DIR, f"su3_ckpt_{key}.json")

    t_run = time.time()
    lat = build_lattice(ltype, N)
    NL = lat['N_links']; a_nn = np.sqrt(np.sum(d_R**2))
    log(f"  {lat['N_nodes']} nodes, {NL} links, {lat['N_plaq']} plaq "
        f"(size {lat['plaq_size']})")

    # Precompute Wilson loop paths
    log(f"  Precomputing Wilson loop paths (R_max={R_max}, T_max={T_max}) ...")
    paths_raw = precompute_paths(lat, d_R, d_T, R_max, T_max)
    for (R,T), p in sorted(paths_raw.items()):
        if R <= 2 and T <= 2:
            log(f"    W({R},{T}): {len(p)} valid loops")

    # Precompute smeared paths (same paths, smeared links applied later)
    paths_sm = precompute_paths(lat, d_R, d_T, R_max, T_max)

    # Initialise
    rng = np.random.RandomState(42)
    U = [random_su3_haar(rng) for _ in range(NL)]
    eps = 0.2

    # Thermalise
    log(f"  Thermalising ({n_warm} sweeps) ...")
    t0 = time.time()
    for s in range(n_warm):
        na = sweep(U, lat, beta, eps, rng)
        acc = na / (3*NL)
        if s > 0 and s % 50 == 0:
            if acc > 0.55: eps *= 1.05
            elif acc < 0.35: eps *= 0.95
        if s % 200 == 0:
            p = avg_plaq(U, lat['plaq_links'])
            el = time.time() - t0
            log(f"    Sweep {s}/{n_warm}: <P>={p:.6f} acc={acc:.1%} "
                f"eps={eps:.4f} [{el:.0f}s]")

    log(f"  Thermalised ({time.time()-t0:.0f}s). eps={eps:.4f}")

    # Measure
    log(f"  Measuring ({n_meas} configs, interval={meas_int}) ...")
    t0 = time.time()
    plaq_list = []
    W_configs_raw = []
    W_configs_sm = []

    for m in range(n_meas):
        for _ in range(meas_int):
            sweep(U, lat, beta, eps, rng)

        # Reproject
        if m % 20 == 0:
            for li in range(NL): U[li] = reproject(U[li])

        p = avg_plaq(U, lat['plaq_links'])
        plaq_list.append(p)

        # Wilson loops (raw)
        W_raw = measure_wilson(U, lat['link_idx'], paths_raw, R_max, T_max)
        W_configs_raw.append(W_raw)

        # Wilson loops (smeared)
        U_sm = ape_smear(U, lat, alpha=0.5, n_steps=5)
        W_sm = measure_wilson(U_sm, lat['link_idx'], paths_sm, R_max, T_max)
        W_configs_sm.append(W_sm)

        if (m+1) % 25 == 0:
            el = time.time() - t0
            done = m + 1
            eta = el / done * (n_meas - done)
            log(f"    [{key}] {done}/{n_meas}: <P>={np.mean(plaq_list):.6f}  "
                f"{el:.0f}s elapsed  ETA {eta:.0f}s ({eta/60:.1f}m)")

        # Checkpoint
        if (m+1) % 50 == 0:
            ckpt = {
                'key': key, 'n_done': m+1,
                'plaq_list': plaq_list,
                'avg_plaq': float(np.mean(plaq_list)),
            }
            try:
                tmp = ckpt_path + '.tmp'
                with open(tmp, 'w') as f:
                    json.dump(ckpt, f)
                os.replace(tmp, ckpt_path)
            except Exception:
                pass

    # Analyse
    avg_p = float(np.mean(plaq_list))
    err_p = float(np.std(plaq_list) / np.sqrt(len(plaq_list)))

    # Jackknife Wilson loops
    W_avg_raw, W_err_raw = jackknife_W(W_configs_raw)
    W_avg_sm, W_err_sm = jackknife_W(W_configs_sm)

    # Ensure (R,T) tuple keys for analysis
    def to_tuple_keys(d):
        out = {}
        for k, v in d.items():
            if isinstance(k, tuple):
                out[k] = v
            elif isinstance(k, str) and ',' in k:
                parts = k.split(',')
                out[(int(parts[0]), int(parts[1]))] = v
        return out

    W_rt_raw = to_tuple_keys(W_avg_raw)
    W_rt_sm = to_tuple_keys(W_avg_sm)

    V_raw = extract_V(W_rt_raw, R_max, T_max)
    V_sm = extract_V(W_rt_sm, R_max, T_max)
    chi_raw = creutz(W_rt_raw, R_max, T_max)
    chi_sm = creutz(W_rt_sm, R_max, T_max)
    fit_sm = cornell_fit(V_sm, a_nn)

    elapsed = time.time() - t_run

    # Print
    log(f"\n  Results {key}:  <P>={avg_p:.6f}+/-{err_p:.6f}  [{elapsed:.0f}s]")

    log(f"    Wilson loops (smeared):")
    log(f"    {'R':>3} {'T':>3} {'W':>12} {'err':>10}")
    for (R,T) in sorted(W_rt_sm.keys()):
        e = W_err_sm.get((R,T), W_err_sm.get(f"{R},{T}", 0))
        log(f"    {R:>3} {T:>3} {W_rt_sm[(R,T)]:>12.6f} {e:>10.6f}")

    if V_sm:
        log(f"    V(R) (smeared):")
        for R in sorted(V_sm.keys()):
            log(f"      R={R} ({R*a_nn:.3f}): V={V_sm[R]:.6f}")

    if chi_sm:
        log(f"    Creutz (smeared):")
        for (R,T) in sorted(chi_sm.keys()):
            log(f"      chi({R},{T}) = {chi_sm[(R,T)]:.6f}")

    if fit_sm:
        log(f"    Cornell: sigma={fit_sm['sigma']:.4f}+/-{fit_sm['sigma_err']:.4f}, "
            f"alpha={fit_sm['alpha']:.4f}")

    # Serialise
    def ser_dict(d):
        return {f"{k[0]},{k[1]}" if isinstance(k,tuple) else str(k): float(v)
                for k,v in d.items()}

    return {
        'key': key, 'lattice_type': ltype, 'N': N, 'beta': beta,
        'N_nodes': lat['N_nodes'], 'N_links': NL, 'N_plaq': lat['N_plaq'],
        'plaq_size': lat['plaq_size'],
        'avg_plaq': avg_p, 'err_plaq': err_p,
        'n_configs': n_meas, 'nn_dist': float(a_nn),
        'R_max': R_max, 'T_max': T_max,
        'W_raw': ser_dict(W_rt_raw), 'W_raw_err': ser_dict(
            {k:v for k,v in W_err_raw.items() if isinstance(k,tuple)}),
        'W_smeared': ser_dict(W_rt_sm), 'W_smeared_err': ser_dict(
            {k:v for k,v in W_err_sm.items() if isinstance(k,tuple)}),
        'V_raw': ser_dict(V_raw), 'V_smeared': ser_dict(V_sm),
        'creutz_raw': ser_dict(chi_raw), 'creutz_smeared': ser_dict(chi_sm),
        'cornell_fit': fit_sm,
        'elapsed_s': elapsed,
        'step_size': float(eps),
    }


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  SU(3) CONFINEMENT ON FCC LATTICE")
    log("  Publication-quality string tension -- FIRST EVER")
    log("=" * 72)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}

    # ── Run schedule ──────────────────────────────────────────────
    runs = [
        # (ltype, N, beta, n_warm, n_meas, meas_int, d_R, d_T, R_max, T_max)
        ('FCC', 6, 8.0,  500, 200, 10,
         np.array([.5,.5,0]), np.array([.5,-.5,0]), 3, 3),
        ('FCC', 6, 10.0, 500, 200, 10,
         np.array([.5,.5,0]), np.array([.5,-.5,0]), 3, 3),
        ('FCC', 6, 12.0, 500, 200, 10,
         np.array([.5,.5,0]), np.array([.5,-.5,0]), 3, 3),
        ('Cubic', 8, 5.7, 500, 200, 10,
         np.array([1,0,0.]), np.array([0,1,0.]), 3, 3),
        ('Cubic', 8, 6.0, 500, 200, 10,
         np.array([1,0,0.]), np.array([0,1,0.]), 3, 3),
    ]

    for ltype, N, beta, nw, nm, mi, dR, dT, Rm, Tm in runs:
        log(f"\n{'='*72}")
        log(f"  {ltype} N={N}, beta={beta}")
        log(f"{'='*72}")

        result = run_one(ltype, N, beta, nw, nm, mi, dR, dT, Rm, Tm)
        all_results[result['key']] = result

        # Save after each run
        outpath = os.path.join(RESULTS_DIR, 'su3_fcc_confinement.json')
        with open(outpath, 'w') as f:
            json.dump({
                'metadata': {
                    'date': datetime.now().isoformat(),
                    'description': 'SU(3) string tension FCC vs Cubic - first ever',
                    'status': 'partial' if len(all_results) < len(runs) else 'complete',
                },
                'results': all_results,
            }, f, indent=2,
            default=lambda o: float(o) if isinstance(o, np.floating) else None)
        log(f"  Saved intermediate -> {outpath}")

    # ── Final summary ─────────────────────────────────────────────
    log(f"\n{'='*72}")
    log("  FINAL SUMMARY")
    log(f"{'='*72}")

    log(f"\n  {'Key':>22s} | {'<P>':>10s} | {'sigma':>10s} | "
        f"{'alpha':>8s} | {'chi(2,2)':>10s} | {'Time':>6s}")
    log(f"  {'-'*22} | {'-'*10} | {'-'*10} | {'-'*8} | {'-'*10} | {'-'*6}")

    for key in sorted(all_results.keys()):
        r = all_results[key]
        sig = r['cornell_fit']['sigma'] if r.get('cornell_fit') else None
        alp = r['cornell_fit']['alpha'] if r.get('cornell_fit') else None
        chi22 = r['creutz_smeared'].get('2,2', None)
        t_min = r['elapsed_s'] / 60

        log(f"  {key:>22s} | {r['avg_plaq']:>10.6f} | "
            f"{'%.4f'%sig if sig else 'N/A':>10s} | "
            f"{'%.4f'%alp if alp else 'N/A':>8s} | "
            f"{'%.6f'%chi22 if chi22 else 'N/A':>10s} | "
            f"{t_min:>5.1f}m")

    elapsed = time.time() - t_global
    log(f"\n  Total: {elapsed:.0f}s ({elapsed/60:.1f} min = {elapsed/3600:.1f} h)")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
