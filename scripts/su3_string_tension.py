#!/usr/bin/env python3
"""
SU(3) STRING TENSION ON FCC N=8 vs CUBIC N=8
==============================================
Measures Wilson loops with high statistics and APE smearing to extract
the string tension sigma from the static quark potential V(R).

Key improvements over su3_fcc_confinement.py:
  - Larger lattice: FCC N=8 (2048 nodes) vs previous N=6 (864)
  - More statistics: 500 measurement configs vs 200
  - More starting points for Wilson loops: 200 vs 80
  - Extended Wilson loops to R,T = 4
  - 10 APE smearing steps (vs 5)

Designed to run overnight (~4-8 hours).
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

# ── SU(3) algebra ─────────────────────────────────────────────────────
def random_su3_haar(rng):
    Z = (rng.randn(3,3) + 1j*rng.randn(3,3)) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    Q = Q @ np.diag(np.diag(R)/np.abs(np.diag(R))).conj()
    Q *= np.exp(-1j * np.angle(np.linalg.det(Q)) / 3)
    return Q

def random_su2_params(eps, rng):
    alpha = eps * abs(rng.randn())
    n = rng.randn(3); n /= max(np.sqrt(n@n), 1e-30)
    return np.cos(alpha), np.sin(alpha)*n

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

# ── Lattice construction ──────────────────────────────────────────────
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

# ── MC engine ─────────────────────────────────────────────────────────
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

# ── Smearing ──────────────────────────────────────────────────────────
def ape_smear(U, lat, alpha=0.5, n_steps=10):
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

# ── Wilson loops ──────────────────────────────────────────────────────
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

def precompute_paths(lat, d_R, d_T, R_max, T_max, n_starts=200):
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

# ── Analysis ──────────────────────────────────────────────────────────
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
        W_avg[k] = float(full_mean)
        W_err[k] = float(np.sqrt((n_blocks-1)*np.var(jack_means))) if jack_means else 0.0
    return W_avg, W_err


# ===================================================================
# SINGLE RUN
# ===================================================================
def run_one(ltype, N, beta, n_warm, n_meas, meas_int, d_R, d_T, R_max, T_max):
    key = f"{ltype}_N{N}_b{beta}"
    t_run = time.time()

    log(f"\n  Building {ltype} N={N} lattice...")
    lat = build_lattice(ltype, N)
    NL = lat['N_links']
    a_nn = np.sqrt(np.sum(d_R**2))
    log(f"  {lat['N_nodes']} nodes, {NL} links, {lat['N_plaq']} plaq (size {lat['plaq_size']})")

    log(f"  Precomputing Wilson loop paths (R_max={R_max}, T_max={T_max}, 200 starts)...")
    paths = precompute_paths(lat, d_R, d_T, R_max, T_max, n_starts=200)
    for (R,T) in sorted(paths.keys()):
        if len(paths[(R,T)]) > 0:
            log(f"    W({R},{T}): {len(paths[(R,T)])} valid loops")

    rng = np.random.RandomState(42)
    U = [random_su3_haar(rng) for _ in range(NL)]
    eps = 0.2

    # Thermalise
    log(f"  Thermalising ({n_warm} sweeps)...")
    t0 = time.time()
    for s in range(n_warm):
        na = sweep(U, lat, beta, eps, rng)
        acc = na / (3*NL)
        if s > 0 and s % 50 == 0:
            if acc > 0.55: eps *= 1.05
            elif acc < 0.35: eps *= 0.95
        if s % 500 == 0:
            p = avg_plaq(U, lat['plaq_links'])
            log(f"    Sweep {s}/{n_warm}: <P>={p:.6f} acc={acc:.1%} eps={eps:.4f} [{time.time()-t0:.0f}s]")
    log(f"  Thermalised ({time.time()-t0:.0f}s). eps={eps:.4f}")

    # Measure
    log(f"  Measuring ({n_meas} configs, interval={meas_int})...")
    t0 = time.time()
    plaq_list = []
    W_configs = []

    for m in range(n_meas):
        for _ in range(meas_int):
            sweep(U, lat, beta, eps, rng)

        if m % 20 == 0:
            for li in range(NL): U[li] = reproject(U[li])

        p = avg_plaq(U, lat['plaq_links'])
        plaq_list.append(p)

        U_sm = ape_smear(U, lat, alpha=0.5, n_steps=10)
        W = measure_wilson(U_sm, lat['link_idx'], paths, R_max, T_max)
        W_configs.append(W)

        if (m+1) % 50 == 0:
            el = time.time() - t0
            done = m + 1
            eta = el / done * (n_meas - done)
            w11 = np.mean([wc.get((1,1), 0) for wc in W_configs])
            w22 = np.mean([wc.get((2,2), 0) for wc in W_configs])
            log(f"    [{key}] {done}/{n_meas}: <P>={np.mean(plaq_list[-50:]):.6f} "
                f"W(1,1)={w11:.6f} W(2,2)={w22:.6f} "
                f"[{el:.0f}s, ETA {eta/60:.1f}m]")

        if (m+1) % 200 == 0:
            ckpt_path = os.path.join(RESULTS_DIR, f'su3_st_ckpt_{key}.json')
            try:
                with open(ckpt_path + '.tmp', 'w') as f:
                    json.dump({'key': key, 'n_done': m+1, 'avg_plaq': float(np.mean(plaq_list))}, f)
                os.replace(ckpt_path + '.tmp', ckpt_path)
            except Exception: pass

    # Analyse
    avg_p = float(np.mean(plaq_list))
    err_p = float(np.std(plaq_list) / np.sqrt(len(plaq_list)))
    W_avg, W_err = jackknife_W(W_configs, n_blocks=20)

    def to_tuple_keys(d):
        out = {}
        for k, v in d.items():
            if isinstance(k, tuple): out[k] = v
            elif isinstance(k, str) and ',' in k:
                parts = k.split(','); out[(int(parts[0]), int(parts[1]))] = v
        return out

    W_rt = to_tuple_keys(W_avg)
    W_et = to_tuple_keys(W_err)
    V = extract_V(W_rt, R_max, T_max)
    chi = creutz(W_rt, R_max, T_max)
    fit = cornell_fit(V, a_nn)
    elapsed = time.time() - t_run

    log(f"\n  Results {key}: <P>={avg_p:.6f}+/-{err_p:.6f} [{elapsed:.0f}s = {elapsed/60:.1f}m]")
    log(f"    Wilson loops (smeared):")
    log(f"    {'R':>3} {'T':>3} {'W':>12} {'err':>10} {'S/N':>8}")
    for (R,T) in sorted(W_rt.keys()):
        w = W_rt[(R,T)]; e = W_et.get((R,T), 0)
        sn = abs(w/e) if e > 1e-15 else 0
        log(f"    {R:>3} {T:>3} {w:>12.6f} {e:>10.6f} {sn:>8.1f}")

    if V:
        log(f"    Static potential V(R):")
        for R in sorted(V.keys()):
            log(f"      R={R} (r={R*a_nn:.3f}): V={V[R]:.6f}")
    if chi:
        log(f"    Creutz ratios:")
        for (R,T) in sorted(chi.keys()):
            log(f"      chi({R},{T}) = {chi[(R,T)]:.6f}")
    if fit:
        log(f"    Cornell fit: sigma={fit['sigma']:.4f}+/-{fit['sigma_err']:.4f}, "
            f"alpha={fit['alpha']:.4f}, V0={fit['V0']:.4f}")

    def ser_dict(d):
        return {f"{k[0]},{k[1]}" if isinstance(k,tuple) else str(k): float(v) for k,v in d.items()}

    return {
        'key': key, 'lattice_type': ltype, 'N': N, 'beta': beta,
        'N_nodes': lat['N_nodes'], 'N_links': NL, 'N_plaq': lat['N_plaq'],
        'plaq_size': lat['plaq_size'],
        'avg_plaq': avg_p, 'err_plaq': err_p,
        'n_configs': n_meas, 'nn_dist': float(a_nn),
        'R_max': R_max, 'T_max': T_max,
        'W_smeared': ser_dict(W_rt), 'W_smeared_err': ser_dict(W_et),
        'V_smeared': ser_dict(V), 'creutz_smeared': ser_dict(chi),
        'cornell_fit': fit, 'elapsed_s': elapsed, 'step_size': float(eps),
    }


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()
    log("=" * 72)
    log("  SU(3) STRING TENSION: FCC N=8 vs CUBIC N=8")
    log("=" * 72)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}

    runs = [
        # Part 1: FCC N=8 at beta=8.0
        ('FCC', 8, 8.0, 1000, 500, 10,
         np.array([.5,.5,0]), np.array([.5,-.5,0]), 4, 4),
        # Part 2: Cubic N=8 at beta=6.0
        ('Cubic', 8, 6.0, 1000, 500, 10,
         np.array([1,0,0.]), np.array([0,1,0.]), 4, 4),
    ]

    for ltype, N, beta, nw, nm, mi, dR, dT, Rm, Tm in runs:
        log(f"\n{'='*72}")
        log(f"  {ltype} N={N}, beta={beta}")
        log(f"{'='*72}")
        result = run_one(ltype, N, beta, nw, nm, mi, dR, dT, Rm, Tm)
        all_results[result['key']] = result

        outpath = os.path.join(RESULTS_DIR, 'su3_string_tension.json')
        with open(outpath, 'w') as f:
            json.dump({
                'metadata': {
                    'date': datetime.now().isoformat(),
                    'description': 'SU(3) string tension FCC N=8 vs Cubic N=8',
                    'status': 'partial' if len(all_results) < len(runs) else 'complete',
                },
                'results': all_results,
            }, f, indent=2,
            default=lambda o: float(o) if isinstance(o, np.floating) else None)
        log(f"  Saved -> {outpath}")

    # ── Final comparison ──────────────────────────────────────────
    log(f"\n{'='*72}")
    log("  FINAL COMPARISON: FCC vs CUBIC STRING TENSION")
    log(f"{'='*72}")

    sigma_phys_GeV2 = 0.194  # (440 MeV)^2
    hbarc_fm_GeV = 0.197327

    log(f"\n  {'Key':>22s} | {'<P>':>10s} | {'sigma':>10s} | "
        f"{'sigma_err':>10s} | {'alpha':>8s} | {'chi(2,2)':>10s}")
    log(f"  {'-'*22} | {'-'*10} | {'-'*10} | {'-'*10} | {'-'*8} | {'-'*10}")

    sigma_vals = {}
    for key in sorted(all_results.keys()):
        r = all_results[key]
        sig = r['cornell_fit']['sigma'] if r.get('cornell_fit') else None
        sig_e = r['cornell_fit']['sigma_err'] if r.get('cornell_fit') else None
        alp = r['cornell_fit']['alpha'] if r.get('cornell_fit') else None
        chi22 = r['creutz_smeared'].get('2,2')
        sigma_vals[key] = sig

        log(f"  {key:>22s} | {r['avg_plaq']:>10.6f} | "
            f"{'%.4f'%sig if sig else 'N/A':>10s} | "
            f"{'%.4f'%sig_e if sig_e else 'N/A':>10s} | "
            f"{'%.4f'%alp if alp else 'N/A':>8s} | "
            f"{'%.6f'%chi22 if chi22 else 'N/A':>10s}")

    # Part 3: Ratio
    sig_fcc = sigma_vals.get('FCC_N8_b8.0')
    sig_cub = sigma_vals.get('Cubic_N8_b6.0')
    if sig_fcc and sig_cub and sig_cub > 0:
        log(f"\n  sigma_FCC / sigma_cubic = {sig_fcc/sig_cub:.4f}")

    # Part 4: Lattice spacing
    log(f"\n  CONTINUUM LIMIT:")
    log(f"    Physical: sigma_phys = (440 MeV)^2 = {sigma_phys_GeV2} GeV^2")
    if sig_cub and sig_cub > 0:
        a_cub = np.sqrt(sig_cub / sigma_phys_GeV2) * hbarc_fm_GeV
        log(f"    Cubic beta=6.0: sigma_lat={sig_cub:.4f} => a = {a_cub:.4f} fm")
    if sig_fcc and sig_fcc > 0:
        a_fcc = np.sqrt(sig_fcc / sigma_phys_GeV2) * hbarc_fm_GeV
        log(f"    FCC   beta=8.0: sigma_lat={sig_fcc:.4f} => a = {a_fcc:.4f} fm (NN units)")
        log(f"                    a_cell = {a_fcc*np.sqrt(2):.4f} fm (conventional cell)")

    elapsed = time.time() - t_global
    log(f"\n  Total: {elapsed:.0f}s ({elapsed/60:.1f}m = {elapsed/3600:.2f}h)")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
