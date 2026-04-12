#!/usr/bin/env python3
"""
Two-Loop VP at Finite External Momentum q on FCC
==================================================
Compute Pi(q) at multiple small |q| values, extract
  Pi'(0) = dPi/dq^2 |_{q->0}
which is the PHYSICAL charge renormalisation, free of the IR-divergent
Pi(0) that plagued all previous two-loop attempts.

Uses a small bare mass m0^2 = 0.01 as IR regulator.
Validates the q-dependent approach at one loop first.
"""

import numpy as np
import json, os, time
from datetime import datetime
from scipy.optimize import curve_fit

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# =====================================================================
# CONSTANTS
# =====================================================================
E_SQ   = np.pi**2 / 108
TREE   = 432.0 / np.pi
ONELOOP = 861.0 / (2*np.pi)
ALPHA_EXP = 137.035999177
CONJ_D2 = np.pi**2 / 14**3
REQ_D2  = ALPHA_EXP - ONELOOP
M0_SQ   = 0.01           # IR regulator mass squared

NN = np.array([
    [ 1, 1, 0],[ 1,-1, 0],[-1, 1, 0],[-1,-1, 0],
    [ 1, 0, 1],[ 1, 0,-1],[-1, 0, 1],[-1, 0,-1],
    [ 0, 1, 1],[ 0, 1,-1],[ 0,-1, 1],[ 0,-1,-1],
], dtype=np.float64) / 2.0

_A1=np.array([0,1,1])/2.; _A2=np.array([1,0,1])/2.; _A3=np.array([1,1,0])/2.
_vol = np.dot(_A1, np.cross(_A2, _A3))
B1=2*np.pi*np.cross(_A2,_A3)/_vol
B2=2*np.pi*np.cross(_A3,_A1)/_vol
B3=2*np.pi*np.cross(_A1,_A2)/_vol
BD = np.zeros((3,12))
for i, b in enumerate([B1,B2,B3]):
    for mu in range(12):
        BD[i,mu] = np.dot(b, NN[mu])

# q magnitudes (fraction of BZ)
Q_EPS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]

# q directions in reduced coordinates
Q_DIRS = {
    '100': np.array([1.0, 0.0, 0.0]),  # along b1
    '110': np.array([1.0, 1.0, 0.0]) / np.sqrt(2),
    '111': np.array([1.0, 1.0, 1.0]) / np.sqrt(3),
}


# =====================================================================
# GRID WITH MASS REGULATION
# =====================================================================

def build_grid(N, m2=M0_SQ):
    """Build grid with massive propagator G_m = 1/(w2 + m2)."""
    t = np.arange(N, dtype=np.float64) / N
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')

    kd = np.zeros((12, N, N, N))
    for mu in range(12):
        kd[mu] = T1*BD[0,mu] + T2*BD[1,mu] + T3*BD[2,mu]

    w2 = np.zeros((N, N, N))
    for mu in range(12):
        w2 += 1.0 - np.cos(kd[mu])

    G = 1.0 / (w2 + m2)  # massive propagator — always finite
    return {'kd': kd, 'w2': w2, 'G': G, 'N': N, 'N3': N**3, 'm2': m2,
            'T1': T1, 'T2': T2, 'T3': T3}


def lattice_q2(eps, direction):
    """Compute lattice q^2 = sum_mu [1 - cos(q.d_mu)]."""
    q2 = 0.0
    for mu in range(12):
        qd = eps * (direction[0]*BD[0,mu] + direction[1]*BD[1,mu] + direction[2]*BD[2,mu])
        q2 += 1.0 - np.cos(qd)
    return q2


def shifted_propagator(grid, eps, direction):
    """Compute G_m(k+q) where q = eps * direction in reduced coords."""
    T1, T2, T3 = grid['T1'], grid['T2'], grid['T3']
    N, m2 = grid['N'], grid['m2']
    d = direction

    w2q = np.zeros((N, N, N))
    kqd = np.zeros((12, N, N, N))
    for mu in range(12):
        kqd_mu = (T1 + eps*d[0])*BD[0,mu] + (T2 + eps*d[1])*BD[1,mu] + (T3 + eps*d[2])*BD[2,mu]
        kqd[mu] = kqd_mu
        w2q += 1.0 - np.cos(kqd_mu)

    Gq = 1.0 / (w2q + m2)  # always finite with m2 > 0
    return Gq, kqd


# =====================================================================
# PART 1: ONE-LOOP VALIDATION
# =====================================================================

def one_loop_Pi(grid, eps, direction):
    """One-loop Pi_1(q) with massive propagator."""
    G, kd, N3 = grid['G'], grid['kd'], grid['N3']

    if abs(eps) < 1e-15:
        # q = 0
        bub = 0.0; tad = 0.0
        for mu in range(12):
            bub += np.sum(np.sin(kd[mu])**2 * G**2) / N3
            tad -= np.sum(np.cos(kd[mu]) * G) / N3
        return bub + tad

    Gq, kqd = shifted_propagator(grid, eps, direction)
    bub = 0.0; tad = 0.0
    for mu in range(12):
        bub += np.sum(np.sin(kqd[mu]) * np.sin(kd[mu]) * G * Gq) / N3
        tad -= np.sum(np.cos(kd[mu]) * G) / N3
    return bub + tad


def validate_one_loop(grid):
    """Compute Pi_1(q) at multiple q, extract Pi_1'(0)."""
    log("  One-loop validation ...")
    results = {}

    for dname, direction in Q_DIRS.items():
        log(f"    Direction {dname}:")
        Pi_values = []
        q2_values = []

        for eps in Q_EPS:
            Pi_q = one_loop_Pi(grid, eps, direction)
            q2 = lattice_q2(eps, direction)
            Pi_values.append(Pi_q)
            q2_values.append(q2)

        Pi0 = Pi_values[0]
        dPi = [Pi_values[i] - Pi0 for i in range(len(Q_EPS))]

        log(f"      Pi(0) = {Pi0:.10f}")
        log(f"      {'eps':>6s} {'q2':>10s} {'Pi(q)':>14s} {'dPi':>14s} {'dPi/q2':>14s}")
        for i, eps in enumerate(Q_EPS):
            if eps > 0 and q2_values[i] > 0:
                ratio = dPi[i] / q2_values[i]
                log(f"      {eps:>6.3f} {q2_values[i]:>10.6f} {Pi_values[i]:>14.8f} "
                    f"{dPi[i]:>14.8f} {ratio:>14.8f}")

        # Fit dPi = a*q2 + b*q2^2 to extract Pi'(0) = a
        finite_idx = [i for i in range(len(Q_EPS)) if Q_EPS[i] > 0]
        q2_fit = np.array([q2_values[i] for i in finite_idx])
        dPi_fit = np.array([dPi[i] for i in finite_idx])

        try:
            def quad(x, a, b):
                return a*x + b*x**2
            popt, _ = curve_fit(quad, q2_fit, dPi_fit, p0=[-0.1, 0])
            Pi_prime = popt[0]
            log(f"      Fit: dPi = {popt[0]:.8f}*q2 + {popt[1]:.8f}*q2^2")
            log(f"      Pi'(0) = {Pi_prime:.8f}")
        except Exception:
            Pi_prime = dPi_fit[0] / q2_fit[0] if q2_fit[0] > 0 else 0
            log(f"      Pi'(0) ~ {Pi_prime:.8f} (from smallest q)")

        results[dname] = {
            'Pi0': float(Pi0),
            'Pi_prime': float(Pi_prime),
            'q2_values': [float(x) for x in q2_values],
            'Pi_values': [float(x) for x in Pi_values],
            'dPi': [float(x) for x in dPi],
        }

    # Average over directions
    primes = [r['Pi_prime'] for r in results.values()]
    Pi_prime_avg = np.mean(primes)
    log(f"\n    Pi'(0) averaged over directions: {Pi_prime_avg:.8f}")
    log(f"    2 * Pi'(0) = {2*Pi_prime_avg:.8f}")
    log(f"    Compare: 2 * Pi(0) = {2*results['100']['Pi0']:.8f}")
    log(f"    Ratio Pi'(0)/Pi(0) = {Pi_prime_avg/results['100']['Pi0']:.6f}")

    results['average_Pi_prime'] = float(Pi_prime_avg)
    return results


# =====================================================================
# SELF-ENERGY Sigma(k) with mass regulation
# =====================================================================

def compute_sigma(grid):
    """One-loop scalar self-energy via FFT, with massive propagator."""
    G, kd, N3 = grid['G'], grid['kd'], grid['N3']
    N = grid['N']

    FG = np.fft.fftn(G)
    F0 = np.real(np.fft.ifftn(FG * FG)) / N3

    I1_m = np.sum(G) / N3

    Sig_bub = np.zeros((N, N, N))
    for mu in range(12):
        ckd = np.cos(kd[mu]); skd = np.sin(kd[mu])
        Fc = np.real(np.fft.ifftn(np.fft.fftn(ckd*G)*FG)) / N3
        Fs = np.real(np.fft.ifftn(np.fft.fftn(skd*G)*FG)) / N3
        c2kd = np.cos(2*kd[mu]); s2kd = np.sin(2*kd[mu])
        Sig_bub += 0.5 * (F0 - c2kd*Fc - s2kd*Fs)

    Sig_tad = (12.0 - grid['w2']) * I1_m
    Sigma = Sig_bub + Sig_tad
    return Sigma, I1_m


# =====================================================================
# PART 2: TWO-LOOP Pi_A(q) AT FINITE q
# =====================================================================

def two_loop_Pi_A(grid, Sigma, eps, direction):
    """Two-loop self-energy insertion at finite q.

    Pi_A(q) = sum_mu (1/N3) sum_k {
        sin((k+q).d) sin(k.d) * [Sigma(k) G^2(k) G(k+q)
                                  + G(k) Sigma(k+q) G^2(k+q)]
        - cos(k.d) * Sigma(k) * G^2(k)
    }
    """
    G, kd, N3 = grid['G'], grid['kd'], grid['N3']
    G2 = G * G

    if abs(eps) < 1e-15:
        # q = 0: symmetric form
        G3 = G2 * G
        bub_A = 0.0; tad_A = 0.0
        for mu in range(12):
            bub_A += np.sum(np.sin(kd[mu])**2 * 2 * Sigma * G3) / N3
            tad_A -= np.sum(np.cos(kd[mu]) * Sigma * G2) / N3
        return bub_A + tad_A

    Gq, kqd = shifted_propagator(grid, eps, direction)
    Gq2 = Gq * Gq

    # Sigma at shifted momentum: Sigma(k+q)
    # This requires shifting the Sigma array.
    # Since Sigma is periodic on the BZ, Sigma(k+q) = shift of Sigma on grid.
    # The shift is eps*direction in reduced coords → roll the 3D array.
    N = grid['N']
    shift_idx = [int(round(eps * direction[i] * N)) % N for i in range(3)]
    Sigma_q = np.roll(np.roll(np.roll(Sigma, -shift_idx[0], axis=0),
                                       -shift_idx[1], axis=1),
                                       -shift_idx[2], axis=2)

    bub_A = 0.0; tad_A = 0.0
    for mu in range(12):
        skqd = np.sin(kqd[mu])
        skd = np.sin(kd[mu])
        # Self-energy on left line + right line
        bub_A += np.sum(skqd * skd * (Sigma * G2 * Gq + G * Sigma_q * Gq2)) / N3
        tad_A -= np.sum(np.cos(kd[mu]) * Sigma * G2) / N3

    return bub_A + tad_A


# =====================================================================
# PART 3: TWO-LOOP Pi_B(q) — VERTEX CORRECTION AT FINITE q
# =====================================================================

def two_loop_Pi_B(grid, eps, direction):
    """Vertex correction at finite q (simplified: diagonal D = G)."""
    G, kd, N3, N = grid['G'], grid['kd'], grid['N3'], grid['N']
    G2 = G * G
    FG = np.fft.fftn(G)

    if abs(eps) < 1e-15:
        Gq = G; kqd = kd
    else:
        Gq, kqd = shifted_propagator(grid, eps, direction)

    # Vertex correction: delta_V_mu(k) from triangle diagram
    # Using sin(k.d) vertices and D(p) = G(p)
    Pi_B = 0.0
    for mu in range(12):
        s_mu_q = np.sin(kqd[mu])  # sin((k+q).d_mu)
        s_mu = np.sin(kd[mu])
        delta_V = np.zeros((N, N, N))
        for nu in range(12):
            s_nu = np.sin(kd[nu])
            h = s_mu * s_nu * G2
            conv = np.real(np.fft.ifftn(np.fft.fftn(h) * FG)) / N3
            delta_V += s_nu * conv

        # Pi_B contribution: 2 * g^2 * sin((k+q).d) * delta_V * G * G(k+q)
        Pi_B += 2 * E_SQ * np.sum(s_mu_q * delta_V * G * Gq) / N3

    return Pi_B


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("TWO-LOOP VP AT FINITE q ON FCC")
    log("=" * 72)
    log(f"  g^2 = {E_SQ:.8f},  m0^2 = {M0_SQ}")
    log(f"  Required delta_2 = {REQ_D2:+.9f}")
    log(f"  Conjectured delta_2 = {CONJ_D2:+.9f}")
    log(f"  q magnitudes: {Q_EPS}")
    log(f"  q directions: {list(Q_DIRS.keys())}")

    t_start = time.time()
    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'g_sq': E_SQ, 'm0_sq': M0_SQ,
            'required_delta2': REQ_D2, 'conjectured_delta2': CONJ_D2,
            'q_eps': Q_EPS, 'q_dirs': list(Q_DIRS.keys()),
        },
        'grids': {},
    }

    for N in [64, 96]:
        log(f"\n{'='*72}")
        log(f"  GRID N = {N}  ({N**3:,} k-points)")
        log(f"{'='*72}")

        t_grid = time.time()
        grid = build_grid(N)
        I1_m = np.sum(grid['G']) / grid['N3']
        log(f"  I1(m) = {I1_m:.10f}")

        # ── PART 1: One-loop validation ──
        log(f"\n  --- PART 1: ONE-LOOP VALIDATION ---")
        ol_results = validate_one_loop(grid)

        # ── Compute self-energy ──
        log(f"\n  Computing self-energy Sigma(k) ...")
        Sigma, _ = compute_sigma(grid)
        log(f"  Sigma(0) = {Sigma[0,0,0]:.6f}, mean = {np.mean(Sigma):.6f}")

        # ── PART 2: Two-loop Pi_A(q) ──
        log(f"\n  --- PART 2: TWO-LOOP Pi_A(q) ---")
        twoloop_A = {}

        for dname, direction in Q_DIRS.items():
            log(f"    Direction {dname}:")
            Pi_A_vals = []
            q2_vals = []

            for eps in Q_EPS:
                Pi_A = two_loop_Pi_A(grid, Sigma, eps, direction)
                q2 = lattice_q2(eps, direction)
                Pi_A_vals.append(Pi_A)
                q2_vals.append(q2)

            Pi_A_0 = Pi_A_vals[0]
            dPi_A = [Pi_A_vals[i] - Pi_A_0 for i in range(len(Q_EPS))]

            log(f"      Pi_A(0) = {Pi_A_0:.8f}")
            log(f"      {'eps':>6s} {'q2':>10s} {'Pi_A(q)':>14s} {'dPi_A':>14s} {'dPi_A/q2':>14s}")
            for i, eps in enumerate(Q_EPS):
                if eps > 0 and q2_vals[i] > 0:
                    ratio = dPi_A[i] / q2_vals[i]
                    log(f"      {eps:>6.3f} {q2_vals[i]:>10.6f} {Pi_A_vals[i]:>14.8f} "
                        f"{dPi_A[i]:>14.8f} {ratio:>14.8f}")

            # Fit for Pi_A'(0)
            finite = [i for i in range(len(Q_EPS)) if Q_EPS[i] > 0]
            q2f = np.array([q2_vals[i] for i in finite])
            dPf = np.array([dPi_A[i] for i in finite])
            try:
                popt, _ = curve_fit(lambda x, a, b: a*x + b*x**2, q2f, dPf,
                                    p0=[0.01, 0])
                Pi_A_prime = popt[0]
                log(f"      Fit: Pi_A'(0) = {Pi_A_prime:.8f}")
            except Exception:
                Pi_A_prime = dPf[0]/q2f[0] if q2f[0]>0 else 0
                log(f"      Pi_A'(0) ~ {Pi_A_prime:.8f} (smallest q)")

            twoloop_A[dname] = {
                'Pi_A_0': float(Pi_A_0), 'Pi_A_prime': float(Pi_A_prime),
                'q2': [float(x) for x in q2_vals],
                'Pi_A': [float(x) for x in Pi_A_vals],
                'dPi_A': [float(x) for x in dPi_A],
            }

        A_primes = [v['Pi_A_prime'] for v in twoloop_A.values()]
        Pi_A_prime_avg = np.mean(A_primes)
        log(f"\n    Pi_A'(0) avg = {Pi_A_prime_avg:.8f}")

        # ── PART 3: Two-loop Pi_B(q) ──
        log(f"\n  --- PART 3: TWO-LOOP Pi_B(q) ---")
        twoloop_B = {}

        for dname, direction in Q_DIRS.items():
            log(f"    Direction {dname}:")
            Pi_B_vals = []
            q2_vals = []

            for eps in Q_EPS:
                t0 = time.time()
                Pi_B = two_loop_Pi_B(grid, eps, direction)
                q2 = lattice_q2(eps, direction)
                Pi_B_vals.append(Pi_B)
                q2_vals.append(q2)

            Pi_B_0 = Pi_B_vals[0]
            dPi_B = [Pi_B_vals[i] - Pi_B_0 for i in range(len(Q_EPS))]

            log(f"      Pi_B(0) = {Pi_B_0:.8f}")
            for i, eps in enumerate(Q_EPS):
                if eps > 0 and q2_vals[i] > 0:
                    ratio = dPi_B[i] / q2_vals[i]
                    log(f"      eps={eps:.3f}: dPi_B={dPi_B[i]:+.10f}  dPi_B/q2={ratio:+.10f}")

            finite = [i for i in range(len(Q_EPS)) if Q_EPS[i] > 0]
            q2f = np.array([q2_vals[i] for i in finite])
            dPf = np.array([dPi_B[i] for i in finite])
            try:
                popt, _ = curve_fit(lambda x, a, b: a*x + b*x**2, q2f, dPf,
                                    p0=[0.001, 0])
                Pi_B_prime = popt[0]
            except Exception:
                Pi_B_prime = dPf[0]/q2f[0] if q2f[0]>0 else 0
            log(f"      Pi_B'(0) = {Pi_B_prime:.10f}")

            twoloop_B[dname] = {
                'Pi_B_0': float(Pi_B_0), 'Pi_B_prime': float(Pi_B_prime),
            }

        B_primes = [v['Pi_B_prime'] for v in twoloop_B.values()]
        Pi_B_prime_avg = np.mean(B_primes)
        log(f"\n    Pi_B'(0) avg = {Pi_B_prime_avg:.10f}")

        # ── PART 5: Total ──
        log(f"\n  --- TOTAL TWO-LOOP ---")
        Pi2_prime = Pi_A_prime_avg + Pi_B_prime_avg
        delta_2 = 2 * Pi2_prime  # complex scalar factor of 2

        log(f"  Pi_A'(0) = {Pi_A_prime_avg:+.10f}")
        log(f"  Pi_B'(0) = {Pi_B_prime_avg:+.10f}")
        log(f"  Total Pi2'(0) = {Pi2_prime:+.10f}")
        log(f"  delta_2 = 2 * Pi2'(0) = {delta_2:+.10f}")
        log(f"  Required:    {REQ_D2:+.10f}")
        log(f"  Conjectured: {CONJ_D2:+.10f}")
        if abs(delta_2) > 1e-15:
            log(f"  Ratio to required: {delta_2/REQ_D2:.6f}")
            log(f"  Ratio to conjectured: {delta_2/CONJ_D2:.6f}")

        alpha_total = ONELOOP + delta_2
        log(f"  1/alpha = {TREE:.6f} + {ONELOOP-TREE:.6f} + {delta_2:.6f} = {alpha_total:.9f}")
        log(f"  Experiment: {ALPHA_EXP:.9f}")
        log(f"  Error: {alpha_total - ALPHA_EXP:+.9f}")

        elapsed = time.time() - t_grid
        log(f"  ({elapsed:.1f}s)")

        results['grids'][str(N)] = {
            'N': N, 'I1_m': float(I1_m),
            'Sigma_0': float(Sigma[0,0,0]),
            'one_loop': ol_results,
            'Pi_A': twoloop_A,
            'Pi_B': twoloop_B,
            'Pi_A_prime_avg': float(Pi_A_prime_avg),
            'Pi_B_prime_avg': float(Pi_B_prime_avg),
            'Pi2_prime': float(Pi2_prime),
            'delta_2': float(delta_2),
            'alpha_total': float(alpha_total),
            'error': float(alpha_total - ALPHA_EXP),
            'elapsed_s': elapsed,
        }

    # ── CONVERGENCE ──
    log(f"\n{'='*72}")
    log("CONVERGENCE TABLE")
    log(f"{'='*72}")
    keys = sorted(results['grids'].keys(), key=int)
    hdr = "  {:>5s} {:>12s} {:>12s} {:>12s} {:>12s} {:>12s}".format(
        'N', 'Pi_A(0)', "Pi_A'(0)", "Pi_B'(0)", 'Total', 'delta_2')
    log(hdr)
    log(f"  {'-'*5} {'-'*12} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")
    for k in keys:
        g = results['grids'][k]
        PA0 = g['Pi_A']['100']['Pi_A_0']
        log(f"  {g['N']:>5d} {PA0:>12.6f} {g['Pi_A_prime_avg']:>+12.8f} "
            f"{g['Pi_B_prime_avg']:>+12.8f} {g['Pi2_prime']:>+12.8f} "
            f"{g['delta_2']:>+12.8f}")

    if len(keys) >= 2:
        g1, g2 = results['grids'][keys[0]], results['grids'][keys[1]]
        log(f"\n  Pi_A(0) change: {g2['Pi_A']['100']['Pi_A_0'] - g1['Pi_A']['100']['Pi_A_0']:+.6f} "
            f"(should diverge)")
        log(f"  Pi_A'(0) change: {g2['Pi_A_prime_avg'] - g1['Pi_A_prime_avg']:+.8f} "
            f"(should converge if approach works)")

    # ── SUMMARY ──
    finest = results['grids'][keys[-1]]
    log(f"\n{'='*72}")
    log("SUMMARY")
    log(f"{'='*72}")

    log(f"\n  | Diagram | Pi(0)        | Pi'(0)       | IR div? |")
    log(f"  |---------|-------------|-------------|---------|")
    PA0 = finest['Pi_A']['100']['Pi_A_0']
    PB0 = finest['Pi_B']['100']['Pi_B_0']
    log(f"  | A (SE)  | {PA0:+12.6f} | {finest['Pi_A_prime_avg']:+12.8f} | Pi(0) yes |")
    log(f"  | B (vtx) | {PB0:+12.8f} | {finest['Pi_B_prime_avg']:+12.8f} | Pi(0) tiny |")
    log(f"  | Total   | {PA0+PB0:+12.6f} | {finest['Pi2_prime']:+12.8f} | Pi'(0) ? |")

    log(f"\n  delta_2 = 2 * Pi'(0) = {finest['delta_2']:+.10f}")
    log(f"  Required:              {REQ_D2:+.10f}")
    log(f"  Conjectured:           {CONJ_D2:+.10f}")

    # ── Save ──
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            v = float(obj)
            return None if (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return jsonify(obj.tolist())
        return obj

    results['runtime_s'] = time.time() - t_start
    path = os.path.join('lattice_project', 'results', 'two_loop_q_dependent.json')
    with open(path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)
    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
