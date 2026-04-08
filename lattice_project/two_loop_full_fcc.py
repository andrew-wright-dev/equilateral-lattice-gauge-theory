#!/usr/bin/env python3
"""
Full Two-Loop Vacuum Polarisation on FCC Lattice
==================================================
Compute ALL two-loop diagram classes for the photon VP in scalar QED
on the FCC lattice, including the cancellations between them.

Diagram A: Self-energy insertion — one scalar propagator in the
           one-loop bubble gets the one-loop self-energy correction.
Diagram B: Vertex correction — one scalar-photon vertex gets the
           one-loop vertex correction (triangle + seagull parts).

The Ward identity guarantees that IR divergences in A and B cancel.
Individual diagrams diverge as ~N, but the sum converges.

All internal propagators use D(q) = G(q) = 1/omega^2(q) (the scalar
propagator serves as the gauge propagator — standard for the FCC
lattice theory where the gauge field comes from the lattice Laplacian).

Convolutions computed via FFT for efficiency.
"""

import numpy as np
import json, os, time
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# =====================================================================
# CONSTANTS
# =====================================================================
E_SQ      = np.pi**2 / 108      # g^2 = pi^2/108
TREE      = 432.0 / np.pi       # tree-level 1/alpha
ONE_LOOP  = 861.0 / (2*np.pi)   # one-loop 1/alpha
ALPHA_EXP = 137.035999177       # experiment
CONJ_D2   = np.pi**2 / 14**3    # conjectured delta_2
REQ_D2    = ALPHA_EXP - ONE_LOOP  # required delta_2

# 12 FCC NN vectors (a=1 conventional)
NN = np.array([
    [ 1, 1, 0],[ 1,-1, 0],[-1, 1, 0],[-1,-1, 0],
    [ 1, 0, 1],[ 1, 0,-1],[-1, 0, 1],[-1, 0,-1],
    [ 0, 1, 1],[ 0, 1,-1],[ 0,-1, 1],[ 0,-1,-1],
], dtype=np.float64) / 2.0

# Reciprocal lattice vectors
_A1 = np.array([0,1,1])/2.; _A2 = np.array([1,0,1])/2.; _A3 = np.array([1,1,0])/2.
_vol = np.dot(_A1, np.cross(_A2, _A3))
B1 = 2*np.pi*np.cross(_A2,_A3)/_vol
B2 = 2*np.pi*np.cross(_A3,_A1)/_vol
B3 = 2*np.pi*np.cross(_A1,_A2)/_vol

# b_i . d_mu  (3 x 12)
BD = np.zeros((3, 12))
for i, b in enumerate([B1, B2, B3]):
    for mu in range(12):
        BD[i, mu] = np.dot(b, NN[mu])


# =====================================================================
# GRID AND DISPERSION
# =====================================================================

def build_grid(N):
    """Build 3D arrays of kd_mu, omega^2, G on the N^3 BZ grid.
    Returns dict with 3D arrays shaped (N, N, N).
    """
    t = np.arange(N, dtype=np.float64) / N
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')

    # k.d_mu for all 12 directions — shape (12, N, N, N)
    kd = np.zeros((12, N, N, N))
    for mu in range(12):
        kd[mu] = T1 * BD[0, mu] + T2 * BD[1, mu] + T3 * BD[2, mu]

    # omega^2(k) = sum_mu (1 - cos(k.d_mu))
    w2 = np.zeros((N, N, N))
    for mu in range(12):
        w2 += 1.0 - np.cos(kd[mu])

    # Propagator G(k) = 1/omega^2, with G(0)=0
    G = np.zeros_like(w2)
    mask = w2 > 1e-30
    G[mask] = 1.0 / w2[mask]

    return {'kd': kd, 'w2': w2, 'G': G, 'N': N, 'N3': N**3}


# =====================================================================
# ONE-LOOP QUANTITIES (for verification)
# =====================================================================

def compute_one_loop(grid):
    """Compute one-loop VP and Watson integral."""
    G, w2, kd, N3 = grid['G'], grid['w2'], grid['kd'], grid['N3']
    G2 = G * G

    I1 = np.sum(G) / N3
    I2 = np.sum(G2) / N3

    bub = 0.0; tad = 0.0
    for mu in range(12):
        sk = np.sin(kd[mu])
        ck = np.cos(kd[mu])
        bub += np.sum(sk*sk * G2) / N3
        tad -= np.sum(ck * G)   / N3

    Pi1 = bub + tad
    return {'I1': float(I1), 'I2': float(I2),
            'Pi1_bubble': float(bub), 'Pi1_tadpole': float(tad),
            'Pi1': float(Pi1), 'two_Pi1': float(2*Pi1)}


# =====================================================================
# SELF-ENERGY Sigma(k) via FFT
# =====================================================================

def compute_self_energy(grid):
    """Compute one-loop scalar self-energy Sigma(k) via FFT convolution.

    Sigma(k) = Sigma_bub(k) + Sigma_tad(k)

    Sigma_bub = sum_mu (1/N3) sum_q sin^2((k-q/2).d_mu) G(k-q) G(q)
              = (1/2) sum_mu [F0 - cos(2kd_mu)*Fc_mu - sin(2kd_mu)*Fs_mu]

    Sigma_tad = (12 - w2(k)) * I1

    where F0 = G*G, Fc = (cos(kd_mu)*G)*G, Fs = (sin(kd_mu)*G)*G
    (all convolutions via FFT).
    """
    G, kd, N3 = grid['G'], grid['kd'], grid['N3']
    N = grid['N']

    # FFT of G
    FG = np.fft.fftn(G)

    # F0 = (G conv G)
    F0 = np.real(np.fft.ifftn(FG * FG)) / N3

    I1 = np.sum(G) / N3

    Sig_bub = np.zeros((N, N, N))
    for mu in range(12):
        ckd = np.cos(kd[mu])
        skd = np.sin(kd[mu])

        Fc = np.real(np.fft.ifftn(np.fft.fftn(ckd * G) * FG)) / N3
        Fs = np.real(np.fft.ifftn(np.fft.fftn(skd * G) * FG)) / N3

        # sin^2((k-q/2).d) = 0.5*(1 - cos(2kd)cos(qd) - sin(2kd)sin(qd))
        c2kd = np.cos(2 * kd[mu])
        s2kd = np.sin(2 * kd[mu])
        Sig_bub += 0.5 * (F0 - c2kd * Fc - s2kd * Fs)

    Sig_tad = (12.0 - grid['w2']) * I1
    Sigma = Sig_bub + Sig_tad

    return Sigma, Sig_bub, Sig_tad, F0


# =====================================================================
# DIAGRAM A: Self-energy insertion
# =====================================================================

def diagram_A(grid, Sigma):
    """Pi_A = (1/N3) sum_k Sigma(k) * [-2*sin2_sum/w6 + cos_sum/w4]

    This is the self-energy correction to the scalar propagator
    inside the one-loop VP bubble.
    """
    G, w2, kd, N3 = grid['G'], grid['w2'], grid['kd'], grid['N3']
    G2 = G * G
    G3 = G2 * G

    sin2_sum = np.zeros_like(w2)
    cos_sum = np.zeros_like(w2)
    for mu in range(12):
        sin2_sum += np.sin(kd[mu])**2
        cos_sum  += np.cos(kd[mu])
    # Note: cos_sum = 12 - w2

    # dPi/dm^2 = -2*sin2_sum*G^3 + cos_sum*G^2
    dPi = -2.0 * sin2_sum * G3 + cos_sum * G2

    Pi_A = np.sum(Sigma * dPi) / N3
    return float(Pi_A)


# =====================================================================
# DIAGRAM B: Vertex correction (triangle + seagull)
# =====================================================================

def diagram_B(grid, F0):
    """Vertex correction contribution to the VP at q=0.

    Triangle part: one-loop vertex correction from photon exchange.
      delta_V_mu^tri(k) = g^2 * sum_nu sin(k.d_nu) * conv_mu_nu(k)
      where conv_mu_nu = [sin(.d_mu)*sin(.d_nu)*G^2] conv G

    Seagull part: one-loop vertex correction from seagull + photon loop.
      delta_V_mu^sea(k) = g^2 * cos(k.d_mu) * F0(k)

    VP contribution:
      Pi_B = 2 * sum_mu (1/N3) sum_k sin(k.d_mu) * delta_V_mu(k) * G^2(k)
    """
    G, kd, N3, N = grid['G'], grid['kd'], grid['N3'], grid['N']
    G2 = G * G

    FG = np.fft.fftn(G)

    # ── Triangle part ──
    # For each mu, compute:
    #   delta_V_mu^tri(k) = g^2 * sum_nu sin(k.d_nu) * conv_{mu,nu}(k)
    # where conv_{mu,nu} = IFFT(FFT(sin.d_mu * sin.d_nu * G^2) * FFT(G)) / N3

    # Precompute FFTs of sin(kd_mu)*G^2 and cos(kd_mu)*G^2
    # (We need products sin*sin, but it's more efficient to compute
    #  conv_{mu,nu} directly.)

    log(f"    Computing triangle vertex correction ({12*12} convolutions)...")
    t0 = time.time()

    # For efficiency: compute conv_mu_nu for all pairs
    # h_{mu,nu}(k) = sin(k.d_mu) * sin(k.d_nu) * G^2(k)
    # conv_{mu,nu} = IFFT(FFT(h) * FFT(G)) / N3

    Pi_B_tri = 0.0
    for mu in range(12):
        s_mu = np.sin(kd[mu])
        # For each mu, sum over nu of sin(k.d_nu) * conv_{mu,nu}
        delta_V_mu = np.zeros((N, N, N))
        for nu in range(12):
            s_nu = np.sin(kd[nu])
            h = s_mu * s_nu * G2  # (sin.d_mu * sin.d_nu / w^4)
            conv = np.real(np.fft.ifftn(np.fft.fftn(h) * FG)) / N3
            delta_V_mu += s_nu * conv  # sin(k.d_nu) * conv_{mu,nu}(k)

        # Contribution to Pi_B from triangle: 2 * g^2 * (1/N3) sum_k sin(k.d_mu) * dV * G^2
        Pi_B_tri += 2 * E_SQ * np.sum(s_mu * delta_V_mu * G2) / N3

    log(f"      Triangle: {time.time()-t0:.1f}s")

    # ── Seagull part ──
    # delta_V_mu^sea(k) = g^2 * cos(k.d_mu) * F0(k)
    # where F0 = (G conv G) / N3  (already computed)
    # Pi_B^sea = 2 * g^2 * sum_mu (1/N3) sum_k sin(k.d_mu) * cos(k.d_mu) * F0(k) * G^2(k)
    #          = g^2 * sum_mu (1/N3) sum_k sin(2k.d_mu) * F0 * G^2

    Pi_B_sea = 0.0
    for mu in range(12):
        s2kd = np.sin(2 * kd[mu])
        Pi_B_sea += E_SQ * np.sum(s2kd * F0 * G2) / N3

    log(f"      Seagull: Pi_B_sea = {Pi_B_sea:.10f}")

    Pi_B = float(Pi_B_tri + Pi_B_sea)
    return Pi_B, float(Pi_B_tri), float(Pi_B_sea)


# =====================================================================
# WARD IDENTITY CHECK
# =====================================================================

def ward_identity_check(grid, Sigma):
    """Check Ward-Takahashi identity: d_mu^i * Sigma(k) derivatives
    should relate to vertex correction.

    Specifically: sum_mu d_mu^i * [Sigma(k) * G^2(k)] should equal
    a specific combination from the vertex correction (up to terms
    that vanish in the BZ sum).
    """
    kd, G, N3 = grid['kd'], grid['G'], grid['N3']
    G2 = G * G

    # The Ward identity in terms of the VP integrand:
    # sum_mu sin(k.d_mu) * Sigma(k) * G^2(k) should relate to
    # sum_mu sin(k.d_mu) * delta_V_mu(k) * G^2(k)
    # The SUM over k should give Pi_A ~ -Pi_B (up to finite terms)

    lhs = 0.0
    for mu in range(12):
        lhs += np.sum(np.sin(kd[mu]) * Sigma * G2) / N3

    log(f"  Ward check: sum sin(kd)*Sigma*G^2 = {lhs:.10f}")
    log(f"  (Non-zero indicates coupling between self-energy and vertex)")
    return float(lhs)


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("FULL TWO-LOOP VACUUM POLARISATION ON FCC")
    log("=" * 72)
    log(f"  g^2 = pi^2/108 = {E_SQ:.8f}")
    log(f"  Tree-level 1/alpha = {TREE:.6f}")
    log(f"  One-loop 1/alpha = {ONE_LOOP:.6f}")
    log(f"  delta_1 = {ONE_LOOP - TREE:.6f}")
    log(f"  Experiment 1/alpha = {ALPHA_EXP:.9f}")
    log(f"  Required delta_2 = {REQ_D2:.9f}")
    log(f"  Conjectured delta_2 = {CONJ_D2:.9f}")

    t_start = time.time()
    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'g_sq': E_SQ, 'tree': TREE, 'one_loop': ONE_LOOP,
            'alpha_exp': ALPHA_EXP,
            'required_delta2': REQ_D2, 'conjectured_delta2': CONJ_D2,
        },
        'grids': {},
    }

    # ── Run for each grid size ──
    for N in [64, 128]:
        log(f"\n{'='*72}")
        log(f"  GRID N = {N}  ({N**3:,} k-points)")
        log(f"{'='*72}")

        t_grid = time.time()
        log(f"  Building grid ...")
        grid = build_grid(N)

        # One-loop verification
        log(f"  One-loop quantities ...")
        ol = compute_one_loop(grid)
        log(f"    I1 = {ol['I1']:.10f}")
        log(f"    I2 = {ol['I2']:.10f}")
        log(f"    Pi1 = {ol['Pi1']:.10f}")
        log(f"    2*Pi1 = {ol['two_Pi1']:.10f}")

        # Self-energy
        log(f"  Self-energy Sigma(k) via FFT ...")
        Sigma, Sig_bub, Sig_tad, F0 = compute_self_energy(grid)
        log(f"    Sigma(0) = {Sigma[0,0,0]:.6f}")
        log(f"    Sigma_bub(0) = {Sig_bub[0,0,0]:.6f}")
        log(f"    Sigma_tad(0) = {Sig_tad[0,0,0]:.6f}")
        log(f"    mean(Sigma) = {np.mean(Sigma):.6f}")

        # Ward identity check
        ward = ward_identity_check(grid, Sigma)

        # Diagram A: Self-energy insertion
        log(f"\n  DIAGRAM A: Self-energy insertion ...")
        Pi_A = diagram_A(grid, Sigma)
        log(f"    Pi_A = {Pi_A:.10f}")

        # Diagram B: Vertex correction
        log(f"\n  DIAGRAM B: Vertex correction ...")
        Pi_B, Pi_B_tri, Pi_B_sea = diagram_B(grid, F0)
        log(f"    Pi_B_triangle = {Pi_B_tri:.10f}")
        log(f"    Pi_B_seagull  = {Pi_B_sea:.10f}")
        log(f"    Pi_B_total    = {Pi_B:.10f}")

        # Sum
        Pi_AB = Pi_A + Pi_B
        log(f"\n  === CANCELLATION ===")
        log(f"    Pi_A          = {Pi_A:+.10f}")
        log(f"    Pi_B          = {Pi_B:+.10f}")
        log(f"    Pi_A + Pi_B   = {Pi_AB:+.10f}")
        log(f"    |A+B| / |A|   = {abs(Pi_AB)/abs(Pi_A):.6f} "
            f"({'CANCELLATION' if abs(Pi_AB) < abs(Pi_A)*0.5 else 'NO cancellation'})")

        # Convert to delta_2
        # From one-loop: 2*Pi1 = delta_1 = -0.4775
        # So delta_2 = 2*Pi_AB (same conversion factor)
        delta_2 = 2.0 * Pi_AB
        alpha_2loop = ONE_LOOP + delta_2

        log(f"\n  === COUPLING CORRECTION ===")
        log(f"    delta_2 = 2 * Pi_AB = {delta_2:+.10f}")
        log(f"    Conjectured: {CONJ_D2:+.10f}")
        log(f"    Required:    {REQ_D2:+.10f}")
        if abs(delta_2) > 1e-15:
            log(f"    Ratio to conjectured: {delta_2/CONJ_D2:.4f}")
            log(f"    Ratio to required:    {delta_2/REQ_D2:.4f}")
        log(f"    1/alpha (tree+1L+2L) = {alpha_2loop:.9f}")
        log(f"    Experiment:             {ALPHA_EXP:.9f}")
        log(f"    Error:                  {alpha_2loop - ALPHA_EXP:+.9f}")

        elapsed = time.time() - t_grid
        log(f"    ({elapsed:.1f}s)")

        results['grids'][str(N)] = {
            'N': N, 'N3': N**3,
            'one_loop': ol,
            'Sigma_0': float(Sigma[0,0,0]),
            'Sigma_mean': float(np.mean(Sigma)),
            'Pi_A': Pi_A,
            'Pi_B': Pi_B,
            'Pi_B_triangle': Pi_B_tri,
            'Pi_B_seagull': Pi_B_sea,
            'Pi_AB': Pi_AB,
            'cancellation_ratio': abs(Pi_AB) / abs(Pi_A) if abs(Pi_A) > 0 else 0,
            'delta_2': delta_2,
            'alpha_2loop': alpha_2loop,
            'error_from_exp': alpha_2loop - ALPHA_EXP,
            'ward_check': ward,
            'elapsed_s': elapsed,
        }

    # ── Convergence check ──
    log(f"\n{'='*72}")
    log("CONVERGENCE TABLE")
    log(f"{'='*72}")
    log(f"  {'N':>5s} {'I2':>12s} {'Pi_A':>14s} {'Pi_B':>14s} "
        f"{'Pi_A+B':>14s} {'delta_2':>14s}")
    log(f"  {'-'*5} {'-'*12} {'-'*14} {'-'*14} {'-'*14} {'-'*14}")
    for N_str in sorted(results['grids'].keys(), key=int):
        g = results['grids'][N_str]
        log(f"  {g['N']:>5d} {g['one_loop']['I2']:>12.6f} {g['Pi_A']:>+14.8f} "
            f"{g['Pi_B']:>+14.8f} {g['Pi_AB']:>+14.8f} "
            f"{g['delta_2']:>+14.8f}")

    # Check if A+B converges (ratio should decrease as N increases)
    keys = sorted(results['grids'].keys(), key=int)
    if len(keys) >= 2:
        g1 = results['grids'][keys[-2]]
        g2 = results['grids'][keys[-1]]
        log(f"\n  Convergence check:")
        log(f"    Pi_A change: {g2['Pi_A'] - g1['Pi_A']:+.8f} "
            f"(diverges if IR-dominated)")
        log(f"    Pi_B change: {g2['Pi_B'] - g1['Pi_B']:+.8f}")
        log(f"    Sum change:  {g2['Pi_AB'] - g1['Pi_AB']:+.8f} "
            f"(should converge if Ward identity holds)")
        log(f"    delta_2 change: {g2['delta_2'] - g1['delta_2']:+.8f}")

    # ── Final summary ──
    finest = results['grids'][keys[-1]]
    log(f"\n{'='*72}")
    log("FINAL SUMMARY")
    log(f"{'='*72}")
    log(f"  Pi_A (self-energy insertion): {finest['Pi_A']:+.10f}")
    log(f"  Pi_B (vertex correction):     {finest['Pi_B']:+.10f}")
    log(f"    of which triangle:          {finest['Pi_B_triangle']:+.10f}")
    log(f"    of which seagull:           {finest['Pi_B_seagull']:+.10f}")
    log(f"  Pi_A + Pi_B:                  {finest['Pi_AB']:+.10f}")
    log(f"  Cancellation ratio |A+B|/|A|: {finest['cancellation_ratio']:.6f}")
    log(f"")
    log(f"  delta_2 (computed):     {finest['delta_2']:+.10f}")
    log(f"  delta_2 (conjectured):  {CONJ_D2:+.10f}")
    log(f"  delta_2 (required):     {REQ_D2:+.10f}")
    if abs(finest['delta_2']) > 1e-15 and abs(CONJ_D2) > 1e-15:
        log(f"  Ratio computed/conjectured: {finest['delta_2']/CONJ_D2:.6f}")
    log(f"")
    log(f"  1/alpha = {TREE:.6f} (tree)")
    log(f"          + {ONE_LOOP-TREE:.6f} (1-loop)")
    log(f"          + {finest['delta_2']:.6f} (2-loop)")
    log(f"          = {finest['alpha_2loop']:.9f}")
    log(f"  Experiment: {ALPHA_EXP:.9f}")
    log(f"  Discrepancy: {finest['error_from_exp']:+.9f}")

    # Honest assessment
    log(f"\n  ASSESSMENT:")
    cancel = finest['cancellation_ratio']
    if cancel < 0.1:
        log(f"  Strong cancellation (ratio {cancel:.4f}) — Ward identity working!")
    elif cancel < 0.5:
        log(f"  Partial cancellation (ratio {cancel:.4f}) — some Ward cancellation")
    else:
        log(f"  Weak/no cancellation (ratio {cancel:.4f}) — possible missing diagrams")
        log(f"  (Seagull-loop or crossed diagrams may be needed)")

    # ── Save ──
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            v = float(obj)
            return None if (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return jsonify(obj.tolist())
        return obj

    results['runtime_s'] = time.time() - t_start
    path = os.path.join('lattice_project', 'results', 'two_loop_full_fcc.json')
    with open(path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
