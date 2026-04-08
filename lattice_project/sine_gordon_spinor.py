#!/usr/bin/env python3
"""
SINE-GORDON SPINOR ON FCC
===========================
2-component complex spinor field with sine-Gordon dynamics on FCC lattice.
Tests whether spin-1/2 excitations propagate differently from scalar kinks.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, time, os
from datetime import datetime

DT = 0.005
COUPLING = 1.0
DAMPING = 5e-6
TOTAL_STEPS = 65536
FFT_N = 16384
N_WORKERS = 14

_L_d = None; _L_i = None; _L_p = None; _L_s = None; _pos = None; _nn = None


def _init(Ld, Li, Lp, Ls, pos, nn):
    global _L_d, _L_i, _L_p, _L_s, _pos, _nn
    _L_d = Ld; _L_i = Li; _L_p = Lp; _L_s = Ls; _pos = pos; _nn = nn


def _get_L():
    return csr_matrix((_L_d, _L_i, _L_p), shape=_L_s)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def build_fcc(N):
    a = 1.0
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    nn = len(pos); box = N * a
    tree = cKDTree(pos, boxsize=box)
    nd = a / np.sqrt(2)
    anb = tree.query_ball_point(pos, nd * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]:
            L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box


# ── Spinor kink propagation ──────────────────────────────────────────────

def run_spinor_kink(params):
    """Evolve 2-component complex spinor kink on FCC."""
    delta_x = params['delta_x']
    direction = np.array(params['direction'], dtype=float)
    direction /= np.linalg.norm(direction)
    label = params['label']
    width = 3.0

    L = _get_L(); pos = _pos; Nn = _nn
    box = np.max(pos[:, 0]) + 0.5
    x0 = box * 0.3
    proj = pos @ direction
    dt2 = DT * DT

    # Spinor: psi = (psi1, psi2), each complex = (re, im)
    # Initial kink in psi1_re, everything else zero
    p1r = 4.0 * np.arctan(np.exp((proj - x0) / width))
    p1i = np.zeros(Nn)
    p2r = np.zeros(Nn)
    p2i = np.zeros(Nn)

    # Boost by shifting u_prev
    proj_s = proj - delta_x
    p1r_p = 4.0 * np.arctan(np.exp((proj_s - x0) / width))
    p1i_p = np.zeros(Nn)
    p2r_p = np.zeros(Nn)
    p2i_p = np.zeros(Nn)

    t0 = time.time()
    com_history = []
    energy_transfer = []  # track |psi2|^2 / |psi|^2

    for step in range(TOTAL_STEPS):
        # |psi|^2 = |psi1|^2 + |psi2|^2
        psi1_sq = p1r * p1r + p1i * p1i
        psi2_sq = p2r * p2r + p2i * p2i
        psi_mag = np.sqrt(psi1_sq + psi2_sq + 1e-30)

        # sine-Gordon nonlinearity: -sin(|psi|) * psi_a / |psi|
        sin_factor = -np.sin(psi_mag) / psi_mag

        # Laplacian of each real component
        Lp1r = L.dot(p1r); Lp1i = L.dot(p1i)
        Lp2r = L.dot(p2r); Lp2i = L.dot(p2i)

        # Acceleration for each component
        a1r = COUPLING * Lp1r + sin_factor * p1r
        a1i = COUPLING * Lp1i + sin_factor * p1i
        a2r = COUPLING * Lp2r + sin_factor * p2r
        a2i = COUPLING * Lp2i + sin_factor * p2i

        # Verlet step
        p1r_n = 2 * p1r - p1r_p + dt2 * a1r - DAMPING * (p1r - p1r_p)
        p1i_n = 2 * p1i - p1i_p + dt2 * a1i - DAMPING * (p1i - p1i_p)
        p2r_n = 2 * p2r - p2r_p + dt2 * a2r - DAMPING * (p2r - p2r_p)
        p2i_n = 2 * p2i - p2i_p + dt2 * a2i - DAMPING * (p2i - p2i_p)

        p1r_p = p1r; p1i_p = p1i; p2r_p = p2r; p2i_p = p2i
        p1r = p1r_n; p1i = p1i_n; p2r = p2r_n; p2i = p2i_n

        if step > 0 and step % 5000 == 0:
            mx = max(np.max(np.abs(p1r)), np.max(np.abs(p1i)),
                     np.max(np.abs(p2r)), np.max(np.abs(p2i)))
            if np.isnan(mx) or mx > 100:
                return {'status': 'unstable', 'label': label, 'step': step,
                        'time_seconds': round(time.time() - t0, 1)}

        if step % 2000 == 0:
            # Track kink position (where psi1_re crosses pi)
            du = np.abs(p1r - np.pi)
            kink_idx = np.argmin(du)
            kink_pos = float(proj[kink_idx])

            # Energy in psi2 vs total
            E_psi1 = float(np.sum(psi1_sq))
            E_psi2 = float(np.sum(psi2_sq))
            E_total = E_psi1 + E_psi2
            frac_psi2 = E_psi2 / E_total if E_total > 1e-15 else 0

            com_history.append({'step': step, 'kink_pos': kink_pos})
            if step % 10000 == 0:
                energy_transfer.append({
                    'step': step,
                    'E_psi1': E_psi1, 'E_psi2': E_psi2,
                    'frac_psi2': float(frac_psi2),
                })

    elapsed = time.time() - t0

    # Kink speed
    if len(com_history) >= 4:
        n = len(com_history)
        p1_pos = com_history[n // 4]['kink_pos']
        s1 = com_history[n // 4]['step']
        p2_pos = com_history[3 * n // 4]['kink_pos']
        s2 = com_history[3 * n // 4]['step']
        dp = p2_pos - p1_pos
        dp -= box * round(dp / box)
        speed = abs(dp) / ((s2 - s1) * DT) if s2 > s1 else 0
    else:
        speed = 0

    total_disp = com_history[-1]['kink_pos'] - com_history[1]['kink_pos'] if len(com_history) > 1 else 0
    total_disp -= box * round(total_disp / box)

    # Final spin precession
    final_frac = energy_transfer[-1]['frac_psi2'] if energy_transfer else 0

    return {
        'status': 'ok', 'label': label, 'delta_x': delta_x,
        'direction': params['direction'],
        'speed': float(speed), 'total_disp': float(abs(total_disp)),
        'final_psi2_fraction': float(final_frac),
        'energy_transfer': energy_transfer,
        'time_seconds': round(elapsed, 1),
    }


# ── Spinor dispersion ────────────────────────────────────────────────────

def run_spinor_dispersion(params):
    """Measure spinor dispersion relation."""
    k = params['k']
    direction = np.array(params['direction'], dtype=float)
    direction /= np.linalg.norm(direction)
    amp = 0.3

    L = _get_L(); pos = _pos; Nn = _nn
    proj = pos @ direction
    dt2 = DT * DT

    # Plane wave in psi1_re
    p1r = amp * np.sin(k * proj)
    p1i = np.zeros(Nn)
    p2r = np.zeros(Nn)
    p2i = amp * np.cos(k * proj)  # orthogonal component
    p1r_p = p1r.copy(); p1i_p = p1i.copy()
    p2r_p = p2r.copy(); p2i_p = p2i.copy()

    ci = Nn // 2
    transient = TOTAL_STEPS - FFT_N
    ts = np.zeros(FFT_N); rec = 0

    for step in range(TOTAL_STEPS):
        psi1_sq = p1r * p1r + p1i * p1i
        psi2_sq = p2r * p2r + p2i * p2i
        psi_mag = np.sqrt(psi1_sq + psi2_sq + 1e-30)
        sin_f = -np.sin(psi_mag) / psi_mag

        Lp1r = L.dot(p1r); Lp1i = L.dot(p1i)
        Lp2r = L.dot(p2r); Lp2i = L.dot(p2i)

        p1r_n = 2 * p1r - p1r_p + dt2 * (COUPLING * Lp1r + sin_f * p1r) - DAMPING * (p1r - p1r_p)
        p1i_n = 2 * p1i - p1i_p + dt2 * (COUPLING * Lp1i + sin_f * p1i) - DAMPING * (p1i - p1i_p)
        p2r_n = 2 * p2r - p2r_p + dt2 * (COUPLING * Lp2r + sin_f * p2r) - DAMPING * (p2r - p2r_p)
        p2i_n = 2 * p2i - p2i_p + dt2 * (COUPLING * Lp2i + sin_f * p2i) - DAMPING * (p2i - p2i_p)

        p1r_p = p1r; p1i_p = p1i; p2r_p = p2r; p2i_p = p2i
        p1r = p1r_n; p1i = p1i_n; p2r = p2r_n; p2i = p2i_n

        if step >= transient:
            ts[rec] = p1r[ci]; rec += 1

        if step > 0 and step % 10000 == 0:
            mx = max(np.max(np.abs(p1r)), np.max(np.abs(p2r)))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': params['label'], 'k': k}

    spec = np.abs(np.fft.rfft(ts * np.hanning(FFT_N))) / FFT_N
    freqs = np.fft.rfftfreq(FFT_N, d=DT)
    peak_idx = np.argmax(spec[1:]) + 1
    return {'status': 'ok', 'label': params['label'], 'k': float(k),
            'omega': float(freqs[peak_idx])}


# ── Scalar sine-Gordon kink (for comparison) ─────────────────────────────

def run_scalar_kink(params):
    """Scalar sine-Gordon kink for speed comparison."""
    delta_x = params['delta_x']
    direction = np.array(params['direction'], dtype=float)
    direction /= np.linalg.norm(direction)
    label = params['label']
    width = 3.0

    L = _get_L(); pos = _pos; Nn = _nn
    box = np.max(pos[:, 0]) + 0.5
    x0 = box * 0.3
    proj = pos @ direction
    dt2 = DT * DT

    u = 4.0 * np.arctan(np.exp((proj - x0) / width))
    proj_s = proj - delta_x
    u_prev = 4.0 * np.arctan(np.exp((proj_s - x0) / width))

    t0 = time.time()
    com_h = []

    for step in range(TOTAL_STEPS):
        lap = L.dot(u)
        acc = COUPLING * lap - np.sin(u)
        u_next = 2 * u - u_prev + dt2 * acc - DAMPING * (u - u_prev)
        u_prev = u; u = u_next

        if step > 0 and step % 5000 == 0:
            if np.isnan(np.max(np.abs(u))) or np.max(np.abs(u)) > 100:
                return {'status': 'unstable', 'label': label, 'step': step}

        if step % 2000 == 0:
            du = np.abs(u - np.pi)
            com_h.append({'step': step, 'kink_pos': float(proj[np.argmin(du)])})

    if len(com_h) >= 4:
        n = len(com_h)
        dp = com_h[3 * n // 4]['kink_pos'] - com_h[n // 4]['kink_pos']
        dp -= box * round(dp / box)
        speed = abs(dp) / ((com_h[3 * n // 4]['step'] - com_h[n // 4]['step']) * DT)
    else:
        speed = 0

    return {'status': 'ok', 'label': label, 'speed': float(speed),
            'direction': params['direction'],
            'time_seconds': round(time.time() - t0, 1)}


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    log("=" * 65)
    log("SINE-GORDON SPINOR ON FCC")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    log("Building FCC N=20...")
    L, pos, nn, box = build_fcc(20)
    log(f"  {nn} nodes, nnz={L.nnz}")

    delta_x = 0.01

    # ── 1. Spinor kink propagation ──
    log("\n--- SPINOR KINK PROPAGATION ---")

    # Three directions + scalar comparison
    items = [
        {'delta_x': delta_x, 'direction': [1, 0, 0], 'label': 'spinor_[100]'},
        {'delta_x': delta_x, 'direction': [1, 1, 0], 'label': 'spinor_[110]'},
        {'delta_x': delta_x, 'direction': [1, 1, 1], 'label': 'spinor_[111]'},
    ]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    spinor_kink_results = []
    for r in pool.imap_unordered(run_spinor_kink, items):
        if r['status'] == 'ok':
            log(f"  {r['label']}: v={r['speed']:.5f}, disp={r['total_disp']:.2f}, "
                f"psi2_frac={r['final_psi2_fraction']:.4f}")
        else:
            log(f"  {r['label']}: UNSTABLE step {r.get('step')}")
        spinor_kink_results.append(r)
    pool.close(); pool.join()

    # Scalar comparison
    log("\n  Scalar sine-Gordon comparison:")
    scalar_items = [
        {'delta_x': delta_x, 'direction': [1, 0, 0], 'label': 'scalar_[100]'},
        {'delta_x': delta_x, 'direction': [1, 1, 0], 'label': 'scalar_[110]'},
        {'delta_x': delta_x, 'direction': [1, 1, 1], 'label': 'scalar_[111]'},
    ]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    scalar_kink_results = []
    for r in pool.imap_unordered(run_scalar_kink, scalar_items):
        if r['status'] == 'ok':
            log(f"  {r['label']}: v={r['speed']:.5f}")
        else:
            log(f"  {r['label']}: UNSTABLE")
        scalar_kink_results.append(r)
    pool.close(); pool.join()

    # ── 2. Spinor dispersion relation ──
    log("\n--- SPINOR DISPERSION RELATION ---")
    k_vals = [2 * np.pi * n / 20.0 for n in range(1, 8)]
    disp_items = [{'k': k, 'direction': [1, 0, 0],
                   'label': f'spinor_disp_k={k:.2f}'} for k in k_vals]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    disp_results = []
    for r in pool.imap_unordered(run_spinor_dispersion, disp_items):
        if r['status'] == 'ok':
            log(f"  k={r['k']:.3f}: omega={r['omega']:.4f}")
        disp_results.append(r)
    pool.close(); pool.join()

    # Fit spinor mass
    ok_disp = sorted([(r['k'], r['omega']) for r in disp_results if r['status'] == 'ok'])
    spinor_mass = 0.0
    if len(ok_disp) >= 3:
        ka = np.array([d[0] for d in ok_disp])
        wa = np.array([d[1] for d in ok_disp])
        c = polyfit(ka ** 2, wa ** 2, 1)
        spinor_mass = float(np.sqrt(abs(c[0])))
        log(f"\n  Spinor mass: m = {spinor_mass:.4f}")

    # ── Summary ──
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")

    log("\nKINK SPEEDS (delta_x=0.01):")
    log(f"  {'Type':>10} {'[100]':>8} {'[110]':>8} {'[111]':>8}")
    log(f"  {'-'*38}")

    for field_type, results in [("Spinor", spinor_kink_results),
                                 ("Scalar", scalar_kink_results)]:
        speeds = {}
        for r in results:
            if r['status'] == 'ok':
                d = str(r.get('direction', []))
                speeds[d] = r['speed']
        s100 = speeds.get('[1, 0, 0]', speeds.get('[1.0, 0.0, 0.0]', 0))
        s110 = speeds.get('[1, 1, 0]', speeds.get('[1.0, 1.0, 0.0]', 0))
        s111 = speeds.get('[1, 1, 1]', speeds.get('[1.0, 1.0, 1.0]', 0))
        log(f"  {field_type:>10} {s100:>8.5f} {s110:>8.5f} {s111:>8.5f}")

    log(f"\nSPIN PRECESSION (energy transfer psi1 -> psi2):")
    for r in spinor_kink_results:
        if r['status'] == 'ok':
            log(f"  {r['label']}: final psi2 fraction = {r['final_psi2_fraction']:.4f}")
            if r['energy_transfer']:
                first = r['energy_transfer'][0]['frac_psi2']
                last = r['energy_transfer'][-1]['frac_psi2']
                log(f"    psi2 fraction: {first:.4f} -> {last:.4f}")

    log(f"\nEFFECTIVE MASSES:")
    log(f"  Spinor (SG): m = {spinor_mass:.4f}")
    log(f"  Scalar (SG): m ~ 0.092 (from batch 2 tests)")
    if spinor_mass > 0:
        log(f"  Ratio scalar/spinor = {0.092 / spinor_mass:.4f}")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'sine_gordon_spinor'},
        'spinor_kinks': [{k: v for k, v in r.items() if k != 'energy_transfer'}
                         for r in spinor_kink_results],
        'scalar_kinks': scalar_kink_results,
        'spinor_dispersion': ok_disp,
        'spinor_mass': spinor_mass,
        'spin_precession': [{
            'label': r['label'],
            'final_psi2_frac': r.get('final_psi2_fraction', 0),
            'energy_transfer': r.get('energy_transfer', []),
        } for r in spinor_kink_results if r['status'] == 'ok'],
    }

    with open('results/sine_gordon_spinor.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    log("Saved to results/sine_gordon_spinor.json")


if __name__ == '__main__':
    main()
