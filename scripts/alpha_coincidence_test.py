#!/usr/bin/env python3
"""Alpha coincidence test: probability that SOME chain of simple operations
on SOME geometric FCC starting number yields 1/alpha ~ 137.036."""

import numpy as np
import json
import time

TARGET = 137.035999084  # CODATA 1/alpha

WINDOWS = {
    '26 ppm': (137.032, 137.040),
    '0.1%':   (137.0,   137.2),
    '1%':     (135.7,   138.4),
}

# ═══════════════════════════════════════════════════════════════
# STEP 1: Pool of geometric starting numbers from FCC constants
# ═══════════════════════════════════════════════════════════════

blocks = [
    ('z',    12),                # coordination number
    ('Np',   4),                 # particles per unit cell
    ('P',    8),                 # plaquette action
    ('Oh',   48),                # |O_h| group order
    ('th',   np.pi / 3),        # bond angle theta
    ('d',    3),                 # dimensions
    ('sub',  4),                 # sublattice count
    ('plaq', 24),                # plaquettes per node
    ('nn',   1 / np.sqrt(2)),   # nearest-neighbour distance
]

bnames = [b[0] for b in blocks]
bvals  = [b[1] for b in blocks]
NB = len(blocks)

raw = {}

# (a) Each constant, its square, its sqrt
for n, v in blocks:
    raw[n] = v
    raw[f'{n}^2'] = v ** 2
    raw[f'sqrt({n})'] = np.sqrt(v)

# (b) Products of distinct unordered pairs
for i in range(NB):
    for j in range(i + 1, NB):
        raw[f'{bnames[i]}*{bnames[j]}'] = bvals[i] * bvals[j]

# (c) Ratios of distinct ordered pairs
for i in range(NB):
    for j in range(NB):
        if i != j:
            raw[f'{bnames[i]}/{bnames[j]}'] = bvals[i] / bvals[j]

# (d) Divide every entry above by pi, 2pi, 4pi
base = dict(raw)
for name, v in base.items():
    raw[f'({name})/pi']  = v / np.pi
    raw[f'({name})/2pi'] = v / (2 * np.pi)
    raw[f'({name})/4pi'] = v / (4 * np.pi)

# Deduplicate (11 sig figs via string key)
seen_keys = set()
pool = {}
for name, v in raw.items():
    k = f'{v:.10e}'
    if k not in seen_keys:
        seen_keys.add(k)
        pool[name] = v

snames = list(pool.keys())
svals  = np.array(list(pool.values()))
NS = len(snames)

# ═══════════════════════════════════════════════════════════════
# STEP 2: Operation pool
# ═══════════════════════════════════════════════════════════════

ops = []
for n in range(2, 13):
    ops.append((f'*{n}',  lambda x, n=n: x * n))
for n in range(2, 13):
    ops.append((f'/{n}',  lambda x, n=n: x / n))
for n in range(1, 13):
    ops.append((f'+{n}',  lambda x, n=n: x + n))
for n in range(1, 13):
    ops.append((f'-{n}',  lambda x, n=n: x - n))
ops.append(('/pi',  lambda x: x / np.pi))
ops.append(('/2pi', lambda x: x / (2 * np.pi)))
ops.append(('/4pi', lambda x: x / (4 * np.pi)))
ops.append(('*pi',  lambda x: x * np.pi))
ops.append(('sqrt', lambda x: np.sqrt(x)))

NO = len(ops)
on = [o[0] for o in ops]
of = [o[1] for o in ops]

NC1 = NO
NC2 = NO ** 2
NC3 = NO ** 3
NC  = NC1 + NC2 + NC3
NT  = NS * NC

# ═══════════════════════════════════════════════════════════════
# STEP 3: Apply every chain to every starting number
# ═══════════════════════════════════════════════════════════════

hits_26 = []  # detailed 26-ppm hits
cts = {w: 0 for w in WINDOWS}

lo26, hi26 = WINDOWS['26 ppm']
lo01, hi01 = WINDOWS['0.1%']
lo1,  hi1  = WINDOWS['1%']

t0 = time.time()

with np.errstate(invalid='ignore', over='ignore'):

    # --- Length-1 chains ---
    for i in range(NO):
        r = of[i](svals)
        m26 = (r >= lo26) & (r <= hi26)
        cts['26 ppm'] += int(m26.sum())
        cts['0.1%']   += int(((r >= lo01) & (r <= hi01)).sum())
        cts['1%']     += int(((r >= lo1)  & (r <= hi1)).sum())
        if m26.any():
            for idx in np.where(m26)[0]:
                hits_26.append((snames[idx], float(svals[idx]),
                                [on[i]], float(r[idx])))

    # --- Length-2 chains ---
    for i in range(NO):
        r1 = of[i](svals)
        for j in range(NO):
            r = of[j](r1)
            m26 = (r >= lo26) & (r <= hi26)
            cts['26 ppm'] += int(m26.sum())
            cts['0.1%']   += int(((r >= lo01) & (r <= hi01)).sum())
            cts['1%']     += int(((r >= lo1)  & (r <= hi1)).sum())
            if m26.any():
                for idx in np.where(m26)[0]:
                    hits_26.append((snames[idx], float(svals[idx]),
                                    [on[i], on[j]], float(r[idx])))

    # --- Length-3 chains ---
    for i in range(NO):
        r1 = of[i](svals)
        for j in range(NO):
            r2 = of[j](r1)
            for k in range(NO):
                r3 = of[k](r2)
                m26 = (r3 >= lo26) & (r3 <= hi26)
                cts['26 ppm'] += int(m26.sum())
                cts['0.1%']   += int(((r3 >= lo01) & (r3 <= hi01)).sum())
                cts['1%']     += int(((r3 >= lo1)  & (r3 <= hi1)).sum())
                if m26.any():
                    for idx in np.where(m26)[0]:
                        hits_26.append((snames[idx], float(svals[idx]),
                                        [on[i], on[j], on[k]], float(r3[idx])))

elapsed = time.time() - t0

# ═══════════════════════════════════════════════════════════════
# STEP 4-6: Output
# ═══════════════════════════════════════════════════════════════

print("=" * 72)
print("  ALPHA COINCIDENCE TEST")
print("=" * 72)

print(f"\n  Starting numbers:    {NS}")
print(f"  Operations per step: {NO}")
print(f"  Total chains:        {NC:,}  (L1={NC1}, L2={NC2:,}, L3={NC3:,})")
print(f"  Total combinations:  {NT:,}")
print(f"  Scan time:           {elapsed:.1f}s")

# ── Summary table ──
print(f"\n  {'Window':<10} {'Hits':>10} {'p = hits/total':>16} {'Window width':>14}")
print(f"  {'-'*10} {'-'*10} {'-'*16} {'-'*14}")
for w in WINDOWS:
    lo, hi = WINDOWS[w]
    p = cts[w] / NT
    width_ppm = (hi - lo) / TARGET * 1e6
    print(f"  {w:<10} {cts[w]:>10,} {p:>16.8f} {width_ppm:>11.0f} ppm")

# ── 26 ppm hit details ──
print(f"\n{'-' * 72}")
print(f"  HITS WITHIN 26 PPM OF 1/alpha = {TARGET}")
print(f"{'-' * 72}")

if hits_26:
    # Sort by closeness to target
    hits_26.sort(key=lambda x: abs(x[3] - TARGET))
    print(f"  Total: {len(hits_26)} hits\n")
    print(f"  {'Starting number':<32} {'Val':>10} {'Chain':<24} {'Result':>12} {'ppm':>8}")
    print(f"  {'-'*32} {'-'*10} {'-'*24} {'-'*12} {'-'*8}")
    for sn, sv, ch, res in hits_26[:50]:  # top 50
        ppm = (res - TARGET) / TARGET * 1e6
        cs = ' -> '.join(ch)
        print(f"  {sn:<32} {sv:>10.5f} {cs:<24} {res:>12.6f} {ppm:>+8.1f}")
    if len(hits_26) > 50:
        print(f"  ... ({len(hits_26) - 50} more hits not shown)")
else:
    print("  No hits within 26 ppm window.")

# ── Conclusion ──
p26 = cts['26 ppm'] / NT
print(f"\n{'=' * 72}")
print(f"  CONCLUSION")
print(f"{'=' * 72}")
print(f"\n  p(26 ppm) = {cts['26 ppm']} / {NT:,} = {p26:.8f}")

if p26 < 0.01:
    verdict = "STATISTICALLY SURPRISING (p < 0.01)"
    detail = ("Fewer than 1% of random (starting_number, chain) pairs land\n"
              "  within 26 ppm of 1/alpha. The coincidence is non-trivial.")
elif p26 < 0.05:
    verdict = "MARGINALLY SURPRISING (0.01 < p < 0.05)"
    detail = ("Between 1-5% of random chains hit 26 ppm. Mildly suggestive\n"
              "  but not conclusive.")
else:
    verdict = "NOT STATISTICALLY SURPRISING (p > 0.05)"
    detail = ("More than 5% of random chains hit 26 ppm. The alpha match\n"
              "  is easily explained by the look-elsewhere effect.")

print(f"\n  {verdict}")
print(f"  {detail}")

# ── Save JSON ──
results = {
    'test': 'alpha_coincidence',
    'target': TARGET,
    'starting_numbers': NS,
    'operations_per_step': NO,
    'total_chains': NC,
    'total_combinations': NT,
    'elapsed_seconds': round(elapsed, 1),
    'windows': {},
    'hits_26ppm': [],
    'verdict': verdict,
}

for w in WINDOWS:
    lo, hi = WINDOWS[w]
    results['windows'][w] = {
        'bounds': [lo, hi],
        'hits': cts[w],
        'probability': round(cts[w] / NT, 10),
        'width_ppm': round((hi - lo) / TARGET * 1e6, 1),
    }

for sn, sv, ch, res in hits_26:
    ppm = (res - TARGET) / TARGET * 1e6
    results['hits_26ppm'].append({
        'start': sn,
        'start_value': round(sv, 6),
        'chain': ch,
        'result': round(res, 8),
        'error_ppm': round(ppm, 2),
    })

with open('lattice_project/results/alpha_coincidence.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n  Saved: lattice_project/results/alpha_coincidence.json")
