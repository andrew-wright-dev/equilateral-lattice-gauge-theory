# Equilateral Lattice Gauge Theory

Code and data for: **Properties of compact U(1) gauge theory on the equilateral close-packed lattice**

We study compact U(1) lattice gauge theory on the face-centred cubic (FCC) lattice, motivated by the observation that this geometry — unique among standard three-dimensional Bravais lattices in having all nearest-neighbour triangles equilateral — produces physical properties distinct from the same theory on hypercubic lattices. From a geometric axiom for the bare coupling, g² = π²/108, we obtain a tree-level fine structure constant 1/α₀ = 432/π = 137.51 (0.35%), a one-loop correction yielding 1/α = 861/(2π) = 137.032 (26 ppm), a dark energy density prediction within a factor of ~1.2 of the Planck 2018 value across 123 orders of magnitude, and testable predictions distinguishing FCC from cubic lattice gauge theory at matched coupling. All code, data, and failed approaches are documented.

## Repository structure

```
scripts/    All Python computation scripts
results/    All JSON output files
docs/       Paper draft (Markdown)
```

## Key scripts

| Script | Description |
|--------|-------------|
| `lattice_builder.py` | FCC lattice construction with periodic boundaries and sparse Laplacian |
| `lattice_qed_mc.py` | Pure gauge U(1) Monte Carlo with quenched matter field |
| `fcc_vs_cubic_observables.py` | FCC vs cubic: plaquette, Polyakov loop, correlator at matched coupling |
| `dark_energy_log_scaling.py` | Log-determinant finite-size scaling on FCC (Q1–Q4) |
| `cubic_log_scaling.py` | Same scaling computation on simple cubic (universality test) |
| `alpha_renormalisation.py` | Fine structure constant: tree-level and one-loop on FCC Brillouin zone |
| `alpha_coincidence_extended.py` | Look-elsewhere analysis (25M combinations) |
| `oh_gauge_group.py` | O_h representation decomposition and dimension structure |
| `oh_casimir_masses.py` | Casimir invariant mass ratio analysis with look-elsewhere test |
| `ward_identity_check.py` | Ward identity verification |
| `coleman_weinberg_derivation.py` | Coleman-Weinberg effective potential on FCC |
| `monopole_action.py` | Monopole action and confinement |

## Key results

| File | Content |
|------|---------|
| `fcc_vs_cubic_observables.json` | MC comparison: plaquette at 143 sigma, Polyakov loop at 24 sigma, C(r) at 3-4 sigma |
| `dark_energy_log_scaling.json` | FCC log-det scaling: p = 2.02 +/- 0.04 |
| `cubic_log_scaling.json` | Cubic log-det scaling: p = 1.90 +/- 0.06 (universal p ~ 2) |
| `alpha_renormalisation.json` | 1/alpha = 137.032 via one-loop vacuum polarisation |
| `oh_gauge_group.json` | O_h decomposition: 12 = 1+2+3+3+3, dimension structure 8+3+1 |
| `oh_casimir_masses.json` | Mass ratio coincidence: p = 0.59 (not significant) |

## Requirements

- Python 3.10+
- NumPy, SciPy
- Optional: Numba (for faster Monte Carlo)

## Author

Andrew Wright — Independent Researcher, London, United Kingdom

Computational collaborator: Claude (Anthropic)
