# Equilateral Lattice Gauge Theory

Code, data, and papers for: **Properties of compact U(1) gauge theory on the FCC lattice**

A six-paper programme deriving Standard Model parameters and gravitational properties from a single geometric axiom: compact U(1) lattice gauge theory on the face-centred cubic (FCC) lattice with bare coupling g² = π²/108.

## Papers

All papers are in the `docs/` directory (PDF and LaTeX source).

| Paper | Title | Key result | Zenodo DOI |
|-------|-------|------------|------------|
| I | Properties of compact U(1) gauge theory on the equilateral close-packed lattice | α = 1/137.036 (26 ppm) | 10.5281/zenodo.19441006 |
| II | Mass spectrum, uniqueness, and experimental bounds | m_e = 0.508 MeV (0.6%) | 10.5281/zenodo.19469280 |
| III | Speed of light isotropy and Lorentz violation bounds | v = c exact, anisotropy < 10⁻⁵² | — |
| IV | Generation masses, mixing angles, and coupling constants | μ/e = 206.768 (18 ppm), PMNS < 0.2σ | — |
| V | Regge gravity, the conformal factor, and the gravitational hierarchy | Conformal factor resolved, hierarchy 20% | — |
| VI | Dark energy, the Hubble constant, and the programme summary | Ω_Λ = 0.682 (0.39%) | — |

Errata for Papers I and II are also in `docs/`.

## Repository structure

```
docs/       Papers I-VI (PDF + LaTeX), errata
scripts/    All Python computation scripts
results/    All JSON output files
logs/       Computation run logs
```

## Derived quantities (7 from g² = π²/108)

| Quantity | Formula | Match |
|----------|---------|-------|
| Fine structure constant α | One-loop BZ integral | 26 ppm |
| Electron mass m_e | Polyakov monopole-instanton | 0.6% |
| Muon/electron ratio μ/e | 1/q − 24, Eisenstein nome | 18 ppm |
| Cabibbo angle sin θ_C | √(π√3/S₀) via GST relation | 0.69% |
| PMNS mixing (3 angles) | A₄ subgroup + Peter-Weyl | < 0.2σ |
| Dark energy Ω_Λ | 8πE_vac/(3·det_ratio) | 0.39% |
| Gravitational hierarchy | exp(−S₀)/α | 20% |

## Requirements

- Python 3.10+
- NumPy, SciPy
- Optional: Numba (for faster Monte Carlo)

## Author

Andrew Wright, Independent Researcher, London, United Kingdom
ORCID: [0009-0004-2414-4647](https://orcid.org/0009-0004-2414-4647)
Contact: andrew-wright90@outlook.com

## License

Papers: CC-BY 4.0. Code: MIT.

## Acknowledgements

Computational work was performed using Claude (Anthropic) as an AI collaborator for numerical computation, code development, and critical review. The author (A.W.) is the sole intellectual author; Claude served as a computational tool.
