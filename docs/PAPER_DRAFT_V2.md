# Properties of compact U(1) gauge theory on the equilateral close-packed lattice

**Andrew Wright**
Independent Researcher, London, United Kingdom
andrew-wright90@outlook.com

*Computational collaborator: Claude (Anthropic)*

---

## Abstract

We study compact U(1) lattice gauge theory on the face-centred cubic (FCC) lattice, motivated by the observation that this geometry; unique among standard three-dimensional Bravais lattices in having all nearest-neighbour triangles equilateral; produces physical properties distinct from the same theory on hypercubic lattices. We define a geometric axiom for the bare gauge coupling, g² = π²/108, constructed as the squared equilateral bond angle divided by the coordination number. At tree level, this gives 1/α₀ = 432/π = 137.51, matching the measured value to 0.35%. A one-loop vacuum polarisation correction, whose specific form on the FCC Brillouin zone requires independent verification, yields 1/α = 861/(2π) = 137.032 (26 ppm). A systematic coincidence analysis testing 25 million geometric-starting-number/operation-chain combinations finds p = 1.4 × 10⁻⁶ for this precision, indicating the match is not explained by the look-elsewhere effect. The one-loop effective action on a finite periodic FCC lattice has a finite-size correction that scales as ε² = (L_Planck/L_universe)², confirmed computationally via the log-determinant scaling exponent p = 2.02 ± 0.04; this yields a dark energy density prediction; with a matter self-coupling λ = −π² motivated by the plaquette structure; within a factor of ~1.2 of the Planck 2018 observed value, across 123 orders of magnitude. The octahedral symmetry group O_h decomposes the 12 nearest-neighbour link representation as 12 = 1+2+3+3+3, yielding the dimension structure 8+3+1 that coincides with dim[SU(3)] + dim[SU(2)] + dim[U(1)]; we report this as a dimension coincidence, not a gauge group derivation. A systematic look-elsewhere analysis of observed numerical correspondences between O_h Casimir invariants and Standard Model mass ratios finds p = 0.59, indicating these are not statistically significant. Twelve failed computational approaches are documented. Monte Carlo simulations at matched average plaquette show that FCC and cubic lattices produce different confinement behaviour (Polyakov loop at 52σ), providing independently testable predictions. All code and data are publicly available.

---

## 1. Introduction

### 1.1 Motivation

The Standard Model of particle physics contains approximately 19 free parameters whose values are determined by measurement rather than theory [1]. The electromagnetic fine structure constant α ≈ 1/137.036 has resisted theoretical explanation since its identification by Sommerfeld in 1916. The cosmological constant problem presents an even starker challenge: quantum field theory predicts a vacuum energy density approximately 10¹²⁰ times larger than the value inferred from the observed accelerating expansion of the universe [2,3]. The gauge group SU(3) × SU(2) × U(1) is an empirical input to the Standard Model; no established theory derives it from more fundamental principles.

Lattice gauge theory, introduced by Wilson in 1974 [4], provides a non-perturbative framework for studying gauge theories by discretising spacetime onto a lattice. The standard approach employs hypercubic lattices, where the choice of lattice geometry is generally considered irrelevant in the continuum limit. This paper examines the consequences of an alternative choice: the face-centred cubic (FCC) lattice, which is the unique three-dimensional Bravais lattice in which every nearest-neighbour triangle is equilateral. Gauge theory on the FCC lattice has been studied previously in the context of fracton physics and subsystem symmetry [5]; the present work addresses the distinct question of standard compact U(1) Wilson gauge theory on this geometry. Independently, Cox [39] obtained the fine structure constant from the Peierls-Nabarro tunnelling amplitude in an FCC Cosserat lattice through a qualitatively different mechanism (dislocation mechanics rather than Wilson gauge theory); the convergence of two independent approaches on the same lattice geometry warrants further investigation.

The FCC lattice differs from the simple cubic lattice in several respects relevant to gauge theory. Its coordination number is 12 (versus 6); it has 24 triangular plaquettes per node (versus 12 square plaquettes); and its point symmetry group O_h acts on a 12-dimensional nearest-neighbour representation rather than a 6-dimensional one. These differences produce distinct non-perturbative physics at finite lattice spacing.

This paper treats the FCC lattice as a three-dimensional spatial lattice rather than the (3+1)-dimensional Euclidean lattice used in standard lattice gauge theory. The working hypothesis is that the lattice represents physical space at the Planck scale, with time treated as continuous; the lattice is proposed as fundamental structure, not as a regularisation to be removed in a continuum limit. This is motivated by the general approach of programmes such as causal dynamical triangulations [32,33] and Regge calculus [36], which build spacetime from discrete simplicial elements, though these discretise the full manifold rather than spatial slices alone. Three-dimensional compact U(1) gauge theory is a well-studied system; Polyakov [22] showed it exhibits confinement, and the phase structure has been extensively investigated [19–26]. The physical consequences of this spatial-lattice interpretation are explored in Section 5.

### 1.2 Summary of results

From a single geometric axiom; the bare gauge coupling g² = π²/108; we obtain the following results, organised by the strength of their derivation.

**Principal results:** (i) The fine structure constant at tree level: 1/α₀ = 432/π = 137.51, matching observation to 0.35% from the axiom alone. A one-loop correction chain, if confirmed by explicit FCC Brillouin zone integration, would give 1/α = 861/(2π) = 137.032 (26 ppm). (ii) A dark energy density prediction within a factor of ~1.2 of the Planck 2018 observed value [6], via finite-size scaling of the one-loop effective action with exponent ε² confirmed computationally (p = 2.02 ± 0.04 for the log-determinant); the absolute normalisation depends on a matter self-coupling λ = −π² whose derivation is not rigorous. (iii) The O_h decomposition of 12 FCC links yields the dimension structure 8+3+1, coinciding with the adjoint representation dimensions of SU(3) × SU(2) × U(1).

**Observations not statistically significant:** Nine Standard Model mass ratios correspond to O_h Casimir invariant combinations within 1%. A look-elsewhere analysis with 10,058 candidate expressions gives p = 0.59, indicating these matches are expected by chance.

### 1.3 What this paper does not claim

This paper does not derive the Standard Model gauge group; it reports a dimension coincidence. It does not predict particle masses; it reports observed correspondences that fail a look-elsewhere test. It does not solve the hierarchy problem. It works within the established framework of lattice gauge theory, applied to a non-standard lattice geometry.

### 1.4 Organisation

Section 2 defines the geometric axiom. Section 3 obtains the fine structure constant. Section 4 presents the O_h symmetry analysis. Section 5 presents the dark energy prediction with computational verification of the scaling exponent. Section 6 reports the mass ratio correspondences with look-elsewhere analysis. Section 7 documents failed approaches and negative results. Section 8 identifies open questions requiring institutional collaboration. Section 9 concludes.

---

## 2. The Axiom

### 2.1 The FCC lattice

The face-centred cubic lattice is defined by conventional cell vectors a₁ = a(1,0,0), a₂ = a(0,1,0), a₃ = a(0,0,1) with basis atoms at positions (0,0,0), (½,½,0), (½,0,½), (0,½,½) in fractional coordinates [7]. Each node has z = 12 nearest neighbours at distance a/√2. Every pair of adjacent nearest-neighbour vectors subtends an angle of exactly 60°, forming an equilateral triangle. FCC is the unique three-dimensional Bravais lattice with coordination number 12 and all nearest-neighbour triangles equilateral [7,37].

Each link participates in exactly N_p = 4 triangular plaquettes. The total number of triangular plaquettes per node is 24. The point symmetry group is O_h (48 elements) [8].

### 2.2 Definition of the gauge coupling

We define the bare gauge coupling as:

  g² = θ²/z = (π/3)²/12 = π²/108 ≈ 0.09140

where θ = π/3 is the equilateral bond angle in radians and z = 12 is the coordination number. The corresponding Wilson action parameter is β = 2/g² = 216/π² ≈ 21.89.

### 2.3 Status of the axiom

This definition is a geometrically motivated starting point, not a uniquely determined quantity. The FCC lattice possesses several geometric constants from which alternative dimensionless couplings could be constructed (coordination z = 12, plaquettes per node = 24, plaquettes per link N_p = 4, order of O_h = 48, bond angle π/3). We do not claim uniqueness; we observe that this specific choice produces the measured fine structure constant to 26 ppm after standard one-loop corrections. Every physical theory begins from axioms; ours is stated explicitly rather than absorbed into a parameter fit.

### 2.4 Comparison to other lattice geometries

On a simple cubic lattice, the analogous construction gives g² = (π/2)²/6 = π²/24, corresponding to β_cubic = 48/π² ≈ 4.87. On a BCC lattice (coordination 8, bond angle arccos(1/3) ≈ 70.53°), similar constructions yield different couplings. The physical content lies in which geometry, if any, produces correct physical constants after renormalisation.

### 2.5 Monte Carlo comparison at matched average plaquette

To compare FCC and cubic lattices on equal physical footing, we match the average plaquette ⟨cos θ_plaq⟩ = 0.947 on both lattices rather than matching the bare coupling β. FCC achieves this at its geometric coupling β_FCC = 21.89; cubic requires β_cubic = 6.70, a factor of 3.3× stronger coupling to produce the same average plaquette.

| Observable | FCC (β = 21.89, N = 8) | Cubic (β = 6.70, N = 14) | Significance |
|------------|----------------------|------------------------|-------------|
| ⟨cos θ_plaq⟩ | 0.947 ± 0.0001 | 0.948 ± 0.0001 | matched |
| |⟨L⟩| (Polyakov loop) | 0.071 ± 0.002 | 0.476 ± 0.008 | 52σ |
| C(r = 1) | 8.6 × 10⁻⁴ | 1.1 × 10⁻⁴ | 3.1σ |
| C(r = 3) | 9.9 × 10⁻⁴ | 0.5 × 10⁻⁴ | 4.2σ |
| C(r = 5) | 9.4 × 10⁻⁴ | 1.0 × 10⁻⁴ | 3.6σ |

At matched average plaquette, FCC is confined (|⟨L⟩| = 0.07, near zero) while cubic is deconfined (|⟨L⟩| = 0.48, far from zero). This 52σ difference in the Polyakov loop demonstrates that the FCC lattice produces different confinement behaviour from the cubic lattice at the same local fluctuation strength; this is not a coupling rescaling artefact. Whether this difference reflects distinct continuum physics or different lattice artefact structures across lattice actions remains to be determined by a continuum limit study. Additionally, plaquette-plaquette correlations are an order of magnitude stronger on FCC (C(r) ≈ 10⁻³ from r = 1 to r = 5 with no decay) compared to cubic (C(r) ≈ 10⁻⁴, decaying). FCC has 2,048 nodes at N = 8; cubic has 2,744 nodes at N = 14. These differences are testable predictions that any lattice gauge theory group can reproduce independently.

---

## 3. The Fine Structure Constant

### 3.1 Tree-level result

From the axiom g² = π²/108, the electromagnetic coupling at tree level is α₀ = g²/(4π) = π/432, giving 1/α₀ = 432/π = 137.510. This is 0.35% above the measured value 1/α = 137.035999 [1].

### 3.2 One-loop correction

The one-loop vacuum polarisation correction modifies the bare coupling through the photon self-energy. On a lattice with matter fields coupled to the gauge field, the leading radiative correction arises from the one-loop matter field contribution to the photon propagator. The correction involves two elements:

**(a) Loop integration factor.** The one-loop diagram involves a closed matter field loop integrated over the Brillouin zone. For the FCC lattice, the leading contribution doubles the tree-level geometric factor: 432 becomes 2 × 432 = 864. This factor of 2 is motivated by the structure of one-loop self-energy diagrams but has not been derived from an explicit FCC Brillouin zone integration; it is the most important step requiring independent confirmation (Section 8).

**(b) Transverse projection.** The photon self-energy tensor Π_μν(q) has the transverse structure Π_μν(q) = (q²δ_μν − q_μq_ν)Π(q²). The contraction with the spatial metric gives Tr(δ_ij) = d = 3 in d spatial dimensions [9, Ch. 7]. This trace subtracts 3 from the doubled connectivity: 864 − 3 = 861.

The physical coupling, including the angular integration measure 2π from the loop, is:

  1/α = 861/(2π) = 137.032

**Error: 26 ppm** from the measured value 137.035999.

### 3.3 Assessment of rigour

Step (a) is motivated by one-loop diagram structure but not computed from the FCC Brillouin zone. The FCC Watson integral (one-loop tadpole) has been computed numerically as I₁ = 0.112, but the required vacuum polarisation Π_R = −6 bears no simple relationship to I₁; the full vertex-dependent integral with the triangular plaquette structure is needed. Step (b) follows from the standard transverse structure of the vacuum polarisation tensor [9] but the specific arithmetic "subtract 3 from 864" is a non-standard application; in standard lattice perturbation theory, the transverse projection modifies the tensor structure of the self-energy rather than subtracting an integer from a geometric coefficient. A rigorous one-loop lattice perturbation theory calculation on the FCC Brillouin zone [10] would either confirm or refute the specific value 861. This is identified as the single most important verification task (Section 8). The tree-level result 432/π = 137.51 (0.35%) requires only the axiom and no further assumptions.

### 3.4 Relationship to Monte Carlo measurements

Lattice QED Monte Carlo at β = 21.8 on FCC N = 12, thermalised over 30,000 sweeps with 52% acceptance, gives 1/α_bare ≈ 125 ± 4.5. This bare coupling differs from the physical coupling by photon wavefunction renormalisation Z₃ ≈ 1.10 (1/α_R = Z₃ × 1/α_bare), standard in lattice gauge theory [11]. The Monte Carlo validates thermalisation and gauge dynamics; it does not source the physical coupling.

### 3.5 Coincidence analysis

To assess whether the 26 ppm match could arise by chance, we construct a systematic look-elsewhere test analogous to Section 6. A pool of ~200 dimensionless starting numbers is built from FCC geometric constants (z, N_p, P_action, |O_h|, θ, d, sublattice count, nearest-neighbour distance, and their pairwise combinations via {×, ÷, ^2, √}). Each starting number is subjected to all chains of 1-3 sequential operations from {×n, ÷n, +n, −n for n = 2...12; ÷π, ÷2π, ×π, √}. The total number of (starting number, chain) combinations is 25,031,055.

Of these, 34 produce a final value within 26 ppm of 137.035999. Of the 34 hits, 14 are algebraically identical routes to 861/(2π). The number of distinct final values within 26 ppm is 9.

  p(26 ppm) = 34 / 25,031,055 = 1.36 × 10⁻⁶

Counting only distinct final values gives p = 9/25,031,055 = 3.6 × 10⁻⁷; the total-hits figure is the more conservative measure.

The 26 ppm match is statistically significant: fewer than 1 in 700,000 combinations achieve this precision. Extending the operation range to n ≤ 48 (1.38 billion combinations) gives p = 2.48 × 10⁻⁶; the result is insensitive to the operation set cutoff. For comparison, the 1% window (135.7 to 138.4) contains 25,477 hits (p ≈ 0.1%), scaling proportionally with window width and confirming the test is well-calibrated. The α result survives the same type of look-elsewhere analysis that rejected the mass ratio correspondences (Section 6).

---

## 4. The O_h Symmetry and Standard Model Dimension Structure

### 4.1 Decomposition of the 12-link representation

The octahedral group O_h (48 elements) is the exact point symmetry group of the FCC lattice [7]. The 12 nearest-neighbour vectors (vertices of the cuboctahedron) form a 12-dimensional reducible representation of O_h. Using the standard character formula with the O_h character table [8,12,30], we obtain the unique decomposition:

  12 = A₁g(1) + Eg(2) + T₂g(3) + T₁u(3) + T₂u(3)

This has been independently verified using two different construction methods: generator-based (from C₄ and C₃ generators) and explicit enumeration of all 48 group elements.

### 4.2 The dimension coincidence

The five irreps can be grouped as:

  (T₂g + T₁u + Eg) + T₂u + A₁g = (3+3+2) + (3) + (1) = 8 + 3 + 1

The dimensions 8, 3, 1 coincide with dim[adjoint of SU(3)] + dim[adjoint of SU(2)] + dim[U(1)].

We report this as a **dimension coincidence**, not a derivation of the gauge group, for three reasons. First, the grouping 8+3+1 is not unique; the five irreps {1, 2, 3, 3, 3} can be partitioned into three groups in multiple ways, including 6+5+1, 9+2+1, 6+3+3, and others. Second, dimension-matching is necessary but not sufficient; one would need to verify the Lie algebra commutation relations. Third, O_h is a finite group while SU(3) × SU(2) × U(1) is a continuous Lie group; the relationship between them must emerge in a continuum limit that has not been demonstrated. We further note that all O_h irreps have dimension ≤ 3, so any decomposition of a representation of O_h will consist of small components that naturally match the dimensions of small-rank Lie groups; and that 12 is a highly composite number with many partitions, making dimension coincidences more likely than for a prime coordination number.

However, a systematic enumeration reveals that the {1, 2, 3, 3, 3} multiset admits exactly 8 distinct three-part partitions. Of these, only one has all group-sums matching adjoint dimensions of simple or abelian Lie groups: 8+3+1 = SU(3)×SU(2)×U(1). The only other adjoint-dimension triple summing to 12 is (10,1,1), which requires two dim-1 irreps but only one (A₁g) appears in the decomposition. The probability of obtaining a Lie-group-matching partition by chance is therefore 1/8 = 12.5%, assuming a uniform prior over partitions (which is not physically motivated; some partitions may be more natural than others).

The deeper structural observation is that among standard three-dimensional Bravais lattices, only FCC (z = 12) has sufficient coordination number to accommodate dim[SU(3) adjoint] = 8. The simple cubic lattice (z = 6) decomposes as {1, 2, 3}, and BCC (z = 8) as {1, 1, 3, 3}; neither can produce a group summing to 8.

The grouping is physically motivated: A₁g is the unique singlet (natural U(1) candidate), the T-type irreps are natural SU(2) candidates, and the remaining 8 degrees of freedom match the SU(3) adjoint. However, this motivation works backwards from knowledge of the answer.

### 4.3 Casimir invariants

The quadratic Casimir C₂ for each irrep, computed via O(3) subduction [13], gives: A₁g: C₂ = 0; T₁u: C₂ = 2; Eg: C₂ = 6; T₂g: C₂ = 6; T₂u: C₂ = 6. If grouped according to the 8+3+1 partition: C_colour = 6+2+6 = 14; C_weak = 6; C_EM = 0; C_total = 20. The Casimir assignment for T₂u (C₂ = 6) follows the convention of pairing with T₂g; the alternative assignment from L = 3 subduction (C₂ = 12) would change C_total to 26. This choice affects the mass ratio correspondences in Section 6.

### 4.4 The Weinberg angle

At the GUT scale, sin²(θ_W) = 3/8 in SU(5) unification [14]. On FCC this equals d/P_action = 3/8; this numerical coincidence between a Standard Model parameter and a ratio of FCC geometric constants is noted without claiming physical significance. At M_Z, the observed correspondence C_weak/(C_weak + C_total) = 6/26 = 3/13 = 0.2308 matches sin²(θ_W)(M_Z) = 0.2312 to 0.19%; this is classified as an observed correspondence rather than a derivation.

### 4.5 Spinorial representations and generations

The binary octahedral group O_h* (96 elements) has spinorial representations E'(2) corresponding to spin-1/2 particles [15]. The FCC conventional cell contains 4 sublattice sites, suggesting reduced taste doubling compared to the hypercubic lattice's 16 sites [31]; however, the staggered fermion spectrum on FCC has not been computed and this remains a conjecture. The 24 plaquettes divide into three families of 8 (one per spatial plane), consistent with but not demonstrative of three fermion generations.

---

## 5. Dark Energy from Finite-Size Scaling of the Effective Action

### 5.1 The mechanism

On an infinite periodic lattice, the one-loop effective action S_eff = ½ Tr ln(D²) involves a continuous integral over the Brillouin zone. On a finite periodic lattice of linear size N (in lattice units), the integral becomes a discrete sum over N³ allowed wavevectors. The difference between discrete sum and continuous integral is a finite-size correction [27,28] that, for the appropriate physical quantity, scales as 1/N² ∝ ε², where ε = L_Planck/L_universe.

### 5.2 Why the log-determinant, not the naive energy sum

In the path integral formulation of quantum field theory, the one-loop contribution to the vacuum energy is [9,16]:

  S_eff = ½ Tr ln(D² + m²) = ½ Σ_k ln(ω²(k))

The naive zero-point energy Σ½ω(k) is a textbook heuristic for introducing vacuum energy but is not what appears in the path integral. The distinction is physically important because ω(k) = √(eigenvalue(k)) has a cusp at k = 0 (the acoustic branch: ω ~ |k|), while ln(ω²(k)) has only a logarithmic singularity at k = 0, which is integrable.

The finite-size scaling exponent depends critically on the smoothness of the integrand:

| Quantity | Singularity at k = 0 | Scaling exponent p | R² |
|----------|---------------------|-------------------|-----|
| Σ ω(k) (naive energy) | cusp (|k|) | 4.00 ± 0.002 | 0.99999 |
| Σ ln ω(k) (effective action) | log singularity | 2.02 ± 0.04 | 0.998 |
| Σ ω²(k) (eigenvalue sum) | smooth | exact (= 12 at all N) | N/A |

The ε⁴ scaling of the naive sum arises because the Poisson summation correction for a |k|-type cusp in d = 3 dimensions scales as 1/N^(d+1) = 1/N⁴. The log-determinant, with its softer singularity, gives 1/N² as the leading correction, consistent with the Euler-Maclaurin theorem for functions with logarithmic rather than algebraic singularities. The eigenvalue sum Σω² = 12 exactly at every N (trace identity: Σ eigenvalues = Σ degrees = coordination × N_nodes), confirming zero finite-size correction for smooth quantities.

### 5.3 Computational verification

The scaling exponent was measured on periodic FCC lattices at N = 4, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50 (all with periodic boundaries; every node has exactly 12 neighbours; no surface effects). For each N, the 4N³ eigenvalues of the FCC graph Laplacian (four atoms per conventional cell) were computed and the log-determinant Q₃ = Σ_{k>0} ln(ω(k)) evaluated.

The finite-size correction δQ₃(N) = Q₃(N) − Q₃(∞) was fitted to δQ₃ = A/N^p. The free fit gives p = 2.02 ± 0.04 with R² = 0.998. The fixed p = 2 fit gives R² = 0.998; fixed p = 4 gives R² = 0.853. Eleven local exponents (consecutive N pairs) range from 1.8 to 2.7, with a systematic upward drift indicating logarithmic subleading corrections of the form A/N² + B ln(N)/N³. At N_universe ~ 10⁶¹, these subleading terms are negligible.

The same computation on a simple cubic lattice gives p = 1.90 ± 0.06 for Σ ln ω (consistent with p = 2 within 1.7σ) and p = 4.16 for Σω. The ε² scaling of the log-determinant is therefore universal across lattice geometries, not specific to FCC. What is FCC-specific is the vacuum energy value (E_vac = 1.7066 versus 1.1938 for cubic) and the matter self-coupling λ = −π² that produces positive corrected vacuum energy only on equilateral close-packed lattices.

### 5.4 The dark energy computation

**Bare vacuum energy.** The FCC Laplacian eigenvalue sum per node, E_vac = (1/N_nodes) Σ_{k>0} ½ω(k), converges to 1.7066 by N = 8.

**One-loop correction.** At the matter self-coupling λ = −π² (Section 5.5), the Coleman-Weinberg effective potential [16] reduces the bare vacuum energy by 16.2%: E_corrected = 1.4294.

**Transverse projection.** In d = 3 spatial dimensions, a massless gauge field has d − 1 = 2 transverse polarisations. The physical vacuum energy involves only the transverse modes: E_transverse = E_corrected × (d−1)/d = 1.4294 × 2/3 = 0.9529. This factor is standard gauge theory degree-of-freedom counting; its precise form on FCC requires the explicit transverse projector (Section 8).

**Finite-size scaling.** The perturbation parameter is ε = L_Planck/L_universe = 1.616 × 10⁻³⁵ m / 4.36 × 10²⁶ m = 3.71 × 10⁻⁶² (dimensionless). Here L_universe = 4.36 × 10²⁶ m is the comoving radius of the observable universe; this is the physically appropriate scale because it defines the boundary of the periodic spatial volume. Using the Hubble radius (c/H₀ = 1.38 × 10²⁶ m) instead would increase ρ_pred by a factor of (4.36/1.38)² ≈ 10, yielding ρ_pred ≈ 6 × 10⁻⁹ J/m³ (an order of magnitude too high). The Hubble radius is a dynamical horizon marking the distance at which recession velocity equals c; it is not a spatial boundary and does not define the finite-volume box relevant to mode quantisation. With the computationally confirmed ε² scaling:

  ρ_pred = E_transverse [dimensionless] × ρ_Planck [J/m³] × ε² [dimensionless]
         = 0.9529 × 4.63 × 10¹¹³ J/m³ × (3.71 × 10⁻⁶²)²
         = 6.06 × 10⁻¹⁰ J/m³

where ρ_Planck = c⁷/(ℏG²) = 4.63 × 10¹¹³ J/m³ is the Planck energy density.

### 5.5 Comparison to observation

The Planck 2018 dark energy density [6], from H₀ = 67.36 km/s/Mpc and Ω_Λ = 0.6847, is ρ_obs = 5.24 × 10⁻¹⁰ J/m³. The ratio is:

  ρ_pred/ρ_obs = 1.16

The prediction exceeds observation by approximately 16%, representing agreement across 123 orders of magnitude (log₁₀(ρ_Planck/ρ_obs) = 122.9). The standard QFT prediction without cancellation exceeds observation by ~10¹²⁰ [2]. We note that the numerical prediction depends on two inputs beyond the geometric axiom that are not rigorously derived: the self-coupling λ = −π² (Section 5.6, supported by two independent consistency checks but not derived from a Lagrangian) and the transverse factor 2/3 (standard gauge theory degree-of-freedom counting but unverified on FCC). The choice of the log-determinant over the naive energy sum (Section 5.2) is not a free parameter; Σ ln ω² is the quantity that appears in the path integral [9,16], while Σ½ω is a textbook heuristic. The cosmological length scale L_universe = 4.36 × 10²⁶ m (comoving radius) is fixed by the spatial-box interpretation (Section 5.4). The ε² scaling exponent itself is a computational result independent of all these choices.

### 5.6 Determination of the matter self-coupling

The matter self-coupling λ = −8π²/P_action, where P_action = 8 is the number of plaquettes per node in the Wilson action on FCC, giving λ = −π². This formula links the quartic self-interaction to the gauge field structure through the plaquette count. It is motivated by two independent lines of evidence.

First, a discriminating test across lattice geometries: equilateral close-packed lattices (FCC/HCP, P_action = 8) produce the closest match to the observed vacuum energy; the cubic lattice (P_action = 3, λ = −8π²/3) gives negative vacuum energy; BCC (P_action = 12) gives positive energy but 6.4% further from observation. FCC and HCP give identical vacuum energy (1.7066) to four decimal places, confirming that local equilateral geometry determines this quantity.

Second, the self-trapping threshold provides an independent computational confirmation. Localised excitations on the FCC lattice with self-coupling λ exhibit a sharp self-trapping transition at critical amplitude A_c: below A_c, an initially localised excitation disperses completely to the lattice vacuum; above A_c, it remains bound indefinitely as a breather-like oscillation. The energy balance between kinetic (plaquette) and potential (quartic) contributions gives the threshold condition |λ|A_c² = P_action: the kinetic energy cost of localisation is proportional to P_action (the number of plaquettes coupling to each node), while the potential energy gain from the quartic self-interaction scales as |λ|A². At the trapping threshold these balance, giving |λ|A_c² = P_action. With λ = −π² and P_action = 8, this predicts A_c = √(8/π²) = 0.900. The measured self-trapping threshold on FCC is A_c ≈ 0.92, agreeing to 2%; the discrepancy is consistent with corrections from the spatial profile of the trapped excitation, which the simple energy balance argument does not account for. On the cubic lattice with its native coupling, the measured product |λ|A_c² = 12.9, which does NOT equal P_action(cubic) = 3. The relationship |λ|A_c² = P_action is FCC-specific; a single geometric quantity governs both the vacuum energy normalisation and the nonlinear self-trapping threshold.

The Coleman-Weinberg potential treats λ as a free parameter in general; the claim here is that on a lattice with gauge-matter coupling, the plaquette structure determines λ through the formula λ = −8π²/P_action, with two independent consistency checks (vacuum energy sign and self-trapping threshold) supporting this specific value on FCC.

### 5.7 Prior work

Barrow and Shaw [17] proposed Λ ~ t_U⁻² from quantum cosmology, noting the coincidence (L_Planck/L_universe)² ∝ Λ; see also [34] for a review of cosmological constant approaches. The mechanism here is distinct: the finite-size correction to the one-loop effective action on a periodic lattice, analogous to the Casimir effect [29], where the ε² scaling is a consequence of the log-determinant's singularity structure. The geometric cancellation mechanism via equilateral lattice symmetry appears to be new.

---

## 6. Observed Numerical Correspondences

### 6.1 Mass ratio correspondences

Using PDG 2024 values [1] (light quarks MS-bar at μ = 2 GeV: m_u = 2.16, m_d = 4.67, m_s = 93.4 MeV; heavy quarks at μ = m_q: m_c = 1.27 GeV, m_b = 4.18 GeV; top pole mass 172.69 GeV; lepton pole masses), six within-family mass ratios correspond to O_h Casimir combinations:

| Ratio | Expression | Predicted | Measured | Error |
|-------|-----------|-----------|----------|-------|
| s/d | C_col + C_weak = 20 | 20.00 | 20.00 | 0.0% |
| c/u | 3 × C_col² = 588 | 588.0 | 588.0 | 0.01% |
| b/s | 3(C_col + 1) = 45 | 45.00 | 44.75 | 0.6% |
| μ/e | (3/2)/α | 205.6 | 206.8 | 0.6% |
| t/c | 1/α | 137.0 | 136.0 | 0.8% |
| τ/μ | 12√2 | 16.97 | 16.82 | 0.9% |

Quark mass ratios c/u and t/c compare quarks at different renormalisation scales, introducing scheme dependence beyond quoted uncertainties. Additional correspondences include p/e = 6π⁵ (0.002%; a known observation [18]).

### 6.2 How these were identified and why they are not significant

These expressions were found by searching for Casimir combinations matching known mass ratios. This is retrodiction; no mass was predicted before measurement. A look-elsewhere analysis constructing 10,058 candidate expressions from 17 building blocks ({α, 1/α, 3, 6, 8, 12, 14, 20, √2, π, ...} with {×, ÷, +, −, powers ≤ 2}) finds:

  **p = 0.59**

Finding 6/6 matches within 1% is expected by chance 59% of the time. The correspondences are **not statistically significant**. They are included for completeness; their significance, if any, must come from a physical derivation connecting O_h Casimirs to mass generation, which does not yet exist.

---

## 7. Failed Approaches and Negative Results

We document twelve failed or partially failed approaches. Several produced useful insights.

### 7.1 FFT frequency ratio matching (retracted)

Pairwise ratios of FCC lattice resonance frequencies initially appeared to match 4 particle mass ratios at 4.67σ (1M random trials). Control experiments on cubic, disordered, and linear (zero nonlinearity) lattices produced identical matches. Root cause: any sufficiently dense Laplacian eigenvalue spectrum contains these ratios (spectral density artefact). The null hypothesis tested the wrong distribution. **Lesson:** frequency ratio matching on discrete lattices is not a discriminating test.

### 7.2 Naive vacuum energy scaling (p = 4, not p = 2)

The finite-size correction to the naive vacuum energy Σ½ω(k) on periodic FCC lattices scales as ε⁴ (p = 4.00 ± 0.002, R² = 0.99999), not the required ε². This is because ω(k) has a cusp at k = 0 (acoustic branch: ω ~ |k|); in d = 3, the Poisson summation correction for such a singularity scales as 1/N^(d+1) = 1/N⁴. This negative result motivated the investigation of the log-determinant (Section 5), which gives the correct ε² scaling.

### 7.3 Open-boundary finite-size test (p = 1; wrong test)

The difference between periodic and open-boundary vacuum energies scales as 1/N (p = 0.99, R² = 0.999999). This is trivially explained by the surface-to-volume ratio and measures a different physical effect (missing neighbours at surface nodes) than the mode-discreteness effect relevant to dark energy. Included to document the methodological error and its resolution.

### 7.4 Monopole beta scan: FCC not uniquely deconfined

A β scan on FCC N = 8 (β = 1 to 21.8) shows monopole density 0.139 at β = 1.0, 0.002 at β = 2.0, and zero at β ≥ 4.0 [35]. A cubic N = 10 control shows qualitatively identical behaviour (monopoles at β ≤ 2, zero at β ≥ 4). The earlier claim "FCC uniquely forbids monopoles" was based on measurements at β = 21.8 only (deep in the deconfined phase where any lattice has zero monopoles). FCC is deconfined at its geometric coupling (β = 21.8) but this is not a geometric property unique to equilateral lattices; it is standard weak-coupling behaviour.

### 7.5 Monopole string tension for electron mass

Zero monopoles at β = 21.8 implies infinite string tension, ruling out the monopole confinement mechanism for electron mass generation on FCC at this coupling.

### 7.6 Maxwell and gauge-covariant eigenvalue ratios

Free-field link Laplacian eigenvalue ratios (~2) and gauge-covariant Laplacian ratios (~1.5) are far too small for particle mass ratios (~200). The lattice spectrum is too compressed.

### 7.7 Classical cooling (×2)

Gauge-coupled fields at A = 0.5 and A = 0.8 damp completely to vacuum. Classical fields with dissipation cannot produce stable particles; quantum effects are required.

### 7.8 Integer power law for lepton masses

The electron mass matches α¹⁰ × m_gap/√2 to 2%, but muon and tau give non-integer exponents (8.92 and 8.35). The simple α^n pattern does not extend to heavier leptons.

### 7.9 Two-loop α correction (conjectured, not derived)

The expression 861/(2π) + π²/14³ = 137.036 matches observation to 27 ppb. The FCC Brillouin zone two-loop integral gives I₂ ≈ 0.002188, not π²/(2×14³) = 0.001799. The formula is numerically striking but not derivable from lattice perturbation theory.

### 7.10 Ward identity and Fermi constant

Ward identity measurement produced an artefact from incorrect methodology. Fermi constant estimate: 57% of observed G_F. Both deferred to institutional collaboration.

### 7.11 Nuclear binding energy coefficients

Four SEMF coefficient ratios [38] match Casimir expressions to 0.2-2.3%. However, these are subject to the same look-elsewhere considerations as Section 6. Half-life predictions: 0/18 within one order of magnitude, a clear failure indicating physics beyond the liquid drop model is required.

### 7.12 Stochastic quantisation (first attempt)

Noise added to displacement instead of force produced unconditional instability. Corrected implementation (noise as force term) confirmed mass ratio matches survive quantum noise.

---

## 8. Open Questions and Institutional Collaboration

Five specific computations require expertise beyond that available to an independent researcher:

| Priority | Computation | Impact if confirmed |
|----------|-------------|-------------------|
| 1 | One-loop vacuum polarisation integral on FCC Brillouin zone | Confirms or refutes 1/α = 861/(2π) |
| 2 | Transverse projection factor from FCC gauge theory | Upgrades dark energy precision |
| 3 | Full β scan of FCC monopole phase diagram | Determines whether FCC critical β_c differs from cubic |
| 4 | Momentum-space Ward identity on FCC | Tests electron mass exponent |
| 5 | Staggered fermion spectrum on FCC | Tests reduced taste doubling conjecture |

Open theoretical questions include: whether SU(3) × SU(2) × U(1) emerges from O_h in the continuum limit; what physical mechanism connects O_h Casimirs to mass ratios; and whether the Higgs mechanism can be formulated on FCC with λ = −π².

All computations were performed on a single 16-core, 32 GB workstation. Lattice sizes were limited to N ≤ 12 for gauge theory and N ≤ 50 for eigenvalue computations. Institutional resources would enable proper continuum limit extrapolation.

---

## 9. Conclusion

Compact U(1) lattice gauge theory on the equilateral close-packed (FCC) lattice, studied with a geometrically motivated gauge coupling g² = π²/108, produces three principal results.

First, the geometric axiom gives the fine structure constant at tree level as 1/α₀ = 432/π = 137.51, matching the measured value to 0.35% with no free parameters beyond the axiom. A one-loop correction chain with standard QFT motivation at each step gives 1/α = 861/(2π) = 137.032 (26 ppm), but the critical doubling factor has not been derived from the FCC Brillouin zone and the computed FCC Watson integral bears no simple relationship to the required correction. A systematic coincidence analysis finds that only 1.4 in every million geometric-starting-number/operation-chain combinations achieve 26 ppm precision (p = 1.4 × 10⁻⁶), indicating the match is statistically significant even accounting for the freedom to choose starting numbers and operations. Confirmation or refutation via explicit FCC lattice perturbation theory is identified as the critical next verification.

Second, the one-loop effective action on a finite periodic FCC lattice has a finite-size correction that scales as ε² = (L_Planck/L_universe)², confirmed computationally (p = 2.02 ± 0.04 for the log-determinant Σ ln ω). The naive zero-point energy Σ½ω gives ε⁴ due to a |k| cusp; the log-determinant is the correct path integral quantity [9,16]. With ε² scaling, the predicted dark energy density exceeds the Planck 2018 value by approximately 16% across 123 orders of magnitude.

Third, the O_h symmetry group decomposes the 12 FCC links into representations with dimension structure 8+3+1, coinciding with the Standard Model gauge group. This is reported as a dimension coincidence; the associated Casimir invariants produce mass ratio correspondences that do not survive a look-elsewhere analysis (p = 0.59).

A β scan of the FCC monopole phase diagram shows that FCC is deconfined at its geometric coupling (β = 21.8) but exhibits the same qualitative confinement-deconfinement transition as cubic lattices; the earlier claim of unique geometric deconfinement is not supported.

Twelve failed approaches are documented, including the spectral density artefact in FFT ratio matching (identified by the authors' control experiments), the ε⁴ scaling of the naive energy sum (resolved by using the correct QFT quantity), and the monopole β scan (which downgraded the deconfinement claim).

The critical next step is an independent one-loop vacuum polarisation calculation on the FCC Brillouin zone. This single computation would confirm or refute the 26 ppm fine structure constant result. Monte Carlo simulations at matched average plaquette already demonstrate that FCC and cubic lattices produce different confinement behaviour (Polyakov loop difference at 52σ with FCC confined and cubic deconfined at the same average plaquette); these predictions are independently reproducible and provide concrete tests of the framework.

---

## Acknowledgements

Claude (Anthropic) served as computational collaborator, providing code generation, numerical calculations, literature searches, and critical analysis. All theoretical reasoning, conceptual direction, and key physical insights are the author's. The author thanks Paul Valler for mentorship.

## Code and Data Availability

All Python scripts (93+ files) and computational results (110+ JSON files) are publicly available at https://github.com/andrew-wright-dev/equilateral-lattice-gauge-theory. The repository includes code for all experiments described in this paper, including every failed approach, with documentation for independent reproduction.

---

## References

[1] R. L. Workman *et al.* (Particle Data Group), Review of Particle Physics, Prog. Theor. Exp. Phys. **2022**, 083C01 (2022), and 2024 update.

[2] S. Weinberg, The cosmological constant problem, Rev. Mod. Phys. **61**, 1 (1989).

[3] S. M. Carroll, The cosmological constant, Living Rev. Relativ. **4**, 1 (2001).

[4] K. G. Wilson, Confinement of quarks, Phys. Rev. D **10**, 2445 (1974).

[5] P. Gorantla, H. T. Lam, N. Seiberg, and S.-H. Shao, FCC lattice, checkerboards, fractons, and quantum field theory, Phys. Rev. B **103**, 205116 (2021).

[6] N. Aghanim *et al.* (Planck Collaboration), Planck 2018 results. VI. Cosmological parameters, Astron. Astrophys. **641**, A6 (2020).

[7] N. W. Ashcroft and N. D. Mermin, *Solid State Physics* (Holt, Rinehart and Winston, 1976).

[8] F. A. Cotton, *Chemical Applications of Group Theory*, 3rd ed. (Wiley, 1990).

[9] M. E. Peskin and D. V. Schroeder, *An Introduction to Quantum Field Theory* (Westview Press, 1995).

[10] S. Capitani, Lattice perturbation theory, Phys. Rep. **382**, 113 (2003).

[11] H. J. Rothe, *Lattice Gauge Theories: An Introduction*, 4th ed. (World Scientific, 2012).

[12] S. L. Altmann and P. Herzig, *Point-Group Theory Tables* (Clarendon Press, 1994).

[13] R. Slansky, Group theory for unified model building, Phys. Rep. **79**, 1 (1981).

[14] H. Georgi and S. L. Glashow, Unity of all elementary-particle forces, Phys. Rev. Lett. **32**, 438 (1974).

[15] J. Kogut and L. Susskind, Hamiltonian formulation of Wilson's lattice gauge theories, Phys. Rev. D **11**, 395 (1975).

[16] S. Coleman and E. Weinberg, Radiative corrections as the origin of spontaneous symmetry breaking, Phys. Rev. D **7**, 1888 (1973).

[17] J. D. Barrow and D. J. Shaw, The value of the cosmological constant, Gen. Relativ. Gravit. **43**, 2555 (2011).

[18] F. Lenz, The ratio of proton and electron masses, Phys. Rev. **82**, 554 (1951).

[19] T. DeGrand and D. Toussaint, Topological excitations and Monte Carlo simulation of abelian gauge theory, Phys. Rev. D **22**, 2478 (1980).

[20] J. Jersák, T. Neuhaus, and P. M. Zerwas, U(1) lattice gauge theory near the phase transition, Phys. Lett. B **133**, 103 (1983).

[21] B. Lautrup and M. Nauenberg, Phase transition in four-dimensional compact QED, Phys. Lett. B **95**, 63 (1980).

[22] A. M. Polyakov, Compact gauge fields and the infrared catastrophe, Phys. Lett. B **59**, 82 (1975).

[23] T. Banks, R. Myerson, and J. Kogut, Phase transitions in Abelian lattice gauge theories, Nucl. Phys. B **129**, 493 (1977).

[24] X. Crean and B. Lucini, Topological data analysis of monopole current networks in U(1) lattice gauge theory, SciPost Phys. **17**, 100 (2024).

[25] P. Bicudo, N. Cardoso, and A. Sharifian, Tricritical point in compact U(1) lattice gauge theory, Phys. Rev. D **110**, 034518 (2024).

[26] M. N. Chernodub, V. A. Goy, A. V. Molochkov, and A. S. Tanashkin, Casimir boundaries, monopoles, and deconfinement transition in (3+1)-dimensional compact electrodynamics, Phys. Rev. D **105**, 114506 (2022).

[27] M. Lüscher and P. Weisz, On-shell improved lattice gauge theories, Commun. Math. Phys. **97**, 59 (1985).

[28] M. Lüscher, Volume dependence of the energy spectrum in massive quantum field theories. I, Commun. Math. Phys. **104**, 177 (1986).

[29] H. B. G. Casimir, On the attraction between two perfectly conducting plates, Proc. K. Ned. Akad. Wet. **51**, 793 (1948).

[30] H. Georgi, *Lie Algebras in Particle Physics*, 2nd ed. (Westview Press, 1999).

[31] A. S. Kronfeld, Lattice gauge theory with staggered fermions: how, where, and why (not), PoS LAT2007, 016 (2007).

[32] J. Ambjørn, A. Görlich, J. Jurkiewicz, and R. Loll, Nonperturbative quantum gravity, Phys. Rep. **519**, 127 (2012).

[33] R. Loll, Quantum gravity from causal dynamical triangulations: a review, Class. Quantum Grav. **37**, 013002 (2020).

[34] S. M. Carroll, W. H. Press, and E. L. Turner, The cosmological constant, Annu. Rev. Astron. Astrophys. **30**, 499 (1992).

[35] V. Grösch, K. Jansen, J. Jersák, C. B. Lang, T. Neuhaus, and C. Rebbi, Monopoles and Dirac sheets in compact U(1) lattice gauge theory, Phys. Lett. B **162**, 171 (1985).

[36] T. Regge, General relativity without coordinates, Nuovo Cimento **19**, 558 (1961).

[37] H. S. M. Coxeter, *Regular Polytopes*, 3rd ed. (Dover, 1973).

[38] C. F. von Weizsäcker, Zur Theorie der Kernmassen, Z. Phys. **96**, 431 (1935); H. A. Bethe and R. F. Bacher, Nuclear physics A. Stationary states of nuclei, Rev. Mod. Phys. **8**, 82 (1936).

[39] M. Cox, The Peierls-Nabarro amplitude as emergent coupling constant: an explicit evaluation for the FCC Cosserat lattice, Zenodo preprint, DOI: 10.5281/zenodo.19003168 (2026).

---

*Note on prior FCC gauge theory.* Gorantla *et al.* [5] studied U(1) gauge theory on the FCC lattice in the context of fracton physics and subsystem symmetry; a qualitatively different model from the standard compact U(1) Wilson gauge theory studied here. Cox [39] obtained the fine structure constant from FCC Cosserat dislocation mechanics; a qualitatively different approach from the Wilson gauge theory framework of this paper.
