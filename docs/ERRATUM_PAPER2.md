# Erratum to Paper II: Fermion Formulations on FCC (12 April 2026)

## Reference
A. Wright, "Properties of compact U(1) gauge theory on the FCC lattice: the electron mass via the Polyakov mechanism," Zenodo (2026), DOI: 10.5281/zenodo.19469280.

## Correction

Section 8.2, titled "Wilson, staggered, and domain-wall fermions fail," contains the statement:

"Staggered fermions (24,264 species) and domain-wall fermions (95 species, unchanged) also fail."

The staggered fermion species count of 24,264 is erroneous.

**Origin of the error:** The standard staggered fermion formulation on hypercubic lattices uses a bipartite decomposition: the lattice is divided into two sublattices (even and odd sites), and alternating phase factors eta_mu(x) = (-1)^(x_1+...+x_{mu-1}) eliminate doublers by a factor of 2^d (from 16 to 1 in 4D, from 8 to 1 in 3D on cubic). The FCC lattice has 4 sublattices (n_basis = 4 atoms per conventional cell), not 2. The bipartite test, which checks whether the lattice can be divided into exactly 2 sublattices with links only between them, reports failure on FCC. Paper II incorrectly interpreted this as "staggered fermions fail" and reported the species count from a formulation that does not correctly account for the FCC sublattice structure.

**Corrected result:** The staggered phase factors on FCC use the 4-sublattice structure rather than a bipartite decomposition. The correct staggered fermion count on FCC is 24, not 24,264. The doubler reduction factor is 95/24 ~ 4, consistent with n_basis = 4. The 24 staggered species correspond to the chiral octahedral group |O| = 24 (the orientation-preserving subgroup of O_h, order 24), representing one chirality of the physical fermion content.

Section 8.2 title should read: "Wilson and domain-wall fermions fail; staggered fermions give 24 species."

## Additional result (from Paper IV)

The 95 naive fermion doublers decompose exactly as:

95 = 2|O_h| - 1 = 2 x 48 - 1 = 48 + 47

where 48 = |O_h| is the regular representation of the octahedral group = 3 SM generations x 16 Weyl fermions per generation, and 47 = Reg(O_h) - A_1g (the regular representation minus the trivial representation). The Z_3 subgroup that labels the three generations is the same Z_3 from the Eisenstein lattice connection to the muon mass ratio (Paper IV).

Section 8.3 statement "The 95 degenerate species are the most serious open problem of the FCC formulation" should be replaced with: "The 95 species decompose as 48 + 47 under O_h. The 48 physical species form the regular representation, encoding 3 SM generations x 16 Weyl fermions. The staggered formulation gives 24 = |O| species per chirality, the correct one-chirality count."

All other results in Paper II (parity selection rule, T_1u mass, electron mass prediction, Lorentz violation bounds) are unaffected.

