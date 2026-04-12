# Erratum to Paper I: Dark Energy Formula (12 April 2026)

## Reference
A. Wright, "Properties of compact U(1) gauge theory on the FCC lattice: the fine structure constant," Zenodo (2026), DOI: 10.5281/zenodo.19441006.

## Correction

The dark energy density formula in Section 8.3 of Paper I,

rho_Lambda = E_transverse x rho_Planck x epsilon^2

which yielded a 16% match to observation using a phenomenological scaling exponent p = 2.02 +/- 0.04 fitted from finite-size lattice data, is superseded.

The finite-size scaling exponent p = 2.02 +/- 0.04 (Paper I Section 5.3) is a correct computational result describing how the vacuum energy approaches its infinite-volume limit on lattices of size N = 6 through 14. The dark energy density, however, depends not on the finite-size scaling but on the instanton screening mechanism, which was identified subsequently. The Paper I formula is superseded by the physical mechanism, not by a correction to the computation.

Paper VI (this series) identifies the physical mechanism as instanton pair screening combined with the Cohen-Kaplan-Nelson holographic bound [Cohen, Kaplan, Nelson, PRL 82, 4971 (1999)]. The corrected formula is:

rho_Lambda = (E_vac / det_ratio) x hbar c / (a^2 L_H^2)

where E_vac = 1.707 is the vacuum energy per site (computed from the Brillouin zone mode sum at g^2 = pi^2/108), det_ratio = det'(H_vac)/|det'(H_mono)| = 20.964 is the instanton fluctuation determinant ratio (computed from the Hessian eigenvalues at the vacuum and monopole configurations), a is the lattice spacing (calibrated from m_e), and L_H = c/H_0 is the Hubble length.

The physical content: in compact U(1), the instanton gas consists of monopole-antimonopole pairs. Each pair contributes -ln(det_ratio) to the one-loop effective potential, screening the bare vacuum energy by a factor of det_ratio. Only E_vac/det_ratio = 8.1% of the Planck-scale vacuum energy survives to cosmological scales.

Given H_0 as input: rho_Lambda = 5.231 x 10^-10 J/m^3 (observed: 5.240 x 10^-10, 0.17% match). This is a one-parameter relationship (one cosmological input required), not a zero-parameter prediction.

The genuine zero-parameter prediction is the dark energy fraction:

Omega_Lambda = 8 pi E_vac / (3 det_ratio) = 0.682

where all physical constants (G, hbar, c, a, H_0) cancel algebraically. The observed value is 0.685 +/- 0.007 (0.39%, 0.37 sigma).

All other results in Paper I (fine structure constant, FCC uniqueness, gauge boson mass structure, Lorentz violation bounds) are unaffected.

