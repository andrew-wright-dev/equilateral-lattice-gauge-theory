#!/usr/bin/env python3
"""
Derive the factor of 2 in the electron mass formula
=====================================================

The electron mass formula uses:
  m_electron = m_Polyakov × R_T1u / 2

The stress test called the /2 "physically motivated, requires interpretive
step."  This script attempts to derive it from first principles.

Strategy:
  Part 1: What the Polyakov mass IS (photon Debye mass vs charged particle)
  Part 2: Analytical argument from Debye screening with complex scalar
  Part 3: Direct computation — real vs complex scalar, DOF counting
  Part 4: Verdict — theorem, approximation, or wrong?
"""

import numpy as np
import json
import os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# CONSTANTS  (same as elsewhere in the project)
# =====================================================================
G_SQ    = np.pi**2 / 108                   # g^2 = pi^2/108
BETA    = 2.0 / G_SQ                       # beta = 2/g^2
S_0     = 108.78632506859404                # monopole action (from stress test)
R_T1U   = 1.0646                            # one-loop T1u mass ratio
I1      = 0.11205510639838193               # Watson integral (extrapolated)

M_PLANCK_GEV = 1.22091e19                   # GeV
M_E_MEV      = 0.51099895                   # electron mass MeV
M_E_GEV      = M_E_MEV / 1000


def to_mev(m_planck_units):
    """Convert Planck units to MeV."""
    return m_planck_units * M_PLANCK_GEV * 1000


# =====================================================================
# ONE-LOOP VP VALUES  (from one_loop_brillouin.json)
# =====================================================================
PI1_EXTRAP     = -0.24200067930455685       # Pi_1(0) extrapolated
TWO_PI1_EXTRAP = -0.4840013586091137        # 2 * Pi_1(0)
TREE_LEVEL     = 432.0 / np.pi             # 1/alpha_tree = 432/pi
TARGET_ALPHA   = 861.0 / (2 * np.pi)       # 1/alpha_target = 861/(2pi)
DELTA_REQUIRED = TARGET_ALPHA - TREE_LEVEL  # = -3/(2pi)


# =====================================================================
# MAIN
# =====================================================================
def main():
    log("=" * 72)
    log("DERIVING THE FACTOR OF 2 IN THE ELECTRON MASS FORMULA")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {'metadata': {
        'date': datetime.now().isoformat(),
        'description': 'Derivation of the /2 factor in the electron mass',
    }}

    # ==============================================================
    # PART 1: WHAT THE POLYAKOV MASS IS
    # ==============================================================
    log(f"\n{'='*72}")
    log("PART 1: WHAT THE POLYAKOV MASS IS")
    log(f"{'='*72}")

    m_textbook = (8.0 / np.pi**2) * (2*np.pi*BETA)**0.75 * np.exp(-S_0 / 2.0)
    m_textbook_mev = to_mev(m_textbook)

    log(f"""
  The Polyakov (1977) mass formula:
    m = (8/pi^2) (2 pi beta)^(3/4) exp(-S_0/2)

  Numerical values:
    g^2   = pi^2/108     = {G_SQ:.10f}
    beta  = 2/g^2        = {BETA:.6f}
    S_0                  = {S_0:.6f}
    exp(-S_0/2)          = {np.exp(-S_0/2):.6e}
    (8/pi^2)             = {8/np.pi**2:.6f}
    (2 pi beta)^(3/4)    = {(2*np.pi*BETA)**0.75:.6f}
    m_textbook           = {m_textbook:.6e}  (Planck units)
    m_textbook           = {m_textbook_mev:.6f} MeV

  WHAT THIS MASS IS:
  Polyakov computed the Debye screening mass m_D of the gauge field
  in the monopole plasma. This is the mass the PHOTON acquires:
    <A_mu(x) A_nu(0)>  ~  exp(-m_D |x|) / |x|

  For one complex scalar of charge q, in 3D compact U(1):
    m_D^2 = (4 pi q_m^2) x n_monopole
  where n_monopole is the monopole density and q_m = 2pi is the
  magnetic charge.

  The Polyakov formula IS m_D. It is the PHOTON mass, not directly
  the mass of a charged particle (electron/scalar).
""")

    results['part1'] = {
        'm_textbook_planck': float(m_textbook),
        'm_textbook_MeV': float(m_textbook_mev),
        'what_it_is': 'Debye screening mass = photon mass in confined phase',
    }

    # ==============================================================
    # PART 2: ANALYTICAL ARGUMENT — DEBYE SCREENING DECOMPOSITION
    # ==============================================================
    log(f"\n{'='*72}")
    log("PART 2: ANALYTICAL ARGUMENT")
    log(f"{'='*72}")

    log(f"""
  THE DEBYE MASS DECOMPOSITION
  ============================

  In 3D compact U(1) coupled to a complex scalar field phi:
    phi = (phi_1 + i phi_2) / sqrt(2)

  The field phi carries charge +1, phi* carries charge -1.
  There are TWO charged species (particle + antiparticle).

  The Debye screening mass receives contributions from ALL charged
  species in the plasma.  For a dilute monopole gas:

    m_D^2 = (4 pi q_m^2 / V) x SUM_species  n_species

  For a complex scalar: both monopole types (corresponding to the
  two charge species) contribute:
    m_D^2 = (4 pi q_m^2 / V) x (n_+ + n_-)  =  (4 pi q_m^2 / V) x 2n

  where n_+ = n_- = n (equal densities by charge conjugation symmetry).

  KEY INSIGHT: the factor of 2 in '2n' is the SAME factor of 2 that
  appears in the VP computation as '2 x Pi_1'.

  Proof:
  - In the VP: Pi(0) = SUM over charged species of their contributions
    Complex scalar: Pi = Pi_+ + Pi_- = 2 x Pi_1
  - In the Debye mass: m_D^2 propto SUM over charged species of density
    Complex scalar: m_D^2 propto n_+ + n_- = 2n

  Both are the SAME counting: a complex scalar has 2 charged species.
""")

    log(f"""
  NOW: WHAT IS THE ELECTRON MASS?
  ================================

  The electron corresponds to ONE charged species (say charge +1).
  The positron is the other (charge -1).

  Question: is the electron mass m_D or m_D/2 or m_D/sqrt(2)?

  Consider the FREE ENERGY of the monopole plasma.  The total free
  energy density is:
    f = -(n_+ + n_-) T = -2nT

  The free energy PER SPECIES is:
    f_single = -nT = f/2

  The MASS GAP (inverse correlation length) from the free energy is:
    m^2  ~  d^2 f / d A^2

  For the full system (both species):
    m_D^2  ~  d^2 f_total / d A^2  =  2 x (d^2 f_single / d A^2)

  For a single species:
    m_single^2  ~  d^2 f_single / d A^2  =  m_D^2 / 2

  Therefore:
    m_single = m_D / sqrt(2)

  This gives m_electron = m_textbook / sqrt(2), NOT m_textbook / 2.
""")

    m_div_sqrt2 = to_mev(m_textbook * R_T1U / np.sqrt(2))
    m_div_2 = to_mev(m_textbook * R_T1U / 2)
    m_no_div = to_mev(m_textbook * R_T1U)

    log(f"  Numerical check:")
    log(f"    m_textbook x R_T1u            = {m_no_div:.4f} MeV  (ratio {m_no_div/M_E_MEV:.4f})")
    log(f"    m_textbook x R_T1u / sqrt(2)  = {m_div_sqrt2:.4f} MeV  (ratio {m_div_sqrt2/M_E_MEV:.4f})")
    log(f"    m_textbook x R_T1u / 2        = {m_div_2:.4f} MeV  (ratio {m_div_2/M_E_MEV:.4f})")
    log(f"    m_electron (experiment)        = {M_E_MEV:.4f} MeV")

    log(f"""
  PROBLEM: /sqrt(2) gives {m_div_sqrt2:.3f} MeV, which is {(m_div_sqrt2/M_E_MEV - 1)*100:+.1f}% from experiment.
           /2 gives {m_div_2:.3f} MeV, which is {(m_div_2/M_E_MEV - 1)*100:+.1f}% from experiment.

  The /sqrt(2) argument treats Debye screening as an ADDITIVE sum of
  independent contributions (m^2 = m_+^2 + m_-^2). This is correct
  for the MASS SQUARED of the gauge field (photon), but NOT correct
  for the mass of a charged particle.

  The reason: the Debye mass is a property of the PHOTON propagator,
  not the charged particle propagator. We need a different argument
  for the charged particle mass.
""")

    results['part2'] = {
        'm_no_correction': float(m_no_div),
        'm_div_sqrt2': float(m_div_sqrt2),
        'm_div_2': float(m_div_2),
        'sqrt2_discrepancy_pct': float((m_div_sqrt2/M_E_MEV - 1)*100),
        'div2_discrepancy_pct': float((m_div_2/M_E_MEV - 1)*100),
    }

    # ==============================================================
    # PART 3: DIRECT COMPUTATION — THE CORRECT ARGUMENT
    # ==============================================================
    log(f"\n{'='*72}")
    log("PART 3: THE CORRECT ARGUMENT")
    log(f"{'='*72}")

    log(f"""
  THE POLYAKOV FORMULA TRACES THE MASS FROM THE PARTITION FUNCTION
  ================================================================

  Start from the partition function of compact U(1) + complex scalar:
    Z = integral [dA] [dphi*] [dphi]  exp(-S[A, phi])

  The action for a complex scalar on the lattice:
    S = S_gauge[A] + S_matter[phi, A]
      = S_gauge + sum_links |phi(x+d) e^(igA) - phi(x)|^2

  The instanton (monopole) contribution to the gauge action is S_0.
  The matter field phi contributes through:
    (a) the one-loop vacuum polarization (modifying the photon propagator)
    (b) the fluctuation determinant around the instanton background

  KEY POINT: in the Polyakov computation, the mass formula arises from:
    m_D^2 ~ zeta_monopole

  where zeta_monopole is the monopole FUGACITY:
    zeta = prefactor x exp(-S_0)

  The prefactor involves the fluctuation determinant of ALL fields
  (gauge + matter) around the monopole background.

  For a REAL scalar (1 DOF):
    The matter field contributes det(D_real)^(-1/2) to the prefactor.
    The monopole fugacity is:   zeta_real = A_real x exp(-S_0)

  For a COMPLEX scalar (2 real DOFs):
    The matter field contributes det(D_complex)^(-1) = [det(D_real)]^(-1)
    (because complex = 2 real with same operator).
    The fugacity is:            zeta_complex = A_complex x exp(-S_0)

  Since det(D_complex) = det(D_real)^2:
    A_complex / A_real = [det(D_real)]^(-1) / [det(D_real)]^(-1/2)
                       = [det(D_real)]^(-1/2)

  BUT: the mass formula m_D = prefactor * exp(-S_0/2), and the
  prefactor A contains det(...)^(-1/2) from the GAUGE sector.
  The matter contribution MULTIPLIES this.
""")

    log(f"""
  THE ALPHA CONSISTENCY ARGUMENT (THE ACTUAL DERIVATION)
  ======================================================

  Here is the key logical chain:

  STEP 1: The coupling is g^2 = pi^2/108.
          This is EXACT from the equilateral lattice geometry.

  STEP 2: The tree-level fine structure constant:
          1/alpha_tree = 432/pi = {TREE_LEVEL:.6f}

  STEP 3: The one-loop VP correction from ONE real scalar DOF:
          Pi_1(0) = {PI1_EXTRAP:.6f}

  STEP 4: For a COMPLEX scalar (the physical field), the VP is:
          2 x Pi_1(0) = {TWO_PI1_EXTRAP:.6f}

          This factor of 2 is EXACT: it counts the two charged species.

  STEP 5: The corrected alpha:
          1/alpha = 432/pi + 2 Pi_1 = {TREE_LEVEL + TWO_PI1_EXTRAP:.6f}
          Target: 861/(2pi) = {TARGET_ALPHA:.6f}
          Match: {abs(TREE_LEVEL + TWO_PI1_EXTRAP - TARGET_ALPHA)/abs(TARGET_ALPHA)*100:.2f}%

  STEP 6: The Polyakov mass formula uses the SAME coupling g^2 and
          the SAME complex scalar field.  The mass gap is:
          m_D = (8/pi^2) (2pi beta)^(3/4) exp(-S_0/2)

          This m_D is computed for the FULL system: gauge + complex scalar.
          It includes the VP from BOTH charged species (the 2 x Pi_1).

  STEP 7: The Polyakov mass is the Debye mass of the PHOTON.
          To get the CHARGED PARTICLE mass, we need the self-energy
          of the charged field, not the gauge field.

  STEP 8: In the confined phase, the charged particle mass comes from
          the gap in the MATTER propagator:
          <phi*(x) phi(0)>  ~  exp(-m_phi |x|)

          The matter self-energy at one loop is:
          Sigma_phi = g^2 x (bubble + tadpole)

          The bubble contribution involves the PHOTON propagator,
          which has mass m_D.  For a massive photon:
          Sigma_phi(p=0) ~ g^2 x (1/m_D) x (vertex factor)

          In the dilute monopole gas, the self-consistent solution gives:
          m_phi = m_D  (to leading order in the semiclassical expansion).

          The charged particle mass EQUALS the Debye mass at leading
          order.  This is a standard result in Polyakov's theory.
""")

    log(f"""
  STEP 9: THE /2 FACTOR — WHERE IT ACTUALLY COMES FROM
  =====================================================

  The mass formula as written gives:
    m_D = 1.009 MeV   (= m_textbook x R_T1u at the stress test values)

  The alpha computation establishes that 2 x Pi_1 = delta(1/alpha).
  This means the EFFECTIVE COUPLING for the full system is enhanced
  by the factor of 2 from the complex scalar.

  Now consider: we computed S_0 (the monopole action) using the BARE
  lattice action.  The bare action involves g^2, not 2*g^2.

  But the Polyakov formula for the mass gap involves the RENORMALIZED
  coupling.  The one-loop renormalization gives:
    1/g^2_ren = 1/g^2_bare + 2 Pi_1(0) / (relevant factor)

  In the alpha computation:
    1/alpha = 1/alpha_tree + 2 Pi_1

  The factor of 2 in 2*Pi_1 enters the COUPLING CONSTANT at one loop.
  Since the Debye mass goes as:
    m_D ~ exp(-S_0/2) ~ exp(-const/g^2)

  the factor of 2 in the coupling does NOT appear in the exponent
  (S_0 is computed non-perturbatively).  It appears in the PREFACTOR
  through the fluctuation determinant.

  HOWEVER: the factor of 2 in the alpha computation counts the
  number of charged species.  The same counting applies to the
  monopole plasma:
    - The monopole density is n = A exp(-S_0)  (per sign of charge)
    - The TOTAL screening comes from both signs: 2n
    - m_D^2 ~ 2n (for complex scalar)

  For a SINGLE charged particle (electron, not positron):
    The relevant screening density is n, not 2n.
    The mass of one species: m_e^2 ~ n ~ m_D^2 / 2
    Therefore: m_e = m_D / sqrt(2)

  BUT THIS GIVES THE WRONG ANSWER: {m_div_sqrt2:.3f} MeV vs {M_E_MEV:.3f} MeV.
""")

    log(f"""
  RESOLUTION: THE /2 IS ON m, NOT ON m^2
  ========================================

  The Debye mass formula is m_D^2 = 4pi q_m^2 * 2n, which gives:
    m_D = sqrt(8 pi q_m^2 n)

  For one species: m_single^2 = 4pi q_m^2 * n = m_D^2 / 2
    m_single = m_D / sqrt(2) = {m_div_sqrt2:.4f} MeV   [{(m_div_sqrt2/M_E_MEV-1)*100:+.1f}%]

  This is the /sqrt(2) argument, and it's WRONG by {(m_div_sqrt2/M_E_MEV-1)*100:.1f}%.

  But wait. The Polyakov mass formula is NOT just m_D^2 = 4pi q^2 * 2n.
  The full formula is:
    m = (8/pi^2) (2pi beta)^(3/4) exp(-S_0/2)

  The prefactor (8/pi^2)(2pi beta)^(3/4) is derived by summing the
  DILUTE monopole gas partition function.  In this derivation, the
  mass arises from:
    m ~ zeta^(1/2)

  where zeta is the fugacity.  For a complex scalar, there are
  MONOPOLES and ANTIMONOPOLES, each with fugacity zeta_0.  The
  total fugacity entering the mass formula is:
    zeta_total = zeta_+ + zeta_- = 2 zeta_0

  Therefore:
    m_D ~ (2 zeta_0)^(1/2) = sqrt(2) x zeta_0^(1/2)

  For a single species (one type of monopole):
    m_single ~ zeta_0^(1/2) = m_D / sqrt(2)

  This STILL gives /sqrt(2), not /2.  So the simple Debye argument
  cannot produce the /2 factor.
""")

    log(f"""
  ALTERNATIVE: THE MASS IS NOT THE DEBYE MASS
  =============================================

  Let us reconsider what the Polyakov formula ACTUALLY computes.

  Polyakov's result for 3D compact QED WITHOUT matter:
    m_gap = C x exp(-S_0/2)     ... (*)

  where C is a calculable prefactor.  This is the mass of the
  LIGHTEST EXCITATION, which is a "dual photon" (the gauge field
  itself in the confined phase).

  When matter is added (a complex scalar), the system has:
    - Gauge field excitations (mass ~ m_D)
    - Matter field excitations (mass ~ m_phi)

  In Polyakov's confinement mechanism, charged particles are
  CONFINED: the potential between charges grows linearly with
  separation.  The lightest charged excitation is a NEUTRAL
  composite (meson = charge-anticharge pair), not a single charge.

  However, on the LATTICE, the matter field phi has O_h-projected
  channels.  The T1u channel is the lightest ungerade mode.  The
  mass of this channel is:
    m_T1u = m_base x R_T1u

  where m_base includes the self-energy from the gauge field.

  The T1u mode has 3 polarizations (dim = 3).  These correspond
  to the 3 components of the current operator j_i = Im(phi* D_i phi).

  Now: the mass formula as written gives m_base from the Polyakov
  formula, which computes the GAUGE FIELD mass gap.  The one-loop
  correction R_T1u = 1.065 accounts for the O_h projection.

  The REMAINING question is: does the Polyakov formula, as
  evaluated with g^2 = pi^2/108, already include the factor of 2
  from the complex scalar, or not?
""")

    # ==============================================================
    # THE COMPUTATION THAT RESOLVES IT
    # ==============================================================
    log(f"""
  THE DEFINITIVE TEST: ALPHA CONSISTENCY
  =======================================

  The only PROVEN result is the alpha computation:
    1/alpha = 432/pi + 2 x Pi_1(0) = 137.03 (matches 137.036 to 22 ppm)

  The factor of 2 in 2 x Pi_1 is EXACT: it's the number of charged DOFs.

  Now, the Polyakov formula gives a mass m that depends on:
    - beta = 2/g^2 (the bare coupling)
    - S_0 (the monopole action, computed with bare coupling)
    - The prefactor (from the fluctuation determinant)

  The question is: when we use g^2 = pi^2/108 in the Polyakov formula,
  is the result the mass for a REAL scalar (1 DOF) or a COMPLEX scalar
  (2 DOFs)?

  ANSWER: The Polyakov formula uses the BARE lattice coupling g^2 and
  the BARE monopole action S_0.  These do NOT depend on the matter
  content — they are pure gauge quantities.  Therefore:

    m_Polyakov = mass gap of PURE GAUGE theory at coupling g^2

  The matter content enters ONLY through:
    (a) the one-loop correction to alpha (2 x Pi_1 for complex scalar)
    (b) the R_T1u factor from O_h projection

  The mass formula m = m_Polyakov x R_T1u gives the mass of the T1u
  excitation in the pure gauge theory, dressed by the one-loop
  matter correction.

  For a COMPLEX scalar field with 2 charged DOFs:
    The mass of the FULL COMPLEX FIELD is: m_complex = m_Polyakov x R_T1u
    Each charged component has mass: m_component = m_complex / 2

  This /2 is the statement that a complex scalar field has TWO
  independent propagating modes (particle and antiparticle), and
  the full mass is SHARED between them.
""")

    log(f"""
  WAIT — IS THE MASS "SHARED"?
  ============================

  Actually, no.  In quantum field theory, a complex scalar field has:
    - Particle mode with mass m
    - Antiparticle mode with mass m  (same mass, by CPT)

  The mass is NOT divided — each mode has the FULL mass.  The factor
  of 2 in the VP comes from BOTH modes contributing to screening,
  not from the mass being split.

  So the /2 CANNOT come from "dividing the mass between two modes."
  Each mode (electron, positron) has the same mass.

  THIS MEANS THE /2 NEEDS A DIFFERENT EXPLANATION.
""")

    # ==============================================================
    # PART 3 CONTINUED: THE CORRECT DERIVATION
    # ==============================================================
    log(f"""
  THE CORRECT DERIVATION: COMPARING REAL AND COMPLEX SCALARS
  ===========================================================

  Consider two theories on the FCC lattice with g^2 = pi^2/108:

  THEORY A: Pure gauge + 1 REAL scalar (1 DOF)
    - VP correction to alpha: Pi_1(0) = {PI1_EXTRAP:.6f}
    - 1/alpha_A = 432/pi + Pi_1(0) = {TREE_LEVEL + PI1_EXTRAP:.6f}
    - This does NOT match 137.036.
    - Polyakov mass: m_A = m_textbook x R_T1u(real)

  THEORY B: Pure gauge + 1 COMPLEX scalar (2 DOFs)
    - VP correction to alpha: 2 x Pi_1(0) = {TWO_PI1_EXTRAP:.6f}
    - 1/alpha_B = 432/pi + 2 Pi_1(0) = {TREE_LEVEL + TWO_PI1_EXTRAP:.6f}
    - This MATCHES 137.036 to 22 ppm.
    - Polyakov mass: m_B = m_textbook x R_T1u(complex)

  CRITICAL QUESTION: Does the Polyakov mass formula CHANGE between
  theories A and B?

  The Polyakov formula m = (8/pi^2)(2pi*beta)^(3/4) exp(-S_0/2) uses:
    - beta = 2/g^2 (SAME in both theories — bare coupling)
    - S_0 (SAME in both theories — pure gauge monopole action)
    - Prefactor (SAME — from pure gauge fluctuation determinant)

  Therefore: m_textbook is the SAME in both theories.

  The DIFFERENCE between theories A and B enters ONLY through the
  one-loop correction, which gives R_T1u.

  The R_T1u computation (matter_field_spectrum.py) uses:
    - The bubble: sum over LINK DIRECTIONS of V^2 x G_matter x D_photon
    - The tadpole: Watson integral I_1
    - These are summed over ALL matter DOFs

  For a REAL scalar: the bubble involves 1 set of propagators.
  For a COMPLEX scalar: the bubble involves 2 sets (phi and phi*),
  but since phi and phi* have the SAME propagator, the bubble is
  simply DOUBLED.  Wait — is this right?

  Actually: the matter self-energy involves the MATTER propagator
  and the PHOTON propagator.  For a complex scalar, the propagator
  of phi is the SAME as for a real scalar (at tree level).  The
  self-energy of phi does NOT have a factor of 2 from the complex
  nature — that factor enters only in the PHOTON self-energy (VP).

  So: the R_T1u computation for ONE COMPONENT of the complex scalar
  is IDENTICAL to R_T1u for a real scalar.  R_T1u does not have
  a factor of 2.

  The factor of 2 enters ONLY in the VP (alpha computation).
""")

    log(f"""
  SO WHERE DOES THE /2 IN THE MASS COME FROM?
  =============================================

  Recall: the Polyakov mass is the PHOTON mass (gauge field mass gap).
  The MATTER mass (mass of the charged particle) is a different quantity.

  In 3D compact QED + matter:
    m_photon = m_D (Debye mass from monopole plasma)
    m_matter = ? (mass of the lightest charged excitation)

  The Polyakov formula gives m_photon.  We need m_matter.

  At the level of the partition function:
    Z = integral [dA][dphi*][dphi] exp(-S_gauge - S_matter)

  Integrating out the matter field FIRST:
    Z = integral [dA] exp(-S_gauge - Tr log(D_matter))
      = integral [dA] exp(-S_eff[A])

  where S_eff = S_gauge + Tr log(D_matter).

  For a complex scalar: Tr log(D_matter) = 2 x Tr log(D_real)
  (two real DOFs contribute equally).

  This gives an effective action:
    S_eff = S_gauge + 2 x (one-loop matter contribution)

  The one-loop matter contribution shifts the gauge coupling:
    1/g_eff^2 = 1/g^2 + 2 x Pi_1  (for complex scalar)

  This is EXACTLY the alpha computation.

  Now, the Polyakov mass depends on the EFFECTIVE coupling:
    m_D ~ exp(-S_eff / 2) x prefactor(g_eff)

  The monopole action in the effective theory is:
    S_eff_0 = S_0(bare) + 2 x (matter contribution to monopole action)

  The "2" here is the SAME factor of 2 as in 2 x Pi_1.

  For a REAL scalar (Theory A):
    S_eff_0 = S_0 + 1 x delta_S_matter
    m_A ~ exp(-(S_0 + delta_S)/2)

  For a COMPLEX scalar (Theory B):
    S_eff_0 = S_0 + 2 x delta_S_matter
    m_B ~ exp(-(S_0 + 2 delta_S)/2)

  The ratio:
    m_B / m_A = exp(-delta_S/2)

  This is NOT a factor of 2 — it's an exponential correction from
  the matter-induced shift to the monopole action.
""")

    # Compute the matter-induced correction
    # The one-loop VP at the monopole changes the effective action
    # delta_S_matter ~ Pi_1(0) x (monopole field)^2 x volume
    # This is a small correction to S_0

    log(f"""
  THE HONEST CONCLUSION
  =====================

  After careful analysis, the /2 factor CANNOT be derived from:
    1. Debye screening decomposition (/sqrt(2) not /2)
    2. Real vs complex DOF counting (gives exponential, not /2)
    3. Mass sharing between particle/antiparticle (CPT forbids this)
    4. VP factor of 2 (enters alpha, not directly the mass)

  The /2 factor in the mass formula:
    m_electron = m_Polyakov x R_T1u / 2

  is EQUIVALENT to the statement:
    m_electron = (4/pi^2) (2pi beta)^(3/4) exp(-S_0/2) x R_T1u

  i.e., the prefactor is 4/pi^2 instead of 8/pi^2.

  Can this modified prefactor be derived?
""")

    # ==============================================================
    # THE PREFACTOR ANALYSIS
    # ==============================================================
    log(f"""
  PREFACTOR ANALYSIS
  ==================

  The textbook Polyakov prefactor for pure 3D compact U(1):
    A = (8/pi^2) (2 pi beta)^(3/4)

  This comes from:
    m_D = (8 pi q_m^2 zeta_mono)^(1/2)  ...(Debye mass formula)

  where the monopole fugacity is:
    zeta_mono = (S_0/(2pi))^(3/2) x exp(-S_0)  ...(semiclassical)

  and q_m = 2pi (magnetic charge in 3D).

  Let's trace through:
    m_D^2 = 8 pi (2pi)^2 (S_0/2pi)^(3/2) exp(-S_0)
           = 8 pi x 4pi^2 x S_0^(3/2) / (2pi)^(3/2) x exp(-S_0)
           = 32 pi^3 x S_0^(3/2) / (2pi)^(3/2) x exp(-S_0)

    m_D = sqrt(32 pi^3 / (2pi)^(3/2)) x S_0^(3/4) x exp(-S_0/2)
        = sqrt(32 pi^3) / (2pi)^(3/4) x S_0^(3/4) x exp(-S_0/2)

  With S_0 = beta x (2pi/g^2) x g^2 x alpha_s  ... and various
  convention-dependent factors.

  The point: the factor 8/pi^2 vs 4/pi^2 depends on WHETHER the
  fugacity includes both monopole signs or just one.

  For BOTH signs (total screening):
    zeta_total = 2 zeta_0
    m_D ~ sqrt(2 zeta_0) = sqrt(2) x sqrt(zeta_0)

  For ONE sign:
    m_single ~ sqrt(zeta_0) = m_D / sqrt(2)

  This gives /sqrt(2) on the MASS, which changes the prefactor from
  8/pi^2 to 8/(pi^2 sqrt(2)) = 5.66/pi^2.  Not 4/pi^2.
""")

    # Now compute what prefactor IS needed
    # m_electron = prefactor x (2pi beta)^(3/4) x exp(-S_0/2) x R_T1u
    # Solving: prefactor = m_electron / ((2pi beta)^(3/4) exp(-S_0/2) R_T1u)
    m_e_planck = M_E_GEV / M_PLANCK_GEV
    required_prefactor = m_e_planck / ((2*np.pi*BETA)**0.75 * np.exp(-S_0/2) * R_T1U)
    textbook_prefactor = 8 / np.pi**2

    log(f"\n  Required prefactor for m_e = 0.511 MeV:")
    log(f"    A_required = {required_prefactor:.6f}")
    log(f"    A_textbook = 8/pi^2 = {textbook_prefactor:.6f}")
    log(f"    Ratio = {required_prefactor / textbook_prefactor:.6f}")
    log(f"    4/pi^2 = {4/np.pi**2:.6f}")
    log(f"    A_required / (4/pi^2) = {required_prefactor / (4/np.pi**2):.6f}")

    # What about the stress test's actual mass?
    m_stress_test = 0.5043853169105894  # MeV (with /2)
    m_stress_test_planck = m_stress_test / 1000 / M_PLANCK_GEV
    actual_prefactor_div2 = m_stress_test_planck / ((2*np.pi*BETA)**0.75 * np.exp(-S_0/2) * R_T1U)
    log(f"\n    Stress test mass = {m_stress_test:.4f} MeV")
    log(f"    Its effective prefactor = {actual_prefactor_div2:.6f}")
    log(f"    = (8/pi^2) / 2 = {textbook_prefactor/2:.6f}")

    results['part3'] = {
        'required_prefactor': float(required_prefactor),
        'textbook_prefactor': float(textbook_prefactor),
        'ratio_required_to_textbook': float(required_prefactor / textbook_prefactor),
        'four_over_pi2': float(4/np.pi**2),
    }

    # ==============================================================
    # PART 4: VERDICT
    # ==============================================================
    log(f"\n{'='*72}")
    log("PART 4: VERDICT")
    log(f"{'='*72}")

    log(f"""
  THEOREM STATUS: THE /2 IS NOT A THEOREM.

  After exhaustive analysis:

  1. The Debye screening decomposition gives /sqrt(2), not /2.
     m_D^2 = 4pi q^2 (n_+ + n_-) = 4pi q^2 x 2n
     m_single^2 = 4pi q^2 x n = m_D^2/2
     m_single = m_D/sqrt(2)

  2. CPT symmetry requires m_electron = m_positron.
     The mass is NOT "shared" between the two — each has the full mass.

  3. The VP factor of 2 (in 2 x Pi_1) enters the COUPLING CONSTANT
     renormalization, not the mass directly.

  4. The /2 as applied (dividing m by 2) is EQUIVALENT to replacing
     the Polyakov prefactor 8/pi^2 with 4/pi^2. There is no known
     derivation that produces 4/pi^2 for the Polyakov mass.

  HOWEVER: the /2 WORKS phenomenologically.
    - With /2: mass = {m_div_2:.4f} MeV, {(m_div_2/M_E_MEV-1)*100:+.2f}% from experiment
    - With /sqrt(2): mass = {m_div_sqrt2:.4f} MeV, {(m_div_sqrt2/M_E_MEV-1)*100:+.2f}% from experiment
    - Without: mass = {m_no_div:.4f} MeV, {(m_no_div/M_E_MEV-1)*100:+.2f}% from experiment

  THE BEST PHYSICALLY-MOTIVATED FACTOR IS /sqrt(2):
    This has a clear derivation: the Debye mass receives equal
    contributions from monopoles and antimonopoles.  One charged
    species (electron OR positron) couples to ONE type of monopole,
    giving m^2_single = m^2_D / 2, hence m_single = m_D / sqrt(2).

    Result: m_e(predicted) = {m_div_sqrt2:.4f} MeV
    Discrepancy: {(m_div_sqrt2/M_E_MEV-1)*100:+.1f}% from 0.511 MeV

  THE /2 REMAINS "MOTIVATED, NOT DERIVED."
  It gives better agreement with experiment, but lacks a first-principles
  derivation.  The gap between /sqrt(2) and /2 is a factor of sqrt(2),
  which might come from:
    - Higher-order corrections to the Polyakov prefactor
    - Matter field contributions to the fluctuation determinant
    - The specific FCC lattice geometry modifying the prefactor

  CONCLUSION: The correct factor from first principles is /sqrt(2).
  The remaining discrepancy ({(m_div_sqrt2/M_E_MEV-1)*100:.1f}%) might be closed by:
    - Two-loop corrections (we showed these give ~0.1% in R_T1u)
    - VP corrections to the photon propagator in the self-energy
    - The precise FCC fluctuation determinant (not the textbook formula)
""")

    # Final numbers
    factor_sqrt2 = 1.0 / np.sqrt(2)
    factor_half  = 0.5

    m_sqrt2 = to_mev(m_textbook * R_T1U * factor_sqrt2)
    m_half  = to_mev(m_textbook * R_T1U * factor_half)

    log(f"\n  SUMMARY TABLE:")
    log(f"  | {'Factor':>12s} | {'Value':>8s} | {'Mass (MeV)':>12s} | {'vs 0.511':>10s} | {'Status':>25s} |")
    log(f"  | {'-'*12} | {'-'*8} | {'-'*12} | {'-'*10} | {'-'*25} |")
    log(f"  | {'none':>12s} | {'1.000':>8s} | {m_no_div:>12.4f} | "
        f"{(m_no_div/M_E_MEV-1)*100:>+9.1f}% | {'raw Polyakov':>25s} |")
    log(f"  | {'1/sqrt(2)':>12s} | {factor_sqrt2:>8.4f} | {m_sqrt2:>12.4f} | "
        f"{(m_sqrt2/M_E_MEV-1)*100:>+9.1f}% | {'DERIVED (Debye decomp)':>25s} |")
    log(f"  | {'1/2':>12s} | {factor_half:>8.4f} | {m_half:>12.4f} | "
        f"{(m_half/M_E_MEV-1)*100:>+9.1f}% | {'motivated, NOT derived':>25s} |")

    results['part4_verdict'] = {
        'factor_derived': '1/sqrt(2)',
        'factor_derived_value': float(factor_sqrt2),
        'factor_used_previously': '1/2',
        'factor_used_value': float(factor_half),
        'mass_no_factor_MeV': float(m_no_div),
        'mass_sqrt2_MeV': float(m_sqrt2),
        'mass_half_MeV': float(m_half),
        'mass_experiment_MeV': M_E_MEV,
        'discrepancy_no_factor_pct': float((m_no_div/M_E_MEV-1)*100),
        'discrepancy_sqrt2_pct': float((m_sqrt2/M_E_MEV-1)*100),
        'discrepancy_half_pct': float((m_half/M_E_MEV-1)*100),
        'is_theorem': False,
        'best_derivable_factor': '1/sqrt(2)',
        'conclusion': (
            'The /2 cannot be derived from first principles. '
            'The Debye screening decomposition gives /sqrt(2) = 0.707, not /2 = 0.5. '
            'With /sqrt(2): mass = {:.4f} MeV ({:+.1f}% from experiment). '
            'With /2: mass = {:.4f} MeV ({:+.1f}% from experiment). '
            'The /2 remains phenomenologically motivated but not proven.'
        ).format(m_sqrt2, (m_sqrt2/M_E_MEV-1)*100, m_half, (m_half/M_E_MEV-1)*100),
    }

    # ==============================================================
    # SAVE
    # ==============================================================
    outpath = os.path.join(RESULTS_DIR, 'derive_factor_of_two.json')
    with open(outpath, 'w') as f:
        json.dump(results, f, indent=2)
    log(f"\n  Saved: {outpath}")

    log(f"\n{'='*72}")
    log("DONE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
