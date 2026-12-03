import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
Contrôles algébriques partiels du projet radial-model.
Ils ne formalisent ni la variation de l'action, ni les équations d'Einstein,
ni les trajectoires nulles complètes, ni une validation observationnelle.
Les équations physiques utilisées comme hypothèses restent explicitement telles.
-/

namespace RadialModel

/-- Norme du flot comobile dans la carte radiale de FLRW plat (c = 1). -/
theorem radial_flow_norm (H R : ℝ) :
    (-1 + H^2 * R^2) + 2 * (-H*R) * (H*R) + (H*R)^2 = -1 := by
  ring

/-- Le champ de vitesse relatif ne dépend pas de l'origine choisie. -/
theorem relative_hubble_velocity (H x y origin : ℝ) :
    H * (x-origin) - H * (y-origin) = H*(x-y) := by
  ring

/-- Accélération positive avec H décroissant : identité cinématique donnée. -/
theorem acceleration_and_decreasing_H (A H Hdot : ℝ)
    (identity : Hdot = A-H^2) :
    (0 < A ∧ Hdot < 0) ↔ (0 < A ∧ A < H^2) := by
  constructor
  · intro h
    constructor
    · exact h.1
    · linarith [h.2]
  · intro h
    constructor
    · exact h.1
    · linarith [h.2]

/-- Une longueur et sa règle dilatées du même facteur ont le même rapport. -/
theorem common_dilation_ratio (s length ruler : ℝ) (hs : s ≠ 0) :
    (s*length)/(s*ruler) = length/ruler := by
  exact mul_div_mul_left length ruler hs

/-- Annulation du changement conforme dans le redshift spectroscopique. -/
theorem spectroscopic_redshift (Co Ce ao ae : ℝ)
    (hCe : Ce ≠ 0) (hae : ae ≠ 0) :
    (Co*ao)/(Ce*ae) = (Co/Ce)*(ao/ae) := by
  field_simp

/-- La contribution conforme pure donne Phi+Psi=0 au premier ordre. -/
theorem conformal_lensing_potential (phi : ℝ) : phi + (-phi) = 0 := by
  ring

/-- Rapport PPN pour la normalisation canonique du champ utilisée ici. -/
theorem scalar_tensor_gamma_identity (beta : ℝ) :
    (1-2*beta^2)/(1+2*beta^2)-1 = -4*beta^2/(1+2*beta^2) := by
  have hd : (1:ℝ)+2*beta^2 ≠ 0 := by positivity
  field_simp
  ring

/-- La borne PPN implique une borne sur le rapport force scalaire/tensorielle.
    epsilon est une tolérance fournie, pas une mesure prouvée par Lean. -/
theorem scalar_force_bound (beta epsilon : ℝ)
    (he2 : epsilon < 2)
    (hobs : 4*beta^2/(1+2*beta^2) ≤ epsilon) :
    2*beta^2 ≤ epsilon/(2-epsilon) := by
  have hden : 0 < (1:ℝ)+2*beta^2 := by positivity
  have hden2 : 0 < 2-epsilon := by linarith
  have hcross := (div_le_iff₀ hden).mp hobs
  apply (le_div_iff₀ hden2).mpr
  nlinarith

/-- Un rebond en FLRW plat est impossible sous l'équation NEC indiquée.
    Cela ne vise pas un cadre Jordan à couplage non minimal ni k=+1. -/
theorem no_flat_NEC_bounce (M rho pressure Hdot : ℝ)
    (hM : 0 < M) (hNEC : 0 ≤ rho+pressure)
    (equation : 2*M^2*Hdot = -(rho+pressure)) :
    ¬ 0 < Hdot := by
  intro hpos
  have hp : 0 < 2*M^2*Hdot := by positivity
  linarith

/-- Une équation de Raychaudhuri sans cisaillement/vorticité fixe A.
    L'équation différentielle elle-même est ici une hypothèse. -/
theorem raychaudhuri_interface (A H Hdot RicciUU : ℝ)
    (kinematic : A = Hdot+H^2)
    (raychaudhuri : 3*Hdot = -3*H^2-RicciUU) :
    A = -RicciUU/3 := by
  linarith

/-- Determinant cinetique apres changement de cadre, coefficients fournis.
    Ce calcul n'etablit pas l'origine microscopique de ces coefficients. -/
theorem induced_kinetic_determinant (f p zs zq : ℝ) (hf : f ≠ 0) :
    (6+zs/f)*(zq/f+(3/2:ℝ)*(p/f)^2)-(3*p/f)^2 =
    6*zq/f+zs*zq/f^2+3*zs*p^2/(2*f^3) := by
  field_simp
  ring

/-- Corollaire PPN algebrique, sous la formule et les hypotheses physiques
    donnees dans le manuscrit, hors du point de cinetique degeneree. -/
theorem induced_scalar_ppn_obstruction (f zs : ℝ) (hf : 0 < f) (hz : 0 < zs) :
    -4*(f/zs+(1/6:ℝ))/(1+2*(f/zs+(1/6:ℝ))) ≤ -(1/2:ℝ) := by
  have hx : 0 ≤ f/zs := le_of_lt (div_pos hf hz)
  have hd : 0 < (1:ℝ)+2*(f/zs+(1/6:ℝ)) := by linarith
  apply (div_le_iff₀ hd).mpr
  nlinarith

#print axioms radial_flow_norm
#print axioms relative_hubble_velocity
#print axioms acceleration_and_decreasing_H
#print axioms common_dilation_ratio
#print axioms spectroscopic_redshift
#print axioms conformal_lensing_potential
#print axioms scalar_tensor_gamma_identity
#print axioms scalar_force_bound
#print axioms no_flat_NEC_bounce
#print axioms raychaudhuri_interface
#print axioms induced_kinetic_determinant
#print axioms induced_scalar_ppn_obstruction

end RadialModel
