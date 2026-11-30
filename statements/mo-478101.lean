import Mathlib

/-!
# On mollifiers acting between L^2 and Sobolev spaces

Source: https://mathoverflow.net/questions/478101
Credit: @ogaarden

Setting of the source. For dimension `n >= 1`, consider the finite lattices in `R^n`

  `L_k = [-k, k]^n ∩ 2^(-k) Z^n` (`k = 1, 2, 3, ...`),

and fix `s > n / 2` so that functions in `H^s(R^n)` have continuous representatives.
Let `S_k = { f in H^s(R^n) : f(x) = 0 for all x in L_k }`.
The question asks: does there exist a sequence of mollifiers `J_k : L^2(R^n) -> H^s(R^n)`
(given by convolution with smooth compactly supported functions converging weakly to the
Dirac delta at `0`) such that the orthogonal projections in `L^2(R^n)` onto the
preimages `J_k^(-1)(S_k)` converge strongly to `0`?

Translation notes.

* We work in complex `L^2(R^n, C)` (`L2 n := Lp ℂ 2 volume`) so that Mathlib's `L^2`
  Fourier transform `𝓕` applies directly, and represent the Sobolev condition `f in H^s(R^n)`
  as `MemLp (fun ξ => (1 + ‖ξ‖^2)^(s/2) * (𝓕 f) ξ) 2 volume` (`MemHs s f`).
* Since `s > n / 2`, every `f in H^s(R^n)` has a continuous representative `fc`; because
  Lebesgue measure on `R^n` assigns positive measure to nonempty open sets, a continuous
  representative is unique if it exists, so point evaluation `fc x = 0` on `L_k` is
  well-defined (`vanishingSubspace`).
* A mollifier `J_k` is represented as a continuous linear operator `L2 n ->L[ℂ] L2 n` whose
  action agrees a.e. with convolution by a smooth (`ContDiff ℝ ∞`) compactly supported
  real function `ρ k : Space n -> ℝ`, where `k : ℕ` corresponds to index `k + 1 >= 1`
  (`L_{k+1}`), and `(ρ k)` tends weakly to the Dirac delta against every bounded
  continuous function.
* Because `J_k` maps continuously into `H^s(R^n)` (or equivalently convolution with `ρ k`
  yields pointwise evaluations as continuous linear functionals on `L^2`), `J_k^(-1)(S_{k+1})`
  is a closed subspace `K k : ClosedSubmodule ℂ (L2 n)`, and `starProjection` gives the
  orthogonal projection onto it in `L^2(R^n)`.
-/

namespace OMA.S_mo_478101

open Filter MeasureTheory Set
open scoped ContDiff FourierTransform Topology

noncomputable section

/-- Euclidean space `R^n`. -/
abbrev Space (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- Complex Hilbert space `L^2(R^n)`. -/
abbrev L2 (n : ℕ) := Lp ℂ 2 (volume : Measure (Space n))

/-- The finite lattice `L_k = [-k, k]^n ∩ 2^(-k) Z^n`. -/
def lattice (n k : ℕ) : Set (Space n) :=
  {x | ∀ i : Fin n, |x i| ≤ (k : ℝ) ∧ ∃ m : ℤ, x i = (2 : ℝ) ^ (-(k : ℤ)) * (m : ℝ)}

/-- Membership in the Sobolev space `H^s(R^n)` via the `L^2` Fourier transform weight
`(1 + |ξ|^2)^(s/2)`. -/
def MemHs {n : ℕ} (s : ℝ) (f : L2 n) : Prop :=
  MemLp (fun ξ : Space n => (((1 + ‖ξ‖ ^ 2) ^ (s / 2) : ℝ) : ℂ) * (𝓕 f) ξ) 2 volume

/-- The closed subspace `S_k = { f in H^s(R^n) : f(x) = 0 for all x in L_k }`, expressed
via the unique continuous representative `fc` of `f`. -/
def vanishingSubspace {n : ℕ} (s : ℝ) (k : ℕ) : Set (L2 n) :=
  {f : L2 n | MemHs s f ∧
    ∃ fc : Space n → ℂ, Continuous fc ∧ (⇑f : Space n → ℂ) =ᵐ[volume] fc ∧
      ∀ x ∈ lattice n k, fc x = 0}

/-- Convolution `(ρ * g)(x) = ∫ y, ρ(x - y) g(y) dy`. -/
def convFun {n : ℕ} (ρ : Space n → ℝ) (g : L2 n) (x : Space n) : ℂ :=
  ∫ y : Space n, ((ρ (x - y) : ℝ) : ℂ) * g y

/-- The source's question: for all `n >= 1` and `s > n / 2`, there exists a sequence of
smooth compactly supported mollifiers converging weakly to `δ_0` such that convolution acts
from `L^2(R^n)` into `H^s(R^n)` and the orthogonal projections onto `J_k^(-1)(S_{k+1})`
converge strongly to `0` in `L^2(R^n)`. -/
theorem main :
    ∀ (n : ℕ), 1 ≤ n → ∀ (s : ℝ), (n : ℝ) / 2 < s →
      ∃ (ρ : ℕ → Space n → ℝ) (J : ℕ → L2 n →L[ℂ] L2 n) (K : ℕ → ClosedSubmodule ℂ (L2 n)),
        (∀ k, ContDiff ℝ ∞ (ρ k)) ∧
        (∀ k, HasCompactSupport (ρ k)) ∧
        (∀ φ : BoundedContinuousFunction (Space n) ℝ,
          Tendsto (fun k => ∫ x, ρ k x * φ x) atTop (𝓝 (φ 0))) ∧
        (∀ k g, (⇑(J k g) : Space n → ℂ) =ᵐ[volume] convFun (ρ k) g) ∧
        (∀ k g, MemHs s (J k g)) ∧
        (∀ k, (K k : Set (L2 n)) = (J k) ⁻¹' vanishingSubspace s (k + 1)) ∧
        (∀ g : L2 n, Tendsto (fun k => (K k).toSubmodule.starProjection g) atTop (𝓝 0)) := by
  sorry

end

end OMA.S_mo_478101
