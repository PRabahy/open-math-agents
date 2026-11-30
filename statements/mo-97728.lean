import Mathlib

/-!
# Can a non-amenable group have a 'centrally invariant mean'?

Source: https://mathoverflow.net/questions/97728
Credit: @PRabahy

Let `G` be a countable discrete group and `f ∈ ℓ^∞(G)`. The question says that `f` has a centrally
invariant mean if there is a finitely additive probability measure `μ` on `G × G` with
`∫ f(xgy) dμ(x,y) = ∫ f(xy) dμ(x,y)` for all `g ∈ G`.

Question 1 (the question of the title): assume that every `f` has a centrally invariant mean.
Must `G` be amenable?

Integration against a finitely additive probability measure on all subsets of a set `X` is exactly
a mean on `ℓ^∞(X)`: a linear functional that is nonnegative on nonnegative functions and sends the
constant function `1` to `1` (and every mean arises from a unique such measure). So means are used
for both the centrally invariant measure and amenability. `ℓ^∞` is taken real-valued: the source
works with finitely additive probability measures, and the result its remark relies on (Moore,
arXiv:1106.3127, Theorem 1.3) is about subsets, i.e. `{0,1}`-valued functions. A mean's values on
unbounded functions play no role. Amenability is the existence of a
left-invariant mean on `ℓ^∞(G)`.

`main` states the positive answer to Question 1; a non-amenable countable group in which every
bounded function has a centrally invariant mean would refute it. The source's Question 2, a
stronger auxiliary question whose positive answer implies a positive answer to Question 1, is not
part of this statement.
-/

namespace OMA.S_mo_97728

/-- `f` is bounded, i.e. `f ∈ ℓ^∞(X)` (real-valued). -/
def IsBounded {X : Type} (f : X → ℝ) : Prop :=
  ∃ C : ℝ, ∀ x, |f x| ≤ C

/-- A mean on `ℓ^∞(X)`: linear and nonnegative on bounded functions, and `1` on the constant
function `1`. Equivalently, integration against a finitely additive probability measure defined
on all subsets of `X`. -/
def IsMean {X : Type} (m : (X → ℝ) → ℝ) : Prop :=
  (∀ f g : X → ℝ, IsBounded f → IsBounded g → m (f + g) = m f + m g) ∧
  (∀ (c : ℝ) (f : X → ℝ), IsBounded f → m (c • f) = c * m f) ∧
  (∀ f : X → ℝ, IsBounded f → (∀ x, 0 ≤ f x) → 0 ≤ m f) ∧
  m (fun _ => 1) = 1

/-- `f` has a centrally invariant mean: some mean `m` on `ℓ^∞(G × G)` satisfies
`m((x, y) ↦ f(x g y)) = m((x, y) ↦ f(x y))` for every `g ∈ G`. -/
def HasCentrallyInvariantMean {G : Type} [Group G] (f : G → ℝ) : Prop :=
  ∃ m : (G × G → ℝ) → ℝ, IsMean m ∧
    ∀ g : G, m (fun p => f (p.1 * g * p.2)) = m (fun p => f (p.1 * p.2))

/-- `G` is amenable: there is a left-invariant mean on `ℓ^∞(G)`. -/
def Amenable (G : Type) [Group G] : Prop :=
  ∃ m : (G → ℝ) → ℝ, IsMean m ∧
    ∀ (g : G) (f : G → ℝ), IsBounded f → m (fun x => f (g * x)) = m f

/-- Question 1: a countable discrete group in which every bounded function has a centrally
invariant mean is amenable. -/
theorem main : ∀ (G : Type) [Group G] [Countable G],
    (∀ f : G → ℝ, IsBounded f → HasCentrallyInvariantMean f) → Amenable G := by
  sorry

end OMA.S_mo_97728
