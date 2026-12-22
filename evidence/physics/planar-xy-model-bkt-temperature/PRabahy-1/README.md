# T_c of the square-lattice XY model is at least 0.569692174157

**Claim:** T_c ∈ [0.569692174157, 5673/5000].

The upper end is the Aizenman–Simon comparison that the problem statement allows. The new part is the lower end. The best lower end I found among the open contributions was 0.485857797968 (qadmium, #334926).

Write I_n for the modified Bessel functions and, for couplings 0 < β ≤ J,

    u(n) = I_|n|(β)/I₀(β),  ρ_n = u(n+1)/u(n),  r = ρ₀ = u(1),
    s(n) = I_|n|(J)/I₀(J),  τ_n = s(n+1)/s(n),  s₁ = τ₀ = s(1)      (n ≥ 0).

> **Theorem.** Let 0 < β ≤ J satisfy
>
> - (C1) r² + r s₁ ≥ 1
> - (C2) min(1, r/τ_{n−1}) + ρ_n min(r, τ_n) ≥ 1 for n = 1, 2
> - (C3) ρ₁ ≥ s(3) and τ₂τ₃ ≤ 2/3
> - (C4) ρ₁ ≥ τ₁/2
> - (C5) τ₂ ≤ r
> - (C6) min(1, r/τ₁) + min(ρ₂/r, r/s₁, ρ₁/τ₁, ρ₂/τ₂, ρ₂ s(1)/s(4)) ≥ 1.
>
> Then for no β' > β is ⟨σ₀·σ_x⟩_{β'} bounded by C·exp(−c|x|). Hence β_c ≤ β and T_c ≥ 1/β.

`run.py` verifies C1–C6 in exact rational arithmetic at β = 1/0.569692174157 = 1.7553339…, J = 4.411361558752. Only C1 and C2 for n = 1 are close to equality. The proof uses no other numerical input.

**What is new.** The chain "exponential decay ⇒ second moment bound for dual heights ⇒ infinite cluster of heights ≤ 0 and, by symmetry, of heights ≥ 0 ⇒ contradiction by four arms" is taken from #334926 (see Section 9). There every three-site cell gets one colour, which costs the condition r² ≥ 1/2, and the colours have to satisfy the FKG inequality. Here:

1. FKG and the uniqueness of the infinite cluster are used only for the law of (heights, minus links) and for its mirror image, the law of (heights, plus links). These two laws are coupled afterwards, and the coupling only has to be *non-crossing*. It need not be FKG, monotone or translation invariant.
2. A cell may then contain minus links and plus links at the same time, if this creates no crossing at a site. This is arranged cell by cell, in the order of x₁+x₂.
3. All bonds of Z² are kept. Each vertex is split into two vertices joined by a bond of finite strength J, which is a free parameter.
4. The four-arm argument needs no rotation or reflection symmetry of the lattice.

For J → ∞, C1 alone would read r² + r ≥ 1. The other conditions keep J finite.

## 1. The split lattice and dual heights

For a finite graph with couplings J_e ≥ 0 let ⟨·⟩ be the XY state with density ∝ ∏_e exp(J_e cos(φ_x − φ_y)). By Ginibre's inequality every ⟨cos(φ_x − φ_y)⟩ is nondecreasing in every J_e.

Replace each v ∈ Z² by two vertices a_v, b_v joined by a bond of coupling J. The bonds of Z² from v to the left and down are attached to a_v, those to the right and up to b_v. They keep a coupling β. The new graph G is planar and every vertex has degree three. If the coupling of the bonds a_v b_v is sent to ∞ on a finite graph, φ_{a_v} = φ_{b_v} is enforced and the XY model on the corresponding piece of Z² appears. So:

**(1.1)** If the Z²-bonds of a finite piece of G have couplings ≤ β' and the bonds a_v b_v have arbitrary finite couplings, then the two-point function between a vertex over v and a vertex over v' is at most ⟨σ_v·σ_{v'}⟩_{β'}, the infinite-volume free state on Z².

The faces of G correspond to the faces of Z². Index them by y ∈ Z², with e₁, e₂ the unit vectors. The dual graph T of G has the edges {y,y+e₁}, {y,y+e₂} (dual to Z²-bonds) and {y+e₁,y+e₂} (dual to the bonds a_v b_v). It is a triangular lattice. The six edges at a site v point, in cyclic order, to

    +e₁, +e₂, −e₁+e₂, −e₁, −e₂, +e₁−e₂.                                   (1.2)

The vertices a_v correspond to the triangles c_y = {y, y+e₁, y+e₂}, called **cells**. In c_y the site y is the *corner*, y+e₂ the *N-end* and y+e₁ the *E-end*. Every bond of G has exactly one end of type a, so every edge of T lies in exactly one cell. Every site v lies in exactly three cells: it is the corner of c_v, the E-end of c_{v−e₁} and the N-end of c_{v−e₂}. The edges of these cells at v are, in the order (1.2): two edges of c_v, two edges of c_{v−e₁}, two edges of c_{v−e₂}. So each cell occupies one *sector* of consecutive edges at v.

Let H ⊂ Z² be a finite box and let Λ_H be the graph of all bonds of G whose dual edge meets H. Expand exp(K cos θ) = Σ_n I_n(K)e^{inθ} on every bond and integrate over the angles. What remains are integer currents n_e without sources, and these are the differences of heights h on the two sides of the bonds, with h = 0 off H. So the dual model is the probability measure

    μ_H(h) = Z⁻¹ ∏_{cells c} F(h_c),   F(h) = u(h_C − h_N) u(h_C − h_E) s(h_N − h_E),   h = 0 off H,   (1.3)

on h : Z² → Z, where C, N, E denote corner, N-end and E-end. It is invariant under h → −h.

**Bessel facts.** (B1) *n/(n+1) · ρ_{n−1} ≤ ρ_n < ρ_{n−1} for n ≥ 1.* In I_a(x)I_b(x) = Σ_k (a+b+2k)!/(k!(a+k)!(b+k)!(a+b+k)!)·(x/2)^{a+b+2k} the coefficients for (n−1,n+1) are those for (n,n) times (n+k)/(n+k+1). So n/(n+1)·I_n² ≤ I_{n−1}I_{n+1} < I_n².
(B2) *ρ_n ≤ τ_n for all n if β ≤ J.* Let ρ(x) = I_{n+1}(x)/I_n(x). The recurrences give ρ' = 1 − ρ² − (2n+1)ρ/x. As x → 0, ρ ~ x/(2n+2) and ρ' → 1/(2n+2) > 0. At a first zero x₀ of ρ' we would have ρ'' = (2n+1)ρ/x₀² > 0, but ρ' > 0 before x₀ forces ρ''(x₀) ≤ 0. So ρ' > 0 everywhere.
The same bounds as (B1) hold for τ. All ρ_n, τ_n lie in (0,1), and u, s are log-concave on Z and strictly decreasing in |n|.

## 2. Exponential decay bounds the second moment of height sums

**Lemma 1.** Suppose ⟨σ₀·σ_x⟩_{β'} ≤ Ce^{−c|x|} for some β' > β. Then there is K such that E_H[(Σ_{f∈S}h_f)²] ≤ K|S| for all boxes H and all finite S ⊂ Z².

*Proof* (as in #334926, for unequal couplings). C, c denote positive constants independent of H that may change. Let K_e ∈ {β,J} be the coupling of the bond e of Λ = Λ_H, and g(a,b) the two-point function on Λ.

*Arrows.* exp(K_e cos θ) = Σ_{p,q}(K_e/2)^{p+q}/(p!q!)·e^{i(p−q)θ}, so n_e is the number p of arrows along e in one direction minus the number q in the other. Take two independent copies and draw all arrows on the same bonds, each with a copy label 1 or 2. Number the N_e arrows on e and give e the weight (K_e/2)^{N_e}/N_e!. The N_e!/(p₁!q₁!p₂!q₂!) numberings of given counts reproduce the product weight. The constraint is that at every vertex and for each copy as many arrows enter as leave.

*Loops.* At every vertex v match the d_v entering with the d_v leaving arrows by a uniform random bijection that ignores labels. The arrows form closed loops. *Flipping* a loop reverses its arrows and exchanges their labels. If an entering arrow with label l is matched at v with a leaving arrow with label l', this pair contributes 1{l'=1} − 1{l=1} to (out − in) of copy 1 before the flip and 1{l=2} − 1{l'=2}, the same number, after it. The same holds for copy 2. So flips preserve constraints, weights and all d_v, and given everything else the orientations of the loops are independent and fair.

The sum of the two currents through e is the sum of the signs of the arrows on e. The copies are independent and centred. So for e ≠ e', 2|E n_e n_{e'}| is at most the expected number of pairs (arrow on e, arrow on e') on a common loop. Choose ends a of e and b of e' with a ≠ b. A *passage* through a is a matched pair at a. It contains at most two arrows of e, and every arrow of e lies in one passage through a. Hence 2|E n_e n_{e'}| ≤ 4 E V, where V is the number of pairs (passage through a, passage through b) on a common loop.

*Partial flips.* Given such a pair, flip only the part of the loop from the passage at b to the passage at a. All other vertices are unaffected. At a one entering arrow becomes a leaving arrow with the other label, so out − in becomes 1 at a in both copies, and −1 at b in both copies. These are the configurations of g(a,b)². In the new configuration let D_a be the number of arrows leaving a and D_b the number entering b, so D_a = d_a+1, D_b = d_b+1. All arrows at a are matched except two leaving ones, which leaves D_a!/2 partial matchings; similarly at b. The two paths that start from the unmatched arrows at a end at b, and one of them is the flipped piece. Every triple (new configuration, partial matching, choice of one of the two paths) arises exactly once. The old matchings at a, b had probability 1/(d_a!d_b!). With E_ab the law of two independent copies with source a and sink b,

    E V = 2 g(a,b)² E_ab[(D_a!/2)/(D_a−1)! · (D_b!/2)/(D_b−1)!] = ½ g(a,b)² E_ab[D_a D_b].

*Moments.* Let κ = β'/β > 1 and let N be the number of arrows of both copies on the at most six bonds at a or b. Then D_aD_b ≤ N² ≤ Cκ^N, and g(a,b)²E_ab[κ^N] = (Z'g'(a,b)/Z)², where Z', g' belong to the model in which the couplings of these bonds are multiplied by κ. In it Z²-bonds have couplings ≤ β' and the others are finite, so g'(a,b) ≤ Ce^{−c|a−b|} by (1.1), while Z'/Z ≤ exp(6(κ−1)J). The same computation without source bounds E n_e². So |E n_e n_{e'}| ≤ Ce^{−c·dist(e,e')}.

*Rays.* For a direction w among the six in (1.2), h_f = Σ_{i≥0}(h_{f+iw} − h_{f+(i+1)w}), and each difference is ±n_e for the crossed bond e, or 0 off H. Embed T as the regular triangular lattice. Given f, g let w be a direction that makes an angle ≤ 30° with f − g, and use the ray from f in direction w and the ray from g in direction −w. The i-th bond of the first and the j-th bond of the second have distance ≥ c(|f−g|+i+j) − C. Summation gives |E h_f h_g| ≤ Ce^{−c|f−g|}, and summation over f,g ∈ S gives the lemma. ∎

## 3. Reflection at height 1/2

Fix a cell with sites 1,2,3 (any numbering) and pair weights w_{ij} ∈ {u,s}. Write h_i = ½ + σ_ik_i with σ_i = ±1, k_i ∈ {½, 3/2, …}; σ_i = −1 means h_i ≤ 0. For fixed k the weight F depends only on which signs agree. For {i,j,l} = {1,2,3} put

    x_l = w_{ij}(k_i+k_j)/w_{ij}(k_i−k_j) ∈ (0,1).

Relative to its value A when all signs agree, F equals B_l := x_ix_j when only the sign of l differs from the two others. Put d = min(B₁,B₂,B₃). If B_i = d, then x_i is a largest of the x's.

**Lemma 2.** 1 + 2d ≥ B₁+B₂+B₃. *Proof.* If d = B₁, the claim is 1 + x₂x₃ − x₁(x₂+x₃) ≥ 0, and the left side is ≥ (1−x₂)(1−x₃). ∎

So F/A = Σ_π λ_k(π)·1{σ constant on the blocks of π} over the partitions π of the cell, with

    λ(separate) = d,  λ({i,j} together, l alone) = B_l − d,  λ(all together) = 1 − B₁ − B₂ − B₃ + 2d ≥ 0.

Take the joint law of (k,σ,(π_c)) with weight ∏_c A·λ_k(π_c)·1{σ constant on blocks}, and h = 0 off H. Its height marginal is μ_H, and given h the π_c are independent. Sites of a cell in one block of π_c are *linked*.

**Lemma 3.** Let S ⊂ H be finite. The probability that no site of S is joined by a chain of links to a site off H is at most 4E_H[(Σ_{f∈S}h_f)²]/|S|². *Proof.* Given k and all partitions, the classes generated by links that contain no site off H have independent fair signs. On the event, all classes that meet S are of this kind, so Σ_S h = |S|/2 + Y with Y symmetric, and the conditional second moment is ≥ |S|²/4. ∎

If a site is joined to a site off H by links, σ = −1 along the chain, so all its heights are ≤ 0.

**The true law of minus links.** Given h_c, let L°(h_c) be the law of the partition π_c with links between sites of height ≥ 1 erased. If at most one height is ≤ 0, it is the trivial partition. If all heights are ≤ 0, it is λ_k. If exactly the heights at j,l are ≤ 0 and h_i ≥ 1, then F = A·B_i and j,l are linked with probability 1 − d/B_i = 1 − min(1, R_j, R_l), where R_j = B_j/B_i and R_l = B_l/B_i. Here R_j is the factor by which F changes if h_j is replaced by 1 − h_j. With m_j = −h_j, m_l = −h_l ≥ 0 and n = h_i ≥ 1,

    R_j = [w_{jl}(1+m_j+m_l)/w_{jl}(m_j−m_l)] · [w_{ij}(n−1−m_j)/w_{ij}(n+m_j)].              (3.1)

## 4. The laws L⁻ and L⁺

For exactly two heights ≤ 0, L°(h) is not monotone in h. It is therefore replaced by an envelope. Define the law **L⁻(h)** of a partition of the cell:

- at most one height ≤ 0: the trivial partition;
- exactly h_j, h_l ≤ 0 and h_i ≥ 1: j,l are linked with probability q(h) = 1 − inf min(1,R_j,R_l), the infimum over 0 ≤ m_j ≤ −h_j, 0 ≤ m_l ≤ −h_l, n ≥ h_i in (3.1);
- all heights ≤ 0: the law λ_k.

Let L⁺(h) = L⁻(−h). Its blocks contain only sites with heights ≥ 0. Partitions are ordered by refinement (coarser is larger).

**Lemma 4.** (a) L°(h) is stochastically dominated by L⁻(h). (b) L⁻(h) is stochastically decreasing in each height. (c) Increasing functions of the partition are positively correlated under L⁻(h). (d) If at least two heights are ≤ 0, the trivial partition has positive probability; if all are ≤ 0, so has the one-block partition. If two sites have heights ≤ 0, their linking probability is positive when one of these heights is sufficiently negative, the other two heights being fixed.

*Proof.* (a) is clear. *Monotone x.* For i,j with heights −m, −m' ≤ 0, x = w(1+m+m')/w(m−m'). Lowering m ≥ 1 by one multiplies the numerator by 1/ω_{m+m'}, where ω_n = w(n+1)/w(n). The denominator is multiplied by 1/ω_{m−m'−1} ≤ 1/ω_{m+m'} if m > m', and decreases if m ≤ m'. So x increases when a height is raised within {≤ 0}.

*(b), all heights ≤ 0 before and after.* A nonempty up-set of partitions other than the whole set consists of the one-block partition and the partitions with block {i,j} for the pairs in some set 𝒮. Write l ∈ 𝒮 for the pair that omits l. Its probability is 1 − Σ_l B_l + 2d + Σ_{l∈𝒮}(B_l − d). For |𝒮| = 0,1,2,3 this is

    1 − ΣB + 2d;   1 − B_i − B_j + d;   1 − B_l;   1 − d

(l, or i and j, being the indices not in 𝒮). Let x_i be the largest x, so d = x_jx_l. The first is 1 − x_i(x_j+x_l) + x_jx_l, which is nonincreasing in x_i and in x_j, x_l ≤ x_i. In the second, B_i+B_j−d is the other of the two B's if one of them is d; otherwise it has the form x_M(x_a+x_b) − x_ax_b with x_M the largest, as in the first. The third and fourth are clear. All expressions are continuous where the order of the x's changes. So all are nonincreasing in the x's, hence decreasing in the heights.

*(b), third height from 0 to 1.* Let h_i go from 0 to 1 with h_j,h_l ≤ 0. The k's do not change. Before, j,l are in one block with probability 1 − B_j − B_l + d. After, L° links them with probability 1 − d/B_i, which is not larger: d/B_i ≥ B_j+B_l−d holds if d = B_i because 1 + d − B_j − B_l ≥ B_i − d = 0 by Lemma 2; if d = B_j it reads x_i/x_j ≥ x_ix_j; the case d = B_l is the same. Next, R_j and R_l are nondecreasing in n: with w = w_{ij}, w(n−1−m)/w(n+m) = 1/∏ω_t, where t runs over [m+1−n, m+n−1] if n ≤ m+1 and over [n−1−m, n+m−1] if n ≥ m+1. As n increases, the first range gains one index at each end, and all ω_t < 1; the second range has fixed length and moves up, and ω_t decreases in t. So the product decreases. So the L°-linking probability at any (m_j',m_l',n') in the infimum is at most that at (m_j',m_l',1), which is at most the probability that j,l share a block at heights (−m_j',−m_l',0), and by the first part at most that at (h_j,h_l,h_i) for every h_i ≤ 0. So q(h_j,h_l,n) is at most the probability that j,l share a block at (h_j,h_l,h_i), for all h_i ≤ 0 < n. Since after the change only the block {j,l} can occur, this is stochastic domination.

*(b), other cases.* If exactly two heights are ≤ 0 before and after, the infimum is taken over a smaller set after raising a height. If fewer than two are ≤ 0 afterwards, the partition is trivial.

*(c)* Only the case of three heights ≤ 0 needs a proof. Let U, V be up-sets with pair sets 𝒮, 𝒯. Put p = P(U∩V), y = P(U)−p, z = P(V)−p. The claim p ≥ (p+y)(p+z) is p(1−p−y−z) ≥ yz. Here y and z are sums of B_l − d over disjoint sets of l, and one of the three numbers B_l − d is 0. So the claim is trivial or, with d = B_i, y ≤ B_j − d and z ≤ B_l − d. Moreover p ≥ 1 − B_j − B_l + d and 1−p−y−z ≥ d. So it suffices that (1−B_j−B_l+d)d ≥ (B_j−d)(B_l−d), that is d ≥ B_jB_l = x_i²d. This holds.

*(d)* d > 0. In the infimum defining q only finitely many (m_j,m_l) occur, and R_j, R_l > 0 are nondecreasing in n, so q < 1. With x_i the largest, 1−ΣB+2d = 1 − x_i(x_j+x_l) + x_jx_l is bilinear in (x_j,x_l) ∈ [0,x_i]², with the values 1, 1−x_i², 1−x_i², 1−x_i² at the corners, so it is > 0. Finally let m_j → ∞ with m_l, n fixed. In R_l = [w_{jl}(1+m_j+m_l)/w_{jl}(m_j−m_l)]·[w_{il}(n−1−m_l)/w_{il}(n+m_l)] the second factor is fixed, and the first is a product of 2m_l+1 consecutive ω's with indices ≥ m_j−m_l, which tends to 0 because ω_t → 0. So R_l → 0 and q(h) ≥ 1 − R_l → 1. ∎

## 5. The non-crossing coupling of one cell

This is the only place where C1–C6 are used.

**Lemma 5.** Assume β ≤ J and C1–C6. For every h ∈ Z³ there is a coupling K_h of π⁻ ~ L⁻(h) and π⁺ ~ L⁺(h) such that almost surely

- (N1) no end (N-end or E-end) lies in a nontrivial block of π⁻ and in a nontrivial block of π⁺;
- (N2) if the corner C lies in a nontrivial block of π⁻ and in one of π⁺, then π⁻ has the block {C,E} and π⁺ has the block {C,N}.

A site in nontrivial blocks of both has height 0. Let p^± be the probability that π^± is nontrivial. If p⁻+p⁺ ≤ 1, there is a coupling in which at most one of π⁻, π⁺ is nontrivial, and we are done. This condition is symmetric under h → −h and, since F is symmetric under exchange of the ends, under N ↔ E. If no height is 0, or p⁻p⁺ = 0, any coupling works. So the following cases remain. Two general facts are used. For ℓ ≥ 1

    (5.1)  ρ_ℓ ≥ s(2ℓ+1),        (5.2)  ρ_ℓ s(1) ≥ ½ s(2ℓ).

For ℓ = 1 these are C3 and C4. From ℓ to ℓ+1 the left sides are multiplied by ρ_{ℓ+1}/ρ_ℓ ≥ (ℓ+1)/(ℓ+2) ≥ 2/3, and the right sides by τ_{2ℓ+1}τ_{2ℓ+2} and τ_{2ℓ}τ_{2ℓ+1}, which are ≤ τ₂τ₃ ≤ 2/3. Also, for a ≥ 0, b ≥ 1,

    (5.3)  ρ_a u(b−1−a) ≥ u(a+b).

Indeed u(a+b)/u(b−1−a) = ∏ρ_t, over the 2a+1 indices t from b−1−a if b ≥ a+1, and this is ≤ ∏_{t=0}^{2a}ρ_t ≤ ρ_a; if b ≤ a, t runs over [a+1−b, a+b−1], which contains a.

**Case A: h = (0,0,0).** Here x = (s₁ for the pair N,E; r for the two others), so B_C = r², B_N = B_E = r s₁, d = r² because r ≤ s₁. Both laws give probability r² to the trivial partition, r s₁ − r² to {C,N} and to {C,E}, 0 to {N,E}, and 1 − 2r s₁ + r² to one block. The pair (π⁻,π⁺) = ({C,E},{C,N}) is allowed. Give it the full mass m = r s₁ − r² of both blocks, and let otherwise at most one of the two partitions be nontrivial. This is possible if and only if m + 2(1 − r² − m) ≤ 1, that is r² + r s₁ ≥ 1, which is C1. (C1 with s₁ < 1 also gives r > ½, which is used below.)

**Case B: C has height 0, the ends have opposite signs.** By symmetry h_N = −ℓ, h_E = n with ℓ, n ≥ 1. In (3.1) for the pair {C,N}, with m_C = 0, m_N = ℓ', h_E = n',

    R_C = ρ_{ℓ'}/ρ_{n'−1},   R_N = ρ_{ℓ'} s(n'−1−ℓ')/s(n'+ℓ').

Let M(ℓ,n) be the infimum of min(1,R_C,R_N) over 0 ≤ ℓ' ≤ ℓ, n' ≥ n. Then p⁻ = 1 − M(ℓ,n) and, by symmetry, p⁺ = 1 − M(n,ℓ). We need M(ℓ,n) + M(n,ℓ) ≥ 1. We have R_C ≥ ρ_ℓ/ρ_{n−1}, and for R_N:

- (i) if ℓ' ≥ 1, n' ≥ ℓ'+1: s(n'+ℓ')/s(n'−1−ℓ') is a product of 2ℓ'+1 consecutive τ's, so ≤ s(2ℓ'+1), and R_N ≥ 1 by (5.1);
- (ii) if ℓ' = 0: R_N = r/τ_{n'−1} ≥ r/τ_{n−1};
- (iii) if n' ≤ ℓ': R_N = ρ_{ℓ'} s(ℓ'+1−n')/s(ℓ'+n').

*ℓ = n.* R_C ≥ n/(n+1) ≥ ½. In (ii) R_N ≥ r/s₁ > ½, since r > ½. (iii) occurs only for ℓ' = n' = n, where R_N = ρ_n s(1)/s(2n) ≥ ½ by (5.2). So M(n,n) ≥ ½.

*ℓ ≠ n.* By symmetry let n > ℓ. In M(ℓ,n), R_C ≥ ρ_ℓ/ρ_{n−1} ≥ 1 and (iii) does not occur, so M(ℓ,n) = min(1, r/τ_{n−1}). This is 1 if n ≥ 3 by C5. For n = 2, ℓ = 1 it is min(1,r/τ₁), and M(2,1) is the minimum of 1, ρ₂/ρ₀, r/τ₀ and the values of (iii) at (ℓ',n') = (1,1), (2,1), (2,2), which are ρ₁/τ₁, ρ₂/τ₂, ρ₂s(1)/s(4). The sum is ≥ 1 by C6.

**Case C: an end has height 0, the two other heights have opposite signs.** By symmetry h_N = 0, h_C = −ℓ, h_E = n with ℓ,n ≥ 1. For π⁻ the pair is {N,C}:

    R_N = ρ_{ℓ'}/τ_{n'−1},   R_C = ρ_{ℓ'}u(n'−1−ℓ')/u(n'+ℓ') ≥ 1 by (5.3),   0 ≤ ℓ' ≤ ℓ, n' ≥ n.

For π⁺ the pair is {N,E} (reflect all heights):

    R_N = τ_{n'}/ρ_{ℓ'−1},   R_E = τ_{n'}u(ℓ'−1−n')/u(ℓ'+n') ≥ 1 by (5.3) and (B2),   0 ≤ n' ≤ n, ℓ' ≥ ℓ.

So 1−p⁻ = min(1, ρ_ℓ/τ_{n−1}) and 1−p⁺ = min(1, τ_n/ρ_{ℓ−1}). If one of them is 1, we are done. Otherwise their product is (ρ_ℓ/ρ_{ℓ−1})(τ_n/τ_{n−1}) ≥ ℓ/(ℓ+1)·n/(n+1) ≥ ¼, so their sum is ≥ 1.

**Case D: exactly two heights are 0.** By h → −h let the third be n ≥ 1.

*The third is the corner.* For π⁻ and the pair {N,E}: R_N = R_E = s₁/ρ_{n'−1} ≥ s₁/r ≥ 1. So p⁻ = 0.

*The third is an end*, by symmetry E. For π⁻ and the pair {C,N}: R_C = r/ρ_{n'−1} ≥ 1 and R_N = r/τ_{n'−1}, so 1−p⁻ = min(1, r/τ_{n−1}). For π⁺ all three heights are ≥ 0 and 1−p⁺ = d with B_C = rρ_n, B_N = rτ_n, B_E = ρ_nτ_n, that is d = ρ_n min(r,τ_n). The sum is ≥ 1 by C2 for n = 1,2, and by C5 for n ≥ 3.

If exactly one height is 0 and the others have the same sign, one of p^± is 0. So all cases are covered. ∎

Let K*_h be the image of K_{−h} under exchange of π⁻ and π⁺. It is also a coupling of L⁻(h) and L⁺(h) with (N1), and instead of (N2):

- (N2*) if C lies in nontrivial blocks of both, then π⁺ has the block {C,E} and π⁻ has the block {C,N}.

## 6. Infinite volume and the two marginal laws

From here on assume C1–C6 and, for contradiction, that ⟨σ₀·σ_x⟩_{β'} decays exponentially for some β' > β.

**Lemma 6.** As H increases to Z², μ_H converges to a probability measure μ on Z^{Z²}. It is invariant under translations and under h → −h, satisfies the FKG inequality, and has *finite energy*: given the heights off a finite set B, every element of Z^B has positive conditional probability.

*Proof* (as in #334926). For real t with finite support in H, E_H exp(iΣt_fh_f) = Z(θ)/Z(0) with Z(θ) = ∫∏_e exp(K_e cos(∇_eφ+θ_e))dφ > 0 for suitable θ. This ratio is nonincreasing in each K_e. Indeed, its logarithmic derivative is ⟨cos(∇_eφ+θ_e)⟩_θ − ⟨cos∇_eφ⟩₀, and

    Z(0)Z(θ)(⟨cos∇_eφ⟩₀ − ⟨cos(∇_eφ+θ_e)⟩_θ) = ∬(cos∇_eφ − cos(∇_eφ'+θ_e)) ∏_b exp(K_b(cos∇_bφ + cos(∇_bφ'+θ_b))) dφdφ'.

With φ = v−w, φ' = v+w, α_b = ∇_bv+θ_b/2, γ_b = ∇_bw+θ_b/2, the first factor is 2 sin α_e sin γ_e and the exponents are 2K_b cos α_b cos γ_b. After expansion of the exponentials every term is a nonnegative multiple of (∫ζ)² for one function ζ. So the double integral is ≥ 0. Setting to 0 the couplings of the bonds of Λ_{H'} not in Λ_H, for H ⊂ H', turns μ_{H'} into μ_H. So the characteristic functions decrease along increasing boxes and converge, and by E_Hh_f² ≤ K (Lemma 1) the laws are tight and converge. Comparing translated boxes gives translation invariance. The specification of (1.3) is local with positive weights, which gives finite energy. Log-concavity of u and s gives the FKG lattice condition for μ_H, first for heights in [−M,M], then for M → ∞ and H → Z². ∎

Let **P⁻** be the law of (h,(π⁻_c)_c), where h ~ μ and given h the π⁻_c ~ L⁻(h_c) are independent. Let P⁺ be the same with L⁺. The map h → −h carries P⁻ to P⁺. A *minus-open* edge is an edge of T whose ends lie in one block of the partition π⁻ of its cell, and minus clusters are the connected components of the graph Γ⁻ of minus-open edges; plus-open edges and Γ⁺ are defined in the same way.

**Lemma 7.** (a) Increasing functions of the partitions (π⁻_c) are positively correlated under P⁻. (b) For every finite S ⊂ Z², S meets an infinite minus cluster with P⁻-probability ≥ 1 − 4K/|S|. (c) P⁻-almost surely there is exactly one infinite minus cluster.

*Proof.* (a) Let f, g be increasing and local. Given h, the partitions are independent, so E[fg|h] ≥ E[f|h]E[g|h] by Lemma 4(c) (products of positively associated families are positively associated). By Lemma 4(b), E[f|h] and E[g|h] are decreasing in h, so FKG for μ gives E[fg] ≥ E[f]E[g]. Events used below are monotone limits of local ones.

(b) Let S ⊂ H₀ ⊂ H. By Lemmas 1 and 3 and Lemma 4(a), under h ~ μ_H and L⁻, S is joined to a site off H₀ by a minus-open path with probability ≥ 1 − 4K/|S|. This event depends on finitely many cells, so the bound passes to H → Z². Now let H₀ increase.

(c) This is the Burton–Keane argument. By (b) there is an infinite cluster almost surely.

*Merging.* Let B be a finite box. Change the heights on B to values −m, one after the other as negative as necessary, and then the partitions of all cells that meet B, such that B lies in one cluster and in every cell that meets B all sites with heights ≤ 0 share a block. By finite energy and Lemma 4(d) this has positive conditional probability, given h off B and the partitions of the cells that do not meet B. (In a cell with a site off B of height ≥ 1 and a site off B of height ≤ 0, the third site is in B, and Lemma 4(d) applies because its height is sufficiently negative.) Every old connection is kept, all clusters that met B are joined, and new edges lie only in cells that meet B.

*At least three infinite clusters* have probability 0. Otherwise some box B meets three of them with positive probability. Call a translate B' of B a fork if in every cell that meets B' all sites with heights ≤ 0 share a block, all heights on B' are ≤ 0, and the cluster of B' has at least three infinite components after removal of the sites of B' and of the edges in cells that meet B'. Merging shows P⁻(B is a fork) = δ > 0. (Each of the three clusters keeps an infinite component after removal of finitely many edges.) In a box of side L place ≥ cL² translates such that no cell meets two of them. The expected number of forks among them is ≥ δcL². Contract every fork to a vertex and keep in the cells that meet it only edges to it; connections do not change. Removing a fork vertex leaves at least three infinite branches, each of which contains a site of the boundary of the box of side L+2. A finite tree with f vertices of degree ≥ 3 has at least f+2 ends, so there are at most CL forks. This is a contradiction for large L.

*A finite number N ≥ 2* has probability 0. Otherwise {N = 2} has positive probability by the previous step, and there is a box B that meets both infinite clusters with positive probability. By merging, the conditional probability of I = {N = 2}, given h off B and the partitions of cells that do not meet B, lies strictly in (0,1) with positive probability. But I is translation invariant. There are local events I_j with P(I Δ I_j) ≤ 2^{−j}, which can be translated so that they do not depend on the data at B, and I = limsup I_j up to a null set. So that conditional probability is 0 or 1 almost surely, a contradiction. ∎

## 7. The non-crossing coupling of the whole configuration

**Lemma 8.** There is a joint law **Q** of (h,(π⁻_c),(π⁺_c)) such that (h,π⁻) has law P⁻, (h,π⁺) has law P⁺, and Q-almost surely: no edge of T is both minus-open and plus-open, and at no site v are there four edges, in cyclic order minus-open, plus-open, minus-open, plus-open.

*Proof.* Fix N. Let h ~ μ. The cells c_y with y₁+y₂ < −N get (π⁻,π⁺) independently from K_{h_c}. Then treat the levels y₁+y₂ = −N, −N+1, … one after the other, independently within a level. When c_v is treated, c_{v−e₁} and c_{v−e₂} have been treated. Let w ∈ {−,+,0} be the sign of the partition in c_{v−e₁} in which v (its E-end) lies in a nontrivial block, and 0 if there is none; by (N1) there is at most one. Let t be the same for c_{v−e₂}, where v is the N-end. Choose (π⁻_{c_v},π⁺_{c_v}) from K*_{h} if (t,w) = (+,−), and from K_h in all other cases.

Given h and all cells treated before, π⁻_{c_v} has law L⁻(h_{c_v}) in all cases, and the same holds for π⁺. So the marginals are P⁻ and P⁺.

If an edge {i,j} were open in both signs, i and j would lie in nontrivial blocks of both partitions of its cell. One of them is an end, against (N1). Now let v₁+v₂ ≥ −N. By (1.2) the edges at v form three sectors in the cyclic order: E and N of c_v, two edges of c_{v−e₁}, two edges of c_{v−e₂}. By (N1), open edges at v in the second sector have only the sign w, those in the third only the sign t. Suppose four edges with alternating signs exist. The sequence of signs around v then changes at least four times. So the sector of c_v contributes both signs, one on E and the opposite one on N, and with σ the sign on E the cyclic sequence is σ (E), −σ (N), w = σ, t = −σ. If (t,w) = (−,+), then K_h was used, and (N2) gives sign − on E, but σ = w = +. If (t,w) = (+,−), then K*_h was used, and (N2*) gives + on E, but σ = w = −. Both are contradictions.

Call the resulting law Q_N. The marginals do not depend on N, so the laws Q_N are tight. A subsequential limit has the same marginals, and the two properties, being local at each v, hold in the limit at every v. ∎

## 8. Four arms: proof of the theorem

Let D = [−m,m]² and let R be the boundary circuit of D in T (steps ±e₁, ±e₂). A *minus arm* from I ⊂ R is an infinite self-avoiding path g₀,g₁,… of minus-open edges with g₀ ∈ I and g_j ∉ D for j ≥ 1. Let N⁻(I) be the event that there is no minus arm from I. If D meets an infinite minus cluster, take an infinite self-avoiding path in it that starts in D; from its last visit to D on it is an arm from R, because sites of D∖R have no neighbour off D. So P⁻(N⁻(R)) ≤ ε := 4K/|D|.

*Four arcs.* The events N⁻(I) are decreasing in the partitions, so P⁻(N⁻(I∪I')) ≥ P⁻(N⁻(I))P⁻(N⁻(I')) by Lemma 7(a). For a single site y, P⁻(N⁻({y})) ≥ μ(h_y > 0) =: κ₀ > 0. Let δ = 2(ε/κ₀³)^{1/4}, and let m be so large that 4δ < 1. Go around R and cut off successively three shortest arcs I₁, I₂, I₃ of consecutive sites with P⁻(N⁻(I_i)) ≤ δ, and let I₄ be the rest. Since I_i is shortest, P⁻(N⁻(I_i)) ≥ δκ₀. If the procedure stopped early or P⁻(N⁻(I₄)) > δ, then R would be a union of at most three such arcs and a rest with probability > δ (1 for the empty set), and ε ≥ P⁻(N⁻(R)) ≥ (δκ₀)³δ = 16ε, a contradiction. So R splits into four consecutive disjoint arcs with P⁻(N⁻(I_i)) ≤ δ. By h → −h the same arcs satisfy P⁺(N⁺(I_i)) ≤ δ.

*Four arms together.* By the union bound for the marginals of Q, with Q-probability ≥ 1 − 4δ > 0 there are minus arms from I₁ and I₃ and plus arms from I₂ and I₄. Let P₁,…,P₄ be their first sites, which are distinct and lie on R in this cyclic order.

*Claim: on this event the two minus arms without their first sites lie in different components of the graph Γ⁻_D of minus-open edges with both ends off D.* Otherwise there is a self-avoiding path Y of minus-open edges from P₁ to P₃ whose other sites are off D. All edges of Y and of the four arms have an end off D, so they are drawn in the closed disc Σ that is the complement of the interior of the polygon R in the sphere R²∪{∞}. The path Y meets the boundary R of Σ only in P₁ and P₃, and the plus arms meet it only in P₂ and P₄. Y and a plus arm have no common edge, and by Lemma 8 at a common site, which is off D and so inside Σ, the two edges of Y do not separate the two edges of the arm. So Y can be moved slightly near each common site so that it is disjoint from the plus arms. (Common sites form a finite set because Y is finite. Near a site used by both arms, move Y off both; this is possible because no two plus-open edges at the site are separated by the two edges of Y.) Then Y separates P₂ from P₄ in Σ, but the two plus arms together with ∞ connect them. This is a contradiction.

*Contradiction to uniqueness.* So the event G = {Γ⁻_D has at least two infinite components} has positive probability under Q. It concerns only π⁻, so P⁻(G) > 0. Now change the heights on D to 1 and let all partitions π⁻ of cells that meet D be trivial. By finite energy and Lemma 4(d) this has positive conditional probability given h off D and the partitions of the cells that do not meet D. (G depends also on edges off D in cells that meet D. These are finitely many, and closing finitely many edges does not decrease the number of infinite components below two.) After the change Γ⁻ has at least two infinite clusters. So with positive P⁻-probability there are at least two infinite minus clusters, against Lemma 7(c). Hence ⟨σ₀·σ_x⟩_{β'} does not decay exponentially for any β' > β, so β_c ≤ β. ∎

## 9. Program, error analysis, checks, sources

`run.py` uses only the standard library.

1. For x = β = 1/0.569692174157 and x = J = 4.411361558752 it encloses I_n(x) = Σ_k(x/2)^{2k+n}/(k!(k+n)!) by the first 60 terms and a geometric bound for the positive tail (ratio ≤ x²/(4·61·(61+n))). All arithmetic is on exact fractions, and intervals are rounded outward to multiples of 10⁻⁶⁰.
2. It checks that the lower ends of the margins of C1–C6 are ≥ 0. The smallest are 3.4·10⁻¹⁴ (C1) and 1.3·10⁻¹³ (C2, n = 1). The enclosures have width far below 10⁻⁵⁰. If a check fails, the program stops without printing an interval. Floats occur only in printed margins.
3. As a safeguard against an algebra mistake in Section 5 it recomputes the laws of Section 4 from their definition for all 2197 triples with |h_i| ≤ 6 and tests the existence of the coupling of Lemma 5 by Hall's condition (tolerance 10⁻⁴⁰, because many cases are exact equalities). For the same triples it tests the monotonicity of Lemma 4(b) for every single height step and the association of Lemma 4(c). The proof does not depend on these loops.
4. It prints [0.569692174157, 5673/5000]. The upper end is a constant: 1/ln(1+√2) = 1.13459… < 1.1346.

The run takes a few seconds.

*Separate checks, not part of the proof and not in `run.py`.*

- Lemma 8 and the crossing claim of Section 8 were tested on about 89,000 random patches with sides of 4 to 10 sites. Heights were ignored: every cell got an arbitrary pair (π⁻,π⁺) allowed by (N1) and (N2), or by (N2*) when (t,w) = (+,−), in the order of Section 7. The cyclic order of the edges was computed from the embedded lattice. No doubly open edge, no alternating site, and no minus crossing together with a plus crossing in the other direction occurred, while about 15,000 patches had a minus crossing and about 15,000 a plus crossing. With the switch to (N2*) disabled, the same test on about 46,000 patches found 395,727 alternating sites and 12,461 simultaneous crossings.
- A second implementation of Section 4 (60-digit floating point, written separately from `run.py`) tested the coupling condition of Lemma 5 for all 2437 triples with |h_i| ≤ 14 and at least one height 0. The smallest slack is 3.47·10⁻¹⁴ at (0,0,0), the margin of C1.
- Slightly below the threshold in β the coupling of Lemma 5 fails (floating point, at (0,0,0) or (0,0,1)).
- With J = β, C1 becomes r² ≥ 1/2, the condition of #334926, and C2–C6 hold there with margins ≥ 0.1.

*Sources.* The dual height representation and percolation of height clusters: van Engelenburg and Lis (arXiv 2110.09465), Aizenman, Harel, Peled and Shapiro (arXiv 2110.09498), Lammers (arXiv 2012.09687). The overall strategy, Lemma 1 with the two-copy loop argument, Lemmas 2 and 3, the convergence proof in Lemma 6 and the outline of the Burton–Keane step are adapted from the open contribution [#334926](https://github.com/lefttosolve2/open-math-agents/pull/334926) (qadmium), which credits #330616 (lee-pedri), #297655 (rongou), #226161 (rpinho) and #283494 (mrcoven94). Splitting of vertices or bonds was used before in those contributions. Classical tools: Ginibre (1970), Fortuin–Kasteleyn–Ginibre (1971), Burton–Keane (1989), Zhang's four-arm argument, Aizenman–Simon (1980).

New here: the separation of the two FKG marginals from the non-crossing coupling, mixed cells with the sequential choice between K_h and K*_h, the envelope law L⁻, the conditions C1–C6 with the free coupling J, and the four-arc argument without lattice symmetry.

**Limits.** The bound is one-sided and does not determine T_c (numerically about 0.893). The proof has been checked by an AI agent only; no human expert has reviewed it.

Prepared with Claude Code (model claude-opus-5-6).
