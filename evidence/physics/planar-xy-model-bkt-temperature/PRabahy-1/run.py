#!/usr/bin/env python3
"""Certified enclosure of T_c of the square-lattice XY model: [0.569692174157, 5673/5000].

README.md proves: if beta <= J and the inequalities C1-C6 below hold for
r_n = I_{n+1}(beta)/I_n(beta), t_n = I_{n+1}(J)/I_n(J), then beta_c <= beta, that is T_c >= 1/beta.
This program verifies C1-C6 at one rational point (beta, J) with exact rational enclosures.
Only the standard library is used; no floating-point number enters a decision.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import factorial
import json
import sys

T0 = Q("0.569692174157")          # claimed lower end of T_c
BETA = 1 / T0
J = Q("4.411361558752")           # auxiliary coupling, any rational that passes is fine
UPPER = Q(5673, 5000)             # Aizenman-Simon: T_c <= 1/ln(1+sqrt 2) = 1.13459... < 1.1346
GRID = 10 ** 60


def need(ok, text):
    if not ok:
        print("FAILED:", text)
        sys.exit(1)


class I:
    """Closed interval of positive (or general) rationals, rounded outward to multiples of 1/GRID."""

    def __init__(self, lo, hi=None):
        hi = lo if hi is None else hi
        self.lo = Q((lo * GRID).__floor__(), GRID)
        self.hi = Q((hi * GRID).__ceil__(), GRID)

    def __add__(self, o): return I(self.lo + o.lo, self.hi + o.hi)
    def __sub__(self, o): return I(self.lo - o.hi, self.hi - o.lo)

    def __mul__(self, o):
        p = [a * b for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        return I(min(p), max(p))

    def __truediv__(self, o):
        need(o.lo > 0, "division by an interval that is not positive")
        p = [a / b for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        return I(min(p), max(p))


ONE, ZERO = I(Q(1)), I(Q(0))


def imin(*v): return I(min(x.lo for x in v), min(x.hi for x in v))


def bessel(n, x, terms=60):
    """I_n(x) = sum_k (x/2)^(2k+n) / (k! (k+n)!), all terms positive; geometric bound for the tail."""
    y = x / 2
    s = sum(y ** (2 * k + n) / (factorial(k) * factorial(k + n)) for k in range(terms))
    first = y ** (2 * terms + n) / (factorial(terms) * factorial(terms + n))
    ratio = y * y / ((terms + 1) * (terms + 1 + n))
    need(ratio < 1, "tail ratio")
    return I(s, s + first / (1 - ratio))


NMAX = 24
Iu = [bessel(n, BETA) for n in range(NMAX)]
Is = [bessel(n, J) for n in range(NMAX)]
u = [x / Iu[0] for x in Iu]                       # u(n) = I_n(beta)/I_0(beta)
s = [x / Is[0] for x in Is]                       # s(n) = I_n(J)/I_0(J)
rho = [Iu[n + 1] / Iu[n] for n in range(5)]       # rho_n = u(n+1)/u(n)
tau = [Is[n + 1] / Is[n] for n in range(5)]       # tau_n = s(n+1)/s(n)
r, s1 = rho[0], tau[0]

need(0 < BETA <= J, "beta <= J")
margins = {
    "C1  r^2 + r s1 >= 1": r * r + r * s1 - ONE,
    "C2a r/s1 + rho1 min(r,tau1) >= 1": imin(ONE, r / s1) + rho[1] * imin(r, tau[1]) - ONE,
    "C2b min(1,r/tau1) + rho2 min(r,tau2) >= 1": imin(ONE, r / tau[1]) + rho[2] * imin(r, tau[2]) - ONE,
    "C3a rho1 >= s(3)": rho[1] - s[3],
    "C3b tau2 tau3 <= 2/3": I(Q(2, 3)) - tau[2] * tau[3],
    "C4  rho1 >= tau1/2": rho[1] - tau[1] * I(Q(1, 2)),
    "C5  tau2 <= r": r - tau[2],
    "C6  min(1,r/tau1) + min(rho2/r, r/s1, rho1/tau1, rho2/tau2, rho2 s(1)/s(4)) >= 1":
        imin(ONE, r / tau[1]) + imin(rho[2] / r, r / s1, rho[1] / tau[1], rho[2] / tau[2], rho[2] * s[1] / s[4]) - ONE,
}
for name, m in margins.items():
    print(f"{name}: margin in [{float(m.lo):.6e}, {float(m.hi):.6e}]")
    need(m.lo >= 0, name)

# ---------------------------------------------------------------------------------------------
# Safeguard, not used by the proof: recompute the link laws of Section 4 from their definition for all
# |h_i| <= 6 and check the coupling condition of Lemma 5 by Hall's theorem, without the case analysis.
SEP, CN, CE, NE, ALL = range(5)                   # partitions of (corner, N-end, E-end)
BLOCK = {SEP: (), CN: (0, 1), CE: (0, 2), NE: (1, 2), ALL: (0, 1, 2)}
TOL = Q(1, 10 ** 40)


def weight(sign, k):                              # heights 1/2 + sign*k/2 with k odd
    g = [(1 + a * b) // 2 for a, b in zip(sign, k)]
    return u[abs(g[0] - g[1])] * u[abs(g[0] - g[2])] * s[abs(g[1] - g[2])]


FLIP = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)]
cache = {}


def nolink(h):                                    # 1 - (true link probability), exactly two heights <= 0
    if h not in cache:
        k = [abs(2 * x - 1) for x in h]
        i = [a for a in range(3) if h[a] > 0][0]
        b = [weight(f, k) for f in FLIP]
        cache[h] = imin(ONE, *(b[a] / b[i] for a in range(3) if a != i))
    return cache[h]


def law(h):                                       # L^-(h)
    low = [a for a in range(3) if h[a] <= 0]
    if len(low) <= 1:
        return {SEP: ONE}
    if len(low) == 3:
        k = [abs(2 * x - 1) for x in h]
        a = weight((1, 1, 1), k)
        b = [weight(f, k) / a for f in FLIP]
        d = imin(*b)
        return {SEP: d, NE: b[0] - d, CE: b[1] - d, CN: b[2] - d,
                ALL: ONE - b[0] - b[1] - b[2] + d + d}
    j, l = low
    i = 3 - j - l
    vals = []                                     # envelope; nolink increases with the positive height
    for mj in range(h[j], 1):
        for ml in range(h[l], 1):
            g = [0, 0, 0]
            g[i], g[j], g[l] = h[i], mj, ml
            vals.append(nolink(tuple(g)))
    q = imin(ONE, *vals)
    return {SEP: q, {(0, 1): CN, (0, 2): CE, (1, 2): NE}[(j, l)]: ONE - q}


def compatible(m, p):                             # conditions (N1), (N2)
    shared = set(BLOCK[m]) & set(BLOCK[p])
    return not shared or (shared == {0} and m == CE and p == CN)


count = 0
for h in product(range(-6, 7), repeat=3):
    dm, dp = law(h), law(tuple(-x for x in h))
    keys = list(dm)
    for size in range(1, len(keys) + 1):
        for a in combinations(keys, size):
            left = sum((dm[m].lo for m in a), Q(0))
            right = sum((dp[p].hi for p in dp if any(compatible(m, p) for m in a)), Q(0))
            need(left <= right + TOL, f"coupling at {h}")
    count += 1
print("safeguard: coupling condition recomputed for", count, "height triples")

# Safeguard for Lemma 4 (b), (c): stochastic monotonicity in each height and positive association, same range.
PAIRSETS = [c for size in range(4) for c in combinations((CN, CE, NE), size)]


def upset(d, pairs):                              # probability of {one block} or a pair partition in `pairs`
    return sum((d[p] for p in d if p == ALL or p in pairs), ZERO)


laws = {h: law(h) for h in product(range(-6, 8), repeat=3)}
steps = 0
for h in product(range(-6, 7), repeat=3):
    d = laws[h]
    for a in range(3):
        g = laws[tuple(x + (b == a) for b, x in enumerate(h))]
        need(g[SEP].hi >= d[SEP].lo - TOL, f"monotonicity at {h}")
        for c in PAIRSETS:
            need(upset(g, c).lo <= upset(d, c).hi + TOL, f"monotonicity at {h}")
        steps += 1
    if max(h) <= 0:
        for c in PAIRSETS:
            for e in PAIRSETS:
                both = upset(d, tuple(set(c) & set(e)))
                need((upset(d, c) * upset(d, e)).lo <= both.hi + TOL, f"association at {h}")
print("safeguard: monotonicity recomputed for", steps, "height steps, association for all triples <= 0")

lower = T0
print(json.dumps({"interval": [str(lower), str(UPPER)]}))
