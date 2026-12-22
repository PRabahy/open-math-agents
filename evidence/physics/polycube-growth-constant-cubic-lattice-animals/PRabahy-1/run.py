# SPDX-License-Identifier: Apache-2.0
"""Certified lower bound for the growth constant of fixed polycubes. Method, proof and credits: README.md.

Everything before the line "everything from here on is part of the proof" only proposes data (which states to keep,
where each move goes, two vectors). The functions audit, ladder_counts and prove then check that data exactly."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import base64, json, sys, time, zlib
from fractions import Fraction
import numpy as np

A, B, RUNS = 25, 31, 6            # steps 1, A, B on the integers; at most RUNS runs in a stored state
SH = 11                           # a stored key is (mask << SH) | word number
U32, U64 = np.uint32, np.uint64
T0 = time.monotonic()


def log(*a):
    print("%7.1f" % (time.monotonic() - T0), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- run words
# A mask is a set of positions 0..30. Its runs are its maximal intervals, from low to high. A word gives
# each run the number of its block, blocks numbered by first appearance.
WORDS = [()]
_i = 0
while _i < len(WORDS):
    if len(WORDS[_i]) < RUNS + 1:
        WORDS += [WORDS[_i] + (c,) for c in range(1, max(WORDS[_i], default=0) + 2)]
    _i += 1
NUM = {w: i for i, w in enumerate(WORDS)}
LEN = np.array([len(w) for w in WORDS], np.uint8)
FIRST = [int(np.searchsorted(LEN, r)) for r in range(RUNS + 3)]   # words with r runs are FIRST[r]:FIRST[r+1]
STORED = FIRST[RUNS + 1]


def canon(w):
    s = {}
    return NUM[tuple(s.setdefault(c, len(s) + 1) for c in w)]


def tables():
    occ = np.zeros((2, 2, 2, RUNS + 1, STORED), np.uint16)
    vac = np.zeros((2, STORED), np.uint16)
    erase = np.zeros((RUNS + 1, len(WORDS)), np.uint16)
    for i, w in enumerate(WORDS):
        for j, c in enumerate(w):
            if w.count(c) > 1:
                erase[j, i] = canon(w[:j] + w[j + 1:])
        if not 0 < i < STORED:
            continue
        vac[0, i], vac[1, i] = i, erase[0, i]
        for first in (0, 1):
            for drop in range(first + 1):
                for last in (0, 1):
                    for mid in range(len(w) + 1):
                        j = {w[0]} if first else set()
                        if last:
                            j.add(w[-1])
                        if mid:
                            j.add(w[mid - 1])
                        n = tuple(0 if c in j else c for c in w[drop:]) + (() if last else (0,))
                        occ[first, drop, last, mid, i] = canon(n)
    return occ, vac, erase


OCC, VAC, ERASE = tables()


def starts(m):
    return m & ~(m << U32(1))


# ---------------------------------------------------------------- heuristic part: which states to keep
def unpack_model(t):
    """Tables for a pairwise score: word, (runs, contacts), byte pairs of the mask, runs, pairs of runs."""
    t = t.astype(np.float64)
    word, rc, pos = t[:2048], t[2048:2304].reshape(8, 32), t[2304:2335]
    same, diff = t[2335:3296].reshape(31, 31), t[3296:4257].reshape(31, 31)
    w5, q6, q25 = t[4257:5121].reshape(27, 32), t[5121:5505].reshape(24, 16), t[5505:5585].reshape(5, 16)
    byte = np.arange(256)
    bit = ((byte[:, None] >> np.arange(8)) & 1).astype(np.float64)
    pairs = []
    x = np.arange(65536, dtype=np.int64)
    for a in range(4):
        for b in range(a + 1, 4):
            full = ((x & 255) << (8 * a)) | ((x >> 8) << (8 * b))
            d = np.zeros((32, 32))
            d[:31, :31] = diff
            tab = (bit @ d[8 * a:8 * a + 8, 8 * b:8 * b + 8] @ bit.T).T.ravel()   # index lo + 256 hi
            own = lambda ps: {p >> 3 for p in ps if p < 31}
            def mine(ps):
                s = sorted(own(ps))
                if len(s) == 1:
                    s = [s[0], s[0] + 1] if s[0] < 3 else [2, 3]
                return s == [a, b]
            for i in range(27):
                if mine(range(i, i + 5)):
                    tab += w5[i][(full >> i) & 31]
            for i in range(24):
                if mine((i, i + 1, i + 6, i + 7)):
                    tab += q6[i][((full >> i) & 3) + 4 * ((full >> (i + 6)) & 3)]
            for i in range(5):
                if mine((i, i + 1, i + 25, i + 26)):
                    tab += q25[i][((full >> i) & 3) + 4 * ((full >> (i + 25)) & 3)]
            for c, v in ((a, x & 255), (b, x >> 8)):
                if (a, b) == ((c, c + 1) if c < 3 else (2, 3)):
                    p = np.zeros(32)
                    p[:31] = pos
                    tab += bit[v] @ p[8 * c:8 * c + 8]
                    e = d[8 * c:8 * c + 8, 8 * c:8 * c + 8]
                    tab += np.einsum("ij,jk,ik->i", bit[v], e, bit[v])
            pairs.append((8 * a, 8 * b, tab.astype(np.float32)))
    run = np.zeros(1024, np.float32)
    ind = np.zeros((1024, 31))
    for s in range(31):
        for l in range(1, 32 - s):
            ind[s * 32 + l, s:s + l] = 1
    e = same - diff
    for k in range(1024):
        run[k] = ind[k] @ np.triu(e, 1) @ ind[k]
    cross = (ind @ e @ ind.T).astype(np.float32)
    return word.astype(np.float32), rc.astype(np.float32).ravel(), pairs, run, cross


CAPS = (0, 19, 17, 15, 13, 11, 9)     # contacts allowed for 1..6 runs
BIG = np.float32(1 << 20)


def all_masks():
    m = np.zeros(1, U32)
    cap = np.array(CAPS + (0,), np.uint8)
    for _ in range(B):
        z = ((m[:, None] << U32(1)) | np.array([0, 1], U32)).ravel()
        r = np.bitwise_count(starts(z))
        m = z[(r <= RUNS) & (np.bitwise_count(z) <= cap[np.minimum(r, RUNS + 1)])]
    return m[1:]


def base_score(model, m, rid, nr):
    word, rc, pairs, run, cross = model
    s = rc[(nr.astype(np.intp) << 5) + np.bitwise_count(m)]
    for a, b, tab in pairs:
        s = s + tab[((m >> U32(a)) & U32(255)) | (((m >> U32(b)) & U32(255)) << U32(8))]
    for c in rid:
        s += run[c]
    return s


def run_ids(m, r):
    out, rest = [], m.copy()
    for _ in range(r):
        u = rest & (~rest + U32(1))
        s = rest + u
        e = s & ~rest & (~(s & ~rest) + U32(1))       # first vacancy above the run
        out.append((np.bitwise_count(u - U32(1)).astype(np.intp) << 5) + np.bitwise_count(e - u))
        rest &= ~(e - u)
    return out


def choose(keep, value, bias):
    """All (mask, word) with positive score, in increasing order of key, and a first guess of their values."""
    masks = all_masks()
    log("candidate masks", len(masks))
    group = {}
    for r in range(1, RUNS + 1):
        ws = WORDS[FIRST[r]:FIRST[r + 1]]
        ij = [(i, j) for j in range(r) for i in range(j)]
        S = np.array([[w[i] == w[j] for w in ws] for i, j in ij], np.float32).reshape(len(ij), len(ws))
        group[r] = (ij, S, keep[0][FIRST[r]:FIRST[r + 1]], value[0][FIRST[r]:FIRST[r + 1]])
    # one allocation each, filled in place (memory that is never written costs nothing)
    table, v = np.empty(CAPACITY, U64), np.empty(CAPACITY, np.float32)
    table[0] = v[0] = 0
    n = 1
    for lo in range(0, len(masks), 1 << 17):
        m0 = masks[lo:lo + (1 << 17)]
        n0 = np.bitwise_count(starts(m0))
        ks, vs = [], []
        for r in range(1, RUNS + 1):
            m = m0[n0 == r]
            if not len(m):
                continue
            ij, S, kw, vw = group[r]
            rid = run_ids(m, r)
            nr = np.full(len(m), r)
            b = base_score(keep, m, rid, nr) + np.float32(bias)
            D = np.empty((len(m), len(ij)), np.float32)
            V = np.empty_like(D)
            for k, (i, j) in enumerate(ij):
                at = (rid[i] << 10) + rid[j]
                D[:, k] = keep[4].take(at)
                V[:, k] = value[4].take(at)
                # a pair of contacts at distance A forces equal blocks
                si, li, sj, lj = rid[i] >> 5, rid[i] & 31, rid[j] >> 5, rid[j] & 31
                f = (si + A < sj + lj) & (sj < si + A + li)
                D[f, k] += BIG
                b[f] -= BIG
            # skip masks for which no word can score
            best = b + kw.max() + np.maximum(D, 0).sum(axis=1)
            t = np.flatnonzero(best > 0)
            if not len(t):
                continue
            score = D[t] @ S if len(ij) else np.zeros((len(t), 1), np.float32)
            score += kw
            row, w = np.nonzero(score > -b[t][:, None])
            t = t[row]
            ks.append((m[t].astype(U64) << U64(SH)) | (w + FIRST[r]).astype(U64))
            bv = base_score(value, m, rid, nr)
            vs.append(bv[t] + vw[w] + (np.einsum("ij,ij->i", V[t], S.T[w]) if len(ij) else np.float32(0)))
        if not ks:
            continue
        k = np.concatenate(ks)
        o = np.argsort(k)
        table[n:n + len(k)] = k[o]
        v[n:n + len(k)] = np.exp(np.concatenate(vs)[o] / np.float32(UNIT))
        n += len(k)
    table, v = table[:n], v[:n]
    seed = U64((1 << (B - 1 + SH)) | 1)
    if table[np.searchsorted(table, seed)] != seed:
        raise ValueError("the starting state is not stored")
    return table, v


# ---------------------------------------------------------------- heuristic part: where each move goes
def literal(keys):
    """The two exact moves in the coding by words (used for proposing only)."""
    m = (keys >> U64(SH)).astype(U32)
    w = (keys & U64((1 << SH) - 1)).astype(np.intp)
    first = (m & U32(1)).astype(np.intp)
    drop = ((m & U32(3)) == 1).astype(np.intp)
    last = (m >> U32(B - 1)).astype(np.intp)
    mid = np.bitwise_count(starts(m) & U32((2 << (B - A)) - 1)) * ((m >> U32(B - A)) & U32(1)).astype(np.uint8)
    wv = VAC[drop, w]
    return (m >> U32(1), wv), ((m >> U32(1)) | U32(1 << (B - 1)), OCC[first, drop, last, mid, w])


def pack(m, w):
    return (m.astype(U64) << U64(SH)) | w.astype(U64)


def find(table, k):
    at = np.searchsorted(table, k)
    np.minimum(at, len(table) - 1, out=at)
    at[table[at] != k] = 0
    return at


def route(table, val, m, w, wide, depth=4):
    """For states that are not stored: a stored simplification of large value. Level d + 1 forgets one more contact
    than level d and is tried where nothing was found so far (for wide: level 2 is tried everywhere)."""
    n = len(m)
    best = np.zeros(n, np.intp)
    bv = np.zeros(n, np.float32)
    who, least = np.arange(n), np.zeros(n, np.int8)     # least: removals are made in one order only
    for d in range(depth):
        nm, nw, nh, nl = [], [], [], []
        rest = m
        for j in range(RUNS + 1):
            u = rest & (~rest + U32(1))
            s = rest + u
            e = s & ~rest                               # the vacancy above the run that starts at u
            single = (e >> U32(1)) == u
            er = ERASE[j, w]
            for part in (0, 1):
                ok = (u != 0) & (least <= 2 * j + part)
                if part == 0:
                    t = np.flatnonzero(ok & (~single | (er != 0)))
                    y, z = m[t] ^ u[t], np.where(single[t], er[t], w[t])
                else:
                    t = np.flatnonzero(ok & ~single)
                    y, z = m[t] ^ (e[t] >> U32(1)), w[t]
                if not len(t):
                    continue
                f = np.zeros(len(t), np.intp)
                g = np.flatnonzero(LEN[z] <= RUNS)
                f[g] = find(table, pack(y[g], z[g]))
                h = who[t]
                x = val[f]
                o = np.flatnonzero(x > bv[h])
                if d:                                   # one state may occur several times: best last
                    o = o[np.argsort(x[o], kind="stable")]
                bv[h[o]], best[h[o]] = x[o], f[o]
                if d + 1 < depth:
                    q = np.flatnonzero(f == 0)
                    nm.append(y[q])
                    nw.append(z[q])
                    nh.append(h[q])
                    nl.append(np.full(len(q), 2 * j + part, np.int8))
            rest = rest & ~(e - u)
        if not nh:
            break
        m, w, who, least = map(np.concatenate, (nm, nw, nh, nl))
        if d or not wide:
            q = best[who] == 0
            m, w, who, least = m[q], w[q], who[q], least[q]
        if not len(who):
            break
    return best


def propose_moves(table, val, s, again, chunk=1 << 15):
    n = len(table)
    moved = 0
    for lo in range(1, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        for c, (m, w) in enumerate(literal(table[sl])):
            k = pack(m, w)
            k[w == 0] = 0
            if again:
                at = s[c, sl].astype(np.intp)
                at[table[at] != k] = 0
            else:
                at = find(table, k)
            t = np.flatnonzero((at == 0) & (w != 0))
            if len(t):
                at[t] = route(table, val, m[t], w[t].astype(np.intp), again)
                moved += len(t)
            s[c, sl] = at
    s[:, 0] = 0
    log("moves simplified", moved, "of", 2 * n)


def spans(cuts, size=1 << 16):
    return [slice(i, min(i + size, hi)) for lo, hi in zip(cuts[:-1], cuts[1:]) for i in range(lo, hi, size)]


def sweeps(x, s, seed, sp, count, R, r):
    """x <- (x[D] + R x[E]) / r in place, rows in increasing order; returns the growth of the last sweep."""
    a, b = np.empty(1 << 16, np.float32), np.empty(1 << 16, np.float32)
    f, g = np.float32(1 / r), np.float32(R / r)
    for k in range(count):
        old = float(x[seed])
        for sl in sp:
            n = sl.stop - sl.start
            x.take(s[1, sl], out=a[:n], mode="clip")
            x.take(s[0, sl], out=b[:n], mode="clip")
            a[:n] *= f
            b[:n] *= g
            np.add(a[:n], b[:n], out=x[sl])
        ratio = float(x[seed]) / old
        if k % 8 == 7 or k + 1 == count:
            x *= np.float32(1 / float(x[seed]))
    return ratio


# ---------------------------------------------------------------- data of the heuristic part
UNIT = 256
CAPACITY = 94_000_000
PILOTS, FINAL, READY, START = (28,), 24, 40, 1.02
LOWER, UPPER = "7.481", "9.3835"
KEEP = (
    "c-rllca&6Rw#Cn_>Oc-k&M=@z&L~Mz6BS7k1yMu<g#i&oCFl&;<Rnp0Qnw%|Nm_!?NIQr_5XniBWF;dERQUG%n)ha&Zx&*MYt3JMYc+MN>V7Bg"
    "v(Gu0IkoYR(nhbkKZkFIds40a7O~dL96su6Z;7|I+vea~DrwbS?(ogf275iSLiFs29&TGyVSlbr!-$okZlS?$voBwGV|bVUDc|Z~I{)EY6K?el"
    "Rr9ihUJ1qcY6lMnMu*>XXRMyDi`%b+U~{jS6$@SnwDE?8{Mr~8Yz;#50=r$LO|_8Q=HgtuZ+T>5w2Qp#3P<;hDB(6l%?!t@suhgPZ>{Z%=!3o|"
    "!buSWgRyS0zVZ*Zhm|&}S*TqomxhHZ>WH3m?bT2F?0~PSI~Hyi`FZF?nVnF{@Jt<5CNFJ7FH5wi>~K^oUyN;tI20%ts$i9T>3suSt;kD(ErI^w"
    "5rMVAGI}MnF|<dWY>iFR+0c6bu3+_08hvl|LcVZb-B7Ieq*p^9X=UWvV1wXjmnJwq*wqe%+J`@KExjD!MCJA$_ANAjg!7&8UQp{ufB0EhILh~~"
    "jnsNq&fg)lEcAwQT0QT1>#aiiI^vj;+=5UqU&CO{(4}x1YZE*YtmcNOug$ems-;5_Q-c%2JwwxNqQ<&_o8v1LJQ1v>tvabOdQ|n4BjVHGl~A<n"
    "VlM_GLUC@B+Q_FYw%-?z|4o!v!~N}TgYvlu*D<1`(rcFsx|6<KD(Tj#k<R&^bMfw)JFNG8Z~BjVmArvoKCgF_rCzC5>Xmw>Ua42=m3pOKsaNWi"
    "dZk{e*S{~PKXSSYJMcd3@Y;JRKeIsJ=oRgBEtJ>G68g?X`<r=w|4g4!Y)NzVQXY%7N?tRUQ3Y+94YD5hWcQo4)y`Xzl@3)6oeB;LWpT6bF%Ekz"
    "hqZBO0~dqa0+T}1_20-<MeSBt87;q6v9y-Pa#={}`HQwli{dY%Ww%0>!O~kM%W4I=&ts2SWh=_v8(7%i%cG*otg3n?P(@GbW3ACkdP*a;TwAqT"
    "3)DyNYN$47iH6DPRsSOQt_Je?cpzE-H(oPU<MpGv9;nO{30kMQdQ}Ux78`bu*AIDpr2W`AUrFwgZ@rtMnLPDB_HXj4XpFL|g%$-{=vl=oUhnBO"
    "jnHD9)^;UnoJMJyKEt9ot#aA?Tirlx`j`K4USkbXVeDTPYzBswAp2#t*I#+xs`XmLxi^py%Uyr1aZ&#5Zq~0dv&QR=)eots)&)E133N}^V3kGY"
    "Ty4@SY;LLU8lYvj<;-$Bedpb;<L~*Be|-qcPY1WS9vZD7SpT?QAad(8OOudXM-w%bs1DXxx6S|m^EbsSpo+?YwK2-8hU%uSYOU+86HmXVckrbs"
    "5vi;WY6QYRbpM(EIbJC}qkMQ=UypFUtvacS&brFT8O-U1YC!bLtDRaAojX*Xmt7rIOW9OUMN|$yy5jv=R}4un;YSnB#;Q1S>faI1<GkwV&Y=qG"
    "qQ{WYP@R=uCtPl|;r=b`E=we8Bkj)ko#qw8vy4b+q({;BxatzG?d}1h(it38!>Sd;=C|-a%qx$@g;hySkx^C8^Qxww-4z#$|DDKQUhTO{B~J4y"
    "6TjSKume?4ml(fDG{1Aj)tl_SMh14eyVc)#uPB!0M*l$7z=oI6nTu$a<!&SyZ2mhe@ILvkqXO9cD(5Sb`--YbJ(Qs;CL#0p>VL797R(e<Gkt)R"
    "x<sHo*^I`9d76^~23k)38YlxOTScbRQ44*sA)lTDu_@u7&%GMtHX0u`lEE12=1t!7V@1mNYq3{N)rntQ9R@#LINcpz{*+?wOyGP|WdduNt@dr+"
    "dXpHWoIex1(%}37a9-M~sj+70#e3rIFT977&!RcfYI1h+J+l5<?=k!?2<}^0ODgeR`9Bf=J1M!^dRW%`=r}%KC6Hg9SJHj;pCj;pJ*=O9pWW_9"
    "?-{aw+1+pd+v7D=(A|IkyzT|uAL+j<yg%N<n`)|C<RTTY1owm6<PJDLtY?zTpzN?x0V*^r>|Ov~eHm*@z^CoBSq1-BH{IB6a6wnjTknd<r}WfM"
    "9lAh6`bJ&QS%nBc!kNknxjimf-_!KhfBZXR{lNbv_oJKR-E^0nPmwTbT^O+}EK(7zmFQt5ke1AJ$=$CX6*Kc!`F=%Ty6@aRH{3hv0`9EK!kPNm"
    "ke8Ds=_!Taww!qIH1d3$Yeb*@wg0)b39qA6!aL_~xa;ni%YpsrVU@z1E`po}M58vJJaB5(`9H8$3cg;8{svyq{p?O6Bj9SFsgV4N;&j-R(}UD#"
    "0s3mDJK!`*ajw5x<KEICx1Lv`bM!AiF*)Z#-0g5fsL=B8RCRT_L%#DW!7Xz~-8^k^UvsyM`>W2=F?YfJf<4J>n4cQ0$sBU0{O8m{_X%3t>VTW?"
    "lHBKR2OeB^$K5UBk{jQ<5xK(f+@0~0ON-qCcft+QZnx6?jrjfK(h|RPSY8@#k0yRaVAbEkUly%*qtMq!o84@;*PU{wK|#<RWRlLHJVbDSO6hL+"
    "jdv?RZ9lC8zekV|a5srzCVY+p0Yx<YuIx}+YhAoM?0V6+x4ZL1Ei*P(MRNiEt-@?^_xh=<M7NZV-%SpDpU3_St`3+k27(*?=H&5zR|%~KKbhgd"
    "e_(f%0<I+Zt4amLFkAe7{kG88ZX=lONv6_jqpJs6lBbxODdh96Itco*!lD6UmyYgRlv&^rCWw^rM+fTXgv$;m<W&};Rtc;>%OsOh{^<l#_q$|#"
    "XCP*o=|_#3UsKLsUCG-XP+pe(p(xpIn&R&NFaEmfb~3SgOn`OC*bDdAOD14*AuxWx)ns;QdC#3_DCf_*r*zK65Vw2h?>FGKY%tz0RNejX{|AbI"
    "b35zX`|Lz>sr9VCQ)73#R>A9+{y-OuBYuCR|8@SaY|6iNh3)Tp#6HpEc9hLFyVbTAsH99f0j6f@8T-H{Y70BmU=4Lu*u}crDRzwIoVn;$>LuI4"
    "ZY|wVS$j@jNP5WTP(Qty2dA=s7P3y3pb1DC3Zpirrt{ba^<c{Vv-Q%CDrGCItmUx0meVFHjdfu!9{}t4bet}GQ`c0>W}|y1d!@&w@*;ZHu`M)H"
    "b?dE@s&C7zlI62jmf42!bO8&~@$156huD`-BcZkJWH<2hYcdZH)?>CErg}>c+j#w~2kcXeu}J=ou)BKJ!iw6A+j~$}izOP@IDd|5;YTL>Q*I7-"
    "&Fnn=JW(~QBmO1oGplcx)YXbmhu74{%GeaT-CvZ6&rau5&o=8_{Xzt8xkc>64ebYb@r-iXN19GN=37ZCVO5FZT&!$JB&JZqV-+T9hjdJhv23g&"
    "sFH?QIA2fOW&GHI+|@cr#3vBp{MeAeK2?-8!j}cN&*!!g$Xl+?_7mIt2_;dVOYx%>5&AHBr{=fw^p;6vJf}Tx*=(K)T0!g>!qoAxqAgxm*&SP<"
    "e=eSVL^qnt_k(z5i7x6no39`Awnm{l9q~_Zv-BXI<g!Wd-w>6-jxbSZ0A3d93W!OMzu&4ZPflcdYhY)U(Vpgf9lmK|0rq64CoH3Vf&C*@4*Lt)"
    "4W2)y*;w)={d|g+s);$RWLv6X-yyY!CfXC`k-tpX`{3<dzRNb!pZtBOv{)8nyVz=e(nLDqEaLtw-^CNZCqZpa>#n(0%R=f%{KhJqJ!4t1uByiI"
    "+XpI+?KNzhVwo1FGlP7HoSJAGLtbj}+b!&jw;Jevl1iGc9AGgAzt&`PO^+S7h(JBt#~$pF-D1RGhgy=qsnpA(`1K8_nqiM3u_pS5>QBf@2cMQ_"
    "Qu1-)v@Q^lllqM3m(g41fVk#-p3X0|sG}=X#2l*t_Pbdc8;8EC*fNzq6i1znp&EkJ%U<li$UdEotba+xid-HASC>HLV_IO<Ey~(jc6*<E)Uask"
    "uL7PrwEFNT*X{iKnR;W8dXu_~0NLBv*LL%K8O;JeH&h3^Uj^+g?IPAaq$R{+IyLNBW&EE<++&#v#-P7E7LL*pDu1i8Saa+zVYgJ0tPa&>qJ0zV"
    "o&rCSa8g*gtTb_&L#4jO`6bv?-_G!45_NbG-mFUe%7C2;#C;??aCP)gp?*gzSzZ`K*Tv3xx~}n5<rt9D#4b?9$J7Ykf53`s8u9xXy`ri-@)*+R"
    "OzQ8z4~vkI&x)bvee4}dj~cJ9!Ob4#!F}ZQ6Zooymf^osZF|rbDxGz}moDrN!-!aKh4>~1{F98Ae#}O5KwwAv2W)zpIz9nL8*;v!`Kep!b@K7B"
    "oz`niFrA3s3_e%0=GZ?6`zL|lX-c4OuhON{TUWaRKI>=+=P&cz1+2@0oWjJt2|StG-UA;c_~sz7|3ZJJOD!Y*4bkv6l8YlZvt`s8JUj)eije;-"
    "@K6ThEU_p`Jg<|b0`#|uFwsJ`)L89T4E#GDrm2no2dt1*@I+c`XAd*S6t-q~+n!0NGZqfeS-#0jJx>6?W3Yd)cB%;8{*_3#rqUm>3_1q)l(U!6"
    "I|?frTNZl_{5Gb)j8k4vy^!i@pw+s`Ht>!P5Yt0+55MIBu?^sl{ni((cR)%W1=(a;;&*p6?zR2w6hmw^dBzqiPCkyS4~RHJB~?+P-C){$+h!4Y"
    "Y6d$C=n|7-*4q<(FCDTZmxp`|f*C8?1nQtKtWyt6_+X0uI&7_&t&eF0=S$g0yqQ6jJxylM!v2l5i@m4=QH+CK*Xa{#e8BDh$GZ&cCW5HXOzvZ}"
    "&4iD`TF$>mkh+`7oQNM2sLL}th2QbidkB<YqXx#q$H&N~(No?ge_O%x5-RVwl3@8OpzaWvoeFF0(=a=9yXqFxznm6<%ab5%t^%5jrWtyVKC}&7"
    "e9ZgLN&v%G$<JbBkDyy@))>wor{b2vpFgR;9p&5M)ZYbq@o8<O4_xAXu|7rqVSPZ|ouDqZkl_jN!bbgtx#AGEd<rrTYb~e?aQ^SuKN<gaYbAa~"
    "*i!sEtG#^MhW*LBvJ&~%h~#Yg>^ZFhpWl%6Nw%Ng-$r`!`83EM!}*)~ivD?&I4y={E~5V=I!BYC%^E^p0{9tc-zNJ3+k|23Qy_6NcYFEXcp^@l"
    ";m7Y`fn+Z_;#UIow~8E1qbsGc#rhJ-pKFS3LUunTM`;}Pg8?R$%r=_%%%?wfB?s5^CK?mfmmCzd;c#yVX`e9vBq`RCBR7B!wTep2O~v%&e0KX%"
    "U)jg__l|u<wqAe%6ZHmGo}{mrpexK(2``yNW8oKO5juV)>S!~aw=Re+PY>+rO>yxsW*iag>za8#s9kuLRrbnSPw#t+bh*5;)WcQ0?rc5WQM8>6"
    "_pl_dleP7Z+M@6+Yt6iO80-zS;;y6@ql9pGTk5s7*S!b5zTunfH*=|sZklTExb|Ke4GO<%eZ0mt)+^&x4Uh2t#<toAZ0@&-;XM`#Hwk@ZtGu!D"
    "dn>&D;eP@!s~;)"
)
VALUE = (
    "c-rlmX>6rs701te-`m^vc3-BQX*(m12oB7Q5DlmpV~ooO#TfYj#sx)Vl(=9*#wBV{TnGe_h%m@NK!OwFijnxi$fhPJAj&e#-gdg)_TDbH%e}qJ"
    "bNrptY7l3jEk-}s_s#9S@B2LGIp_S(`aBi+kjzC-h5kg3Y?cX)tG|ysqTc9?=#sD~>FE98714;iI$RVsh3(<0@^tcDi3<}SP3+g#CoWIy)jf%~"
    "B)+fr>R!D`hbqm9D-xIMhZFBe{7SFV`*fcUR6dxvEOEbHnK%@^Pw&@r^bNYNa<x9d{6m#Tbho}%Z?4>;7xVpv%CX9qDqpDVsr+&2ywvUS{`l>Q"
    "P0`-?(zq`AVSGh&rqo8;<%9C|aAo}7_zC%0{NBX%(l6hUYh+LON&K0(KDsZyIB|h&i7u6kq(%!eE(hg3VR!Ty>5w<-A$gOCOoz)uN`D!C5gsmI"
    "6kiuVCRfLo$HQ{3Ow0B1*6_*rNAaWb>-dfFx1=ZPmtJ|D{zj6~K5*C-Ju5rquJDlTiry@_&>KD$j)vR9Ps>-uKaQW2{qgy6Rp#Yw(KqA|VQ>5k"
    "WV$Qvil3Fn=xcJBydh+yJ^Gzo5z6vK`GlMws>uIwxjTFyoDl}Y@586c56G-MEDfP1N=A<`a!@Xez9`2-U-&`zK6Cb$|0W$#NiJrMD<mtQ3tiD("
    "xkQrs+0YsehsAJp`L}X<bho@EoEd#uu9QA~SoX^2<>TRW?nlGD;oark;Q}mrdiZkrlF$^s6}t7N^6R0`g=>-F-0-IGM0h&vDc?|jTlt>ySIgIy"
    "FD}Z)wQ+4+8`s9Qacx{1*T%JRZCo4I#`S-D{YjU!SI&^MRCSxgyg6r$D_o;@=&$raeOe#Tqgp3t$){xxd+6JxeU&Q=>a@mE;Zx9r%;?LJ;a&31"
    "HOTN9IS;;@B_*}!P|_xONY|#tnIKTmetkqA(pz*rNZzme^(*=j9SpbWf6IE0>x5=?N+<bS;4Wd!f);hrpB8n&|1SC4#g#Wje=cJwkzOf6Q_?QE"
    "N)KpCI;2Td=deVtbn?_KWo-bNE~%FUxE_aBlhiSCK$lTlVja~1y-kl`yCmo<Tq@cwt=PYb=Q`-?q>Y&+9fN-zYb~uHv>l68H0Y52P=~danQ2B%"
    "#*{R2*TFw#RgoI*yk<17Nm=|SzS|_IT_gD5v{u#lmEm938edD`l;T}2)B^o5bDoReHr|)ve?)K9gUoDUW))10YZDrzSU(oiN71grNcb1}bCIwP"
    "9z*(Fd_Mt22hy5Gjp&h<W|>El1YA_@{mk<`V>jG|Ia$3yb84~%XeV@>zqWEhPUt*3FR8u%-oN?PE<UDzUaw*8yc+ritdU1zL$;)&*euVClpH>Z"
    "SMHPuIV<?jwP2HXuCbUm%|cVdi22qczjG(`>0QX%gp^tRHa1h{#4>{XGazWbu!vPMtTuCsh}em|jmR*n*E`Q7_*al4s}<M9_>SX`r}F>Zd>X+&"
    "hy3REb<i((OcXW3dR6!jzCbkYME*1!b9x;(FQIW&&B{ZLSP}{PUoe)J>5a=R=(*s2Q*tjY;mysGdy!0V76_UDOzVwkZ+bQ$%_!2x_)N5ltW^cS"
    "G#>OlxGz8z6VbEaomd66(U+l5%DCQ)ol9;%^U}HJ#mT9zS0QCRGL)dtuF%i9%~qGcc6fZ5|6K<L1#L!`;;N|)|0+Jah`cu<b;+~Z#2T`%#h=Ay"
    "4*3^6H<j0vyLW(m9Xe$7J4kPNb#3{32ijUTtmy50Dr>GAJBYn@KJ)9WSv$!wDLi&w?^+lA4zavgBY$3J#oGbzcvYTys`#mZ-}<j}r23L-^_%|#"
    "HGG_WeV9CZ54xnqV#s{LYIxCe`W)Yuo2vMy>6#?MBFi}|^mF8!F{1byYEM1BxCBirm==hP1*c!GF$?^%n%@AA8j%0TW%;VC9nd%6{U!J&$fCB6"
    "WrWBpioIVzniTWXjI}&ReydwW-rPVYuI0Icw94G&zQg#IT!#V?ZdJIM4E<dFW9o7N`M)VC*TyurnpsBUqTlm;^4_^LIsbpX8lhQ${s(j{N!FfX"
    "zV&h?;;G0;mFG!vVvaY>C&9nZIn~pzn)C&)wAMFOy<ajbG=Qe9u%II+q2CO)iy(75GB2U`sMF3fe*(USdK*$r^0xD&_U{$Lt6gpbf0NQ?#xkYL"
    "b#M;Uwt9ssoWfIIj;~a)-#+g)if}D5)4IJpa?LxoWjdr&`CprqT>hKTe;)Mm=wLNqb|s@$k?n;t@@Z1^%6lgrlhxh~JY$(g?m5=Yzi527VL!!U"
    "w|ecj4l&0HbDq`b;h%kx2yGRsR}FGE`j?S8=l*Awn1K7(i^g{gHlM+>?xNeBaSDsCd9|##no87y{}y$V>?IS=!E=^7TCv1x;=f5ON}8cJs%f2f"
    "<SM7^nVx_3xcx+K#D5IC8SnlwtIliYHM7L;twh!wzbw+m){qsOB%{^^-2we9vQKGlO*wUwOnbL;3oFfF?c5qOav%6b_|BbVzj>Wlb3WgK|5nI2"
    "`^Z1T>!=1j@L$e9>#HT3q08exH?OmPbV+dj>%H2f_>yX1gDkxy`t<+w{G(O=;ya9tKIwIDM*pf$d;gxHCK$GdxFb2PkAt%92&(LqTB$lUcuoU8"
    "mm#-Cc+LppX?(d~pYp70yO}nzz0YB?<0PxtuDD99X85)pX{&6dVp+zq4tM~X7BcO#`iy7(DVN9c*m2?`gH-dr*RcIUukTb_*}p1pGe~=a{rfC&"
    "n1|ajo^4+o$m$6y$r!(f(Q=Gzn(!LiNUmx}{yyLB4yfh*6KZQ0kmLxfRJqes)G}ko_<aJ2mU}&`<4Hzps61!mJ438cN9O5gyaWA5nY-vUKLH2p"
    "BCL;?WS-?z%Q17>?Z|e^Ydm+_ZpC(ghL2Ui0cMoEYuU0=Q7dqt_WfnjJEK6ptV8?llJ^Q(1KpVS2gZNgt4BeXV|$k8Bwb3z-_(#Tr>V&GZu_&v"
    "_SUm%T}%!xouHLr{;c-^4P+#fZy5b%v1$n%>>Q%#`-}!KI9;q$nBwh(%e)2trm5{^Oe@pJe5)4Jj`{hF?XdIUzr{WO0x_hryvyQ0i^xCD(}Z_E"
    "GtBDpjGpszn*+W-F%4{_75#hIzZKMaizNOv=2dVC{fE5rmt6lv)){yIm_pMgKgB8V-N|<c`yX353%?v(OD@MjBrSU9Rzq$oqRRwNqki^dxhf@w"
    "Uo!~44E(IZPon7<^MabcPck>}U8wa2)<I1W9~oA)KChN4H=|udMlI5vE!Lr0{x|#E{?F+9k;ZzO25N)#QiI5qBYv!Vv@?+f_-$h4cKUa#vpMgV"
    "#-VTJyWjOMvtBLoTMw62>kAI?rtD`_<JyD#HF*DNVv%a{FZW#*&C~dQ*1OgS``PFOo-xGt61b<Jn*@V){I>`HGy7Y`%3$R=IGXPr)Ft=W6c(~*"
    "&w1}_e<MF<%@YN7wzU}#wq56hcR7>%?L_|!{=Wd0GkzXtU7Vd-8Gf_ykKsFuzRe)GP0m36d7n82ha&V7pg*|MF{d5>DaK9b2~DnKTf?stO*$E0"
    "a8FB0#=WFn?7U{syI#S<Jw$6BN@W#0N9y)di41<wN#^N7ibeOolw`fXw)i<h28-zA>|~=;tOFfkWCAU$@3(V70fVjBe-r*a@9`Il^^ME&kFmlu"
    "5-#GOTkz5;-`$Mj|CSL_E`K+)Y5Z>+^mblj^k#)NkAs8WH!5D<=ewJ6JZA*_EFadR!8G!<`RQMsSeKc_Zj*lIwn<F;WAH2?O%i(R--o@Qvh%Sz"
    "KL?$Le>e1<WWZ(p8{GaCzK6l-fLDZBo_fUWFsio8d&YMXrgZ?hZbza|tk)Yyt|2^3u=f$DANAg^1pi(?U75uGqtqWemD%bijP-s#yIstWe-2)A"
    "equGK=VFJ)@M6pDr}@cPERSK2lnnCgFmjK>t&Z`{P+HFr$&*Ny;(ar+cgP9GW0$T6?XuY601_p^zZo4{7@q;nMqi;t?8ND5GGh(z8<^9|8k1xJ"
    "JNxazJ_G3S7|7Y$mLvL*V-(Lg4e7g}w>&e<-6;Jamc{<YKZ187dbay6^tju<A0AUKU&ig!=BLoM!y7^OHs0I5xP|p|&~Nc`<UZ(&@H74+&}YDX"
    "2>J*c)UtZB_dY|c-@*DR=Rd-@omn?~ZMW03F=li?XK~+x4wKlq3k}<l-_B0@$*paSM|`^FDB7hNY2vo%Sz@#wZ0r<r6uJS=?wc6x0D~9{jWNUQ"
    "Z>LCxlW}Sht5Ds({t$Mp7xSnYtZ&jL7)kSKK?=if(Crdo!zRW@@Ps<IPzSzaXVa$t0B^JCVZNP)t{Ltv;J1WyV@@aZIE~C3Q}eHO#yeN=8^o@I"
    "o`Y(UFY8g%F3UM=iP1rD8$!o^);IfF-n3K6WqhpjXk_gKbId;Dp1oR_(ZZZ1<n8zIBr$A!2B2?p>DxWOj1td{;2Ic7lc%ScnZh@lsJ>f3@Ih9v"
    "9q2P~3dH?0zGLiQ?Ia#p)}vlOtcu%NZr=SN1$y>>gie=#7><@@kD}ug)Z_mD56d)L#r$hP?Tlg&WD1N9`d)goSS@%ZYxI*ZYOw7n6~@lMtqup>"
    "g^zWTVg3&5y~1$"
)


def MODEL():
    a, b = (unpack_model(np.frombuffer(zlib.decompress(base64.b85decode(z)), "<i2")) for z in (KEEP, VALUE))
    return a, b, 1.75 * UNIT, Fraction(LOWER), Fraction("7.4794")


# ---------------------------------------------------------------- everything from here on is part of the proof
LABEL = np.zeros((STORED, RUNS), np.uint8)
for _i, _w in enumerate(WORDS[:STORED]):
    LABEL[_i, :len(_w)] = _w


def blocks(keys):
    """The blocks of stored states as bit sets, one row per block number."""
    m = keys >> U64(SH)
    w = (keys & U64((1 << SH) - 1)).astype(np.intp)
    if (m >> U64(B)).any() or (w >= STORED).any():
        raise ValueError("key out of range")
    rest = m.astype(U32)
    out = np.zeros((RUNS + 1, len(keys)), U32)
    col = np.arange(len(keys))
    for j in range(RUNS):
        low = rest & (~rest + U32(1))
        top = (rest + low) & ~rest
        lab = LABEL[w, j]
        if ((low != 0) != (lab != 0)).any():
            raise ValueError("word and mask disagree")
        out[lab, col] |= top - low                      # row 0 only ever receives 0
        rest &= ~(top - low)
    if rest.any() or out[0].any():
        raise ValueError("word and mask disagree")
    return out[1:]


def audit(table, s, seed):
    """Every stored move is a true move followed by forgetting: see README, Lemma 1."""
    n = len(table)
    if not (s.shape == (2, n) and s.dtype == np.int32 and 0 < seed < n and s.min() >= 0 and s.max() < n
            and not s[:, 0].any()):
        raise ValueError("bad move table")
    start = blocks(table[seed:seed + 1])[:, 0]
    if start[0] != 1 << (B - 1) or start[1:].any():
        raise ValueError("bad starting state")
    near = U32(1 | 1 << (B - A) | 1 << (B - 1))         # positions at distance B, A, 1 from the new one
    for lo in range(1, n, 1 << 15):
        sl = slice(lo, min(lo + (1 << 15), n))
        old = blocks(table[sl])
        for c in (0, 1):
            to = s[c, sl]
            exact = np.zeros((RUNS + 1, len(to)), U32)
            exact[:RUNS] = old >> U32(1)
            joins = (old & near) != 0 if c else np.zeros(old.shape, bool)
            lost = ((old == 1) & ~joins).any(axis=0)    # a block whose only position leaves the window
            if c:
                exact[RUNS] = np.bitwise_or.reduce(np.where(joins, exact[:RUNS], U32(0)), axis=0) | U32(1 << (B - 1))
                exact[:RUNS][joins] = 0
            live = to != 0
            if (live & lost).any():
                raise ValueError("a component was lost")
            new = blocks(table[np.where(live, to, seed)])
            have = np.bitwise_or.reduce(new, axis=0)
            bad = ((exact != 0) & ((exact & have) == 0)).any(axis=0)
            for d in new:
                inside = np.zeros(len(to), bool)
                for e in exact:
                    inside |= (d & ~e) == 0
                bad |= ~inside
            if (bad & live).any():
                raise ValueError("a move invents a connection or forgets a component")


def ladder_counts():
    """M(code) of README, Lemma 2. Bits 0..6 are the sites b..b+6, bits 7..13 the sites b+25..b+31."""
    nb = [0] * 14
    for i in range(14):
        for j in range(14):
            if (i // 7 == j // 7 and abs(i - j) == 1) or abs(i - j) == 7:
                nb[i] |= 1 << j

    def comp(S, i):
        seen = new = 1 << i
        while new:
            k = new.bit_length() - 1
            new ^= 1 << k
            t = nb[k] & S & ~seen
            seen |= t
            new |= t
        return seen
    M = np.ones(1 << 13, np.int64)
    for code in range(1, 1 << 13, 2):
        C = comp(code | 1 << 13, 0)
        if not C >> 13:
            continue
        free = C & ~(1 | 1 << 13)
        sub, count = free, 1
        while True:
            low = sub | 1
            if comp(low, 0) == low and comp(C ^ low, 13) == C ^ low:
                count += 1
            if not sub:
                break
            sub = (sub - 1) & free
        M[code] = count
    return M


def ladders(table):
    M = ladder_counts()
    at, mult = [], []
    for lo in range(0, len(table), 1 << 17):
        m = (table[lo:lo + (1 << 17)] >> U64(SH)).astype(np.intp)
        v = M[(m & 127) | (((m >> A) & 63) << 7)]
        t = np.flatnonzero(v > 1)
        at.append(t + lo)
        mult.append(v[t])
    return np.concatenate(at), np.concatenate(mult)


Q = 10 ** 6


def discount(R, r):
    """An integer c with c / 2^20 <= (r/R)^B."""
    a = (r / R) ** B
    return (a.numerator << 20) // a.denominator


def right_side(V, X, s, sl, marks, mult, c, p):
    """Q max(X[D], M (r/R)^B V[D]) + p X[E], the second term of the maximum only at marked states (rounded down)."""
    t = X.take(s[1, sl]).astype(U64)
    lo, hi = np.searchsorted(marks, (sl.start, sl.stop)) if len(marks) else (0, 0)
    if lo < hi:
        i = marks[lo:hi]
        g = (V[s[1, i]].astype(U64) * (mult[lo:hi] * c).astype(U64)) >> U64(20)
        t[i - sl.start] = np.maximum(t[i - sl.start], g)
    t *= U64(Q)
    t += X.take(s[0, sl]).astype(U64) * U64(p)
    return t


def prove(V, X, s, seed, marks, mult, R, r):
    """All inequalities of README, Lemma 3, in unsigned 64-bit integers."""
    n = s.shape[1]
    P, p = int(R * Q), int(r * Q)
    if not (Fraction(P, Q) == R and Fraction(p, Q) == r and 0 < p <= P < 1 << 24 and V.dtype == X.dtype == U32
            and V.shape == X.shape == (n,) and V[0] == X[0] == 0 and X[seed] > 0):
        raise ValueError("bad vectors")
    c = discount(R, r)
    if not (0 <= c <= 1 << 20 and int(mult.max()) < 1 << 10 and (np.diff(marks) > 0).all()):
        raise ValueError("bad ladder data")
    none = np.zeros(0, np.int64)
    for lo in range(0, n, 1 << 16):
        sl = slice(lo, min(lo + (1 << 16), n))
        if (X[sl] < V[sl]).any():
            raise ArithmeticError("order")
        if (right_side(V, V, s, sl, none, none, c, P) < V[sl].astype(U64) * U64(p)).any():
            raise ArithmeticError("waiting inequality")
        if (right_side(V, X, s, sl, marks, mult, c, P) < X[sl].astype(U64) * U64(P)).any():
            raise ArithmeticError("ready inequality")


def lower(V, X, s, sp, marks, mult, R, r, rate, what):
    """Heuristic: reduce entries of X until its inequality holds everywhere."""
    c, P, q = discount(R, r), int(R * Q), int(rate * Q)
    for k in range(400):
        ch = 0
        for sl in sp:
            t = right_side(V, X, s, sl, marks, mult, c, P)
            x = X[sl]
            f = np.flatnonzero(t < x.astype(U64) * U64(q))
            if len(f):
                ch += len(f)
                x[f] = t[f] // U64(q)
        if k % 5 == 0 or not ch:
            log(what, "repair", k, ch)
        if not ch:
            return


def main():
    keep, value, bias, R, r = MODEL()
    table, v = choose(keep, value, bias)
    del keep, value
    n = len(table)
    log("states", n - 1)
    seed = int(np.searchsorted(table, U64((1 << (B - 1 + SH)) | 1)))
    cuts = [1] + [int(np.searchsorted(table, U64(1 << (b + SH)))) for b in range(1, B)] + [n]
    sp = spans(cuts)
    s = np.empty((2, n), np.int32)
    propose_moves(table, v, s, False)
    for k in PILOTS:
        g = sweeps(v, s, seed, sp, k, float(r), float(r))
        log("pilot growth", g * float(r))
        propose_moves(table, v, s, True)
    for a in (table, s):
        a.setflags(write=False)
    audit(table, s, seed)
    log("moves audited")
    marks, mult = ladders(table)
    log("ladders", len(marks), int(mult.max()))
    del table
    for k in range(FINAL // 8):
        g = sweeps(v, s, seed, sp, 8, float(R), float(r))
        log("waiting growth", g * float(r))
    x = v * np.float32(START)
    c = np.float32(discount(R, r) / (1 << 20))
    gift = v[s[1, marks]] * mult.astype(np.float32) * c
    a, b = np.empty(1 << 16, np.float32), np.empty(1 << 16, np.float32)
    f = np.float32(1 / float(R))
    where = [(sl, *np.searchsorted(marks, (sl.start, sl.stop))) for sl in sp]
    for k in range(READY):
        old = float(x[seed])
        for sl, lo, hi in where:
            m = sl.stop - sl.start
            x.take(s[1, sl], out=a[:m], mode="clip")
            if lo < hi:
                i = marks[lo:hi] - sl.start
                a[i] = np.maximum(a[i], gift[lo:hi])
            x.take(s[0, sl], out=b[:m], mode="clip")
            a[:m] *= f
            np.add(a[:m], b[:m], out=x[sl])
        if k % 8 == 7:
            log("ready growth", float(R) * float(x[seed]) / old, "ratio", float(x[seed] / v[seed]))
    scale = np.float32(4.2e9 / float(x.max()))
    x *= scale
    v *= scale
    log("least ratio", min(float((x[sl] / np.maximum(v[sl], 1)).min()) for sl in [slice(1, 1 << 20)]))
    X = x.view(U32)
    V = v.view(U32)
    for sl in sp:                                       # round down in place
        X[sl] = x[sl].astype(U32)
        V[sl] = v[sl].astype(U32)
    none = np.zeros(0, np.int64)
    lower(V, V, s, sp, none, none, R, r, r, "waiting")
    lower(V, X, s, sp, marks, mult, R, r, R, "ready")
    for sl in sp:
        bad = np.count_nonzero(X[sl] < V[sl])
        if bad:
            log("order fails", sl, bad)
            break
    prove(V, X, s, seed, marks, mult, R, r)
    log("proved", R)
    print(json.dumps({"interval": [LOWER, UPPER]}))


if __name__ == "__main__":
    main()
