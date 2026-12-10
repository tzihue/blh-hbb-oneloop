"""Autoenergias escalares completas (polo + finito, unidades 1/16pi^2, mu = mh) con el modelo a todo orden.
   Mismas formulas que alpha_OS/dalpha.py (fermiones, seagull fermionico, SSS, cuartico del potencial,
   cuartico derivativo p^2 y k^2), con los tensores de ModeloNum."""
import itertools, numpy as np, mpmath as mp
import motor as mo
NS = 18; conj = mo.conj; FM = mo.FM; Nc = 3
MU2 = 125.1**2; IR = 1e-6
EST = {'DEL': 0.0}

def A0(m2):
    if m2 <= 0: return 0.0
    return m2 * (EST['DEL'] + 1 - np.log(m2 / MU2))

def B0(p2, m1, m2):
    m1 = max(m1, IR); m2 = max(m2, IR)
    a, b, c = p2, m1 - m2 - p2, m2
    cuts = [0, 1]
    if abs(a) > 0:
        dd = b * b - 4 * a * c
        if dd > 0:
            for r in ((-b + np.sqrt(dd)) / (2 * a), (-b - np.sqrt(dd)) / (2 * a)):
                if 0 < r < 1: cuts.append(r)
    cuts = sorted(cuts)
    I = mp.quad(lambda x: mp.log(abs(a * x * x + b * x + c) / MU2), cuts)
    return EST['DEL'] - float(I)

def Int(a, b, m1, m2, p2):
    tot = 0
    for i in range(a + 1):
        for j in range(b + 1):
            cf = float(mp.binomial(a, i) * mp.binomial(b, j)) * m1**(a - i) * m2**(b - j)
            if (i, j) == (0, 0): t = B0(p2, m1, m2)
            elif (i, j) == (1, 0): t = A0(m2)
            elif (i, j) == (0, 1): t = A0(m1)
            elif (i, j) == (2, 0): t = (m2 + p2 - m1) * A0(m2)
            elif (i, j) == (0, 2): t = (m1 + p2 - m2) * A0(m1)
            else: t = 0
            tot += cf * t
    return tot

def sigma(M, i, j, p2, partes=False):
    m2 = M.m2; mF = M.mF
    sF = 0
    for A in FM:
        for B in FM:
            a = M.y((i,), A, B); c = M.y((j,), B, A)
            if a == (0, 0) or c == (0, 0): continue
            mA2, mB2 = mF[A]**2, mF[B]**2
            b0 = B0(p2, mA2, mB2)
            sF += -Nc * ((a[0] * c[1] + a[1] * c[0]) * (A0(mA2) + A0(mB2) + (mA2 + mB2 - p2) * b0)
                         + 2 * mF[A] * mF[B] * (a[0] * c[0] + a[1] * c[1]) * b0)
    sFq = 0
    for X in FM:
        w = M.y((i, j), X, X)
        if w != (0, 0): sFq += 2 * Nc * mF[X] * (w[0] + w[1]) * A0(mF[X]**2)
    sS = 0
    for s1, s2 in itertools.combinations_with_replacement(range(NS), 2):
        ca, ala = M.sss((i, s1, s2)); cb, alb = M.sss((j, conj[s1], conj[s2]))
        if (ca == 0 and not any(ala)) or (cb == 0 and not any(alb)): continue
        sf = 0.5 if s1 == s2 else 1.0
        Av = [(ca + ala[0] * p2, 0, 0), (ala[1], 1, 0), (ala[2], 0, 1)]
        Bv = [(cb + alb[0] * p2, 0, 0), (alb[1], 1, 0), (alb[2], 0, 1)]
        for (u, a1, b1) in Av:
            for (w, a2, b2) in Bv:
                if u and w: sS += sf * u * w * Int(a1 + a2, b1 + b2, m2[s1], m2[s2], p2)
    sV = 0; sQp = 0; sQq = 0
    for s in range(NS):
        if conj[s] < s: continue
        sf = 0.5 if conj[s] == s else 1.0
        v4 = M.V4[i, j, s, conj[s]]
        if abs(v4) > 1e-14: sV += sf * v4 * A0(m2[s])
    for s, (dpp, dqq) in M.R(i, j).items():
        sf = 0.5 if conj[s] == s else 1.0
        sQp += -sf * dpp * p2 * A0(m2[s])
        sQq += -sf * dqq * m2[s] * A0(m2[s])
    parts = dict(F=complex(sF).real, Fq=complex(sFq).real, S=complex(sS).real, V4=complex(sV).real,
                 Qp=complex(sQp).real, Qq=complex(sQq).real)
    tot = sum(parts.values())
    return (tot, parts) if partes else tot

def PF(fun):
    EST['DEL'] = 0.0; a = fun()
    EST['DEL'] = 1.0; b = fun()
    EST['DEL'] = 0.0
    if isinstance(a, dict): return {k: (b[k] - a[k], a[k]) for k in a}
    return (b - a), a
