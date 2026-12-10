"""Polos UV de S -> b bbar para todos los escalares neutros S (h0, H0, sig | A0, G0, phi0, eta0, Gq0)
   y prueba de consistencia independiente de las rotaciones (d alpha, d beta, partes antisimetricas de dZ).

   P_S = vertice 1PI + g_S (dZb^L + dZb^R)/2 + 1/2 sum_j dZ_jS g_j ,   dZ_ij (simetrica) = -polo Sigma'_ij(m_S^2)
   Con g_S = G_S u_S  (u = (1,1) CP-par, (i,-i) CP-impar) y P_S = Phat_S u_S:
      I_par   = sum_{S par}   G_S Phat_S = 1/2 sum_p d(sum_par G^2)/dp  dp
      I_impar = sum_{S impar} G_S Phat_S = 1/2 sum_p d(sum_imp G^2)/dp  dp
   A O(v^0): sum_par G^2 = sum_imp G^2 = yb^2  ->  I_par = I_impar = yb^2 dyb/yb  (prueba sin incognitas).
   A O(v^2/f^2) la diferencia depende de d alpha, d beta, d v, d f, d F (se imprimen las derivadas).
"""
import sys, itertools, mpmath as mp, sympy as sp
exec(open('polos_vertice.py').read().split("if __name__")[0])

PAR = [0, 1, 14]; IMP = [2, 3, 8, 11, 15]
NEU = PAR + IMP
Nc = 3

def red(a, b, m1, m2_, p2):
    tot = 0
    for i in range(a + 1):
        for j in range(b + 1):
            cf = mp.binomial(a, i) * mp.binomial(b, j) * m1**(a - i) * m2_**(b - j)
            t = {(0, 0): 1, (1, 0): m2_, (0, 1): m1, (2, 0): (m2_ + p2 - m1) * m2_, (0, 2): (m1 + p2 - m2_) * m1}.get((i, j), 0)
            tot += cf * t
    return tot

def R4ij(M, i, j):
    """d/dp^2 del seagull cuartico derivativo S_i(p) S_j(-p) S Sbar  (p.q -> 0), por escalar s del lazo."""
    if not hasattr(M, 'R4ij'): M.R4ij = {}
    if (i, j) in M.R4ij: return M.R4ij[i, j]
    K4 = G['K4m']; Ssym, dSsym = G['S'], G['dS']
    if not hasattr(M, 'Pk'): M.Pk = sp.Poly(K4, *(list(Ssym) + list(dSsym)))
    pp, qq_, pq = sp.symbols('pp qq pq')
    def dot(x, y):
        sx = -1 if x[0] == '-' else 1; sy = -1 if y[0] == '-' else 1
        a, b = x[-1], y[-1]
        return sx * sy * (pp if (a, b) == ('p', 'p') else qq_ if (a, b) == ('q', 'q') else pq)
    out = {}
    for s in range(NS):
        if conj[s] < s: continue
        legs = [(i, 'p'), (j, '-p'), (s, 'q'), (conj[s], '-q')]
        R = 0
        for mon, c in M.Pk.terms():
            u = [k for k, e in enumerate(mon[:NS]) for _ in range(e)]
            d = [k for k, e in enumerate(mon[NS:]) for _ in range(e)]
            if len(u) != 2 or len(d) != 2: continue
            if sorted(u + d) != sorted([i, j, s, conj[s]]): continue
            slots = [u[0], u[1], d[0], d[1]]
            for perm in itertools.permutations(range(4)):
                if all(slots[k] == legs[perm[k]][0] for k in range(4)):
                    R += c * (-dot(legs[perm[2]][1], legs[perm[3]][1]))
        R = sp.expand(R)
        if R != 0: out[s] = evaluar(sp.diff(R, pp), M.val)
    M.R4ij[i, j] = out
    return out

def dsig(M, i, j, p2):
    """polo (Delta/16pi^2) de dSigma_ij/dp^2 en p^2 (S_i entra, S_j sale; neutros reales)."""
    m2 = M.m2; tot = 0
    for A in FM:
        for B in FM:
            a = M.y((i,), A, B); c = M.y((j,), B, A)
            tot += Nc * (a[0] * c[1] + a[1] * c[0])
    def sig_esc(q2):
        t = 0
        for s1, s2 in itertools.combinations_with_replacement(range(NS), 2):
            ca, ala = M.sss((i, s1, s2)); cb, alb = M.sss((j, conj[s1], conj[s2]))
            if (ca, ala) == (0, [0, 0, 0]) or (cb, alb) == (0, [0, 0, 0]): continue
            if ala == [0, 0, 0] and alb == [0, 0, 0]: continue      # solo potencial: sin polo en Sigma'
            sf = 0.5 if s1 == s2 else 1.0
            Av = [(ca + ala[0] * q2, 0, 0), (ala[1], 1, 0), (ala[2], 0, 1)]
            Bv = [(cb + alb[0] * q2, 0, 0), (alb[1], 1, 0), (alb[2], 0, 1)]
            for (u, a1, b1) in Av:
                for (w, a2, b2) in Bv:
                    if u and w: t += sf * u * w * red(a1 + a2, b1 + b2, m2[s1], m2[s2], q2)
        return t
    eps = max(1.0, 1e-4 * abs(p2))
    tot += (sig_esc(p2 + eps) - sig_esc(p2 - eps)) / (2 * eps)
    for s, dR in R4ij(M, i, j).items():
        sf = 0.5 if conj[s] == s else 1.0
        tot += -sf * m2[s] * dR
    return tot

def u_of(S): return (1, 1) if S in PAR else (1j, -1j)

def analiza(f0, verbose=True):
    M = Modelo(f0)
    r = {S: polos(M, ext=S) for S in NEU}
    G_ = {S: (r[S]['g'][0] / u_of(S)[0]).real for S in NEU}
    # matriz dZ simetrica, evaluada en la masa de la pata externa
    P = {}
    for S in NEU:
        uL = u_of(S)[0]
        x = r[S]['FLv'] / uL + G_[S] * 0.5 * (r[S]['dZL'] + r[S]['dZR'])
        xR = r[S]['FRv'] / u_of(S)[1] + G_[S] * 0.5 * (r[S]['dZL'] + r[S]['dZR'])
        for j in NEU:
            if (j in PAR) != (S in PAR): continue
            dz = -dsig(M, j, S, M.m2[S]) if j != S else r[S]['dZh']
            x += 0.5 * dz * G_[j]; xR += 0.5 * dz * G_[j]
        P[S] = (x, xR)
    Ipar = sum(G_[S] * P[S][0] for S in PAR); Iimp = sum(G_[S] * P[S][0] for S in IMP)
    yb = float(M.val[sp.Symbol('yb')])
    if verbose:
        print('\n==== f = %.0f ====  (polos en Delta/16pi^2)' % f0)
        for S in NEU:
            print('  %-5s G = %+.5e   vertice1PI/G = %+.5e   P/G (L, R) = %+.6e %+.6e   |L-R|/G = %.1e'
                  % (nmS[S], G_[S], (r[S]['FLv'] / u_of(S)[0]).real / G_[S], (P[S][0] / G_[S]).real,
                     (P[S][1] / G_[S]).real, abs(P[S][0] - P[S][1]) / abs(G_[S])))
        print('  dmb/mb = %+.6e' % r[0]['dmb'].real)
        print('  I_par/yb^2 = %+.6e   I_impar/yb^2 = %+.6e   diferencia = %+.6e'
              % ((Ipar / yb**2).real, (Iimp / yb**2).real, ((Ipar - Iimp) / yb**2).real))
    return dict(M=M, r=r, G=G_, P=P, Ipar=Ipar, Iimp=Iimp, yb=yb)

def derivadas(f0):
    """d(sum G^2)/dp para p en (yb, alpha, beta, v, f, F) y d ln mb/dp, por diferencias finitas."""
    out = {}
    for pn in ('yb', 'alpha', 'beta', 'v', 'f', 'F'):
        res = []
        for sgn in (+1, -1):
            val, m2S = num_benchmark(f0)
            ps = sp.Symbol(pn); h = 1e-6 * (abs(float(val[ps])) or 1)
            val[ps] = val[ps] + sgn * h
            sp_ = sum(evaluar(final[(tuple(1 if k == S else 0 for k in range(NS)), 'b', 'b')][0], val).__abs__()**2 for S in PAR)
            si_ = sum(evaluar(final[(tuple(1 if k == S else 0 for k in range(NS)), 'b', 'b')][0], val).__abs__()**2 for S in IMP)
            mb_ = evaluar(masasF['b'], val).real
            res.append((sp_, si_, mp.log(abs(mb_))))
        out[pn] = tuple((a - b) / (2 * h) for a, b in zip(res[0], res[1]))
    return out

if __name__ == '__main__':
    mp.mp.dps = 30
    fs = [float(x) for x in sys.argv[1:]] or [1435., 3000., 10000., 30000.]
    for f0 in fs:
        a = analiza(f0)
        d = derivadas(f0)
        print('  derivadas  [d sum_par G^2, d sum_imp G^2, d ln mb] / yb^2 (mb sin /yb^2):')
        for pn, (x, y, z) in d.items():
            print('     %-6s %+.6e %+.6e %+.6e' % (pn, x / a['yb']**2, y / a['yb']**2, z))
        sys.stdout.flush()
