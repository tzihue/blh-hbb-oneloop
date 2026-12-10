"""Test de polos UV del vertice h0 -> b(p1) bbar(p2) en el BLH (limite gaugeless, sigma propagante, G' sin masa).
   Amplitud: iM = ubar(p1) i (FL PL + FR PR) v(p2).  Todos los polos en unidades de Delta/(16 pi^2).
   Reglas: reglas_vertices.pkl (FFS, FFSS, FFSSS reescaladas), sss_potencial.pkl (SSS potencial, O(v)),
           sigma_propaga/sss_gq_resultados.pkl (SSS derivativos con G', cuarticos derivativos h0 h0 S Sbar).
   Topologias (formulas UV derivadas a mano, ver comentarios):
     T1  h en la linea fermionica (triangulo F S F')      : FL = -aL hR cL, FR = -aR hL cR
     T2  h en la linea escalar (triangulo S F S')          : finito con SSS de potencial; con SSS derivativo
                                                             q_i^2 = D_i + m_i^2 -> burbujas tipo T3
     T3  burbujas FFSS(h0 S; bbar X) + FFS en una pata      : B0, B1
     T4  burbuja FFSS(bbar b S1 S2) + SSS(h0 S1b S2b)       : B0 (+ A0 con SSS derivativo)
     T5  seagull FFSSS(bbar b h0 S Sbar)                    : A0
   Contratérminos (on-shell, Denner): delta mb/mb, dZh, dZb^{L,R};  el resto ~ arbol -> delta kappa_b (MS-bar).
"""
import pickle, itertools, sys, mpmath as mp, sympy as sp
from sympy import I

# ---------------- reglas ----------------
RV = pickle.load(open('reglas_vertices.pkl', 'rb'))
final, nmS, FM, masasF = RV['final'], RV['nmS'], RV['FM'], RV['masasF']
NS = len(nmS)
chS = [0, 0, 0, 0, 1, -1, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1]
conj = {i: (i + 1 if chS[i] == 1 else i - 1 if chS[i] == -1 else i) for i in range(NS)}
P3 = pickle.load(open('sss_potencial.pkl', 'rb'))
G = pickle.load(open('sigma_propaga/sss_gq_resultados.pkl', 'rb'))
assert G['nm'] == nmS, 'orden de escalares distinto'
assert P3['nm'] == nmS[:15]

def S(name): return sp.Symbol(name)
def num_benchmark(f0):
    """valores numericos (punto de referencia v4); lambda0, alpha, mH0 fijos (calculados para f = 1435)."""
    vSM = 246.22; mt = 172.5; mb = 4.18; mh = 125.1
    F0 = 5000.; b = 1.30; y1 = 0.99; y2 = 0.70; mA = 1000.; m4 = 500.; cY1 = 3269.; mphi = 1500.
    lam0 = 1.001829; al = 0.2426716; mH = 989.806
    yt = mt / (vSM * mp.sin(b)); bp = yt**2 * (y1**2 + y2**2) / (9 * y1**2 * y2**2); y3 = mp.sqrt(bp * y1**2 / (1 - bp))
    yb = mb / (vSM * mp.sin(b))
    cF = 3 / (16 * mp.pi**2) * 9 * y1**2 * y2**2 * y3**2 / (y2**2 - y3**2) * mp.log((y1**2 + y2**2) / (y1**2 + y3**2))
    metap2 = m4**2 + 2 * cY1 * (f0 / 1000.)**2
    tb = mp.tan(b); s2b = mp.sin(2 * b)
    msig2 = (2*F0**2*mA**2*(F0**2+f0**2)*s2b + F0**2*(F0**2+f0**2)*(8*cF*f0**2 + 8*f0**2*lam0 + 2*mA**2*s2b*tb + m4**2 - 2*metap2)*tb
             - 3*F0**4*mphi**2*tb - 3*f0**2*(F0**2*mphi**2 - m4**2*(F0**2+f0**2))*tb) / (4*F0**2*(F0**2+f0**2)*tb)
    val = {S('v'): vSM, S('f'): f0, S('F'): F0, S('alpha'): al, S('beta'): b, S('y1'): y1, S('y2'): y2, S('y3'): y3,
           S('yb'): yb, S('mh2'): mh**2, S('mH02'): mH**2, S('mA02'): mA**2, S('mA2'): mA**2, S('metap2'): metap2,
           S('mphi2'): mphi**2, S('meta02'): m4**2, S('msig2'): msig2, S('lambda0'): lam0, S('cS'): 0, S('cF'): cF}
    m2S = [mh**2, mH**2, mA**2, 0, mA**2, mA**2, 0, 0, mphi**2, mphi**2, mphi**2, m4**2, metap2, metap2, msig2, 0, 0, 0]
    return val, m2S

def evaluar(e, val):
    e = sp.sympify(e)
    # unificar simbolos por nombre (cada pickle crea los suyos con supuestos distintos)
    e = e.subs({x: val[S(x.name)] for x in e.free_symbols if S(x.name) in val})
    return complex(sp.N(e, 30))

class Modelo:
    def __init__(self, f0):
        self.val, self.m2 = num_benchmark(f0)
        val = self.val
        self.mF = {n: evaluar(masasF[n], val).real for n in FM}
        self.mb = self.mF['b']
        # Yukawas: coef[(K ordenado, fbar, f)] = symfac*(CL, CR)  (= regla / I)
        self.Y = {}
        for (K, i, j), (cl, cr) in final.items():
            sf = 1
            for k in K: sf *= sp.factorial(k)
            key = (tuple(n for n, k in enumerate(K) for _ in range(k)), i, j)
            self.Y[key] = (complex(sf) * evaluar(cl, val), complex(sf) * evaluar(cr, val))
        # SSS potencial: regla/I
        self.Vp = {k: evaluar(e, val) / 1j for k, e in P3['out'].items()}
        # SSS derivativos: regla/I = sum C_ij qi.qj  -> guardar C (q1q2, q1q3, q2q3)
        q = {('q1', 'q2'): 0, ('q1', 'q3'): 1, ('q2', 'q3'): 2}
        self.Vd = {}
        for k, e in G['res'].items():
            e = sp.expand(sp.sympify(e) / I)
            C = [0, 0, 0]
            for (a, b), n in q.items():
                C[n] = evaluar(e.coeff(sp.Symbol('qq_%s_%s' % (a, b))), val)
            self.Vd[k] = C
    def y(self, K, i, j):
        return self.Y.get((tuple(sorted(K)), i, j), (0, 0))
    def sss(self, legs):
        """vertice (regla/I) de tres escalares entrantes legs = (h0, X, Y) como
           (constante, alpha por pata) con  regla/I = c + sum_x alpha_x k_x^2  (q_i.q_j = (q_k^2-q_i^2-q_j^2)/2)."""
        key = tuple(sorted(legs))
        c = self.Vp.get(key, 0) if max(key) < 15 else 0
        al = [0, 0, 0]
        if key in self.Vd:
            C = self.Vd[key]               # C[0] q1.q2, C[1] q1.q3, C[2] q2.q3 (posiciones de key)
            alk = [0.5 * (C[2] - C[0] - C[1]), 0.5 * (C[1] - C[0] - C[2]), 0.5 * (C[0] - C[1] - C[2])]
            # asignar posiciones de key a las patas (si hay repetidos el vertice es simetrico)
            usado = [False] * 3
            for n, l in enumerate(legs):
                for p in range(3):
                    if not usado[p] and key[p] == l:
                        usado[p] = True; al[n] = alk[p]; break
        return c, al

def polos(M, ext=0):
    mb = M.mb; m2 = M.m2; mF = M.mF
    FL = {}; FR = {}
    def add(t, l, r):
        FL[t] = FL.get(t, 0) + l; FR[t] = FR.get(t, 0) + r
    h = ext
    # ---- T1: ubar V1(S; b,F1) S_F1 Vh(h0; F1,F2) S_F2 V2(Sbar; F2,b) v ----
    for s in range(NS):
        for F1 in FM:
            aL, aR = M.y((s,), 'b', F1)
            if aL == 0 and aR == 0: continue
            for F2 in FM:
                hL, hR = M.y((h,), F1, F2); cL, cR = M.y((conj[s],), F2, 'b')
                add('T1', -aL * hR * cL, -aR * hL * cR)
    # ---- T3 y piezas de T2:  caso (a) ubar W(...;b,X) S_X V2(Sbar;X,b) v, escalar con r = p2
    #      UV: F += mX wL cL + mb/2 wL cR  (L);  mX wR cR + mb/2 wR cL (R)
    #      caso (b) ubar V1(S;b,X) S_X W(...;X,b) v, r = -p1: F += mX aL wL + mb/2 aR wL ; mX aR wR + mb/2 aL wR
    def casoA(t, w, X, c):
        add(t, mF[X] * w[0] * c[0] + mb / 2 * w[0] * c[1], mF[X] * w[1] * c[1] + mb / 2 * w[1] * c[0])
    def casoB(t, a, X, w):
        add(t, mF[X] * a[0] * w[0] + mb / 2 * a[1] * w[0], mF[X] * a[1] * w[1] + mb / 2 * a[0] * w[1])
    for s in range(NS):
        for X in FM:
            w = M.y((h, s), 'b', X); c = M.y((conj[s],), X, 'b')
            if w != (0, 0) and c != (0, 0): casoA('T3', w, X, c)
            a = M.y((s,), 'b', X); w2 = M.y((h, conj[s]), X, 'b')
            if a != (0, 0) and w2 != (0, 0): casoB('T3', a, X, w2)
    # ---- T2 (solo partes divergentes: vertice derivativo con una linea cancelada) ----
    for s1 in range(NS):
        for s2 in range(NS):
            c0, al = M.sss((h, conj[s1], conj[s2]))
            if al[1] == 0 and al[2] == 0: continue
            for X in FM:
                a = M.y((s1,), 'b', X); c = M.y((s2,), X, 'b')
                if a == (0, 0) or c == (0, 0): continue
                # linea S1 cancelada: factor -alpha1 sobre V1 -> caso (a) con w = -alpha1 a, escalar S2 (r = p2)
                if al[1]: casoA('T2', (-al[1] * a[0], -al[1] * a[1]), X, c)
                if al[2]: casoB('T2', a, X, (-al[2] * c[0], -al[2] * c[1]))
    # ---- T4: FFSS(bbar b; S1 S2) + SSS(h0 S1b S2b):  F += sf w [c + alpha_h mh^2 + (alpha1+alpha2)(m1^2+m2^2)] ----
    mh2 = m2[ext]
    for s1, s2 in itertools.combinations_with_replacement(range(NS), 2):
        w = M.y((s1, s2), 'b', 'b')
        if w == (0, 0): continue
        c0, al = M.sss((h, conj[s1], conj[s2]))
        sf = 0.5 if s1 == s2 else 1.0
        X = c0 + al[0] * mh2 + (al[1] + al[2]) * (m2[s1] + m2[s2])
        add('T4', sf * w[0] * X, sf * w[1] * X)
    # ---- T5: FFSSS(bbar b; h0 S Sbar): F += -sf m^2 w ----
    for s in range(NS):
        if conj[s] < s: continue
        w = M.y((h, s, conj[s]), 'b', 'b')
        if w == (0, 0): continue
        sf = 0.5 if conj[s] == s else 1.0
        add('T5', -sf * m2[s] * w[0], -sf * m2[s] * w[1])
    # ---- autoenergia del b (UV):  Sigma_L = aR cL/2, Sigma_R = aL cR/2, mb SigS_{L,R} = mX aL cL, mX aR cR
    SL = SR = SSL = SSR = 0
    for s in range(NS):
        for X in FM:
            a = M.y((s,), 'b', X); c = M.y((conj[s],), X, 'b')
            SL += a[1] * c[0] / 2; SR += a[0] * c[1] / 2
            SSL += mF[X] * a[0] * c[0] / mb; SSR += mF[X] * a[1] * c[1] / mb
        if conj[s] >= s:                         # seagull FFSS(bbar b; S Sbar)
            w = M.y((s, conj[s]), 'b', 'b'); sf = 0.5 if conj[s] == s else 1.0
            SSL += -sf * m2[s] * w[0] / mb; SSR += -sf * m2[s] * w[1] / mb
    dmb = 0.5 * (SL + SR + SSL + SSR)            # delta mb / mb
    dZL, dZR = -SL, -SR
    # ---- dZh = -Sigma'_hh (UV) ----
    dSig = 0
    Nc = 3
    for A in FM:                                  # lazos de fermiones
        for B in FM:
            a = M.y((h,), A, B); c = M.y((h,), B, A)
            dSig += Nc * (a[0] * c[1] + a[1] * c[0])
    # lazos escalares con vertices cubicos (potencial + derivativos):  Sigma = sf * [polo de int Ca Cb/(D1 D2)]
    def red(a, b, m1, m2_, p2):        # polo de int x^a y^b/(D1 D2), x = q1^2, y = q2^2
        tot = 0
        for i in range(a + 1):
            for j in range(b + 1):
                cf = mp.binomial(a, i) * mp.binomial(b, j) * m1**(a - i) * m2_**(b - j)
                if (i, j) == (0, 0): t = 1
                elif (i, j) == (1, 0): t = m2_
                elif (i, j) == (0, 1): t = m1
                elif (i, j) == (2, 0): t = (m2_ + p2 - m1) * m2_
                elif (i, j) == (0, 2): t = (m1 + p2 - m2_) * m1
                else: t = 0
                tot += cf * t
        return tot
    def sig_esc(p2):
        tot = 0
        for s1, s2 in itertools.combinations_with_replacement(range(NS), 2):
            ca, ala = M.sss((h, s1, s2)); cb, alb = M.sss((h, conj[s1], conj[s2]))
            if (ca, ala) == (0, [0, 0, 0]) or (cb, alb) == (0, [0, 0, 0]): continue
            sf = 0.5 if s1 == s2 else 1.0
            # C = c + alpha_h p^2 + alpha1 x + alpha2 y
            A = [(ca + ala[0] * p2, 0, 0), (ala[1], 1, 0), (ala[2], 0, 1)]
            B = [(cb + alb[0] * p2, 0, 0), (alb[1], 1, 0), (alb[2], 0, 1)]
            for (u, a1, b1) in A:
                for (w, a2, b2) in B:
                    if u and w: tot += sf * u * w * red(a1 + a2, b1 + b2, m2[s1], m2[s2], p2)
        return tot
    dSigF = dSig
    eps = 1.0
    dSig += (sig_esc(mh2 + eps) - sig_esc(mh2 - eps)) / (2 * eps)
    # seagulls cuarticos derivativos h0 h0 S Sbar:  Sigma = -sf m^2 R4(p^2, q^2 -> m^2, p.q -> 0)
    K4 = G['K4m']; Ssym, dSsym = G['S'], G['dS']
    if not hasattr(M, 'R4'): M.R4 = {}
    if ext not in M.R4:
        M.R4[ext] = {}
        pp, qq_, pq = sp.symbols('pp qq pq')
        def dot(x, y):     # x, y en {'p', '-p', 'q', '-q'}
            sx = -1 if x[0] == '-' else 1; sy = -1 if y[0] == '-' else 1
            a, b = x[-1], y[-1]
            base = pp if (a, b) == ('p', 'p') else qq_ if (a, b) == ('q', 'q') else pq
            return sx * sy * base
        Pk = sp.Poly(K4, *(list(Ssym) + list(dSsym)))
        for s in range(NS):
            if conj[s] < s: continue
            legs = [(ext, 'p'), (ext, '-p'), (s, 'q'), (conj[s], '-q')]
            R = 0
            for mon, c in Pk.terms():
                u = [i for i, e in enumerate(mon[:NS]) for _ in range(e)]
                d = [i for i, e in enumerate(mon[NS:]) for _ in range(e)]
                if len(u) != 2 or len(d) != 2: continue
                if sorted(u + d) != sorted([ext, ext, s, conj[s]]): continue
                slots = [('u', u[0]), ('u', u[1]), ('d', d[0]), ('d', d[1])]
                for perm in itertools.permutations(range(4)):
                    if all(slots[k][1] == legs[perm[k]][0] for k in range(4)):
                        R += c * (-dot(legs[perm[2]][1], legs[perm[3]][1]))
            R = sp.expand(R)
            if R != 0: M.R4[ext][s] = sp.diff(R, pp)        # d/dp^2 (p.q -> 0, q^2 no depende de p)
    dSigE = dSig - dSigF
    for s, dR in M.R4[ext].items():
        sf = 0.5 if conj[s] == s else 1.0
        dSig += -sf * m2[s] * evaluar(dR, M.val)
    dSigQ = dSig - dSigF - dSigE
    dZh = -dSig
    g = M.y((h,), 'b', 'b')
    ct = dmb + 0.5 * dZh + 0.5 * (dZL + dZR)
    FLv = sum(FL.values()); FRv = sum(FR.values())
    totL = FLv + g[0] * ct; totR = FRv + g[1] * ct
    return dict(g=g, FL=FL, FR=FR, FLv=FLv, FRv=FRv, dmb=dmb, dZL=dZL, dZR=dZR, dZh=dZh,
                SSL=SSL, SSR=SSR, dSigF=dSigF, dSigE=dSigE, dSigQ=dSigQ, totL=totL, totR=totR, dkap=-(totL / g[0]))

if __name__ == '__main__':
    mp.mp.dps = 30
    fs = [float(x) for x in sys.argv[1:]] or [1435., 2000., 3000., 5000., 10000., 30000.]
    for f0 in fs:
        M = Modelo(f0)
        r = polos(M)
        g = r['g'][0]
        print('\n==== f = %.0f   (polos en unidades de Delta/16pi^2;  arbol g = %.6g) ====' % (f0, g.real))
        for t in sorted(r['FL']):
            print('  %-3s  FL/g = %+.6e   FR/g = %+.6e' % (t, (r['FL'][t] / g).real, (r['FR'][t] / g).real))
        print('  vertice 1PI: FL/g = %+.6e  FR/g = %+.6e   (FL-FR)/g = %.2e'
              % ((r['FLv'] / g).real, (r['FRv'] / g).real, abs((r['FLv'] - r['FRv']) / g)))
        print('  dmb/mb = %+.6e  dZh = %+.6e  dZL = %+.6e  dZR = %+.6e   SigS_L - SigS_R = %.2e'
              % (r['dmb'].real, r['dZh'].real, r['dZL'].real, r['dZR'].real, abs(r['SSL'] - r['SSR'])))
        print('  dZh: fermiones %+.4e  escalares SSS %+.4e  cuarticos deriv %+.4e' % (-r['dSigF'].real, -r['dSigE'].real, -r['dSigQ'].real))
        print('  total (vertice + CT) /g:  L = %+.6e   R = %+.6e   ->  polo de delta kappa_b/kappa_b = %+.6e'
              % ((r['totL'] / g).real, (r['totR'] / g).real, r['dkap'].real))
