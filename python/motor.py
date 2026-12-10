"""BLH (limite gaugeless, sigma propagante, lambda56 = lambda65) con el vev EXACTO: acoplamientos a todo orden en v/f.
   Mismo Lagrangiano que sss_potencial.py / sss_derivadas_gq.py / yukawas_v2.py, pero
     Sigma = exp(i Pi/f) exp(2 i Pi_h/f) exp(i Pi/f)  con  h11 -> v sb + h11,  h21 -> v cb + h21  sin truncar en v;
   solo se desarrolla en las fluctuaciones (grado 4: potencial; grado 3: Yukawas; metrica cinetica a grado 2).
   Base de masa: normalizacion canonica + diagonalizacion numerica (escalares y fermiones), tadpoles exactos.
   Variables de norma z (reales): h11..h14, h21..h24, phi1..3, eta1..3, sigma, chi1..3.
"""
import numpy as np, itertools, time, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.linalg import eigh, svd
from scipy.optimize import linear_sum_assignment
from serie import Alg, transforma

nmS = ['h0', 'H0', 'A0', 'G0', 'Hp', 'Hm', 'Gp', 'Gm', 'phi0', 'phip', 'phim', 'eta0', 'etap', 'etam', 'sig',
       'Gq0', 'Gqp', 'Gqm']
chS = [0, 0, 0, 0, 1, -1, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1]
conj = {i: (i + 1 if chS[i] == 1 else i - 1 if chS[i] == -1 else i) for i in range(18)}
NEU = [0, 1, 2, 3, 8, 11, 14, 15]; PLUS = [4, 6, 9, 12, 16]; MINUS = [5, 7, 10, 13, 17]
FM = ['t', 'b', 'Tau', 'Tad', 'Tb5', 'Tb2', 'T5', 'T6']
LG = ['q31', 'Ta1', 'q32', 'Ta2', 'Qb1', 'Qb2', 'Q5', 'Q6']
RG = ['Ua1', 'Ua2', 'Ub1', 'Ub2', 'u3', 'T5', 'U6', 'd3']
# sectores de carga de los fermiones de norma (L, R) y nombres de masa por sector (ordenados al final por masa)
SECT = {'2/3': (['q31', 'Qb2', 'Q5', 'Q6', 'Ta1'], ['Ua2', 'Ub1', 'u3', 'U6', 'T5']),
        '-1/3': (['q32', 'Ta2'], ['d3', 'Ua1']), '5/3': (['Qb1'], ['Ub2'])}

I_ = 1j; r2 = 1 / np.sqrt(2)
def gen():
    Tl = {1: np.array([[0,0,0,1],[0,0,1,0],[0,-1,0,0],[-1,0,0,0]]) * I_/2,
          2: np.array([[0,0,1,0],[0,0,0,-1],[-1,0,0,0],[0,1,0,0]]) * I_/2,
          3: np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]]) * I_/2}
    Tr = {1: np.array([[0,0,0,-1],[0,0,1,0],[0,-1,0,0],[1,0,0,0]]) * I_/2,
          2: np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]]) * I_/2,
          3: np.array([[0,-1,0,0],[1,0,0,0],[0,0,0,1],[0,0,-1,0]]) * I_/2}
    tau = {1: np.array([[0,1],[1,0]]), 2: np.array([[0,-I_],[I_,0]]), 3: np.array([[1,0],[0,-1]])}
    return Tl, Tr, tau
Tl, Tr, tau = gen()
def pad6(A):
    out = np.zeros((6, 6), complex); out[:4, :4] = A; return out

def parametros(f0, v=246.22, y3=None, yb=None, lam0=1.001829, beta=1.30):
    """Lagrangiano del punto de referencia (num_benchmark), con (v, y3, yb, lambda0) libres para calibrar."""
    mt, mb = 172.5, 4.18
    F0 = 5000.; y1 = 0.99; y2 = 0.70; mA = 1000.; m4 = 500.; cY1 = 3269.; mphi = 1500.
    if y3 is None:
        yt = mt / (v * np.sin(beta)); bp = yt**2 * (y1**2 + y2**2) / (9 * y1**2 * y2**2); y3 = np.sqrt(bp * y1**2 / (1 - bp))
    if yb is None: yb = mb / (v * np.sin(beta))
    cF = 3 / (16 * np.pi**2) * 9 * y1**2 * y2**2 * y3**2 / (y2**2 - y3**2) * np.log((y1**2 + y2**2) / (y1**2 + y3**2))
    metap2 = m4**2 + 2 * cY1 * (f0 / 1000.)**2
    meta02 = m4**2; mphi2 = mphi**2; mA2 = mA**2
    return dict(f=f0, F=F0, v=v, beta=beta, y1=y1, y2=y2, y3=y3, yb=yb, lams=lam0, cS=0.0, cF=cF,
                m56sq=mA2 * np.sin(2 * beta) / 4, m4sq=meta02, cY=(metap2 - meta02) / 2,
                cG=(3 * F0**2 * mphi2 / (f0**2 + F0**2) - 3 * meta02) / (16 * F0**2))

class Motor:
    def __init__(self, p, D=4, alpha_ref=0.2427, verbose=False):
        self.p = p; self.D = D
        t0 = time.time()
        A = self.A = Alg(18, D)
        f, F, v, be = p['f'], p['F'], p['v'], p['beta']
        z = [A.var(k) for k in range(18)]
        h1 = [z[0] + A.const(v * np.sin(be)), z[1], z[2], z[3]]
        h2 = [z[4] + A.const(v * np.cos(be)), z[5], z[6], z[7]]
        ph, et, sg, chi = z[8:11], z[11:14], z[14], z[15:18]
        Pi = np.zeros((6, 6, A.N), complex)
        for a in (1, 2, 3):
            Pi[:4, :4] += np.einsum('ij,k->ijk', Tl[a], ph[a - 1]) + np.einsum('ij,k->ijk', Tr[a], et[a - 1])
        Pi[4, 5] = I_ * r2 * sg; Pi[5, 4] = -I_ * r2 * sg
        Pih = np.zeros((6, 6, A.N), complex)
        for j in range(4):
            Pih[j, 4] = I_ * r2 * h1[j]; Pih[j, 5] = I_ * r2 * h2[j]; Pih[4, j] = -I_ * r2 * h1[j]; Pih[5, j] = -I_ * r2 * h2[j]
        Pid = sum(np.einsum('ij,k->ijk', tau[a] / 2, chi[a - 1]) for a in (1, 2, 3))
        E1 = A.mexp(I_ * Pi / f); E2 = A.mexp(2 * I_ * Pih / f)
        Sig = A.mm(A.mm(E1, E2), E1)
        Dl = A.mexp(2 * I_ * Pid / F)
        self.Sig, self.Dl = Sig, Dl
        if verbose: print('  Sigma lista (%.1f s)' % (time.time() - t0), flush=True)
        # ---------------- potencial ----------------
        Sd = A.dagger(Sig); Dd = A.dagger(Dl)
        M26 = np.array([[0, 0, 1, I_, 0, 0], [1, -I_, 0, 0, 0, 0]]) * r2
        M26d = np.conj(M26).T
        V = 0.25 * f**4 * p['lams'] * (A.mul(Sig[4, 5], Sig[4, 5]) + A.mul(Sig[5, 4], Sig[5, 4]))
        tr = A.mm(A.mm(Dd, A.mconst(M26)), A.mm(Sig, A.mconst(M26d))) + A.mm(A.mm(Dl, A.mconst(M26)), A.mm(Sd, A.mconst(M26d)))
        V = V - f**2 / 4 * p['m4sq'] * (tr[0, 0] + tr[1, 1])
        V = V + p['m56sq'] * f**2 * (Sig[4, 5] + Sig[5, 4])
        V5 = -f**2 / 4 * Sig[4, 4]; V6 = -f**2 / 4 * Sig[5, 5]
        # terminos radiativos (Eqs. 37, 41, 71-75) en su forma INVARIANTE gauge (todo orden):
        #   c_G: -(16/3) sum_ab N_{Aa,Bb}^2  (Tr M_V^4; reproduce Eq. 37 y los terminos con h de Eq. 72)
        #   c_Y: (f^2/4) Tr|[T'3,Sigma]|^2   (M_B^2; reproduce exactamente Eqs. 41, 73, 74)
        #   c_F: c_F f^4 Sigma_55 (forma invariante de -c_F f^2 |h1|^2: mismo operador que m5^2, lo absorben los tadpoles)
        #   c_S: no se usa (c_S = 0 en el punto de referencia)
        if p['cS'] != 0: raise NotImplementedError('c_S != 0 requiere su forma invariante')
        from invariantes import invariantes
        OG, OY, OF = invariantes(A, Sig, Dl, p)
        Vp = p['cG'] * (-16 / 3) * OG + p['cY'] * OY + p['cF'] * f**4 * OF
        V = V + Vp
        # tadpoles exactos: grad V = 0 en h11, h21  ->  M5, M6
        g0, g5, g6 = V[1:19].real, V5[1:19].real, V6[1:19].real
        Mx = np.array([[g5[0], g6[0]], [g5[4], g6[4]]])
        self.M5, self.M6 = np.linalg.solve(Mx, -np.array([g0[0], g0[4]]))
        V = V + self.M5 * V5 + self.M6 * V6
        self.tadres = np.abs(V[1:19]).max()
        self.V, self.V5, self.V6 = V, V5, V6
        # ---------------- metrica cinetica  G_ab(z), a grado 2 ----------------
        A2 = Alg(18, 2) if D > 2 else A
        def low(X): return X[..., :A2.N]
        dS = [low(A.deriv(Sig, k)) for k in range(18)]
        dD = [low(A.deriv(Dl, k)) for k in range(18)]
        Gm = np.zeros((18, 18, A2.N), complex)
        for a in range(18):
            for b in range(a, 18):
                t = (f**2 / 4) * sum(A2.mul(np.conj(dS[a][i, j]), dS[b][i, j]) for i in range(6) for j in range(6))
                t = t + (F**2 / 2) * sum(A2.mul(np.conj(dD[a][i, j]), dD[b][i, j]) for i in range(2) for j in range(2))
                t = t.real.astype(complex)       # parte real (simetrizacion)
                Gm[a, b] = t; Gm[b, a] = t
        self.Gm, self.A2 = Gm, A2
        if verbose: print('  potencial y metrica listos (%.1f s)' % (time.time() - t0), flush=True)
        # ---------------- Yukawas (base de norma de fermiones) ----------------
        self.Yg = self._yukawas(Sig)
        # ---------------- base de masa ----------------
        self._base_masa(alpha_ref)
        if verbose: print('  base de masa (%.1f s)' % (time.time() - t0), flush=True)

    def _yukawas(self, Sig):
        A, p = self.A, self.p
        y1, y2, y3, yb = p['y1'], p['y2'], p['y3'], p['yb']
        iN = 1 / np.sqrt(y1**2 + y2**2); iN3 = 1 / np.sqrt(y1**2 + y3**2)
        def vec(d, base):
            M = np.zeros((6, len(base)), complex)
            for a in range(6):
                for k, c in d[a].items(): M[a, base.index(k)] += c
            return M
        def lin(*pairs):
            out = {}
            for c, d in pairs:
                for k, x in d.items(): out[k] = out.get(k, 0) + c * x
            return out
        one = lambda n: {n: 1.0}
        Qa1 = {'q31': y2*iN, 'Ta1': y1*iN}; Qa2 = {'q32': y2*iN, 'Ta2': y1*iN}
        Qa1p = {'q31': -y1*iN, 'Ta1': y2*iN}; Qa2p = {'q32': -y1*iN, 'Ta2': y2*iN}
        Qvec = vec([lin((-r2, Qa1), (-r2, one('Qb2'))), lin((I_*r2, Qa1), (-I_*r2, one('Qb2'))),
                    lin((r2, Qa2), (-r2, one('Qb1'))), lin((I_*r2, Qa2), (I_*r2, one('Qb1'))), one('Q5'), one('Q6')], LG)
        Qap = vec([lin((-r2, Qa1p)), lin((I_*r2, Qa1p)), lin((r2, Qa2p)), lin((I_*r2, Qa2p)), {}, {}], LG)
        Qb = vec([lin((-r2, one('q31'))), lin((I_*r2, one('q31'))), lin((r2, one('q32'))), lin((I_*r2, one('q32'))), {}, {}], LG)
        U5 = {'u3': y3*iN3, 'T5': y1*iN3}; U5p = {'u3': -y1*iN3, 'T5': y3*iN3}
        Ucvec = vec([lin((-r2, one('Ub1')), (-r2, one('Ua2'))), lin((I_*r2, one('Ub1')), (-I_*r2, one('Ua2'))),
                     lin((r2, one('Ub2')), (-r2, one('Ua1'))), lin((I_*r2, one('Ub2')), (I_*r2, one('Ua1'))), U5, one('U6')], RG)
        Uc5p = vec([{}, {}, {}, {}, U5p, {}], RG)
        Ucb = vec([{}, {}, {}, {}, one('d3'), {}], RG)
        Sm = np.diag([1, 1, 1, 1, -1, -1]).astype(complex)
        Tp2 = pad6(Tr[2])
        def bil(Ql, K, Ur, c):
            return c * np.einsum('ai,ijn,jb->abn', Ql.T, K, Ur)
        SmS = A.mm(A.mm(A.mconst(Sm), Sig), A.mconst(Sm))
        Yg = bil(Qvec, SmS, Ucvec, y1) + bil(Qap, Sig, Ucvec, y2) + bil(Qvec, Sig, Uc5p, y3)
        Yg = Yg + bil(Qb, A.mm(A.mconst(-2 * I_ * Tp2), Sig), Ucb, yb)
        return Yg * p['f']                      # L > LG_a (f Yg)_{ac} RG_c + h.c.

    def _base_masa(self, alpha_ref):
        A, p = self.A, self.p
        f, F, be = p['f'], p['F'], p['beta']
        N = np.sqrt(f**2 + F**2)
        # mapa de referencia z = A0 x  (rot de yukawas_v2 / sss_derivadas_gq)
        ca, sa, cb, sb = np.cos(alpha_ref), np.sin(alpha_ref), np.cos(be), np.sin(be)
        A0 = np.zeros((18, 18), complex)
        ix = {n: k for k, n in enumerate(nmS)}
        def put(row, d):
            for n, c in d.items(): A0[row, ix[n]] += c
        put(0, {'h0': ca, 'H0': -sa}); put(1, {'G0': sb, 'A0': -cb})
        put(2, {'Gp': r2*sb, 'Gm': r2*sb, 'Hp': -r2*cb, 'Hm': -r2*cb})
        put(3, {'Gp': -I_*r2*sb, 'Gm': I_*r2*sb, 'Hp': I_*r2*cb, 'Hm': -I_*r2*cb})
        put(4, {'h0': sa, 'H0': ca}); put(5, {'G0': cb, 'A0': sb})
        put(6, {'Gp': r2*cb, 'Gm': r2*cb, 'Hp': r2*sb, 'Hm': r2*sb})
        put(7, {'Gp': -I_*r2*cb, 'Gm': I_*r2*cb, 'Hp': -I_*r2*sb, 'Hm': I_*r2*sb})
        phys = [{'phip': r2, 'phim': r2}, {'phip': I_*r2, 'phim': -I_*r2}, {'phi0': 1}]
        gq = [{'Gqp': r2, 'Gqm': r2}, {'Gqp': I_*r2, 'Gqm': -I_*r2}, {'Gq0': 1}]
        for a in range(3):
            put(8 + a, {k: F / N * c for k, c in phys[a].items()}); put(8 + a, {k: f / N * c for k, c in gq[a].items()})
            put(15 + a, {k: -f / N * c for k, c in phys[a].items()}); put(15 + a, {k: F / N * c for k, c in gq[a].items()})
        put(11, {'etap': r2, 'etam': r2}); put(12, {'etap': I_*r2, 'etam': -I_*r2}); put(13, {'eta0': 1}); put(14, {'sig': 1})
        self.A0 = A0
        Kz = self.Gm[:, :, 0].real
        Mz = A.tensor(self.V, 2).real
        Kx = A0.T @ Kz @ A0; Mx = A0.T @ Mz @ A0
        T = np.zeros((18, 18), complex); m2 = np.zeros(18)
        # direcciones de Goldstone de la diagonal SU(2) (W ligero a orden principal): i[T_a, Sigma0]
        S0 = self.Sig[:, :, 0]
        J = np.stack([self.Sig[:, :, 1 + k].reshape(-1) for k in range(18)], axis=1)     # dSigma/dz (36 x 18)
        def gdir(Tg):
            rhs = (I_ * (Tg @ S0 - S0 @ Tg)).reshape(-1)
            sol = np.linalg.lstsq(J, rhs, rcond=None)[0]
            return np.linalg.solve(A0, sol)                      # en coordenadas x
        gT3 = gdir(pad6(Tl[3])); gT1 = gdir(pad6(Tl[1])); gT2 = gdir(pad6(Tl[2]))
        # ---- neutros ----
        Kn = Kx[np.ix_(NEU, NEU)].real; Mn = Mx[np.ix_(NEU, NEU)].real
        w, U = eigh(Mn, Kn)
        U = self._fija_goldstones(U, w, Kn, gT3[NEU].real, NEU.index(3), NEU.index(15))
        perm = self._asigna(U, Kn)
        for col, ref in perm.items():
            u = U[:, col]; s = np.sign(u[ref]) or 1
            T[NEU, NEU[ref]] = s * u; m2[NEU[ref]] = w[col]
        # ---- cargados: x_+^T H x_-  ----
        Hc = Kx[np.ix_(PLUS, MINUS)]; Mc = Mx[np.ix_(PLUS, MINUS)]
        self.herm = (np.abs(Hc - Hc.conj().T).max(), np.abs(Mc - Mc.conj().T).max())
        Hc = 0.5 * (Hc + Hc.conj().T); Mc = 0.5 * (Mc + Mc.conj().T)
        w, U = eigh(Mc, Hc)                                       # U^H Hc U = 1 ;  x_- = U y_-,  x_+ = conj(U) y_+
        gp = (gT1 - I_ * gT2)                                     # componente en el sector x_-
        if np.abs(gp[PLUS]).max() > np.abs(gp[MINUS]).max(): gp = gT1 + I_ * gT2
        U = self._fija_goldstones(U, w, Hc, gp[MINUS], MINUS.index(7), MINUS.index(17), herm=True)
        perm = self._asigna(U, Hc)
        for col, ref in perm.items():
            u = U[:, col]; ph = u[ref] / abs(u[ref]); u = u / ph
            T[MINUS, MINUS[ref]] = u; T[PLUS, PLUS[ref]] = np.conj(u); m2[MINUS[ref]] = m2[PLUS[ref]] = w[col]
        self.Tx = T; self.B = A0 @ T; self.m2 = m2
        Jc = np.zeros((18, 18))
        for i in range(18): Jc[i, conj[i]] = 1
        self.canon = np.abs(self.B.T @ Kz @ self.B - Jc).max()
        # ---------------- fermiones ----------------
        Mf = self.Yg[:, :, 0]
        self.RL = np.zeros((8, 8), complex); self.RR = np.zeros((8, 8), complex); self.mF = {}
        nombres = {'2/3': ['t', 'T6', 'Tb2', 'T5', 'Tau'], '-1/3': ['b', 'Tad'], '5/3': ['Tb5']}
        iF = {n: k for k, n in enumerate(FM)}
        for sec, (lg, rg) in SECT.items():
            il = [LG.index(x) for x in lg]; ir = [RG.index(x) for x in rg]
            Uu, s, Vh = svd(Mf[np.ix_(il, ir)])
            orden = np.argsort(s)
            for k, n in zip(orden, nombres[sec]):
                self.RL[il, iF[n]] = np.conj(Uu[:, k]); self.RR[ir, iF[n]] = -np.conj(Vh[k, :])
                self.mF[n] = s[k]
        self.fdiag = np.abs(self.RL.T @ Mf @ self.RR + np.diag([self.mF[n] for n in FM])).max()

    def _fija_goldstones(self, U, w, K, g, iG, iGq, herm=False):
        """en el subespacio sin masa, G = proyeccion (metrica K) de la direccion g; Gq = complemento ortogonal."""
        o = np.argsort(np.abs(w)); z = np.sort(o[:2])
        if abs(w[o[1]]) > 1e-6 * abs(w[o[2]]): raise RuntimeError('Goldstones: autovalores %s' % w[o[:3]])
        self.gold_w = getattr(self, 'gold_w', []) + [w[o[:2]]]
        Z = U[:, z]
        ip = (lambda a, b: np.conj(a) @ K @ b) if herm else (lambda a, b: a @ K @ b)
        c = np.array([ip(Z[:, k], np.asarray(g)) for k in range(2)])     # coordenadas de g en la base Z (Z ortonormal)
        gG = Z @ c; gG = gG / np.sqrt(abs(ip(gG, gG)))
        q = Z[:, 0] - gG * ip(gG, Z[:, 0]); n0 = abs(ip(q, q))
        if n0 < 1e-12: q = Z[:, 1] - gG * ip(gG, Z[:, 1])
        q = q / np.sqrt(abs(ip(q, q)))
        # orientar: G con la referencia iG, Gq con iGq
        if abs(gG[iGq]) > abs(gG[iG]) and abs(q[iG]) > abs(q[iGq]): gG, q = q, gG
        U = U.copy(); U[:, z[0]] = gG; U[:, z[1]] = q
        return U

    def _asigna(self, U, K):
        C = np.abs(U)            # x ~ canonico: U ~ permutacion
        r, c = linear_sum_assignment(-C)
        return {cc: rr for rr, cc in zip(r, c)}

if __name__ == '__main__':
    import sys
    f0 = float(sys.argv[1]) if len(sys.argv) > 1 else 1650.
    t = time.time()
    M = Motor(parametros(f0), D=int(sys.argv[2]) if len(sys.argv) > 2 else 4, verbose=True)
    print('tadpoles residuales %.2e   M5 %.6e  M6 %.6e' % (M.tadres, M.M5, M.M6))
    print('canonico %.2e   hermiticidad cargados %.1e %.1e   fermiones diag %.1e' % ((M.canon,) + M.herm + (M.fdiag,)))
    print('masas escalares:', {n: round(float(np.sign(x) * np.sqrt(abs(x))), 4) for n, x in zip(nmS, M.m2)})
    print('masas fermiones:', {n: round(x, 5) for n, x in M.mF.items()})
    print('tiempo %.1f s' % (time.time() - t))

def vW(M):
    """v_W (G_F) a nivel arbol a todo orden: L_eff de intercambio de A1, A2 (fermiones ligeros acoplados a SU(2)_A):
       G_F/sqrt2 = (N^-1)_11/8  ->  v_W^2 = 4/(N^-1)_11, con N la matriz de masa de (gA A1^1, gB A2^1)."""
    S0 = M.Sig[:, :, 0]; D0 = M.Dl[:, :, 0]; f, F = M.p['f'], M.p['F']
    T1 = pad6(Tl[1]); t1 = tau[1] / 2
    X = [I_ * T1 @ S0, -I_ * S0 @ T1]; Y = [I_ * t1 @ D0, -I_ * D0 @ t1]
    N = np.array([[(f**2 / 4) * np.trace(X[i].conj().T @ X[j]).real + (F**2 / 2) * np.trace(Y[i].conj().T @ Y[j]).real
                   for j in range(2)] for i in range(2)])
    return np.sqrt(4 / np.linalg.inv(N)[0, 0])

def calibra(f0, objetivo=dict(vW=246.22, mt=172.5, mb=4.18, mh=125.1, mA=1000.), D=2, verbose=False, x0=None):
    """ajusta (v, y3, yb, lambda0, m56^2) para reproducir v_W, m_t, m_b, m_h, m_A a todo orden."""
    p0 = parametros(f0)
    x = np.array(x0 if x0 is not None else [p0['v'], p0['y3'], p0['yb'], p0['lams'], p0['m56sq']], float)
    def pars(x):
        p = parametros(f0, v=x[0], y3=x[1], yb=x[2], lam0=x[3]); p['m56sq'] = x[4]; return p
    def obs(x):
        M = Motor(pars(x), D=D)
        return np.array([vW(M), M.mF['t'], M.mF['b'], np.sqrt(M.m2[0]), np.sqrt(M.m2[2])]), M
    tgt = np.array([objetivo[k] for k in ('vW', 'mt', 'mb', 'mh', 'mA')])
    for it in range(30):
        o, M = obs(x)
        r = o / tgt - 1
        if verbose: print('  it %d  residuos %s' % (it, np.array2string(r, precision=2)), flush=True)
        if np.abs(r).max() < 1e-11: break
        J = np.zeros((5, 5))
        for k in range(5):
            dx = np.zeros(5); dx[k] = 1e-6 * abs(x[k])
            J[:, k] = (obs(x + dx)[0] / tgt - obs(x - dx)[0] / tgt) / (2 * dx[k])
        x = x - np.linalg.solve(J, r)
    return pars(x), x
