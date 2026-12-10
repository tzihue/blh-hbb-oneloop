"""Interfaz tipo Modelo (polos_vertice.py / polos_neutros.py / alpha_OS/dalpha.py) para el motor a todo orden.
   M.y(K, i, j)  = derivada (CL, CR) del vertice S_K psibar_i psi_j   (= symfac * coef., como Modelo.Y)
   M.sss(legs)   = (c, alpha por pata):  regla/I = c + sum alpha_x k_x^2   (potencial + derivativos)
   M.m2, M.mF, M.mb;  M.R4[ext], M.R4ij[(i,j)]: d/dp^2 del seagull derivativo (para polos/dsig);
   tensores: V3, V4 (derivadas del potencial), G1, G2 (derivadas de la metrica), D5, D6 (dM^2/dm5^2, dM^2/dm6^2)."""
import numpy as np, itertools
import motor as mo
from serie import transforma

class ModeloNum:
    def __init__(self, p, D=4, verbose=False):
        M = self.mot = mo.Motor(p, D=D, verbose=verbose)
        A, B = M.A, M.B
        self.p = p; self.val = {}
        self.m2 = [float(x) if abs(x) > 1e-6 else 0.0 for x in M.m2]
        self.mF = dict(M.mF); self.mb = self.mF['b']
        self.vW = mo.vW(M)
        # potencial
        self.V3 = transforma(A.tensor(M.V, 3), B, [0, 1, 2])
        self.V4 = transforma(A.tensor(M.V, 4), B, [0, 1, 2, 3]) if D >= 4 else None
        self.D5 = transforma(A.tensor(M.V5, 2), B, [0, 1]); self.D6 = transforma(A.tensor(M.V6, 2), B, [0, 1])
        # metrica cinetica: G1[a,b,c] = d_c G_ab, G2[a,b,c,d] = d_c d_d G_ab  (base de masa)
        A2 = M.A2
        self.G0 = transforma(M.Gm[:, :, 0], B, [0, 1])
        self.G1 = transforma(A2.tensor(M.Gm, 1), B, [0, 1, 2])
        self.G2 = transforma(A2.tensor(M.Gm, 2), B, [0, 1, 2, 3])
        # Yukawas en la base de masa: Ym[k][j_L, i_R, campos...]
        self.Ym = {}
        for k in range(1, min(D, 3) + 1):
            T = transforma(A.tensor(M.Yg, k), B, list(range(2, 2 + k)))
            self.Ym[k] = np.einsum('ai,ab...,bj->ij...', M.RL, T, M.RR)
        self.iF = {n: k for k, n in enumerate(mo.FM)}
        self.R4 = {}; self.R4ij = {}

    def y(self, K, i, j):
        K = tuple(sorted(K)); k = len(K)
        if k not in self.Ym: return (0, 0)
        a, b = self.iF[i], self.iF[j]
        Kc = tuple(mo.conj[s] for s in K)
        CL = self.Ym[k][(b, a) + K]
        CR = np.conj(self.Ym[k][(a, b) + Kc])
        if abs(CL) < 1e-30 and abs(CR) < 1e-30: return (0, 0)
        return (complex(CL), complex(CR))

    def sss(self, legs):
        n = legs
        c = -self.V3[n[0], n[1], n[2]]
        C12 = -self.G1[n[0], n[1], n[2]]; C13 = -self.G1[n[0], n[2], n[1]]; C23 = -self.G1[n[1], n[2], n[0]]
        al = [0.5 * (C23 - C12 - C13), 0.5 * (C13 - C12 - C23), 0.5 * (C12 - C13 - C23)]
        c = complex(c); al = [complex(x) for x in al]
        if abs(c) < 1e-12: c = 0
        al = [x if abs(x) > 1e-16 else 0 for x in al]
        return c, al

    def R(self, i, j):
        """seagull derivativo S_i(p) S_j(-p) S Sbar:  {s: (dR/dpp, dR/dqq)}."""
        out = {}
        for s in range(18):
            if mo.conj[s] < s: continue
            sc = mo.conj[s]
            dpp = self.G2[i, j, s, sc]; dqq = self.G2[s, sc, i, j]
            if abs(dpp) > 1e-18 or abs(dqq) > 1e-18: out[s] = (complex(dpp).real, complex(dqq).real)
        return out

    def prepara_R4(self, pares):
        for (i, j) in pares:
            self.R4ij[(i, j)] = {s: v[0] for s, v in self.R(i, j).items()}
            if i == j: self.R4[i] = dict(self.R4ij[(i, j)])
