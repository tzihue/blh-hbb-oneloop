"""Series de potencias truncadas en n variables (grado <= D), coeficientes complejos, y matrices de series.
   Monomios ordenados por grado (el prefijo de grado <= d es el mismo para todo D >= d)."""
import itertools, numpy as np
from scipy import sparse

class Alg:
    def __init__(self, n, D):
        self.n, self.D = n, D
        mons = []
        for d in range(D + 1):
            for c in itertools.combinations_with_replacement(range(n), d):
                e = [0] * n
                for k in c: e[k] += 1
                mons.append(tuple(e))
        self.mons = mons; self.N = len(mons)
        self.idx = {m: i for i, m in enumerate(mons)}
        self.deg = np.array([sum(m) for m in mons])
        self.nd = [int(np.sum(self.deg <= d)) for d in range(D + 1)]      # numero de monomios de grado <= d
        I, J, K = [], [], []
        E = np.array(mons)
        for i, mi in enumerate(mons):
            di = sum(mi)
            for j in range(self.nd[D - di]):
                I.append(i); J.append(j); K.append(self.idx[tuple(E[i] + E[j])])
        self.I = np.array(I); self.J = np.array(J); self.K = np.array(K)
        P = len(I)
        self.S = sparse.csr_matrix((np.ones(P), (np.arange(P), self.K)), shape=(P, self.N))
        # derivadas: d/dx_k de monomio i -> (coef, indice)
        self.dtab = []
        for k in range(n):
            src, dst, cf = [], [], []
            for i, m in enumerate(mons):
                if m[k] > 0:
                    m2 = list(m); m2[k] -= 1
                    src.append(i); dst.append(self.idx[tuple(m2)]); cf.append(m[k])
            self.dtab.append((np.array(src), np.array(dst), np.array(cf, float)))

    # ---- escalares ----
    def const(self, c):
        a = np.zeros(self.N, complex); a[0] = c; return a
    def var(self, k, c0=0.0):
        a = np.zeros(self.N, complex); a[0] = c0; a[1 + k] = 1.0; return a
    def mul(self, a, b):
        w = a[self.I] * b[self.J]
        return np.bincount(self.K, w.real, self.N) + 1j * np.bincount(self.K, w.imag, self.N)
    def deriv(self, a, k):
        src, dst, cf = self.dtab[k]
        out = np.zeros(a.shape, complex)
        out[..., dst] = a[..., src] * cf
        return out
    def trunc(self, a, d):
        out = a.copy(); out[..., self.nd[d]:] = 0; return out

    # ---- matrices de series: arreglos (r, c, N) ----
    def mconst(self, M):
        M = np.asarray(M, complex); out = np.zeros(M.shape + (self.N,), complex); out[..., 0] = M; return out
    def mm(self, A, B):
        r, k = A.shape[0], B.shape[1]
        W = np.einsum('ijp,jkp->ikp', A[:, :, self.I], B[:, :, self.J]).reshape(r * k, -1)
        out = (self.S.T @ W.real.T).T + 1j * (self.S.T @ W.imag.T).T
        return np.asarray(out).reshape(r, k, self.N)
    def mexp(self, A, tol=1e-17):
        """exp de una matriz de series (escalado y cuadrado)."""
        nrm = np.abs(A[..., 0]).sum(axis=1).max()
        s = max(0, int(np.ceil(np.log2(max(nrm, 1e-300) / 0.25)))) if nrm > 0.25 else 0
        B = A / 2**s
        n = A.shape[0]
        out = self.mconst(np.eye(n)); P = self.mconst(np.eye(n))
        for k in range(1, 60):
            P = self.mm(P, B) / k
            out = out + P
            if np.abs(P).max() < tol: break
        for _ in range(s): out = self.mm(out, out)
        return out
    def dagger(self, A):     # variables reales: conjugar coeficientes
        return np.conj(np.swapaxes(A, 0, 1))

    # ---- tensores de derivadas en 0 ----
    def tensor(self, a, d):
        """d-esima derivada en 0 como tensor simetrico (n,)*d; a puede tener ejes previos (..., N)."""
        sh = a.shape[:-1]
        T = np.zeros(sh + (self.n,) * d, complex)
        for i in range(self.nd[d - 1] if d > 0 else 0, self.nd[d]):
            m = self.mons[i]
            if sum(m) != d: continue
            fac = 1.0
            for e in m:
                for q in range(2, e + 1): fac *= q
            c = a[..., i] * fac
            if not np.any(c): continue
            ks = [k for k, e in enumerate(m) for _ in range(e)]
            for p in set(itertools.permutations(ks)):
                T[(Ellipsis,) + p] = c
        return T

def transforma(T, B, ejes):
    """aplica z = B y a los ejes indicados (contraccion T_{..a..} B_{a b})."""
    for ax in ejes:
        T = np.moveaxis(np.tensordot(T, B, axes=([ax], [0])), -1, ax)
    return T
