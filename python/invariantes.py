"""Formas invariantes de los terminos radiativos del potencial y comparacion con los desarrollos del articulo (v = 0).
   O_G = sum_ab N_{A a, B b}^2  (parte de Tr M_V^4 que depende de los campos; N de (f^2/8)Tr|DSigma|^2 + (F^2/4)Tr|DDelta|^2)
   O_Y = (f^2/4) Re Tr([T'3,Sigma]^+ [T'3,Sigma])   (M_B^2/gY^2)
   O_F = Sigma_55 (mismo operador que m5^2)."""
import numpy as np
from serie import Alg
import motor as mo
I_ = 1j; r2 = 1 / np.sqrt(2)

def campos(A, p, v):
    f, F, be = p['f'], p['F'], p['beta']
    z = [A.var(k) for k in range(18)]
    h1 = [z[0] + A.const(v * np.sin(be)), z[1], z[2], z[3]]
    h2 = [z[4] + A.const(v * np.cos(be)), z[5], z[6], z[7]]
    ph, et, sg, chi = z[8:11], z[11:14], z[14], z[15:18]
    Pi = np.zeros((6, 6, A.N), complex)
    for a in (1, 2, 3):
        Pi[:4, :4] += np.einsum('ij,k->ijk', mo.Tl[a], ph[a - 1]) + np.einsum('ij,k->ijk', mo.Tr[a], et[a - 1])
    Pi[4, 5] = I_ * r2 * sg; Pi[5, 4] = -I_ * r2 * sg
    Pih = np.zeros((6, 6, A.N), complex)
    for j in range(4):
        Pih[j, 4] = I_ * r2 * h1[j]; Pih[j, 5] = I_ * r2 * h2[j]; Pih[4, j] = -I_ * r2 * h1[j]; Pih[5, j] = -I_ * r2 * h2[j]
    Pid = sum(np.einsum('ij,k->ijk', mo.tau[a] / 2, chi[a - 1]) for a in (1, 2, 3))
    E1 = A.mexp(I_ * Pi / f); E2 = A.mexp(2 * I_ * Pih / f)
    Sig = A.mm(A.mm(E1, E2), E1); Dl = A.mexp(2 * I_ * Pid / F)
    return Sig, Dl, h1, h2, ph, et, sg, chi

def invariantes(A, Sig, Dl, p):
    f, F = p['f'], p['F']
    T = {a: A.mconst(mo.pad6(mo.Tl[a])) for a in (1, 2, 3)}
    t2 = {a: A.mconst(mo.tau[a] / 2) for a in (1, 2, 3)}
    X = {(1, a): I_ * A.mm(T[a], Sig) for a in (1, 2, 3)}; X.update({(2, a): -I_ * A.mm(Sig, T[a]) for a in (1, 2, 3)})
    Y = {(1, a): I_ * A.mm(t2[a], Dl) for a in (1, 2, 3)}; Y.update({(2, a): -I_ * A.mm(Dl, t2[a]) for a in (1, 2, 3)})
    def ip(P, Q, n):
        return sum(A.mul(np.conj(P[i, j]), Q[i, j]) for i in range(n) for j in range(n))
    OG = 0
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            N = (f**2 / 4) * ip(X[1, a], X[2, b], 6) + (F**2 / 2) * ip(Y[1, a], Y[2, b], 2)
            N = N.real.astype(complex)
            OG = OG + A.mul(N, N)
    T3p = A.mconst(mo.pad6(mo.Tr[3]))
    C = A.mm(T3p, Sig) - A.mm(Sig, T3p)
    OY = ((f**2 / 4) * ip(C, C, 6)).real.astype(complex)
    return OG, OY, Sig[4, 4]

if __name__ == '__main__':
    A = Alg(18, 4)
    p = mo.parametros(1435.)
    f, F = p['f'], p['F']
    Sig, Dl, h1, h2, ph, et, sg, chi = campos(A, p, 0.0)
    OG, OY, OF = invariantes(A, Sig, Dl, p)
    mul = A.mul
    h11 = sum(mul(x, x) for x in h1); h22 = sum(mul(x, x) for x in h2); hh_ = h11 + h22
    N = np.sqrt(f**2 + F**2)
    phphys = [(F * ph[a] - f * chi[a]) / N for a in range(3)]
    Phi2 = sum(mul(x, x) for x in phphys)
    e12 = mul(et[0], et[0]) + mul(et[1], et[1])
    Tp3 = np.zeros((6, 6), complex); Tp3[:4, :4] = np.array([[0,-1,0,0],[1,0,0,0],[0,0,0,1],[0,0,-1,0]]) * I_ / 2
    Pih = np.zeros((6, 6, A.N), complex)
    for j in range(4):
        Pih[j, 4] = I_*r2*h1[j]; Pih[j, 5] = I_*r2*h2[j]; Pih[4, j] = -I_*r2*h1[j]; Pih[5, j] = -I_*r2*h2[j]
    T3m = A.mconst(Tp3); P2 = A.mm(Pih, Pih); P3 = A.mm(P2, Pih); P4 = A.mm(P2, P2)
    q1 = A.mm(A.mm(P4, T3m), T3m); q2 = A.mm(A.mm(A.mm(P2, T3m), P2), T3m); q3 = A.mm(A.mm(A.mm(Pih, T3m), P3), T3m)
    quart = 8 * sum(q1[i, i] / 12 + q2[i, i] / 4 + q3[i, i] / 3 for i in range(6))
    VG = (f**2 + F**2) * (hh_ + 8 / 3 * Phi2) - 8 / 3 * F**2 / f**2 * (mul(hh_, hh_) / 16 + mul(Phi2, hh_) / 2 + mul(Phi2, Phi2) / 3)
    VY = (e12 + hh_ / 4) - 1 / f**2 * (mul(e12, e12) / 3 + mul(e12, mul(et[2], et[2])) / 3 + mul(e12, hh_) / 2 + quart)
    VF = -f**2 * h11
    i2 = A.idx[tuple([2] + [0] * 17)]       # h11^2
    for nm_, O, Vt in (('G', OG, VG), ('Y', OY, VY), ('F', OF, VF)):
        k = Vt[i2].real / O[i2].real
        O2 = O.copy(); O2[0] = 0; d = k * O2 - Vt; d[0] = 0
        print('%s: normalizacion %.6e   max|dif| grado 2: %.2e  grado 3: %.2e  grado 4: %.2e   (max |V| grado 4: %.2e)' % (
            nm_, k, np.abs(d[A.nd[1]:A.nd[2]]).max(), np.abs(d[A.nd[2]:A.nd[3]]).max(), np.abs(d[A.nd[3]:A.nd[4]]).max(),
            np.abs(Vt[A.nd[3]:A.nd[4]]).max()))
        bad = np.argsort(-np.abs(d))[:6]
        for b in bad:
            if abs(d[b]) > 1e-9 * np.abs(Vt).max():
                print('     ', [i for i, e in enumerate(A.mons[b]) for _ in range(e)], 'inv %.5e  articulo %.5e' % ((k * O2)[b].real, Vt[b].real))
