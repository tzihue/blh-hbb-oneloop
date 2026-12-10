"""Polo UV de delta kappa_b (h -> b bbar) con los acoplamientos a todo orden en v/f, mismo esquema que v9:
   mb on-shell, v_W por G_F, alpha y beta on-shell, kappa_b en MS-bar.
     P = [vertice 1PI + g(dZh/2 + (dZL+dZR)/2)]/g + dmb/mb + 1/2 sum_{j=H,sig} dZsym_jh g_j/g + c_v dvW/vW + c_b dbeta
   c_v = d ln(g/mb)/d ln vW |_(beta, angulos CP-par fijos),  c_b = d ln(g/mb)/d beta |_(vW, angulos fijos)
   (angulos CP-par fijos = coordenadas de h en la base Loewdin de (h11, h21, sigma); en v9 c_v = -1, c_b = dlg)."""
import os, sys, time, numpy as np, mpmath as mp
import motor as mo, modelo_num as mn
AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(AQUI)
_s = open('polos_vertice.py').read(); exec(_s[:_s.rindex('if __name__')])
_s = open('polos_neutros.py').read(); exec(_s[_s.index('PAR = '):_s.rindex('if __name__')])
os.chdir(AQUI)
mp.mp.dps = 20
h, H, A, G0, Gp, Gm, SG = 0, 1, 2, 3, 6, 7, 14
EVEN = [0, 4, 14]; ODD = [1, 5, 10, 13, 17]

def msqrt(K, s=+1):
    w, V = np.linalg.eigh(K); return V @ np.diag(w**(s * 0.5)) @ V.T

def obs_ref(p, O):
    """ln|g_h/mb| con angulos CP-par fijos (O), ln vW, beta_G, para el lagrangiano p (Motor D=2)."""
    Mt = mo.Motor(p, D=2)
    K = Mt.Gm[:, :, 0].real
    E = np.zeros((18, 3)); E[EVEN] = msqrt(K[np.ix_(EVEN, EVEN)], -1)
    u = E @ O[:, 0]
    ib = mo.FM.index('b')
    Y1 = Mt.A.tensor(Mt.Yg, 1)
    g = np.einsum('a,abz,b,z->', Mt.RL[:, ib], Y1, Mt.RR[:, ib], u)
    Ko = K[np.ix_(ODD, ODD)]; c = msqrt(Ko, +1) @ Mt.B[ODD, 3].real
    return np.log(abs(g / Mt.mF['b'])), np.log(mo.vW(Mt)), np.arctan2(c[0], c[1])

def coeficientes(p, M):
    K = M.mot.Gm[:, :, 0].real
    O = msqrt(K[np.ix_(EVEN, EVEN)], +1) @ M.mot.B[np.ix_(EVEN, [0, 1, 14])].real
    der = {}
    for k, hstep in (('v', 1e-4 * p['v']), ('beta', 1e-5)):
        q1 = dict(p); q1[k] += hstep; q2 = dict(p); q2[k] -= hstep
        a, b = np.array(obs_ref(q1, O)), np.array(obs_ref(q2, O))
        der[k] = (a - b) / (2 * hstep)
    a_v, w_v, bG_v = der['v']; a_b, w_b, bG_b = der['beta']
    c_v = a_v / w_v
    c_b = a_b - a_v * w_b / w_v                       # vW fijo
    dbG = bG_b - bG_v * w_b / w_v                     # d beta_G / d beta con vW fijo
    return dict(c_v=c_v, c_b=c_b, dbG=dbG, O=O, base=obs_ref(p, O))

def polo(f0, verbose=True):
    t0 = time.time()
    p, _ = mo.calibra(f0)
    M = mn.ModeloNum(p, D=4)
    M.prepara_R4([(h, h), (H, h), (SG, h), (Gp, Gm), (G0, A), (A, G0)])
    r = polos(M, ext=h); g = r['g'][0]
    gH = M.y((H,), 'b', 'b')[0]; gS = M.y((SG,), 'b', 'b')[0]
    mh2 = M.m2[h]
    zH = -0.5 * complex(dsig(M, H, h, mh2)) * gH / g
    zS = -0.5 * complex(dsig(M, SG, h, mh2)) * gS / g
    dv = -0.5 * complex(dsig(M, Gp, Gm, 0.))
    db = 0.5 * complex(dsig(M, A, G0, 0.))            # J = -1 (v9)
    C = coeficientes(p, M)
    base = complex(r['totL'] / g)
    P_v9like = base + zH + C['c_v'] * dv + C['c_b'] * db
    out = dict(f=f0, p=p, base=base.real, zH=zH.real, zS=zS.real, dv=dv.real, db=db.real, c_v=C['c_v'], c_b=C['c_b'],
               dbG=C['dbG'], P=(P_v9like + zS).real, P_sinS=P_v9like.real, gH=(gH / g).real, gS=(gS / g).real,
               LR=abs(r['totL'] - r['totR']) / abs(g), terms={t: (r['FL'][t] / g).real for t in r['FL']},
               dmb=r['dmb'].real, dZh=r['dZh'].real, dZL=r['dZL'].real, dZR=r['dZR'].real, t=time.time() - t0)
    if verbose:
        print('f = %7.0f | vert+CT %+.5f  zH %+.5f  zSig %+.2e  c_v %+.5f x dv %+.5f  c_b %+.5f x db %+.5f'
              ' (dbG/db %.5f) | POLO %+.5f  (sin sigma %+.5f)  |L-R| %.0e  [%.0f s]'
              % (f0, out['base'], out['zH'], out['zS'], out['c_v'], out['dv'], out['c_b'], out['db'], out['dbG'],
                 out['P'], out['P_sinS'], out['LR'], out['t']), flush=True)
    return out

if __name__ == '__main__':
    import pickle
    fs = [float(x) for x in sys.argv[1:]] or [1435., 2000., 3000., 5000., 1e4, 3e4, 1e5]
    res = [polo(f0) for f0 in fs]
    pickle.dump(res, open('polo_todo.pkl', 'wb'))
