"""Identidades de Goldstone a un lazo con los acoplamientos a todo orden (tadpoles por m5^2, m6^2)."""
import sys, numpy as np, time
import motor as mo, modelo_num as mn, sigma_num as sn
h, H, A, G0, Hp, Hm, Gp, Gm, Gq0, Gqp, Gqm = 0, 1, 2, 3, 4, 5, 6, 7, 15, 16, 17
for f0 in [float(x) for x in sys.argv[1:]] or [1650.]:
    t = time.time()
    p, _ = mo.calibra(f0)
    M = mn.ModeloNum(p, D=4)
    D5, D6 = M.D5.real, M.D6.real
    sGG = sn.PF(lambda: sn.sigma(M, G0, G0, 0.0)); sGA = sn.PF(lambda: sn.sigma(M, A, G0, 0.0))
    Mx = np.array([[D5[G0, G0], D6[G0, G0]], [D5[A, G0], D6[A, G0]]])
    dM = [np.linalg.solve(Mx, np.array([sGG[k], sGA[k]])) for k in (0, 1)]
    dT = lambda i, j: tuple(D5[i, j] * dM[k][0] + D6[i, j] * dM[k][1] for k in (0, 1))
    print('\n==== f = %.0f (calibrado: v %.4f  y3 %.5f  yb %.6f  lambda0 %.5f  m56^2 %.1f) ====' % (
        f0, p['v'], p['y3'], p['yb'], p['lams'], p['m56sq']))
    print('  masas: ' + ' '.join('%s %.2f' % (n, np.sqrt(abs(m))) for n, m in zip(mo.nmS, M.m2) if n in ('h0', 'H0', 'A0', 'Hp', 'phi0', 'eta0', 'etap', 'sig')))
    for nm, (i, j) in (('G+G-', (Gp, Gm)), ('H+G-', (Hp, Gm)), ('G0Gq0', (G0, Gq0)), ('Gq0Gq0', (Gq0, Gq0)),
                       ('Gq+Gq-', (Gqp, Gqm)), ('G+Gq-', (Gp, Gqm)), ('A0Gq0', (A, Gq0))):
        s = sn.PF(lambda: sn.sigma(M, i, j, 0.0)); d = dT(i, j)
        esc = max(abs(sGG[0]), 1)
        print('  %-7s Sigma(0) polo %+.6e fin %+.6e | dT polo %+.6e fin %+.6e | (Sigma-dT)/|Sigma_GG| polo %+.1e fin %+.1e'
              % (nm, s[0], s[1], d[0], d[1], (s[0] - d[0]) / esc, (s[1] - d[1]) / max(abs(sGG[1]), 1)))
    print('  (%.0f s)' % (time.time() - t), flush=True)
