"""Exporta las reglas numericas del motor a todo orden (punto calibrado) a Mathematica, para vertices_gaugeless_v10.m.
   Un archivo por f:  reglas_v10/reglas_f<f>.m  con
     yukN[{K...}, fb, ff] = {CL, CR}        (= vFS/I de v9: coeficientes de PL, PR; K ordenado como nmS)
     sssN[{a, b, c}]      = {c0, {al_a, al_b, al_c}}   (clave ordenada; regla/I = c0 + sum al k^2)
     cuartN[{i, j}]       = {{s, c_s}}       (Sigma'_ij += sum c_s A0(m_s^2)/16pi^2, como cuart[] de v9)
     m2N[s] (0 para Goldstones -> lamIR en v10), mFN[F], coefN (c_v, c_f, c_b, ...), polosPy (control de polos)."""
import sys, os, pickle, numpy as np, itertools
import motor as mo, modelo_num as mn, polo_todo as pt
nmS, FM, conj = mo.nmS, mo.FM, mo.conj
EXT = [0, 1, 2, 3, 6, 7, 14]          # h0 H0 A0 G0 Gp Gm sig: patas externas de vertices SSS que usa v10

def num(x):
    x = complex(x)
    def fm(r):
        m, e = ('%.14e' % r).split('e')
        return m if int(e) == 0 else '%s*^%d' % (m, int(e))
    if abs(x.imag) < 1e-300 or abs(x.imag) < 1e-14 * abs(x.real): return fm(x.real)
    if abs(x.real) < 1e-14 * abs(x.imag): return 'Complex[0, %s]' % fm(x.imag)
    return 'Complex[%s, %s]' % (fm(x.real), fm(x.imag))
def lst(names): return '{' + ', '.join('"%s"' % n for n in names) + '}'

def exporta(f0, tabla):
    p, _ = mo.calibra(f0)
    M = mn.ModeloNum(p, D=4)
    L = ['(* generado por todo_orden/exporta_v10.py: reglas a todo orden en v/f, f = %g GeV (punto calibrado) *)' % f0,
         '(* parametros: ' + ', '.join('%s = %.10g' % (k, p[k]) for k in ('v', 'beta', 'y3', 'yb', 'lams', 'm56sq', 'F', 'y1', 'y2', 'cY', 'cG')) + ' *)',
         'Clear[yukN, sssN, cuartN]; yukN[___] := {0, 0}; sssN[___] := {0, {0, 0, 0}}; cuartN[___] := {};']
    L.append('m2N = <|' + ', '.join('"%s" -> %s' % (n, num(M.m2[i])) for i, n in enumerate(nmS)) + '|>;')
    L.append('mFN = <|' + ', '.join('"%s" -> %s' % (n, num(M.mF[n])) for n in FM) + '|>;')
    ny = 0
    def puty(K, a, b):
        nonlocal ny
        y = M.y(K, a, b)
        if y == (0, 0) or max(abs(y[0]), abs(y[1])) < 1e-30: return
        L.append('yukN[%s, "%s", "%s"] = {%s, %s};' % (lst([nmS[k] for k in K]), a, b, num(y[0]), num(y[1]))); ny += 1
    for s in range(18):
        for a in FM:
            for b in FM: puty((s,), a, b)
    for s1, s2 in itertools.combinations_with_replacement(range(18), 2):
        for X in FM:
            puty((s1, s2), 'b', X)
            if X != 'b': puty((s1, s2), X, 'b')
    for s in range(18):
        if conj[s] >= s: puty(tuple(sorted((0, s, conj[s]))), 'b', 'b')
    nsss = 0
    for key in itertools.combinations_with_replacement(range(18), 3):
        if not any(k in EXT for k in key): continue
        c, al = M.sss(key)
        if c == 0 and not any(al): continue
        L.append('sssN[%s] = {%s, {%s}};' % (lst([nmS[k] for k in key]), num(c), ', '.join(num(a) for a in al))); nsss += 1
    for (i, j) in [(0, 0), (1, 0), (14, 0), (6, 7), (2, 3)]:
        R = M.R(i, j)
        it = ['{"%s", %s}' % (nmS[s], num(-(0.5 if conj[s] == s else 1.0) * v[0])) for s, v in R.items() if abs(v[0]) > 1e-30]
        L.append('cuartN[{"%s", "%s"}] = {%s};' % (nmS[i], nmS[j], ', '.join(it)))
    # coeficientes del esquema (polo_todo / tabla_polo) y polos de control (Python)
    r = pt.polo(f0, verbose=False)
    Mt = mo.Motor(p, D=2); K = Mt.Gm[:, :, 0].real
    O = pt.msqrt(K[np.ix_(pt.EVEN, pt.EVEN)], +1) @ Mt.B[np.ix_(pt.EVEN, [0, 1, 14])].real
    d = {}
    for k in ('v', 'f'):
        hs = 1e-4 * p[k]; q1 = dict(p); q1[k] += hs; q2 = dict(p); q2[k] -= hs
        d[k] = (np.array(pt.obs_ref(q1, O)) - np.array(pt.obs_ref(q2, O))) / (2 * hs) * p[k]
    cf = d['f'][0] - d['v'][0] * d['f'][1] / d['v'][1]
    PA = r['P'] + cf * r['dv']
    L.append('coefN = <|"cv" -> %s, "cf" -> %s, "cb" -> %s, "vparam" -> %s, "vW" -> %s|>;'
             % (num(r['c_v']), num(cf), num(r['c_b']), num(p['v']), num(M.vW)))
    L.append('polosPy = <|"vert+CT" -> %s, "zH" -> %s, "zSig" -> %s, "dv" -> %s, "dbeta" -> %s, "PA" -> %s, "PB" -> %s|>;'
             % tuple(num(x) for x in (r['base'], r['zH'], r['zS'], r['dv'], r['db'], PA, r['P'])))
    nombre = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mathematica', 'reglas_v10', 'reglas_f%d.m' % round(f0))
    open(nombre, 'w').write('\n'.join(L) + '\n')
    print('f = %7.0f: %d Yukawas, %d SSS -> %s   (P_A = %+.6f)' % (f0, ny, nsss, nombre, PA), flush=True)

if __name__ == '__main__':
    fs = [float(x) for x in sys.argv[1:]] or [1435., 1475., 1500., 1550., 1590., 1600., 1610., 1650., 1700., 1750., 1800.,
                                              1900., 2000., 2500., 3000., 5000., 10000., 30000., 100000.]
    for f0 in fs: exporta(f0, None)
