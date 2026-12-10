"""Control: relee reglas_v10/reglas_f<f>.m (sintaxis Mathematica) y recalcula el polo con polos()/dsig() de v9-Python."""
import os, re, sys, numpy as np, mpmath as mp
AQUI = os.path.dirname(os.path.abspath(__file__)); os.chdir(AQUI)
_s = open('polos_vertice.py').read(); exec(_s[:_s.rindex('if __name__')])
_s = open('polos_neutros.py').read(); exec(_s[_s.index('PAR = '):_s.rindex('if __name__')])
os.chdir(AQUI)
def val(t):
    t = t.strip()
    m = re.fullmatch(r'Complex\[(.*), (.*)\]', t)
    if m: return complex(val(m.group(1)).real, val(m.group(2)).real)
    return complex(float(t.replace('*^', 'e')))
def tope(t):
    out, d, cur = [], 0, ''
    for ch in t:
        if ch == '[': d += 1
        if ch == ']': d -= 1
        if ch == ',' and d == 0: out.append(cur); cur = ''
        else: cur += ch
    return out + [cur]
def nombres(t): return tuple(re.findall(r'"([^"]+)"', t))
class Relee:
    def __init__(self, f0):
        txt = open(os.path.join(AQUI, '..', 'mathematica', 'reglas_v10', 'reglas_f%d.m') % round(f0)).read()
        self.Y, self.S, self.C = {}, {}, {}
        ix = {n: i for i, n in enumerate(nmS)}
        for l in txt.splitlines():
            if l.startswith('m2N'): self.m2 = [val(x).real for x in re.findall(r'-> ([^,|]+)', l)]
            elif l.startswith('mFN'): self.mF = dict(zip(re.findall(r'"(\w+)" ->', l), [val(x).real for x in re.findall(r'-> ([^,|]+)', l)]))
            elif l.startswith('yukN['):
                m = re.fullmatch(r'yukN\[\{(.*)\}, "(\w+)", "(\w+)"\] = \{(.*)\};', l)
                a, b = tope(m.group(4))
                self.Y[(tuple(ix[n] for n in nombres(m.group(1))), m.group(2), m.group(3))] = (val(a), val(b))
            elif l.startswith('sssN['):
                m = re.fullmatch(r'sssN\[\{(.*?)\}\] = \{(.*), \{(.*)\}\};', l)
                self.S[tuple(ix[n] for n in nombres(m.group(1)))] = (val(m.group(2)), [val(x) for x in tope(m.group(3))])
            elif l.startswith('cuartN['):
                m = re.fullmatch(r'cuartN\[\{"(\w+)", "(\w+)"\}\] = \{(.*)\};', l)
                self.C[(ix[m.group(1)], ix[m.group(2)])] = {ix[n]: val(c).real for n, c in re.findall(r'\{"(\w+)", ([^}]+)\}', m.group(3))}
            elif l.startswith('polosPy'): self.py = dict(re.findall(r'"([^"]+)" -> ([^,|]+)', l))
        self.mb = self.mF['b']; self.val = {}
        self.R4 = {0: {s: -c / (0.5 if conj[s] == s else 1.0) for s, c in self.C[(0, 0)].items()}}
        self.R4ij = {k: {s: -c / (0.5 if conj[s] == s else 1.0) for s, c in v.items()} for k, v in self.C.items()}
        self.R4ij[(3, 2)] = self.R4ij[(2, 3)]
    def y(self, K, i, j): return self.Y.get((tuple(sorted(K)), i, j), (0, 0))
    def sss(self, legs):
        key = tuple(sorted(legs)); c, alk = self.S.get(key, (0, [0, 0, 0]))
        al = [0, 0, 0]; usado = [False] * 3
        for n, l in enumerate(legs):
            for q in range(3):
                if not usado[q] and key[q] == l: usado[q] = True; al[n] = alk[q]; break
        return c, al
mp.mp.dps = 20
for f0 in [float(x) for x in sys.argv[1:]] or [1650.]:
    M = Relee(f0)
    r = polos(M, ext=0); g = r['g'][0]
    zH = -0.5 * dsig(M, 1, 0, M.m2[0]) * M.y((1,), 'b', 'b')[0] / g
    zS = -0.5 * dsig(M, 14, 0, M.m2[0]) * M.y((14,), 'b', 'b')[0] / g
    dv = -0.5 * dsig(M, 6, 7, 0.); db = 0.5 * dsig(M, 2, 3, 0.)
    txt = open(os.path.join(AQUI, '..', 'mathematica', 'reglas_v10', 'reglas_f%d.m') % round(f0)).read()
    cf = {k: val(v).real for k, v in re.findall(r'"(\w+)" -> ([^,|]+)', txt.split('coefN = ')[1].split(';')[0])}
    PA = complex(r['totL'] / g + zH + zS + (cf['cv'] + cf['cf']) * dv + cf['cb'] * db).real
    print('f = %7.0f  releido: P_A = %+.8f  (Python directo %+.8f)   vert+CT %+.6f (%+.6f)  |L-R| %.1e'
          % (f0, PA, val(M.py['PA']).real, complex(r['totL'] / g).real, val(M.py['vert+CT']).real, abs(r['totL'] - r['totR']) / abs(g)))
