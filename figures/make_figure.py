"""Delta kappa_b/kappa_b (esquema G_F + alpha, beta on-shell, f con el Goldstone = esquema A):
   v10 (reglas a all orders in v/f, vertices_gaugeless_v10.m) frente a v9 (reglas truncadas a O(v^2/f^2)).
   Delta kappa_b(mu)/kappa_b = Re F(m_h) + (polo/16pi^2) log(mu^2/m_h^2);  central mu = f, banda f/2 <= mu <= 2f."""
import sys, math, numpy as np, matplotlib
import os; AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(AQUI, '..', 'results'))
from datos_v9 import dat as d9, MH, SM
from datos_v10 import dat as d10
matplotlib.use('Agg'); import matplotlib.pyplot as plt
MARK = (1650., 2000., 3000., 5000., 1e4, 3e4, 1e5)
mk = lambda f: [i for i, x in enumerate(f) if x in MARK]
K = 16 * math.pi**2
def serie(dat):
    f = np.array([d[0] for d in dat]); p = np.array([d[3] for d in dat]); F = np.array([d[4] for d in dat])
    dk = lambda mu: 100 * (F + p / K * np.log(mu**2 / MH**2))
    return f, dk(f), dk(2 * f), dk(f / 2)
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
V10, V10B = '#257de0', '#b6d5f8'
V9, V9B = '#f47230', '#fde0cf'
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 10,
                     'axes.edgecolor': TXT2, 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True)
f9, c9, lo9, hi9 = serie(d9); f10, c10, lo10, hi10 = serie(d10)
for ax, off in ((a1, 0.0), (a2, 100 * SM)):
    ax.fill_between(f9, np.minimum(lo9, hi9) - off, np.maximum(lo9, hi9) - off, color=V9B, lw=0, alpha=0.85,
                    label=r'v9: $f/2\leq\mu\leq2f$')
    ax.fill_between(f10, np.minimum(lo10, hi10) - off, np.maximum(lo10, hi10) - off, color=V10B, lw=0, alpha=0.9,
                    label=r'v10: $f/2\leq\mu\leq2f$')
    ax.plot(f9, c9 - off, color=V9, lw=2, ls=(0, (5, 2)), marker='s', ms=4, mec='white', mew=1.0, markevery=mk(f9),
            label=r'v9: truncated at $\mathcal{O}(v^2/f^2)$, $\mu=f$')
    ax.plot(f10, c10 - off, color=V10, lw=2, marker='o', ms=4.5, mec='white', mew=1.2, markevery=mk(f10),
            label=r'v10: all orders in $v/f$, $\mu=f$')
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.axvspan(1300, 1630 / 0.99, color='#d9d9d9', alpha=0.6, lw=0, zorder=0)
    ax.set_xscale('log'); ax.set_xlim(1300, 1.15e5)
    ax.set_xlabel(r'$f$ [GeV]')
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
a1.axhline(100 * SM, color=TXT, lw=1, ls=':')
a1.text(2.4e4, 100 * SM - 0.09, r'SM ($-0.138\,\%$)', color=TXT, fontsize=9)
a1.set_ylim(-0.75, 0.75); a1.set_ylabel(r'$\Delta\kappa_b/\kappa_b$ [%]')
a1.set_title(r'(a) $G_F$ scheme, on-shell $\alpha,\beta$', color=TXT, fontsize=10, loc='left')
a1.legend(frameon=False, loc='upper right', labelcolor=TXT, fontsize=8)
a2.set_ylim(-0.55, 0.75); a2.set_ylabel(r'$(\Delta\kappa_b^{\rm BLH}-\Delta\kappa_b^{\rm SM})/\kappa_b$ [%]')
a2.set_title(r'(b) BLH contribution', color=TXT, fontsize=10, loc='left')
# etiquetas directas selectivas
def etiqueta(fx, f, c, dxy):
    i = list(f).index(fx); y = c[i] - 100 * SM
    a2.annotate(r'$%+.2f\,\%%$' % y, (fx, y), xytext=dxy, textcoords='offset points', fontsize=8.5, color=TXT,
                bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.8))
etiqueta(1650., f10, c10, (6, 6)); etiqueta(3000., f10, c10, (6, 6))
etiqueta(1650., f9, c9, (8, -4)); etiqueta(3000., f9, c9, (8, -12))
a2.plot([4.2e3, 5.2e3], [0.56, 0.56], color=V10, lw=2); a2.text(5.6e3, 0.545, 'v10 (all orders)', color=TXT, fontsize=8.5)
a2.plot([4.2e3, 5.2e3], [0.47, 0.47], color=V9, lw=2, ls=(0, (5, 2))); a2.text(5.6e3, 0.455, 'v9 (truncated)', color=TXT, fontsize=8.5)
for ax in (a1, a2):
    ax.text(1455, ax.get_ylim()[1] - 0.03, r'excluded by $T^{5/3}$ searches', rotation=90, va='top', ha='center',
            fontsize=7, color=TXT, bbox=dict(boxstyle='square,pad=0.15', fc='#ececec', ec='none', alpha=0.9))
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(AQUI, 'dkappa_b_vs_f_v10_en.' + ext), dpi=200)
print('mu = f  (v9 / v10):')
for fx in (1650., 2000., 3000., 1e4, 1e5):
    i9 = list(f9).index(fx); i10 = list(f10).index(fx)
    print('  f=%6.0f  v9 %+.3f%% [%+.3f, %+.3f]   v10 %+.3f%% [%+.3f, %+.3f]' % (fx, c9[i9], min(lo9[i9], hi9[i9]), max(lo9[i9], hi9[i9]),
          c10[i10], min(lo10[i10], hi10[i10]), max(lo10[i10], hi10[i10])))
