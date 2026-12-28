"""Draw the figures of the article from data/ (run gaussian_test.py and
cost_comparison.py first).

Figure 2 was drawn with pgfplots from the same coefficients and is included as a file.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from gaussian_test import A, FINAL_TIME, LENGTH, SIGMA0, exact_in_time, get_scheme
from mmband.optimizer import transfer
from mmband.solver import gaussian_moments
from mmband.stencils import standard_gradient
from mmband.tables import DATA, load

OUT = Path(__file__).resolve().parent/'figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.labelsize': 8.5,
                     'axes.titlesize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.dpi': 400, 'pdf.fonttype': 42,
                     'mathtext.fontset': 'dejavusans'})
BLUE, ORANGE, GREEN, PURPLE = '#0072B2', '#C44E00', '#00795A', '#8A4B94'


def save(fig, name):
    fig.savefig(OUT/f'{name}.png')
    fig.savefig(OUT/f'{name}.pdf')
    return fig


def box(ax, x, y, w, h, title, lines, color, size=(8.5, 7.5)):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.08',
                                fc=color, ec='#444444', lw=.8))
    ax.text(x+.12, y+h-.13, title, ha='left', va='top', fontsize=size[0], fontweight='bold')
    ax.text(x+.12, y+h-.42*size[0]/8.5, lines, ha='left', va='top', fontsize=size[1], linespacing=1.4)


def arrow(ax, start, end, **kw):
    ax.annotate('', end, start, arrowprops=dict(arrowstyle='-|>', color='#444444', lw=1.1,
                                                shrinkA=0, shrinkB=0, **kw))


def workflow():
    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    ax.set(xlim=(0, 6.3), ylim=(0, 4.3)); ax.axis('off')
    fig.subplots_adjust(0, 0, 1, 1)
    pale, blue, green = '#F2F2F2', '#DCEBF5', '#DDF0E8'
    box(ax, .1, 3.25, 2.6, .95, '1  Input and order conditions',
        'support (m, n), order p, tolerance ε\nexact elimination: θ = θ₀ + Z η', pale)
    box(ax, 3.6, 3.25, 2.6, .95, '2  Trial band b (bisection)',
        'midpoint of the bracket on the\nlattice b/π = 0.01, 0.02, …', pale)
    box(ax, 3.6, 1.75, 2.6, .95, '3  Linear program',
        'maximize the margin s at the\nwavenumbers κ in the set K', blue)
    box(ax, .1, 1.75, 2.6, .95, '4  Exact fractions and check',
        'order conditions exact; |1 − Tₚ| at all\nstationary points and at κ = b', blue)
    box(ax, .1, .15, 2.6, .95, '5  Second pass and output',
        'add the stationary points to K, repeat\n3 and 4, store the exact fractions', green)
    arrow(ax, (2.7, 3.72), (3.6, 3.72))
    arrow(ax, (4.5, 3.25), (4.5, 2.7))
    arrow(ax, (3.6, 2.42), (2.7, 2.42))
    arrow(ax, (2.7, 1.98), (3.6, 1.98))
    ax.text(3.15, 2.47, 's ≥ −s₀', ha='center', va='bottom', fontsize=7.5)
    ax.text(3.15, 1.93, 'violated:\nadd κ to K', ha='center', va='top', fontsize=7.5)
    arrow(ax, (5.6, 2.7), (5.6, 3.25))
    ax.text(5.68, 2.97, 's < −s₀:\nreject b', ha='left', va='center', fontsize=7.5)
    arrow(ax, (2.1, 2.7), (3.6, 3.4))
    ax.text(2.0, 2.97, 'tolerance met: accept b', ha='right', va='center', fontsize=7.5)
    arrow(ax, (1.0, 1.75), (1.0, 1.1))
    ax.text(1.1, 1.42, 'b accepted and b + 0.01π rejected', ha='left', va='center', fontsize=7.5)
    return save(fig, 'Figure_1')


def errors():
    designs = load()
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.75), sharey=True, layout='constrained')
    k = np.linspace(.005, 1.95, 4000)
    eps = 1e-3
    styles = {2: (BLUE, '-'), 6: (ORANGE, '--'), 10: (GREEN, '-.')}
    for ax, (m, n) in zip(axes, ((2, 1), (3, 3), (4, 4))):
        for order, (color, dash) in styles.items():
            if (m, n, order, eps) not in designs or order == 2*(m+n):
                continue
            band, theta = designs[m, n, order, eps]
            e = np.abs(transfer(k*np.pi, np.array([float(v) for v in theta]), m, n)-1)
            ax.semilogy(k, np.maximum(e, 1e-9), color=color, ls=dash, lw=1.2, label=f'TC{order}')
            ax.plot(band, abs(transfer([band*np.pi], np.array([float(v) for v in theta]), m, n)[0]-1),
                    'o', color=color, ms=4)
        theta = np.array([float(v) for part in standard_gradient(m, n) for v in part])
        ax.semilogy(k, np.abs(transfer(k*np.pi, theta, m, n)-1), color='black', ls=':', lw=1.4,
                    label='standard scheme')
        ax.axhline(eps, color='#888888', lw=.8, zorder=0)
        ax.set(title=f'({m}, {n}), against MMEX{2*(m+n)}', xlabel='kh/π', ylim=(1e-6, 1),
               xlim=(0, 2), xticks=[0, .5, 1, 1.5, 2])
    axes[0].text(1.96, 1.2e-3, 'ε', ha='right', va='bottom', color='#555555')
    axes[0].set_ylabel('phase-speed error |1 − $T_p$|')
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=4)
    return save(fig, 'Figure_3')


def gaussian():
    rows = list(csv.DictReader((DATA/'gaussian_errors.csv').open()))
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.0), layout='constrained',
                             gridspec_kw=dict(width_ratios=(1.15, 1, 1)))
    N, nu = 30, 5e-3
    h = LENGTH/N
    x = -LENGTH/2+h*np.arange(N)
    fine = np.linspace(-3, 3, 601)
    ax = axes[0]
    moment = lambda y, t: gaussian_moments(y, 1e-3, t, A, nu, SIGMA0, LENGTH)[0]
    ax.plot(fine, moment(fine, 0.), color='#999999', lw=1, label='initial')
    ax.plot(fine, moment(fine, FINAL_TIME), color='black', lw=1, label='exact, t = 20')
    start = gaussian_moments(x, h, 0., A, nu, SIGMA0, LENGTH)
    styles = {'MMEX8': ('black', 's', ':', 'MMEX8'), 'TC2-1e-2': (PURPLE, '^', '--', r'TC2, ε = $10^{-2}$'),
              'TC2-1e-3': (ORANGE, 'D', '-.', r'TC2, ε = $10^{-3}$'),
              'TC2-1e-4': (BLUE, 'o', '-', r'TC2, ε = $10^{-4}$'),
              'TC6-1e-4': (GREEN, 'v', (0, (5, 1, 1, 1, 1, 1)), r'TC6, ε = $10^{-4}$')}
    for name in ('TC2-1e-2', 'MMEX8', 'TC2-1e-4'):
        color, marker, _, _ = styles[name]
        final = exact_in_time(start, FINAL_TIME, nu, h, get_scheme(name))[0]
        inside = np.abs(x) < 3
        ax.plot(x[inside], final[inside], marker, color=color, ms=4.5, mfc='none', mew=1)
    ax.set(xlabel='x', ylabel='point value', xlim=(-3, 3), ylim=(-.12, 1.28), xticks=[-2, 0, 2],
           title='(a) 30 cells, ν = 0.005')
    ax.legend(loc='upper left', fontsize=7, ncols=2, columnspacing=.8, handlelength=1.3)
    for ax, value, title in zip(axes[1:], (0., 5e-3), ('(b) ν = 0', '(c) ν = 0.005')):
        for name, (color, marker, dash, label) in styles.items():
            data = [(int(r['cells']), float(r['pv_error'])) for r in rows
                    if float(r['nu']) == value and r['scheme'] == name and int(r['cells']) <= 90]
            ax.loglog(*zip(*data), color=color, marker=marker, ls=dash, ms=3.5, lw=1.1, mfc='none',
                      label=label)
        ax.set(xlabel='number of cells', title=title, ylim=(1e-6, .4), xlim=(28.5, 95),
               xticks=[30, 40, 50, 60, 90])
        ax.set_xticklabels(['30', '40', '50', '60', '90']); ax.minorticks_off()
    axes[1].set_ylabel('largest point-value error at t = 20')
    axes[2].set_yticklabels([])
    fig.legend(*axes[1].get_legend_handles_labels(), loc='outside lower center', ncols=5,
               columnspacing=1.2, handlelength=2.4)
    return save(fig, 'Figure_4')


def cost():
    rows = list(csv.DictReader((DATA/'cost_comparison.csv').open()))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3), sharey=True, layout='constrained')
    styles = (('1e-02', PURPLE, '^'), ('1e-03', ORANGE, 'D'), ('1e-04', BLUE, 'o'), ('1e-05', GREEN, 's'),
              ('1e-06', '#444444', 'v'))
    optimized = {'(2,2) TC6-1e-4': 8, '(3,3) TC10-1e-4': 12, '(4,4) TC10-1e-4': 16}
    for ax, value, title in zip(axes, (0., 5e-3), ('(a) ν = 0', '(b) ν = 0.005')):
        for target, color, marker in styles:
            found = {r['scheme']: float(r['operations']) for r in rows
                     if float(r['nu']) == value and float(r['target_error']) == float(target)}
            order = [p for p in (6, 8, 10, 12, 16, 20, 24) if f'MMEX{p}' in found]
            line, = ax.semilogy(order, [found[f'MMEX{p}'] for p in order], color=color, marker=marker,
                                ls='-', ms=4, lw=1.1, mfc='white')
            ax.semilogy([p for s, p in optimized.items() if s in found],
                        [found[s] for s in optimized if s in found], marker, color=color, ms=5)
            ax.text(24.7, found['MMEX24'], f'$10^{{{int(target[2:])}}}$', color=color, va='center')
        ax.set(title=title, xlabel='2(m + n), order of the standard scheme', xlim=(5, 27.5),
               xticks=[6, 8, 10, 12, 16, 20, 24])
        ax.tick_params(axis='y', labelleft=True)
    axes[0].set_ylabel('operations to reach the target error')
    handles = [plt.Line2D([], [], color='black', marker='o', ms=4, lw=1.1, mfc='white'),
               plt.Line2D([], [], color='black', marker='o', ms=5, ls='')]
    fig.legend(handles, ['standard scheme', r'optimized, ε = $10^{-4}$'], loc='outside lower center', ncols=2)
    return save(fig, 'Figure_5')


def graphical_abstract():
    """Three panels, 13 cm wide: input, algorithm, gain in bandwidth."""
    designs = load()
    fig = plt.figure(figsize=(7.2, 2.9))
    ax = fig.add_axes((0, 0, 1, 1)); ax.set(xlim=(0, 7.2), ylim=(0, 2.9)); ax.axis('off')
    big = (10, 9.5)
    box(ax, .08, .55, 1.95, 1.6, 'Input', 'stencil support\nformal order\ntolerance ε', '#F2F2F2', big)
    box(ax, 2.38, .55, 2.1, 1.6, 'Algorithm', 'linear program\ncheck of all peaks\nbisection of the band\n→ exact fractions',
        '#DCEBF5', big)
    arrow(ax, (2.03, 1.35), (2.38, 1.35)); arrow(ax, (4.48, 1.35), (4.78, 1.35))
    ax.text(.08, 2.55, 'Bandwidth optimization of multi-moment schemes', fontsize=11, fontweight='bold')
    ax2 = fig.add_axes((.765, .22, .215, .57))
    k = np.linspace(.01, 1.9, 1500)
    band, theta = designs[4, 4, 2, 1e-3]
    curve = lambda th: transfer(k*np.pi, np.array([float(v) for v in th]), 4, 4)
    ax2.axhspan(.999, 1.001, color='#DDDDDD', lw=0)
    ax2.plot(k, curve([v for part in standard_gradient(4, 4) for v in part]), 'k:', lw=1.8)
    ax2.plot(k, curve(theta), color=BLUE, lw=1.8)
    ax2.plot([band], [transfer([band*np.pi], np.array([float(v) for v in theta]), 4, 4)[0]], 'o', color=BLUE, ms=5)
    ax2.set(ylim=(.99, 1.004), xlim=(0, 2), xticks=[0, 1, 2], yticks=[.99, 1.])
    ax2.tick_params(labelsize=9)
    ax2.set_xlabel('kh/π', fontsize=9.5, labelpad=1)
    ax2.set_ylabel('numerical / exact speed', fontsize=9.5, labelpad=1)
    ax2.text(1.0, .9945, 'standard', fontsize=9.5, ha='right')
    ax2.text(1.98, 1.0021, 'optimized', fontsize=9.5, ha='right', color=BLUE)
    return save(fig, 'Graphical_abstract')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for draw in (workflow, errors, gaussian, cost, graphical_abstract):
        plt.close(draw())
