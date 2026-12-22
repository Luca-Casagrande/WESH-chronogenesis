"""Render the four Paper II figures from the archived cosmology data.

Usage from the repository root:
    python -B cosmology/make_figures.py --out figures
For a separate manuscript, give --data /path/to/WESH-chronogenesis/cosmology.
Requires Python 3.10+, NumPy and Matplotlib. The script reads only the stored
tables and logs, with no simulation, refitting, smoothing or network access.
"""
from pathlib import Path
import argparse
import re

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

INK, SOFT, RULE = '#192933', '#52626B', '#D6DEE0'
BLUE, RUST, FILL = '#006578', '#AE420B', '#CDE5E9'
DOT = (0, (1.4, 2.2))
DASH = (0, (4.0, 2.1))
CIRCLE = dict(marker='o', ms=3.7, mec='white', mew=.42)
SQUARE = dict(marker='s', ms=3.6, mec='white', mew=.42)
STYLE = {
    'font.family': 'STIXGeneral', 'font.size': 9.5,
    'mathtext.fontset': 'stix', 'text.color': INK,
    'axes.labelcolor': INK, 'axes.edgecolor': SOFT, 'axes.linewidth': .6,
    'axes.labelsize': 10, 'axes.labelpad': 3.0, 'axes.unicode_minus': True,
    'axes.spines.right': False, 'axes.spines.top': False,
    'axes.axisbelow': True, 'axes.formatter.useoffset': False,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': 9.0,
    'ytick.labelsize': 9.0, 'xtick.major.size': 2.6, 'ytick.major.size': 2.6,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'grid.color': RULE, 'grid.linewidth': .45, 'grid.alpha': 1.,
    'lines.linewidth': 1.4, 'lines.solid_capstyle': 'round',
    'legend.frameon': False, 'legend.fontsize': 9.4,
    'legend.columnspacing': 1.55, 'legend.handlelength': 2.1,
    'legend.handletextpad': .55, 'legend.borderaxespad': 0.,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.facecolor': 'white', 'savefig.transparent': False,
    'path.simplify': False, 'text.usetex': False,
}


def sheet(height_mm):
    return plt.figure(figsize=(125/25.4, height_mm/25.4), dpi=144)


def save(fig, path):
    fig.savefig(path.with_suffix('.pdf'),
                metadata={'Author': 'Luca Casagrande', 'CreationDate': None,
                          'ModDate': None, 'Title': 'WESH II, ' + path.stem})
    fig.savefig(path.with_suffix('.png'), dpi=400)
    plt.close(fig)


def contents(data, test):
    return (data / 'tests' / ('test_' + test + '.log')).read_text(encoding='utf-8')


def vector(log, key, count):
    """Read bracketed arrays also when NumPy has wrapped them across lines."""
    section = log.split(key, 1)[1]
    result = np.fromstring(section.split('[', 1)[1].split(']', 1)[0], sep=' ')
    if len(result) != count or not np.isfinite(result).all():
        raise ValueError(f'Unexpected values for {key}')
    return result


def power_scan(data):
    log = contents(data, 'sprint1_desi')
    arrays = []
    for key in ('F1_13 ', 'F2_13 '):
        rows = [s[len(key):] for s in log.splitlines() if s.startswith(key)]
        arrays.append(np.array([np.fromstring(s, sep=' ') for s in rows]))
    f1, f2 = arrays
    if not np.array_equal(f1[:, 0], f2[:, 0]) or np.any(np.diff(f1[:, 0]) <= 0):
        raise ValueError('Forecast nodes do not agree')
    # Exact late-response matching, in both the scan and the local diagnostics.
    other = contents(data, 'sprint1_extensions')
    tests = []
    for name in ('known geometry', 'Gaussian anchor rho=0 ', 'after projection F1 F2'):
        line = other.split(name, 1)[1].splitlines()[0]
        tests.append([float(a.split()[0]) for a in re.findall(r'\[([^\]]+)\]', line)])
    tests = np.asarray(tests)
    amplitude = float(other.split('sigma_C rounded, matched ')[1].split('sigma_Z ')[1].split()[0])
    x = f1[:, 0]
    power = np.column_stack((f1[:, -2], f2[:, -2]))
    np.testing.assert_allclose(power[x == amplitude][0], tests[0], atol=1e-7)
    return 1000*x, 100*power, 100*tests, amplitude


def fig1(data):
    x, p, tests, amplitude = power_scan(data)
    fig = sheet(67)
    a = fig.add_axes([.111, .224, .461, .595])
    b = fig.add_axes([.614, .224, .368, .595])
    for ax in (a, b):
        ax.set_ylim(0, 101)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis='y')
        ax.axhline(5, color=SOFT, lw=.7, ls=DOT, zorder=1.1)
    a.set_xlim(0, 4.07)
    a.set_xticks(range(5))
    a.set_xlabel(r'$10^3\,\sigma_{\rm Z}$')
    a.set_ylabel('Power (%)')
    a.text(0, 1.034, '(a)  Fixed geometry', transform=a.transAxes,
           fontweight='bold', va='bottom')
    b.text(0, 1.034, rf'(b)  $\sigma_{{\rm Z}}={amplitude:g}$', transform=b.transAxes,
           fontweight='bold', va='bottom')
    a.axvline(1000*amplitude, lw=.65, color=SOFT, ls=DOT, zorder=1.1)
    curves = [
        dict(color=BLUE, **CIRCLE, label=r'F1   Zeno vs. $\Lambda$CDM'),
        dict(color=RUST, **SQUARE, ls=DASH, label='F2   Zeno vs. constant'),
    ]
    b.tick_params(axis='y', labelleft=False, left=False)
    b.spines['left'].set_visible(False)
    b.set_xlim(-.44, 2.48)
    b.set_xticks([0, 1, 2], ['Fixed', 'External\nanchor', 'Projected'])
    for j, style in enumerate(curves):
        a.plot(x, p[:, j], **style)
        # Compare discrete choices of nuisance treatment without interpolating.
        u = np.arange(3) + .075*(2*j-1)
        c = style['color']
        b.vlines(u, 0, tests[:, j], color=c, linewidth=1.25, ls=style.get('ls', '-'))
        b.plot(u, tests[:, j], **{**style, 'ls':'none', 'ms':5.0})
        for i, point in enumerate(tests[:, j]):
            dx, dy = (-4 if j == 0 else 4), 4.3
            b.annotate(f'{point:.1f}', xy=(u[i], point), xytext=(dx, dy),
                       textcoords='offset points', ha='center', color=c, fontsize=8.7)
    fig.legend(*a.get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.535, .989), ncol=2)
    return fig


def fig2(data):
    log = contents(data, 'sprint1_extensions')
    table = log.split('ratio_matched ratio_rounded\n', 1)[1].split('CONSTANT scaled', 1)[0]
    epochs = np.array([np.fromstring(t, sep=' ') for t in table.splitlines()[:2]])
    pivot, last = epochs[:2]
    # The log stores Y at two epochs followed by fractional (log) responses.
    c = vector(log, 'CONSTANT rms ln rs,rd,DM*,theta* and Delta N_perp ', 5)
    z = vector(log, 'ZENO rms ln rs,rd,DM*,theta* and Delta N_perp ', 5)
    C, Z = 100*np.array([np.r_[pivot[1], last[1], c[:4]],
                         np.r_[pivot[2], last[2], z[:4]]])
    np.testing.assert_allclose(C[0], Z[0], atol=1e-9)
    fig = sheet(67)
    ax = fig.add_axes([.205, .211, .765, .64])
    labels = [rf'$Y({pivot[0]:g})$', r'$Y(z_*)$',
              r'$\delta\ln r_s(z_*)$', r'$\delta\ln r_d$',
              r'$\delta\ln D_M(z_*)$', r'$\delta\ln\theta_*$']
    y = np.arange(len(labels))[::-1]
    ax.set_xscale('log')
    ax.set_xlim(.00235, 92.)
    ax.set_ylim(-.5, 5.55)
    ax.set_yticks(y, labels)
    ax.set_xticks([.01, .1, 1, 10], ['0.01', '0.1', '1', '10'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis='x')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', labelsize=10, length=0, pad=5)
    ax.set_xlabel('RMS fluctuation (%)')
    ax.axhline(4.5, lw=.65, ls=DOT, color=SOFT)
    colors = [BLUE, RUST]
    ax.hlines(y[1:], Z[1:], C[1:], lw=1.4, color='#A8BBC0', zorder=2)
    for j, (series, marker, name) in enumerate([(Z, 'o', 'WESH-Z'),
                                                (C, 's', 'WESH-C (linear stress test)')]):
        ax.plot(series[1:], y[1:], marker, ms=5.0, color=colors[j],
                mec='white', mew=.4, label=name, zorder=3)
        for v, yi in zip(series[1:], y[1:]):
            ax.annotate(f'{v:.3g}', xy=(v, yi), ha='right' if j == 0 else 'left',
                        va='center', xytext=(-5 if j == 0 else 5, 0),
                        textcoords='offset points', color=colors[j], fontsize=9.0)
    ax.plot(C[0], y[0], 'D', color=INK, ms=4.3)
    ax.annotate(f'{C[0]:.4g}', xy=(C[0], y[0]), xytext=(6, 0),
                textcoords='offset points', va='center', fontsize=9.3)
    ax.text(.013, y[0], 'Matched late response', ha='left', va='center', fontsize=9.0,
            bbox=dict(facecolor='white', edgecolor='none', pad=.5))
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2,
               bbox_to_anchor=(.535, .999), handlelength=1, columnspacing=2.3)
    return fig


def marginal_scan(data):
    log = contents(data, 'sprint2_sensitivity')
    table = log.split('logB(16) vs LCDM\n', 1)[1]
    # Use the same quadrature for both terms of the log likelihood ratio
    # in Eq. (5.3). The log uses a separate Sobol normalization in each row.
    reference, = [np.fromstring(line[5:], sep=' ') for line in table.splitlines()
                  if line.startswith('LCDM ')]
    if reference.shape != (4,) or reference[0] != 0:
        raise ValueError('Missing zero-amplitude reference')
    sweeps = {}
    for model in ('WESH-Z', 'WESH-C'):
        rows = [np.fromstring(x[len(model):], sep=' ') for x in table.splitlines()
                if x.startswith(model + ' ')]
        arr = np.asarray(rows)
        if arr.shape[1] != 4 or np.any(np.diff(arr[:, 0]) <= 0):
            raise ValueError('Unexpected amplitude scan')
        # At zero the two models coincide with LCDM identically.
        sweeps[model] = (np.r_[0., arr[:, 0]], np.r_[0., arr[:, -1] - reference[-1]])
    cap = float(log.split('WESH-Z gain ', 1)[1].split('matched sigma cap ')[1].split()[0])
    return sweeps, cap


def fig3(data):
    scan, cap = marginal_scan(data)
    fig = sheet(66)
    a = fig.add_axes([.114, .22, .531, .666])
    b = fig.add_axes([.697, .22, .279, .666])
    for ax in (a, b):
        ax.set_ylim(-2.54, 2.54)
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.grid(axis='y')
        ax.axhline(0, lw=.85, color=INK)
    b.tick_params(axis='y', labelleft=False, left=False)
    b.spines['left'].set_visible(False)
    a.set_ylabel(r'$\Delta\ln\mathcal{L}_{\rm marg}$', fontsize=11)
    for name, ax, color, factor, ticks, label, title, mark in (
        ('WESH-Z', a, BLUE, 1e3, np.arange(5), r'$10^3\,\sigma_{\rm Z}$',
         '(a)  WESH-Z', CIRCLE),
        ('WESH-C', b, RUST, 1e4, np.array([0., .6, 1.2]), r'$10^4\,\sigma_{\rm C}$',
         '(b)  WESH-C', SQUARE),
    ):
        x, gain = scan[name]
        x = x*factor
        ax.set_xlim((-.013 if ax is a else -.028)*x[-1], 1.035*x[-1])
        ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
        ax.set_xlabel(label, fontsize=10.4)
        ax.text(0, 1.04, title, color=color, va='bottom', fontweight='bold',
                transform=ax.transAxes, fontsize=10)
        ax.plot(x, gain, color=color, lw=1.7, **{**mark, 'ms':4.6})
        if name == 'WESH-Z':
            ax.axvspan(0, cap*factor, facecolor='#E7EEF0', ec='none', zorder=.3)
            ax.axvline(cap*factor, color=SOFT, ls=DOT, lw=.75)
            i = int(np.argmax(gain))
            ax.scatter(x[i], gain[i], s=40, color=BLUE, edgecolors='white', lw=.6, zorder=5)
            ax.annotate(f'{gain[i]:+.3f}', (x[i], gain[i]), xytext=(0, 6),
                        textcoords='offset points', color=color, ha='center',
                        fontsize=9.3, fontweight='bold')
            ax.annotate('Matched rms limit', xy=(cap*factor, -1.38), xytext=(.94, -1.38),
                        ha='left', va='center', color=SOFT, fontsize=8.7,
                        arrowprops=dict(arrowstyle='->', color=SOFT, lw=.7))
            ax.text(3.96, -.15, r'$\Lambda$CDM', va='top', ha='right', color=SOFT)
        else:
            for i in range(1, len(x)):
                ax.annotate(r'$%.3f$' % gain[i], (x[i], gain[i]), xytext=(-5, -2),
                            textcoords='offset points', color=color, ha='right',
                            va='center', fontsize=9.0)
    return fig


def fig4(data):
    t = np.genfromtxt(data / 'results/sprint2/WESH-Z_path.csv', delimiter=',', names=True)
    z, w = t['z'], t['w_at_mean_path']
    if np.any(np.diff(z) <= 0) or z[0] != 0 or z[-1] != 4:
        raise ValueError('Expected ordered reconstruction on [0,4]')
    # Take the change of sign from the archived knots. All lines are segments.
    brackets = np.flatnonzero((w[:-1] + 1)*(w[1:] + 1) < 0)
    primary = [i for i in brackets if z[i+1] <= 2.35]
    if len(primary) != 1:
        raise ValueError('Check the crossing interval')
    i = primary[0]
    # Interpolate just the zero of the line segment plotted in the inset.
    zc = z[i] - (1+w[i])*(z[i+1]-z[i])/(w[i+1]-w[i])
    fig = sheet(95)
    a = fig.add_axes([.136, .665, .839, .295])
    b = fig.add_axes([.136, .116, .839, .402])
    a.set_xlim(0, 4)
    a.set_ylim(-.020, .043)
    a.set_xticks(np.arange(5))
    a.set_yticks([-.02, 0, .02, .04])
    a.set_ylabel('Posterior mean')
    a.axhline(0, lw=.7, color=SOFT)
    a.plot(z, t['Y_mean'], color=BLUE, label=r'$Y=U/(3H_{\rm ref}^2)$')
    a.plot(z, t['X_mean'], color=RUST, ls=DASH, label=r'$X=\zeta/(3H_{\rm ref}^2)$')
    a.legend(loc='upper right', bbox_to_anchor=(1, 1.04), fontsize=9.3,
             labelspacing=.24, frameon=True, facecolor='white', edgecolor='none',
             framealpha=1.)
    a.text(.02, .94, '(a)', transform=a.transAxes, va='top', fontweight='bold')
    for ax in (a, b):
        ax.set_xlabel(r'Redshift $z$', labelpad=1.2)
        ax.grid(axis='y')
    b.set_xlim(0, 2.35)
    b.set_xticks([0, .5, 1, 1.5, 2, 2.35], ['0', '0.5', '1', '1.5', '2', '2.35'])
    b.set_ylim(-2.33, -.69)
    b.set_yticks([-.8, -1, -1.4, -1.8, -2.2])
    b.set_ylabel(r'$w_{\rm DE}$', fontsize=11)
    b.text(.015, .96, '(b)', transform=b.transAxes, va='top', fontweight='bold')
    zoom = b.inset_axes([.17, .124, .38, .426])
    zoom.set_xlim(.45, .80)
    zoom.set_ylim(-1.105, -.92)
    zoom.set_xticks([.5, .6, .7, .8])
    zoom.set_yticks([-1.08, -1, -.92])
    zoom.tick_params(labelsize=7.6, pad=1.1, length=1.8)
    zoom.spines[['right','top']].set_visible(True)
    zoom.spines[:].set_linewidth(.5)
    # The chosen display endpoint 2.35 lies inside the [2.2,2.4] segment.
    # Clip at the axis boundary. No new posterior evaluation is introduced.
    for ax in (b, zoom):
        band = ax.fill_between(z, t['w_q16'], t['w_q84'], color=FILL,
                               label='16th–84th percentiles', lw=0)
        ax.axhline(-1, color=INK, lw=.9, ls=DOT)
        mean, = ax.plot(z, w, color=BLUE, label='At mean history')
        median, = ax.plot(z, t['w_q50'], ls=DASH, color=RUST, lw=1.2, label='Median')
    zoom.plot(z[i:i+2], w[i:i+2], 'o', ms=3.6, color=BLUE, mec='white', mew=.4)
    zoom.annotate(r'$Y=X$', xy=(zc, -1), xytext=(.715, -.952),
                  ha='center', va='center', color=INK, fontsize=8.1,
                  arrowprops=dict(arrowstyle='-', color=INK, lw=.58,
                                  shrinkA=1.5, shrinkB=2.3))
    b.legend([mean, median, band], [obj.get_label() for obj in (mean, median, band)],
             ncol=3, loc='lower center', bbox_to_anchor=(.5, .997),
             fontsize=8.5, columnspacing=1.1, handlelength=1.65, handletextpad=.45,
             borderpad=.15)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path(__file__).resolve().parent
    parser.add_argument('--data', type=Path, default=home,
                        help='Directory holding tests/ and results/ from Paper II')
    parser.add_argument('--out', type=Path, default=home.parent / 'figures')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        for draw in (fig1, fig2, fig3, fig4):
            save(draw(args.data), args.out / draw.__name__)


if __name__ == '__main__':
    main()
