#!/usr/bin/env python3
"""
plot_active_hor_sizes.py

Violin + strip plot of active HOR array sizes across all chromosomes,
with CHM13 size shown as a star. Styled to match the manuscript figures:
bold text, high contrast, compact.

Usage:
    python3 plot_active_hor_sizes.py \
        --alignment_dir alignment_out_v3/ \
        --out active_hor_sizes.pdf \
        [--min_size 500000] \
        [--exclude chr13 chr14 ...]
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # editable text in Illustrator
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

ACTIVE_HOR_COLOR = (153/255, 0/255, 0/255)
CHROMS = [f'chr{i}' for i in range(1, 23)] + ['chrX']


def load_active_hor_sizes(alignment_dir, chroms, min_size):
    """
    Active HOR sizes per chromosome from alignment TSVs (unchanged logic).
    Returns dict: chrom -> {'sizes': [Mb], 'chm13_size': Mb or None, 'n'}
    One HPRC size per haplotype (largest active_hor if several).
    """
    result = {}
    for chrom in chroms:
        tsv = os.path.join(alignment_dir, f'{chrom}_alignment.tsv')
        if not os.path.exists(tsv):
            continue
        df = pd.read_csv(tsv, sep='\t')
        df = df[(df['dominant_cat'] == 'active_hor')
                & df['size_bp'].notna() & (df['size_bp'] >= min_size)]

        chm13_row = df[df['sample'] == 'CHM13']
        chm13_size = (chm13_row['size_bp'].values[0] / 1e6
                      if len(chm13_row) else None)

        hprc = df[df['sample'] != 'CHM13']
        sizes = (hprc.groupby('sample')['size_bp'].max() / 1e6).tolist()
        if sizes:
            result[chrom] = {'sizes': sizes, 'chm13_size': chm13_size,
                             'n': len(sizes)}
    return result


def style_axis(ax, lw):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(lw)
    ax.tick_params(which='major', width=lw, length=4 * lw / 1.3,
                   direction='out')
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')


def violin_plot(ax, positions, data, color, width, lw, show_points):
    """KDE violin per position: light fill + solid black outline,
    category-colored points at alpha 0.5, single black median line."""
    rng = np.random.default_rng(42)
    for pos, vals in zip(positions, data):
        vals = np.asarray(vals, dtype=float)
        if len(vals) >= 3 and np.ptp(vals) > 0:
            kde = gaussian_kde(vals, bw_method=0.3)
            y = np.linspace(vals.min(), vals.max(), 200)   # cut at data range
            dens = kde(y)
            scale = (width / 2) / dens.max()
            half = dens * scale
            ax.fill_betweenx(y, pos - half, pos + half,
                             facecolor=(*color, 0.35), edgecolor='none',
                             zorder=1)
            # closed outline
            ax.plot(np.r_[pos - half, (pos + half)[::-1], (pos - half)[0]],
                    np.r_[y, y[::-1], y[0]],
                    color='black', lw=lw * 0.6, zorder=2)
            med = np.median(vals)
            med_half = kde([med])[0] * scale
        else:
            med = np.median(vals) if len(vals) else np.nan
            med_half = width * 0.3

        if show_points and len(vals):
            jitter = rng.uniform(-width * 0.18, width * 0.18, len(vals))
            ax.scatter(pos + jitter, vals, s=5 * (lw / 1.3) ** 2, color=color,
                       alpha=0.5,
                       linewidths=0, zorder=3, rasterized=True)
        if len(vals):
            ax.plot([pos - med_half, pos + med_half], [med, med],
                    color='black', lw=lw * 1.6, solid_capstyle='butt',
                    zorder=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--alignment_dir', required=True)
    ap.add_argument('--out', default='active_hor_sizes.pdf')
    ap.add_argument('--min_size', type=int, default=500_000,
                    help='Min active HOR size in bp (default 500kb)')
    ap.add_argument('--exclude', nargs='*', default=[],
                    help='Chromosomes to exclude')
    ap.add_argument('--width_in', type=float, default=7.2,
                    help='figure width in inches (7.2 ~ Nature double column)')
    ap.add_argument('--height_in', type=float, default=2.6)
    ap.add_argument('--font_size', type=float, default=10)
    ap.add_argument('--no_points', action='store_true')
    ap.add_argument('--no_n', action='store_true',
                    help='hide the haplotype counts under the chromosome labels')
    ap.add_argument('--no_legend', action='store_true')
    ap.add_argument('--title', help='optional title (off by default)')
    args = ap.parse_args()

    chroms = [c for c in CHROMS if c not in args.exclude]
    print('Loading active HOR sizes...')
    data = load_active_hor_sizes(args.alignment_dir, chroms, args.min_size)
    chroms = [c for c in chroms if c in data]
    print(f'Chromosomes with data: {len(chroms)}')
    for c in chroms:
        d = data[c]
        chm = f', CHM13={d["chm13_size"]:.2f} Mb' if d['chm13_size'] else ''
        print(f'  {c}: n={d["n"]}, median={np.median(d["sizes"]):.2f} Mb{chm}')

    # --- style ---
    fs = args.font_size
    k = fs / 10                         # marks and lines follow font size
    lw = 1.3 * k
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans',
                            'DejaVu Sans'],
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'font.size': fs,
        'xtick.labelsize': fs * 0.9,
        'ytick.labelsize': fs * 0.9,
        'axes.linewidth': lw,
    })

    fig, ax = plt.subplots(figsize=(args.width_in, args.height_in))
    positions = np.arange(len(chroms))
    width = 0.8

    violin_plot(ax, positions, [data[c]['sizes'] for c in chroms],
                ACTIVE_HOR_COLOR, width, lw, not args.no_points)

    for pos, c in zip(positions, chroms):
        if data[c]['chm13_size']:
            ax.scatter([pos], [data[c]['chm13_size']], marker='*', s=55 * k * k,
                       color='white', edgecolors='black',
                       linewidths=lw * 0.7, zorder=6)

    # axes
    all_vals = [v for c in chroms for v in data[c]['sizes']]
    all_vals += [data[c]['chm13_size'] for c in chroms if data[c]['chm13_size']]
    y_top = max(all_vals) * 1.04
    ax.set_ylim(0, y_top)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlim(-0.6, len(chroms) - 0.4)
    ax.set_xticks(positions)
    ax.set_xticklabels([c.replace('chr', '') for c in chroms])
    ax.set_xlabel('Chromosome', fontsize=fs, labelpad=2)
    ax.set_ylabel('Active HOR\narray size (Mb)', fontsize=fs)
    style_axis(ax, lw)

    # haplotype counts in one row directly under the chromosome labels; the
    # font shrinks so the widest count fits its chromosome's slot
    if not args.no_n:
        fig.canvas.draw()
        ax_w_pt = ax.get_window_extent().width * 72 / fig.dpi
        slot_pt = ax_w_pt / len(chroms)
        digits = max(len(str(data[c]['n'])) for c in chroms)
        nfs = min(fs * 0.7, 0.9 * slot_pt / (digits * 0.6))
        if nfs < 5:
            print(f'WARNING: counts set at {nfs:.1f} pt to fit; Nature asks for '
                  f'>= 5 pt. Widen the panel or use --no_n.')
        tick_len = 4 * lw / 1.3
        below = -(tick_len + 3.5 + fs * 0.9 + 1.0)  # tick + pad + label, points
        kw = dict(xycoords=('data', 'axes fraction'), textcoords='offset points',
                  va='top', fontsize=nfs, fontweight='bold',
                  color='#333333', annotation_clip=False)
        for pos, c in zip(positions, chroms):
            ax.annotate(f'{data[c]["n"]}', xy=(pos, 0), xytext=(0, below),
                        ha='center', **kw)
        ax.annotate('n', xy=(-0.6, 0), xytext=(-4, below), ha='right', **kw)
        ax.xaxis.labelpad = 2 + nfs * 1.3

    if args.title:
        ax.set_title(args.title, fontsize=fs * 1.1, fontweight='bold')

    if not args.no_legend:
        handles = [
            mpatches.Patch(facecolor=(*ACTIVE_HOR_COLOR, 0.35),
                           edgecolor='black', linewidth=0.6,
                           label='HPRC haplotypes'),
            Line2D([], [], marker='*', ls='', markersize=8 * k,
                   markerfacecolor='white', markeredgecolor='black',
                   label='CHM13'),
        ]
        fig.legend(handles=handles, loc='upper center',
                   bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
                   handlelength=1.1, handleheight=0.9, handletextpad=0.35,
                   columnspacing=1.2, prop={'weight': 'bold',
                                            'size': fs * 0.85})

    fig.tight_layout(pad=0.2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.savefig(args.out, bbox_inches='tight', pad_inches=0.03,
                dpi=600)   # resolution of rasterized layers (points, lines)
    plt.close()
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
