#!/usr/bin/env python3
"""
plot_censat_te_insertions.py

Stacked bar plot of transposable elements inside satellite arrays.
x-axis: satellite groups (Active HOR, Inactive HOR = hor + dhor, Monomeric,
HSat1A, HSat1B, HSat2, HSat3, gSat, rDNA, and cenSat = all other satellites),
each marked with its cenSat color. Bars: mean number of elements per
haplotype, stacked by element type (RepeatMasker colors shared with the
browser panel).

Element types (--mode):
  class  (main panel)  RepeatMasker classes DNA, LTR, LINE, SINE, Retroposon
                       (Hoyt et al., Science 2022, Fig. 1C)
  young  (supplement)  recently active families as defined in Hoyt et al.
                       2022: AluY, L1HS, HERV-K (HERVK-int, HERVK113-int,
                       LTR5_Hs) and SVA_E/F, matched on element name and
                       colored by class; --max_div adds a divergence cap

Input: the per-haplotype TSVs from preprocess_rm_censat.py
       ({sample}_rm_censat.tsv; T2T CM contigs only).

Counting rules:
  - one row per RM element per overlapping cenSat interval in the input, so
    elements are de-duplicated (sample, contig, start, end, name) and each
    element is assigned to the cenSat interval containing its midpoint;
    elements whose midpoint lies outside every interval (edge overlaps) are
    dropped
  - class mode: uncertain classes (e.g. 'LTR?', 'DNA?') are not counted
  - mean per haplotype = total count / number of haplotype files read
    (haplotypes with zero elements of a type count as zero)

Usage:
    python3 plot_censat_te_insertions.py \
        --preproc_dir rm_censat_preproc/ --out censat_te_classes.pdf
    python3 plot_censat_te_insertions.py --mode young \
        --preproc_dir rm_censat_preproc/ --out censat_te_young.pdf
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # editable text in Illustrator
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import MaxNLocator

# --- shared figure colors (keep identical across figure scripts) ---
CENSAT_COLORS = {
    'active_hor': (153/255,   0/255,   0/255),
    'hor':        (255/255, 102/255,   0/255),
    'dhor':       (255/255, 146/255,   0/255),
    'mon':        (255/255, 204/255, 153/255),
    'cenSat':     (  0/255, 204/255, 204/255),
    'bSat':       (250/255, 153/255, 255/255),
    'gSat':       (172/255,  51/255, 199/255),
    'HSat1A':     (  0/255, 222/255,  96/255),
    'HSat1B':     ( 27/255, 153/255, 139/255),
    'HSat2':      (  0/255, 128/255, 250/255),
    'HSat3':      ( 51/255,  81/255, 137/255),
    'rDNA':       (102/255,  47/255, 144/255),
}
TE_CLASS_COLORS = {             # hues not used by CENSAT_COLORS
    'LINE':       '#E3B505',    # mustard
    'SINE':       '#7B3F00',    # chocolate
    'LTR':        '#8A9A2E',    # olive
    'DNA':        '#B9A089',    # taupe
    'Retroposon': '#1F4D2B',    # forest green (SVA)
}

# x-axis: satellite groups (label, cenSat categories, swatch color);
# 'cenSat' collects every category not listed elsewhere
SAT_GROUPS = [
    ('Active HOR',   ['active_hor'],  'active_hor'),
    ('Inactive HOR', ['hor', 'dhor'], 'hor'),
    ('Monomeric',    ['mon'],         'mon'),
    ('HSat1A',       ['HSat1A'],      'HSat1A'),
    ('HSat1B',       ['HSat1B'],      'HSat1B'),
    ('HSat2',        ['HSat2'],       'HSat2'),
    ('HSat3',        ['HSat3'],       'HSat3'),
    ('gSat',         ['gSat'],        'gSat'),
    ('rDNA',         ['rDNA'],        'rDNA'),
    ('cenSat',       None,            'cenSat'),
]

# stacks, class mode: RepeatMasker classes in the order of Hoyt et al. 2022
TE_CLASSES = ['DNA', 'LTR', 'LINE', 'SINE', 'Retroposon']

# stacks, young mode: recently active families as defined in Hoyt et al.
# 2022, matched on the RepeatMasker element name; colored by their class
YOUNG_FAMILIES = {
    'AluY':     r'^AluY',
    'L1HS':     r'^L1HS$',
    'HERV-K':   r'^(HERVK(113)?-int|LTR5_Hs)$',
    'SVA_E/F':  r'^SVA_[EF]',
}
YOUNG_CLASS = {'AluY': 'SINE', 'L1HS': 'LINE', 'HERV-K': 'LTR',
               'SVA_E/F': 'Retroposon'}


def sat_group(cat):
    for label, cats, _ in SAT_GROUPS:
        if cats and cat in cats:
            return label
    return 'cenSat'


def assign_group(df, mode, max_div):
    """Add a 'group' column (x-axis category); drop rows not in any group."""
    if mode == 'class':
        df = df[df['rm_class'].isin(TE_CLASSES)].copy()
        df['group'] = df['rm_class']
        return df
    if max_div is not None:
        df = df[df['divergence'] <= max_div]
    df = df.copy()
    df['group'] = None
    for fam, pat in YOUNG_FAMILIES.items():
        hit = df['group'].isna() & df['rm_name'].str.match(pat)
        df.loc[hit, 'group'] = fam
    return df[df['group'].notna()]


def load_counts(preproc_dir, chroms, mode, max_div):
    """Per-haplotype counts: DataFrame indexed by sample,
    columns MultiIndex (group, censat_cat)."""
    files = sorted(glob.glob(os.path.join(preproc_dir, '*_rm_censat.tsv')))
    if not files:
        raise SystemExit(f'No *_rm_censat.tsv files in {preproc_dir}')
    cols = ['sample', 'contig', 'rm_start', 'rm_end', 'rm_name', 'rm_class',
            'divergence', 'censat_cat', 'censat_start', 'censat_end', 'chrom']
    per_sample = []
    for i, path in enumerate(files, 1):
        sample = os.path.basename(path).replace('_rm_censat.tsv', '')
        df = pd.read_csv(path, sep='\t', usecols=cols)
        df = assign_group(df, mode, max_div)
        if chroms:
            df = df[df['chrom'].isin(chroms)]
        if len(df):
            mid = (df['rm_start'] + df['rm_end']) / 2
            df = df[(mid >= df['censat_start']) & (mid <= df['censat_end'])]
            df = df.drop_duplicates(['contig', 'rm_start', 'rm_end',
                                     'rm_name'])
        c = df.groupby(['group', 'censat_cat']).size()
        c.name = sample
        per_sample.append(c)
        if i % 50 == 0:
            print(f'  read {i}/{len(files)}')
    counts = (pd.concat(per_sample, axis=1).fillna(0).astype(int).T
              if any(len(c) for c in per_sample)
              else pd.DataFrame(index=[c.name for c in per_sample]))
    print(f'Haplotypes: {len(counts)}')
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preproc_dir', required=True,
                    help='output dir of preprocess_rm_censat.py')
    ap.add_argument('--out', default='censat_te_insertions.pdf')
    ap.add_argument('--mode', choices=['class', 'young'], default='class',
                    help="'class': DNA/LTR/LINE/SINE/Retroposon (main panel); "
                         "'young': AluY, L1HS, HERV-K, SVA_E/F (supplement)")
    ap.add_argument('--max_div', type=float,
                    help='young mode: also require RepeatMasker divergence '
                         '<= this (%%)')
    ap.add_argument('--chroms', nargs='*',
                    help='restrict to these chromosomes (default: all)')
    ap.add_argument('--no_legend', action='store_true')
    ap.add_argument('--width_in', type=float, default=3.5)
    ap.add_argument('--height_in', type=float, default=2.2)
    ap.add_argument('--font_size', type=float, default=10)
    args = ap.parse_args()

    young = args.mode == 'young'
    stacks = list(YOUNG_FAMILIES) if young else TE_CLASSES
    stack_color = {t: TE_CLASS_COLORS[YOUNG_CLASS[t] if young else t]
                   for t in stacks}
    sats = [g[0] for g in SAT_GROUPS]

    counts = load_counts(args.preproc_dir, args.chroms, args.mode,
                         args.max_div)
    n_hap = len(counts)
    # mean per haplotype: satellite group (rows) x TE class/family (columns)
    mean = (counts.mean(axis=0).rename_axis(['te', 'cat']).reset_index(name='n')
            .assign(sat=lambda d: d['cat'].map(sat_group))
            .pivot_table(index='sat', columns='te', values='n', aggfunc='sum',
                         fill_value=0)
            .reindex(index=sats, columns=stacks, fill_value=0)
            if counts.shape[1] else
            pd.DataFrame(0.0, index=sats, columns=stacks))

    base = os.path.splitext(args.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    counts.columns = [f'{t}|{c}' for t, c in counts.columns]
    counts.to_csv(f'{base}_per_haplotype.tsv', sep='\t')
    mean.round(2).to_csv(f'{base}_mean.tsv', sep='\t')
    print('\nMean elements per haplotype:')
    print(mean.round(1).assign(total=mean.sum(axis=1).round(1)).to_string())

    # --- style (sizes in points, scaled by k) ---
    fs = args.font_size
    k = fs / 10
    lw = 1.3 * k
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans',
                            'DejaVu Sans'],
        'font.weight': 'bold', 'axes.labelweight': 'bold', 'font.size': fs,
        'xtick.labelsize': fs * 0.9, 'ytick.labelsize': fs * 0.9,
        'axes.linewidth': lw,
    })
    fig, ax = plt.subplots(figsize=(args.width_in, args.height_in))
    x = np.arange(len(sats))
    bottom = np.zeros(len(sats))
    for t in stacks:
        ax.bar(x, mean[t].values, bottom=bottom, width=0.7,
               color=stack_color[t], edgecolor='black', linewidth=0.4 * k,
               zorder=2)
        bottom += mean[t].values

    fmt = (lambda v: f'{v:.2g}' if v < 10 else f'{v:.0f}') if young \
        else (lambda v: f'{v:.0f}')
    for xi, v in zip(x, bottom):
        ax.text(xi, v + bottom.max() * 0.015, fmt(v), ha='center',
                va='bottom', fontsize=fs * 0.75, fontweight='bold')
    ax.set_ylim(0, bottom.max() * 1.12 if bottom.max() > 0 else 1)
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylabel(('Recently active elements\n' if young else 'TE annotations\n')
                  + 'per haplotype (mean)', fontsize=fs)

    # x labels with a cenSat-colored square under each bar
    sw_pt = fs * 0.8
    ax.set_xticks(x)
    ax.set_xticklabels(sats, rotation=45, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', length=0, pad=sw_pt + 4 * k)
    below_axis = ax.get_xaxis_transform() + ScaledTranslation(
        0, -(sw_pt / 2 + 2 * k) / 72, fig.dpi_scale_trans)
    for xi, (_, _, col) in zip(x, SAT_GROUPS):
        ax.scatter([xi], [0], marker='s', s=sw_pt ** 2,
                   color=CENSAT_COLORS[col], edgecolors='black',
                   linewidths=0.4 * k, clip_on=False, zorder=5,
                   transform=below_axis)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', width=lw, length=4 * k, direction='out')
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')

    ax.text(0.99, 0.98, f'n = {n_hap} haplotypes', transform=ax.transAxes,
            ha='right', va='top', fontsize=fs * 0.75, fontweight='bold')
    if not args.no_legend:          # top of the stack first
        handles = [mpatches.Patch(facecolor=stack_color[t], edgecolor='black',
                                  linewidth=0.4 * k, label=t)
                   for t in reversed(stacks)]
        ax.legend(handles=handles, loc='upper right',
                  bbox_to_anchor=(0.99, 0.90), frameon=False,
                  handlelength=1.0, handleheight=0.9, handletextpad=0.35,
                  borderaxespad=0, labelspacing=0.3,
                  prop={'weight': 'bold', 'size': fs * 0.75})

    fig.tight_layout(pad=0.2)
    plt.savefig(args.out, bbox_inches='tight', pad_inches=0.03, dpi=600)
    plt.close()
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
