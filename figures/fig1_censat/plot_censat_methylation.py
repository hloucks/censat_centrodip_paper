#!/usr/bin/env python3
"""
plot_censat_methylation.py

Pericentromere figure in CHM13 coordinates, top to bottom:
  - CHM13 manual (if available) and automatic cenSat annotation bars,
    with the active array length above
  - CHM13 CpG methylation (binned, strands combined)
  - CHM13 GC content
  - HPRC array sizes per homologous array (log scale): one point per
    haplotype, black median line
  - HPRC array methylation per homologous array: one grey line per haplotype
    across its arrays, a box per array, bold line through the medians
CHM13 is shown as stars (dashed line in the methylation track). Homologous
arrays are alignment nodes; the two HPRC tracks use the same nodes, so they
line up. Per-haplotype sizes and methylation are written to
<out>_array_methylation.tsv.

Window: anchored on the active HOR, extended through neighbouring cenSat
arrays (>= --min_size) no more than --max_gap_mb apart, padded by --pad_mb.

Usage:
    python3 plot_censat_methylation.py --chrom chr17 \
        --width_in 3.52 --height_in 2.80 --font_size 7 --no_legend \
        --out chr17_censat_methylation.pdf
"""

import io
import os
import re
import gzip
import shutil
import argparse
import subprocess

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # editable text in Illustrator
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.ticker import (FuncFormatter, MultipleLocator, FixedLocator,
                               FixedFormatter, NullLocator)

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
D_CHM13_METH = ('/private/groups/migalab/jmmenend/CHM13/pileups/data/'
                'chm13v2.0.primrose.minimap2.cpg.bed.gz')
D_FASTA = '/private/groups/migalab/references/CHM13/chm13v2.0.fa.gz'
D_CENSAT = '/private/groups/migalab/references/CHM13/chm13v2.0.cenSatv2.1.bed'
D_HPRC_METH = ('/private/groups/migalab/jmmenend/centrodip_tooling_paper/'
               'figures/fig2/nature-methods/censat-methylation/boxplots/data/'
               'censat_methylation_map.tsv')
D_MANUAL = ('/private/groups/migalab/hloucks/CenSat/benchmarking/Runtime/'
            'alphaAnnotation/cenSatAnnotation/chm13_manual_annotations.bed')
D_ALIGN_DIR = ('/private/groups/migalab/hloucks/CenSat/methodsPaper/'
               'censat_content_comp/alignment_out_v3')

CATEGORY_COLORS = {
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
DEFAULT_COLOR = (0.75, 0.75, 0.75)
SKIP_CATS = {'ct', 'GAP', 'gap'}
# alpha-satellite subtypes are treated as one class when matching alignment
# arrays to methylation entries (they are often split differently)
ALPHA = {'active_hor', 'hor', 'dhor', 'mon'}

NONSAT_COLOR = '#E0E0E0'
CHM13_LINE = (0.25, 0.25, 0.25)
GC_LINE = '#1A3E8C'
GC_FILL = '#B9C7E6'
METH_FILL = '#C8C8C8'


# ---------------------------------------------------------------------------
# Category parsing
# ---------------------------------------------------------------------------

def simplify_category(name):
    base = re.sub(r'\(.*', '', str(name)).strip()
    low = base.lower()
    if low.startswith('ct'):          # e.g. ct_5_1(p_arm)
        return 'ct'
    norm = {
        'active_hor': 'active_hor', 'hor': 'hor', 'dhor': 'dhor',
        'mon': 'mon', 'censat': 'cenSat', 'bsat': 'bSat', 'gsat': 'gSat',
        'hsat1a': 'HSat1A', 'hsat1b': 'HSat1B', 'hsat2': 'HSat2',
        'hsat3': 'HSat3', 'hsat': 'HSat3',
        'rdna': 'rDNA', 'gap': 'GAP',
    }
    return norm.get(low, base)


def match_group(cat):
    return 'alpha' if cat in ALPHA else cat


# ---------------------------------------------------------------------------
# Annotations and window
# ---------------------------------------------------------------------------

def load_censat(bed_path, chrom):
    arrays = []
    with open(bed_path) as f:
        for line in f:
            if line.startswith(('#', 'track')):
                continue
            p = line.rstrip('\n').split('\t')
            if len(p) < 4 or p[0] != chrom:
                continue
            cat = simplify_category(p[3])
            if cat in SKIP_CATS:
                continue
            arrays.append((int(p[1]), int(p[2]), cat))
    return arrays


def simplify_manual_category(label, rgb):
    """Manual BED label (e.g. hsat3_17_1(A2)); active HOR = color 250,0,0."""
    base = re.sub(r'\(.*', '', label).strip()
    base = re.sub(r'_[0-9XY]+_[0-9]+$', '', base).strip()
    base = re.sub(r'_(X|Y)$', '', base).lower()
    if base == 'hor':
        return 'active_hor' if rgb == '250,0,0' else 'hor'
    return {'active_hor': 'active_hor', 'dhor': 'dhor', 'mon': 'mon',
            'censat': 'cenSat', 'bsat': 'bSat', 'gsat': 'gSat',
            'hsat1a': 'HSat1A', 'hsat1b': 'HSat1B', 'hsat2': 'HSat2',
            'hsat3': 'HSat3', 'hsat': 'HSat3', 'rdna': 'rDNA',
            'ct': 'ct', 'gap': 'GAP'}.get(base, base)


def load_manual(bed_path, chrom):
    """Manual annotations: col 8 = RGB, col 9 = full label."""
    arrays = []
    if not bed_path or not os.path.exists(bed_path):
        return arrays
    with open(bed_path) as f:
        for line in f:
            if line.startswith(('#', 'track')):
                continue
            p = line.rstrip('\n').split('\t')
            if len(p) < 10 or p[0] != chrom:
                continue
            cat = simplify_manual_category(p[9], p[8])
            if cat not in SKIP_CATS:
                arrays.append((int(p[1]), int(p[2]), cat))
    return arrays


def compute_window(arrays, min_size, pad_mb, max_gap_mb):
    """
    Pericentromere window: anchor on the active HOR, then extend outward
    through neighboring cenSat arrays (>= min_size) as long as each next
    array lies within max_gap_mb of the current edge. Arrays beyond a larger
    gap (e.g. isolated satellites out on the arms) are excluded. The final
    span is padded by pad_mb on each side.
    """
    active = [a for a in arrays if a[2] == 'active_hor']
    if not active:
        raise SystemExit('No active_hor annotation on this chromosome; '
                         'set --win_start/--win_end manually')
    left = min(s for s, _, _ in active)
    right = max(e for _, e, _ in active)
    print(f'Active HOR: {left:,}-{right:,}')

    large = [a for a in arrays if a[1] - a[0] >= min_size]
    gap = max_gap_mb * 1e6
    for s, e, c in sorted(large, key=lambda a: -a[1]):      # walk leftward
        if s < left and e >= left - gap:
            left = s
    for s, e, c in sorted(large, key=lambda a: a[0]):       # walk rightward
        if e > right and s <= right + gap:
            right = e

    print(f'cenSat arrays >= {min_size} bp (max gap {max_gap_mb} Mb):')
    for s, e, c in sorted(large):
        tag = 'in ' if (s >= left and e <= right) else 'out'
        print(f'  [{tag}] {s:>12,}-{e:>12,} ({(e - s) / 1e6:6.2f} Mb) {c}')
    pad = int(pad_mb * 1e6)
    return max(0, left - pad), right + pad


# ---------------------------------------------------------------------------
# CHM13 methylation
# ---------------------------------------------------------------------------

def load_chm13_meth(bed_path, chrom, win_start, win_end, mod_code):
    """
    bedMethyl pileup: 0=chrom 1=start 3=mod 5=strand 9=n_valid 10=pct.
    Whitespace-split so it works whether cols 9+ are tab- or space-delimited.
    Uses tabix if an index is present, otherwise streams in chunks.
    """
    cols = [0, 1, 3, 10]
    names = ['chrom', 'start', 'mod', 'pct']
    has_idx = any(os.path.exists(bed_path + x) for x in ('.tbi', '.csi'))
    if has_idx and shutil.which('tabix'):
        region = f'{chrom}:{win_start + 1}-{win_end}'
        out = subprocess.run(['tabix', bed_path, region], check=True,
                             capture_output=True, text=True).stdout
        df = pd.read_csv(io.StringIO(out), sep=r'\s+', header=None,
                         usecols=cols, dtype={0: str, 3: str})
        df.columns = names
    else:
        print('  (no tabix index found; streaming whole file)')
        parts, seen = [], False
        reader = pd.read_csv(bed_path, sep=r'\s+', header=None, usecols=cols,
                             dtype={0: str, 3: str}, chunksize=2_000_000)
        for ch in reader:
            ch.columns = names
            ch = ch[ch['chrom'] == chrom]
            if len(ch):
                seen = True
                parts.append(ch[(ch['start'] >= win_start) &
                                (ch['start'] < win_end)])
            elif seen:          # file is chrom-sorted; we've passed chrom
                break
        df = pd.concat(parts) if parts else pd.DataFrame(columns=names)
    if mod_code and (df['mod'] == mod_code).any():
        df = df[df['mod'] == mod_code]
    df = df[(df['start'] >= win_start) & (df['start'] < win_end)]
    return df.sort_values('start').reset_index(drop=True)


def bin_meth(df, win_start, win_end, bin_bp):
    nb = int(np.ceil((win_end - win_start) / bin_bp))
    idx = ((df['start'].values - win_start) // bin_bp).astype(int)
    s = np.bincount(idx, weights=df['pct'].values, minlength=nb)[:nb]
    c = np.bincount(idx, minlength=nb)[:nb]
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    centers = win_start + np.arange(nb) * bin_bp + bin_bp / 2
    return centers, mean


def region_mean(df, start, end):
    """Mean % methylation of CHM13 CpGs within [start, end)."""
    pos = df['start'].values
    i, j = np.searchsorted(pos, [start, end])
    if j <= i:
        return np.nan
    return float(df['pct'].values[i:j].mean())


# ---------------------------------------------------------------------------
# GC content
# ---------------------------------------------------------------------------

def load_region_seq(fasta, chrom, win_start, win_end):
    try:                                    # fast path: bgzipped + indexed
        import pysam
        if os.path.exists(fasta + '.fai'):
            with pysam.FastaFile(fasta) as fa:
                return fa.fetch(chrom, win_start, win_end)
    except Exception:
        pass
    print('  (no usable fasta index; streaming fasta)')
    opener = gzip.open if fasta.endswith('.gz') else open
    chunks, inside = [], False
    with opener(fasta, 'rt') as f:
        for line in f:
            if line.startswith('>'):
                if inside:
                    break
                inside = line[1:].split()[0] == chrom
                continue
            if inside:
                chunks.append(line.rstrip())
    if not chunks:
        raise SystemExit(f'{chrom} not found in {fasta}')
    return ''.join(chunks)[win_start:win_end]


def gc_track(seq, win_start, win_bp):
    arr = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
    gc = (arr == ord('G')) | (arr == ord('C'))
    acgt = gc | (arr == ord('A')) | (arr == ord('T'))
    n = len(arr) // win_bp
    gcw = gc[:n * win_bp].reshape(n, win_bp).sum(1)
    aw = acgt[:n * win_bp].reshape(n, win_bp).sum(1)
    frac = np.where(aw >= 0.5 * win_bp, 100 * gcw / np.maximum(aw, 1), np.nan)
    centers = win_start + np.arange(n) * win_bp + win_bp / 2
    return centers, frac


# ---------------------------------------------------------------------------
# HPRC arrays: sizes and methylation per alignment node
# ---------------------------------------------------------------------------

def load_alignment(path, chrom, min_size, win_start, win_end):
    df = pd.read_csv(path, sep='\t')
    df = df[df['chrom'] == chrom]
    df = df[df['chm13_start'].notna() & (df['chm13_start'] > 0)]
    df = df[df['size_bp'].notna() & (df['size_bp'] >= min_size)]
    mid = (df['chm13_start'] + df['chm13_end']) / 2
    return df[(mid >= win_start) & (mid <= win_end)].copy()


def load_hprc_meth(path, contigs):
    df = pd.read_csv(path, sep='\t')
    df = df[df['contig'].isin(contigs)]
    df['grp'] = df['class'].map(simplify_category).map(match_group)
    out = {}
    for contig, g in df.groupby('contig'):
        g = g.sort_values('start')
        out[contig] = (g['start'].values, g['end'].values, g['grp'].values,
                       g['mean_pct'].values.astype(float),
                       g['n_cpg'].values.astype(float))
    return out


def array_methylation(entries, start, end, grp, class_match):
    """
    Summarize methylation over one array: weighted mean of overlapping
    entries' mean_pct, weight = n_cpg x fraction of the entry inside the array.
    """
    s, e, g, pct, ncpg = entries
    ov = np.minimum(e, end) - np.maximum(s, start)
    m = ov > 0
    if class_match:
        m &= (g == grp)
    if not m.any():
        return np.nan
    w = ncpg[m] * ov[m] / np.maximum(e[m] - s[m], 1)
    if w.sum() == 0:
        return np.nan
    return float(np.sum(w * pct[m]) / w.sum())


def build_nodes(aln, meth, chm13_df, class_match, chm13_sizes):
    rows, nodes = [], []
    for node_id, grp in aln.groupby('node_id', sort=False):
        r0 = grp.iloc[0]
        cat = simplify_category(r0['dominant_cat'])
        cs, ce = float(r0['chm13_start']), float(r0['chm13_end'])
        vals, sizes, by_sample = [], [], {}
        n_hap, n_nomatch = 0, 0
        for _, r in grp.iterrows():
            if r['sample'] == 'CHM13':
                continue
            n_hap += 1
            sizes.append(float(r['size_bp']))
            entries = meth.get(r['contig'])
            v = np.nan
            if entries is not None:
                v = array_methylation(entries, r['start'], r['end'],
                                      match_group(simplify_category(r['array_cat'])),
                                      class_match)
            if np.isnan(v):
                n_nomatch += 1
            else:
                vals.append(v)
                by_sample[r['sample']] = v
            rows.append((node_id, r['sample'], r['contig'], r['start'],
                         r['end'], r['array_cat'], r['size_bp'], v))
        chm13_v = region_mean(chm13_df, cs, ce)
        chm13_sz = chm13_sizes.get(node_id)
        rows.append((node_id, 'CHM13', r0['chrom'], cs, ce, cat, chm13_sz,
                     chm13_v))
        nodes.append(dict(node_id=node_id, cat=cat, cs=cs, ce=ce,
                          mid=(cs + ce) / 2, vals=np.array(vals),
                          sizes=np.array(sizes), by_sample=by_sample,
                          chm13=chm13_v,
                          chm13_size=chm13_sz))
        print(f'  {node_id}: {cat:<10} {cs / 1e6:7.2f}-{ce / 1e6:7.2f} Mb  '
              f'{len(vals)}/{n_hap} haplotypes with methylation')
    table = pd.DataFrame(rows, columns=['node_id', 'sample', 'contig', 'start',
                                        'end', 'array_cat', 'size_bp',
                                        'mean_pct'])
    return nodes, table


# ---------------------------------------------------------------------------
# Drawing. Every size is in points and multiplied by st.k = font_size / 10,
# so marks and lines stay in proportion to the text at any figure size.
# ---------------------------------------------------------------------------

class Style:
    def __init__(self, font_size):
        self.fs = font_size
        self.k = font_size / 10
        self.lw = 1.3 * self.k


def color_of(cat):
    return CATEGORY_COLORS.get(cat, DEFAULT_COLOR)


def style_axis(ax, st):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(st.lw)
    ax.tick_params(which='major', width=st.lw, length=4 * st.k,
                   direction='out')
    ax.tick_params(which='minor', width=st.lw * 0.8, length=2.5 * st.k,
                   direction='out')
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')


def side_label(ax, text, st):
    """Horizontal bold label to the left of the y-axis."""
    ax.set_ylabel(text, rotation=0, ha='right', va='center', fontsize=st.fs,
                  fontweight='bold', labelpad=6 * st.k)


def draw_bar_track(ax, arrays, win_start, win_end, min_size, st):
    ax.add_patch(mpatches.Rectangle((win_start, 0), win_end - win_start, 1,
                                    facecolor=NONSAT_COLOR, edgecolor='none',
                                    zorder=1))
    for s, e, cat in arrays:
        if e - s < min_size or e < win_start or s > win_end:
            continue
        ax.add_patch(mpatches.Rectangle(
            (max(s, win_start), 0), min(e, win_end) - max(s, win_start), 1,
            facecolor=color_of(cat), edgecolor='none', zorder=2))
    ax.add_patch(mpatches.Rectangle((win_start, 0), win_end - win_start, 1,
                                    facecolor='none', edgecolor='black',
                                    linewidth=st.lw * 0.7, zorder=3))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis='x', bottom=False, labelbottom=False)


def draw_active_arrow(ax, arrays, win_start, win_end, st):
    """Double-headed arrow + 'X.XX Mb active array' above the bars."""
    ax.axis('off')
    ax.set_ylim(0, 1)
    act = [(s, e) for s, e, c in arrays
           if c == 'active_hor' and e > win_start and s < win_end]
    if not act:
        return
    a0, a1 = min(s for s, _ in act), max(e for _, e in act)
    ax.annotate('', xy=(a0, 0.45), xytext=(a1, 0.45),
                arrowprops=dict(arrowstyle='<|-|>', color='black', lw=st.lw,
                                mutation_scale=9 * st.k, shrinkA=0, shrinkB=0))
    label = f'{(a1 - a0) / 1e6:.2f} Mb active array'
    win_w = win_end - win_start
    pad = win_w * 0.01
    text_kw = dict(va='center', fontsize=st.fs, fontweight='bold')
    if win_end - a1 > 0.28 * win_w:                 # room on the right
        ax.text(a1 + pad, 0.45, label, ha='left', **text_kw)
    elif a0 - win_start > 0.28 * win_w:             # room on the left
        ax.text(a0 - pad, 0.45, label, ha='right', **text_kw)
    else:                                           # on top of the arrow
        ax.text((a0 + a1) / 2, 0.45, label, ha='center',
                bbox=dict(facecolor='white', edgecolor='none', pad=0.5),
                **text_kw)


def draw_filled_track(ax, x, y, base, line_color, fill_color, lw):
    ax.fill_between(x, base, y, color=fill_color, linewidth=0, zorder=1)
    ax.plot(x, y, color=line_color, lw=lw, zorder=2)


def node_width(nd, win_w):
    return np.clip((nd['ce'] - nd['cs']) * 0.85, win_w * 0.012, win_w * 0.05)


def shade_nodes(ax, nodes):
    for nd in nodes:
        ax.axvspan(nd['cs'], nd['ce'], linewidth=0, zorder=0, alpha=0.12,
                   color=color_of(nd['cat']))


def draw_chm13_star(ax, x, y, st):
    ax.scatter([x], [y], marker='*', s=55 * st.k ** 2, color='white',
               edgecolors='black', linewidths=st.lw * 0.7, zorder=6)


def draw_size_swarm(ax, nodes, win_start, win_end, min_size, st):
    """Points jittered by density on the log axis, black median line."""
    win_w = win_end - win_start
    rng = np.random.default_rng(42)
    shade_nodes(ax, nodes)
    for nd in nodes:
        sizes = nd['sizes'] / 1e6
        n = len(sizes)
        if n:
            spread = node_width(nd, win_w) * 0.4
            logs = np.log10(sizes)
            if n > 1 and np.ptp(logs) > 0:
                hist, edges = np.histogram(logs, bins=min(25, max(5, n // 8)))
                idx = np.clip(np.digitize(logs, edges) - 1, 0, len(hist) - 1)
                half = spread * np.maximum(hist[idx] / hist.max(), 0.15)
            else:
                half = np.full(n, spread * 0.3)
            ax.scatter(nd['mid'] + rng.uniform(-1, 1, n) * half, sizes,
                       s=5 * st.k ** 2, color=color_of(nd['cat']), alpha=0.5,
                       linewidths=0, zorder=3, rasterized=True)
            med = np.median(sizes)
            ax.plot([nd['mid'] - spread * 1.1, nd['mid'] + spread * 1.1],
                    [med, med], color='black', lw=st.lw * 1.6,
                    solid_capstyle='butt', zorder=4)
        if nd['chm13_size'] and nd['chm13_size'] >= min_size:
            draw_chm13_star(ax, nd['mid'], nd['chm13_size'] / 1e6, st)


def draw_meth_lines(ax, nodes, win_start, win_end, min_n, st):
    """
    One thin grey line per haplotype through its arrays (left to right),
    a box per array (median, IQR, whiskers 1.5 IQR), a bold black line
    through the medians, and CHM13 as a dashed line through stars.
    """
    win_w = win_end - win_start
    shade_nodes(ax, nodes)
    order = sorted(nodes, key=lambda nd: nd['mid'])

    # haplotype lines, skipping arrays a haplotype has no value for
    samples = sorted({s for nd in order for s in nd['by_sample']})
    segs = [pts for pts in ([(nd['mid'], nd['by_sample'][smp]) for nd in order
                             if smp in nd['by_sample']] for smp in samples)
            if len(pts) > 1]
    ax.add_collection(LineCollection(segs, colors=(0.45, 0.45, 0.45, 0.18),
                                     linewidths=0.35 * st.k, zorder=1,
                                     rasterized=True))

    boxed = [nd for nd in order if len(nd['vals']) >= min_n]
    if boxed:
        bp = ax.boxplot([nd['vals'] for nd in boxed],
                        positions=[nd['mid'] for nd in boxed],
                        widths=[node_width(nd, win_w) * 0.7 for nd in boxed],
                        patch_artist=True, showfliers=False,
                        manage_ticks=False, whis=1.5, zorder=3)
        for box, nd in zip(bp['boxes'], boxed):
            box.set_facecolor((*color_of(nd['cat'])[:3], 0.9))
            box.set_edgecolor('black')
            box.set_linewidth(st.lw * 0.6)
        for ln in bp['whiskers'] + bp['caps']:
            ln.set_color('black')
            ln.set_linewidth(st.lw * 0.6)
        for ln in bp['medians']:
            ln.set_color('black')
            ln.set_linewidth(st.lw * 1.2)

    with_vals = [nd for nd in order if len(nd['vals'])]
    ax.plot([nd['mid'] for nd in with_vals],
            [np.median(nd['vals']) for nd in with_vals],
            color='black', lw=st.lw * 1.3, zorder=4, marker='o',
            markersize=3 * st.k, markerfacecolor='black')

    chm = [(nd['mid'], nd['chm13']) for nd in order if not np.isnan(nd['chm13'])]
    if len(chm) > 1:
        ax.plot(*zip(*chm), color=CHM13_LINE, lw=st.lw * 0.7,
                ls=(0, (3, 1.5)), zorder=3.5)
    for x, y in chm:
        draw_chm13_star(ax, x, y, st)


def pick_tick_step(win_w, max_labels=8):
    for step in (0.5, 1, 2, 5, 10, 20):
        if win_w / (step * 1e6) <= max_labels:
            return step * 1e6
    return 50e6


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--chrom', required=True, help='e.g. chr17')
    ap.add_argument('--out', help='default: {chrom}_censat_methylation.pdf')
    # inputs
    ap.add_argument('--alignment_tsv',
                    help=f'default: {D_ALIGN_DIR}/{{chrom}}_alignment.tsv')
    ap.add_argument('--censat_bed', default=D_CENSAT)
    ap.add_argument('--manual_bed', default=D_MANUAL,
                    help='drawn above the automatic track if it has entries '
                         'for this chromosome')
    ap.add_argument('--no_manual', action='store_true')
    ap.add_argument('--chm13_meth_bed', default=D_CHM13_METH)
    ap.add_argument('--fasta', default=D_FASTA)
    ap.add_argument('--hprc_meth_tsv', default=D_HPRC_METH)
    # window and data settings
    ap.add_argument('--min_size', type=int, default=20_000,
                    help='minimum array size (bp)')
    ap.add_argument('--pad_mb', type=float, default=0.25)
    ap.add_argument('--max_gap_mb', type=float, default=1.0)
    ap.add_argument('--win_start', type=int, help='override window start (bp)')
    ap.add_argument('--win_end', type=int, help='override window end (bp)')
    ap.add_argument('--meth_bin', type=int, default=10_000)
    ap.add_argument('--gc_window', type=int, default=1_000)
    ap.add_argument('--mod_code', default='m',
                    help="pileup mod code to keep ('' keeps all)")
    ap.add_argument('--min_box_n', type=int, default=5,
                    help='min haplotypes to draw a methylation box')
    ap.add_argument('--no_class_match', action='store_true',
                    help='match methylation entries by overlap only')
    # figure
    ap.add_argument('--width_in', type=float, default=7.2)
    ap.add_argument('--height_in', type=float,
                    help='track heights are scaled to fit this height')
    ap.add_argument('--font_size', type=float, default=10)
    ap.add_argument('--no_legend', action='store_true')
    args = ap.parse_args()

    chrom = args.chrom
    aln_path = args.alignment_tsv or f'{D_ALIGN_DIR}/{chrom}_alignment.tsv'
    out = args.out or f'{chrom}_censat_methylation.pdf'

    # --- window ---
    print('Loading CHM13 cenSat...')
    censat = load_censat(args.censat_bed, chrom)
    win_start, win_end = compute_window(censat, args.min_size, args.pad_mb,
                                        args.max_gap_mb)
    if args.win_start is not None:
        win_start = args.win_start
    if args.win_end is not None:
        win_end = args.win_end
    print(f'Window: {win_start / 1e6:.2f}-{win_end / 1e6:.2f} Mb '
          f'({(win_end - win_start) / 1e6:.1f} Mb)')
    manual = [] if args.no_manual else load_manual(args.manual_bed, chrom)
    print(f'Manual annotation arrays: {len(manual)}')

    # --- data ---
    print('Loading CHM13 methylation...')
    chm13_meth = load_chm13_meth(args.chm13_meth_bed, chrom, win_start,
                                 win_end, args.mod_code)
    print(f'  {len(chm13_meth):,} CpG records in window')
    meth_x, meth_y = bin_meth(chm13_meth, win_start, win_end, args.meth_bin)

    print('Computing GC content...')
    gc_x, gc_y = gc_track(load_region_seq(args.fasta, chrom, win_start, win_end),
                          win_start, args.gc_window)

    print('Loading HPRC alignment + methylation...')
    aln = load_alignment(aln_path, chrom, args.min_size, win_start, win_end)
    hprc_meth = load_hprc_meth(args.hprc_meth_tsv, set(aln['contig']))
    full = pd.read_csv(aln_path, sep='\t')
    chm13_sizes = (full[(full['chrom'] == chrom) & (full['sample'] == 'CHM13')]
                   .set_index('node_id')['size_bp'].to_dict())
    nodes, table = build_nodes(aln, hprc_meth, chm13_meth,
                               not args.no_class_match, chm13_sizes)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tsv_out = os.path.splitext(out)[0] + '_array_methylation.tsv'
    table.to_csv(tsv_out, sep='\t', index=False)
    print(f'Saved per-array values to {tsv_out}')

    # --- style ---
    st = Style(args.font_size)
    fs, k = st.fs, st.k
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans',
                            'DejaVu Sans'],
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'font.size': fs,
        'xtick.labelsize': fs * 0.9,
        'ytick.labelsize': fs * 0.9,
        'axes.linewidth': st.lw,
    })

    # --- layout (inches) ---
    # (name, natural height, gap below). Gaps and the arrow row are set from
    # the font so neighbouring tick labels never collide; with --height_in
    # the other tracks are scaled to fill the remaining height.
    rows = [('arrow', fs * 1.5 / 72, 0)]
    if manual:
        rows.append(('manual', 0.20, 0.04))
    rows += [('censat', 0.20, 0.12), ('meth', 0.85, 0.08), ('gc', 0.60, 0.12),
             ('size', 1.30, 0.10), ('meth_hprc', 1.30, 0)]
    rows = [(nm, h, max(g * k, fs * 0.55 / 72) if g else 0)
            for nm, h, g in rows]
    left_in, right_in = 1.05 * k, 0.12
    top_in = 0.04 * k
    bot_in = (0.45 + (0 if args.no_legend else 0.30)) * k
    if args.height_in:
        fixed = sum(g for _, _, g in rows) + rows[0][1]
        flex = sum(h for nm, h, _ in rows if nm != 'arrow')
        sc = (args.height_in - top_in - bot_in - fixed) / flex
        rows = [(nm, h if nm == 'arrow' else h * sc, g) for nm, h, g in rows]

    fig_w = args.width_in
    fig_h = top_in + bot_in + sum(h + g for _, h, g in rows)
    fig = plt.figure(figsize=(fig_w, fig_h))
    lf, wf = left_in / fig_w, 1 - (left_in + right_in) / fig_w
    axes, y = {}, bot_in
    for name, h, gap in reversed(rows):
        y += gap
        axes[name] = fig.add_axes([lf, y / fig_h, wf, h / fig_h],
                                  sharex=axes.get('meth_hprc'))
        y += h
    ax_m, ax_gc, ax_s, ax_v = (axes[n] for n in
                               ('meth', 'gc', 'size', 'meth_hprc'))

    # --- annotation bars ---
    draw_active_arrow(axes['arrow'], manual or censat, win_start, win_end, st)
    if manual:
        draw_bar_track(axes['manual'], manual, win_start, win_end,
                       args.min_size, st)
        side_label(axes['manual'], 'Manual', st)
    draw_bar_track(axes['censat'], censat, win_start, win_end, args.min_size, st)
    side_label(axes['censat'], 'Automatic' if manual else 'CHM13\ncenSat', st)

    # --- CHM13 methylation and GC ---
    draw_filled_track(ax_m, meth_x, meth_y, 0, 'black', METH_FILL, st.lw * 0.7)
    ax_m.set_ylim(0, 100)
    ax_m.set_yticks([0, 50, 100])
    side_label(ax_m, 'CHM13\n5mC %', st)

    lo = max(0, np.floor(np.nanpercentile(gc_y, 0.5) / 10) * 10)
    hi = min(100, np.ceil(np.nanpercentile(gc_y, 99.5) / 10) * 10)
    draw_filled_track(ax_gc, gc_x, gc_y, lo, GC_LINE, GC_FILL, st.lw * 0.45)
    ax_gc.set_ylim(lo, hi)
    ax_gc.set_yticks([lo, hi])
    ax_gc.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:g}'))
    side_label(ax_gc, 'CHM13\nGC %', st)

    # --- HPRC array sizes (log) ---
    draw_size_swarm(ax_s, nodes, win_start, win_end, args.min_size, st)
    ax_s.set_yscale('log')
    all_mb = [v / 1e6 for nd in nodes for v in nd['sizes']]
    all_mb += [nd['chm13_size'] / 1e6 for nd in nodes if nd['chm13_size']]
    y_min = args.min_size / 1e6 * 0.9
    y_max = max(all_mb) * 1.5 if all_mb else 10
    ax_s.set_ylim(y_min, y_max)
    size_h = dict((nm, h) for nm, h, _ in rows)['size']
    cand = ((0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if size_h >= 0.9
            else (0.02, 0.1, 1, 10))           # one tick per decade if short
    yt = [v for v in cand if y_min <= v <= y_max]
    ax_s.yaxis.set_major_locator(FixedLocator(yt))
    ax_s.yaxis.set_major_formatter(FixedFormatter([f'{v:g}' for v in yt]))
    ax_s.yaxis.set_minor_locator(NullLocator())
    side_label(ax_s, 'HPRC\narray size\n(Mb)', st)

    # --- HPRC methylation ---
    draw_meth_lines(ax_v, nodes, win_start, win_end, args.min_box_n, st)
    ax_v.set_ylim(-3, 103)
    ax_v.set_yticks([0, 50, 100])
    side_label(ax_v, 'HPRC\n5mC %', st)
    ax_v.set_xlabel(f'CHM13:{chrom} Genomic Position (Mb)', fontsize=fs,
                    fontweight='bold', labelpad=2)

    # --- shared x axis ---
    step = pick_tick_step(win_end - win_start)
    ax_v.xaxis.set_major_locator(MultipleLocator(step))
    ax_v.xaxis.set_minor_locator(MultipleLocator(step / 2))
    ax_v.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x / 1e6:g}'))
    ax_v.set_xlim(win_start, win_end)
    for ax in (ax_m, ax_gc, ax_s, ax_v):
        style_axis(ax, st)
    for ax in (ax_m, ax_gc, ax_s):
        ax.tick_params(axis='x', which='both', labelbottom=False)

    # --- legend (one row under the x-axis label) ---
    if not args.no_legend:
        present = ({c for s, e, c in censat + manual
                    if e - s >= args.min_size and e > win_start and s < win_end}
                   | {nd['cat'] for nd in nodes})
        handles = [mpatches.Patch(facecolor=col, edgecolor='black',
                                  linewidth=0.6 * k, label=cat)
                   for cat, col in CATEGORY_COLORS.items() if cat in present]
        handles.append(Line2D([], [], marker='*', markersize=8 * k,
                              markerfacecolor='white', markeredgecolor='black',
                              color=CHM13_LINE, lw=st.lw * 0.7,
                              ls=(0, (3, 1.5)), label='CHM13'))
        fig.legend(handles=handles, loc='lower center',
                   bbox_to_anchor=(lf + wf / 2, 0.0), ncol=min(len(handles), 9),
                   frameon=False, handlelength=1.1, handleheight=0.9,
                   handletextpad=0.35, columnspacing=0.9, borderaxespad=0.1,
                   prop={'weight': 'bold', 'size': fs * 0.85})

    # dpi sets the resolution of the rasterized layers (points, haplotype lines)
    plt.savefig(out, bbox_inches='tight', pad_inches=0.03, dpi=600)
    plt.close()
    print(f'Saved {out}')


if __name__ == '__main__':
    main()