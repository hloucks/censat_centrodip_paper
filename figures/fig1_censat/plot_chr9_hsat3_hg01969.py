#!/usr/bin/env python3
"""
plot_chr9_hsat3_hg01969.py

Browser plot of the chr9 HSat3 region for one HPRC individual's haplotypes
(default HG01969; pat/hap1 above mat/hap2). Tracks per haplotype:
cenSat | satellite strand | RepeatMasker class.

Window: start of the active HOR to the end of the main HSat3 array (the
largest block of HSat3 intervals merged across gaps <= --hsat3_merge_kb).

Legend: three groups (Satellite, Strand, RepeatMasker) above the tracks;
the Satellite group lists every cenSat category so it can serve as the key
for the whole figure. The color dictionaries below are shared with the other
figure scripts; keep them identical.

Usage:
    python3 plot_chr9_hsat3_hg01969.py \
        --resolved chr9_hsat3_resolved.tsv \
        --censat_dir /path/to/HPRC/censats \
        --strand_dir /path/to/HPRC_strand \
        --rm_dir /path/to/HPRC/RepeatMasker \
        --width_in 2.94 --height_in 1.08 --font_size 7 --no_legend \
        --out chr9_hsat3_hg01969.pdf
"""

import os
import re
import csv
import math
import argparse
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # editable text in Illustrator
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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
NONSAT_COLOR = '#E0E0E0'        # unannotated sequence in satellite bars
DEFAULT_COLOR = (0.75, 0.75, 0.75)
STRAND_COLORS = {'+': '#404040', '-': '#B3B3B3'}
TE_CLASS_COLORS = {             # hues not used by CENSAT_COLORS
    'LINE':       '#E3B505',    # mustard
    'SINE':       '#7B3F00',    # chocolate
    'LTR':        '#8A9A2E',    # olive
    'DNA':        '#B9A089',    # taupe
    'Retroposon': '#1F4D2B',    # forest green (SVA)
}
RM_REPEAT_COLORS = {            # non-TE RepeatMasker classes, drawn under TEs
    'Satellite':     '#9E9E9E',   # medium grey
    'Simple_repeat': '#F2E6A6',   # pale yellow (HSat3 (CATTC)n)
}
RM_OTHER_COLOR = '#F2F2F2'      # Low_complexity, Unknown, RNA genes, ...

SKIP_CATS = {'ct', 'gap', 'GAP'}
FONTS = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def simplify_category(name):
    base = re.sub(r'\(.*', '', name).strip()
    low = base.lower()
    if low.startswith('ct'):
        return 'ct'
    norm = {
        'active_hor': 'active_hor', 'hor': 'hor', 'dhor': 'dhor',
        'mon': 'mon', 'censat': 'cenSat', 'bsat': 'bSat', 'gsat': 'gSat',
        'hsat1a': 'HSat1A', 'hsat1b': 'HSat1B', 'hsat2': 'HSat2',
        'hsat3': 'HSat3', 'rdna': 'rDNA', 'gap': 'GAP',
    }
    return norm.get(low, base)


def find_bed(directory, sample_id, suffix):
    path = os.path.join(directory, f'{sample_id}_hprc_r2_v1.{suffix}')
    return path if os.path.exists(path) else None


def read_bed(path, contig, min_cols):
    if not path:
        return
    with open(path) as f:
        for line in f:
            if not line.startswith(contig):
                continue
            p = line.rstrip('\n').split('\t')
            if len(p) >= min_cols and p[0] == contig:
                yield p


def load_censat(path, contig):
    return sorted((int(p[1]), int(p[2]), simplify_category(p[3]))
                  for p in read_bed(path, contig, 4))


def main_hsat3_block(censat, merge_bp):
    """Largest run of HSat3 intervals merged across gaps <= merge_bp."""
    blocks = []
    for s, e, c in censat:
        if c != 'HSat3':
            continue
        if blocks and s - blocks[-1][1] <= merge_bp:
            blocks[-1][1] = max(blocks[-1][1], e)
        else:
            blocks.append([s, e])
    return max(blocks, key=lambda b: b[1] - b[0]) if blocks else None


def compute_window(censat, merge_bp):
    """Active HOR start to the end of the main HSat3 array."""
    active = [s for s, _, c in censat if c == 'active_hor']
    block = main_hsat3_block(censat, merge_bp)
    if not active or not block:
        raise SystemExit('Need both an active HOR and an HSat3 array on the '
                         'contig to define the window')
    return min(active), block[1]


def load_clipped(path, contig, ws, we, min_cols, key_col):
    out = []
    for p in read_bed(path, contig, min_cols):
        s, e = int(p[1]), int(p[2])
        if e > ws and s < we:
            out.append((max(s, ws), min(e, we), p[key_col].strip()))
    return out


def rm_class(raw):
    """'LINE/L1' -> 'LINE'; uncertain classes like 'LTR?' stay as they are."""
    return raw.split('/')[0].strip()


def rm_color(raw):
    c = rm_class(raw)
    return TE_CLASS_COLORS.get(c) or RM_REPEAT_COLORS.get(c, RM_OTHER_COLOR)


def nice_scale(span_bp):
    """Round scale-bar length about 1/6 of the window."""
    for v in (1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7):
        if v >= span_bp / 6:
            return v
    return 5e7


# ---------------------------------------------------------------------------
# Legend: one matplotlib legend per group, header text to its left
# ---------------------------------------------------------------------------

def legend_groups(lw):
    def patch(color, label):
        return mpatches.Patch(facecolor=color, edgecolor='black',
                              linewidth=lw * 0.4, label=label)
    return [
        ('Satellite', [patch(c, n) for n, c in CENSAT_COLORS.items()]),
        ('Strand', [patch(STRAND_COLORS['+'], '+'),
                    patch(STRAND_COLORS['-'], '\u2212')]),
        ('RepeatMasker', [patch(c, n) for n, c in TE_CLASS_COLORS.items()]
                         + [patch(c, n.replace('_', ' '))
                            for n, c in RM_REPEAT_COLORS.items()]
                         + [patch(RM_OTHER_COLOR, 'Other')]),
    ]


LEGEND_KW = dict(frameon=False, borderpad=0, borderaxespad=0,
                 labelspacing=0.3, columnspacing=0.8, handlelength=1.0,
                 handleheight=0.9, handletextpad=0.3)


def row_order(handles, ncol):
    """matplotlib fills legend columns first; reorder so entries read by row."""
    nrow = math.ceil(len(handles) / ncol)
    return [handles[r * ncol + c] for c in range(ncol) for r in range(nrow)
            if r * ncol + c < len(handles)]


def fit_legends(groups, width_in, fs):
    """
    For each group, the most columns that fit in width_in (measured on a
    scratch figure) and the resulting legend height. Returns the header
    column width and [(header, handles, ncol, height_in), ...].
    """
    lfs = fs * 0.85
    prop = {'weight': 'bold', 'size': lfs}
    scratch = plt.figure(figsize=(width_in, 2))
    r = scratch.canvas.get_renderer()

    def size_in(artist):
        bb = artist.get_window_extent(r)
        return bb.width / scratch.dpi, bb.height / scratch.dpi

    head_w = max(size_in(scratch.text(0, 0, g + ':', fontsize=lfs,
                                      fontweight='bold'))[0]
                 for g, _ in groups) + lfs * 0.6 / 72
    out = []
    for head, handles in groups:
        for ncol in range(len(handles), 0, -1):
            leg = scratch.legend(handles=row_order(handles, ncol), ncol=ncol,
                                 prop=prop, **LEGEND_KW)
            w, h = size_in(leg)
            leg.remove()
            if w <= width_in - head_w or ncol == 1:
                break
        out.append((head, handles, ncol, h))
    plt.close(scratch)
    return head_w, out


def draw_legend(fig, rows, head_w, x0, y_top, fs, fig_w, fig_h):
    lfs = fs * 0.85
    gap = lfs * 0.35 / 72
    y = y_top
    for head, handles, ncol, h in rows:
        fig.text(x0 / fig_w, (y - lfs * 0.65 / 72) / fig_h, head + ':',
                 ha='left', va='center', fontsize=lfs, fontweight='bold')
        fig.legend(handles=row_order(handles, ncol), loc='upper left',
                   ncol=ncol, bbox_to_anchor=((x0 + head_w) / fig_w, y / fig_h),
                   prop={'weight': 'bold', 'size': lfs}, **LEGEND_KW)
        y -= h + gap


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--resolved', required=True)
    ap.add_argument('--censat_dir', required=True)
    ap.add_argument('--strand_dir', required=True)
    ap.add_argument('--rm_dir', required=True)
    ap.add_argument('--sample', default='HG01969')
    ap.add_argument('--out', default='chr9_hsat3_hg01969.pdf')
    ap.add_argument('--hsat3_merge_kb', type=float, default=50,
                    help='merge HSat3 intervals closer than this (kb)')
    ap.add_argument('--scale_mb', type=float,
                    help='scale bar length in Mb (default: automatic)')
    ap.add_argument('--no_legend', action='store_true')
    ap.add_argument('--width_in', type=float, default=7.2)
    ap.add_argument('--height_in', type=float,
                    help='track heights are scaled to fit this height')
    ap.add_argument('--font_size', type=float, default=10)
    args = ap.parse_args()

    fs = args.font_size
    k = fs / 10
    lw = 1.3 * k
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': FONTS,
                         'font.weight': 'bold', 'font.size': fs})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    LEFT, RIGHT = 0.90 * k, 0.08            # track labels on the left
    head_w, leg_rows = fit_legends(legend_groups(lw),
                                   args.width_in - LEFT - RIGHT, fs)
    leg_h = 0 if args.no_legend else (sum(r[3] for r in leg_rows)
                                      + 2 * fs * 0.85 * 0.35 / 72)

    # --- data ---
    with open(args.resolved) as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t')
                if args.sample in r['sample']]
    if not rows:
        raise SystemExit(f'No {args.sample} samples found in {args.resolved}')
    rows.sort(key=lambda r: (0 if re.search(r'pat|hap1', r['sample']) else 1,
                             r['sample']))
    data = []
    for r in rows:
        sid, contig = r['sample'], r['contig']
        cbed = find_bed(args.censat_dir, sid, 'cenSat.bed')
        if not cbed:
            print(f'No cenSat bed for {sid}')
            continue
        censat = load_censat(cbed, contig)
        ws, we = compute_window(censat, args.hsat3_merge_kb * 1e3)
        hsat3_mb = sum(min(e, we) - max(s, ws) for s, e, c in censat
                       if c == 'HSat3' and e > ws and s < we) / 1e6
        data.append(dict(
            sid=sid, contig=contig, ws=ws, we=we, hsat3_mb=hsat3_mb,
            censat=[(max(s, ws), min(e, we), c) for s, e, c in censat
                    if c not in SKIP_CATS and e > ws and s < we],
            strand=load_clipped(find_bed(args.strand_dir, sid,
                                         'SatelliteStrand.bed'),
                                contig, ws, we, 6, 5),
            rm=load_clipped(find_bed(args.rm_dir, sid, 'RepeatMasker.bed'),
                            contig, ws, we, 7, 6)))
        print(f'{sid}: {ws / 1e6:.2f}-{we / 1e6:.2f} Mb, HSat3={hsat3_mb:.2f} Mb')
    n = len(data)

    # --- layout (inches) ---
    H_LABEL, H_CENSAT, H_STRAND, H_RM = 0.19, 0.20, 0.10, 0.14
    GAP = 0.10
    TOP = 0.02 + (leg_h + 0.10 * k if leg_h else 0)
    BOT = 0.30 * k                           # scale bar
    if args.height_in:
        sc = (args.height_in - TOP - BOT) / (
            n * (H_LABEL + H_CENSAT + H_STRAND + H_RM + GAP) - GAP)
        H_CENSAT, H_STRAND, H_RM, GAP = (v * sc for v in
                                         (H_CENSAT, H_STRAND, H_RM, GAP))
        H_LABEL = max(H_LABEL * sc, fs * 1.3 / 72)   # room for the label text
    BLOCK = H_LABEL + H_CENSAT + H_STRAND + H_RM
    fig_h = TOP + n * (BLOCK + GAP) - GAP + BOT

    fig = plt.figure(figsize=(args.width_in, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, args.width_in)
    ax.set_ylim(0, fig_h)
    ax.axis('off')

    if leg_h:
        draw_legend(fig, leg_rows, head_w, LEFT, fig_h - 0.02, fs,
                    args.width_in, fig_h)

    max_span = max(d['we'] - d['ws'] for d in data)
    bp_per_in = max_span / (args.width_in - LEFT - RIGHT)

    def bars(recs, ws, y, h, color_of, rasterize=False, min_w=0.002, z=2):
        """All intervals of a track in one collection (keeps the PDF light)."""
        if recs:
            ax.broken_barh([(LEFT + (s - ws) / bp_per_in,
                             max((e - s) / bp_per_in, min_w)) for s, e, _ in recs],
                           (y, h), facecolors=[color_of(v) for _, _, v in recs],
                           edgecolor='none', linewidth=0, zorder=z,
                           rasterized=rasterize)

    for i, d in enumerate(data):
        ws = d['ws']
        w = (d['we'] - ws) / bp_per_in
        bt = fig_h - TOP - i * (BLOCK + GAP)
        y_c = bt - H_LABEL - H_CENSAT
        y_s = y_c - H_STRAND
        y_r = y_s - H_RM

        ax.text(LEFT, bt - H_LABEL * 0.45,
                f'{d["sid"]}   {d["contig"].split("#")[-1]}   '
                f'HSat3 {d["hsat3_mb"]:.1f} Mb',
                ha='left', va='center', fontsize=fs * 0.9, fontweight='bold')
        ax.add_patch(mpatches.Rectangle((LEFT, y_c), w, H_CENSAT,
                                        facecolor=NONSAT_COLOR,
                                        edgecolor='none', zorder=1))
        bars(d['censat'], ws, y_c, H_CENSAT,
             lambda c: CENSAT_COLORS.get(c, DEFAULT_COLOR))
        bars(d['strand'], ws, y_s, H_STRAND,
             lambda s: STRAND_COLORS.get(s, DEFAULT_COLOR), rasterize=True)
        # RepeatMasker: satellite / simple repeat / other first, transposable
        # elements on top so the larger records can't cover them; elements
        # get a minimum width of 0.5 pt so sub-pixel insertions stay visible
        is_te = lambda v: rm_class(v) in TE_CLASS_COLORS
        bars([r for r in d['rm'] if not is_te(r[2])], ws, y_r, H_RM,
             rm_color, rasterize=True)
        bars([r for r in d['rm'] if is_te(r[2])], ws, y_r, H_RM, rm_color,
             rasterize=True, min_w=0.5 / 72, z=3)
        for lbl, y, h in (('cenSat', y_c, H_CENSAT), ('strand', y_s, H_STRAND),
                          ('RepeatMasker', y_r, H_RM)):
            ax.add_patch(mpatches.Rectangle((LEFT, y), w, h, facecolor='none',
                                            edgecolor='black',
                                            linewidth=0.6 * k, zorder=4))
            ax.text(LEFT - 0.06 * k, y + h / 2, lbl, ha='right', va='center',
                    fontsize=fs * 0.75, fontweight='bold')

    # --- scale bar ---
    scale = args.scale_mb * 1e6 if args.scale_mb else nice_scale(max_span)
    sw_in = scale / bp_per_in
    sy = BOT * 0.5
    ax.plot([LEFT, LEFT + sw_in], [sy, sy], color='black', lw=lw,
            solid_capstyle='butt')
    for x in (LEFT, LEFT + sw_in):
        ax.plot([x, x], [sy - 0.04 * k, sy + 0.04 * k], color='black', lw=lw)
    ax.text(LEFT + sw_in + 0.08 * k, sy, f'{scale / 1e6:g} Mb', ha='left',
            va='center', fontsize=fs * 0.85, fontweight='bold')

    # dpi sets the resolution of the rasterized strand and RM tracks
    plt.savefig(args.out, bbox_inches='tight', pad_inches=0.03, dpi=600)
    plt.close()
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()