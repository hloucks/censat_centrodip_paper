#!/usr/bin/env python3
"""
plot_chr9_hsat3_hg01969.py

Browser plot of the chr9 HSat3 region for the two haplotypes of HPRC
HG01969 (chr9 contigs from the HPRC chromAlias files, hardcoded in
HAPLOTYPES). Both haplotypes use the same layout:

                  [ModDotPlot triangle of the main HSat3 array, with --fasta]
    HG01969_pat
      strand
      cenSat
      [array labels, bracketed below each array]
                  [triangle]
    HG01969_mat
      strand
      cenSat
      [array labels, bracketed below each array]

The mat block is raised so its triangle rises beside the pat block, as close
as it can come without touching it.

Labeled arrays: the active alpha-satellite HOR (name only) and every HSat
array of at least --label_min_mb, with its annotated length (sum of its
cenSat intervals, merged across gaps <= --merge_kb).

Window: start of the active HOR to the end of the main HSat3 array. Both
haplotypes share one bp-per-inch scale. Strand: + black, - white,
unannotated grey. No legend (the figure key is made separately). Keep
CENSAT_COLORS identical to the other figure scripts.

Self-identity triangle (ModDotPlot; Sweeten et al. 2024): the main HSat3
array is cut into --window_kb windows and ModDotPlot estimates the identity
of every window pair from k-mer sketches (needs samtools and moddotplot on
PATH). Each cell is a window pair, paler at lower identity, white below
ModDotPlot's identity cutoff. Orientation comes from a second ModDotPlot run
with forward-only k-mers: a pair that is found with canonical k-mers but not
with forward k-mers matches only as a reverse complement, so it is drawn
purple (inverted); otherwise blue (same orientation). Results are cached next
to --out, so later runs only replot.

Usage:
    python3 plot_chr9_hsat3_hg01969.py \
        --censat_dir /path/to/HPRC/censats \
        --strand_dir /path/to/HPRC_strand \
        --fasta HG01969_pat.fa.gz HG01969_mat.fa.gz \
        --width_in 2.94 --font_size 7 \
        --out chr9_hsat3_hg01969.pdf
"""

import os
import re
import argparse
import glob
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # editable text in Illustrator
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.transforms import Affine2D

# (haplotype, chr9 contig); pat is drawn on top
HAPLOTYPES = [('HG01969_pat', 'HG01969#1#CM088690.1'),
              ('HG01969_mat', 'HG01969#2#CM088702.1')]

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
NONSAT_COLOR = '#E0E0E0'        # unannotated sequence in both tracks
DEFAULT_COLOR = (0.75, 0.75, 0.75)
STRAND_COLORS = {'+': 'black', '-': 'white'}
TRI_COLORS = {'+': (0.31, 0.64, 0.88), '-': (0.56, 0.11, 0.79)}  # blue, purple

SKIP_CATS = {'ct', 'gap', 'GAP'}
HSAT_CATS = ['HSat1A', 'HSat1B', 'HSat2', 'HSat3']
FONTS = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def simplify_category(name):
    low = re.sub(r'\(.*', '', name).strip().lower()
    if low.startswith('ct'):
        return 'ct'
    norm = {
        'active_hor': 'active_hor', 'hor': 'hor', 'dhor': 'dhor',
        'mon': 'mon', 'censat': 'cenSat', 'bsat': 'bSat', 'gsat': 'gSat',
        'hsat1a': 'HSat1A', 'hsat1b': 'HSat1B', 'hsat2': 'HSat2',
        'hsat3': 'HSat3', 'rdna': 'rDNA', 'gap': 'GAP',
    }
    return norm.get(low, low)


def read_bed(path, contig):
    """Rows of a BED file on one contig (nothing if the file is missing)."""
    if not path or not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            if line.startswith(contig):
                p = line.rstrip('\n').split('\t')
                if p[0] == contig:
                    yield p


def blocks_of(censat, cat, merge_bp):
    """Arrays of one category: intervals merged across gaps <= merge_bp,
    as [(start, end, annotated_bp), ...]."""
    out = []
    for s, e, c in censat:
        if c != cat:
            continue
        if out and s - out[-1][1] <= merge_bp:
            out[-1][1] = max(out[-1][1], e)
            out[-1][2] += e - s
        else:
            out.append([s, e, e - s])
    return out


def load_haplotype(sid, contig, args):
    """Window, clipped tracks and array labels for one haplotype."""
    merge_bp = args.merge_kb * 1e3
    censat_bed = os.path.join(args.censat_dir, f'{sid}_hprc_r2_v1.cenSat.bed')
    if not os.path.exists(censat_bed):
        raise SystemExit(f'No cenSat bed for {sid}: {censat_bed}')
    censat = sorted((int(p[1]), int(p[2]), simplify_category(p[3]))
                    for p in read_bed(censat_bed, contig) if len(p) >= 4)
    active = blocks_of(censat, 'active_hor', merge_bp)
    hsat3 = blocks_of(censat, 'HSat3', merge_bp)
    if not active or not hsat3:
        raise SystemExit(f'{sid}: need an active HOR and an HSat3 array')
    main_hsat3 = max(hsat3, key=lambda b: b[1] - b[0])
    ws, we = min(b[0] for b in active), main_hsat3[1]

    # labels: (start, end, name, annotated bp)
    labels = [(*max(active, key=lambda b: b[2])[:2], 'active HOR',
               max(b[2] for b in active))]
    for cat in HSAT_CATS:
        labels += [(s, e, cat, bp) for s, e, bp in blocks_of(censat, cat, merge_bp)
                   if bp >= args.label_min_mb * 1e6 and e > ws and s < we]

    def clip(rows):
        return [(max(s, ws), min(e, we), v) for s, e, v in rows
                if e > ws and s < we]
    strand_bed = os.path.join(args.strand_dir,
                              f'{sid}_hprc_r2_v1.SatelliteStrand.bed')
    return dict(
        sid=sid, contig=contig, ws=ws, we=we, labels=sorted(labels),
        hsat3=tuple(main_hsat3[:2]),
        censat=clip((s, e, c) for s, e, c in censat if c not in SKIP_CATS),
        strand=clip((int(p[1]), int(p[2]), p[5].strip())
                    for p in read_bed(strand_bed, contig) if len(p) >= 6))


# ---------------------------------------------------------------------------
# Self-identity of the main HSat3 array (ModDotPlot)
# ---------------------------------------------------------------------------

def read_bedpe(path, win):
    """ModDotPlot .bedpe -> {(i, j): identity} with i <= j window indices
    (its coordinates start at 1)."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            p = line.split('\t')
            i, j = (int(p[1]) - 1) // win, (int(p[4]) - 1) // win
            out[min(i, j), max(i, j)] = float(p[6])
    return out


def self_identity(d, fasta, args):
    """
    Run ModDotPlot on the main HSat3 array twice, with canonical k-mers
    (identity of every pair) and with --forward (pairs that match in the
    same orientation). Cached in <out>_<sid>_moddotplot.tsv; rebuilt if the
    region, window or identity cutoff change, or with --recompute.
    Returns (n_windows, window_bp, {(i, j): (strand, identity %)}).
    """
    start, end = d['hsat3']
    win = int(args.window_kb * 1e3)
    n = -(-(end - start) // win)             # ModDotPlot keeps the last,
    key = (f'# {d["contig"]}\t{start}\t{end}\t{win}\t'   # partial window
           f'id {args.mdp_id}')
    cache = f'{os.path.splitext(args.out)[0]}_{d["sid"]}_moddotplot.tsv'

    if not args.recompute and os.path.exists(cache):
        with open(cache) as f:
            if f.readline().rstrip('\n') == key:
                hits = {}
                for line in f:
                    i, j, strand, ident = line.split()
                    hits[int(i), int(j)] = (strand, float(ident))
                print(f'{d["sid"]}: read {len(hits)} window pairs from {cache}')
                return n, win, hits

    print(f'{d["sid"]}: ModDotPlot on {n} x {win // 1000} kb windows of '
          f'{d["contig"]}:{start}-{end}')
    name = f'{d["sid"]}_HSat3'
    with tempfile.TemporaryDirectory() as tmp:
        fa = os.path.join(tmp, f'{name}.fa')
        seq = subprocess.run(['samtools', 'faidx', fasta,
                              f'{d["contig"]}:{start + 1}-{end}'],
                             check=True, capture_output=True, text=True).stdout
        with open(fa, 'w') as f:
            f.write(f'>{name}\n' + seq.split('\n', 1)[1])
        runs = {}
        for mode, extra in (('canonical', []), ('forward', ['--forward'])):
            subprocess.run(['moddotplot', 'static', '-f', fa, '-w', str(win),
                            '-id', str(args.mdp_id), '--no-plot',
                            '-o', os.path.join(tmp, mode)] + extra,
                           check=True, capture_output=True, text=True)
            bedpe, = glob.glob(os.path.join(tmp, mode, '**', '*.bedpe'),
                               recursive=True)
            runs[mode] = read_bedpe(bedpe, win)

    hits = {pair: ('+' if pair in runs['forward'] else '-', ident)
            for pair, ident in runs['canonical'].items() if pair[0] != pair[1]}
    with open(cache, 'w') as f:
        f.write(key + '\n')
        for (i, j), (strand, ident) in sorted(hits.items()):
            f.write(f'{i}\t{j}\t{strand}\t{ident:.2f}\n')
    print(f'{d["sid"]}: {len(hits)} of {n * (n - 1) // 2} window pairs above '
          f'{args.mdp_id}% identity; cached in {cache}')
    return n, win, hits


def triangle_rgba(n, hits, id_min):
    """n x n RGBA image (rows j, columns i) for the lower half (j >= i):
    blue same orientation, purple inverted, paler at lower identity; white
    where a pair did not align. The other half is transparent."""
    img = np.zeros((n, n, 4))
    img[np.tril_indices(n)] = (1, 1, 1, 1)
    for (i, j), (strand, ident) in hits.items():
        t = 0.15 + 0.85 * np.clip((ident - id_min) / (100 - id_min), 0, 1)
        base = np.array(TRI_COLORS[strand])
        img[j, i, :3] = 1 - t * (1 - base)
    for i in range(n):                       # each window vs itself
        img[i, i, :3] = TRI_COLORS['+']
    return img


# ---------------------------------------------------------------------------
# Placing the size labels (text measured on the figure before its height
# is final)
# ---------------------------------------------------------------------------

def measure_in(fig, artist):
    """Width and height of an artist in inches; removes it afterwards."""
    bb = artist.get_window_extent(fig.canvas.get_renderer())
    artist.remove()
    return bb.width / fig.dpi, bb.height / fig.dpi


def pack_labels(items, track_x0, track_x1, gap_in):
    """
    items: [(x0, x1, text, width)] in inches for one haplotype. Each label is
    centred on its array (kept inside the track); if it would overlap the
    label to its left it is nudged right by up to its own width, otherwise
    it goes to a new row. Returns [(x0, x1, text, centre_x, row)], n_rows.
    """
    ends, out = [], []
    for x0, x1, text, w in sorted(items, key=lambda i: i[0] + i[1]):
        tx = max(track_x0, min((x0 + x1 - w) / 2, track_x1 - w))
        row = next((r for r, end in enumerate(ends)
                    if max(tx, end + gap_in) - tx <= w
                    and max(tx, end + gap_in) + w <= track_x1), None)
        if row is None:
            row = len(ends)
            ends.append(0)
        tx = max(tx, ends[row] + gap_in) if ends[row] else tx
        ends[row] = tx + w
        out.append((x0, x1, text, tx + w / 2, row))
    return out, len(ends)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--censat_dir', required=True)
    ap.add_argument('--strand_dir', required=True)
    ap.add_argument('--out', default='chr9_hsat3_hg01969.pdf')
    ap.add_argument('--merge_kb', type=float, default=50,
                    help='merge intervals of one category closer than this '
                         '(kb) into one array')
    ap.add_argument('--label_min_mb', type=float, default=2.0,
                    help='label HSat arrays at least this large (Mb)')
    ap.add_argument('--no_legend', action='store_true',
                    help='accepted for older commands; there is no legend')
    ap.add_argument('--width_in', type=float, default=7.2)
    ap.add_argument('--height_in', type=float,
                    help='track heights are scaled to fit this height')
    ap.add_argument('--font_size', type=float, default=10)
    # ModDotPlot triangles (drawn only when --fasta is given)
    ap.add_argument('--fasta', nargs=2, metavar=('PAT_FA', 'MAT_FA'),
                    help='indexed assembly FASTAs (samtools faidx); draws a '
                         'ModDotPlot triangle under each HSat3 array')
    ap.add_argument('--window_kb', type=float, default=20)
    ap.add_argument('--mdp_id', type=float, default=86.0,
                    help='ModDotPlot -id: pairs below this identity (%%) '
                         'are left white (ModDotPlot default 86)')
    ap.add_argument('--id_min', type=float, default=86,
                    help='identity (%%) drawn palest; 100%% is full color')
    ap.add_argument('--recompute', action='store_true',
                    help='ignore cached ModDotPlot results')
    args = ap.parse_args()

    # --- data: pat on top, mat below ---
    pat, mat = (load_haplotype(sid, contig, args)
                for sid, contig in HAPLOTYPES)
    for d in (pat, mat):
        print(f'{d["sid"]}: {d["ws"] / 1e6:.2f}-{d["we"] / 1e6:.2f} Mb; '
              + '; '.join(f'{n} {bp / 1e6:.2f} Mb' for *_, n, bp in d['labels']))
    for d, fa in zip((pat, mat), args.fasta or ()):
        d['n_win'], d['win'], d['hits'] = self_identity(d, fa, args)
        ids = [v for _, v in d['hits'].values()]
        if ids:
            print(f'{d["sid"]}: identity 5/50/95th percentile '
                  + '/'.join(f'{q:.1f}' for q in np.percentile(ids, [5, 50, 95]))
                  + f'; inverted pairs {sum(s == "-" for s, _ in d["hits"].values()) / len(ids):.0%}')

    # --- sizes (inches unless noted), all following the font size ---
    fs = args.font_size
    k = fs / 10
    lab_fs = fs * 0.75                       # array size labels (pt)
    LEFT, RIGHT = 0.55 * k, 0.08             # track labels on the left
    track_w = args.width_in - LEFT - RIGHT
    bp_per_in = max(d['we'] - d['ws'] for d in (pat, mat)) / track_w
    row_h = lab_fs * 2.4 / 72                # one row of two-line labels
    brk = lab_fs * 0.6 / 72                  # bracket strip above the bars
    TRACK_GAP = fs * 0.3 / 72                # between cenSat and strand
    HAP_GAP = fs * 0.2 / 72                  # pat labels to mat triangle
    H_NAME = fs * 1.4 / 72
    H_CENSAT, H_STRAND = 0.20, 0.10
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': FONTS,
                         'font.weight': 'bold', 'font.size': fs})

    # figure created now so text can be measured; its height is set below
    fig = plt.figure(figsize=(args.width_in, 1))

    def to_x(bp, d):
        return LEFT + (bp - d['ws']) / bp_per_in

    for d in (pat, mat):
        items = []
        for s, e, name, bp in d['labels']:
            text = (name if name == 'active HOR'
                    else f'{name}\n{bp / 1e6:.2f} Mb')
            w = measure_in(fig, fig.text(0, 0, text, fontsize=lab_fs,
                                         fontweight='bold'))[0]
            items.append((to_x(s, d), to_x(e, d), text, w))
        d['packed'], d['n_rows'] = pack_labels(items, LEFT, to_x(d['we'], d),
                                                lab_fs * 0.8 / 72)

    TOP = BOT = 0.02
    for d in (pat, mat):
        d['band'] = brk + d['n_rows'] * row_h  # brackets + label rows below
        # triangle above the strand track: 45 degrees, so half as tall as wide
        d['tri_h'] = (d['n_win'] * d['win'] / bp_per_in / 2
                      if 'hits' in d else 0)
        # the name sits just above the strand track, left of the triangle
        d['top'] = max(d['tri_h'], H_NAME)
        name_w = measure_in(fig, fig.text(0, 0, d['sid'], fontsize=fs * 0.9,
                                          fontweight='bold'))[0]
        if d['tri_h'] and name_w > to_x(d['hsat3'][0], d):
            print(f'WARNING: {d["sid"]} label runs into its triangle')

    def place(h_c, h_s):
        """Triangle-base heights of pat and mat, measured from the bottom of
        the pat labels, and the figure height. The mat block is raised until
        its triangle, where it sits under the pat tracks (left of the pat
        track end), or its name, is HAP_GAP below the pat labels; the rest of
        the mat triangle rises beside the pat block."""
        def stack(d):                        # block bottom -> triangle base
            return d['band'] + h_c + h_s + 2 * TRACK_GAP
        base_p = stack(pat)
        overlap = to_x(pat['we'], pat) - to_x(mat['hsat3'][0], mat)
        rise = max(H_NAME, min(max(overlap, 0), mat['tri_h']))
        base_m = -HAP_GAP - rise
        top = max(base_p + pat['top'], base_m + mat['top'])
        bottom = base_m - stack(mat)
        return base_p - bottom, base_m - bottom, top - bottom + TOP + BOT

    if args.height_in:            # scale the tracks to fill --height_in
        lo, hi = 0.01, 20.0
        for _ in range(50):
            sc = (lo + hi) / 2
            lo, hi = ((sc, hi) if place(H_CENSAT * sc, H_STRAND * sc)[2]
                      < args.height_in else (lo, sc))
        H_CENSAT, H_STRAND = H_CENSAT * lo, H_STRAND * lo
    pat['base'], mat['base'], fig_h = place(H_CENSAT, H_STRAND)
    pat['base'] += BOT
    mat['base'] += BOT
    fig.set_size_inches(args.width_in, fig_h)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, args.width_in)
    ax.set_ylim(0, fig_h)
    ax.axis('off')

    # --- tracks and labels ---
    def bars(recs, d, y, h, colors, rasterize=False):
        """All intervals of a track in one collection (keeps the PDF light)."""
        if recs:
            ax.broken_barh([(to_x(s, d), max((e - s) / bp_per_in, 0.002))
                            for s, e, _ in recs], (y, h),
                           facecolors=[colors.get(v, DEFAULT_COLOR)
                                       for *_, v in recs],
                           edgecolor='none', linewidth=0, zorder=2,
                           rasterized=rasterize)

    def tracks(d, y_c, y_s):
        """cenSat and strand tracks for one haplotype, framed and labeled."""
        w = (d['we'] - d['ws']) / bp_per_in
        bars(d['censat'], d, y_c, H_CENSAT, CENSAT_COLORS)
        bars(d['strand'], d, y_s, H_STRAND, STRAND_COLORS, rasterize=True)
        for lbl, y, h in (('cenSat', y_c, H_CENSAT), ('strand', y_s, H_STRAND)):
            ax.add_patch(mpatches.Rectangle((LEFT, y), w, h,
                                            facecolor=NONSAT_COLOR,
                                            edgecolor='none', zorder=1))
            ax.add_patch(mpatches.Rectangle((LEFT, y), w, h, facecolor='none',
                                            edgecolor='black',
                                            linewidth=0.6 * k, zorder=4))
            # side labels shrink with very thin tracks so they don't collide
            ax.text(0, y + h / 2, lbl, ha='left', va='center',
                    fontsize=min(fs * 0.75, max(h * 72 * 1.2, 5)),
                    fontweight='bold')

    def size_labels(d, y_edge):
        """Brackets just below the cenSat bottom edge (y_edge), label rows
        below them. Labels hang from the row's top, so one-line labels
        (active HOR) line up with the top line of two-line ones."""
        y_line, tick = y_edge - brk * 0.5, brk * 0.3
        for x0, x1, text, cx, row in d['packed']:
            ax.plot([x0, x0, x1, x1],
                    [y_line + tick, y_line, y_line, y_line + tick],
                    color='black', lw=0.6 * k, solid_capstyle='butt',
                    solid_joinstyle='miter')
            ax.text(cx, y_edge - brk - row * row_h, text,
                    ha='center', va='top', fontsize=lab_fs,
                    fontweight='bold', linespacing=1.0)

    def triangle(d, y_base):
        """Self-identity matrix rotated 45 degrees, pointing up from y_base
        and lined up with the HSat3 array below it. The image is drawn in
        (window i, window j) inches and mapped by x = x0 + (i + j)/2,
        y = y_base + (j - i)/2."""
        w = d['n_win'] * d['win'] / bp_per_in
        x0 = to_x(d['hsat3'][0], d)
        im = ax.imshow(triangle_rgba(d['n_win'], d['hits'], args.id_min),
                       origin='lower', extent=(0, w, 0, w),
                       interpolation='antialiased', aspect='auto')
        im.set_transform(Affine2D(np.array([[0.5, 0.5, x0],
                                            [-0.5, 0.5, y_base],
                                            [0, 0, 1]])) + ax.transData)

    def draw_name(d, y):
        """Haplotype name, left-aligned with the track labels."""
        ax.text(0, y, d['sid'], ha='left', va='bottom', fontsize=fs * 0.9,
                fontweight='bold')

    for d in (pat, mat):          # triangle + name, strand, cenSat, labels
        draw_name(d, d['base'])
        if 'hits' in d:
            triangle(d, d['base'])
        y_s = d['base'] - TRACK_GAP - H_STRAND
        y_c = y_s - TRACK_GAP - H_CENSAT
        tracks(d, y_c, y_s)
        size_labels(d, y_c)

    ax.set_xlim(0, args.width_in)            # imshow resets the limits
    ax.set_ylim(0, fig_h)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # dpi sets the resolution of the rasterized strand track
    plt.savefig(args.out, bbox_inches='tight', pad_inches=0.03, dpi=600)
    plt.close()
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()