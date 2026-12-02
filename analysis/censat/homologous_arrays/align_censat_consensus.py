#!/usr/bin/env python3
"""
align_censat_consensus.py

Builds a multi-sample graph-based alignment of centromeric satellite
annotations across HPRC haplotypes using a progressive alignment strategy.

Strategy:
  1. Start with CHM13 arrays as initial graph nodes
  2. For each HPRC haplotype, align to the current graph anchored at active_hor
  3. Matched arrays extend existing nodes; unmatched arrays create new nodes
     or extend existing novel nodes if within distance tolerance
  4. Prune nodes below min_support at the end
  5. Output long-format TSV (node x sample) and node summary TSV

Usage:
    python3 align_censat_consensus.py \
        --censat_dir /path/to/HPRC/censats \
        --chm13_bed /path/to/chm13v2.0.cenSatv2.1.bed \
        --alias_dir /path/to/chrom_alias \
        --outdir alignment_out/ \
        [--chroms chr1 chr2 ...] \
        [--min_size 10000] \
        [--min_support_frac 0.10]
"""

import os
import re
import glob
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SKIP_CATS = {'ct', 'GAP', 'gap'}
CHROMS = [f'chr{i}' for i in range(1, 23)] + ['chrX']

# distance tolerance for matching novel nodes (bp)
NOVEL_DIST_TOL = 500_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_chrom(name):
    m = re.match(r'^(chr(?:[1-9]|1\d|2[0-2]|X|Y))(?:_|$)', name)
    return m.group(1) if m else None


def is_t2t_contig(contig):
    base = contig.split('#')[-1] if '#' in contig else contig
    return base.startswith('CM')


def simplify_category(name):
    base = re.sub(r'\(.*', '', name).strip()
    norm = {
        'active_hor': 'active_hor', 'hor': 'hor', 'dhor': 'dhor',
        'mon': 'mon', 'censat': 'cenSat', 'bsat': 'bSat', 'gsat': 'gSat',
        'hsat1a': 'HSat1A', 'hsat1b': 'HSat1B', 'hsat2': 'HSat2',
        'hsat3': 'HSat3', 'rdna': 'rDNA', 'ct': 'ct', 'gap': 'GAP',
    }
    return norm.get(base.lower(), base)


def load_alias(alias_path):
    alias = {}
    if not alias_path or not os.path.exists(alias_path):
        return alias
    with open(alias_path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 2 and is_t2t_contig(parts[0]):
                chrom = normalize_chrom(parts[1])
                if chrom:
                    alias[parts[0]] = chrom
    return alias


def find_alias_file(alias_dir, sample_id):
    hits = glob.glob(os.path.join(alias_dir, f'{sample_id}*.chromAlias.txt'))
    return hits[0] if hits else None


# ---------------------------------------------------------------------------
# Loading and merging arrays
# ---------------------------------------------------------------------------

def load_arrays(bed_path, alias=None, min_size=10_000,
                chrom_filter=None, t2t_only=True):
    arrays = []
    if not bed_path or not os.path.exists(bed_path):
        return arrays
    with open(bed_path) as f:
        for line in f:
            if line.startswith('track') or line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 4:
                continue
            contig = parts[0]
            if t2t_only and not is_t2t_contig(contig):
                continue
            cat = simplify_category(parts[3])
            if cat in SKIP_CATS:
                continue
            start = int(parts[1])
            end = int(parts[2])
            size = end - start
            if cat != 'active_hor' and size < min_size:
                continue
            strand = parts[5] if len(parts) > 5 else '+'
            if alias is not None:
                chrom = alias.get(contig)
            else:
                chrom = normalize_chrom(contig) or contig
            if chrom is None:
                continue
            if chrom_filter and chrom != chrom_filter:
                continue
            arrays.append({
                'contig': contig, 'chrom': chrom,
                'start': start, 'end': end, 'size': size,
                'cat': cat, 'strand': strand,
            })
    return arrays


def merge_same_cat_adjacent(arrays, gap_tol=50_000):
    """
    Merge adjacent same-category intervals on the same contig within gap_tol.
    active_hor is always fully merged regardless of gap.
    """
    if not arrays:
        return arrays

    by_contig = defaultdict(list)
    for a in arrays:
        by_contig[a['contig']].append(a)

    merged = []
    for contig, recs in by_contig.items():
        recs.sort(key=lambda r: r['start'])
        current = dict(recs[0])
        for r in recs[1:]:
            gap = r['start'] - current['end']
            same_cat = r['cat'] == current['cat']
            # merge if same category and within gap tolerance
            # always merge active_hor
            if same_cat and (gap <= gap_tol or current['cat'] == 'active_hor'):
                current['end'] = max(current['end'], r['end'])
                current['size'] = current['end'] - current['start']
            else:
                merged.append(current)
                current = dict(r)
        merged.append(current)
    return merged


MIN_ACTIVE_HOR_BP = 100_000  # smaller fragments reclassified as hor


def reclassify_small_active_hor(arrays):
    """
    Reclassify active_hor intervals smaller than MIN_ACTIVE_HOR_BP as hor.
    This prevents small flanking fragments from being used as anchors.
    """
    result = []
    for a in arrays:
        if a['cat'] == 'active_hor' and a['size'] < MIN_ACTIVE_HOR_BP:
            a = dict(a)
            a['cat'] = 'hor'
        result.append(a)
    return result


def get_active_hor(arrays):
    """Return the single largest active_hor for the primary contig."""
    hors = [a for a in arrays if a['cat'] == 'active_hor']
    if not hors:
        return None
    # pick contig with largest single active_hor interval
    by_contig = defaultdict(list)
    for h in hors:
        by_contig[h['contig']].append(h)
    best_contig = max(by_contig,
                      key=lambda c: max(h['size'] for h in by_contig[c]))
    recs = by_contig[best_contig]
    # return the largest single interval on that contig
    best = max(recs, key=lambda r: r['size'])
    return best


def compute_edge_distance(array, hor_start, hor_end):
    """
    Signed distance from active_hor edge to array near edge.
    Positive = distal, negative = proximal, 0 = overlapping/active.
    """
    if array['cat'] == 'active_hor':
        return 0
    if array['start'] >= hor_end:
        return array['start'] - hor_end   # distal
    elif array['end'] <= hor_start:
        return array['end'] - hor_start   # proximal (negative)
    return 0


def filter_primary_contig(arrays, primary_contig):
    """Keep only arrays on the primary contig."""
    return [a for a in arrays if a['contig'] == primary_contig]


# ---------------------------------------------------------------------------
# Dot-matrix alignment (same logic, operates on merged arrays)
# ---------------------------------------------------------------------------

def align_arrays(ref_arrays, qry_arrays):
    """
    Rank-order alignment anchored at active_hor.

    Both ref and query arrays must be pre-sorted by edge_dist
    (proximal-to-distal). Matching is done by rank within each
    (side, category) group:
      - proximal arrays: matched from active_hor outward (rank 0 = closest)
      - distal arrays: matched from active_hor outward (rank 0 = closest)

    This ensures the Nth proximal HSat3 in ref matches the Nth proximal
    HSat3 in query, regardless of exact genomic distance.

    Returns matches list of (ref_idx, qry_idx, 'forward'),
    unmatched_ref indices, unmatched_qry indices, 'forward'.
    """
    if not ref_arrays or not qry_arrays:
        return [], list(range(len(ref_arrays))), \
               list(range(len(qry_arrays))), 'forward'

    def group_by_side_cat(arrays):
        """
        Group arrays into (side, cat) buckets sorted by distance from
        active_hor (closest first within each bucket).
        Returns dict: (side, cat) -> [(original_idx, array)]
        """
        from collections import defaultdict
        buckets = defaultdict(list)
        for i, a in enumerate(arrays):
            ed = a.get('edge_dist', 0) or 0
            if a['cat'] == 'active_hor':
                side = 'active'
            elif ed >= 0:
                side = 'distal'
            else:
                side = 'proximal'
            buckets[(side, a['cat'])].append((i, a, abs(ed)))
        # sort each bucket by distance from active_hor (closest first)
        for key in buckets:
            buckets[key].sort(key=lambda x: x[2])
        return buckets

    ref_buckets = group_by_side_cat(ref_arrays)
    qry_buckets = group_by_side_cat(qry_arrays)

    matched_r, matched_q = set(), set()
    matches = []

    # match by rank within each (side, cat) bucket
    for key in ref_buckets:
        if key not in qry_buckets:
            continue
        ref_grp = ref_buckets[key]
        qry_grp = qry_buckets[key]
        for rank, ((ri, ra, _), (qi, qa, _)) in enumerate(
                zip(ref_grp, qry_grp)):
            if ri not in matched_r and qi not in matched_q:
                matches.append((ri, qi, 'forward'))
                matched_r.add(ri)
                matched_q.add(qi)

    unmatched_r = [i for i in range(len(ref_arrays)) if i not in matched_r]
    unmatched_q = [j for j in range(len(qry_arrays)) if j not in matched_q]
    return matches, unmatched_r, unmatched_q, 'forward'


# ---------------------------------------------------------------------------
# Graph node structure
# ---------------------------------------------------------------------------

class Node:
    __slots__ = ['node_id', 'source', 'cat', 'edge_dist', 'side',
                 'chm13_start', 'chm13_end', 'records']

    def __init__(self, node_id, source, cat, edge_dist,
                 chm13_start=None, chm13_end=None):
        self.node_id = node_id
        self.source = source       # 'chm13' or 'novel'
        self.cat = cat
        self.edge_dist = edge_dist
        self.side = ('active' if cat == 'active_hor' else
                     'distal' if edge_dist >= 0 else 'proximal')
        self.chm13_start = chm13_start
        self.chm13_end = chm13_end
        self.records = {}          # sample -> array dict

    def n_present(self):
        return len(self.records)

    def presence_frac(self, n_total):
        return self.n_present() / n_total if n_total else 0

    def size_stats(self):
        sizes = [r['size'] for r in self.records.values()]
        if not sizes:
            return None, None, None, None, None
        mean = float(np.mean(sizes))
        std  = float(np.std(sizes))
        cv   = std / mean if mean > 0 else 0.0
        return mean, std, cv, min(sizes), max(sizes)


# ---------------------------------------------------------------------------
# Progressive alignment
# ---------------------------------------------------------------------------

def find_matching_novel_node(novel_nodes, cat, edge_dist, tol=NOVEL_DIST_TOL):
    """Find an existing novel node matching category and edge distance."""
    best = None
    best_dist = tol + 1
    for node in novel_nodes:
        if node.cat != cat:
            continue
        d = abs(node.edge_dist - edge_dist)
        if d <= tol and d < best_dist:
            best_dist = d
            best = node
    return best


def process_chromosome(chrom, chm13_arrays, sample_beds, alias_dir,
                        min_size, min_support_frac, outdir):
    print(f'\n--- {chrom} ---')

    # --- build CHM13 graph ---
    chm13_chrom = [a for a in chm13_arrays if a['chrom'] == chrom]
    chm13_chrom = merge_same_cat_adjacent(chm13_chrom)
    chm13_chrom = reclassify_small_active_hor(chm13_chrom)
    hor_chm13 = get_active_hor(chm13_chrom)
    if not hor_chm13:
        print(f'  {chrom}: no active_hor in CHM13, skipping')
        return

    chm13_primary = filter_primary_contig(chm13_chrom, hor_chm13['contig'])
    chm13_primary.sort(key=lambda a: a['start'])

    # create initial nodes from CHM13
    nodes = []
    for i, arr in enumerate(chm13_primary):
        edge_dist = compute_edge_distance(
            arr, hor_chm13['start'], hor_chm13['end'])
        node = Node(
            node_id=f'{chrom}_n{i:04d}',
            source='chm13',
            cat=arr['cat'],
            edge_dist=edge_dist,
            chm13_start=arr['start'],
            chm13_end=arr['end'],
        )
        node.records['CHM13'] = {
            'contig': arr['contig'],
            'start': arr['start'],
            'end': arr['end'],
            'size': arr['size'],
            'cat': arr['cat'],
            'orientation': 'forward',
            'edge_dist': edge_dist,
        }
        nodes.append(node)

    chm13_node_list = list(nodes)  # fixed reference list for alignment
    novel_nodes = []               # accumulates novel nodes progressively
    n_samples = 0

    # --- progressively add each HPRC haplotype ---
    for sample_id, censat_bed in sorted(sample_beds.items()):
        alias_path = find_alias_file(alias_dir, sample_id)
        if not alias_path:
            continue
        alias = load_alias(alias_path)
        hap_arrays = load_arrays(censat_bed, alias=alias,
                                 min_size=min_size,
                                 chrom_filter=chrom,
                                 t2t_only=True)
        hap_arrays = merge_same_cat_adjacent(hap_arrays)
        hap_arrays = reclassify_small_active_hor(hap_arrays)
        hor_hap = get_active_hor(hap_arrays)
        if not hor_hap:
            continue
        hap_primary = filter_primary_contig(hap_arrays, hor_hap['contig'])
        hap_primary.sort(key=lambda a: a['start'])

        n_samples += 1

        # --- force-match the largest active_hor to the CHM13 anchor ---
        # find CHM13 active_hor node (should be exactly one after reclassify)
        chm13_hor_nodes = [n for n in chm13_node_list
                           if n.cat == 'active_hor']
        chm13_hor_node = max(chm13_hor_nodes,
                             key=lambda n: (n.chm13_end or 0) -
                                           (n.chm13_start or 0)) \
                         if chm13_hor_nodes else None

        # find largest active_hor in this haplotype
        hap_hor_arrays = [a for a in hap_primary
                          if a['cat'] == 'active_hor']
        hap_hor_array = max(hap_hor_arrays, key=lambda a: a['size']) \
                        if hap_hor_arrays else None

        # pre-assign the forced match; remove both from dot-matrix input
        forced_matches = {}   # ref_idx -> qry_idx
        hap_primary_filtered = list(hap_primary)

        if chm13_hor_node and hap_hor_array:
            hor_ref_idx = chm13_node_list.index(chm13_hor_node)
            hor_qry_idx = hap_primary.index(hap_hor_array)
            forced_matches[hor_ref_idx] = hor_qry_idx
            # record this match directly
            edge_dist = compute_edge_distance(
                hap_hor_array, hor_hap['start'], hor_hap['end'])
            chm13_hor_node.records[sample_id] = {
                'contig': hap_hor_array['contig'],
                'start': hap_hor_array['start'],
                'end': hap_hor_array['end'],
                'size': hap_hor_array['size'],
                'cat': hap_hor_array['cat'],
                'orientation': 'forward',
                'edge_dist': edge_dist,
            }
            # remove from arrays passed to dot-matrix
            hap_primary_filtered = [a for a in hap_primary
                                     if a is not hap_hor_array]

        # build reference list excluding already-matched CHM13 nodes
        ref_proxy = []
        ref_node_map = []  # ref_proxy index -> node
        for i, node in enumerate(chm13_node_list):
            if i in forced_matches:
                continue
            ref_proxy.append({
                'cat': node.cat,
                'start': node.chm13_start or 0,
                'end': node.chm13_end or 0,
                'size': (node.chm13_end - node.chm13_start)
                        if node.chm13_start else 0,
                'contig': 'CHM13',
                'edge_dist': node.edge_dist,
            })
            ref_node_map.append(node)
        for node in novel_nodes:
            ref_proxy.append({
                'cat': node.cat,
                'start': 0, 'end': 0, 'size': 0,
                'contig': 'novel',
                'edge_dist': node.edge_dist,
            })
            ref_node_map.append(node)

        # add edge_dist to hap arrays for rank-order alignment
        for a in hap_primary_filtered:
            a['edge_dist'] = compute_edge_distance(
                a, hor_hap['start'], hor_hap['end'])

        ref_node_map_s = ref_node_map
        hap_filtered_sorted = hap_primary_filtered

        matches, _, unmatched_q, hap_orient = align_arrays(
            ref_proxy, hap_primary_filtered)

        # record matches
        for ref_i, qry_j, orient in matches:
            node = ref_node_map_s[ref_i]
            qa = hap_filtered_sorted[qry_j]
            edge_dist = compute_edge_distance(
                qa, hor_hap['start'], hor_hap['end'])
            node.records[sample_id] = {
                'contig': qa['contig'],
                'start': qa['start'],
                'end': qa['end'],
                'size': qa['size'],
                'cat': qa['cat'],
                'orientation': orient,
                'edge_dist': edge_dist,
            }

        # handle unmatched query arrays
        for qry_j in unmatched_q:
            qa = hap_filtered_sorted[qry_j]
            edge_dist = compute_edge_distance(
                qa, hor_hap['start'], hor_hap['end'])

            # check if matches an existing novel node
            existing = find_matching_novel_node(
                novel_nodes, qa['cat'], edge_dist)
            if existing:
                existing.records[sample_id] = {
                    'contig': qa['contig'],
                    'start': qa['start'],
                    'end': qa['end'],
                    'size': qa['size'],
                    'cat': qa['cat'],
                    'orientation': hap_orient,
                    'edge_dist': edge_dist,
                }
                # update node's edge_dist to running mean
                all_dists = [r['edge_dist']
                             for r in existing.records.values()]
                existing.edge_dist = float(np.mean(all_dists))
            else:
                # create new novel node
                new_node = Node(
                    node_id=f'{chrom}_novel_{len(novel_nodes):04d}',
                    source='novel',
                    cat=qa['cat'],
                    edge_dist=edge_dist,
                )
                new_node.records[sample_id] = {
                    'contig': qa['contig'],
                    'start': qa['start'],
                    'end': qa['end'],
                    'size': qa['size'],
                    'cat': qa['cat'],
                    'orientation': hap_orient,
                    'edge_dist': edge_dist,
                }
                novel_nodes.append(new_node)

    print(f'  {chrom}: {n_samples} samples, '
          f'{len(novel_nodes)} novel nodes before pruning')

    # --- prune novel nodes below min support ---
    min_support = max(2, int(n_samples * min_support_frac))
    novel_kept = [n for n in novel_nodes if n.n_present() >= min_support]
    novel_pruned = len(novel_nodes) - len(novel_kept)
    print(f'  {chrom}: {len(novel_kept)} novel nodes kept '
          f'(pruned {novel_pruned} below {min_support_frac:.0%} support)')

    all_nodes = chm13_node_list + novel_kept
    all_nodes.sort(key=lambda n: n.edge_dist)

    # re-index
    for idx, node in enumerate(all_nodes):
        node.node_id = f'{chrom}_pos{idx:04d}'

    all_samples = sorted(sample_beds.keys())

    # --- compute edges (observed transitions per sample) ---
    # for each sample, sort present nodes by edge_dist, record consecutive pairs
    edge_counts = defaultdict(set)  # (node_from_id, node_to_id) -> set of samples

    for sample in ['CHM13'] + all_samples:
        # get nodes this sample is present in, sorted by edge_dist
        sample_nodes = sorted(
            [n for n in all_nodes if sample in n.records],
            key=lambda n: n.edge_dist
        )
        for i in range(len(sample_nodes) - 1):
            from_id = sample_nodes[i].node_id
            to_id   = sample_nodes[i + 1].node_id
            edge_counts[(from_id, to_id)].add(sample)

    # write edge TSV
    edge_rows = []
    for (from_id, to_id), samples in edge_counts.items():
        edge_rows.append({
            'chrom': chrom,
            'node_from': from_id,
            'node_to': to_id,
            'n_samples': len(samples),
            'samples': ','.join(sorted(samples)),
        })
    edge_df = pd.DataFrame(edge_rows)
    edge_path = os.path.join(outdir, f'{chrom}_edges.tsv')
    edge_df.to_csv(edge_path, sep='\t', index=False)

    # --- write long-format alignment TSV ---
    aln_rows = []
    for node in all_nodes:
        for sample in ['CHM13'] + all_samples:
            if sample in node.records:
                rec = node.records[sample]
                aln_rows.append({
                    'chrom': chrom,
                    'node_id': node.node_id,
                    'source': node.source,
                    'dominant_cat': node.cat,
                    'side': node.side,
                    'chm13_start': node.chm13_start,
                    'chm13_end': node.chm13_end,
                    'node_edge_dist_bp': int(node.edge_dist),
                    'sample': sample,
                    'contig': rec['contig'],
                    'start': rec['start'],
                    'end': rec['end'],
                    'size_bp': rec['size'],
                    'array_cat': rec['cat'],
                    'orientation': rec['orientation'],
                    'sample_edge_dist_bp': int(rec['edge_dist']),
                })
            else:
                aln_rows.append({
                    'chrom': chrom,
                    'node_id': node.node_id,
                    'source': node.source,
                    'dominant_cat': node.cat,
                    'side': node.side,
                    'chm13_start': node.chm13_start,
                    'chm13_end': node.chm13_end,
                    'node_edge_dist_bp': int(node.edge_dist),
                    'sample': sample,
                    'contig': None, 'start': None, 'end': None,
                    'size_bp': None, 'array_cat': None,
                    'orientation': None, 'sample_edge_dist_bp': None,
                })

    aln_df = pd.DataFrame(aln_rows)
    aln_path = os.path.join(outdir, f'{chrom}_alignment.tsv')
    aln_df.to_csv(aln_path, sep='\t', index=False)

    # --- write summary TSV ---
    sum_rows = []
    for node in all_nodes:
        mean_s, std_s, cv_s, min_s, max_s = node.size_stats()
        n_present = node.n_present() - (1 if 'CHM13' in node.records else 0)
        pf = n_present / n_samples if n_samples else 0
        sum_rows.append({
            'chrom': chrom,
            'node_id': node.node_id,
            'source': node.source,
            'dominant_cat': node.cat,
            'side': node.side,
            'chm13_start': node.chm13_start,
            'chm13_end': node.chm13_end,
            'node_edge_dist_bp': int(node.edge_dist),
            'n_haplotypes': n_samples,
            'n_present': n_present,
            'presence_frac': round(pf, 4),
            'mean_size_bp': round(mean_s, 1) if mean_s is not None else None,
            'std_size_bp': round(std_s, 1) if std_s is not None else None,
            'size_cv': round(cv_s, 4) if cv_s is not None else None,
            'min_size_bp': min_s,
            'max_size_bp': max_s,
        })

    sum_df = pd.DataFrame(sum_rows)
    sum_path = os.path.join(outdir, f'{chrom}_summary.tsv')
    sum_df.to_csv(sum_path, sep='\t', index=False)

    print(f'  {chrom}: {len(all_nodes)} total nodes '
          f'({len(chm13_node_list)} CHM13, {len(novel_kept)} novel), '
          f'{len(edge_rows)} edges')
    print(f'  {chrom}: wrote {aln_path}, {sum_path}, {edge_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--censat_dir', required=True)
    parser.add_argument('--chm13_bed', required=True)
    parser.add_argument('--alias_dir', required=True)
    parser.add_argument('--outdir', default='alignment_out')
    parser.add_argument('--chroms', nargs='*', default=None)
    parser.add_argument('--min_size', type=int, default=10_000)
    parser.add_argument('--min_support_frac', type=float, default=0.10,
                        help='Min fraction of samples for novel nodes '
                             '(default 0.10)')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print('Loading CHM13 arrays...')
    chm13_arrays = load_arrays(args.chm13_bed, alias=None,
                               min_size=args.min_size, t2t_only=False)
    for a in chm13_arrays:
        chrom = normalize_chrom(a['contig'])
        if chrom:
            a['chrom'] = chrom
    chm13_arrays = [a for a in chm13_arrays if a.get('chrom')]
    print(f'  {len(chm13_arrays)} CHM13 arrays loaded')

    bed_files = glob.glob(os.path.join(args.censat_dir, '*.cenSat.bed'))
    sample_beds = {}
    for bf in sorted(bed_files):
        m = re.match(r'^([A-Z0-9NA]+_(hap[12]|mat|pat))',
                     os.path.basename(bf))
        if m:
            sample_beds[m.group(1)] = bf
    print(f'Found {len(sample_beds)} HPRC samples')

    chroms = args.chroms if args.chroms else CHROMS
    chm13_chroms = set(a['chrom'] for a in chm13_arrays)
    chroms = [c for c in chroms if c in chm13_chroms]

    for chrom in chroms:
        process_chromosome(
            chrom=chrom,
            chm13_arrays=chm13_arrays,
            sample_beds=sample_beds,
            alias_dir=args.alias_dir,
            min_size=args.min_size,
            min_support_frac=args.min_support_frac,
            outdir=args.outdir,
        )

    print('\nDone.')


if __name__ == '__main__':
    main()
