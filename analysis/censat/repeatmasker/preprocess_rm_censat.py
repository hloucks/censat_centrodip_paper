#!/usr/bin/env python3
"""
preprocess_rm_censat.py

For each RepeatMasker .out file, extract records overlapping cenSat intervals
on T2T (CM-prefixed) contigs and save as a compact TSV.

Output per sample: {outdir}/{sample}_rm_censat.tsv
Columns: sample, contig, rm_start, rm_end, rm_name, rm_class, divergence,
         strand, censat_cat, censat_start, censat_end, chrom

Usage:
    python3 preprocess_rm_censat.py \
        --rm_dir /path/to/RepeatMasker \
        --censat_dir /path/to/HPRC/censats \
        --alias_dir /path/to/chrom_alias \
        --outdir rm_censat_preproc/ \
        [--n_jobs 4]
"""

import os
import re
import glob
import argparse
from multiprocessing import Pool
from collections import defaultdict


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
        'hsat3': 'HSat3', 'rdna': 'rDNA',
    }
    result = norm.get(base.lower())
    return result  # None means skip


def load_alias(alias_path):
    alias = {}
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


def load_censat_intervals(censat_bed, alias):
    """Returns dict: contig -> sorted list of (start, end, cat, chrom)"""
    intervals = defaultdict(list)
    with open(censat_bed) as f:
        for line in f:
            if line.startswith('track') or line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 4:
                continue
            contig = parts[0]
            if contig not in alias:
                continue
            cat = simplify_category(parts[3])
            if cat is None:
                continue
            chrom = alias[contig]
            intervals[contig].append(
                (int(parts[1]), int(parts[2]), cat, chrom))
    # sort by start
    for contig in intervals:
        intervals[contig].sort()
    return intervals


def process_sample(args):
    sample_id, rm_out, censat_bed, alias_path, outdir = args
    out_path = os.path.join(outdir, f'{sample_id}_rm_censat.tsv')

    if os.path.exists(out_path):
        if os.path.getsize(out_path) > 0:
            print(f'  {sample_id}: already done, skipping')
            return
        else:
            os.remove(out_path)  # delete empty file and reprocess

    alias = load_alias(alias_path)
    intervals = load_censat_intervals(censat_bed, alias)

    if not intervals:
        print(f'  {sample_id}: no cenSat intervals, skipping')
        return

    print(f'  {sample_id}: processing...')
    n_records = 0

    with open(out_path, 'w') as out:
        out.write('\t'.join(['sample', 'contig', 'rm_start', 'rm_end',
                             'rm_name', 'rm_class', 'divergence', 'strand',
                             'censat_cat', 'censat_start', 'censat_end',
                             'chrom']) + '\n')

        with open(rm_out) as f:
            for i, line in enumerate(f):
                if i < 3:
                    continue
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 11:
                    continue
                try:
                    div    = float(parts[1])
                    contig = parts[4]
                    rstart = int(parts[5])
                    rend   = int(parts[6])
                    strand = '-' if parts[8] == 'C' else '+'
                    name   = parts[9]
                    clsfam = parts[10]
                    rmclass = clsfam.split('/')[0]
                except (ValueError, IndexError):
                    continue

                if contig not in intervals:
                    continue

                for cs, ce, cat, chrom in intervals[contig]:
                    if rend < cs:
                        break  # sorted, can stop early
                    if rstart > ce:
                        continue
                    out.write('\t'.join([
                        sample_id, contig,
                        str(rstart), str(rend),
                        name, rmclass, str(div), strand,
                        cat, str(cs), str(ce), chrom
                    ]) + '\n')
                    n_records += 1

    print(f'  {sample_id}: done ({n_records:,} records)')


def find_alias_file(alias_dir, sample_id):
    hits = glob.glob(os.path.join(alias_dir, f'{sample_id}*.chromAlias.txt'))
    return hits[0] if hits else None


def find_censat_bed(censat_dir, sample_id):
    for suffix in [f'{sample_id}_hprc_r2_v1.cenSat.bed',
                   f'{sample_id}_hprc_r2_v1.0.1.cenSat.bed']:
        path = os.path.join(censat_dir, suffix)
        if os.path.exists(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rm_dir', required=True)
    parser.add_argument('--censat_dir', required=True)
    parser.add_argument('--alias_dir', required=True)
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--n_jobs', type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    out_files = glob.glob(os.path.join(args.rm_dir, '*.RepeatMasker.out'))
    print(f'Found {len(out_files)} .out files')

    tasks = []
    for rm_out in sorted(out_files):
        m = re.match(r'^([A-Z0-9NA]+_(hap[12]|mat|pat))',
                     os.path.basename(rm_out))
        if not m:
            continue
        sample_id = m.group(1)
        censat_bed = find_censat_bed(args.censat_dir, sample_id)
        alias_path = find_alias_file(args.alias_dir, sample_id)
        if not censat_bed or not alias_path:
            print(f'  {sample_id}: missing cenSat bed or alias, skipping')
            continue
        tasks.append((sample_id, rm_out, censat_bed, alias_path, args.outdir))

    print(f'Processing {len(tasks)} samples with {args.n_jobs} workers...')
    with Pool(args.n_jobs) as pool:
        pool.map(process_sample, tasks)

    print('Done.')


if __name__ == '__main__':
    main()
