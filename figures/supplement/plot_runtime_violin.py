#!/usr/bin/env python3
"""
plot_runtime_violin.py

Violin + strip plot of per-step wall time across assemblies.
One violin per pipeline step, one point per assembly.
Uses realtime_mean_s from parse_toil_stats --steps output
(mean per-contig wall time = bottleneck contig time per step).

Two panels: standard workflow (with RM) and RMopt (pre-computed RM).

Usage:
    python3 plot_runtime_violin.py \
        --standard_steps  runtime_steps.tsv \
        --standard_summary runtime_summary.tsv \
        [--rmopt_steps    runtime_steps_rmopt.tsv] \
        [--rmopt_summary  runtime_summary_rmopt.tsv] \
        --out runtime_violin.pdf
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# Step groups and display order
STEP_GROUPS = {
    'RepeatMasker':   ['centromereAnnotation.RepeatMasker.maskContig.command',
                       'centromereAnnotation.RepeatMasker.finalizeFiles.command',
                       'centromereAnnotation.RepeatMasker.createArray.command',
                       'centromereAnnotation.RepeatMasker.outToBed.command',
                       'centromereAnnotation.RepeatMasker.split_fasta.command'],
    'alphaSat HMMER': ['centromereAnnotation.alphaSat_HMMER_workflow.alphaSat_HMMER.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.split_fasta.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.monomerScreen.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.monomerSubset.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.liftCoordinates.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.summarize_alpha.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.combine_hor_beds.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.combine_hor_sf_beds.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.combine_sf_beds.command',
                       'centromereAnnotation.alphaSat_HMMER_workflow.combine_strand_beds.command'],
    'HSat':           ['centromereAnnotation.identify_hSat2and3_wf.identify_hSat2and3.command'],
    'rDNA':           ['centromereAnnotation.annotateRDNA.annotateContig.command',
                       'centromereAnnotation.annotateRDNA.createArray.command',
                       'centromereAnnotation.annotateRDNA.finalizeFiles.command'],
    'CenSat merge':   ['centromereAnnotation.cenSatAnnotation.createAnnotations.command'],
}

GROUP_COLORS = {
    'RepeatMasker':      '#D94F4F',
    'alphaSat HMMER':    '#4878CF',
    'HSat':              '#E8A020',
    'rDNA':              '#3CB371',
    'CenSat merge':      '#9B59B6',
    'Overall\n(wall time)': '#555555',
}

EXCLUDE = {'chm13_testIntervals'}


def load_steps(steps_tsv):
    df = pd.read_csv(steps_tsv, sep='\t')
    df = df[df['assembly'] != 'assembly'].copy()
    df = df[~df['assembly'].isin(EXCLUDE)]
    df['realtime_total_s'] = pd.to_numeric(df['realtime_total_s'], errors='coerce')
    df['cpu_h'] = df['realtime_total_s'] / 3600

    def assign(step):
        for g, lst in STEP_GROUPS.items():
            if step in lst:
                return g
        return None

    df['group'] = df['step'].apply(assign)
    df = df[df['group'].notna()].copy()
    # sum CPU hours across sub-steps within each group per assembly
    return (df.groupby(['assembly', 'group'])['cpu_h']
              .sum().reset_index()
              .rename(columns={'cpu_h': 'realtime_mean_h'}))


def load_overall(summary_tsv):
    df = pd.read_csv(summary_tsv, sep='\t')
    df = df[df['assembly'] != 'assembly'].copy()
    df = df[~df['assembly'].isin(EXCLUDE)]
    # overall_runtime_s = toil wall time from workflow start to finish
    # (excludes SLURM queue wait -- toil timer starts when workflow begins)
    df['wall_h'] = pd.to_numeric(df['overall_runtime_s'], errors='coerce') / 3600
    return df[['assembly', 'wall_h']].rename(
        columns={'wall_h': 'realtime_mean_h'}).assign(group='Overall\n(wall time)')


def draw_violin_panel(ax, steps_df, overall_df, title, show_rm=True):
    combined = pd.concat([steps_df, overall_df], ignore_index=True)

    group_order = list(STEP_GROUPS.keys())
    if not show_rm:
        group_order = [g for g in group_order if g != 'RepeatMasker']

    x_positions = {g: i for i, g in enumerate(group_order)}
    n_groups = len(group_order)

    for g in group_order:
        x = x_positions[g]
        vals = combined[combined['group'] == g]['realtime_mean_h'].dropna().values
        if len(vals) < 2:
            continue
        color = GROUP_COLORS[g]

        # violin
        kde = stats.gaussian_kde(vals, bw_method=0.4)
        y_range = np.linspace(vals.min() * 0.9, vals.max() * 1.1, 200)
        density = kde(y_range)
        density = density / density.max() * 0.35  # normalize width

        ax.fill_betweenx(y_range, x - density, x + density,
                         alpha=0.5, color=color, linewidth=0)
        ax.plot(x - density, y_range, color=color, lw=0.8, alpha=0.7)
        ax.plot(x + density, y_range, color=color, lw=0.8, alpha=0.7)

        # median line
        med = np.median(vals)
        ax.plot([x - 0.25, x + 0.25], [med, med],
                color=color, lw=2.5, zorder=4)

        # strip points
        jitter = np.random.uniform(-0.08, 0.08, len(vals))
        ax.scatter(x + jitter, vals, color=color, s=20,
                   alpha=0.8, zorder=5, edgecolors='white', linewidths=0.3)

        pass  # n= removed — all groups have same n

    ax.set_xticks(range(n_groups))
    ax.set_xticklabels(group_order, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel('CPU core·hours', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(-0.6, n_groups - 0.4)

    print(f'\n{title}')
    for g in group_order:
        vals = combined[combined['group'] == g]['realtime_mean_h'].dropna()
        if len(vals):
            print(f'  {g:16s}: median={vals.median():.2f}h '
                  f'mean={vals.mean():.2f}h '
                  f'range={vals.min():.2f}-{vals.max():.2f}h')


def draw_overall_panel(ax, std_overall, rm_overall=None):
    """Side-by-side violins of overall wall time for standard vs RMopt."""
    datasets = [('With RM', std_overall, '#D94F4F')]
    if rm_overall is not None:
        datasets.append(('Without RM', rm_overall, '#4878CF'))

    for xi, (label, df, color) in enumerate(datasets):
        vals = df['realtime_mean_h'].dropna().values
        if len(vals) < 2:
            continue
        kde = stats.gaussian_kde(vals, bw_method=0.4)
        y_range = np.linspace(vals.min() * 0.9, vals.max() * 1.1, 200)
        density = kde(y_range)
        density = density / density.max() * 0.35
        ax.fill_betweenx(y_range, xi - density, xi + density,
                         alpha=0.5, color=color, linewidth=0)
        ax.plot(xi - density, y_range, color=color, lw=0.8, alpha=0.7)
        ax.plot(xi + density, y_range, color=color, lw=0.8, alpha=0.7)
        med = np.median(vals)
        ax.plot([xi - 0.25, xi + 0.25], [med, med],
                color=color, lw=2.5, zorder=4)
        jitter = np.random.uniform(-0.08, 0.08, len(vals))
        ax.scatter(xi + jitter, vals, color=color, s=20,
                   alpha=0.8, zorder=5, edgecolors='white', linewidths=0.3)

    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([d[0] for d in datasets], fontsize=10)
    ax.set_ylabel('Wall time (hours)', fontsize=11)
    ax.set_title('Overall runtime', fontsize=12, fontweight='bold', pad=6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(-0.6, len(datasets) - 0.4)
    ax.text(0.98, 0.98, f'n={len(std_overall)}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=9, color='#555555')

    print('\nOverall runtime (wall time):')
    for label, df, _ in datasets:
        vals = df['realtime_mean_h'].dropna()
        print(f'  {label:12s}: mean={vals.mean():.1f}h  '
              f'median={vals.median():.1f}h  '
              f'range={vals.min():.1f}-{vals.max():.1f}h  n={len(vals)}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--standard_steps',   required=True)
    parser.add_argument('--standard_summary', required=True)
    parser.add_argument('--rmopt_steps',      default=None)
    parser.add_argument('--rmopt_summary',    default=None)
    parser.add_argument('--out', default='runtime_violin.pdf')
    args = parser.parse_args()

    np.random.seed(42)

    std_steps   = load_steps(args.standard_steps)
    std_overall = load_overall(args.standard_summary)

    have_rmopt = args.rmopt_steps and args.rmopt_summary

    if have_rmopt:
        rm_steps   = load_steps(args.rmopt_steps)
        rm_overall = load_overall(args.rmopt_summary)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6),
                                 gridspec_kw={'width_ratios': [3, 2, 1],
                                              'wspace': 0.45})
        draw_violin_panel(axes[0], std_steps, std_overall,
                          'Standard workflow (with RM)',
                          show_rm=True)
        draw_violin_panel(axes[1], rm_steps, rm_overall,
                          'RMopt (pre-computed RM)',
                          show_rm=False)
        axes[1].sharey(axes[0])
        axes[1].set_ylabel('')
        draw_overall_panel(axes[2], std_overall, rm_overall)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6),
                                 gridspec_kw={'width_ratios': [3, 1],
                                              'wspace': 0.4})
        draw_violin_panel(axes[0], std_steps, std_overall,
                          'Standard workflow (with RepeatMasker)',
                          show_rm=True)
        draw_overall_panel(axes[1], std_overall)

    fig.suptitle('CenSat annotation pipeline — per-step CPU time',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()