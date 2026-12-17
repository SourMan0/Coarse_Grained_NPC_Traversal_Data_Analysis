#!/usr/bin/env python3
"""Baseline: total attraction (number of active binding sites) vs each metric.

The simplest possible predictor — the raw count of active sites — already
separates capture from kinetics: count correlates with entry/exit but not with
speed/hang/fraction. This is the count-only baseline that the per-site identity
analysis is then compared against (identity-vs-count F-test).

Output: fig_count_baseline.png
"""
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _common import load_version_data, OUT

RNG = np.random.default_rng(0)

METRICS = [('num_in', 'num entered', 'capture'),
           ('num_out', 'num exited', 'capture'),
           ('frac', 'fraction traversed', 'capture'),
           ('avg_speed', 'avg speed (nm/ns)', 'kinetic'),
           ('strict_speed', 'strict speed (nm/ns)', 'kinetic'),
           ('hang', 'hang-time fraction', 'kinetic')]


def main():
    df, V = load_version_data()
    bc = V.sum(1)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (col, label, kind) in zip(axes.flat, METRICS):
        y = df[col].values
        r, p = stats.pearsonr(bc, y)
        color = '#C44E52' if kind == 'capture' else '#4C72B0'
        xj = bc + RNG.normal(0, 0.08, len(bc))
        ax.scatter(xj, y, s=14, alpha=0.4, color=color, edgecolor='none')
        xs = np.unique(bc)
        means = [y[bc == x].mean() for x in xs]
        ax.plot(xs, means, 'o-', color='black', ms=4, lw=1.5, label='per-count mean')
        b1, b0 = np.polyfit(bc, y, 1)
        xx = np.array([bc.min(), bc.max()])
        ax.plot(xx, b0 + b1 * xx, '--', color=color, lw=2, label='linear fit')
        sig = ' *' if p < 0.05 else ''
        ax.set_xlabel('number of active binding sites')
        ax.set_ylabel(label)
        ax.set_title(f'{label}\nr = {r:+.2f}{sig}   (R² = {r**2:.2f})',
                     fontweight='bold', fontsize=10)
        ax.grid(alpha=0.3)
        if col == 'num_in':
            ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('Total attraction (number of active binding sites) vs each metric:\n'
                 'count drives capture (top, red) but not transit kinetics (bottom, blue)',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_count_baseline.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_count_baseline.png'}")


if __name__ == '__main__':
    main()
