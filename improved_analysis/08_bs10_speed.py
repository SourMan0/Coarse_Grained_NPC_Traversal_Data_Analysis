#!/usr/bin/env python3
"""Exploratory: BS10-on vs BS10-off per-molecule speed distributions.

BS10 is the one binding site with a small but permutation-significant negative
association with transit speed. This figure shows the raw per-molecule
distributions so the effect can be judged in context: a real mean shift riding
on heavily overlapping distributions.
"""
import importlib
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _common import load_version_data, BASE, OUT, BS_NAMES

warnings.filterwarnings('ignore')
B10 = BS_NAMES.index('BS10')


def main():
    vd = importlib.import_module('03_variance_decomposition')
    mdf = pd.DataFrame(list(vd.molecule_metrics(BASE / 'importantVals.csv')),
                       columns=['version', 'hang', 'avg_speed', 'strict_speed'])
    df, V = load_version_data()
    b10 = dict(zip(df['version'].astype(int), V[:, B10].astype(int)))
    mdf['b10'] = mdf['version'].astype(int).map(b10)
    mdf = mdf.dropna(subset=['b10'])

    panels = [('avg_speed', 'average speed (nm/ns)'),
              ('strict_speed', 'strict speed (nm/ns)')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (col, label) in zip(axes, panels):
        off = mdf.loc[mdf.b10 == 0, col].dropna().values
        on = mdf.loc[mdf.b10 == 1, col].dropna().values
        lo, hi = np.percentile(np.concatenate([off, on]), [0.5, 99.5])
        bins = np.linspace(lo, hi, 40)
        ax.hist(off, bins=bins, density=True, alpha=0.5, color='#4C72B0',
                label=f'BS10 off (n={len(off)})')
        ax.hist(on, bins=bins, density=True, alpha=0.5, color='#DD8452',
                label=f'BS10 on (n={len(on)})')
        ax.axvline(off.mean(), color='#2f4a70', ls='--', lw=1.5)
        ax.axvline(on.mean(), color='#DD8452', ls='--', lw=1.5)
        ks_p = stats.ks_2samp(off, on).pvalue
        pct = 100 * (on.mean() - off.mean()) / off.mean()
        ax.set_xlabel(label); ax.set_ylabel('density')
        ax.set_title(f'{label}\nmeans {off.mean():.5f} vs {on.mean():.5f}  '
                     f'({pct:+.0f}%, KS p = {ks_p:.2f})', fontweight='bold', fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle('BS10: a small mean speed reduction on heavily overlapping distributions\n'
                 '(permutation-significant, but tiny out-of-sample R² ≈ 0.01)',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_supp_bs10_speed.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_supp_bs10_speed.png'}")


if __name__ == '__main__':
    main()
