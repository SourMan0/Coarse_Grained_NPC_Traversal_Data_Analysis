#!/usr/bin/env python3
"""Combined negative-result figure (main Fig 3): binding configuration does not
affect transit kinetics.

(A) raw per-molecule strict-speed distributions, BS9 off vs on
(B) raw per-molecule hang-time distributions, BS9 off vs on
(C) molecule-level ICC ceiling vs binding-site in-sample R2 for the three
    kinetic outcomes

Panels A-B use BS9 (the most influential site) as an illustrative contrast;
panel C is the global ceiling across all configurations.
"""
import importlib
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _common import load_version_data, BASE, OUT, BS_NAMES, TARGET_LABELS

warnings.filterwarnings('ignore')
B9 = BS_NAMES.index('BS9')
vd = importlib.import_module('03_variance_decomposition')


def main():
    mdf = pd.DataFrame(list(vd.molecule_metrics(BASE / 'importantVals.csv')),
                       columns=['version', 'hang', 'avg_speed', 'strict_speed'])
    df, V = load_version_data()
    bs9 = dict(zip(df['version'].astype(int), V[:, B9].astype(int)))
    mdf['bs9'] = mdf['version'].astype(int).map(bs9)
    mdf = mdf.dropna(subset=['bs9'])

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel A: ICC ceiling vs in-sample R2 (the formal, all-configuration test)
    outs = ['avg_speed', 'strict_speed', 'hang']
    icc = [vd.variance_components(mdf[o].values, mdf['version'].values)[2] for o in outs]
    r2 = [vd.insample_r2_sites(df, V, o) for o in outs]
    x = np.arange(len(outs)); w = 0.38
    a1.bar(x - w / 2, icc, w, label='ICC ceiling (max explainable)', color='#4C72B0')
    a1.bar(x + w / 2, r2, w, label='binding sites, in-sample $R^2$', color='#C44E52')
    a1.set_xticks(x)
    a1.set_xticklabels([TARGET_LABELS.get(o, o) for o in outs], fontsize=9)
    a1.set_ylabel('fraction of variance')
    a1.set_title('(A) Configuration-explainable variance\n(ICC ceiling ≈ 0, all configurations)',
                 fontweight='bold', fontsize=10)
    a1.set_ylim(0, max(r2) * 1.7)          # headroom so the legend clears the bars
    a1.legend(fontsize=8, loc='upper center')
    a1.grid(axis='y', alpha=0.3)
    for xi, (ic, rr) in enumerate(zip(icc, r2)):
        a1.text(xi - w / 2, ic + 0.004, f"{ic:.2f}", ha='center', fontsize=8)
        a1.text(xi + w / 2, rr + 0.004, f"{rr:.2f}", ha='center', fontsize=8)

    # Panels B & C: raw distributions, BS9 off vs on (concrete illustration)
    for ax, col, label, tag in [(a2, 'strict_speed', 'strict speed (nm/ns)', '(B)'),
                                (a3, 'hang', 'hang-time fraction', '(C)')]:
        off = mdf.loc[mdf.bs9 == 0, col].dropna().values
        on = mdf.loc[mdf.bs9 == 1, col].dropna().values
        lo, hi = np.percentile(np.concatenate([off, on]), [0.5, 99.5])
        bins = np.linspace(lo, hi, 40)
        ax.hist(off, bins=bins, density=True, alpha=0.5, color='#999999',
                label=f'BS9 off (n={len(off)})')
        ax.hist(on, bins=bins, density=True, alpha=0.5, color='#C44E52',
                label=f'BS9 on (n={len(on)})')
        ax.axvline(off.mean(), color='#555555', ls='--', lw=1.5)
        ax.axvline(on.mean(), color='#C44E52', ls='--', lw=1.5)
        ks_p = stats.ks_2samp(off, on).pvalue
        ax.set_xlabel(label); ax.set_ylabel('density')
        ax.set_title(f'{tag} {label}\n(BS9 off vs on, KS p = {ks_p:.2f})',
                     fontweight='bold', fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle('Binding configuration does not affect transit kinetics. Across all configurations the '
                 'explainable-variance ceiling is ≈ 0 (A);\neven BS9 — the site that most increases '
                 'throughput — leaves per-molecule speed and hang unchanged (B, C).',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_combined_null.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_combined_null.png'}  ICC={[round(v,3) for v in icc]}")


if __name__ == '__main__':
    main()
