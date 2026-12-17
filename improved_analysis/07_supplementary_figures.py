#!/usr/bin/env python3
"""Supplementary figures.

S1  fig_supp_speed_null.png     : raw per-molecule speed & hang distributions,
                                  BS9-on vs BS9-off -- the null made tangible
S2  fig_supp_num_exited.png     : forest plot of per-site effects on traversal
S3  fig_supp_ols_diagnostics.png: residuals-vs-fitted + normal QQ for the
                                  num_entered OLS (linear-model assumption check)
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
BS9 = BS_NAMES.index('BS9')


def s1_speed_null():
    """Overlay per-molecule strict-speed and hang for BS9-on vs BS9-off configs."""
    vd = importlib.import_module('03_variance_decomposition')
    recs = list(vd.molecule_metrics(BASE / 'importantVals.csv'))
    mdf = pd.DataFrame(recs, columns=['version', 'hang', 'avg_speed', 'strict_speed'])

    df, V = load_version_data()
    bs9 = dict(zip(df['version'].astype(int), V[:, BS9].astype(int)))
    mdf['bs9'] = mdf['version'].astype(int).map(bs9)
    mdf = mdf.dropna(subset=['bs9'])

    panels = [('strict_speed', 'strict speed (nm/ns)'), ('hang', 'hang-time fraction')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (col, label) in zip(axes, panels):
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
        ax.set_xlabel(label)
        ax.set_ylabel('density')
        ax.set_title(f'{label}\nmeans {off.mean():.4g} vs {on.mean():.4g}  '
                     f'(KS p = {ks_p:.2f})', fontweight='bold', fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle('Per-molecule transit distributions are identical with or without BS9\n'
                 '(binding sites do not shift speed or hang time)', fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_supp_speed_null.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_supp_speed_null.png'}")


def s2_num_exited_forest():
    eff = pd.read_csv(OUT / 'binding_site_effects.csv')
    s = eff[eff.target == 'num_out'].set_index('site').loc[BS_NAMES]
    order = s['beta'].sort_values().index
    s = s.loc[order]
    y = np.arange(len(s))
    colors = ['#C44E52' if q < 0.10 else '#999999' for q in s['q_fdr']]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(s['beta'], y, xerr=[s['beta'] - s['ci_lo'], s['ci_hi'] - s['beta']],
                fmt='o', ecolor='gray', capsize=3, mfc='none', mec='none')
    ax.scatter(s['beta'], y, c=colors, zorder=3, s=60)
    ax.axvline(0, color='k', lw=1)
    ax.set_yticks(y); ax.set_yticklabels(order)
    ax.set_xlabel('extra cargo traversing the pore when site is active')
    ax.set_title('Per-site effect on traversal (num_exited)\n'
                 'red = FDR q<0.10, bars = 95% bootstrap CI', fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_supp_num_exited.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_supp_num_exited.png'}")


def s3_ols_diagnostics():
    df, V = load_version_data()
    y = df['num_in'].values
    X = np.column_stack([np.ones(len(V)), V])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta
    resid = y - fitted

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    a1.scatter(fitted, resid, s=20, color='#4C72B0', alpha=0.6, edgecolor='none')
    a1.axhline(0, color='k', lw=1)
    # lowess-free trend: binned means
    order = np.argsort(fitted)
    fs, rs = fitted[order], resid[order]
    k = 15
    xb = np.array([fs[i:i + k].mean() for i in range(0, len(fs) - k, k)])
    yb = np.array([rs[i:i + k].mean() for i in range(0, len(rs) - k, k)])
    a1.plot(xb, yb, color='#C44E52', lw=2, label='binned mean')
    a1.set_xlabel('fitted num_entered'); a1.set_ylabel('residual')
    a1.set_title('Residuals vs fitted\n(flat, homoscedastic = good)', fontweight='bold')
    a1.legend(frameon=False, fontsize=9); a1.grid(alpha=0.3)

    stats.probplot(resid, dist='norm', plot=a2)
    a2.get_lines()[0].set(marker='o', ms=4, mfc='#4C72B0', mec='none', alpha=0.6)
    a2.get_lines()[1].set(color='#C44E52', lw=2)
    sw_W, sw_p = stats.shapiro(resid)
    a2.set_title(f'Normal Q-Q of residuals\n(Shapiro W={sw_W:.3f}, p={sw_p:.2f})',
                 fontweight='bold')
    a2.grid(alpha=0.3)
    fig.suptitle('OLS diagnostics for the num_entered main-effects model',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_supp_ols_diagnostics.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_supp_ols_diagnostics.png'}  (Shapiro p={sw_p:.3f})")


if __name__ == '__main__':
    s1_speed_null()
    s2_num_exited_forest()
    s3_ols_diagnostics()
