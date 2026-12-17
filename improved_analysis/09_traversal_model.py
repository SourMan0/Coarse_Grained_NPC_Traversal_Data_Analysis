#!/usr/bin/env python3
"""Supplementary: the traversal model  num_exited ~ num_entered + binding sites.

Panel A: entry-adjusted per-site coefficients with 95% bootstrap CIs. Only BS9
         and BS7 aid traversal once the number entering is held fixed.
Panel B: cross-validated R2 for predicting num_exited from num_entered alone,
         +all sites, and +BS7/BS9 only -- the sites add little beyond entry, and
         what they add is carried by BS7 and BS9.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, RepeatedKFold
from sklearn.linear_model import LinearRegression

from _common import load_version_data, OUT, BS_NAMES

warnings.filterwarnings('ignore')
RNG = np.random.default_rng(0)
N_BOOT = 5000


def ols(X, y):
    XtXinv = np.linalg.inv(X.T @ X)
    b = XtXinv @ X.T @ y
    r = y - X @ b
    dof = len(y) - X.shape[1]
    se = np.sqrt(np.diag(XtXinv) * (r @ r / dof))
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    return b, se, t, p


def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def main():
    df, V = load_version_data()
    n = len(df)
    y = df['num_out'].values
    nin = df['num_in'].values
    X = np.column_stack([np.ones(n), nin, V])          # intercept + num_entered + 9 sites

    b, se, t, p = ols(X, y)
    q = bh(p[2:])
    site_beta = b[2:]

    boot = np.empty((N_BOOT, 9))
    for i in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        bb, *_ = ols(X[idx], y[idx])
        boot[i] = bb[2:]
    ci_lo = np.percentile(boot, 2.5, axis=0)
    ci_hi = np.percentile(boot, 97.5, axis=0)

    cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    B7, B9 = BS_NAMES.index('BS7'), BS_NAMES.index('BS9')
    feats = {
        'num_entered\nonly': nin.reshape(-1, 1),
        'num_entered\n+ all sites': np.column_stack([nin, V]),
        'num_entered\n+ BS7 + BS9': np.column_stack([nin, V[:, [B7, B9]]]),
    }
    cvres = {k: cross_val_score(LinearRegression(), Xf, y, cv=cv, scoring='r2')
             for k, Xf in feats.items()}

    # ---------- figure ----------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5),
                                 gridspec_kw={'width_ratios': [1.25, 1]})
    order = np.argsort(site_beta)
    ys = np.arange(9)
    colors = ['#C44E52' if q[k] < 0.10 else '#999999' for k in order]
    a1.errorbar(site_beta[order], ys,
                xerr=[site_beta[order] - ci_lo[order], ci_hi[order] - site_beta[order]],
                fmt='o', ecolor='gray', capsize=3, mfc='none', mec='none')
    a1.scatter(site_beta[order], ys, c=colors, s=60, zorder=3)
    a1.axvline(0, color='k', lw=1)
    a1.set_yticks(ys); a1.set_yticklabels([BS_NAMES[k] for k in order])
    a1.set_xlabel('effect on num_exited, holding num_entered fixed')
    a1.set_title('Traversal-specific site effects\n'
                 '(num_exited ~ num_entered + sites; red = FDR q<0.10, bars = 95% CI)',
                 fontweight='bold', fontsize=10)
    a1.grid(axis='x', alpha=0.3)

    labels = list(cvres.keys())
    means = [cvres[k].mean() for k in labels]
    stds = [cvres[k].std() for k in labels]
    xs = np.arange(len(labels))
    a2.bar(xs, means, yerr=stds, capsize=4, color=['#999999', '#4C72B0', '#55A868'], alpha=0.9)
    a2.axhline(0, color='k', lw=1)
    a2.set_xticks(xs); a2.set_xticklabels(labels, fontsize=9)
    a2.set_ylabel('Cross-Validated $R^2$')
    a2.set_title('Predicting num_exited (5×10 CV)', fontweight='bold', fontsize=10)
    a2.grid(axis='y', alpha=0.3)
    for xi, (m, s) in enumerate(zip(means, stds)):
        a2.text(xi, m + s + 0.008, f"{m:.2f}", ha='center', fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_supp_traversal_model.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    print("Entry-adjusted site coefficients:")
    for k in range(9):
        s = ' *' if q[k] < 0.10 else ''
        print(f"  {BS_NAMES[k]:5s} beta={site_beta[k]:+.3f}  CI[{ci_lo[k]:+.3f},{ci_hi[k]:+.3f}]  q={q[k]:.3f}{s}")
    print("CV R2:", {k.replace(chr(10),' '): round(v.mean(), 3) for k, v in cvres.items()})
    print(f"Wrote {OUT / 'fig_supp_traversal_model.png'}")


if __name__ == '__main__':
    main()
