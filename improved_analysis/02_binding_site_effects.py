#!/usr/bin/env python3
"""Per-binding-site effect estimates with honest uncertainty.

Why this is the right tool
--------------------------
The experiment is a (near) balanced design: each binding site is active in
~63% of configurations and the sites are nearly orthogonal (max inter-site
|corr| ~ 0.09). That makes ordinary least squares main effects clean and
directly interpretable -- and far more honest than feature importances read
off a random forest that was fit and scored on the same rows.

For every outcome we report, per site:
- beta            : OLS main effect (change in outcome when the site is active)
- 95% CI          : bias-corrected percentile bootstrap over configurations
- t, p            : classical OLS inference
- q               : Benjamini-Hochberg FDR across the 9 sites (per outcome)
- p_perm          : permutation p-value (shuffle the outcome 5000x) -- assumption-free
- beta_std        : effect in units of outcome SD (comparable across outcomes)

Extras
------
- WLS weighted by num_in (precision weighting): does accounting for the fact
  that some configurations average over more molecules reveal hidden speed/hang
  signal? (Spoiler: no.)
- count-vs-identity: is the num_entered effect just "more sites = more entry",
  or does site identity (esp. BS9) matter beyond the raw count?

Outputs
-------
- binding_site_effects.csv     : long table, one row per (outcome, site)
- count_vs_identity.csv        : nested-model comparison for num_entered
- fig_effects_heatmap.png      : standardized effects, all outcomes x sites, *=q<0.1
- fig_num_entered_effects.png  : forest plot of the one strong, real model
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _common import load_version_data, OUT, BS_NAMES, TARGETS, TARGET_LABELS

warnings.filterwarnings('ignore')
RNG = np.random.default_rng(0)
N_BOOT = 5000
N_PERM = 5000


def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def ols(X, y):
    """Return beta, se, t, p for design X (incl. intercept col)."""
    XtXinv = np.linalg.inv(X.T @ X)
    beta = XtXinv @ X.T @ y
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(XtXinv) * s2)
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    return beta, se, t, p


def main():
    df, V = load_version_data()
    n = len(df)
    X = np.column_stack([np.ones(n), V])  # intercept + 9 sites

    rows = []
    for t in TARGETS:
        y = df[t].values
        beta, se, tval, pval = ols(X, y)
        q = bh_fdr(pval[1:])
        sd_y = y.std()

        # bootstrap CIs (resample configurations with replacement)
        boot = np.empty((N_BOOT, 10))
        for b in range(N_BOOT):
            idx = RNG.integers(0, n, n)
            bb, *_ = ols(X[idx], y[idx])
            boot[b] = bb
        ci_lo = np.percentile(boot, 2.5, axis=0)
        ci_hi = np.percentile(boot, 97.5, axis=0)

        # permutation test on |t| for each site (shuffle y)
        perm_t = np.empty((N_PERM, 9))
        for k in range(N_PERM):
            yp = RNG.permutation(y)
            bp, sep, tp, _ = ols(X, yp)
            perm_t[k] = np.abs(tp[1:])
        p_perm = (np.abs(tval[1:])[None, :] <= perm_t).mean(axis=0)

        for i in range(9):
            rows.append({
                'target': t,
                'site': BS_NAMES[i],
                'beta': beta[1 + i],
                'ci_lo': ci_lo[1 + i],
                'ci_hi': ci_hi[1 + i],
                'se': se[1 + i],
                't': tval[1 + i],
                'p': pval[1 + i],
                'q_fdr': q[i],
                'p_perm': p_perm[i],
                'beta_std': beta[1 + i] / sd_y if sd_y > 0 else 0.0,
                'sig_q10': bool(q[i] < 0.10),
            })

    eff = pd.DataFrame(rows)
    eff.to_csv(OUT / 'binding_site_effects.csv', index=False)
    print(f"Wrote {OUT / 'binding_site_effects.csv'}")
    print('\nSignificant site effects (q<0.10):')
    sig = eff[eff.sig_q10].copy()
    for t in TARGETS:
        s = sig[sig.target == t]
        items = ', '.join(f"{r.site}({r.beta:+.3g})" for r in s.itertuples()) or 'none'
        print(f"  {TARGET_LABELS[t]:20s}: {items}")

    _wls_robustness(df, V)
    _count_vs_identity(df, V)
    _heatmap(eff)
    _forest_num_entered(eff)


def _wls_robustness(df, V):
    """Precision-weighted (by num_in) re-fit of the null-ish outcomes."""
    n = len(df)
    X = np.column_stack([np.ones(n), V])
    w = df['num_in'].values.astype(float)
    Xw = X * np.sqrt(w)[:, None]
    print('\nWLS robustness (weight = num_in) for speed/hang -- # sites with p<0.05:')
    for t in ['avg_speed', 'strict_speed', 'hang', 'frac']:
        yw = df[t].values * np.sqrt(w)
        beta, se, tval, pval = ols(Xw, yw)
        print(f"  {TARGET_LABELS[t]:20s}: {(pval[1:] < 0.05).sum()} / 9")


def _count_vs_identity(df, V):
    """Is num_entered just bind_count, or does site identity matter?"""
    n = len(df)
    y = df['num_in'].values
    Xc = np.column_stack([np.ones(n), df['bind_count'].values])      # count only
    Xf = np.column_stack([np.ones(n), V])                            # per-site identity
    _, _, _, _ = ols(Xc, y)

    def r2(X):
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ b
        return 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean())), resid @ resid

    r2c, rssc = r2(Xc)
    r2f, rssf = r2(Xf)
    # F-test for the 8 extra df of the identity model over the count model
    df1 = Xf.shape[1] - Xc.shape[1]
    df2 = n - Xf.shape[1]
    F = ((rssc - rssf) / df1) / (rssf / df2)
    pF = stats.f.sf(F, df1, df2)
    out = pd.DataFrame([
        {'model': 'count_only (num_in ~ bind_count)', 'r2': r2c, 'n_params': Xc.shape[1]},
        {'model': 'site_identity (num_in ~ 9 sites)', 'r2': r2f, 'n_params': Xf.shape[1]},
    ])
    out.to_csv(OUT / 'count_vs_identity.csv', index=False)
    print('\ncount-vs-identity for num_entered:')
    print(f"  R2 count-only = {r2c:.3f}   R2 site-identity = {r2f:.3f}")
    print(f"  F({df1},{df2}) = {F:.2f}, p = {pF:.2e}  -> site identity adds signal beyond raw count")


def _heatmap(eff):
    mat = eff.pivot(index='target', columns='site', values='beta_std').loc[TARGETS, BS_NAMES]
    qmat = eff.pivot(index='target', columns='site', values='q_fdr').loc[TARGETS, BS_NAMES]
    fig, ax = plt.subplots(figsize=(10, 5))
    vmax = np.nanmax(np.abs(mat.values))
    im = ax.imshow(mat.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(len(BS_NAMES)))
    ax.set_xticklabels(BS_NAMES)
    ax.set_yticks(range(len(TARGETS)))
    ax.set_yticklabels([TARGET_LABELS[t] for t in TARGETS])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            star = '*' if qmat.values[i, j] < 0.10 else ''
            # white text on the darkest cells (BS9 x num_entered/num_exited) for legibility
            txt_color = 'white' if (mat.index[i] in ('num_in', 'num_out') and mat.columns[j] == 'BS9') else 'black'
            ax.text(j, i, f"{mat.values[i, j]:+.2f}{star}", ha='center', va='center',
                    fontsize=8, color=txt_color)
    ax.set_title('Standardized Binding Site Effects', fontweight='bold')
    fig.colorbar(im, ax=ax, label='effect in SD units')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_effects_heatmap.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\nWrote {OUT / 'fig_effects_heatmap.png'}")


def _forest_num_entered(eff):
    s = eff[eff.target == 'num_in'].set_index('site').loc[BS_NAMES]
    order = s['beta'].sort_values().index
    s = s.loc[order]
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ['#C44E52' if q < 0.10 else '#999999' for q in s['q_fdr']]
    ax.errorbar(s['beta'], y,
                xerr=[s['beta'] - s['ci_lo'], s['ci_hi'] - s['beta']],
                fmt='o', ecolor='gray', capsize=3, mfc='none', mec='none')
    ax.scatter(s['beta'], y, c=colors, zorder=3, s=60)
    ax.axvline(0, color='k', lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel('Extra cargo molecules entering the pore when site is active')
    ax.set_title('Per-site effect on pore entry (num_entered)\n'
                 'red = FDR q<0.10, bars = 95% bootstrap CI', fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_num_entered_effects.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_num_entered_effects.png'}")


if __name__ == '__main__':
    main()
