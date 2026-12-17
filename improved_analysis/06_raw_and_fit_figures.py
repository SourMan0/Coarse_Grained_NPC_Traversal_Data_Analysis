#!/usr/bin/env python3
"""Two reader-facing figures for the capture (num_entered) result.

- fig_bs9_capture.png  : the headline effect straight from the data
    (A) num_entered for BS9-off vs BS9-on configurations
    (B) num_entered vs active-site count, split by BS9 -> identity beyond count
- fig_num_entered_fit.png : honest 5-fold cross-validated predicted vs actual
    (out-of-sample, not in-sample) for the Ridge model on the binding vector
"""
import warnings
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold

from _common import load_version_data, OUT, BS_NAMES

warnings.filterwarnings('ignore')
RNG = np.random.default_rng(0)
BS9 = BS_NAMES.index('BS9')   # column 7


def fig_bs9_capture(df, V):
    y = df['num_in'].values
    bs9 = V[:, BS9].astype(int)
    off, on = y[bs9 == 0], y[bs9 == 1]
    raw_diff = on.mean() - off.mean()
    t, p = stats.ttest_ind(on, off, equal_var=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # Panel A: BS9 off vs on
    groups = [off, on]
    labels = [f'BS9 off\n(n={len(off)})', f'BS9 on\n(n={len(on)})']
    colors = ['#999999', '#C44E52']
    bp = a1.boxplot(groups, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color='black'))
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c); patch.set_alpha(0.35)
    for i, (g, c) in enumerate(zip(groups, colors)):
        x = RNG.normal(i + 1, 0.06, size=len(g))
        a1.scatter(x, g, s=14, color=c, alpha=0.6, edgecolor='none', zorder=3)
    a1.set_xticks([1, 2]); a1.set_xticklabels(labels)
    a1.set_ylabel('cargo entering the pore (num_entered)')
    a1.set_title(f'BS9 raises capture\nraw Δ = +{raw_diff:.1f} molecules  '
                 f'(Welch p = {p:.1e})', fontweight='bold')
    a1.grid(axis='y', alpha=0.3)

    # Panel B: num_entered vs active-site count, split by BS9
    bc = V.sum(1).astype(int)
    for status, c, lab in [(0, '#999999', 'BS9 off'), (1, '#C44E52', 'BS9 on')]:
        m = bs9 == status
        xj = bc[m] + RNG.normal(0, 0.07, size=m.sum())
        a2.scatter(xj, y[m], s=16, color=c, alpha=0.55, edgecolor='none', label=lab)
        # per-count mean trend
        xs = np.unique(bc[m])
        means = [y[m & (bc == x)].mean() for x in xs]
        a2.plot(xs, means, color=c, lw=2, marker='o', ms=4)
    a2.set_xlabel('number of active binding sites')
    a2.set_ylabel('cargo entering the pore (num_entered)')
    a2.set_title('Identity beyond count\n(at each count, BS9-on sits higher)',
                 fontweight='bold')
    a2.legend(frameon=False)
    a2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_bs9_capture.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_bs9_capture.png'}  (raw Δ={raw_diff:.2f}, p={p:.2e})")


def fig_fit(df, V):
    y = df['num_in'].values
    model = RidgeCV(alphas=np.logspace(-4, 4, 25))
    # honest out-of-sample: each config predicted only when held out
    preds = cross_val_predict(model, V, y, cv=KFold(5, shuffle=True, random_state=0))
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    cv_r2 = 1 - ss_res / ss_tot
    r = np.corrcoef(y, preds)[0, 1]

    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    lo = min(y.min(), preds.min()) - 1
    hi = max(y.max(), preds.max()) + 1
    ax.plot([lo, hi], [lo, hi], '--', color='gray', lw=1, label='y = x')
    ax.scatter(y, preds, s=22, color='#4C72B0', alpha=0.6, edgecolor='none')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel('actual num_entered')
    ax.set_ylabel('predicted num_entered (held-out)')
    ax.set_title('Cross-validated fit for pore capture\n'
                 f'5-fold CV $R^2$ = {cv_r2:.2f},  r = {r:.2f}', fontweight='bold')
    ax.legend(frameon=False, loc='upper left')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_num_entered_fit.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_num_entered_fit.png'}  (CV R2={cv_r2:.3f}, r={r:.3f})")


def main():
    df, V = load_version_data()
    fig_bs9_capture(df, V)
    fig_fit(df, V)


if __name__ == '__main__':
    main()
