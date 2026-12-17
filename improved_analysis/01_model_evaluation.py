#!/usr/bin/env python3
"""Honest, cross-validated model comparison for every outcome.

Why this exists
---------------
`summarize_modeling.py` reports hand-typed R2 literals, and several scripts in
the repo evaluate in-sample (`rf.fit(X, y); rf.predict(X)`), which inflates
apparent performance. Here we estimate generalization honestly with
RepeatedKFold (5 folds x 10 repeats) and compare every model against a
mean-only null baseline. R2 is computed per fold, so a value near (or below) 0
means "no better than predicting the mean".

Outputs
-------
- honest_modeling_results.csv : target x model, CV R2 mean/std, MAE, vs-null test
- fig_cv_r2.png               : CV R2 per target with error bars (null line at 0)
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor

from _common import load_version_data, OUT, TARGETS, TARGET_LABELS

warnings.filterwarnings('ignore')


def make_models():
    return {
        'Null (mean)': DummyRegressor(strategy='mean'),
        'Linear': LinearRegression(),
        'Ridge': RidgeCV(alphas=np.logspace(-4, 4, 25)),
        'RandomForest': RandomForestRegressor(n_estimators=400, random_state=0, n_jobs=-1),
        'GradBoost': HistGradientBoostingRegressor(random_state=0),
    }


def main():
    df, V = load_version_data()
    cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)

    rows = []
    # cache per-fold R2 so we can paired-test each model against the null
    per_fold = {}
    for t in TARGETS:
        y = df[t].values
        for name, mdl in make_models().items():
            r2 = cross_val_score(mdl, V, y, cv=cv, scoring='r2')
            mae = -cross_val_score(mdl, V, y, cv=cv, scoring='neg_mean_absolute_error')
            per_fold[(t, name)] = r2
            rows.append({
                'target': t,
                'model': name,
                'cv_r2_mean': r2.mean(),
                'cv_r2_std': r2.std(),
                'cv_r2_frac_folds_positive': float((r2 > 0).mean()),
                'cv_mae_mean': mae.mean(),
            })

    res = pd.DataFrame(rows)

    # paired t-test: does each (non-null) model beat the null baseline?
    def vs_null(r):
        if r['model'] == 'Null (mean)':
            return np.nan
        null = per_fold[(r['target'], 'Null (mean)')]
        mine = per_fold[(r['target'], r['model'])]
        _, p = stats.ttest_rel(mine, null)
        return p
    res['p_beats_null'] = res.apply(vs_null, axis=1)
    res['beats_null'] = (res['p_beats_null'] < 0.05) & (res['cv_r2_mean'] > 0)

    out_csv = OUT / 'honest_modeling_results.csv'
    res.to_csv(out_csv, index=False)
    print(f'Wrote {out_csv}\n')
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(res.round(4).to_string(index=False))

    _plot(res)


def _plot(res):
    models = ['Linear', 'Ridge', 'RandomForest', 'GradBoost']  # omit null (it is the 0 line)
    targets = TARGETS
    x = np.arange(len(targets))
    width = 0.2
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B3']
    for i, m in enumerate(models):
        sub = res[res.model == m].set_index('target').loc[targets]
        ax.bar(x + (i - 1.5) * width, sub['cv_r2_mean'], width,
               yerr=sub['cv_r2_std'], capsize=3, label=m, color=colors[i], alpha=0.9)
    ax.axhline(0, color='k', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_LABELS[t] for t in targets], rotation=20, ha='right')
    ax.set_ylabel('Cross-Validated $R^2$')
    ax.set_title('Honest out-of-sample performance per outcome\n'
                 '($R^2 \\leq 0$ = no better than predicting the mean)', fontweight='bold')
    ax.legend(title='Model', ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    p = OUT / 'fig_cv_r2.png'
    fig.savefig(p, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'\nWrote {p}')


if __name__ == '__main__':
    main()
