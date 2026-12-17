#!/usr/bin/env python3
"""Block (group) F-tests for the N-terminal vs C-terminal hypothesis.

Hypothesis: N-terminal sites (BS2, BS3, BS4) affect cargo ENTRY only, while
C-terminal sites (BS7, BS9) affect BOTH entry and exit.

Each test compares a full model against one that drops the group being tested,
so every test controls for the other seven sites. Exit is tested both raw and
controlling for num_entered (the meaningful "traversal beyond capture" version).

Note: the N/C grouping was suggested by the data, so these are confirmatory /
exploratory tests of an observed pattern, not pre-registered predictions.

Outputs: terminal_groups_ftest.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from _common import load_version_data, OUT, BS_NAMES

df, V = load_version_data()
n = len(df)
idx = {nm: i for i, nm in enumerate(BS_NAMES)}
GROUPS = {'N-terminal (BS2,BS3,BS4)': [idx['BS2'], idx['BS3'], idx['BS4']],
          'C-terminal (BS7,BS9)':     [idx['BS7'], idx['BS9']]}


def rss(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return r @ r


def block_ftest(y, drop, cov):
    keep = [s for s in range(9) if s not in drop]

    def design(sites):
        cols = [np.ones(n)]
        if cov is not None:
            cols.append(cov)
        cols.append(V[:, sites])
        return np.column_stack(cols)

    Xf, Xr = design(list(range(9))), design(keep)
    rss_f, rss_r = rss(Xf, y), rss(Xr, y)
    df1, df2 = len(drop), n - Xf.shape[1]
    F = ((rss_r - rss_f) / df1) / (rss_f / df2)
    return F, df1, df2, stats.f.sf(F, df1, df2)


def main():
    ncargo = df['num_in'].values.reshape(-1, 1)
    specs = [
        ('entry (num_entered)',            'num_in',  None,    'none'),
        ('exit (num_exited)',              'num_out', ncargo,  'num_entered'),
        ('raw exit (num_exited, ref)',     'num_out', None,    'none'),
    ]
    rows = []
    for gname, drop in GROUPS.items():
        for outcome_label, col, cov, adj in specs:
            F, df1, df2, p = block_ftest(df[col].values, drop, cov)
            rows.append({
                'group': gname,
                'outcome': outcome_label,
                'adjusted_for': adj,
                'F': round(F, 2),
                'df1': df1, 'df2': df2,
                'p_value': p,
                'significant_0.05': p < 0.05,
            })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'terminal_groups_ftest.csv', index=False)
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(res.to_string(index=False))
    print(f"\nWrote {OUT / 'terminal_groups_ftest.csv'}")


if __name__ == '__main__':
    main()
