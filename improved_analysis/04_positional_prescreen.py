#!/usr/bin/env python3
"""Pre-screen: is there ANY configuration-linked positional / engagement signal?

Before committing to expanding terabytes of raw z(t) trajectories, test the two
positional proxies that already live in importantVals.csv:

  maxZ      : maximum penetration depth reached (a coarse position, ~0..8)
  n_events  : number of times the molecule entered the pore region
              (len of the entrance-time list) -- a re-engagement / dwell proxy

Decision rule:
  * If the binding vector measurably predicts maxZ or n_events (ICC > 0,
    out-of-sample R^2 > 0, sites surviving FDR) -> a positional effect plausibly
    exists and a targeted trajectory pilot is justified.
  * If both look like speed/hang (ICC ~ 0, R^2 <= 0) -> stop; the configuration
    does not imprint on position/engagement either, and the full z(t) expansion
    is very unlikely to pay off.

num_entered is included as a positive-control anchor (known real signal ~0.37).
"""
import ast
import csv
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from _common import load_version_data, BASE, OUT, BS_NAMES

warnings.filterwarnings('ignore')


def per_molecule(in_file):
    """Yield (version, maxZ, n_events, exited) for every molecule that entered."""
    with open(in_file, newline='') as fh:
        r = csv.reader(fh)
        next(r, None)
        for row in r:
            if not row:
                continue
            try:
                v = int(float(row[0]))
            except Exception:
                continue
            if v < 1 or v > 260:
                continue
            if str(row[3]).strip().lower() != 'true':
                continue
            try:
                ent = ast.literal_eval(row[4])
                maxZ = float(row[7])
                exited = str(row[5]).strip().lower() == 'true'
            except Exception:
                continue
            yield v, maxZ, len(ent), exited


def icc(vals, grp):
    vals = np.asarray(vals, float); grp = np.asarray(grp)
    ok = np.isfinite(vals); vals, grp = vals[ok], grp[ok]
    uniq = np.unique(grp); k = len(uniq); N = len(vals)
    ni = np.array([(grp == g).sum() for g in uniq])
    means = np.array([vals[grp == g].mean() for g in uniq])
    ssb = (ni * (means - vals.mean()) ** 2).sum()
    ssw = sum(((vals[grp == g] - means[i]) ** 2).sum() for i, g in enumerate(uniq))
    msb = ssb / (k - 1); msw = ssw / (N - k)
    n0 = (N - (ni ** 2).sum() / N) / (k - 1)
    vb = max((msb - msw) / n0, 0.0)
    return vb / (vb + msw) if (vb + msw) > 0 else 0.0


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def ols_sites(V, y):
    X = np.column_stack([np.ones(len(V)), V])
    XtXinv = np.linalg.inv(X.T @ X)
    beta = XtXinv @ X.T @ y
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    se = np.sqrt(np.diag(XtXinv) * (resid @ resid / dof))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    return beta[1:], bh(p[1:])


def main():
    print('Extracting per-molecule maxZ and re-engagement counts ...')
    m = pd.DataFrame(per_molecule(BASE / 'importantVals.csv'),
                     columns=['version', 'maxZ', 'n_events', 'exited'])
    print(f'  {len(m):,} entered molecules, {m.version.nunique()} versions\n')

    # molecule-level ICC (ceiling on configuration-explainable variance)
    print('Molecule-level ICC (between-version share of variance):')
    icc_maxZ = icc(m.maxZ, m.version)
    icc_nev = icc(m.n_events, m.version)
    print(f'  maxZ (penetration depth) : {icc_maxZ:.3f}')
    print(f'  n_events (re-engagement) : {icc_nev:.3f}')
    print('  [reference: speed/hang were ~0.000; a value clearly >0 = real positional signal]\n')

    # version-level aggregation + supervised tests
    df, V = load_version_data()
    agg = m.groupby('version').agg(maxZ_mean=('maxZ', 'mean'),
                                   nevents_mean=('n_events', 'mean')).reset_index()
    merged = df.merge(agg, on='version', how='left')
    Vv = np.vstack(merged['parsed'].values).astype(float)

    cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    print('Version-level out-of-sample R^2 (5x10 CV) and significant sites (FDR q<0.10):')
    rows = []
    targets = {
        'maxZ_mean': 'penetration depth',
        'nevents_mean': 're-engagement count',
        'num_in': 'num_entered (anchor)',
    }
    for col, label in targets.items():
        y = merged[col].values
        r2_lin = cross_val_score(LinearRegression(), Vv, y, cv=cv, scoring='r2').mean()
        r2_rf = cross_val_score(RandomForestRegressor(300, random_state=0, n_jobs=-1),
                                Vv, y, cv=cv, scoring='r2').mean()
        beta, q = ols_sites(Vv, y)
        sig = [f'{BS_NAMES[i]}({beta[i]:+.3g})' for i in range(9) if q[i] < 0.10]
        rows.append({'outcome': col, 'label': label, 'cv_r2_linear': r2_lin,
                     'cv_r2_rf': r2_rf, 'n_sig_sites': len(sig)})
        print(f'  {label:22s}: CV R2 lin={r2_lin:+.3f} rf={r2_rf:+.3f} | '
              f'sig sites: {", ".join(sig) if sig else "NONE"}')

    out = pd.DataFrame([{'outcome': 'maxZ', 'icc': icc_maxZ},
                        {'outcome': 'n_events', 'icc': icc_nev}])
    pd.DataFrame(rows).to_csv(OUT / 'prescreen_supervised.csv', index=False)
    out.to_csv(OUT / 'prescreen_icc.csv', index=False)

    _verdict(icc_maxZ, icc_nev, rows)
    _plot(icc_maxZ, icc_nev, rows)


def _verdict(icc_maxZ, icc_nev, rows):
    r = {x['outcome']: x for x in rows}
    pos = (icc_maxZ > 0.02 or icc_nev > 0.02 or
           r['maxZ_mean']['cv_r2_linear'] > 0.05 or r['nevents_mean']['cv_r2_linear'] > 0.05)
    print('\n' + '=' * 70)
    if pos:
        print('VERDICT: positional/engagement signal detected -> a targeted')
        print('trajectory PILOT is justified (expand a few contrasting versions, not all).')
    else:
        print('VERDICT: no configuration-linked positional or engagement signal.')
        print('maxZ and re-engagement behave like speed/hang. The full z(t) expansion')
        print('is very unlikely to pay off; "capture, not transit" stands.')
    print('=' * 70)


def _plot(icc_maxZ, icc_nev, rows):
    r = {x['outcome']: x for x in rows}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.bar(['maxZ', 'n_events'], [icc_maxZ, icc_nev], color='#4C72B0')
    a1.axhline(0.02, color='r', ls='--', lw=1, label='rough "worth it" line')
    a1.set_ylabel('molecule-level ICC')
    a1.set_title('Configuration-explainable share\nof penetration / re-engagement')
    a1.legend(fontsize=8)
    labels = ['penetration\ndepth', 're-engagement\ncount', 'num_entered\n(anchor)']
    keys = ['maxZ_mean', 'nevents_mean', 'num_in']
    x = np.arange(3); w = 0.38
    a2.bar(x - w / 2, [r[k]['cv_r2_linear'] for k in keys], w, label='Linear', color='#4C72B0')
    a2.bar(x + w / 2, [r[k]['cv_r2_rf'] for k in keys], w, label='RF', color='#C44E52')
    a2.axhline(0, color='k', lw=1)
    a2.set_xticks(x); a2.set_xticklabels(labels, fontsize=9)
    a2.set_ylabel('CV $R^2$'); a2.set_title('Out-of-sample predictability\nfrom binding vector')
    a2.legend(fontsize=8)
    for ax in (a1, a2):
        ax.grid(axis='y', alpha=0.3)
    fig.suptitle('Positional pre-screen: is the expensive trajectory expansion worth it?',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_prescreen.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\nWrote {OUT / 'fig_prescreen.png'}")


if __name__ == '__main__':
    main()
