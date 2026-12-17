#!/usr/bin/env python3
"""Molecule-level variance decomposition: is aggregation hiding speed/hang signal?

The concern with the version-level analysis is that per-version metrics are
means over only ~27 molecules, so maybe real binding-site effects on speed /
hang time are buried under averaging noise.

This script answers that directly. It reconstructs the per-MOLECULE speed and
hang-time fraction from importantVals.csv (reusing the exact time-bookkeeping
logic of calculateAverageSpeeds.py), then decomposes total variance into:

    between-version variance   (everything binding sites could ever explain)
    within-version variance    (molecule-to-molecule noise at fixed binding sites)

ICC = between / (between + within) is the *ceiling* on the R2 that ANY
binding-site model can reach for that outcome. If the ceiling is low, the weak
version-level R2 is not an aggregation artifact -- the signal simply is not
there to be found.

Outputs
-------
- variance_decomposition.csv : per outcome, between/within variance, ICC ceiling
- fig_variance_decomp.png    : ICC ceiling vs binding sites' realized in-sample R2
"""
import ast
import csv
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _common import load_version_data, BASE, OUT, TARGETS, TARGET_LABELS

warnings.filterwarnings('ignore')


def molecule_metrics(in_file):
    """Yield (version, hang_frac, avg_speed, strict_speed) per entered molecule.

    Column indices follow calculateAverageSpeeds.py:
      0 version, 2 vector, 3 entered?, 4 entranceTimes, 5 exited?,
      6 exitTime, 7 maxZ, -1 exitsFromEntrance
    """
    with open(in_file, newline='') as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            try:
                v = int(float(row[0]))
            except Exception:
                continue
            if v < 1 or v > 260:
                continue
            if str(row[3]).strip().lower() != 'true':   # only molecules that entered
                continue
            try:
                ent_times = ast.literal_eval(row[4])
                ex_times = ast.literal_eval(row[-1])
                exited = str(row[5]).strip().lower() == 'true'
                exit_time = float(row[6])
                maxZ = float(row[7])
            except Exception:
                continue

            timeInPore = 0.0
            hangTime = 0.0
            lastStart = 0.0
            lastExit = 0.0
            for j in range(len(ent_times)):
                currStart = ent_times[j]
                if exited and currStart > exit_time:
                    break
                if ex_times != [] and j <= len(ex_times):
                    if j > 0:
                        hangTime += currStart - lastExit
                    if j < len(ex_times):
                        lastExit = ex_times[j]
                        timeInPore += lastExit - currStart
                lastStart = currStart
            if exited:
                timeInPore += exit_time - lastStart
            elif len(ent_times) > len(ex_times):
                timeInPore += 2000000 - lastStart

            denom = timeInPore + hangTime
            strict = maxZ / (timeInPore / 100) if timeInPore > 0 else np.nan
            avg = maxZ / (denom / 100) if denom > 0 else np.nan
            hang = hangTime / denom if denom > 0 else np.nan
            yield v, hang, avg, strict


def variance_components(values, groups):
    """One-way random-effects ANOVA decomposition -> (var_between, var_within, icc)."""
    vals = np.asarray(values, float)
    grp = np.asarray(groups)
    ok = np.isfinite(vals)
    vals, grp = vals[ok], grp[ok]
    grand = vals.mean()
    uniq = np.unique(grp)
    k = len(uniq)
    N = len(vals)
    ni = np.array([(grp == g).sum() for g in uniq])
    means = np.array([vals[grp == g].mean() for g in uniq])
    ss_between = (ni * (means - grand) ** 2).sum()
    ss_within = sum(((vals[grp == g] - means[i]) ** 2).sum() for i, g in enumerate(uniq))
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (N - k)
    # n0 correction for unequal group sizes
    n0 = (N - (ni ** 2).sum() / N) / (k - 1)
    var_between = max((ms_between - ms_within) / n0, 0.0)
    var_within = ms_within
    icc = var_between / (var_between + var_within) if (var_between + var_within) > 0 else 0.0
    return var_between, var_within, icc, N, k


def insample_r2_sites(df, V, col):
    n = len(df)
    X = np.column_stack([np.ones(n), V])
    y = df[col].values
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ b
    return 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))


def main():
    in_file = BASE / 'importantVals.csv'
    print('Reconstructing per-molecule metrics from importantVals.csv ...')
    recs = list(molecule_metrics(in_file))
    mdf = pd.DataFrame(recs, columns=['version', 'hang', 'avg_speed', 'strict_speed'])
    print(f'  {len(mdf):,} entered molecules across {mdf.version.nunique()} versions')

    df, V = load_version_data()
    name_map = {'hang': 'hang', 'avg_speed': 'avg_speed', 'strict_speed': 'strict_speed'}

    rows = []
    for mcol, vcol in name_map.items():
        vb, vw, icc, N, k = variance_components(mdf[mcol].values, mdf['version'].values)
        realized = insample_r2_sites(df, V, vcol)
        rows.append({
            'outcome': vcol,
            'n_molecules': N,
            'n_versions': k,
            'var_between_version': vb,
            'var_within_version': vw,
            'icc_ceiling': icc,
            'binding_sites_insample_r2': realized,
        })
        print(f"  {TARGET_LABELS.get(vcol, vcol):14s}: ICC ceiling={icc:.3f}  "
              f"(binding-site in-sample R2={realized:.3f})")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'variance_decomposition.csv', index=False)
    print(f"\nWrote {OUT / 'variance_decomposition.csv'}")
    _plot(out)


def _plot(out):
    labels = [TARGET_LABELS.get(o, o) for o in out['outcome']]
    x = np.arange(len(out))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, out['icc_ceiling'], w, label='ICC ceiling (max explainable)',
           color='#4C72B0')
    ax.bar(x + w / 2, out['binding_sites_insample_r2'], w,
           label='binding sites, in-sample $R^2$', color='#C44E52')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('fraction of variance')
    ax.set_title('How much speed/hang variance is even attributable to the configuration?\n'
                 'Most variation is molecule-to-molecule noise, not binding sites',
                 fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for xi, (icc, r2) in enumerate(zip(out['icc_ceiling'], out['binding_sites_insample_r2'])):
        ax.text(xi - w / 2, icc + 0.005, f"{icc:.2f}", ha='center', fontsize=9)
        ax.text(xi + w / 2, r2 + 0.005, f"{r2:.2f}", ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_variance_decomp.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_variance_decomp.png'}")


if __name__ == '__main__':
    main()
