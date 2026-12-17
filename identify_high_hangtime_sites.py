#!/usr/bin/env python3
"""Identify binding-site vectors (versions) predicted to have the largest hang_time.

Outputs:
- prints top predicted versions with actual hang_time and vector
- writes `high_hangtime_candidates.csv` with predictions and features
"""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import cross_val_score


def parse_vector(v):
    if pd.isna(v):
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    try:
        out = ast.literal_eval(v)
        return list(out)
    except Exception:
        s = str(v).strip()
        s = s.strip('[]()')
        if not s:
            return []
        return [int(x) for x in s.split(',')]


def main():
    base = Path(__file__).resolve().parent
    inp = base / 'average_speeds.csv'
    if not inp.exists():
        raise SystemExit(f"File not found: {inp}")

    df = pd.read_csv(inp)

    # Map the average_speeds.csv columns to canonical names used below
    # expected headers in average_speeds.csv: version,vector representation,average speed through pore,strict average speed,average hang time fraction,numInPore,numExited
    df = df.rename(columns={
        'version': 'Version',
        'vector representation': 'Vector Representation',
        'average speed through pore': 'avg_speed',
        'average hang time fraction': 'hang_time',
        'numInPore': 'num_entered',
        'numExited': 'num_exited'
    })

    # compute fraction_traversed when possible
    if 'fraction_traversed' not in df.columns:
        df['fraction_traversed'] = df.apply(lambda r: (r['num_exited'] / r['num_entered']) if (r.get('num_entered', 0) and r['num_entered'] > 0) else 0.0, axis=1)

    # Use the version-level rows directly (one row per version)
    agg = df[['Version', 'hang_time', 'avg_speed', 'fraction_traversed', 'num_entered', 'num_exited', 'Vector Representation']].copy()

    # Parse vectors and pad to same length
    vecs = agg['Vector Representation'].apply(parse_vector).tolist()
    maxlen = max((len(v) for v in vecs), default=0)
    vecs_padded = [v + [0] * (maxlen - len(v)) for v in vecs]

    vcols = [f'v{i}' for i in range(maxlen)]
    vdf = pd.DataFrame(vecs_padded, columns=vcols, index=agg.index)

    X = pd.concat([vdf, agg[['avg_speed', 'fraction_traversed']].reset_index(drop=True)], axis=1)
    y = agg['hang_time'].values

    # Train a RF regressor on full data to produce predictions (we report predicted ranking)
    rf = RandomForestRegressor(n_estimators=300, random_state=42)
    rf.fit(X, y)
    preds = rf.predict(X)

    agg = agg.copy()
    agg['pred_hang_time'] = preds
    out_csv = base / 'high_hangtime_candidates.csv'

    # Rank by predicted hang time and show top 10
    ranked = agg.sort_values('pred_hang_time', ascending=False).reset_index(drop=True)

    top_n = 10
    print(f"Top {top_n} predicted versions for hang_time:\n")
    for i, row in ranked.head(top_n).iterrows():
        v = row['Version']
        actual = row['hang_time']
        pred = row['pred_hang_time']
        vec = row['Vector Representation']
        print(f"{i+1}. Version {int(v)}  actual={actual:.5f}  pred={pred:.5f}  vector={vec}")

    # Frequency difference per vector position between top group and rest
    top_idx = ranked.head(top_n).index
    top_mask = agg.index.isin(top_idx)
    X_v = X[vcols]
    freq_top = X_v.loc[top_mask].mean()
    freq_rest = X_v.loc[~top_mask].mean()
    diff = (freq_top - freq_rest).sort_values(ascending=False)

    print('\nVector position frequency differences (top10 - rest), descending:')
    for pos, d in diff.items():
        print(f"{pos}: {d:.3f}")

    # Feature importances from RF
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print('\nTop feature importances:')
    for f, imp in importances.head(10).items():
        print(f"{f}: {imp:.4f}")

    # Classifier on top-quartile to inspect decision-boundary-ish features
    thresh = np.percentile(y, 75)
    labels = (y >= thresh).astype(int)
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    cv_scores = cross_val_score(clf, X, labels, cv=5, scoring='roc_auc')
    clf.fit(X, labels)
    clf_imps = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print(f"\nClassifier CV AUC (5-fold): mean={cv_scores.mean():.3f} std={cv_scores.std():.3f}")
    print('\nTop classifier importances:')
    for f, imp in clf_imps.head(10).items():
        print(f"{f}: {imp:.4f}")

    # Save results
    res = pd.concat([agg, vdf], axis=1)
    res = res.sort_values('pred_hang_time', ascending=False)
    res.to_csv(out_csv, index=False)
    print(f"\nWrote detailed candidate list to: {out_csv}")


if __name__ == '__main__':
    main()
