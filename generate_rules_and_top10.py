#!/usr/bin/env python3
"""Train per-label models, extract simple decision-boundary rules, and save top-10 versions.

Outputs (written to `enhancedCargoInfo/`):
- rules_{label}.txt : decision tree rules separating top-quartile vs rest
- top10_{label}.csv : top 10 versions by predicted value (version, actual, predicted, vector)
- summary_rules_top10.csv : one-row-per-label summary with paths to files and importances
"""
from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, export_text


def parse_vector(s):
    if pd.isna(s):
        return []
    try:
        return list(ast.literal_eval(s))
    except Exception:
        ss = str(s).strip()
        ss = ss.strip('[]')
        if not ss:
            return []
        return [int(x) for x in ss.split(',')]


def build_version_df(csvp):
    df = pd.read_csv(csvp)
    # map known column names
    df = df.rename(columns={
        'version': 'Version',
        'vector representation': 'Vector Representation',
        'average speed through pore': 'avg_speed',
        'strict average speed': 'strict_speed',
        'average hang time fraction': 'hang_time',
        'numInPore': 'num_entered',
        'numExited': 'num_exited'
    })
    # compute fraction_traversed if missing
    if 'fraction_traversed' not in df.columns:
        df['fraction_traversed'] = df.apply(lambda r: (r['num_exited'] / r['num_entered']) if (r.get('num_entered', 0) and r['num_entered']>0) else 0.0, axis=1)

    # parse vectors
    vecs = df['Vector Representation'].apply(parse_vector).tolist()
    maxlen = max((len(v) for v in vecs), default=0)
    vecs_padded = [v + [0] * (maxlen - len(v)) for v in vecs]
    vcols = [f'v{i}' for i in range(maxlen)]
    vdf = pd.DataFrame(vecs_padded, columns=vcols)

    out = pd.concat([df.reset_index(drop=True), vdf.reset_index(drop=True)], axis=1)
    return out, vcols


def run_all():
    base = Path(__file__).resolve().parent
    inp = base / 'average_speeds.csv'
    if not inp.exists():
        raise SystemExit('average_speeds.csv not found')

    df, vcols = build_version_df(inp)

    labels = ['avg_speed', 'strict_speed', 'hang_time', 'fraction_traversed', 'num_entered', 'num_exited']

    summary_rows = []

    for label in labels:
        print('Processing label:', label)
        # prepare features: vectors + aux (exclude target to avoid leakage)
        aux_cols = [c for c in ['avg_speed', 'strict_speed', 'hang_time', 'fraction_traversed', 'num_entered', 'num_exited'] if c in df.columns and c != label]
        feat_cols = vcols + aux_cols

        X = df[feat_cols].fillna(0).values
        y = df[label].values

        # Fit RF regressor on full data to get predictions and ranking
        rf = RandomForestRegressor(n_estimators=300, random_state=42)
        rf.fit(X, y)
        preds = rf.predict(X)

        df_label = df[['Version', 'Vector Representation', label]].copy()
        df_label['predicted'] = preds
        top10 = df_label.sort_values('predicted', ascending=False).head(10)

        # Save top10 CSV
        top10_file = base / f'top10_{label}.csv'
        top10.to_csv(top10_file, index=False)

        # Build binary labels for top-quartile vs rest and train small decision tree
        thresh = np.percentile(y, 75)
        binlab = (y >= thresh).astype(int)
        
        # For hang_time, use only vector features (binding sites); for others use all features
        if label == 'hang_time':
            X_clf = df[vcols].fillna(0).values
            clf_feature_names = vcols
        else:
            X_clf = X
            clf_feature_names = feat_cols
        
        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf.fit(X_clf, binlab)
        rules = export_text(clf, feature_names=clf_feature_names)

        rules_file = base / f'rules_{label}.txt'
        with open(rules_file, 'w') as fh:
            fh.write(f'Label: {label}\n')
            fh.write(f'Top-quartile threshold (>=): {thresh}\n\n')
            fh.write('Decision tree rules (max_depth=3):\n')
            fh.write(rules)

        # frequency differences for vector positions between top10 and rest
        top_idx = top10.index
        freq_top = df.loc[top_idx, vcols].mean()
        freq_rest = df.loc[~df.index.isin(top_idx), vcols].mean()
        freq_diff = (freq_top - freq_rest).to_dict()

        # feature importances from RF
        importances = dict(zip(feat_cols, rf.feature_importances_.tolist()))

        summary_rows.append({
            'label': label,
            'top10_file': str(top10_file.name),
            'rules_file': str(rules_file.name),
            'rf_importances': json.dumps(importances),
            'vpos_freq_diff': json.dumps(freq_diff)
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = base / 'summary_rules_top10.csv'
    summary_df.to_csv(summary_csv, index=False)
    print('Wrote summary to', summary_csv)


if __name__ == '__main__':
    run_all()
