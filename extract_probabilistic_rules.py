#!/usr/bin/env python3
"""Extract probabilistic rules: probability of each binding-site position for high performers.

For each label, compute:
- Mean vector (freq of 1s at each position) for top-quartile
- Mean vector for rest
- Difference and conditional probabilities
- RF feature importances

Outputs:
- prob_rules_{label}.txt : probabilities per position
- prob_rules_summary.csv : one row per label with position probabilities
"""
from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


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
        print(f'Processing label: {label}')
        # prepare features: vectors + aux (exclude target to avoid leakage)
        aux_cols = [c for c in ['avg_speed', 'strict_speed', 'hang_time', 'fraction_traversed', 'num_entered', 'num_exited'] if c in df.columns and c != label]
        feat_cols = vcols + aux_cols

        X = df[feat_cols].fillna(0).values
        y = df[label].values

        # Fit RF regressor on full data to get predictions
        rf = RandomForestRegressor(n_estimators=300, random_state=42)
        rf.fit(X, y)
        preds = rf.predict(X)

        # Split into top-quartile vs rest
        thresh = np.percentile(y, 75)
        top_mask = (y >= thresh)
        rest_mask = ~top_mask

        # Compute mean vectors (probability of 1 at each position)
        vec_data_top = df.loc[top_mask, vcols].values
        vec_data_rest = df.loc[rest_mask, vcols].values

        prob_top = vec_data_top.mean(axis=0)
        prob_rest = vec_data_rest.mean(axis=0)
        prob_diff = prob_top - prob_rest

        # Conditional probability: P(top-quartile | v_i = 1) vs P(top-quartile | v_i = 0)
        # For each position, compute fraction of 1s that are in top-quartile
        cond_probs = {}
        for i, vcol in enumerate(vcols):
            v_is_one = df[vcol] == 1
            if v_is_one.sum() > 0:
                frac_top_given_one = top_mask[v_is_one].sum() / v_is_one.sum()
                cond_probs[vcol] = frac_top_given_one

        # Feature importances from RF on vector features only
        vec_importances = dict(zip(vcols, rf.feature_importances_[:len(vcols)].tolist()))

        # Write probabilistic rules file
        rules_file = base / f'prob_rules_{label}.txt'
        with open(rules_file, 'w') as fh:
            fh.write(f'Label: {label}\n')
            fh.write(f'Top-quartile threshold (>= {thresh:.4f})\n')
            fh.write(f'Top-quartile samples: {top_mask.sum()}, Rest: {rest_mask.sum()}\n\n')
            fh.write('Binding-site position probabilities:\n')
            fh.write('Position | P(1|top-q) | P(1|rest) | Diff | RF Importance | P(top|1)\n')
            fh.write('-' * 80 + '\n')
            for i, vcol in enumerate(vcols):
                diff = prob_diff[i]
                imp = vec_importances.get(vcol, 0.0)
                cond = cond_probs.get(vcol, 0.0)
                fh.write(f'{vcol:8s} | {prob_top[i]:10.4f} | {prob_rest[i]:9.4f} | {diff:5.4f} | {imp:13.4f} | {cond:8.4f}\n')

        # Summary row
        summary_rows.append({
            'label': label,
            'threshold': thresh,
            'n_top': top_mask.sum(),
            'n_rest': rest_mask.sum(),
            'prob_top_json': json.dumps({vcol: float(prob_top[i]) for i, vcol in enumerate(vcols)}),
            'prob_rest_json': json.dumps({vcol: float(prob_rest[i]) for i, vcol in enumerate(vcols)}),
            'prob_diff_json': json.dumps({vcol: float(prob_diff[i]) for i, vcol in enumerate(vcols)}),
            'rules_file': rules_file.name
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = base / 'prob_rules_summary.csv'
    summary_df.to_csv(summary_csv, index=False)
    print(f'Wrote summary to {summary_csv}')


if __name__ == '__main__':
    run_all()
