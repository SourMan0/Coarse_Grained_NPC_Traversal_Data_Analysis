#!/usr/bin/env python3
"""Analyze hang_time through the avg_speed pathway.

Instead of direct hang_time probabilities, decompose:
- binding sites → avg_speed (path 1)
- avg_speed → hang_time (path 2)

Outputs:
- mediation_analysis_hangtime.txt : detailed pathway analysis
- mediation_pathway_summary.csv : probabilities through avg_speed
"""
from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, linregress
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
    df = df.rename(columns={
        'version': 'Version',
        'vector representation': 'Vector Representation',
        'average speed through pore': 'avg_speed',
        'strict average speed': 'strict_speed',
        'average hang time fraction': 'hang_time',
        'numInPore': 'num_entered',
        'numExited': 'num_exited'
    })
    if 'fraction_traversed' not in df.columns:
        df['fraction_traversed'] = df.apply(lambda r: (r['num_exited'] / r['num_entered']) if (r.get('num_entered', 0) and r['num_entered']>0) else 0.0, axis=1)

    vecs = df['Vector Representation'].apply(parse_vector).tolist()
    maxlen = max((len(v) for v in vecs), default=0)
    vecs_padded = [v + [0] * (maxlen - len(v)) for v in vecs]
    vcols = [f'v{i}' for i in range(maxlen)]
    vdf = pd.DataFrame(vecs_padded, columns=vcols)

    out = pd.concat([df.reset_index(drop=True), vdf.reset_index(drop=True)], axis=1)
    return out, vcols


def analyze_mediation():
    base = Path(__file__).resolve().parent
    inp = base / 'average_speeds.csv'
    if not inp.exists():
        raise SystemExit('average_speeds.csv not found')

    df, vcols = build_version_df(inp)

    # Path 1: binding sites → avg_speed
    print("="*100)
    print("MEDIATION ANALYSIS: Binding Sites → avg_speed → hang_time")
    print("="*100)
    
    print("\n" + "="*100)
    print("PATH 1: BINDING SITES → AVG_SPEED")
    print("="*100)
    
    path1_results = []
    for vcol in vcols:
        # Correlation between position and avg_speed
        corr, pval = pearsonr(df[vcol], df['avg_speed'])
        
        # Probability of high avg_speed when position=1
        high_avg_speed_thresh = np.percentile(df['avg_speed'], 75)
        is_high_avg = (df['avg_speed'] >= high_avg_speed_thresh).astype(int)
        pos_is_1 = (df[vcol] == 1)
        if pos_is_1.sum() > 0:
            p_high_avg_given_1 = is_high_avg[pos_is_1].sum() / pos_is_1.sum()
        else:
            p_high_avg_given_1 = 0.0
        
        # Mean avg_speed when position=1 vs =0
        mean_speed_1 = df.loc[pos_is_1, 'avg_speed'].mean() if pos_is_1.sum() > 0 else 0.0
        mean_speed_0 = df.loc[~pos_is_1, 'avg_speed'].mean() if (~pos_is_1).sum() > 0 else 0.0
        
        print(f"\n{vcol}:")
        print(f"  Correlation with avg_speed: r={corr:.4f}, p-value={pval:.4f}")
        print(f"  Mean avg_speed | {vcol}=1: {mean_speed_1:.6f}")
        print(f"  Mean avg_speed | {vcol}=0: {mean_speed_0:.6f}")
        print(f"  Difference: {mean_speed_1 - mean_speed_0:.6f}")
        print(f"  P(high avg_speed | {vcol}=1): {p_high_avg_given_1:.4f}")
        
        path1_results.append({
            'Position': vcol,
            'Corr_with_avg_speed': corr,
            'P_value': pval,
            'Mean_speed_pos1': mean_speed_1,
            'Mean_speed_pos0': mean_speed_0,
            'Speed_diff': mean_speed_1 - mean_speed_0,
            'P_high_speed_given_1': p_high_avg_given_1
        })
    
    # Path 2: avg_speed → hang_time
    print("\n" + "="*100)
    print("PATH 2: AVG_SPEED → HANG_TIME")
    print("="*100)
    
    corr_speed_hang, pval_speed_hang = pearsonr(df['avg_speed'], df['hang_time'])
    slope, intercept, r_value, p_value, std_err = linregress(df['avg_speed'], df['hang_time'])
    
    print(f"\nCorrelation (avg_speed, hang_time): r={corr_speed_hang:.4f}, p={pval_speed_hang:.4f}")
    print(f"Linear regression: hang_time = {intercept:.6f} + {slope:.6f} * avg_speed")
    print(f"R-squared: {r_value**2:.4f}")
    print(f"Standard error: {std_err:.6f}")
    
    # Path 3: Combined indirect effect (binding site → avg_speed → hang_time)
    print("\n" + "="*100)
    print("PATH 3: COMBINED INDIRECT EFFECT (via avg_speed)")
    print("="*100)
    
    path3_results = []
    for item in path1_results:
        vcol = item['Position']
        # Indirect effect: change in avg_speed per unit change in position * effect of avg_speed on hang_time
        # Since position is binary (0/1), the effect is the mean difference
        avg_speed_diff = item['Speed_diff']
        indirect_effect = avg_speed_diff * slope
        
        # Predicted change in hang_time if position goes from 0 to 1
        predicted_hang_time_change = indirect_effect
        
        print(f"\n{vcol}:")
        print(f"  Indirect pathway: {vcol} → avg_speed (+{avg_speed_diff:.6f}) → hang_time ({predicted_hang_time_change:.6f})")
        print(f"  If {vcol}=1, expected hang_time is {predicted_hang_time_change:.6f} {'higher' if predicted_hang_time_change > 0 else 'lower'} than baseline")
        print(f"  Mediation through avg_speed explains the binding-site effect")
        
        path3_results.append({
            'Position': vcol,
            'Avg_speed_effect': avg_speed_diff,
            'Hang_time_coefficient': slope,
            'Indirect_effect_on_hang_time': predicted_hang_time_change,
            'Correlation_with_speed': item['Corr_with_avg_speed']
        })
    
    # Alternative: show how binding sites affect avg_speed, which then affects hang_time
    print("\n" + "="*100)
    print("SUMMARY: BINDING SITE EFFECTS ON HANG_TIME (via avg_speed)")
    print("="*100)
    
    summary_rows = []
    for i, vcol in enumerate(vcols):
        path1 = path1_results[i]
        path3 = path3_results[i]
        
        # Interpret the direction
        if path1['Speed_diff'] > 0 and slope < 0:
            # Position increases speed, but speed decreases hang_time → net negative effect on hang_time
            effect_direction = "REDUCES hang_time (speeds up pore transit)"
        elif path1['Speed_diff'] < 0 and slope < 0:
            # Position decreases speed, but speed decreases hang_time → net positive effect on hang_time
            effect_direction = "INCREASES hang_time (slows down transit)"
        elif path1['Speed_diff'] > 0 and slope > 0:
            effect_direction = "INCREASES hang_time (via speed pathway)"
        else:
            effect_direction = "DECREASES hang_time (via speed pathway)"
        
        summary_rows.append({
            'Position': vcol,
            'Effect_on_avg_speed': f"{path1['Speed_diff']:.6f}",
            'Interpretation': effect_direction,
            'Predicted_hang_time_change': f"{path3['Indirect_effect_on_hang_time']:.6f}",
            'Strength': 'STRONG' if abs(path1['Speed_diff']) > 0.002 else 'MODERATE' if abs(path1['Speed_diff']) > 0.001 else 'WEAK'
        })
    
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    
    # Save detailed analysis
    out_txt = base / 'mediation_analysis_hangtime.txt'
    with open(out_txt, 'w') as fh:
        fh.write("HANG_TIME MEDIATION ANALYSIS\n")
        fh.write("Decomposing: Binding Sites → avg_speed → hang_time\n\n")
        fh.write(f"PATH 1 SUMMARY: Binding site correlations with avg_speed\n")
        fh.write("-"*80 + "\n")
        fh.write(f"{'Position':<10} {'Correlation':<15} {'Mean|1':<15} {'Mean|0':<15} {'Diff':<15}\n")
        fh.write("-"*80 + "\n")
        for item in path1_results:
            fh.write(f"{item['Position']:<10} {item['Corr_with_avg_speed']:>14.4f} {item['Mean_speed_pos1']:>14.6f} {item['Mean_speed_pos0']:>14.6f} {item['Speed_diff']:>14.6f}\n")
        
        fh.write(f"\n\nPATH 2 SUMMARY: avg_speed → hang_time relationship\n")
        fh.write("-"*80 + "\n")
        fh.write(f"Correlation: {corr_speed_hang:.4f}\n")
        fh.write(f"Linear effect: hang_time = {intercept:.6f} + {slope:.6f} * avg_speed\n")
        fh.write(f"R-squared: {r_value**2:.4f}\n")
        
        fh.write(f"\n\nPATH 3 SUMMARY: Indirect effects on hang_time (via avg_speed)\n")
        fh.write("-"*80 + "\n")
        fh.write(f"{'Position':<10} {'Effect on speed':<20} {'Predicted change in hang_time':<30}\n")
        fh.write("-"*80 + "\n")
        for item in path3_results:
            fh.write(f"{item['Position']:<10} {item['Avg_speed_effect']:>19.6f} {item['Indirect_effect_on_hang_time']:>29.6f}\n")
    
    # Save CSV
    out_csv = base / 'mediation_pathway_summary.csv'
    summary_df.to_csv(out_csv, index=False)
    
    print(f"\nSaved analysis to: {out_txt}")
    print(f"Saved summary to: {out_csv}")


if __name__ == '__main__':
    analyze_mediation()
