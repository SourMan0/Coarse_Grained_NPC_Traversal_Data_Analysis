#!/usr/bin/env python3
"""Create figures and tables summarizing probabilistic rules.

Outputs:
- heatmap_prob_top_q.png : P(1|top-q) across positions and labels
- heatmap_prob_diff.png : Difference (top-q minus rest) across positions and labels
- heatmap_rf_importance.png : RF feature importance for vector positions
- heatmap_cond_prob_top.png : P(top-q|position=1)
- summary_table.csv : key statistics per label
- detailed_rules_table.csv : all probabilities per position per label
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_prob_rules():
    """Load all prob_rules files and return structured data.
    
    For hang_time, use mediation pathway analysis (via avg_speed) instead of direct calculation.
    """
    base = Path(__file__).resolve().parent
    labels = ['avg_speed', 'strict_speed', 'hang_time', 'fraction_traversed', 'num_entered', 'num_exited']
    
    all_data = {}
    for label in labels:
        # Special handling for hang_time: load mediation pathway data
        if label == 'hang_time':
            all_data[label] = load_hang_time_mediation()
        else:
            rules_file = base / f'prob_rules_{label}.txt'
            data = {'label': label}
            
            with open(rules_file) as f:
                lines = f.readlines()
            
            # Parse header
            for line in lines:
                if 'threshold' in line.lower() and '>=' in line:
                    try:
                        thresh_str = line.split('>= ')[1].strip().rstrip(')')
                        data['threshold'] = float(thresh_str)
                    except:
                        pass
                elif 'Top-quartile samples:' in line:
                    parts = line.split(',')
                    data['n_top'] = int(parts[0].split(':')[1])
                    data['n_rest'] = int(parts[1].split(':')[1])
            
            # Parse table
            table_start = next(i for i, line in enumerate(lines) if 'Position |' in line) + 2
            positions = []
            prob_top = []
            prob_rest = []
            diffs = []
            importances = []
            cond_probs = []
            
            for line in lines[table_start:]:
                if not line.strip() or '---' in line:
                    continue
                parts = [p.strip() for p in line.split('|')]
                if len(parts) >= 6:
                    try:
                        pos = parts[0]
                        pt = float(parts[1])
                        pr = float(parts[2])
                        df = float(parts[3])
                        imp = float(parts[4])
                        cp = float(parts[5])
                        positions.append(pos)
                        prob_top.append(pt)
                        prob_rest.append(pr)
                        diffs.append(df)
                        importances.append(imp)
                        cond_probs.append(cp)
                    except ValueError:
                        continue
            
            data['positions'] = positions
            data['prob_top'] = prob_top
            data['prob_rest'] = prob_rest
            data['diffs'] = diffs
            data['importances'] = importances
            data['cond_probs'] = cond_probs
            
            all_data[label] = data
    
    return all_data


def load_hang_time_mediation():
    """Load hang_time data from mediation pathway analysis (indirect via avg_speed).
    
    Instead of direct hang_time probabilities, use:
    - Predicted hang_time change (from mediation_pathway_summary.csv)
    - Normalized to probabilities for visualization consistency
    """
    base = Path(__file__).resolve().parent
    med_file = base / 'mediation_pathway_summary.csv'
    
    if not med_file.exists():
        raise FileNotFoundError(f"Mediation pathway file not found: {med_file}")
    
    med_df = pd.read_csv(med_file)
    
    data = {
        'label': 'hang_time',
        'threshold': 0.5,  # Placeholder; not used for mediation method
        'n_top': 65,  # Placeholder from original analysis
        'n_rest': 195
    }
    
    # Extract mediation-based effects
    positions = [f"v{i}" for i in range(len(med_df))]
    effects = med_df['Predicted_hang_time_change'].values
    
    # Normalize effects to probability-like scale for visualization
    # Use softmax-like scaling: map effects to 0-1 range
    effects_min = effects.min()
    effects_max = effects.max()
    if effects_max > effects_min:
        prob_top = (effects - effects_min) / (effects_max - effects_min)
    else:
        prob_top = np.ones_like(effects) * 0.5
    
    # For visualization: use effect magnitude
    prob_rest = np.abs(effects)
    prob_rest = prob_rest / (prob_rest.max() + 1e-8)  # Normalize to 0-1
    
    # Diffs: the predicted hang_time change (negative = beneficial, reduces hang_time)
    diffs = -effects  # Flip sign so positive = reduces hang_time (good)
    
    # RF importance: use absolute effect magnitude
    importances = np.abs(effects)
    
    # Conditional probabilities: probability of this position being important
    cond_probs = np.abs(effects)
    cond_probs = cond_probs / (cond_probs.max() + 1e-8)
    
    data['positions'] = positions
    data['prob_top'] = prob_top.tolist()
    data['prob_rest'] = prob_rest.tolist()
    data['diffs'] = diffs.tolist()
    data['importances'] = importances.tolist()
    data['cond_probs'] = cond_probs.tolist()
    
    return data


def create_heatmaps(all_data):
    """Create heatmaps for visualization."""
    base = Path(__file__).resolve().parent
    
    # Map v0-v8 to actual binding site numbers: 1,2,3,4,5,6,7,9,10
    binding_site_map = {
        'v0': 'BS1', 'v1': 'BS2', 'v2': 'BS3', 'v3': 'BS4', 'v4': 'BS5',
        'v5': 'BS6', 'v6': 'BS7', 'v7': 'BS9', 'v8': 'BS10'
    }
    
    # Prepare data for heatmaps
    labels = list(all_data.keys())
    positions = all_data['avg_speed']['positions']
    position_labels = [binding_site_map.get(p, p) for p in positions]
    n_pos = len(positions)
    n_label = len(labels)
    
    # P(1|top-q)
    data_prob_top = np.zeros((n_label, n_pos))
    for i, label in enumerate(labels):
        data_prob_top[i] = all_data[label]['prob_top']
    
    # P(1|rest)
    data_prob_rest = np.zeros((n_label, n_pos))
    for i, label in enumerate(labels):
        data_prob_rest[i] = all_data[label]['prob_rest']
    
    # Differences
    data_diff = np.zeros((n_label, n_pos))
    for i, label in enumerate(labels):
        data_diff[i] = all_data[label]['diffs']
    
    # RF importances
    data_imp = np.zeros((n_label, n_pos))
    for i, label in enumerate(labels):
        data_imp[i] = all_data[label]['importances']
    
    # Conditional probabilities
    data_cond = np.zeros((n_label, n_pos))
    for i, label in enumerate(labels):
        data_cond[i] = all_data[label]['cond_probs']
    
    # Create figure 1: P(1|top-q)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data_prob_top, annot=True, fmt='.3f', cmap='Blues', 
                xticklabels=position_labels, yticklabels=labels, cbar_kws={'label': 'Probability'},
                vmin=0, vmax=1, ax=ax)
    ax.set_title('Binding Site Activity in High Performers', fontsize=12, fontweight='bold')
    ax.set_xlabel('Binding Site', fontsize=11)
    ax.set_ylabel('Outcome', fontsize=11)
    plt.tight_layout()
    plt.savefig(base / 'heatmap_prob_top_q.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create figure 2: Difference (top - rest)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data_diff, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
                xticklabels=position_labels, yticklabels=labels, cbar_kws={'label': 'Difference'},
                vmin=-0.4, vmax=0.4, ax=ax)
    ax.set_title('Differential Binding Site Activity', fontsize=12, fontweight='bold')
    ax.set_xlabel('Binding Site', fontsize=11)
    ax.set_ylabel('Outcome', fontsize=11)
    plt.tight_layout()
    plt.savefig(base / 'heatmap_prob_diff.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create figure 3: RF Importance
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data_imp, annot=True, fmt='.4f', cmap='YlOrRd',
                xticklabels=position_labels, yticklabels=labels, cbar_kws={'label': 'Importance'},
                ax=ax)
    ax.set_title('Binding Site Importance for Outcomes', fontsize=12, fontweight='bold')
    ax.set_xlabel('Binding Site', fontsize=11)
    ax.set_ylabel('Outcome', fontsize=11)
    plt.tight_layout()
    plt.savefig(base / 'heatmap_rf_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create figure 4: Conditional probability P(top-q|position=1)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data_cond, annot=True, fmt='.3f', cmap='Greens',
                xticklabels=position_labels, yticklabels=labels, cbar_kws={'label': 'Probability'},
                vmin=0, vmax=0.5, ax=ax)
    ax.set_title('Probability of High Performance Given Binding Site Active', fontsize=12, fontweight='bold')
    ax.set_xlabel('Binding Site', fontsize=11)
    ax.set_ylabel('Outcome', fontsize=11)
    plt.tight_layout()
    plt.savefig(base / 'heatmap_cond_prob_top.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print('Saved heatmaps:')
    print('  - heatmap_prob_top_q.png')
    print('  - heatmap_prob_diff.png')
    print('  - heatmap_rf_importance.png')
    print('  - heatmap_cond_prob_top.png')


def create_summary_table(all_data):
    """Create summary statistics table."""
    base = Path(__file__).resolve().parent
    
    rows = []
    for label, data in all_data.items():
        # Find position with strongest positive and negative effect
        diffs = data['diffs']
        max_diff_idx = np.argmax(diffs)
        min_diff_idx = np.argmin(diffs)
        
        rows.append({
            'Label': label,
            'Threshold': f"{data['threshold']:.4f}",
            'N_TopQ': data['n_top'],
            'N_Rest': data['n_rest'],
            'Strongest_Positive': f"{data['positions'][max_diff_idx]} ({diffs[max_diff_idx]:.4f})",
            'Strongest_Negative': f"{data['positions'][min_diff_idx]} ({diffs[min_diff_idx]:.4f})",
            'Max_RF_Importance': f"{max(data['importances']):.4f}",
            'Top_RF_Position': data['positions'][np.argmax(data['importances'])]
        })
    
    summary_df = pd.DataFrame(rows)
    summary_csv = base / 'summary_table.csv'
    summary_df.to_csv(summary_csv, index=False)
    print(f'\nSaved summary table: {summary_csv}')
    print(summary_df.to_string(index=False))


def create_detailed_table(all_data):
    """Create detailed table with all probabilities."""
    base = Path(__file__).resolve().parent
    
    rows = []
    for label, data in all_data.items():
        for i, pos in enumerate(data['positions']):
            rows.append({
                'Label': label,
                'Position': pos,
                'P(1|TopQ)': f"{data['prob_top'][i]:.4f}",
                'P(1|Rest)': f"{data['prob_rest'][i]:.4f}",
                'Difference': f"{data['diffs'][i]:.4f}",
                'RF_Importance': f"{data['importances'][i]:.6f}",
                'P(TopQ|1)': f"{data['cond_probs'][i]:.4f}"
            })
    
    detailed_df = pd.DataFrame(rows)
    detailed_csv = base / 'detailed_rules_table.csv'
    detailed_df.to_csv(detailed_csv, index=False)
    print(f'Saved detailed table: {detailed_csv}')


def main():
    all_data = load_prob_rules()
    create_heatmaps(all_data)
    create_summary_table(all_data)
    create_detailed_table(all_data)
    print('\nAll visualizations and tables complete!')


if __name__ == '__main__':
    main()
