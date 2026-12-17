#!/usr/bin/env python3
"""Create mediation visuals for binding sites -> avg_speed -> hang_time.

Outputs:
- mediation_bars.png : two-panel bar charts (predicted hang_time change, P(top|1))
- mediation_combined.png : combined heatmap-style figure
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

base = Path(__file__).resolve().parent
med_csv = base / 'mediation_pathway_summary.csv'
prob_txt = base / 'prob_rules_hang_time.txt'

if not med_csv.exists():
    raise SystemExit('mediation_pathway_summary.csv not found')

med = pd.read_csv(med_csv)

# Parse prob_rules_hang_time.txt to get P(top|1) per position
prob_map = {}
if prob_txt.exists():
    with open(prob_txt) as fh:
        lines = fh.readlines()
    for line in lines:
        if line.strip().startswith('v'):
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 6:
                pos = parts[0]
                p_top_given_1 = float(parts[5])
                prob_map[pos] = p_top_given_1
else:
    # fallback: empty
    for pos in med['Position']:
        prob_map[pos] = 0.0

med['P_top_given_1'] = med['Position'].map(prob_map).fillna(0.0)
# Convert Predicted_hang_time_change to numeric if necessary
med['Predicted_hang_time_change'] = pd.to_numeric(med['Predicted_hang_time_change'], errors='coerce')

# Sort positions in natural order
med['pos_idx'] = med['Position'].str.extract('v(\d+)').astype(int)
med = med.sort_values('pos_idx')
positions = med['Position'].tolist()

# Plot 1: predicted hang_time change per position
# Use a custom color palette: negative (reduces hang_time) = green, positive (increases hang_time) = red
plt.figure(figsize=(10,4))
ax = plt.subplot(1,2,1)

# Create color list based on sign: negative=green (beneficial), positive=red (detrimental)
colors = ['green' if x < 0 else 'red' for x in med['Predicted_hang_time_change']]
ax.bar(range(len(med)), med['Predicted_hang_time_change'], color=colors, alpha=0.7, edgecolor='black', linewidth=1)
ax.set_xticks(range(len(med)))
ax.set_xticklabels(positions)
ax.set_title('Predicted Δhang_time via avg_speed pathway\n(green=faster, red=slower)', fontweight='bold')
ax.set_ylabel('Δhang_time')
ax.set_xlabel('Binding Site Position')
ax.axhline(0, color='k', linewidth=0.8)

# Plot 2: P(top|1) per position
ax2 = plt.subplot(1,2,2)
sns.barplot(x='Position', y='P_top_given_1', data=med, palette='Greens')
ax2.set_title('P(top-quartile hang_time | position=1)')
ax2.set_ylabel('P(top|1)')

plt.tight_layout()
plt.savefig(base / 'mediation_bars.png', dpi=300, bbox_inches='tight')
plt.close()

# Combined heatmap: show Predicted_hang_time_change as color and annotate with P(top|1)
# Use RdYlGn (red=bad/slow, yellow=neutral, green=good/fast) for intuitive interpretation
import numpy as np
fig, ax = plt.subplots(figsize=(8,2))
vals = med['Predicted_hang_time_change'].values.reshape(1,-1)
sns.heatmap(vals, cmap='RdYlGn_r', center=0, annot=np.round(med['P_top_given_1'].values.reshape(1,-1),3), fmt='.3f',
            xticklabels=positions, yticklabels=['hang_time'], cbar_kws={'label':'Predicted Δhang_time\n(green=faster, red=slower)'}, ax=ax)
ax.set_title('Mediation: Predicted Δhang_time (annotated with P(top|1))', fontweight='bold')
plt.tight_layout()
plt.savefig(base / 'mediation_combined.png', dpi=300, bbox_inches='tight')
plt.close()

print('Saved mediation_bars.png and mediation_combined.png')
