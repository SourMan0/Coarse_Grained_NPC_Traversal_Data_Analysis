"""Shared data loading for the improved (honest) analysis.

All scripts here operate on the version-level table `average_speeds.csv`
(one row per binding-site configuration, metrics averaged over the cargo
molecules that entered the pore). The binding vector has 9 positions which
map to physical binding sites BS1-BS7, BS9, BS10.
"""
from pathlib import Path
import ast
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent          # repo root
OUT = Path(__file__).resolve().parent                  # improved_analysis/

# v0..v8  ->  physical binding-site labels (matches create_visualizations.py)
BS_NAMES = ['BS1', 'BS2', 'BS3', 'BS4', 'BS5', 'BS6', 'BS7', 'BS9', 'BS10']

TARGETS = ['avg_speed', 'strict_speed', 'hang', 'frac', 'num_in', 'num_out']
TARGET_LABELS = {
    'avg_speed': 'avg speed',
    'strict_speed': 'strict speed',
    'hang': 'hang-time frac',
    'frac': 'fraction traversed',
    'num_in': 'num entered',
    'num_out': 'num exited',
}


def load_version_data(csv_path=None):
    """Return (df, V) where df has clean metric columns and V is the (n,9) vector matrix.

    The empty-vector row (version 33, the de-duplicated configuration) is dropped.
    """
    csv_path = Path(csv_path) if csv_path else (BASE / 'average_speeds.csv')
    df = pd.read_csv(csv_path)
    df.columns = ['version', 'vec', 'avg_speed', 'strict_speed', 'hang', 'num_in', 'num_out']
    df['parsed'] = df['vec'].apply(ast.literal_eval)
    df = df[df['parsed'].apply(len) == 9].reset_index(drop=True)
    V = np.vstack(df['parsed'].values).astype(float)
    df['frac'] = np.where(df['num_in'] > 0, df['num_out'] / df['num_in'], 0.0)
    df['bind_count'] = V.sum(axis=1)
    return df, V
