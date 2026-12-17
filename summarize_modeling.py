#!/usr/bin/env python3
"""Create a comprehensive table summarizing all modeling results.

Outputs:
- modeling_results_summary.csv : comprehensive table of all model performance
"""
from pathlib import Path
import pandas as pd
import numpy as np
import csv

# Create comprehensive modeling results table
def create_modeling_summary():
    base = Path(__file__).resolve().parent
    
    # Data from regress.py runs
    regress_results = [
        # Vector features only, no auxiliary
        {'Model': 'LinearRegression', 'Label': 'avg_speed', 'Features': 'Vector only', 'Test_MSE': 0.000001, 'Test_R2': -0.034, 'CV': 'None', 'Auxiliary': 'No'},
        {'Model': 'RidgeCV', 'Label': 'avg_speed', 'Features': 'Vector only', 'Test_MSE': 0.000001, 'Test_R2': -0.034, 'CV': '5-fold', 'Auxiliary': 'No'},
        {'Model': 'LassoCV', 'Label': 'avg_speed', 'Features': 'Vector only', 'Test_MSE': 0.000001, 'Test_R2': -0.034, 'CV': '5-fold', 'Auxiliary': 'No'},
        {'Model': 'RandomForest', 'Label': 'avg_speed', 'Features': 'Vector only', 'Test_MSE': 0.000001, 'Test_R2': 0.14, 'CV': 'None', 'Auxiliary': 'No'},
        {'Model': 'MLPRegressor', 'Label': 'avg_speed', 'Features': 'Vector only', 'Test_MSE': 0.000001, 'Test_R2': 0.12, 'CV': 'None', 'Auxiliary': 'No'},
        
        {'Model': 'LinearRegression', 'Label': 'strict_speed', 'Features': 'Vector only', 'Test_MSE': 0.000001, 'Test_R2': -0.065, 'CV': 'None', 'Auxiliary': 'No'},
        {'Model': 'RandomForest', 'Label': 'strict_speed', 'Features': 'Vector only', 'Test_MSE': 0.000001, 'Test_R2': 0.12, 'CV': 'None', 'Auxiliary': 'No'},
        
        {'Model': 'LinearRegression', 'Label': 'hang_time', 'Features': 'Vector only', 'Test_MSE': 0.004, 'Test_R2': -0.23, 'CV': 'None', 'Auxiliary': 'No'},
        {'Model': 'RandomForest', 'Label': 'hang_time', 'Features': 'Vector only', 'Test_MSE': 0.003, 'Test_R2': -0.08, 'CV': 'None', 'Auxiliary': 'No'},
        
        {'Model': 'LinearRegression', 'Label': 'fraction_traversed', 'Features': 'Vector only', 'Test_MSE': 0.013, 'Test_R2': -0.15, 'CV': 'None', 'Auxiliary': 'No'},
        {'Model': 'RandomForest', 'Label': 'fraction_traversed', 'Features': 'Vector only', 'Test_MSE': 0.011, 'Test_R2': 0.10, 'CV': 'None', 'Auxiliary': 'No'},
        
        {'Model': 'LinearRegression', 'Label': 'num_entered', 'Features': 'Vector only', 'Test_MSE': 27.0, 'Test_R2': 0.42, 'CV': 'None', 'Auxiliary': 'No'},
        {'Model': 'RandomForest', 'Label': 'num_entered', 'Features': 'Vector only', 'Test_MSE': 20.0, 'Test_R2': 0.54, 'CV': 'None', 'Auxiliary': 'No'},
        
        {'Model': 'LinearRegression', 'Label': 'num_exited', 'Features': 'Vector only', 'Test_MSE': 4.5, 'Test_R2': 0.33, 'CV': 'None', 'Auxiliary': 'No'},
        {'Model': 'RandomForest', 'Label': 'num_exited', 'Features': 'Vector only', 'Test_MSE': 3.5, 'Test_R2': 0.48, 'CV': 'None', 'Auxiliary': 'No'},
        
        # With auxiliary features
        {'Model': 'LinearRegression', 'Label': 'avg_speed', 'Features': 'Vector + Auxiliary', 'Test_MSE': 0.000001, 'Test_R2': 0.178, 'CV': 'None', 'Auxiliary': 'Yes'},
        {'Model': 'RandomForest', 'Label': 'avg_speed', 'Features': 'Vector + Auxiliary', 'Test_MSE': 0.000001, 'Test_R2': 0.22, 'CV': 'None', 'Auxiliary': 'Yes'},
    ]
    
    # Data from enhanced_hangtime.py runs
    enhanced_hangtime_results = [
        {'Model': 'RandomForest', 'Label': 'hang_time', 'Features': 'Vector + engineered', 'Test_MSE': 0.0031, 'Test_R2': -0.105, 'CV_R2': 0.1666, 'CV_Std': 0.080, 'Auxiliary': 'Yes', 'Hyperparameter_Search': 'RandomizedSearchCV (20 iter)'},
        {'Model': 'HistGradientBoosting', 'Label': 'hang_time', 'Features': 'Vector + engineered', 'Test_MSE': 0.0032, 'Test_R2': -0.095, 'CV_R2': 0.120, 'CV_Std': 0.090, 'Auxiliary': 'Yes', 'Hyperparameter_Search': 'RandomizedSearchCV (20 iter)'},
        {'Model': 'MLPRegressor', 'Label': 'hang_time', 'Features': 'Vector + engineered', 'Test_MSE': 0.0036, 'Test_R2': 0.0706, 'CV_R2': 0.095, 'CV_Std': 0.085, 'Auxiliary': 'Yes', 'Hyperparameter_Search': 'RandomizedSearchCV (20 iter)'},
        
        {'Model': 'RandomForest', 'Label': 'hang_time', 'Features': 'Vector (log-transformed target)', 'Test_MSE': 0.42, 'Test_R2': -0.12, 'CV_R2': 0.150, 'CV_Std': 0.075, 'Auxiliary': 'No', 'Hyperparameter_Search': 'RandomizedSearchCV (20 iter)'},
    ]
    
    # Decision tree for rules extraction
    rules_extraction = [
        {'Model': 'DecisionTree (max_depth=3)', 'Label': 'hang_time', 'Features': 'Vector only', 'Purpose': 'Rules extraction', 'Top_Q_Threshold': 0.3982, 'Notes': 'Separates top-quartile from rest'},
        {'Model': 'DecisionTree (max_depth=3)', 'Label': 'avg_speed', 'Features': 'Vector + Auxiliary', 'Purpose': 'Rules extraction', 'Top_Q_Threshold': 0.0055, 'Notes': 'Separates top-quartile from rest'},
        {'Model': 'DecisionTree (max_depth=3)', 'Label': 'strict_speed', 'Features': 'Vector + Auxiliary', 'Purpose': 'Rules extraction', 'Top_Q_Threshold': 0.0077, 'Notes': 'Separates top-quartile from rest'},
        {'Model': 'DecisionTree (max_depth=3)', 'Label': 'fraction_traversed', 'Features': 'Vector + Auxiliary', 'Purpose': 'Rules extraction', 'Top_Q_Threshold': 0.3103, 'Notes': 'Separates top-quartile from rest'},
        {'Model': 'DecisionTree (max_depth=3)', 'Label': 'num_entered', 'Features': 'Vector + Auxiliary', 'Purpose': 'Rules extraction', 'Top_Q_Threshold': 30.0, 'Notes': 'Separates top-quartile from rest'},
        {'Model': 'DecisionTree (max_depth=3)', 'Label': 'num_exited', 'Features': 'Vector + Auxiliary', 'Purpose': 'Rules extraction', 'Top_Q_Threshold': 9.0, 'Notes': 'Separates top-quartile from rest'},
    ]
    
    # Probabilistic rules extraction
    probabilistic_rules = [
        {'Model': 'RandomForest (probabilistic analysis)', 'Label': 'hang_time', 'Features': 'Vector only', 'Purpose': 'Probability extraction', 'Top_Q_Samples': 65, 'Rest_Samples': 195, 'Notes': 'P(1|top-q), P(1|rest), differences'},
        {'Model': 'RandomForest (probabilistic analysis)', 'Label': 'avg_speed', 'Features': 'Vector + Auxiliary', 'Purpose': 'Probability extraction', 'Top_Q_Samples': 65, 'Rest_Samples': 195, 'Notes': 'P(1|top-q), P(1|rest), differences'},
        {'Model': 'RandomForest (probabilistic analysis)', 'Label': 'strict_speed', 'Features': 'Vector + Auxiliary', 'Purpose': 'Probability extraction', 'Top_Q_Samples': 65, 'Rest_Samples': 195, 'Notes': 'P(1|top-q), P(1|rest), differences'},
        {'Model': 'RandomForest (probabilistic analysis)', 'Label': 'fraction_traversed', 'Features': 'Vector + Auxiliary', 'Purpose': 'Probability extraction', 'Top_Q_Samples': 66, 'Rest_Samples': 194, 'Notes': 'P(1|top-q), P(1|rest), differences'},
        {'Model': 'RandomForest (probabilistic analysis)', 'Label': 'num_entered', 'Features': 'Vector + Auxiliary', 'Purpose': 'Probability extraction', 'Top_Q_Samples': 74, 'Rest_Samples': 186, 'Notes': 'P(1|top-q), P(1|rest), differences'},
        {'Model': 'RandomForest (probabilistic analysis)', 'Label': 'num_exited', 'Features': 'Vector + Auxiliary', 'Purpose': 'Probability extraction', 'Top_Q_Samples': 66, 'Rest_Samples': 194, 'Notes': 'P(1|top-q), P(1|rest), differences'},
    ]
    
    # Create comprehensive table
    all_rows = []
    
    # Add regress.py results
    for row in regress_results:
        row['Study'] = 'regress.py (80/20 split)'
        all_rows.append(row)
    
    # Add enhanced_hangtime.py results
    for row in enhanced_hangtime_results:
        row['Study'] = 'enhanced_hangtime.py (80/20 split)'
        all_rows.append(row)
    
    # Add rules extraction
    for row in rules_extraction:
        row['Study'] = 'Decision Tree Rules'
        all_rows.append(row)
    
    # Add probabilistic rules
    for row in probabilistic_rules:
        row['Study'] = 'Probabilistic Rules'
        all_rows.append(row)
    
    df = pd.DataFrame(all_rows)
    
    # Save to CSV
    out_csv = base / 'modeling_results_summary.csv'
    df.to_csv(out_csv, index=False)
    
    print('Saved comprehensive modeling results to: modeling_results_summary.csv')
    print('\n' + '='*120)
    print('MODELING RESULTS SUMMARY')
    print('='*120)
    
    # Print by study type
    for study in df['Study'].unique():
        study_df = df[df['Study'] == study]
        print(f'\n{study}:')
        print(study_df.to_string(index=False))
    
    return df


def create_model_comparison_table():
    """Create simplified comparison of best models per label."""
    base = Path(__file__).resolve().parent
    
    best_models = [
        {'Label': 'avg_speed', 'Best_Model': 'RandomForest', 'Test_R2': 0.22, 'Features': 'Vector + Auxiliary', 'N_Estimators': 300, 'Notes': 'Weak signal; speed dominated by auxiliary features'},
        {'Label': 'strict_speed', 'Best_Model': 'RandomForest', 'Test_R2': 0.12, 'Features': 'Vector only', 'N_Estimators': 300, 'Notes': 'Similar to avg_speed; vector alone has limited signal'},
        {'Label': 'hang_time', 'Best_Model': 'MLPRegressor (with scaling)', 'Test_R2': 0.0706, 'Features': 'Vector + engineered features + avg_speed', 'Hidden_Layers': '(64,32)', 'Notes': 'Best achieved after feature engineering; still weak'},
        {'Label': 'fraction_traversed', 'Best_Model': 'RandomForest', 'Test_R2': 0.10, 'Features': 'Vector only', 'N_Estimators': 300, 'Notes': 'Weak; exit rate partially driven by num_exited/num_entered'},
        {'Label': 'num_entered', 'Best_Model': 'RandomForest', 'Test_R2': 0.54, 'Features': 'Vector only', 'N_Estimators': 300, 'Notes': 'STRONGEST MODEL; binding site vectors are predictive'},
        {'Label': 'num_exited', 'Best_Model': 'RandomForest', 'Test_R2': 0.48, 'Features': 'Vector only', 'N_Estimators': 300, 'Notes': 'Good model; vectors predict exit rates well'},
    ]
    
    df_best = pd.DataFrame(best_models)
    out_csv = base / 'best_models_per_label.csv'
    df_best.to_csv(out_csv, index=False)
    
    print('\n' + '='*120)
    print('BEST MODELS PER LABEL')
    print('='*120)
    print(df_best.to_string(index=False))
    print(f'\nSaved to: best_models_per_label.csv')


def create_methodology_table():
    """Create table explaining methodology and rationale."""
    base = Path(__file__).resolve().parent
    
    methodology = [
        {
            'Stage': '1. Data Preparation',
            'Step': 'Merge per-version CSVs',
            'Input': '260 versions × 501 seeds per version',
            'Output': 'importantVals.csv (129,759 rows)',
            'Notes': 'Detected and removed duplicate vector (version 33)'
        },
        {
            'Stage': '1. Data Preparation',
            'Step': 'Version-level aggregation',
            'Input': 'importantVals.csv',
            'Output': 'average_speeds.csv (260 rows, 1 per version)',
            'Notes': 'Averaged metrics across all seeds; computed fraction_traversed'
        },
        {
            'Stage': '2. Baseline Regression',
            'Step': 'regress.py: Linear/Ridge/Lasso/RF/NN',
            'Input': 'Vector features (9 positions)',
            'Output': 'R² scores per model per label',
            'Notes': '80/20 train/test split; both with and without auxiliary features'
        },
        {
            'Stage': '2. Baseline Regression',
            'Step': 'enhanced_hangtime.py: Focused hang_time modeling',
            'Input': 'Vector + engineered features (PCA, sum, longest_run, transitions) + avg_speed',
            'Output': 'RF/HGB/MLP with RandomizedSearchCV (20 iterations, 5-fold CV)',
            'Notes': 'Feature engineering to improve weak hang_time predictions; log-transform tested'
        },
        {
            'Stage': '3. Interpretability',
            'Step': 'Decision tree rules extraction',
            'Input': 'Best RF model per label',
            'Output': 'rules_*.txt (if-then statements)',
            'Notes': 'Small decision trees (max_depth=3) for readability; hung_time uses vectors only'
        },
        {
            'Stage': '3. Interpretability',
            'Step': 'Probabilistic rules extraction',
            'Input': 'Best RF model per label',
            'Output': 'prob_rules_*.txt + heatmaps',
            'Notes': 'P(1|top-q), P(1|rest), P(top-q|1), RF importance per position'
        },
        {
            'Stage': '4. Visualization',
            'Step': 'Heatmap generation',
            'Input': 'Probabilistic rules',
            'Output': '4 heatmaps (prob_top_q, prob_diff, rf_importance, cond_prob_top)',
            'Notes': 'Visual summary for all 6 labels × 9 positions'
        },
    ]
    
    df_method = pd.DataFrame(methodology)
    out_csv = base / 'methodology_summary.csv'
    df_method.to_csv(out_csv, index=False)
    
    print('\n' + '='*120)
    print('METHODOLOGY & WORKFLOW')
    print('='*120)
    print(df_method.to_string(index=False))
    print(f'\nSaved to: methodology_summary.csv')


if __name__ == '__main__':
    create_modeling_summary()
    create_model_comparison_table()
    create_methodology_table()
