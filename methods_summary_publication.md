# Methods Summary

## Comprehensive Overview of Analytical Methods

| Phase | Method | Input Data | Outcomes Analyzed | Key Parameters | Purpose |
|-------|--------|-----------|-------------------|-----------------|---------|
| **Data Preparation** | Data Integration | 260 versions × 501 seeds | importantVals.csv (129,759 rows) | Duplicate detection (version 33 removed) | Merge per-version data; identify inconsistencies |
| **Data Preparation** | Version-level Aggregation | importantVals.csv | average_speeds.csv (260 rows) | Cross-seed averaging | Aggregate metrics across all seeds per version |
| **Data Preparation** | Feature Engineering | Raw metrics | fraction_traversed, position vectors | 9 binding site positions | Compute derived variables for analysis |
| **Baseline Regression** | Linear Regression | Vector (9 positions) | 6 outcomes (avg_speed, strict_speed, hang_time, fraction_traversed, num_entered, num_exited) | None | Establish linear baseline |
| **Baseline Regression** | Ridge Regression | Vector (9 positions) | 6 outcomes | 5-fold CV | L2-regularized baseline; prevent overfitting |
| **Baseline Regression** | LASSO Regression | Vector (9 positions) | 6 outcomes | 5-fold CV | L1-regularized baseline; feature selection |
| **Baseline Regression** | Random Forest | Vector (9 positions) + optional auxiliary | 6 outcomes | Default parameters | Non-linear baseline; feature importance |
| **Baseline Regression** | Neural Network (MLP) | Vector (9 positions) | 6 outcomes | Single hidden layer | Neural network baseline |
| **Enhanced Modeling** | Gradient Boosting (HGB) | Vector + engineered features | hang_time | RandomizedSearchCV (20 iter, 5-fold CV) | Improved hang_time prediction via boosting |
| **Enhanced Modeling** | Random Forest (Tuned) | Vector + engineered features | hang_time | RandomizedSearchCV (20 iter, 5-fold CV) | Tuned RF with feature engineering |
| **Enhanced Modeling** | MLP (Tuned) | Vector + engineered features | hang_time | RandomizedSearchCV (20 iter, 5-fold CV) | Tuned neural network with feature engineering |
| **Enhanced Modeling** | PCA + Log-transformation | Vector (log-transformed target) | hang_time | Dimensionality reduction | Alternative approach: address skewness |
| **Interpretability** | Decision Tree Rules (depth=3) | Best RF model per outcome | 6 outcomes | max_depth=3 | Extract interpretable if-then rules for readability |
| **Interpretability** | Probabilistic Rules Extraction | Best RF model per outcome | 6 outcomes | Leaf probability analysis | P(outcome=1\|top-q), P(outcome=1\|rest), differences |
| **Statistical Analysis** | Logistic Regression (Unadjusted) | Binding site v2 | hang_time (binary: top vs rest) | Top quartile threshold = 0.398 | Test direct association with v2 |
| **Statistical Analysis** | Logistic Regression (Adjusted) | v2 + avg_speed | hang_time (binary) | Mediation through avg_speed | Evaluate direct and indirect pathways |
| **Mediation Analysis** | Pathway Decomposition | Binding sites → avg_speed → hang_time | Direct and indirect effects | Pearson correlation, linear regression | Quantify mediation via avg_speed intermediate |
| **Visualization** | Heatmaps (Probabilistic Rules) | Probabilistic rules output | 4 heatmaps (prob_top_q, prob_diff, rf_importance, cond_prob_top) | 6 outcomes × 9 positions | Visual summary of prediction probabilities |
| **Visualization** | Mediation Pathway Plots | Mediation analysis results | Pathway diagrams + effect sizes | Direct/indirect effect comparison | Display pathway contributions |
| **Validation** | Train/Test Split | Full dataset (260 versions) | Test MSE, Test R² | 80/20 split | Evaluate generalization performance |
| **Validation** | Cross-Validation | Full dataset | CV R², CV Std Dev | 5-fold CV (for some models) | Robust performance estimation |

## Data Summary

| Entity | Count | Notes |
|--------|-------|-------|
| Simulation versions | 260 | Different parameter sets |
| Seeds per version | 501 | Stochastic replicates |
| Total trajectories | 129,759 | importantVals.csv rows |
| Binding site positions | 9 | Feature vector dimensions |
| Outcome variables | 6 | avg_speed, strict_speed, hang_time, fraction_traversed, num_entered, num_exited |
| Analysis timepoint | 1 | Version-level aggregated data |

## Key Feature Engineering Strategies

| Feature | Source | Purpose |
|---------|--------|---------|
| Vector (9 positions) | Raw binding site occupancy data | Primary input for all models |
| Auxiliary features | Derived statistics | Enhanced predictions for speed/traversal metrics |
| Engineered features (hang_time) | PCA, sum, longest_run, transitions | Address weak baseline hang_time predictions |
| log-transformed hang_time | Natural log of target | Alternative approach to address distributional skewness |
| Top quartile threshold | Outcome-specific percentiles | Discretize continuous outcomes for rule extraction and probabilistic analysis |

## Analysis Outputs Generated

| Output Type | Files | Purpose |
|------------|-------|---------|
| Regression Results | modeling_results_summary.csv | Consolidated model performance metrics |
| Decision Tree Rules | rules_*.txt (6 files) | Interpretable if-then statements per outcome |
| Probabilistic Rules | prob_rules_*.txt (6 files) | Conditional probabilities per outcome |
| Rule Summary | prob_rules_summary.csv, summary_rules_top10.csv | Aggregated rule statistics |
| Mediation Results | mediation_pathway_summary.csv, mediation_analysis_hangtime.txt | Pathway decomposition details |
| Visualizations | 4 heatmaps, mediation plots (PNG) | Publication-quality figures |
| Data Summaries | average_speeds.csv, top10_*.csv | Aggregated statistics by outcome |

## Statistical Rigor

- **Validation Strategy**: 80/20 train/test split with 5-fold cross-validation for hyperparameter tuning
- **Hyperparameter Search**: RandomizedSearchCV with 20 iterations for enhanced models
- **Significance Testing**: Logistic regression with z-statistics and p-values for mediation analysis
- **Multiple Outcomes**: Parallel analysis of 6 distinct cargo transport metrics
- **Reproducibility**: All analyses conducted on consistent 260-version dataset with fixed random seeds

---

**Generated**: February 16, 2026  
**Analysis Directory**: enhancedCargoInfo/
