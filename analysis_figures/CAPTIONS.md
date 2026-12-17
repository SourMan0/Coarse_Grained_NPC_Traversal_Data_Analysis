# Figures

Three main figures carry the narrative ("what is predictable → which sites →
why the negatives are real"); the supplementary figures are grouped below by the
claim each one supports. All are regenerable from the matching script in
`../improved_analysis/`. Folder numbers are organizational — renumber freely to
match your manuscript order.

Binding sites map v0–v8 → BS1–BS7, BS9, BS10. Outcomes: avg_speed, strict_speed,
hang-time fraction, fraction_traversed, num_entered, num_exited.

## Main figures

| File | Shows | Source |
|---|---|---|
| `01_cv_r2_all_outcomes.png` | **What is predictable.** Cross-validated R² (5×10 CV) for all 6 outcomes across 4 models vs a mean-null. Only num_entered (~0.37) and num_exited (~0.10) beat the null; transit kinetics sit at/below 0. | `01_model_evaluation.py` |
| `02_binding_site_effects_heatmap.png` | **Which sites.** Standardized per-site OLS effects (β ÷ SD), 6 outcomes × 9 sites, FDR-significant cells starred. num_entered/num_exited rows light up (BS9 hottest); kinetic rows pale. | `02_binding_site_effects.py` |
| `03_transit_kinetics_null.png` | **No kinetic effect (the negative result).** (A) All-configuration test: molecule-level ICC ceiling ≈ 0 for speed/hang. (B,C) Illustration: even BS9 leaves the raw per-molecule speed/hang distributions unchanged (KS p=0.18/0.12). Panel A is the evidence; B–C illustrate. | `10_combined_null_figure.py` |

## Claim → figure map

| Claim | Main | Supplementary |
|---|---|---|
| **1. Binding sites control pore capture** (num_entered; BS9-dominant, additive, identity > count) | Fig 1 (predictable), Fig 2 (num_entered row + per-site coefficients) | S1 (raw BS9 + identity-beyond-count), S2 (out-of-sample fit), S3 (OLS validity), S7 (count baseline) |
| **2. Weaker effect on traversal; BS9/BS7 aid translocation, others capture-only** | Fig 1 (num_exited), Fig 2 (num_exited row) | S4 (capture-vs-translocation model) |
| **3. No effect on transit kinetics** (speed/hang) — a real ceiling | Fig 1 (kinetic bars ≤0), Fig 3 (raw overlap + ICC≈0), Fig 2 (pale kinetic rows) | S5 (trajectory expansion unwarranted) |
| **4. Exception: BS10 tentative small speed reduction** | — | S6 (BS10 speed distributions) |

## Supplementary figures (grouped by claim)

**Claim 1 — pore capture**
| File | What it shows | Source |
|---|---|---|
| `S1_bs9_capture_raw.png` | Raw data behind the headline. (A) num_entered for BS9-off vs BS9-on (Welch t=8.4, p≈9e-15; raw Δ=+3.8, 25.0→28.8 cargo). (B) num_entered vs active-site count split by BS9 — BS9-on sits above at every count (identity beyond count). | `06_raw_and_fit_figures.py` |
| `S2_num_entered_predicted_vs_actual.png` | Honest out-of-sample fit: 5-fold CV predictions vs actual (Ridge), CV R²=0.39, r=0.63. | `06_raw_and_fit_figures.py` |
| `S3_num_entered_ols_diagnostics.png` | OLS assumption check: residuals-vs-fitted (flat) and normal Q-Q (Shapiro W=0.997, p=0.90). Justifies the linear main-effects model. | `07_supplementary_figures.py` |
| `S7_count_baseline.png` | Count-only baseline: total attraction (number of active sites, 2–9) vs each metric. Capture metrics slope up (num_entered r=+0.45, num_exited r=+0.27); kinetic metrics are flat (avg/strict speed, hang all r≈0.00). The simplest predictor already separates capture from kinetics, and motivates the identity-vs-count F-test. | `12_count_baseline.py` |

**Claim 2 — traversal / capture vs translocation**
| File | What it shows | Source |
|---|---|---|
| `S4_traversal_model.png` | `num_exited ~ num_entered + sites`. (A) Entry-adjusted coefficients: only BS9 (q=0.025) and BS7 (q=0.044) aid traversal beyond boosting entry; recruitment sites collapse to ~0. (B) CV R²: adding all sites *hurts* (0.18→0.16), adding only BS7+BS9 *helps* (0.18→0.21). Post-hoc/exploratory. | `09_traversal_model.py` |

**Claim 3 — no kinetic effect (the negative result)**
(the raw BS9 distribution overlap is folded into main Fig 3, panels B–C)
| File | What it shows | Source |
|---|---|---|
| `S5_trajectory_expansion_prescreen.png` | Pre-screen deciding whether to expand raw z(t) trajectories: penetration depth and re-engagement count both ICC≈0 / negative CV R², num_entered control ≈0.37. Verdict: not worth expanding — the null is final. | `04_positional_prescreen.py` |

**Claim 4 — the BS10 exception**
| File | What it shows | Source |
|---|---|---|
| `S6_bs10_speed_distributions.png` | Exploratory: BS10 lowers mean speed (−11%/−7%) and is permutation-significant (p=0.003/0.014), but distributions overlap heavily (KS p=0.17/0.35) and out-of-sample R²≈0.01. Tentative, not established. | `08_bs10_speed.py` |

Underlying numbers are in the CSVs alongside the scripts (`honest_modeling_results.csv`,
`binding_site_effects.csv` — full per-site raw coefficients + CIs, `count_vs_identity.csv`,
`variance_decomposition.csv`, `prescreen_*.csv`). The `*` in the Fig 2 heatmap = FDR q < 0.10.
