# Improved analysis (honest, cross-validated)

This folder is a self-contained re-analysis of the binding-site → pore-transport
data. It does **not** modify any existing file. It exists because the original
modeling pipeline has three problems that together overstate the conclusions:

1. **Hand-typed results.** `summarize_modeling.py` / `modeling_results_summary.csv`
   contain R² values written in as literals, not computed from any run.
2. **In-sample evaluation.** `identify_high_hangtime_sites.py`,
   `generate_rules_and_top10.py`, and `extract_probabilistic_rules.py` all do
   `rf.fit(X, y); rf.predict(X)` — scoring on the training rows. The "top-10"
   rankings and RF importances are memorization.
3. **Wrong tool for a clean design.** The experiment is (near) balanced — every
   site is active in 63.3% of configurations, inter-site |corr| ≤ 0.09 — so a
   plain OLS main-effects model with proper inference is more honest and more
   interpretable than feature importances off an overfit forest.

## How to run

```bash
cd improved_analysis
python3 01_model_evaluation.py      # honest CV R² for every outcome
python3 02_binding_site_effects.py  # per-site effects + CIs + FDR (slow: bootstrap/perm)
python3 03_variance_decomposition.py # molecule-level: is aggregation hiding signal?
```

Dependencies: numpy, pandas, scipy, scikit-learn, matplotlib. **No seaborn /
statsmodels** (the original `create_visualizations.py` imports seaborn, which is
not installed in this environment, so those figures can't currently be rebuilt).

## What the data actually shows

**Binding sites control how many cargo are captured into and through the pore —
a dose-like effect dominated by BS9 — but have no measurable effect on
per-molecule transit speed or hang time.**

### 1. Honest cross-validated performance (`fig_cv_r2.png`, `honest_modeling_results.csv`)
RepeatedKFold (5×10), R² vs a mean-only null:

| Outcome | Best honest CV R² | Verdict |
|---|---|---|
| num_entered | ≈ 0.37 | **real, robust signal** |
| num_exited | ≈ 0.10 | weak but present |
| avg_speed / strict_speed | ≈ 0 to −0.1 | no signal |
| hang_time / fraction_traversed | ≈ 0 to −0.2 | no signal |

(Compare to the hand-typed `modeling_results_summary.csv`, which claims 0.22 for
avg_speed, 0.07 for hang_time, 0.54/0.48 for entered/exited.)

### 2. Per-site effects (`fig_effects_heatmap.png`, `fig_num_entered_effects.png`, `binding_site_effects.csv`)
OLS main effects, 95% bootstrap CIs, Benjamini-Hochberg FDR, permutation p-values.
Sites significantly increasing **pore entry** (q<0.10):
**BS9 (+4.8), BS3 (+3.0), BS6 (+2.4), BS4 (+2.1), BS7 (+1.6), BS2 (+1.6), BS5 (+1.1), BS10 (+1.1)**.
For **traversal (num_exited)**: BS9, BS7, BS6, BS5, BS3.
For speed / hang time: essentially nothing survives correction (only BS10 weakly
lowers avg_speed), and precision-weighted WLS doesn't change that.

### 3. It's identity, not just count (`count_vs_identity.csv`)
num_entered ~ raw site count: R² = 0.21. num_entered ~ the 9 individual sites:
R² = 0.44 (F(8,249)=13.2, p≈8e-16). So *which* sites are present matters well
beyond *how many* — BS9 especially.

### 4. The null results are real, not an averaging artifact (`fig_variance_decomp.png`, `variance_decomposition.csv`)
Reconstructing per-molecule speed/hang from `importantVals.csv` (7,097 entered
molecules) and decomposing variance: the **between-version ICC ceiling ≈ 0.00**
for hang time, avg_speed, and strict_speed. Almost all variation is
molecule-to-molecule noise at fixed binding sites, so no model of the
configuration — however fancy — can predict per-molecule speed or hang time.
The small in-sample R² the forests reported is fitting noise in the version means.

### 5. Should the raw z(t) trajectories be expanded? (`04_positional_prescreen.py`, `fig_prescreen.png`)
Before committing to a terabyte-scale expansion of the archived trajectories, we
pre-screened the two positional/kinetic proxies already in `importantVals.csv`:
**maxZ** (penetration depth) and **n_events** (number of pore re-engagements).
Both have molecule-level **ICC ≈ 0.00** and **negative** out-of-sample R² from the
binding vector — i.e. they behave exactly like speed/hang. The positive control
(num_entered) correctly lands at R²≈0.37 in the same test, so the machinery does
detect signal when it exists. **Verdict: the full z(t) expansion is very unlikely
to pay off; the configuration imprints on capture, not on position/engagement.**

## Bottom line for the write-up
The defensible story is about **capture/throughput**, not kinetics: binding
sites recruit more cargo into and through the pore (BS9-dominant, additive, no
meaningful interactions — linear OLS matches the tuned forest), while transit
speed and hang time are governed by factors outside the binding configuration.
The existing `hang_time` rules, `mediation_*`, and speed `top10_*` outputs are
built on outcomes with no out-of-sample signal and should not be interpreted.
