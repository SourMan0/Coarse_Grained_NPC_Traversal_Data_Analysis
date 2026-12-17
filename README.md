# enhancedCargoInfo

Analysis of how the binding sites on importin-β (Kap-β1) affect its
transport through a coarse-grained nuclear pore complex (NPC).

Coarse-grained Brownian dynamics simulations (run elsewhere, in the lab's
simulation code) produced trajectories of a 175-bead importin-β moving
through 16 FG-Nup polymer chains. Each **configuration** switches a subset of
the 9 modeled binding sites (BS1–BS7, BS9, BS10; BS8 excluded for weak
experimental evidence) between "sticky" and inert. This repository holds the
**downstream statistical analysis** of those trajectories and the figures built
from it.

Design: **259 configurations × 501 seeds = 129,759 simulations** of 20 µs each.
Configuration coverage is complete for 5–9 active sites (126/84/36/9/1), plus
single stragglers at 4 and 2 active sites.

## Headline result

> Binding sites control **how many cargo are captured into and through the
> pore** — a dose-like effect dominated by **BS9** — but have **no measurable
> effect on per-molecule transit speed or hang time.**

Honest (cross-validated, 5 folds × 10 repeats) performance against a mean-only
null, from `improved_analysis/honest_modeling_results.csv`:

| Outcome | Best CV R² | Verdict |
|---|---|---|
| num_entered | ≈ 0.37 | real, robust signal |
| num_exited | ≈ 0.10 | weak but present |
| fraction traversed | ≈ 0 to −0.05 | no signal |
| avg_speed / strict_speed | ≈ 0 to −0.11 | no signal |
| hang-time fraction | ≈ 0 to −0.21 | no signal |

Two supporting points: it is site **identity**, not just site **count**
(`num_entered ~ count` gives R² = 0.21, `~ the 9 individual sites` gives 0.44,
F(8,249) = 13.2, p ≈ 8e-16); and the kinetic null is a real ceiling, not a
modeling failure — the molecule-level ICC for speed and hang time is ≈ 0, so
configuration accounts for essentially none of their variance.

## Layout

| Path | What it is |
|---|---|
| `improved_analysis/` | **The analysis to trust.** Self-contained, cross-validated re-analysis: 11 numbered scripts, their CSV outputs, and their figures. Has its own README with per-script detail. |
| `analysis_figures/` | Publication figure set selected from the above: 3 main figures + 7 supplementary, with `CAPTIONS.md` giving a caption and a claim→figure map for each. |
| `average_speeds.csv` | Version-level table (259 rows): binding vector + averaged metrics. The input every `improved_analysis/` script reads. |
| `importantVals.csv` | Per-trajectory raw metrics (~12.7 MB), the molecule-level source behind the ICC work. |
| `entry_exit_fractions*.csv` | Entry/exit counts per configuration, overall and positional. |
| `setupAndOldFiles/` | Data assembly and QC: combining the `importantVals` shards, de-duplicating configurations, validating binding vectors, finding missing runs. |
| *root `.py` scripts* | **Legacy pipeline — see the warning below.** |

Manuscript folders (`Coarse_Grained_Research_Paper/`, `Coarse_Grained_Paper_BJ/`,
`Biophysical_Journal_Template/`) are git-ignored; they live in Overleaf and are
only working copies here.

## Running the analysis

```bash
cd improved_analysis
python3 01_model_evaluation.py       # honest CV R² for every outcome
python3 02_binding_site_effects.py   # per-site OLS effects + bootstrap CIs + FDR (slow)
python3 03_variance_decomposition.py # molecule-level ICC: is aggregation hiding signal?
# 04, 06-12 cover the prescreen, raw-data figures, BS10, traversal, and the baselines
```

Dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`. No
seaborn or statsmodels — the root-level `create_visualizations.py` imports
seaborn, which is not installed, so those older figures cannot currently be
rebuilt.

Every script writes its outputs next to itself in `improved_analysis/`, so the
whole figure set is reproducible from `average_speeds.csv` alone.

## Warning about the root-level scripts

The `.py` files at the repository root are the **original** pipeline and their
reported numbers are not reliable. Three specific problems, which is why
`improved_analysis/` exists:

1. **Hand-typed results.** `summarize_modeling.py` and
   `modeling_results_summary.csv` contain R² literals that were written in, not
   computed from any run. They claim 0.22 for avg_speed and 0.07 for hang time;
   both are actually ≈ 0.
2. **In-sample evaluation.** `identify_high_hangtime_sites.py`,
   `generate_rules_and_top10.py`, and `extract_probabilistic_rules.py` all do
   `rf.fit(X, y); rf.predict(X)` — scoring on the training rows. The "top-10"
   rankings and RF importances are memorization, not findings.
3. **Wrong tool for the design.** The experiment is near-balanced (each site
   active in 63.3% of configurations, inter-site |r| ≤ 0.09), so OLS main
   effects with proper inference beat feature importances off an overfit forest
   on both honesty and interpretability.

They are kept for provenance. Derived files at the root
(`top10_*.csv`, `rules_*.txt`, `prob_rules_*`, `heatmap_*.png`,
`mediation_*`) inherit these problems — treat them as superseded.
