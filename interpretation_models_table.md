**Interpretation Models — RMSE and R²**

| Label | Unit | Interpretation Model | RMSE | R² |
|-------|------|----------------------|------|----|
| avg_speed | nm/ns | RandomForest | 0.001 | 0.22 |
| strict_speed | nm/ns | RandomForest | 0.001 | 0.12 |
| hang_time | fraction | MLPRegressor (64,32) | 0.060 | 0.0706 |
| fraction_traversed | proportion | RandomForest | 0.105 | 0.10 |
| num_entered | count | RandomForest | 4.472 | 0.54 |
| num_exited | count | RandomForest | 1.871 | 0.48 |

Notes:
- RMSE values were computed as the square root of Test_MSE entries in `modeling_results_summary.csv` where available.
- Best models per label come from `best_models_per_label.csv`.
 - Units are assigned based on variable names: `avg_speed` and `strict_speed` as `nm/ns`, `hang_time` expressed as the fraction `hang_time/(time_in_pore+hang_time)`, `fraction_traversed` as proportion, and `num_entered`/`num_exited` as counts. If you prefer different unit labels or wording, tell me and I'll update them.
