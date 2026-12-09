# Run summary
Run: 20261028_140415
Casualties: 11,181; collisions: 7,206
Primary task: retrospective casualty-level KSI classification.
All four model families and the dummy are reported; model settings were selected inside training folds.
Cluster bootstrap replicates: 300; increase for a frozen manuscript run.
Mean LOMO AP (equal motorway weighting), Core:
- CatBoost: 0.3171
- Random Forest: 0.3163
- XGBoost: 0.3136
- Logistic Regression: 0.3107
- Dummy: 0.1467
Controlled companion: mean Mixed minus External AP across four road test sets:
- CatBoost: -0.0061
- Dummy: +0.0000
- Logistic Regression: -0.0036
- Random Forest: -0.0004
- XGBoost: -0.0080

These are observations from a compact initial search, not proof of algorithm superiority.
Four roads are four geographic domains; casualty bootstrap CIs do not represent uncertainty over all motorways.
No causal feature claims, pre-collision warning claims, or emergency-response validation are established.