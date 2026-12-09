# MajorProject: cross-motorway casualty severity

## Empirical paper revision dated 24 November 2026

`publication_revision/` contains the revised article, supplement, statistical outputs,
figures, and a record of what changed. The completed original benchmark is
`outputs/study_20261028_140415/`; the earlier run is partial and is not pooled with it.

The revision uses 4,000 collision-cluster bootstrap replicates, paired feature-set
comparisons, recording-system strata and core CatBoost subgroup analyses. These are
exploratory analyses of existing held-out predictions. Models and thresholds were
not refitted. Read `publication_revision/REVISION_PROTOCOL.md` and its revision report.

To reproduce the numerical revisions with Python, NumPy and pandas installed:
`python publication_revision/analysis/revise_statistics.py`.

The source input hashes are verified before analysis. Place the three original CSVs
and the codebook at this project root. The historical download date is unknown;
do not assume a fresh download with the same name has identical bytes.

## Open the results
- `Motorway_Severity_Study.ipynb`: fully explained notebook; execution embeds real tables and graphs.
- `Motorway_Severity_Study.html`: browser-readable copy, including code and outputs.
- Double-click `Open_Notebook.cmd` after creating the expected environment and Jupyter kernel.
- Alternatively open the notebook in VS Code and choose `.venv/Scripts/python.exe` as the kernel.

## Rerun
From this directory: `.venv\Scripts\python.exe Run_Notebook.py`.
Or in Jupyter select Kernel -> Restart Kernel and Run All Cells.
Each run creates a new `outputs/study_YYYYMMDD_HHMMSS/` directory. `outputs/LATEST_RUN.txt` points to the latest successful run.
The notebook defaults to all eligible data, three candidate settings per learned model, three inner collision-grouped folds,
300 collision-cluster bootstrap replicates, core and extended feature sets, a grouped random baseline, a matched-test
comparison, and time-forward validation. The three-class extension is implemented but disabled by default.
For a frozen manuscript run, review the candidate budget and increase bootstrap replicates to at least 2000.

## What the study means
Primary task: retrospective KSI (Fatal+Serious) versus Slight classification for police-reported injury casualties.
Four roads: M1, M4, M6, M25. One row per casualty, linked to the correct vehicle.
Four models: Logistic Regression, Random Forest, XGBoost, CatBoost; dummy baseline included.
SHAP: prespecified Core CatBoost models; native Tree SHAP log-odds contributions on held-out samples.
The matched comparison fixes model settings and training collision count and uses identical test casualties;
training casualty count and case mix can still differ. It does not establish a causal geographic effect.

## Output files
- `figures/`: PNG and vector PDF figures.
- `tables/`: dataset summaries, feature contract, missingness, all scores, predictions, search logs and SHAP values.
- `splits/`: exact casualty/cluster membership in each experiment.
- `models/`: locally fitted model pipelines and settings. Load only trusted model files.
- `run_configuration.json`: input SHA-256 hashes, settings, package versions.
- `integrity_checks.json` and `RUN_SUMMARY.md`: validation and numerical interpretation.

## Inputs
The three supplied CSVs and the supplied DfT codebook are read only. Other reference documents are preserved.
Keep the files in this directory. No old notebooks or model outputs are reused.

## Environment
The archived training environment is recorded in `requirements-lock.txt` and the run configuration.
The expected `.venv/` is not supplied in this copied project; create it before rerunning training.
For a new machine: create a Python 3.12 environment, then install with `python -m pip install -r requirements-lock.txt`.
`Motorway_Severity_Study_Source.py` is the cell-marked text source; all model and plot code is also visible in the notebook.

This is an initial, reproducible research run. It is not a validated pre-collision alert or clinical triage system,
does not establish causal feature effects, and cannot guarantee publication.

## Execution status
The archived completed run contains all 40 outer model/feature-set/motorway results,
matched and temporal results, saved predictions and SHAP outputs. The executed
notebook records 19 executed code cells without embedded errors. This corrects an
obsolete handoff note saying training was unfinished. The 2026-11-24 revision
reconciled saved point scores; it did not reproduce model fitting in a fresh environment.
