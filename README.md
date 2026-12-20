# PV-induced fuse misoperations on feeder P1UDT18962

Companion analysis for **Interpretable Data-Driven Analysis of PV-Induced Misoperations in Distribution Feeders** by Khalid Al-Assaf, Karen Butler-Purry, and Joshua Peeples. This review branch reruns the analysis with all 16 operating cases and all four fault types. The [earlier snapshot](https://github.com/PSALButlerGroup/PV-Fuse-Misoperations/tree/bb2c94078c2cff4db3e44f6fa4ffcb68ccfa8358) reproduces the original manuscript results. Tables and figures here use the manuscript numbering for comparison.

Photovoltaic (PV) generation can reverse current through a fuse and cause it to interrupt service even when the circuit it protects has no fault. This study examines two conditions on the synthetic SMART-DS feeder P1UDT18962 — reverse non-fault current and reverse fault current. It uses XGBoost to predict current characteristics and fuse misoperations, then uses SHapley Additive exPlanations (SHAP) to examine how individual inputs contribute to each predicted misoperation score.

## Where to start

* **Review the corrected results** in the [performance table](results/model_performance.csv), [feature-selection frequencies](results/feature_selection_frequency.csv) and [SHAP dependence plots](results/SHAP_dependence_plots.png). These files open without running Python.
* **Inspect a prediction** with the [model index](models/index.csv) and the [worked example](#inspect-one-prediction) below. Each JSON file can be loaded separately.
* **Repeat the analysis** with [reproduce.py](reproduce.py) using the [setup instructions](#run-the-analysis). The script runs on a CPU using processed CYME simulation records. No CYME installation is required.

## Data and prediction tasks

| Input file | One row represents | Rows | Misoperations | Model outputs |
|---|---|---:|---:|---|
| [Load flow](data/load_flow.csv) | One fuse at an operating point | 388 | 28 | Non-fault current magnitude, angle, direction and reverse non-fault-current misoperation |
| [Short circuit](data/short_circuit.csv) | One fuse at an operating point for a specified fault type and node | 48,207 | 2,855 | Reverse fault-current magnitude and reverse fault-current misoperation |

The load-flow analysis starts with 10 candidate inputs describing feeder PV generation, the PV scenario, the fuse and its protection zone. The short-circuit analysis adds five inputs describing the faulted node, ground involvement and number of faulted conductors. The [data dictionary](data/Data_Dictionary.csv) gives each field’s definition, units and codes. The identifiers `fuse`, `case`, `node` and `fault_type` allow readers to trace simulation records.

Use the plain CSV files. Preserve row order because the splits and SHAP row numbers depend on it. To retain the original preprocessing, the script fills missing upstream distances with the corresponding dataset mean before splitting. For a new evaluation, estimate that mean from the training partition only.

## Which model should I use?

The [models directory](models/) contains 76 XGBoost models refitted from the recorded settings. Each refit was saved and reloaded to verify its input order and raw predictions.

| Model files | Count | Purpose |
|---|---:|---|
| `run_*.json` | 72 | Revisit a Table V run. Match the run ID in [runs.csv](data/runs.csv) to the [run metrics](results/run_metrics.csv) and [gain history](data/gains.csv). |
| `assessment_*.json` | 2 | Evaluate the Table VI input sets on the held-out 10% of observations used in Section III-D. |
| `final_*.json` | 2 | Explain predictions for Fig. 7. These classifiers were fitted on all observations, including the assessment rows. |

For each output, 12 runs varied the model seed, partition seed or test fraction. Each run retained five inputs. A retention frequency of 75% in Fig. 6 means that the input remained in nine of the 12 runs. For the final non-fault-current classifier, downstream total load replaced the fuse Y coordinate to retain physical interpretability. The fault-current classifier uses the five most frequently retained inputs. See [Table VI](results/table_VI.csv) for the ordered inputs.

## Run the analysis

Use Python 3.11 in a clean virtual environment. On macOS or Linux, run these commands in the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. On macOS, XGBoost may require the OpenMP runtime (`brew install libomp`).

After setup, choose one command. Both commands fit models from the CSVs. To use a saved model directly, skip to the example below.

| Command | What it does | Expected message |
|---|---|---|
| `python reproduce.py --quick` | Checks feature selection, assesses both classifiers, refits them on all rows and generates the SHAP results | `Quick checks passed.` |
| `python reproduce.py` | Also runs all 72 reduced models with four-fold cross-validation and checks Table V. Allow several minutes. | `Full checks passed.` |

## Inspect one prediction

After installing the dependencies, run this Python example from the repository root. It loads the full-data load-flow classifier and compares its first prediction with the corresponding [SHAP record](results/lf_misoperation_shap.csv).

```python
import pandas as pd
import xgboost as xgb

data = pd.read_csv("data/load_flow.csv")
model = xgb.XGBClassifier()
model.load_model("models/final_lf_misoperation.json")
features = model.get_booster().feature_names
probability = model.predict_proba(data.loc[[0], features])[0, 1]

shap = pd.read_csv("results/lf_misoperation_shap.csv", index_col="row")
print(data.loc[0, "fuse"], data.loc[0, "case"], round(float(probability), 4))
assert abs(probability - shap.loc[0, "probability"]) < 1e-6
```

The expected output is `MF - FUSE2 HIGH 0.9923`. For this observation, the fuse rating contributes about **+4.13** to the raw score in log-odds. Adding all five `phi_` contributions to the reference score gives approximately **4.85**. Applying the logistic function gives the predicted probability of **0.9923**. This example illustrates a fitted prediction. Use the assessment models for held-out performance.

See the [model loading guide](models/README.md) for the short-circuit example and missing-value handling.

## Check the outputs

New outputs go in `generated/`, including fitted models in `generated/models/`. The reference files in `results/` and `models/` stay unchanged. Repeating a command replaces the corresponding outputs. The quick check leaves any existing Table V outputs untouched.

| Paper result | Generated file | What to look for |
|---|---|---|
| [Table V](results/model_performance.csv) | `table_V.csv`, `run_metrics.csv` | Means and sample standard deviations across 12 runs per target. Full run only. |
| [Fig. 6](results/feature_selection_frequency.csv) | `figure_6_percent.csv` | Retention percentages for all six outputs |
| [Table VI](results/table_VI.csv) | `table_VI.csv` | Selected inputs and frequencies, in model input order |
| [Section III-D](results/final_metrics.csv) | `final_metrics.csv` | One assessment per selected input set, with confusion counts |
| [Fig. 7](results/SHAP_dependence_plots.png) | `figure_7.png`, `*_shap.csv` | Four dependence plots and per-observation contributions in log-odds |

### Why the F1 scores differ

Table V averages 12 test scores for each output. Section III-D evaluates one fixed set of inputs per classifier on a single split. Only four reverse non-fault-current misoperations occurred in that test partition, so each missed case has a large effect on recall.

| Misoperation | Table V mean test F1 | Selected inputs, mean CV F1 | Selected inputs, test F1 | Test positives detected |
|---|---:|---:|---:|---:|
| Reverse non-fault current | 0.804 | 0.850 | 0.667 | 2 of 4 |
| Reverse fault current | 0.931 | 0.910 | 0.940 | 274 of 292 |

The script checks input hashes, all 480 recorded feature removals, selected retention frequencies, final scores, confusion counts and SHAP additivity. The full run checks Table V at three decimal places. On a mismatch, inspect the package versions and generated files. Tree fitting may vary across platforms.

## Scope and limitations

* The starting point is the processed simulation data. The [feeder protection repository](https://github.com/PSALButlerGroup/Feeder-P1UDT18962-ProtectionScheme) provides background on the physical model.
* Feature elimination is replayed from saved gain histories. The script retrains the reduced models and final classifiers. It does not repeat every intermediate elimination fit, the separate scaling sensitivity study or the underlying power-system simulations.
* The split is by observation. Test fuses also appear in training. The single assessment reuses a partition from feature selection. It does not establish independent validation on unseen fuses or feeders. SHAP describes predictions under the existing protection configuration.
* Run 19 had zero positive examples in its 39-row test set. The original split procedure was retained. The mean non-fault misoperation F1 includes the software value of zero for that run. This split cannot assess detection of positive cases.
* The two interpretation models keep the earlier five inputs for comparison. The recalculated retention frequencies are provided in Table VI.

See [Data and methods](data/README.md) for units, split settings, preprocessing and the boundaries of this replication.
