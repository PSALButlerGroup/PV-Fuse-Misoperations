# PV-induced fuse misoperations on feeder P1UDT18962

Companion analysis for **Interpretable Data-Driven Analysis of PV-Induced Misoperations in Distribution Feeders** by Khalid Al-Assaf, Karen Butler-Purry, and Joshua Peeples. This snapshot corresponds to manuscript v6.13.

Repeat the XGBoost analysis using two processed datasets from CYME simulations of the synthetic SMART-DS feeder. The script runs on a CPU. All datasets are plain CSV files.

* [Data dictionary](data/Data_Dictionary.csv) defines the fields, units and category codes.
* [Trained models](models/README.md) includes loading instructions for 72 reduced models, two assessment classifiers and two full-data classifiers. These are verified refits from the recorded configurations. The original fitted files were unavailable.
* [Reference results](results/) include [model performance](results/model_performance.csv), [feature selection frequencies](results/feature_selection_frequency.csv) and [SHAP dependence plots](results/SHAP_dependence_plots.png).

## Run

Use Python 3.11 in a clean virtual environment. On macOS or Linux, run these commands in the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. On macOS, XGBoost may require the OpenMP runtime (`brew install libomp`).

For a shorter check, use `python reproduce.py --quick`. It skips the 72 reduced-model runs and still checks feature selection, fits both final classifiers and generates the SHAP plots. The full run also fits the six reduced models across 12 runs each, including four-fold cross-validation. It can take several minutes.

## Check the outputs

New outputs go in `generated/`, including fitted models in `generated/models/`. The reference files in `results/` and `models/` stay unchanged. The three linked results above correspond to `table_V.csv`, `figure_6_percent.csv` and `figure_7.png`, respectively. Repeating a command replaces the corresponding outputs. The quick check leaves any existing Table V outputs untouched.

| Paper result | Generated file | What to look for |
|---|---|---|
| Table V | `table_V.csv`, `run_metrics.csv` | Means and sample standard deviations across 12 runs per target. Full run only. |
| Fig. 6 | `figure_6_percent.csv` | Retention percentages for all six outputs |
| Table VI | `table_VI.csv` | Selected inputs and frequencies, in model input order |
| Section III-D | `final_metrics.csv` | One assessment per selected input set, with confusion counts |
| Fig. 7 | `figure_7.png`, `*_shap.csv` | Four dependence plots and per-observation contributions in log-odds |

| Misoperation | Table V mean test F1 | Selected inputs, mean CV F1 | Selected inputs, test F1 | Test positives detected |
|---|---:|---:|---:|---:|
| Reverse non-fault current | 0.852 | 0.831 | 0.667 | 2 of 4 |
| Reverse fault current | 0.918 | 0.908 | 0.896 | 206 of 224 |

The script checks input hashes, all 480 recorded feature removals, selected retention frequencies, final scores, confusion counts and SHAP additivity. The full run checks Table V at three decimal places. On a mismatch, inspect the package versions and generated files. Tree fitting may vary across platforms.

## Scope

* The starting point is the processed simulation data. No CYME installation is needed. The [feeder protection repository](https://github.com/PSALButlerGroup/Feeder-P1UDT18962-ProtectionScheme) provides background on the physical model.
* Feature elimination is replayed from saved gain histories. The script retrains the reduced models and final classifiers. It does not repeat every intermediate elimination fit, the separate scaling sensitivity study or the underlying power-system simulations.
* The split is by observation. Test fuses also appear in training. The single assessment reuses a partition from feature selection. It does not establish independent validation on unseen fuses or feeders. SHAP describes predictions under the existing protection configuration.
* **Coverage caveat.** The modeling files contain no identifiable February 18 case. The April 8 label ends in `0300` while Table II lists 15:00. The low-PV April 14 short-circuit subset contains only single-line-to-ground faults. The snapshot preserves the analyzed records without inferring missing cases or changing timestamps.

See [Data and methods](data/README.md) for units, split settings, preprocessing and the boundaries of this replication.
