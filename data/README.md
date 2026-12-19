# Data and methods

These are processed simulation records for synthetic feeder P1UDT18962. The CSVs preserve source row order, model values, missing fields and target codes. Column headings have been shortened. Do not sort the rows before splitting. A row in a SHAP output refers to the zero-based row in the corresponding input file.

| File | Unit | Rows | Misoperations |
|---|---|---:|---:|
| `load_flow.csv` | Fuse at an operating point | 314 | 28 |
| `short_circuit.csv` | Fuse at an operating point for a specified fault type and node | 37,535 | 2,265 |

## Identifiers and variables

See the [data dictionary](Data_Dictionary.csv) for a field-by-field description of all four input files.

The first two columns, `fuse` and `case`, identify the device and simulation case. The fault dataset also includes `node` and `fault_type` (LG, LL, LLG, LLL). These four labels are for tracing observations. The models use only numeric predictors.

| Field | Meaning |
|---|---|
| feeder_pv_kw | Total active feeder PV generation at RECLOSER1, kW |
| pv_code | Stored low, medium and high PV scenario codes 0.15, 0.67 and 1.365. Table I reports installed-capacity percentages separately. |
| rating_a | Fuse rating, A |
| distance_ft, upstream_ft | Feeder-path distance from the substation and distance to the upstream protective device, ft |
| load_kva, local_pv_kw | Downstream total load, kVA, and downstream active PV generation, kW |
| zone_length | Maximum feeder-path distance from the fuse within its protection zone, in original model units |
| fuse_x, fuse_y | Fuse coordinates in the source feeder coordinate system |
| node_distance_ft, node_x, node_y | Faulted node distance from the substation in ft and node coordinates |
| ground, conductors | Ground involvement (1 for LG and LLG) and number of faulted conductors |
| current_a, angle_deg, direction | Non-fault current magnitude in A, angle in degrees and direction (0 reverse, 1 forward) |
| fault_current_a | Reverse fault-current magnitude, A |
| lf_misoperation, sc_misoperation | Simulated reverse non-fault-current and fault-current misoperation labels (1 occurred, 0 otherwise) |

The load-flow models start with 10 candidate predictors. The short-circuit models add the three node variables, ground involvement and number of faulted conductors. Missing upstream distances occur in 61 load-flow and 9,847 short-circuit rows. To match the historical analysis the script fills these with the corresponding column mean before splitting. For a new evaluation, fit preprocessing on training data only.

## Replication records

* `runs.csv` contains 72 configurations. The ID links each run to `gains.csv`. The target, model seed, test fraction, split seed, fold seed and five retained inputs in their original training order (`f1` through `f5`) define the fit. Each output has four 90/10 runs varying model seed, four 90/10 runs varying partition seed and four 80/20 runs varying model seed.
* `gains.csv` contains normalized feature gains before each removal. Blank cells indicate absent predictors. A zero is an active predictor with zero recorded importance. Starting from each saved five-input set, the history was traced back through compatible archived stages to exclude duplicate runs. The audit checks every transition and accepts the recorded choice among tied minima.
* `SHA256SUMS` covers the four data files. The script validates it automatically.

## Final classifiers and interpretation

Table V uses the repeated reduced models. The two classifiers for interpretation have fixed input sets from Table VI. The non-fault set uses downstream load in place of the geographic Y coordinate to retain physical interpretability. The fault set uses the five most frequently retained inputs.

Both classifiers use model seed 7170, split seed 45, a 10% test portion and four shuffled folds with seed 0 in the training portion. After evaluation each is refitted on its complete dataset. XGBoost computes exact tree contributions using `pred_contribs=True`. For each row the five contributions and reference sum to the raw classifier score. A logistic transform gives the predicted probability. The generated figure uses the original inputs and recomputed contributions with new plot styling.
