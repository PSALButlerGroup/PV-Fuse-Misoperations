# Fitted XGBoost models

These 76 JSON files were refitted from the processed records and recorded settings because the original fitted estimators were unavailable. The [index](index.csv) lists each model, dataset, ordered inputs, seeds, held-out fraction, upstream distance fill value where applicable and SHA-256 digest.

| Filename | Count | Use |
|---|---:|---|
| `run_*.json` | 72 | Six outputs across 12 runs each. Each model uses the training partition after feature selection for Table V. |
| `assessment_*.json` | 2 | Table VI inputs fitted on the 90% training partition for the reported single-split assessment. |
| `final_*.json` | 2 | Full-data classifiers used for Fig. 7. Their training data include the assessment rows. |

The script reloads each JSON and checks input order and raw scores against the in-memory fit on the test rows or, for full-data fits, all rows. Cross-validation fits are temporary. The feature elimination history is stored in [gains.csv](../data/gains.csv).

## Predict from the repository root

Install the dependencies in `requirements.txt`. This example calculates the full-data probability of a reverse fault-current misoperation for each short-circuit record.

```python
import pandas as pd
import xgboost as xgb

model = xgb.XGBClassifier()
model.load_model("models/final_sc_misoperation.json")
data = pd.read_csv("data/short_circuit.csv")
inputs = data[model.get_booster().feature_names]
inputs = inputs.fillna(inputs.mean())
probability = model.predict_proba(inputs)[:, 1]
print(probability[:5])
```

For new observations use the fill value from the index. For current magnitudes and angle use `XGBRegressor` and `predict`. For direction, class 1 means forward. See the [data dictionary](../data/Data_Dictionary.csv) for all codes and units.
