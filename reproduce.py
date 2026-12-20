"""Repeat the six reduced-model experiments and the two final SHAP analyses."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "generated"
MODELS = OUT / "models"
REG = {"current_a", "angle_deg", "fault_current_a"}
FINAL = {
    "lf_misoperation": ["feeder_pv_kw", "distance_ft", "rating_a", "load_kva", "local_pv_kw"],
    "sc_misoperation": ["distance_ft", "upstream_ft", "rating_a", "ground", "conductors"],
}
TARGETS = ["current_a", "angle_deg", "direction", "lf_misoperation",
           "fault_current_a", "sc_misoperation"]
FIELDS = ["f1", "f2", "f3", "f4", "f5"]  # Ordered predictor names, not F1 scores


def load_inputs():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed: {name}")
    lf = pd.read_csv(DATA / "load_flow.csv")
    sc = pd.read_csv(DATA / "short_circuit.csv")
    runs = pd.read_csv(DATA / "runs.csv")
    if (len(lf), lf.lf_misoperation.sum(), len(sc), sc.sc_misoperation.sum()) != (388,28,48207,2855):
        raise ValueError("Unexpected observation counts")
    if lf.duplicated(["case", "fuse"]).any() or sc.duplicated(["case","fuse","node","fault_type"]).any():
        raise ValueError("Duplicate observations")
    expected_cases = {p + "_Feb_18_1430" for p in ("LOW", "MID", "HIGH")} | {"LOW_Apr_08_1500"}
    if (not expected_cases.issubset(lf.case) or len(set(lf.case)) != 16
            or set(lf.case) != set(sc.case) or not sc.groupby("case").fault_type.nunique().eq(4).all()):
        raise ValueError("Incomplete operating point or fault coverage")
    return {t: lf if t in lf else sc for t in TARGETS}, runs


def model(target, seed):
    reg = target in REG
    estimator = xgb.XGBRegressor if reg else xgb.XGBClassifier
    return estimator(n_estimators=1400 if reg else 1000, learning_rate=0.1,
                     max_depth=4, subsample=0.8, colsample_bytree=0.8,
                     eval_metric="rmse" if reg else "logloss",
                     tree_method="hist", random_state=seed, n_jobs=2)


def export_model(fit, name, sample, target):
    """Save a portable estimator and verify its feature order and raw predictions."""
    path = MODELS / (name + ".json")
    fit.save_model(path)
    loaded = model(target, 0)
    loaded.load_model(path)
    if loaded.get_booster().feature_names != list(sample.columns):
        raise ValueError("Feature order changed for " + name)
    np.testing.assert_array_equal(fit.predict(sample, output_margin=True),
                                  loaded.predict(sample, output_margin=True))


def evaluate(data, target, features, seed, fraction, split_seed, fold_seed, final=False, run_id=None):
    # Match the original preprocessing and row order for historical replication.
    x, y = data[features], data[target]
    x = x.fillna(x.mean())
    train, test = train_test_split(np.arange(len(x)), test_size=fraction, random_state=split_seed)
    folds = KFold(n_splits=4, shuffle=True, random_state=fold_seed)
    metric = r2_score if target in REG else (f1_score if final else accuracy_score)
    cv = []
    for a, b in folds.split(train):
        fit = model(target, seed).fit(x.iloc[train[a]], y.iloc[train[a]])
        cv.append(metric(y.iloc[train[b]], fit.predict(x.iloc[train[b]])))
    fit = model(target, seed).fit(x.iloc[train], y.iloc[train])
    name = f"assessment_{target}" if final else f"run_{run_id:02d}_{target}"
    export_model(fit, name, x.iloc[test], target)
    pred = fit.predict(x.iloc[test])
    row = dict(target=target, n_test=len(test))
    if target in REG:
        row.update(test_r2=r2_score(y.iloc[test], pred), cv_r2=np.mean(cv))
    else:
        row["cv_f1" if final else "cv_accuracy"] = np.mean(cv)
        row["test_f1"] = f1_score(y.iloc[test], pred, zero_division=0)
        if final:
            row.update(zip(["tn", "fp", "fn", "tp"], confusion_matrix(y.iloc[test], pred).ravel()))
    return row


def repeat(data, runs):
    scores = []
    for row in runs.to_dict("records"):
        t = row["target"]
        scores.append(dict(id=row["id"], **evaluate(
            data[t], t, [row[f] for f in FIELDS], row["model_seed"], row["test_size"],
            row["split_seed"], row["fold_seed"], run_id=row["id"])))
        if len(scores) % 6 == 0:
            print(f"Reduced models: {len(scores)}/72", flush=True)
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "run_metrics.csv", index=False)
    table = scores.groupby("target")[["test_r2", "cv_accuracy", "test_f1"]].agg(["mean", "std"])
    table.columns = ["_".join(pair) for pair in table.columns]
    table = table.loc[TARGETS].round(3)
    table.to_csv(OUT / "table_V.csv")
    print(table.to_string())
    return table


def final_models(data):
    """Assess on seed 45, then refit on all records for descriptive TreeSHAP."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), constrained_layout=True)
    records = []
    for i, (target, features) in enumerate(FINAL.items()):
        d = data[target]
        row = evaluate(d, target, features, 7170, 0.10, 45, 0, final=True)
        records.append(row)
        print(target, "CV F1 %.3f, test F1 %.3f" % (row["cv_f1"], row["test_f1"]), flush=True)
        x = d[features].fillna(d[features].mean())
        fitted = model(target, 7170).fit(x, d[target])
        export_model(fitted, "final_" + target, x, target)
        booster = fitted.get_booster()
        matrix = xgb.DMatrix(x)
        phi = booster.predict(matrix, pred_contribs=True)
        score = booster.predict(matrix, output_margin=True)
        np.testing.assert_allclose(phi.sum(axis=1), score, atol=2e-4, rtol=1e-5)
        contributions = pd.DataFrame(phi, columns=["phi_" + k for k in features] + ["reference"])
        contributions["score"] = score
        contributions["probability"] = booster.predict(matrix)
        contributions.to_csv(OUT / f"{target}_shap.csv", index_label="row")
        title = ["Reverse non-fault-current", "Reverse fault-current"][i]
        for j, (feature, label) in enumerate([("rating_a", "Fuse rating (A)"),
                                                ("distance_ft", "Distance from the substation (ft)")]):
            ax = axes[i, j]
            ax.axhline(0, color="#838d98", lw=0.8, ls="--")
            ax.scatter(x[feature], contributions["phi_" + feature], s=7 if i == 0 else 2,
                       alpha=0.55 if i == 0 else 0.20, color="#1564b5", linewidths=0)
            ax.set(xlabel=label, ylabel="SHAP contribution (log-odds)")
            ax.set_title(f"({chr(97 + 2*i + j)}) {title} misoperation", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "figure_7.png", dpi=200)
    plt.close(fig)
    result = pd.DataFrame(records).set_index("target")
    result.to_csv(OUT / "final_metrics.csv")
    return result


def retention(runs):
    labels = ["load_kva", "local_pv_kw", "feeder_pv_kw", "pv_code", "rating_a",
              "distance_ft", "upstream_ft", "zone_length", "conductors", "ground",
              "fuse_x", "fuse_y"]
    counts = runs.melt(id_vars="target", value_vars=FIELDS)
    counts = pd.crosstab(counts.value, counts.target).loc[labels, TARGETS]
    if not (counts.sum() == 60).all():
        raise ValueError("Each output must have 12 sets of five predictors")
    pct = (100 * counts / 12).round().astype(int)
    pct.to_csv(OUT / "figure_6_percent.csv")
    rows = [(t, f, pct.at[f, t]) for t, fs in FINAL.items() for f in fs]
    pd.DataFrame(rows, columns=["target", "feature", "retention_percent"]).to_csv(
        OUT / "table_VI.csv", index=False)
    return pct


def audit_selection(runs):
    """Replay historical drops, including the recorded choice in a tie."""
    gains = pd.read_csv(DATA / "gains.csv")
    if len(gains) != 480 or len(runs) != 72 or runs.id.nunique() != 72:
        raise ValueError("Incomplete run history")
    for run in runs.to_dict("records"):
        history = gains[gains.id == run["id"]]
        count = 15 if run["target"] in TARGETS[-2:] else 10
        active = set(gains.columns[3:3 + count])
        for _, step in history.iterrows():
            values = step.iloc[3:].dropna().astype(float)
            removed = step.removed
            if (step.remaining != len(active) or set(values.index) != active
                    or values[removed] != values.min()):
                raise ValueError(f"Gain history mismatch at run {run['id']}")
            active.remove(removed)
        if len(active) != 5 or active != {run[f] for f in FIELDS}:
            raise ValueError(f"Retained predictors differ at run {run['id']}")
    print("Verified 480 recorded removals and 72 five-input sets.", flush=True)


def check_table(table):
    # Table V, in TARGETS order, using sample standard deviations.
    expected = pd.read_csv(ROOT / "results/model_performance.csv", index_col=0).loc[TARGETS]
    np.testing.assert_allclose(table.to_numpy(), expected.to_numpy(), equal_nan=True,
                               err_msg="Rounded results differ from the corrected analysis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Skip 72 reduced-model runs")
    args = parser.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    data, runs = load_inputs()
    audit_selection(runs)
    pct = retention(runs)
    np.testing.assert_array_equal(pct.loc[["rating_a", "distance_ft"], list(FINAL)],
                                  [[100, 83], [67, 100]])
    final = final_models(data)
    np.testing.assert_array_equal(final[["cv_f1", "test_f1"]].round(3),
                                  [[.850, .667], [.910, .940]])
    np.testing.assert_array_equal(final[["tn", "fp", "fn", "tp"]],
                                  [[35, 0, 2, 2], [4512, 17, 18, 274]])
    if not args.quick:
        check_table(repeat(data, runs))
    print("Quick checks passed." if args.quick else "Full checks passed.")
    print("Outputs written to", OUT)


if __name__ == "__main__":
    main()
