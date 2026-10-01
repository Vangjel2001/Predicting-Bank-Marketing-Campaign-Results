"""Compare held-out subscription selections by true age group at locked thresholds."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from sklearn.model_selection import train_test_split


WITH_AGE_MODEL_PATH = Path("saved_models/final/final_model_with_age.joblib")
WITH_AGE_THRESHOLD_PATH = Path("saved_models/final/operating_threshold.json")
WITHOUT_AGE_MODEL_PATH = Path("saved_models/without_age/final_model_without_age.joblib")
WITHOUT_AGE_THRESHOLD_PATH = Path("saved_models/without_age/operating_threshold.json")
RESULTS_PATH = Path("bank-full-age-disparity-results.xlsx")
TARGET_CALL_VOLUME = 0.10


def _locked_scores(model_path, threshold_path, features, age_included):
    with threshold_path.open(encoding="utf-8") as file:
        operating = json.load(file)
    if operating["target_call_volume"] != TARGET_CALL_VOLUME:
        raise ValueError(f"{threshold_path} does not use the locked 10% development budget")
    if operating.get("age_included", age_included) != age_included:
        raise ValueError(f"{threshold_path} has the wrong age setting")

    estimator = joblib.load(model_path)
    if not features.columns.equals(pd.Index(estimator.feature_names_in_)):
        raise ValueError(f"{model_path} expects different predictor columns")
    if operating["score_method"] == "predict_proba[:, 1]":
        scores = estimator.predict_proba(features)[:, 1]
    elif operating["score_method"] == "decision_function":
        scores = estimator.decision_function(features)
    else:
        raise ValueError(f"Unsupported saved score method in {threshold_path}")

    scores = np.asarray(scores, dtype=float)
    threshold = float(operating["threshold"])
    if not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Test scores and saved threshold must be finite")
    return scores >= threshold


def run_age_disparity(X_test, y_test):
    """Use the original held-out rows, their true ages, and two saved operating points."""
    if "age" not in X_test.columns:
        raise ValueError("Original X_test must retain the true age column")
    if not X_test.index.is_unique or not X_test.index.equals(y_test.index):
        raise ValueError("Test predictors and labels must have the same unique row identities")
    if X_test["age"].isna().any() or not pd.api.types.is_numeric_dtype(X_test["age"]):
        raise ValueError("True test ages must be complete and numeric")

    actual = np.asarray(y_test)
    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Test subscription labels must be binary 0/1")
    age_60_plus = X_test["age"].to_numpy() >= 60
    groups = (("Under 60", ~age_60_plus), ("60+", age_60_plus))

    model_inputs = (
        ("With age", WITH_AGE_MODEL_PATH, WITH_AGE_THRESHOLD_PATH, X_test, True),
        (
            "Without age", WITHOUT_AGE_MODEL_PATH, WITHOUT_AGE_THRESHOLD_PATH,
            X_test.drop(columns="age"), False,
        ),
    )
    rows = []
    for version, model_path, threshold_path, features, age_included in model_inputs:
        selected = _locked_scores(model_path, threshold_path, features, age_included)
        for group_name, in_group in groups:
            customers = int(in_group.sum())
            subscribers = int(np.count_nonzero(actual[in_group] == 1))
            if customers == 0 or subscribers == 0:
                raise ValueError(f"{group_name} must have customers and actual subscribers")
            rows.append({
                "model_version": version,
                "age_group": group_name,
                "customers": customers,
                "actual_subscribers": subscribers,
                "selected": int(selected[in_group].sum()),
                "selection_rate": float(selected[in_group].mean()),
                "recall": float(selected[in_group & (actual == 1)].mean()),
            })

    results = pd.DataFrame(rows)
    with pd.ExcelWriter(RESULTS_PATH, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Age disparity", index=False)
        sheet = writer.sheets["Age disparity"]
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for column_number, column_name in enumerate(results.columns, start=1):
            letter = get_column_letter(column_number)
            sheet.column_dimensions[letter].width = max(
                len(column_name), *(len(str(value)) for value in results[column_name])
            ) + 3
            if column_name in {"selection_rate", "recall"}:
                for row_number in range(2, len(results) + 2):
                    sheet.cell(row_number, column_number).number_format = "0.00%"
    return results


if __name__ == "__main__":
    dataset = pd.read_excel("bank-full-ml-ready.xlsx")
    X = dataset.drop(columns="y")
    y = dataset["y"].map({"yes": 1, "no": 0})
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=22
    )
    print(run_age_disparity(X_test, y_test).to_string(index=False))
    print(f"Saved {RESULTS_PATH}")
