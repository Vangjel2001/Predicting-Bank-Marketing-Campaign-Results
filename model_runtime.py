"""Compare saved CV fit times with full-batch inference times for 23 models."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from sklearn.model_selection import train_test_split


CV_RESULTS_PATH = Path("bank-full-ml-models-cv-results.xlsx")
MANIFEST_PATH = Path("saved_models/with_age/model_artifact_manifest.json")
MODEL_DIRECTORY = MANIFEST_PATH.parent
RESULTS_PATH = Path("bank-full-model-runtime-results.xlsx")
REPEATS = 20


def run_model_runtime(X_test):
    """Time predict on the same full held-out batch for every saved pipeline."""
    cv_results = pd.read_excel(CV_RESULTS_PATH)
    required = {"model", "strategy", "age_setting", "mean_fit_time"}
    if not required.issubset(cv_results.columns) or len(cv_results) != 23:
        raise ValueError("Expected the 23-row CV table with model, strategy, age setting, and fit time")
    if cv_results["age_setting"].ne("With age").any():
        raise ValueError("Runtime comparison requires the 23 with-age configurations")
    if X_test.empty or "age" not in X_test.columns:
        raise ValueError("Use the original nonempty with-age X_test batch")
    if not np.isfinite(pd.to_numeric(cv_results["mean_fit_time"])).all():
        raise ValueError("Recorded CV mean fit times must be finite")

    with MANIFEST_PATH.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if len(manifest) != 23:
        raise ValueError("Expected exactly 23 manifest entries")
    keys = [(entry["display_model_name"], entry["strategy"], entry["age_setting"])
            for entry in manifest]
    cv_keys = list(zip(cv_results["model"], cv_results["strategy"], cv_results["age_setting"]))
    if len(set(keys)) != 23 or len(set(cv_keys)) != 23 or set(keys) != set(cv_keys):
        raise ValueError("The saved-estimator manifest does not match the CV configurations")
    filenames = [entry["joblib_filename"] for entry in manifest]
    if len(set(filenames)) != 23 or set(filenames) != {
        path.name for path in MODEL_DIRECTORY.glob("*.joblib")
    }:
        raise ValueError("The 23 manifest filenames must match the saved estimators")
    by_configuration = dict(zip(keys, manifest))

    rows = []
    for cv_row in cv_results.itertuples(index=False):
        entry = by_configuration[(cv_row.model, cv_row.strategy, cv_row.age_setting)]
        estimator = joblib.load(MODEL_DIRECTORY / entry["joblib_filename"])

        # Deserialization and the full-batch warm-up are outside the timed region.
        if len(estimator.predict(X_test)) != len(X_test):
            raise ValueError(f"Warm-up prediction returned the wrong row count for {entry['artifact_key']}")
        elapsed = []
        for _ in range(REPEATS):
            start = perf_counter()
            prediction = estimator.predict(X_test)
            elapsed.append(perf_counter() - start)
            if len(prediction) != len(X_test):
                raise ValueError(f"Prediction returned the wrong row count for {entry['artifact_key']}")

        mean_batch_seconds = float(np.mean(elapsed))
        rows.append({
            "model": cv_row.model,
            "strategy": cv_row.strategy,
            "mean_fit_time_seconds": float(cv_row.mean_fit_time),
            "mean_batch_inference_time_seconds": mean_batch_seconds,
            "mean_inference_time_ms_per_prediction": mean_batch_seconds * 1000 / len(X_test),
        })

    results = pd.DataFrame(rows)
    with pd.ExcelWriter(RESULTS_PATH, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Runtime", index=False)
        sheet = writer.sheets["Runtime"]
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for number, column in enumerate(results.columns, start=1):
            sheet.column_dimensions[get_column_letter(number)].width = max(
                len(column), *(len(str(value)) for value in results[column])
            ) + 3
            if column in {
                "mean_fit_time_seconds", "mean_batch_inference_time_seconds",
                "mean_inference_time_ms_per_prediction",
            }:
                for row in range(2, len(results) + 2):
                    sheet.cell(row, number).number_format = "0.000000"
    return results


if __name__ == "__main__":
    dataset = pd.read_excel("bank-full-ml-ready.xlsx")
    X = dataset.drop(columns="y")
    y = dataset["y"].map({"yes": 1, "no": 0})
    _, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=22
    )
    print(run_model_runtime(X_test).to_string(index=False))
    print(f"Saved {RESULTS_PATH}")
