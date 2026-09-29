"""Select one saved model using only the completed cross-validation results."""

import ast
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd


CV_RESULTS_PATH = Path("bank-full-ml-models-cv-results.xlsx")
SUMMARY_PATH = Path("bank-full-model-selection-summary.xlsx")
MODEL_DIRECTORY = Path("saved_models/with_age")
SELECTION_PATH = Path("saved_models/final_selection.json")
N_FOLDS = 5


def run_final_model_selection():
    """Apply the one-standard-error-style rule and save its audit trail."""
    results = pd.read_excel(CV_RESULTS_PATH)
    required_columns = {
        "model", "strategy", "age_setting", "best_parameters",
        "cv_pr_auc_mean", "cv_pr_auc_std", "mean_fit_time",
    }
    missing_columns = required_columns - set(results.columns)
    if missing_columns:
        raise ValueError(f"Missing CV result columns: {sorted(missing_columns)}")
    if len(results) != 23:
        raise ValueError(f"Expected 23 CV configurations, found {len(results)}")
    if results.duplicated(["model", "strategy", "age_setting"]).any():
        raise ValueError("CV configurations must be unique")

    metric_columns = ["cv_pr_auc_mean", "cv_pr_auc_std", "mean_fit_time"]
    metrics = results[metric_columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(metrics.to_numpy()).all():
        raise ValueError("Selection metrics must all be finite")
    if (metrics["cv_pr_auc_std"] < 0).any() or (metrics["mean_fit_time"] < 0).any():
        raise ValueError("Standard deviations and fit times must be nonnegative")

    best_index = metrics["cv_pr_auc_mean"].idxmax()
    best_mean = float(metrics.at[best_index, "cv_pr_auc_mean"])
    best_standard_error = float(metrics.at[best_index, "cv_pr_auc_std"]) / sqrt(N_FOLDS)
    one_se_cutoff = best_mean - best_standard_error

    summary = results.copy()
    summary[metric_columns] = metrics
    summary["best_cv_pr_auc_standard_error"] = best_standard_error
    summary["one_se_cutoff"] = one_se_cutoff
    summary["within_one_se"] = summary["cv_pr_auc_mean"] >= one_se_cutoff
    candidates = summary.loc[summary["within_one_se"]]
    no_handling_candidates = candidates.loc[candidates["strategy"] == "No Handling"]
    eligible = no_handling_candidates if not no_handling_candidates.empty else candidates
    finalist_index = eligible.sort_values(
        ["mean_fit_time", "model", "strategy", "age_setting"],
        kind="stable",
    ).index[0]
    summary["selected_finalist"] = summary.index == finalist_index
    finalist = summary.loc[finalist_index]

    with (MODEL_DIRECTORY / "model_artifact_manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    with (MODEL_DIRECTORY / "best_parameters.json").open(encoding="utf-8") as file:
        best_parameters = json.load(file)

    manifest_by_configuration = {
        (entry["display_model_name"], entry["strategy"], entry["age_setting"]): entry
        for entry in manifest
    }
    configurations = set(zip(results["model"], results["strategy"], results["age_setting"]))
    if len(manifest) != 23 or set(manifest_by_configuration) != configurations:
        raise ValueError("Artifact manifest does not match the 23 CV configurations")
    if set(best_parameters) != {entry["artifact_key"] for entry in manifest}:
        raise ValueError("Saved parameters do not match the artifact manifest")

    entry = manifest_by_configuration[
        (finalist["model"], finalist["strategy"], finalist["age_setting"])
    ]
    artifact_key = entry["artifact_key"]
    if ast.literal_eval(finalist["best_parameters"]) != best_parameters[artifact_key]:
        raise ValueError("Finalist parameters differ between the CV workbook and saved records")
    serialized_model_path = MODEL_DIRECTORY / entry["joblib_filename"]
    if not serialized_model_path.is_file():
        raise FileNotFoundError(serialized_model_path)

    if not no_handling_candidates.empty:
        reason = (
            "Mean PR-AUC meets the one-standard-error-style cutoff. "
            "No Handling is the simplest qualifying training strategy; "
            "this configuration has the lowest mean fit time among qualifying "
            "No Handling configurations."
        )
    else:
        reason = (
            "Mean PR-AUC meets the one-standard-error-style cutoff. "
            "No Handling configuration qualifies, so this configuration has "
            "the lowest mean fit time among all qualifying configurations."
        )

    selection = {
        "selected_artifact_key": artifact_key,
        "model_name": finalist["model"],
        "strategy": finalist["strategy"],
        "age_setting": finalist["age_setting"],
        "best_parameters": best_parameters[artifact_key],
        "cv_pr_auc_mean": float(finalist["cv_pr_auc_mean"]),
        "cv_pr_auc_std": float(finalist["cv_pr_auc_std"]),
        "best_cv_pr_auc_standard_error": best_standard_error,
        "one_se_cutoff": one_se_cutoff,
        "reason_for_selection": reason,
        "serialized_model_path": serialized_model_path.as_posix(),
    }

    summary.to_excel(SUMMARY_PATH, index=False)
    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SELECTION_PATH.open("w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4)
        file.write("\n")

    print(f"Best mean CV PR-AUC: {best_mean:.2f}")
    print(f"Best configuration standard error: {best_standard_error:.4f}")
    print(f"One-SE-style cutoff: {one_se_cutoff:.4f}")
    print("\nNear-best candidate set:")
    print(candidates[["model", "strategy", "cv_pr_auc_mean", "mean_fit_time"]].to_string(index=False))
    print(f"\nSelected finalist: {finalist['model']} | {finalist['strategy']} | {artifact_key}")

    return summary, candidates, selection


if __name__ == "__main__":
    run_final_model_selection()
