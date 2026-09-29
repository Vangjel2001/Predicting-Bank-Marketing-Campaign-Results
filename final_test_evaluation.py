"""Evaluate the locked finalist at two thresholds on the held-out test split."""

import json
import shutil
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


SELECTION_PATH = Path("saved_models/final_selection.json")
OPERATING_THRESHOLD_PATH = Path("saved_models/final/operating_threshold.json")
RESULTS_PATH = Path("bank-full-final-test-results.xlsx")
CONFUSION_MATRIX_PATH = Path("bank-full-final-test-confusion-matrix.png")
FINAL_MODEL_PATH = Path("saved_models/final/final_model_with_age.joblib")
METADATA_PATH = Path("saved_models/final/final_model_with_age_metadata.json")


def evaluate_final_test(X_test, y_test):
    """Score the single saved finalist without changing its operating threshold."""
    with SELECTION_PATH.open(encoding="utf-8") as file:
        finalist = json.load(file)
    with OPERATING_THRESHOLD_PATH.open(encoding="utf-8") as file:
        operating = json.load(file)

    if (
        operating["artifact_key"] != finalist["selected_artifact_key"]
        or operating["model"] != finalist["model_name"]
        or operating["strategy"] != finalist["strategy"]
    ):
        raise ValueError("Operating threshold and final selection identify different models")
    if finalist["age_setting"] != "With age":
        raise ValueError("The selected estimator is not the with-age configuration")
    if "age" not in X_test.columns:
        raise ValueError("The final test features do not include age")
    if operating["target_call_volume"] != 0.10:
        raise ValueError("The saved operating threshold does not use the locked 10% target")

    source_model_path = Path(finalist["serialized_model_path"])
    estimator = joblib.load(source_model_path)
    for parameter, value in finalist["best_parameters"].items():
        if estimator.get_params()[parameter] != value:
            raise ValueError(f"Saved estimator differs on parameter {parameter}")

    if hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(X_test)[:, 1]
        score_method = "predict_proba[:, 1]"
        default_threshold = 0.5
    elif hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X_test)
        score_method = "decision_function"
        default_threshold = 0.0
    else:
        raise TypeError("The selected estimator has no supported score method")
    if score_method != operating["score_method"]:
        raise ValueError("Saved operating threshold uses a different score method")
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Final test scores must be finite")

    roc_auc = float(roc_auc_score(y_test, scores))
    pr_auc = float(average_precision_score(y_test, scores))

    def row_at_threshold(name, threshold):
        predicted_positive = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(
            y_test, predicted_positive, labels=[0, 1]
        ).ravel()
        return {
            "model": finalist["model_name"],
            "strategy": finalist["strategy"],
            "artifact_key": finalist["selected_artifact_key"],
            "age_setting": finalist["age_setting"],
            "operating_point": name,
            "score_method": score_method,
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y_test, predicted_positive)),
            "precision": float(precision_score(y_test, predicted_positive, zero_division=0)),
            "recall": float(recall_score(y_test, predicted_positive, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "f1": float(f1_score(y_test, predicted_positive, zero_division=0)),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "average_precision": pr_auc,
            "predicted_positive_rate": float(predicted_positive.mean()),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        }

    results = pd.DataFrame([
        row_at_threshold("Default threshold", default_threshold),
        row_at_threshold("Final 10% call-volume threshold", float(operating["threshold"])),
    ])
    results.to_excel(RESULTS_PATH, index=False)

    final_row = results.iloc[1]
    final_confusion_matrix = np.array([
        [final_row["TN"], final_row["FP"]],
        [final_row["FN"], final_row["TP"]],
    ], dtype=int)
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=final_confusion_matrix,
        display_labels=["No subscription", "Subscription"],
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
    axis.set_title("Final held-out test confusion matrix\n10% call-volume operating threshold")
    figure.tight_layout()
    figure.savefig(CONFUSION_MATRIX_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_model_path, FINAL_MODEL_PATH)
    if source_model_path.read_bytes() != FINAL_MODEL_PATH.read_bytes():
        raise OSError("Final model copy differs from the selected estimator")

    metadata = {
        "model": finalist["model_name"],
        "strategy": finalist["strategy"],
        "artifact_key": finalist["selected_artifact_key"],
        "best_parameters": finalist["best_parameters"],
        "threshold": float(operating["threshold"]),
        "score_method": score_method,
        "age_included": True,
        "target_call_volume": float(operating["target_call_volume"]),
        "serialized_model_path": FINAL_MODEL_PATH.as_posix(),
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, allow_nan=False)
        file.write("\n")

    print(f"Final held-out test: {finalist['model_name']} | {finalist['strategy']}")
    print(results[[
        "operating_point", "threshold", "accuracy", "precision", "recall",
        "specificity", "f1", "roc_auc", "pr_auc", "predicted_positive_rate",
        "TN", "FP", "FN", "TP",
    ]].to_string(index=False))
    print(f"Saved confusion matrix: {CONFUSION_MATRIX_PATH}")
    print(f"Saved exact model copy: {FINAL_MODEL_PATH}")
    return results


if __name__ == "__main__":
    # Recreate the notebook's original stratified split and use its test partition.
    dataset = pd.read_excel("bank-full-ml-ready.xlsx")
    labels = dataset["y"].map({"yes": 1, "no": 0})
    features = dataset.drop(columns="y")
    _, X_test, _, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=22
    )
    evaluate_final_test(X_test, y_test)
