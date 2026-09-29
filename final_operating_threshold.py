"""Set an illustrative call-volume threshold from development out-of-fold scores."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split


SELECTION_PATH = Path("saved_models/final_selection.json")
THRESHOLD_PATH = Path("saved_models/final/operating_threshold.json")
DEVELOPMENT_SUMMARY_PATH = Path("bank-full-operating-threshold-development.xlsx")
TARGET_CALL_VOLUME = 0.10


def select_final_operating_threshold(X_train_validation, y_train_validation, cv):
    """Use a fixed capacity rule and report development OOF diagnostics."""
    with SELECTION_PATH.open(encoding="utf-8") as file:
        finalist = json.load(file)

    estimator = joblib.load(finalist["serialized_model_path"])
    if cv.get_n_splits(X_train_validation, y_train_validation) != 5:
        raise ValueError("The final operating threshold requires five CV folds")

    if hasattr(estimator, "predict_proba"):
        raw_scores = cross_val_predict(
            clone(estimator), X_train_validation, y_train_validation,
            cv=cv, method="predict_proba", n_jobs=1,
        )
        scores = raw_scores[:, 1]
        score_method = "predict_proba[:, 1]"
    elif hasattr(estimator, "decision_function"):
        scores = cross_val_predict(
            clone(estimator), X_train_validation, y_train_validation,
            cv=cv, method="decision_function", n_jobs=1,
        )
        score_method = "decision_function"
    else:
        raise TypeError("The selected estimator has no supported score method")

    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Out-of-fold scores must be finite")
    threshold = float(np.quantile(scores, 1 - TARGET_CALL_VOLUME))
    predicted_positive = scores >= threshold
    achieved_rate = float(predicted_positive.mean())
    development_precision = float(
        precision_score(y_train_validation, predicted_positive, zero_division=0)
    )
    development_recall = float(
        recall_score(y_train_validation, predicted_positive, zero_division=0)
    )

    result = {
        "model": finalist["model_name"],
        "strategy": finalist["strategy"],
        "artifact_key": finalist["selected_artifact_key"],
        "score_method": score_method,
        "threshold": threshold,
        "target_call_volume": TARGET_CALL_VOLUME,
        "achieved_development_predicted_positive_rate": achieved_rate,
        "development_oof_precision_at_threshold": development_precision,
        "development_oof_recall_at_threshold": development_recall,
        "diagnostic_label": "DEVELOPMENT/OOF diagnostics; not final performance estimates",
    }

    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with THRESHOLD_PATH.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, allow_nan=False)
        file.write("\n")
    pd.DataFrame([result]).to_excel(DEVELOPMENT_SUMMARY_PATH, index=False)

    print(f"Finalist: {result['model']} | {result['strategy']} | {result['artifact_key']}")
    print(f"OOF score method: {score_method}")
    print(f"Target call volume: {TARGET_CALL_VOLUME:.2%}")
    print(f"Operating threshold (90th percentile): {threshold:.8f}")
    print(f"Achieved development predicted-positive rate: {achieved_rate:.4%}")
    print("DEVELOPMENT/OOF diagnostics (not final performance estimates):")
    print(f"  Precision: {development_precision:.4f}")
    print(f"  Recall: {development_recall:.4f}")

    return result


if __name__ == "__main__":
    # Recreate the notebook's development partition without using held-out rows.
    dataset = pd.read_excel("bank-full-ml-ready.xlsx")
    labels = dataset["y"].map({"yes": 1, "no": 0})
    development_indices = train_test_split(
        np.arange(len(dataset)), test_size=0.2, stratify=labels, random_state=22
    )[0]
    X_development = dataset.drop(columns="y").iloc[development_indices]
    y_development = labels.iloc[development_indices]
    development_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=22)
    select_final_operating_threshold(X_development, y_development, development_cv)
