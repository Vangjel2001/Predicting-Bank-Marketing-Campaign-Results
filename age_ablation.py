"""Retune only the selected final configuration after removing explicit age."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


SELECTION_PATH = Path("saved_models/final_selection.json")
WITH_AGE_MODEL_PATH = Path("saved_models/final/final_model_with_age.joblib")
WITH_AGE_THRESHOLD_PATH = Path("saved_models/final/operating_threshold.json")
WITH_AGE_CV_PATH = Path("bank-full-ml-models-cv-results.xlsx")
WITHOUT_AGE_DIRECTORY = Path("saved_models/without_age")
WITHOUT_AGE_MODEL_PATH = WITHOUT_AGE_DIRECTORY / "final_model_without_age.joblib"
WITHOUT_AGE_METADATA_PATH = WITHOUT_AGE_DIRECTORY / "final_model_without_age_metadata.json"
WITHOUT_AGE_THRESHOLD_PATH = WITHOUT_AGE_DIRECTORY / "operating_threshold.json"
RESULTS_PATH = Path("bank-full-age-ablation-results.xlsx")
TARGET_CALL_VOLUME = 0.10


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=4, allow_nan=False)
        file.write("\n")


def _score_estimator(estimator, features, score_method):
    if score_method == "predict_proba[:, 1]":
        scores = estimator.predict_proba(features)[:, 1]
    elif score_method == "decision_function":
        scores = estimator.decision_function(features)
    else:
        raise ValueError(f"Unsupported score method: {score_method}")
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Estimator scores must be finite")
    return scores


def _test_metrics(estimator, features, labels, score_method, threshold):
    scores = _score_estimator(estimator, features, score_method)
    predicted_positive = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted_positive, labels=[0, 1]).ravel()
    return {
        "test_pr_auc": float(average_precision_score(labels, scores)),
        "test_roc_auc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predicted_positive)),
        "precision": float(precision_score(labels, predicted_positive, zero_division=0)),
        "recall": float(recall_score(labels, predicted_positive, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(labels, predicted_positive, zero_division=0)),
        "predicted_positive_rate": float(predicted_positive.mean()),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def run_age_ablation(
    X_train_validation, X_test, y_train_validation, y_test,
    X_train_validation_without_age, X_test_without_age,
):
    """Search on the existing development rows, lock threshold, then test both models."""
    with SELECTION_PATH.open(encoding="utf-8") as file:
        selection = json.load(file)
    if (selection["model_name"], selection["strategy"], selection["age_setting"]) != (
        "XGBoost", "No Handling", "With age"
    ):
        raise ValueError("This ablation is defined for the selected XGBoost/No Handling finalist")
    if "age" not in X_train_validation.columns or "age" not in X_test.columns:
        raise ValueError("Both original feature sets must include age")
    if not X_train_validation.index.equals(y_train_validation.index):
        raise ValueError("Development feature and target rows differ")
    if not X_test.index.equals(y_test.index):
        raise ValueError("Test feature and target rows differ")

    if not X_train_validation_without_age.equals(X_train_validation.drop(columns=["age"])):
        raise ValueError("Development no-age features differ beyond dropping age")
    if not X_test_without_age.equals(X_test.drop(columns=["age"])):
        raise ValueError("Test no-age features differ beyond dropping age")
    if not X_train_validation_without_age.index.equals(X_train_validation.index):
        raise ValueError("Dropping age changed development rows")
    if not X_test_without_age.index.equals(X_test.index):
        raise ValueError("Dropping age changed test rows")

    # Rebuild all feature-dependent preprocessing metadata from the no-age frame.
    numeric_cols_without_age = X_train_validation_without_age.select_dtypes(
        exclude=["object"]
    ).columns.to_list()
    categorical_cols_without_age = X_train_validation_without_age.select_dtypes(
        include=["object"]
    ).columns.to_list()
    categorical_indices_without_age = [
        X_train_validation_without_age.columns.get_loc(column)
        for column in categorical_cols_without_age
    ]
    if "age" in numeric_cols_without_age or "age" in categorical_cols_without_age:
        raise ValueError("Age is still included in the no-age preprocessing metadata")
    if set(numeric_cols_without_age + categorical_cols_without_age) != set(
        X_train_validation_without_age.columns
    ):
        raise ValueError("The no-age preprocessing lists do not cover all features")
    preprocessor_without_age = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols_without_age),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols_without_age,
            ),
        ]
    )
    # The selected No Handling strategy has no sampler or strategy-specific object.
    pipeline_without_age = ImbPipeline(
        [
            ("preprocess", preprocessor_without_age),
            ("model", XGBClassifier(random_state=22, eval_metric="logloss")),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=22)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "specificity": make_scorer(recall_score, pos_label=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    xgb_param_dist = {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [3, 4, 5],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
    }
    search = RandomizedSearchCV(
        estimator=pipeline_without_age,
        param_distributions=xgb_param_dist,
        n_iter=10,
        cv=cv,
        scoring=scoring,
        refit="pr_auc",
        random_state=22,
    )
    print("Retuning the selected XGBoost/No Handling configuration without age...", flush=True)
    search.fit(X_train_validation_without_age, y_train_validation)
    best_index = search.best_index_
    results = search.cv_results_
    fold_scores = [
        float(results[f"split{fold}_test_pr_auc"][best_index]) for fold in range(5)
    ]
    metadata = {
        "model": selection["model_name"],
        "strategy": selection["strategy"],
        "age_included": False,
        "search_type": "RandomizedSearchCV",
        "n_iter": 10,
        "random_state": 22,
        "cv": {"type": "StratifiedKFold", "n_splits": 5, "shuffle": True, "random_state": 22},
        "scoring": {
            "accuracy": "accuracy", "f1": "f1", "precision": "precision",
            "recall": "recall", "specificity": "recall_score(pos_label=0)",
            "roc_auc": "roc_auc", "pr_auc": "average_precision",
        },
        "refit": "pr_auc",
        "param_distributions": xgb_param_dist,
        "best_parameters": search.best_params_,
        "cv_pr_auc_mean": float(results["mean_test_pr_auc"][best_index]),
        "cv_pr_auc_std": float(results["std_test_pr_auc"][best_index]),
        "cv_pr_auc_fold_scores": fold_scores,
        "mean_fit_time_seconds": float(results["mean_fit_time"][best_index]),
        "numeric_columns": numeric_cols_without_age,
        "categorical_columns": categorical_cols_without_age,
        "categorical_indices": categorical_indices_without_age,
        "development_row_count": len(X_train_validation_without_age),
        "test_row_count": len(X_test_without_age),
        "serialized_model_path": WITHOUT_AGE_MODEL_PATH.as_posix(),
    }
    WITHOUT_AGE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, WITHOUT_AGE_MODEL_PATH)
    _write_json(WITHOUT_AGE_METADATA_PATH, metadata)
    print("Saved best no-age estimator and CV metadata.", flush=True)

    # Apply exactly the final model's illustrative 90th-percentile OOF rule.
    best_estimator = joblib.load(WITHOUT_AGE_MODEL_PATH)
    raw_oof_scores = cross_val_predict(
        clone(best_estimator), X_train_validation_without_age, y_train_validation,
        cv=cv, method="predict_proba", n_jobs=1,
    )
    oof_scores = np.asarray(raw_oof_scores[:, 1], dtype=float)
    if not np.isfinite(oof_scores).all():
        raise ValueError("No-age OOF scores must be finite")
    no_age_threshold = float(np.quantile(oof_scores, 1 - TARGET_CALL_VOLUME))
    oof_positive = oof_scores >= no_age_threshold
    threshold_record = {
        "model": selection["model_name"],
        "strategy": selection["strategy"],
        "age_included": False,
        "score_method": "predict_proba[:, 1]",
        "threshold": no_age_threshold,
        "target_call_volume": TARGET_CALL_VOLUME,
        "achieved_development_predicted_positive_rate": float(oof_positive.mean()),
        "development_oof_precision_at_threshold": float(
            precision_score(y_train_validation, oof_positive, zero_division=0)
        ),
        "development_oof_recall_at_threshold": float(
            recall_score(y_train_validation, oof_positive, zero_division=0)
        ),
        "diagnostic_label": "DEVELOPMENT/OOF diagnostics; not final performance estimates",
    }
    _write_json(WITHOUT_AGE_THRESHOLD_PATH, threshold_record)
    print("Saved independently learned no-age operating threshold.", flush=True)

    # The held-out test split is first accessed only after model and threshold are saved.
    with WITH_AGE_THRESHOLD_PATH.open(encoding="utf-8") as file:
        with_age_operating = json.load(file)
    if with_age_operating["target_call_volume"] != TARGET_CALL_VOLUME:
        raise ValueError("The with-age threshold has a different call-volume rule")
    if with_age_operating["artifact_key"] != selection["selected_artifact_key"]:
        raise ValueError("The with-age threshold belongs to another model")
    with_age_estimator = joblib.load(WITH_AGE_MODEL_PATH)
    with_age_metrics = _test_metrics(
        with_age_estimator, X_test, y_test, with_age_operating["score_method"],
        float(with_age_operating["threshold"]),
    )
    without_age_metrics = _test_metrics(
        best_estimator, X_test_without_age, y_test, threshold_record["score_method"],
        no_age_threshold,
    )
    with_age_cv = pd.read_excel(WITH_AGE_CV_PATH)
    finalist_cv = with_age_cv.loc[
        (with_age_cv["model"] == selection["model_name"])
        & (with_age_cv["strategy"] == selection["strategy"])
        & (with_age_cv["age_setting"] == selection["age_setting"])
    ]
    if len(finalist_cv) != 1:
        raise ValueError("Expected one with-age CV row for the selected finalist")
    finalist_cv = finalist_cv.iloc[0]
    if float(finalist_cv["cv_pr_auc_mean"]) != selection["cv_pr_auc_mean"]:
        raise ValueError("With-age CV workbook differs from the saved selection")

    with_age_values = {
        "model_family": selection["model_name"],
        "strategy": selection["strategy"],
        "cv_pr_auc_mean": float(finalist_cv["cv_pr_auc_mean"]) / 100,
        "cv_pr_auc_std": float(finalist_cv["cv_pr_auc_std"]) / 100,
        "best_parameters": json.dumps(selection["best_parameters"], sort_keys=True),
        "mean_fit_time_seconds": float(finalist_cv["mean_fit_time"]),
        "development_10pct_threshold": float(with_age_operating["threshold"]),
        **with_age_metrics,
    }
    without_age_values = {
        "model_family": selection["model_name"],
        "strategy": selection["strategy"],
        "cv_pr_auc_mean": metadata["cv_pr_auc_mean"],
        "cv_pr_auc_std": metadata["cv_pr_auc_std"],
        "best_parameters": json.dumps(search.best_params_, sort_keys=True),
        "mean_fit_time_seconds": metadata["mean_fit_time_seconds"],
        "development_10pct_threshold": no_age_threshold,
        **without_age_metrics,
    }
    comparison = pd.DataFrame(
        {
            "metric": list(with_age_values),
            "WITH AGE": list(with_age_values.values()),
            "WITHOUT AGE": [without_age_values[key] for key in with_age_values],
        }
    )
    cv_folds = pd.DataFrame({
        "fold": list(range(1, 6)),
        "WITH AGE": [float(finalist_cv[f"cv_pr_auc_fold_{fold}"]) / 100 for fold in range(1, 6)],
        "WITHOUT AGE": fold_scores,
    })
    notes = pd.DataFrame({"note": [
        "Both models use the original stratified train/test rows and target vectors.",
        "Only the selected XGBoost / No Handling configuration was retuned without age.",
        "Each threshold is the 90th percentile of its own development out-of-fold scores.",
        "All test threshold metrics use each model's separate 10% development call-volume threshold.",
        "PR-AUC and ROC-AUC use continuous test scores; all PR-AUC values are proportions (0 to 1).",
        "With-age CV results were originally saved rounded to two decimal percentage points.",
    ]})
    with pd.ExcelWriter(RESULTS_PATH) as writer:
        comparison.to_excel(writer, sheet_name="comparison", index=False)
        cv_folds.to_excel(writer, sheet_name="cv_folds", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)
    print(f"Saved comparison: {RESULTS_PATH}", flush=True)
    return comparison


if __name__ == "__main__":
    dataset = pd.read_excel("bank-full-ml-ready.xlsx")
    X = dataset.drop(columns="y")
    y = dataset["y"].map({"yes": 1, "no": 0})
    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=22
    )
    X_train_validation_without_age = X_train_validation.drop(columns=["age"])
    X_test_without_age = X_test.drop(columns=["age"])
    run_age_ablation(
        X_train_validation, X_test, y_train_validation, y_test,
        X_train_validation_without_age, X_test_without_age,
    )
