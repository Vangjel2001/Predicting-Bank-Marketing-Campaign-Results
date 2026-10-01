"""Measure age-band recoverability on the original subscription train/test rows."""

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


AGE_BANDS = ("Under 30", "30-44", "45-59", "60+")
AGE_EDGES = (-np.inf, 30, 45, 60, np.inf)
RESULTS_PATH = Path("bank-full-age-proxy-results.xlsx")
FIGURE_PATHS = {
    "LogisticRegression": Path("bank-full-age-proxy-logistic-regression-confusion-matrix.svg"),
    "XGBClassifier": Path("bank-full-age-proxy-xgboost-confusion-matrix.svg"),
}


def _age_band_codes(ages):
    if ages.isna().any() or not pd.api.types.is_numeric_dtype(ages):
        raise ValueError("Original age values must be complete and numeric")
    bands = pd.cut(ages, bins=AGE_EDGES, labels=AGE_BANDS, right=False)
    if bands.isna().any():
        raise ValueError("Some original age values could not be assigned to an age band")
    return bands.cat.codes.to_numpy()


def _save_confusion_matrix_svg(matrix, model_name, path):
    """Save a labelled, dependency-free vector figure; rows are actual bands."""
    cell, left, top = 94, 136, 104
    width, height = left + 4 * cell + 30, top + 4 * cell + 64
    maximum = max(int(matrix.max()), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Confusion matrix for {escape(model_name)}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="19" '
        f'font-family="Arial, sans-serif" font-weight="bold">{escape(model_name)} age-band confusion matrix</text>',
        f'<text x="{left + 2 * cell}" y="57" text-anchor="middle" font-size="14" '
        'font-family="Arial, sans-serif">Predicted age band</text>',
    ]
    for index, band in enumerate(AGE_BANDS):
        x = left + index * cell + cell / 2
        y = top + index * cell + cell / 2
        parts.append(
            f'<text x="{x}" y="{top - 13}" text-anchor="middle" font-size="13" '
            f'font-family="Arial, sans-serif">{escape(band)}</text>'
        )
        parts.append(
            f'<text x="{left - 13}" y="{y + 5}" text-anchor="end" font-size="13" '
            f'font-family="Arial, sans-serif">{escape(band)}</text>'
        )
        for predicted in range(4):
            value = int(matrix[index, predicted])
            intensity = value / maximum
            blue = round(246 - 138 * intensity)
            red = round(245 - 205 * intensity)
            green = round(249 - 164 * intensity)
            fill = f"#{red:02x}{green:02x}{blue:02x}"
            x0, y0 = left + predicted * cell, top + index * cell
            parts.append(
                f'<rect x="{x0}" y="{y0}" width="{cell}" height="{cell}" '
                f'fill="{fill}" stroke="white" stroke-width="2"/>'
            )
            parts.append(
                f'<text x="{x0 + cell / 2}" y="{y0 + cell / 2 + 7}" text-anchor="middle" '
                f'font-size="20" font-family="Arial, sans-serif" font-weight="bold" '
                f'fill="{"white" if intensity > 0.58 else "#172433"}">{value:,}</text>'
            )
    parts.append(
        f'<text x="18" y="{top + 2 * cell}" transform="rotate(-90 18 {top + 2 * cell})" '
        'text-anchor="middle" font-size="14" font-family="Arial, sans-serif">Actual age band</text>'
    )
    parts.append(
        f'<text x="{left}" y="{height - 18}" font-size="12" '
        'font-family="Arial, sans-serif" fill="#465467">Cell values are held-out test row counts.</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def run_age_proxy(X_train_validation, X_test):
    """Fit exactly two age-band models on development rows and score held-out rows."""
    if "age" not in X_train_validation or "age" not in X_test:
        raise ValueError("Both original feature sets must retain the original age column")
    if not X_train_validation.columns.equals(X_test.columns):
        raise ValueError("Development and test predictors must have the same columns")
    if {"y", "duration"}.intersection(X_train_validation.columns):
        raise ValueError("Subscription target and call duration cannot be predictors")
    if not X_train_validation.index.is_unique or not X_test.index.is_unique:
        raise ValueError("Train and test row identities must be unique")
    if not X_train_validation.index.intersection(X_test.index).empty:
        raise ValueError("Development and test rows overlap")

    y_age_train = _age_band_codes(X_train_validation["age"])
    y_age_test = _age_band_codes(X_test["age"])
    labels = list(range(len(AGE_BANDS)))
    if set(y_age_train) != set(labels) or set(y_age_test) != set(labels):
        raise ValueError("Every age band must be present in both row sets")

    X_proxy_train = X_train_validation.drop(columns="age")
    X_proxy_test = X_test.drop(columns="age")
    if not X_proxy_train.index.equals(X_train_validation.index):
        raise ValueError("Dropping age changed development row identities")
    if not X_proxy_test.index.equals(X_test.index):
        raise ValueError("Dropping age changed test row identities")
    numeric_columns = X_proxy_train.select_dtypes(exclude="object").columns.to_list()
    categorical_columns = X_proxy_train.select_dtypes(include="object").columns.to_list()
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
    ])
    models = {
        "LogisticRegression": LogisticRegression(random_state=22, max_iter=2000),
        "XGBClassifier": XGBClassifier(
            random_state=22, objective="multi:softprob", eval_metric="mlogloss",
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=4,
        ),
    }

    overall_rows, recall_rows = [], []
    for name, classifier in models.items():
        pipeline = Pipeline([("preprocess", preprocessor), ("model", classifier)])
        pipeline.fit(X_proxy_train, y_age_train)
        predictions = pipeline.predict(X_proxy_test)
        matrix = confusion_matrix(y_age_test, predictions, labels=labels)
        band_recalls = recall_score(
            y_age_test, predictions, labels=labels, average=None, zero_division=0
        )
        overall_rows.append({
            "model": name,
            "accuracy": accuracy_score(y_age_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_age_test, predictions),
            "macro_f1": f1_score(y_age_test, predictions, labels=labels, average="macro"),
            "development_rows": len(y_age_train),
            "test_rows": len(y_age_test),
        })
        for index, band in enumerate(AGE_BANDS):
            recall_rows.append({
                "model": name,
                "age_band": band,
                "test_support": int(matrix[index].sum()),
                "correctly_predicted": int(matrix[index, index]),
                "recall": float(band_recalls[index]),
            })
        _save_confusion_matrix_svg(matrix, name, FIGURE_PATHS[name])

    overall = pd.DataFrame(overall_rows)
    per_band = pd.DataFrame(recall_rows)
    with pd.ExcelWriter(RESULTS_PATH, engine="openpyxl") as writer:
        for sheet_name, frame, percent_columns in (
            ("Overall metrics", overall, ("accuracy", "balanced_accuracy", "macro_f1")),
            ("Per-band recall", per_band, ("recall",)),
        ):
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            sheet = writer.sheets[sheet_name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column_number, column_name in enumerate(frame.columns, start=1):
                letter = get_column_letter(column_number)
                sheet.column_dimensions[letter].width = max(
                    len(column_name), *(len(str(value)) for value in frame[column_name])
                ) + 3
                if column_name in percent_columns:
                    for row_number in range(2, len(frame) + 2):
                        sheet.cell(row_number, column_number).number_format = "0.00%"
    return overall, per_band


if __name__ == "__main__":
    dataset = pd.read_excel("bank-full-ml-ready.xlsx")
    X = dataset.drop(columns="y")
    subscription_y = dataset["y"].map({"yes": 1, "no": 0})
    X_train_validation, X_test, _, _ = train_test_split(
        X, subscription_y, test_size=0.2, stratify=subscription_y, random_state=22
    )
    overall, per_band = run_age_proxy(X_train_validation, X_test)
    print(overall.to_string(index=False))
    print("\nPer-band recall:\n" + per_band.to_string(index=False))
    print(f"\nSaved {RESULTS_PATH} and both confusion-matrix SVG figures.")
