"""Interpret only the CV-selected final with-age subscription estimator."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import joblib
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


SELECTION_PATH = Path("saved_models/final_selection.json")
MODEL_PATH = Path("saved_models/final/final_model_with_age.joblib")
METADATA_PATH = Path("saved_models/final/final_model_with_age_metadata.json")
RESULTS_PATH = Path("bank-full-final-model-feature-importance.xlsx")
FIGURE_PATHS = {
    "model_specific": Path("bank-full-final-model-transformed-importance-top20.svg"),
    "permutation": Path("bank-full-final-model-permutation-importance-top20.svg"),
}
N_REPEATS = 10


def _save_bar_svg(frame, name_column, value_column, title, subtitle, path):
    """Save a compact horizontal bar chart without an optional plotting package."""
    rows = frame.head(20)
    values = rows[value_column].to_numpy(dtype=float)
    low, high = min(0.0, float(values.min())), max(0.0, float(values.max()))
    if low == high:
        high = 1.0
    left, top, chart_width, row_height = 350, 90, 440, 30
    width, height = 940, top + len(rows) * row_height + 45
    zero_x = left + chart_width * (-low) / (high - low)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="22" y="31" font-size="20" font-family="Arial, sans-serif" '
        f'font-weight="bold" fill="#182c45">{escape(title)}</text>',
        f'<text x="22" y="55" font-size="12" font-family="Arial, sans-serif" '
        f'fill="#52647a">{escape(subtitle)}</text>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
        f'y2="{top + len(rows) * row_height}" stroke="#65758a" stroke-width="1"/>',
    ]
    for index, row in rows.reset_index(drop=True).iterrows():
        label = escape(str(row[name_column]))
        value = float(row[value_column])
        endpoint = left + chart_width * (value - low) / (high - low)
        bar_x = min(zero_x, endpoint)
        bar_width = max(abs(endpoint - zero_x), 1.0)
        y = top + index * row_height
        fill = "#2672ae" if value >= 0 else "#ba6558"
        parts.extend([
            f'<text x="335" y="{y + 18}" text-anchor="end" font-size="12" '
            f'font-family="Arial, sans-serif" fill="#263b53">{label}</text>',
            f'<rect x="{bar_x:.1f}" y="{y + 4}" width="{bar_width:.1f}" '
            f'height="18" fill="{fill}"/>',
            f'<text x="808" y="{y + 18}" font-size="12" '
            f'font-family="Arial, sans-serif" fill="#263b53">{value:+.4f}</text>',
        ])
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _format_sheet(sheet, frame):
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for number, column in enumerate(frame.columns, start=1):
        width = max(len(column), *(len(str(value)) for value in frame[column])) + 3
        sheet.column_dimensions[get_column_letter(number)].width = min(width, 70)
        if column in {"model_importance", "mean_ap_drop", "std_ap_drop"}:
            for row in range(2, len(frame) + 2):
                sheet.cell(row, number).number_format = "0.0000"


def run_final_feature_interpretation(X_test, y_test):
    """Use the fitted finalist and held-out rows without changing model selection."""
    with SELECTION_PATH.open(encoding="utf-8") as file:
        selection = json.load(file)
    with METADATA_PATH.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if selection["age_setting"] != "With age" or metadata["age_included"] is not True:
        raise ValueError("The selected final estimator must be the with-age model")
    for selection_key, metadata_key in (
        ("model_name", "model"), ("strategy", "strategy"),
        ("selected_artifact_key", "artifact_key"),
    ):
        if selection[selection_key] != metadata[metadata_key]:
            raise ValueError("Final model metadata differs from the CV selection")
    if Path(metadata["serialized_model_path"]) != MODEL_PATH:
        raise ValueError("Final model metadata points to another estimator")
    if not X_test.index.is_unique or not X_test.index.equals(y_test.index):
        raise ValueError("Held-out predictors and labels need matching unique row indices")
    if "age" not in X_test.columns or {"y", "duration"}.intersection(X_test.columns):
        raise ValueError("Use original with-age test predictors without target or duration")
    if not np.isin(np.asarray(y_test), [0, 1]).all():
        raise ValueError("Held-out subscription labels must be binary 0/1")

    pipeline = joblib.load(MODEL_PATH)
    if not X_test.columns.equals(pd.Index(pipeline.feature_names_in_)):
        raise ValueError("Held-out features differ from the fitted final pipeline inputs")
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]
    expected_types = {
        "XGBoost": XGBClassifier,
        "Random Forest": RandomForestClassifier,
        "Decision Tree": DecisionTreeClassifier,
        "Logistic Regression": LogisticRegression,
        "SVM": LinearSVC,
        "MLP": MLPClassifier,
    }
    if not isinstance(model, expected_types[selection["model_name"]]):
        raise ValueError("Saved final estimator type differs from the CV selection")

    model_specific = None
    if isinstance(model, (XGBClassifier, RandomForestClassifier, DecisionTreeClassifier,
                          LogisticRegression, LinearSVC)):
        transformed_names = np.asarray(preprocessor.get_feature_names_out(), dtype=str)
        if isinstance(model, (LogisticRegression, LinearSVC)):
            if model.coef_.shape != (1, len(transformed_names)):
                raise ValueError("Expected one binary coefficient per transformed feature")
            coefficients = model.coef_[0].astype(float)
            model_specific = pd.DataFrame({
                "transformed_feature": transformed_names,
                "coefficient": coefficients,
                "absolute_coefficient": np.abs(coefficients),
            }).sort_values("absolute_coefficient", ascending=False, kind="stable")
            plot_column = "absolute_coefficient"
            plot_title = "Top 20 transformed coefficient magnitudes"
            plot_subtitle = "Signed coefficients are reported in the workbook; magnitude sets the rank."
        else:
            importances = np.asarray(model.feature_importances_, dtype=float)
            if len(importances) != len(transformed_names):
                raise ValueError("Transformed names and fitted feature importances differ")
            model_specific = pd.DataFrame({
                "transformed_feature": transformed_names,
                "model_importance": importances,
            }).sort_values("model_importance", ascending=False, kind="stable")
            plot_column = "model_importance"
            plot_title = "Top 20 transformed model-specific importances"
            plot_subtitle = "Fitted tree importance for numeric columns and individual one-hot levels."
        model_specific = model_specific.head(20).reset_index(drop=True)
        model_specific.insert(0, "rank", np.arange(1, len(model_specific) + 1))
        _save_bar_svg(
            model_specific, "transformed_feature", plot_column,
            plot_title, plot_subtitle, FIGURE_PATHS["model_specific"],
        )

    permutation = permutation_importance(
        pipeline, X_test, y_test, scoring="average_precision",
        n_repeats=N_REPEATS, random_state=22,
    )
    permutation_table = pd.DataFrame({
        "original_feature": X_test.columns,
        "mean_ap_drop": permutation.importances_mean,
        "std_ap_drop": permutation.importances_std,
    }).sort_values("mean_ap_drop", ascending=False, kind="stable").reset_index(drop=True)
    permutation_table.insert(0, "rank", np.arange(1, len(permutation_table) + 1))
    _save_bar_svg(
        permutation_table, "original_feature", "mean_ap_drop",
        "Original-feature permutation importance",
        "Mean held-out average-precision decrease across 10 shuffles per feature.",
        FIGURE_PATHS["permutation"],
    )

    with pd.ExcelWriter(RESULTS_PATH, engine="openpyxl") as writer:
        if model_specific is not None:
            model_specific.to_excel(writer, sheet_name="Model-specific top 20", index=False)
            _format_sheet(writer.sheets["Model-specific top 20"], model_specific)
        permutation_table.to_excel(writer, sheet_name="Permutation original", index=False)
        _format_sheet(writer.sheets["Permutation original"], permutation_table)
    return model_specific, permutation_table


if __name__ == "__main__":
    dataset = pd.read_excel("bank-full-ml-ready.xlsx")
    X = dataset.drop(columns="y")
    y = dataset["y"].map({"yes": 1, "no": 0})
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=22
    )
    model_specific, permutation_table = run_final_feature_interpretation(X_test, y_test)
    if model_specific is not None:
        print("Model-specific top 20:\n" + model_specific.to_string(index=False))
    print("\nPermutation importance:\n" + permutation_table.to_string(index=False))
    print(f"\nSaved {RESULTS_PATH} and the applicable SVG figures.")
