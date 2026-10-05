"""Small academic Tkinter prototype for the saved no-age subscription model."""

import json
import math
from numbers import Integral, Real
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont, messagebox, ttk

import joblib
import pandas as pd
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parent
DEPLOYMENT_METADATA_PATH = (
    PROJECT_ROOT / "saved_models/without_age/final_model_without_age_metadata.json"
)
NO_AGE_MODEL_PATH = Path("saved_models/without_age/final_model_without_age.joblib")
NO_AGE_THRESHOLD_PATH = Path("saved_models/without_age/operating_threshold.json")

FIELD_LABELS = {
    "job": "Job",
    "marital": "Marital status",
    "education": "Education",
    "default": "Credit in default",
    "balance": "Account balance",
    "housing": "Housing loan",
    "loan": "Personal loan",
    "contact": "Contact type",
    "day": "Contact day (1-31)",
    "month": "Contact month",
    "campaign": "Contacts in this campaign",
    "pdays": "Days since previous contact (-1 if none)",
    "previous": "Previous contacts",
    "poutcome": "Previous campaign outcome",
}


def increase_default_fonts(root):
    """Make the Tk fonts used by standard widgets one point larger."""
    for name in root.tk.call("font", "names"):
        if name.startswith("Tk"):
            named_font = tkfont.nametofont(name, root=root)
            size = int(named_font.cget("size"))
            if size:
                named_font.configure(size=size + (1 if size > 0 else -1))


class InputValidationError(ValueError):
    """A missing or invalid customer input that can be shown to the user."""


class SubscriptionPredictor:
    """Load one fitted no-age pipeline and its locked operating threshold."""

    def __init__(self):
        with DEPLOYMENT_METADATA_PATH.open(encoding="utf-8") as file:
            self.metadata = json.load(file)

        if (
            self.metadata["model_family"] != "XGBoost"
            or self.metadata["strategy"] != "No Handling"
            or self.metadata["age_required"] is not False
            or self.metadata["duration_required"] is not False
            or self.metadata["age_included"] is not False
        ):
            raise ValueError("Deployment metadata does not describe the no-age XGBoost model")
        if Path(self.metadata["model_file_path"]) != NO_AGE_MODEL_PATH:
            raise ValueError("Deployment metadata points to the wrong model file")
        if Path(self.metadata["operating_threshold_metadata_path"]) != NO_AGE_THRESHOLD_PATH:
            raise ValueError("Deployment metadata points to the wrong threshold file")
        if self.metadata["serialized_model_path"] != self.metadata["model_file_path"]:
            raise ValueError("Saved model paths in deployment metadata disagree")

        with (PROJECT_ROOT / NO_AGE_THRESHOLD_PATH).open(encoding="utf-8") as file:
            operating = json.load(file)
        if (
            operating["model"] != "XGBoost"
            or operating["strategy"] != "No Handling"
            or operating["age_included"] is not False
            or operating["score_method"] != "predict_proba[:, 1]"
            or operating["target_call_volume"] != 0.10
            or self.metadata["target_call_volume"] != operating["target_call_volume"]
        ):
            raise ValueError("Saved no-age threshold does not match the deployment rule")
        self.threshold = float(operating["threshold"])
        if not 0 < self.threshold < 1 or self.threshold != self.metadata["operating_threshold"]:
            raise ValueError("Deployment metadata disagrees with the saved no-age threshold")

        self.pipeline = joblib.load(PROJECT_ROOT / NO_AGE_MODEL_PATH)
        if not isinstance(self.pipeline.named_steps["model"], XGBClassifier):
            raise ValueError("The saved no-age model is not XGBoost")
        self.expected_columns = list(self.metadata["expected_original_input_columns"])
        self.numeric_columns = list(self.metadata["numeric_columns"])
        self.categorical_columns = list(self.metadata["categorical_columns"])
        self.categorical_options = self.metadata["categorical_options"]
        self.numeric_input_types = self.metadata["numeric_input_types"]
        if self.expected_columns != list(self.pipeline.feature_names_in_):
            raise ValueError("GUI input columns differ from the fitted pipeline inputs")
        if (
            len(self.expected_columns) != len(self.numeric_columns) + len(self.categorical_columns)
            or set(self.expected_columns) != set(self.numeric_columns + self.categorical_columns)
            or set(self.numeric_columns).intersection(self.categorical_columns)
            or set(self.categorical_options) != set(self.categorical_columns)
            or set(self.numeric_input_types) != set(self.numeric_columns)
            or {"age", "duration", "y"}.intersection(self.expected_columns)
        ):
            raise ValueError("Deployment input definitions are incomplete or inconsistent")
        if list(self.pipeline.classes_) != [0, 1]:
            raise ValueError("The model's positive subscription class is not column 1")

    def prepare_input(self, input_values):
        """Validate raw inputs and keep the exact fitted column order and data types."""
        missing = [column for column in self.expected_columns if column not in input_values]
        unexpected = set(input_values) - set(self.expected_columns)
        if missing:
            raise InputValidationError(f"Please provide {FIELD_LABELS.get(missing[0], missing[0])}.")
        if unexpected:
            raise InputValidationError(f"Unexpected input: {', '.join(sorted(unexpected))}.")

        row = {}
        for column in self.expected_columns:
            raw_value = input_values[column]
            label = FIELD_LABELS.get(column, column)
            if raw_value is None or str(raw_value).strip() == "":
                raise InputValidationError(f"Please enter or select {label}.")
            if column in self.categorical_columns:
                value = str(raw_value).strip()
                if value not in self.categorical_options[column]:
                    raise InputValidationError(f"Please select a valid option for {label}.")
                row[column] = value
            elif self.numeric_input_types[column] == "integer":
                if isinstance(raw_value, bool):
                    raise InputValidationError(f"{label} must be a whole number.")
                if isinstance(raw_value, Integral):
                    value = int(raw_value)
                elif (
                    isinstance(raw_value, Real)
                    and math.isfinite(raw_value)
                    and float(raw_value).is_integer()
                ):
                    value = int(raw_value)
                else:
                    try:
                        value = int(str(raw_value).strip())
                    except ValueError as error:
                        raise InputValidationError(f"{label} must be a whole number.") from error
                if column == "day" and not 1 <= value <= 31:
                    raise InputValidationError("Contact day must be between 1 and 31.")
                if column == "campaign" and value < 1:
                    raise InputValidationError("Contacts in this campaign must be at least 1.")
                if column == "pdays" and value < -1:
                    raise InputValidationError("Days since previous contact must be -1 or greater.")
                if column == "previous" and value < 0:
                    raise InputValidationError("Previous contacts cannot be negative.")
                row[column] = value
            else:
                try:
                    value = float(raw_value)
                except ValueError as error:
                    raise InputValidationError(f"{label} must be a number.") from error
                if not math.isfinite(value):
                    raise InputValidationError(f"{label} must be a finite number.")
                row[column] = value

        frame = pd.DataFrame([row], columns=self.expected_columns)
        for column in self.numeric_columns:
            dtype = "int64" if self.numeric_input_types[column] == "integer" else "float64"
            frame[column] = frame[column].astype(dtype)
        return frame

    def predict_subscription(self, input_values):
        """Return the subscription probability and saved-threshold YES/NO result."""
        frame = self.prepare_input(input_values)
        probability = float(self.pipeline.predict_proba(frame)[:, 1][0])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("The saved model returned an invalid probability")
        outcome = "YES" if probability >= self.threshold else "NO"
        return probability, outcome


class TermDepositApp:
    """Simple raw-feature form for the saved predictor."""

    def __init__(self, root, predictor):
        self.root = root
        self.predictor = predictor
        self.variables = {}
        increase_default_fonts(root)
        root.title("Bank term-deposit prediction — academic prototype")
        root.geometry("1040x720")
        root.minsize(850, 650)

        outer = ttk.Frame(root, padding=20)
        outer.pack(fill="both", expand=True)
        ttk.Label(
            outer, text=predictor.metadata["model_display_name"],
            font=("Arial", 20, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            outer,
            text=(
                "Enter pre-call customer and campaign details. Age is not used. "
                "Call duration is excluded because it is known only after the phone call."
            ),
            wraplength=960,
        ).pack(anchor="w", pady=(8, 12))

        form = ttk.LabelFrame(outer, text="Required model inputs", padding=12)
        form.pack(fill="both", expand=True)
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        rows_per_side = (len(predictor.expected_columns) + 1) // 2
        first_widget = None
        for index, column in enumerate(predictor.expected_columns):
            side, row = divmod(index, rows_per_side)
            field = ttk.Frame(form, padding=(6, 3))
            field.grid(row=row, column=side, sticky="ew", padx=8, pady=2)
            field.columnconfigure(0, weight=1)
            ttk.Label(field, text=FIELD_LABELS.get(column, column) + " *").grid(
                row=0, column=0, sticky="w"
            )
            variable = tk.StringVar()
            self.variables[column] = variable
            if column in predictor.categorical_columns:
                widget = ttk.Combobox(
                    field, textvariable=variable,
                    values=predictor.categorical_options[column],
                    state="readonly", width=36,
                )
            else:
                widget = ttk.Entry(field, textvariable=variable, width=38)
            widget.grid(row=1, column=0, sticky="ew", pady=(3, 0))
            if first_widget is None:
                first_widget = widget

        ttk.Button(outer, text="Predict subscription", command=self._predict).pack(
            anchor="w", pady=(14, 8)
        )
        self.result = ttk.Label(outer, text="Enter all fields, then select Predict subscription.",
                                font=("Arial", 13, "bold"))
        self.result.pack(anchor="w", pady=(2, 5))
        ttk.Label(
            outer,
            text=(
                f"Saved operating threshold: {predictor.threshold:.2%} "
                f"(probability ≥ {predictor.threshold:.6f}). "
                "This is the illustrative 10% development campaign call-volume rule."
            ),
            wraplength=960,
        ).pack(anchor="w", pady=(3, 4))
        ttk.Label(
            outer,
            text=(
                "The probability estimates term-deposit subscription. YES or NO uses the "
                "saved operating threshold, not the model's default 50% cutoff."
            ),
            wraplength=960,
        ).pack(anchor="w")
        ttk.Label(
            outer,
            text=(
                "Academic prototype only. This application is for thesis demonstration "
                "purposes and must not be used to make real banking or customer-contact decisions."
            ),
            wraplength=960,
            foreground="#595959",
        ).pack(anchor="w", pady=(12, 0))
        if first_widget is not None:
            first_widget.focus_set()

    def _predict(self):
        values = {column: variable.get() for column, variable in self.variables.items()}
        try:
            probability, outcome = self.predictor.predict_subscription(values)
        except InputValidationError as error:
            messagebox.showerror("Check the input", str(error), parent=self.root)
            return
        except Exception as error:
            messagebox.showerror("Prediction unavailable", str(error), parent=self.root)
            return
        self.result.configure(
            text=(
                f"Predicted subscription: {outcome}    |    "
                f"Estimated subscription probability: {probability:.2%}"
            )
        )


def main():
    try:
        predictor = SubscriptionPredictor()
    except Exception as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Cannot start prototype", str(error), parent=root)
        root.destroy()
        return
    root = tk.Tk()
    TermDepositApp(root, predictor)
    root.mainloop()


if __name__ == "__main__":
    main()
