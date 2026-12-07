# Bank Term-Deposit Subscription Prediction

An MSc research implementation using the **UCI Bank Marketing `bank-full` dataset** to compare subscription classifiers, imbalance-handling strategies, predictive performance, and computational cost. A lightweight Tkinter prototype demonstrates individual predictions using a saved fitted pipeline.

The main modeling task uses information available **before a call**. Call `duration` is excluded because it is known only after the call. The prototype also excludes explicit `age` and deploys **XGBoost — No Handling — Without Age**.

## Start here

1. **Review the results:** open [bank-full-thesis-results.xlsx](bank-full-thesis-results.xlsx). It contains the consolidated experimental tables in 14 worksheets.
2. **Understand the experiments:** open [Machine_Learning_Models.ipynb](Machine_Learning_Models.ipynb) and read its markdown and saved cell outputs. Viewing results does not require rerunning the searches.
3. **Try the prototype:** follow the setup instructions below, then run `python bank_term_deposit_prediction_app.py` locally.

If you downloaded a ZIP, extract the entire project first. Keep the notebooks, Python modules, datasets, and `saved_models/` directory together.

## Project contents

| File or directory | Purpose |
|---|---|
| [bank-full.xlsx](bank-full.xlsx) | Source dataset: 45,211 observations and subscription target `y`. |
| [bank-full-ml-ready.xlsx](bank-full-ml-ready.xlsx) | Modeling data exported by preprocessing, with `duration` removed. |
| [Data_Preprocessing_Before_Data_Analysis.ipynb](Data_Preprocessing_Before_Data_Analysis.ipynb) | Initial data inspection and preparation for exploratory analysis. |
| [Data_Analysis_Categorical_Features.ipynb](Data_Analysis_Categorical_Features.ipynb) | Categorical exploration and statistical analysis. |
| [Data_Analysis_Numerical_Features.ipynb](Data_Analysis_Numerical_Features.ipynb) | Numerical exploration and statistical analysis. |
| [Data_Preprocessing_Before_Machine_Learning.ipynb](Data_Preprocessing_Before_Machine_Learning.ipynb) | Prepares the pre-call modeling dataset. |
| [Machine_Learning_Models.ipynb](Machine_Learning_Models.ipynb) | Main development searches, selection, final evaluation, and supporting analyses. |
| [data_analysis_functions.py](data_analysis_functions.py) | Shared exploratory-analysis helpers. |
| [bank_term_deposit_prediction_app.py](bank_term_deposit_prediction_app.py) | Desktop prediction interface and input-validation/prediction helper. |
| [saved_models/](saved_models/) | Serialized fitted pipelines, model selection, thresholds, parameters, and metadata. |
| [bank-full-thesis-results.xlsx](bank-full-thesis-results.xlsx) | Consolidated result tables. |
| `bank-full-*.svg`, `bank-full-*.png` | Saved feature-importance and confusion-matrix figures. |

For the full narrative, read the five notebooks in the order shown above: initial preprocessing, categorical analysis, numerical analysis, modeling preprocessing, then machine learning.

## Experimental approach

- **Split:** stratified 80% development / 20% held-out test, with `random_state=22`. Development means the 36,168 rows used for fitting, cross-validation, and threshold choice; the remaining 9,043 rows form the test set.
- **Preprocessing:** numerical standardization and categorical one-hot encoding are fitted inside pipelines. `unknown` categorical values are retained as a category.
- **Training strategies:** No Handling, majority-class undersampling, SMOTENC, and Cost Sensitive fitting where supported. Resampling occurs within training folds before one-hot encoding.
- **Searches:** GridSearchCV or RandomizedSearchCV with shuffled stratified five-fold CV. Best candidates are refitted using scikit-learn's `average_precision` scorer.
- **Selection:** a one-standard-error-style rule identifies near-best CV candidates; the simplest qualifying training strategy and recorded fit time determine the finalist. This is a pragmatic selection rule, not a significance test.
- **Final operating point:** a fixed illustrative 10% development call-volume budget. The score cutoff is the 90th percentile of development out-of-fold scores and is saved before final test evaluation.
- **Test reporting:** accuracy, precision, recall, specificity, F1, ROC-AUC, Average Precision, and confusion-matrix counts. Model and threshold decisions use development data.

The **23 with-age configurations** comprise six model families under three strategies, plus five supported Cost Sensitive configurations:

| Model family | No Handling | Undersampling | SMOTENC | Cost Sensitive |
|---|:---:|:---:|:---:|:---:|
| Logistic Regression | Yes | Yes | Yes | Yes |
| Decision Tree | Yes | Yes | Yes | Yes |
| LinearSVC / Linear SVM | Yes | Yes | Yes | Yes |
| MLPClassifier | Yes | Yes | Yes | — |
| Random Forest | Yes | Yes | Yes | Yes |
| XGBoost | Yes | Yes | Yes | Yes |

Historical tables label LinearSVC as `SVM`. Kernel SVM was replaced for scalability. KNN and the separate TensorFlow/Keras network were removed with supervisor approval. MLPClassifier remains the neural-network representative; the recorded scikit-learn 1.5.1 environment does not support the sample-weighted fitting required for its Cost Sensitive variant.

### Reading the metrics and age analyses

`pr_auc` denotes **Average Precision (PR-AUC)** calculated by scikit-learn, rather than trapezoidal integration of a precision-recall curve. The main CV table exports metric values as percentage numbers: `45.46` means 45.46%. Other sheets can use fractions, so check their headers and values before comparing them.

The archived F1-tuned out-of-fold threshold table is exploratory: choosing and reporting the tuned threshold on the same scores gives optimistic F1. It does not provide the final model's operating threshold or final test performance.

The age analyses address three separate questions:

1. **Subscription ablation:** the selected XGBoost / No Handling configuration is retuned without age on the same development rows, then compared on the same test rows. Each age variant has its own threshold for the same development budget.
2. **Age-proxy recoverability:** Logistic Regression and XGBoost predict the age bands `Under 30`, `30-44`, `45-59`, and `60+` from remaining predictors.
3. **Descriptive disparity:** final subscription-model selection rates and subscriber recall are grouped by true `Under 60` and `60+` test ages. True age is used only for grouping after scoring the no-age model.

Observed group differences alone do not establish a causal explanation or demonstrate discrimination. Campaign period composition and different group subscription rates affect interpretation. The random split evaluates performance within this historical benchmark; it does not establish performance on a future campaign.

## Consolidated results workbook

| Worksheet | Contents |
|---|---|
| `CV Results` | Main 23-configuration development comparison, best parameters, fold scores, variability, and fit times. |
| `Model Selection` | Near-best candidates and the selected finalist. |
| `Operating Threshold` | Development diagnostics for the selected with-age operating point. |
| `Final Test` | Held-out results for the with-age finalist at the default and locked operating points. |
| `Threshold Tuning` | Archived exploratory F1-threshold results. |
| `Age Ablation` | With-age versus retuned without-age subscription results. |
| `Age Ablation CV Folds` | Fold-level age-ablation comparison. |
| `Age Ablation Notes` | Supporting protocol notes. |
| `Age Proxy` | Overall age-band prediction metrics. |
| `Age Proxy Per-Band Recall` | Recall for each age band and proxy model. |
| `Age Disparity` | Counts, selection rates, and subscriber recall by final model and age group. |
| `Feature Importance` | Model-specific transformed-feature importance for the selected with-age model. |
| `Feature Importance Permutation` | Original-input permutation importance for that model. |
| `Runtime` | Recorded CV fit times and separately measured inference times for all 23 configurations. |

Feature interpretation concerns the **selected with-age XGBoost model**. The prototype uses its separately retuned **without-age** counterpart. Permutation importance measures decrease in test Average Precision over 10 repeats; model-specific importance concerns transformed inputs, including one-hot categories.

Runtime training figures are the best candidate's mean CV fit time, not total search time. Inference includes preprocessing and uses one full-test-batch warm-up followed by 20 timed `predict(X_test)` calls per saved estimator. Loading time is excluded. Per-prediction time is the mean batch time divided by the test row count; it is not a separate measurement of one-row GUI latency. Timings depend on the measurement environment.

## Local setup

The machine-learning notebook records **Python 3.12.7**. The core saved package versions are in [package_versions.json](saved_models/with_age/package_versions.json):

| Package | Recorded version |
|---|---|
| scikit-learn | 1.5.1 |
| imbalanced-learn | 0.12.3 |
| XGBoost | 3.3.0 |
| NumPy | 1.26.4 |
| pandas | 2.2.2 |
| joblib | 1.4.2 |

For Windows PowerShell, open a terminal in the extracted project directory and create an isolated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.1 imbalanced-learn==0.12.3 xgboost==3.3.0 joblib==1.4.2 openpyxl matplotlib scipy jupyterlab ipykernel
```

These commands use the recorded core versions; the project does not contain a complete dependency lock file. Additional notebook and plotting dependencies above are unpinned. Use a Python installation that includes Tkinter. `python -m tkinter` checks that a desktop Tk window can open; Tkinter is supplied with Python rather than installed with pip.

On macOS/Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Tkinter may need to be installed through the operating system's package manager.

### Launch the desktop prototype

```powershell
.\.venv\Scripts\python.exe bank_term_deposit_prediction_app.py
```

The application loads these existing artifacts relative to its own file:

| Artifact | Path |
|---|---|
| Fitted no-age pipeline | [saved_models/without_age/final_model_without_age.joblib](saved_models/without_age/final_model_without_age.joblib) |
| Authoritative no-age threshold | [saved_models/without_age/operating_threshold.json](saved_models/without_age/operating_threshold.json) |
| Deployment inputs and options | [saved_models/without_age/final_model_without_age_metadata.json](saved_models/without_age/final_model_without_age_metadata.json) |

Enter all 14 required raw inputs and select **Predict subscription**. Dropdowns supply categorical options; numerical fields are validated. The fitted pipeline performs preprocessing internally and returns an estimated subscription probability plus a **YES/NO** result:

```text
probability = pipeline.predict_proba(input_frame)[:, 1]
YES when probability >= saved no-age threshold; otherwise NO
```

The saved no-age cutoff is approximately **0.279402**. The app reads the JSON artifact rather than hard-coding this number. The with-age cutoff is approximately **0.286082** and belongs to a different pipeline. The 10% rule describes the development call-list budget; a fixed cutoff does not guarantee exactly 10% selection in a future batch.

The GUI requests neither `age` nor `duration`. Its expected inputs are `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `campaign`, `pdays`, `previous`, and `poutcome`. Metadata and the fitted pipeline remain the authority for column order, types, and categorical options. The app validates their consistency at startup and does not retrain the model.

Tkinter requires a local graphical desktop. Use a local terminal rather than a hosted Colab session to launch the interface.

### Open the notebooks

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Open notebooks from the project directory so relative dataset and module paths resolve. In VS Code, select the `.venv` interpreter as the notebook kernel. Saved outputs can be read without executing cells. For Colab, upload the supporting modules and data and set the working directory accordingly before running code.

## Supporting experiment modules

| Module | Responsibility |
|---|---|
| [final_model_selection.py](final_model_selection.py) | Applies the development CV selection rule and records the finalist. |
| [final_operating_threshold.py](final_operating_threshold.py) | Derives the with-age cutoff from development out-of-fold scores. |
| [final_test_evaluation.py](final_test_evaluation.py) | Evaluates the saved finalist and exports final artifacts. |
| [age_ablation.py](age_ablation.py) | Retunes without age, saves that pipeline and threshold, and compares age variants. |
| [age_proxy.py](age_proxy.py) | Fits age-band proxy classifiers and exports metrics and confusion matrices. |
| [age_disparity.py](age_disparity.py) | Groups saved final-model test predictions by true age. |
| [final_feature_interpretation.py](final_feature_interpretation.py) | Extracts model-specific importance and calculates pipeline permutation importance. |
| [model_runtime.py](model_runtime.py) | Benchmarks saved best-estimator inference and joins existing CV fit times. |

### Reviewing results versus rerunning experiments

The individual result workbooks were intentionally consolidated into `bank-full-thesis-results.xlsx` and removed. Several historical notebook cells and supporting modules still read or write those original filenames, such as `bank-full-ml-models-cv-results.xlsx`. **The saved notebook outputs and consolidated workbook are the review entry points; the full historical workflow is not a one-command rerun from the consolidated files.**

A deliberate rerun requires resolving those historical input paths and executing prerequisite cells in order. For example, the former CV table is now the `CV Results` worksheet. Running later modules directly can fail on an absent original file. Running searches, threshold selection, or the age-ablation module can also replace saved artifacts. Review the code and use a separate project copy before reproducing experiments. None of this is necessary to view the existing results or run the saved prototype.

The saved model manifest maps all 23 configurations to filenames: [model_artifact_manifest.json](saved_models/with_age/model_artifact_manifest.json). [best_parameters.json](saved_models/with_age/best_parameters.json) records their chosen parameters. [final_selection.json](saved_models/final_selection.json) records the with-age finalist; `saved_models/final/` holds its final model copy and threshold. Preserve the model files and corresponding metadata together.

## Troubleshooting

| Problem | What to check |
|---|---|
| `ModuleNotFoundError` | Install dependencies into the same environment used by the terminal or notebook kernel. |
| Missing model or metadata at startup | Extract the complete project, retaining the `saved_models/without_age/` directory and its files. |
| Model-loading compatibility error | Compare installed versions with `package_versions.json`; use the recorded environment for saved estimators. |
| Missing legacy result workbook during a rerun | Read the consolidated sheet instead when reviewing; see the historical-path notes above before reproducing. |
| A script cannot find its input dataset | Run experiment scripts with the project root as the working directory. |
| Tkinter cannot open a window | Use a local desktop session with Tkinter installed. |

## Academic use

This repository uses a historical, anonymized benchmark to study model behavior. Its results do not establish present-day banking performance or readiness for operational deployment.

**Academic prototype only. This application is for thesis demonstration purposes and must not be used to make real banking or customer-contact decisions.**
