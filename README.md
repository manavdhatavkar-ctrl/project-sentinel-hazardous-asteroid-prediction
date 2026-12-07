# Project Sentinel — Hazardous Asteroid Prediction AI

Project Sentinel is a supervised machine-learning project that classifies Near-Earth Object (NEO) observations as **hazardous** or **non-hazardous** using selected physical and observational features.

The project covers exploratory data analysis, group-aware train/test splitting, imbalanced classification, model comparison, hyperparameter search, evaluation, permutation feature importance, model serialization, and an interactive Jupyter Notebook prediction interface.

> **Scope and safety note:** This is an educational machine-learning experiment that predicts labels in a supplied dataset. It is not an operational asteroid-impact prediction system, does not calculate impact probability or perform orbital propagation, and must not be used for real-world planetary-defence decisions.

## Project at a glance

| Item | Details |
|---|---|
| Project name | Project Sentinel — Hazardous Asteroid Prediction AI |
| Problem type | Supervised binary classification |
| Target | `hazardous` |
| Dataset size | 90,836 observations, 10 columns |
| Unique NEO identifiers | 27,423 |
| Final estimator | `HistGradientBoostingClassifier` |
| Hyperparameter search | `RandomizedSearchCV` with group-aware cross-validation |
| Model artifact | `hazardous_asteroid_model.joblib` |
| Notebook interface | Jupyter Notebook with `ipywidgets` |
| Python used during development | 3.12.10 |
| Internship context | Machine Learning internship at Internship Studio (iStudio) |

## Repository contents

```text
project-sentinel-hazardous-asteroid-prediction/
│
├── data/
│   └── README.md
│
├── hazardous_asteroid_prediction_final.ipynb
├── hazardous_asteroid_model.joblib
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset itself is not included. Its redistribution permission and exact upstream source have not yet been independently confirmed. See [`data/README.md`](data/README.md) for provenance and setup information.

## Problem statement and objectives

The objective is to train a binary classifier that predicts whether a NEO observation is labelled hazardous or non-hazardous in the supplied dataset.

The project objectives are to:

- inspect and explore the supplied NEO dataset;
- examine class imbalance and feature relationships;
- prevent repeated observations of the same NEO from appearing in both training and test sets;
- compare Logistic Regression, Random Forest, and HistGradientBoosting;
- tune HistGradientBoosting using group-aware cross-validation;
- evaluate the selected model using multiple classification metrics;
- inspect feature importance using permutation importance; and
- save the selected estimator and demonstrate interactive inference in a notebook.

## Dataset

The dataset was obtained during my Machine Learning internship at **Internship Studio (iStudio)**. The exact upstream source and redistribution terms have not yet been confirmed. The project therefore does not redistribute the CSV file.

The supplied dataset has 90,836 rows and these 10 columns:

| Column | Role / description |
|---|---|
| `id` | NEO identifier; used for grouping during data splitting, not as a model feature |
| `name` | NEO name |
| `est_diameter_min` | Estimated minimum diameter |
| `est_diameter_max` | Estimated maximum diameter |
| `relative_velocity` | Relative velocity |
| `miss_distance` | Miss distance |
| `orbiting_body` | Orbiting body recorded in the dataset |
| `sentry_object` | Sentry-object Boolean field |
| `absolute_magnitude` | Absolute magnitude |
| `hazardous` | Binary target label |

### Dataset checks and class distribution

The notebook's dataset inspection reported:

- **90,836** observations and **10** columns;
- **27,423** unique NEO identifiers and **63,413** repeated identifier observations;
- no missing values;
- no duplicate complete rows; and
- one consistent `hazardous` label per NEO identifier (no conflicting labels were found).

| Target class | Count | Share |
|---|---:|---:|
| Non-hazardous (`False`) | 81,996 | 90.27% |
| Hazardous (`True`) | 8,840 | 9.73% |
| **Total** | **90,836** | **100%** |

The target is imbalanced. The notebook also found that `orbiting_body` contains only `Earth` and `sentry_object` contains only `False` in this dataset. These constant fields do not provide variation for the classifier. The final model uses four numerical features listed below.

### Getting the dataset

To run the full notebook, place an authorized copy of the dataset at:

```text
data/neo.csv
```

The notebook reads the data from that relative path. Do not redistribute the dataset unless the relevant provider or rights holder has granted permission. Additional provenance notes are in [`data/README.md`](data/README.md).

## Exploratory data analysis

The notebook includes:

- dataset shape, columns, data types, missing-value, and duplicate checks;
- target counts and class proportions;
- descriptive statistics;
- comparisons of numerical features by hazardous label;
- correlation analysis;
- inspection of constant fields;
- repeated-observation counts per NEO; and
- checks that each NEO identifier has a consistent target label.

The number of observations per NEO varies: the notebook reports a mean of approximately 3.31 observations and a maximum of 43 observations for one NEO. This repeated-observation structure informed the validation strategy.

## Feature selection and preprocessing

The final model feature set is:

1. `est_diameter_min`
2. `relative_velocity`
3. `miss_distance`
4. `absolute_magnitude`

The `id` field is kept separately as a grouping variable and is not passed to the estimator. The remaining dataset fields are not used as predictive inputs. In particular, `est_diameter_max` was not selected because the notebook's analysis found it to be almost perfectly proportional to `est_diameter_min` in the supplied data.

`StandardScaler` is fitted on the training features and applied to the test features for Logistic Regression. The tree-based models use the original, unscaled numerical features.

The Logistic Regression, Random Forest, and HistGradientBoosting configurations use balanced class weights to account for the minority hazardous class.

## Group-aware train/test split

The dataset contains multiple observations for many of the same NEO identifiers. A row-wise random split could place observations associated with one NEO in both training and test sets. To reduce this leakage risk, the notebook uses `StratifiedGroupKFold` with:

- `n_splits=5`;
- `shuffle=True`; and
- `random_state=42`.

The first generated fold is used as the train/test split.

| Split | Observations | Unique NEO IDs | Non-hazardous | Hazardous |
|---|---:|---:|---:|---:|
| Training | 72,668 | 21,938 | 65,596 | 7,072 |
| Testing | 18,168 | 5,485 | 16,400 | 1,768 |

The notebook explicitly checks the group identifiers and reports **zero NEO IDs shared between the training and test sets**. The same group-aware principle is used in the hyperparameter-search cross-validation.

## Model development

Three classifier families were evaluated:

### Logistic Regression

- `class_weight="balanced"`
- `max_iter=1000`
- `random_state=42`
- trained using standardized features

### Random Forest

- `n_estimators=200`
- `class_weight="balanced"`
- `random_state=42`
- `n_jobs=-1`
- trained using the original numerical features

### HistGradientBoosting

The initial HistGradientBoosting model used:

- `learning_rate=0.1`;
- `max_iter=200`;
- `max_leaf_nodes=31`;
- `class_weight="balanced"`; and
- `random_state=42`.

All models were evaluated on the same held-out test set using accuracy, precision, recall, F1-score, and ROC-AUC.

## Hyperparameter optimization

`RandomizedSearchCV` was used to tune `HistGradientBoostingClassifier`. The search used a three-fold `StratifiedGroupKFold` splitter, ROC-AUC scoring, 10 sampled configurations, and 30 total cross-validation fits.

The search configuration included:

| Parameter | Values searched |
|---|---|
| `learning_rate` | `0.03`, `0.05`, `0.08`, `0.1`, `0.15` |
| `max_iter` | `100`, `150`, `200`, `250`, `300` |
| `max_leaf_nodes` | `15`, `31`, `63` |
| `min_samples_leaf` | `20`, `30`, `50`, `75` |
| `l2_regularization` | `0.0`, `0.1`, `1.0`, `5.0` |

The best cross-validation ROC-AUC reported in the notebook was **0.91**. The selected hyperparameters were:

```python
{
    "min_samples_leaf": 75,
    "max_leaf_nodes": 15,
    "max_iter": 150,
    "learning_rate": 0.1,
    "l2_regularization": 5.0
}
```

## Evaluation results

The following metrics are from the notebook's held-out test set. Precision, recall, and F1-score refer to the positive (`hazardous=True`) class.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 78.90% | 30.46% | 91.06% | 45.65% | 0.8788 |
| Random Forest | 87.37% | 38.13% | 47.79% | 42.42% | 0.9034 |
| HistGradientBoosting (initial) | 79.98% | 32.18% | 95.48% | 48.14% | 0.9090 |
| **HistGradientBoosting (tuned)** | **79.52%** | **31.93%** | **97.62%** | **48.12%** | **0.9075** |

### Selected model and trade-off

The tuned HistGradientBoosting model was selected for its **97.62% recall** on the hazardous class. This means it identified 1,726 of the 1,768 hazardous-labelled test observations. This recall comes with a substantial false-positive count, so the model is better understood as a high-recall experimental screening classifier than as a definitive decision system.

### Confusion matrix

Rows are actual classes and columns are predicted classes, ordered as `False` (non-hazardous) and `True` (hazardous):

| Actual / Predicted | Non-hazardous (`False`) | Hazardous (`True`) |
|---|---:|---:|
| Non-hazardous (`False`) | 12,721 | 3,679 |
| Hazardous (`True`) | 42 | 1,726 |

- True negatives: **12,721**
- False positives: **3,679**
- False negatives: **42**
- True positives: **1,726**

The 3,679 false positives illustrate the precision/recall trade-off: many observations predicted as hazardous were labelled non-hazardous in the held-out dataset.

## Explainability: permutation feature importance

The notebook calculates permutation importance for the tuned estimator on the held-out test set using ROC-AUC scoring, 10 repeats, and `random_state=42`.

| Feature | Mean importance | Standard deviation |
|---|---:|---:|
| `absolute_magnitude` | 0.2014 | 0.0055 |
| `miss_distance` | 0.0243 | 0.0016 |
| `est_diameter_min` | 0.0243 | 0.0021 |
| `relative_velocity` | 0.0097 | 0.0014 |

`absolute_magnitude` had the largest measured permutation importance in this evaluation. Permutation importance describes the change in model score when a feature is shuffled; it does not establish a causal or scientific relationship.

The notebook also includes prediction examples, a confusion-matrix visualization, an ROC curve, and a written interpretation of model findings.

## Saved model and prediction

The tuned estimator is serialized using Joblib as:

```text
hazardous_asteroid_model.joblib
```

The model file is approximately **277.79 KB**. It expects these four named input columns:

```text
est_diameter_min
relative_velocity
miss_distance
absolute_magnitude
```

The saved artifact was independently loaded and tested with a sample input. The following example reproduces that inference pattern:

```python
import joblib
import pandas as pd

model = joblib.load("hazardous_asteroid_model.joblib")

sample = pd.DataFrame({
    "est_diameter_min": [0.1],
    "relative_velocity": [50000.0],
    "miss_distance": [40000000.0],
    "absolute_magnitude": [22.0],
})

prediction = model.predict(sample)[0]
probabilities = model.predict_proba(sample)[0]
hazardous_probability = probabilities[list(model.classes_).index(True)]

print("Prediction:", "HAZARDOUS" if prediction else "NON-HAZARDOUS")
print(f"Hazardous probability: {hazardous_probability:.2%}")
```

For the illustrative sample above, the tested model returned `HAZARDOUS` with a hazardous-class probability of approximately **55.07%**. This is an example model output, not a real-world asteroid risk assessment.

The notebook also contains an `ipywidgets` interface with inputs for minimum diameter, relative velocity, miss distance, and absolute magnitude. It displays the predicted class and hazardous-class probability inside Jupyter.

> **Model loading note:** Joblib uses Python object serialization. Only load model files from sources you trust. For the closest reproduction of this artifact, use the same Python and scikit-learn versions listed below; compatibility across different scikit-learn versions is not guaranteed.

## Installation and usage

### Requirements

The project was developed using Python **3.12.10**. The dependencies and versions used in the development environment are pinned in [`requirements.txt`](requirements.txt).

### 1. Clone the repository

After the repository has been published, clone it using its GitHub URL:

```bash
git clone https://github.com/manavdhatavkar-ctrl/project-sentinel-hazardous-asteroid-prediction.git
cd project-sentinel-hazardous-asteroid-prediction
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Prepare the dataset for notebook execution

Obtain an authorized copy of the dataset and place it at `data/neo.csv`. The CSV is not included in this repository because redistribution permission has not been confirmed.

### 5. Open and run the notebook

Open `hazardous_asteroid_prediction_final.ipynb` in VS Code or Jupyter, select the environment created above as the kernel, and run the cells. Full notebook execution requires the dataset at `data/neo.csv`. The interactive prediction interface requires Jupyter widget support.

### Run inference without the dataset

The saved model can be used for inference without loading the training CSV. Install the pinned dependencies and run the standalone prediction example in the previous section from the repository root.

## Limitations and responsible use

- **Dataset imbalance:** Only 9.73% of the supplied observations have the positive hazardous label.
- **False positives:** The tuned model produced 3,679 false positives on the held-out test set, alongside 42 false negatives.
- **Dataset coverage:** The model uses four numerical features from this particular supplied dataset. Some other columns are constant in the supplied data.
- **Repeated observations:** Group-aware splitting prevents the same NEO identifier from occurring in both train and test sets in this experiment. It does not establish generalization to every future observation or independently collected population.
- **External validation:** The reported metrics are from one held-out group-aware split of this dataset. Independent external validation has not been demonstrated.
- **Probability calibration:** The model's `predict_proba` outputs have not been separately calibrated or validated as real-world event probabilities.
- **Scientific scope:** The classifier predicts the dataset's `hazardous` label from selected features. It does not compute orbital trajectories, collision probabilities, or impact consequences.

The results should therefore be interpreted as a portfolio-level machine-learning experiment, not as an authoritative hazard determination.

## Future improvements

- Verify and document the dataset's original source, attribution, and redistribution terms.
- Evaluate the model on an independently sourced dataset or a suitable future-time holdout.
- Study the precision-recall trade-off at different decision thresholds.
- Assess probability calibration if probability estimates are to be interpreted.
- Investigate additional scientifically relevant features and their availability.
- Add automated tests for feature schema, model loading, and prediction behavior.
- Separate reusable inference code from notebook experimentation if the project is extended into an API or application.

## Technologies

- **Language:** Python
- **Data handling:** Pandas, NumPy
- **Machine learning:** scikit-learn
- **Models:** Logistic Regression, Random Forest, HistGradientBoosting
- **Model selection:** RandomizedSearchCV, StratifiedGroupKFold
- **Visualization:** Matplotlib, Seaborn
- **Explainability:** permutation feature importance
- **Serialization:** Joblib
- **Interactive notebook UI:** Jupyter, IPython, ipywidgets

## Internship acknowledgement

Project Sentinel was developed as part of my Machine Learning internship at **Internship Studio (iStudio)**. The work provided practical experience with data exploration, imbalanced classification, group-aware validation, model comparison, hyperparameter tuning, evaluation, model interpretation, and model serialization.

## Author

**Manav Dhatavkar**  
GitHub: [@manavdhatavkar-ctrl](https://github.com/manavdhatavkar-ctrl)

## License and dataset rights

No open-source license has been added to this repository. Until a license is selected and the relevant ownership and permission questions are resolved, public visibility should not be interpreted as permission to reuse or redistribute the project contents.

The internship-provided dataset is intentionally excluded pending confirmation of its upstream source and redistribution rights.
