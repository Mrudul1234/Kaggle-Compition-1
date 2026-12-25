# Predicting Smartphone Addiction | AUC 0.96

Binary classification for [Kaggle Playground Series S6E8](https://www.kaggle.com/competitions/playground-series-s6e8): predict the probability that a person is addicted to their smartphone from usage habits and a few personal attributes. The metric is ROC-AUC.

**Kaggle notebook:** [Predicting Smartphone Addiction | AUC 0.96](https://www.kaggle.com/code/mrudulmistri/predicting-smartphone-addiction-auc-0-96)

## Data

| Split | Rows | Columns |
|---|---|---|
| Train | 691,369 | 14 |
| Test | 296,302 | 13 |

- **Target:** `addicted_label` (about 71% of training rows are positive)
- **Numeric features:** `age`, `daily_screen_time_hours`, `social_media_hours`, `gaming_hours`, `work_study_hours`, `sleep_hours`, `notifications_per_day`, `app_opens_per_day`, `weekend_screen_time`
- **Categorical features:** `gender`, `stress_level`, `academic_work_impact`

`train.csv` is not included in this repository. Download it from the competition page.

## Exploratory analysis

- No duplicate rows.
- All 12 features have missing values, from about 4% (`age`, `gender`) to 19% (`social_media_hours`).
- The target rate is almost the same whether a value is missing or present, so missingness alone carries little signal.
- The notebook also covers distributions, box plots, target rate by feature and a correlation heatmap.

## Feature engineering

| Feature | Definition |
|---|---|
| `entertainment_hours` | social media + gaming |
| `other_screen_hours` | \|daily screen time − (social media + gaming)\| |
| `social_screen_ratio` | social media / daily screen time |
| `gaming_screen_ratio` | gaming / daily screen time |
| `screen_sleep_ratio` | daily screen time / sleep |
| `screen_work_ratio` | daily screen time / work and study |
| `weekend_extra_screen` | weekend screen time − daily screen time |
| `weekend_screen_ratio` | weekend screen time / daily screen time |
| `opens_per_screen_hour` | app opens / daily screen time |

Missing-value indicator columns were also tried and mostly left out of the models.

## Models and results

Cross-validation uses 5-fold stratified splits with `random_state=42`.

| Model | Validation | ROC-AUC |
|---|---|---|
| XGBoost | 5-fold CV | 0.9635 |
| LightGBM | 5-fold CV | 0.9629 |
| CatBoost | 5-fold CV | 0.9583 |
| XGBoost | 80/20 hold-out | 0.9636 |
| Final submission cell (LightGBM) | 85/15 hold-out | 0.9483 |

The final cell trains XGBoost and LightGBM with different settings from the cross-validation runs and picks the blend weight on the hold-out set. It gave all the weight to LightGBM.

A baseline XGBoost model without the engineered features reached 0.897 hold-out accuracy.

XGBoost hyperparameters were searched with Optuna. The search code is kept in the notebook, commented out.

## Repository

| File | Description |
|---|---|
| `project.ipynb` | EDA, feature engineering, training and submission |
| `test.csv` | Competition test data |
| `sample_submission.csv` | Submission format |
| `submission.csv` | Predicted probabilities for the test set |

## How to run

Requires Python 3.12 or newer.

```bash
git clone https://github.com/Mrudul1234/Kaggle-Compition-1.git
cd Kaggle-Compition-1
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm catboost scipy jupyter
```

Put `train.csv` in the same folder, then open the notebook:

```bash
jupyter notebook project.ipynb
```

Training several models on about 690,000 rows can take a long time, especially the CatBoost cross-validation.
