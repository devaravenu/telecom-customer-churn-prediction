# No-Churn Telecom – Customer Churn Prediction

## Project Overview

This project explores customer churn in the telecommunications sector and builds machine learning models to estimate whether a customer may leave the service.

The project is structured as an end-to-end data science workflow, covering data understanding, exploratory data analysis, data cleaning, feature engineering, preprocessing, model development, evaluation, churn-risk scoring, and campaign-oriented prediction exports.

## Business Objectives

- Explore customer information and identify patterns associated with churn.
- Build classification models to predict customer churn.
- Generate customer-level churn probabilities and risk scores.
- Create a `CHURN-FLAG` prediction:
  - `1` / `YES`: predicted to churn.
  - `0` / `NO`: predicted not to churn.
- Demonstrate how a telecom marketing team could prioritize retention activities.

## Dataset

The notebook was developed using a telecom customer dataset with **243,553 rows and 14 original columns**.

The fields include customer identifier, telecom partner, gender, age, state, city, pincode, registration date, number of dependents, estimated salary, calls made, SMS sent, data used, and the churn target.

The observed target distribution in the project was approximately:

- No churn (`0`): 79.95%
- Churn (`1`): 20.05%

**Dataset availability:** The dataset is not included in this repository. Place the permitted dataset file in the project folder and name it `telecom_churn_data.csv`, or update the path in the notebook. Only share the dataset if its licence or provider terms allow redistribution.

## Project Workflow

1. Business understanding and problem definition
2. Data loading and initial inspection
3. Exploratory data analysis
4. Data quality checks and cleaning
5. Feature engineering
6. Statistical and visual analysis
7. Train-test split and preprocessing
8. Machine learning model development
9. Cross-validation and model evaluation
10. Feature-importance analysis
11. Churn probability and risk segmentation
12. Export of customer prediction and campaign files
13. Business observations, recommendations, and limitations

## Models and Tools

The notebook imports and uses:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Extra Trees
- Histogram-based Gradient Boosting
- XGBoost

Main Python libraries include Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, imbalanced-learn, XGBoost, and Joblib.

## Evaluation and Important Limitation

Model evaluation in this project showed very limited predictive discrimination:

- Best reported cross-validation ROC-AUC: approximately **0.5033**.
- Selected model test ROC-AUC: approximately **0.4992**.

These results are close to random-ranking performance (ROC-AUC 0.50). Therefore, the current model should be treated as an educational/experimental project and **must not be used for real customer targeting or operational retention decisions**.

The churn-risk categories and campaign exports are demonstrations based on the model's predicted probabilities. They are not validated business thresholds. Feature importance indicates model associations and does not establish causal relationships.

## Repository Structure

```text
telecom-customer-churn-prediction/
├── No-Churn Telecom Prediction (2).ipynb
├── README.md
├── requirements.txt
└── telecom_churn_data.csv   # not included; provide locally if permitted
```

## Installation

It is recommended to create and activate a virtual environment.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and run the cells in order after placing the dataset in the expected location.

## Outputs

Depending on the notebook execution, generated outputs include:

- Customer-level churn predictions.
- Predicted churn probabilities and risk scores.
- Predicted churn flags and risk categories.
- A compact marketing campaign prediction CSV.

Generated files may not be present in the repository until the notebook is executed.

## Disclaimer

This project is for learning and demonstration purposes. The dataset may contain personal or customer-level fields. Do not publish identifiable customer records, credentials, private business information, or data that you are not authorized to share.
