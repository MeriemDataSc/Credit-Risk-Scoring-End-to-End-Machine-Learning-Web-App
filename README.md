# Credit Risk Scoring – End-to-End Machine Learning Web App

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)

## Description

An **end-to-end** data science project, from data exploration to the deployment of a machine learning model in a web application.

The application supports loan approval decisions. From a few details about the applicant, it predicts whether the application has a **low default risk** (loan approved) or a **high default risk** (loan rejected).

The model is a **logistic regression** trained with scikit-learn and served through a **Flask** application with an HTML/CSS interface.

## Objectives

- Explore and prepare a real loan application dataset (missing values, encoding of categorical variables).
- Compare several classification algorithms and select the best one.
- Reduce the model to the most useful variables, so the application stays simple to use.
- Deploy the model in a web application that returns a credit decision in real time.

## Application preview

![Credit Risk Assessment application](images/app_screenshot.jpg)

The user fills in three fields:

| Field | Variable | Values |
|---|---|---|
| Credit history | `Credit_History` | 1 = past repayments met, 0 = repayment incident |
| Marital status | `Married` | 1 = married, 0 = other |
| Co-applicant monthly income | `CoapplicantIncome` | numeric amount |

The application then displays the decision: **APPROVED – Low Default Risk** or **REJECTED – High Credit Repayment Risk**.

## Project workflow

```mermaid
flowchart LR
    A[Loan data<br/>614 applications] --> B[Data preparation<br/>missing values, encoding]
    B --> C[Exploratory analysis]
    C --> D[Modeling<br/>Logistic Regression, KNN, Decision Tree]
    D --> E[Feature selection<br/>3 variables kept]
    E --> F[Final model<br/>model.pkl]
    F --> G[Flask application<br/>app.py + templates]
    G --> H[Credit decision<br/>in the browser]
```

## Methodology

### 1. Data

The project uses the public **Loan Prediction** dataset (Analytics Vidhya, available on Kaggle): 614 loan applications and 13 variables.

- **Explanatory variables:** gender, marital status, dependents, education, self-employment, applicant and co-applicant income, loan amount and term, credit history, property area.
- **Target variable:** `Loan_Status` (Y = loan approved, N = loan rejected), recoded as 1 / 0.

### 2. Data preparation

- Split of the variables into categorical and numerical.
- Missing values:
  - categorical variables: replaced with the most frequent category;
  - numerical variables: filled with the next value (backward fill).
- Encoding of categorical variables with `LabelEncoder`.
- Removal of the `Loan_ID` identifier.

### 3. Exploratory analysis

- Target distribution: 422 approved loans and 192 rejected. The classes are imbalanced.
- Loan decision crossed with credit history, gender, marital status, education and self-employment.
- Relationship between income (applicant, co-applicant) and the decision.

**Credit history** clearly stands out as the most discriminating factor.

### 4. Modeling

- Train/test split (80% / 20%), **stratified** on the target to keep the share of approved loans in both sets.
- Three classification models compared:
  - **Logistic Regression**;
  - **K-Nearest Neighbors (KNN)**;
  - **Decision Tree**.
- Metric: **accuracy** on the test set.
- **Logistic Regression** was selected as the final model, as it achieved the highest accuracy.

### 5. Feature selection

The models were retrained on only three variables: `Credit_History`, `Married` and `CoapplicantIncome`. Logistic regression keeps the same accuracy as with all 11 variables, and the application form becomes much simpler.

### 6. Deployment

- The final model is saved with `pickle` (`model.pkl`).
- `app.py` loads the model, receives the form data (`/predict` route) and sends the decision back to the HTML page.
- The interface uses a Jinja2 template (`templates/index.html`) and a stylesheet (`static/style.css`).

## Results

Accuracy on the test set (123 applications):

| Model | 11 variables | 3 variables |
|---|---|---|
| **Logistic Regression** | **85.4%** | **85.4%** |
| Decision Tree | 67.5% | 70.7% |
| KNN | 65.0% | 69.9% |

For comparison, a model that approved every loan would reach an accuracy of about 69% (the share of the majority class).

- **Logistic Regression** performs best: it is the model deployed in the application.
- Reducing the model to 3 variables **does not lower** its accuracy.
- In the final model, **credit history** has by far the largest weight: a repayment incident sharply lowers the probability of approval.

## Limitations and next steps

- **Evaluation:** accuracy alone is not enough with imbalanced classes. Next steps are the confusion matrix, precision, recall, F1 score and AUC, plus cross-validation.
- **Preparation:** backward-fill imputation depends on the row order; median or model-based imputation would be more robust. A scikit-learn `Pipeline` (imputation, scaling, model) would make the processing fully reproducible.
- **Models:** test other algorithms (random forest, gradient boosting) and tune hyperparameters.
- **Fairness:** marital status is a personal characteristic. Using it in a real credit decision raises a non-discrimination issue; a production version should replace it with financial variables (income, loan amount and term, debt-to-income ratio).
- **Application:** show the default probability next to the decision, validate user inputs and deploy the application online (Render, Heroku…).

## Tools

| Tool | Use |
|---|---|
| **Python** | Main language |
| **pandas, NumPy** | Data preparation |
| **Matplotlib, seaborn** | Exploratory analysis and visualization |
| **scikit-learn** | Encoding, train/test split, modeling, evaluation |
| **pickle** | Model serialization |
| **Flask, Jinja2** | Web application and page rendering |
| **HTML, CSS** | User interface |
| **Jupyter Notebook** | Analysis and modeling |

## Repository structure

```
Credit-risk-app/
├── README.md
├── requirements.txt         # Python dependencies
├── .gitignore
├── model_credit.ipynb       # preparation, exploration, modeling
├── model.pkl                # final model (logistic regression)
├── app.py                   # Flask application
├── templates/
│   └── index.html           # web page (form + result)
├── static/
│   ├── style.css            # styling
│   └── *.jpg / *.jpeg       # interface images
└── images/
    └── app_screenshot.jpg   # application screenshot
```

## Usage

1. Clone the repository and install the dependencies:

```bash
git clone https://github.com/MeriemDataSc/Credit-risk-app.git
cd Credit-risk-app
pip install -r requirements.txt
```

2. Run the application:

```bash
python app.py
```

3. Open http://127.0.0.1:5000 in a browser, fill in the form and click **EVALUATE RISK**.

To retrain the model, download the `train_u6lujuX_CVtuZ9i` file from the Loan Prediction dataset, place it at the root of the repository and run `model_credit.ipynb`. The data file is not included in the repository.

## Author

**Meriem Arour** – Master's in Econometrics and Data Science (M2), Aix-Marseille University

[LinkedIn](https://www.linkedin.com/in/meriem-arour) · [GitHub](https://github.com/MeriemDataSc)
