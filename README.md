# 💳 Loan Default Prediction

### Machine Learning-Based Credit Risk Assessment

## 1. Project Overview

Loan Default Prediction is a supervised machine learning project developed to estimate the probability of a borrower defaulting on a loan based on their financial information and loan characteristics.

Financial institutions face the challenge of assessing the creditworthiness of applicants before approving loans. Approving high-risk applications can result in financial losses, while rejecting reliable applicants can mean losing potential business opportunities.

This project addresses that challenge by developing a predictive classification model using **XGBoost (Extreme Gradient Boosting)**.

The model analyses borrower and loan-related attributes, identifies patterns associated with historical defaults, and generates a probability score indicating the likelihood of default.

The project also incorporates an interactive application interface that allows users to provide financial information and obtain loan risk predictions.

### Key Objectives

- Develop a machine learning model capable of predicting loan default risk.
- Analyse financial and borrower-related attributes to identify risk patterns.
- Perform data preprocessing and feature engineering to improve model reliability.
- Prevent data leakage by removing features that contain information unavailable at the time of loan approval.
- Address class imbalance during model training.
- Generate probability-based predictions rather than relying exclusively on binary classifications.
- Provide an interactive interface for testing loan applications.
- Evaluate model performance through classification metrics and graphical visualisations.

---

## 2. Problem Statement

Loan default is a significant challenge in the financial industry.

Traditional credit assessment methods may struggle to capture complex relationships between borrower characteristics, loan conditions and repayment behaviour.

The objective of this project is to build a supervised binary classification model that predicts whether a loan applicant is likely to default.

The prediction problem can be represented as:

**Input (X):** Financial and loan-related information about a borrower.

**Output (y):** Predicted loan default probability.

The target variable is defined as:

| Loan Status | Target Label |
|---|---|
| Fully Paid | 0 (Non-default) |
| Charged Off | 1 (Default) |
| Default | 1 (Default) |

The model learns from historical loan records and uses the identified patterns to estimate the default probability of new applicants.

---

## 3. Technology Stack

The project uses Python-based machine learning technologies alongside web development technologies for the user interface.

### Programming Language
- **Python:** Primary language for data preprocessing, feature engineering, model development, evaluation and prediction.
- **HTML5:** Used to structure the web interface.
- **CSS3:** Used to style and customise the frontend.

### Machine Learning
- **XGBoost:** Gradient boosting algorithm used to develop the binary classification model.
- **Scikit-learn:** Used for preprocessing pipelines, feature transformation, dataset splitting and model evaluation.

### Data Processing
- **Pandas:** Used for loading, cleaning, manipulating and analysing tabular loan data.
- **NumPy:** Used for numerical operations and data manipulation.

### Model Persistence
- **Joblib:** Used to serialize and save the trained machine learning pipeline for subsequent predictions.

### Application Development
- **Flask:** Python web framework for web application development.
- **Streamlit:** Used in the separate application implementation for interactive prediction functionality.
- **HTML and CSS:** Used for the browser-based frontend.

### Development Tools
- **Visual Studio Code:** Development environment.
- **Git and GitHub:** Source code management and version control.

### Technology Stack Summary

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | HTML5, CSS3 |
| Web Framework | Flask |
| Additional Application Interface | Streamlit |
| Machine Learning Algorithm | XGBoost |
| ML Framework | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Development Environment | VS Code |
| Version Control | Git, GitHub |

---

## 4. Dataset Description

The project uses historical loan information stored in a CSV dataset named `loan.csv`.

The dataset contains borrower information, financial attributes, loan characteristics and historical loan repayment outcomes.

These records are used to train the classification model to distinguish between defaulting and non-defaulting borrowers.

### Selected Features

| Feature | Description |
|---|---|
| `loan_amnt` | Total amount of money borrowed by the applicant. |
| `annual_inc` | Borrower's annual income. |
| `int_rate` | Interest rate associated with the loan. |
| `term` | Duration of the loan in months. |
| `grade` | Credit grade assigned to the borrower. |
| `dti` | Debt-to-income ratio, representing existing debt relative to income. |
| `loan_to_income` | Derived feature representing loan amount relative to annual income. |

### Target Variable

The target variable is named `target`.

- `0`: Loan fully repaid.
- `1`: Loan defaulted or charged off.

Records with loan statuses that do not represent either of these completed outcomes are excluded from binary classification training.

---

## 5. Data Preprocessing

Data preprocessing is an important stage because raw financial datasets frequently contain missing values, inconsistent formats and irrelevant information.

The following operations are performed:

### 5.1 Removing Sparse Columns

Columns containing more than 50% missing values are removed.

This reduces unnecessary dimensionality and prevents extremely incomplete attributes from affecting the modelling process.

### 5.2 Target Variable Creation

The original `loan_status` column is converted into a binary classification target.

- Fully Paid becomes 0.
- Charged Off and Default become 1.

Records without a valid target label are removed.

### 5.3 Removing Irrelevant Features

Columns such as identifiers and URLs are removed because they do not provide meaningful predictive information.

Examples include:

- `id`
- `member_id`
- `url`

### 5.4 Preventing Data Leakage

One of the most important preprocessing decisions is removing features that reveal information about loan repayment outcomes after the loan has already been issued.

Examples include:

- `recoveries`
- `collection_recovery_fee`
- `last_pymnt_amnt`
- `total_rec_prncp`
- `total_rec_int`
- `out_prncp`
- `out_prncp_inv`
- `total_pymnt`
- `total_pymnt_inv`
- `total_rec_late_fee`
- `last_paymnt_d`
- `last_credit_pull_d`

These attributes could artificially improve model performance because they contain information that would not necessarily be available when evaluating a new loan application.

Removing them helps ensure that the model learns from relevant borrower and loan characteristics rather than information generated after the lending decision.

### 5.5 Data Type Conversion

Certain attributes require conversion before they can be used effectively.

- Loan term values are extracted from their original string representation and converted into numerical month values.
- Interest rates have percentage symbols removed and are converted into numerical values.
- Invalid numerical conversions are handled as missing values.

### 5.6 Handling DTI Values

The Debt-to-Income ratio is cleaned by:

- Replacing invalid values such as -1 with missing values.
- Capping excessively high values at 100.

This helps prevent unrealistic observations from distorting the model.

---

## 6. Feature Engineering

Feature engineering involves creating additional variables that can provide useful information to the machine learning algorithm.

### Loan-to-Income Ratio

A derived feature named `loan_to_income` is created.

It represents the relationship between the requested loan amount and the borrower's annual income.

Formula:

`loan_to_income = loan_amnt / annual_inc`

This feature helps the model understand the relative financial burden of a loan.

For example, a loan of ₹10,00,000 may represent a manageable amount for someone earning ₹50,00,000 annually but a much larger financial commitment for someone earning ₹2,00,000.

The ratio provides additional context beyond the absolute loan amount.

The annual income denominator is protected against zero values, and extreme ratio values are capped during preprocessing.

---

## 7. Machine Learning Pipeline

The project follows a supervised learning approach using XGBoost.

### 7.1 Train-Test Split

The processed dataset is divided into training and testing subsets.

- Training data: 80%
- Testing data: 20%

The split uses:

- `random_state = 42`
- `stratify = y`

Stratification maintains approximately the same distribution of default and non-default records across both subsets.

### 7.2 Handling Missing Values

A preprocessing pipeline is created using Scikit-learn.

For numerical features:

- Missing values are replaced using median imputation.

For categorical features:

- Missing values are replaced using the most frequent category.

### 7.3 Categorical Encoding

The categorical feature `grade` is converted into numerical representations using One-Hot Encoding.

This allows the XGBoost classifier to process categorical information without treating credit grades as continuous numerical values.

The encoder uses:

`handle_unknown = "ignore"`

This prevents errors when previously unseen categories appear during prediction.

### 7.4 Class Imbalance Handling

Financial datasets may contain significantly different numbers of defaulting and non-defaulting borrowers.

To address this issue, the model uses XGBoost's `scale_pos_weight` parameter.

It is calculated using:

`scale_pos_weight = negative_samples / positive_samples`

This assigns additional importance to the minority default class during model training.

The value is calculated using the training subset to avoid introducing information from the test data.

---

## 8. XGBoost Model Configuration

The primary classification algorithm is XGBoost.

XGBoost is an ensemble learning algorithm based on gradient-boosted decision trees.

Instead of relying on a single decision tree, it builds multiple trees sequentially. Each successive tree attempts to improve upon the predictions made by the existing ensemble.

### Model Hyperparameters

| Parameter | Value | Purpose |
|---|---|---|
| `n_estimators` | 300 | Number of boosting trees. |
| `max_depth` | 6 | Maximum depth of individual trees. |
| `learning_rate` | 0.05 | Controls the contribution of each boosting iteration. |
| `subsample` | 0.8 | Uses 80% of training samples for each boosting iteration. |
| `colsample_bytree` | 0.8 | Uses 80% of available features for each tree. |
| `eval_metric` | logloss | Evaluation metric used during training. |
| `random_state` | 42 | Ensures reproducibility. |
| `scale_pos_weight` | Calculated dynamically | Helps address class imbalance. |
| `reg_alpha` | 1 | L1 regularization. |
| `reg_lambda` | 2 | L2 regularization. |

### Why XGBoost?

XGBoost was selected because:

- It captures nonlinear relationships between financial attributes.
- It can model complex interactions between different features.
- It performs effectively on structured and tabular datasets.
- It supports regularization to control model complexity.
- It provides probability estimates through `predict_proba()`.
- It supports class imbalance adjustments.

---

## 9. Model Evaluation

The trained model is evaluated using the testing dataset.

The primary evaluation metric used in the implementation is the **ROC-AUC (Receiver Operating Characteristic - Area Under the Curve)** score.

### ROC-AUC

ROC-AUC measures how effectively a classification model distinguishes between positive and negative classes across different classification thresholds.

A score closer to 1 indicates stronger discrimination between the two classes.

The project achieved an approximate ROC-AUC score of:

**0.803**

This indicates that the model demonstrates useful discriminatory ability when distinguishing between defaulting and non-defaulting borrowers.

ROC-AUC is particularly useful for this project because it evaluates the model's ability to rank borrowers by default risk without restricting evaluation to one particular classification threshold.

### Evaluation Visualisations

The `results/` directory contains graphical evaluation outputs generated during model assessment.

These include:

- **ROC Curve:** Illustrates the relationship between the true positive rate and false positive rate across classification thresholds.
- **Precision-Recall Curve:** Shows the relationship between precision and recall at different classification thresholds.
- **Confusion Matrix:** Provides a visual representation of correct and incorrect classification outcomes.

Both original and updated versions of certain evaluation plots are retained in the results directory.

These visualisations help interpret the model's classification behaviour beyond a single numerical evaluation metric.

---

## 10. Model Persistence

After training and evaluation, the complete machine learning pipeline is saved using Joblib.

The resulting file is stored inside the `models/` directory:

`models/loan_pipeline.pkl`

The saved pipeline includes:

- Numerical preprocessing.
- Missing-value imputation.
- Categorical preprocessing.
- One-Hot Encoding.
- The trained XGBoost classifier.

Saving the complete pipeline ensures that the same transformations used during training are applied when processing new loan applications.

This avoids the need to retrain the model whenever the prediction application starts.

---

## 11. Application Functionality

The project includes application code for interacting with the trained machine learning model.

The prediction workflow allows financial information to be supplied, processed and passed through the saved pipeline.

### Prediction Workflow

1. Load the trained machine learning pipeline.
2. Collect the required financial information.
3. Prepare the input in the expected feature format.
4. Apply the preprocessing transformations.
5. Generate the probability of loan default.
6. Compare the predicted probability against the configured decision threshold.
7. Display the prediction result.

### Prediction Logic

The default probability is calculated using:

`pipeline.predict_proba(df)[:, 1][0]`

The output represents the predicted probability of the default class.

The Streamlit implementation uses the following decision rule:

| Default Probability | Application Decision |
|---|---|
| Below 0.15 | Loan Approved |
| 0.15 or Above | Loan Rejected |

The threshold is configurable and determines how conservatively the application classifies loan applications.

### Input Validation

The application also includes basic input validation.

- Converts numerical inputs into floating-point values.
- Handles invalid numerical entries.
- Displays a warning if the supplied values cannot be converted into valid numbers.

This helps prevent invalid user input from interrupting the prediction process.

---

## 12. Project Structure

The repository is organised into separate directories for the trained model, evaluation results and frontend resources, alongside the Python implementation files.

```text
Loan-Default-Prediction/
│
├── models/
│   └── loan_pipeline.pkl
│       └── Saved machine learning pipeline
│
├── results/
│   ├── Confusion Matrix Updated.png
│   ├── Precision Recall Curve.png
│   ├── ROC Curve.png
│   ├── Screenshot 2026-04-15 203537....png
│   ├── confusion_matrix.png
│   ├── pr_curve.png
│   └── roc_curve.png
│       └── Model evaluation visualisations
│
├── static/
│   └── style.css
│       └── Frontend styling and presentation
│
├── templates/
│   └── index.html
│       └── HTML template for the web interface
│
├── .gitignore
│   └── Specifies files and directories excluded from Git tracking
│
├── README.md
│   └── Project documentation
│
├── app.py
│   └── Application entry-point script
│
├── application.py
│   └── Streamlit-based prediction application
│
├── main.py
│   └── Data preprocessing, feature engineering,
│       model training, evaluation and saving
│
└── predict.py
    └── Prediction functionality using the saved pipeline
```

### Directory and File Responsibilities

**models/**

Contains the trained machine learning pipeline. Keeping the model separate from the training scripts makes it easier for application components to load and reuse it.

**results/**

Contains the graphical outputs generated during model evaluation, including the confusion matrix, ROC curve and precision-recall curve.

**static/**

Contains the CSS stylesheet responsible for the visual presentation of the web interface.

**templates/**

Contains the HTML template used to structure the web interface.

**app.py**

Contains the application entry-point script.

**application.py**

Contains the Streamlit implementation of the loan prediction interface.

**main.py**

Responsible for loading the dataset, preprocessing data, creating features, training the XGBoost model, evaluating its performance and saving the resulting pipeline.

**predict.py**

Contains reusable prediction functionality that loads the trained pipeline, prepares borrower information and generates default probability estimates.

**.gitignore**

Specifies files and directories that should not be included in version control.

**README.md**

Provides project documentation, explaining the problem statement, methodology, technology stack, implementation and usage.

---

## 13. Installation and Setup

### Prerequisites

Make sure the following are installed:

- Python 3.9 or later.
- pip package manager.
- Git (optional, for cloning the repository).

### Step 1: Clone the Repository

```bash
git clone <repository-url>
```

Navigate into the project directory:

```bash
cd Loan-Default-Prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

Install the required libraries:

```bash
pip install pandas numpy scikit-learn xgboost joblib streamlit flask
```

### Step 4: Prepare the Dataset

Place the `loan.csv` dataset in the project directory.

The dataset is required for model training and for the current Streamlit implementation, which loads a baseline record from the CSV file.

### Step 5: Train the Model

Run:

```bash
python main.py
```

The training script will:

1. Load and preprocess the dataset.
2. Create the target variable.
3. Remove irrelevant and leakage-related columns.
4. Perform feature engineering.
5. Split the dataset.
6. Build the preprocessing and classification pipeline.
7. Train the XGBoost model.
8. Evaluate the model using ROC-AUC.
9. Save the trained pipeline.

The resulting model should be available at:

`models/loan_pipeline.pkl`

### Step 6: Launch the Application

The Streamlit implementation can be launched using:

```bash
streamlit run application.py
```

For the separate web application entry point, run:

```bash
python app.py
```

The exact launch configuration for the web application depends on the implementation in `app.py`.

---

## 14. Limitations

Although the project demonstrates the practical application of machine learning in credit risk assessment, several limitations should be considered.

1. **Dataset Dependence:** Model performance depends on the quality, representativeness and reliability of the historical loan dataset.

2. **Limited User Inputs:** The current Streamlit interface exposes only three editable financial inputs and retains other attributes from a baseline record.

3. **Threshold Selection:** The approval and rejection threshold is configurable but should ideally be calibrated using business requirements and the financial consequences of false positives and false negatives.

4. **Historical Bias:** Historical lending data may contain biases that influence model predictions.

5. **Generalisation:** Performance on historical data does not guarantee equivalent performance on borrowers from different populations or changing economic conditions.

6. **Evaluation Scope:** ROC-AUC alone does not provide a complete understanding of operational performance. Additional metrics such as precision, recall, F1-score and confusion matrix analysis provide a more comprehensive evaluation.

7. **Decision Support:** The model is an experimental predictive system and should not be treated as a production-ready replacement for comprehensive financial underwriting.

---

## 15. Future Scope

The project can be expanded in several directions:

- **Expanded User Interface:** Allow users to enter all relevant borrower attributes instead of relying on baseline values.
- **Explainable AI:** Integrate SHAP to explain which financial attributes contribute most to individual predictions.
- **Advanced Evaluation:** Include precision, recall, F1-score, confusion matrix and precision-recall analysis.
- **Threshold Optimisation:** Identify suitable decision thresholds based on the cost of approving risky loans versus rejecting reliable applicants.
- **Hyperparameter Optimisation:** Experiment with GridSearchCV, RandomizedSearchCV or Bayesian optimisation.
- **Model Comparison:** Compare XGBoost against Random Forest, Logistic Regression and other classification algorithms.
- **Database Integration:** Store application records and prediction results using a database.
- **Deployment:** Deploy the application on a suitable hosting platform.
- **Monitoring:** Monitor changes in borrower characteristics and prediction performance over time.

---

## 16. Conclusion

Loan Default Prediction demonstrates how supervised machine learning can be applied to a practical financial risk assessment problem.

The project combines data preprocessing, feature engineering, leakage prevention, class imbalance handling and XGBoost classification to estimate the probability of loan default.

The trained model achieves an approximate ROC-AUC score of 0.803 on the evaluation data, demonstrating its ability to distinguish between defaulting and non-defaulting borrowers.

The project also incorporates model persistence, reusable prediction functionality, application development and graphical evaluation outputs.

Overall, it provides practical experience in developing an end-to-end machine learning workflow, from raw financial data to model training, evaluation, persistence and user-facing predictions.

---

**Disclaimer:** This project is developed for educational and experimental purposes. Its predictions should not be used as the sole basis for real-world lending decisions.
