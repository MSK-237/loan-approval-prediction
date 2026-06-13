# Loan Approval Prediction

## Project Overview

This project aims to predict whether a loan application will be approved based on applicant financial information, credit history, employment details, and loan characteristics.

Several machine learning models were evaluated, including Logistic Regression, Random Forest, Gradient Boosting, and XGBoost. The best performance was achieved using XGBoost.

Kaggle Public Score: **0.85321**

- [Kaggle Notebook](https://www.kaggle.com/code/mhskaya/loan-approval-prediction)

---

## Dataset

Competition:

Loan Approval Prediction

The dataset contains applicant demographic information, income, employment history, loan details, and credit history attributes.

---

## Project Workflow

1. Data Loading and Inspection
2. Exploratory Data Analysis (EDA)
3. Outlier Investigation
4. Feature Engineering
5. Categorical Encoding
6. Model Training
7. Model Comparison
8. Kaggle Submission
9. Streamlit Deployment

---

## Features Used

| Feature | Description |
|----------|----------|
| person_age | Applicant age |
| person_income | Annual income |
| person_home_ownership | Home ownership status |
| person_emp_length | Employment length |
| loan_intent | Loan purpose |
| loan_grade | Credit grade |
| loan_amnt | Loan amount |
| loan_int_rate | Interest rate |
| loan_percent_income | Loan-to-income ratio |
| cb_person_default_on_file | Previous default record |
| cb_person_cred_hist_length | Credit history length |

### Feature Engineering

Additional features were created:

- income_to_loan_ratio
- credit_hist_age_ratio
- emp_age_ratio

---

## Model Performance

### Baseline Model

**Logistic Regression**

- Accuracy: 0.9131
- Recall: 0.5437
- F1 Score: 0.6406

### Improved Model

**XGBoost**

- Accuracy: 0.9513
- Recall: 0.7180
- F1 Score: 0.8077

### Other Models Evaluated

- Random Forest
- Gradient Boosting

---

## Kaggle Result

Public Score:

**0.85321**

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit

---

## Streamlit Application

The Streamlit application allows users to enter applicant financial and credit information and receive a loan approval prediction in real time. The application uses the trained XGBoost model and applies the same preprocessing steps used during model development.

### Live Demo

[Hugging Face Space](https://huggingface.co/spaces/MSK34/loan-approval-prediction)

---

## Project Structure

```text
loan-approval-prediction
│
├── src
│   ├── app.py
│   ├── loan_approval_xgb_model.pkl
│   └── model_columns.pkl
│
├── requirements.txt
├── Loan_Approval_Prediction.ipynb
└── README.md
```

---

## Conclusion

In this project, several machine learning algorithms were developed and compared to predict loan approval status using applicant financial information, employment history, and credit-related attributes. Logistic Regression was used as a baseline model, while tree-based algorithms achieved significantly better results. Among all evaluated models, XGBoost delivered the strongest performance with an Accuracy of 0.9513, Recall of 0.7180, and F1 Score of 0.8077. The final submission achieved a Kaggle Public Score of 0.85321, demonstrating the model's ability to generalize to unseen data.

## Lessons Learned

- Tree-based models significantly outperformed Logistic Regression.
- Feature engineering improved model performance.
- XGBoost achieved the best balance between precision and recall.
- Class imbalance should be considered when evaluating classification models.