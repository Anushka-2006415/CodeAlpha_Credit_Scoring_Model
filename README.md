# Credit Scoring Model

## Project Overview
The Credit Scoring Model is a Machine Learning project that predicts whether a credit card customer is likely to default on their payment.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree
3. Random Forest

## Project Workflow
- Data Collection
- Data Cleaning and Preprocessing
- Feature Engineering
- Data Visualization
- Feature Scaling
- Model Training
- Model Evaluation
- Best Model Selection

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 67.93% |
| Decision Tree | 72.83% |
| Random Forest | 79.53% |

**Best Performing Model:** Random Forest

**Accuracy:** 79.53%

**ROC-AUC:** 0.7547

## Project Structure
- `dataset/` – Dataset files
- `models/` – Trained model and scaler
- `outputs/` – Visualization graphs and model results
- `credit_scoring.py` – Main Python script

## How to Run

1. Install the required libraries:
   `pip install pandas numpy matplotlib seaborn scikit-learn joblib xlrd`
2. Run the Python file:
   `python credit_scoring.py`

## Conclusion
The Random Forest model achieved the best performance among the three algorithms with an accuracy of 79.53%. This project demonstrates the application of machine learning techniques in credit scoring and prediction.