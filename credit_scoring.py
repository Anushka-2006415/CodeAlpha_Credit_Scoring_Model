
# =====================================================
# CODEALPHA INTERNSHIP - TASK 1
# CREDIT SCORING MODEL
# =====================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve
)

# -----------------------------------------------------
# 1. CREATE OUTPUT FOLDER
# -----------------------------------------------------

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("\nCREDIT SCORING MODEL PROJECT STARTED")

# -----------------------------------------------------
# 2. LOAD DATASET
# -----------------------------------------------------

data = pd.read_excel(
    "dataset/default of credit card clients.xls",
    header=1
)

print("\nOriginal Dataset Shape:", data.shape)

# -----------------------------------------------------
# 3. DATA PREPROCESSING
# -----------------------------------------------------

data = data.drop_duplicates()

data = data.drop("ID", axis=1)

data = data.rename(columns={
    "default payment next month": "default"
})

print("\nDuplicate Records Removed")
print("Cleaned Dataset Shape:", data.shape)

print("\nMissing Values:")
print(data.isnull().sum().sum())

# -----------------------------------------------------
# 4. FEATURE ENGINEERING
# -----------------------------------------------------

bill_columns = [
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"
]

payment_columns = [
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

data["TOTAL_BILL"] = data[bill_columns].sum(axis=1)

data["TOTAL_PAYMENT"] = data[payment_columns].sum(axis=1)

print("\nFeature Engineering Completed")

# -----------------------------------------------------
# 5. DATA VISUALIZATION
# -----------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(data=data, x="default")

plt.title("Credit Default Distribution")
plt.xlabel("Default Status")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("outputs/target_distribution.png")
plt.close()

plt.figure(figsize=(14, 10))

sns.heatmap(
    data.corr(),
    cmap="coolwarm",
    annot=False
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("\nVisualization Graphs Saved")

# -----------------------------------------------------
# 6. SEPARATE FEATURES AND TARGET
# -----------------------------------------------------

X = data.drop("default", axis=1)
y = data["default"]

# -----------------------------------------------------
# 7. TRAIN TEST SPLIT
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# -----------------------------------------------------
# 8. FEATURE SCALING
# -----------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed")

# -----------------------------------------------------
# 9. MACHINE LEARNING MODELS
# -----------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

# -----------------------------------------------------
# 10. MODEL TRAINING AND EVALUATION
# -----------------------------------------------------

results = []
trained_models = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = model

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot(cmap="Blues")

    plt.title(name + " Confusion Matrix")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"outputs/{filename}_confusion_matrix.png"
    )

    plt.close()

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(
        y_test, probabilities
    )

    plt.figure(figsize=(7, 5))

    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")

    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title(name + " ROC Curve")

    plt.legend()
    plt.tight_layout()

    plt.savefig(f"outputs/{filename}_roc_curve.png")

    plt.close()

# -----------------------------------------------------
# 11. MODEL COMPARISON
# -----------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== MODEL PERFORMANCE RESULTS ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "outputs/model_results.csv",
    index=False
)

# -----------------------------------------------------
# 12. BEST MODEL SELECTION
# -----------------------------------------------------

best_model_name = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# -----------------------------------------------------
# 13. SAVE BEST MODEL AND SCALER
# -----------------------------------------------------

joblib.dump(
    best_model,
    "models/best_credit_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

# -----------------------------------------------------
# 14. MODEL COMPARISON GRAPH
# -----------------------------------------------------

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
].plot(kind="bar", figsize=(12, 6))

plt.title("Machine Learning Model Comparison")

plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig("outputs/model_comparison.png")

plt.close()

# -----------------------------------------------------
# 15. FINAL RESULT
# -----------------------------------------------------

print("\n====================================")
print("CREDIT SCORING PROJECT COMPLETED!")
print("====================================")

print("Best Performing Model:", best_model_name)

print("\nAll graphs saved in outputs folder.")

print("Trained model saved in models folder.")

print("\nThank You!")
