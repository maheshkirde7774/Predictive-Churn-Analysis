import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# 1. Load Dataset
df = pd.read_csv('customer_churn_model_v2.csv')
X = df.drop(columns=['CustomerID', 'Churn'])
y = (df['Churn'] == 'Yes').astype(int)

cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(exclude=['object']).columns.tolist()

# 2. Split Dataset (80/20 Stratified Train-Test Split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Feature Encoding & Scaling (One-Hot + MinMax)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', MinMaxScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
    ]
)

# 4. Train Logistic Regression & Random Forest Models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42)
}

results = {}
for name, clf in models.items():
    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    
    results[name] = {
        'pipeline': pipe,
        'y_prob': y_prob,
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob)
    }
    print(f"=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    print(f"ROC-AUC: {results[name]['ROC-AUC']:.4f}\n")

# 5. Plot ROC-AUC Curve
plt.figure(figsize=(7, 5))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {res['ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-AUC Curve Comparison')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_auc_curve.png', dpi=150)
plt.show()

# 6. Export Customer Churn Risk Score Predictions (using Logistic Regression for calibrated probabilities)
best_pipe = results['Logistic Regression']['pipeline']
df['Churn_Probability'] = np.round(best_pipe.predict_proba(X)[:, 1], 4)
df['Risk_Tier'] = pd.cut(
    df['Churn_Probability'],
    bins=[-0.01, 0.35, 0.65, 1.01],
    labels=['Low Risk', 'Medium Risk', 'High Risk']
)

output_df = df[['CustomerID', 'Region', 'SubscriptionType', 'ContractType', 'Churn', 'Churn_Probability', 'Risk_Tier']]
output_df.to_csv('churn_risk_predictions.csv', index=False)
print("Exported 'churn_risk_predictions.csv' successfully!")