# --- SECTION A: Import Libraries ---
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# --- SECTION B: Load and Clean Dataset ---
url = "D:\Abdullah Bs AI\DEN Internship\Task 1\heart.csv"
df = pd.read_csv(url)
df = df.drop_duplicates()
print("Dataset Shape:", df.shape)
print(df.head())

# --- SECTION C: Data Preprocessing ---
X = df.drop('target', axis=1)
y = df['target']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- SECTION D: Exploratory Data Analysis ---
print("\nTarget Value Counts:\n", df['target'].value_counts())
sns.countplot(x='target', data=df)
plt.title("Target Class Distribution")
plt.show()

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# --- SECTION E: Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# --- SECTION F: Evaluation Function ---
def evaluate_model(name, y_true, y_pred):
    print(f"\n=== {name} ===")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("Classification Report:\n", classification_report(y_true, y_pred))

# --- SECTION G: Train Models ---
# 1. Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
evaluate_model("Decision Tree", y_test, dt_pred)

# 2. Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
evaluate_model("Random Forest", y_test, rf_pred)

# --- SECTION H: GridSearchCV (Bonus Tuning) ---
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5,
                           scoring='accuracy', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

print("\nBest Parameters:", grid_search.best_params_)
print("Best Cross-Validation Score:", grid_search.best_score_)

# Evaluate best model
best_rf = grid_search.best_estimator_
best_rf_pred = best_rf.predict(X_test)
evaluate_model("Tuned Random Forest", y_test, best_rf_pred)

# --- SECTION I: Save Model and Scaler for Streamlit ---
joblib.dump(best_rf, "rf_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n✔️ Model and Scaler saved as 'rf_model.pkl' and 'scaler.pkl'")
