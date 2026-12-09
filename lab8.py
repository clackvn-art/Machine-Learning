import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


# BAI 1: TAO DU LIEU, TACH X/y VA CHIA TRAIN/TEST

# Tao du lieu gia cho bai toan phan loai gom 1000 mau, 10 dac trung
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    n_classes=2,
    random_state=42
)

print("Kich thuoc X:", X.shape)
print("Kich thuoc y:", y.shape)
print("Cac nhan:", np.unique(y))

# Chia du lieu theo ti le 75% Train va 25% Test
# stratify=y giu ti le cac lop tuong doi dong deu trong hai tap
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("So mau Train:", len(X_train))
print("So mau Test:", len(X_test))


# BAI 2: BASELINE MODEL VOI PIPELINE


# Pipeline gom chuan hoa du lieu va Logistic Regression
baseline_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

# Huan luyen baseline tren tap Train
baseline_pipeline.fit(X_train, y_train)

# Du doan va danh gia tren tap Test
baseline_pred = baseline_pipeline.predict(X_test)
baseline_accuracy = accuracy_score(y_test, baseline_pred)

print(f"Baseline Accuracy: {baseline_accuracy:.4f}")



# BAI 3: TOI UU RANDOM FOREST VA DANH GIA


# Thay Logistic Regression bang Random Forest trong Pipeline
rf_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(random_state=42))
])

# Cac tham so can thu
param_grid = {
    "rf__n_estimators": [50, 100, 200],
    "rf__max_depth": [None, 10, 20]
}

# GridSearchCV danh gia cac to hop tham so bang 5-fold CV
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

# Chi dung tap Train de tim tham so tot nhat
grid_search.fit(X_train, y_train)

print("Tham so tot nhat:", grid_search.best_params_)
print(f"Accuracy CV tot nhat: {grid_search.best_score_:.4f}")

# GridSearchCV mac dinh fit lai mo hinh tot nhat tren toan bo tap Train
best_model = grid_search.best_estimator_

# Danh gia mo hinh da toi uu tren tap Test
rf_pred = best_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)

print(f"Random Forest Test Accuracy: {rf_accuracy:.4f}")

# In Precision, Recall, F1-score
print("\nClassification Report:")
print(classification_report(y_test, rf_pred, zero_division=0))

# Ve Confusion Matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_pred,
    display_labels=["Class 0", "Class 1"],
    cmap="Blues"
)

plt.title("Confusion Matrix - Tuned Random Forest")
plt.tight_layout()
plt.show()


# BAI 4: LUU, NAP MO HINH VA DU DOAN MAU MOI

# Luu Pipeline Random Forest da toi uu vao file
model_path = "lab8_best_model.pkl"
joblib.dump(best_model, model_path)

print(f"Da luu mo hinh vao: {model_path}")

# Nap lai mo hinh tu file
loaded_model = joblib.load(model_path)

# Demo du doan voi mot mau chua dua vao buoc predict nay
# Thay dong nay bang mang 10 gia tri dac trung cua du lieu thuc te neu co
new_sample = X_test[0].reshape(1, -1)

new_prediction = loaded_model.predict(new_sample)

print("Mau moi:", new_sample)
print("Nhan du doan:", new_prediction[0])