import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, confusion_matrix

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor

# Load the California housing dataset
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['MedHouseVal'] = data.target

def discover():
    # Khám pháp dữ liệu
    print("Dataset Information:")
    print(df.info())
    print("\nDataset shape:")
    print(df.shape)
    print("\nDataset description:")
    print(df.describe())
discover()


X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Chia dữ liệu train và test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, df, y=None):
        df = np.asarray(X)

        # Tinh Q1 va Q3 tren du lieu Train
        self.q1 = np.percentile(df, 25, axis=0)
        self.q3 = np.percentile(df, 75, axis=0)

        # Tinh IQR
        self.iqr = self.q3 - self.q1

        # Xac dinh nguong duoi va tren
        self.lower = self.q1 - self.factor * self.iqr
        self.upper = self.q3 + self.factor * self.iqr

        return self

    def transform(self, X):
        X = np.asarray(X)

        # Gioi han cac gia tri trong nguong IQR
        return np.clip(X, self.lower, self.upper)


# Pipeline tiền xử lý
preprocessing = [
    ("imputer", SimpleImputer(strategy="median")),
    ("outlier", IQRClipper()),
    ("scaler", StandardScaler())
]


# Giai đoạn 2
# Mô hình Linear
linear_pipeline = Pipeline([
    *preprocessing,
    ("model", LinearRegression())
])

# Huấn luyện Linear Regression
linear_pipeline.fit(X_train, y_train)

# Dự đoán
linear_pred = linear_pipeline.predict(X_test)

# Mô hình KNN
knn_pipeline = Pipeline([
    *preprocessing,
    ("model", KNeighborsRegressor())
])

# GridSearchCV
param_grid = {
    "model__n_neighbors": [3, 5, 7, 9],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2]
}

grid_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    verbose=1
)

# Huấn luyện và tìm tham số tốt nhất
grid_search.fit(X_train, y_train)

# Lấy pipeline KNN tốt nhất
best_knn = grid_search.best_estimator_

# Dự đoán tren Test
knn_pred = best_knn.predict(X_test)

# Đánh giá mô hình
def evaluate_model(y_true, y_pred):

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred.round())

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Accuracy": accuracy
    }

# Đánh giá qua confusion matrix
def evaluate_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true.round(), y_pred.round())
    return cm

# Đánh giá mô hình Linear Regression
linear_metrics = evaluate_model(y_test, linear_pred)
print("Linear Regression Metrics:", linear_metrics)
linear_cm = evaluate_confusion_matrix(y_test, linear_pred)
print("Linear Regression Confusion Matrix:", linear_cm)

# Đánh giá mô hình KNN
knn_metrics = evaluate_model(y_test, knn_pred)
print("KNN Metrics:", knn_metrics)
knn_cm = evaluate_confusion_matrix(y_test, knn_pred)
print("KNN Confusion Matrix:", knn_cm)

# Trực quan hóa kết quả dự đoán
plt.scatter(y_test, linear_pred, alpha=0.5, label="Linear Regression")
plt.scatter(y_test, knn_pred, alpha=0.5, label="KNN")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Model Performance Comparison")
plt.legend()
plt.show()

# Lưu mô hình
joblib.dump(linear_pipeline, "linear_model.pkl")
joblib.dump(best_knn, "knn_model.pkl")