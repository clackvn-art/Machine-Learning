import numpy as np


from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Bài 2
X_fake = np.array([
    [20, 50000],
    [25, 60000],
    [np.nan, 55000],
    [30, np.nan],
    [35, 80000],
    [40, 90000]
])

model_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Bài 4
load_breast_cancer_data = load_breast_cancer()
X = load_breast_cancer_data.data
y = load_breast_cancer_data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

cancer_model_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

grid_search = GridSearchCV(cancer_model_pipeline, param_grid={'classifier__n_estimators': [50, 100, 200], 'classifier__max_depth': [None, 10, 20]}, cv=5)

# In ra tham số tốt nhất và độ chính xác tương ứng.
grid_search.fit(X_train, y_train)
print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Score:", grid_search.best_score_)