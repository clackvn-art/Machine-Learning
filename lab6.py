import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report

def bai1():
    # Tạo một tập dữ liệu giả
    np.random.seed(42)

    X = np.sort(6 * np.random.rand(100, 1), axis=0)
    y = np.sin(X).ravel() + np.random.normal(0, 0.2, 100)

    # Tạo các điểm X để vẽ đường dự đoán
    X_plot = np.linspace(0, 6, 500).reshape(-1, 1)

    degrees = [1, 4, 15]

    plt.figure(figsize=(12, 7))
    plt.scatter(X, y, color="black", alpha=0.6, label="Du lieu thuc te")

    for degree in degrees:
        # Tạo các đặc trưng đa thức
        poly = PolynomialFeatures(degree=degree)
        X_poly = poly.fit_transform(X)

        # Train Linear Regression
        model = LinearRegression()
        model.fit(X_poly, y)

        # Dự đoán trên các điểm X_plot
        X_plot_poly = poly.transform(X_plot)
        y_plot = model.predict(X_plot_poly)

        plt.plot(
            X_plot,
            y_plot,
            linewidth=2,
            label=f"Polynomial degree {degree}"
        )

    plt.title("Underfitting va Overfitting")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.show()


def bai2():
    digits = load_digits()
    X_digits = digits.data
    y_digits = digits.target

    # Khởi tạo Decision Tree
    tree_model = DecisionTreeClassifier(random_state=42)

    # Cross-validation 5 fold
    cv_scores = cross_val_score(
        tree_model,
        X_digits,
        y_digits,
        cv=5,
        scoring="accuracy"
    )

    print("Accuracy tung fold:", cv_scores)
    print("Accuracy trung binh:", cv_scores.mean())


def bai3():
    cancer = load_breast_cancer()
    X_cancer = cancer.data
    y_cancer = cancer.target

    # Pipeline chuẩn hóa và KNN
    knn_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier())
    ])

    # Tham số cần tinh chỉnh
    param_grid = {
        "knn__n_neighbors": range(1, 21),
        "knn__weights": ["uniform", "distance"]
    }

    # Grid Search với 5-fold cross-validation
    knn_grid = GridSearchCV(
        estimator=knn_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    knn_grid.fit(X_cancer, y_cancer)

    print("Bo tham so tot nhat:", knn_grid.best_params_)
    print("Accuracy cao nhat:", knn_grid.best_score_)

def bai4():
    wine = load_wine()
    X_wine = wine.data
    y_wine = wine.target

    # Chia Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X_wine,
        y_wine,
        test_size=0.2,
        random_state=42,
        stratify=y_wine
    )

    # Pipeline chuẩn hóa và SVC
    svc_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC())
    ])

    # Tham số cần tinh chỉnh
    svc_param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__kernel": ["linear", "rbf"]
    }

    # Grid Search trên Train
    svc_grid = GridSearchCV(
        estimator=svc_pipeline,
        param_grid=svc_param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    # GridSearchCV
    svc_grid.fit(X_train, y_train)

    print("Tham so SVC tot nhat:", svc_grid.best_params_)
    print("Accuracy trung binh tot nhat tren CV:", svc_grid.best_score_)

    # Dự đoán trên tập Test
    y_pred = svc_grid.predict(X_test)

    print("\nClassification report tren tap Test:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=wine.target_names
        )
    )