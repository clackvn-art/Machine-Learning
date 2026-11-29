from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)



def evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=3,
            random_state=42
        )
    }

    # Lưu Accuracy của từng mô hình
    results = {}

    # Huấn luyện và đánh giá từng mô hình
    for name, model in models.items():

        # Huấn luyện mô hình
        model.fit(X_train, y_train)

        # Dự đoán trên tập Test
        y_pred = model.predict(X_test)

        # Tính Accuracy
        accuracy = accuracy_score(y_test, y_pred)

        # Lưu kết quả
        results[name] = accuracy

        # In kết quả
        print(f"{name}: {accuracy:.4f} ({accuracy * 100:.2f}%)")
evaluate_models(X_train, X_test, y_train, y_test)

