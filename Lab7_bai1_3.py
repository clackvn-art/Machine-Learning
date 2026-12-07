import pandas as pd

from sklearn.datasets import wine
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

# Bài 1
wine_data = wine.load_wine()
X = wine_data.data
y = wine_data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#model 1: Decision Tree
dt_classifier = DecisionTreeClassifier(random_state=42)
dt_classifier.fit(X_train, y_train)
y_pred_dt = dt_classifier.predict(X_test)
accuracy_dt = accuracy_score(y_test, y_pred_dt)

#model 2: Random Forest
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)
y_pred_rf = rf_classifier.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)

print(f"Decision Tree Accuracy: {accuracy_dt:.4f}")
print(f"Random Forest Accuracy: {accuracy_rf:.4f}") 

# Bài 3
url = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)

titanic = pd.read_csv(url)

# Hiển thị 5 dòng đầu tiên của dữ liệu
print("\n5 dòng đầu tiên:")
print(titanic.head())

# Hiển thị thông tin tổng quan về dữ liệu
print("\nThông tin dữ liệu:")
titanic.info()

# Hiển thị thống kê mô tả của dữ liệu
print("\nThống kê mô tả:")
print(titanic.describe())

# Hiển thị số lượng giá trị khuyết theo cột
print("\nSố lượng giá trị khuyết theo cột:")
print(titanic.isnull().sum())

# Hiển thị các cột có giá trị khuyết
missing_columns = titanic.columns[titanic.isnull().any()].tolist()
print("\nCác cột có giá trị khuyết:")
print(missing_columns)