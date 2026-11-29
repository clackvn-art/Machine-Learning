import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

def bai_1():
    # Tải dữ liệu Iris và chia train/test
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Chuẩn hóa dữ liệu (bắt buộc với KNN)
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Khởi tạo và huấn luyện KNN với k=5
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    # Thuật toán đánh giá
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Độ chính xác của mô hình KNN trên tập kiểm tra: {:.2f}%".format(accuracy * 100))
bai_1()

def bai_2():
    # Tạo dữ liệu giả lập gồm 3 cụm
    X, y_true = make_blobs(
        n_samples=300,
        centers=3,
        cluster_std=1.0,
        random_state=42
    )

    # Áp dụng thuật toán K-means để gom thành 3 cụm
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X)

    # Lấy nhân cụm sau khi gom
    y_kmeans = kmeans.labels_

    # Lấy tọa độ tâm cụm
    centroids = kmeans.cluster_centers_

    print("===== K-MEANS RESULTS =====")
    print("Số lượng cụm:", kmeans.n_clusters)
    print("Tọa độ tâm cụm:", centroids)

    # Trực quan hóa kết quả gom cụm và hiển thị tâm cụm
    plt.figure(figsize=(8, 6))

    # Vẽ các điểm dữ liệu, màu sắc theo nhãn cụm
    plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis', label='Data points')

    # Vẽ tâm cụm
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=200, alpha=0.75, marker='X', label='Centroids')
    plt.title('K-means Clustering')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.show()
bai_2()

def bai_3():
    # Tải dữ liệu Iris và chia train/test
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Khởi tạo và huấn luyện Decision Tree (giới hạn độ sâu để tránh học vẹt)
    dt = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt.fit(X_train, y_train)

    # 2. Dự đoán và đánh giá
    y_pred = dt.predict(X_test)

    # 3. In ra báo cáo phân loại chi tiết
    print("===== DECISION TREE RESULTS =====")
    print("Độ chính xác của mô hình DT trên tập kiểm tra: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))
    print("\nBáo cáo phân loại chi tiết:")
    print(classification_report(y_test, y_pred))

    # KNN phù hợp với dữ liệu nhỏ và các bài toán phân loại dựa trên độ tương đồng.
    # Decision Tree phù hợp khi cần mô hình dễ giải thích, đưa ra quyết định nhanh và rõ ràng. 
bai_3()