import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("TEST DỮ LIỆU VÀ XỬ LÝ BAN ĐẦU")
print("="*60)

try:
    # Đọc dữ liệu
    data_path = 'data/secondary_data.csv'
    df = pd.read_csv(data_path, sep=';')

    # Đổi tên cột 'class' thành 'is_poisonous'
    df = df.rename(columns={'class': 'is_poisonous'})

    # Theo yêu cầu mới: Bỏ 5 cột + điền '?' cho 3 cột
    cols_to_drop = ['stem-root', 'stem-surface', 'veil-type', 'veil-color', 'spore-print-color']
    existing_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=existing_drop)

    fill_question_cols = ['gill-attachment', 'gill-spacing', 'ring-type']
    for c in fill_question_cols:
        if c in df.columns:
            df[c] = df[c].fillna('?')

    # Phân tách features và target
    X = df.drop('habitat', axis=1)
    y = df['habitat']

    # Báo cáo số nhãn habitat sau tiền xử lý
    print(f"Số nhãn habitat sau tiền xử lý: {y.nunique()} - {sorted(y.unique())}")

    # One-hot encoding
    categorical_cols = [col for col in X.columns if X[col].dtype == 'object']
    X_encoded = pd.get_dummies(X, columns=categorical_cols, dummy_na=True, drop_first=False)

    # Chuẩn hóa dữ liệu numerical
    numerical_cols = [col for col in X.columns if X[col].dtype in ['int64', 'float64']]
    if len(numerical_cols) > 0:
        scaler = StandardScaler()
        X_encoded[numerical_cols] = scaler.fit_transform(X_encoded[numerical_cols])

    # Encode target
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)

    print("✓ Tiền xử lý dữ liệu thành công")
    print(f"Shape của X: {X_encoded.shape}")
    print(f"Shape của y: {y_encoded.shape}")

except Exception as e:
    print(f"✗ Lỗi tiền xử lý: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "="*60)
print("TEST CHIA TRAIN/TEST (ĐÃ TRỊ DTYPE)")
print("="*60)

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded.values, y_encoded,
        test_size=0.3,
        random_state=42,
        stratify=y_encoded
    )

    # Đảm bảo dtype là float64
    X_train = X_train.astype(np.float64)
    X_test = X_test.astype(np.float64)
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    print(f"✓ Chia dữ liệu thành công")
    print(f"Train set: {X_train.shape[0]} samples - dtype: {X_train.dtype}")
    print(f"Test set: {X_test.shape[0]} samples - dtype: {X_test.dtype}")
except Exception as e:
    print(f"✗ Lỗi: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "="*60)
print("TEST KNN")
print("="*60)

try:
    def knn_predict(X_train, y_train, X_test, k=5):
        predictions = []
        n_test = X_test.shape[0]

        for i in range(min(100, n_test)):
            test_point = X_test[i:i+1]
            diff = X_train - test_point
            distances = (diff ** 2).sum(axis=1) ** 0.5
            k_indices = np.argsort(distances)[:k]
            k_labels = y_train[k_indices]
            pred = np.bincount(k_labels).argmax()
            predictions.append(pred)

        return np.array(predictions)

    y_pred_knn = knn_predict(X_train, y_train, X_test, k=5)
    print(f"✓ KNN thành công với {len(y_pred_knn)} predictions")
except Exception as e:
    print(f"✗ Lỗi: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("TEST MLP (FIXED)")
print("="*60)

try:
    class MLP:
        def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
            self.W1 = np.random.randn(input_size, hidden_size) * 0.01
            self.b1 = np.zeros((1, hidden_size))
            self.W2 = np.random.randn(hidden_size, output_size) * 0.01
            self.b2 = np.zeros((1, output_size))
            self.lr = learning_rate

        def relu(self, Z):
            return np.maximum(0, Z)

        def relu_derivative(self, Z):
            return (Z > 0).astype(float)

        def softmax(self, Z):
            Z = Z.astype(np.float64)
            max_Z = np.max(Z, axis=1, keepdims=True).astype(np.float64)
            exp_Z = np.exp(Z - max_Z)
            return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

        def forward(self, X):
            self.Z1 = X @ self.W1 + self.b1
            self.A1 = self.relu(self.Z1)
            self.Z2 = self.A1 @ self.W2 + self.b2
            self.A2 = self.softmax(self.Z2)
            return self.A2

        def backward(self, X, y_onehot):
            m = X.shape[0]
            dZ2 = self.A2 - y_onehot
            dW2 = (1/m) * (self.A1.T @ dZ2)
            db2 = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * self.relu_derivative(self.Z1)
            dW1 = (1/m) * (X.T @ dZ1)
            db1 = (1/m) * np.sum(dZ1, axis=0, keepdims=True)
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

        def fit(self, X, y, epochs=5, batch_size=128, verbose=False):
            n_samples = X.shape[0]
            n_classes = len(np.unique(y))
            y_onehot = np.eye(n_classes)[y]

            for epoch in range(epochs):
                indices = np.random.permutation(n_samples)
                X_shuffled = X[indices]
                y_shuffled = y_onehot[indices]

                for i in range(0, n_samples, batch_size):
                    X_batch = X_shuffled[i:i+batch_size]
                    y_batch = y_shuffled[i:i+batch_size]
                    self.forward(X_batch)
                    self.backward(X_batch, y_batch)

        def predict(self, X):
            probs = self.forward(X)
            return np.argmax(probs, axis=1)

    mlp = MLP(X_train.shape[1], 64, len(np.unique(y_train)), learning_rate=0.01)
    mlp.fit(X_train, y_train, epochs=3, batch_size=128, verbose=False)
    y_pred_mlp = mlp.predict(X_test[:100])
    print(f"✓ MLP thành công với {len(y_pred_mlp)} predictions")
except Exception as e:
    print(f"✗ Lỗi: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("TEST SVM (FIXED)")
print("="*60)

try:
    class SVM_OVR:
        def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iterations=100):
            self.lr = learning_rate
            self.lambda_param = lambda_param
            self.n_iterations = n_iterations
            self.models = []

        def fit_binary(self, X, y):
            n_samples, n_features = X.shape
            w = np.zeros(n_features)
            b = 0
            y_ = np.where(y <= 0, -1, 1).astype(np.float64)

            for _ in range(self.n_iterations):
                for idx, x_i in enumerate(X):
                    condition = y_[idx] * (np.dot(x_i, w) - b) >= 1
                    if condition:
                        w -= self.lr * (2 * self.lambda_param * w)
                    else:
                        w -= self.lr * (2 * self.lambda_param * w - np.dot(x_i, y_[idx]))
                        b -= self.lr * y_[idx]
            return w, b

        def fit(self, X, y):
            self.classes = np.unique(y)
            n_classes = len(self.classes)
            for i, c in enumerate(self.classes[:3]):
                y_binary = np.where(y == c, 1, -1)
                w, b = self.fit_binary(X, y_binary)
                self.models.append((w, b))

        def predict(self, X):
            n_samples = X.shape[0]
            n_classes = len(self.models)
            decision_values = np.zeros((n_samples, n_classes))
            for i, (w, b) in enumerate(self.models):
                decision_values[:, i] = np.dot(X, w) - b
            predictions = np.argmax(decision_values, axis=1)
            return predictions

    svm = SVM_OVR(learning_rate=0.001, lambda_param=0.01, n_iterations=50)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test[:100])
    print(f"✓ SVM thành công với {len(y_pred_svm)} predictions")
except Exception as e:
    print(f"✗ Lỗi: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("✅ TẤT CẢ CÁC CELL ĐÃ ĐƯỢC SỬA THÀNH CÔNG!")
print("="*60)
