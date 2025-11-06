"""
Script kiểm tra và debug các model MLP và SVM
Để tìm nguyên nhân accuracy thấp
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from collections import Counter
import time

# Đọc và chuẩn bị dữ liệu
data_path = 'data/secondary_data.csv'
df = pd.read_csv(data_path, sep=';')
df = df.rename(columns={'class': 'is_poisonous'})

# Tiền xử lý đơn giản
cols_to_drop = ['stem-root', 'stem-surface', 'veil-type', 'veil-color', 'spore-print-color']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

fill_cols = ['gill-attachment', 'gill-spacing', 'ring-type']
for c in fill_cols:
    if c in df.columns:
        df[c] = df[c].fillna('?')

# Cân bằng dữ liệu
if 'habitat' in df.columns:
    keep_all = ['h', 'l', 'm', 'p', 'u', 'w']
    cap_1000 = ['d', 'g']
    frames = []
    for lbl in keep_all:
        frames.append(df[df['habitat'] == lbl])
    for lbl in cap_1000:
        sub = df[df['habitat'] == lbl]
        if len(sub) > 1000:
            sub = sub.sample(n=1000, random_state=109, replace=False)
        frames.append(sub)
    df = pd.concat(frames, axis=0).sample(frac=1.0, random_state=109).reset_index(drop=True)

X = df.drop('habitat', axis=1)
y = df['habitat']

# One-hot encoding và scaling
categorical_cols = [col for col in X.columns if X[col].dtype == 'object']
numerical_cols = [col for col in X.columns if X[col].dtype in ['int64', 'float64']]

X_cat_encoded = pd.get_dummies(X[categorical_cols], dummy_na=True, drop_first=False)
X_num = X[numerical_cols].copy()

if len(numerical_cols) > 0:
    scaler = StandardScaler()
    X_num_scaled = pd.DataFrame(scaler.fit_transform(X_num), columns=X_num.columns, index=X_num.index)
else:
    X_num_scaled = X_num

X_final = pd.concat([X_cat_encoded, X_num_scaled], axis=1)

# Train/test split
all_labels = sorted(y.unique())
label_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}
y_idx = y.map(label_to_idx).values.astype(np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X_final.values.astype(np.float64), y_idx,
    test_size=0.3, random_state=42, stratify=y_idx
)

print("="*70)
print("THÔNG TIN DỮ LIỆU")
print("="*70)
print(f"Train shape: {X_train.shape}")
print(f"Test shape: {X_test.shape}")
print(f"Số classes: {len(all_labels)}")
print(f"Classes: {all_labels}")
print(f"Phân bố train: {np.bincount(y_train)}")
print(f"Phân bố test: {np.bincount(y_test)}")

# ============= TEST KNN =============
print("\n" + "="*70)
print("TEST KNN")
print("="*70)

def knn_predict(X_tr, y_tr, X_te, k=7):
    n_test = X_te.shape[0]
    preds = np.empty(n_test, dtype=np.int64)
    for i in range(n_test):
        dists = np.sum((X_tr - X_te[i])**2, axis=1)
        nn_idx = np.argpartition(dists, k)[:k]
        preds[i] = Counter(y_tr[nn_idx]).most_common(1)[0][0]
        if i % 500 == 0:
            print(f"  Processed {i}/{n_test} samples...")
    return preds

start = time.time()
y_pred_knn = knn_predict(X_train, y_train, X_test, k=7)
knn_time = time.time() - start
knn_acc = float(np.mean(y_test == y_pred_knn))
print(f"KNN Accuracy: {knn_acc:.4f} ({knn_acc*100:.2f}%)")
print(f"Time: {knn_time:.2f}s")

# ============= TEST MLP =============
print("\n" + "="*70)
print("TEST MLP")
print("="*70)

class SimpleMLP:
    def __init__(self, input_size, hidden_size, output_size, lr=0.01, seed=42):
        rng = np.random.RandomState(seed)
        # Xavier initialization
        self.W1 = rng.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))
        self.lr = lr

    def relu(self, z):
        return np.maximum(0, z)

    def relu_grad(self, z):
        return (z > 0).astype(np.float64)

    def softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        ez = np.exp(z)
        return ez / np.sum(ez, axis=1, keepdims=True)

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2

    def backward(self, X, y_onehot):
        m = X.shape[0]
        dZ2 = self.A2 - y_onehot
        dW2 = (self.A1.T @ dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.relu_grad(self.Z1)
        dW1 = (X.T @ dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def fit(self, X, y_idx, epochs=20, batch_size=128, verbose=True):
        n = X.shape[0]
        C = int(np.max(y_idx)) + 1
        I = np.eye(C)

        for ep in range(epochs):
            perm = np.random.permutation(n)
            Xp = X[perm]
            yp = y_idx[perm]

            for i in range(0, n, batch_size):
                xb = Xp[i:i+batch_size]
                yb = yp[i:i+batch_size]
                yoh = I[yb]
                self.forward(xb)
                self.backward(xb, yoh)

            if verbose and (ep % 5 == 0 or ep == epochs - 1):
                probs = self.forward(X)
                yoh_full = I[y_idx]
                loss = -np.mean(np.sum(yoh_full * np.log(probs + 1e-12), axis=1))
                preds = np.argmax(probs, axis=1)
                acc = np.mean(preds == y_idx)
                print(f"  Epoch {ep+1:3d}: loss={loss:.4f}, train_acc={acc:.4f}")

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

# Test với learning rate cao hơn và nhiều epochs hơn
print("\nTest MLP với lr=0.1, hidden=128, epochs=30:")
mlp = SimpleMLP(input_size=X_train.shape[1], hidden_size=128, output_size=len(all_labels), lr=0.1, seed=42)
start = time.time()
mlp.fit(X_train, y_train, epochs=30, batch_size=128, verbose=True)
mlp_time = time.time() - start

y_pred_mlp_train = mlp.predict(X_train)
y_pred_mlp_test = mlp.predict(X_test)
mlp_train_acc = float(np.mean(y_train == y_pred_mlp_train))
mlp_test_acc = float(np.mean(y_test == y_pred_mlp_test))

print(f"\nMLP Train Accuracy: {mlp_train_acc:.4f} ({mlp_train_acc*100:.2f}%)")
print(f"MLP Test Accuracy: {mlp_test_acc:.4f} ({mlp_test_acc*100:.2f}%)")
print(f"Time: {mlp_time:.2f}s")
print(f"Overfit gap: {mlp_train_acc - mlp_test_acc:.4f}")

# ============= TEST SVM =============
print("\n" + "="*70)
print("TEST SVM")
print("="*70)

class LinearSVM_OVR:
    def __init__(self, lr=0.01, reg=0.001, n_iter=500, seed=42):
        self.lr = lr
        self.reg = reg
        self.n_iter = n_iter
        self.seed = seed
        self.W = None
        self.b = None

    def fit(self, X, y_idx, verbose=True):
        n, d = X.shape
        classes = np.unique(y_idx)
        C = classes.size
        rng = np.random.RandomState(self.seed)
        self.W = rng.randn(d, C) * 0.01
        self.b = np.zeros(C)
        Y = np.full((n, C), -1.0)
        Y[np.arange(n), y_idx] = 1.0

        for it in range(1, self.n_iter + 1):
            S = X @ self.W - self.b
            M = Y * S
            mask = M < 1.0
            Ymask = Y * mask
            gW = self.reg * self.W - X.T @ Ymask
            gb = -np.sum(Ymask, axis=0)
            self.W -= self.lr * gW / n
            self.b -= self.lr * gb / n

            if verbose and (it % 100 == 0 or it == 1):
                hinge = np.maximum(0.0, 1.0 - M)
                loss = 0.5 * self.reg * np.sum(self.W * self.W) + np.mean(np.sum(hinge, axis=1))
                preds = self.predict(X)
                acc = np.mean(preds == y_idx)
                print(f"  Iter {it:4d}: loss={loss:.4f}, train_acc={acc:.4f}")

    def predict(self, X):
        return np.argmax(X @ self.W - self.b, axis=1)

# Test với lr cao hơn và nhiều iterations
print("\nTest SVM với lr=0.1, reg=0.0001, n_iter=1000:")
svm = LinearSVM_OVR(lr=0.1, reg=0.0001, n_iter=1000, seed=42)
start = time.time()
svm.fit(X_train, y_train, verbose=True)
svm_time = time.time() - start

y_pred_svm_train = svm.predict(X_train)
y_pred_svm_test = svm.predict(X_test)
svm_train_acc = float(np.mean(y_train == y_pred_svm_train))
svm_test_acc = float(np.mean(y_test == y_pred_svm_test))

print(f"\nSVM Train Accuracy: {svm_train_acc:.4f} ({svm_train_acc*100:.2f}%)")
print(f"SVM Test Accuracy: {svm_test_acc:.4f} ({svm_test_acc*100:.2f}%)")
print(f"Time: {svm_time:.2f}s")
print(f"Overfit gap: {svm_train_acc - svm_test_acc:.4f}")

# ============= SO SÁNH =============
print("\n" + "="*70)
print("SO SÁNH KẾT QUẢ")
print("="*70)
print(f"KNN  Test Acc: {knn_acc:.4f} ({knn_acc*100:.2f}%)")
print(f"MLP  Test Acc: {mlp_test_acc:.4f} ({mlp_test_acc*100:.2f}%)")
print(f"SVM  Test Acc: {svm_test_acc:.4f} ({svm_test_acc*100:.2f}%)")

print("\n" + "="*70)
print("PHÂN TÍCH")
print("="*70)
if mlp_test_acc < 0.5 or svm_test_acc < 0.5:
    print("⚠ MLP/SVM có accuracy RẤT THẤP - có thể do:")
    print("  1. Learning rate quá nhỏ hoặc quá lớn")
    print("  2. Số epochs/iterations chưa đủ")
    print("  3. Weight initialization chưa tốt")
    print("  4. Dữ liệu chưa được chuẩn hóa đúng")
    print("  5. Gradient exploding/vanishing")
else:
    print("✓ Các model hoạt động bình thường")
    if knn_acc > mlp_test_acc and knn_acc > svm_test_acc:
        print("  KNN tốt hơn vì:")
        print("  - Bài toán có nhiều features (sau one-hot)")
        print("  - Dữ liệu có cấu trúc phù hợp với distance-based")
        print("  - MLP/SVM cần tune hyperparameters tốt hơn")

