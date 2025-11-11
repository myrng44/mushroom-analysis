# 🍄 PHÂN LOẠI HABITAT CỦA NẤM - Thuật Toán ML Thủ Công

[➡️ Xem báo cáo chi tiết (.md)](REPORT_MUSHROOM.md)
[➡️ Slide trình bày (Beamer .tex)](REPORT_MUSHROOM_BEAMER.tex)

## 📋 Mô tả dự án

Dự án phân loại **môi trường sống (habitat)** của nấm sử dụng **3 thuật toán Machine Learning được triển khai thủ công 100%** (không sử dụng thư viện ML có sẵn như sklearn models).

### ✨ Đặc điểm nổi bật:
- ✅ **3 thuật toán ML được code từ đầu**: KNN, Multilayer Perceptron, SVM
- ✅ **Multi-class classification**: Phân loại 8 loại môi trường sống khác nhau
- ✅ Trường `class` được đổi tên thành `is_poisonous` và dùng như feature
- ✅ Thư viện chỉ dùng cho: chia dữ liệu, đánh giá kết quả, trực quan hóa
- ✅ Triển khai đầy đủ: forward pass, backward pass, gradient descent
- ✅ Visualizations đẹp mắt với confusion matrices và biểu đồ so sánh
- ✅ Chia train/test theo tỉ lệ 7/3

---

## 🎯 Các thuật toán được triển khai

### 1. **K-Nearest Neighbors (KNN)** (Thủ công)
- Tính khoảng cách Euclidean
- Majority voting cho multi-class
- Thử nghiệm với k = 3, 5, 7, 9
- Lazy learning (không cần training)

### 2. **Multilayer Perceptron (MLP)** (Thủ công)
- 1 hidden layer với ReLU activation
- Softmax output cho multi-class
- Backpropagation và gradient descent
- Mini-batch training
- Thử nghiệm với hidden_size = 64, 128, 256

### 3. **Support Vector Machine (SVM)** (Thủ công)
- One-vs-Rest strategy cho multi-class
- Linear SVM với hinge loss
- Gradient descent optimization
- L2 regularization

---

## 📊 Dữ liệu

**Dataset**: Secondary Mushroom Data
- **Số mẫu**: ~61,000 nấm (sau xử lý)
- **Số features**: ~300+ (sau one-hot encoding)
- **Target**: habitat (8 classes)
- **Train/Test split**: 70/30
- **Source**: `data/secondary_data.csv`

### Các classes trong habitat:
- **d**: debris (rác thải) - ~44,209 mẫu (72.4%)
- **g**: grasses (cỏ) - ~7,943 mẫu (13.0%)
- **l**: leaves (lá) - ~3,168 mẫu (5.2%)
- **m**: meadows (đồng cỏ) - ~2,920 mẫu (4.8%)
- **h**: heaths (bụi rậm) - ~2,001 mẫu (3.3%)
- **p**: paths (đường mòn) - ~360 mẫu (0.6%)
- **w**: waste (chất thải) - ~353 mẫu (0.6%)
- **u**: urban (đô thị) - ~115 mẫu (0.2%)

### Các features:
- **is_poisonous** (trước đây là 'class'): p/e - giờ là feature input
- cap-diameter, cap-shape, cap-color
- gill-attachment, gill-color, gill-spacing
- stem-height, stem-width, stem-color
- season, spore-print-color
- và nhiều features khác...

---

## 🚀 Cài đặt và Chạy

### 1. Cài đặt dependencies:
```bash
pip install -r requirements.txt
```

### 2. Chạy notebook:
```bash
jupyter notebook model.ipynb
```

Hoặc chạy từng cell trong IDE (PyCharm, VS Code với Jupyter extension)

**Lưu ý**: Do triển khai thủ công, một số thuật toán (đặc biệt là KNN và SVM) có thể chạy lâu với dataset lớn. Thời gian chạy dự kiến:
- KNN: ~2-5 phút mỗi k value
- MLP: ~5-10 phút cho mỗi cấu hình
- SVM: ~10-30 phút cho mỗi cấu hình

---

## 📈 Kết quả

Dự án sẽ tạo ra các biểu đồ trong thư mục `models/`:
- `comparison_results.png` - So sánh accuracy giữa 3 thuật toán
- `confusion_matrices.png` - Confusion matrices (8x8) cho tất cả thuật toán

### Hiệu suất mong đợi:
Bài toán phân loại đa lớp (8 classes) với dữ liệu mất cân bằng:
- **KNN**: Accuracy phụ thuộc vào k, thường ~60-80%
- **MLP**: Với đủ epochs, có thể đạt ~70-85%
- **SVM**: One-vs-Rest có thể đạt ~65-80%

*Lưu ý*: Class 'd' (debris) chiếm >70% dữ liệu, nên thuật toán cần xử lý tốt imbalanced data.

---

## 📁 Cấu trúc dự án

```
ML-REPORT-MUSHROOM4/
│
├── data/
│   ├── secondary_data.csv          # Dữ liệu chính
│   └── secondary_data_meta.txt     # Metadata mô tả
│
├── models/                         # Thư mục lưu kết quả
│   ├── comparison_results.png
│   └── confusion_matrices.png
│
├── scripts/
│   ├── extract_pdf.py
│   ├── replace_semicolon.py
│   └── check_data.py              # Script kiểm tra dữ liệu
│
├── model.ipynb                     # Notebook chính
├── requirements.txt
└── README.md
```

---

## 🔍 Chi tiết kỹ thuật

### Tiền xử lý dữ liệu:
1. Đổi tên `class` → `is_poisonous`
2. Loại bỏ records có ≥3 cột categorical missing
3. Drop cột 'veil-type' (constant value)
4. One-hot encoding cho categorical features (với dummy_na=True)
5. StandardScaler cho numerical features
6. LabelEncoder cho target (habitat)
7. Stratified train/test split (70/30)

### KNN Implementation:
- Euclidean distance
- Majority voting với np.bincount
- Progress tracking mỗi 1000 samples

### MLP Implementation:
- Architecture: Input → Hidden (ReLU) → Output (Softmax)
- Loss: Categorical Cross-Entropy
- Optimizer: Mini-batch Gradient Descent
- Weight initialization: Random normal * 0.01

### SVM Implementation:
- One-vs-Rest strategy (8 binary classifiers)
- Hinge loss với L2 regularization
- SGD optimization
- Decision: argmax của decision values

---

## 🎓 Học và Phát triển

Dự án này phù hợp cho:
- ✅ Hiểu sâu về cách hoạt động của ML algorithms
- ✅ Thực hành multi-class classification
- ✅ Xử lý imbalanced data
- ✅ So sánh hiệu suất các thuật toán khác nhau
- ✅ Triển khai Neural Networks từ đầu

---

## 📝 Ghi chú

- Code được viết rõ ràng với nhiều comments
- Sử dụng numpy cho vectorization tối ưu
- Progress tracking để theo dõi quá trình training
- Classification reports chi tiết cho từng class
- Cân nhắc sử dụng techniques như SMOTE hoặc class weights để xử lý imbalanced data tốt hơn

---

## 👨‍💻 Tác giả

Dự án Machine Learning - Phân loại Habitat của Nấm

---

## 📄 License

MIT License
