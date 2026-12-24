# Hệ thống học máy hỗ trợ sàng lọc bệnh thận mạn tính

## Tóm tắt

Dự án xây dựng một quy trình phân loại nhị phân nhằm hỗ trợ sàng lọc bệnh thận mạn tính (*Chronic Kidney Disease*, CKD) từ các đặc trưng xét nghiệm và tiền sử bệnh lý. Quy trình bao gồm kiểm tra dữ liệu, tiền xử lý, huấn luyện và so sánh thuật toán, đánh giá mô hình, lưu pipeline bằng Joblib và ứng dụng web Flask minh họa dự đoán.

Đây là sản phẩm phục vụ học tập và trình diễn kỹ thuật. Mô hình, các ngưỡng tham chiếu và phần giải thích không thay thế việc khám, chẩn đoán hoặc điều trị của nhân viên y tế.

## 1. Mục tiêu

- Khảo sát bộ dữ liệu CKD và chất lượng các trường thông tin.
- Trực quan hóa phân bố lớp, một số đặc trưng và tương quan giữa biến định lượng.
- So sánh các thuật toán phân lớp trên cùng một cách chia dữ liệu.
- Xây dựng pipeline xử lý dữ liệu thiếu, mã hóa biến phân loại và huấn luyện Random Forest.
- Đánh giá bằng các chỉ số phân loại, kiểm tra chéo và tập kiểm thử giữ riêng.
- Lưu mô hình và minh họa suy luận thông qua ứng dụng Flask.

## 2. Kiến trúc và luồng xử lý

Ứng dụng được tổ chức thành ba lớp chính:

| Lớp | Thành phần | Trách nhiệm |
| :--- | :--- | :--- |
| Giao diện (Presentation) | `src/app.py`, `templates/`, `static/` | Phục vụ trang web, nhận yêu cầu HTTP và trả kết quả. |
| Nghiệp vụ và mô hình (Business/Model) | `src/model_logic.py`, `src/xai_explainer.py` | Nạp pipeline, dự đoán, tính một số thông tin tham khảo và tạo nội dung giải thích. |
| Dữ liệu (Data) | `src/data_loader.py`, `src/config.py`, CSV, SQLite | Nạp/làm sạch dữ liệu, khai báo đặc trưng, đường dẫn và lưu hồ sơ demo. |

```mermaid
flowchart LR
    A[CSV CKD] --> B[Nạp và làm sạch]
    B --> C[Chia train/test phân tầng]
    C --> D[Pipeline tiền xử lý]
    D --> E[Random Forest]
    E --> F[Đánh giá và lưu Joblib]
    G[Thông tin đầu vào từ giao diện] --> H[Chuẩn hóa bản ghi]
    H --> I[Pipeline đã lưu]
    I --> J[Nhãn và xác suất dự đoán]
    J --> K[Diễn giải tham khảo và giao diện]
```

Luồng dự đoán trên ứng dụng: nhận bản ghi → chuẩn hóa dữ liệu đầu vào → biến đổi bằng pipeline đã lưu → tính xác suất và nhãn → trình bày kết quả cùng các thông tin đối chiếu. Bộ tiền xử lý được lưu cùng bộ phân lớp để tránh phải tái tạo thủ công phép biến đổi khi suy luận.

## 3. Dữ liệu

### 3.1. Nguồn và quy mô

Tệp dữ liệu chính là `DatasetForProject/MLDataset/kidney_disease.csv`; bản dự phòng nằm tại `data/kidney_disease.csv`. Metadata của dự án ghi nguồn dữ liệu là Kaggle / UCI Chronic Kidney Disease Dataset.

`CKDDataLoader` ưu tiên tệp trong `DatasetForProject/MLDataset/`; nếu không tìm thấy, mã nguồn có nhánh thử tải qua KaggleHub. Để chạy ổn định và tái lập, nên chuẩn bị sẵn CSV cục bộ.

| Thuộc tính tổng quan | Giá trị |
| :--- | :---: |
| Số bản ghi | 400 |
| Đặc trưng đầu vào | 24 |
| Biến định lượng | 11 |
| Biến định tính | 13 |
| Bản ghi CKD | 250 |
| Bản ghi không CKD | 150 |

Nhãn `classification` được chuẩn hóa và ánh xạ thành `target`: `ckd → 1`, `notckd → 0`. Trong đánh giá, CKD là lớp dương tính.

### 3.2. Đặc trưng đầu vào

| Nhóm | Các trường |
| :--- | :--- |
| Định lượng | `age`, `bp`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc` |
| Định tính | `sg`, `al`, `su`, `rbc`, `pc`, `pcc`, `ba`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane` |

Các tên trường được giữ theo bộ dữ liệu gốc. Đơn vị và cách diễn giải cần đối chiếu tài liệu bộ dữ liệu; README này không xác lập ngưỡng chẩn đoán lâm sàng.

### 3.3. Kiểm tra và làm sạch

Các bước thực hiện trong `src/data_loader.py` và notebook:

1. Đọc CSV và loại cột `id` vì đây là định danh bản ghi, không phải đặc trưng dự đoán.
2. Chuẩn hóa khoảng trắng, tab và nhãn lớp; chỉ giữ nhãn `ckd` hoặc `notckd`.
3. Chuyển các trường định lượng về kiểu số; ký tự `?` và giá trị không chuyển đổi được trở thành thiếu.
4. Chuẩn hóa các trường phân loại; chuỗi `?`, rỗng hoặc biểu diễn thiếu được xem là giá trị khuyết.
5. Kiểm tra trùng lặp, cột hằng số và tỷ lệ khuyết thiếu.

Theo `models/model_metadata.json`, dữ liệu có 0 dòng trùng lặp và 0 cột hằng số; sau khi loại `id`, có 1.012 ô khuyết trên 9.600 ô đặc trưng, tương đương **10,54%**. Các kết quả này mô tả tệp dữ liệu hiện có, không phải cam kết cho mọi phiên bản khác của bộ dữ liệu.

## 4. Tiền xử lý và chia tập

### 4.1. Điền thiếu và mã hóa

Pipeline trong `CKDDataLoader.get_preprocessing_pipeline()` dùng `ColumnTransformer` để áp dụng các phép biến đổi theo nhóm:

| Nhóm | Phép biến đổi |
| :--- | :--- |
| 11 biến định lượng | Điền thiếu bằng trung vị, sau đó chuẩn hóa bằng `StandardScaler`. |
| 13 biến định tính | Điền thiếu bằng giá trị xuất hiện nhiều nhất, sau đó One-Hot Encoding với `drop="first"` và `handle_unknown="ignore"`. |

Với biến định lượng $x_j$, giá trị sau xử lý được xác định như sau:

```math
x_j^{*} =
\begin{cases}
x_j, & \text{nếu } x_j \text{ có dữ liệu} \\
\operatorname{median}_{\text{train}}(x_j), & \text{nếu } x_j \text{ bị thiếu}
\end{cases}
```

Chuẩn hóa Z-score được thực hiện theo:

```math
z_j = \frac{x_j^{*} - \mu_j}{\sigma_j}
```

Trong đó $\mu_j$ và $\sigma_j$ được học từ tập dùng để `fit`, không phải từ toàn bộ dữ liệu. Sau One-Hot Encoding, 24 đặc trưng ban đầu được biểu diễn thành **35 chiều** theo metadata của mô hình.

### 4.2. Chia dữ liệu

`train_test_split` dùng tỷ lệ kiểm thử **20%**, `stratify=y` để giữ tỷ lệ lớp và `random_state=42` để tái lập phép chia:

- Tập huấn luyện: 320 bản ghi.
- Tập kiểm thử: 80 bản ghi, gồm 30 bản ghi không CKD và 50 bản ghi CKD.

Mô hình ứng dụng fit pipeline trên tập huấn luyện rồi đánh giá trên tập kiểm thử. Khi thay đổi dữ liệu, cần chạy lại quy trình và cập nhật metadata cùng mô hình tương ứng.

## 5. Thuật toán phân lớp

Notebook khảo sát sáu thuật toán: Logistic Regression, k-Nearest Neighbors, Support Vector Machine, Decision Tree, Gaussian Naive Bayes và Random Forest.

| Thuật toán | Nguyên lý khái quát | Điểm cần lưu ý |
| :--- | :--- | :--- |
| Logistic Regression | Ước lượng xác suất lớp qua hàm logistic của tổ hợp tuyến tính các đặc trưng. | Ranh giới tuyến tính; hệ số có thể hỗ trợ diễn giải. |
| k-NN | Dự đoán theo nhãn của các láng giềng gần nhất. | Nhạy với thang đo và số láng giềng. |
| SVM | Tìm ranh giới phân lớp có biên lớn; kernel RBF mô hình hóa ranh giới phi tuyến. | Cần chuẩn hóa và lựa chọn siêu tham số phù hợp. |
| Decision Tree | Chia dữ liệu đệ quy theo điều kiện làm giảm độ hỗn tạp. | Dễ đọc nhưng cây sâu có thể quá khớp. |
| Gaussian Naive Bayes | Dùng định lý Bayes với giả định độc lập có điều kiện và phân phối Gaussian cho đặc trưng số. | Nhanh; giả định độc lập có thể không đúng hoàn toàn. |
| Random Forest | Tổng hợp dự đoán từ nhiều cây được huấn luyện trên các mẫu và đặc trưng ngẫu nhiên. | Mô hình hóa quan hệ phi tuyến; có độ quan trọng đặc trưng toàn cục. |

### 5.1. Random Forest trong ứng dụng

Mỗi cây $h_b(x)$ tạo một dự đoán. Xác suất lớp được tổng hợp từ các cây:

```math
\hat{P}(y=1 \mid x) = \frac{1}{B} \sum_{b=1}^{B} P_b(y=1 \mid x)
```

Trong đó $B$ là số cây. Ứng dụng lấy ngưỡng quyết định `DECISION_THRESHOLD = 0.50` để chuyển xác suất thành nhãn dự đoán.

Mã nguồn `src/model_logic.py` hiện cấu hình bộ phân lớp như sau:

| Siêu tham số | Giá trị |
| :--- | :---: |
| `criterion` | `entropy` |
| `n_estimators` | 100 |
| `max_depth` | 5 |
| `min_samples_split` | 6 |
| `min_samples_leaf` | 3 |
| `random_state` | 42 |

Với entropy, độ hỗn tạp của nút $t$ được biểu diễn:

```math
H(t) = -\sum_{c=1}^{C} p_c \log_2 p_c
```

Quy ước $0 \cdot \log_2 0 = 0$. Một phép chia được đánh giá bằng độ giảm entropy có trọng số giữa nút cha và các nút con. Các siêu tham số trong bảng là cấu hình thực tế của ứng dụng; không đồng nhất chúng với mọi cấu hình thử nghiệm trong notebook.

## 6. Đánh giá mô hình

### 6.1. Các chỉ số

Với CKD là lớp dương:

```math
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
\qquad
\text{Precision} = \frac{TP}{TP + FP}
```

```math
\text{Recall} = \frac{TP}{TP + FN}
\qquad
F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
```

- **TP:** ca CKD được dự đoán là CKD.
- **TN:** ca không CKD được dự đoán là không CKD.
- **FP:** ca không CKD bị dự đoán nhầm thành CKD.
- **FN:** ca CKD bị dự đoán nhầm thành không CKD.
- **ROC-AUC:** khả năng xếp hạng mẫu dương cao hơn mẫu âm trên các ngưỡng xác suất.

Trong bài toán sàng lọc, cần xem xét Recall và FN cùng với Precision, chi phí kiểm tra tiếp theo và đánh giá chuyên môn; không nên tối ưu một chỉ số đơn lẻ.

### 6.2. So sánh sáu mô hình trên tập kiểm thử

Bảng dưới đây là kết quả so sánh trên cùng tập kiểm thử 80 bản ghi trong notebook:

| Thuật toán | Accuracy | Precision | Recall | F1-score | ROC-AUC | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 96,25% | 97,96% | 96,00% | 96,97% | 0,9980 | 2 |
| SVM (RBF) | 98,75% | 100,00% | 98,00% | 98,99% | 0,9993 | 1 |
| Logistic Regression | 97,50% | 100,00% | 96,00% | 97,96% | 0,9987 | 2 |
| Decision Tree | 95,00% | 97,92% | 94,00% | 95,92% | 0,9687 | 3 |
| Gaussian Naive Bayes | 100,00% | 100,00% | 100,00% | 100,00% | 1,0000 | 0 |
| k-NN | 92,50% | 100,00% | 88,00% | 93,62% | 0,9887 | 6 |

Đây là kết quả của **một phép chia cố định**, không chứng minh Gaussian Naive Bayes hoặc thuật toán nào luôn tốt hơn trên dữ liệu mới. Random Forest được dùng trong ứng dụng theo cấu hình nguồn hiện tại; bảng số liệu cho thấy mô hình này không dẫn đầu mọi chỉ số.

Việc giữ Random Forest trong ứng dụng dựa trên thiết kế mô hình tập hợp, khả năng biểu diễn quan hệ phi tuyến và khả năng cung cấp độ quan trọng đặc trưng toàn cục. Đây là lý do lựa chọn cho hệ thống demo, không phải bằng chứng rằng Random Forest tốt hơn SVM hoặc Gaussian Naive Bayes trên mọi tập dữ liệu.

### 6.3. Kết quả của pipeline đang lưu

`models/model_metadata.json` ghi nhận kết quả của artifact Random Forest hiện có trên tập kiểm thử:

| Chỉ số | Kết quả |
| :--- | :---: |
| Accuracy | 96,25% |
| Precision | 97,96% |
| Recall | 96,00% |
| F1-score | 96,97% |
| ROC-AUC | 0,9980 |

Ma trận nhầm lẫn theo thứ tự nhãn `[0, 1]`:

| Nhãn thực tế / nhãn dự đoán | 0 | 1 |
| :--- | ---: | ---: |
| 0 | 29 | 1 |
| 1 | 2 | 48 |

Thế số từ ma trận:

- Accuracy: $\dfrac{29 + 48}{80} = 0{,}9625$, tương đương **96,25%**.
- Precision: $\dfrac{48}{48 + 1} \approx 0{,}9796$, tương đương **97,96%**.
- Recall: $\dfrac{48}{48 + 2} = 0{,}96$, tương đương **96,00%**.
- F1-score: $\dfrac{2 \times 48}{2 \times 48 + 1 + 2} \approx 0{,}9697$, tương đương **96,97%**.

Như vậy, trong 50 ca CKD của tập kiểm thử, mô hình nhận diện 48 ca và bỏ sót 2 ca. Đây là kết quả thực nghiệm trên tập dữ liệu nhỏ, không phải bảo đảm hiệu năng lâm sàng.

Metadata cũng ghi nhận đánh giá 5-fold StratifiedKFold của pipeline hiện tại: Recall trung bình **98,50% ± 1,22 điểm phần trăm**, Accuracy trung bình **97,81% ± 0,77 điểm phần trăm** và ROC-AUC trung bình **0,9988 ± 0,0012**. Đây là số liệu được ghi trong metadata; khi thay mô hình hoặc dữ liệu, cần tính lại và cập nhật metadata.

## 7. Diễn giải kết quả và giới hạn XAI

Ứng dụng có hai dạng thông tin giải thích:

1. **Độ quan trọng đặc trưng toàn cục:** Random Forest cung cấp mức độ quan trọng theo impurity trong tập cây. Metadata hiện liệt kê năm đặc trưng đầu: `hemo` (22,45%), `pcv` (20,22%), `sc` (9,51%), `htn_yes` (7,98%) và `rc` (7,75%).
2. **Diễn giải theo hồ sơ:** `ClinicalXAIExplainer` đối chiếu một số đầu vào với các ngưỡng tham khảo được khai báo trong `src/config.py`, tổng hợp yếu tố nguy cơ/bảo vệ và tính eGFR tham khảo.

Các ghi chú theo ngưỡng là **quy tắc hỗ trợ diễn giải**, không phải lời giải thích nhân quả cho xác suất mà Random Forest tạo ra. Độ quan trọng impurity cũng không chứng minh quan hệ nhân quả; dự án không sử dụng SHAP hoặc LIME.

Mã nguồn tính eGFR theo dạng MDRD rút gọn:

```math
\text{eGFR} = 175 \times \text{SCr}^{-1.154} \times \text{Age}^{-0.203} \times k_{\text{giới}}
```

Trong đó $k_{\text{giới}} = 0{,}742$ nếu giới tính là nữ và $k_{\text{giới}} = 1$ trong trường hợp còn lại.

Đây là giá trị ước tính phục vụ minh họa. Chẩn đoán CKD cần đánh giá lâm sàng và các tiêu chí chuyên môn; không thể kết luận chỉ từ dự đoán của mô hình hoặc một phép tính eGFR trong ứng dụng.

## 8. Ứng dụng và API

`src/app.py` khởi tạo máy chủ Flask, nạp mô hình và phục vụ giao diện trong `templates/` cùng tài nguyên `static/`. Hồ sơ demo được lưu trong SQLite tại `data/patients.db`; danh sách ban đầu đọc từ `data/patients_seed.json`.

| Phương thức | Endpoint | Chức năng |
| :--- | :--- | :--- |
| `GET` | `/` | Giao diện web |
| `GET` | `/api/health` | Trạng thái máy chủ và mô hình |
| `GET` | `/api/benchmarks` | Các khoảng tham chiếu đã cấu hình |
| `GET` | `/api/dataset` | Truy vấn, tìm kiếm, lọc và phân trang dữ liệu |
| `GET`, `POST` | `/api/patients` | Liệt kê hoặc thêm hồ sơ |
| `PUT`, `DELETE` | `/api/patients/<mrn>` | Cập nhật hoặc xóa hồ sơ |
| `POST` | `/api/predict` | Nhận JSON đặc trưng và trả kết quả dự đoán |

Ví dụ gửi một hồ sơ minh họa tới API dự đoán trong PowerShell:

```powershell
$payload = @{
    age = 45; bp = 80; bgr = 121; bu = 36; sc = 1.2
    sod = 140; pot = 4.5; hemo = 14.5; pcv = 44; wc = 7800; rc = 5.2
    sg = "1.020"; al = "0.0"; su = "0.0"
    rbc = "normal"; pc = "normal"; pcc = "notpresent"; ba = "notpresent"
    htn = "no"; dm = "no"; cad = "no"; appet = "good"; pe = "no"; ane = "no"
    gender = "male"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:5000/api/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $payload
```

Đây chỉ là dữ liệu giả lập. Không gửi thông tin định danh hoặc dữ liệu sức khỏe thật vào ứng dụng demo; mã nguồn hiện tại không được mô tả như một hệ thống sản xuất có cơ chế bảo mật y tế.

## 9. Cài đặt và chạy demo

### 9.1. Yêu cầu

- Python **3.10 trở lên**.
- `pip`.
- CSV tại `DatasetForProject/MLDataset/kidney_disease.csv` hoặc bản dự phòng `data/kidney_disease.csv`.
- Mô hình `models/kidney_disease_pipeline.joblib` và hồ sơ mẫu `data/patients_seed.json`.

Artifact Joblib hiện có được tạo bằng **scikit-learn 1.8.0**. Nên dùng đúng phiên bản này để tránh cảnh báo không tương thích khi nạp mô hình. `requirements.txt` giữ ràng buộc phiên bản tổng quát; lệnh dưới đây ghim phiên bản tương ứng với artifact.

### 9.2. Windows PowerShell

Chạy tại thư mục gốc dự án, nơi có `requirements.txt`:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "scikit-learn==1.8.0"
.\.venv\Scripts\python.exe src\app.py
```

Sau khi thấy thông báo máy chủ khởi động, mở [http://127.0.0.1:5000](http://127.0.0.1:5000). Kiểm tra `/api/health`; trường `model_loaded` cần là `true`. Dừng ứng dụng bằng `Ctrl+C`.

### 9.3. Linux/macOS

Tại thư mục gốc dự án:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "scikit-learn==1.8.0"
python src/app.py
```

### 9.4. Nếu thiếu mô hình

Ứng dụng gọi `CKDPredictor.load_model()` khi khởi tạo. Nếu không nạp được artifact, `src/app.py` sẽ thử huấn luyện và lưu mô hình từ CSV. Để quá trình này hoạt động, cần có dữ liệu ở một trong hai đường dẫn nêu trên và môi trường đã cài đủ thư viện.

## 10. Chạy notebook và lưu ý về artifact

Notebook thực nghiệm nằm tại `notebooks/Kidney_Disease_EDA_and_Modeling.ipynb`. Mở bằng:

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks\Kidney_Disease_EDA_and_Modeling.ipynb
```

Notebook phục vụ khảo sát và thử nghiệm thuật toán. Mã ứng dụng trong `src/model_logic.py` dùng cấu hình Random Forest đã nêu ở mục 5; phần tinh chỉnh trong notebook có thể tìm được cấu hình khác. Ô lưu mô hình trong notebook cũng ghi vào `models/kidney_disease_pipeline.joblib`, vì vậy chạy ô đó có thể **ghi đè artifact mà ứng dụng đang dùng**. Sau khi thay artifact, cần chạy lại kiểm thử ứng dụng và cập nhật `models/model_metadata.json` để hai tệp không mô tả hai mô hình khác nhau.

Khi sửa code hoặc dữ liệu, hãy khởi động lại kernel và chạy notebook từ đầu để làm mới các bảng, biểu đồ và kết quả đã lưu.

## 11. Kiểm thử

Từ thư mục gốc dự án, chạy toàn bộ các kiểm thử trong `test/`:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s test -p "MainTest_*.py" -v
```

Bộ kiểm thử hiện bao gồm các nhóm:

- Làm sạch dữ liệu, chia tập phân tầng, kiểm toán trùng lặp/cột hằng số và pipeline tiền xử lý.
- Chỉ số mô hình trên tập kiểm thử.
- Các quy tắc giải thích XAI.
- Kiểm tra trường hợp thiếu dữ liệu đầu vào.
- API, quản lý hồ sơ bệnh nhân, khoảng tham chiếu lâm sàng và dữ liệu khám phá.

## 12. Cấu trúc thư mục

```text
.
├── DatasetForProject/MLDataset/kidney_disease.csv
├── data/
│   ├── kidney_disease.csv
│   ├── patients_seed.json
│   └── patients.db
├── models/
│   ├── kidney_disease_pipeline.joblib
│   └── model_metadata.json
├── notebooks/
│   └── Kidney_Disease_EDA_and_Modeling.ipynb
├── src/
│   ├── app.py
│   ├── config.py
│   ├── data_loader.py
│   ├── model_logic.py
│   └── xai_explainer.py
├── static/
├── templates/
├── test/
└── requirements.txt
```

## 13. Giới hạn và hướng phát triển

1. **Quy mô dữ liệu:** 400 bản ghi là quy mô nhỏ; kết quả trên một lần chia có thể biến động và chưa chứng minh khả năng tổng quát hóa.
2. **Đánh giá ngoài mẫu:** Cần kiểm định trên bộ dữ liệu độc lập, nhiều cơ sở và quần thể khác trước khi cân nhắc ứng dụng thực tế.
3. **Dữ liệu thiếu:** Median/mode imputation thuận tiện cho pipeline nhưng có thể làm giảm thông tin và không thay thế việc đo xét nghiệm.
4. **Ngưỡng quyết định:** Ngưỡng 0,50 được cấu hình trong ứng dụng; cần đánh giá hiệu chỉnh xác suất và chi phí lâm sàng trước khi thay đổi.
5. **Giải thích:** Feature importance và các quy tắc trong `ClinicalXAIExplainer` không phải bằng chứng nhân quả hay giải thích cục bộ đã được kiểm định.
6. **Bảo mật:** Ứng dụng hiện dành cho demo cục bộ, không nên mở ra Internet hoặc nhập dữ liệu nhận dạng bệnh nhân thật.

Hướng phát triển phù hợp gồm kiểm định ngoài mẫu, phân tích lỗi theo lớp, hiệu chỉnh ngưỡng theo mục tiêu sàng lọc, cải thiện kiểm soát dữ liệu thiếu và kiểm tra giải thích với chuyên gia y tế.

## 14. Tham khảo mã nguồn

- Cấu hình đặc trưng, đường dẫn và ngưỡng: [`src/config.py`](src/config.py)
- Nạp, làm sạch và chia dữ liệu: [`src/data_loader.py`](src/data_loader.py)
- Huấn luyện, nạp mô hình và dự đoán: [`src/model_logic.py`](src/model_logic.py)
- Diễn giải và đối chiếu đặc trưng: [`src/xai_explainer.py`](src/xai_explainer.py)
- Máy chủ Flask và API: [`src/app.py`](src/app.py)
- Thực nghiệm: [`notebooks/Kidney_Disease_EDA_and_Modeling.ipynb`](notebooks/Kidney_Disease_EDA_and_Modeling.ipynb)
