# Đồ Án Cuối Kỳ: Nhận Diện Tin Nhắn Rác (SMS Spam Detection)

Đồ án này tập trung vào việc xây dựng và so sánh ba kiến trúc học sâu: **Simple RNN**, **LSTM**, và **BERT Fine-tuning** cho bài toán phân loại văn bản nhị phân - nhận diện tin nhắn rác (SMS Spam Detection).

## 📌 Thành Viên Thực Hiện
* **Sinh viên:** Nguyễn Xuân Vũ
* **Lớp:** 23DTTA1 (Khoá 2023 - 2027)
* **Trường:** Đại học Thái Bình Dương (TBD)
* **Khoa:** Công nghệ Thông tin và Bán dẫn
* **Giảng viên hướng dẫn:** TS. Nguyễn Đăng Phương Lan

---

## 📂 Cấu Trúc Thư Mục Dự Án
```text
cuoi_ky_deeplearning2/
├── thuc-hanh-cuoi-ky.ipynb                 # Notebook chạy chính: huấn luyện và đánh giá mô hình
├── Mẫu_NLP_RNN_LSTM_BERT_Practice.ipynb     # Notebook thực hành NLP & lý thuyết tham khảo
├── BAOCAO.md                               # Báo cáo chi tiết đề án & câu hỏi tư duy (Markdown)
├── README.md                               # Hướng dẫn chạy và tổng quan dự án (File này)
├── BAO_CAO_DE_AN_CUOI_KY.docx              # Bản Word báo cáo đề án
└── Tổng kết đồ án và câu hỏi tư duy.docx    # Bản Word câu hỏi tư duy & tổng kết
```

---

## 📊 Bộ Dữ Liệu (Dataset)
* **Nguồn:** SMS Spam Collection từ Kaggle/HuggingFace.
* **Quy mô:** 5,574 mẫu tin nhắn tiếng Anh.
* **Tỷ lệ phân chia:** 80% Train (huấn luyện) / 20% Test (kiểm thử).
* **Đặc điểm nổi bật:**
  * **Độ dài trung bình:** Tin nhắn ngắn, khoảng 80 ký tự (~15-20 từ).
  * **Mất cân bằng dữ liệu (Imbalance):** **86.6%** tin nhắn bình thường (Ham) và **13.4%** tin nhắn rác (Spam). Do đó, Precision và Recall là hai chỉ số đánh giá quan trọng hơn Accuracy.

---

## ⚙️ Hướng Dẫn Cài Đặt & Chạy Dự Án

### 1. Cài đặt các thư viện cần thiết
Đảm bảo bạn đã cài đặt Python (phiên bản >= 3.8) và chạy lệnh sau để cài đặt các thư viện liên quan:
```bash
pip install torch transformers pandas scikit-learn tqdm evaluate datasets matplotlib seaborn
```

### 2. Khởi chạy Notebook huấn luyện
Mở và chạy file [thuc-hanh-cuoi-ky.ipynb](file:///c:/Users/TUF%20Gaming/Downloads/cuoi_ky_deeplearning2/thuc-hanh-cuoi-ky.ipynb) bằng Jupyter Notebook hoặc Google Colab.

Notebook chứa toàn bộ quy trình:
1. **EDA & Tiền xử lý dữ liệu** (Làm sạch, Tokenize, lập từ vựng, padding).
2. **Định nghĩa các Class Mô hình** (Simple RNN, LSTM, BERT).
3. **Huấn luyện mô hình** (100 Epochs cho RNN/LSTM và 3 Epochs cho BERT).
4. **Vẽ biểu đồ Loss/Accuracy** để phân tích hiện tượng Overfitting.
5. **Đánh giá kiểm thử và so sánh kết quả** trên tập Test.
6. **Chạy dự đoán thử nghiệm** trực quan trên các câu mẫu thực tế.

---

## 📈 Kết Quả Thực Nghiệm

Dưới đây là bảng tổng hợp kết quả chạy thử nghiệm của 3 mô hình trên tập Test:

| Mô hình | Accuracy | Precision | Recall | F1-Score | Thời gian Train | Số lượng tham số |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Simple RNN** | 93.18% | 77.44% | 69.13% | 73.05% | ~25.52s (100 epochs) | 997,250 |
| **LSTM** | 97.22% | 92.75% | 85.91% | 89.20% | ~26.33s (100 epochs) | 1,034,498 |
| **BERT (Fine-tuned)** | **99.19%** | **98.61%** | **95.30%** | **96.93%** | ~178s (3 epochs) | ~52,780,802 |

### 🔍 Nhận xét nhanh:
* **BERT Fine-tuning** cho hiệu năng vượt trội nhất ở tất cả các chỉ số nhờ kiến trúc Transformer 2 chiều và việc được Pre-trained sẵn trên kho dữ liệu khổng lồ.
* **LSTM** cải thiện rõ rệt so với RNN truyền thống nhờ cơ chế các cổng lưu trữ và lọc thông tin dài hạn tốt, tránh hiện tượng tiêu biến đạo hàm.
* **Simple RNN** có kết quả thấp nhất, đặc biệt là Recall chỉ đạt 69.13% (bỏ sót hơn 30% tin nhắn spam) và bị hiện tượng quá khớp (Overfitting) nghiêm trọng khi huấn luyện nhiều vòng.

---

## 📘 Tài Liệu Chi Tiết
Để xem nội dung phân tích chi tiết, biểu đồ huấn luyện cũng như phần trả lời các câu hỏi tư duy chuyên sâu, vui lòng truy cập file báo cáo:
* **[Báo cáo chi tiết (BAOCAO.md)](file:///c:/Users/TUF%20Gaming/Downloads/cuoi_ky_deeplearning2/BAOCAO.md)**
