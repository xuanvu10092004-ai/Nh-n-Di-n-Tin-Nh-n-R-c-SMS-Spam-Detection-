# BÁO CÁO ĐỀ ÁN CUỐI KỲ
## NHẬN DIỆN TIN NHẮN RÁC (SMS SPAM DETECTION) VỚI RNN, LSTM VÀ BERT

* **Giảng viên hướng dẫn:** TS. Nguyễn Đăng Phương Lan
* **Sinh viên thực hiện:** Nguyễn Xuân Vũ
* **Lớp:** 23DTTA1
* **Khóa:** 2023 - 2027
* **Trường:** Đại học Thái Bình Dương - Khoa Công nghệ Thông tin và Bán dẫn
* **Địa điểm & Thời gian:** Khánh Hòa - 2026

---

## 1. GIỚI THIỆU ĐỀ TÀI
Đề tài này nhằm xây dựng một hệ thống tự động phân loại văn bản, cụ thể là nhận diện tin nhắn rác (SMS Spam Detection). Đầu vào của bài toán là một đoạn tin nhắn văn bản bằng tiếng Anh, và đầu ra mô hình phải phân loại được tin nhắn đó thuộc một trong hai nhãn:
* **Ham** (tin nhắn bình thường - nhãn `0`)
* **Spam** (tin nhắn rác, quảng cáo, lừa đảo - nhãn `1`)

Đề án tiến hành xây dựng, huấn luyện và so sánh ba mô hình học sâu phổ biến trong xử lý ngôn ngữ tự nhiên (NLP): **Simple RNN**, **LSTM**, và **BERT Fine-tuning** để tìm ra giải pháp tối ưu nhất và phân tích chuyên sâu về sự khác biệt kiến trúc giữa chúng.

---

## 2. NGUỒN DATASET VÀ PHÂN TÍCH DỮ LIỆU (EDA)
Bộ dữ liệu (dataset) được sử dụng là tập **SMS Spam Collection** lấy từ nền tảng Kaggle/HuggingFace với tổng cộng **5,574 mẫu tin nhắn**. 
Dữ liệu được phân chia theo tỷ lệ:
* **80%** dùng để huấn luyện (train)
* **20%** dùng để kiểm thử (test)

Qua phân tích khám phá dữ liệu (EDA), chúng ta nhận thấy hai đặc điểm quan trọng ảnh hưởng lớn đến việc thiết kế mô hình:
1. **Độ dài tin nhắn:** Các tin nhắn SMS có độ dài khá ngắn, trung bình chỉ khoảng 80 ký tự (~15-20 từ). Điều này giúp các mô hình tuần tự như RNN/LSTM dễ dàng xử lý mà không bị quá tải bộ nhớ ngắn hạn.
2. **Dữ liệu bị mất cân bằng (Imbalance):** Số lượng tin nhắn bình thường (Ham) chiếm tới **86.6%**, trong khi tin nhắn rác (Spam) chỉ chiếm **13.4%**. Sự chênh lệch này khiến chỉ số Accuracy (Độ chính xác tổng thể) trở nên thiếu khách quan nếu đứng đơn độc (vì chỉ cần đoán toàn bộ là Ham, Accuracy đã đạt 86.6%). Do đó, đồ án bắt buộc phải sử dụng thêm các chỉ số Precision, Recall và F1-Score để đánh giá mô hình một cách toàn diện.

---

## 3. CÁC BƯỚC TIỀN XỬ LÝ DỮ LIỆU
Để chuyển văn bản thô thành định dạng số mà máy tính có thể hiểu được, quy trình tiền xử lý được thực hiện tuần tự như sau:
* **Bước 1 - Làm sạch văn bản (Clean text):** Sử dụng biểu thức chính quy (Regex) để loại bỏ các ký tự đặc biệt, dấu câu, thẻ HTML và chuyển toàn bộ chữ về dạng in thường (lowercase).
* **Bước 2 - Tách từ (Tokenization):** Chia câu văn bản hoàn chỉnh thành danh sách các từ riêng lẻ dựa trên khoảng trắng.
* **Bước 3 - Xây dựng từ điển (Build Vocabulary):** Thống kê tần suất xuất hiện của các từ trong tập huấn luyện (Train) để tạo một bộ từ điển (giới hạn 10,000 từ phổ biến nhất). Các từ không nằm trong từ điển được gán token `<unk>` (unknown), các khoảng trống được gán token đệm `<pad>`.
* **Bước 4 - Chuyển chữ thành số (Text to IDs):** Thay thế mỗi từ trong câu bằng ID (số nguyên) tương ứng của nó trong từ điển đã xây dựng.
* **Bước 5 - Đệm độ dài (Padding):** Do các tin nhắn có độ dài không bằng nhau, đồ án sử dụng `pad_sequence` để chèn thêm các số 0 (`<pad>`) vào cuối các tin nhắn ngắn, quy định độ dài tối đa cố định là `MAX_LEN = 100`. Bước này đảm bảo dữ liệu đầu vào có kích thước đồng nhất để xử lý song song trên GPU dưới dạng lô (batch).

---

## 4. XÂY DỰNG MÔ HÌNH VÀ CƠ CHẾ HOẠT ĐỘNG

### 4.1. Mô hình Simple RNN (Recurrent Neural Network)
* **Khái niệm:** RNN là mạng nơ-ron hồi quy cơ bản được thiết kế để xử lý dữ liệu dạng chuỗi tuần tự theo thời gian.
* **Cơ chế hoạt động:** Chuỗi số ID đi qua lớp `Embedding` để chuyển đổi thành các vector đặc trưng nhiều chiều. Lớp RNN tiến hành đọc từng vector từ trái sang phải. Tại mỗi bước thời gian $t$, nó kết hợp thông tin của từ hiện tại với trạng thái ẩn trước đó ($h_{t-1}$) để cập nhật trạng thái ẩn mới ($h_t$). Trạng thái ẩn ở bước cuối cùng ($h_T$ - khi đã đọc hết câu) chứa đựng ngữ cảnh của cả câu và được đưa qua lớp Linear để dự đoán xác suất ra nhãn `0` hoặc `1`.
* **Nhược điểm:** Mắc lỗi tiêu biến đạo hàm (Vanishing Gradient), khiến mô hình nhanh chóng quên đi thông tin ở đầu chuỗi đối với các câu dài.

### 4.2. Mô hình LSTM (Long Short-Term Memory)
* **Khái niệm:** LSTM là phiên bản cải tiến của RNN nhằm khắc phục điểm yếu bộ nhớ ngắn hạn.
* **Cơ chế hoạt động:** LSTM bổ sung thêm cấu trúc "Memory Cell" (Ô nhớ) chạy dọc theo chuỗi dữ liệu và 3 loại cổng kiểm soát dòng thông tin:
  * **Cổng quên (Forget Gate):** Quyết định bỏ bớt thông tin cũ không còn quan trọng.
  * **Cổng đầu vào (Input Gate):** Chọn lọc thông tin mới từ từ hiện tại để lưu vào ô nhớ.
  * **Cổng đầu ra (Output Gate):** Quyết định thông tin nào trong ô nhớ sẽ được xuất ra trạng thái ẩn tiếp theo.
  Nhờ các cổng này, LSTM có thể ghi nhớ hiệu quả các từ khóa quan trọng (như "free", "win", "prize") dù chúng nằm cách xa nhau trong câu.

### 4.3. Mô hình BERT Fine-Tuning
* **Khái niệm:** BERT là mô hình học sâu ngôn ngữ dựa trên kiến trúc Transformer được Google huấn luyện trước (Pre-trained) trên tập dữ liệu tiếng Anh khổng lồ.
* **Cơ chế hoạt động:** Không đọc tuần tự từ trái qua phải, BERT sử dụng cơ chế **Self-Attention hai chiều (Bidirectional)** để nhìn thấy tất cả các từ trong câu cùng lúc, từ đó hiểu ngữ nghĩa sâu sắc dựa trên mối quan hệ tương tác giữa tất cả các từ.
* **Kỹ thuật áp dụng:** Sử dụng phương pháp **Fine-tuning**. Tải mô hình BERT pre-trained về, thực hiện đóng băng (freeze) 8 lớp mã hóa đầu tiên để giữ nguyên tri thức ngôn ngữ cốt lõi, chỉ huấn luyện cập nhật trọng số ở các lớp Classifier phía sau nhằm tối ưu riêng cho tác vụ phân loại Spam. BERT dùng bộ tokenizer đặc trưng Subword (WordPiece Tokenizer).

---

## 5. QUÁ TRÌNH HUẤN LUYỆN (TRAINING)
* **Với Simple RNN và LSTM:** Số lượng vòng lặp huấn luyện được thiết lập là **100 epochs**. Cả hai mô hình hội tụ rất nhanh sau khoảng 10-15 epochs. Tuy nhiên, sau epoch 20, hiện tượng **Overfitting (Quá khớp)** xảy ra rõ rệt: trong khi Train Loss tiếp tục giảm sâu về gần 0, thì Validation Loss lại đi ngang và có xu hướng tăng ngược trở lại. Thời gian huấn luyện rất nhanh, khoảng **25.5 - 26.3 giây** trên GPU.
* **Với BERT Fine-tuning:** Do mô hình rất lớn và đã được pre-trained sẵn, việc huấn luyện nhiều vòng sẽ làm hỏng (corrupt) các trọng số tối ưu ban đầu. Đồ án thiết lập huấn luyện đúng **3 epochs**. Quá trình hội tụ diễn ra mượt mà, không xảy ra biến động hay overfitting. Thời gian huấn luyện lâu hơn hẳn, mất khoảng **178 giây** do số lượng tham số khổng lồ cần xử lý.

---

## 6. KẾT QUẢ THỰC NGHIỆM VÀ SO SÁNH
Kết quả đánh giá trên tập kiểm thử (Test Set) của ba mô hình được thể hiện ở bảng dưới đây:

| Mô hình | Accuracy | Precision | Recall | F1-Score | Thời gian Train | Số lượng tham số |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Simple RNN** | 93.18% | 77.44% | 69.13% | 73.05% | **25.52s** | 997,250 |
| **LSTM** | 97.22% | 92.75% | 85.91% | 89.20% | 26.33s | 1,034,498 |
| **BERT (Fine-tuned)** | **99.19%** | **98.61%** | **95.30%** | **96.93%** | ~178.00s | ~52,780,802 |

### Nhận xét kết quả:
1. **BERT Fine-tuned** cho kết quả tối ưu nhất ở mọi chỉ số (Accuracy 99.19%, F1-Score 96.93%), khẳng định sức mạnh vượt trội của kiến trúc Transformer hai chiều và tri thức được học sẵn.
2. **LSTM** đứng thứ hai và cho hiệu năng cải tiến vượt bậc so với Simple RNN. Độ chính xác đạt 97.22% và Precision đạt 92.75%, chứng minh khả năng kiểm soát tốt và hạn chế tối đa việc phân loại nhầm tin nhắn thường (Ham) thành rác (Spam).
3. **Simple RNN** cho kết quả kém nhất, đặc biệt là Recall chỉ đạt 69.13%, nghĩa là bỏ sót tới hơn 30% tin nhắn rác thực tế trên tập kiểm thử.

---

## 7. PHÂN TÍCH QUÁ TRÌNH HUẤN LUYỆN & HIỆN TƯỢNG OVERFITTING

### Đối với Simple RNN và LSTM:
* **Giai đoạn đầu (10-15 epochs đầu):** Mô hình học rất tốt, cả Train Loss và Validation Loss giảm mạnh song hành cùng nhau.
* **Giai đoạn sau (Từ epoch 20 trở đi):** Một hiện tượng quá khớp (Overfitting) kinh điển xảy ra. Đường Train Loss tiếp tục cắm đầu giảm về sát 0 (đặc biệt LSTM đạt ~0.0003 ở epoch 100) do mô hình "học vẹt" thuộc lòng dữ liệu Train. Tuy nhiên, đường Validation Loss bắt đầu tách ra khỏi Train Loss, dao động mạnh và có xu hướng tăng ngược trở lại (~0.1775 đối với LSTM và ~0.20 đối với RNN ở epoch cuối).
* **Giải pháp khắc phục:** Trong mã nguồn, đồ án đã triển khai cơ chế **lưu lại Checkpoint tốt nhất (Best Model)** dựa trên mức Validation Loss thấp nhất, nhờ đó giữ lại được trọng số tốt nhất trước khi mô hình bị overfit ở các epoch cuối.

### Đối với BERT Fine-tuning:
* Quá trình huấn luyện diễn ra ổn định qua 3 epochs mà không có bất kỳ dấu hiệu của sự quá khớp nào. Việc thiết lập số epoch nhỏ (3 epochs) là chìa khóa giúp BERT tối ưu hóa hiệu năng trên tập dữ liệu cụ thể mà không làm mất đi khả năng tổng quát hóa ngôn ngữ vốn có của nó.

---

## 8. KIỂM THỬ KẾT QUẢ DỰ ĐOÁN THỰC TẾ
Đồ án tiến hành chạy thử nghiệm trực tiếp hàm dự đoán trên 4 câu văn bản mẫu để đánh giá khả năng thực tế:
1. *“Can we meet tomorrow morning?”*
   * **Thực tế:** Ham | **Cả 3 mô hình:** Dự đoán đúng là **Ham**.
2. *“Hey bro, are you coming to the party tonight?”*
   * **Thực tế:** Ham | **Cả 3 mô hình:** Dự đoán đúng là **Ham**.
3. *“URGENT! Your mobile number has been awarded a $2000 prize...”*
   * **Thực tế:** Spam | **Cả 3 mô hình:** Dự đoán đúng là **Spam**.
4. *“Congratulations! You won a free ticket.”*
   * **Thực tế:** Spam | **Kết quả:** **LSTM** dự đoán đúng là **Spam**. Tuy nhiên, **Simple RNN** và **BERT** lại dự đoán sai là **Ham**.
   * **Giải thích nguyên nhân:** Câu quảng cáo này quá ngắn và thiếu các dấu hiệu cấu trúc spam điển hình (như liên kết click link, số điện thoại liên hệ, yêu cầu gửi tiền khẩn cấp...). RNN dự đoán sai do mô hình yếu. Với BERT, do câu quá ngắn và thiếu ngữ cảnh hỗ trợ, cơ chế Attention không thu thập đủ thông tin phân loại và thiên về nhãn phổ biến hơn là Ham (do nhãn Ham chiếm tới 86.6% trong dataset).

---

## 9. CÂU HỎI TƯ DUY & PHÂN TÍCH CHUYÊN SÂU

### Câu 1: Vai trò của các từ khóa (free, win, prize...) trong bài toán Spam Detection là gì?
Trong ngôn ngữ tự nhiên, các từ khóa như "free", "win", "prize", "urgent" mang lượng thông tin phân loại (information gain) cực kỳ lớn. Trong tập dữ liệu, các từ này xuất hiện với tần suất rất cao ở các tin nhắn được dán nhãn `Spam` và hầu như không xuất hiện trong các tin nhắn `Ham`.
Khi huấn luyện, mạng nơ-ron thông qua lớp Embedding và lớp tuyến tính cuối cùng sẽ tự động điều chỉnh để gán các trọng số (weights) rất lớn cho các từ khóa này. Chỉ cần một câu xuất hiện các token này, xác suất đầu ra kích hoạt nhãn Spam sẽ tăng vọt.

### Câu 2: Vì sao cấu trúc RNN/LSTM vẫn hoạt động khá tốt trên SMS dataset mặc dù tin nhắn rất ngắn?
Nhược điểm lớn nhất của RNN và LSTM truyền thống là hiện tượng tiêu biến đạo hàm (Vanishing Gradient), khiến chúng gặp khó khăn lớn khi ghi nhớ ngữ cảnh xa ở các câu quá dài (ví dụ: bài báo, tài liệu, bình luận phim dài).
Tuy nhiên, đặc thù của tin nhắn SMS là rất ngắn (độ dài trung bình chỉ khoảng 80 ký tự, tương đương 15-20 từ). Với chiều dài chuỗi ngắn này, dữ liệu hoàn toàn nằm trong "vùng an toàn" của bộ nhớ ngắn hạn. RNN và LSTM hoàn toàn có thể ghi nhớ trọn vẹn ngữ cảnh từ đầu đến cuối câu mà không bị mất mát thông tin đạo hàm, dẫn đến hiệu năng vẫn đạt mức rất tốt.

### Câu 3: Phân tích trên Dataset bị Imbalance (Mất cân bằng). Accuracy có còn đáng tin không? Nên dùng thêm metric nào?
Trên tập dữ liệu mất cân bằng nghiêm trọng (như SMS Spam với 86.6% Ham và 13.4% Spam), **Accuracy hoàn toàn không còn đáng tin cậy**. Nếu một mô hình lười biếng chỉ dự đoán 100% kết quả đầu ra là Ham (0), nó vẫn đạt được Accuracy lên tới 86.6%, nhưng thực tế mô hình này hoàn toàn vô dụng vì không phát hiện được bất kỳ tin nhắn rác nào.
Để đánh giá chính xác, chúng ta cần sử dụng các chỉ số:
* **Precision (Độ chính xác):** Đánh giá tỷ lệ dự đoán đúng trong số những tin bị gắn nhãn Spam.
* **Recall (Độ phủ):** Đánh giá tỷ lệ bắt được bao nhiêu tin nhắn spam trong số các tin nhắn spam thực tế.
* **F1-Score:** Trung bình điều hòa giữa Precision và Recall để đưa ra một con số đánh giá tổng hợp công bằng nhất.
* **Confusion Matrix (Ma trận nhầm lẫn):** Để quan sát chi tiết các lỗi False Positives và False Negatives.

### Câu 4: Giải thích ý nghĩa của Precision và Recall trong bài toán này. Chỉ số nào nên được ưu tiên hơn? Vì sao?
* **Precision:** Trong số tất cả các tin nhắn bị mô hình gắn cờ là Spam, có bao nhiêu tin thực tế là Spam?
  $$\text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$$
* **Recall:** Trong số tất cả các tin nhắn Spam thực tế đang tồn tại, mô hình đã bắt được bao nhiêu tin?
  $$\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$$
* **Chỉ số ưu tiên:** Trong bài toán nhận diện tin nhắn rác, **Precision quan trọng hơn và cần được ưu tiên hơn**.
* **Lý do:** Hậu quả của việc xảy ra **False Positive (Dự đoán nhầm Ham thành Spam)** là cực kỳ nghiêm trọng: mô hình sẽ tự động xóa hoặc ném các tin nhắn quan trọng từ sếp, đối tác, gia đình hoặc ngân hàng vào mục thư rác, khiến người dùng bị lỡ thông tin sống còn. Trong khi đó, nếu **Recall thấp (bỏ sót Spam thành Ham)**, người dùng chỉ nhận thêm vài tin nhắn rác trong hộp thư đến và tự tay xóa chúng đi — điều này chỉ gây ra một chút phiền toái nhỏ. Do đó, chúng ta chấp nhận lọt lưới vài tin rác chứ tuyệt đối không được gán nhãn nhầm tin nhắn thật.

### Câu 5: Nếu mô hình dự đoán mọi tin nhắn đầu vào là "Ham" thì Accuracy có cao không? Giải thích thực tế từ kết quả.
Có, Accuracy chắc chắn vẫn sẽ rất cao. 
**Thực tế chứng minh:** Tập dữ liệu SMS có 86.6% là Ham. Nếu mô hình đoán toàn bộ là Ham, Accuracy đạt đúng 86.6%. Trong quá trình huấn luyện mô hình Simple RNN ở đồ án này, do bị ảnh hưởng nặng bởi mất cân bằng nhãn và cấu trúc yếu, ở một số lượt huấn luyện không tối ưu, mô hình đã bị rơi vào điểm cực trị cục bộ này (đoán toàn bộ là nhãn 0). Accuracy lúc đó hiển thị 86.64% nhưng chỉ số Precision, Recall và F1-Score của lớp Spam đều bằng 0, chứng tỏ mô hình hoàn toàn mất khả năng phân loại.

### Câu 6: Tokenizer trong BERT hoạt động như thế nào? Vì sao BERT lại dùng subword tokenizer?
* **Cách hoạt động:** Tokenizer của BERT sử dụng thuật toán **WordPiece**. Khi gặp một từ, nó sẽ tra cứu trong từ điển WordPiece. Nếu từ đó tồn tại, nó sẽ chuyển thành một token ID duy nhất. Nếu từ đó là từ lạ hoặc biến thể ngữ pháp phức tạp, tokenizer sẽ chẻ từ đó thành các đơn vị subword nhỏ hơn (tiền tố và hậu tố). Ví dụ, từ "playing" có thể được chẻ thành token "play" và "##ing".
* **Lý do dùng Subword Tokenizer:**
  1. **Giảm kích thước từ điển:** BERT không cần lưu trữ hàng triệu biến thể ngữ pháp của các từ (như plays, playing, played, player...), nó chỉ cần lưu trữ các từ gốc và hậu tố cơ bản giúp giảm bộ nhớ từ điển cực lớn.
  2. **Giải quyết triệt để lỗi OOV (Out of Vocabulary):** Khi gặp các từ mới, tên riêng, tiếng lóng hay từ viết sai chính tả, thay vì gán bằng token `<unk>` (làm mất hoàn toàn ý nghĩa ngữ cảnh như RNN/LSTM), BERT sẽ băm nhỏ từ đó để cố gắng trích xuất và giữ lại một phần ý nghĩa ngữ nghĩa của các subword.

### Câu 7: So sánh sự khác nhau giữa Feature Extraction và Fine-tuning toàn bộ model.
* **Feature Extraction (Trích xuất đặc trưng):**
  * **Cơ chế:** Đóng băng (freeze) toàn bộ trọng số của mô hình pre-trained gốc (BERT). BERT lúc này đóng vai trò như một bộ trích xuất đặc trưng tĩnh, chuyển đổi văn bản đầu vào thành các vector nhúng (embedding vectors) chất lượng cao. Chúng ta chỉ thiết lập và huấn luyện một lớp Classifier mỏng (tuyến tính) ở cuối để học phân loại từ các vector nhúng đó.
  * **Đặc điểm:** Tốc độ huấn luyện cực nhanh, tốn ít tài nguyên tính toán (RAM/GPU).
* **Fine-tuning toàn bộ (Tinh chỉnh toàn bộ):**
  * **Cơ chế:** Mở khóa (unfreeze) toàn bộ các lớp của BERT. Trong quá trình huấn luyện, trọng số của tất cả các lớp attention bên trong BERT đều được cập nhật nhẹ nhàng bằng một tốc độ học (learning rate) rất nhỏ để tối ưu hóa trực tiếp cho tác vụ nhận diện Spam.
  * **Đặc điểm:** Cho độ chính xác tối ưu cao nhất (như kết quả đạt 99.19% của BERT trong đồ án này), nhưng tốn nhiều thời gian huấn luyện và ngốn cực kỳ nhiều tài nguyên GPU.

### Câu 8: Vì sao BERT vẫn hoạt động tốt hơn RNN/LSTM mặc dù tin nhắn ngắn?
BERT vượt trội hơn RNN/LSTM nhờ vào hai yếu tố cốt lõi:
1. **Tri thức ngôn ngữ được học sẵn (Pre-training):** RNN và LSTM khởi đầu từ một tờ giấy trắng (các vector nhúng được khởi tạo ngẫu nhiên). Chúng chỉ có vỏn vẹn khoảng 4,000 tin nhắn ngắn để tự học từ vựng, ngữ pháp tiếng Anh. Trái lại, BERT đã được huấn luyện qua hàng triệu cuốn sách và toàn bộ trang Wikipedia tiếng Anh, tích lũy sẵn vốn hiểu biết sâu sắc về ngữ pháp, sắc thái, đồng nghĩa, trái nghĩa.
2. **Cơ chế Self-Attention hai chiều:** RNN/LSTM xử lý thông tin tuần tự, dễ bị trôi thông tin. Cơ chế Attention của BERT cho phép nó liên kết trực tiếp tất cả các từ trong câu lại với nhau tại cùng một thời điểm, hiểu được mối tương quan ngữ nghĩa đa chiều trong câu một cách toàn diện và chính xác hơn nhiều.

### Câu 9: Tìm 3 trường hợp mô hình có thể dự đoán sai và giải thích nguyên nhân.
* **Trường hợp 1 (False Positive - Nhận nhầm Ham thành Spam):**
  * *Ví dụ:* *"Hey, did you get the free tickets for the concert? Text me back!"*
  * *Nguyên nhân:* Câu chứa các từ khóa đặc trưng của Spam như "free", "tickets", "Text me". Mặc dù đây chỉ là một tin nhắn hỏi thăm bình thường của bạn bè, nhưng mô hình tuần tự đơn giản sẽ cộng dồn trọng số các từ khóa nhạy cảm này và dễ dàng kết luận oan đây là Spam.
* **Trường hợp 2 (False Negative - Bỏ lọt Spam tinh vi):**
  * *Ví dụ:* *"Hi, I am locked out of my house. Can you urgently transfer $50 to this account?"*
  * *Nguyên nhân:* Đây là hình thức lừa đảo thao túng tâm lý (Social Engineering). Tin nhắn hoàn toàn sử dụng cấu trúc giao tiếp bình thường của đời sống thường ngày, không chứa các từ khóa trúng thưởng hay đường link lạ. Do đó, các mô hình học máy dựa nhiều vào keywords sẽ bị đánh lừa hoàn toàn.
* **Trường hợp 3 (False Negative - Tin nhắn quá ngắn):**
  * *Ví dụ:* *"Congratulations! You won a free ticket."*
  * *Nguyên nhân:* Câu này cực kỳ ngắn. Thông thường trong tập dữ liệu huấn luyện, tin nhắn spam sẽ đi kèm các lời kêu gọi hành động cụ thể để dẫn dụ nạn nhân (như "Call 1900...", "Click link...", "Reply to claim..."). Do câu mẫu này bị cắt cụt và thiếu các thành phần lùa gà cốt lõi, mô hình (đặc biệt là LSTM/BERT) sẽ không đủ độ tin cậy xác suất để vượt qua ngưỡng kích hoạt nhãn Spam, dẫn đến dự đoán sai là Ham.

---

## 10. KẾT LUẬN & HƯỚNG PHÁT TRIỂN
* **Kết luận:** Đồ án đã thực hiện thành công bài toán nhận diện tin nhắn rác với 3 mô hình học sâu. Kết quả thực nghiệm khẳng định **BERT Fine-tuning** đạt hiệu năng xuất sắc nhất (99.19% accuracy), tiếp theo là **LSTM** (97.22%) và thấp nhất là **Simple RNN** (93.18%). Nghiên cứu cũng chỉ rõ hiện tượng Overfitting trên các mạng hồi quy khi huấn luyện quá nhiều vòng và cách khắc phục bằng Checkpoint lưu Validation Loss tối ưu.
* **Hướng phát triển:** 
  1. Thử nghiệm trên các tập dữ liệu SMS tiếng Việt (thường chứa nhiều teencode, viết tắt và biến thể tinh vi).
  2. Áp dụng các kỹ thuật giải quyết mất cân bằng dữ liệu như **Class Weights** (gán trọng số cho lớp thiểu số) hoặc các kỹ thuật sinh dữ liệu để cải thiện sâu hơn chỉ số Recall cho các mô hình nhỏ gọn như LSTM, giúp triển khai thực tế trên các thiết bị di động có cấu hình phần cứng hạn chế.
