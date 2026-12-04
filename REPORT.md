# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO). Các vòng dùng cùng cấu hình với 50 epoch, kích thước ảnh 640 và `freeze=23`.
- **Bộ test** gồm 30 ảnh với 92 box, trong đó có 75 `car`, 6 `truck` và 11 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `tools/al.py init --seed 42` để chọn 20 ảnh từ tập pool. Tôi chọn cách này để tập huấn luyện ban đầu có ảnh từ nhiều đoạn ghi và để các ảnh trong cùng một đoạn cách nhau ít nhất 3 giây. Tôi ghi lại seed 42 để có thể tái tạo danh sách.
- **Quy ước tôi tự thêm khi gán nhãn** N/A. Tôi áp dụng cùng hướng dẫn trong `docs/GUIDELINE.md` cho bộ test và các vòng huấn luyện.

## 2. Kết quả từng phase

AP50 đo chất lượng phát hiện theo lớp ở ngưỡng IoU 0,50. mAP50 là trung bình AP50 của ba lớp. Các vòng dùng cùng bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.651 | 0.765 | 0.815 | 0.789 | 0.895 | 0.318 | 0.739 |
| round0 | 20 | 0.701 | 0.854 | 0.761 | 0.805 | 0.914 | 0.492 | 0.697 |
| round1 | 35 | 0.760 | 0.870 | 0.870 | 0.870 | 0.959 | 0.535 | 0.785 |
| round2 | 50 | 0.732 | 0.818 | 0.880 | 0.848 | 0.960 | 0.534 | 0.702 |
| round3 | 65 | 0.778 | 0.854 | 0.891 | 0.872 | 0.941 | 0.667 | 0.727 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và giả thuyết |
|---|---:|---|---|
| round1 | 15/15 | 37 / 18 / 3 / 9 / 9 | `d19_075.jpg` có điểm bất định 0,9318. Pickup trắng cắt mép ảnh, các xe chồng nhau và rơ-moóc lưới che khuất vùng giữa đường. |
| round2 | 15/15 | 31 / 6 / 1 / 7 / 4 | `d19_157.jpg` có điểm bất định 0,6666. Nhìn từ sau, rơ-moóc lưới có khung đứng và bánh xe nên model có thể nhầm thành `car`. |
| round3 | 15/15 | 9 / 7 / 0 / 2 / 5 | `d19_265.jpg` có xe bên phải bị bụi cây che gần hết. Phần nóc và kính còn lộ khiến việc phân lớp và đặt cạnh box khó hơn. |

## 4. Phân tích

- **So với baseline COCO**, mAP50 tăng từ 0,651 lên 0,778 ở round3. AP50 `car` tăng từ 0,895 lên 0,941, `truck` tăng từ 0,318 lên 0,667, còn `pedestrian` giảm từ 0,739 xuống 0,727. mAP50 giảm ở round2 từ 0,760 xuống 0,732, chủ yếu do AP50 `pedestrian` giảm từ 0,785 xuống 0,702.
- **`truck` cải thiện nhiều nhất** và vẫn có AP50 thấp nhất ở round3. Bộ test chỉ có 6 box `truck`, và lỗi nhầm với pickup có thể ảnh hưởng lớn đến điểm lớp này. Ở ngưỡng tin cậy 0,25, `pedestrian` có recall thấp nhất, với 5 trên 11 người được phát hiện.
- **Bỏ sót ở `d19_042.jpg`.** Round3 bỏ sót người trên vỉa hè phải ở ngưỡng tin cậy 0,25. Người đứng trong bóng râm và box nhãn chỉ rộng 12 px trên ảnh gốc, nên độ tương phản thấp có thể góp phần gây lỗi.
- **Nhận nhầm ở `d19_037.jpg`.** Round3 dự đoán pickup trắng là `truck` với độ tin cậy 0,836. Theo GUIDE, pickup thùng thấp thuộc `car`. Góc nhìn ngang và giá cao phía trên thùng có thể khiến model nhầm với xe chuyên dụng.
- **Ảnh model chọn so với vòng 0.** Vòng 0 lấy ảnh trải qua các đoạn ghi theo seed. Các vòng sau ưu tiên dự đoán bất định, đưa vào nhiều ca cần rà kỹ như rơ-moóc, xe bị cắt mép hoặc bị che và ảnh có ít box gợi ý. Kết quả đo thay đổi qua các vòng, nhưng bài này chưa có đối chứng lấy mẫu ngẫu nhiên với cùng số ảnh để định lượng lợi ích riêng của active learning.

## 5. Giới hạn

- Bộ test gồm 30 ảnh từ ba đoạn ghi, nên kết quả phản ánh các cảnh trong tập này. Các ảnh cùng đoạn có bối cảnh tương tự, và số box `truck` và `pedestrian` ít hơn nhiều so với `car`. Một vài dự đoán sai có thể làm chỉ số từng lớp dao động mạnh.
- Tôi dừng ở round3 sau khi hoàn thành vòng cuối của pipeline với 65 ảnh train. Nếu có thêm hai giờ, tôi sẽ rà các ca model nhầm pickup với xe tải và bổ sung ảnh huấn luyện có người nhỏ hoặc bị che từ pool. Tôi sẽ giữ nguyên bộ test khi so sánh.
