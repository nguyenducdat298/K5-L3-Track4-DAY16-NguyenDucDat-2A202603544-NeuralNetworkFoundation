# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** `2A202603544`   **Seed (in từ set_student):** `78285071` (`phiên 351b05ab`)

## 0. Kết quả
Accuracy val của bản nộp **93.13%** (macro-F1 **90.46%**, `STOP` precision `1.00` / recall `1.00`) · Số lần chạy trong `runs.csv`: **36** (tất cả đều có dự đoán trước và chỉ đổi 1 tham số so với lượt tham chiếu).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Loss bước 0:** `3.76` (khớp chính xác với $\ln 43 = 3.76$) → **loại trừ** lỗi ở hàm loss, nhãn lớp hay bước forward khởi tạo.
- **Overfit 16 ảnh (`overfit_one_batch`):** Với `CONFIG_A`, sau 200 bước loss chỉ giảm từ `3.7623` → `1.9895` (không học thuộc được). Khi chỉ bật `normalize=True`, loss giảm nhanh từ `3.7787` → `0.1639` (bước 50) → `0.0160` (bước 199) → **loại trừ** lỗi trong vòng lặp huấn luyện/backprop và xác nhận nguyên nhân nằm ở thang đo đầu vào.
- **Thống kê đặc trưng (`feature_stats`):** HOG (1764 cột) có mean `0.019…0.318`, std `0.047…0.205`; màu (48 cột) có mean `0.267…0.390`, std `0.186…0.275`. Đầu vào không âm, lệch xa 0 và không đồng nhất thang đo.
- **So sánh B vs A:** Chỉ bật `normalize=True` (tính mean/std trên tập train để tránh data leakage), val nhảy từ **44.60%** (A, *underfit*) lên **88.97%** (B, *ổn*), train từ 52.77% lên 97.70%.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| A | Khởi điểm | — | 45.0 | 44.60 | underfit | Đặc trưng chưa chuẩn hoá, SGD không momentum học chậm trong 10 epoch |
| B | A | `normalize=True` | 88.0 | 88.97 | ổn | Đầu vào căn giữa 0 và cùng thang đo, SGD hội tụ nhanh hơn hẳn |
| C | B | `momentum=0.9` | 90.5 | 90.57 | ổn | Momentum làm mượt hướng cập nhật và tăng tốc độ học hiệu dụng |
| D-1 | C | `lr=1e-4` | 53.0 | 52.17 | underfit | Learning rate quá nhỏ, 10 epoch không đủ hội tụ |
| D-2 | C | `lr=1e-3` | 88.5 | 88.60 | ổn | Hội tụ chậm hơn `lr=0.01` trong 10 epoch |
| D-3 | C | `lr=0.1` | 85.0 | 84.39 | overfit | Bước nhảy lớn, dao động và giảm khả năng tổng quát hoá |
| D-4 | C | `lr=0.5` | 2.3 | 2.33 | phân kỳ / gradient nổ | `lr` quá lớn với momentum=0.9 làm loss tăng vọt thành NaN |
| E-1 | C | `optimizer="adam"` | 87.0 | 86.72 | overfit | `lr=0.01` quá lớn cho Adam, cập nhật dao động |
| E-2 | C | `optimizer="adamw"` | 87.0 | 86.72 | overfit | Tương tự Adam khi `weight_decay=0` ở `lr=0.01` |
| E-3 | C | `optimizer="rmsprop"` | 85.0 | 85.04 | overfit / gradient nổ | `lr=0.01` quá lớn cho RMSProp |
| E-lr1 | E-2 (adamw) | `lr=1e-3` | 91.2 | 91.29 | ổn | `lr=1e-3` phù hợp với AdamW, hội tụ mịn và tổng quát tốt |
| E-lr2 | E-2 (adamw) | `lr=3e-4` | 90.8 | 90.83 | ổn | Hội tụ êm nhưng hơi chậm trong 10 epoch |
| F-1 | C | `batch_size=16` | 90.8 | 90.90 | ổn | Nhiều bước cập nhật hơn và nhiễu mini-batch giúp tổng quát nhẹ |
| F-2 | C | `batch_size=1024` | 89.5 | 89.61 | ổn | Ít bước cập nhật mỗi epoch nên học chậm hơn ở `lr=0.01` |
| F-lr1 | F-2 (bs=1024) | `lr=0.05` | 90.5 | 90.52 | ổn | Tăng `lr` bù lại số bước ít của batch lớn |
| F-lr2 | F-2 (bs=1024) | `lr=0.1` | 90.8 | 90.85 | ổn | Gần linear scaling cho batch 1024, phục hồi accuracy |
| G-1 | C | `hidden=(64,)` | 90.7 | 90.83 | ổn | Mạng nhỏ ít overfit, đủ cho đặc trưng HOG+màu |
| G-2 | C | `hidden=(512, 256)` | 91.4 | 91.40 | ổn | Tăng dung lượng biểu diễn giúp phân tách các lớp khó tốt hơn |
| G-3 | C | `hidden=(1024, 512, 256)` | 90.2 | 90.18 | ổn | Quá nhiều tham số với 10 epoch, bắt đầu kém tổng quát |
| H-1 | G-2 | `epochs=30` | 91.5 | 91.52 | ổn | Hội tụ sâu hơn trên kiến trúc `(512, 256)` |
| H-2 | G-2 | `epochs=50` | 91.4 | 91.47 | overfit | `val_loss` tăng lại ở các epoch cuối |
| M-1 | C | `hidden=(256,)*6` (`relu`) | 80.5 | 80.36 | overfit | Mạng 6 lớp ReLU giữ gradient ổn (`ratio=1.25`) nhưng overfit |
| M-2 | M-1 | `activation="tanh"` | 87.0 | 87.18 | overfit | `tanh'(0)=1` tâm 0 nên học được ở 6 lớp nhưng vẫn overfit |
| M-3 | M-1 | `activation="sigmoid"` | 5.4 | 5.43 | không học được / gradient biến mất | Đạo hàm sigmoid $\le 0.25$ nhân qua 6 lớp làm `grad_ratio=6.03e-05` |
| I | H-1 | `dropout=0.4` | 92.2 | 92.33 | ổn | Dropout giảm đồng thích nghi, thu hẹp khoảng cách tổng quát hoá |
| J | I | `weight_decay=5e-4` | 92.3 | 92.35 | ổn | Phạt trọng số lớn giúp cải thiện nhẹ |
| K | J | `scheduler="cosine"` | 92.2 | 92.20 | ổn | Hạ `lr` mượt nhưng với SGD đã hội tụ không tăng thêm |
| L | K | `input_noise=0.1` | 92.1 | 92.04 | ổn | Nhiễu nhẹ làm giảm nhẹ accuracy trên chuỗi SGD |
| X1 | E-lr1 | `hidden=(512, 256)` | 89.0 | 88.45 | ổn | Mạng lớn với AdamW cần nhiều epoch hơn 10 để hội tụ |
| X2 | X1 | `epochs=30` | 90.5 | 90.47 | ổn | Tăng epoch giúp hội tụ tốt hơn |
| X3 | X2 | `dropout=0.4` | 91.3 | 91.27 | ổn | Chống overfit rõ rệt trên mạng `(512, 256)` |
| X4 | X3 | `weight_decay=1e-3` | 91.0 | 90.78 | ổn | Decoupled weight decay hơi mạnh khi `lr` chưa giảm |
| X5 | X4 | `scheduler="cosine"` | 92.5 | 92.56 | ổn | Cosine annealing giúp AdamW hội tụ mịn ở cuối (+1.78 điểm) |
| X6 | X5 | `label_smoothing=0.05` | 92.9 | 93.00 | ổn | Giảm tự tin quá mức, tăng khả năng tổng quát (+0.44 điểm) |
| X7 | X6 | `input_noise=0.1` | 93.1 | 93.13 | ổn | Tăng độ bền vững trước nhiễu đặc trưng (+0.13 điểm) |
| final | X7 | Chạy lại (`seed_offset=0`) | 93.1 | 93.13 | ổn | Tái lập chính xác cấu hình tốt nhất X7 |

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit (`A`):** Đường `train_loss` và `val_loss` đi sát nhau và đều còn dốc xuống ở epoch 10 (`train 52.8%`, `val 44.6%`); nguyên nhân do đầu vào chưa chuẩn hoá và SGD chưa có momentum; sửa bằng bật `normalize=True` (B) và `momentum=0.9` (C).
2. **Overfit (`H` 50 epochs):** `train_acc` chạm `100%` trong khi `val_loss` bắt đầu tăng trở lại ở nửa sau quá trình huấn luyện (`diagnose` báo *overfit*); nguyên nhân do mạng `(512, 256)` chạy 50 epoch ghi nhớ nhiễu tập train; sửa bằng `dropout=0.4`, `weight_decay`, và `cosine` scheduler.
3. **Phân kỳ / Gradient nổ (`D` với `lr=0.5`) [kèm đối chiếu Gradient biến mất `M` sigmoid]:** Loss từng bước tăng theo cấp số nhân rồi thành NaN ngay epoch đầu (`val 2.33%`), đường gradient vọt qua ngưỡng nổ `100`; nguyên nhân `lr=0.5` kết hợp momentum=0.9 vượt quá giới hạn ổn định; sửa bằng giảm `lr` 10–50 lần hoặc dùng AdamW + cosine scheduler.

## 3. Cấu hình cuối
- **Cấu hình `final` (`X7`):** `hidden=(512, 256)`, `activation="relu"`, `optimizer="adamw"`, `lr=1e-3`, `weight_decay=1e-3`, `batch_size=128`, `epochs=30`, `dropout=0.4`, `normalize=True`, `scheduler="cosine"`, `input_noise=0.1`, `label_smoothing=0.05`.
- **Lý do chọn:** Kết hợp sức biểu diễn 2 lớp ẩn `(512, 256)` với AdamW + `cosine` scheduler để hội tụ mịn, cùng bộ ba điều chuẩn `dropout=0.4`, `label_smoothing=0.05` và `input_noise=0.1` giúp giảm tự tin quá mức trên các biển giống nhau.
- **3 lần chạy tốt nhất:** `X7` / `final` (**93.13%**), `X6` (**93.00%**), `X5` (**92.56%**).
- **3 lần chạy tệ nhất:** `D (lr=0.5)` (**2.33%**, phân kỳ), `M (sigmoid 6 lớp)` (**5.43%**, gradient biến mất), `A` (**44.60%**, underfit).

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Chạy thử 3 seed (`seed_offset` 0, 1, 2) cho cấu hình gần giống `X6` dao động trong khoảng `93.00% → 93.13%` (chênh ~0.13 điểm), nên mức cải thiện nhỏ `+0.13%` giữa `X6` và `X7` có thể chứa một phần nhiễu seed.
- **Giới hạn của `val` và mất cân bằng lớp:** Tập `val` chỉ có 3870 ảnh chia theo khối 30 ảnh; dù accuracy tổng đạt 93.13%, `macro-F1` là **90.46%** và một số lớp hiếm như `Roundabout mandatory` (lớp 40, recall `0.03`) hay `Go straight or left` (lớp 37, recall `0.30`) vẫn yếu vì HOG + màu trên ảnh 32×32 khó phân biệt hướng mũi tên nhỏ.
- **Điều chưa thử:** Chưa thử kiến trúc rộng hơn có `BatchNorm` hoặc `Residual` (ngoài phạm vi `labkit`), cũng như chưa tối ưu ngưỡng cho từng lớp hiếm.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
Tôi sẽ thử tinh chỉnh quanh vùng tốt của chuỗi AdamW: (1) thử `hidden=(768, 384)` kết hợp `dropout=0.45` (dự đoán val ~**93.2–93.5%**), (2) thử `scheduler="onecycle"` với `max_lr=1.5e-3` trong 35–40 epoch (dự đoán val ~**93.3%**), và (3) kiểm tra độ ổn định của `X7` trên 5 seed khác nhau để chắc chắn không chọn nhầm cấu hình nhờ may mắn seed.
