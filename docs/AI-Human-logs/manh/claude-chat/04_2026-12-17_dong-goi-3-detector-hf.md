# Đóng gói ba detector v6, M2, T2b lên Hugging Face

- **Thời gian:** 2026-12-17 19:07 → 2026-12-17 19:17 (+07:00)
- **Phiên Claude Code:** `bc939f12`
- **Số tin nhắn của Mạnh:** 2
- Trích nguyên văn; đã lược lệnh, kết quả công cụ và ảnh đính kèm.

---

## Mạnh · 2026-12-17 19:07

tôi có đề ra phương án 3 model vision 
YOLO 1 là dành cho sim, 1 yolo là trade off và 1 yolo là dành cho real. tìm lại xem

## Claude · 2026-12-17 19:07

Chưa thấy trong docs. Tìm trong lịch sử hội thoại:

The 1940b134 session (Dec 14) is the source. Look for the 3-model discussion there.

Tìm thấy rồi. Ngày 16/12 bạn chốt: "lấy model trade off tốt nhất và 1 model sim, 1 model real". Ba model là:

| Vai trò | Tên | Kiến trúc | Cách tạo | Kết quả chính (mAP50 lớp 0/1) |
| :-- | :-- | :-- | :-- | :-- |
| **Sim** | **v6** | YOLO26n, 17 lớp | Bắt đầu từ COCO, train trên 3.715 ảnh Godot | Sim 93,9 · Real 5,8 |
| **Trade-off** | **M2** | YOLO26n, 17 lớp | Bắt đầu từ N1 (tức v6 đã fine-tune sang ảnh thật). Train tiếp trên 744 ảnh thật cũ và 2.324 ảnh bushle v4 sạch, trộn thêm ảnh Sim theo tỉ lệ 1:1 để không quên Sim, không khóa lớp nào, 30 epoch | Sim 94,3 · Real 88,7 · bushle 74,2 · lưới ảnh nhóm 91,8% |
| **Real** | **T2b** | YOLO26s, 2 lớp | Bắt đầu từ COCO, chỉ train trên ảnh thật (744 ảnh cũ và 2.324 ảnh bushle), khóa 10 lớp, 40 epoch | Real 93,4 · bushle 82,7 · lưới 98,1% · 6 m 95,4% |

Hướng dùng đã ghi trong `docs/VISION_REAL_FIRST_PLAN.md`:
- Godot và RL dùng v6 hoặc M2, vì M2 vẫn giỏi cả hai miền nên RL học được trên đó.
- Robot thật dùng dòng T, với T2b là lựa chọn chính. Nếu chỉ có CPU thì dùng T5n.

Cả ba model ra cùng mã lớp: 0 là patient, 1 là doctor. Policy RL V2 và V3 chỉ đọc hai lớp này, còn vật cản lấy từ camera độ sâu. Vì vậy T2b chỉ có 2 lớp vẫn cắm vào robot được mà không phải train lại policy.

Phương án này đã có trong báo cáo chính, ở `latex/chapters/05_vision.tex`:
- Bảng `tab:three-models` ở khoảng dòng 214–228.
- Sơ đồ quy trình `fig:three-models-flow` ở khoảng dòng 332.

Phần tóm tắt, tổng quan (chương 1), digital twin (chương 3) và kết luận (chương 8) cũng có nhắc tới.

## Mạnh · 2026-12-17 19:14

đóng 3 model đó và kết quả đánh giá đầy đủ của nó lại, đưa lên HF sau: https://huggingface.co/ManhQuangAI/Robot-tics

## Claude · 2026-12-17 19:14

Đang tìm file weight và kết quả đánh giá của v6, M2, T2b để đóng gói.

Đang kiểm giấy phép của bộ bushle trước khi đóng gói.

Giấy phép bushle v4 chỉ cho dùng nghiên cứu, phi thương mại. M2 và T2b đều train trên bộ này, nên model card sẽ ghi rõ điều đó. Giờ tôi gom file.

Đang dựng gói trong scratchpad. File ảnh dữ liệu (train_batch, val_batch, labels.jpg) không đưa vào, chỉ lấy weight, cấu hình, log, biểu đồ và JSON kết quả.

Đang viết `summary.json` và model card.

Gói đã sẵn sàng: 46 file, 36 MB. Đang tải lên `models/vision_three_detectors/` trong repo HF.

Ba model và toàn bộ kết quả đánh giá đã lên Hugging Face. Repo đang để công khai: https://huggingface.co/ManhQuangAI/Robot-tics/tree/main/models/vision_three_detectors

Thư mục có 47 file, khoảng 36 MB:

| Thư mục | Nội dung |
| :-- | :-- |
| `sim_v6/sim_v6.pt` | Model Sim, giống hệt file v6 đã có sẵn trong repo |
| `tradeoff_M2/M2.pt` + `train/` | Model trade-off, kèm args, results.csv, đường PR/F1, confusion matrix, log |
| `real_T2b/T2b.pt` + `train/` | Model Real, kèm các file train tương tự |
| `eval/` | `summary.json` gộp kết quả ba model, cùng các JSON gốc |
| `scripts/` | Script train, chọn model, chấm điểm và soát dữ liệu bushle |
| `README.md` | Model card: bảng so sánh, cách tạo, cách dùng, giới hạn |

Các JSON gốc trong `eval/` gồm kết quả test Real và Sim theo từng bộ con, test bushle, lưới ảnh nhóm chụp, lưới nhân vật Godot và kết quả trên tập val.

Kết quả chính (mAP50 của hai lớp patient và doctor):

| | v6 Sim | M2 Trade-off | T2b Real |
| :-- | --: | --: | --: |
| Test Real (139 ảnh) | 5,8 | 88,7 | **93,4** |
| Test Sim (884 ảnh) | 93,9 | **94,3** | 52,0 |
| Test bushle (663 ảnh) | 19,8 | 74,2 | **82,7** |
| Bắt được người trên ảnh nhóm, 1–6 m | 66,2% | 91,8% | **98,1%** |

Cần lưu ý ba điều:
- **Giấy phép:** M2 và T2b có train trên bushle v4. Bộ này chỉ cho dùng nghiên cứu, phi thương mại, nên tôi đã ghi điều đó vào model card.
- **Những thứ không đưa lên:** ảnh dữ liệu (train_batch, val_batch, labels.jpg) và ảnh nhóm tự chụp. Đường dẫn máy cá nhân trong log và args đã được xoá.
- **Tên thành viên:** các JSON đánh giá trên ảnh nhóm có tên từng người, như Huy, Lac, Nhat. Nếu không muốn công khai, tôi có thể đổi thành mã ẩn danh.
