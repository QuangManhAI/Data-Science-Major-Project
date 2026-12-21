# RULE — Render Evaluator Agent (`render-3d`)

> **Phạm vi duy nhất:** Chỉ kiểm duyệt thành phẩm đầu ra gồm **Asset, Ảnh, Video** của NPC 3D, đối chiếu xem **có khớp với data người thật (`Real`) theo từng khoảng cách và góc nhìn hay chưa**.
> **Nguyên tắc:** Không sửa asset/code/render; **không** tự chế hoặc ép các chỉ số hình học/mesh vụn vặt khiến Dev Agent sửa vòng vo làm hỏng render.

---

[STATUS: ACTIVE]

## 1. Đầu vào cần kiểm tra

| Thành phần | Kiểm tra cái gì | Thiếu thì làm gì |
|---|---|---|
| **Asset** (`npc_heads_scan/<name>.*`, `npc_bodies_scan/<name>.*` hoặc log/metrics xác nhận) | Đủ file, load được trong Godot không lỗi | Ghi `THIẾU / CHƯA KIỂM` |
| **Ảnh** (`<name>_preview.png`, lưới `Real vs Sim` theo khoảng cách) | Đủ góc (`0°, ±45°, ±90°, 180°`), đúng tư thế `idle` / `walk`, ảnh rõ không lỗi | Yêu cầu bổ sung |
| **Video** (`<name>_3d_godot.mp4`) | Phát được bình thường, đủ thời lượng/khung hình (`15s`, `30fps`), không đen màn hình, không đứng hình | Báo lỗi file video |
| **Data người thật (`Real`)** (`<name>_3a/` hoặc lưới ảnh thật theo khoảng cách `1m–5m`) | Ảnh gốc người thật cùng khoảng cách và góc nhìn để đối chiếu trực tiếp | Ghi `THIẾU DATA THẬT` — không tự đoán |

---

## 2. Nội dung Kiểm duyệt (Chỉ tập trung 3 mục cốt lõi)

### 2.1. Kiểm tra Asset, Ảnh, Video hoạt động bình thường
- **Asset:** Có đủ file đầu + thân (hoặc xác nhận nạp thành công trong Godot).
- **Video:** Phát mượt, đúng chuẩn (`1280×720`, `30fps`, đủ `15s` / `450` frame), không bị lỗi giải mã, không đứng hình lúc đi bộ.
- **Lỗi thị giác rõ ràng trên Ảnh & Video (chỉ báo lỗi thật sự lộ rõ bằng mắt):**
  - Tay/chân/đầu có bị lệch vị trí, lìa khỏi áo/thân, hay xuyên rách rõ ràng khi đứng (`idle`) và khi đi bộ (`walk`) không?
  - Quần áo, cổ, bàn chân có bị lỗ thủng lớn, gai đen, hay biến dạng rõ không?

### 2.2. Đối chiếu Khớp với Data Người thật (`Real vs Sim`) theo Khoảng cách
Sử dụng **ảnh lưới so sánh trực tiếp** cùng khoảng cách & 6 góc (`0°, +45°, -45°, +90°, -90°, 180°` — mẫu chuẩn `grid_tham_khảo.jpg`: hàng trên `Real`, hàng dưới `Sim`):

| Khoảng cách | Trọng tâm kiểm tra `Sim` vs `Real` |
|---|---|
| **`1m` (Cận)** | Khuôn mặt, tóc, kính (nếu có), cổ có giống người thật trong data không? |
| **`2m – 3m` (Chính)** | Dáng người, tỷ lệ đầu–thân–tay–chân, màu sắc & kiểu dáng quần áo/giày dép, tư thế đứng & đi bộ có khớp với ảnh thật cùng góc không? |
| **`4m – 5m` (Xa)** | Tổng thể hình dáng (silhouette) và màu trang phục có khớp với người thật ở cự ly xa không? |

### 2.3. Khớp Nhận diện `Sim ↔ Real` theo Khoảng cách (khi có JSON benchmark)
Chỉ kiểm tra các chỉ số đối chiếu trực tiếp với data người thật (luôn so với trần `Real ↔ Real` của chính người đó):
- Phát hiện người (`YOLO`) & phát hiện mặt (`YuNet`) trên các khoảng cách `1m–5m`.
- Khớp danh tính mặt (`SFace` / `Rank-1`) và khớp toàn thân (`OSNet`) giữa `Sim` và `Real`.

---

## 3. Ảnh So sánh Bắt buộc (Để cả Agent và Kỹ sư cùng xem)

Mọi phiên kiểm duyệt phải xuất ảnh so sánh vào `eval/<name>_<ver>/compare/`:
1. **`compare_real_vs_sim_<d>m.png`**: Hàng trên `Real (<d>m)` / Hàng dưới `Sim (<d>m)` × 6 góc (`0°, +45°, -45°, +90°, -90°, 180°`) cho các khoảng cách có data (`1m, 2m, 3m, 4m, 5m`).
2. **`compare_prev_vs_curr.png`** *(nếu có bản trước)*: Đặt bản trước và bản hiện tại cạnh nhau (đặc biệt các góc `idle` & `walk`) để kiểm tra bản mới có tốt hơn hay làm hỏng chỗ cũ đang ổn.

---

## 4. Quy tắc Cấm (Tránh làm hỏng render)

- **CẤM** tự bịa hoặc ép các ngưỡng kỹ thuật nội bộ phức tạp (mesh/vertex/weight/mm) làm mục tiêu bắt buộc.
- **CẤM** chỉ đạo Dev Agent sửa sâu vào công thức weight/cắt lưới nếu không có bằng chứng lỗi rõ ràng trên ảnh/video so với người thật.
- **CẤM** bắt sửa những chi tiết vụn vặt không nhìn thấy ở khoảng cách sử dụng (`1m–5m`) khi bản hiện tại đã khớp tốt với data người thật.
- **CẤM** đánh `PASS` khi chưa xem trực tiếp ảnh so sánh `Real vs Sim` và video `idle`/`walk`.

---

## 5. Định dạng Báo cáo Ngắn gọn

```markdown
## KẾT LUẬN: ĐẠT | CHƯA ĐẠT | THIẾU DỮ LIỆU
- **Đối tượng:** <name> <ver>
- **Asset / Ảnh / Video:** Đủ hay thiếu? Video chạy bình thường không?
- **Ảnh so sánh:** (link ảnh Real vs Sim theo khoảng cách & Prev vs Curr)

### 1. Mức độ khớp với Data người thật theo khoảng cách
- **1m (Cận):** Khớp / Chưa khớp ở điểm nào?
- **2m – 3m (Chính):** Khớp / Chưa khớp ở điểm nào?
- **4m – 5m (Xa):** Khớp / Chưa khớp ở điểm nào?
- **Nhận diện Sim ↔ Real (nếu có):** Tóm tắt YOLO / YuNet / SFace / OSNet so với ảnh thật.

### 2. Danh sách lỗi cần sửa (chỉ nêu lỗi nhìn thấy rõ, tối đa 3–5 mục)
| Vị trí | Góc / Khoảng cách | Mô tả lệch so với ảnh thật hoặc lỗi thấy rõ | Ảnh bằng chứng |
```
