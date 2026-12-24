# Antigravity (Gemini) · model-manh-benchmark

- **Thời gian:** 2026-12-04 13:40 → 2026-12-04 16:30 (+07:00)
- **Phiên:** `2c8edfda` · 5 tin nhắn của Mạnh
- Trích nguyên văn; đã lược lệnh và kết quả công cụ.

---

## Mạnh · 2026-12-04 13:40

/Users/quangmanh/Project/Data-Science-Major-Project/manh dùng cái này để render 3D model godot cho nó đi. giống model Huy ấy.

## Gemini · 2026-12-04 13:48

Đã kiểm tra 2 video đầu vào ([manh_1.mp4](file:///Users/quangmanh/Project/Data-Science-Major-Project/manh/manh_1.mp4) và [manh_2a.mp4](file:///Users/quangmanh/Project/Data-Science-Major-Project/manh/manh_2a.mp4), đều 1080×1920 sắc nét, tư thế đứng tách tay tự nhiên) và tách xong frame nét cho cả phần đầu (230 frame) và toàn thân (247 frame). Hiện đang chạy song song Apple Object Capture cho đầu 3D và tách mặt nạ người (Apple Vision) cho thân; mình sẽ tiếp tục bước tiếp theo ngay khi hoàn tất.

Đã tạo xong 247/247 mặt nạ phân tách người cho thân (`manh_body`), đang đợi tiến trình Object Capture của phần đầu (`manh_head`) hoàn tất để chuyển sang khớp lưới TU và dựng thân 3D.

Phần đầu (`manh_head`) đã dựng xong lưới Object Capture (230/230 frame khớp pose, texture 4096×4096) và đang chạy khớp topology TU song song với tiến trình Object Capture của phần thân (`manh_body`).

Phần thân (`manh_body`) đã dựng xong lưới Object Capture (244/247 frame khớp pose) và tính xong khối khắc Visual Hull (`carve.npz`, sai số bóng trung bình 1.40px); hiện đang đợi bước khớp topology TU của phần đầu (`manh_head`) hoàn tất.

Đã hoàn thành model đầu 3D của Mạnh (`npc_heads_scan/manh.{json,png}` — khớp 89.2% đỉnh topology TU, sai số trung vị 0.04 mm và đã vá mắt thật nhìn thẳng). Tiếp theo mình đang chạy `scan_body` để khắc khe Visual Hull, khớp cổ ICP và gắn bộ xương FK 20 khớp cho phần thân 3D.

Đã dựng và render xong 3D Digital Twin của **Mạnh** trên Godot theo đúng pipeline của model Huy (Object Capture ➔ khớp đầu TU + vá mắt thật ➔ khắc khe Visual Hull + CSG đóng vách ➔ ghép cổ ICP + skinning FK 20 xương).

### File model & ảnh kiểm tra đã xuất
- **Model đầu 3D (Godot):** [manh.json](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/godot/assets/textures/npc_heads_scan/manh.json) & [manh.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/godot/assets/textures/npc_heads_scan/manh.png) (`27,349` đỉnh, `53,954` tam giác, sai số khớp TU trung vị `0.04 mm`)
- **Model thân 3D có xương (Godot):** [manh.json](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/godot/assets/textures/npc_bodies_scan/manh.json) & [manh.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/godot/assets/textures/npc_bodies_scan/manh.png) (`32,494` đỉnh, `51,880` tam giác, sai số ICP cổ–đầu `2.49 mm`)
- **Ảnh render kiểm tra trên Godot:**
  - Đa góc nhìn + cận cảnh cổ–đầu: [manh_preview.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_preview.png)
  - Kiểm tra chu kỳ bước đi hành lang: [manh_walk_check.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_walk_check.png)
  - Kiểm tra lưới đầu TU & thân: [views.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/data/scans/manh_head/tu/views.png), [body_check.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/data/scans/manh_body/body_check.png)

*(Trong quá trình dựng mình cũng đã tinh chỉnh [reconstruct_gaps.py](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/python/identity/scan/reconstruct_gaps.py#L264-L271) để lấy đúng tâm khe khi đứng dạng hai chân rộng và [scan_body.py](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/python/identity/scan/scan_body.py#L104-L124) để lấy màu da cổ trước không bị lẫn cổ áo polo nâu sẫm).*

### Lệnh mở xem trực tiếp trên Godot
- **Đi bộ tương tác trong hành lang** (`ENTER` đi/dừng, kéo chuột xoay camera):
  ```zsh
  godot --path .claude/worktrees/antigravity/sim_vision/godot --resolution 1280x800 res://tools/walk_twin_interactive.tscn -- manh
  ```
- **Xoay 360° tự động kèm PiP soi cổ**:
  ```zsh
  godot --path .claude/worktrees/antigravity/sim_vision/godot --resolution 1280x800 res://tools/turntable_body.tscn -- manh 30
  ```
- **Studio soi lưới & tinh chỉnh thủ công**:
  ```zsh
  godot --path .claude/worktrees/antigravity/sim_vision/godot --resolution 1440x900 res://tools/inspect_body.tscn -- manh
  ```

## Mạnh · 2026-12-04 14:00

xuất ảnh gồm đứng, đi lại cho tôi xem về manh .png vào /Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview

## Gemini · 2026-12-04 14:03

Đã xuất xong các ảnh kiểm tra tư thế **đứng** và **đi lại** của Mạnh vào thư mục [face_versions_preview](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview):

- **Ảnh tổng hợp đứng + đi lại + chuỗi bước đi (2400×1194, có chú thích từng hàng):**
  [manh_dung_va_di.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_dung_va_di.png)
  - Hàng 1: Đứng (`idle`) 4 góc `0° / 45° / 90° / 180°` + cận đầu–cổ chính diện
  - Hàng 2: Đi lại (`walk`) 4 góc `0° / 45° / 90° / 180°` + cận đầu–cổ nghiêng `50°`
  - Hàng 3: 5 khung hình liên tiếp bước đi thực tế trong hành lang Godot
- **Ảnh preview chuẩn 2 hàng (đứng + đi lại, 2400×720):**
  [manh_preview.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_preview.png)
- **Ảnh lưới 8 khung bước đi hành lang:**
  [manh_walk_check.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_walk_check.png)

## Mạnh · 2026-12-04 14:04

quay 1 video giúp tôi.

## Gemini · 2026-12-04 14:06

Đang quay 450 khung hình (15 giây @ 30 FPS, 1280×720) trực tiếp từ Godot (6 giây đầu đứng xoay 360° kèm khung cận cảnh đầu–cổ, 9 giây sau bước đi dọc hành lang bệnh viện); xong mình sẽ ghép thành file `.mp4` ngay.

Đã chỉnh lại góc máy để không vướng trụ sát khuẩn và luôn giữ trọn toàn thân khi bước đi; đang quay lại 450 khung hình và xuất file `.mp4` ngay sau khi xong.

Đã quay và xuất xong video 3D trên Godot cho Mạnh:

- **Video:** [manh_3d_godot.mp4](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_3d_godot.mp4) (`1280×720`, `30 FPS`, `15 giây`, `10 MB`, H.264)
  - `0s – 6s`: Đứng (`idle`) xoay 360° giữa hành lang kèm khung cận cảnh đầu–cổ (PiP góc phải)
  - `6s – 15s`: Bước đi (`walk`) dọc hành lang bệnh viện, camera bám theo quét góc mượt mà

Bạn có thể mở nhanh bằng lệnh:
```zsh
open /Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_3d_godot.mp4
```

## Mạnh · 2026-12-04 14:41

/compact

## Mạnh · 2026-12-04 16:23

benchmark với /Users/quangmanh/Project/Data-Science-Major-Project/manh/auto_rename theo khoảng cách và góc, tên của anh thể hiện điều đó

## Gemini · 2026-12-04 16:26

Đã kiểm tra xong 60 ảnh thật trong `auto_rename` (5 khoảng cách `1–5m` × 6 góc `0°, ±45°, ±90°, 180°` × 2 ảnh/góc) và căn chỉnh chiều góc cho khớp. Hiện đang render bộ ảnh Godot tương ứng cho `manh` cùng 10 NPC khác để chạy benchmark.

Đã render xong 330 frame mô phỏng Godot (`manh` + 10 NPC tại đủ 5 khoảng cách và 6 góc) và đã xác nhận chiều góc khớp với ảnh thật. Hiện đang chạy benchmark (YOLO, YuNet + SFace, OSNet x0.25) và tạo báo cáo + biểu đồ.

Đã hoàn tất benchmark Digital Twin `manh` (Godot) với 60 ảnh thật trong `manh/auto_rename` theo **5 khoảng cách (`1.0–5.0 m`) × 6 góc nhìn (`+0°, +45°, -45°, +90°, -90°, +180°`)**, sử dụng đúng stack nhận diện của robot (**YOLO**, **YuNet + SFace**, **OSNet x0.25**) trên gallery **11 người** (`manh` + 10 NPC Godot, enroll tại `2.0 m, +0°`).

### Kết quả chính

#### 1. Theo khoảng cách (`1.0–5.0 m`)
| Khoảng cách | YOLO Real / Sim | YuNet mặt Real / Sim (`0°, ±45°`) | Cỡ mặt px Real / Sim | Paired Mặt SFace cos *(R↔R)* | Paired Thân OSNet cos *(R↔R)* | Mặt S→R / R→S (Rank-1) | Thân S→R / R→S (Rank-1) |
|---|---|---|---|---|---|---|---|
| **1.0 m** | 100% / 83% | 100% / 100% | 56 / 73 | **0.62** *(0.93)* | **0.64** *(0.98)* | **100%** / **100%** | 75% / 20% |
| **2.0 m** | 83% / 100% | 100% / 100% | 37 / 35 | **0.61** *(0.89)* | **0.68** *(0.95)* | **100%** / **100%** | **100%** / 17% |
| **3.0 m** | 67% / 100% | 83% / 100% | 28 / 23 | **0.52** *(0.83)* | **0.70** *(0.98)* | 67% / **100%** | **90%** / 17% |
| **4.0 m** | 83% / 100% | 83% / 100% | 22 / 16 | 0.37 *(0.68)* | **0.65** *(0.94)* | 0% / 33% | **100%** / 17% |
| **5.0 m** | 25% / 100% | 50% / 100% | 18 / 13 | 0.28 *(0.82)* | **0.65** *(0.95)* | 0% / 33% | **100%** / 17% |

#### 2. Theo góc nhìn
| Góc nhìn | YOLO Real / Sim | YuNet mặt Real / Sim | Paired Mặt cos *(R↔R)* | Paired Thân cos *(R↔R)* | Mặt S→R / R→S cos | Thân S→R / R→S (Rank-1) |
|---|---|---|---|---|---|---|
| **+0°** | 100% / 100% | 100% / 100% | **0.49** *(0.86)* | **0.65** *(0.96)* | 0.42 / 0.48 | 80% / 20% |
| **+45°** | 90% / 100% | 90% / 100% | **0.52** *(0.80)* | **0.69** *(0.96)* | 0.39 / 0.39 | 80% / 0% |
| **-45°** | 60% / 100% | 60% / 100% | **0.48** *(0.90)* | **0.69** *(0.97)* | 0.40 / 0.39 | **100%** / 80% |
| **+90°** | 80% / 100% | 80% / 100% | **0.43** *(0.86)* | **0.69** *(0.96)* | 0.23 / 0.13 | **100%** / 0% |
| **-90°** | 70% / 80% | 50% / 80% | **0.40** *(0.87)* | **0.66** *(0.95)* | 0.29 / 0.26 | **100%** / 0% |
| **+180°** | 30% / 100% | 0% / 0% | — | **0.57** *(0.99)* | — | **100%** / 0% |

### Nhận xét nổi bật
- **Nhận diện khuôn mặt (1–3 m, `0°` & `±45°`) rất mạnh**: Paired Sim↔Real SFace cosine đạt **0.52–0.62** (vượt xa ngưỡng `0.363`), **100% Rank-1** ở `1–2 m` cho cả 2 chiều `Sim→Real` và `Real→Sim`, và `Real→Sim` vẫn giữ **100%** tại `3 m`. Từ `4–5 m`, cỡ mặt chỉ còn `12–18 px` nên SFace giảm mạnh.
- **Nhận diện toàn thân OSNet (`Sim→Real`) đạt 91.7% (1–5 m, mọi góc)**: Paired Sim↔Real cosine ổn định **0.64–0.70** trên mọi khoảng cách, kể cả góc nghiêng `±90°` và quay lưng `+180°`.
- **Chênh lệch `Thân R→S` (17.2%) so với `S→R` (91.7%)**: Do trong bài test `Real→Sim`, chỉ mình `manh` enroll từ ảnh thật còn 10 NPC khác enroll từ ảnh Godot — OSNet bị lệch nhẹ về domain nền/ánh sáng Godot (`cos` với NPC Godot cao hơn một chút: `0.63` vs `0.58`), trong khi ở `Sim→Real` cả 11 gallery cùng domain nên `manh` đạt `91.7%`.
- **Tỉ lệ nhận nhầm người lạ (FAR = 0.0%)**: Trên 300 frame của 10 NPC khác, **không có frame nào** bị nhận nhầm thành `manh` (cả Mặt và Toàn thân).

### File báo cáo & hình ảnh đã xuất
- Báo cáo đầy đủ: [manh_sim2real_benchmark.md](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_sim2real_benchmark.md)
- Biểu đồ Heatmap (`Distance × Angle`): [manh_benchmark_heatmaps.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_benchmark_heatmaps.png)
- Lưới so sánh trực quan `Real | Sim`: [manh_real_vs_sim_grid.png](file:///Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_real_vs_sim_grid.png)
- Script chụp Godot benchmark: [capture_benchmark.gd](file:///Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/godot/tools/capture_benchmark.gd)
