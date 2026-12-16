# Review Chương 5 — Thị giác máy tính và nhận lại bệnh nhân

Nhánh: **`docs/fix-chapter5-vision`** (tách từ `antigravity`)

- **Xem nhanh bản PDF demo (26 trang, không cần tự build LaTeX):** [`latex/chapter5_vision_preview.pdf`](chapter5_vision_preview.pdf)
- **Tạo Pull Request sang `antigravity`:** https://github.com/QuangManhAI/Data-Science-Major-Project/pull/new/docs/fix-chapter5-vision

---

## Tóm tắt nhanh các thay đổi

### 1. Sửa lỗi sai & mâu thuẫn kỹ thuật
- **`YOLO26n v6` (§5.2.2, §5.5.6):** tách đúng phần cứng **RTX 3050 CUDA (`64,5 phút`)** khỏi Apple M4; bổ sung đủ hai cột **`800×800`** (`92,63% mAP@50`, `5,38 ms`) và **`640×640` runtime mặc định của `detector.py`** (`91,03% mAP@50`, `66,39% mAP@50–95`, `3,50 ms`).
- **`YuNet` (§5.3.1):** đồng bộ đủ 2 vai trò với Bảng 4.2 Chương 4 — gate đăng ký Re-ID + cấp face box & cờ người đã gặp cho **RL Engage V3**.
- **`SFace` & góc nhìn dẫn đường (§5.1, §5.3.1):** sửa lại lý do loại nhận diện mặt cho đúng thực nghiệm — mặt quá nhỏ ở `3–6 m` (`10–22 px`, tụt về `0%` ở `6 m`) và nhạy góc xoay/quay lưng (`0–1%` vs `94–95%` của OSNet).
- **Khớp lại mã nguồn & trọng số thực tế:** bổ sung `bench`/`couch` ở fallback COCO (`detector.py`); sửa tỉ lệ `OSNet x1.0` vs `x0.25` (rộng 4× nhưng tham số là `2,17M` vs `0,20M`, gấp >10×); sửa chuẩn luật cập nhật gallery `PatientIdentity` (`n_cands == 1` lớp `patient`, ngưỡng `0,86 / 0,72 / < 0,92`, điều kiện lịch sử tầng 3); sửa mô tả `remap_v1_obs` (RL V2/V3 chỉ đưa box lớp `0: patient` vào obs vector, còn lớp `1: doctor` dùng để loại trừ bác sĩ và phục vụ `CALL_STAFF`).
- **Số liệu dataset (§5.5.2, §5.6):** `bushle v4` loại **`102`** ảnh (`3.563 → 3.461`, không phải `98`) và lọc chiều cao tối thiểu **`5,5%`** (`min_box_h = 0,055`, không phải `8%`); giải thích `Hale485` (`1.031 → 951` tệp) và `Godot grid` (4 Digital Twin chính thức + 2 NPC scan/dán mặt + 8 NPC Rocketbox).
- **Chương 8 (§8.3 ý 1):** bỏ câu cũ *"Hoàn tất YOLO26n bản v3..."*, đồng bộ với kết luận Chương 5 (`M2`/`T2b`, dữ liệu thiếu sáng/tầm xa, lộ trình `v4_gold` 17 lớp, domain randomization detector cho RL).

### 2. Bổ sung nội dung bị thiếu từ các nhánh khác
- **`feat/hospital-vision-dataset`:** bảng đối chuẩn 4 mô hình ban đầu (loại Intel SSD vì `FPR 6,60%`), phân tích per-class 17 lớp của `v6`, giải thích `4.901` vs `5.254` ảnh và giới thiệu biến thể `v7-Boost`.
- **`feat/yolo26-sim-real-merged`:** tóm tắt chuỗi trộn sạch **`v3` (`E6`, `E7`, `E7 + WiSE-FT`, `SigLIP/DINOv2 reranker`)** đạt `90,13%` Sim 17 lớp và **`0` ảo giác thiết bị** trên ảnh thật (Bảng 5.6).
- **`feat/dataset-v4-gold-rebuild`:** mô tả quy trình data-centric nhóm tự xây dựng `bushle v4` (7 cổng lọc `robot_pd_gates.py`, Dual-Consensus `YOLO26x + SigLIP + Qwen2.5-VL-7B`, Group-First split `0%` video leakage) và lộ trình `v4_gold` 17 lớp.
- **`antigravity` & `feat/audit-rl-engagement`:** bổ sung kết quả `T5s` (Roboflow), thí nghiệm cải thiện Twin Re-ID (`twin_identity_improve.json`), tổng hợp thêm `thuan v7` / `nhat_sgod v48` / `nhat_v2`, lỗi `BUG-02` + vá bảo mật `weights_only=True`, và mục **Tình trạng tích hợp hiện tại** (tương tự Mục 6.10 của Chương 6).

### 3. Nâng cấp biểu đồ & bảng phục vụ bảo vệ
- Thêm sơ đồ kiến trúc runtime Vision + Re-ID bằng TikZ (`fig:vision-arch`, §5.1).
- Tách rõ hai nhánh khởi tạo `YOLO26n (2,39M)` và `YOLO26s (~9,5M)` kèm phần cứng trên sơ đồ pipeline (`fig:three-models-flow`, §5.5.6).
- Sửa biểu đồ `tradeoff_real_sim.png` trong [`scripts/vision_report_figures.py`](../scripts/vision_report_figures.py) (hết chồng nhãn `N1`, ghi rõ `v7-Boost`, chuẩn hóa nhãn tiếng Việt, thêm `--skip-gallery`).
- Bổ sung **`mAP@50--95`**, lát cắt gán tay **`Human 101`** (bỏ 38 ảnh auto-label `giam_sat`), phân tách `AP patient/doctor`, lưu ý kiểm soát biến số giữa `M2` và `T2b`, và bảng **độ trễ toàn stack Vision + Re-ID** trên cùng phần cứng (Bảng 5.14).

---

## Tệp thay đổi trong nhánh

- [`latex/chapters/05_vision.tex`](chapters/05_vision.tex)
- [`latex/chapters/00_tom_tat.tex`](chapters/00_tom_tat.tex)
- [`latex/chapters/08_ket_luan.tex`](chapters/08_ket_luan.tex)
- [`latex/chapters/A_nguon_so_lieu.tex`](chapters/A_nguon_so_lieu.tex)
- [`latex/main.tex`](main.tex) *(thêm fallback font Liberation cho Linux)*
- [`scripts/vision_report_figures.py`](../scripts/vision_report_figures.py)
- [`latex/chapter5_vision_preview.pdf`](chapter5_vision_preview.pdf) *(tệp xem trước 26 trang, xóa trước khi chốt bản cuối)*

## Biên dịch lại `latex/main.pdf` đầy đủ sau khi duyệt

Trên máy có đủ thư mục hình `latex/figures/`:

```bash
python3 scripts/vision_report_figures.py --skip-gallery
cd latex && xelatex main.tex && xelatex main.tex && xelatex main.tex
```

*(Sau khi merge vào `antigravity` và biên dịch lại `latex/main.pdf`, có thể xóa `latex/chapter5_vision_preview.pdf` và `latex/README_CHAPTER5_REVIEW.md`.)*
