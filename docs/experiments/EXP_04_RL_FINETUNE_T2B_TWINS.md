# EXP-04: Fine-tune RL trong Godot với T2b + depth mới, cảnh chỉ có bệnh nhân digital twin

- **Ngày:** 2026-12-18 → 2026-12-19
- **Tiếp nối:** EXP-03 (`EXP_03_RL_DETECTOR_PAIRED_EVAL.md`), T2b là detector tốt nhất cho RL.
- **Dữ liệu:** `experiments/twins_only/{baseline_T2b,train_T2b,eval_tuned_best,eval_tuned_last}/runs/*/`

## Thiết lập

| | |
|---|---|
| Cảnh | `room.tscn`, chỉ giữ 8 bệnh nhân digital twin (patient_m02, tien_v2, human_m06, thuan, ha_v2, vuong, nhat_v2, lac); gỡ 5 bệnh nhân Rocketbox (`main.gd: _keep_twin_patients_only`, `--all-npcs` để giữ). Giữ bác sĩ + y tá. |
| Detector | T2b (`experiments/vision_real_first/runs/T2b_yolo26s_bushle/weights/best.pt`) cho cả train và eval |
| Depth | LiDAR 2D + camera |
| Init | `PPOHospital-EngageV3_best.pt` (Godot fine-tune 2026-11-14) |
| Train | `train_godot_v3 --envs 3 --eval-envs 1 --hours 5`, tham số mặc định (lr 5e-5, rollout 4096, clip 0.15) ➔ 49 lần cập nhật, 200.709 bước |
| Đánh giá | `--eval-only --eval-envs 3 --eval-episodes 9`, cùng seed mặc định cho cả ba policy |

## Kết quả (9 ca / policy, ca 480 s)

| Policy | Điểm TB (SD) | Giúp / ca | Ca giúp 0 | Kẹt / ca | Va chạm / ca | Hỏi thừa / ca |
|---|---|---|---|---|---|---|
| Gốc (chưa tune) | +5,4 (21,6) | 1,44 | 3/9 | 4,6 | 2,9 | 0,1 |
| `_best` (update 42) | +4,4 (11,9) | 1,67 | 1/9 | 4,0 | 2,0 | **3,0** |
| **`_last` (update 49)** | **+20,3 (18,9)** | **2,44** | 1/9 | **2,6** | **1,0** | 0,9 |

Kiểm định hoán vị (hai phía): `_last` − gốc = +14,9, p = 0,14; `_best` − gốc = −1,1, p = 0,89.

## Kết luận

1. **`_last` tốt hơn gốc ở mọi chỉ số** (giúp +70%, kẹt −44%, va chạm −65%), nhưng với 9 ca **chưa có ý nghĩa thống kê** (p = 0,14).
2. **Checkpoint `_best` không tốt hơn gốc.** Nó được chọn theo trung bình 3 ca eval trong lúc train (+20,9), nhưng điểm từng ca dao động −20…+47 ➔ chọn theo 3 ca là chọn theo may rủi. `_best` còn hỏi thừa nhiều (3,0 lần / ca).
3. Bài học cho lần train sau: tăng cửa sổ chọn best (nhiều ca eval hơn, ví dụ 2–3 bản eval song song và cửa sổ ≥ 6 ca).

## Kiểm tra trên cảnh đủ NPC (15 NPC, cùng 9 kịch bản của EXP-03)

| Policy | Điểm TB (SD) | Giúp / ca | Ca giúp 0 | Kẹt / ca | Va chạm / ca | Hỏi thừa / ca |
|---|---|---|---|---|---|---|
| Gốc (EXP-03, T2b) | +15,9 (13,2) | 2,11 | 0/9 | 2,4 | 2,4 | 0,9 |
| `_last` (update 49) | +15,0 (20,1) | 2,10 | 2/10 | 2,8 | 2,4 | 0,9 |

`_last` − gốc = −0,9, p = 0,91 ➔ **fine-tune không cải thiện trên cảnh đủ NPC.** Mức +14,9 trên cảnh chỉ có twin
(p = 0,14) có thể là nhiễu, hoặc là cải thiện chỉ đúng cho cảnh ít bệnh nhân; với 9 ca không tách được.

## Quyết định

- **Không dùng `_last` thay policy gốc.**
- Cảnh mặc định trở lại **đủ NPC** (nhiều lượt gặp bệnh nhân hơn mỗi giờ train, đa dạng ngoại hình); cảnh chỉ có twin
  là tuỳ chọn `--twins-only` (Godot và `train_godot_v3.py`).
- Lần train sau: dùng cảnh đủ NPC, chọn checkpoint theo nhiều ca eval hơn (≥ 6 ca, 2–3 bản eval song song).
