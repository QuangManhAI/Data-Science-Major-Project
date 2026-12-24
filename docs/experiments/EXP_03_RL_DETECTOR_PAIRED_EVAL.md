# EXP-03: So sánh v6 / M2 / T2b cho RL trong Godot (cùng seed, depth mới)

- **Ngày:** 2026-12-18
- **Liên quan:** EXP-02 (`docs/experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`, nhánh `origin/antigravity`)
- **Dữ liệu:** `experiments/det_compare/{v6,M2,T2b}/runs/*/` (metrics.jsonl, train.log, log Godot/YOLO), tổng hợp ở `experiments/det_compare/summary.json`

## Câu hỏi

EXP-02 cho thấy v6 = −20,5, M2 = +15,1, T2b = +25,2 (mỗi detector 6 ca, 1 bản Godot). Kết quả v6 không khớp với lượt
đo trước đó trên máy này (v6 = +10,7). Thí nghiệm này đo lại ba detector trên **cùng kịch bản** để biết thứ hạng nào là thật.

## Thiết lập

| | |
|---|---|
| Policy | `PPOHospital-EngageV3_best.pt` (fine-tune trong Godot 2026-11-14, điểm eval 29,0), không train |
| Depth | LiDAR 2D + camera (bản mới, `robot.gd`), log xác nhận `[Depth] mode=lidar+camera` |
| Cảnh | `room.tscn`, 8 NPC là bản quét 3D (patient_m02, tien_v2, human_m06, thuan, ha_v2, vuong, nhat_v2, lac) |
| Chạy | `python -m src.training.train_godot_v3 --eval-only --eval-envs 3 --eval-episodes 9 --yolo-model <pt>` |
| Seed | mặc định (`--seed 7`), giống nhau cho cả ba detector; ca 480 s sim, camera 10 Hz, NLU PhoBERT |
| Thứ tự | M2 ➔ T2b ➔ v6, chạy tuần tự trên cùng máy (Apple M4), không có tác vụ nặng khác |

Trọng số: v6 = `models/sim_ref/sim_v6.pt`, M2 = `experiments/vision_real_first/runs/M2_bushle_f0/weights/best.pt`,
T2b = `experiments/vision_real_first/runs/T2b_yolo26s_bushle/weights/best.pt` (log YOLO xác nhận đã nạp đúng file).

## Kết quả

| | Điểm TB (SD) | Giúp / ca | Ca giúp 0 người | Kẹt / ca | Va chạm / ca | Hỏi thừa / ca |
|---|---|---|---|---|---|---|
| v6 (n=10) | −7,2 (11,9) | 0,80 | 6/10 | 5,7 | 4,5 | 0,5 |
| M2 (n=9) | −6,6 (13,7) | 0,56 | 5/9 | 5,0 | 4,0 | 0,1 |
| **T2b (n=9)** | **+15,9 (13,2)** | **2,11** | **0/9** | **2,4** | **2,4** | 0,9 |

Kiểm định hoán vị hai phía trên điểm ca (20.000 lần):

| So sánh | Chênh lệch | p |
|---|---|---|
| T2b − M2 | +22,5 | 0,004 |
| T2b − v6 | +23,1 | 0,002 |
| M2 − v6 | +0,6 | 0,92 |

## Kết luận

1. **T2b tốt nhất, chênh lệch có ý nghĩa thống kê.** Không ca nào rơi vào kiểu hỏng "nhận 1 việc rồi kẹt, giúp 0 người",
   trong khi v6 và M2 hỏng khoảng 2/3 số ca. Khớp với thứ hạng đầu của T2b trong EXP-02.
2. **M2 không hơn v6** (p = 0,92). Mức +15,1 của M2 trong EXP-02 không lặp lại được ➔ chưa có cơ sở để dùng M2 làm
   detector mặc định cho RL trong Godot.
3. **Giải thích khả dĩ (chưa kiểm chứng trực tiếp):** NPC quét 3D trông như người thật; T2b tốt nhất trên người thật
   (person AP50 0,94 so với M2 0,91, v6 0,10) và hơn M2 khoảng 26 điểm ở cự ly 6 m (Chương 5). Robot phải thấy bệnh nhân
   từ xa mới tìm được người để giúp.
4. **Bản quét 3D không giải thích chênh lệch giữa EXP-02 và lượt đo trước trên máy này:** cả hai đều nạp đủ 8 bản quét.

## Giới hạn

- **Mô phỏng không tất định dù cùng seed.** Cùng v6, cùng seed: sáng 2026-12-18 được +10,7 (6 ca), chiều được −7,2
  (10 ca). Với 6–10 ca chỉ nên tin chênh lệch lớn (cỡ 20 điểm); chênh lệch cỡ 10 điểm (như nhiều cặp trong EXP-02) là nhiễu.
- Kết quả theo ca có hai mode (thành công +20…+38 / kẹt −13…−24) ➔ điểm TB chủ yếu đo tỉ lệ ca bị kẹt.
- Policy được fine-tune với v6 và depth cũ, nên detector khác có thể bị thiệt hoặc lợi theo cách chưa đo. T2b vẫn thắng
  dù policy chưa từng thấy T2b.
- Chỉ một cảnh (`room.tscn`), một policy.

## Quyết định

Fine-tune RL trong Godot với **T2b + depth mới**. Robot thật cũng dùng T2b, nên Godot và robot dùng chung detector.
