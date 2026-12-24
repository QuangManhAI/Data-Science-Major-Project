# RL V3: Robot Tự Học Cách Đối Mặt, Hỏi và Ghi Nhớ Người Cần Giúp

- **Motivation/Background**: Pure-Vision V2 (`21-D`) chỉ điều khiển di chuyển bằng luật viết tay ở phần tương tác (không tự quay về phía người nói, không tự ngẩng đầu tìm mặt để ReID, không tự hỏi hay quay lại hỏi bệnh nhân bị tụt lại). RL V3 đưa toàn bộ tương tác HRI, trí nhớ cục bộ và quay lại tái gắn kết bệnh nhân vào vòng lặp PPO.
- **Purpose**: Đặc tả kiến trúc **Engage V3** hiện hành (**`59-D` observation → `4-D` continuous action**) và ghi lại đầy đủ tiến trình các vòng nâng cấp từ Vòng 1 đến Vòng 12 (train trực tiếp trong Godot 4.7.2).
- **Overview Pipeline**: Khởi tạo từ V2 (`21-D`), mở rộng dần qua `31-D → 32-D → 35-D → 45-D → 59-D` trong `hospital_env_engage_v3.py`, train bằng PPO + teacher DAgger/BC rồi fine-tune trực tiếp trong Godot lockstep (`train_godot_v3.py`) để chọn checkpoint `PPOHospital-EngageV3_best.pt`.
- **Detailed Plan**: Tóm tắt đặc tả hiện hành (`59-D`); §1 Vì sao có V3 & phân chia cảm biến/quyết định; §2 Quan sát gốc `31-D` & mở rộng lên `59-D`; §3 Hành động `4-D`; §4 Mô hình người & thưởng; §5 Train & đưa vào Godot; §6 Nhật ký kết quả Vòng 1–8, Vòng 9 (`45-D`), Vòng 10 (`45-D` chờ bệnh nhân), Vòng 11 (`59-D` quay lại hỏi), Vòng 12 (train trực tiếp trong Godot).
- **References**: [`../src/training/hospital_env_engage_v3.py`](../src/training/hospital_env_engage_v3.py), [`../src/training/train_godot_v3.py`](../src/training/train_godot_v3.py), [`../src/training/local_memory.py`](../src/training/local_memory.py), [`../src/training/godot_reward.py`](../src/training/godot_reward.py), [`../sim_vision/python/rl_policy_server.py`](../sim_vision/python/rl_policy_server.py), [`experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md).
- **Created**: 2026-11-12T06:27:16+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: ACTIVE]

> [!IMPORTANT]
> **Đặc tả Engage V3 hiện hành (`59-D` Observation / `4-D` Action):**
> - **Quan sát hiện hành:** **`59-D`** (tiến hóa qua các vòng: `31-D` Vòng 1–3 → `32-D` → `35-D` Vòng 8 → `45-D` Vòng 9–10 → **`59-D` Vòng 11–12**, dùng 5-sector depth camera trước `86.4°` HFOV / `4.0 m`, không dùng LiDAR).
> - **Hành động:** **`4-D` liên tục** `[v, omega, head_pitch, ask]`.
> - **Checkpoint active:** `experiments/checkpoints/PPOHospital-EngageV3_best.pt` (Vòng 12 — fine-tune trong Godot 4.7.2 ở cập nhật `52` từ Vòng 11c `PPOHospital-EngageV3_round11c_59d.pt`; bật bằng `run_simulation.py --controller rl --policy v3`).
> - Các mục bên dưới giữ nguyên mạch nhật ký theo thời gian từ bản thiết kế `31-D` ban đầu tới Vòng 12 (`59-D`).

Ngày khởi tạo: 2026-11-12 · Mốc trước V3: commit `f22b271` · Nhánh hiện hành: `antigravity` (hợp nhất từ `feat/rl-v3-engagement`).

## Vì sao có V3

V2 lái tốt (6/6 bệnh nhân, 0 va chạm) nhưng phần **tương tác** đang là luật viết tay hoặc không có:
robot dừng nói chuyện mà không quay về phía người nói, không chủ động hỏi, không ngẩng đầu để thấy mặt người đứng gần.
Bug đã gặp: robot quay lưng, NPC đứng dậy nói, robot chỉ nghe rồi dẫn đi mà không thấy mặt ➔ không nhớ được ai.

Môi trường train V1/V2 còn tự chuyển sang dẫn đường ngay khi robot tới đủ gần (`hospital_env_pure_vision.py` 1b):
không có bước hỏi, đối mặt, ghi nhớ. V3 đưa các bước đó vào môi trường train để PPO **tự học**.

## Phân chia: cảm biến (không học) và quyết định (RL học)

| Cảm biến (có sẵn, không học) | Quyết định (V3 học) |
|---|---|
| Micro mảng: có tiếng người (VAD) + hướng giọng nói (DOA) | Nghe tiếng gọi ➔ quay lại hay đi tiếp |
| YuNet: mặt, vị trí mặt trong ảnh | Ngẩng / cúi đầu để mặt nằm trong khung |
| YOLO + ReID: box người, đúng người | Hỏi "Cần tôi giúp gì không ạ?" lúc nào, hỏi ai |
| Depth camera: vật cản | Lúc nói chuyện đứng yên, giữ mặt người trong khung đến khi ghi nhớ xong |

Cử chỉ tay vẫn là luật, gắn theo hành động "hỏi" (vẫy) và "dẫn" (chỉ), không đưa vào RL.

## Quan sát: Tiến hóa từ 31-D ban đầu lên 59-D hiện hành

> Bảng dưới mô tả **31 ô gốc (`0..30`)** ở Vòng 1–3; các vòng sau giữ nguyên các ô trước đó và nối thêm:
> - **32-D / 35-D (Vòng 8):** + cờ mặt đã gặp (`[31]`) và hướng giọng nói ghi nhớ (`[32..34]`).
> - **45-D (Vòng 9–10):** + trí nhớ vật cản 6 sector ngoài khung nhìn (`[35..40]`), tín hiệu gỡ kẹt (`[41]`), box người lớn nhất (`[42..44]`).
> - **59-D (Vòng 11–12, bản đang chạy trong [`hospital_env_engage_v3.py`](../src/training/hospital_env_engage_v3.py) & [`rl_policy_server.py`](../sim_vision/python/rl_policy_server.py)):** + cờ "đã gặp" & 2 slot người kế tiếp (`[45..53]`, [`local_memory.py`](../src/training/local_memory.py)) + `PatientTrack` bệnh nhân đang dẫn (`[54..58]`).

| Chỉ số | Ý nghĩa | Nguồn khi chạy Godot / robot thật |
|---|---|---|
| 0–20 | Giữ nguyên V2 (depth 5 hướng, box bệnh nhân, pha, đích, vận tốc, tether) | như V2 |
| 21 | Có tiếng người nói / gọi (0/1) | VAD micro (sim: NPC đang phát clip) |
| 22, 23 | Hướng giọng nói so với hướng robot (sin, cos); không có tiếng ➔ 0, 0 | DOA micro mảng (sim: vị trí NPC đang nói) |
| 24 | Thấy mặt (0/1) | YuNet |
| 25, 26 | Tâm mặt trong ảnh (cx, cy ∈ −0.5..0.5; cy > 0 là mặt nằm thấp) | YuNet |
| 27 | Cỡ mặt (chiều cao box mặt / chiều cao ảnh) | YuNet |
| 28 | Góc ngẩng đầu hiện tại (−1 = cúi 15°, 0 = ngang, 1 = ngẩng 30°) | encoder servo cổ |
| 29 | Thời gian từ lần hỏi gần nhất / 5 s (1 = lâu rồi / chưa hỏi) | trạng thái robot |
| 30 | Đang nói chuyện (0/1) | trạng thái hội thoại |

Mặt được chọn: người đang nói chuyện với robot; nếu không có ai thì mặt gần giữa khung nhất.

## Hành động: 4-D (giữ kiểu liên tục ∈ [−1, 1] để dùng lại mạng PPO)

| Chỉ số | Ý nghĩa |
|---|---|
| 0, 1 | v, ω như V2 |
| 2 | Góc ngẩng đầu mục tiêu: a < 0 ➔ cúi tới 15°, a > 0 ➔ ngẩng tới 30°; đầu quay tối đa 60°/s |
| 3 | Hỏi: a > 0.5 ➔ robot nói "Cần tôi giúp gì không ạ?" (khoá 3 s giữa hai lần) |

## Mô hình người trong môi trường train

- Mỗi bệnh nhân: **cần giúp** (80%) hay **không** (20%, hỏi sẽ từ chối); **tự gọi** robot (50% số người cần giúp)
  hay **chờ được hỏi**; hướng mặt ngẫu nhiên khi ngồi chờ, quay về robot (90°/s) khi gọi / được hỏi / đang nói chuyện.
- **Người tự gọi**: robot trong vòng 4 m ➔ gọi 2.5 s, nghỉ 4 s, tối đa 3 lần rồi thôi.
- **Thấy mặt** khi: trong FOV ngang của camera, trong FOV dọc sau khi tính góc ngẩng (mặt ngồi cao 1.15 m, đứng 1.6 m,
  camera 1.2 m), người đó quay mặt về robot (lệch ≤ 60°), ≤ 4.5 m (xác suất giảm từ 3 m), không bị che.
  Người đứng sát robot (< ~0.7 m) chỉ thấy mặt khi robot ngẩng đầu.
- **Bắt đầu nói chuyện** khi: robot hỏi mà mặt gần giữa khung là người cần giúp, cách ≤ 2.5 m; hoặc người đang gọi
  thấy được mặt và cách ≤ 2.5 m (không cần hỏi lại); hoặc **người tự tới nói**: người cần giúp, robot dừng / đi chậm
  (< 0.35 m/s) trong vòng 2 m ➔ họ tự nói (0.4 lần/s), kể cả khi robot không nhìn họ (như `npc.gd` trong Godot).
  Một nửa số lần họ đứng dậy bước sát lại (0.6–1.3 m, lệch tới ±100° so với hướng robot).
- **Nói chuyện** 3–5 s, robot phải đứng yên. Mặt người đó trong khung đủ 1 s ➔ **ghi nhớ được**. Hết giờ mà chưa ghi
  nhớ ➔ chờ thêm tối đa 4 s; vẫn không ➔ dẫn đi nhưng bị phạt (robot không biết mình đang dẫn ai).
- Sau nói chuyện ➔ dẫn đường như V2.

## Thưởng (cộng thêm vào thưởng V2)

| Sự kiện | Thưởng |
|---|---|
| Ghi nhớ được mặt người đang nói chuyện | +1.0 (một lần) |
| Lúc nói chuyện: thấy mặt / không thấy mặt | +0.03 / −0.03 mỗi bước |
| Kết thúc nói chuyện mà chưa ghi nhớ được | −1.0 |
| Lúc nói chuyện mà robot đi (v > 0.05) | −0.05 mỗi bước |
| Hỏi khi không có mặt ai trong 2.5 m | −0.5 |
| Hỏi lại người đã từ chối / hỏi trong lúc khoá | −0.3 |
| Hỏi người không cần giúp (họ từ chối) | −0.1 |
| Có người đang gọi trong 4 m mà robot không thấy mặt họ | −0.01 mỗi bước |
| Người gọi bỏ cuộc (gọi 3 lần không ai đáp) | −1.0 |
| Đang đi nhanh (v > 0.2) mà đầu không để ngang | −0.003 × |góc ngẩng chuẩn hoá| mỗi bước |
| Lúc nói chuyện: góc tới người nói nhỏ đi / lớn lên | +0.3 / −0.3 mỗi rad (shaping theo thế năng, không đổi chính sách tối ưu) |

Thưởng V2 (đến nơi +10, giao bệnh nhân, va chạm, tether, …) giữ nguyên. `R_ENGAGED` (+2) giờ chỉ đến sau khi nói
chuyện xong, tức là sau khi đối mặt và (thường là) ghi nhớ được.

## Train

- [`src/training/hospital_env_engage_v3.py`](../src/training/hospital_env_engage_v3.py) (kế thừa V2), [`src/training/train_engage_v3.py`](../src/training/train_engage_v3.py).
- Khởi tạo từ V2 (`PPOHospital-PureVisionV2_best.pt`): chép trọng số 21 đầu vào / 2 đầu ra cũ, phần mới khởi tạo 0
  ➔ phần lái không phải học lại từ đầu.
- Thầy (luật) cho V3 dẫn dắt 300 ca đầu rồi tắt dần, như V2; luật thầy = bản luật hiện có trong Godot.
- 2000 ca × 700 s như V2; chọn checkpoint tốt nhất theo đánh giá cố định.
- So sánh với **thầy luật** trên cùng bộ ca đánh giá: số người được giúp, tỉ lệ ghi nhớ được mặt, số lần hỏi thừa,
  số người gọi bị bỏ qua.

## Đưa vào Godot

- [`robot.gd`](../sim_vision/godot/scripts/robot.gd): đầu (và camera trước) ngẩng / cúi được; [`rl_policy_server.py`](../sim_vision/python/rl_policy_server.py): hỗ trợ các checkpoint `31/32/35/45/59-D`, active **`59-D`**, hành động `4-D`.
- Godot gửi thêm: tiếng nói (NPC đang phát clip + vị trí ➔ DOA), box mặt YuNet, góc đầu, trạng thái hỏi / nói chuyện.
- Hành động "hỏi" ➔ robot nói câu hỏi, vẫy tay; NPC cần giúp đáp bằng clip yêu cầu (luồng hội thoại hiện có).
- Bản luật hiện tại (`_face_speaker`, …) giữ lại làm baseline, bật bằng `--controller rl --policy v2`.

## Rủi ro

- Mô hình người trong Python đơn giản hơn Godot (không có hoạt hình, mặt luôn "thấy được" khi đủ điều kiện hình học).
- Thêm 2 hành động làm PPO khó hội tụ hơn ➔ dùng thầy + khởi tạo từ V2; nếu không hội tụ thì giảm dần (bỏ ngẩng đầu
  khỏi RL, để luật).
- Camera ngẩng lên thì ảnh YOLO khác lúc train YOLO ➔ phạt ngẩng đầu khi đang đi để đầu về ngang khi di chuyển.

## Kết quả và các lần sửa

1. **Train lần 1** (2000 ca, khởi tạo từ V2): trên môi trường train, V3 dẫn tới nơi 5.17/6 người, luật 3.03; va chạm 0 so
   với 11.8. Trong Godot: chỉ 2/5 hội thoại ghi nhớ đúng người.
2. **Soi quan sát Godot gửi** (`RL_OBS_DUMP` trong `rl_policy_server.py`): NPC trong Godot tự nói khi robot ở gần, kể cả
   đứng sát bên cạnh / sau lưng; YOLO mất box người đứng sát ➔ server đổi pha sang SEARCH giữa lúc nói chuyện. Cả hai
   không có lúc train. Sửa: thêm "người tự tới nói" vào môi trường train; server giữ pha APPROACH khi đang nói chuyện;
   Godot không lấy mặt người khác khi người nói ở ngoài khung.
3. **Train tiếp 1000 ca** trên môi trường mới: không cải thiện (người tự tới nói: ghi nhớ 83–86%, luật 100%).
   Nguyên nhân: policy không dùng dấu của hướng giọng nói, luôn quay trái (người ở sau-phải ➔ quay cả vòng, dừng khi người
   vẫn sau lưng). Trọng số vào DOA khởi tạo 0, std của ω đã co về 0.11, thưởng ghi nhớ chỉ đến cuối hội thoại.
   Sửa: thêm shaping theo góc tới người nói, đặt lại std của ω = 0.3 khi train tiếp.

## Vòng 9 (2026-11-13): thoát khỏi người chắn lối, quay hẳn về người nói

### Vì sao

Log `run_1335`, `run_1427`, `run_1500`: dẫn xong robot kẹt trong phòng, đẩy vào bệnh nhân vừa giao; ca đầu `run_1500` ghi nhớ
nhầm người. Nguyên nhân tìm được:

1. **Godot che người vừa giao khỏi depth** (`robot.depth_ignore` vẫn trỏ vào họ ở pha quay về) ➔ 3 sector giữa báo "trống"
   trong khi người đứng cách 0.63 m. Lỗi harness, không phải policy.
2. **Lúc train bệnh nhân đi chếch trước robot, trong Godot họ đi sau lưng** (camera trước chỉ thấy 4–8% thời gian) ➔ tới nơi họ
   đứng giữa robot và cửa. Policy chưa từng gặp cảnh này. Đưa đúng cảnh đó vào môi trường train, model vòng 8 còn 1.9 người
   / ca, 31 va chạm, đẩy vào người 53 s / ca.
3. **Lúc nói chuyện policy vẫn bị kéo về điểm tuần tra** (ô "đích" 13–15) ➔ quay về giọng nói rồi dừng khi còn lệch ~60°;
   người bên hông / sau lưng chỉ ghi nhớ được 42–44%.
4. Godot ép robot dừng khi cách người gần nhất 1.85 m (kể cả người đi ngang) và không cho policy quay lúc đứng chờ.
5. Camera 86° không có trí nhớ: người vừa ra khỏi khung (đứng bên hông) là "không tồn tại" với policy.
6. Tâm box bệnh nhân server gửi (−0.5..0.5) bằng nửa lúc train (−1..1); pha quay về Godot gửi `CALL_STAFF`, lúc train là
   `SEARCH` + "đang quay về".

### Thay đổi

Quan sát 35 ➔ **45-D** (`hospital_env_engage_v3.py`, dựng bằng cùng code ở `rl_policy_server.py`, lớp dùng chung
`src/training/local_memory.py`):

| Chỉ số | Ý nghĩa | Nguồn |
|---|---|---|
| 13–15 lúc nói chuyện | "đích" = hướng giọng nói đã nhớ ➔ quay về người nói dùng lại kỹ năng "quay về đích" | DOA + odometry |
| 18–20 | tether tính cả camera sau (bệnh nhân thường đi sau lưng) | ReID trước / sau (`v3.tether`) |
| 35–40 | trí nhớ vật cản: độ gần ở 6 sector ngoài khung nhìn (trái .. sau .. phải), từ depth 8 s gần nhất + odometry | depth + odometry |
| 41 | tín hiệu gỡ kẹt: ra lệnh đi 0.4 s mà không nhúc nhích ➔ cửa sổ 2.2 s, dấu = phía nên quay (cố định trong cửa sổ) | odometry so với lệnh |
| 42–44 | box người to nhất trong khung [thấy, cx, h], bất kể là ai (tường và người đều lấp depth, chỉ người mới xin đường được) | YOLO |

Hành động "hỏi" (a[3]) thêm nghĩa thứ hai: với người đã gặp, hoặc khi robot đang bận (dẫn / quay về), nó là
**"Xin lỗi, anh chị cho tôi đi nhờ một chút ạ"** với người đứng ngay trước mặt (≤ 1.5 m, ±40°); 85% số người bước sang bên
(đang đứng trong ô cửa thì bước hẳn ra). Robot chủ động xin đường, không trông vào việc NPC tự né.

Mô hình người lúc train: 60% bệnh nhân đi sau lưng robot theo vết đường, 50% dừng lại 5–18 s một lần; giao xong họ đứng tại
chỗ (50% sau 3–20 s mới đi tiếp vào phòng); NPC nhân viên chỉ tự né 50% số lần. Thưởng thêm: −0.2 / bước khi lái vào người
đứng chắn, +0.02 × độ chính giữa của mặt lúc nói chuyện.

Train (`src/training/train_engage_v3_skills.py`, rollout song song): trộn ca đầy đủ với 2 bài tập ngắn, **người tự tới
nói** và **thoát khỏi phòng** (`setup_exit_drill`). Ở các "trạng thái kỹ năng" (đang nói chuyện, đang gỡ kẹt, bài tập) luật
thầy cho nhãn bắt chước (DAgger) cạnh loss PPO, trọng số giảm dần tới sàn; lái thường để PPO tự lo. Thầy chỉ dùng quan sát
(không có trạng thái ẩn) nên policy bắt chước được chính xác.

Godot: bỏ che người vừa giao khỏi depth; V3 bỏ luật ép dừng 1.85 m, policy tự quay / ngẩng đầu khi đứng chờ;
`_robot_ask()` thêm nhánh xin đường, `HospitalNpc.make_way()` / `Human.make_way()`; gửi thêm `v3.held`, `v3.tether`.

### Kết quả (môi trường train mới, 40 ca × 700 s + 200 lượt mỗi bài tập, cùng seed)

| Chỉ số | Vòng 8 | Vòng 9 | Luật thầy |
|---|---|---|---|
| Người dẫn tới nơi / ca (trung bình 20% số người từ chối) | 1.94 | 4.95 | 4.48 |
| Ca phục vụ hết mọi người | 12% | 85% | 78% |
| Va chạm / ca | 30.9 | 0.82 | 1.05 |
| Thời gian đẩy vào người / ca | 53.5 s | 1.6 s | 5.3 s |
| Người tự tới nói: ghi nhớ được mặt (bên hông / sau lưng) | 87% (83%) | 99% (99%) | 98% (98%) |
| Thoát khỏi phòng qua người vừa giao | 35% | 100% | 98% |
| Hỏi thừa / ca | 2.19 | 0.12 | 0.98 |

Số vòng 8 đo trên 16 ca / 100 lượt (dòng `[INIT policy]` của log train). Vòng 9 train 3 chặng × 6000 ca
(`experiments/runs/20261113_154054`, `_180145`, `_184022`; chặng 2–3 tăng tỉ lệ ca đầy đủ lên 50%), model cài là best của
chặng 3. Chặng 2 chạy qua `rl_policy_server.py` (quan sát dựng từ thông điệp như Godot gửi) thoát phòng 30/31 lượt.

### Chưa xong / rủi ro

- Chưa đo trong Godot: cần chạy `run_simulation.py --policy v3` và đọc log.
- Người gọi bị bỏ qua tới mức bỏ cuộc: 0.72 / ca.
- Robot chưa tự đứng chờ khi bệnh nhân dừng lại giữa đường (Godot vẫn có luật `EscortMonitor` giữ robot).
- YOLO nhận người áo đỏ (`human_m06`) thành `pccc_station` ở gần ➔ không có box người ➔ không ghi nhớ / xin đường theo box được.
- Câu `excuse_me` chưa có giọng sinh sẵn (`python -m tts.pregen`).
- Model vòng 8 giữ ở `experiments/checkpoints/PPOHospital-EngageV3_round8_35d.pt` (server vẫn chạy được model 35-D).

## Vòng 10 (2026-11-13): robot tự chờ bệnh nhân, bớt luật trong Godot

**Vì sao.** Trong Godot, khi bệnh nhân tụt lại thì `EscortMonitor` giữ robot đứng bằng luật (tắt policy). Đo trên bài
tập mới thì model vòng 9 tự nó chỉ chờ đúng 22%, bỏ bệnh nhân xa tới 5.1 m — luật đang che lỗi của model.

**Godot.** Với policy V3, `EscortMonitor` không giữ robot khi bệnh nhân chỉ ở xa (FAR) nữa; chỉ giữ lúc đang hỏi "có dẫn
tiếp không" và khi bệnh nhân xin nghỉ (`holds_for_dialogue`). Câu nhắc vẫn nói. Controller luật / V2 giữ như cũ.

**Env train** (`hospital_env_engage_v3.py`):
- Bài tập "lag" (`setup_lag_drill`): đang dẫn thì bệnh nhân dừng 8–18 s; phạt `R_LEAVE_BEHIND` mỗi bước đi xa thêm
  khỏi người đã tụt quá 3 m (vị trí thật).
- Tether như ReID thật: mất dấu ngắn, thỉnh thoảng bám nhầm người khác đang trong khung, sai số khoảng cách ~10%.
- Bệnh nhân đi sau lưng 85% (khớp Godot sau khi viết lại bộ đi theo), dừng lại 70% số ca.
- Teacher chỉ chờ khi có bằng chứng tụt lại (`patient_left_behind`: thấy xa > 2.5 m, hoặc mất dấu 4 s sau khi lần cuối
  thấy > 1.8 m). Bản đầu chờ cả khi "không thấy" ➔ đứng chờ người đang ở điểm mù giữa hai camera (90–137°) ngay sau
  lưng: 83% số lần chờ là chờ nhầm, robot học thành rụt rè.

**Trainer** (`train_engage_v3_skills.py`): bước do teacher lái chỉ dùng cho BC, không vào PPO (off-policy, ratio bùng nổ:
lần chạy 2 có KL trung vị 0.16, max 36, va chạm tăng lên 5.9/ca); mở lại std tốc độ 0.3 (`--init-std-v`); dừng epoch khi
KL > 0.03; điểm chọn checkpoint cộng số người giúp.

**Kết quả** (40 ca 700 s + bài tập; `experiments/runs/20261113_211240_PPOHospital-EngageV3`, ep 4800):

| | Vòng 9 | Vòng 10 | Teacher |
|---|---|---|---|
| Chờ đúng (lag drill) | 22% | 88% | 92% |
| Khoảng cách xa nhất lúc bệnh nhân dừng | 5.1 m | 3.0 m | 3.0 m |
| Va chạm / ca | 2.5 | 1.1 | 2.2 |
| Đẩy vào người / ca | 3.2 s | 0.9 s | 5.1 s |
| Giúp / ca | 4.85 | 4.08 | 3.88 |
| Phục vụ hết | 80% | 60% | 50% |
| Thoát phòng | 100% | 100% | 98% |

Số người giúp giảm là cái giá của việc chờ (70% ca có bệnh nhân dừng 5–18 s; vòng 9 đi tiếp bỏ họ lại). Đã cài làm
`PPOHospital-EngageV3_best.pt`; vòng 9 lưu ở `PPOHospital-EngageV3_round9_45d.pt`.

## Vòng 11 (2026-11-14): robot tự chọn người, tự quay lại hỏi bệnh nhân dừng lại

**Vì sao.** Trong Godot (run_2311): robot hỏi "Cần tôi giúp gì" liên tục vào người đã giúp / nhân viên; bệnh nhân dừng
lâu thì robot đứng chờ mãi; bệnh nhân đứng sát cạnh robot (điểm mù giữa camera trước / sau) bị coi là "ở xa 3.3 m" ➔ hai
bên chờ nhau. Người dùng yêu cầu bỏ luật, để policy tự học.

**Quan sát 59-D** (giữ nguyên 45 ô cũ để train tiếp từ vòng 10): + cờ "đã gặp" của người to nhất, 2 người kế tiếp
[thấy, cx, cao, đã gặp] (`local_memory.person_slots`; Godot: chủ box theo chiếu 3D ➔ đã giúp / đang dẫn / nhân viên);
+ bệnh nhân đang dẫn [còn nhớ, hướng sin/cos, khoảng cách tới chỗ thấy lần cuối, số giây đứng im] (`PatientTrack`,
từ vị trí ReID ước lượng; Godot gửi `id_pos`).

**Env.** Một nửa số lần bệnh nhân dừng là "chờ robot" (tới 60 s): chỉ đi tiếp khi robot quay lại, ở trước mặt trong
2.5 m (hoặc khuất góc tường trong 2 m) và hỏi — hành động hỏi lúc đang dẫn = "Anh/chị đi tiếp được không ạ?"
(`R_REENGAGE` +3, `R_PATIENT_WAITING` −0.03/bước khi để người ta chờ). Mất dấu chỉ là "tụt lại" khi có bằng chứng
(`patient_left_behind`: thấy xa, mất dấu sau khi thấy xa, hoặc robot đã cách chỗ thấy họ > 2.5 m). Hỏi thừa phạt nặng
hơn (`R_ASK_EMPTY` −1.5, `R_ASK_REPEAT` −1.0). Teacher: quay lại theo vị trí đã nhớ, thấy ở gần thì hỏi, khuất thì gọi
(một lần / 8 s), không xin đường với chính bệnh nhân đang dẫn.

**Godot.** `EscortMonitor.auto_ask = false` khi server báo `returns` (model 59-D): monitor chỉ nhắc, không tự hỏi / bỏ
cuộc; hỏi lúc đang dẫn đi qua `_policy_asks_continue` ➔ luồng trả lời bằng giọng thật. Mất dấu khi lần cuối thấy họ ở
gần (≤ 1.8 m) không tính là đã xa. Mặt / người là nhân viên = "đã gặp".

**Train.** 11a (6000 ep từ vòng 10; dừng ở ep 4400 vì hỏi thừa tăng lên 5/ca) ➔ 11b (phạt hỏi thừa nặng hơn, teacher
bớt gọi) ➔ 11c (thêm `R_PATIENT_WAITING`, thưởng hỏi trúng +3: policy từng tới gần 1.2–1.7 m, thấy mà không hỏi).

**Kết quả** (40 ca 700 s + 50 bài tập bệnh nhân dừng; `experiments/runs/20261114_003142_PPOHospital-EngageV3`):

| | Vòng 11c | Vòng 10 | Teacher |
|---|---|---|---|
| Quay lại hỏi bệnh nhân đang chờ robot | 64% | 0% | 86% |
| Xử lý đúng khi bệnh nhân dừng | 82% | 48% | 86% |
| Giúp / ca | 4.55 | 2.48 | 3.42 |
| Va chạm / ca | 0.62 | 0.55 | 1.55 |
| Đẩy vào người / ca | 1.3 s | 0.7 s | 6.2 s |
| Hỏi thừa / ca | 0.82 | 0.25 | 1.45 |

Đã cài làm `PPOHospital-EngageV3_best.pt`; vòng 10 lưu ở `PPOHospital-EngageV3_round10_45d.pt`. Chưa chạy thử trong Godot.

## Vòng 12: train ngay trong Godot (xoá khoảng cách env Python ↔ Godot)

Vòng 10–11 đạt điểm cao trong env Python mà vào Godot vẫn hời hợt: không chủ động đi tìm, hỏi thừa sau khi giao, chọn
người rồi bỏ. Lý do: env Python khác Godot ở YOLO (box lý tưởng), mặt (chỉ thấy mặt bệnh nhân), NPC (hay tự tới nói),
lượt cảm ơn (2 s so với ~8 s), va chạm, và checkpoint được chọn theo điểm env Python. Vòng 12 dùng Godot làm env.

- **SimClock** (`scripts/sim_clock.gd`, autoload): đồng hồ giờ sim cho mọi hẹn giờ logic (thay `Time.get_ticks_msec`).
  `--lockstep` / `--train-env`: client nào gửi yêu cầu (YOLO trước / sau, STT, TTS, policy) thì giữ frame sau tới khi có
  trả lời ➔ chạy `--fixed-fps 30 --disable-vsync` nhanh hơn thời gian thực mà không lệch giờ. Âm thanh không phát ra loa,
  `finished` hẹn đúng độ dài clip theo giờ sim. Camera robot chỉ render ở frame cần chụp (UPDATE_ONCE).
- **TrainEnv** (`scripts/train_env.gd`): mỗi bước policy gửi kèm `train` = sự kiện (tìm thấy người cần giúp, nhận việc,
  dẫn tới, hỏi thừa, xin đường, quay lại hỏi, bỏ dở, kẹt 45 s, hội thoại bị bỏ, cọ tường) + trạng thái thật (người cần
  giúp, đích chặng, bệnh nhân đang dẫn, người chắn lối). Policy không thấy phần này. Hết ca ➔ nạp lại scene, seed mới.
- **Thưởng** (`src/training/godot_reward.py`): hệ số như env Python + shaping theo đường đi (NavGrid) tới người cần giúp
  gần nhất khi rảnh (chủ động đi tìm) và tới đích chặng khi dẫn; +0.5 lần đầu thấy một người cần giúp trong khung.
- **Trainer** (`src/training/train_godot_v3.py`): server WebSocket; `/train` lấy mẫu hành động + PPO, `/eval` tất định.
  Quan sát dựng bằng đúng `rl_policy_server.PolicyRunner.observe` như lúc chạy demo. Mỗi bản Godot một YOLO server
  (một server phục vụ tuần tự là cổ chai). Checkpoint `_best` chọn theo điểm các ca `/eval` trong Godot.

Tốc độ đo trên máy dev (M-series, 16 GB): 1 bản ~1.4× thời gian thực; 3 train + 1 eval ~1× mỗi bản (GPU dùng chung
cho render, YOLO, PhoWhisper) ➔ ~3 giờ sim train / giờ thật.

    sim_vision/python/.venv/bin/python -m src.training.train_godot_v3 --envs 3 --eval-envs 1 --shift-s 480 --hours 6

Chạy demo với policy train trong Godot: camera trước 10 Hz như lúc train (`run_simulation.py --capture-hz`, mặc định 10
khi `--controller rl`).

**Kết quả vòng 12** (train 6 h: 83 lần cập nhật, 340k bước, từ 11c). Đối chứng trong Godot, cùng seed, 6 ca × 480 s,
policy tất định (`train_godot_v3.py --eval-only`):

| / ca | 11c (env Python) | Godot cập nhật 52 (`_best`) | Godot cập nhật 83 (`_last`) |
|---|---|---|---|
| Giúp được | 1.50 | **2.83** | 2.50 |
| Hỏi thừa | 3.67 | **2.00** | 2.00 |
| Kẹt 45 s | 4.00 | **1.00** | 1.67 |
| Va chạm | 3.50 | **1.33** | 1.67 |
| Điểm Godot | +0.4 (−9.2 … +6.9) | **+25.9** (+12.9 … +32.8) | +20.0 |

Đã cài cập nhật 52 làm `PPOHospital-EngageV3_best.pt` (sha 4718919c…); 11c lưu ở `PPOHospital-EngageV3_round11c_59d.pt`.
Lỗi tìm ra lúc đối chứng: câu "bắt đầu dẫn" cắt loa giữa lúc robot đang trả lời ➔ kẹt RESPOND mãi; đã sửa (hết giờ nói
thì tự kết thúc lượt, dialogue_manager.gd).

## Vòng 13 (2026-12-22): train trên nhiều bản đồ (domain randomization)

**Vì sao.** Vòng 1–12 chỉ train trên một mặt bằng; EXP-01 cho thấy sang bệnh viện mới chỉ giữ được 43% số người giúp được,
EXP-04 train thêm trên cùng bản đồ không khá hơn. Env Python cũng không dùng được bản đồ khác vì ba lỗi:

1. Giới hạn di chuyển viết cứng |x| ≤ 11.6, |z| ≤ 8.6 ➔ trên `hospital_layout_test.json` (dock z = 9.4) robot đứng im, 0 người.
   Sửa: `inside_building()` theo biên của bản đồ đang dùng.
2. `set_active_layout()` không cập nhật `ROBOT_DOCK`, `HOSPITAL_NPCS`, `_DOORS` ở các module đã import tên đó.
3. Thang máy dịch x ± 50 m, chỉ đúng khi thang ở cùng chỗ trên mọi tầng. Sửa: `elevator_exit()`.

Trên bản đồ gốc, kết quả từng ca trước và sau khi sửa giống hệt nhau.

**Thay đổi.** `src/training/layout_gen.py` sinh bệnh viện 3 tầng ngẫu nhiên (kích thước, vị trí phòng, cửa, nội thất, ghế, thang
máy, dock, người đi lại), kiểm tra bằng NavGrid. `train_engage_v3_skills.py --train-maps 256 --val-maps 32`: 75% số ca trên bản đồ
sinh ra, 25% bản đồ gốc; chọn checkpoint theo trung bình điểm bản đồ gốc và 32 bản đồ không train. Bản đồ test không dùng để
train hay chọn. Khởi tạo từ vòng 12, 5000 ca. Đối chứng: cùng lệnh, chỉ bản đồ gốc.

**Kết quả trong env Python** (48 ca × 700 s mỗi ô, cùng seed cho cả ba, seed và bản đồ lạ không dùng khi train / chọn):

| Bản đồ | Chỉ số / ca | Vòng 12 | Đối chứng (1 bản đồ) | Vòng 13 (nhiều bản đồ) |
|---|---|---|---|---|
| Gốc | Giúp được | 4.69 | 5.25 | 5.29 |
| | Va chạm / đẩy người (s) / hỏi thừa | 0.83 / 1.9 / 1.67 | 0.56 / 1.1 / 0.60 | 1.62 / 1.5 / 0.44 |
| Test (`room_test`) | Giúp được | 3.71 | 3.94 | **4.46** |
| | Va chạm / đẩy người (s) / hỏi thừa | 2.98 / 5.6 / 3.27 | 1.52 / 6.5 / 8.81 | 1.77 / 7.0 / 2.42 |
| 48 bản đồ lạ | Giúp được | 3.27 | 4.06 | **4.38** |
| | Va chạm / đẩy người (s) / hỏi thừa | 1.67 / 4.4 / 2.73 | 1.65 / 3.5 / 11.15 | 1.88 / 3.6 / 1.21 |

- Vòng 13 − vòng 12, số người giúp được (bootstrap ghép cặp, 95%): gốc +0.60 [0.21, 1.02], test +0.75 [0.27, 1.27],
  bản đồ lạ +1.10 [0.65, 1.58].
- Vòng 13 − đối chứng: test +0.52 [0.02, 1.04], bản đồ lạ +0.31 [−0.08, 0.73] ➔ một phần tiến bộ là do train thêm; phần do
  nhiều bản đồ rõ nhất ở hỏi thừa (đối chứng hỏi thừa 8.8–11.2 lần / ca khi ra bản đồ lạ).
- Chưa cải thiện: va chạm và đẩy người. Va chạm trên bản đồ gốc tăng 0.83 ➔ 1.62, đẩy người ở bản đồ test 5.6 ➔ 7.0 s.
- Mỗi cấu hình mới train một seed. Bản đồ sinh ra đều là hành lang thẳng, chưa có hành lang chữ L.

**Kết quả trong Godot** (thiết lập EXP-03: T2b, seed 7, 9 ca × 480 s mỗi ô, trung bình; bỏ các ca bị ngắt lúc dừng):

| Bệnh viện | Policy | Điểm (SD) | Giúp được | Thấy | Hỏi thừa | Kẹt | Va chạm |
|---|---|---|---|---|---|---|---|
| Gốc | Vòng 12 (EXP-03) | +15.9 (13.2) | 2.11 | 5.11 | 0.89 | 2.44 | 2.44 |
| | Vòng 13 | +9.3 (16.3) | 2.00 | 6.89 | 2.00 | 3.44 | 2.89 |
| Test | Vòng 12 | +1.2 (16.0) | 2.22 | 5.44 | 7.11 | 2.56 | 4.67 |
| | Vòng 13 | −1.5 (23.5) | 2.22 | 5.56 | 9.67 | 2.22 | 4.00 |

- **Tiến bộ trong Python không chuyển sang Godot.** Chênh lệch điểm: gốc −6.6 [−19.7, 6.0], p = 0.35; test −2.8 [−21.3, 13.9],
  p = 0.79. Số người giúp được: −0.11 và 0.00. 9 ca mỗi ô chỉ phát hiện được chênh lệch lớn.
- Khác biệt duy nhất có p < 0.05 trong 14 phép so: vòng 13 thấy nhiều người hơn trên bệnh viện gốc (+1.78, p = 0.01, chưa hiệu chỉnh so sánh nhiều lần).
- Vòng 13 chưa được fine-tune trong Godot sau khi train lại bằng Python, còn vòng 12 là bản đã fine-tune trong Godot.

- **Điểm nghẽn thấy trong log Godot: đứng yên khi đang dẫn bệnh nhân.** Tính các đoạn ≥ 20 s robot không ra khỏi bán kính 0.6 m
  trong pha `GUIDE_ESCORT`: gốc khoảng 31% (vòng 12) và 33% (vòng 13) thời gian, test 12% và 19%; đoạn dài nhất 368 s.
  Trong các đoạn dài, bệnh nhân thường chỉ cách 0.5–1.5 m và policy tự ra lệnh v ≈ 0. Chưa xác định được nguyên nhân
  (nghi ngờ: ReID nhầm người / mất dấu làm obs báo sai, hoặc robot và bệnh nhân chờ nhau). Số liệu lấy từ log mỗi giây, đọc được 92–97% số dòng.

Checkpoint: `PPOHospital-EngageV3_round13_maps.pt`. Không thay policy chính: `PPOHospital-EngageV3_best.pt` vẫn là vòng 12.
