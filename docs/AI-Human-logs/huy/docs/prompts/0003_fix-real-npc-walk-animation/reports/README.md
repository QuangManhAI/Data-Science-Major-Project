# Report — 0003_fix-real-npc-walk-animation

- **Ngày hoàn tất:** 2026-12-05
- **Mục tiêu:** Khắc phục hoạt ảnh đi bộ bất thường trong [`bad_walk_animation.mp4`](../../../../feat/use-exist-npc/error/bad_walk_animation.mp4) bằng cách **retarget trực tiếp dữ liệu motion-capture thật của NPC cũ (`Rocketbox`)** sang 3 NPC người thật (`RealVisitor_01..03`, nguồn `HSRD-100`), gỡ tình trạng cứng tay / bước robot và kẹt đường trong `room.tscn`.

## 1. Phân tích nguyên nhân từ video lỗi (`bad_walk_animation.mp4`)

Sau khi trích xuất và soi cận cảnh các khung hình từ video (`669 frames @ 60fps`, `11.15s`, `2560×1440`), xác định đúng 3 lỗi:
1. **Tay đông cứng sát thân** trên cả 3 NPC thật do bản rig `0002` tách tay bằng BFS thuần trên mesh mặc áo tay dài/len chạm thân nên `arm_verts = 0`.
2. **Dáng đi cứng kiểu sóng sin** (`0.533s`, 16 khung tự sinh) thay vì dùng animation mocap thật của các NPC Rocketbox cũ (`m_walk_neutral.fbx`: `33f @ 30fps = 1.10s`, được hiệu chuẩn khớp 1:1 với `Human.WALK_ANIM_SPEED = 1.40 m/s` trong `HospitalNpc._update_locomotion()`).
3. **`RealVisitor_02` (`HSR0081`) bị kẹt** khi waypoint cũ `(1.4, 2.5)` cắt ngang khu ghế chờ / vùng đứng của `Patient_03` và `Patient_06`.

Chi tiết lỗi và cách sửa được ghi tại [error/README.md](../error/README.md).

## 2. Thay đổi đã thực hiện

1. **Nâng cấp pipeline retarget & skinning bằng Blender 5.3 (`src/experiments/real_npc_bench/rig_hsrd_walk.py`):**
   - **Standing-Neutral Relative World Delta Mocap Retargeting:** Đọc trực tiếp chuyển động thật từ `sim_vision/godot/assets/models/human_m06/anims/m_walk_neutral.fbx` (`walk`, `33f @ 30fps = 1.10s`) và `f_idle_neutral_01.fbx` / `m_idle_neutral_01.fbx` (`idle`, `120f @ 30fps = 4.00s`). Thay vì áp góc xoay tuyệt đối từ T-pose (gây xoắn vai/cổ trên scan buông tay), tính delta thế giới tương đối so với khung đứng thả lỏng của Rocketbox (`dR_world = R_rbx(fr) @ R_rbx_stand^(-1)`), giữ `90–100%` mocap tay/chân, giảm nhẹ biên độ cổ/xương đòn (`0.25–0.30`) để giữ nguyên nét khuôn mặt thật, triệt trôi `XZ` và khóa chạm sàn `min_z = 0.000` ở mọi khung hình.
   - **Hybrid Proxy Geodesic Bone Heat + Zero-Orphan Surgical Guards:** Tự động tính Bone Heat (`ARMATURE_AUTO`) trên proxy 12k tam giác đã hàn kín rồi `DATA_TRANSFER` sang mesh gốc 50k đỉnh, kết hợp lọc bảo vệ topo BFS dưới háng (tách tuyệt đối 2 chân/giày không dính chéo), khóa đầu/cổ và lõi thân. Kết quả phủ trọng số `99.9–100%`, khôi phục hoàn toàn phần tay vung tự nhiên (`arm_verts = 14,344 / 11,934 / 13,751`).
   - Xuất lại 3 file `.glb` và reimport sạch vào Godot:
     - `sim_vision/godot/assets/models/hsrd100_samples/HSR0028-Body-058/HSR0028-Body-058.glb` (11.29 MB — `walk` `1.10s`, `idle` `4.00s`)
     - `sim_vision/godot/assets/models/hsrd100_samples/HSR0081-Body-020/HSR0081-Body-020.glb` (12.03 MB — `walk` `1.10s`, `idle` `4.00s`)
     - `sim_vision/godot/assets/models/hsrd100_samples/HSR0023-Body-029/HSR0023-Body-029.glb` (11.38 MB — `walk` `1.10s`, `idle` `4.00s`)
2. **Mở làn di chuyển sạch va chạm trong `sim_vision/godot/scenes/room.tscn` (dòng 1223–1239):**
   - `RealVisitor_01` (`HSR0028`): `(-0.9, 6.2) → (-0.9, 2.6) → (-0.1, 2.6) → (-0.1, 6.2)`
   - `RealVisitor_02` (`HSR0081`): `(0.85, 2.6) ↔ (0.85, 6.2)` (tránh hẳn cụm `Patient_03/06`)
   - `RealVisitor_03` (`HSR0023`): `(-6.5, 0.85) → (1.1, 0.85) → (1.1, -0.15) → (-6.5, -0.15)`
3. **Bổ sung kiểm tra tự động trong `sim_vision/godot/tests/test_room.gd` (dòng 360–388):**
   - Kiểm tra cả 3 `RealVisitor_01..03` đều tải clip mocap `walk` dài `0.9–1.3s` (`1.10s`), `idle` dài `3.5–4.5s` (`4.00s`), có track bone tay (`Arm`) tránh đông cứng tay, và đi tuần tiến mượt `> 1.0m` không bị kẹt.

## 3. Kiểm chứng trực tiếp trong Godot & kết quả Test

- **Ảnh chụp trực tiếp trong scene `room.tscn` khi cả 3 NPC đang bước đi bằng mocap Rocketbox:**

![Live Godot Mocap Walk Verification](../images/godot_mocap_walk_verify.jpg)

- **Kiểm tra chạy thực tế trong Godot:** Cả 3 đều chạy `cur=walk`, `walk_len=1.100s`, `idle_len=4.000s`, di chuyển đều `1.06m` không kẹt, tay và chân vung đối pha tự nhiên, bàn chân bám sàn, khuôn mặt thật không méo.
- **Toàn bộ bộ test GUT (`sim_vision/godot`):** **257/257 tests passed** (`22 scripts`, `20,727 asserts`, `0 failures`, `74.862s`, bao gồm `test_room.gd` `24/24 passed`).
