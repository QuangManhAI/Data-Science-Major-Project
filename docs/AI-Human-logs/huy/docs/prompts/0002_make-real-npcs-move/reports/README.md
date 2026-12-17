# Report — 0002_make-real-npcs-move

- **Ngày hoàn tất:** 2026-12-05
- **Mục tiêu:** Làm cho 3 NPC người thật (`RealVisitor_01..03`, nguồn `HSRD-100`) trong `room.tscn` bước đi thực sự bằng khung xương + animation `walk`/`idle` tự nhiên thay vì đứng yên.

## Thay đổi đã thực hiện

1. **Auto-rig khung xương 22 bone + tạo animation `idle` & `walk` tự nhiên bằng Blender 5.3:**
   - Script: `src/experiments/real_npc_bench/rig_hsrd_walk.py`
   - Tách thành phần liên thông topo (BFS) dưới háng giúp 2 chân/giày không kéo dính nhau; giữ nguyên cổ/vai/khuôn mặt thật (0 biến dạng cho `SFace`/`YuNet`); khóa bàn chân chạm sàn `z = 0.000` từng khung hình; căn chu kỳ `walk` = `16f @ 30fps (0.533s)` khớp `HospitalNpc.walk_anim_scale(0.55 m/s)` (`1.36s/chu kỳ 2 bước`).
   - Đã xuất lại và import 0 lỗi 3 file `.glb` vào Godot:
     - `sim_vision/godot/assets/models/hsrd100_samples/HSR0028-Body-058/HSR0028-Body-058.glb` (11.24 MB, 22 bones, `idle` + `walk`)
     - `sim_vision/godot/assets/models/hsrd100_samples/HSR0081-Body-020/HSR0081-Body-020.glb` (11.98 MB, 22 bones, `idle` + `walk`)
     - `sim_vision/godot/assets/models/hsrd100_samples/HSR0023-Body-029/HSR0023-Body-029.glb` (11.33 MB, 22 bones, `idle` + `walk`)
2. **Bật di chuyển & lộ trình đi tuần không va chạm trong Godot:**
   - Cập nhật `walks = true`, `walk_speed = 0.55`, `pardon_enabled = true` trên `npc_real_hsr028.tscn`, `npc_real_hsr081.tscn`, `npc_real_hsr023.tscn`.
   - Gắn `waypoints` sạch tại `sim_vision/godot/scenes/room.tscn`:
     - `RealVisitor_01` (`HSR0028`): đi tuần sảnh tây `(-1.6, 6.2) → (-1.6, 2.5) → (-0.4, 2.5) → (-0.4, 6.2)`
     - `RealVisitor_02` (`HSR0081`): đi tuần sảnh đông `(1.4, 6.2) → (1.4, 2.5) → (0.5, 2.5) → (0.5, 6.2)`
     - `RealVisitor_03` (`HSR0023`): đi tuần ngay hành lang chính trước mặt robot `(-6.5, 0.85) → (2.2, 0.85) → (2.2, -0.25) → (-6.5, -0.25)`
3. **Kiểm chứng:**
   - Kiểm tra trực quan 12 khung hình (Idle + Walk Front + Walk Side L/R): ![Walk verification](../images/real_npcs_walk_verify.jpg)
   - Bổ sung test `test_real_visitors_are_rigged_and_walk_in_hospital` trong `sim_vision/godot/tests/test_room.gd`.
   - Chạy trọn bộ GUT: **257/257 tests passing** (22 scripts, 20,715 asserts, 0 failures).
