# Error & Fix Log — 0002_make-real-npcs-move

| STT | Lỗi phát hiện | Nguyên nhân | Cách khắc phục | Trạng thái |
|---:|---|---|---|---|
| 1 | `Operator bpy.ops.object.vertex_group_smooth.poll() failed` trong Blender 5.3 | Toán tử làm mượt weight yêu cầu đang ở chế độ `WEIGHT_PAINT` | Chuyển `mode_set(mode="WEIGHT_PAINT")` trước khi smooth/limit/normalize rồi về `OBJECT` | Đã sửa |
| 2 | Xoắn vai/cổ khi thử retarget tuyệt đối từ T-pose Rocketbox lên scan người thật | Scan thật đang buông tay tự nhiên và nghiêng đầu nhẹ; áp ma trận xoay tuyệt đối từ T-pose làm gập vùng cổ/vai | Giữ nguyên cổ/đầu/xương đòn trung tính (`0°`), dùng chu kỳ bước đi sinh cơ học tương đối ngay quanh dáng thật của scan | Đã sửa & kiểm chứng qua ảnh |
| 3 | Kéo nhọn 1 mũi giày (`HSR0028`) và gấu quần (`HSR0023`) + bẻ ngược đầu gối ở bản thử đầu | (a) Ngược dấu quy tắc bàn tay phải quanh trục `+X` trong Blender; (b) tách chân bằng mặt phẳng `X` khiến vài đỉnh gấu quần/giày bị gán sang chân đối diện hoặc về `Hips` | Đảo đúng dấu sinh cơ học (`+rx` gập gối về sau, `-rx` vung chân ra trước) và dùng **thành phần liên thông topo (BFS)** dưới háng để tách chân tuyệt đối sạch 100% | Đã sửa & kiểm chứng 12 khung hình |
| 4 | Nhịp bước ban đầu có nguy cơ chậm như quay chậm trong Godot | `HospitalNpc._update_locomotion` chia tốc độ theo `WALK_ANIM_SPEED = 1.40 m/s` (`speed_scale ≈ 0.39` tại `0.55 m/s`) | Căn độ dài clip `walk` về `16 frames @ 30fps (0.533s)` → vào Godot ở `0.55 m/s` chạy đúng `1.36s/chu kỳ 2 bước` khớp bước chân thật | Đã sửa |
