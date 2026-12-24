class_name Robot
extends CharacterBody3D
## Robot differential drive (G5). Hướng trước là −Z cục bộ.
## omega > 0 ➔ quay trái (ngược chiều kim đồng hồ nhìn từ trên xuống), đúng Mục 2.4.
## Trang bị cảm biến: Camera RGB trước, FrontRay (0.8m), và LiDAR 2D 17 tia (200°, tầm xa 6.0 m) cho RL.

const LIDAR_NUM_RAYS: int = 17
const LIDAR_FOV_DEG: float = 200.0
const LIDAR_MAX_RANGE: float = 6.0
const LIDAR_HEIGHT_Y: float = 0.35

@export var enable_legacy_lidar: bool = false

var _v: float = 0.0
var _omega: float = 0.0
var _lidar_rays: Array[RayCast3D] = []
var _depth_rays: Array[RayCast3D] = []
## Người đang được theo dõi (bệnh nhân mục tiêu / đang dẫn): pixel depth trong box YOLO của họ bị che,
## vì họ là mục tiêu chứ không phải vật cản (khớp HospitalPureVisionV2Env.depth_rays).
var depth_ignore: CollisionObject3D = null
## Tay giao tiếp (chỉ hướng / vẫy), xem robot_arms.gd.
var arms: RobotArms = null

## Đầu ngẩng / cúi (RL V3, docs/RL_V3_DESIGN.md): camera trước ngẩng theo đầu. Khớp HospitalEngageV3Env:
## −15° (cúi) .. +30° (ngẩng), tối đa 60°/s. head_tilt > 0 là ngẩng lên.
const HEAD_TILT_DOWN: float = deg_to_rad(15.0)
const HEAD_TILT_UP: float = deg_to_rad(30.0)
const HEAD_TILT_RATE: float = deg_to_rad(60.0)
var head_tilt: float = 0.0
var head_tilt_target: float = 0.0

# Depth vật cản cho RL = LiDAR 2D + camera RGB-D gộp lại (lấy khoảng cách gần nhất), quyết định 2026-12-18.
# 15 hướng ngang trong HFOV camera, tầm 4 m; khớp DEPTH_* trong src/training/hospital_env_pure_vision_v2.py
#  - LiDAR: một mặt phẳng ở LIDAR_HEIGHT_Y, thấy vật thấp sát robot (camera không thấy).
#  - Camera: tia theo đúng vùng nhìn của camera trước (cao 1.2 m, nghiêng theo head_tilt), chỉ tính điểm cao
#    DEPTH_CAM_MIN_H..DEPTH_CAM_MAX_H so với sàn (bỏ sàn, trần) ➔ thấy mặt bàn, vật nhô ra mà lát LiDAR bỏ sót.
const DEPTH_NUM_RAYS: int = 15
const DEPTH_HFOV_DEG: float = 86.4
const DEPTH_MAX_RANGE: float = 4.0
const DEPTH_CAM_VFOV_DEG: float = 70.0       # = fov của RobotCamera
const DEPTH_CAM_ROWS: int = 24               # số tia dọc (~2.9° / tia: vật 0.25 m ở 2.5 m không lọt giữa hai tia)
const DEPTH_CAM_SUBCOLS: int = 4             # số tia ngang mỗi nêm, gồm cả hai mép (vật ở ranh giới hai nêm không lọt)
const DEPTH_CAM_MIN_H: float = 0.08
const DEPTH_CAM_MAX_H: float = 1.5
## Tắt để quay về depth cũ (chỉ một lát 0.35 m), dùng khi so sánh.
@export var depth_use_camera: bool = true

var v: float:
	get:
		return _v
	set(val):
		set_command(val, _omega)

var omega: float:
	get:
		return _omega
	set(val):
		set_command(_v, val)


@onready var _viewport: SubViewport = $CameraViewport
## Camera sau (docs/UPGRADE_HRI_PLAN.md D): chỉ để thấy bệnh nhân đi phía sau / tụt lại khi dẫn đường.
## Không đưa vào policy RL (policy train với camera trước). Tắt render khi không dẫn đường.
@onready var _rear_viewport: SubViewport = $RearViewport
@onready var _front_ray: RayCast3D = $FrontRay


func _ready() -> void:
	if "--depth-legacy" in OS.get_cmdline_user_args():  # A/B: depth cũ chỉ một lát LiDAR (run_simulation --depth-legacy)
		depth_use_camera = false
	print("[Depth] mode=%s" % ("lidar+camera" if depth_use_camera else "legacy lidar slice"))
	_viewport.size = Vector2i(Config.IMG_W, Config.IMG_H)
	_rear_viewport.size = Vector2i(Config.IMG_W, Config.IMG_H)
	if enable_legacy_lidar:
		_setup_lidar_fan()
	_setup_depth_fan()
	_setup_arms()


func _setup_arms() -> void:
	if arms != null:
		return
	arms = RobotArms.new()
	add_child(arms)
	# Camera robot (ảnh cho YOLO) không render tay của chính nó.
	for c: Node in [_viewport.get_node_or_null(^"RobotCamera"), _rear_viewport.get_node_or_null(^"RearCamera")]:
		if c is Camera3D:
			(c as Camera3D).cull_mask &= ~RobotArms.VISUAL_LAYER
			RenderLayers.setup_robot_camera(c as Camera3D)


func _setup_lidar_fan() -> void:
	if not _lidar_rays.is_empty():
		return
	var holder := Node3D.new()
	holder.name = "LidarFan"
	holder.position = Vector3(0.0, LIDAR_HEIGHT_Y, 0.0)
	add_child(holder)
	for i: int in LIDAR_NUM_RAYS:
		var frac: float = float(i) / float(LIDAR_NUM_RAYS - 1) - 0.5  # [-0.5, +0.5]
		var angle_rad: float = deg_to_rad(frac * LIDAR_FOV_DEG)
		var ray := RayCast3D.new()
		ray.name = "LidarRay_%02d" % i
		# Hướng trước cục bộ là -Z; góc dương quay sang phải, góc âm sang trái (quét từ trái sang phải)
		ray.target_position = Vector3(sin(angle_rad) * LIDAR_MAX_RANGE, 0.0, -cos(angle_rad) * LIDAR_MAX_RANGE)
		ray.enabled = true
		ray.add_exception(self)
		holder.add_child(ray)
		_lidar_rays.append(ray)


func _setup_depth_fan() -> void:
	if not _depth_rays.is_empty():
		return
	var holder := Node3D.new()
	holder.name = "DepthFan"
	holder.position = Vector3(0.0, LIDAR_HEIGHT_Y, 0.0)
	add_child(holder)
	for i: int in DEPTH_NUM_RAYS:
		var frac: float = float(i) / float(DEPTH_NUM_RAYS - 1) - 0.5  # trái -> phải
		var angle_rad: float = deg_to_rad(frac * DEPTH_HFOV_DEG)
		var ray := RayCast3D.new()
		ray.name = "DepthRay_%02d" % i
		ray.target_position = Vector3(sin(angle_rad) * DEPTH_MAX_RANGE, 0.0, -cos(angle_rad) * DEPTH_MAX_RANGE)
		ray.enabled = true
		ray.add_exception(self)
		holder.add_child(ray)
		_depth_rays.append(ray)


## 15 khoảng cách depth (m, trái -> phải, tối đa 4.0 m), bỏ qua `depth_ignore`.
func get_depth_readings() -> PackedFloat32Array:
	if _depth_rays.is_empty():
		_setup_depth_fan()
	var out := PackedFloat32Array()
	out.resize(DEPTH_NUM_RAYS)
	for i: int in DEPTH_NUM_RAYS:
		var ray: RayCast3D = _depth_rays[i]
		ray.clear_exceptions()
		ray.add_exception(self)
		if depth_ignore != null and is_instance_valid(depth_ignore):
			ray.add_exception(depth_ignore)
		ray.force_raycast_update()
		out[i] = ray.global_position.distance_to(ray.get_collision_point()) if ray.is_colliding() else DEPTH_MAX_RANGE
	if depth_use_camera:
		var cam: PackedFloat32Array = get_camera_depth_readings()
		for i: int in DEPTH_NUM_RAYS:
			out[i] = minf(out[i], cam[i])
	return out


## Phần camera của depth: với mỗi hướng i (nêm ±step/2 quanh tia LiDAR thứ i), khoảng cách ngang gần nhất
## (tính từ tâm robot) tới điểm vật cản mà camera trước thấy trong dải cao DEPTH_CAM_MIN_H..MAX_H.
## Gọi trong _physics_process (truy vấn vật lý trực tiếp).
func get_camera_depth_readings() -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(DEPTH_NUM_RAYS)
	out.fill(DEPTH_MAX_RANGE)
	var space: PhysicsDirectSpaceState3D = get_world_3d().direct_space_state
	var mount := get_node_or_null(^"CameraMount") as Node3D
	var origin: Vector3 = mount.global_position if mount != null else global_position + Vector3(0.0, 1.2, 0.0)
	var exclude: Array[RID] = [get_rid()]
	if depth_ignore != null and is_instance_valid(depth_ignore):
		exclude.append(depth_ignore.get_rid())
	var center := Vector2(global_position.x, global_position.z)
	var floor_y: float = global_position.y
	var half_h: float = deg_to_rad(DEPTH_HFOV_DEG) * 0.5
	var step: float = 2.0 * half_h / (DEPTH_NUM_RAYS - 1)   # cùng góc với 15 tia LiDAR (hai đầu ở ±43.2°)
	var half_v: float = deg_to_rad(DEPTH_CAM_VFOV_DEG) * 0.5
	var q := PhysicsRayQueryParameters3D.new()
	q.exclude = exclude
	for i: int in DEPTH_NUM_RAYS:
		for s: int in DEPTH_CAM_SUBCOLS:
			var az: float = clampf(-half_h + step * (i - 0.5 + float(s) / (DEPTH_CAM_SUBCOLS - 1)), -half_h, half_h)
			for r: int in DEPTH_CAM_ROWS:
				var el: float = head_tilt - half_v + 2.0 * half_v * (r + 0.5) / DEPTH_CAM_ROWS
				var cos_el: float = cos(el)
				if cos_el < 0.1:
					continue
				# hướng trong hệ robot (trước = −Z), rồi quay theo robot
				var dir_local := Vector3(sin(az) * cos_el, sin(el), -cos(az) * cos_el)
				q.from = origin
				q.to = origin + global_basis * dir_local * ((DEPTH_MAX_RANGE + 0.3) / cos_el)
				var hit: Dictionary = space.intersect_ray(q)
				if hit.is_empty():
					continue
				var p: Vector3 = hit["position"]
				var h: float = p.y - floor_y
				if h < DEPTH_CAM_MIN_H or h > DEPTH_CAM_MAX_H:
					continue
				out[i] = minf(out[i], minf(DEPTH_MAX_RANGE, center.distance_to(Vector2(p.x, p.z))))
	return out


## Trả mảng 17 giá trị khoảng cách LiDAR đã chuẩn hóa về [0.0, 1.0] (1.0 = không chạm trong tầm 6.0m).
func get_lidar_readings() -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(LIDAR_NUM_RAYS)
	if not enable_legacy_lidar:
		out.fill(1.0)
		return out
	if _lidar_rays.is_empty():
		_setup_lidar_fan()
	for i: int in LIDAR_NUM_RAYS:
		var ray: RayCast3D = _lidar_rays[i]
		ray.force_raycast_update()
		if not ray.is_colliding():
			out[i] = 1.0
		else:
			var dist: float = ray.global_position.distance_to(ray.get_collision_point())
			out[i] = clampf(dist / LIDAR_MAX_RANGE, 0.0, 1.0)
	return out


## Khoảng cách nhỏ nhất (m) từ mảng LiDAR 17 tia.
func min_lidar_distance() -> float:
	var readings: PackedFloat32Array = get_lidar_readings()
	var min_norm: float = 1.0
	for v: float in readings:
		min_norm = minf(min_norm, v)
	return min_norm * LIDAR_MAX_RANGE


## Nhận lệnh vận tốc; v kẹp về [0, V_MAX], omega kẹp về [-OMEGA_MAX, OMEGA_MAX].
func set_command(v: float, omega: float) -> void:
	var c: Vector2 = Robot.clamp_command(v, omega)
	_v = c.x
	_omega = c.y


func get_command() -> Vector2:
	return Vector2(_v, _omega)


func get_camera_viewport() -> SubViewport:
	return get_node(^"CameraViewport") as SubViewport  # dùng được cả trước _ready


func get_rear_viewport() -> SubViewport:
	return get_node(^"RearViewport") as SubViewport


func get_rear_camera() -> Camera3D:
	return get_node(^"RearViewport/RearCamera") as Camera3D


## Lockstep (train trong Godot): camera không render mỗi frame; VisionClient xin render đúng frame cần chụp (UPDATE_ONCE).
var _rear_on: bool = false


func set_rear_camera_enabled(on: bool) -> void:
	_rear_on = on
	if SimClock.lockstep:
		return
	get_rear_viewport().render_target_update_mode = SubViewport.UPDATE_ALWAYS if on else SubViewport.UPDATE_DISABLED


func is_rear_camera_enabled() -> bool:
	return _rear_on


## Khoảng cách từ đầu raycast phía trước tới vật cản; không chạm ➔ INF.
func front_obstacle_distance() -> float:
	_front_ray.force_raycast_update()
	if not _front_ray.is_colliding():
		return INF
	return _front_ray.global_position.distance_to(_front_ray.get_collision_point())


## Mục tiêu góc đầu từ hành động chuẩn hoá a ∈ [−1, 1] (a > 0 ngẩng tới 30°, a < 0 cúi tới 15°).
func set_head_tilt_action(a: float) -> void:
	a = clampf(a, -1.0, 1.0)
	head_tilt_target = a * (HEAD_TILT_UP if a > 0.0 else HEAD_TILT_DOWN)


## Góc đầu chuẩn hoá như quan sát V3: −1 = cúi 15°, 0 = ngang, 1 = ngẩng 30°.
func get_head_tilt_norm() -> float:
	return head_tilt / HEAD_TILT_UP if head_tilt >= 0.0 else head_tilt / HEAD_TILT_DOWN


func _apply_head_tilt(delta: float) -> void:
	var step: float = HEAD_TILT_RATE * delta
	head_tilt = clampf(head_tilt + clampf(head_tilt_target - head_tilt, -step, step), -HEAD_TILT_DOWN, HEAD_TILT_UP)
	var head := get_node_or_null(^"Head") as Node3D
	if head != null:
		head.rotation.x = head_tilt
	var mount := get_node_or_null(^"CameraMount") as Node3D
	if mount != null:
		mount.rotation.x = head_tilt          # +X: camera nhìn −Z ngẩng lên


func _physics_process(delta: float) -> void:
	_apply_head_tilt(delta)
	# Không còn thao tác "lùi + xoay" hardcode khi kẹt (D-071): policy V2 thấy tường/vật cản qua depth
	# và tự xoay tại chỗ (v = 0, omega != 0) giống hệt môi trường huấn luyện.
	rotation.y += _omega * delta
	var forward: Vector3 = -global_transform.basis.z
	velocity = Vector3(forward.x, 0.0, forward.z).normalized() * _v
	move_and_slide()


static func clamp_command(v: float, omega: float) -> Vector2:
	return Vector2(clampf(v, 0.0, Config.V_MAX), clampf(omega, -Config.OMEGA_MAX, Config.OMEGA_MAX))
