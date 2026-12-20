extends SceneTree
## Chụp cặp (ảnh camera trước, depth ground truth) để thử thay raycast bằng Depth Anything.
## Robot được đặt ngẫu nhiên ở vị trí đi được trên 3 tầng, hướng ngẫu nhiên, đầu ngang / cúi / ngẩng.
## Mỗi mẫu lưu:
##   NNNN.jpg  ảnh RobotCamera 640x480 (đúng ảnh gửi YOLO)
##   NNNN.json fan = 15 tia depth hiện tại (robot.get_depth_readings, cao 0.35 m, tối đa 4 m)
##             gt  = lưới 80x60 depth z (m) theo camera, bắn tia vật lý qua tâm mỗi ô 8x8 px (-1 = không chạm trong 12 m)
##             cam = chiều cao, góc đầu, fov dọc, kích thước ảnh
## Chạy: godot --path sim_vision/godot -s res://tools/capture_depth_pairs.gd -- --n=400 --out=../../experiments/depth_anything/pairs

const GW: int = 80
const GH: int = 60
const GT_MAX: float = 12.0
const TILTS: Array[float] = [0.0, 0.0, 0.0, -15.0, 15.0]

var _n: int = 400
var _start: int = 0
var _out: String = "../../experiments/depth_anything/pairs"
var _main: Node = null


func _initialize() -> void:
	for a: String in OS.get_cmdline_user_args():
		if a.begins_with("--start="):
			_start = int(a.substr(8))
		elif a.begins_with("--n="):
			_n = int(a.substr(4))
		elif a.begins_with("--out="):
			_out = a.substr(6)
	_main = (load("res://scenes/main.tscn") as PackedScene).instantiate()
	root.add_child(_main)
	_run.call_deferred()


func _run() -> void:
	for i: int in 30:
		await process_frame
	_main.set_process(false)
	_main.set_physics_process(false)
	var ui: Node = _main.get_node_or_null("UI")
	if ui is CanvasLayer:
		(ui as CanvasLayer).visible = false
	var robot: CharacterBody3D = _main.get_node("Robot") as CharacterBody3D
	robot.set_physics_process(false)
	var room: Node3D = _main.get_node("Room") as Node3D
	var cam: Camera3D = robot.get_node(^"CameraViewport/RobotCamera") as Camera3D
	var mount: Node3D = robot.get_node(^"CameraMount") as Node3D
	var vp: SubViewport = robot.get_node(^"CameraViewport") as SubViewport
	var out_abs: String = ProjectSettings.globalize_path("res://").path_join(_out).simplify_path()
	DirAccess.make_dir_recursive_absolute(out_abs)
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	for k: int in _n:
		var fl: int = 1 + k % 3
		var p: Vector3 = room.call("get_patient_spawn_position", fl, rng)
		var tilt: float = TILTS[rng.randi() % TILTS.size()]
		robot.global_position = Vector3(p.x, 0.0, p.z)
		robot.rotation = Vector3(0.0, rng.randf_range(-PI, PI), 0.0)
		robot.set("head_tilt", deg_to_rad(tilt))
		mount.rotation.x = deg_to_rad(tilt)
		for i: int in 3:
			await physics_frame
		cam.global_transform = mount.global_transform
		await physics_frame
		# Ép vẽ thay vì chờ frame_post_draw: macOS ngừng vẽ khi cửa sổ bị che, làm tool treo.
		RenderingServer.force_draw(false)
		RenderingServer.force_draw(false)
		var img: Image = vp.get_texture().get_image()
		robot.set("depth_use_camera", false)
		var fan: PackedFloat32Array = robot.call("get_depth_readings")       # lát LiDAR cũ
		robot.set("depth_use_camera", true)
		var t0: int = Time.get_ticks_usec()
		var fused: PackedFloat32Array = robot.call("get_depth_readings")     # LiDAR + camera
		var fused_us: int = Time.get_ticks_usec() - t0
		var gt: PackedFloat32Array = _gt_grid(robot, cam, vp.size)
		var stem: String = "%04d" % k
		if k < _start:  # cùng seed ➔ cùng chuỗi vị trí; bỏ qua mẫu đã có
			continue
		img.save_jpg(out_abs.path_join(stem + ".jpg"), 0.9)
		var meta := {
			"fan": Array(fan), "fused": Array(fused), "fused_us": fused_us, "gt": Array(gt), "gw": GW, "gh": GH, "floor": fl,
			"cam": {"height": cam.global_position.y - robot.global_position.y, "tilt_deg": tilt, "fov_v": cam.fov,
					"w": vp.size.x, "h": vp.size.y},
			"robot": [robot.global_position.x, robot.global_position.z, robot.rotation.y],
		}
		var f := FileAccess.open(out_abs.path_join(stem + ".json"), FileAccess.WRITE)
		f.store_string(JSON.stringify(meta))
		f.close()
		if k % 50 == 0:
			print("captured ", k, "/", _n)
	print("done ", out_abs)
	quit(0)


## z-depth (m, dọc trục nhìn camera) ở tâm mỗi ô 8x8 px, từ va chạm vật lý (cùng collider mà raycast thấy).
func _gt_grid(robot: CharacterBody3D, cam: Camera3D, size: Vector2i) -> PackedFloat32Array:
	var space: PhysicsDirectSpaceState3D = robot.get_world_3d().direct_space_state
	var inv: Transform3D = cam.global_transform.affine_inverse()
	var out := PackedFloat32Array()
	out.resize(GW * GH)
	for j: int in GH:
		for i: int in GW:
			var px := Vector2((i + 0.5) * size.x / GW, (j + 0.5) * size.y / GH)
			var o: Vector3 = cam.project_ray_origin(px)
			var d: Vector3 = cam.project_ray_normal(px)
			var q := PhysicsRayQueryParameters3D.create(o, o + d * GT_MAX)
			q.exclude = [robot.get_rid()]
			var hit: Dictionary = space.intersect_ray(q)
			out[j * GW + i] = -(inv * (hit["position"] as Vector3)).z if not hit.is_empty() else -1.0
	return out
