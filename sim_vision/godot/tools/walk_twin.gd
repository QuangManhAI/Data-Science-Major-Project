extends SceneTree
## Xem digital twin đi lại trong hành lang (camera bám theo, vòng quanh chậm), tự thoát sau SECONDS giây.
## Tự di chuyển + phát human/walk (chạy -s không có autoload SimClock ➔ script Human không chạy).
##   godot --path sim_vision/godot -s tools/walk_twin.gd -- [look=patient_m02] [seconds=60]
const X0: float = 2.0
const X1: float = 8.0
const Z: float = -1.35
const SPEED: float = 1.1             # m/s; clip walk gốc tiến 1.40 m/s
var _p: Node3D
var _anim: AnimationPlayer
var _cam: Camera3D
var _t: float = 0.0
var _secs: float = 60.0
var _dir: float = 1.0
var _turn: float = 0.0               # thời gian còn đứng quay đầu ở mút
var _shots: String = ""              # thư mục: chụp nhìn ngang mỗi 0.2 s (kiểm tra), thay camera vòng
var _next_shot: float = 1.0
var _n_shot: int = 0

func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var look: String = args[0] if args.size() > 0 else "patient_m02"
	_secs = float(args[1]) if args.size() > 1 else 60.0
	_shots = args[2] if args.size() > 2 else ""
	var root3d := Node3D.new()
	get_root().add_child(root3d)
	var room: Node3D = (load("res://scenes/room.tscn") as PackedScene).instantiate()
	root3d.add_child(room)
	_p = (load("res://scenes/human.tscn") as PackedScene).instantiate()
	root3d.add_child(_p)
	_p.set_physics_process(false)
	_p.set_process(false)
	_p.global_position = Vector3(X0, 0, Z)
	_cam = Camera3D.new()
	_cam.fov = 50.0
	root3d.add_child(_cam)
	_cam.current = true
	for i: int in 3:
		await process_frame
	NpcFace.attach_body_scan(_p, look)
	NpcFace.attach_3d(_p, look, NpcFace.HEADS_SCAN_DIR, true)
	_anim = _p.get_node(^"AnimationPlayer") as AnimationPlayer
	_anim.play(&"human/walk")
	_anim.speed_scale = SPEED / 1.40
	process_frame.connect(_tick)

func _tick() -> void:
	var dt: float = minf(1.0 / maxf(Engine.get_frames_per_second(), 1.0), 0.05)
	_t += dt
	if _turn > 0.0:
		_turn -= dt
		if _turn <= 0.0:
			_dir = -_dir
			_anim.play(&"human/walk")
			_anim.speed_scale = SPEED / 1.40
	else:
		var x: float = _p.global_position.x + _dir * SPEED * dt
		if x > X1 or x < X0:
			x = clampf(x, X0, X1)
			_turn = 1.0
			_anim.play(&"human/idle")
			_anim.speed_scale = 1.0
		_p.global_position.x = x
	_p.rotation.y = deg_to_rad(90.0 if _dir > 0.0 else -90.0)    # NPC nhìn +Z khi yaw 0
	var a: float = _t * TAU / 20.0                                  # vòng quanh người mỗi 20 s
	var c: Vector3 = _p.global_position + Vector3(0, 1.0, 0)
	var off := Vector3(cos(a) * 2.6, 0.3, sin(a) * 1.0)
	if _shots != "":
		_cam.fov = 85.0
		off = Vector3(0.0, -0.1, 1.15)                              # nhìn ngang, sát tường đối diện
	_cam.global_position = c + off
	_cam.look_at(c)
	if _shots != "" and _t >= _next_shot:
		_next_shot += 0.2
		RenderingServer.force_draw(false)
		get_root().get_texture().get_image().save_png(_shots.path_join("t_%02d.png" % _n_shot))
		_n_shot += 1
	if _t > _secs:
		quit()
