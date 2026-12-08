extends Node3D
## Công cụ kiểm tra & căn chỉnh thủ công trực quan Digital Twin trong Godot (chuột / trackpad Mac + thanh trượt real-time):
## - Chuột trái kéo: xoay camera 360° mọi góc (ngang + dọc).
## - Giữ Shift + kéo chuột trái (hoặc chuột phải kéo): dịch tâm nhìn lên/xuống/trái/phải.
## - Lăn chuột / pinch trackpad: zoom sát tới 20 cm để soi từng mm cổ, bàn tay, sườn áo.
## - Cột trái: nút chuyển nhanh góc nhìn, tua từng frame animation (idle/walk), bật lưới Wireframe,
##   và thanh trượt chỉnh thủ công Đầu–Cổ (Tỉ lệ, Dịch X/Y/Z mm, Gật/Quay/Nghiêng °, Màu da cổ) + nút Lưu JSON.
## Chạy: godot --path sim_vision/godot --resolution 1440x900 res://tools/inspect_body.tscn -- [npc]

const SCENES: Dictionary = {
	"patient_m02": "res://scenes/props/npc_patient_m02.tscn",
	"patient_m05": "res://scenes/props/npc_patient_m05.tscn",
	"human_m06": "res://scenes/human.tscn",
}
const PERSON_POS: Vector3 = Vector3(-3.0, 0.0, 0.0)

var _look: String = "patient_m02"
var _person: Node3D
var _body_mi: MeshInstance3D
var _ap: AnimationPlayer
var _idle_anim: StringName = &""
var _walk_anim: StringName = &""
var _cur_anim: StringName = &""
var _playing: bool = false

var _cam: Camera3D
var _target: Vector3 = PERSON_POS + Vector3(0.0, 1.05, 0.0)
var _yaw_deg: float = 0.0
var _pitch_deg: float = 6.0
var _dist: float = 2.2
var _dragging_orbit: bool = false
var _dragging_pan: bool = false
var _wireframe: bool = false

var _base_head_xf: Transform3D = Transform3D.IDENTITY
var _base_ratio: Vector3 = Vector3.ONE
var _scale_pct: float = 100.0
var _off_mm: Vector3 = Vector3.ZERO
var _rot_deg: Vector3 = Vector3.ZERO
var _tint_mul: Vector3 = Vector3.ONE
var _rebuild_queued: bool = false

var _anim_slider: HSlider
var _status_lbl: Label
var _sliders: Dictionary = {}


func _ready() -> void:
	RenderingServer.set_debug_generate_wireframes(true)
	var args: PackedStringArray = OS.get_cmdline_user_args()
	if args.size() > 0 and SCENES.has(args[0]):
		_look = args[0]

	DisplayServer.window_set_title("Antigravity Interactive Studio — %s" % _look)
	DisplayServer.window_move_to_foreground()

	var room: Node3D = (load("res://scenes/room.tscn") as PackedScene).instantiate()
	add_child(room)
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn != null:
		for c: Node in furn.get_children():
			if c is HospitalNpc:
				c.queue_free()

	_cam = Camera3D.new()
	_cam.fov = 45.0
	_cam.near = 0.02
	add_child(_cam)
	_cam.current = true

	var key_light := DirectionalLight3D.new()
	key_light.light_energy = 0.5
	key_light.shadow_enabled = false
	add_child(key_light)
	key_light.global_position = PERSON_POS + Vector3(2.8, 2.2, 1.5)
	key_light.look_at(PERSON_POS + Vector3(0.0, 1.2, 0.0), Vector3.UP)

	_person = (load(SCENES[_look]) as PackedScene).instantiate()
	for k: String in ["can_speak", "is_seated", "walks"]:
		if k in _person:
			_person.set(k, false)
	add_child(_person)
	_person.global_position = PERSON_POS
	_person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)
	_person.set_physics_process(false)

	await get_tree().process_frame
	await get_tree().process_frame
	_body_mi = NpcFace.attach_body_scan(_person, _look)
	if _body_mi != null and _body_mi.has_meta("neck_seam"):
		var sd: Dictionary = _body_mi.get_meta("neck_seam")
		if sd.has("head_xf"):
			_base_head_xf = NpcFace._xf12(sd["head_xf"])
		if sd.has("neck_color_ratio"):
			var r: Array = sd["neck_color_ratio"]
			_base_ratio = Vector3(float(r[0]), float(r[1]), float(r[2]))
	NpcFace.attach_3d(_person, _look, NpcFace.HEADS_SCAN_DIR, true)

	var anims: Array[Node] = _person.find_children("*", "AnimationPlayer", true, false)
	for n: Node in anims:
		var cand := n as AnimationPlayer
		var idle_c: StringName = &""
		var walk_c: StringName = &""
		for a: StringName in cand.get_animation_list():
			if String(a).ends_with("idle"):
				idle_c = a
			elif String(a).ends_with("walk"):
				walk_c = a
		if idle_c != &"" or walk_c != &"":
			_ap = cand
			_idle_anim = idle_c
			_walk_anim = walk_c
			break
	if _ap != null:
		_set_anim(_idle_anim)

	_build_ui()
	_update_camera()


func _build_ui() -> void:
	var ui := CanvasLayer.new()
	add_child(ui)

	var panel := PanelContainer.new()
	panel.position = Vector2(12.0, 12.0)
	panel.size = Vector2(350.0, 860.0)
	ui.add_child(panel)

	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(340.0, 840.0)
	panel.add_child(scroll)

	var vb := VBoxContainer.new()
	vb.custom_minimum_size = Vector2(324.0, 0.0)
	vb.add_theme_constant_override("separation", 6)
	scroll.add_child(vb)

	var title := Label.new()
	title.text = "Căn Chỉnh & Soi 3D Thủ Công"
	title.add_theme_font_size_override("font_size", 16)
	vb.add_child(title)

	var help := Label.new()
	help.text = "• Kéo chuột trái: Xoay 360°\n• Shift+Chuột trái / Chuột phải: Dịch tâm\n• Lăn chuột / Pinch: Zoom sát từng mm"
	help.add_theme_font_size_override("font_size", 12)
	help.add_theme_color_override("font_color", Color(0.78, 0.84, 0.92))
	vb.add_child(help)

	# Góc nhìn nhanh
	var cam_row1 := HBoxContainer.new()
	vb.add_child(cam_row1)
	_add_btn(cam_row1, "Toàn thân", func() -> void:
		_target = PERSON_POS + Vector3(0.0, 0.96, 0.0); _dist = 2.25; _pitch_deg = 5.0; _yaw_deg = 0.0; _update_camera())
	_add_btn(cam_row1, "Cận Cổ–Đầu", func() -> void:
		_target = PERSON_POS + Vector3(0.0, 1.54, 0.0); _dist = 0.52; _pitch_deg = 4.0; _yaw_deg = 25.0; _update_camera())
	var cam_row2 := HBoxContainer.new()
	vb.add_child(cam_row2)
	_add_btn(cam_row2, "Tay–Hông Trái", func() -> void:
		_target = PERSON_POS + Vector3(0.0, 1.00, -0.18); _dist = 0.78; _pitch_deg = 8.0; _yaw_deg = 65.0; _update_camera())
	_add_btn(cam_row2, "Tay–Hông Phải", func() -> void:
		_target = PERSON_POS + Vector3(0.0, 1.00, 0.18); _dist = 0.78; _pitch_deg = 8.0; _yaw_deg = -65.0; _update_camera())

	# Điều khiển Animation & Wireframe
	var anim_row := HBoxContainer.new()
	vb.add_child(anim_row)
	_add_btn(anim_row, "Đứng (Idle)", func() -> void: _set_anim(_idle_anim))
	_add_btn(anim_row, "Đi (Walk)", func() -> void: _set_anim(_walk_anim))
	_add_btn(anim_row, "Chạy/Dừng", func() -> void:
		_playing = not _playing
		if _ap != null:
			if _playing: _ap.play(_cur_anim)
			else: _ap.pause())
	_add_btn(anim_row, "Lưới Dây", func() -> void:
		_wireframe = not _wireframe
		get_viewport().debug_draw = Viewport.DEBUG_DRAW_WIREFRAME if _wireframe else Viewport.DEBUG_DRAW_DISABLED)

	var scrub_lbl := Label.new()
	scrub_lbl.text = "Tua từng frame Animation:"
	scrub_lbl.add_theme_font_size_override("font_size", 12)
	vb.add_child(scrub_lbl)

	_anim_slider = HSlider.new()
	_anim_slider.min_value = 0.0
	_anim_slider.max_value = 1.0
	_anim_slider.step = 0.005
	_anim_slider.value_changed.connect(func(v: float) -> void:
		if _ap != null and _cur_anim != &"" and not _playing:
			_ap.play(_cur_anim)
			_ap.seek(v * _ap.current_animation_length, true)
			_ap.pause())
	vb.add_child(_anim_slider)

	vb.add_child(HSeparator.new())
	var tune_lbl := Label.new()
	tune_lbl.text = "Tinh chỉnh Đầu – Cổ (Real-time)"
	tune_lbl.add_theme_font_size_override("font_size", 14)
	vb.add_child(tune_lbl)

	_add_slider(vb, "scale", "Tỉ lệ đầu (%)", 85.0, 115.0, 0.25, 100.0, func(v: float) -> void: _scale_pct = v; _queue_head_rebuild())
	_add_slider(vb, "ox", "Dịch Trái/Phải X (mm)", -25.0, 25.0, 0.5, 0.0, func(v: float) -> void: _off_mm.x = v; _queue_head_rebuild())
	_add_slider(vb, "oy", "Dịch Lên/Xuống Y (mm)", -25.0, 25.0, 0.5, 0.0, func(v: float) -> void: _off_mm.y = v; _queue_head_rebuild())
	_add_slider(vb, "oz", "Dịch Trước/Sau Z (mm)", -25.0, 25.0, 0.5, 0.0, func(v: float) -> void: _off_mm.z = v; _queue_head_rebuild())
	_add_slider(vb, "rx", "Gật/Ngửa Pitch (°)", -15.0, 15.0, 0.25, 0.0, func(v: float) -> void: _rot_deg.x = v; _queue_head_rebuild())
	_add_slider(vb, "ry", "Quay đầu Yaw (°)", -20.0, 20.0, 0.25, 0.0, func(v: float) -> void: _rot_deg.y = v; _queue_head_rebuild())
	_add_slider(vb, "rz", "Nghiêng đầu Roll (°)", -15.0, 15.0, 0.25, 0.0, func(v: float) -> void: _rot_deg.z = v; _queue_head_rebuild())
	_add_slider(vb, "tr", "Độ sáng da cổ Đỏ (R)", 0.70, 1.35, 0.01, 1.0, func(v: float) -> void: _tint_mul.x = v; _queue_head_rebuild())
	_add_slider(vb, "tg", "Độ sáng da cổ Lục (G)", 0.70, 1.35, 0.01, 1.0, func(v: float) -> void: _tint_mul.y = v; _queue_head_rebuild())
	_add_slider(vb, "tb", "Độ sáng da cổ Lam (B)", 0.70, 1.35, 0.01, 1.0, func(v: float) -> void: _tint_mul.z = v; _queue_head_rebuild())

	var act_row := HBoxContainer.new()
	vb.add_child(act_row)
	_add_btn(act_row, "Đặt lại mặc định", _reset_sliders)
	_add_btn(act_row, "Lưu vào JSON", _save_to_json)

	_status_lbl = Label.new()
	_status_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_status_lbl.add_theme_font_size_override("font_size", 12)
	_status_lbl.add_theme_color_override("font_color", Color(0.55, 0.95, 0.65))
	vb.add_child(_status_lbl)


func _add_btn(parent: Node, txt: String, cb: Callable) -> void:
	var b := Button.new()
	b.text = txt
	b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b.pressed.connect(cb)
	parent.add_child(b)


func _add_slider(parent: Node, key: String, label_txt: String, lo: float, hi: float, st: float, val: float, cb: Callable) -> void:
	var hb := HBoxContainer.new()
	parent.add_child(hb)
	var l := Label.new()
	l.text = label_txt
	l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	l.add_theme_font_size_override("font_size", 12)
	hb.add_child(l)
	var vl := Label.new()
	vl.text = "%.2f" % val
	vl.add_theme_font_size_override("font_size", 12)
	hb.add_child(vl)
	var s := HSlider.new()
	s.min_value = lo
	s.max_value = hi
	s.step = st
	s.value = val
	s.value_changed.connect(func(v: float) -> void:
		vl.text = "%.2f" % v
		cb.call(v))
	parent.add_child(s)
	_sliders[key] = [s, val]


func _set_anim(a: StringName) -> void:
	if _ap == null or a == &"":
		return
	_cur_anim = a
	_ap.play(a)
	if not _playing:
		_ap.seek(0.25 * _ap.current_animation_length, true)
		_ap.pause()


func _current_head_xf() -> Transform3D:
	var sc: float = _scale_pct / 100.0
	var rot_delta := Basis.from_euler(Vector3(deg_to_rad(_rot_deg.x), deg_to_rad(_rot_deg.y), deg_to_rad(_rot_deg.z)))
	# Xoay & co giãn quanh tâm cổ/cằm (không làm trôi chân cổ khi chỉnh góc đầu)
	var piv_local := Vector3(0.0, -1.6, -0.3)
	var piv_w: Vector3 = _base_head_xf * piv_local
	var new_basis: Basis = rot_delta * _base_head_xf.basis * sc
	var new_origin: Vector3 = piv_w - new_basis * piv_local + _off_mm * 0.001
	return Transform3D(new_basis, new_origin)


func _current_ratio() -> Array:
	var r: Vector3 = _base_ratio * _tint_mul
	return [snappedf(r.x, 0.0001), snappedf(r.y, 0.0001), snappedf(r.z, 0.0001)]


func _queue_head_rebuild() -> void:
	_rebuild_queued = true


func _rebuild_head_now() -> void:
	if _body_mi == null or not _body_mi.has_meta("neck_seam"):
		return
	for n: String in ["Face3D", "Face3DAttachment"]:
		var old: Node = _person.find_child(n, true, false)
		if old != null:
			old.free()
	var sd: Dictionary = (_body_mi.get_meta("neck_seam") as Dictionary).duplicate(true)
	var xf: Transform3D = _current_head_xf()
	var b: Basis = xf.basis
	sd["head_xf"] = [b.x.x, b.x.y, b.x.z, b.y.x, b.y.y, b.y.z, b.z.x, b.z.y, b.z.z, xf.origin.x, xf.origin.y, xf.origin.z]
	sd["neck_color_ratio"] = _current_ratio()
	_body_mi.set_meta("neck_seam", sd)
	NpcFace.attach_3d(_person, _look, NpcFace.HEADS_SCAN_DIR, true)


func _reset_sliders() -> void:
	for k: String in _sliders:
		var pair: Array = _sliders[k]
		(pair[0] as HSlider).value = float(pair[1])
	_status_lbl.text = "Đã khôi phục thông số ICP mặc định."


func _save_to_json() -> void:
	var paths: Array[String] = NpcFace.face3d_paths(_look, NpcFace.BODIES_SCAN_DIR)
	if paths.is_empty():
		_status_lbl.text = "Không tìm thấy JSON của %s" % _look
		return
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(paths[0]))
	if not (data is Dictionary) or not (data as Dictionary).has("neck_seam"):
		return
	var d := data as Dictionary
	var xf: Transform3D = _current_head_xf()
	var b: Basis = xf.basis
	var h12: Array = []
	for v: float in [b.x.x, b.x.y, b.x.z, b.y.x, b.y.y, b.y.z, b.z.x, b.z.y, b.z.z, xf.origin.x, xf.origin.y, xf.origin.z]:
		h12.append(snappedf(v, 0.000001))
	(d["neck_seam"] as Dictionary)["head_xf"] = h12
	(d["neck_seam"] as Dictionary)["neck_color_ratio"] = _current_ratio()
	var fh := FileAccess.open(paths[0], FileAccess.WRITE)
	fh.store_string(JSON.stringify(d))
	fh.close()
	_base_head_xf = xf
	var cr: Array = _current_ratio()
	_base_ratio = Vector3(float(cr[0]), float(cr[1]), float(cr[2]))
	for k: String in _sliders:
		var pair: Array = _sliders[k]
		(pair[0] as HSlider).set_value_no_signal(float(pair[1]))
	_scale_pct = 100.0; _off_mm = Vector3.ZERO; _rot_deg = Vector3.ZERO; _tint_mul = Vector3.ONE
	_status_lbl.text = "Đã lưu trực tiếp vào:\n%s" % paths[0].get_file()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.shift_pressed:
				_dragging_pan = mb.pressed
				_dragging_orbit = false
			else:
				_dragging_orbit = mb.pressed
				_dragging_pan = false
		elif mb.button_index == MOUSE_BUTTON_RIGHT or mb.button_index == MOUSE_BUTTON_MIDDLE:
			_dragging_pan = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			_dist = clampf(_dist * 0.90, 0.20, 4.5)
			_update_camera()
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			_dist = clampf(_dist * 1.11, 0.20, 4.5)
			_update_camera()
	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _dragging_orbit:
			_yaw_deg -= mm.relative.x * 0.35
			_pitch_deg = clampf(_pitch_deg + mm.relative.y * 0.30, -75.0, 75.0)
			_update_camera()
		elif _dragging_pan:
			var s: float = _dist * 0.0014
			_target += (-_cam.global_basis.x * mm.relative.x + _cam.global_basis.y * mm.relative.y) * s
			_update_camera()
	elif event is InputEventMagnifyGesture:
		var mg := event as InputEventMagnifyGesture
		_dist = clampf(_dist / maxf(mg.factor, 0.5), 0.20, 4.5)
		_update_camera()
	elif event is InputEventPanGesture:
		var pg := event as InputEventPanGesture
		if Input.is_key_pressed(KEY_SHIFT):
			var s: float = _dist * 0.012
			_target += (-_cam.global_basis.x * pg.delta.x + _cam.global_basis.y * pg.delta.y) * s
		else:
			_yaw_deg -= pg.delta.x * 2.2
			_pitch_deg = clampf(_pitch_deg + pg.delta.y * 1.8, -75.0, 75.0)
		_update_camera()


func _update_camera() -> void:
	var yr: float = deg_to_rad(_yaw_deg)
	var pr: float = deg_to_rad(_pitch_deg)
	var offset := Vector3(cos(pr) * cos(yr), sin(pr), cos(pr) * sin(yr)) * _dist
	_cam.global_position = _target + offset
	_cam.look_at(_target, Vector3.UP)


func _process(_delta: float) -> void:
	if _rebuild_queued:
		_rebuild_queued = false
		_rebuild_head_now()
	if _playing and _ap != null and _ap.is_playing() and _ap.current_animation_length > 0.0:
		_anim_slider.set_value_no_signal(_ap.current_animation_position / _ap.current_animation_length)
