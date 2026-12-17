extends Node3D
## Xem trực tiếp xoay 360° nhân vật digital twin (thân quét + đầu quét) trong 30 giây:
## - Khung chính: toàn thân xoay 360° mượt (15s đầu đứng idle ➔ 15s sau bước đi thực tế).
## - Khung cận cảnh góc phải (PiP): cận cảnh đầu – cổ – vai xoay đồng bộ để soi kỹ đường ghép cổ.
## Chạy: godot --path sim_vision/godot --resolution 1280x800 res://tools/turntable_body.tscn -- [npc] [giây]

const SCENES: Dictionary = {
	"patient_m02": "res://scenes/props/npc_patient_m02.tscn",
	"patient_m05": "res://scenes/props/npc_patient_m05.tscn",
	"human_m06": "res://scenes/human.tscn",
}
const PERSON_POS: Vector3 = Vector3(-3.0, 0.0, 0.0)

var _person: Node3D
var _ap: AnimationPlayer
var _idle_anim: StringName = &""
var _walk_anim: StringName = &""
var _label: Label
var _elapsed: float = 0.0
var _duration: float = 30.0
var _started_walk: bool = false
var _ready_done: bool = false


func _ready() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var look: String = args[0] if args.size() > 0 else "patient_m02"
	if args.size() > 1 and args[1].is_valid_float():
		_duration = maxf(float(args[1]), 5.0)

	DisplayServer.window_set_title("Antigravity 360° Preview — %s (%.0fs)" % [look, _duration])
	DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP, true)
	DisplayServer.window_move_to_foreground()

	var room: Node3D = (load("res://scenes/room.tscn") as PackedScene).instantiate()
	add_child(room)
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn != null:
		for c: Node in furn.get_children():
			if c is HospitalNpc:
				c.queue_free()

	var cam := Camera3D.new()
	cam.fov = 48.0
	cam.near = 0.05
	add_child(cam)
	cam.current = true
	cam.global_position = PERSON_POS + Vector3(2.45, 1.08, 0.0)
	cam.look_at(PERSON_POS + Vector3(0.0, 0.94, 0.0), Vector3.UP)

	# Đèn phụ dịu phía trước để nhìn rõ chi tiết vải đen & vùng cổ ở mọi góc xoay
	var fill := DirectionalLight3D.new()
	fill.light_energy = 0.45
	fill.shadow_enabled = false
	add_child(fill)
	fill.global_position = PERSON_POS + Vector3(3.0, 2.2, 1.2)
	fill.look_at(PERSON_POS + Vector3(0.0, 1.2, 0.0), Vector3.UP)

	_person = (load(SCENES.get(look, SCENES["patient_m02"])) as PackedScene).instantiate()
	for k: String in ["can_speak", "is_seated", "walks"]:
		if k in _person:
			_person.set(k, false)
	add_child(_person)
	_person.global_position = PERSON_POS
	_person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)
	_person.set_physics_process(false)

	if NpcFace.attach_body_scan(_person, look) == null:
		push_warning("Không tìm thấy BodyScan cho %s" % look)
	if NpcFace.attach_3d(_person, look, NpcFace.HEADS_SCAN_DIR, true) == null:
		push_warning("Không tìm thấy HeadScan cho %s" % look)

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
	if _ap != null and _idle_anim != &"":
		_ap.play(_idle_anim)

	# Khung cận cảnh góc phải (Picture-in-Picture) soi sát cổ – đầu – vai
	var ui := CanvasLayer.new()
	add_child(ui)

	var panel := PanelContainer.new()
	panel.anchor_left = 1.0
	panel.anchor_right = 1.0
	panel.anchor_top = 0.0
	panel.anchor_bottom = 0.0
	panel.offset_left = -404.0
	panel.offset_right = -16.0
	panel.offset_top = 16.0
	panel.offset_bottom = 496.0
	ui.add_child(panel)

	var svc := SubViewportContainer.new()
	svc.stretch = true
	panel.add_child(svc)

	var svp := SubViewport.new()
	svp.size = Vector2i(388, 480)
	svp.world_3d = get_viewport().world_3d
	svp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	svc.add_child(svp)

	var cam_close := Camera3D.new()
	cam_close.fov = 28.0
	cam_close.near = 0.05
	svp.add_child(cam_close)
	cam_close.current = true
	cam_close.global_position = PERSON_POS + Vector3(1.25, 1.54, 0.0)
	cam_close.look_at(PERSON_POS + Vector3(0.0, 1.49, 0.0), Vector3.UP)

	var hud_bg := ColorRect.new()
	hud_bg.color = Color(0.06, 0.07, 0.09, 0.78)
	hud_bg.position = Vector2(16.0, 16.0)
	hud_bg.size = Vector2(540.0, 68.0)
	ui.add_child(hud_bg)

	_label = Label.new()
	_label.position = Vector2(28.0, 24.0)
	_label.add_theme_font_size_override("font_size", 18)
	_label.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0))
	ui.add_child(_label)

	_ready_done = true


func _process(delta: float) -> void:
	if not _ready_done:
		return
	_elapsed += delta
	if _elapsed >= _duration:
		get_tree().quit()
		return

	var half: float = _duration * 0.5
	if _elapsed >= half and not _started_walk:
		_started_walk = true
		if _ap != null and _walk_anim != &"":
			_ap.play(_walk_anim)

	# Nửa đầu (0..15s): xoay 1 vòng 360° tư thế đứng; nửa sau (15..30s): xoay 1 vòng 360° tư thế đang đi
	var phase_t: float = fmod(_elapsed, half) / half
	var deg: float = phase_t * 360.0
	_person.rotation = Vector3(0.0, deg_to_rad(90.0 + deg), 0.0)

	var pose_txt: String = "Đang đi (walk)" if _started_walk else "Đứng (idle)"
	_label.text = "Nhánh: antigravity  |  Tư thế: %s\nGóc xoay: %03.0f° / 360°  |  Thời gian: %4.1fs / %.0fs" % [
		pose_txt, deg, _elapsed, _duration
	]
