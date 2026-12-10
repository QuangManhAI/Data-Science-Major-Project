extends SceneTree
## Ảnh toàn thân digital twin (thân quét + đầu quét, NpcFace.attach_body_scan + attach_3d) để kiểm bằng mắt:
## đứng / đang đi ✕ 0° / 45° / 90° / 180° (camera 2.6 m, khung cả người) + 2 ảnh cận đầu.
## Chạy (cần cửa sổ): godot --path sim_vision/godot --resolution 640x480 -s tools/preview_body.gd -- <ảnh_ra.png> <npc> [orig]
## orig: chụp NPC Rocketbox gốc (so sánh). Dữ liệu sinh trắc: ảnh chỉ dùng nội bộ.

const SCENES: Dictionary = {
	"patient_m02": "res://scenes/props/npc_patient_m02.tscn",
	"patient_m05": "res://scenes/props/npc_patient_m05.tscn",
	"human_m06": "res://scenes/human.tscn",
}
const PERSON_POS: Vector3 = Vector3(-3.0, 0.0, 0.0)


func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var out: String = args[0]
	var look: String = args[1]
	var orig: bool = args.size() > 2 and args[2] == "orig"
	var root3d := Node3D.new()
	get_root().add_child(root3d)
	var room: Node3D = (load("res://scenes/room.tscn") as PackedScene).instantiate()
	root3d.add_child(room)
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn != null:
		for c: Node in furn.get_children():
			if c is HospitalNpc:
				c.queue_free()
	var cam := Camera3D.new()
	cam.fov = 70.0
	cam.near = 0.05
	root3d.add_child(cam)
	cam.current = true
	var person: Node3D = (load(SCENES.get(look, "res://scenes/human.tscn")) as PackedScene).instantiate()
	for k: String in ["can_speak", "is_seated", "walks"]:
		if k in person:
			person.set(k, false)
	root3d.add_child(person)
	person.global_position = PERSON_POS
	person.set_physics_process(false)
	for i: int in 3:
		await process_frame
	if not orig:
		if NpcFace.attach_body_scan(person, look) == null:
			push_error("không có thân quét cho %s" % look)
		if NpcFace.attach_3d(person, look, NpcFace.HEADS_SCAN_DIR, true) == null:
			push_error("không có đầu quét cho %s" % look)
	var ap: AnimationPlayer = null
	for n: Node in person.find_children("*", "AnimationPlayer", true, false):
		var cand := n as AnimationPlayer
		for a: StringName in cand.get_animation_list():
			if String(a).ends_with("walk") or String(a).ends_with("idle"):
				ap = cand
				break
		if ap != null:
			break
	if ap == null:
		ap = person.find_children("*", "AnimationPlayer", true, false)[0] as AnimationPlayer
	var shots: Array[Image] = []
	for pose: String in ["idle", "walk"]:
		for a: StringName in ap.get_animation_list():
			if String(a).ends_with(pose):
				ap.play(a)
				ap.seek(0.25 * ap.current_animation_length, true)   # đi: lúc hai chân dang rộng nhất
				ap.pause()
				break
		for v: float in [0.0, 45.0, 90.0, 180.0]:
			person.rotation = Vector3(0.0, deg_to_rad(90.0 + v), 0.0)
			cam.fov = 50.0
			cam.global_position = PERSON_POS + Vector3(2.6, 1.1, 0.0)
			cam.look_at(PERSON_POS + Vector3(0, 0.92, 0), Vector3.UP)
			await process_frame
			await process_frame
			RenderingServer.force_draw(false)
			shots.append(get_root().get_texture().get_image())
	person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)
	for v: float in [0.0, 50.0]:
		var r: float = deg_to_rad(v)
		cam.fov = 30.0
		cam.global_position = PERSON_POS + Vector3(cos(r) * 1.4, 1.5, -sin(r) * 1.4)
		cam.look_at(PERSON_POS + Vector3(0, 1.45, 0), Vector3.UP)
		await process_frame
		await process_frame
		RenderingServer.force_draw(false)
		shots.append(get_root().get_texture().get_image())
	var w: int = shots[0].get_width() / 2
	var h: int = shots[0].get_height() / 2
	var grid := Image.create(w * 5, h * 2, false, Image.FORMAT_RGBA8)
	var order: Array[int] = [0, 1, 2, 3, 8, 4, 5, 6, 7, 9]
	for i: int in order.size():
		var s: Image = shots[order[i]]
		s.convert(Image.FORMAT_RGBA8)
		s.resize(w, h)
		grid.blit_rect(s, Rect2i(0, 0, w, h), Vector2i((i % 5) * w, (i / 5) * h))
	grid.save_png(out)
	print("preview_body: ➔ ", out)
	quit()
