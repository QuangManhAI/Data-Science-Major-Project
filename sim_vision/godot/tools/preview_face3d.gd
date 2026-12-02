extends SceneTree
## Ảnh cận mặt một NPC để kiểm tra bằng mắt: gốc / đầu hộp / mặt 3D fit / đầu quét TU (FaceScape) / đầu quét điện thoại, 0° / 45° / 90°, đèn thường + đèn bên.
## Chạy (cần cửa sổ): godot --path sim_vision/godot --resolution 640x480 -s tools/preview_face3d.gd -- <thư_mục_ra> <npc> [<npc> ...]
## Ra: <npc>_<mode>_<light>_v<góc>.png và <npc>_grid.png (ghép tất cả). Chỉ dùng nội bộ (mặt FaceScape không công bố).

const SCENES: Dictionary = {
	"patient_f02": "res://scenes/props/npc_patient_f02.tscn",
	"patient_f08": "res://scenes/props/npc_patient_f08.tscn",
	"patient_m02": "res://scenes/props/npc_patient_m02.tscn",
	"patient_m05": "res://scenes/props/npc_patient_m05.tscn",
	"patient_elder_f09": "res://scenes/props/npc_patient_elder_f09.tscn",
	"patient_elder_m03": "res://scenes/props/npc_patient_elder_m03.tscn",
	"patient_elder_m14": "res://scenes/props/npc_patient_elder_m14.tscn",
	"medical_doctor": "res://scenes/props/npc_medical_doctor.tscn",
	"medical_nurse": "res://scenes/props/npc_medical_nurse.tscn",
	"human_m06": "res://scenes/human.tscn",
}
const MODES: Array[String] = ["orig", "box", "face3d", "tu", "scan"]   # scan: chỉ khi có npc_heads_scan/<npc>.json
const VIEWS_DEG: Array[float] = [0.0, 45.0, 90.0]
const PERSON_POS: Vector3 = Vector3(-3.0, 0.0, 0.0)
const CAM_DIST: float = 0.9


func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var out_dir: String = args[0]
	var looks: Array = Array(args.slice(1)) if args.size() > 1 else ["patient_m02"]
	DirAccess.make_dir_recursive_absolute(out_dir)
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
	cam.fov = 40.0
	cam.near = 0.05
	root3d.add_child(cam)
	cam.current = true
	var lamp := OmniLight3D.new()                       # đèn bên: chỉ bật ở light = "side"
	lamp.omni_range = 4.0
	lamp.light_energy = 3.0
	lamp.shadow_enabled = true
	root3d.add_child(lamp)
	await process_frame
	for look: String in looks:
		var shots: Array[Image] = []
		for mode: String in MODES:
			if mode == "scan" and not FileAccess.file_exists(NpcFace.HEADS_SCAN_DIR.path_join(look + ".json")):
				continue
			var person: Node3D = (load(SCENES[look]) as PackedScene).instantiate()
			for k: String in ["can_speak", "is_seated", "walks"]:
				if k in person:
					person.set(k, false)
			root3d.add_child(person)
			person.global_position = PERSON_POS
			person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)
			person.set_physics_process(false)
			for i: int in 3:
				await process_frame
			if mode == "box" and NpcFace.attach(person, NpcFace.load_face(look)) == null:
				push_error("không có đầu hộp cho %s" % look)
			if mode == "face3d" and NpcFace.attach_3d(person, look) == null:
				push_error("không có mặt 3D cho %s" % look)
			if mode == "tu" and NpcFace.attach_3d(person, look, NpcFace.HEADS_TU_DIR, true) == null:
				push_error("không có đầu TU cho %s" % look)
			if mode == "scan" and NpcFace.attach_3d(person, look, NpcFace.HEADS_SCAN_DIR, true) == null:
				push_error("không có đầu quét cho %s" % look)
			var head_y: float = _head_y(person)
			for light: String in ["room", "side"]:
				for v: float in VIEWS_DEG:
					var a: float = deg_to_rad(v)
					var eye := PERSON_POS + Vector3(cos(a) * CAM_DIST, head_y, -sin(a) * CAM_DIST)
					cam.global_position = eye
					cam.look_at(PERSON_POS + Vector3(0, head_y, 0), Vector3.UP)
					lamp.visible = light == "side"
					lamp.global_position = PERSON_POS + Vector3(0.2, head_y + 0.3, 1.0)   # bên phải người, hơi cao
					await process_frame
					await process_frame
					RenderingServer.force_draw(false)      # cửa sổ bị che (macOS App Nap) ➔ không tự vẽ ➔ ảnh cũ / chờ lâu
					var img: Image = get_root().get_texture().get_image()
					img.save_png(out_dir.path_join("%s_%s_%s_v%02d.png" % [look, mode, light, int(v)]))
					shots.append(img)
			person.queue_free()
			await process_frame
		_grid(shots, 6, out_dir.path_join("%s_grid.png" % look))
		print("preview: xong %s (%d ảnh)" % [look, shots.size()])
	print("preview xong ➔ ", out_dir)
	quit()


func _head_y(person: Node3D) -> float:
	var found: Array[Node] = person.find_children("*", "Skeleton3D", true, false)
	if found.is_empty():
		return 1.6
	var sk := found[0] as Skeleton3D
	var b: int = sk.find_bone("Bip01 Head")
	return (sk.global_transform * sk.get_bone_global_pose(b)).origin.y + 0.05 if b >= 0 else 1.6


## Ghép ảnh thành lưới (cols cột), thu nhỏ 1/2.
func _grid(shots: Array[Image], cols: int, path: String) -> void:
	if shots.is_empty():
		return
	var w: int = shots[0].get_width() / 2
	var h: int = shots[0].get_height() / 2
	var rows: int = int(ceil(float(shots.size()) / cols))
	var g := Image.create(w * cols, h * rows, false, shots[0].get_format())
	for i: int in shots.size():
		var s: Image = shots[i].duplicate()
		s.resize(w, h)
		g.blit_rect(s, Rect2i(0, 0, w, h), Vector2i((i % cols) * w, (i / cols) * h))
	g.save_png(path)
