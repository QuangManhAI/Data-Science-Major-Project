extends SceneTree
## Chụp ảnh từ camera robot để đo nhận diện người (docs/UPGRADE_HRI_PLAN.md mục D2).
## Hành lang tầng 1 thật (room.tscn, đủ ánh sáng), camera giống robot: cao 1.2 m, FOV dọc 70°, 640×480, nhìn ngang.
## Mỗi người (10 ngoại hình NPC) ✕ khoảng cách ✕ góc quay người ✕ tư thế (đứng / đang đi) ➔ PNG + dòng JSON.
## Chạy (cần cửa sổ để render, không --headless):
##   godot --path sim_vision/godot --resolution 640x480 -s tools/capture_identity.gd -- <thư_mục_ra> [--faces]
## --faces: dán ảnh mặt người thật (npc_face.gd, texture từ identity/make_npc_faces.py) lên đầu từng NPC.
## --faces3d: mặt 3D FaceScape fit theo cùng ảnh đó (NpcFace.attach_3d, identity/make_npc_faces_3d.py).
## --headstu: thay cả đầu bằng đầu quét FaceScape TU-Model + nhãn cầu (identity/make_npc_heads_tu.py). Chỉ dùng nội bộ.
## --headsscan: NPC có đầu quét điện thoại (npc_heads_scan/<npc>.json, người thật — digital twin) ➔ đầu đó; NPC khác ➔ đầu TU
##   (mọi "người lạ" cũng là đầu quét 3D, cùng loại). Dữ liệu sinh trắc: ảnh ra chỉ dùng nội bộ.
## --ss N: supersampling — render vào SubViewport (640N × 480N), lưu ảnh lớn; thu nhỏ INTER_AREA về 640×480 bằng
##   python -m identity.downsample_capture <thư_mục_ra> (giống ảnh thật: quang học + thu nhỏ có làm mượt).
## --only a,b: chỉ chụp các identity này.
## --bodiesscan: NPC có thân quét điện thoại (npc_bodies_scan/<npc>.json) ➔ gắn thân đó (trước đầu, để cổ đầu nối vào cổ thân).

const IDENTITIES: Dictionary = {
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
const DISTANCES: Array[float] = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
const VIEWS_DEG: Array[float] = [0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0]   # 0 = nhìn thẳng vào camera
const POSES: Array[String] = ["idle", "walk"]
const PERSON_POS: Vector3 = Vector3(-3.0, 0.0, 0.0)   # giữa hành lang tầng 1 (trục X)
const CAM_H: float = 1.2


func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var out_dir: String = args[0] if args.size() > 0 else "user://identity_capture"
	var with_faces: bool = "--faces" in args
	var with_faces3d: bool = "--faces3d" in args
	var with_heads_tu: bool = "--headstu" in args
	var with_heads_scan: bool = "--headsscan" in args
	var with_bodies_scan: bool = "--bodiesscan" in args
	var ss: int = 1
	var only: PackedStringArray = []
	for k: int in args.size():
		if args[k] == "--ss" and k + 1 < args.size():
			ss = int(args[k + 1])
		if args[k] == "--only" and k + 1 < args.size():
			only = args[k + 1].split(",")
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
	cam.fov = 70.0
	cam.near = 0.05
	var vp: Viewport = get_root()
	if ss > 1:
		var sv := SubViewport.new()                 # dùng chung World3D với cửa sổ (đèn, môi trường của phòng)
		sv.size = Vector2i(640 * ss, 480 * ss)
		sv.render_target_update_mode = SubViewport.UPDATE_ALWAYS
		get_root().add_child(sv)
		sv.add_child(cam)
		vp = sv
	else:
		root3d.add_child(cam)
	cam.current = true
	cam.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)   # nhìn về −X (dọc hành lang, về phía người)
	var meta := FileAccess.open(out_dir.path_join("frames.jsonl"), FileAccess.WRITE)
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	var n: int = 0
	var n_dup: int = 0
	var last_hash: int = 0
	await process_frame
	for ident: String in IDENTITIES:
		if not only.is_empty() and not (ident in only):
			continue
		var person: Node3D = (load(IDENTITIES[ident]) as PackedScene).instantiate()
		if "can_speak" in person:
			person.set("can_speak", false)
		if "is_seated" in person:
			person.set("is_seated", false)
		if "walks" in person:
			person.set("walks", false)
		root3d.add_child(person)
		person.global_position = PERSON_POS
		person.set_physics_process(false)            # tắt máy trạng thái: chỉ giữ tư thế
		for i: int in 3:
			await process_frame
		if with_faces and NpcFace.attach(person, NpcFace.load_face(ident)) == null:
			push_error("không dán được mặt cho %s" % ident)
		if with_faces3d and NpcFace.attach_3d(person, ident) == null:
			push_error("không gắn được mặt 3D cho %s" % ident)
		if with_heads_tu and NpcFace.attach_3d(person, ident, NpcFace.HEADS_TU_DIR, true) == null:
			push_error("không gắn được đầu TU cho %s" % ident)
		if with_bodies_scan and FileAccess.file_exists(NpcFace.BODIES_SCAN_DIR.path_join(ident + ".json")):
			if NpcFace.attach_body_scan(person, ident) == null:
				push_error("không gắn được thân quét cho %s" % ident)
			print("%s ⇐ npc_bodies_scan" % ident)
		if with_heads_scan:
			var scan_json: String = NpcFace.HEADS_SCAN_DIR.path_join(ident + ".json")
			var dir: String = NpcFace.HEADS_SCAN_DIR if FileAccess.file_exists(scan_json) else NpcFace.HEADS_TU_DIR
			if NpcFace.attach_3d(person, ident, dir, true) == null:
				push_error("không gắn được đầu %s cho %s" % [dir.get_file(), ident])
			print("%s ⇐ %s" % [ident, dir.get_file()])
		var anim: AnimationPlayer = _anim_player(person)
		for pose: String in POSES:
			for d: float in DISTANCES:
				for view: float in VIEWS_DEG:
					person.rotation = Vector3(0.0, deg_to_rad(90.0 + view), 0.0)   # NPC nhìn theo +Z; 90° ➔ nhìn về +X (camera)
					_pose(anim, pose, rng)
					cam.global_position = PERSON_POS + Vector3(d, CAM_H, 0.0)
					await process_frame
					await process_frame
					RenderingServer.force_draw(false)          # cửa sổ bị che / thu nhỏ (macOS) ➔ không vẽ ➔ ảnh cũ
					var fname: String = "%s_%s_d%.1f_v%+04d.png" % [ident, pose, d, int(view)]
					var img: Image = vp.get_texture().get_image()
					var h: int = hash(img.get_data())
					if h == last_hash:
						n_dup += 1
						push_warning("frame trùng frame trước (cửa sổ không vẽ?): %s" % fname)
					last_hash = h
					img.save_png(out_dir.path_join(fname))
					var c: Vector2 = cam.unproject_position(PERSON_POS + Vector3(0, 0.9, 0)) / ss
					var head: Vector2 = cam.unproject_position(PERSON_POS + Vector3(0, 1.6, 0)) / ss
					var feet: Vector2 = cam.unproject_position(PERSON_POS) / ss
					meta.store_line(JSON.stringify({"file": fname, "identity": ident, "pose": pose, "distance_m": d,
							"view_deg": view, "center": [c.x, c.y], "head": [head.x, head.y], "feet": [feet.x, feet.y]}))
					n += 1
		person.queue_free()
		await process_frame
	meta.close()
	print("captured %d frames (%d trùng frame trước) ➔ %s" % [n, n_dup, out_dir])
	quit()


func _anim_player(n: Node) -> AnimationPlayer:
	var found: Array[Node] = n.find_children("*", "AnimationPlayer", true, false)
	for node: Node in found:
		var ap := node as AnimationPlayer
		for a: StringName in ap.get_animation_list():
			if String(a).ends_with("walk") or String(a).ends_with("idle"):
				return ap
	return found[0] as AnimationPlayer if not found.is_empty() else null


func _pose(anim: AnimationPlayer, pose: String, rng: RandomNumberGenerator) -> void:
	if anim == null:
		return
	var name: String = ""
	for lib_anim: StringName in anim.get_animation_list():
		if String(lib_anim).ends_with(pose):
			name = String(lib_anim)
			break
	if name == "":
		return
	anim.play(name)
	anim.seek(rng.randf_range(0.0, anim.current_animation_length), true)
	anim.pause()
