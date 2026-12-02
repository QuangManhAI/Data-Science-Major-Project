extends SceneTree
## Gate 2 robot-corridor capture & bone-compatibility probe.
## Captures the baseline Rocketbox NPC (`human_m06`, res://scenes/human.tscn) and normalized VALID `.glb` avatars
## inside `room.tscn` with identical camera (height=1.2m, fov=70, 640x480), lighting, and `--no-face-paste` (original faces).
## Also supports `--dense` (5 distances x 8 yaws = 40 images) per V1.md risk mitigation.
##
## Run (requires window, not --headless):
##   godot --path sim_vision/godot --resolution 640x480 -s tools/valid_gate2_capture.gd -- <out_dir> [--dense] <avatar1.glb> [...]

const CAM_X: float = -3.6
const CAM_HEIGHT: float = 1.2
const CAM_FOV: float = 70.0
const DISTANCES_20: Array[float] = [2.0, 3.0, 4.0, 5.0]
const YAWS_20: Array[float] = [0.0, 45.0, 90.0, 135.0, 180.0]
const DISTANCES_40: Array[float] = [1.5, 2.0, 3.0, 4.0, 5.0]
const YAWS_40: Array[float] = [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 180.0]


func _init() -> void:
	call_deferred("_run")


func _collect_meshes(root: Node, out: Array[MeshInstance3D]) -> void:
	if root is MeshInstance3D:
		out.append(root as MeshInstance3D)
	for ch: Node in root.get_children():
		_collect_meshes(ch, out)


func _find_first(root: Node, type_name: String) -> Node:
	if root.get_class() == type_name:
		return root
	for ch: Node in root.get_children():
		var hit := _find_first(ch, type_name)
		if hit != null:
			return hit
	return null


func _project_bbox_px(cam: Camera3D, skel: Skeleton3D, meshes: Array[MeshInstance3D], w: int, h: int) -> Array[float]:
	var min_x: float = INF
	var min_y: float = INF
	var max_x: float = -INF
	var max_y: float = -INF
	var any_pt: bool = false
	if skel != null:
		# Project exact skinned vertices when possible; fallback/augment with all bone poses + mesh AABB endpoints
		for bi: int in skel.get_bone_count():
			var wp: Vector3 = skel.global_transform * skel.get_bone_global_pose(bi).origin
			if not cam.is_position_behind(wp):
				var sp: Vector2 = cam.unproject_position(wp)
				min_x = minf(min_x, sp.x)
				min_y = minf(min_y, sp.y)
				max_x = maxf(max_x, sp.x)
				max_y = maxf(max_y, sp.y)
				any_pt = true
	for mi: MeshInstance3D in meshes:
		if mi.mesh == null:
			continue
		var xf: Transform3D = mi.global_transform
		if mi.has_method("bake_mesh_from_current_skeleton_pose"):
			var baked := mi.bake_mesh_from_current_skeleton_pose() as ArrayMesh
			if baked != null:
				var ab_baked: AABB = baked.get_aabb()
				for i: int in 8:
					var wp: Vector3 = xf * ab_baked.get_endpoint(i)
					if not cam.is_position_behind(wp):
						var sp: Vector2 = cam.unproject_position(wp)
						min_x = minf(min_x, sp.x)
						min_y = minf(min_y, sp.y)
						max_x = maxf(max_x, sp.x)
						max_y = maxf(max_y, sp.y)
						any_pt = true
				continue
		# Fallback if baking unavailable: skeleton pose already added above
		if skel == null:
			var ab: AABB = mi.mesh.get_aabb()
			for i: int in 8:
				var wp: Vector3 = xf * ab.get_endpoint(i)
				if not cam.is_position_behind(wp):
					var sp: Vector2 = cam.unproject_position(wp)
					min_x = minf(min_x, sp.x)
					min_y = minf(min_y, sp.y)
					max_x = maxf(max_x, sp.x)
					max_y = maxf(max_y, sp.y)
					any_pt = true
	if not any_pt:
		return [0.0, 0.0, 0.0, 0.0]
	return [
		clampf(min_x, 0.0, float(w)),
		clampf(min_y, 0.0, float(h)),
		clampf(max_x, 0.0, float(w)),
		clampf(max_y, 0.0, float(h)),
	]


func _bone_compat_report(skel: Skeleton3D, label: String) -> Dictionary:
	var req_rbx: Array[String] = ["Bip01 Head", "Bip01 LEye", "Bip01 REye", "Bip01 Pelvis"]
	var req_valid: Array[String] = ["Head", "LeftEye", "RightEye", "Hips"]
	var rbx_hits := {}
	var val_hits := {}
	for b: String in req_rbx:
		rbx_hits[b] = skel != null and skel.find_bone(b) != -1
	for b: String in req_valid:
		val_hits[b] = skel != null and skel.find_bone(b) != -1
	return {
		"avatar": label,
		"bone_count": skel.get_bone_count() if skel != null else 0,
		"rocketbox_bones": rbx_hits,
		"valid_humanoid_bones": val_hits,
		"face_paste_disabled": true,
	}


func _capture_avatar(root3d: Node3D, cam: Camera3D, person: Node3D, label: String, out_dir: String,
		dists: Array[float], yaws: Array[float], records: Array[Dictionary], bone_reports: Array[Dictionary]) -> void:
	root3d.add_child(person)
	if person.has_method("set_physics_process"):
		person.set_physics_process(false)
	for prop: String in ["walks", "pardon_enabled", "can_speak", "is_seated"]:
		if prop in person:
			person.set(prop, false)
	await process_frame
	var anim_p := _find_first(person, "AnimationPlayer") as AnimationPlayer
	if anim_p != null:
		var list: PackedStringArray = anim_p.get_animation_list()
		if list.has("idle"):
			anim_p.play(&"idle")
			anim_p.seek(0.0, true)
		elif list.has("human/idle"):
			anim_p.play(&"human/idle")
			anim_p.seek(0.0, true)
	await process_frame
	await process_frame

	var skel := _find_first(person, "Skeleton3D") as Skeleton3D
	var meshes: Array[MeshInstance3D] = []
	_collect_meshes(person, meshes)
	bone_reports.append(_bone_compat_report(skel, label))

	var avatar_dir: String = out_dir.path_join(label)
	DirAccess.make_dir_recursive_absolute(avatar_dir)

	var win_sz: Vector2i = get_root().size
	for d: float in dists:
		for yaw_deg: float in yaws:
			person.global_position = Vector3(CAM_X + d, 0.0, 0.0)
			person.rotation = Vector3(0.0, deg_to_rad(-90.0 + yaw_deg), 0.0)
			cam.look_at_from_position(Vector3(CAM_X, CAM_HEIGHT, 0.0), Vector3(CAM_X + d, CAM_HEIGHT, 0.0))
			await process_frame
			await process_frame
			RenderingServer.force_draw(false)
			var img: Image = get_root().get_texture().get_image()
			var fname := "d%.1f_yaw%.1f.png" % [d, yaw_deg]
			var fpath := avatar_dir.path_join(fname)
			img.save_png(fpath)
			var bbox := _project_bbox_px(cam, skel, meshes, win_sz.x, win_sz.y)
			records.append({
				"avatar": label,
				"distance_m": d,
				"yaw_deg": yaw_deg,
				"image": fpath,
				"width": img.get_width(),
				"height": img.get_height(),
				"approx_bbox_px": bbox,
			})

	root3d.remove_child(person)
	person.queue_free()
	await process_frame


func _run() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	if args.is_empty():
		push_error("Usage: ... -- <out_dir> [--dense] [<glb_res_path> ...]")
		quit(1)
		return
	var out_dir: String = args[0]
	var dense: bool = false
	var glb_paths: Array[String] = []
	for a: String in args.slice(1):
		if a == "--dense":
			dense = true
		else:
			glb_paths.append(a)
	DirAccess.make_dir_recursive_absolute(out_dir)

	var dists: Array[float] = DISTANCES_40 if dense else DISTANCES_20
	var yaws: Array[float] = YAWS_40 if dense else YAWS_20

	var root3d := Node3D.new()
	get_root().add_child(root3d)
	var room: Node3D = (load("res://scenes/room.tscn") as PackedScene).instantiate()
	root3d.add_child(room)
	# Remove existing NPCs in room.tscn so corridor foreground is clean & fair across all avatars
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn != null:
		for ch: Node in furn.get_children():
			if ch is HospitalNpc or ch.name.to_lower().contains("npc") or ch.name.to_lower().contains("patient") or ch.name.to_lower().contains("doctor") or ch.name.to_lower().contains("nurse"):
				ch.queue_free()
	for ch: Node in room.get_children():
		if ch is Human or ch is HospitalNpc:
			ch.queue_free()

	var cam := Camera3D.new()
	cam.fov = CAM_FOV
	cam.near = 0.05
	root3d.add_child(cam)
	cam.current = true
	await process_frame
	await process_frame

	var records: Array[Dictionary] = []
	var bone_reports: Array[Dictionary] = []

	# 1. Baseline Rocketbox NPC: human_m06 (res://scenes/human.tscn, --no-face-paste equivalent)
	var base_scene := ResourceLoader.load("res://scenes/human.tscn") as PackedScene
	if base_scene != null:
		var base_inst := base_scene.instantiate() as Node3D
		await _capture_avatar(root3d, cam, base_inst, "baseline_human_m06", out_dir, dists, yaws, records, bone_reports)

	# 2. Each VALID avatar (.glb)
	for gp: String in glb_paths:
		var sc := ResourceLoader.load(gp) as PackedScene
		if sc == null:
			push_error("Cannot load VALID glb: %s" % gp)
			continue
		var inst := sc.instantiate() as Node3D
		var label := gp.get_file().get_basename()
		await _capture_avatar(root3d, cam, inst, label, out_dir, dists, yaws, records, bone_reports)

	var manifest := {
		"grid": "40_dense" if dense else "20_standard",
		"distances": dists,
		"yaws": yaws,
		"resolution": [get_root().size.x, get_root().size.y],
		"cam_fov": CAM_FOV,
		"cam_height": CAM_HEIGHT,
		"face_paste": false,
		"bone_compatibility": bone_reports,
		"frames": records,
	}
	var mf := FileAccess.open(out_dir.path_join("gate2_manifest.json"), FileAccess.WRITE)
	mf.store_string(JSON.stringify(manifest, "\t"))
	mf.close()
	print("GATE2_CAPTURE_DONE frames=%d" % records.size())
	quit(0)
