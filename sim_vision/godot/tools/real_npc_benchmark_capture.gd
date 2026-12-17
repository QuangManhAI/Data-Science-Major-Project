extends SceneTree
## Multi-angle & multi-distance Godot hospital corridor benchmark capture for 14 real-human HSRD-100 NPCs.
## Uses exact RobotCamera params (640x480, fov=70, cam_h=1.2m) across distances [2, 3, 4, 5]m x yaws [0, 45, 90, 180]deg
## plus portrait closeups (0.9m, fov=40) at [0, 45]deg for SFace identity comparison vs real DSLR photos.
## Run:
##   godot --path sim_vision/godot --resolution 640x480 -s tools/real_npc_benchmark_capture.gd

const META_PATH := "D:/notworLe/Desktop/gitvanhub/Data-Science-Major-Project/experiments/results/real_npc_bench/glb_meta.json"
const OUT_ROOT := "D:/notworLe/Desktop/gitvanhub/Data-Science-Major-Project/experiments/results/real_npc_bench/godot_renders"

const DISTANCES: Array[float] = [2.0, 3.0, 4.0, 5.0]
const YAWS: Array[float] = [0.0, 45.0, 90.0, 180.0]
const PORTRAIT_YAWS: Array[float] = [0.0, 45.0]
const CAM_X: float = -3.6
const CAM_HEIGHT: float = 1.2
const PORTRAIT_PERSON_POS := Vector3(-1.0, 0.0, 0.0)


func _init() -> void:
	call_deferred("_run")


func _collect_meshes(node: Node, out: Array[MeshInstance3D]) -> void:
	if node is MeshInstance3D:
		out.append(node as MeshInstance3D)
	for ch: Node in node.get_children():
		_collect_meshes(ch, out)


func _world_aabb(person: Node3D) -> AABB:
	var meshes: Array[MeshInstance3D] = []
	_collect_meshes(person, meshes)
	var first := true
	var box := AABB()
	for mi: MeshInstance3D in meshes:
		if mi.mesh == null:
			continue
		var ab: AABB = mi.mesh.get_aabb()
		var xf: Transform3D = mi.global_transform
		for i: int in 8:
			var pt: Vector3 = xf * ab.get_endpoint(i)
			if first:
				box = AABB(pt, Vector3.ZERO)
				first = false
			else:
				box = box.expand(pt)
	return box


func _project_gt_box(cam: Camera3D, person: Node3D, vp_size: Vector2) -> Array[float]:
	var meshes: Array[MeshInstance3D] = []
	_collect_meshes(person, meshes)
	var min_x: float = INF
	var min_y: float = INF
	var max_x: float = -INF
	var max_y: float = -INF
	for mi: MeshInstance3D in meshes:
		if mi.mesh == null:
			continue
		var xf: Transform3D = mi.global_transform
		# Sample vertices directly for tight ground-truth 2D box
		for s: int in mi.mesh.get_surface_count():
			var arrays := mi.mesh.surface_get_arrays(s)
			if arrays.is_empty():
				continue
			var verts: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
			var step: int = maxi(1, verts.size() / 1500)
			for idx: int in range(0, verts.size(), step):
				var w: Vector3 = xf * verts[idx]
				if cam.is_position_behind(w):
					continue
				var p2: Vector2 = cam.unproject_position(w)
				min_x = minf(min_x, p2.x)
				min_y = minf(min_y, p2.y)
				max_x = maxf(max_x, p2.x)
				max_y = maxf(max_y, p2.y)
	min_x = clampf(min_x, 0.0, vp_size.x)
	min_y = clampf(min_y, 0.0, vp_size.y)
	max_x = clampf(max_x, 0.0, vp_size.x)
	max_y = clampf(max_y, 0.0, vp_size.y)
	return [min_x, min_y, max_x, max_y]


func _snap() -> Image:
	await process_frame
	await process_frame
	RenderingServer.force_draw(false)
	return get_root().get_texture().get_image()


func _run() -> void:
	DirAccess.make_dir_recursive_absolute(OUT_ROOT)
	var meta_txt := FileAccess.get_file_as_string(META_PATH)
	var models: Array = JSON.parse_string(meta_txt)

	var root3d := Node3D.new()
	get_root().add_child(root3d)
	var room := (load("res://scenes/room.tscn") as PackedScene).instantiate() as Node3D
	root3d.add_child(room)

	# Clear existing NPCs so corridor benchmark has exactly 1 target human per render
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn != null:
		for c: Node in furn.get_children():
			var nl: String = c.name.to_lower()
			if c is HospitalNpc or "npc" in nl or "patient" in nl or "doctor" in nl or "nurse" in nl or "visitor" in nl:
				c.queue_free()
	for c: Node in room.get_children():
		if c is Human or c is HospitalNpc:
			c.queue_free()

	var cam := Camera3D.new()
	cam.near = 0.05
	root3d.add_child(cam)
	cam.current = true
	await process_frame
	await process_frame

	var vp_size := Vector2(get_root().size)
	var manifest: Array = []

	for rec in models:
		var pose_id: String = rec["pose_id"]
		var glb_res: String = rec["glb_res"]
		var ps := ResourceLoader.load(glb_res) as PackedScene
		if ps == null:
			push_error("Cannot load %s" % glb_res)
			continue
		var person := ps.instantiate() as Node3D
		root3d.add_child(person)
		person.global_position = PORTRAIT_PERSON_POS
		# +Z local faces camera at -X when rotation.y = -90 deg
		person.rotation = Vector3(0.0, deg_to_rad(-90.0), 0.0)
		await process_frame
		await process_frame

		var ab: AABB = _world_aabb(person)
		var head_y: float = ab.end.y - 0.14
		var p_dir := OUT_ROOT.path_join(pose_id)
		DirAccess.make_dir_recursive_absolute(p_dir)

		var entry := {
			"pose_id": pose_id,
			"person_id": rec["person_id"],
			"is_baseline": false,
			"godot_min_y": snapped(ab.position.y, 0.001),
			"godot_max_y": snapped(ab.end.y, 0.001),
			"godot_height_m": snapped(ab.size.y, 0.001),
			"portraits": [],
			"grid": [],
		}

		# 1. Portrait closeups (0.90m, fov=40, 0 & 45 deg, under even corridor lighting)
		cam.fov = 40.0
		person.global_position = PORTRAIT_PERSON_POS
		for yaw_deg: float in PORTRAIT_YAWS:
			person.rotation = Vector3(0.0, deg_to_rad(-90.0 + yaw_deg), 0.0)
			cam.look_at_from_position(PORTRAIT_PERSON_POS + Vector3(-0.90, head_y, 0.0), PORTRAIT_PERSON_POS + Vector3(0.0, head_y, 0.0), Vector3.UP)
			var im := await _snap()
			var fpath := p_dir.path_join("portrait_yaw%03d.png" % int(yaw_deg))
			im.save_png(fpath)
			entry["portraits"].append({"yaw_deg": yaw_deg, "image": fpath})

		# 2. Full-body distance x yaw grid (exact RobotCamera / Gate 2: cam at x=-3.6, y=1.2m, fov=70)
		cam.fov = 70.0
		for dist: float in DISTANCES:
			person.global_position = Vector3(CAM_X + dist, 0.0, 0.0)
			cam.look_at_from_position(Vector3(CAM_X, CAM_HEIGHT, 0.0), Vector3(CAM_X + dist, CAM_HEIGHT, 0.0), Vector3.UP)
			for yaw_deg: float in YAWS:
				person.rotation = Vector3(0.0, deg_to_rad(-90.0 + yaw_deg), 0.0)
				var im := await _snap()
				var gt: Array[float] = _project_gt_box(cam, person, vp_size)
				var fpath := p_dir.path_join("d%.1f_yaw%03d.png" % [dist, int(yaw_deg)])
				im.save_png(fpath)
				entry["grid"].append({
					"distance_m": dist,
					"yaw_deg": yaw_deg,
					"image": fpath,
					"gt_box": gt,
				})

		manifest.append(entry)
		print("CAPTURED %s: H=%.3fm (y_min=%.3f) | %d frames" % [pose_id, ab.size.y, ab.position.y, entry["grid"].size() + entry["portraits"].size()])
		person.queue_free()
		await process_frame

	# 3. Also capture baseline Rocketbox NPC (human_m06) on exact same grid for apples-to-apples Sim-to-Real reference
	var base_ps := ResourceLoader.load("res://scenes/human.tscn") as PackedScene
	if base_ps != null:
		var base_p := base_ps.instantiate() as Node3D
		root3d.add_child(base_p)
		if base_p.has_method("set_physics_process"):
			base_p.set_physics_process(false)
		for prop: String in ["walks", "pardon_enabled", "can_speak", "is_seated"]:
			if prop in base_p:
				base_p.set(prop, false)
		await process_frame
		await process_frame
		var bp_dir := OUT_ROOT.path_join("baseline_rocketbox_m06")
		DirAccess.make_dir_recursive_absolute(bp_dir)
		var b_entry := {
			"pose_id": "baseline_rocketbox_m06",
			"person_id": "Rocketbox",
			"is_baseline": true,
			"godot_min_y": 0.0,
			"godot_max_y": 1.78,
			"godot_height_m": 1.78,
			"portraits": [],
			"grid": [],
		}
		cam.fov = 40.0
		base_p.global_position = PORTRAIT_PERSON_POS
		for yaw_deg: float in PORTRAIT_YAWS:
			base_p.rotation = Vector3(0.0, deg_to_rad(-90.0 + yaw_deg), 0.0)
			cam.look_at_from_position(PORTRAIT_PERSON_POS + Vector3(-0.90, 1.62, 0.0), PORTRAIT_PERSON_POS + Vector3(0.0, 1.62, 0.0), Vector3.UP)
			var im := await _snap()
			var fpath := bp_dir.path_join("portrait_yaw%03d.png" % int(yaw_deg))
			im.save_png(fpath)
			b_entry["portraits"].append({"yaw_deg": yaw_deg, "image": fpath})
		cam.fov = 70.0
		for dist: float in DISTANCES:
			base_p.global_position = Vector3(CAM_X + dist, 0.0, 0.0)
			cam.look_at_from_position(Vector3(CAM_X, CAM_HEIGHT, 0.0), Vector3(CAM_X + dist, CAM_HEIGHT, 0.0), Vector3.UP)
			for yaw_deg: float in YAWS:
				base_p.rotation = Vector3(0.0, deg_to_rad(-90.0 + yaw_deg), 0.0)
				var im := await _snap()
				var gt: Array[float] = _project_gt_box(cam, base_p, vp_size)
				var fpath := bp_dir.path_join("d%.1f_yaw%03d.png" % [dist, int(yaw_deg)])
				im.save_png(fpath)
				b_entry["grid"].append({
					"distance_m": dist,
					"yaw_deg": yaw_deg,
					"image": fpath,
					"gt_box": gt,
				})
		manifest.append(b_entry)
		print("CAPTURED baseline_rocketbox_m06 | %d frames" % (b_entry["grid"].size() + b_entry["portraits"].size()))
		base_p.queue_free()
		await process_frame

	var f := FileAccess.open(OUT_ROOT.path_join("capture_manifest.json"), FileAccess.WRITE)
	f.store_string(JSON.stringify(manifest, "  "))
	f.close()
	print("ALL_CAPTURES_DONE: %d models" % manifest.size())
	quit()
