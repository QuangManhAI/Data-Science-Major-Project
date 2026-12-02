extends SceneTree
## Multi-angle Godot corridor preview for real-human photogrammetry scans (HSRD-100 LOD1 GLBs).
## Run (window required):
##   godot --path sim_vision/godot --resolution 640x480 -s tools/preview_hsrd_angles.gd -- <out_dir>

const MODELS: Array[String] = [
	"HSR0028-Body-058",
	"HSR0081-Body-020",
	"HSR0023-Body-029",
]
const VIEWS_PORTRAIT: Array[float] = [0.0, 45.0, 90.0]
const VIEWS_BODY: Array[float] = [0.0, 45.0, 90.0, 180.0]
const PERSON_POS := Vector3(-3.0, 0.0, 0.0)
const CAM_DIST_PORTRAIT: float = 0.90


func _init() -> void:
	call_deferred("_run")


func _collect_meshes(root: Node, out: Array[MeshInstance3D]) -> void:
	if root is MeshInstance3D:
		out.append(root as MeshInstance3D)
	for ch: Node in root.get_children():
		_collect_meshes(ch, out)


func _world_height_bounds(person: Node3D) -> Vector2:
	var meshes: Array[MeshInstance3D] = []
	_collect_meshes(person, meshes)
	var min_y: float = INF
	var max_y: float = -INF
	for mi: MeshInstance3D in meshes:
		if mi.mesh == null:
			continue
		var ab: AABB = mi.mesh.get_aabb()
		var xf: Transform3D = mi.global_transform
		for i: int in 8:
			var pt: Vector3 = xf * ab.get_endpoint(i)
			min_y = minf(min_y, pt.y)
			max_y = maxf(max_y, pt.y)
	return Vector2(min_y, max_y)


func _snap() -> Image:
	await process_frame
	await process_frame
	RenderingServer.force_draw(false)
	return get_root().get_texture().get_image()


func _run() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var out_dir: String = args[0] if args.size() > 0 else "D:/notworLe/Desktop/gitvanhub/Data-Science-Major-Project/experiments/results/valid_gate_v1/hsrd_godot_previews"
	DirAccess.make_dir_recursive_absolute(out_dir)

	var root3d := Node3D.new()
	get_root().add_child(root3d)
	var room: Node3D = (load("res://scenes/room.tscn") as PackedScene).instantiate()
	root3d.add_child(room)
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn != null:
		for c: Node in furn.get_children():
			if c is HospitalNpc or c.name.to_lower().contains("npc") or c.name.to_lower().contains("patient") or c.name.to_lower().contains("doctor") or c.name.to_lower().contains("nurse"):
				c.queue_free()
	for c: Node in room.get_children():
		if c is Human or c is HospitalNpc:
			c.queue_free()

	var cam := Camera3D.new()
	cam.fov = 40.0
	cam.near = 0.05
	root3d.add_child(cam)
	cam.current = true

	var lamp := OmniLight3D.new()
	lamp.omni_range = 4.0
	lamp.light_energy = 3.0
	lamp.shadow_enabled = true
	lamp.visible = false
	root3d.add_child(lamp)
	await process_frame
	await process_frame

	for pose: String in MODELS:
		var path := "res://assets/models/hsrd100_samples/%s/%s.glb" % [pose, pose]
		var sc := ResourceLoader.load(path) as PackedScene
		if sc == null:
			push_error("Cannot load %s" % path)
			continue
		var person := sc.instantiate() as Node3D
		root3d.add_child(person)
		person.global_position = PERSON_POS
		person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)
		await process_frame
		await process_frame

		var yb: Vector2 = _world_height_bounds(person)
		var hy: float = yb.y - 0.14
		var mid_y: float = (yb.x + yb.y) * 0.52

		# Portrait closeups: 0, 45, 90 room + 0 side
		cam.fov = 40.0
		lamp.global_position = PERSON_POS + Vector3(0.2, hy + 0.3, 1.0)
		lamp.visible = false
		for v: float in VIEWS_PORTRAIT:
			var a := deg_to_rad(v)
			cam.global_position = PERSON_POS + Vector3(cos(a) * CAM_DIST_PORTRAIT, hy, -sin(a) * CAM_DIST_PORTRAIT)
			cam.look_at(PERSON_POS + Vector3(0.0, hy, 0.0), Vector3.UP)
			var im := await _snap()
			im.save_png(out_dir.path_join("%s_head_room_v%03d.png" % [pose, int(v)]))

		lamp.visible = true
		cam.global_position = PERSON_POS + Vector3(CAM_DIST_PORTRAIT, hy, 0.0)
		cam.look_at(PERSON_POS + Vector3(0.0, hy, 0.0), Vector3.UP)
		var im_side := await _snap()
		im_side.save_png(out_dir.path_join("%s_head_side_v000.png" % pose))
		lamp.visible = false

		# Full-body corridor views: 0, 45, 90, 180
		cam.fov = 52.0
		person.global_position = Vector3(-1.0, 0.0, 0.0)
		cam.global_position = Vector3(-3.6, 1.10, 0.0)
		cam.look_at(Vector3(-1.0, mid_y, 0.0), Vector3.UP)
		for v: float in VIEWS_BODY:
			person.rotation = Vector3(0.0, deg_to_rad(-90.0 + v), 0.0)
			var im_b := await _snap()
			im_b.save_png(out_dir.path_join("%s_body_v%03d.png" % [pose, int(v)]))

		root3d.remove_child(person)
		person.queue_free()
		await process_frame

	print("PREVIEW_HSRD_ANGLES_DONE -> ", out_dir)
	quit(0)
