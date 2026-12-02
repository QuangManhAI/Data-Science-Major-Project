extends SceneTree
## Multi-angle Godot corridor preview for VALID avatars (both portrait close-ups matching preview_face3d.gd and full-body views).
## Run (window required):
##   godot --path sim_vision/godot --resolution 640x480 -s tools/preview_valid_angles.gd -- <out_dir>

const AVATARS: Array[String] = [
	"Asian_M_1_Casual",
	"Asian_M_2_Casual",
	"Asian_M_2_Medi",
	"Asian_F_1_Medi",
	"Asian_F_3_Casual",
]
const VIEWS_PORTRAIT: Array[float] = [0.0, 45.0, 90.0]
const VIEWS_BODY: Array[float] = [0.0, 45.0, 90.0, 180.0]
const PERSON_POS := Vector3(-3.0, 0.0, 0.0)
const CAM_DIST_PORTRAIT: float = 0.9
const CAM_DIST_BODY: float = 2.6


func _init() -> void:
	call_deferred("_run")


func _find_first(root: Node, type_name: String) -> Node:
	if root.get_class() == type_name:
		return root
	for ch: Node in root.get_children():
		var hit := _find_first(ch, type_name)
		if hit != null:
			return hit
	return null


func _head_y(person: Node3D) -> float:
	var sk := _find_first(person, "Skeleton3D") as Skeleton3D
	if sk == null:
		return 1.55
	for bname: String in ["Head", "Bip01 Head"]:
		var b: int = sk.find_bone(bname)
		if b >= 0:
			return (sk.global_transform * sk.get_bone_global_pose(b)).origin.y + 0.05
	return 1.55


func _snap() -> Image:
	await process_frame
	await process_frame
	RenderingServer.force_draw(false)
	return get_root().get_texture().get_image()


func _run() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var out_dir: String = args[0] if args.size() > 0 else "D:/notworLe/Desktop/gitvanhub/Data-Science-Major-Project/experiments/results/valid_gate_v1/angle_previews"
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

	for av: String in AVATARS:
		var path := "res://assets/models/valid/%s/%s.glb" % [av, av]
		var sc := ResourceLoader.load(path) as PackedScene
		if sc == null:
			push_error("Cannot load %s" % path)
			continue
		var person := sc.instantiate() as Node3D
		root3d.add_child(person)
		person.global_position = PERSON_POS
		person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)
		await process_frame
		var anim_p := _find_first(person, "AnimationPlayer") as AnimationPlayer
		if anim_p != null and anim_p.get_animation_list().has("idle"):
			anim_p.play(&"idle")
			anim_p.seek(0.0, true)
		await process_frame
		await process_frame

		var hy: float = _head_y(person)
		# Portrait closeups (matching preview_face3d.gd): 0, 45, 90 room + 0 side
		cam.fov = 40.0
		lamp.global_position = PERSON_POS + Vector3(0.2, hy + 0.3, 1.0)
		lamp.visible = false
		for v: float in VIEWS_PORTRAIT:
			var a := deg_to_rad(v)
			cam.global_position = PERSON_POS + Vector3(cos(a) * CAM_DIST_PORTRAIT, hy, -sin(a) * CAM_DIST_PORTRAIT)
			cam.look_at(PERSON_POS + Vector3(0.0, hy, 0.0), Vector3.UP)
			var im := await _snap()
			im.save_png(out_dir.path_join("%s_head_room_v%03d.png" % [av, int(v)]))

		lamp.visible = true
		cam.global_position = PERSON_POS + Vector3(CAM_DIST_PORTRAIT, hy, 0.0)
		cam.look_at(PERSON_POS + Vector3(0.0, hy, 0.0), Vector3.UP)
		var im_side := await _snap()
		im_side.save_png(out_dir.path_join("%s_head_side_v000.png" % av))
		lamp.visible = false

		# Full-body multi-angle views inside open corridor: rotate person 0, 45, 90, 180
		cam.fov = 52.0
		person.global_position = Vector3(-1.0, 0.0, 0.0)
		cam.global_position = Vector3(-3.6, 1.10, 0.0)
		cam.look_at(Vector3(-1.0, 0.88, 0.0), Vector3.UP)
		for v: float in VIEWS_BODY:
			person.rotation = Vector3(0.0, deg_to_rad(-90.0 + v), 0.0)
			var im_b := await _snap()
			im_b.save_png(out_dir.path_join("%s_body_v%03d.png" % [av, int(v)]))

		root3d.remove_child(person)
		person.queue_free()
		await process_frame

	print("PREVIEW_VALID_ANGLES_DONE -> ", out_dir)
	quit(0)
