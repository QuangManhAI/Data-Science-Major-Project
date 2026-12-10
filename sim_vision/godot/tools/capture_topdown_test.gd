extends SceneTree

var _frames: int = 0
var _main: Node = null
var _out_path: String = "../../experiments/generalization_test/figures/view_3d_godot_test_topdown.png"


func _initialize() -> void:
	for a: String in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			_out_path = a.substr(6)
	var packed: PackedScene = load("res://scenes/main.tscn")
	_main = packed.instantiate()
	root.add_child(_main)
	root.size = Vector2i(1280, 720)


func _process(_delta: float) -> bool:
	_frames += 1
	if _main == null:
		return false
	if _frames >= 5:
		_main.set("camera_mode", 1) # CameraMode.TOP_DOWN
		if _main.has_method("_update_viewer_camera"):
			_main.call("_update_viewer_camera")
		_main.set_process(false)
		_main.set_physics_process(false)
		var ui: Node = _main.get_node_or_null("UI")
		if ui is CanvasLayer:
			(ui as CanvasLayer).visible = false
		var room: Node = _main.get_node_or_null("Room")
		if room != null:
			if room.has_method("set_ceiling_visible"):
				room.set_ceiling_visible(false)
			var ceil_n: Node = room.get_node_or_null("Shell/Ceiling")
			if ceil_n is CanvasItem or ceil_n is Node3D:
				(ceil_n as Node3D).visible = false
		var cam: Camera3D = _main.get_node_or_null("ViewerCamera") as Camera3D
		if cam != null:
			cam.current = true
			cam.fov = 76.0
			cam.look_at_from_position(Vector3(0.0, 21.0, 1.5), Vector3(0.0, 0.0, 0.0), Vector3.UP)
	if _frames >= 16:
		var ui2: Node = _main.get_node_or_null("UI")
		var cam2: Camera3D = _main.get_node_or_null("ViewerCamera") as Camera3D
		print("FRAME=", _frames, " ui_vis=", (ui2 as CanvasLayer).visible if ui2 else "none", " cam_pos=", cam2.global_position if cam2 else "none")
		var img: Image = root.get_texture().get_image()
		var abs_out: String = ProjectSettings.globalize_path("res://" + _out_path)
		var err: int = img.save_png(abs_out)
		print("SAVED_TOPDOWN=", abs_out, " err=", err, " size=", img.get_size())
		quit(0)
		return true
	return false
