extends SceneTree
## Render deterministic 15.0s (450 frames @ 30fps, 1280x720) digital twin showcase frames:
## - Frames 0..224 (0.0..7.5s): Idle 360° turntable in hospital lobby with top-right PiP head/neck closeup.
## - Frames 225..449 (7.5..15.0s): Walk in hospital corridor with tracking camera.
## Usage: godot --path sim_vision/godot --resolution 1280x720 -s tools/record_twin_video.gd -- <look> <frames_out_dir>

const FPS: float = 30.0
const TOTAL_FRAMES: int = 450
const IDLE_FRAMES: int = 225
const WALK_SPEED: float = 1.1
const PERSON_IDLE_POS: Vector3 = Vector3(-3.0, 0.0, 0.0)
const WALK_X0: float = -8.2
const WALK_Z: float = 0.0


func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var look: String = args[0] if args.size() > 0 else "nhat_v2"
	var out_dir: String = args[1] if args.size() > 1 else "/tmp/twin_vid_frames"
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
	cam.fov = 48.0
	cam.near = 0.05
	root3d.add_child(cam)
	cam.current = true

	var fill := DirectionalLight3D.new()
	fill.light_energy = 0.40
	fill.shadow_enabled = false
	root3d.add_child(fill)
	fill.global_position = PERSON_IDLE_POS + Vector3(3.0, 2.2, 1.2)
	fill.look_at(PERSON_IDLE_POS + Vector3(0.0, 1.2, 0.0), Vector3.UP)

	var person: Node3D = (load("res://scenes/human.tscn") as PackedScene).instantiate()
	for k: String in ["can_speak", "is_seated", "walks"]:
		if k in person:
			person.set(k, false)
	root3d.add_child(person)
	person.set_physics_process(false)
	person.set_process(false)
	person.global_position = PERSON_IDLE_POS
	person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)

	for i: int in 3:
		await process_frame
	NpcFace.attach_body_scan(person, look)
	NpcFace.attach_3d(person, look, NpcFace.HEADS_SCAN_DIR, true)

	var ap: AnimationPlayer = person.get_node(^"AnimationPlayer") as AnimationPlayer
	var idle_anim: StringName = &"human/idle"
	var walk_anim: StringName = &"human/walk"
	for a: StringName in ap.get_animation_list():
		if String(a).ends_with("idle"):
			idle_anim = a
		elif String(a).ends_with("walk"):
			walk_anim = a

	# Top-right Picture-in-Picture closeup for Idle 360 inspection
	var ui := CanvasLayer.new()
	root3d.add_child(ui)
	var pip_panel := PanelContainer.new()
	pip_panel.anchor_left = 1.0
	pip_panel.anchor_right = 1.0
	pip_panel.anchor_top = 0.0
	pip_panel.anchor_bottom = 0.0
	pip_panel.offset_left = -356.0
	pip_panel.offset_right = -16.0
	pip_panel.offset_top = 16.0
	pip_panel.offset_bottom = 416.0
	ui.add_child(pip_panel)

	var svc := SubViewportContainer.new()
	svc.stretch = true
	pip_panel.add_child(svc)
	var svp := SubViewport.new()
	svp.size = Vector2i(340, 400)
	svp.world_3d = get_root().world_3d
	svp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	svc.add_child(svp)
	var cam_close := Camera3D.new()
	cam_close.fov = 28.0
	cam_close.near = 0.05
	svp.add_child(cam_close)
	cam_close.current = true
	cam_close.global_position = PERSON_IDLE_POS + Vector3(1.25, 1.54, 0.0)
	cam_close.look_at(PERSON_IDLE_POS + Vector3(0.0, 1.49, 0.0), Vector3.UP)

	var hud_bg := ColorRect.new()
	hud_bg.color = Color(0.08, 0.10, 0.14, 0.78)
	hud_bg.position = Vector2(16.0, 16.0)
	hud_bg.size = Vector2(560.0, 46.0)
	ui.add_child(hud_bg)
	var label := Label.new()
	label.position = Vector2(28.0, 26.0)
	label.add_theme_font_size_override("font_size", 20)
	label.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0))
	ui.add_child(label)

	var dt: float = 1.0 / FPS
	ap.play(idle_anim)
	ap.pause()

	for f_idx: int in TOTAL_FRAMES:
		if f_idx < IDLE_FRAMES:
			var t_idle: float = float(f_idx) / float(IDLE_FRAMES)
			var deg: float = t_idle * 360.0
			person.global_position = PERSON_IDLE_POS
			person.rotation = Vector3(0.0, deg_to_rad(90.0 + deg), 0.0)
			cam.fov = 48.0
			cam.global_position = PERSON_IDLE_POS + Vector3(2.45, 1.08, 0.0)
			cam.look_at(PERSON_IDLE_POS + Vector3(0.0, 0.94, 0.0), Vector3.UP)
			ap.seek(fmod(float(f_idx) * dt, maxf(ap.current_animation_length, 0.1)), true)
			pip_panel.visible = true
			label.text = "%s 3D Digital Twin  |  Idle 360 (%03.0f deg)" % [look.to_upper(), deg]
		else:
			if f_idx == IDLE_FRAMES:
				ap.play(walk_anim)
				ap.pause()
				pip_panel.visible = false
				fill.light_energy = 0.25
			var wf: int = f_idx - IDLE_FRAMES
			var wt: float = float(wf) * dt
			var wx: float = WALK_X0 + WALK_SPEED * wt
			person.global_position = Vector3(wx, 0.0, WALK_Z)
			person.rotation = Vector3(0.0, deg_to_rad(90.0), 0.0)
			ap.seek(fmod(wt * (WALK_SPEED / 1.40), maxf(ap.current_animation_length, 0.1)), true)
			var angle: float = wt * TAU / 10.0
			var c: Vector3 = person.global_position + Vector3(0.0, 0.98, 0.0)
			cam.fov = 60.0
			cam.global_position = c + Vector3(cos(angle) * 2.55, 0.18, sin(angle) * 1.56)
			cam.look_at(c, Vector3.UP)
			label.text = "%s 3D Digital Twin  |  Walk in Hospital Corridor" % look.to_upper()

		await process_frame
		RenderingServer.force_draw(false)
		get_root().get_texture().get_image().save_png(out_dir.path_join("frame_%04d.png" % f_idx))

	print("record_twin_video: saved %d frames ➔ %s" % [TOTAL_FRAMES, out_dir])
	quit()
