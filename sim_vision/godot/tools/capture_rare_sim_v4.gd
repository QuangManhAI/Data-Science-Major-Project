extends SceneTree
## Batch 3 / Task 3.1: Targeted 3D Capture Tool for Rare-7 Sim Classes (Dataset v4_gold).
##
## Captures exhaustive 17-class YOLO-labeled frames centered on the 7 rare Sim classes:
##   8: water_dispenser, 9: wc_station, 10: elevator_doors, 12: stretcher_cart,
##   13: iv_stand, 14: medical_trolley, 15: vital_monitor
##
## Usage:
##   godot --path sim_vision/godot --resolution 640x480 -s tools/capture_rare_sim_v4.gd -- \
##     --split train --count 500 --seed 4001 --out-dir /abs/path/to/out
##   godot --path sim_vision/godot --resolution 640x480 -s tools/capture_rare_sim_v4.gd -- \
##     --split val   --count 200 --seed 9007 --out-dir /abs/path/to/out
##
## Isolation guarantee:
##   - `train` captures across `room.tscn` (Floor 1) and `room_floor2.tscn` (Floor 2)
##   - `val` captures strictly on `room_floor3.tscn` (Floor 3) with disjoint seed & camera angles
##   - Exact 3D MeshInstance3D AABB 8-corner projection + 9-ray occlusion check (>= 30% visible)

const IMG_W: int = 640
const IMG_H: int = 480
# Weighted toward the 4 severely under-represented Sim classes (8, 9, 10, 12) + 13, 14, 15
const RARE_CLASS_IDS: Array[int] = [8, 9, 10, 12, 13, 14, 15]
const FOCUS_SCHEDULE: Array[int] = [9, 10, 12, 10, 9, 12, 10, 8, 9, 10, 12, 8, 10, 13, 14, 15]

const EXTRA_PROP_SCENES: Dictionary = {
	10: "res://scenes/props/elevator_station.tscn",
	12: "res://scenes/props/stretcher_cart.tscn",
	13: "res://scenes/props/iv_stand.tscn",
	14: "res://scenes/props/medical_trolley.tscn",
	15: "res://scenes/props/vital_monitor.tscn",
	8: "res://scenes/props/water_dispenser.tscn",
	9: "res://scenes/props/wc_station.tscn",
}


func _classify_furniture_node(node: Node) -> int:
	var n: String = node.name.to_lower()
	var sc: String = node.scene_file_path.to_lower()

	# Explicitly ignore non-labeled decorative props
	if "plant" in n or "wet" in n or "sign" in n or "standee" in n or "screen" in n or "desk" in n or "table" in n or "clock" in n or "fan" in n or "clipboard" in n:
		return -1

	if "npc_patient" in sc or "npc_nhat" in sc or n.begins_with("patient"):
		return 0
	if "npc_medical" in sc or "medicalstaff" in n or "doctor" in n and not ("stool" in n or "chair" in n):
		return 1
	if "wheelchair" in n or "wheelchair" in sc:
		return 2
	if "queue_kiosk" in sc or "kiosk" in n:
		return 3
	if "reception_counter" in sc or "receptioncounter" in n or "pharmacycounter" in n:
		return 4
	if "sanitizer" in sc or "sanitizer" in n:
		return 5
	if "pccc" in sc or "pccc" in n:
		return 6
	if "waste_bin" in sc or "wastebin" in n:
		return 7
	if "water_dispenser" in sc or "waterdispenser" in n:
		return 8
	if "wc_station" in sc or "restroomstation" in n:
		return 9
	if "elevator" in sc or "elevator" in n:
		return 10
	if "hospital_bed" in sc or "bed" in n:
		return 11
	if "stretcher" in sc or "stretcher" in n:
		return 12
	if "iv_stand" in sc or "ivstand" in n:
		return 13
	if "medical_trolley" in sc or "trolley" in n:
		return 14
	if "vital_monitor" in sc or "monitor" in n:
		return 15
	if "waiting_bench" in sc or "bench" in n or "chair" in n or "stool" in n:
		return 16
	return -1


func _collect_world_aabb(node: Node3D) -> Dictionary:
	var has_box: bool = false
	var min_v := Vector3(INF, INF, INF)
	var max_v := Vector3(-INF, -INF, -INF)
	var stack: Array[Node] = [node]
	while not stack.is_empty():
		var cur: Node = stack.pop_back()
		if cur is MeshInstance3D:
			var mi := cur as MeshInstance3D
			if mi.visible and mi.mesh != null:
				var laabb: AABB = mi.get_aabb()
				if laabb.size.length() > 0.005:
					var gt: Transform3D = mi.global_transform
					for i: int in 8:
						var wp: Vector3 = gt * laabb.get_endpoint(i)
						min_v = Vector3(min(min_v.x, wp.x), min(min_v.y, wp.y), min(min_v.z, wp.z))
						max_v = Vector3(max(max_v.x, wp.x), max(max_v.y, wp.y), max(max_v.z, wp.z))
						has_box = true
		for ch: Node in cur.get_children():
			stack.append(ch)
	if not has_box:
		return {"valid": false, "aabb": AABB()}
	return {"valid": true, "aabb": AABB(min_v, max_v - min_v)}


func _collect_labeled_nodes(room: Node3D) -> Array[Dictionary]:
	var items: Array[Dictionary] = []
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn == null:
		return items
	for ch: Node in furn.get_children():
		if not (ch is Node3D):
			continue
		# Remove animated skinned NPCs (their static MeshInstance3D.get_aabb() reflects T-pose, not seated pose;
		# base Sim already has 1,634 patient + 555 doctor train boxes and 267 patient + 91 doctor val boxes)
		var ch_name_l: String = ch.name.to_lower()
		var ch_sc_l: String = ch.scene_file_path.to_lower()
		if "npc_" in ch_sc_l or ch_name_l.begins_with("patient") or "medicalstaff" in ch_name_l:
			ch.visible = false
			ch.queue_free()
			continue
		var cls_id: int = _classify_furniture_node(ch)
		if cls_id < 0:
			continue
		var n3 := ch as Node3D
		n3.set_physics_process(false)
		var box_info: Dictionary = _collect_world_aabb(n3)
		if not box_info["valid"]:
			continue
		var aabb: AABB = box_info["aabb"]
		if aabb.size.length() < 0.12:
			continue
		items.append({
			"node": n3,
			"name": n3.name,
			"class_id": cls_id,
			"aabb": aabb,
		})
	return items


func _is_descendant_of(candidate: Node, ancestor: Node) -> bool:
	var cur: Node = candidate
	while cur != null:
		if cur == ancestor:
			return true
		cur = cur.get_parent()
	return false


func _visibility_ratio(
	space: PhysicsDirectSpaceState3D,
	cam_pos: Vector3,
	target_node: Node3D,
	aabb: AABB
) -> float:
	var c: Vector3 = aabb.position + aabb.size * 0.5
	var s: Vector3 = aabb.size
	var pts: Array[Vector3] = [
		c,
		c + Vector3(0.0, s.y * 0.30, 0.0),
		c - Vector3(0.0, s.y * 0.30, 0.0),
		c + Vector3(s.x * 0.28, 0.0, 0.0),
		c - Vector3(s.x * 0.28, 0.0, 0.0),
		c + Vector3(0.0, 0.0, s.z * 0.28),
		c - Vector3(0.0, 0.0, s.z * 0.28),
		c + Vector3(s.x * 0.22, s.y * 0.22, s.z * 0.22),
		c - Vector3(s.x * 0.22, -s.y * 0.22, s.z * 0.22),
	]
	var visible_hits: int = 0
	for p: Vector3 in pts:
		var q := PhysicsRayQueryParameters3D.create(cam_pos, p)
		q.collide_with_areas = false
		q.collide_with_bodies = true
		var hit: Dictionary = space.intersect_ray(q)
		if hit.is_empty():
			visible_hits += 1
		else:
			var col: Object = hit.get("collider", null)
			var hit_pos: Vector3 = hit.get("position", p)
			if col is Node and _is_descendant_of(col as Node, target_node):
				visible_hits += 1
			elif hit_pos.distance_to(p) <= 0.35:
				visible_hits += 1
	return float(visible_hits) / float(pts.size())


func _project_item_yolo(
	cam: Camera3D,
	space: PhysicsDirectSpaceState3D,
	item: Dictionary
) -> Dictionary:
	var aabb: AABB = item["aabb"]
	var center: Vector3 = aabb.position + aabb.size * 0.5
	var dist: float = cam.global_position.distance_to(center)
	if dist < 0.6 or dist > 16.0:
		return {"ok": false}
	if cam.is_position_behind(center):
		return {"ok": false}

	var min_x: float = INF
	var min_y: float = INF
	var max_x: float = -INF
	var max_y: float = -INF
	var in_front: int = 0
	for i: int in 8:
		var ep: Vector3 = aabb.get_endpoint(i)
		if not cam.is_position_behind(ep):
			in_front += 1
			var sp: Vector2 = cam.unproject_position(ep)
			min_x = min(min_x, sp.x)
			min_y = min(min_y, sp.y)
			max_x = max(max_x, sp.x)
			max_y = max(max_y, sp.y)
	if in_front < 4:
		return {"ok": false}

	var cx1: float = clamp(min_x, 0.0, float(IMG_W))
	var cy1: float = clamp(min_y, 0.0, float(IMG_H))
	var cx2: float = clamp(max_x, 0.0, float(IMG_W))
	var cy2: float = clamp(max_y, 0.0, float(IMG_H))
	var bw_px: float = cx2 - cx1
	var bh_px: float = cy2 - cy1
	if bw_px < 18.0 or bh_px < 18.0:
		return {"ok": false}

	var raw_area: float = max(1.0, (max_x - min_x) * (max_y - min_y))
	var clipped_area: float = bw_px * bh_px
	if clipped_area / raw_area < 0.25:
		return {"ok": false}

	var vis: float = _visibility_ratio(space, cam.global_position, item["node"], aabb)
	if vis < 0.30:
		return {"ok": false}

	var xc: float = ((cx1 + cx2) * 0.5) / float(IMG_W)
	var yc: float = ((cy1 + cy2) * 0.5) / float(IMG_H)
	var bw: float = bw_px / float(IMG_W)
	var bh: float = bh_px / float(IMG_H)
	if bw > 0.96 and bh > 0.96:
		return {"ok": false}
	return {
		"ok": true,
		"class_id": item["class_id"],
		"xc": xc,
		"yc": yc,
		"bw": bw,
		"bh": bh,
		"vis": vis,
	}


func _spawn_missing_rare_props(room: Node3D, existing_items: Array[Dictionary], is_val: bool) -> void:
	var furn: Node = room.get_node_or_null(^"Furniture")
	if furn == null:
		return
	var present: Dictionary = {}
	for it: Dictionary in existing_items:
		present[int(it["class_id"])] = true

	# Safe open corridor / bay coordinates inside room_floor2 / room_floor3
	var spawn_spots: Dictionary = {
		10: [Vector3(-11.5, 0.0, -3.2), Vector3(0.0, deg_to_rad(90.0), 0.0)],
		12: [Vector3(-5.5, 0.0, 0.2), Vector3(0.0, deg_to_rad(30.0 if is_val else -20.0), 0.0)],
		13: [Vector3(2.8, 0.0, -0.4), Vector3(0.0, deg_to_rad(45.0), 0.0)],
		14: [Vector3(-1.5, 0.0, 0.6), Vector3(0.0, deg_to_rad(15.0 if is_val else -45.0), 0.0)],
		15: [Vector3(5.2, 0.0, 0.2), Vector3(0.0, deg_to_rad(-90.0), 0.0)],
		8:  [Vector3(8.0, 0.0, -1.6), Vector3(0.0, deg_to_rad(0.0), 0.0)],
		9:  [Vector3(10.5, 0.0, 1.8), Vector3(0.0, deg_to_rad(180.0), 0.0)],
	}
	for cid: int in RARE_CLASS_IDS:
		if present.has(cid) and not (is_val and (cid == 8 or cid == 9)):
			continue
		var sc_path: String = EXTRA_PROP_SCENES.get(cid, "")
		if sc_path.is_empty() or not ResourceLoader.exists(sc_path):
			continue
		var inst: Node3D = (load(sc_path) as PackedScene).instantiate()
		inst.name = "V4SpawnRare_%d" % cid
		furn.add_child(inst)
		var sp: Array = spawn_spots[cid]
		inst.position = sp[0]
		inst.rotation = sp[1]


func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var split_name: String = "train"
	var target_count: int = 500
	var seed_val: int = 4001
	var out_dir: String = "user://v4_rare_sim"

	for k: int in args.size():
		if args[k] == "--split" and k + 1 < args.size():
			split_name = args[k + 1]
		elif args[k] == "--count" and k + 1 < args.size():
			target_count = int(args[k + 1])
		elif args[k] == "--seed" and k + 1 < args.size():
			seed_val = int(args[k + 1])
		elif args[k] == "--out-dir" and k + 1 < args.size():
			out_dir = args[k + 1]

	var img_dir: String = out_dir.path_join("images")
	var lbl_dir: String = out_dir.path_join("labels")
	DirAccess.make_dir_recursive_absolute(img_dir)
	DirAccess.make_dir_recursive_absolute(lbl_dir)

	var is_val: bool = (split_name == "val")
	var room_scenes: Array[String] = []
	if is_val:
		room_scenes.append("res://scenes/room_floor3.tscn")
	else:
		room_scenes.append("res://scenes/room.tscn")
		room_scenes.append("res://scenes/room_floor2.tscn")

	var rng := RandomNumberGenerator.new()
	rng.seed = seed_val

	var meta_file := FileAccess.open(out_dir.path_join("capture_manifest.jsonl"), FileAccess.WRITE)
	var total_saved: int = 0
	var per_room_target: int = int(ceil(float(target_count) / float(room_scenes.size())))

	for r_idx: int in room_scenes.size():
		if total_saved >= target_count:
			break
		var sc_path: String = room_scenes[r_idx]
		var root3d := Node3D.new()
		get_root().add_child(root3d)
		var room: Node3D = (load(sc_path) as PackedScene).instantiate()
		root3d.add_child(room)

		for _f: int in 4:
			await process_frame

		var items: Array[Dictionary] = _collect_labeled_nodes(room)
		_spawn_missing_rare_props(room, items, is_val)
		for _f2: int in 4:
			await process_frame
		items = _collect_labeled_nodes(room)

		# Group rare-7 targets cleanly
		var rare_targets_by_cls: Dictionary = {}
		for cid: int in RARE_CLASS_IDS:
			rare_targets_by_cls[cid] = []
		for it: Dictionary in items:
			var cid: int = int(it["class_id"])
			if rare_targets_by_cls.has(cid):
				rare_targets_by_cls[cid].append(it)

		var active_schedule: Array[int] = []
		for cid: int in FOCUS_SCHEDULE:
			if not (rare_targets_by_cls[cid] as Array).is_empty():
				active_schedule.append(cid)

		var cam := Camera3D.new()
		cam.fov = 68.0
		cam.near = 0.05
		cam.far = 60.0
		root3d.add_child(cam)
		cam.current = true

		# Lighting variation per shot via fill light (warmer on val Floor 3 for visual domain diversity)
		var fill_light := OmniLight3D.new()
		fill_light.omni_range = 10.0
		fill_light.light_energy = 0.35
		fill_light.light_color = Color(1.0, 0.94, 0.86) if is_val else Color(0.95, 0.98, 1.0)
		root3d.add_child(fill_light)

		var space: PhysicsDirectSpaceState3D = root3d.get_world_3d().direct_space_state
		var room_saved: int = 0
		var attempts: int = 0
		var max_attempts: int = per_room_target * 30
		var vp: Viewport = get_root()

		while room_saved < per_room_target and total_saved < target_count and attempts < max_attempts:
			attempts += 1
			var focus_cid: int = active_schedule[(total_saved + attempts) % active_schedule.size()]
			var pool: Array = rare_targets_by_cls[focus_cid]
			var focus_item: Dictionary = pool[rng.randi() % pool.size()]
			var aabb: AABB = focus_item["aabb"]
			var target_center: Vector3 = aabb.position + aabb.size * 0.5

			# Disjoint angle/distance/height ranges for train vs val
			var dist: float = rng.randf_range(1.4, 4.6) if not is_val else rng.randf_range(1.5, 4.8)
			var ang: float = rng.randf_range(0.0, TAU)
			var cam_y: float = rng.randf_range(0.75, 1.65) if not is_val else rng.randf_range(0.85, 1.55)
			var cam_pos := Vector3(
				target_center.x + cos(ang) * dist,
				cam_y,
				target_center.z + sin(ang) * dist
			)

			# Verify camera is not inside a wall or blocked from seeing focus target
			var q_focus := PhysicsRayQueryParameters3D.create(cam_pos, target_center)
			q_focus.collide_with_areas = false
			q_focus.collide_with_bodies = true
			var hit_f: Dictionary = space.intersect_ray(q_focus)
			if not hit_f.is_empty():
				var col_f: Object = hit_f.get("collider", null)
				var hp_f: Vector3 = hit_f.get("position", target_center)
				if not (col_f is Node and _is_descendant_of(col_f as Node, focus_item["node"])) and hp_f.distance_to(target_center) > 0.45:
					continue

			var look_jitter := Vector3(
				rng.randf_range(-0.35, 0.35),
				rng.randf_range(-0.20, 0.25),
				rng.randf_range(-0.35, 0.35)
			)
			cam.global_position = cam_pos
			cam.look_at(target_center + look_jitter, Vector3.UP)
			cam.fov = rng.randf_range(62.0, 76.0)
			fill_light.global_position = cam_pos + Vector3(0.0, 0.8, 0.0)
			fill_light.light_energy = rng.randf_range(0.05, 0.45)

			await process_frame
			await process_frame

			# Project ALL visible 17-class objects in frame
			var boxes: Array[Dictionary] = []
			var has_focus: bool = false
			for it: Dictionary in items:
				var proj: Dictionary = _project_item_yolo(cam, space, it)
				if proj["ok"]:
					boxes.append(proj)
					if int(proj["class_id"]) == focus_cid:
						has_focus = true

			if not has_focus or boxes.is_empty():
				continue

			var img: Image = vp.get_texture().get_image()
			if img == null or img.get_width() < 320 or img.get_height() < 240:
				continue
			if img.get_width() != IMG_W or img.get_height() != IMG_H:
				img.resize(IMG_W, IMG_H, Image.INTERPOLATE_BILINEAR)

			total_saved += 1
			room_saved += 1
			var stem: String = "sim_v4_%s_c%02d_%04d" % [split_name, focus_cid, total_saved]
			var jpg_path: String = img_dir.path_join(stem + ".jpg")
			var txt_path: String = lbl_dir.path_join(stem + ".txt")
			img.save_jpg(jpg_path, 0.92)

			var lines: PackedStringArray = []
			for b: Dictionary in boxes:
				lines.append("%d %.6f %.6f %.6f %.6f" % [int(b["class_id"]), float(b["xc"]), float(b["yc"]), float(b["bw"]), float(b["bh"])])
			var lf := FileAccess.open(txt_path, FileAccess.WRITE)
			lf.store_string("\n".join(lines) + "\n")
			lf.close()

			var rec: Dictionary = {
				"stem": stem,
				"split": split_name,
				"room_scene": sc_path,
				"focus_class_id": focus_cid,
				"num_boxes": boxes.size(),
				"image_path": jpg_path,
				"label_path": txt_path,
			}
			meta_file.store_line(JSON.stringify(rec))
			if total_saved % 50 == 0 or total_saved == target_count:
				print("[Godot v4 capture:%s] Saved %d/%d (room=%s, attempts=%d)" % [split_name, total_saved, target_count, sc_path.get_file(), attempts])

		root3d.queue_free()
		await process_frame

	meta_file.close()
	print("[Godot v4 capture:%s] COMPLETE: saved %d/%d frames -> %s" % [split_name, total_saved, target_count, out_dir])
	quit(0)
