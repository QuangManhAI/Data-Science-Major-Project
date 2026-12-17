extends GutTest

const RoomScene: PackedScene = preload("res://scenes/room.tscn")

var room: Room


func before_each() -> void:
	room = RoomScene.instantiate() as Room
	add_child_autofree(room)


func test_has_furniture_and_wall_footprints_inside_hospital() -> void:
	var furniture: Array[Rect2] = room.get_furniture_footprints()
	var walls: Array[Rect2] = room.get_wall_footprints()
	assert_true(furniture.size() >= 15, "expected >= 15 furniture footprints, got %d" % furniture.size())
	assert_true(walls.size() >= 8, "expected >= 8 interior wall footprints, got %d" % walls.size())
	for r: Rect2 in room.get_obstacle_footprints():
		assert_true((r.position.x >= -12.01 and r.end.x <= 14.15) or (r.position.x >= 37.8 and r.end.x <= 64.15) or (r.position.x >= 87.8 and r.end.x <= 114.15), "x inside hospital: %s" % r)
		assert_true(r.position.y >= -9.01 and r.end.y <= 9.01, "z inside hospital: %s" % r)


func test_has_five_sliding_doors() -> void:
	var doorsNode: Node = room.get_node_or_null(^"Doors")
	assert_not_null(doorsNode)
	assert_eq(doorsNode.get_child_count(), 6)
	for child: Node in doorsNode.get_children():
		assert_true(child is SlidingDoor, "%s should be SlidingDoor" % child.name)


func test_ceiling_visibility_toggle() -> void:
	assert_true(room.is_ceiling_visible())
	room.set_ceiling_visible(false)
	assert_false(room.is_ceiling_visible())
	room.set_ceiling_visible(true)
	assert_true(room.is_ceiling_visible())


func test_room_waypoints_and_room_at() -> void:
	var expected_Map := {
		"101": "101",
		"cap_cuu": "101",
		"110": "110",
		"112": "112",
		"nha_thuoc": "nha_thuoc",
		"tiep_don": "tiep_don",
		"ghe_cho": "tiep_don",
		"thang_may": "thang_may",
		"nha_ve_sinh": "thang_may",
		"hanh_lang": "hanh_lang",
	}
	for key: String in expected_Map.keys():
		var wp: Vector3 = room.get_room_waypoint(key)
		assert_eq(room.get_room_at(wp), expected_Map[key], "waypoint for %s should lie in %s" % [key, expected_Map[key]])


func test_free_position_100_calls() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = 42
	var obstacles: Array[Rect2] = room.get_obstacle_footprints()
	for i: int in 100:
		var p: Vector3 = room.get_free_position(0.5, rng)
		assert_eq(p.y, 0.0)
		assert_true(absf(p.x) <= 12.0 and absf(p.z) <= 9.0, "inside hospital: %s" % p)
		for r: Rect2 in obstacles:
			assert_true(Room.distance_to_rect(Vector2(p.x, p.z), r) >= 0.5, "clear of %s: %s" % [r, p])


func test_free_position_in_each_room() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = 99
	var obstacles: Array[Rect2] = room.get_obstacle_footprints()
	for key: String in ["101", "110", "112", "nha_thuoc", "tiep_don", "thang_may", "hanh_lang"]:
		var p: Vector3 = room.get_free_position_in_room(key, 0.4, rng)
		assert_ne(p, Vector3.ZERO, "found free pos in %s" % key)
		assert_eq(room.get_room_at(p), key, "position %s is inside room %s" % [p, key])
		for r: Rect2 in obstacles:
			assert_true(Room.distance_to_rect(Vector2(p.x, p.z), r) >= 0.4, "clear in %s" % key)


func test_free_position_center_is_free() -> void:
	# Giao lộ hành lang chính tại (0, 0, 0) phải hoàn toàn trống.
	assert_true(Room.is_clear(Vector3.ZERO, room.get_obstacle_footprints(), 1.0))


func test_same_seed_same_position() -> void:
	var a := RandomNumberGenerator.new()
	var b := RandomNumberGenerator.new()
	a.seed = 7
	b.seed = 7
	assert_eq(room.get_free_position(0.6, a), room.get_free_position(0.6, b))


func test_impossible_clearance_returns_zero_and_errors() -> void:
	assert_eq(room.get_free_position(10.0), Vector3.ZERO)
	assert_push_error("no free position")


func test_distance_to_rect() -> void:
	var r := Rect2(Vector2(0, 0), Vector2(2, 1))
	assert_almost_eq(Room.distance_to_rect(Vector2(1, 0.5), r), 0.0, 1e-6)
	assert_almost_eq(Room.distance_to_rect(Vector2(3, 0.5), r), 1.0, 1e-6)
	assert_almost_eq(Room.distance_to_rect(Vector2(1, -2), r), 2.0, 1e-6)
	assert_almost_eq(Room.distance_to_rect(Vector2(5, 5), r), 5.0, 1e-6)


func test_has_medical_staff_and_waiting_patients_and_new_props() -> void:
	var furniture: Node = room.get_node_or_null(^"Furniture")
	assert_not_null(furniture)
	for staff_name: String in ["MedicalStaffNurse", "MedicalStaffDoctor"]:
		var staff := furniture.get_node_or_null(NodePath(staff_name)) as HospitalNpc
		assert_not_null(staff, "expected %s in Furniture" % staff_name)
		assert_true(staff.staff_role in ["nurse", "doctor"])
		assert_not_null(staff.get_node_or_null(^"RoleBadge"))
	for i: int in range(1, 7):
		var pat_name: String = "Patient_%02d" % i
		var pat := furniture.get_node_or_null(NodePath(pat_name)) as HospitalNpc
		assert_not_null(pat, "expected %s in Furniture" % pat_name)
		assert_true(pat.is_seated, "%s should initially be seated" % pat_name)
		assert_eq(pat.staff_role, "patient")
	for prop_name: String in [
		"LobbyQueueKiosk",
		"LobbyWaterDispenser",
		"LobbyInfoStandee",
		"LobbySanitizerStand",
		"CorridorSanitizerStand",
		"EmergencyVitalMonitor",
		"EmergencyIVStand",
		"EmergencyStretcherCart",
		"ClinicVitalMonitor",
		"ClinicIVStand",
	]:
		assert_not_null(furniture.get_node_or_null(NodePath(prop_name)), "expected prop %s" % prop_name)

func test_npc_walking_and_pardon_step_aside() -> void:
	var furn: Node = room.get_node_or_null(^"Furniture")
	var doc := furn.get_node_or_null(^"MedicalStaffDoctor") as HospitalNpc
	assert_not_null(doc)
	assert_true(doc.walks, "doctor should patrol corridor")
	assert_true(doc.pardon_enabled, "doctor should have pardon enabled")
	var p_target: Vector3 = HospitalNpc.compute_pardon_target(
		Vector3(0.0, 0.0, 0.0), Vector3(-1.0, 0.0, 0.0), Vector3(1.0, 0.0, 0.0), 0.8
	)
	assert_almost_eq(absf(p_target.z), 0.8, 1e-4, "steps aside perpendicular to robot heading, out of its lane")
	# Already 0.5 m off the robot's line ➔ only 0.3 m more, on the same side (never across the robot's lane)
	var p_side: Vector3 = HospitalNpc.compute_pardon_target(
		Vector3(0.0, 0.0, 0.5), Vector3(-1.0, 0.0, 0.0), Vector3(1.0, 0.0, 0.0), 0.8
	)
	assert_almost_eq(p_side.z, 0.8, 1e-4, "keeps its side and clears the lane")
	var fake_robot := Node3D.new()
	add_child_autofree(fake_robot)
	fake_robot.global_position = doc.global_position + Vector3(0.5, 0.0, 0.0)
	doc.setup_robot(fake_robot)
	await wait_physics_frames(3)
	assert_true(doc.is_pardoning(), "doctor enters pardon state when robot is within trigger distance")
	fake_robot.global_position = doc.global_position + Vector3(5.0, 0.0, 0.0)
	await wait_physics_frames(3)
	assert_false(doc.is_pardoning(), "doctor exits pardon state when robot moves away")


func test_main_entrance_and_robot_dock() -> void:
	var entrance := room.get_node_or_null(^"Doors/Door_Entrance") as SlidingDoor
	assert_not_null(entrance)
	assert_false(entrance.robot_can_open, "robot is geofenced inside the building")
	assert_almost_eq(entrance.global_position.x, -12.1, 1e-3, "entrance sits in the west wall")
	var dock: Dictionary = room.get_robot_dock()
	var pos: Vector3 = dock["position"]
	assert_almost_eq(pos.x, -10.6, 1e-3)
	assert_almost_eq(pos.z, 0.0, 1e-3)
	var fwd := Vector3(-sin(float(dock["yaw"])), 0.0, -cos(float(dock["yaw"])))
	assert_almost_eq(fwd.x, 1.0, 1e-3, "dock faces east, into the corridor")
	assert_true(Room.is_clear(pos, room.get_obstacle_footprints(), 0.6), "dock is clear of furniture")


func test_patient_spawns_in_corridor_or_lobby_clear_of_furniture_and_npcs() -> void:
	var rects: Array[Rect2] = room.get_obstacle_footprints()
	for s: int in 40:
		var rng := RandomNumberGenerator.new()
		rng.seed = s
		for floor_num: int in [1, 2]:
			var p: Vector3 = room.get_patient_spawn_position(floor_num, rng)
			var x: float = p.x - (50.0 if floor_num == 2 else 0.0)
			var in_corridor: bool = Room.PATIENT_CORRIDOR_RECT.has_point(Vector2(x, p.z))
			var in_lobby: bool = Room.PATIENT_LOBBY_RECT.has_point(Vector2(x, p.z))
			assert_true(in_corridor or in_lobby, "seed %d floor %d: %s in a patient area" % [s, floor_num, p])
			assert_true(Room.is_clear_box(p, rects, Room.PATIENT_CLEARANCE_M), "seed %d floor %d clear" % [s, floor_num])
			assert_eq(Room.get_floor(p), floor_num)


func test_patrolling_doctor_keeps_personal_space_then_turns_back() -> void:
	var doc := room.get_node(^"Furniture/MedicalStaffDoctor") as HospitalNpc
	doc.pardon_enabled = false
	var parked := Node3D.new()
	add_child_autofree(parked)
	parked.global_position = Vector3(-0.1, 0.0, -1.35)  # robot parked on the doctor's route
	doc.global_position = Vector3(-1.0, 0.0, -1.35)
	doc._wp_index = 1  # walking east toward (1.8, -1.35)
	doc.setup_robot(parked)
	await wait_physics_frames(2)  # body vào physics space trước (đi bằng move_and_slide, không gán đè vị trí)
	for i: int in 45:
		doc._physics_process(1.0 / 30.0)
		assert_true(Human.flat_distance(doc.global_position, parked.global_position) >= HospitalNpc.PERSONAL_SPACE_M - 1e-4,
				"doctor never steps into the robot's personal space")
	for i: int in 90:
		doc._physics_process(1.0 / 30.0)
	assert_lt(doc.global_position.x, -1.3, "waited > BLOCKED_TURN_S ➔ turned back to its other waypoint")


func test_pardon_spot_never_blocks_a_doorway() -> void:
	var doc := room.get_node(^"Furniture/MedicalStaffDoctor") as HospitalNpc
	assert_true(HospitalNpc.near_doorway(doc, Vector3(0.0, 0.0, -1.5)), "spot in front of room 110's door")
	assert_false(HospitalNpc.near_doorway(doc, Vector3(-2.0, 0.0, -1.35)), "spot on the corridor wall between doors")


func test_dynamic_patient_state_machine() -> void:
	var pat := room.get_node(^"Furniture/Patient_01") as HospitalNpc
	assert_not_null(pat)
	assert_eq(pat.current_state, HospitalNpc.State.SITTING)
	assert_true(pat.is_seated)
	# Trigger standing
	pat._state_timer = 0.01
	pat._physics_process(0.02)
	assert_eq(pat.current_state, HospitalNpc.State.STANDING)
	assert_false(pat.is_seated)
	# Trigger walking
	pat._state_timer = 0.01
	pat._physics_process(0.02)
	assert_eq(pat.current_state, HospitalNpc.State.WALKING)
	# Verify walking advances position
	var p0 := pat.global_position
	pat._physics_process(0.5)
	assert_ne(pat.global_position, p0, "patient position changed while walking")


func test_floor3_rooms_and_elevator() -> void:
	assert_eq(Room.get_floor(Vector3(100.0, 0.0, 0.0)), 3)
	assert_eq(Room.get_room_floor("301"), 3)
	assert_eq(Room.get_room_floor("302"), 3)
	assert_eq(Room.get_room_floor("303"), 3)
	assert_eq(Room.get_room_floor("315"), 3)
	assert_eq(Room.get_room_floor("sanh_t3"), 3)
	var station := room.get_elevator_station(3)
	assert_not_null(station)
	assert_eq(station.current_floor, 3)
	assert_eq(room.get_room_waypoint("301"), Vector3(92.0, 0.0, -5.2))
	assert_eq(room.get_room_waypoint("302"), Vector3(100.0, 0.0, -5.2))
	assert_eq(room.get_room_waypoint("303"), Vector3(108.0, 0.0, -5.2))
	assert_eq(room.get_room_waypoint("315"), Vector3(91.0, 0.0, 5.2))
	assert_eq(room.get_room_at(Vector3(92.0, 0.0, -5.2)), "301")


## Log run_1335: robot trong cửa phòng 315, bệnh nhân vừa giao đứng ngay ô cửa ➔ mọi điểm né ngang "chắn cửa"
## nên NPC đứng im mãi, robot (không lùi) kẹt hơn 30 phút. NPC phải bước hẳn ra khỏi cửa, phía không có robot.
func test_npc_standing_in_doorway_steps_out_for_robot() -> void:
	var robot := (load("res://scenes/robot.tscn") as PackedScene).instantiate() as Robot
	room.add_child(robot)
	var pat := room.get_node(^"Furniture/Patient_03") as HospitalNpc
	robot.global_position = Vector3(91.04, 0.0, 3.41)
	robot.rotation.y = 0.0                      # nhìn −Z: ra hành lang, bệnh nhân ngay trước mặt
	pat.global_position = Vector3(91.19, 0.0, 2.80)
	pat.set_state(HospitalNpc.State.STANDING)
	pat._state_timer = 100.0
	pat._anchor_pos = pat.global_position
	pat.setup_robot(robot)
	robot.set_command(0.8, 0.0)
	await wait_physics_frames(2)
	assert_true(HospitalNpc.near_doorway(pat, pat.global_position), "bệnh nhân đứng trong ô cửa")
	await wait_physics_frames(150)
	assert_lt(robot.global_position.z, 2.0, "robot qua được cửa, ra tới hành lang")
	assert_lt(pat.global_position.z, 2.0, "bệnh nhân lùi ra phía hành lang (không chen vào phòng chỗ robot)")
	assert_gt(Human.flat_distance(pat.global_position, robot.global_position), 0.5, "không đè lên robot")


## Như trên với Human (NPC chính, code pardon riêng) ở cửa phòng 205 (log run_1427).
func test_human_in_doorway_steps_out_for_robot() -> void:
	var robot := (load("res://scenes/robot.tscn") as PackedScene).instantiate() as Robot
	room.add_child(robot)
	var h := (load("res://scenes/human.tscn") as PackedScene).instantiate() as Human
	room.add_child(h)
	h.pardon_enabled = true
	h.setup_robot(robot)
	robot.global_position = Vector3(49.57, 0.0, -3.55)
	var to := Vector3(49.82, 0.0, -2.98) - robot.global_position
	robot.rotation.y = atan2(-to.x, -to.z)      # quay về phía người vừa cảm ơn
	h.global_position = Vector3(49.82, 0.0, -2.98)
	h.end_escort()
	robot.set_command(0.7, -0.1)
	await wait_physics_frames(200)
	assert_gt(robot.global_position.z, -2.0, "robot qua được cửa 205 ra hành lang")


## Robot xin đường ("Xin lỗi, cho tôi đi nhờ ạ"): người đứng chắn bước tránh dù KHÔNG bật tự né và robot đang đứng yên.
## Trước đó họ đứng im (robot không trông vào việc người ta tự né).
func test_make_way_on_request_even_when_pardon_off_and_robot_still() -> void:
	var robot := (load("res://scenes/robot.tscn") as PackedScene).instantiate() as Robot
	room.add_child(robot)
	var pat := room.get_node(^"Furniture/Patient_03") as HospitalNpc
	robot.global_position = Vector3(99.70, 0.0, -3.50)        # trong phòng 302 (log run_1500)
	var p0 := Vector3(99.87, 0.0, -2.89)
	var to := p0 - robot.global_position
	robot.rotation.y = atan2(-to.x, -to.z)
	pat.global_position = p0
	pat.set_state(HospitalNpc.State.STANDING)
	pat._state_timer = 100.0
	pat._anchor_pos = p0
	pat.pardon_enabled = false
	pat.setup_robot(robot)
	robot.set_command(0.0, 0.0)
	await wait_physics_frames(60)
	assert_almost_eq(Human.flat_distance(pat.global_position, p0), 0.0, 0.05, "không ai xin thì đứng yên")
	assert_true(pat.make_way(robot), "được xin đường ➔ nhận lời")
	await wait_physics_frames(150)
	var local: Vector3 = robot.to_local(pat.global_position)
	assert_gt(absf(local.x), 0.6, "đã bước khỏi lối đi trước mặt robot")
	robot.set_command(0.6, 0.0)
	await wait_physics_frames(200)
	assert_gt(robot.global_position.z, -2.0, "robot ra được hành lang")


func test_seated_or_escorted_person_does_not_make_way() -> void:
	var robot := (load("res://scenes/robot.tscn") as PackedScene).instantiate() as Robot
	room.add_child(robot)
	var pat := room.get_node(^"Furniture/Patient_03") as HospitalNpc
	pat.set_state(HospitalNpc.State.SITTING)
	assert_false(pat.make_way(robot))
	pat.set_state(HospitalNpc.State.ESCORTED)
	assert_false(pat.make_way(robot))


## Log run_1932 (t=582–775 s): bệnh nhân tụt lại ở góc cạnh (2.0, 2.3), robot đã đi xa 3.4 m. Điểm vết duy nhất đi
## thẳng tới được cách 0.23 m (< ngưỡng bước lại) ➔ bệnh nhân "đã tới", đứng im mãi, bộ đo kẹt không chạy.
func test_lagging_patient_at_corner_keeps_following_trail() -> void:
	var robot := (load("res://scenes/robot.tscn") as PackedScene).instantiate() as Robot
	room.add_child(robot)
	robot.global_position = Vector3(4.27, 0.0, -0.19)
	robot.rotation.y = -PI * 0.5
	var pat := room.get_node(^"Furniture/Patient_03") as HospitalNpc
	pat.setup_robot(robot)
	pat.set_state(HospitalNpc.State.STANDING)
	pat.global_position = Vector3(2.02, 0.0, 2.32)
	pat.set_state(HospitalNpc.State.ESCORTED)
	RLEnvBridge.reset_escort_follow()
	var trail: Array[Vector3] = []
	var pts: Array[Vector3] = [Vector3(1.96, 0, 2.17), Vector3(1.95, 0, 2.10), Vector3(1.89, 0, 1.66),
			Vector3(1.86, 0, 0.72), Vector3(2.4, 0, 0.2), Vector3(2.88, 0, -0.09), Vector3(3.75, 0, -0.16), robot.global_position]
	for i: int in pts.size() - 1:
		var n: int = maxi(1, int(ceil(Human.flat_distance(pts[i], pts[i + 1]) / RLEnvBridge.TRAIL_SPACING_M)))
		for k: int in n:
			trail.append(pts[i].lerp(pts[i + 1], float(k) / n))
	await wait_physics_frames(2)
	var gap0: float = Human.flat_distance(pat.global_position, robot.global_position)
	for i: int in 100:
		RLEnvBridge.step_escorted_patient(pat, robot.global_position, 0.1, trail, robot.rotation.y)
		await wait_physics_frames(1)
	assert_lt(Human.flat_distance(pat.global_position, robot.global_position), gap0 - 1.5,
			"bệnh nhân đi tiếp theo vết robot, không đứng im ở góc")
	RLEnvBridge.reset_escort_follow()


func test_real_visitors_are_rigged_and_walk_in_hospital() -> void:
	var furn: Node = room.get_node(^"Furniture")
	await wait_physics_frames(2)
	for vname: String in ["RealVisitor_01", "RealVisitor_02", "RealVisitor_03"]:
		var vis := furn.get_node_or_null(NodePath(vname)) as HospitalNpc
		assert_not_null(vis, "expected %s in Furniture" % vname)
		assert_true(vis.walks, "%s should walk" % vname)
		assert_gte(vis.waypoints.size(), 2, "%s should have patrol waypoints" % vname)
		assert_eq(vis.current_state, HospitalNpc.State.WALKING, "%s starts walking" % vname)
		assert_not_null(vis._anim_player, "%s must have embedded AnimationPlayer" % vname)
		assert_true(vis._anim_player.has_animation(&"walk"), "%s must have walk animation" % vname)
		assert_gt(vis._anim_player.get_animation(&"walk").length, 0.9, "%s uses full Rocketbox mocap walk clip" % vname)
		assert_true(vis._anim_player.has_animation(&"idle"), "%s must have idle animation" % vname)
		var walk_anim: Animation = vis._anim_player.get_animation(&"walk")
		var idle_anim: Animation = vis._anim_player.get_animation(&"idle")
		assert_between(walk_anim.length, 0.9, 1.3, "%s walk clip matches Rocketbox mocap ~1.1s cycle" % vname)
		assert_between(idle_anim.length, 3.5, 4.5, "%s idle clip matches Rocketbox mocap ~4.0s cycle" % vname)
		var has_arm_track := false
		for ti: int in walk_anim.get_track_count():
			var tpath: String = String(walk_anim.track_get_path(ti))
			if tpath.contains("Arm"):
				has_arm_track = true
				break
		assert_true(has_arm_track, "%s walk animation must drive arm bones (no frozen arms)" % vname)
		var p0: Vector3 = vis.global_position
		for _i: int in 120:
			vis._physics_process(1.0 / 30.0)
		assert_gt(Human.flat_distance(vis.global_position, p0), 1.0, "%s must advance smoothly without deadlock" % vname)
		assert_eq(vis._anim_player.current_animation, &"walk", "%s plays walk clip while moving" % vname)
