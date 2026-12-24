extends SceneTree
## Generates the unseen 3-floor OOD Test Hospital scenes for EXP-01:
##   - res://scenes/room_test_floor2.tscn
##   - res://scenes/room_test_floor3.tscn
##   - res://scenes/room_test.tscn
##
## Run: godot --headless --path sim_vision/godot -s res://tools/build_test_hospital.gd

const ROOM_TEST_SCRIPT = preload("res://scripts/room_test.gd")

const TEX_FLOOR_COL = preload("res://assets/textures/floor_tiles028/Color.jpg")
const TEX_FLOOR_NRM = preload("res://assets/textures/floor_tiles028/NormalGL.jpg")
const TEX_FLOOR_RGH = preload("res://assets/textures/floor_tiles028/Roughness.jpg")
const TEX_WALL_COL = preload("res://assets/textures/wall_paintedplaster017/Color.jpg")
const TEX_WALL_NRM = preload("res://assets/textures/wall_paintedplaster017/NormalGL.jpg")
const TEX_WALL_RGH = preload("res://assets/textures/wall_paintedplaster017/Roughness.jpg")
const TEX_CEIL_COL = preload("res://assets/textures/ceiling_officeceiling001/Color.jpg")
const TEX_CEIL_NRM = preload("res://assets/textures/ceiling_officeceiling001/NormalGL.jpg")
const TEX_CEIL_RGH = preload("res://assets/textures/ceiling_officeceiling001/Roughness.jpg")

const P_DOOR = preload("res://scenes/props/sliding_door.tscn")
const P_ELEV = preload("res://scenes/props/elevator_station.tscn")
const P_BED = preload("res://scenes/props/hospital_bed.tscn")
const P_BENCH = preload("res://scenes/props/waiting_bench.tscn")
const P_COUNTER = preload("res://scenes/props/reception_counter.tscn")
const P_SIGN = preload("res://scenes/props/hospital_sign.tscn")
const P_PCCC = preload("res://scenes/props/pccc_station.tscn")
const P_BIN = preload("res://scenes/props/medical_waste_bin.tscn")
const P_TROLLEY = preload("res://scenes/props/medical_trolley.tscn")
const P_SCREEN = preload("res://scenes/props/medical_screen.tscn")
const P_WC = preload("res://scenes/props/wc_station.tscn")
const P_BOARD = preload("res://scenes/props/medical_wall_board.tscn")
const P_KIOSK = preload("res://scenes/props/queue_kiosk.tscn")
const P_WATER = preload("res://scenes/props/water_dispenser.tscn")
const P_SANITIZER = preload("res://scenes/props/sanitizer_stand.tscn")
const P_MONITOR = preload("res://scenes/props/vital_monitor.tscn")
const P_IV = preload("res://scenes/props/iv_stand.tscn")
const P_STRETCHER = preload("res://scenes/props/stretcher_cart.tscn")
const P_STANDEE = preload("res://scenes/props/info_standee.tscn")

const P_NURSE = preload("res://scenes/props/npc_medical_nurse.tscn")
const P_DOCTOR = preload("res://scenes/props/npc_medical_doctor.tscn")
const P_PAT_F02 = preload("res://scenes/props/npc_patient_f02.tscn")
const P_PAT_M03 = preload("res://scenes/props/npc_patient_elder_m03.tscn")
const P_PAT_F09 = preload("res://scenes/props/npc_patient_elder_f09.tscn")
const P_PAT_M05 = preload("res://scenes/props/npc_patient_m05.tscn")
const P_PAT_M14 = preload("res://scenes/props/npc_patient_elder_m14.tscn")
const P_PAT_F08 = preload("res://scenes/props/npc_patient_f08.tscn")
const P_PAT_M02 = preload("res://scenes/props/npc_patient_m02.tscn")

const P_DESK = preload("res://assets/models/metal_office_desk/metal_office_desk_1k.gltf")
const P_ARMCHAIR = preload("res://assets/models/modern_arm_chair_01/modern_arm_chair_01_1k.gltf")
const P_CHAIR = preload("res://assets/models/plastic_monobloc_chair_01/plastic_monobloc_chair_01_1k.gltf")
const P_PLANT = preload("res://assets/models/potted_plant_02/potted_plant_02_1k.gltf")
const P_WET_SIGN = preload("res://assets/models/WetFloorSign_01/WetFloorSign_01_1k.gltf")
const P_WHEELCHAIR = preload("res://assets/models/wheelchair_01/wheelchair_01_1k.gltf")
const P_SHELF = preload("res://assets/models/Shelf_01/Shelf_01_1k.gltf")

var _mat_floor: StandardMaterial3D
var _mat_wall: StandardMaterial3D
var _mat_dado: StandardMaterial3D
var _mat_ceil: StandardMaterial3D
var _mat_plaza: StandardMaterial3D
var _mat_canopy: StandardMaterial3D
var _mat_dock: StandardMaterial3D


func _init() -> void:
	_init_materials()
	var f2_path := "res://scenes/room_test_floor2.tscn"
	var f3_path := "res://scenes/room_test_floor3.tscn"
	var f1_path := "res://scenes/room_test.tscn"

	var f2 := _build_floor2()
	_save_scene(f2, f2_path)
	f2.free()

	var f3 := _build_floor3()
	_save_scene(f3, f3_path)
	f3.free()

	var f1 := _build_floor1(f2_path, f3_path)
	_save_scene(f1, f1_path)
	f1.free()

	print("build_test_hospital: generated room_test.tscn + Floor2 + Floor3")
	quit()


func _init_materials() -> void:
	# Warm sandstone terrazzo floor (vs cool white/blue floor_tiles028 in room.tscn)
	_mat_floor = StandardMaterial3D.new()
	_mat_floor.albedo_color = Color(0.76, 0.72, 0.64, 1.0)
	_mat_floor.albedo_texture = TEX_FLOOR_COL
	_mat_floor.roughness = 0.75
	_mat_floor.roughness_texture = TEX_FLOOR_RGH
	_mat_floor.normal_enabled = true
	_mat_floor.normal_texture = TEX_FLOOR_NRM
	_mat_floor.uv1_scale = Vector3(0.38, 0.38, 0.38)
	_mat_floor.uv1_triplanar = true
	_mat_floor.uv1_world_triplanar = true

	# Cool pale sage/blue-gray walls
	_mat_wall = StandardMaterial3D.new()
	_mat_wall.albedo_color = Color(0.76, 0.84, 0.85, 1.0)
	_mat_wall.albedo_texture = TEX_WALL_COL
	_mat_wall.roughness = 0.88
	_mat_wall.roughness_texture = TEX_WALL_RGH
	_mat_wall.normal_enabled = true
	_mat_wall.normal_texture = TEX_WALL_NRM
	_mat_wall.uv1_scale = Vector3(0.45, 0.45, 0.45)
	_mat_wall.uv1_triplanar = true
	_mat_wall.uv1_world_triplanar = true

	_mat_dado = StandardMaterial3D.new()
	_mat_dado.albedo_color = Color(0.24, 0.38, 0.42, 1.0)
	_mat_dado.roughness = 0.7

	_mat_ceil = StandardMaterial3D.new()
	_mat_ceil.albedo_color = Color(0.92, 0.90, 0.85, 1.0)
	_mat_ceil.albedo_texture = TEX_CEIL_COL
	_mat_ceil.roughness_texture = TEX_CEIL_RGH
	_mat_ceil.normal_enabled = true
	_mat_ceil.normal_texture = TEX_CEIL_NRM
	_mat_ceil.uv1_scale = Vector3(0.5, 0.5, 0.5)
	_mat_ceil.uv1_triplanar = true
	_mat_ceil.uv1_world_triplanar = true

	_mat_plaza = StandardMaterial3D.new()
	_mat_plaza.albedo_color = Color(0.54, 0.56, 0.55, 1.0)
	_mat_plaza.roughness = 0.92

	_mat_canopy = StandardMaterial3D.new()
	_mat_canopy.albedo_color = Color(0.18, 0.42, 0.52, 1.0)
	_mat_canopy.metallic = 0.25
	_mat_canopy.roughness = 0.4

	_mat_dock = StandardMaterial3D.new()
	_mat_dock.albedo_color = Color(0.12, 0.58, 0.72, 1.0)
	_mat_dock.emission_enabled = true
	_mat_dock.emission = Color(0.12, 0.58, 0.72, 1.0)
	_mat_dock.emission_energy_multiplier = 0.6


func _save_scene(root: Node, path: String) -> void:
	var packed := PackedScene.new()
	var err := packed.pack(root)
	assert(err == OK, "pack failed for %s: %d" % [path, err])
	var serr := ResourceSaver.save(packed, path)
	assert(serr == OK, "save failed for %s: %d" % [path, serr])


func _add_node(parent: Node, child: Node, owner_root: Node) -> Node:
	parent.add_child(child)
	child.owner = owner_root
	return child


func _add_prop(parent: Node, packed: PackedScene, node_name: String, pos: Vector3, owner_root: Node, rot_y: float = 0.0) -> Node:
	var inst := packed.instantiate()
	inst.name = node_name
	inst.position = pos
	inst.rotation.y = rot_y
	parent.add_child(inst)
	inst.owner = owner_root
	return inst


func _add_box_body(parent_body: StaticBody3D, prefix: String, pos: Vector3, size: Vector3, mat: Material, owner_root: Node, with_dado: bool = false) -> MeshInstance3D:
	var mesh := BoxMesh.new()
	mesh.material = mat
	mesh.size = size
	var mi := MeshInstance3D.new()
	mi.name = prefix
	mi.position = pos
	mi.mesh = mesh
	_add_node(parent_body, mi, owner_root)

	if with_dado:
		var dm := BoxMesh.new()
		dm.material = _mat_dado
		dm.size = Vector3(size.x + (0.03 if size.x < size.z else 0.0), 1.05, size.z + (0.03 if size.z < size.x else 0.0))
		var di := MeshInstance3D.new()
		di.name = prefix + "_Dado"
		di.position = Vector3(pos.x, 0.525, pos.z)
		di.mesh = dm
		_add_node(parent_body, di, owner_root)

	var shape := BoxShape3D.new()
	shape.size = size
	var cs := CollisionShape3D.new()
	cs.name = prefix + "_Col"
	cs.position = pos
	cs.shape = shape
	_add_node(parent_body, cs, owner_root)
	return mi


func _add_static_gltf(parent: Node, gltf_scene: PackedScene, node_name: String, pos: Vector3, col_size: Vector3, owner_root: Node, rot_y: float = 0.0) -> StaticBody3D:
	var sb := StaticBody3D.new()
	sb.name = node_name
	sb.position = pos
	sb.rotation.y = rot_y
	_add_node(parent, sb, owner_root)

	var model := gltf_scene.instantiate()
	model.name = "Model"
	sb.add_child(model)
	model.owner = owner_root

	var cs := CollisionShape3D.new()
	cs.name = "Collision"
	var bs := BoxShape3D.new()
	bs.size = col_size
	cs.shape = bs
	cs.position = Vector3(0.0, col_size.y * 0.5, 0.0)
	_add_node(sb, cs, owner_root)
	return sb


func _add_door(parent: Node, node_name: String, pos: Vector3, label: String, owner_root: Node, rot_y: float = 0.0, can_open: bool = true) -> void:
	var d := P_DOOR.instantiate() as SlidingDoor
	d.name = node_name
	d.position = pos
	d.rotation.y = rot_y
	d.door_label = label
	d.robot_can_open = can_open
	parent.add_child(d)
	d.owner = owner_root


func _add_light(parent: Node, node_name: String, pos: Vector3, col: Color, energy: float, rng: float, owner_root: Node, shadows: bool = false) -> void:
	var l := OmniLight3D.new()
	l.name = node_name
	l.position = pos
	l.light_color = col
	l.light_energy = energy
	l.omni_range = rng
	l.shadow_enabled = shadows
	_add_node(parent, l, owner_root)


func _add_npc(parent: Node, packed: PackedScene, node_name: String, pos: Vector3, rot_y: float, owner_root: Node,
		role: String = "", seated: bool = false, walks: bool = false, wps: Array[Vector3] = [], sit_range: Vector2 = Vector2(14.0, 26.0)) -> void:
	var npc := packed.instantiate() as HospitalNpc
	npc.name = node_name
	npc.position = pos
	npc.rotation.y = rot_y
	if not role.is_empty():
		npc.staff_role = role
	npc.is_seated = seated
	npc.walks = walks
	npc.pardon_enabled = true
	if not wps.is_empty():
		npc.waypoints = wps
	npc.sit_duration_range = sit_range
	parent.add_child(npc)
	npc.owner = owner_root


func _build_shell(root: Node, sx: float, sz: float, h: float, owner_root: Node, with_south_entrance_x: float = INF) -> StaticBody3D:
	var shell := StaticBody3D.new()
	shell.name = "Shell"
	_add_node(root, shell, owner_root)

	_add_box_body(shell, "Floor", Vector3(0, -0.1, 0), Vector3(sx + 0.4, 0.2, sz + 0.4), _mat_floor, owner_root)
	_add_box_body(shell, "Ceiling", Vector3(0, h + 0.1, 0), Vector3(sx + 0.4, 0.2, sz + 0.4), _mat_ceil, owner_root)

	var hx := sx * 0.5
	var hz := sz * 0.5
	_add_box_body(shell, "WallNorth", Vector3(0, h * 0.5, -hz - 0.1), Vector3(sx + 0.2, h, 0.2), _mat_wall, owner_root, true)
	_add_box_body(shell, "WallEast", Vector3(hx + 0.1, h * 0.5, 0), Vector3(0.2, h, sz + 0.2), _mat_wall, owner_root, true)
	_add_box_body(shell, "WallWest", Vector3(-hx - 0.1, h * 0.5, 0), Vector3(0.2, h, sz + 0.2), _mat_wall, owner_root, true)

	if is_finite(with_south_entrance_x):
		var gap_lo := with_south_entrance_x - 1.0
		var gap_hi := with_south_entrance_x + 1.0
		var w1 := gap_lo - (-hx - 0.1)
		var w2 := (hx + 0.1) - gap_hi
		_add_box_body(shell, "WallSouthWest", Vector3((-hx - 0.1 + gap_lo) * 0.5, h * 0.5, hz + 0.1), Vector3(w1, h, 0.2), _mat_wall, owner_root, true)
		_add_box_body(shell, "WallSouthEast", Vector3((gap_hi + hx + 0.1) * 0.5, h * 0.5, hz + 0.1), Vector3(w2, h, 0.2), _mat_wall, owner_root, true)
		_add_box_body(shell, "WallSouthLintel", Vector3(with_south_entrance_x, 2.8, hz + 0.1), Vector3(2.0, 0.8, 0.2), _mat_wall, owner_root)
	else:
		_add_box_body(shell, "WallSouth", Vector3(0, h * 0.5, hz + 0.1), Vector3(sx + 0.2, h, 0.2), _mat_wall, owner_root, true)
	return shell


func _build_floor1(f2_path: String, f3_path: String) -> Node3D:
	var root := Node3D.new()
	root.name = "Room"
	root.set_script(ROOM_TEST_SCRIPT)

	var h := 3.2
	_build_shell(root, 26.0, 22.0, h, root, -8.0)

	# Interior walls forming L-shaped / T-junction + SE lobby-to-clinic loop
	var iw := StaticBody3D.new()
	iw.name = "InteriorWalls"
	_add_node(root, iw, root)

	# Dividers & wing walls (thickness 0.18m)
	_add_box_body(iw, "Div_Pharm_112", Vector3(-4.5, h * 0.5, -6.6), Vector3(0.18, h, 8.8), _mat_wall, root, true)
	_add_box_body(iw, "Wall_EastElevBay", Vector3(4.0, h * 0.5, -6.6), Vector3(0.18, h, 8.8), _mat_wall, root, true)

	# North corridor wall at Z = -2.2 (X in [-13, +4]), doors at -8.5 (nha_thuoc) & -0.2 (112)
	_add_box_body(iw, "NorthCorr_1", Vector3(-11.24, h * 0.5, -2.2), Vector3(3.52, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "NorthCorr_2", Vector3(-4.35, h * 0.5, -2.2), Vector3(6.34, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "NorthCorr_3", Vector3(2.39, h * 0.5, -2.2), Vector3(3.22, h, 0.18), _mat_wall, root, true)

	# Lobby separation wall at Z = +1.0 (X in [-13, +4]), open 3.2m portal X in [-4.0, -0.8]
	_add_box_body(iw, "SouthCorr_West", Vector3(-8.5, h * 0.5, 1.0), Vector3(9.0, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "SouthCorr_East", Vector3(1.6, h * 0.5, 1.0), Vector3(4.8, h, 0.18), _mat_wall, root, true)

	# Lobby-to-Clinic-Wing wall at X = +4.0 (Z in [1.0, 11.0]), open 2.8m portal Z in [7.0, 9.8]
	_add_box_body(iw, "ClinicWest_North", Vector3(4.0, h * 0.5, 4.0), Vector3(0.18, h, 6.0), _mat_wall, root, true)
	_add_box_body(iw, "ClinicWest_South", Vector3(4.0, h * 0.5, 10.4), Vector3(0.18, h, 1.2), _mat_wall, root, true)

	# East Clinic rooms wall at X = +6.8 (Z in [-11, +11]), doors at Z=-6.2 (WC), Z=-0.5 (110), Z=+6.5 (101)
	_add_box_body(iw, "EastRooms_1", Vector3(6.8, h * 0.5, -9.09), Vector3(0.18, h, 3.82), _mat_wall, root, true)
	_add_box_body(iw, "EastRooms_2", Vector3(6.8, h * 0.5, -3.35), Vector3(0.18, h, 3.74), _mat_wall, root, true)
	_add_box_body(iw, "EastRooms_3", Vector3(6.8, h * 0.5, 3.0), Vector3(0.18, h, 5.04), _mat_wall, root, true)
	_add_box_body(iw, "EastRooms_4", Vector3(6.8, h * 0.5, 9.24), Vector3(0.18, h, 3.52), _mat_wall, root, true)

	# Room partitions X in [6.8, 13.0]
	_add_box_body(iw, "Div_WC_110", Vector3(9.9, h * 0.5, -4.5), Vector3(6.2, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "Div_110_101", Vector3(9.9, h * 0.5, 2.5), Vector3(6.2, h, 0.18), _mat_wall, root, true)

	# Sliding Doors
	var doors := Node3D.new()
	doors.name = "Doors"
	_add_node(root, doors, root)
	_add_door(doors, "Door_Pharmacy", Vector3(-8.5, 0, -2.2), "NHÀ THUỐC", root)
	_add_door(doors, "Door_112", Vector3(-0.2, 0, -2.2), "112 - PHÒNG KHÁM NỘI", root)
	_add_door(doors, "Door_WC", Vector3(6.8, 0, -6.2), "NHÀ VỆ SINH", root, PI * 0.5)
	_add_door(doors, "Door_110", Vector3(6.8, 0, -0.5), "110 - XÉT NGHIỆM MÁU", root, PI * 0.5)
	_add_door(doors, "Door_101", Vector3(6.8, 0, 6.5), "101 - KHOA CẤP CỨU", root, PI * 0.5)
	_add_door(doors, "Door_Entrance", Vector3(-8.0, 0, 11.1), "LỐI VÀO CHÍNH", root, 0.0, false)

	# South-West Entrance & RobotDock facing North (yaw = 0.0)
	var ent := Node3D.new()
	ent.name = "Entrance"
	_add_node(root, ent, root)
	var plaza_m := BoxMesh.new()
	plaza_m.material = _mat_plaza
	plaza_m.size = Vector3(8.0, 0.1, 5.0)
	var plaza := MeshInstance3D.new()
	plaza.name = "Plaza"
	plaza.position = Vector3(-8.0, -0.05, 13.7)
	plaza.mesh = plaza_m
	_add_node(ent, plaza, root)

	var dock := Marker3D.new()
	dock.name = "RobotDock"
	dock.position = Vector3(-8.0, 0.0, 9.4)
	dock.rotation.y = 0.0  # facing -Z (North into South Lobby)
	_add_node(ent, dock, root)
	var pad_m := CylinderMesh.new()
	pad_m.material = _mat_dock
	pad_m.top_radius = 0.45
	pad_m.bottom_radius = 0.45
	pad_m.height = 0.01
	var pad := MeshInstance3D.new()
	pad.name = "Pad"
	pad.position = Vector3(0, 0.006, 0)
	pad.mesh = pad_m
	_add_node(dock, pad, root)

	# Furniture + Bottleneck Clutter + Elevator + NPCs
	var furn := Node3D.new()
	furn.name = "Furniture"
	_add_node(root, furn, root)

	# Elevator at North end of Clinic Wing facing South (+Z)
	var elev := P_ELEV.instantiate() as ElevatorStation
	elev.name = "HospitalElevator"
	elev.position = Vector3(5.4, 0.0, -8.6)
	elev.rotation.y = 0.0
	elev.current_floor = 1
	furn.add_child(elev)
	elev.owner = root

	# Central South Lobby Reception Island + Waiting Benches + Kiosk + Standee + Sanitizer
	_add_prop(furn, P_COUNTER, "LobbyReceptionCounter", Vector3(-2.5, 0, 6.2), root, 0.0)
	_add_prop(furn, P_BENCH, "LobbyBenchWest", Vector3(-12.2, 0, 5.8), root, PI * 0.5)
	_add_prop(furn, P_BENCH, "LobbyBenchNorth", Vector3(-8.5, 0, 1.8), root, 0.0)
	_add_prop(furn, P_KIOSK, "LobbyQueueKiosk", Vector3(-5.8, 0, 8.8), root, PI)
	_add_prop(furn, P_WATER, "LobbyWaterDispenser", Vector3(2.8, 0, 2.2), root, 0.0)
	_add_prop(furn, P_STANDEE, "LobbyInfoStandee", Vector3(-11.8, 0, 9.8), root, PI * 0.25)
	_add_prop(furn, P_SANITIZER, "LobbySanitizerStand", Vector3(-0.2, 0, 2.0), root, 0.0)
	_add_static_gltf(furn, P_WET_SIGN, "CornerWetSign", Vector3(-4.7, 0, 3.3), Vector3(0.42, 0.72, 0.42), root, 0.4)
	_add_static_gltf(furn, P_PLANT, "IslandPlant", Vector3(2.8, 0, 9.8), Vector3(0.55, 1.3, 0.55), root)

	# Corridor Bottlenecks (keeping >= 1.90m clear lane)
	_add_prop(furn, P_STRETCHER, "CorridorBottleneckStretcher", Vector3(1.5, 0, -1.65), root, PI * 0.5)
	_add_static_gltf(furn, P_WHEELCHAIR, "JunctionWheelchair", Vector3(6.2, 0, 2.2), Vector3(0.68, 0.92, 0.92), root, -PI * 0.5)
	_add_prop(furn, P_TROLLEY, "ClinicWingTrolley", Vector3(4.5, 0, 4.5), root, 0.0)
	_add_prop(furn, P_PCCC, "CorridorPCCC", Vector3(-12.3, 0, -0.5), root, PI * 0.5)
	_add_prop(furn, P_SANITIZER, "JunctionSanitizer", Vector3(4.5, 0, -2.5), root, PI * 0.5)
	_add_prop(furn, P_SIGN, "JunctionSign", Vector3(5.4, 2.7, -0.6), root, 0.0)

	# Room interiors (keeping >= 1.2m around every waypoint)
	# Pharmacy (nha_thuoc: wp -8.5, -6.2)
	_add_static_gltf(furn, P_SHELF, "PharmShelf1", Vector3(-11.8, 0, -9.5), Vector3(1.1, 2.1, 0.55), root)
	_add_static_gltf(furn, P_SHELF, "PharmShelf2", Vector3(-9.8, 0, -9.8), Vector3(1.1, 2.1, 0.55), root)
	_add_static_gltf(furn, P_DESK, "PharmDesk", Vector3(-6.2, 0, -8.5), Vector3(1.4, 0.76, 0.75), root)
	_add_prop(furn, P_BIN, "PharmBin", Vector3(-12.0, 0, -4.5), root)

	# Room 112 (wp -0.2, -6.0)
	_add_prop(furn, P_BED, "R112_Bed", Vector3(2.2, 0, -9.0), root, 0.0)
	_add_static_gltf(furn, P_DESK, "R112_Desk", Vector3(-2.6, 0, -8.8), Vector3(1.4, 0.76, 0.75), root)
	_add_static_gltf(furn, P_CHAIR, "R112_Chair", Vector3(-2.6, 0, -7.6), Vector3(0.58, 0.85, 0.58), root)
	_add_prop(furn, P_SCREEN, "R112_Screen", Vector3(0.5, 0, -9.2), root)

	# Room WC (wp 9.8, -7.5)
	_add_prop(furn, P_WC, "WC_Station", Vector3(11.6, 0, -9.4), root, -PI * 0.5)
	_add_prop(furn, P_BIN, "WC_Bin", Vector3(8.2, 0, -9.8), root)

	# Room 110 (wp 9.8, -0.5)
	_add_static_gltf(furn, P_DESK, "R110_Desk", Vector3(11.6, 0, -2.5), Vector3(1.4, 0.76, 0.75), root, PI * 0.5)
	_add_prop(furn, P_TROLLEY, "R110_Trolley", Vector3(11.8, 0, 1.2), root)
	_add_static_gltf(furn, P_ARMCHAIR, "R110_Armchair", Vector3(9.6, 0, -3.2), Vector3(0.82, 1.0, 0.98), root)

	# Room 101 Emergency (wp 9.8, +6.5)
	_add_prop(furn, P_BED, "R101_Bed", Vector3(11.6, 0, 9.0), root, PI * 0.5)
	_add_prop(furn, P_MONITOR, "R101_Monitor", Vector3(12.2, 0, 4.5), root, -PI * 0.5)
	_add_prop(furn, P_IV, "R101_IV", Vector3(12.0, 0, 7.6), root)
	_add_prop(furn, P_STRETCHER, "R101_Stretcher", Vector3(8.5, 0, 9.4), root, PI * 0.5)

	# NPCs: Nurse behind island, 2-3 patrolling walkers, lobby seated/standing patients
	_add_npc(furn, P_NURSE, "MedicalStaffNurse", Vector3(-2.5, 0, 7.6), PI, root, "nurse", false, false)
	var doc_wps: Array[Vector3] = [Vector3(5.3, 0, -5.0), Vector3(5.3, 0, 7.0)]
	_add_npc(furn, P_DOCTOR, "MedicalStaffDoctor", Vector3(5.3, 0, -5.0), 0.0, root, "doctor", false, true, doc_wps)

	var p1_wps: Array[Vector3] = [Vector3(-8.5, 0, -0.5), Vector3(4.5, 0, -0.5), Vector3(-8.5, 0, -0.5)]
	_add_npc(furn, P_PAT_F02, "Patient_01", Vector3(-7.0, 0, -0.5), 0.0, root, "patient", false, true, p1_wps)

	var p2_wps: Array[Vector3] = [Vector3(-6.0, 0, 3.0), Vector3(1.8, 0, 3.0), Vector3(1.8, 0, 8.8), Vector3(-6.0, 0, 8.8), Vector3(-6.0, 0, 3.0)]
	_add_npc(furn, P_PAT_M05, "Patient_02", Vector3(1.8, 0, 3.2), 0.0, root, "patient", false, true, p2_wps)

	_add_npc(furn, P_PAT_M03, "Patient_03", Vector3(-12.2, 0, 5.55), PI * 0.5, root, "patient", true, false)
	_add_npc(furn, P_PAT_F09, "Patient_04", Vector3(-8.25, 0, 1.8), 0.0, root, "patient", true, false)
	_add_npc(furn, P_PAT_M14, "Patient_05", Vector3(-5.0, 0, 4.4), 0.5, root, "patient", false, false)
	_add_npc(furn, P_PAT_F08, "Patient_06", Vector3(1.2, 0, 5.4), -0.4, root, "patient", false, false)
	_add_npc(furn, P_PAT_M02, "Patient_07", Vector3(-2.8, 0, 2.2), 0.2, root, "patient", false, false)

	# WorldEnvironment + Mixed Warm/Cool Lighting
	var sky_mat := ProceduralSkyMaterial.new()
	var sky := Sky.new()
	sky.sky_material = sky_mat
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.55
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.ssao_enabled = true
	env.sdfgi_enabled = true
	env.sdfgi_use_occlusion = true
	var we := WorldEnvironment.new()
	we.name = "WorldEnvironment"
	we.environment = env
	_add_node(root, we, root)

	var sun := DirectionalLight3D.new()
	sun.name = "Sun"
	sun.rotation = Vector3(-0.6, 0.3, 0.0)
	sun.light_energy = 1.4
	sun.shadow_enabled = true
	_add_node(root, sun, root)

	# Warm lobby lights vs cooler, slightly dimmer clinic wing lights
	_add_light(root, "LightLobbySW", Vector3(-7.0, 2.9, 6.5), Color(1.0, 0.91, 0.78), 1.4, 11.0, root, true)
	_add_light(root, "LightLobbyIsland", Vector3(-1.0, 2.9, 6.0), Color(1.0, 0.93, 0.82), 1.4, 11.0, root, true)
	_add_light(root, "LightHorizCorr", Vector3(-3.0, 2.9, -0.6), Color(0.95, 0.96, 0.98), 1.1, 10.0, root, true)
	_add_light(root, "LightClinicNorth", Vector3(5.4, 2.9, -5.5), Color(0.82, 0.91, 1.0), 0.95, 9.0, root, false)
	_add_light(root, "LightClinicSouth", Vector3(5.4, 2.9, 4.5), Color(0.84, 0.92, 1.0), 1.0, 9.0, root, false)
	_add_light(root, "LightPharmacy", Vector3(-8.5, 2.9, -6.2), Color(1.0, 0.95, 0.88), 1.15, 8.5, root, false)
	_add_light(root, "Light112", Vector3(-0.2, 2.9, -6.2), Color(0.90, 0.95, 1.0), 1.1, 8.5, root, false)
	_add_light(root, "Light110", Vector3(9.8, 2.9, -0.5), Color(0.86, 0.93, 1.0), 1.1, 8.0, root, false)
	_add_light(root, "Light101", Vector3(9.8, 2.9, 6.5), Color(0.94, 0.96, 1.0), 1.2, 8.5, root, false)

	# Instance Floor 2 (+50m) & Floor 3 (+100m)
	var f2_scene := load(f2_path) as PackedScene
	var f2_node := f2_scene.instantiate()
	f2_node.name = "Floor2"
	f2_node.position = Vector3(50.0, 0.0, 0.0)
	root.add_child(f2_node)
	f2_node.owner = root

	var f3_scene := load(f3_path) as PackedScene
	var f3_node := f3_scene.instantiate()
	f3_node.name = "Floor3"
	f3_node.position = Vector3(100.0, 0.0, 0.0)
	root.add_child(f3_node)
	f3_node.owner = root

	return root


func _build_floor2() -> Node3D:
	var root := Node3D.new()
	root.name = "Floor2"
	var h := 3.2
	_build_shell(root, 26.0, 20.0, h, root)

	var iw := StaticBody3D.new()
	iw.name = "InteriorWalls"
	_add_node(root, iw, root)

	# West Vertical Elevator Wing X in [-7.0, -3.8] (width 3.2m)
	# Wall X=-7.0 separates WC (Z < -1.5, door Z=-4.2) & 220 (Z > 1.5, door Z=5.5)
	_add_box_body(iw, "F2_WestRooms_1", Vector3(-7.0, h * 0.5, -7.59), Vector3(0.18, h, 4.82), _mat_wall, root, true)
	_add_box_body(iw, "F2_WestRooms_2", Vector3(-7.0, h * 0.5, 0.65), Vector3(0.18, h, 7.74), _mat_wall, root, true)
	_add_box_body(iw, "F2_WestRooms_3", Vector3(-7.0, h * 0.5, 8.24), Vector3(0.18, h, 3.52), _mat_wall, root, true)
	_add_box_body(iw, "F2_Div_WC_220", Vector3(-10.0, h * 0.5, 0.0), Vector3(6.0, h, 0.18), _mat_wall, root, true)

	# Wall X=-3.8 separates elevator wing from 205 (North) and sanh_t2 (South)
	_add_box_body(iw, "F2_ElevWall_N", Vector3(-3.8, h * 0.5, -5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)
	_add_box_body(iw, "F2_ElevWall_S", Vector3(-3.8, h * 0.5, 5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)

	# Main Horizontal Corridor Z in [-1.5, +1.5] (3.0m wide) from X=-3.8 to +13.0
	# North corridor wall at Z=-1.5 with doors at X=+0.2 (205) and X=+8.5 (201/204)
	_add_box_body(iw, "F2_NorthCorr_1", Vector3(-2.29, h * 0.5, -1.5), Vector3(3.02, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F2_NorthCorr_2", Vector3(4.35, h * 0.5, -1.5), Vector3(6.34, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F2_NorthCorr_3", Vector3(11.24, h * 0.5, -1.5), Vector3(3.52, h, 0.18), _mat_wall, root, true)

	# South corridor wall at Z=+1.5 with open portal for sanh_t2 (X in [-0.8, +1.2]) and door at X=+8.5 (210)
	_add_box_body(iw, "F2_SouthCorr_1", Vector3(-2.3, h * 0.5, 1.5), Vector3(3.0, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F2_SouthCorr_2", Vector3(4.36, h * 0.5, 1.5), Vector3(6.32, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F2_SouthCorr_3", Vector3(11.24, h * 0.5, 1.5), Vector3(3.52, h, 0.18), _mat_wall, root, true)

	# Dividers between X=4.5 rooms
	_add_box_body(iw, "F2_Div_205_201", Vector3(4.5, h * 0.5, -5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)
	_add_box_body(iw, "F2_Div_Sanh_210", Vector3(4.5, h * 0.5, 5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)

	var doors := Node3D.new()
	doors.name = "Doors"
	_add_node(root, doors, root)
	_add_door(doors, "Door_WC_T2", Vector3(-7.0, 0, -4.2), "NHÀ VỆ SINH T2", root, PI * 0.5)
	_add_door(doors, "Door_220", Vector3(-7.0, 0, 5.5), "220 - DA LIỄU", root, PI * 0.5)
	_add_door(doors, "Door_205", Vector3(0.2, 0, -1.5), "205 - TIÊU HÓA", root)
	_add_door(doors, "Door_201", Vector3(8.5, 0, -1.5), "201/204 - X-QUANG CT", root)
	_add_door(doors, "Door_210", Vector3(8.5, 0, 1.5), "210 - TAI MŨI HỌNG", root)

	var elev := P_ELEV.instantiate() as ElevatorStation
	elev.name = "Floor2Elevator"
	elev.position = Vector3(-5.4, 0.0, -7.6)
	elev.rotation.y = 0.0
	elev.current_floor = 2
	root.add_child(elev)
	elev.owner = root

	var furn := Node3D.new()
	furn.name = "Furniture"
	_add_node(root, furn, root)
	_add_prop(furn, P_STRETCHER, "F2_CorrStretcher", Vector3(3.5, 0, 1.0), root, PI * 0.5)
	_add_prop(furn, P_BENCH, "F2_LoungeBench", Vector3(-1.5, 0, 7.5), root, 0.0)
	_add_prop(furn, P_KIOSK, "F2_Kiosk", Vector3(2.5, 0, 3.5), root, PI)
	_add_prop(furn, P_BED, "F2_R201_Bed", Vector3(11.0, 0, -7.5), root, 0.0)
	_add_prop(furn, P_BED, "F2_R205_Bed", Vector3(2.2, 0, -7.5), root, 0.0)
	_add_static_gltf(furn, P_DESK, "F2_R210_Desk", Vector3(11.0, 0, 7.5), Vector3(1.4, 0.76, 0.75), root)
	_add_prop(furn, P_TROLLEY, "F2_R220_Trolley", Vector3(-11.0, 0, 7.5), root)
	_add_prop(furn, P_WC, "F2_WC", Vector3(-11.4, 0, -7.5), root, PI * 0.5)

	var f2_wps: Array[Vector3] = [Vector3(-4.8, 0, 0.0), Vector3(9.0, 0, 0.0)]
	_add_npc(furn, P_DOCTOR, "F2_StaffWalker", Vector3(-4.0, 0, 0.0), 0.0, root, "doctor", false, true, f2_wps)

	_add_light(root, "F2_L1", Vector3(-5.4, 2.8, -2.0), Color(0.90, 0.94, 1.0), 1.2, 11.0, root)
	_add_light(root, "F2_L2", Vector3(3.0, 2.8, 0.0), Color(0.95, 0.95, 0.92), 1.3, 12.0, root)
	_add_light(root, "F2_L3", Vector3(9.0, 2.8, -5.0), Color(0.88, 0.93, 1.0), 1.1, 10.0, root)
	_add_light(root, "F2_L4", Vector3(9.0, 2.8, 5.0), Color(1.0, 0.94, 0.85), 1.1, 10.0, root)
	return root


func _build_floor3() -> Node3D:
	var root := Node3D.new()
	root.name = "Floor3"
	var h := 3.2
	_build_shell(root, 26.0, 20.0, h, root)

	var iw := StaticBody3D.new()
	iw.name = "InteriorWalls"
	_add_node(root, iw, root)

	# West Vertical Elevator Wing X in [-7.0, -3.8] with Elevator at SOUTH (-5.4, 0, +7.6) rotated PI
	# Wall X=-7.0 separates 315 (Z < 1.5, door Z=-4.2) & wc_t3 (Z > 1.5, door Z=5.0)
	_add_box_body(iw, "F3_WestRooms_1", Vector3(-7.0, h * 0.5, -7.59), Vector3(0.18, h, 4.82), _mat_wall, root, true)
	_add_box_body(iw, "F3_WestRooms_2", Vector3(-7.0, h * 0.5, 0.4), Vector3(0.18, h, 7.24), _mat_wall, root, true)
	_add_box_body(iw, "F3_WestRooms_3", Vector3(-7.0, h * 0.5, 7.99), Vector3(0.18, h, 4.02), _mat_wall, root, true)
	_add_box_body(iw, "F3_Div_315_WC", Vector3(-10.0, h * 0.5, 1.5), Vector3(6.0, h, 0.18), _mat_wall, root, true)

	# Wall X=-3.8 separates elevator wing from 301 (North) and sanh_t3 (South)
	_add_box_body(iw, "F3_ElevWall_N", Vector3(-3.8, h * 0.5, -5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)
	_add_box_body(iw, "F3_ElevWall_S", Vector3(-3.8, h * 0.5, 5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)

	# Main Horizontal Corridor Z in [-1.5, +1.5]
	_add_box_body(iw, "F3_NorthCorr_1", Vector3(-2.29, h * 0.5, -1.5), Vector3(3.02, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F3_NorthCorr_2", Vector3(4.35, h * 0.5, -1.5), Vector3(6.34, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F3_NorthCorr_3", Vector3(11.24, h * 0.5, -1.5), Vector3(3.52, h, 0.18), _mat_wall, root, true)

	_add_box_body(iw, "F3_SouthCorr_1", Vector3(-2.3, h * 0.5, 1.5), Vector3(3.0, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F3_SouthCorr_2", Vector3(4.36, h * 0.5, 1.5), Vector3(6.32, h, 0.18), _mat_wall, root, true)
	_add_box_body(iw, "F3_SouthCorr_3", Vector3(11.24, h * 0.5, 1.5), Vector3(3.52, h, 0.18), _mat_wall, root, true)

	_add_box_body(iw, "F3_Div_301_302", Vector3(4.5, h * 0.5, -5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)
	_add_box_body(iw, "F3_Div_Sanh_303", Vector3(4.5, h * 0.5, 5.75), Vector3(0.18, h, 8.5), _mat_wall, root, true)

	var doors := Node3D.new()
	doors.name = "Doors"
	_add_node(root, doors, root)
	_add_door(doors, "Door_315", Vector3(-7.0, 0, -4.2), "315 - CƠ XƯƠNG KHỚP / SẢN", root, PI * 0.5)
	_add_door(doors, "Door_WC_T3", Vector3(-7.0, 0, 5.0), "NHÀ VỆ SINH T3", root, PI * 0.5)
	_add_door(doors, "Door_301", Vector3(0.2, 0, -1.5), "301 - KHOA TIM MẠCH", root)
	_add_door(doors, "Door_302", Vector3(8.5, 0, -1.5), "302 - SIÊU ÂM TIM / NHI", root)
	_add_door(doors, "Door_303", Vector3(8.5, 0, 1.5), "303 - ĐIỆN TÂM ĐỒ", root)

	var elev := P_ELEV.instantiate() as ElevatorStation
	elev.name = "Floor3Elevator"
	elev.position = Vector3(-5.4, 0.0, 7.6)
	elev.rotation.y = PI  # faces -Z (North)
	elev.current_floor = 3
	root.add_child(elev)
	elev.owner = root

	var furn := Node3D.new()
	furn.name = "Furniture"
	_add_node(root, furn, root)
	_add_static_gltf(furn, P_WHEELCHAIR, "F3_CorrWheelchair", Vector3(4.0, 0, -0.95), Vector3(0.68, 0.92, 0.92), root, 0.0)
	_add_prop(furn, P_BENCH, "F3_LoungeBench", Vector3(0.2, 0, 7.8), root, 0.0)
	_add_prop(furn, P_MONITOR, "F3_R301_Mon", Vector3(2.2, 0, -7.8), root)
	_add_prop(furn, P_BED, "F3_R302_Bed", Vector3(11.0, 0, -7.5), root, 0.0)
	_add_static_gltf(furn, P_DESK, "F3_R303_Desk", Vector3(11.0, 0, 7.5), Vector3(1.4, 0.76, 0.75), root)
	_add_prop(furn, P_BED, "F3_R315_Bed", Vector3(-11.0, 0, -7.5), root, 0.0)
	_add_prop(furn, P_WC, "F3_WC", Vector3(-11.4, 0, 7.5), root, PI * 0.5)

	var f3_w1: Array[Vector3] = [Vector3(-4.8, 0, 0.0), Vector3(9.0, 0, 0.0)]
	var f3_w2: Array[Vector3] = [Vector3(-5.4, 0, -5.0), Vector3(-5.4, 0, 3.5)]
	_add_npc(furn, P_DOCTOR, "F3_StaffWalker", Vector3(-4.0, 0, 0.0), 0.0, root, "doctor", false, true, f3_w1)
	_add_npc(furn, P_PAT_F02, "F3_PatWalker", Vector3(-5.4, 0, -4.5), 0.0, root, "patient", false, true, f3_w2)

	_add_light(root, "F3_L1", Vector3(-5.4, 2.8, 2.0), Color(0.90, 0.94, 1.0), 1.2, 11.0, root)
	_add_light(root, "F3_L2", Vector3(3.0, 2.8, 0.0), Color(0.96, 0.94, 0.90), 1.3, 12.0, root)
	_add_light(root, "F3_L3", Vector3(9.0, 2.8, -5.0), Color(0.86, 0.93, 1.0), 1.1, 10.0, root)
	_add_light(root, "F3_L4", Vector3(9.0, 2.8, 5.0), Color(1.0, 0.94, 0.85), 1.1, 10.0, root)
	return root
