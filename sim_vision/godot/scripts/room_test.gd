class_name RoomTest
extends Room
## Unseen 3-floor OOD Test Hospital (EXP-01, Tier T4).
## Preserves all canonical room keys, NLU/YOLO contracts, and Room APIs while changing
## macro topology (26m x 22m L-shaped / T-junction + lobby island loop), room placements,
## doorway orientations, dock location, textures/lighting, clutter bottlenecks, and NPC patrols.

const TEST_ROOMS: Dictionary = {
	# ---------------- Floor 1 (X in [-13, 13], Z in [-11, 11]) ----------------
	"101": {
		"name": "Khoa cấp cứu",
		"rect": Rect2(Vector2(6.8, 2.5), Vector2(6.2, 8.5)),
		"door": Vector3(6.8, 0.0, 6.5),
		"waypoint": Vector3(9.8, 0.0, 6.5),
	},
	"cap_cuu": {
		"name": "Khoa cấp cứu",
		"rect": Rect2(Vector2(6.8, 2.5), Vector2(6.2, 8.5)),
		"door": Vector3(6.8, 0.0, 6.5),
		"waypoint": Vector3(9.8, 0.0, 6.5),
	},
	"110": {
		"name": "Phòng xét nghiệm máu",
		"rect": Rect2(Vector2(6.8, -4.5), Vector2(6.2, 7.0)),
		"door": Vector3(6.8, 0.0, -0.5),
		"waypoint": Vector3(9.8, 0.0, -0.5),
	},
	"112": {
		"name": "Phòng khám nội",
		"rect": Rect2(Vector2(-4.5, -11.0), Vector2(8.5, 8.8)),
		"door": Vector3(-0.2, 0.0, -2.2),
		"waypoint": Vector3(-0.2, 0.0, -6.0),
	},
	"nha_thuoc": {
		"name": "Nhà thuốc",
		"rect": Rect2(Vector2(-13.0, -11.0), Vector2(8.5, 8.8)),
		"door": Vector3(-8.5, 0.0, -2.2),
		"waypoint": Vector3(-8.5, 0.0, -6.2),
	},
	"tiep_don": {
		"name": "Sảnh chính - Quầy tiếp đón",
		"rect": Rect2(Vector2(-13.0, 1.0), Vector2(17.0, 10.0)),
		"door": Vector3(-2.4, 0.0, 1.0),
		"waypoint": Vector3(-2.5, 0.0, 4.3),
	},
	"ghe_cho": {
		"name": "Khu ghế chờ",
		"rect": Rect2(Vector2(-13.0, 1.0), Vector2(17.0, 10.0)),
		"door": Vector3(-2.4, 0.0, 1.0),
		"waypoint": Vector3(-9.5, 0.0, 5.8),
	},
	"thu_ngan": {
		"name": "Quầy thu ngân",
		"rect": Rect2(Vector2(-13.0, 1.0), Vector2(17.0, 10.0)),
		"door": Vector3(-2.4, 0.0, 1.0),
		"waypoint": Vector3(0.4, 0.0, 6.2),
	},
	"bhyt": {
		"name": "Quầy bảo hiểm y tế",
		"rect": Rect2(Vector2(-13.0, 1.0), Vector2(17.0, 10.0)),
		"door": Vector3(-2.4, 0.0, 1.0),
		"waypoint": Vector3(-5.2, 0.0, 6.2),
	},
	"thang_may": {
		"name": "Thang máy & Nhà vệ sinh",
		"rect": Rect2(Vector2(4.0, -11.0), Vector2(2.8, 6.5)),
		"door": Vector3(5.4, 0.0, -8.6),
		"waypoint": Vector3(5.4, 0.0, -7.2),
	},
	"nha_ve_sinh": {
		"name": "Nhà vệ sinh",
		"rect": Rect2(Vector2(6.8, -11.0), Vector2(6.2, 6.5)),
		"door": Vector3(6.8, 0.0, -6.2),
		"waypoint": Vector3(9.8, 0.0, -7.5),
	},
	"hanh_lang": {
		"name": "Hành lang chính",
		"rect": Rect2(Vector2(-13.0, -2.2), Vector2(19.8, 3.2)),
		"door": Vector3(0.0, 0.0, -0.6),
		"waypoint": Vector3(2.0, 0.0, -0.6),
	},

	# ---------------- Floor 2 (X in [37, 63], Z in [-10, 10]) ----------------
	"201": {
		"name": "Phòng chẩn đoán hình ảnh (X-Quang / CT)",
		"rect": Rect2(Vector2(54.5, -10.0), Vector2(8.5, 8.5)),
		"door": Vector3(58.5, 0.0, -1.5),
		"waypoint": Vector3(58.5, 0.0, -5.5),
	},
	"204": {
		"name": "Phòng chẩn đoán hình ảnh (X-Quang / CT)",
		"rect": Rect2(Vector2(54.5, -10.0), Vector2(8.5, 8.5)),
		"door": Vector3(58.5, 0.0, -1.5),
		"waypoint": Vector3(58.5, 0.0, -5.5),
	},
	"205": {
		"name": "Khoa tiêu hóa",
		"rect": Rect2(Vector2(46.2, -10.0), Vector2(8.3, 8.5)),
		"door": Vector3(50.2, 0.0, -1.5),
		"waypoint": Vector3(50.2, 0.0, -5.5),
	},
	"210": {
		"name": "Phòng khám tai mũi họng",
		"rect": Rect2(Vector2(54.5, 1.5), Vector2(8.5, 8.5)),
		"door": Vector3(58.5, 0.0, 1.5),
		"waypoint": Vector3(58.5, 0.0, 5.5),
	},
	"220": {
		"name": "Khoa da liễu",
		"rect": Rect2(Vector2(37.0, 1.5), Vector2(6.0, 8.5)),
		"door": Vector3(43.0, 0.0, 5.5),
		"waypoint": Vector3(40.0, 0.0, 5.5),
	},
	"sanh_t2": {
		"name": "Sảnh chờ tầng 2",
		"rect": Rect2(Vector2(46.2, 1.5), Vector2(8.3, 8.5)),
		"door": Vector3(50.2, 0.0, 1.5),
		"waypoint": Vector3(50.2, 0.0, 5.2),
	},
	"wc_t2": {
		"name": "Nhà vệ sinh tầng 2",
		"rect": Rect2(Vector2(37.0, -10.0), Vector2(6.0, 8.5)),
		"door": Vector3(43.0, 0.0, -4.2),
		"waypoint": Vector3(40.0, 0.0, -5.2),
	},
	"thang_may_t2": {
		"name": "Thang máy tầng 2",
		"rect": Rect2(Vector2(43.0, -10.0), Vector2(3.2, 8.5)),
		"door": Vector3(44.6, 0.0, -7.6),
		"waypoint": Vector3(44.6, 0.0, -6.2),
	},
	"hanh_lang_t2": {
		"name": "Hành lang tầng 2",
		"rect": Rect2(Vector2(43.0, -1.5), Vector2(20.0, 3.0)),
		"door": Vector3(50.0, 0.0, 0.0),
		"waypoint": Vector3(50.0, 0.0, 0.0),
	},

	# ---------------- Floor 3 (X in [87, 113], Z in [-10, 10]) ----------------
	"301": {
		"name": "Khoa tim mạch",
		"rect": Rect2(Vector2(96.2, -10.0), Vector2(8.3, 8.5)),
		"door": Vector3(100.2, 0.0, -1.5),
		"waypoint": Vector3(100.2, 0.0, -5.5),
	},
	"dept_tim_mach": {
		"name": "Khoa tim mạch",
		"rect": Rect2(Vector2(96.2, -10.0), Vector2(8.3, 8.5)),
		"door": Vector3(100.2, 0.0, -1.5),
		"waypoint": Vector3(100.2, 0.0, -5.5),
	},
	"302": {
		"name": "Phòng siêu âm tim",
		"rect": Rect2(Vector2(104.5, -10.0), Vector2(8.5, 8.5)),
		"door": Vector3(108.5, 0.0, -1.5),
		"waypoint": Vector3(108.5, 0.0, -5.5),
	},
	"dept_nhi": {
		"name": "Khoa nhi",
		"rect": Rect2(Vector2(104.5, -10.0), Vector2(8.5, 8.5)),
		"door": Vector3(108.5, 0.0, -1.5),
		"waypoint": Vector3(108.5, 0.0, -5.5),
	},
	"303": {
		"name": "Phòng điện tâm đồ (ECG)",
		"rect": Rect2(Vector2(104.5, 1.5), Vector2(8.5, 8.5)),
		"door": Vector3(108.5, 0.0, 1.5),
		"waypoint": Vector3(108.5, 0.0, 5.5),
	},
	"315": {
		"name": "Khoa cơ xương khớp",
		"rect": Rect2(Vector2(87.0, -10.0), Vector2(6.0, 11.5)),
		"door": Vector3(93.0, 0.0, -4.2),
		"waypoint": Vector3(90.0, 0.0, -4.8),
	},
	"dept_co_xuong_khop": {
		"name": "Khoa cơ xương khớp",
		"rect": Rect2(Vector2(87.0, -10.0), Vector2(6.0, 11.5)),
		"door": Vector3(93.0, 0.0, -4.2),
		"waypoint": Vector3(90.0, 0.0, -4.8),
	},
	"dept_san": {
		"name": "Khoa sản",
		"rect": Rect2(Vector2(87.0, -10.0), Vector2(6.0, 11.5)),
		"door": Vector3(93.0, 0.0, -4.2),
		"waypoint": Vector3(90.0, 0.0, -4.8),
	},
	"sanh_t3": {
		"name": "Sảnh chờ tầng 3",
		"rect": Rect2(Vector2(96.2, 1.5), Vector2(8.3, 8.5)),
		"door": Vector3(100.2, 0.0, 1.5),
		"waypoint": Vector3(100.2, 0.0, 5.2),
	},
	"wc_t3": {
		"name": "Nhà vệ sinh tầng 3",
		"rect": Rect2(Vector2(87.0, 1.5), Vector2(6.0, 8.5)),
		"door": Vector3(93.0, 0.0, 5.0),
		"waypoint": Vector3(90.0, 0.0, 5.5),
	},
	"thang_may_t3": {
		"name": "Thang máy tầng 3",
		"rect": Rect2(Vector2(93.0, 1.5), Vector2(3.2, 8.5)),
		"door": Vector3(94.6, 0.0, 7.6),
		"waypoint": Vector3(94.6, 0.0, 6.2),
	},
	"hanh_lang_t3": {
		"name": "Hành lang tầng 3",
		"rect": Rect2(Vector2(93.0, -1.5), Vector2(20.0, 3.0)),
		"door": Vector3(100.0, 0.0, 0.0),
		"waypoint": Vector3(100.0, 0.0, 0.0),
	},
}


func get_rooms_dict() -> Dictionary:
	return TEST_ROOMS


func get_spawn_rect(floor_num: int) -> Rect2:
	if floor_num == 3:
		return Rect2(Vector2(93.6, -1.0), Vector2(18.0, 2.0))
	elif floor_num == 2:
		return Rect2(Vector2(43.6, -1.0), Vector2(18.0, 2.0))
	return Rect2(Vector2(-11.5, 2.0), Vector2(14.5, 7.5))


func get_patient_spawn_rects(floor_num: int) -> Array[Dictionary]:
	if floor_num == 3:
		return [
			{"rect": Rect2(Vector2(93.6, -0.9), Vector2(17.8, 1.8)), "weight": 0.55},
			{"rect": Rect2(Vector2(93.6, -8.0), Vector2(2.0, 13.5)), "weight": 0.25},
			{"rect": Rect2(Vector2(97.2, 2.5), Vector2(6.2, 5.5)), "weight": 0.20},
		]
	elif floor_num == 2:
		return [
			{"rect": Rect2(Vector2(43.6, -0.9), Vector2(17.8, 1.8)), "weight": 0.55},
			{"rect": Rect2(Vector2(43.6, -5.8), Vector2(2.0, 13.5)), "weight": 0.25},
			{"rect": Rect2(Vector2(47.2, 2.5), Vector2(6.2, 5.5)), "weight": 0.20},
		]
	return [
		{"rect": Rect2(Vector2(-11.0, -1.5), Vector2(15.5, 1.8)), "weight": 0.40},
		{"rect": Rect2(Vector2(4.6, -5.8), Vector2(1.6, 14.5)), "weight": 0.30},
		{"rect": Rect2(Vector2(-11.0, 2.2), Vector2(13.8, 6.2)), "weight": 0.30},
	]


func get_patrol_waypoints() -> Dictionary:
	return {
		"1": [[-8.5, -0.6], [4.8, -0.6], [5.4, 5.5], [0.5, 8.6], [-5.5, 3.2]],
		"2": [[44.6, 0.0], [58.0, 0.0], [50.2, 3.8], [44.6, 0.0]],
		"3": [[94.6, 0.0], [108.0, 0.0], [100.2, 3.8], [94.6, 0.0]],
	}


func get_floor_bounds(floor_num: int) -> Array[float]:
	if floor_num == 3:
		return [87.0, 113.0, -10.0, 10.0]
	elif floor_num == 2:
		return [37.0, 63.0, -10.0, 10.0]
	return [-13.0, 13.0, -11.0, 11.0]
