extends SceneTree
## Xuất thân Rocketbox của một NPC ở tư thế đứng (idle, khung 0) để Python chuyển trọng số skin sang thân quét điện thoại
## (identity/scan/scan_body.py). NPC đặt ở gốc, không xoay (nhìn +Z), y lên. Toạ độ = không gian NPC (= world lúc này).
## Chạy: godot --path sim_vision/godot --headless -s tools/export_rb_pose.gd -- <npc> <ra.json>
## Ra JSON: verts (n×3), bones (n×4 chỉ số trong bone_names), weights (n×4), surface (n: 0 thân / 1 đầu / 2 opacity),
##          bone_names, bone_pose (mỗi xương: global pose trong KHÔNG GIAN SKELETON, 12 số basis cột + origin),
##          skel_xform (skeleton ➔ NPC, 12 số), eyes (giữa 2 xương mắt, NPC), head_bone (NPC).

const SCENES: Dictionary = {
	"patient_m02": "res://scenes/props/npc_patient_m02.tscn",
	"patient_m05": "res://scenes/props/npc_patient_m05.tscn",
	"human_m06": "res://scenes/human.tscn",
}


func _xf(t: Transform3D) -> Array:
	var b: Basis = t.basis
	return [b.x.x, b.x.y, b.x.z, b.y.x, b.y.y, b.y.z, b.z.x, b.z.y, b.z.z, t.origin.x, t.origin.y, t.origin.z]


func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var npc_name: String = args[0]
	var out: String = args[1]
	var npc: Node3D = (load(SCENES[npc_name]) as PackedScene).instantiate()
	for k: String in ["can_speak", "is_seated", "walks"]:
		if k in npc:
			npc.set(k, false)
	get_root().add_child(npc)
	npc.global_transform = Transform3D.IDENTITY
	npc.set_physics_process(false)
	for i: int in 3:
		await process_frame
	var anims: Array[Node] = npc.find_children("*", "AnimationPlayer", true, false)
	if not anims.is_empty():
		var ap := anims[0] as AnimationPlayer
		for a: StringName in ap.get_animation_list():
			if String(a).ends_with("idle"):
				ap.play(a)
				ap.seek(0.0, true)
				ap.pause()
				break
	await process_frame
	await process_frame
	var sk := npc.find_children("*", "Skeleton3D", true, false)[0] as Skeleton3D
	var names: Array = []
	var poses: Array = []
	for b: int in sk.get_bone_count():
		names.append(sk.get_bone_name(b))
		poses.append(_xf(sk.get_bone_global_pose(b)))
	var verts: Array = []
	var bones: Array = []
	var weights: Array = []
	var surf: Array = []
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh == null or mi.skin == null:
			continue
		for s: int in mi.mesh.get_surface_count():
			var arr: Array = mi.mesh.surface_get_arrays(s)
			var kind: int = 0
			var m: Material = mi.get_active_material(s)
			if m is BaseMaterial3D and (m as BaseMaterial3D).albedo_texture != null:
				var p: String = (m as BaseMaterial3D).albedo_texture.resource_path
				kind = 1 if p.ends_with("head_color.jpg") else (2 if p.ends_with("opacity_color.png") else 0)
			var pos: PackedVector3Array = NpcFace._skinned_positions(mi, sk, arr)
			var bi: PackedInt32Array = arr[Mesh.ARRAY_BONES]
			var bw: PackedFloat32Array = arr[Mesh.ARRAY_WEIGHTS]
			var per: int = bi.size() / pos.size()
			for i: int in pos.size():
				verts.append([pos[i].x, pos[i].y, pos[i].z])
				var ids: Array = []
				var ws: Array = []
				for k: int in mini(per, 4):
					var bind: int = bi[i * per + k]
					var bn: int = mi.skin.get_bind_bone(bind)
					if bn < 0:
						bn = sk.find_bone(mi.skin.get_bind_name(bind))
					ids.append(bn)
					ws.append(bw[i * per + k])
				bones.append(ids)
				weights.append(ws)
				surf.append(kind)
	var le: Vector3 = (sk.global_transform * sk.get_bone_global_pose(sk.find_bone("Bip01 LEye"))).origin
	var re: Vector3 = (sk.global_transform * sk.get_bone_global_pose(sk.find_bone("Bip01 REye"))).origin
	var hd: Vector3 = (sk.global_transform * sk.get_bone_global_pose(sk.find_bone("Bip01 Head"))).origin
	var data := {"npc": npc_name, "verts": verts, "bones": bones, "weights": weights, "surface": surf,
		"bone_names": names, "bone_pose": poses, "skel_xform": _xf(sk.global_transform),
		"eyes": [(le.x + re.x) / 2, (le.y + re.y) / 2, (le.z + re.z) / 2], "eye_l": [le.x, le.y, le.z],
		"eye_r": [re.x, re.y, re.z], "head_bone": [hd.x, hd.y, hd.z]}
	var f := FileAccess.open(out, FileAccess.WRITE)
	f.store_string(JSON.stringify(data))
	f.close()
	print("export_rb_pose: %s ➔ %d đỉnh, %d xương ➔ %s" % [npc_name, verts.size(), names.size(), out])
	quit()
