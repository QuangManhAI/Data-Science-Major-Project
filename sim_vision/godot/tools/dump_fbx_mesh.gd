extends SceneTree

func _init() -> void:
	var scn := load("res://scenes/human.tscn") as PackedScene
	var npc: Node3D = scn.instantiate()
	for k: String in ["can_speak", "is_seated", "walks"]:
		if k in npc:
			npc.set(k, false)
	get_root().add_child(npc)
	npc.global_transform = Transform3D.IDENTITY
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
	var skel: Skeleton3D = npc.find_children("*", "Skeleton3D", true, false)[0] as Skeleton3D
	var bone_names: Array = []
	for bi: int in skel.get_bone_count():
		bone_names.append(skel.get_bone_name(bi))
	var v_out: Array = []
	var uv_out: Array = []
	var b_out: Array = []
	var w_out: Array = []
	var idx_out: Array = []
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh == null or mi.skin == null:
			continue
		for s: int in mi.mesh.get_surface_count():
			var m: Material = mi.get_active_material(s)
			if m is BaseMaterial3D and (m as BaseMaterial3D).albedo_texture != null:
				var p: String = (m as BaseMaterial3D).albedo_texture.resource_path
				if p.ends_with("body_color.jpg"):
					var arr: Array = mi.mesh.surface_get_arrays(s)
					var pos: PackedVector3Array = NpcFace._skinned_positions(mi, skel, arr)
					var uvs: PackedVector2Array = arr[Mesh.ARRAY_TEX_UV]
					var bi: PackedInt32Array = arr[Mesh.ARRAY_BONES]
					var bw: PackedFloat32Array = arr[Mesh.ARRAY_WEIGHTS]
					var indices: PackedInt32Array = arr[Mesh.ARRAY_INDEX]
					var per: int = bi.size() / pos.size()
					var base_v: int = v_out.size()
					for i: int in pos.size():
						v_out.append([pos[i].x, pos[i].y, pos[i].z])
						uv_out.append([uvs[i].x, uvs[i].y])
						var ids: Array = []
						var ws: Array = []
						for k: int in mini(per, 4):
							var bind: int = bi[i * per + k]
							var bn: int = mi.skin.get_bind_bone(bind)
							if bn < 0:
								bn = skel.find_bone(mi.skin.get_bind_name(bind))
							ids.append(bn)
							ws.append(bw[i * per + k])
						b_out.append(ids)
						w_out.append(ws)
					for ii: int in indices:
						idx_out.append(base_v + ii)
	var data: Dictionary = {
		"bone_names": bone_names,
		"verts": v_out,
		"uvs": uv_out,
		"bones": b_out,
		"weights": w_out,
		"indices": idx_out,
	}
	var f := FileAccess.open("../../data/scans/nhat_eval/rb_hipoly_s0.json", FileAccess.WRITE)
	f.store_string(JSON.stringify(data))
	f.close()
	print("dumped body_color surface verts=", v_out.size(), " tris=", idx_out.size() / 3)
	quit()
