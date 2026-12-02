class_name NpcFace
extends RefCounted
## Dán ảnh mặt người thật lên NPC (thử nghiệm "pixel thật trong sim", docs/UPGRADE_HRI_PLAN.md):
## đầu NPC được bọc bằng một KHỐI HỘP VUÔNG (che kín đầu gốc), mặt trước dán nguyên ảnh mặt vuông — không cắt oval.
## Hộp bám xương "Bip01 Head" qua RemoteTransform3D ➔ đi theo đầu khi đi / quay / nói. Hướng hộp lấy theo hai xương mắt
## Rocketbox (nhìn ngang, bỏ cúi / ngửa). Texture: sim_vision/python/identity/make_npc_faces.py (RGB 256x256, hai mắt
## ở 34% / 66% bề ngang, 42% chiều cao).

const FACES_DIR: String = "res://assets/textures/npc_faces"
const HEAD_SIZE_M: Vector3 = Vector3(0.26, 0.28, 0.27)   # rộng, cao, sâu: đủ che đầu Rocketbox (kể cả tóc ngắn, mũi)
const EYE_BEHIND_FRONT_M: float = 0.075  # mặt trước hộp nằm trước hai mắt chừng này (chóp mũi ~0.05 m)
const TEX_EYE_Y: float = 0.42            # mắt trong ảnh cách mép trên / chiều cao ảnh
const FRONT_EPS_M: float = 0.002         # ảnh nằm ngay trước mặt hộp (tránh z-fighting)


## Mặt 3D (thay đầu hộp): lưới mặt trước FaceScape fit theo ảnh người thật + texture chiếu từ ảnh
## (sim_vision/python/identity/make_npc_faces_3d.py). Đặt theo hai xương mắt Rocketbox, phủ lên mặt gốc; viền texture
## trong suốt dần ➔ hoà vào da / tóc / tai Rocketbox. Chỉ dùng nội bộ (giấy phép FaceScape: không công bố ảnh render).
const FACES3D_DIR: String = "res://assets/textures/npc_faces_3d"
const FACE3D_EYE_FRONT_M: float = 0.014   # landmark mắt (mặt da) nằm trước tâm nhãn cầu Rocketbox chừng này
const FACE3D_SCALE: float = 1.0           # nhân thêm lên tỉ lệ theo khoảng cách hai mắt


## Đầu quét thật FaceScape TU-Model (cả đầu + cổ, đội mũ bơi): thay hẳn lưới đầu Rocketbox (identity/make_npc_heads_tu.py).
const HEADS_TU_DIR: String = "res://assets/textures/npc_heads_tu"
const HEADS_SCAN_DIR: String = "res://assets/textures/npc_heads_scan"   # bản quét điện thoại (dữ liệu sinh trắc, .gitignore)


static func face3d_paths(look: String, dir: String = FACES3D_DIR) -> Array[String]:
	var j: String = ProjectSettings.globalize_path("%s/%s.json" % [dir, look])
	var t: String = ProjectSettings.globalize_path("%s/%s.png" % [dir, look])
	var out: Array[String] = []
	if FileAccess.file_exists(j) and FileAccess.file_exists(t):
		out.append_array([j, t])
	return out


## Nhãn cầu cho đầu quét (máy quét không bắt được mắt): lòng trắng, tròng nâu sẫm (~30° quanh trục +Z cục bộ), con ngươi.
const _EYEBALL_SHADER: String = """
shader_type spatial;
uniform vec3 iris_color : source_color = vec3(0.16, 0.09, 0.05);
uniform float iris_cos = 0.866;    // cos 30°
uniform float pupil_cos = 0.985;   // cos ~10°
varying vec3 local_dir;
void vertex() { local_dir = normalize(VERTEX); }
void fragment() {
	float d = dot(normalize(local_dir), vec3(0.0, 0.0, 1.0));
	vec3 sclera = vec3(0.86, 0.82, 0.78);
	float iris = smoothstep(iris_cos - 0.01, iris_cos + 0.01, d);
	float pupil = smoothstep(pupil_cos - 0.004, pupil_cos + 0.004, d);
	ALBEDO = mix(mix(sclera, iris_color, iris), vec3(0.02), pupil);
	ROUGHNESS = 0.15;
	SPECULAR = 0.8;
}
"""


static func add_eyeballs(face: MeshInstance3D, json_path: String) -> void:
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(json_path))
	if typeof(data) != TYPE_DICTIONARY or not data.has("eyes"):
		return
	var sh := Shader.new()
	sh.code = _EYEBALL_SHADER
	var mat := ShaderMaterial.new()
	mat.shader = sh
	var r: float = float(data["eye_radius"])
	var sphere := SphereMesh.new()
	sphere.radius = r
	sphere.height = 2.0 * r
	sphere.radial_segments = 24
	sphere.rings = 12
	sphere.material = mat
	for i: int in (data["eyes"] as Array).size():
		var c: Array = data["eyes"][i]
		var eye := MeshInstance3D.new()
		eye.name = "Eyeball%d" % i
		eye.mesh = sphere
		eye.position = Vector3(c[0], c[1], c[2])        # trong không gian lưới đầu (đơn vị khoảng cách hai mắt)
		face.add_child(eye)


## Uốn cổ đùn của đầu quét theo cổ Rocketbox: mỗi đỉnh có neck_w > 0 dời theo phương ngang (giữ độ cao) về điểm cổ RB
## gần nhất ở cùng độ cao, mức dời = smoothstep(neck_w) ➔ vòng trên giữ dáng cổ quét, vòng dưới trùng cổ RB (loe ra vai).
static func _fit_neck_to_rocketbox(verts: PackedVector3Array, neck_w: Array, xf: Transform3D,
		targets: PackedVector3Array) -> void:
	var inv: Transform3D = xf.affine_inverse()
	for i: int in verts.size():
		var w: float = float(neck_w[i])
		if w <= 0.0:
			continue
		var p: Vector3 = xf * verts[i]
		var best: float = INF
		var q := Vector3.ZERO
		for t: Vector3 in targets:
			var dy: float = absf(t.y - p.y)
			if dy > 0.02:
				continue
			var d: float = Vector2(t.x - p.x, t.z - p.z).length() + 2.0 * dy
			if d < best:
				best = d
				q = t
		if best < INF:
			var a: float = smoothstep(0.0, 1.0, w)
			verts[i] = inv * Vector3(lerpf(p.x, q.x, a), p.y, lerpf(p.z, q.z, a))


## Nối đầu quét vào cổ THÂN QUÉT (không đắp chồng). Mặt cắt cổ của thân nghiêng theo đường hàm (scan_body: trước dưới
## cằm, sau dưới chân tóc gáy), công thức lưu trong meta "neck_cut" (hệ NPC). Đỉnh đầu thấp hơn mặt cắt ➔ ép lên đúng
## vòng mép cổ thân (bán kính theo góc quanh trục cổ); dải 4 cm phía trên chỉ kéo đỉnh CỔ (bán kính gần bằng cổ thân) ➔
## cằm / hàm không bị bóp.
const NECK_BLEND_M: float = 0.04


static func _neck_cut_y(cut: Array, local: Vector3) -> float:
	var t: float = clampf((float(cut[1]) - local.z) / float(cut[4]), 0.0, 1.0)
	return float(cut[0]) - float(cut[2]) + (float(cut[2]) - float(cut[3])) * t


static func _join_neck_to_body(verts: PackedVector3Array, xf: Transform3D, ring: PackedVector3Array,
		npc_xf: Transform3D, cut: Array) -> PackedByteArray:
	var below := PackedByteArray()
	below.resize(verts.size())
	var to_local: Transform3D = npc_xf.affine_inverse()
	var c := Vector3.ZERO
	for q: Vector3 in ring:
		c += q
	c /= ring.size()
	const BINS: int = 48
	var rsum := PackedFloat32Array()
	var rcnt := PackedInt32Array()
	rsum.resize(BINS)
	rcnt.resize(BINS)
	for q: Vector3 in ring:
		var b: int = posmod(int(floor((atan2(q.z - c.z, q.x - c.x) + PI) / TAU * BINS)), BINS)
		rsum[b] += Vector2(q.x - c.x, q.z - c.z).length()
		rcnt[b] += 1
	var rad := PackedFloat32Array()
	rad.resize(BINS)
	for b: int in BINS:                                       # ô trống: lấy ô có dữ liệu gần nhất
		var k: int = 0
		while rcnt[posmod(b + k, BINS)] == 0 and rcnt[posmod(b - k, BINS)] == 0 and k < BINS:
			k += 1
		var bb: int = posmod(b + k, BINS) if rcnt[posmod(b + k, BINS)] > 0 else posmod(b - k, BINS)
		rad[b] = rsum[bb] / maxi(rcnt[bb], 1)
	var inv: Transform3D = xf.affine_inverse()
	for i: int in verts.size():
		var p: Vector3 = xf * verts[i]
		var h: float = (npc_xf * Vector3(0, NpcFace._neck_cut_y(cut, to_local * p), 0)).y - npc_xf.origin.y
		var d: float = p.y - h
		if d > NECK_BLEND_M:
			continue
		var dx: float = p.x - c.x
		var dz: float = p.z - c.z
		var t: float = (atan2(dz, dx) + PI) / TAU * BINS - 0.5
		var b0: int = posmod(int(floor(t)), BINS)
		var r_body: float = lerpf(rad[b0], rad[(b0 + 1) % BINS], t - floor(t))
		var r_head: float = Vector2(dx, dz).length()
		var dir := Vector2(dx, dz).normalized() if r_head > 1e-5 else Vector2(1, 0)
		if d <= 0.0:
			# dưới mặt cắt: tam giác toàn đỉnh dưới ➔ bỏ (build_face3d_mesh); đỉnh dưới của tam giác vắt mép ➔ đặt
			# đúng lên vòng mép cổ thân ➔ mép đầu trùng mép thân, không thềm, không lớp chồng
			below[i] = 1
			var q := Vector3(c.x + dir.x * r_body, 0.0, c.z + dir.y * r_body)
			q.y = (npc_xf * Vector3(0, NpcFace._neck_cut_y(cut, to_local * q), 0)).y - npc_xf.origin.y
			verts[i] = inv * q
			continue
		# dải trên mép: kéo dần bán kính cổ đầu về cổ thân; trọng số liên tục (không bỏ / giữ từng đỉnh ➔ không răng cưa),
		# đỉnh xa cổ thân (cằm, hàm) gần như giữ nguyên
		var w: float = smoothstep(0.0, 1.0, 1.0 - d / NECK_BLEND_M) * (1.0 - smoothstep(0.02, 0.05, absf(r_head - r_body)))
		var r: float = lerpf(r_head, r_body, w)
		verts[i] = inv * Vector3(c.x + dir.x * r, p.y, c.z + dir.y * r)
	return below


## Vòng mép cắt cổ của thân quét (thế giới, tư thế hiện tại): đỉnh thân trong 1.2 cm dưới mặt cắt, quanh trục cổ.
static func body_scan_neck_ring(npc: Node3D, sk: Skeleton3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	var body: Node = sk.get_node_or_null(^"BodyScan")
	if body == null or not body.has_meta("neck_cut"):
		return out
	var mi := body as MeshInstance3D
	var cut: Array = body.get_meta("neck_cut")
	var to_local: Transform3D = npc.global_transform.affine_inverse()
	var neck_y: float = float(cut[0]) - float(cut[2])
	var pos: PackedVector3Array = NpcFace._skinned_positions(mi, sk, mi.mesh.surface_get_arrays(0))
	if body.has_meta("neck_loop"):
		for k: int in body.get_meta("neck_loop"):
			out.append(pos[k])
		return out
	for q: Vector3 in pos:
		var lq: Vector3 = to_local * q
		if lq.y > neck_y - 0.06 and lq.y > NpcFace._neck_cut_y(cut, lq) - 0.012 and Vector2(lq.x, lq.z - float(cut[1]) + 0.07).length() < 0.11:
			out.append(q)
	return out


## Đỉnh cổ / ngực của lưới đầu Rocketbox (thế giới, tư thế hiện tại): thấp hơn mắt từ below_eyes_m trở xuống.
static func rocketbox_neck_points(npc: Node3D, sk: Skeleton3D, eye_y: float, below_eyes_m: float = 0.09) -> PackedVector3Array:
	var out := PackedVector3Array()
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh == null:
			continue
		for s: int in mi.mesh.get_surface_count():
			var m: Material = mi.get_active_material(s)
			if m is BaseMaterial3D and (m as BaseMaterial3D).albedo_texture != null \
					and (m as BaseMaterial3D).albedo_texture.resource_path.ends_with("head_color.jpg"):
				for p: Vector3 in NpcFace._skinned_positions(mi, sk, mi.mesh.surface_get_arrays(s)):
					if p.y < eye_y - below_eyes_m:
						out.append(p)
	return out


## Vị trí thế giới của từng đỉnh lưới có skin ở tư thế hiện tại (Σ w · bone_pose · bind_pose · v).
static func _skinned_positions(mi: MeshInstance3D, sk: Skeleton3D, arr: Array) -> PackedVector3Array:
	var v: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
	var out := PackedVector3Array()
	out.resize(v.size())
	var bones: PackedInt32Array = arr[Mesh.ARRAY_BONES] if arr[Mesh.ARRAY_BONES] != null else PackedInt32Array()
	var weights: PackedFloat32Array = arr[Mesh.ARRAY_WEIGHTS] if arr[Mesh.ARRAY_WEIGHTS] != null else PackedFloat32Array()
	var skin: Skin = mi.skin
	if skin == null or bones.is_empty():
		for i: int in v.size():
			out[i] = mi.global_transform * v[i]
		return out
	var per: int = bones.size() / v.size()
	var mats: Array[Transform3D] = []
	for b: int in skin.get_bind_count():
		var bi: int = skin.get_bind_bone(b)
		if bi < 0:
			bi = sk.find_bone(skin.get_bind_name(b))
		mats.append(sk.global_transform * sk.get_bone_global_pose(maxi(bi, 0)) * skin.get_bind_pose(b))
	for i: int in v.size():
		var p := Vector3.ZERO
		for k: int in per:
			var w: float = weights[i * per + k]
			if w > 0.0:
				p += (mats[bones[i * per + k]] * v[i]) * w
		out[i] = p
	return out


static func build_face3d_mesh(json_path: String, tex_path: String, xf: Transform3D = Transform3D(),
		neck_targets: PackedVector3Array = PackedVector3Array(),
		body_ring: PackedVector3Array = PackedVector3Array(), npc_xf: Transform3D = Transform3D(),
		neck_cut: Array = []) -> ArrayMesh:
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(json_path))
	if typeof(data) != TYPE_DICTIONARY:
		return null
	var fv: Array = data["vertices"]
	var fuv: Array = data["uvs"]
	var verts := PackedVector3Array()
	var uvs := PackedVector2Array()
	verts.resize(fv.size() / 3)
	uvs.resize(fuv.size() / 2)
	for i: int in verts.size():
		verts[i] = Vector3(fv[3 * i], fv[3 * i + 1], fv[3 * i + 2])
		uvs[i] = Vector2(fuv[2 * i], fuv[2 * i + 1])
	var idx := PackedInt32Array(data["indices"])
	if not body_ring.is_empty() and not neck_cut.is_empty():
		var below: PackedByteArray = NpcFace._join_neck_to_body(verts, xf, body_ring, npc_xf, neck_cut)
		var kept := PackedInt32Array()
		for k: int in range(0, idx.size(), 3):
			if below[idx[k]] == 1 and below[idx[k + 1]] == 1 and below[idx[k + 2]] == 1:
				continue                                      # cổ đầu thừa dưới mép thân ➔ bỏ, thân lo phần này
			kept.append_array([idx[k], idx[k + 1], idx[k + 2]])
		idx = kept
	elif not neck_targets.is_empty() and data.has("neck_w"):
		NpcFace._fit_neck_to_rocketbox(verts, data["neck_w"], xf, neck_targets)
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = idx
	var st := SurfaceTool.new()
	st.create_from_arrays(arrays, Mesh.PRIMITIVE_TRIANGLES)
	st.generate_normals()
	var mesh: ArrayMesh = st.commit()
	var img := Image.load_from_file(tex_path)
	if img == null:
		return null
	img.generate_mipmaps()
	var mat := StandardMaterial3D.new()
	mat.albedo_texture = ImageTexture.create_from_image(img)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_DEPTH_PRE_PASS
	mat.roughness = 0.7
	mat.cull_mode = BaseMaterial3D.CULL_BACK
	mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	mesh.surface_set_material(0, mat)
	return mesh


## Vùng mặt trong UV head_color của Rocketbox (cùng bố cục cho mọi avatar): elip tâm / bán kính theo (u, v).
const RB_FACE_UV_CENTER: Vector2 = Vector2(0.5, 0.31)
const RB_FACE_UV_RADIUS: Vector2 = Vector2(0.15, 0.18)
const RB_FACE_RECESS_M: float = 0.02      # ấn lõm mặt Rocketbox vào trong ➔ mặt 3D nằm ngoài cùng
## Nhãn cầu / răng / khoang miệng Rocketbox: góc dưới trái atlas UV head_color ➔ lùi thêm, nằm sau phần vá mắt / miệng.
const RB_EYES_MOUTH_UV_MAX: Vector2 = Vector2(0.36, 1.0)
const RB_EYES_MOUTH_UV_MIN_V: float = 0.58
const RB_EYES_MOUTH_RECESS_M: float = 0.015


## Ấn lõm vùng mặt của lưới đầu Rocketbox: dời đỉnh thẳng ra sau (về phía gáy, giữ nguyên hình mặt gốc), giảm dần ra
## viền elip. Không dời theo pháp tuyến: mũi / môi bị ép bẹp ➔ tam giác lật. Tóc / tai / cổ / nhãn cầu (UV ngoài elip)
## giữ nguyên. Lưới có skin: dời trong không gian lưới (bind pose), xương vẫn kéo như cũ.
static func recess_rocketbox_face(npc: Node3D, depth_m: float = RB_FACE_RECESS_M) -> bool:
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh == null:
			continue
		var head_s: int = -1
		for s: int in mi.mesh.get_surface_count():
			var m: Material = mi.get_active_material(s)
			if m is BaseMaterial3D and (m as BaseMaterial3D).albedo_texture != null \
					and (m as BaseMaterial3D).albedo_texture.resource_path.ends_with("head_color.jpg"):
				head_s = s
		if head_s < 0:
			continue
		var out := ArrayMesh.new()
		for s: int in mi.mesh.get_surface_count():
			var arr: Array = mi.mesh.surface_get_arrays(s)
			if s == head_s:
				var v: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
				var uv: PackedVector2Array = arr[Mesh.ARRAY_TEX_UV]
				# Hướng gáy tính từ chính lưới (đỉnh lưu theo trục 3ds Max, khác trục node): tâm vùng mặt ➔ tâm cả đầu.
				var c_all := Vector3.ZERO
				var c_face := Vector3.ZERO
				var n_face: int = 0
				for i: int in v.size():
					c_all += v[i]
					if ((uv[i] - RB_FACE_UV_CENTER) / RB_FACE_UV_RADIUS).length() < 0.5:
						c_face += v[i]
						n_face += 1
				if n_face == 0:
					return false
				var back: Vector3 = (c_all / v.size() - c_face / n_face).normalized()
				for i: int in v.size():
					var d: Vector2 = (uv[i] - RB_FACE_UV_CENTER) / RB_FACE_UV_RADIUS
					var w: float = 1.0 - smoothstep(0.6, 1.0, d.length())
					if uv[i].x < RB_EYES_MOUTH_UV_MAX.x and uv[i].y > RB_EYES_MOUTH_UV_MIN_V:
						w = RB_EYES_MOUTH_RECESS_M / maxf(depth_m, 1e-6)
					if w > 0.0:
						v[i] += back * depth_m * w
				arr[Mesh.ARRAY_VERTEX] = v
			out.add_surface_from_arrays(mi.mesh.surface_get_primitive_type(s), arr)
			out.surface_set_material(s, mi.mesh.surface_get_material(s))
		mi.mesh = out
		return true
	return false


## Shader cho lưới đầu Rocketbox khi thay đầu: chỉ giữ nhãn cầu (ô trong atlas UV), bỏ mọi chỗ khác (răng lòi qua môi TU).
## Đầu TU có lỗ mắt ➔ nhãn cầu Rocketbox (cùng vị trí xương mắt) lấp vào.
const _KEEP_EYES_SHADER: String = """
shader_type spatial;
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap;
uniform vec4 keep_box = vec4(0.19, 0.62, 0.36, 0.82);   // u0, v0, u1, v1: ô nhãn cầu trong atlas (không lấy răng)
void fragment() {
	if (UV.x < keep_box.x || UV.y < keep_box.y || UV.x > keep_box.z || UV.y > keep_box.w) { discard; }
	ALBEDO = texture(albedo_tex, UV).rgb;
	ROUGHNESS = 0.3;
}
"""


## Thay đầu: lưới đầu Rocketbox chỉ còn nhãn cầu; ẩn tấm tóc (opacity_color) vì không khớp đầu mới.
static func hide_rocketbox_head(npc: Node3D) -> bool:
	var ok: bool = false
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh == null:
			continue
		for s: int in mi.mesh.get_surface_count():
			var m: Material = mi.get_active_material(s)
			if not (m is BaseMaterial3D) or (m as BaseMaterial3D).albedo_texture == null:
				continue
			var path: String = (m as BaseMaterial3D).albedo_texture.resource_path
			if path.ends_with("head_color.jpg"):
				var sh := Shader.new()
				sh.code = _KEEP_EYES_SHADER
				var sm := ShaderMaterial.new()
				sm.shader = sh
				sm.set_shader_parameter("albedo_tex", (m as BaseMaterial3D).albedo_texture)
				mi.set_surface_override_material(s, sm)
				ok = true
			elif path.ends_with("opacity_color.png"):
				var hide := StandardMaterial3D.new()
				hide.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
				hide.albedo_color = Color(0, 0, 0, 0)
				mi.set_surface_override_material(s, hide)
	return ok


## Thay đầu bằng đầu quét (cổ bản quét đã được đùn dài, make_npc_heads_tu.py): ẩn hẳn lưới đầu Rocketbox (da, cổ, tóc vẽ,
## nhãn cầu, răng) và tấm tóc (opacity_color). Một lưới liền ➔ không có đường nối cổ.
static func hide_rocketbox_head_all(npc: Node3D) -> bool:
	var ok: bool = false
	var hide := StandardMaterial3D.new()
	hide.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	hide.albedo_color = Color(0, 0, 0, 0)
	hide.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh == null:
			continue
		for s: int in mi.mesh.get_surface_count():
			var m: Material = mi.get_active_material(s)
			if not (m is BaseMaterial3D) or (m as BaseMaterial3D).albedo_texture == null:
				continue
			var path: String = (m as BaseMaterial3D).albedo_texture.resource_path
			if path.ends_with("head_color.jpg") or path.ends_with("opacity_color.png"):
				mi.set_surface_override_material(s, hide)
				ok = ok or path.ends_with("head_color.jpg")
	return ok


## Gắn mặt 3D cho NPC (đang ở trong cây scene). Trả MeshInstance3D của mặt hoặc null (thiếu file / xương).
static func attach_3d(npc: Node3D, look: String, dir: String = FACES3D_DIR, replace_head: bool = false) -> MeshInstance3D:
	var p: Array[String] = NpcFace.face3d_paths(look, dir)
	if p.is_empty():
		return null
	var found: Array[Node] = npc.find_children("*", "Skeleton3D", true, false)
	if found.is_empty():
		return null
	var sk := found[0] as Skeleton3D
	var head: int = sk.find_bone("Bip01 Head")
	var le: int = sk.find_bone("Bip01 LEye")
	var re: int = sk.find_bone("Bip01 REye")
	if head < 0 or le < 0 or re < 0:
		return null
	var pl: Vector3 = (sk.global_transform * sk.get_bone_global_pose(le)).origin
	var pr: Vector3 = (sk.global_transform * sk.get_bone_global_pose(re)).origin
	var side: Vector3 = (pl - pr).normalized()                 # x lưới = bên trái của người
	var fwd: Vector3 = side.cross(Vector3.UP).normalized()
	if fwd.dot(npc.global_basis.z) < 0.0:
		side = -side
		fwd = -fwd
	var up: Vector3 = fwd.cross(side).normalized()
	var s: float = pl.distance_to(pr) * FACE3D_SCALE           # lưới tính theo đơn vị khoảng cách hai mắt
	var xf := Transform3D(Basis(side * s, up * s, fwd * s), (pl + pr) * 0.5 + fwd * FACE3D_EYE_FRONT_M)
	var neck := PackedVector3Array()
	var ring := PackedVector3Array()
	if replace_head:
		ring = NpcFace.body_scan_neck_ring(npc, sk)              # có thân quét ➔ nối liền vào cổ thân
		if ring.is_empty():
			neck = NpcFace.rocketbox_neck_points(npc, sk, pl.y)
	var cut: Array = []
	if not ring.is_empty():
		cut = sk.get_node(^"BodyScan").get_meta("neck_cut")
	var mesh: ArrayMesh = NpcFace.build_face3d_mesh(p[0], p[1], xf, neck, ring, npc.global_transform, cut)
	if mesh == null:
		return null
	if replace_head:
		if not NpcFace.hide_rocketbox_head_all(npc):
			push_warning("NpcFace: không tìm thấy lưới đầu head_color của %s" % npc.name)
	elif not NpcFace.recess_rocketbox_face(npc):
		push_warning("NpcFace: không tìm thấy lưới đầu head_color của %s (mặt Rocketbox có thể đè lên mặt 3D)" % npc.name)
	var mi := MeshInstance3D.new()
	mi.name = "Face3D"
	mi.mesh = mesh
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
	npc.add_child(mi)
	var att := BoneAttachment3D.new()
	att.name = "Face3DAttachment"
	att.bone_name = "Bip01 Head"
	sk.add_child(att)
	att.global_transform = sk.global_transform * sk.get_bone_global_pose(head)
	var rt := RemoteTransform3D.new()
	rt.name = "Face3DFollow"
	att.add_child(rt)
	rt.global_transform = xf
	rt.remote_path = rt.get_path_to(mi)
	mi.global_transform = xf
	if replace_head:
		NpcFace.add_eyeballs(mi, p[0])
	return mi


## Đường dẫn texture mặt cho một NPC (theo tên ngoại hình, vd. "patient_f02"); không có file ➔ "".
static func face_path(look: String) -> String:
	var p: String = "%s/%s.png" % [FACES_DIR, look]
	return p if FileAccess.file_exists(ProjectSettings.globalize_path(p)) else ""


static func load_face(look: String) -> Texture2D:
	var p: String = NpcFace.face_path(look)
	if p == "":
		return null
	var img := Image.load_from_file(ProjectSettings.globalize_path(p))
	if img == null:
		return null
	img.generate_mipmaps()   # không có mipmap ➔ mặt nhỏ trên màn hình (xa camera) bị răng cưa / nhấp nháy
	return ImageTexture.create_from_image(img)


## Màu mặt bên của hộp: trung bình viền ảnh (tóc / da / nền quanh mặt) ➔ hộp không lộ khác màu với ảnh.
static func side_color(tex: Texture2D) -> Color:
	var img: Image = tex.get_image() if tex != null else null
	if img == null or img.get_width() < 4:
		return Color(0.35, 0.27, 0.22)
	var acc := Color(0, 0, 0, 0)
	var n: int = 0
	var w: int = img.get_width()
	var h: int = img.get_height()
	for i: int in 32:
		var t: float = (i + 0.5) / 32.0
		for p: Vector2i in [Vector2i(int(t * (w - 1)), 1), Vector2i(1, int(t * (h - 1))), Vector2i(w - 2, int(t * (h - 1)))]:
			acc += img.get_pixelv(p)
			n += 1
	return Color(acc.r / n, acc.g / n, acc.b / n, 1.0)


## Gắn đầu hộp + mặt; NPC phải đang ở trong cây scene (cần tư thế xương). Trả MeshInstance3D của tấm mặt hoặc null.
static func attach(npc: Node3D, tex: Texture2D) -> MeshInstance3D:
	if tex == null:
		return null
	var found: Array[Node] = npc.find_children("*", "Skeleton3D", true, false)
	if found.is_empty():
		return null
	var sk := found[0] as Skeleton3D
	var head: int = sk.find_bone("Bip01 Head")
	var le: int = sk.find_bone("Bip01 LEye")
	var re: int = sk.find_bone("Bip01 REye")
	if head < 0 or le < 0 or re < 0:
		return null
	var pl: Vector3 = (sk.global_transform * sk.get_bone_global_pose(le)).origin
	var pr: Vector3 = (sk.global_transform * sk.get_bone_global_pose(re)).origin
	var eye_mid: Vector3 = (pl + pr) * 0.5
	# Hướng mặt theo đầu (không theo thân): trục ngang = mắt phải ➔ mắt trái; nhìn ngang (bỏ cúi / ngửa).
	var side: Vector3 = (pl - pr).normalized()
	var fwd: Vector3 = side.cross(Vector3.UP).normalized()
	if fwd.dot(npc.global_basis.z) < 0.0:                     # phòng khi tên xương trái / phải ngược quy ước
		side = -side
		fwd = -fwd
	var up: Vector3 = fwd.cross(side).normalized()
	var sz: Vector3 = HEAD_SIZE_M
	# Mắt trong ảnh trùng độ cao mắt NPC; mặt trước hộp trước mắt EYE_BEHIND_FRONT_M.
	var front_c: Vector3 = eye_mid + fwd * EYE_BEHIND_FRONT_M - up * ((0.5 - TEX_EYE_Y) * sz.y)
	var box_c: Vector3 = front_c - fwd * (sz.z * 0.5)

	var box_mat := StandardMaterial3D.new()
	box_mat.albedo_color = NpcFace.side_color(tex)
	box_mat.roughness = 0.85
	var box := BoxMesh.new()
	box.size = sz
	box.material = box_mat
	var head_mi := MeshInstance3D.new()
	head_mi.name = "BoxHead"
	head_mi.mesh = box
	npc.add_child(head_mi)

	var mat := StandardMaterial3D.new()
	mat.albedo_texture = tex
	mat.transparency = BaseMaterial3D.TRANSPARENCY_DISABLED   # ảnh vuông nguyên vẹn, không cắt viền
	mat.roughness = 0.75
	mat.cull_mode = BaseMaterial3D.CULL_BACK
	mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	var quad := QuadMesh.new()                                 # mặt trước quay +Z cục bộ
	quad.size = Vector2(sz.x, sz.y)
	quad.material = mat
	var mi := MeshInstance3D.new()
	mi.name = "FaceMask"
	mi.mesh = quad
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	npc.add_child(mi)

	var att := BoneAttachment3D.new()
	att.name = "FaceAttachment"
	att.bone_name = "Bip01 Head"
	sk.add_child(att)
	# Attachment chỉ bám xương ở frame sau ➔ đặt ngay vào tư thế xương hiện tại rồi mới đặt hộp / tấm mặt.
	att.global_transform = sk.global_transform * sk.get_bone_global_pose(head)
	var basis := Basis(side, up, fwd)        # QuadMesh: +X cục bộ = bên phải ảnh khi nhìn từ phía trước
	for pair: Array in [[head_mi, Transform3D(basis, box_c), "BoxFollow"],
			[mi, Transform3D(basis, front_c + fwd * FRONT_EPS_M), "FaceFollow"]]:
		var target := pair[0] as MeshInstance3D
		var xf: Transform3D = pair[1]
		var rt := RemoteTransform3D.new()
		rt.name = pair[2]
		att.add_child(rt)
		rt.global_transform = xf
		rt.remote_path = rt.get_path_to(target)
		target.global_transform = xf
	return mi


## Thân quét điện thoại (digital twin toàn thân, identity/scan/scan_body.py): lưới có skin theo bộ xương Rocketbox của NPC
## (trọng số chuyển từ thân Rocketbox) ➔ đi / đứng bằng chính animation của NPC. Ẩn toàn bộ lưới Rocketbox; đầu quét gắn
## sau bằng attach_3d(..., HEADS_SCAN_DIR, true). Dữ liệu sinh trắc ➔ thư mục .gitignore.
const BODIES_SCAN_DIR: String = "res://assets/textures/npc_bodies_scan"
## Mặt trong lộ ra chỗ đã khắc màng (khe tay–thân) / mép cắt: pháp tuyến hướng về camera ➔ sáng như vải, không thành lỗ đen.
const _BODY_SCAN_SHADER: String = """
shader_type spatial;
render_mode cull_disabled;
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap;
void fragment() {
	ALBEDO = texture(albedo_tex, UV).rgb;
	ROUGHNESS = 0.9;
	if (!FRONT_FACING) {
		NORMAL = vec3(0.0, 0.0, 1.0);
		ALBEDO *= 0.8;
	}
}
"""


static func attach_body_scan(npc: Node3D, look: String, dir: String = BODIES_SCAN_DIR) -> MeshInstance3D:
	var p: Array[String] = NpcFace.face3d_paths(look, dir)
	if p.is_empty():
		return null
	var found: Array[Node] = npc.find_children("*", "Skeleton3D", true, false)
	if found.is_empty():
		return null
	var sk := found[0] as Skeleton3D
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(p[0]))
	if not (data is Dictionary):
		return null
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var vv: Array = data["vertices"]
	var nn: Array = data["normals"]
	var uu: Array = data["uvs"]
	for i: int in vv.size() / 3:
		verts.append(Vector3(vv[3 * i], vv[3 * i + 1], vv[3 * i + 2]))
		norms.append(Vector3(nn[3 * i], nn[3 * i + 1], nn[3 * i + 2]))
		uvs.append(Vector2(uu[2 * i], uu[2 * i + 1]))
	var arr: Array = []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_NORMAL] = norms
	arr[Mesh.ARRAY_TEX_UV] = uvs
	arr[Mesh.ARRAY_BONES] = PackedInt32Array(data["bones"])
	arr[Mesh.ARRAY_WEIGHTS] = PackedFloat32Array(data["weights"])
	arr[Mesh.ARRAY_INDEX] = PackedInt32Array(data["indices"])
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	var img := Image.load_from_file(p[1])
	img.generate_mipmaps()
	var mat := ShaderMaterial.new()
	mat.shader = Shader.new()
	mat.shader.code = NpcFace._BODY_SCAN_SHADER
	mat.set_shader_parameter("albedo_tex", ImageTexture.create_from_image(img))
	mesh.surface_set_material(0, mat)
	var skin := Skin.new()
	var names: Array = data["bone_names"]
	var binds: Array = data["binds"]
	for b: int in names.size():
		var a: Array = binds[b]
		var t := Transform3D(Basis(Vector3(a[0], a[1], a[2]), Vector3(a[3], a[4], a[5]), Vector3(a[6], a[7], a[8])),
			Vector3(a[9], a[10], a[11]))
		skin.add_named_bind(names[b], t)
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var old := n as MeshInstance3D
		if old.skin != null or old.get_parent() == sk:
			old.visible = false
	var mi := MeshInstance3D.new()
	mi.name = "BodyScan"
	if data.has("neck_cut"):
		mi.set_meta("neck_cut", data["neck_cut"])                 # [mắt y, mắt z, cut trước, cut sau, dài] (hệ NPC)
	if data.has("neck_loop"):
		mi.set_meta("neck_loop", PackedInt32Array(data["neck_loop"]))   # chỉ số đỉnh mép cổ (cạnh biên)
	mi.mesh = mesh
	mi.skin = skin
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
	sk.add_child(mi)
	mi.transform = Transform3D.IDENTITY
	mi.skeleton = mi.get_path_to(sk)
	return mi
