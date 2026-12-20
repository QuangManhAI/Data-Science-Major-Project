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


## Có bản quét đầu người thật (digital twin) cho look này không.
static func has_scan_head(look: String) -> bool:
	return look != "" and FileAccess.file_exists(HEADS_SCAN_DIR.path_join(look + ".json"))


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
	if typeof(data) != TYPE_DICTIONARY or not data.has("eyes") or float(data.get("eye_radius", 0.0)) <= 0.0:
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
		neck_targets: PackedVector3Array = PackedVector3Array()) -> ArrayMesh:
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
	if not neck_targets.is_empty() and data.has("neck_w"):
		NpcFace._fit_neck_to_rocketbox(verts, data["neck_w"], xf, neck_targets)
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = PackedInt32Array(data["indices"])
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
	if replace_head:
		var body_mi := npc.find_child("BodyScan", true, false) as MeshInstance3D
		if body_mi != null and body_mi.has_meta("neck_seam"):
			var fused: MeshInstance3D = NpcFace._attach_head_on_body_scan(npc, sk, body_mi, p[0], p[1])
			if fused != null:
				return fused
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
	if replace_head:
		neck = NpcFace.rocketbox_neck_points(npc, sk, pl.y)
	var mesh: ArrayMesh = NpcFace.build_face3d_mesh(p[0], p[1], xf, neck)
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
## Mặt trong lộ ra (nếu có) / toàn thân: cùng độ nhám PBR (0.78) với đầu quét để nối cổ liền ánh sáng.
const _BODY_SCAN_SHADER: String = """
shader_type spatial;
render_mode cull_disabled;
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap;
void fragment() {
	ALBEDO = texture(albedo_tex, UV).rgb;
	ROUGHNESS = 0.80;
	SPECULAR = 0.06;
	if (!FRONT_FACING) {
		NORMAL = vec3(0.0, 0.0, 1.0);
		ALBEDO *= 0.85;
	}
}
void light() {
	float wrap = clamp(dot(NORMAL, LIGHT) * 0.56 + 0.44, 0.0, 1.0);
	DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * wrap * 0.26;
	DIFFUSE_LIGHT = min(DIFFUSE_LIGHT, vec3(0.94));
}
"""

const _HEAD_SCAN_OPAQUE_SHADER: String = """
shader_type spatial;
render_mode cull_back;
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap;
void fragment() {
	ALBEDO = texture(albedo_tex, UV).rgb * COLOR.rgb;
	ROUGHNESS = 0.80;
	SPECULAR = 0.06;
}
void light() {
	float wrap = clamp(dot(NORMAL, LIGHT) * 0.56 + 0.44, 0.0, 1.0);
	DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * wrap * 0.26;
	DIFFUSE_LIGHT = min(DIFFUSE_LIGHT, vec3(0.94));
}
"""

const _HEAD_SCAN_SKIRT_SHADER: String = """
shader_type spatial;
render_mode cull_back, depth_draw_never;
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap;
void fragment() {
	ALBEDO = texture(albedo_tex, UV).rgb * COLOR.rgb;
	ALPHA = COLOR.a;
	ROUGHNESS = 0.80;
	SPECULAR = 0.06;
}
void light() {
	float wrap = clamp(dot(NORMAL, LIGHT) * 0.56 + 0.44, 0.0, 1.0);
	DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * wrap * 0.26;
	DIFFUSE_LIGHT = min(DIFFUSE_LIGHT, vec3(0.94));
}
"""


static func _xf12(a: Array) -> Transform3D:
	return Transform3D(
		Basis(Vector3(a[0], a[1], a[2]), Vector3(a[3], a[4], a[5]), Vector3(a[6], a[7], a[8])),
		Vector3(a[9], a[10], a[11])
	)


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
		skin.add_named_bind(names[b], NpcFace._xf12(binds[b]))
	for n: Node in npc.find_children("*", "MeshInstance3D", true, false):
		var old := n as MeshInstance3D
		if old.skin != null or old.get_parent() == sk:
			old.visible = false
	var mi := MeshInstance3D.new()
	mi.name = "BodyScan"
	mi.mesh = mesh
	mi.skin = skin
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
	if data.has("neck_seam"):
		mi.set_meta("neck_seam", data["neck_seam"])
	sk.add_child(mi)
	mi.transform = Transform3D.IDENTITY
	mi.skeleton = mi.get_path_to(sk)
	return mi


## Cắt giữ hoặc chia đôi tam giác theo hàm phi >= thr (mode_keep_above = true: bỏ phần dưới thr; false: chỉ chẻ cạnh tại thr).
static func _slice_tris_at(verts: PackedVector3Array, uvs: PackedVector2Array, phi: PackedFloat32Array,
		indices: PackedInt32Array, thr: float, keep_above_only: bool) -> PackedInt32Array:
	var out := PackedInt32Array()
	var edge_cache: Dictionary = {}
	for t: int in indices.size() / 3:
		var i0: int = indices[3 * t]
		var i1: int = indices[3 * t + 1]
		var i2: int = indices[3 * t + 2]
		var b0: bool = phi[i0] >= thr
		var b1: bool = phi[i1] >= thr
		var b2: bool = phi[i2] >= thr
		var cnt: int = int(b0) + int(b1) + int(b2)
		if cnt == 3:
			out.append_array([i0, i1, i2])
			continue
		if cnt == 0:
			if not keep_above_only:
				out.append_array([i0, i1, i2])
			continue
		var tri: Array[int] = [i0, i1, i2]
		var bs: Array[bool] = [b0, b1, b2]
		var odd_val: bool = (cnt == 1)
		var k: int = bs.find(odd_val)
		var v0: int = tri[k]
		var v1: int = tri[(k + 1) % 3]
		var v2: int = tri[(k + 2) % 3]
		var split_pair: Array[int] = []
		for dst: int in [v1, v2]:
			var lo_i: int = mini(v0, dst)
			var hi_i: int = maxi(v0, dst)
			var key: String = "%d_%d" % [lo_i, hi_i]
			if edge_cache.has(key):
				split_pair.append(int(edge_cache[key]))
			else:
				var f0: float = phi[v0] - thr
				var f1: float = phi[dst] - thr
				var alpha: float = clampf(f0 / (f0 - f1 + 1e-9), 0.0, 1.0)
				var ni: int = verts.size()
				verts.append(verts[v0].lerp(verts[dst], alpha))
				uvs.append(uvs[v0].lerp(uvs[dst], alpha))
				phi.append(thr)
				edge_cache[key] = ni
				split_pair.append(ni)
		var va: int = split_pair[0]
		var vb: int = split_pair[1]
		if cnt == 1:
			out.append_array([v0, va, vb])
			if not keep_above_only:
				out.append_array([va, v1, v2, va, v2, vb])
		else:
			if not keep_above_only:
				out.append_array([v0, va, vb])
			out.append_array([va, v1, v2, va, v2, vb])
	return out


## Gắn đầu quét 3D hoà mượt trực tiếp vào cổ BodyScan: ICP đúng tỉ lệ đầu thật, uốn khít theo mặt trụ cổ BodyScan,
## khớp màu da cổ, làm mờ alpha dải chân cổ 1.9 cm và dùng chung trọng số skin (Head, Neck) để đi/đứng không hở.
static func _attach_head_on_body_scan(_npc: Node3D, sk: Skeleton3D, body_mi: MeshInstance3D,
		json_path: String, tex_path: String) -> MeshInstance3D:
	var seam: Variant = body_mi.get_meta("neck_seam")
	if not (seam is Dictionary) or not (seam as Dictionary).has("head_xf"):
		return null
	var sd := seam as Dictionary
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(json_path))
	if not (data is Dictionary):
		return null
	var img := Image.load_from_file(tex_path)
	if img == null:
		return null
	var head_xf: Transform3D = NpcFace._xf12(sd["head_xf"])
	var skel_xf: Transform3D = NpcFace._xf12(sd["skel_xform"])
	var skel_inv: Transform3D = skel_xf.affine_inverse()
	var head_bind_arr: Array = sd["head_bind"]
	var neck_bind_arr: Array = sd["neck_bind"]
	if head_bind_arr.is_empty() or neck_bind_arr.is_empty():
		return null

	var y_cut_0: float = float(sd["y_cut_0"])
	var y_cut_slope: float = float(sd["y_cut_slope"])
	var neck_cx: float = float(sd["neck_cx"])
	var neck_z0: float = float(sd["neck_z0"])
	var ratio_arr: Array = sd.get("neck_color_ratio", [1.0, 1.0, 1.0])
	var ratio_vec := Vector3(float(ratio_arr[0]), float(ratio_arr[1]), float(ratio_arr[2]))

	var np_raw: Array = sd.get("neck_pts", [])
	var neck_pts := PackedVector3Array()
	for i: int in np_raw.size() / 3:
		neck_pts.append(Vector3(np_raw[3 * i], np_raw[3 * i + 1], np_raw[3 * i + 2]))

	var fv: Array = data["vertices"]
	var fuv: Array = data["uvs"]
	var verts := PackedVector3Array()
	var uvs := PackedVector2Array()
	var phi := PackedFloat32Array()
	verts.resize(fv.size() / 3)
	uvs.resize(fuv.size() / 2)
	phi.resize(verts.size())
	var head_sum := Vector2.ZERO
	var head_n: int = 0
	for i: int in verts.size():
		var p0: Vector3 = head_xf * Vector3(fv[3 * i], fv[3 * i + 1], fv[3 * i + 2])
		verts[i] = p0
		uvs[i] = Vector2(fuv[2 * i], fuv[2 * i + 1])
		var yc0: float = y_cut_0 + y_cut_slope * (p0.z - neck_z0)
		if absf(p0.y - yc0) < 0.015:
			head_sum += Vector2(p0.x, p0.z)
			head_n += 1
	var head_c: Vector2 = (head_sum / float(head_n)) if head_n >= 8 else Vector2(neck_cx, neck_z0)
	var neck_dx: float = clampf(neck_cx - head_c.x, -0.022, 0.022)
	var neck_dz: float = clampf(neck_z0 - head_c.y, -0.022, 0.022) if bool(sd.get("preserve_neck_flare", false)) else 0.0

	var mid_neck: bool = bool(sd.get("mid_neck_seam", false))
	var preserve_flare: bool = bool(sd.get("preserve_neck_flare", false))
	var cand_y_fit: float = 0.028 if mid_neck else (0.008 if preserve_flare else 0.045)
	var bot_y_fit: float = -0.012 if mid_neck else (-0.014 if preserve_flare else -0.002)
	for i: int in verts.size():
		var p: Vector3 = verts[i]
		var yc: float = y_cut_0 + y_cut_slope * (p.z - neck_z0)
		if p.y < yc + 0.030:
			var a_axis: float = smoothstep(yc + 0.030, yc - 0.005, p.y)
			p.x += neck_dx * a_axis
			p.z += neck_dz * a_axis
			yc = y_cut_0 + y_cut_slope * (p.z - neck_z0)
		if p.y < yc + cand_y_fit and not neck_pts.is_empty():
			var rx: float = p.x - neck_cx
			var rz: float = p.z - neck_z0
			var rl: float = maxf(Vector2(rx, rz).length(), 1e-5)
			var dir2 := Vector2(rx / rl, rz / rl)
			var w_sum: float = 0.0
			var r_acc: float = 0.0
			for t: Vector3 in neck_pts:
				var dy: float = absf(t.y - p.y)
				if dy > 0.025:
					continue
				var tv := Vector2(t.x - neck_cx, t.z - neck_z0)
				var tl: float = maxf(tv.length(), 1e-5)
				var ang_err: float = 1.0 - dir2.dot(tv / tl)
				if ang_err > 0.45:
					continue
				var wt: float = exp(-ang_err * 12.0 - dy * 120.0)
				w_sum += wt
				r_acc += tl * wt
			if w_sum > 1e-6:
				var front_w: float = smoothstep(0.15, 0.55, dir2.y)
				var r_bias: float = lerpf(-0.0005, 0.0010, front_w) if mid_neck else lerpf(0.0008, 0.0032, front_w)
				var r_target: float = r_acc / w_sum + r_bias
				var a_fit: float = smoothstep(yc + cand_y_fit, yc + bot_y_fit, p.y)
				p.x = lerpf(p.x, neck_cx + dir2.x * r_target, a_fit)
				p.z = lerpf(p.z, neck_z0 + dir2.y * r_target, a_fit)
				yc = y_cut_0 + y_cut_slope * (p.z - neck_z0)
		verts[i] = p
		phi[i] = p.y - yc

	var phi_bot: float = -0.028 if mid_neck else -0.046
	var phi_seam: float = -0.016 if mid_neck else -0.036
	var indices := PackedInt32Array(data["indices"])
	indices = NpcFace._slice_tris_at(verts, uvs, phi, indices, phi_bot, true)
	indices = NpcFace._slice_tris_at(verts, uvs, phi, indices, phi_seam, false)

	# Pháp tuyến mượt tính chung trên toàn lưới (hàn đỉnh trùng vị trí dọc mép UV sau gáy u=0/1 để không gợn sáng) trước khi tách 2 surface
	var weld_map: Dictionary = {}
	var weld_id := PackedInt32Array()
	weld_id.resize(verts.size())
	var n_weld: int = 0
	for i: int in verts.size():
		var p: Vector3 = verts[i]
		var key := Vector3i(roundi(p.x * 10000.0), roundi(p.y * 10000.0), roundi(p.z * 10000.0))
		if weld_map.has(key):
			weld_id[i] = int(weld_map[key])
		else:
			weld_id[i] = n_weld
			weld_map[key] = n_weld
			n_weld += 1
	var w_norms := PackedVector3Array()
	w_norms.resize(n_weld)
	for t: int in indices.size() / 3:
		var a: int = indices[3 * t]
		var b: int = indices[3 * t + 1]
		var c: int = indices[3 * t + 2]
		var fn: Vector3 = (verts[c] - verts[a]).cross(verts[b] - verts[a])
		w_norms[weld_id[a]] += fn
		w_norms[weld_id[b]] += fn
		w_norms[weld_id[c]] += fn
	var norms := PackedVector3Array()
	norms.resize(verts.size())
	for i: int in verts.size():
		norms[i] = w_norms[weld_id[i]]

	var vs_skel := PackedVector3Array()
	var ns_skel := PackedVector3Array()
	var cols := PackedColorArray()
	var bones := PackedInt32Array()
	var weights := PackedFloat32Array()
	vs_skel.resize(verts.size())
	ns_skel.resize(verts.size())
	cols.resize(verts.size())
	bones.resize(verts.size() * 4)
	weights.resize(verts.size() * 4)

	var iw: int = img.get_width()
	var ih: int = img.get_height()
	for i: int in verts.size():
		vs_skel[i] = skel_inv * verts[i]
		ns_skel[i] = (skel_inv.basis * norms[i]).normalized()
		var px: int = clampi(int(uvs[i].x * float(iw - 1)), 0, iw - 1)
		var py: int = clampi(int(uvs[i].y * float(ih - 1)), 0, ih - 1)
		var tc: Color = img.get_pixel(px, py)
		var lum: float = maxf(tc.r, maxf(tc.g, tc.b))
		var skin_gate: float = smoothstep(0.18, 0.30, lum)
		var t_tint: float = smoothstep(0.010, -0.015, phi[i]) * skin_gate
		var rgb: Vector3 = Vector3.ONE.lerp(ratio_vec, t_tint)
		var alpha: float = smoothstep(phi_bot, phi_seam, phi[i])
		cols[i] = Color(rgb.x, rgb.y, rgb.z, alpha)
		var wh: float = smoothstep(-0.030, 0.015, phi[i])
		bones[4 * i] = 0
		bones[4 * i + 1] = 1
		bones[4 * i + 2] = 0
		bones[4 * i + 3] = 0
		weights[4 * i] = wh
		weights[4 * i + 1] = 1.0 - wh
		weights[4 * i + 2] = 0.0
		weights[4 * i + 3] = 0.0

	var idx_opq := PackedInt32Array()
	var idx_skt := PackedInt32Array()
	for t: int in indices.size() / 3:
		var a: int = indices[3 * t]
		var b: int = indices[3 * t + 1]
		var c: int = indices[3 * t + 2]
		if (phi[a] + phi[b] + phi[c]) / 3.0 >= phi_seam - 1e-5:
			idx_opq.append_array([a, b, c])
		else:
			idx_skt.append_array([a, b, c])

	img.generate_mipmaps()
	var tex := ImageTexture.create_from_image(img)
	var mesh := ArrayMesh.new()
	for pair: Array in [[idx_opq, NpcFace._HEAD_SCAN_OPAQUE_SHADER], [idx_skt, NpcFace._HEAD_SCAN_SKIRT_SHADER]]:
		var sub_idx := pair[0] as PackedInt32Array
		if sub_idx.is_empty():
			continue
		var arr: Array = []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = vs_skel
		arr[Mesh.ARRAY_NORMAL] = ns_skel
		arr[Mesh.ARRAY_TEX_UV] = uvs
		arr[Mesh.ARRAY_COLOR] = cols
		arr[Mesh.ARRAY_BONES] = bones
		arr[Mesh.ARRAY_WEIGHTS] = weights
		arr[Mesh.ARRAY_INDEX] = sub_idx
		var s_idx: int = mesh.get_surface_count()
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
		var sm := ShaderMaterial.new()
		sm.shader = Shader.new()
		sm.shader.code = pair[1] as String
		sm.set_shader_parameter("albedo_tex", tex)
		mesh.surface_set_material(s_idx, sm)

	var skin := Skin.new()
	skin.add_named_bind("Bip01 Head", NpcFace._xf12(head_bind_arr))
	skin.add_named_bind("Bip01 Neck", NpcFace._xf12(neck_bind_arr))

	var mi := MeshInstance3D.new()
	mi.name = "Face3D"
	mi.mesh = mesh
	mi.skin = skin
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
	sk.add_child(mi)
	mi.transform = Transform3D.IDENTITY
	mi.skeleton = mi.get_path_to(sk)

	if data.has("eyes") and not (data["eyes"] as Array).is_empty() and sd.has("head_pose") and not (sd["head_pose"] as Array).is_empty():
		var head_holder := MeshInstance3D.new()
		head_holder.name = "Face3DEyeHolder"
		var att := BoneAttachment3D.new()
		att.name = "Face3DAttachment"
		att.bone_name = "Bip01 Head"
		sk.add_child(att)
		att.add_child(head_holder)
		var head_pose_idle: Transform3D = NpcFace._xf12(sd["head_pose"])
		head_holder.transform = head_pose_idle.affine_inverse() * skel_inv * head_xf
		NpcFace.add_eyeballs(head_holder, json_path)
	return mi
