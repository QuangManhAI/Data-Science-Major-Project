"""Normalize a VALID FBX avatar and export clean glTF 2.0 (.glb) with retargeted idle/walk animations.

Produces deterministic, chat-independent outputs:
  - Cleans stray FBX Lights/spotLight* and master wrapper
  - Applies scale (~1.7 m, z_min = 0.0) & zero transforms to armature, meshes, and shape keys
  - Fixes opaque/double-sided materials and calibrated PBR roughness/specular
  - Retargets Rocketbox idle & in-place walk animations onto VALID Humanoid bones as NLA tracks
  - Optionally saves .blend checkpoint and renders a Blender reference frame for Gate 1 comparison

Usage:
    blender -b --python src/experiments/valid_gate/normalize_valid_avatar.py -- \
        --input data/external/valid/Avatars/Asian/Asian_M_1_Casual.fbx \
        --output-glb sim_vision/godot/assets/models/valid/Asian_M_1_Casual/Asian_M_1_Casual.glb \
        --save-blend experiments/results/valid_gate_v1/blend/Asian_M_1_Casual.blend \
        --idle-fbx sim_vision/godot/assets/models/human_m06/anims/m_idle_neutral_01.fbx \
        --walk-fbx sim_vision/godot/assets/models/human_m06/anims/m_walk_neutral.fbx \
        --target-height 1.72 \
        --render-out experiments/results/valid_gate_v1/gate1_renders/blender_Asian_M_1_Casual.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import addon_utils
import bpy
import mathutils

BONE_PAIRS: list[tuple[str, str]] = [
    ("Bip01 Pelvis", "Hips"),
    ("Bip01 Spine", "Spine"),
    ("Bip01 Spine1", "Spine1"),
    ("Bip01 Spine2", "Spine2"),
    ("Bip01 Neck", "Neck"),
    ("Bip01 Head", "Head"),
    ("Bip01 L Clavicle", "LeftShoulder"),
    ("Bip01 L UpperArm", "LeftArm"),
    ("Bip01 L Forearm", "LeftForeArm"),
    ("Bip01 L Hand", "LeftHand"),
    ("Bip01 R Clavicle", "RightShoulder"),
    ("Bip01 R UpperArm", "RightArm"),
    ("Bip01 R Forearm", "RightForeArm"),
    ("Bip01 R Hand", "RightHand"),
    ("Bip01 L Thigh", "LeftUpLeg"),
    ("Bip01 L Calf", "LeftLeg"),
    ("Bip01 L Foot", "LeftFoot"),
    ("Bip01 L Toe0", "LeftToeBase"),
    ("Bip01 R Thigh", "RightUpLeg"),
    ("Bip01 R Calf", "RightLeg"),
    ("Bip01 R Foot", "RightFoot"),
    ("Bip01 R Toe0", "RightToeBase"),
]

RBX_CHILD: dict[str, str] = {
    "Bip01 Pelvis": "Bip01 Spine",
    "Bip01 Spine": "Bip01 Spine1",
    "Bip01 Spine1": "Bip01 Spine2",
    "Bip01 Spine2": "Bip01 Neck",
    "Bip01 Neck": "Bip01 Head",
    "Bip01 L Clavicle": "Bip01 L UpperArm",
    "Bip01 L UpperArm": "Bip01 L Forearm",
    "Bip01 L Forearm": "Bip01 L Hand",
    "Bip01 L Hand": "Bip01 L Finger2",
    "Bip01 R Clavicle": "Bip01 R UpperArm",
    "Bip01 R UpperArm": "Bip01 R Forearm",
    "Bip01 R Forearm": "Bip01 R Hand",
    "Bip01 R Hand": "Bip01 R Finger2",
    "Bip01 L Thigh": "Bip01 L Calf",
    "Bip01 L Calf": "Bip01 L Foot",
    "Bip01 L Foot": "Bip01 L Toe0",
    "Bip01 R Thigh": "Bip01 R Calf",
    "Bip01 R Calf": "Bip01 R Foot",
    "Bip01 R Foot": "Bip01 R Toe0",
}

VALID_CHILD: dict[str, str] = {
    "Hips": "Spine",
    "Spine": "Spine1",
    "Spine1": "Spine2",
    "Spine2": "Neck",
    "Neck": "Head",
    "LeftShoulder": "LeftArm",
    "LeftArm": "LeftForeArm",
    "LeftForeArm": "LeftHand",
    "LeftHand": "LeftHandMiddle1",
    "RightShoulder": "RightArm",
    "RightArm": "RightForeArm",
    "RightForeArm": "RightHand",
    "RightHand": "RightHandMiddle1",
    "LeftUpLeg": "LeftLeg",
    "LeftLeg": "LeftFoot",
    "LeftFoot": "LeftToeBase",
    "RightUpLeg": "RightLeg",
    "RightLeg": "RightFoot",
    "RightFoot": "RightToeBase",
}

FWD_WORLD = mathutils.Vector((0.0, -1.0, 0.0))
UP_WORLD = mathutils.Vector((0.0, 0.0, 1.0))


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output-glb", required=True)
    p.add_argument("--save-blend", default="")
    p.add_argument("--idle-fbx", default="")
    p.add_argument("--walk-fbx", default="")
    p.add_argument("--sit-fbx", default="")
    p.add_argument("--loop-fbx", default="")
    p.add_argument("--max-extra-frames", type=int, default=240)
    p.add_argument("--target-height", type=float, default=1.70)
    p.add_argument("--skin-roughness", type=float, default=0.72)
    p.add_argument("--hair-roughness", type=float, default=0.58)
    p.add_argument("--specular", type=float, default=0.35)
    p.add_argument("--render-out", default="")
    p.add_argument("--render-walk-out", default="")
    p.add_argument("--render-sit-out", default="")
    p.add_argument("--meta-out", default="")
    return p.parse_args(args)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_ortho_basis(primary: mathutils.Vector, secondary_hint: mathutils.Vector) -> mathutils.Matrix:
    """Build a right-handed 3x3 basis whose Y column aligns with `primary` and Z aligns near `secondary_hint`."""
    y = primary.normalized()
    proj = secondary_hint - y * secondary_hint.dot(y)
    if proj.length < 1e-5:
        fallback = UP_WORLD if abs(y.dot(UP_WORLD)) < 0.9 else mathutils.Vector((1.0, 0.0, 0.0))
        proj = fallback - y * fallback.dot(y)
    z = proj.normalized()
    x = y.cross(z).normalized()
    z = x.cross(y).normalized()
    m = mathutils.Matrix((x, y, z)).transposed()
    return m


def bone_anat_basis_rest(arm_obj: bpy.types.Object, bone_name: str, child_map: dict[str, str], is_rbx: bool) -> mathutils.Matrix:
    bones = arm_obj.data.bones
    b = bones[bone_name]
    w_rot = arm_obj.matrix_world.to_3x3().normalized()
    h = arm_obj.matrix_world @ b.head_local

    if bone_name in ("Hips", "Bip01 Pelvis"):
        primary = UP_WORLD
        hint = FWD_WORLD
    elif bone_name in ("Head", "Bip01 Head"):
        primary = UP_WORLD
        le_n, re_n = ("Bip01 LEye", "Bip01 REye") if is_rbx else ("LeftEye", "RightEye")
        if le_n in bones and re_n in bones:
            le = arm_obj.matrix_world @ bones[le_n].head_local
            re = arm_obj.matrix_world @ bones[re_n].head_local
            hint = ((le + re) * 0.5) - h
        else:
            hint = FWD_WORLD
    elif bone_name in ("Bip01 L Toe0", "Bip01 R Toe0", "LeftToeBase", "RightToeBase"):
        primary = FWD_WORLD
        hint = UP_WORLD
    else:
        cname = child_map.get(bone_name)
        if cname and cname in bones:
            ch = arm_obj.matrix_world @ bones[cname].head_local
            primary = ch - h
        else:
            primary = (arm_obj.matrix_world @ b.tail_local) - h
        if "Foot" in bone_name and cname and cname in bones:
            hint = UP_WORLD
        else:
            hint = FWD_WORLD
    return make_ortho_basis(primary, hint)


def bone_anat_basis_pose(arm_obj: bpy.types.Object, bone_name: str, rest_anat_world: mathutils.Matrix) -> mathutils.Matrix:
    b = arm_obj.data.bones[bone_name]
    pb = arm_obj.pose.bones[bone_name]
    p_rest_w = (arm_obj.matrix_world @ b.matrix_local).to_3x3().normalized()
    p_pose_w = (arm_obj.matrix_world @ pb.matrix).to_3x3().normalized()
    delta = p_pose_w @ p_rest_w.inverted()
    return delta @ rest_anat_world


def normalize_avatar(fbx_path: Path, target_height: float, skin_roughness: float, hair_roughness: float, specular: float) -> tuple[bpy.types.Object, dict]:
    clear_scene()
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))

    # Remove unwanted FBX camera/light clutter & master wrapper
    to_remove = [o for o in bpy.data.objects if o.type == "LIGHT" or o.name == "Lights" or o.name.startswith("spotLight")]
    for o in to_remove:
        bpy.data.objects.remove(o, do_unlink=True)

    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]

    # Snapshot true world matrices BEFORE detaching master or changing arm transforms
    bpy.context.view_layer.update()
    orig_arm_world = arm.matrix_world.copy()
    orig_mesh_worlds = {m: m.matrix_world.copy() for m in meshes}

    # Evaluate true rest-pose world bounds from mesh vertices
    zs = []
    for m in meshes:
        mw = orig_mesh_worlds[m]
        for v in m.data.vertices:
            zs.append((mw @ v.co).z)
    z_min_raw = min(zs)
    z_max_raw = max(zs)
    height_raw = z_max_raw - z_min_raw
    k = target_height / height_raw
    t_norm = mathutils.Matrix.Translation((0.0, 0.0, -z_min_raw * k)) @ mathutils.Matrix.Scale(k, 4)

    # Compute desired normalized world matrix for armature & clean parent
    m_arm_world = t_norm @ orig_arm_world
    master_objs = [o for o in bpy.data.objects if o.type == "EMPTY" and o.name == "master"]
    arm.parent = None
    arm.matrix_parent_inverse.identity()
    arm.location = (0.0, 0.0, 0.0)
    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (0.0, 0.0, 0.0)
    arm.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    for mo in master_objs:
        bpy.data.objects.remove(mo, do_unlink=True)

    # Transform armature edit bones cleanly & drop redundant _end dummy leaves
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    arm.data.transform(m_arm_world)
    end_bones = [eb for eb in arm.data.edit_bones if eb.name.endswith("_end")]
    for eb in end_bones:
        arm.data.edit_bones.remove(eb)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Normalize every child mesh & shape keys cleanly to parent=arm, identity local transform
    for m in meshes:
        m_world = t_norm @ orig_mesh_worlds[m]
        m.parent = arm
        m.matrix_parent_inverse.identity()
        m.location = (0.0, 0.0, 0.0)
        m.rotation_mode = "XYZ"
        m.rotation_euler = (0.0, 0.0, 0.0)
        m.scale = (1.0, 1.0, 1.0)
        m.data.transform(m_world)
        if m.data.shape_keys:
            for kb in m.data.shape_keys.key_blocks:
                for pt in kb.data:
                    pt.co = m_world @ pt.co
        # Ensure Armature modifier targets cleaned armature
        has_arm_mod = False
        for mod in m.modifiers:
            if mod.type == "ARMATURE":
                mod.object = arm
                has_arm_mod = True
        if not has_arm_mod:
            mod = m.modifiers.new(name="Armature", type="ARMATURE")
            mod.object = arm
    bpy.context.view_layer.update()

    # Fix materials for Godot PBR + hair double-sided opaque rendering
    mat_report = []
    for mat in bpy.data.materials:
        is_hair = "hair" in mat.name.lower() or "wig" in mat.name.lower()
        mat.blend_method = "OPAQUE"
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"  # Blender 5.3 opaque default is DITHERED unless Principled Alpha < 1
        # Keep opaque in glTF by ensuring Principled Alpha is strictly 1.0 and no alpha image links exist
        mat.use_backface_culling = not is_hair
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    node.inputs["Metallic"].default_value = 0.0
                    node.inputs["Roughness"].default_value = hair_roughness if is_hair else skin_roughness
                    if "Specular IOR Level" in node.inputs:
                        node.inputs["Specular IOR Level"].default_value = specular
                    node.inputs["Alpha"].default_value = 1.0
                    # Disconnect any accidental Alpha link (images are 24-bit RGB JPGs)
                    for l in list(mat.node_tree.links):
                        if l.to_node == node and l.to_socket.name == "Alpha":
                            mat.node_tree.links.remove(l)
        mat_report.append({
            "name": mat.name,
            "is_hair": is_hair,
            "double_sided": not mat.use_backface_culling,
            "roughness": hair_roughness if is_hair else skin_roughness,
        })

    # Verify normalized bounds
    zs_after = [(m.matrix_world @ v.co).z for m in meshes for v in m.data.vertices]
    xs_after = [(m.matrix_world @ v.co).x for m in meshes for v in m.data.vertices]
    ys_after = [(m.matrix_world @ v.co).y for m in meshes for v in m.data.vertices]
    info = {
        "source_fbx": str(fbx_path),
        "raw_height": round(height_raw, 4),
        "norm_height": round(max(zs_after) - min(zs_after), 4),
        "norm_z_range": [round(min(zs_after), 5), round(max(zs_after), 5)],
        "norm_x_range": [round(min(xs_after), 4), round(max(xs_after), 4)],
        "norm_y_range": [round(min(ys_after), 4), round(max(ys_after), 4)],
        "bone_count": len(arm.data.bones),
        "has_head_bone": "Head" in arm.data.bones,
        "has_bip01_head": "Bip01 Head" in arm.data.bones,
        "materials": mat_report,
    }
    return arm, info


def retarget_fbx_action(
    valid_arm: bpy.types.Object,
    anim_fbx: Path,
    action_name: str,
    strip_xz_drift: bool,
    calib_map: dict[str, mathutils.Matrix] | None = None,
    ref_pelvis_z: float | None = None,
    preserve_xy: bool = False,
    max_frames: int = 0,
) -> tuple[dict[str, mathutils.Matrix], float]:
    """Import Rocketbox anim FBX temporarily, retarget its animation cleanly onto `valid_arm`, and push NLA track."""
    existing_objs = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(anim_fbx))
    new_objs = [o for o in bpy.data.objects if o not in existing_objs]
    rbx_arm = next(o for o in new_objs if o.type == "ARMATURE")
    rbx_action = rbx_arm.animation_data.action if rbx_arm.animation_data else None
    if not rbx_action:
        for o in new_objs:
            bpy.data.objects.remove(o, do_unlink=True)
        raise RuntimeError(f"No action found in {anim_fbx}")

    f_start = int(round(rbx_action.frame_range[0]))
    f_end = int(round(rbx_action.frame_range[1]))
    if max_frames > 0 and (f_end - f_start + 1) > max_frames:
        f_end = f_start + max_frames - 1

    # Compute standing Rocketbox bone-local -> anatomical calibration once (immune to seated FBX bind poses)
    if calib_map is None:
        rbx_bone_to_anat: dict[str, mathutils.Matrix] = {}
        for r, _ in BONE_PAIRS:
            if r in rbx_arm.data.bones:
                p_rest_w = (rbx_arm.matrix_world @ rbx_arm.data.bones[r].matrix_local).to_3x3().normalized()
                rest_anat = bone_anat_basis_rest(rbx_arm, r, RBX_CHILD, True)
                rbx_bone_to_anat[r] = p_rest_w.inverted() @ rest_anat
    else:
        rbx_bone_to_anat = calib_map

    val_rest_anat = {v: bone_anat_basis_rest(valid_arm, v, VALID_CHILD, False) for _, v in BONE_PAIRS if v in valid_arm.data.bones}
    val_rest_world = {v: (valid_arm.matrix_world @ valid_arm.data.bones[v].matrix_local).to_3x3().normalized() for _, v in BONE_PAIRS if v in valid_arm.data.bones}

    # Pre-sample Hips positions across animation to strip root drift (in-place walk matching extract_human_anims.gd)
    hips_world_positions = []
    rbx_pelvis_rest_h = ref_pelvis_z if ref_pelvis_z is not None else (rbx_arm.matrix_world @ rbx_arm.data.bones["Bip01 Pelvis"].head_local).z
    val_hips_rest_h = (valid_arm.matrix_world @ valid_arm.data.bones["Hips"].head_local).z
    h_ratio = val_hips_rest_h / max(rbx_pelvis_rest_h, 1e-4)

    for fr in range(f_start, f_end + 1):
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()
        hp = rbx_arm.matrix_world @ rbx_arm.pose.bones["Bip01 Pelvis"].head
        hips_world_positions.append(hp.copy())

    drift_xy = mathutils.Vector((hips_world_positions[-1].x - hips_world_positions[0].x, hips_world_positions[-1].y - hips_world_positions[0].y, 0.0)) if (strip_xz_drift and len(hips_world_positions) > 1) else mathutils.Vector((0.0, 0.0, 0.0))
    p0_xy = mathutils.Vector((hips_world_positions[0].x, hips_world_positions[0].y, 0.0))

    # Create fresh target action on valid_arm
    if valid_arm.animation_data is None:
        valid_arm.animation_data_create()
    target_action = bpy.data.actions.new(name=action_name)
    valid_arm.animation_data.action = target_action

    # Clear pose bones before keying
    for pb in valid_arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    active_pairs = [(r, v) for (r, v) in BONE_PAIRS if r in rbx_bone_to_anat and r in rbx_arm.pose.bones and v in val_rest_anat]
    denom = max(f_end - f_start, 1)

    for idx, fr in enumerate(range(f_start, f_end + 1)):
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()
        t_frac = idx / denom

        # 1. Place Hips position (strip XZ root motion if walk; preserve pelvis bob / sit height scaled by height ratio)
        hp_rbx = hips_world_positions[idx]
        if strip_xz_drift:
            tgt_xy = mathutils.Vector((hp_rbx.x, hp_rbx.y, 0.0)) - p0_xy - drift_xy * t_frac
        elif preserve_xy:
            tgt_xy = mathutils.Vector((hp_rbx.x * h_ratio, hp_rbx.y * h_ratio, 0.0))
        else:
            tgt_xy = mathutils.Vector((0.0, 0.0, 0.0))
        dz = (hp_rbx.z - rbx_pelvis_rest_h) * h_ratio
        desired_hips_world = mathutils.Vector((tgt_xy.x, tgt_xy.y, val_hips_rest_h + dz))

        # Hierarchical order matters: BONE_PAIRS is ordered root -> leaves!
        for r_name, v_name in active_pairs:
            p_pose_w = (rbx_arm.matrix_world @ rbx_arm.pose.bones[r_name].matrix).to_3x3().normalized()
            anat_pose = p_pose_w @ rbx_bone_to_anat[r_name]
            desired_pose_w3 = anat_pose @ val_rest_anat[v_name].inverted() @ val_rest_world[v_name]
            pb = valid_arm.pose.bones[v_name]
            new_mat = desired_pose_w3.to_4x4()
            if v_name == "Hips":
                new_mat.translation = desired_hips_world
            else:
                # Keep connected parent head translation
                p_head = (valid_arm.matrix_world @ pb.parent.matrix @ pb.parent.bone.tail_local) if False else None
                cur_w = valid_arm.matrix_world @ pb.matrix
                new_mat.translation = cur_w.translation
            pb.matrix = valid_arm.matrix_world.inverted() @ new_mat
            bpy.context.view_layer.update()
            if v_name == "Hips":
                pb.keyframe_insert(data_path="location", frame=fr)
            pb.keyframe_insert(data_path="rotation_quaternion", frame=fr)

    # Set idle/walk frame count cleanly & push onto NLA track for glTF multi-animation export
    bpy.context.scene.frame_start = f_start
    bpy.context.scene.frame_end = f_end
    track = valid_arm.animation_data.nla_tracks.new()
    track.name = action_name
    strip = track.strips.new(action_name, f_start, target_action)
    strip.name = action_name
    valid_arm.animation_data.action = None

    # Clean up temporary Rocketbox armature, objects & actions
    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.actions.remove(rbx_action, do_unlink=True)
    return rbx_bone_to_anat, rbx_pelvis_rest_h


def setup_blender_gate1_scene() -> bpy.types.Object:
    """Create simple corridor lighting + camera matching Gate 1 Godot empty project (fov_v=70, cam_h=1.2, dist=2.5)."""
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x = 960
    sc.render.resolution_y = 720
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "PNG"

    # Neutral light grey corridor world
    world = bpy.data.worlds.new("Gate1World")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.36, 0.38, 0.40, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    # Floor plane + back wall
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    fmat = bpy.data.materials.new("FloorMat")
    fmat.use_nodes = True
    fmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.45, 0.46, 0.47, 1.0)
    fmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
    floor.data.materials.append(fmat)

    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 2.0, 2.0), rotation=(math.radians(90.0), 0.0, 0.0))
    wall = bpy.context.active_object
    wmat = bpy.data.materials.new("WallMat")
    wmat.use_nodes = True
    wmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.68, 0.70, 0.72, 1.0)
    wmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.90
    wall.data.materials.append(wmat)

    # Overhead corridor area/point light matching Godot Omnilight
    ldata = bpy.data.lights.new("CorridorLight", type="POINT")
    ldata.energy = 180.0
    ldata.color = (1.0, 0.98, 0.95)
    ldata.shadow_soft_size = 0.35
    lobj = bpy.data.objects.new("CorridorLight", ldata)
    lobj.location = (0.0, -1.6, 2.8)
    sc.collection.objects.link(lobj)

    # Camera at (0, -2.5, 1.2) looking toward +Y at (0, 0, 1.0), vertical FOV = 70 deg
    cdata = bpy.data.cameras.new("Gate1Cam")
    cdata.sensor_fit = "VERTICAL"
    cdata.angle = math.radians(70.0)
    cam = bpy.data.objects.new("Gate1Cam", cdata)
    cam.location = (0.0, -2.5, 1.2)
    direction = mathutils.Vector((0.0, 0.0, 1.0)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def render_nla_frame(arm: bpy.types.Object, track_name: str, frame: int, out_path: Path) -> None:
    if arm.animation_data:
        for tr in arm.animation_data.nla_tracks:
            tr.mute = (tr.name != track_name)
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    bpy.context.scene.render.filepath = str(out_path.resolve())
    bpy.ops.render.render(write_still=True)


def main() -> None:
    args = parse_args()
    addon_utils.enable("cycles")
    in_fbx = Path(args.input)
    out_glb = Path(args.output_glb)
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    arm, info = normalize_avatar(
        in_fbx,
        target_height=args.target_height,
        skin_roughness=args.skin_roughness,
        hair_roughness=args.hair_roughness,
        specular=args.specular,
    )

    calib_map: dict[str, mathutils.Matrix] | None = None
    ref_pelvis_z: float | None = None
    if args.idle_fbx:
        calib_map, ref_pelvis_z = retarget_fbx_action(arm, Path(args.idle_fbx), "idle", strip_xz_drift=False)
    if args.walk_fbx:
        retarget_fbx_action(
            arm, Path(args.walk_fbx), "walk", strip_xz_drift=True,
            calib_map=calib_map, ref_pelvis_z=ref_pelvis_z,
        )
    if args.sit_fbx:
        retarget_fbx_action(
            arm, Path(args.sit_fbx), "sit", strip_xz_drift=False,
            calib_map=calib_map, ref_pelvis_z=ref_pelvis_z, preserve_xy=True,
            max_frames=args.max_extra_frames,
        )
    if args.loop_fbx:
        retarget_fbx_action(
            arm, Path(args.loop_fbx), "loop", strip_xz_drift=False,
            calib_map=calib_map, ref_pelvis_z=ref_pelvis_z, preserve_xy=False,
            max_frames=args.max_extra_frames,
        )

    # Reset pose to rest before saving blend/glb so NLA holds clean separate tracks
    for tr in (arm.animation_data.nla_tracks if arm.animation_data else []):
        tr.mute = False
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    if args.save_blend:
        bpath = Path(args.save_blend)
        bpath.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(bpath.resolve()))

    # Export clean glTF 2.0 binary (.glb) with only avatar armature + meshes
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in bpy.data.objects:
        if o.type == "MESH" and o.parent == arm:
            o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=str(out_glb.resolve()),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_image_format="AUTO",
        export_jpeg_quality=92,
    )
    info["output_glb"] = str(out_glb)
    info["glb_size_mb"] = round(out_glb.stat().st_size / 1e6, 2)

    if args.render_out or args.render_walk_out or args.render_sit_out:
        setup_blender_gate1_scene()
        # Re-select/ensure render output works with idle, walk & sit frames
        if args.render_out:
            rp = Path(args.render_out)
            rp.parent.mkdir(parents=True, exist_ok=True)
            render_nla_frame(arm, "idle", 1, rp)
        if args.render_walk_out:
            wp = Path(args.render_walk_out)
            wp.parent.mkdir(parents=True, exist_ok=True)
            render_nla_frame(arm, "walk", 9, wp)
        if args.render_sit_out:
            sp = Path(args.render_sit_out)
            sp.parent.mkdir(parents=True, exist_ok=True)
            render_nla_frame(arm, "sit", 1, sp)

    if args.meta_out:
        mp = Path(args.meta_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("NORMALIZED_INFO:", json.dumps(info))


if __name__ == "__main__":
    main()
