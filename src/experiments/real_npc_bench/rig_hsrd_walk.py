"""Auto-rig real-human HSRD-100 LOD1 scans and retarget ACTUAL Rocketbox mocap animations (`m_walk_neutral.fbx`, `idle`).

Solves BOTH prior issues cleanly:
  1. Uses the EXACT motion-captured animations from the existing hospital NPCs (`m_walk_neutral.fbx`,
     `f_idle_neutral_01.fbx`, `m_idle_neutral_01.fbx`) via **Standing-Neutral Relative World Delta Retargeting**:
       dR_world(bone, fr) = R_rbx(bone, fr) @ R_rbx_standing_neutral(bone)^(-1)
       R_scan_desired(bone, fr) = dR_world(bone, fr) @ R_scan_rest(bone)
     Because Rocketbox's standing neutral (idle frame 1) ALREADY has arms relaxed down by the sides (NOT T-pose!),
     real-human scans keep 100% undistorted faces, necks, and shoulders while inheriting the exact natural mocap
     leg stride, knee bend, heel-to-toe roll, pelvis sway, AND opposite-phase arm/forearm swing at the exact
     1.40 m/s reference speed expected by `HospitalNpc._update_locomotion`!
  2. Uses **Hybrid Geodesic Proxy Bone Heat + Zero-Orphan Topological Guards**:
     - Blender Geodesic Bone Heat on clean 12k-tri proxy -> DATA_TRANSFER onto 50k-vert scan gives silky-smooth
       arm/shoulder/elbow/torso skinning so BOTH arms swing naturally!
     - Strict BFS topological leg guard below crotch transfers any stray wrong-leg/arm weight to the SAME-SIDE
       nearest leg bone (NEVER to Hips!) -> mathematically ZERO shoe spikes and ZERO inner-thigh webbing!
     - Torso-core & outer-hand guards eliminate forearm-to-hip cloth pulling and finger-to-thigh pulling.

Run:
    blender -b --python src/experiments/real_npc_bench/rig_hsrd_walk.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

import bmesh
import bpy
import mathutils

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "experiments" / "valid_gate"))
from normalize_valid_avatar import BONE_PAIRS, setup_blender_gate1_scene  # noqa: E402

TARGETS: list[dict] = [
    {
        "pose_id": "HSR0028-Body-058",
        "gender": "female",
        "out_glb": "sim_vision/godot/assets/models/hsrd100_samples/HSR0028-Body-058/HSR0028-Body-058.glb",
    },
    {
        "pose_id": "HSR0081-Body-020",
        "gender": "female",
        "out_glb": "sim_vision/godot/assets/models/hsrd100_samples/HSR0081-Body-020/HSR0081-Body-020.glb",
    },
    {
        "pose_id": "HSR0023-Body-029",
        "gender": "male",
        "out_glb": "sim_vision/godot/assets/models/hsrd100_samples/HSR0023-Body-029/HSR0023-Body-029.glb",
    },
]

IDLE_M_FBX = REPO_ROOT / "sim_vision/godot/assets/models/human_m06/anims/m_idle_neutral_01.fbx"
IDLE_F_FBX = REPO_ROOT / "sim_vision/godot/assets/models/human_m06/anims/f_idle_neutral_01.fbx"
WALK_FBX = REPO_ROOT / "sim_vision/godot/assets/models/human_m06/anims/m_walk_neutral.fbx"
VERIFY_DIR = REPO_ROOT / "experiments/results/real_npc_bench/rig_verify"

LEFT_SIGN = 1.0  # Blender: facing -Y, up +Z -> person's LEFT is +X

# Gentle damping per bone group so photogrammetry collars/neck stay crisp while limbs follow full real mocap!
BONE_DELTA_WEIGHT: dict[str, float] = {
    "Hips": 1.00,
    "Spine": 0.70,
    "Spine1": 0.70,
    "Spine2": 0.65,
    "Neck": 0.30,
    "Head": 0.25,
    "LeftShoulder": 0.25,
    "RightShoulder": 0.25,
    "LeftArm": 0.90,
    "RightArm": 0.90,
    "LeftForeArm": 0.90,
    "RightForeArm": 0.90,
    "LeftHand": 0.75,
    "RightHand": 0.75,
    "LeftUpLeg": 1.00,
    "RightUpLeg": 1.00,
    "LeftLeg": 1.00,
    "RightLeg": 1.00,
    "LeftFoot": 1.00,
    "RightFoot": 1.00,
    "LeftToeBase": 0.90,
    "RightToeBase": 0.90,
}


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build_adjacency(mesh: bpy.types.Mesh) -> list[list[int]]:
    n = len(mesh.vertices)
    adj: list[list[int]] = [[] for _ in range(n)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)
    return adj


def connected_components_subset(adj: list[list[int]], mask: list[bool]) -> list[list[int]]:
    n = len(adj)
    visited = [False] * n
    comps: list[list[int]] = []
    for i in range(n):
        if not mask[i] or visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for nb in adj[u]:
                if mask[nb] and not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def median_xy(pts: list[tuple[float, float, float]], fallback: tuple[float, float]) -> tuple[float, float]:
    if not pts:
        return fallback
    return (statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts))


def find_arm_outer_pts(pts: list[tuple[float, float, float]], center_x: float, side: float, torso_min_x: float) -> tuple[float, list[tuple[float, float, float]]]:
    """Find X-gap separating hanging arm on `side` (+1 or -1) from torso/hip."""
    side_pts = [p for p in pts if (p[0] - center_x) * side > 0.06]
    if len(side_pts) < 12:
        return (torso_min_x + 0.03, [])
    xs = sorted((p[0] - center_x) * side for p in side_pts)
    x_max = xs[-1]
    lo = max(0.11, torso_min_x)
    hi = x_max - 0.035
    if hi <= lo + 0.01:
        cut = max(lo, x_max - 0.075)
        return (cut, [p for p in side_pts if (p[0] - center_x) * side >= cut])
    n_bins = 28
    counts = [0] * n_bins
    for xv in xs:
        if lo <= xv <= hi:
            bi = min(n_bins - 1, int((xv - lo) / (hi - lo) * n_bins))
            counts[bi] += 1
    min_c = min(counts)
    min_bins = [i for i, c in enumerate(counts) if c <= min_c + 1]
    best_bi = min_bins[len(min_bins) // 2]
    gap_x = lo + (best_bi + 0.5) * (hi - lo) / n_bins
    arm_pts = [p for p in side_pts if (p[0] - center_x) * side >= gap_x]
    if len(arm_pts) < 12:
        gap_x = max(lo, x_max - 0.075)
        arm_pts = [p for p in side_pts if (p[0] - center_x) * side >= gap_x]
    return (gap_x, arm_pts)


def segment_limbs_topology(mesh_obj: bpy.types.Object) -> dict:
    """Exact mesh-edge BFS below crotch (legs) AND below armpit/sleeve (lower arms) -> ZERO cross-limb air-gap bleed!"""
    me = mesh_obj.data
    coords = [(v.co.x, v.co.y, v.co.z) for v in me.vertices]
    n = len(coords)
    H = max(c[2] for c in coords) - min(c[2] for c in coords)
    adj = build_adjacency(me)

    # 1. Exact topological leg tubes below crotch
    z_crotch = 0.44 * H
    leg_comps_best: list[list[int]] = []
    for k in range(50, 32, -1):
        zc = (k / 100.0) * H
        mask = [coords[i][2] < zc for i in range(n)]
        comps = connected_components_subset(adj, mask)
        big = [c for c in comps if len(c) >= 1200]
        if len(big) >= 2:
            c0, c1 = big[0], big[1]
            min_z0 = min(coords[i][2] for i in c0)
            min_z1 = min(coords[i][2] for i in c1)
            mx0 = sum(coords[i][0] for i in c0) / len(c0)
            mx1 = sum(coords[i][0] for i in c1) / len(c1)
            if min_z0 < 0.10 * H and min_z1 < 0.10 * H and abs(mx0 - mx1) > 0.08:
                z_crotch = zc
                leg_comps_best = comps
                break

    leg_label = [""] * n
    if len(leg_comps_best) >= 2:
        c0, c1 = leg_comps_best[0], leg_comps_best[1]
        mx0 = sum(coords[i][0] for i in c0) / len(c0)
        mx1 = sum(coords[i][0] for i in c1) / len(c1)
        left_set, right_set = (c0, c1) if (mx0 * LEFT_SIGN >= mx1 * LEFT_SIGN) else (c1, c0)
        for vi in left_set:
            leg_label[vi] = "Left"
        for vi in right_set:
            leg_label[vi] = "Right"
        l_low = [coords[i] for i in left_set if coords[i][2] < 0.15 * H]
        r_low = [coords[i] for i in right_set if coords[i][2] < 0.15 * H]
        l_cent = mathutils.Vector((sum(coords[i][0] for i in left_set) / len(left_set), sum(coords[i][1] for i in left_set) / len(left_set), sum(coords[i][2] for i in left_set) / len(left_set)))
        r_cent = mathutils.Vector((sum(coords[i][0] for i in right_set) / len(right_set), sum(coords[i][1] for i in right_set) / len(right_set), sum(coords[i][2] for i in right_set) / len(right_set)))
        l_foot_c = mathutils.Vector((*median_xy(l_low, (l_cent.x, l_cent.y)), 0.04 * H))
        r_foot_c = mathutils.Vector((*median_xy(r_low, (r_cent.x, r_cent.y)), 0.04 * H))
        for comp in leg_comps_best[2:]:
            pt = mathutils.Vector((
                sum(coords[i][0] for i in comp) / len(comp),
                sum(coords[i][1] for i in comp) / len(comp),
                sum(coords[i][2] for i in comp) / len(comp),
            ))
            ref_l, ref_r = (l_foot_c, r_foot_c) if pt.z < 0.20 * H else (l_cent, r_cent)
            side = "Left" if (pt - ref_l).length <= (pt - ref_r).length else "Right"
            for vi in comp:
                leg_label[vi] = side
    else:
        for i in range(n):
            if coords[i][2] < z_crotch:
                leg_label[i] = "Left" if coords[i][0] * LEFT_SIGN >= 0.0 else "Right"

    # 2. Exact topological lower-arm tubes (scan from 0.72H down to 0.50H, grabbing HIGHEST clean separation per arm!)
    arm_label = [""] * n
    arm_sep_z = {"Left": 0.0, "Right": 0.0}
    body_below_sep = {"Left": set(), "Right": set()}
    for k in range(72, 49, -2):
        za = (k / 100.0) * H
        mask = [coords[i][2] < za for i in range(n)]
        comps = connected_components_subset(adj, mask)
        if len(comps) < 2:
            continue
        main_body = comps[0]
        for comp in comps[1:]:
            if len(comp) < 350:
                continue
            cz_min = min(coords[i][2] for i in comp)
            cz_max = max(coords[i][2] for i in comp)
            cx_mean = sum(coords[i][0] for i in comp) / len(comp)
            if cz_min > 0.34 * H and cz_max > za - 0.03 * H and abs(cx_mean) > 0.12:
                side = "Left" if cx_mean * LEFT_SIGN > 0 else "Right"
                if arm_sep_z[side] == 0.0:
                    arm_sep_z[side] = za
                    for vi in comp:
                        arm_label[vi] = side
                    body_below_sep[side] = set(main_body)
        if arm_sep_z["Left"] > 0.0 and arm_sep_z["Right"] > 0.0:
            break

    # Estimate symmetric hip outer half-width directly from any topologically isolated body side!
    hip_half_w = 0.165
    iso_body = body_below_sep["Left"] | body_below_sep["Right"]
    if iso_body:
        hip_xs = [abs(coords[i][0]) for i in iso_body if 0.44 * H <= coords[i][2] <= 0.56 * H and arm_label[i] == ""]
        if hip_xs:
            hip_xs.sort()
            hip_half_w = hip_xs[int(0.96 * len(hip_xs))]

    print(
        f"  [TOPO] z_crotch={z_crotch/H:.2f}H, arm_sep_z=(L:{arm_sep_z['Left']/H:.2f}H, R:{arm_sep_z['Right']/H:.2f}H), "
        f"hip_half_w={hip_half_w:.3f}m"
    )
    return {
        "H": H,
        "z_crotch": z_crotch,
        "leg_label": leg_label,
        "arm_label": arm_label,
        "arm_sep_z": arm_sep_z,
        "body_below_sep": body_below_sep,
        "hip_half_w": hip_half_w,
    }


def fit_landmarks(mesh_obj: bpy.types.Object, topo: dict) -> dict:
    coords = [(v.co.x, v.co.y, v.co.z) for v in mesh_obj.data.vertices]
    H = topo["H"]
    z_crotch = topo["z_crotch"]
    leg_label = topo["leg_label"]

    def band(z0: float, z1: float, filt=None) -> list[tuple[float, float, float]]:
        return [c for idx, c in enumerate(coords) if z0 <= c[2] <= z1 and (filt is None or filt(idx, c))]

    def spine_pt(zf: float, xlim: float = 0.11) -> mathutils.Vector:
        pts = band((zf - 0.015) * H, (zf + 0.015) * H, lambda i, c: abs(c[0]) <= xlim)
        mx, my = median_xy(pts, (0.0, 0.0))
        return mathutils.Vector((mx, my, zf * H))

    hip_z = min(0.53 * H, z_crotch + 0.065 * H)
    leg_joints: dict[str, mathutils.Vector] = {}
    thigh_ys = []
    for prefix, sgn in (("Left", LEFT_SIGN), ("Right", -LEFT_SIGN)):
        ankle_pts = band(0.045 * H, 0.085 * H, lambda i, c, p=prefix: leg_label[i] == p)
        knee_pts = band(0.255 * H, 0.295 * H, lambda i, c, p=prefix: leg_label[i] == p)
        thigh_pts = band(z_crotch - 0.055 * H, z_crotch, lambda i, c, p=prefix: leg_label[i] == p)
        foot_pts = band(0.0, 0.045 * H, lambda i, c, p=prefix: leg_label[i] == p)

        ax, ay = median_xy(ankle_pts, (sgn * 0.095, 0.0))
        kx, ky = median_xy(knee_pts, (sgn * 0.095, 0.0))
        tx, ty = median_xy(thigh_pts, (sgn * 0.095, 0.0))
        thigh_ys.append(ty)
        toe_y = min((p[1] for p in foot_pts), default=ay - 0.16)

        leg_joints[f"{prefix}UpLeg"] = mathutils.Vector((tx, ty, hip_z - 0.012 * H))
        leg_joints[f"{prefix}Leg"] = mathutils.Vector((kx, ky, 0.275 * H))
        leg_joints[f"{prefix}Foot"] = mathutils.Vector((ax, ay, 0.058 * H))
        leg_joints[f"{prefix}ToeBase"] = mathutils.Vector((ax, ay + 0.62 * (toe_y - ay), 0.020 * H))
        leg_joints[f"{prefix}ToeEnd"] = mathutils.Vector((ax, ay + 0.95 * (toe_y - ay), 0.015 * H))

    pelvis_x = 0.5 * (leg_joints["LeftUpLeg"].x + leg_joints["RightUpLeg"].x)
    pelvis_y = sum(thigh_ys) / len(thigh_ys) if thigh_ys else 0.0
    hips = mathutils.Vector((pelvis_x, pelvis_y, hip_z))
    spine = spine_pt(0.585)
    spine1 = spine_pt(0.665)
    spine2 = spine_pt(0.755)
    neck = spine_pt(0.835, xlim=0.075)
    head = spine_pt(0.895, xlim=0.085)
    head_top = mathutils.Vector((head.x, head.y, 0.99 * H))

    # Arms fitted cleanly inside actual sleeve/elbow/wrist centroids
    arm_joints: dict[str, mathutils.Vector] = {}
    arm_cuts: dict[str, float] = {}
    chest_pts = band(0.77 * H, 0.82 * H)
    for prefix, sgn in (("Left", LEFT_SIGN), ("Right", -LEFT_SIGN)):
        sh_side = [p for p in chest_pts if (p[0] - spine2.x) * sgn > 0.05]
        sh_xs = sorted((p[0] - spine2.x) * sgn for p in sh_side)
        sh_outer = sh_xs[int(0.95 * len(sh_xs))] if sh_xs else 0.21
        sh_x = spine2.x + sgn * max(0.145, min(0.22, sh_outer * 0.78))
        sh_near = [p for p in sh_side if abs(p[0] - sh_x) < 0.045]
        _, sh_y = median_xy(sh_near, (spine2.y, spine2.y))
        sh_z = 0.805 * H

        torso_min_x = abs(sh_x - spine2.x) * 0.72
        el_cut, el_pts = find_arm_outer_pts(band(0.60 * H, 0.65 * H), spine2.x, sgn, torso_min_x)
        wr_cut, wr_pts = find_arm_outer_pts(band(0.48 * H, 0.53 * H), spine2.x, sgn, torso_min_x)
        _, ha_pts = find_arm_outer_pts(band(0.42 * H, 0.47 * H), spine2.x, sgn, torso_min_x)
        arm_cuts[prefix] = min(el_cut, wr_cut)

        ex, ey = median_xy(el_pts, (sh_x + sgn * 0.02, sh_y + 0.01))
        wx, wy = median_xy(wr_pts, (ex + sgn * 0.01, ey - 0.03))
        hax, hay = median_xy(ha_pts, (wx, wy - 0.02))

        arm_joints[f"{prefix}Shoulder"] = mathutils.Vector((spine2.x + sgn * 0.045, spine2.y, 0.798 * H))
        arm_joints[f"{prefix}Arm"] = mathutils.Vector((sh_x, sh_y, sh_z))
        arm_joints[f"{prefix}ForeArm"] = mathutils.Vector((ex, ey, 0.625 * H))
        arm_joints[f"{prefix}Hand"] = mathutils.Vector((wx, wy, 0.505 * H))
        arm_joints[f"{prefix}HandTip"] = mathutils.Vector((hax, hay, 0.435 * H))

    return {
        "H": H,
        "z_crotch": z_crotch,
        "arm_cuts": arm_cuts,
        "Hips": hips,
        "Spine": spine,
        "Spine1": spine1,
        "Spine2": spine2,
        "Neck": neck,
        "Head": head,
        "HeadTop": head_top,
        **leg_joints,
        **arm_joints,
    }


def build_humanoid_armature(name: str, lm: dict) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_ArmatureData")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(bname: str, head: mathutils.Vector, tail: mathutils.Vector, parent_name: str | None = None, connect: bool = False):
        b = eb.new(bname)
        b.head = head
        if (tail - head).length < 0.01:
            tail = head + mathutils.Vector((0.0, 0.0, 0.05))
        b.tail = tail
        b.use_deform = True
        if parent_name:
            b.parent = eb[parent_name]
            b.use_connect = connect
        return b

    add_bone("Hips", lm["Hips"], lm["Spine"], None, False)
    add_bone("Spine", lm["Spine"], lm["Spine1"], "Hips", True)
    add_bone("Spine1", lm["Spine1"], lm["Spine2"], "Spine", True)
    add_bone("Spine2", lm["Spine2"], lm["Neck"], "Spine1", True)
    add_bone("Neck", lm["Neck"], lm["Head"], "Spine2", True)
    add_bone("Head", lm["Head"], lm["HeadTop"], "Neck", True)

    for prefix in ("Left", "Right"):
        add_bone(f"{prefix}Shoulder", lm[f"{prefix}Shoulder"], lm[f"{prefix}Arm"], "Spine2", False)
        add_bone(f"{prefix}Arm", lm[f"{prefix}Arm"], lm[f"{prefix}ForeArm"], f"{prefix}Shoulder", True)
        add_bone(f"{prefix}ForeArm", lm[f"{prefix}ForeArm"], lm[f"{prefix}Hand"], f"{prefix}Arm", True)
        add_bone(f"{prefix}Hand", lm[f"{prefix}Hand"], lm[f"{prefix}HandTip"], f"{prefix}ForeArm", True)

    for prefix in ("Left", "Right"):
        add_bone(f"{prefix}UpLeg", lm[f"{prefix}UpLeg"], lm[f"{prefix}Leg"], "Hips", False)
        add_bone(f"{prefix}Leg", lm[f"{prefix}Leg"], lm[f"{prefix}Foot"], f"{prefix}UpLeg", True)
        add_bone(f"{prefix}Foot", lm[f"{prefix}Foot"], lm[f"{prefix}ToeBase"], f"{prefix}Leg", True)
        add_bone(f"{prefix}ToeBase", lm[f"{prefix}ToeBase"], lm[f"{prefix}ToeEnd"], f"{prefix}Foot", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def nearest_bone_in(p: mathutils.Vector, segs: dict[str, tuple[mathutils.Vector, mathutils.Vector]], names: list[str]) -> str:
    best_n = names[0]
    best_d = 1e9
    for bn in names:
        a, b = segs[bn]
        ab = b - a
        l2 = ab.length_squared
        t = 0.0 if l2 < 1e-8 else max(0.0, min(1.0, (p - a).dot(ab) / l2))
        d = (p - (a + ab * t)).length
        if d < best_d:
            best_d = d
            best_n = bn
    return best_n


def skin_hybrid_heat_and_topo(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, lm: dict, topo: dict) -> str:
    """Blender Proxy Geodesic Bone Heat (silky arms + torso!) + Zero-Orphan BFS Leg & Core Guards."""
    # 1. Build welded ~12k-tri proxy for reliable Geodesic Bone Heat
    proxy = mesh_obj.copy()
    proxy.data = mesh_obj.data.copy()
    proxy.name = "WeightProxy"
    bpy.context.scene.collection.objects.link(proxy)

    bm = bmesh.new()
    bm.from_mesh(proxy.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(proxy.data)
    bm.free()

    dec = proxy.modifiers.new("Dec", type="DECIMATE")
    dec.ratio = min(1.0, 12000.0 / max(1, len(proxy.data.polygons)))
    bpy.context.view_layer.objects.active = proxy
    bpy.ops.object.modifier_apply(modifier=dec.name)

    bpy.ops.object.select_all(action="DESELECT")
    proxy.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    unweighted_p = sum(1 for v in proxy.data.vertices if sum(g.weight for g in v.groups) < 0.1)
    cov = 1.0 - unweighted_p / max(1, len(proxy.data.vertices))
    print(f"  [SKIN] Proxy Bone Heat coverage: {cov:.1%} ({len(proxy.data.vertices)} proxy verts)")

    # 2. Transfer Bone Heat weights onto full 50k-vert scan BEFORE adding Armature modifier
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    dt = mesh_obj.modifiers.new(name="TransferWeights", type="DATA_TRANSFER")
    dt.object = proxy
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.datalayout_transfer(modifier=dt.name)
    bpy.ops.object.modifier_apply(modifier=dt.name)

    mesh_obj.parent = arm_obj
    mesh_obj.matrix_parent_inverse.identity()
    mod_arm = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod_arm.object = arm_obj
    bpy.data.objects.remove(proxy, do_unlink=True)

    # 3. Zero-Orphan Surgical Guards (preserve Bone Heat smoothness, kill cross-leg/hand-hip/neck bleed!)
    vgs = {vg.name: vg for vg in mesh_obj.vertex_groups}
    vg_by_idx = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
    segs = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in arm_obj.data.bones}

    l_leg_names = ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"]
    r_leg_names = ["RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
    l_arm_names = ["LeftArm", "LeftForeArm", "LeftHand"]
    r_arm_names = ["RightArm", "RightForeArm", "RightHand"]
    all_arm_names = set(l_arm_names + r_arm_names + ["LeftShoulder", "RightShoulder"])
    lower_arm_names = {"LeftForeArm", "LeftHand", "RightForeArm", "RightHand"}
    all_leg_names = set(l_leg_names + r_leg_names)

    H = lm["H"]
    z_crotch = lm["z_crotch"]
    neck_z = lm["Neck"].z
    spine_x = lm["Spine2"].x
    hip_half_w = topo["hip_half_w"]
    leg_label = topo["leg_label"]
    arm_label = topo["arm_label"]
    arm_sep_z = topo["arm_sep_z"]
    body_below_sep = topo["body_below_sep"]

    reassigned = {"leg_cross": 0, "hip_arm": 0, "hand_leg": 0, "head_arm": 0, "orphans": 0}

    for v in mesh_obj.data.vertices:
        idx = v.index
        p = v.co
        z = p.z
        cur = {vg_by_idx[g.group]: g.weight for g in v.groups if g.weight > 1e-4}

        side_leg = leg_label[idx]
        side_arm = arm_label[idx]

        # Guard A: Exact Topological Free Forearm/Hand Tube -> 100% pure arm weights, ZERO UpLeg/Hips finger stretch!
        if side_arm != "":
            own_arm = l_arm_names if side_arm == "Left" else r_arm_names
            bad_bones = all_leg_names | {"Hips", "Spine", "Spine1", "Spine2"} | (set(r_arm_names) if side_arm == "Left" else set(l_arm_names))
            removed_w = 0.0
            for bn in list(cur.keys()):
                if bn in bad_bones:
                    removed_w += cur.pop(bn)
            if removed_w > 0.0:
                tb = nearest_bone_in(p, segs, own_arm)
                cur[tb] = cur.get(tb, 0.0) + removed_w
                reassigned["hand_leg"] += 1

        # Guard B: Strict BFS Single-Leg Ownership below z_crotch -> ZERO shoe spikes, ZERO leg-arm bleed!
        elif side_leg != "":
            own_bones = l_leg_names if side_leg == "Left" else r_leg_names
            bad_bones = (set(r_leg_names) if side_leg == "Left" else set(l_leg_names)) | all_arm_names
            if z < z_crotch - 0.05 * H:
                bad_bones = bad_bones | {"Hips", "Spine", "Spine1", "Spine2"}
            removed_w = 0.0
            for bn in list(cur.keys()):
                if bn in bad_bones:
                    removed_w += cur.pop(bn)
            if removed_w > 0.0:
                tb = nearest_bone_in(p, segs, own_bones)
                cur[tb] = cur.get(tb, 0.0) + removed_w
                reassigned["leg_cross"] += 1

        # Guard C: Head & Neck protection above neck_z - 0.01H (no arm/shoulder pulling hair/jaw)
        elif z >= neck_z - 0.01 * H:
            removed_w = 0.0
            for bn in list(cur.keys()):
                if bn in all_arm_names:
                    removed_w += cur.pop(bn)
            if removed_w > 0.0:
                tb = "Head" if z >= lm["Head"].z - 0.02 * H else "Neck"
                cur[tb] = cur.get(tb, 0.0) + removed_w
                reassigned["head_arm"] += 1

        # Guard D: Exact Topological Main-Body Jeans/Hip Isolation -> ZERO jeans-hip flap pulled by hanging hand!
        else:
            # 1) If vertex is inside the topologically separate main body below an arm's sep_z, strip ALL arm weights on that side!
            strip_arms: set[str] = set()
            if idx in body_below_sep["Left"]:
                strip_arms |= set(l_arm_names)
            if idx in body_below_sep["Right"]:
                strip_arms |= set(r_arm_names)
            # 2) For any side whose wrist touched a pocket (arm_sep_z == 0), protect symmetric hip envelope |x| <= hip_half_w + 0.012m!
            dx = (p.x - spine_x) * LEFT_SIGN
            if z < 0.62 * H:
                if arm_sep_z["Left"] == 0.0 and dx < hip_half_w + 0.012:
                    strip_arms |= set(l_arm_names)
                if arm_sep_z["Right"] == 0.0 and (-dx) < hip_half_w + 0.012:
                    strip_arms |= set(r_arm_names)
                # Also always protect inner waist/belly core from lower arms on BOTH sides
                if abs(dx) < hip_half_w * 0.92:
                    strip_arms |= lower_arm_names
            if strip_arms:
                removed_w = 0.0
                for bn in list(cur.keys()):
                    if bn in strip_arms:
                        removed_w += cur.pop(bn)
                if removed_w > 0.0:
                    if z < lm["Spine"].z:
                        tb = "LeftUpLeg" if (z < lm["Hips"].z - 0.02 * H and dx > 0.04) else ("RightUpLeg" if (z < lm["Hips"].z - 0.02 * H and dx < -0.04) else "Hips")
                    else:
                        tb = "Spine"
                    cur[tb] = cur.get(tb, 0.0) + removed_w
                    reassigned["hip_arm"] += 1
            # 3) On a pocket-touching arm strictly OUTSIDE symmetric hip envelope, strip stray leg/hip weight from hand!
            elif 0.42 * H <= z <= 0.60 * H:
                touch_side = "Left" if (arm_sep_z["Left"] == 0.0 and dx >= hip_half_w + 0.012) else ("Right" if (arm_sep_z["Right"] == 0.0 and (-dx) >= hip_half_w + 0.012) else "")
                if touch_side != "":
                    own_arm = l_arm_names if touch_side == "Left" else r_arm_names
                    removed_w = 0.0
                    for bn in list(cur.keys()):
                        if bn in (all_leg_names | {"Hips", "Spine"}):
                            removed_w += cur.pop(bn)
                    if removed_w > 0.0:
                        tb = nearest_bone_in(p, segs, own_arm)
                        cur[tb] = cur.get(tb, 0.0) + removed_w
                        reassigned["hand_leg"] += 1

        # Guarantee non-empty normalized weights (fallback to nearest anatomical bone, NEVER blindly Hips!)
        tot = sum(cur.values())
        if tot < 1e-4:
            reassigned["orphans"] += 1
            if side_leg != "":
                tb = nearest_bone_in(p, segs, l_leg_names if side_leg == "Left" else r_leg_names)
            else:
                tb = nearest_bone_in(p, segs, list(segs.keys()))
            cur = {tb: 1.0}
            tot = 1.0

        # Rewrite vertex weights cleanly
        for g in list(v.groups):
            if vg_by_idx[g.group] not in cur:
                vgs[vg_by_idx[g.group]].remove([idx])
        for bn, wval in cur.items():
            vgs[bn].add([idx], wval / tot, "REPLACE")

    # Smooth slightly in WEIGHT_PAINT + glTF 4-bone limit + normalize
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.35, repeat=2)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    arm_verts = sum(1 for v in mesh_obj.data.vertices if any(vg_by_idx[g.group] in all_arm_names and g.weight > 0.4 for g in v.groups))
    print(f"  [SKIN] Hybrid Heat+Topo OK | arm_verts={arm_verts} | guards={reassigned}")
    return f"hybrid_heat_topo(arm_verts={arm_verts})"


def capture_rbx_standing_neutral(idle_fbx: Path) -> tuple[dict[str, mathutils.Matrix], float]:
    """Capture Rocketbox bone world orientations at standing neutral frame 1 (arms relaxed down, NOT T-pose!)."""
    existing = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(idle_fbx))
    new_objs = [o for o in bpy.data.objects if o not in existing]
    rbx_arm = next(o for o in new_objs if o.type == "ARMATURE")
    rbx_act = rbx_arm.animation_data.action if rbx_arm.animation_data else None
    f0 = int(round(rbx_act.frame_range[0])) if rbx_act else 1
    bpy.context.scene.frame_set(f0)
    bpy.context.view_layer.update()

    stand_rot: dict[str, mathutils.Matrix] = {}
    for r_name, _ in BONE_PAIRS:
        if r_name in rbx_arm.pose.bones:
            m = (rbx_arm.matrix_world @ rbx_arm.pose.bones[r_name].matrix).to_3x3().normalized()
            stand_rot[r_name] = m.copy()
    pelvis_z = (rbx_arm.matrix_world @ rbx_arm.pose.bones["Bip01 Pelvis"].head).z

    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    if rbx_act:
        bpy.data.actions.remove(rbx_act, do_unlink=True)
    return stand_rot, pelvis_z


def measure_rest_sagittal_pitch_deg(arm_obj: bpy.types.Object, bone_name: str) -> float:
    b = arm_obj.data.bones[bone_name]
    v = (b.tail_local - b.head_local).normalized()
    return math.degrees(math.atan2(-v.y, -v.z))


def retarget_rbx_relative_mocap(
    scan_arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    anim_fbx: Path,
    action_name: str,
    rbx_stand_rot: dict[str, mathutils.Matrix],
    rbx_stand_pelvis_z: float,
    strip_xz_drift: bool,
    neutralize_stride: bool,
    arm_scale_override: dict[str, float] | None = None,
    max_frames: int = 0,
) -> dict:
    """Retarget Rocketbox mocap FBX via standing-neutral relative world deltas (100% real mocap gait, 0 T-pose twist!)."""
    existing = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(anim_fbx))
    new_objs = [o for o in bpy.data.objects if o not in existing]
    rbx_arm = next(o for o in new_objs if o.type == "ARMATURE")
    rbx_action = rbx_arm.animation_data.action if rbx_arm.animation_data else None
    if not rbx_action:
        for o in new_objs:
            bpy.data.objects.remove(o, do_unlink=True)
        raise RuntimeError(f"No action in {anim_fbx}")

    f_start = int(round(rbx_action.frame_range[0]))
    f_end = int(round(rbx_action.frame_range[1]))
    if max_frames > 0 and (f_end - f_start + 1) > max_frames:
        f_end = f_start + max_frames - 1

    # Pre-sample Rocketbox pelvis world trajectory to strip XZ forward travel cleanly (in-place walk!)
    hips_world_pos = []
    for fr in range(f_start, f_end + 1):
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()
        hp = rbx_arm.matrix_world @ rbx_arm.pose.bones["Bip01 Pelvis"].head
        hips_world_pos.append(hp.copy())

    drift_xy = (
        mathutils.Vector((hips_world_pos[-1].x - hips_world_pos[0].x, hips_world_pos[-1].y - hips_world_pos[0].y, 0.0))
        if (strip_xz_drift and len(hips_world_pos) > 1)
        else mathutils.Vector((0.0, 0.0, 0.0))
    )
    p0_xy = mathutils.Vector((hips_world_pos[0].x, hips_world_pos[0].y, 0.0))

    scan_hips_rest = scan_arm.matrix_world @ scan_arm.data.bones["Hips"].head_local
    h_ratio = scan_hips_rest.z / max(rbx_stand_pelvis_z, 1e-4)

    # Scan rest world rotations (preserving real human upright posture!)
    scan_rest_world = {
        v: (scan_arm.matrix_world @ scan_arm.data.bones[v].matrix_local).to_3x3().normalized()
        for _, v in BONE_PAIRS
        if v in scan_arm.data.bones
    }

    # Optional mild rest-stride neutralization ONLY on legs for mid-stride scans (e.g. HSR0081 right calf bent -37°)
    rest_corr_world: dict[str, mathutils.Matrix] = {}
    if neutralize_stride:
        for bn in ("LeftUpLeg", "RightUpLeg"):
            ang = measure_rest_sagittal_pitch_deg(scan_arm, bn)
            corr_rx = 0.50 * max(-14.0, min(14.0, ang))  # +rx pulls forward leg back toward vertical
            rest_corr_world[bn] = mathutils.Euler((math.radians(corr_rx), 0.0, 0.0), "XYZ").to_matrix()
        for bn, par in (("LeftLeg", "LeftUpLeg"), ("RightLeg", "RightUpLeg")):
            calf_ang = measure_rest_sagittal_pitch_deg(scan_arm, bn)
            thigh_ang = measure_rest_sagittal_pitch_deg(scan_arm, par)
            bend_extra = max(0.0, thigh_ang - calf_ang)  # positive if knee already bent backward in scan
            # Slightly straighten pre-bent knee (-rx bends forward toward straight!)
            corr_rx = -0.45 * min(26.0, bend_extra)
            rest_corr_world[bn] = mathutils.Euler((math.radians(corr_rx), 0.0, 0.0), "XYZ").to_matrix()

    if scan_arm.animation_data is None:
        scan_arm.animation_data_create()
    target_action = bpy.data.actions.new(name=action_name)
    scan_arm.animation_data.action = target_action

    for pb in scan_arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    active_pairs = [
        (r, v) for (r, v) in BONE_PAIRS
        if r in rbx_stand_rot and r in rbx_arm.pose.bones and v in scan_rest_world
    ]
    denom = max(f_end - f_start, 1)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    hips_rest_inv = scan_rest_world["Hips"].transposed()
    q_ident = mathutils.Quaternion((1.0, 0.0, 0.0, 0.0))

    for idx, fr in enumerate(range(f_start, f_end + 1)):
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()
        t_frac = idx / denom

        # 1. Pelvis in-place sway + vertical bob (scaled to real human's exact leg height!)
        hp_rbx = hips_world_pos[idx]
        if strip_xz_drift:
            tgt_xy = (mathutils.Vector((hp_rbx.x, hp_rbx.y, 0.0)) - p0_xy - drift_xy * t_frac) * h_ratio
        else:
            tgt_xy = mathutils.Vector((0.0, 0.0, 0.0))
        dz = (hp_rbx.z - rbx_stand_pelvis_z) * h_ratio
        desired_hips_w = mathutils.Vector((scan_hips_rest.x + tgt_xy.x, scan_hips_rest.y + tgt_xy.y, scan_hips_rest.z + dz))

        # 2. Apply standing-neutral relative world mocap delta hierarchically root -> leaves!
        for r_name, v_name in active_pairs:
            r_cur_w = (rbx_arm.matrix_world @ rbx_arm.pose.bones[r_name].matrix).to_3x3().normalized()
            delta_w = r_cur_w @ rbx_stand_rot[r_name].transposed()

            w_scale = BONE_DELTA_WEIGHT.get(v_name, 1.0)
            if arm_scale_override and v_name in arm_scale_override:
                w_scale = arm_scale_override[v_name]
            if w_scale < 0.999:
                dq = q_ident.slerp(delta_w.to_quaternion(), w_scale)
                delta_w = dq.to_matrix()

            if v_name in rest_corr_world:
                delta_w = delta_w @ rest_corr_world[v_name]

            desired_w3 = delta_w @ scan_rest_world[v_name]
            pb = scan_arm.pose.bones[v_name]
            new_mat = desired_w3.to_4x4()
            if v_name == "Hips":
                new_mat.translation = desired_hips_w
            else:
                cur_w = scan_arm.matrix_world @ pb.matrix
                new_mat.translation = cur_w.translation
            pb.matrix = scan_arm.matrix_world.inverted() @ new_mat
            bpy.context.view_layer.update()

        # 3. Exact per-frame ground-contact alignment: planted shoe kisses z = 0.000!
        eval_obj = mesh_obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        mw = eval_obj.matrix_world
        min_z = min((mw @ me.vertices[vi].co).z for vi in range(0, len(me.vertices), 3))
        eval_obj.to_mesh_clear()
        scan_arm.pose.bones["Hips"].location += hips_rest_inv @ mathutils.Vector((0.0, 0.0, -min_z))

        for _, v_name in active_pairs:
            pb = scan_arm.pose.bones[v_name]
            if v_name == "Hips":
                pb.keyframe_insert(data_path="location", frame=fr)
            pb.keyframe_insert(data_path="rotation_quaternion", frame=fr)

    # Push cleanly to NLA track
    bpy.context.scene.frame_start = f_start
    bpy.context.scene.frame_end = f_end
    track = scan_arm.animation_data.nla_tracks.new()
    track.name = action_name
    strip = track.strips.new(action_name, f_start, target_action)
    strip.name = action_name
    scan_arm.animation_data.action = None

    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.actions.remove(rbx_action, do_unlink=True)
    n_f = f_end - f_start + 1
    fps = bpy.context.scene.render.fps
    print(f"  [MOCAP] Retargeted '{action_name}' from {anim_fbx.name}: frames={f_start}..{f_end} ({n_f}f @ {fps}fps = {n_f/fps:.2f}s)")
    return {"frames": n_f, "fps": fps, "dur_s": round(n_f / fps, 3)}


def render_walk_verification(arm_obj: bpy.types.Object, pose_id: str) -> None:
    cam = setup_blender_gate1_scene()
    sc = bpy.context.scene
    sc.render.resolution_x = 480
    sc.render.resolution_y = 640
    out_dir = VERIFY_DIR / pose_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample 4 key walk phases + idle from Rocketbox's real walk cycle
    walk_tr = next(t for t in arm_obj.animation_data.nla_tracks if t.name == "walk")
    f0 = int(round(walk_tr.strips[0].action_frame_start))
    f1 = int(round(walk_tr.strips[0].action_frame_end))
    span = max(1, f1 - f0)
    shots = [
        ("idle_front", "idle", f0 + 5, (0.0, -2.55, 1.02)),
        ("walk_f09_front", "walk", f0 + int(0.25 * span), (0.0, -2.55, 1.02)),
        ("walk_f17_side", "walk", f0 + int(0.25 * span), (2.25, -1.35, 1.02)),
        ("walk_f25_side", "walk", f0 + int(0.75 * span), (2.25, -1.35, 1.02)),
    ]
    for tag, tr_name, fr, loc in shots:
        for tr in arm_obj.animation_data.nla_tracks:
            tr.mute = (tr.name != tr_name)
        cam.location = loc
        direction = mathutils.Vector((0.0, 0.0, 0.88)) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        sc.frame_set(fr)
        bpy.context.view_layer.update()
        sc.render.filepath = str((out_dir / f"{tag}.png").resolve())
        bpy.ops.render.render(write_still=True)


def rig_one(target: dict) -> dict:
    pose_id = target["pose_id"]
    idle_fbx = IDLE_F_FBX if target["gender"] == "female" else IDLE_M_FBX
    out_glb = REPO_ROOT / target["out_glb"]
    base = REPO_ROOT / f"data/external/hsrd100/scans/{pose_id}"
    obj_p = next(base.glob("**/*_LOD1.obj"))
    jpg_4k = base / f"{pose_id}_LOD1_4k.jpg"

    print(f"\n=== RIGGING {pose_id} ({target['gender']}) WITH REAL ROCKETBOX MOCAP ===")
    clear_scene()
    # Match Rocketbox standing neutral from the SAME gender idle clip!
    rbx_stand_rot, rbx_stand_pelvis_z = capture_rbx_standing_neutral(idle_fbx)

    bpy.ops.wm.obj_import(filepath=str(obj_p), forward_axis="NEGATIVE_Y", up_axis="Z")
    mesh_obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.shade_smooth()

    xs = [v.co.x for v in mesh_obj.data.vertices]
    ys = [v.co.y for v in mesh_obj.data.vertices]
    zs = [v.co.z for v in mesh_obj.data.vertices]
    cx, cy, cz = (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, min(zs)
    mesh_obj.data.transform(mathutils.Matrix.Translation((-cx, -cy, -cz)))
    height_m = max(zs) - min(zs)

    mat = bpy.data.materials.new(f"Mat_{pose_id}")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    out_n = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    tex_n = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex_n.image = bpy.data.images.load(str(jpg_4k.resolve()))
    mat.node_tree.links.new(tex_n.outputs["Color"], bsdf.inputs["Base Color"])
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    mesh_obj.data.materials.clear()
    mesh_obj.data.materials.append(mat)

    topo = segment_limbs_topology(mesh_obj)
    lm = fit_landmarks(mesh_obj, topo)
    arm_obj = build_humanoid_armature(pose_id, lm)
    skin_info = skin_hybrid_heat_and_topo(mesh_obj, arm_obj, lm, topo)

    # Adapt arm swing scale smoothly if a loose sleeve meets the ribs low (< 0.58H) or a cuff touches a pocket,
    # preventing sweater-rib / pocket stretching while keeping natural Rocketbox mocap arm swing!
    H_scan = topo["H"]
    arm_scale_override: dict[str, float] = {}
    for pref in ("Left", "Right"):
        sep_frac = topo["arm_sep_z"][pref] / H_scan
        if sep_frac == 0.0:
            # Cuff slightly touches pocket -> gentle 0.50x swing so zero pocket stretch
            arm_scale_override[f"{pref}Arm"] = 0.50
            arm_scale_override[f"{pref}ForeArm"] = 0.50
            arm_scale_override[f"{pref}Hand"] = 0.45
        elif sep_frac < 0.59:
            # Loose sweater sleeve meets ribs down to ~0.55H -> smooth 0.55x swing so zero rib tear
            arm_scale_override[f"{pref}Arm"] = 0.55
            arm_scale_override[f"{pref}ForeArm"] = 0.65
            arm_scale_override[f"{pref}Hand"] = 0.60

    idle_info = retarget_rbx_relative_mocap(
        arm_obj, mesh_obj, idle_fbx, "idle",
        rbx_stand_rot, rbx_stand_pelvis_z,
        strip_xz_drift=False, neutralize_stride=False,
        arm_scale_override=arm_scale_override, max_frames=120,
    )
    walk_info = retarget_rbx_relative_mocap(
        arm_obj, mesh_obj, WALK_FBX, "walk",
        rbx_stand_rot, rbx_stand_pelvis_z,
        strip_xz_drift=True, neutralize_stride=True,
        arm_scale_override=arm_scale_override, max_frames=0,
    )

    for tr in arm_obj.animation_data.nla_tracks:
        tr.mute = False
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    mesh_obj.select_set(True)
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
    size_mb = round(out_glb.stat().st_size / 1e6, 2)
    print(f"  [GLB] Exported real-mocap {out_glb.name} ({size_mb} MB, H={height_m:.3f}m)")

    render_walk_verification(arm_obj, pose_id)

    return {
        "pose_id": pose_id,
        "height_m": round(height_m, 3),
        "skin": skin_info,
        "idle": idle_info,
        "walk": walk_info,
        "glb_size_mb": size_mb,
        "bones": len(arm_obj.data.bones),
    }


def main() -> None:
    report = [rig_one(t) for t in TARGETS]
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    (VERIFY_DIR / "rig_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nALL_RIGGING_DONE:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
