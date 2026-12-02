"""Inspect VALID and Rocketbox FBX structure inside Blender (read-only).

Run:
    blender -b --python src/experiments/valid_gate/inspect_fbx.py -- <fbx1> [<fbx2> ...]
"""

import json
import sys
from pathlib import Path

import bpy
import mathutils


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def inspect_one(fbx_path: Path) -> dict:
    clear_scene()
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    sc = bpy.context.scene
    meshes = [o for o in sc.objects if o.type == "MESH"]
    arms = [o for o in sc.objects if o.type == "ARMATURE"]

    world_pts = [
        m.matrix_world @ mathutils.Vector(c)
        for m in meshes
        for c in m.bound_box
    ]
    xs = [p.x for p in world_pts]
    ys = [p.y for p in world_pts]
    zs = [p.z for p in world_pts]

    print("=" * 72)
    print(f"FILE: {fbx_path}")
    print(
        f"height: {max(zs) - min(zs):.4f} (z=[{min(zs):.4f}, {max(zs):.4f}]) "
        f"| bbox X=[{min(xs):.4f}, {max(xs):.4f}] Y=[{min(ys):.4f}, {max(ys):.4f}] "
        f"| unit scale: {sc.unit_settings.scale_length}"
    )

    arm_info = []
    for a in arms:
        bones = [b.name for b in a.data.bones]
        print(
            "armature",
            a.name,
            "loc",
            tuple(round(v, 5) for v in a.location),
            "scale",
            tuple(round(v, 5) for v in a.scale),
            "rot_euler",
            tuple(round(v, 5) for v in a.rotation_euler),
            "bones",
            len(bones),
        )
        print("  sample bones:", bones[:15])
        bip_matches = [b for b in bones if "head" in b.lower() or "eye" in b.lower() or "bip" in b.lower() or "hips" in b.lower()]
        print("  key bones:", bip_matches[:20])
        arm_info.append({
            "name": a.name,
            "loc": [float(v) for v in a.location],
            "scale": [float(v) for v in a.scale],
            "rot_euler": [float(v) for v in a.rotation_euler],
            "bone_count": len(bones),
            "bones": bones,
        })

    mesh_info = []
    for m in meshes:
        mats = [s.material.name for s in m.material_slots if s.material]
        mat_details = []
        for s in m.material_slots:
            if not s.material:
                continue
            mat = s.material
            imgs = []
            if mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image:
                        imgs.append({
                            "name": node.image.name,
                            "size": list(node.image.size),
                            "packed": node.image.packed_file is not None,
                            "filepath": node.image.filepath,
                        })
            mat_details.append({
                "name": mat.name,
                "blend_method": getattr(mat, "blend_method", None),
                "surface_render_method": getattr(mat, "surface_render_method", None),
                "images": imgs,
            })
        print(
            f"  mesh {m.name}: verts={len(m.data.vertices)} "
            f"loc={tuple(round(v, 4) for v in m.location)} "
            f"scale={tuple(round(v, 4) for v in m.scale)} "
            f"rot={tuple(round(v, 4) for v in m.rotation_euler)} "
            f"mats={mats}"
        )
        for md in mat_details:
            if md["images"]:
                print(f"    mat {md['name']} ({md['surface_render_method']}): {[(i['name'], i['size'], i['packed']) for i in md['images']]}")
        mesh_info.append({
            "name": m.name,
            "verts": len(m.data.vertices),
            "loc": [float(v) for v in m.location],
            "scale": [float(v) for v in m.scale],
            "rot_euler": [float(v) for v in m.rotation_euler],
            "materials": mat_details,
        })

    # Find facing direction from Eye / Head bone positions if available
    facing = {}
    for a in arms:
        for bname in ("Head", "head", "Bip01 Head", "LeftEye", "RightEye", "Bip01 LEye", "Bip01 REye", "LeftToeBase", "RightToeBase", "Bip01 L Toe0", "Bip01 R Toe0"):
            b = a.data.bones.get(bname)
            if b:
                h_world = a.matrix_world @ b.head_local
                t_world = a.matrix_world @ b.tail_local
                facing[bname] = {
                    "head": [round(float(v), 4) for v in h_world],
                    "tail": [round(float(v), 4) for v in t_world],
                }
    if facing:
        print("  landmark bone world coords:", facing)

    return {
        "file": str(fbx_path),
        "height": float(max(zs) - min(zs)),
        "z_min": float(min(zs)),
        "z_max": float(max(zs)),
        "x_range": [float(min(xs)), float(max(xs))],
        "y_range": [float(min(ys)), float(max(ys))],
        "unit_scale": float(sc.unit_settings.scale_length),
        "armatures": arm_info,
        "meshes": mesh_info,
        "landmarks": facing,
    }


def main() -> None:
    argv = sys.argv
    files = argv[argv.index("--") + 1:] if "--" in argv else []
    results = []
    for f in files:
        results.append(inspect_one(Path(f)))
    out_json = Path("experiments/results/valid_gate_v1/step1_fbx_inspect.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved inspection JSON -> {out_json}")


if __name__ == "__main__":
    main()
