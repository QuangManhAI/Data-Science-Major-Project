"""Batch-convert all 14 selected HSRD-100 LOD1 real-human scans into normalized Godot-ready GLBs (4K JPEG PBR)."""
from __future__ import annotations

import json
from pathlib import Path

import bpy
import mathutils

MANIFEST = Path("experiments/results/real_npc_bench/selected_14_candidates.json")
OUT_GLB_DIR = Path("sim_vision/godot/assets/models/hsrd100_bench")
META_OUT = Path("experiments/results/real_npc_bench/glb_meta.json")


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def main() -> None:
    candidates = json.loads(MANIFEST.read_text(encoding="utf-8"))
    results = []
    for item in candidates:
        pose_id = item["pose_id"]
        clear_scene()
        base = Path(f"data/external/hsrd100/scans/{pose_id}")
        obj_p = next(base.glob("**/*_LOD1.obj"))
        jpg_4k = base / f"{pose_id}_LOD1_4k.jpg"
        if not jpg_4k.exists():
            tex_candidates = sorted(base.glob("**/*_LOD1*diffuse*"))
            jpg_4k = tex_candidates[0]

        bpy.ops.wm.obj_import(filepath=str(obj_p), forward_axis="NEGATIVE_Y", up_axis="Z")
        mesh_obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
        bpy.context.view_layer.objects.active = mesh_obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.shade_smooth()

        xs = [v.co.x for v in mesh_obj.data.vertices]
        ys = [v.co.y for v in mesh_obj.data.vertices]
        zs = [v.co.z for v in mesh_obj.data.vertices]
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        cz = min(zs)
        mesh_obj.data.transform(mathutils.Matrix.Translation((-cx, -cy, -cz)))

        height_m = max(zs) - min(zs)
        width_m = max(xs) - min(xs)
        depth_m = max(ys) - min(ys)
        n_verts = len(mesh_obj.data.vertices)
        n_tris = sum(max(1, len(p.vertices) - 2) for p in mesh_obj.data.polygons)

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
        img = bpy.data.images.load(str(jpg_4k.resolve()))
        tex_n.image = img
        mat.node_tree.links.new(tex_n.outputs["Color"], bsdf.inputs["Base Color"])
        mat.node_tree.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
        mesh_obj.data.materials.clear()
        mesh_obj.data.materials.append(mat)

        glb_out = OUT_GLB_DIR / pose_id / f"{pose_id}.glb"
        glb_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        mesh_obj.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_out.resolve()),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_image_format="AUTO",
            export_jpeg_quality=92,
        )
        size_mb = round(glb_out.stat().st_size / 1e6, 2)
        rec = {
            "pose_id": pose_id,
            "person_id": item["person_id"],
            "glb_path": str(glb_out),
            "glb_res": f"res://assets/models/hsrd100_bench/{pose_id}/{pose_id}.glb",
            "glb_size_mb": size_mb,
            "n_verts": n_verts,
            "n_tris": n_tris,
            "norm_height_m": round(height_m, 3),
            "norm_width_m": round(width_m, 3),
            "norm_depth_m": round(depth_m, 3),
            "z_min_after": 0.0,
        }
        results.append(rec)
        print(f"GLB OK {pose_id}: H={height_m:.3f}m verts={n_verts} tris={n_tris} size={size_mb}MB")

    META_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved GLB metadata ({len(results)} models) -> {META_OUT}")


if __name__ == "__main__":
    main()
