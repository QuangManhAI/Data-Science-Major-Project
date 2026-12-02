"""Batch-normalize all selected VALID Asian avatars with Blender."""

import argparse
import subprocess
from pathlib import Path

BLENDER = r"D:\IT_tool\Blender5-3\blender.exe"
SCRIPT = r"src\experiments\valid_gate\normalize_valid_avatar.py"

# (name, target_height, idle_fbx, sit_fbx, loop_fbx)
AVATARS = [
    (
        "Asian_M_1_Casual",
        1.72,
        "sim_vision/godot/assets/models/human_m06/anims/m_idle_neutral_01.fbx",
        "sim_vision/godot/assets/models/human_m06/anims/m_sit_chair_idle_waiting_01.fbx",
        "",
    ),
    (
        "Asian_M_2_Casual",
        1.72,
        "sim_vision/godot/assets/models/human_m06/anims/m_idle_neutral_01.fbx",
        "sim_vision/godot/assets/models/human_m06/anims/m_sit_chair_idle_cough.fbx",
        "",
    ),
    (
        "Asian_M_2_Medi",
        1.72,
        "sim_vision/godot/assets/models/human_m06/anims/m_idle_neutral_01.fbx",
        "sim_vision/godot/assets/models/human_m06/anims/m_sit_chair_idle_waiting_01.fbx",
        "",
    ),
    (
        "Asian_F_1_Medi",
        1.65,
        "sim_vision/godot/assets/models/human_m06/anims/f_idle_neutral_01.fbx",
        "sim_vision/godot/assets/models/human_m06/anims/f_sit_chair_idle_waiting_01.fbx",
        "sim_vision/godot/assets/models/human_m06/anims/f_documents_check.fbx",
    ),
    (
        "Asian_F_3_Casual",
        1.65,
        "sim_vision/godot/assets/models/human_m06/anims/f_idle_neutral_01.fbx",
        "sim_vision/godot/assets/models/human_m06/anims/f_sit_chair_idle_waiting_01.fbx",
        "",
    ),
]
WALK_FBX = "sim_vision/godot/assets/models/human_m06/anims/m_walk_neutral.fbx"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--skip", nargs="*", default=[])
    args = p.parse_args()

    for name, height, idle_fbx, sit_fbx, loop_fbx in AVATARS:
        if args.only and name not in args.only:
            continue
        if name in args.skip:
            print(f"SKIP {name}")
            continue
        in_fbx = Path(f"data/external/valid/Avatars/Asian/{name}.fbx")
        out_glb = Path(f"sim_vision/godot/assets/models/valid/{name}/{name}.glb")
        blend = Path(f"experiments/results/valid_gate_v1/blend/{name}.blend")
        r_idle = Path(f"experiments/results/valid_gate_v1/gate1_renders/blender_{name}_idle.png")
        r_walk = Path(f"experiments/results/valid_gate_v1/gate1_renders/blender_{name}_walk.png")
        r_sit = Path(f"experiments/results/valid_gate_v1/gate1_renders/blender_{name}_sit.png")
        meta = Path(f"experiments/results/valid_gate_v1/meta_{name}.json")
        cmd = [
            BLENDER,
            "-b",
            "--python",
            SCRIPT,
            "--",
            "--input",
            str(in_fbx),
            "--output-glb",
            str(out_glb),
            "--save-blend",
            str(blend),
            "--idle-fbx",
            idle_fbx,
            "--walk-fbx",
            WALK_FBX,
            "--max-extra-frames",
            "180",
            "--target-height",
            str(height),
            "--render-out",
            str(r_idle),
            "--render-walk-out",
            str(r_walk),
            "--render-sit-out",
            str(r_sit),
            "--meta-out",
            str(meta),
        ]
        if sit_fbx:
            cmd.extend(["--sit-fbx", sit_fbx])
        if loop_fbx:
            cmd.extend(["--loop-fbx", loop_fbx])
        print(f"Running Blender normalization for {name} ...")
        res = subprocess.run(cmd, check=True)
        print(f"Done {name} (exit={res.returncode})")


if __name__ == "__main__":
    main()
