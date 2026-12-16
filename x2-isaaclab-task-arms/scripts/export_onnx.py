"""Export an X2 RSL-RL checkpoint (model_*.pt) actor to ONNX.

No Isaac Sim needed. Run in env_isaaclab:
  python scripts\\export_onnx.py --checkpoint C:\\IsaacLab\\logs\\rsl_rl\\x2_flat\\<run>\\model_1500.pt --output policy_flat.onnx
  python scripts\\export_onnx.py --checkpoint C:\\IsaacLab\\logs\\rsl_rl\\x2_flat\\<run> --output policy_flat.onnx
(a folder picks its highest-numbered model_*.pt)

Also writes <output>.json with the exact deployment interface and, if
onnxruntime is importable, verifies ONNX vs PyTorch output parity.

Interface (ARMS version): input obs (1,256) [69 proprio + 187 height scan] -> action (1,19).
Obs order: base_lin_vel(3), base_ang_vel(3), projected_gravity(3),
velocity_commands(3), joint_pos_rel(19), joint_vel_rel(19),
last_action(19), height_scan(187: 17x11 grid, 1.6x1.0 m,
0.1 m res, yaw-aligned to pelvis, value = sensor_z - hit_z - 0.5,
clipped (-1,1)). v7 checkpoints (57-dim) CANNOT be exported with this
script or resumed in v8; retrain flat first. joint_pos_rel = joint_pos - default_joint_pos.
Action: joint target = default_joint_pos + 0.25 * action, at 50 Hz.
No observation normalization was used in training.
"""
import argparse
import glob
import json
import os
import re

import torch
import torch.nn as nn

# Isaac Lab articulation order (preserve_order=False in env_cfg.py):
# verified on Li's PC 2026-12-15 via env.scene['robot'].joint_names.
# This is the order of joint_pos_rel / joint_vel_rel / last_action in
# the observation and of the 15-dim action. Do NOT reorder to
# left-leg/right-leg/waist grouping: external consumers (MuJoCo replay,
# deployment) must map by these names in this order.
JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
]
DEFAULT_POS = [-0.10, -0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
               0.20, 0.20, 0.20, 0.20, -0.10, -0.10, 0.0, 0.0, 0.0, 0.0]
# Training PD gains (starting guesses, NOT official AimDK values),
# in the same JOINTS order above.
STIFFNESS = [200, 200, 150, 200, 200, 100, 200, 200, 100,
             200, 200, 60, 60, 100, 100, 60, 60, 80, 80]
DAMPING = [5, 5, 4, 5, 5, 3, 5, 5, 3,
           5, 5, 2, 2, 3, 3, 2, 2, 2.5, 2.5]


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(256, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 19),
        )

    def forward(self, obs):
        return self.net(obs)


def resolve_checkpoint(path):
    if os.path.isdir(path):
        ckpts = glob.glob(os.path.join(path, "**", "model_*.pt"), recursive=True)
        if not ckpts:
            raise SystemExit(f"No model_*.pt in folder {path}")
        def num(p):
            m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
            return int(m.group(1)) if m else -1
        path = max(ckpts, key=num)
        print(f"Folder given; using latest checkpoint {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True,
                    help="model_*.pt file, or run folder (latest wins).")
    ap.add_argument("--output", default="policy.onnx")
    args = ap.parse_args()
    ckpt_path = resolve_checkpoint(args.checkpoint)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    print("Checkpoint keys sample:", list(state.keys())[:10])

    actor_state = {}
    for k, v in state.items():
        for prefix in ("actor.", "policy.actor.", "model.actor."):
            if k.startswith(prefix):
                actor_state[k[len(prefix):]] = v
                break
    if not actor_state:
        raise SystemExit("No actor.* weights found; paste the key list above.")

    model = Actor()
    missing, unexpected = model.net.load_state_dict(actor_state, strict=False)
    print("Missing:", missing)
    print("Unexpected (ignored, e.g. exploration std):", unexpected)
    if missing:
        raise SystemExit("Actor weights incomplete; not exporting.")
    model.eval()

    dummy = torch.zeros(1, 256)
    with torch.no_grad():
        print("Test output shape:", model(dummy).shape)
    torch.onnx.export(
        model, dummy, args.output,
        input_names=["obs"], output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported {args.output}")

    interface = {
        "checkpoint": os.path.abspath(ckpt_path),
        "obs_dim": 256,
        "obs_slices": {
            "base_lin_vel": [0, 3], "base_ang_vel": [3, 6],
            "projected_gravity": [6, 9], "velocity_commands": [9, 12],
            "joint_pos_rel": [12, 31], "joint_vel_rel": [31, 50],
            "last_action": [50, 69], "height_scan": [69, 256],
        },
        "joint_pos_rel_definition": "joint_pos - default_joint_pos",
        "obs_normalization": None,
        "height_scan": {"grid": [17, 11], "size_m": [1.6, 1.0],
                        "resolution_m": 0.1, "alignment": "yaw (pelvis)",
                        "value": "sensor_z - hit_z - 0.5", "clip": [-1.0, 1.0],
                        "noise_training": "v11 walk uniform +-0.05; stand +-0.02; v8-v10 +-0.1"},
        "action_dim": 19,
        "joints_in_order": JOINTS,
        "default_joint_pos": DEFAULT_POS,
        "action_formula": "joint_target = default_joint_pos + 0.25 * "
                          "clip(action, -1, 1) for v11 stand/walk policies",
        "action_clip": [-1.0, 1.0],
        "action_clip_note": "v11 Stage A/B training clipped raw actions "
                            "to [-1,1] in the RSL-RL wrapper; ONNX "
                            "output itself is unclipped, so replay/"
                            "deployment must clip before scaling.",
        "action_scale": 0.25,
        "control_hz": 50,
        "training_pd_stiffness": STIFFNESS,
        "training_pd_damping": DAMPING,
        "pd_note": "Training guesses, not official AimDK KP/KD; retune "
                   "before any real-robot use.",
        "arms_head": "Shoulder pitch/roll policy-controlled (arms "
                     "version); elbow/wrist/shoulder-yaw/head held "
                     "at default pose by PD.",
    }
    json_path = args.output + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(interface, f, indent=2)
    print(f"Wrote interface {json_path}")

    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not importable; parity check skipped.")
        return
    rng = np.random.default_rng(42)
    obs = rng.standard_normal((4, 256)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(obs)).numpy()
    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"obs": obs})[0]
    diff = float(np.abs(ref - out).max())
    print(f"Parity check: max |torch - onnx| = {diff:.3e} "
          f"({'OK' if diff < 1e-5 else 'MISMATCH - do not deploy'})")


if __name__ == "__main__":
    main()
