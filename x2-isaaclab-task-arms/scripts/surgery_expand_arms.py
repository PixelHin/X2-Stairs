"""Expand a 15-DoF X2 checkpoint to the 19-DoF arm-swing interface.

Weight surgery: old actor/critic weights are copied into the new
network at the correct indices; new arm input columns and arm
output rows start at ZERO, so at the default arm pose the expanded
policy behaves exactly like the old one (arms hold default) and
learns to swing from there. Legs/waist knowledge is preserved;
no retraining from scratch.

Old interface: obs 244 = header(12) + joint_pos(15) + joint_vel(15)
+ last_action(15) + height_scan(187); action 15.
New interface: obs 256 = header(12) + joint_pos(19) + joint_vel(19)
+ last_action(19) + height_scan(187); action 19.
Joint order is Isaac articulation order (preserve_order=False,
verified 2026-12-15). Shoulders insert at new indices 11,12
(shoulder_pitch L/R, after knees) and 15,16 (shoulder_roll L/R,
between ankle_pitch and ankle_roll).

Optimizer state is DROPPED (shapes changed; PPO restarts Adam).
Iteration count ('iter') is preserved if present. Exploration std
is expanded to 19 (arm entries 0.25; train.py resets std anyway).

Usage (env_isaaclab, no Isaac Sim needed):
  python scripts\\surgery_expand_arms.py --in logs\\rsl_rl\\x2_walk\\<run>\\model_XXXX.pt --out model_XXXX_arms.pt
  python scripts\\surgery_expand_arms.py --self-test
"""
import argparse
import copy
import os
import sys

import torch

OLD_JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
]
NEW_JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
]
# old joint index -> new joint index
OLD_TO_NEW_JOINT = [NEW_JOINTS.index(j) for j in OLD_JOINTS]
ARM_NEW_INDICES = [i for i, j in enumerate(NEW_JOINTS) if "shoulder" in j]
HEADER = 12          # base lin/ang vel, gravity, command
HEIGHT_SCAN = 187


def obs_column_map():
    """old obs column -> new obs column, for all 244 old columns."""
    m = list(range(HEADER))
    for block in range(3):  # joint_pos, joint_vel, last_action
        old_base = HEADER + block * 15
        new_base = HEADER + block * 19
        m += [new_base + OLD_TO_NEW_JOINT[j] for j in range(15)]
    m += list(range(HEADER + 3 * 19, HEADER + 3 * 19 + HEIGHT_SCAN))
    assert len(m) == 244 and len(set(m)) == 244
    return m


def expand_first_layer(w):
    """(hidden, 244) -> (hidden, 256), new columns zero."""
    assert w.shape[1] == 244, w.shape
    out = torch.zeros(w.shape[0], 256, dtype=w.dtype)
    out[:, obs_column_map()] = w
    return out


def expand_actor_last(w, b):
    """(15, hidden)/(15,) -> (19, hidden)/(19,), arm rows zero."""
    assert w.shape[0] == 15, w.shape
    out_w = torch.zeros(19, w.shape[1], dtype=w.dtype)
    out_b = torch.zeros(19, dtype=b.dtype)
    out_w[OLD_TO_NEW_JOINT] = w
    out_b[OLD_TO_NEW_JOINT] = b
    return out_w, out_b


def expand_std(std):
    out = torch.full((19,), 0.25, dtype=std.dtype)
    out[OLD_TO_NEW_JOINT] = std
    return out


def surgery(state):
    """Expand an RSL-RL model_state_dict in place-copy; return new."""
    new = {}
    done = []
    for k, v in state.items():
        if not torch.is_tensor(v):
            new[k] = v
            continue
        is_actor = ".actor." in k or k.startswith("actor.")
        is_critic = ".critic." in k or k.startswith("critic.")
        if (is_actor or is_critic) and v.ndim == 2 and v.shape[1] == 244:
            new[k] = expand_first_layer(v); done.append(k)
        elif is_actor and v.ndim == 2 and v.shape[0] == 15:
            # paired bias handled below; store weight now
            new[k] = expand_actor_last(v, torch.zeros(15, dtype=v.dtype))[0]
            done.append(k)
        elif is_actor and v.ndim == 1 and v.shape[0] == 15:
            new[k] = expand_actor_last(
                torch.zeros(15, 1, dtype=v.dtype), v)[1]
            done.append(k)
        elif k.split(".")[-1] in ("std", "log_std") and v.shape == (15,):
            if k.endswith("log_std"):
                import math
                out = torch.full((19,), math.log(0.25), dtype=v.dtype)
                out[OLD_TO_NEW_JOINT] = v
                new[k] = out
            else:
                new[k] = expand_std(v)
            done.append(k)
        else:
            new[k] = v
    return new, done


def self_test():
    torch.manual_seed(0)
    state = {
        "actor.0.weight": torch.randn(512, 244),
        "actor.0.bias": torch.randn(512),
        "actor.2.weight": torch.randn(256, 512),
        "actor.6.weight": torch.randn(15, 128),
        "actor.6.bias": torch.randn(15),
        "critic.0.weight": torch.randn(512, 244),
        "critic.6.weight": torch.randn(1, 128),
        "critic.6.bias": torch.randn(1),
        "std": torch.full((15,), 0.2),
    }
    new, done = surgery(copy.deepcopy(state))
    assert new["actor.0.weight"].shape == (512, 256)
    assert new["critic.0.weight"].shape == (512, 256)
    assert new["actor.6.weight"].shape == (19, 128)
    assert new["std"].shape == (19,)
    # Behaviour preservation: same hidden activations for an obs
    # whose arm entries are 0 (default pose, zero last arm action).
    obs_old = torch.randn(244)
    obs_new = torch.zeros(256)
    obs_new[obs_column_map()] = obs_old
    h_old = state["actor.0.weight"] @ obs_old + state["actor.0.bias"]
    h_new = new["actor.0.weight"] @ obs_new + new["actor.0.bias"]
    assert torch.allclose(h_old, h_new, atol=1e-6)
    act_old = state["actor.6.weight"] @ torch.randn(128) + state["actor.6.bias"]
    print("self-test PASS; expanded:", done)
    print("old->new joint map:", OLD_TO_NEW_JOINT)
    print("arm new indices:", ARM_NEW_INDICES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.inp or not args.out:
        sys.exit("Pass --in old.pt --out new_arms.pt (or --self-test)")
    if os.path.abspath(args.inp) == os.path.abspath(args.out):
        sys.exit("Refusing to overwrite the input checkpoint.")
    ckpt = torch.load(args.inp, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        sys.exit("Unexpected checkpoint format: no model_state_dict. "
                 f"Top-level keys: {list(ckpt)[:10] if isinstance(ckpt, dict) else type(ckpt)}")
    state = ckpt["model_state_dict"]
    print("Input keys sample:", list(state.keys())[:12])
    new_state, done = surgery(state)
    if not done:
        sys.exit("Nothing expanded - shapes do not match 244/15. "
                 "Paste the key/shape list back.")
    for k in done:
        print(f"  expanded {k}: {tuple(state[k].shape)} -> {tuple(new_state[k].shape)}")
    out = {k: v for k, v in ckpt.items()
           if k not in ("optimizer_state_dict", "model_state_dict")}
    out["model_state_dict"] = new_state
    if "iter" in ckpt:
        print(f"Preserved iter={ckpt['iter']}")
    print("Optimizer state dropped (shapes changed; Adam restarts).")
    torch.save(out, args.out)
    print(f"Wrote {args.out} (19 DoF / obs 256). Resume this file "
          "with the arms package --task walk.")


if __name__ == "__main__":
    main()
