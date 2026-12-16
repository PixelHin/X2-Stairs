"""Headless Stage B evaluation: can the policy WALK on flat ground?

Deterministic acceptance for v11 Stage B: fixed forward command
(--command 0.3 default; also run 0.5), no DR, no obs noise, no
pushes, no reset randomisation, 64 envs x 1000 steps (20 s).
Reports survival, episode length, forward distance, mean forward
velocity error, lateral drift, tilt and pelvis height, with a
PASS/FAIL line against the Stage B v2 gate: survival >= 0.90,
mean episode length >= 900/1000, forward distance mean >=
command*20*0.5 m (0.3 -> 3 m, 0.5 -> 5 m) and mean |vel error|
< 0.15 m/s. (v1 gate lacked distance and passed a policy that
stood still: 0.01 m in 20 s.) Isaac PASS is necessary, not
sufficient: export ONNX and pass MuJoCo flat walking >10 s at
command 0.3, --pd-scale 0.8 / 1.0 / 1.2 (fixed joint-order replay
with action clip [-1,1]) before Stage C.

Run AFTER training, from C:\\IsaacLab in env_isaaclab (cmd):
  set PYTHONPATH=C:\\Users\\rain.li\\StudioProjects\\Agibot\\X2-Climbing\\x2-isaaclab-task
  cd C:\\IsaacLab
  C:\\Users\\rain.li\\AppData\\Local\\miniconda3\\envs\\env_isaaclab\\python.exe "C:\\Users\\rain.li\\StudioProjects\\Agibot\\X2-Climbing\\x2-isaaclab-task\\scripts\\eval_walk.py" --checkpoint C:\\IsaacLab\\logs\\rsl_rl\\x2_walk\\<run>\\model_XXXX.pt --headless

Pass the exact checkpoint file (or one run folder), never a root
folder containing other runs.
"""

import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True,
                    help="model_*.pt file, or a single run folder "
                         "(highest-numbered checkpoint in it wins).")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=1000,
                    help="Control steps at 50 Hz (1000 = 20 s).")
parser.add_argument("--command", type=float, default=0.3,
                    help="Fixed forward velocity command, m/s.")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()


def resolve_checkpoint(path):
    if os.path.isdir(path):
        ckpts = glob.glob(os.path.join(path, "model_*.pt"))
        if not ckpts:
            sys.exit(f"No model_*.pt directly in {path}. Pass the exact "
                     "run folder or a checkpoint file.")
        def num(p):
            m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
            return int(m.group(1)) if m else -1
        path = max(ckpts, key=num)
        print(f"[INFO] Folder given; using latest checkpoint {path}")
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] Checkpoint not found: {path}")
    return path


ckpt_path = resolve_checkpoint(args.checkpoint)

_usd = os.environ.get(
    "X2_USD_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "assets", "x2_ultra.usd"))
if not os.path.isfile(_usd):
    sys.exit(f"[ERROR] USD not found: {_usd}")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from x2_stair.agents import make_runner_cfg  # noqa: E402
from x2_stair.env_cfg import X2WalkEnvCfg  # noqa: E402


def main():
    env_cfg = X2WalkEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device if hasattr(args, "device") else "cuda:0"

    # One fixed command for the whole episode.
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (args.command, args.command)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (10000.0, 10000.0)

    # Deterministic acceptance: no reset randomisation, no DR,
    # no observation noise (training-only effects off).
    env_cfg.events.reset_base.params["pose_range"] = {
        "x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.events.reset_base.params["velocity_range"] = {
        k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    for _name in ("physics_material", "base_mass", "actuator_gains",
                  "link_mass", "base_com", "joint_armature",
                  "joint_friction", "push_robot"):
        if hasattr(env_cfg.events, _name):
            setattr(env_cfg.events, _name, None)
    env_cfg.observations.policy.enable_corruption = False
    # Actuator delay is DR too: X2WalkEnvCfg sets DelayedPD delay
    # 0-2 physics steps, sampled per env at reset, so without this
    # the "deterministic, no DR" gate still draws a random delay
    # per env and the 0.3 / 0.5 runs are not comparable. Zero it
    # (MuJoCo replay has no command delay either; robustness to
    # delay is already trained, not re-tested here).
    for actuator in env_cfg.scene.robot.actuators.values():
        if hasattr(actuator, "max_delay"):
            actuator.min_delay = 0
            actuator.max_delay = 0

    env = ManagerBasedRLEnv(cfg=env_cfg)
    agent_cfg = make_runner_cfg("x2_walk_eval", 0, stage="walk")
    try:
        env = RslRlVecEnvWrapper(
            env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    except TypeError:
        print("[WARNING] RslRlVecEnvWrapper has no clip_actions "
              "argument; actions unclipped in eval.")
        env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None,
                            device=env_cfg.sim.device)
    print(f"[INFO] Loading {ckpt_path}")
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=env_cfg.sim.device)

    robot = env.unwrapped.scene["robot"]
    origins = env.unwrapped.scene.env_origins
    n = args.num_envs
    device = env_cfg.sim.device

    obs = env.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    ep_len = torch.full((n,), args.steps, dtype=torch.long, device=device)
    max_forward = torch.zeros(n, device=device)
    final_forward = torch.zeros(n, device=device)
    max_lateral = torch.zeros(n, device=device)
    vel_err_sum = torch.zeros(n, device=device)
    vel_err_count = torch.zeros(n, device=device)
    max_tilt_deg = torch.zeros(n, device=device)
    min_height = torch.full((n,), 10.0, device=device)
    last_height = torch.zeros(n, device=device)

    with torch.no_grad():
        for step in range(args.steps):
            # Record before stepping: done envs auto-reset inside
            # step(), so post-step positions are the new spawn.
            pos = robot.data.root_pos_w
            forward = pos[:, 0] - origins[:, 0]
            lateral = (pos[:, 1] - origins[:, 1]).abs()
            # World-x velocity error (heading stays near +x in eval;
            # a policy that turns away shows up as large error).
            vel_err = (robot.data.root_lin_vel_w[:, 0]
                       - args.command).abs()
            height = pos[:, 2] - origins[:, 2]
            grav_z = robot.data.projected_gravity_b[:, 2]
            tilt_deg = torch.rad2deg(
                torch.acos(torch.clamp(-grav_z, -1.0, 1.0)))
            max_forward = torch.where(
                alive, torch.maximum(max_forward, forward), max_forward)
            final_forward = torch.where(alive, forward, final_forward)
            max_lateral = torch.where(
                alive, torch.maximum(max_lateral, lateral), max_lateral)
            # Skip first 2 s (acceleration from standstill).
            if step >= 100:
                vel_err_sum = torch.where(
                    alive, vel_err_sum + vel_err, vel_err_sum)
                vel_err_count = torch.where(
                    alive, vel_err_count + 1.0, vel_err_count)
            max_tilt_deg = torch.where(
                alive, torch.maximum(max_tilt_deg, tilt_deg), max_tilt_deg)
            min_height = torch.where(alive, torch.minimum(min_height, height),
                                     min_height)
            last_height = torch.where(alive, height, last_height)
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            newly_done = alive & dones.bool()
            ep_len = torch.where(
                newly_done, torch.full_like(ep_len, step + 1), ep_len)
            alive = alive & ~dones.bool()
            if not bool(alive.any()):
                break

    survival = float((ep_len >= args.steps).float().mean())
    mean_ep_len = float(ep_len.float().mean())
    mean_vel_err = float((vel_err_sum
                          / vel_err_count.clamp(min=1.0)).mean())
    fwd_mean = float(max_forward.mean())
    dist_gate = args.command * (args.steps / 50.0) * 0.5
    passed = (survival >= 0.90 and mean_ep_len >= 900
              and fwd_mean >= dist_gate and mean_vel_err < 0.15)

    lines = []
    lines.append("=" * 60)
    lines.append(f"WALK EVAL  command={args.command} m/s  envs={n}  "
                 f"steps={args.steps} ({args.steps / 50:.0f} s)")
    lines.append(f"checkpoint            : {ckpt_path}")
    lines.append(f"survived full episode : {survival:.2f}  (gate >= 0.90)")
    lines.append(f"mean episode length   : {mean_ep_len:.0f}"
                 f"/{args.steps}  (gate >= 900)")
    lines.append(f"forward distance (m)  : mean {fwd_mean:.2f}  "
                 f"(gate >= {dist_gate:.1f})  "
                 f"median {float(max_forward.median()):.2f}  "
                 f"max {float(max_forward.max()):.2f}")
    lines.append(f"final forward (m)     : median "
                 f"{float(final_forward.median()):.2f}")
    lines.append(f"max lateral drift (m) : mean {float(max_lateral.mean()):.3f}  "
                 f"max {float(max_lateral.max()):.3f}")
    lines.append(f"mean |vel error| m/s  : {mean_vel_err:.3f}  "
                 f"(after 2 s; gate < 0.15)")
    lines.append(f"max tilt (deg)        : mean "
                 f"{float(max_tilt_deg.mean()):.1f}  "
                 f"max {float(max_tilt_deg.max()):.1f}")
    lines.append(f"pelvis height (m)     : last mean "
                 f"{float(last_height.mean()):.3f}  "
                 f"min-over-episode mean {float(min_height.mean()):.3f}")
    lines.append(f"STAGE B ISAAC GATE    : {'PASS' if passed else 'FAIL'}"
                 "  (still needs MuJoCo walking >10 s cmd 0.3, "
                 "pd 0.8/1.0/1.2)")
    lines.append("=" * 60)
    lines.append("Paste this block back.")
    summary = "\n".join(lines)
    print(summary, flush=True)
    out = os.path.join(os.getcwd(),
                       f"eval-summary-walk-{args.command:.2f}.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(f"[INFO] Summary written to {out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
