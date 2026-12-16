"""Record an MP4 of the trained X2 policy on stairs (+ eval summary).

check_run.py only shows episode length / reward / terrain level, which
does not prove ascent. This script loads a checkpoint, runs it on
inverted-pyramid stairs at ONE fixed riser height (no curriculum, no
pushes, fixed forward command, no reset randomization), and reports
height actually gained, distance from spawn, and survival.

Run AFTER training finishes (it needs the GPU), from C:\\IsaacLab in
env_isaaclab, with this file copied into x2-isaaclab-task\\scripts\\:

  set PYTHONPATH=C:\\Users\\rain.li\\StudioProjects\\Agibot\\X2-Climbing\\x2-isaaclab-task
  cd C:\\IsaacLab
  isaaclab.bat -p "C:\\Users\\rain.li\\StudioProjects\\Agibot\\X2-Climbing\\x2-isaaclab-task\\scripts\\eval_stairs.py" --checkpoint C:\\IsaacLab\\logs\\rsl_rl\\x2_stairs\\<run-folder> --riser 0.10 --headless

Then repeat with --riser 0.13 and --riser 0.16. Paste the summary
block back. Simulation only; never run an unevaluated policy on the
real robot.

Note: pass the exact run folder (or a model_*.pt file), not the
x2_stairs root -- the root also contains the invalid v6 run
(model_3498.pt, episode length 1), and a highest-number search over
the root could pick that instead of the new run.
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
parser.add_argument("--riser", type=float, default=0.10,
                    help="Fixed step height in metres (0.10/0.13/0.16).")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--video_dir", type=str, default=None, help="Output folder (default: ./videos under cwd).")
parser.add_argument("--steps", type=int, default=1000,
                    help="Control steps at 50 Hz (1000 = 20 s episode).")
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
                     "run folder or a checkpoint file, not the "
                     "x2_stairs root.")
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

args.enable_cameras = True  # required for off-screen video rendering
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from x2_stair.agents import make_runner_cfg  # noqa: E402
from x2_stair.env_cfg import X2StairsEnvCfg  # noqa: E402


def main():
    env_cfg = X2StairsEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device if hasattr(args, "device") else "cuda:0"

    # Fixed riser height on every row; no curriculum movement.
    stairs = env_cfg.scene.terrain.terrain_generator.sub_terrains[
        "pyramid_stairs_inv"]
    stairs.step_height_range = (args.riser, args.riser)
    env_cfg.scene.terrain.max_init_terrain_level = 0
    env_cfg.curriculum.terrain_levels = None

    # One fixed forward command for the whole episode.
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (args.command, args.command)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (10000.0, 10000.0)

    # No pushes, no reset randomization: same start every env.
    env_cfg.events.push_robot.interval_range_s = (10000.0, 10000.0)
    env_cfg.events.reset_base.params["pose_range"] = {
        "x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.events.reset_base.params["velocity_range"] = {
        k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

    # Camera follows env 0 robot root (ViewerCfg asset_root tracking).
    env_cfg.viewer.resolution = (1280, 720)
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (2.5, -2.5, 1.5)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.5)

    video_dir = args.video_dir or os.path.join(os.getcwd(), "videos")
    os.makedirs(video_dir, exist_ok=True)
    try:
        base_env = ManagerBasedRLEnv(cfg=env_cfg, render_mode="rgb_array")
    except TypeError:
        base_env = ManagerBasedRLEnv(cfg=env_cfg)
        base_env.render_mode = "rgb_array"
    video_kwargs = {
        "video_folder": video_dir,
        "step_trigger": lambda step: step == 0,
        "video_length": args.steps,
        "disable_logger": True,
        "name_prefix": f"x2-stairs-riser-{args.riser:.2f}",
    }
    try:
        env = gym.wrappers.RecordVideo(base_env, **video_kwargs)
    except TypeError:
        video_kwargs["video_dir"] = video_kwargs.pop("video_folder")
        env = gym.wrappers.RecordVideo(base_env, **video_kwargs)
    env = RslRlVecEnvWrapper(env)
    agent_cfg = make_runner_cfg("x2_stairs_eval", 0)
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
    start_z = robot.data.root_pos_w[:, 2].clone()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    ep_len = torch.full((n,), args.steps, dtype=torch.long, device=device)
    max_gain = torch.zeros(n, device=device)
    max_dist = torch.zeros(n, device=device)

    with torch.no_grad():
        for step in range(args.steps):
            # Record before stepping: done envs auto-reset inside
            # step(), so post-step positions are the new spawn.
            pos = robot.data.root_pos_w
            gain = pos[:, 2] - start_z
            dist = torch.linalg.norm(pos[:, :2] - origins[:, :2], dim=1)
            max_gain = torch.where(alive, torch.maximum(max_gain, gain),
                                   max_gain)
            max_dist = torch.where(alive, torch.maximum(max_dist, dist),
                                   max_dist)
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            newly_done = alive & dones.bool()
            ep_len = torch.where(
                newly_done,
                torch.full_like(ep_len, step + 1), ep_len)
            alive = alive & ~dones.bool()
            if not bool(alive.any()):
                break

    def frac(mask):
        return f"{float(mask.float().mean()):.2f}"

    lines=[]
    lines.append("=" * 60)
    lines.append(f"EVAL SUMMARY  riser={args.riser:.2f} m  tread=0.25 m  "
          f"command={args.command} m/s  envs={n}  steps={args.steps}")
    lines.append(f"checkpoint            : {ckpt_path}")
    lines.append(f"survived full episode : {frac(ep_len >= args.steps)}")
    lines.append(f"mean episode length   : {float(ep_len.float().mean()):.0f}"
          f"/{args.steps}")
    lines.append(f"max height gained (m) : mean {float(max_gain.mean()):.3f}  "
          f"median {float(max_gain.median()):.3f}  "
          f"max {float(max_gain.max()):.3f}")
    lines.append(f"gained >= 1 riser     : {frac(max_gain >= args.riser)}")
    lines.append(f"gained >= 3 risers    : {frac(max_gain >= 3 * args.riser)}")
    lines.append(f"gained >= 6 risers    : {frac(max_gain >= 6 * args.riser)}")
    lines.append(f"max distance (m)      : mean {float(max_dist.mean()):.2f}  "
          f"max {float(max_dist.max()):.2f}")
    lines.append("=" * 60)
    lines.append("Paste this block back. Repeat with --riser 0.13 / 0.16.")
    summary = "\n".join(lines)
    print(summary, flush=True)
    out = os.path.join(os.getcwd(), f"eval-summary-riser-{args.riser:.2f}.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(f"[INFO] Summary written to {out}", flush=True)
    env.close()
    mp4s = sorted(glob.glob(os.path.join(video_dir, "*.mp4")),
                  key=os.path.getmtime)
    if mp4s:
        print(f"[INFO] Video written to {mp4s[-1]}", flush=True)
    else:
        print(f"[WARN] No mp4 found in {video_dir}; check ffmpeg/moviepy "
              "installation and --enable_cameras.", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
