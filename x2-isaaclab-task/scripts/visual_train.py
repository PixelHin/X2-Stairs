"""Visual (GUI) watch / training for the X2 v8 stair policy.

Copy this file into x2-isaaclab-task\\scripts\\ and run it with the
env_isaaclab python directly (NOT isaaclab.bat, which may pick the
base conda python). Do NOT pass --headless: this script forces the
GUI window on.

Model note: the visual uses assets/x2_ultra.usd, which was converted
from the official X2_URDF-v1.4.0 X2-Ultra_simple_collision.urdf.
It already IS the v1.4.0 model matching the X2 Ultra-N nameplate.
Do not re-convert.

Modes
-----
watch         Load a checkpoint and watch it in the GUI on fixed-riser
              inverted-pyramid stairs (16 envs default, camera follows
              env 0 robot). Runs --steps control steps (0 = until the
              window is closed).
train-visual  Continue PPO training in the GUI with few envs (64
              default) resuming a checkpoint, to watch learning live.
              Much slower per sample than headless 2048-env training;
              for watching only, not for long training.

Examples (cmd, env_isaaclab active, from C:\\IsaacLab):
  set PYTHONPATH=C:\\Users\\rain.li\\StudioProjects\\Agibot\\X2-Climbing\\x2-isaaclab-task
  cd C:\\IsaacLab
  C:\\Users\\rain.li\\AppData\\Local\\miniconda3\\envs\\env_isaaclab\\python.exe "C:\\Users\\rain.li\\StudioProjects\\Agibot\\X2-Climbing\\x2-isaaclab-task\\scripts\\visual_train.py" --mode watch --checkpoint C:\\IsaacLab\\logs\\rsl_rl\\x2_stairs\\<exact-v8-run-folder> --riser 0.10 --num_envs 16 --steps 0
  C:\\Users\\rain.li\\AppData\\Local\\miniconda3\\envs\\env_isaaclab\\python.exe "C:\\Users\\rain.li\\StudioProjects\\Agibot\\X2-Climbing\\x2-isaaclab-task\\scripts\\visual_train.py" --mode train-visual --checkpoint C:\\IsaacLab\\logs\\rsl_rl\\x2_stairs\\<exact-v8-run-folder> --num_envs 64 --max_iterations 50

Pass the exact run folder or model_*.pt file, never the x2_stairs
root (it also contains the invalid v6 run, model_3498.pt).
Simulation only; never run an unevaluated policy on the real robot.
"""

import argparse
import glob
import os
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["watch", "train-visual"],
                    default="watch")
parser.add_argument("--checkpoint", required=True,
                    help="model_*.pt file, or a single run folder "
                         "(highest-numbered checkpoint in it wins).")
parser.add_argument("--riser", type=float, default=0.10,
                    help="watch mode: fixed step height in metres "
                         "(0.10/0.13/0.16).")
parser.add_argument("--num_envs", type=int, default=None,
                    help="Default 16 (watch) / 64 (train-visual).")
parser.add_argument("--steps", type=int, default=0,
                    help="watch mode: control steps at 50 Hz; "
                         "0 = run until the GUI window is closed.")
parser.add_argument("--max_iterations", type=int, default=50,
                    help="train-visual mode: PPO iterations to run.")
parser.add_argument("--command", type=float, default=0.3,
                    help="watch mode: fixed forward velocity, m/s.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no_realtime", action="store_true",
                    help="watch mode: do not pace to real time "
                         "(run as fast as possible).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs is None:
    args.num_envs = 16 if args.mode == "watch" else 64
# Force GUI even if --headless was passed by habit.
args.headless = False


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
    sys.exit(f"[ERROR] USD not found: {_usd}\n"
             "assets/x2_ultra.usd is converted from official "
             "X2_URDF-v1.4.0; restore it, do not re-convert.")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from x2_stair.agents import make_runner_cfg  # noqa: E402
from x2_stair.env_cfg import X2StairsEnvCfg  # noqa: E402


def configure_viewer(env_cfg):
    # Camera follows env 0 robot root (ViewerCfg asset_root tracking,
    # per Isaac Lab docs: origin_type="asset_root" + asset_name).
    env_cfg.viewer.resolution = (1280, 720)
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (2.5, -2.5, 1.5)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.5)


def make_env(fixed_riser):
    env_cfg = X2StairsEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device if hasattr(args, "device") else "cuda:0"
    configure_viewer(env_cfg)
    if fixed_riser:
        # One fixed riser height, no curriculum, fixed command,
        # no pushes / reset randomization (same as eval_stairs.py).
        stairs = env_cfg.scene.terrain.terrain_generator.sub_terrains[
            "pyramid_stairs_inv"]
        stairs.step_height_range = (args.riser, args.riser)
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.curriculum.terrain_levels = None
        cmd = env_cfg.commands.base_velocity
        cmd.ranges.lin_vel_x = (args.command, args.command)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        cmd.rel_standing_envs = 0.0
        cmd.resampling_time_range = (10000.0, 10000.0)
        env_cfg.events.push_robot.interval_range_s = (10000.0, 10000.0)
        env_cfg.events.reset_base.params["pose_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        env_cfg.events.reset_base.params["velocity_range"] = {
            k: (0.0, 0.0)
            for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    env = ManagerBasedRLEnv(cfg=env_cfg)
    return env_cfg, RslRlVecEnvWrapper(env)


def watch():
    env_cfg, env = make_env(fixed_riser=True)
    agent_cfg = make_runner_cfg("x2_stairs_visual", 0)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None,
                            device=env_cfg.sim.device)
    print(f"[INFO] Loading {ckpt_path}")
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=env_cfg.sim.device)
    robot = env.unwrapped.scene["robot"]
    obs = env.get_observations()
    start_z = float(robot.data.root_pos_w[0, 2])
    max_gain = 0.0
    step = 0
    print("[INFO] GUI watch running. Close the Isaac Sim window "
          "or press Ctrl+C in the terminal to stop.")
    try:
        with torch.no_grad():
            while simulation_app.is_running():
                t0 = time.time()
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                gain = float(robot.data.root_pos_w[0, 2]) - start_z
                max_gain = max(max_gain, gain)
                step += 1
                if step % 250 == 0:
                    print(f"[INFO] step {step}  env0 height gain "
                          f"{gain:.3f} m  max {max_gain:.3f} m",
                          flush=True)
                if args.steps and step >= args.steps:
                    break
                if not args.no_realtime:
                    # Pace to 50 Hz control so motion is watchable.
                    dt = 0.02 - (time.time() - t0)
                    if dt > 0:
                        time.sleep(dt)
    except KeyboardInterrupt:
        print("[INFO] Stopped by Ctrl+C.")
    print(f"[INFO] Watch done: {step} steps, env0 max height "
          f"gained {max_gain:.3f} m at riser {args.riser:.2f} m.")
    env.close()


def train_visual():
    print("[WARN] train-visual is for watching learning live. With "
          f"{args.num_envs} envs + GUI rendering it collects far "
          "fewer samples/s than headless 2048-env training; do not "
          "use it for long training.")
    env_cfg, env = make_env(fixed_riser=False)
    agent_cfg = make_runner_cfg("x2_stairs_visual", args.max_iterations)
    log_root = os.path.join(os.getcwd(), "logs", "rsl_rl",
                            "x2_stairs_visual")
    log_dir = os.path.join(log_root,
                           datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir,
                            device=env_cfg.sim.device)
    print(f"[INFO] Resuming from {ckpt_path}")
    runner.load(ckpt_path)
    runner.learn(num_learning_iterations=args.max_iterations,
                 init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    if args.mode == "watch":
        watch()
    else:
        train_visual()
    simulation_app.close()
