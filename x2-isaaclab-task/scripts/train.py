"""Train X2 flat / stairs with RSL-RL PPO (Isaac Lab 2.3.1).

Run from C:\\IsaacLab with the package folder on PYTHONPATH, e.g.
  $env:PYTHONPATH = "C:\\x2-isaaclab-task"
  isaaclab.bat -p C:\\x2-isaaclab-task\\scripts\\train.py --task flat --headless
"""

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=["flat", "stairs"], default="flat")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--max_iterations", type=int, default=1500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resume", type=str, default=None,
                    help="Path to a model_*.pt checkpoint to resume from.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

_usd = os.environ.get(
    "X2_USD_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "assets", "x2_ultra.usd"))
if not os.path.isfile(_usd):
    sys.exit(f"[ERROR] USD not found: {_usd}\n"
             "Run the URDF conversion step in README.md first.")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from x2_stair.agents import make_runner_cfg  # noqa: E402
from x2_stair.env_cfg import X2FlatEnvCfg, X2StairsEnvCfg  # noqa: E402


def main():
    env_cfg = X2FlatEnvCfg() if args.task == "flat" else X2StairsEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device if hasattr(args, "device") else "cuda:0"

    agent_cfg = make_runner_cfg(f"x2_{args.task}", args.max_iterations)

    log_root = os.path.join(os.getcwd(), "logs", "rsl_rl", f"x2_{args.task}")
    log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir,
                            device=env_cfg.sim.device)
    if args.resume:
        print(f"[INFO] Resuming from {args.resume}")
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.max_iterations,
                 init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
