"""Train X2 walk (v11 Stage B) / stand / flat / stairs with RSL-RL PPO.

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
parser.add_argument("--task", choices=["walk", "stand", "flat", "stairs"],
                    default="walk")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--max_iterations", type=int, default=1500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resume", type=str, default=None,
                    help="Path to a model_*.pt checkpoint to resume from. "
                         "Stage B: Stage A x2_stand model_250.pt exact path.")
parser.add_argument("--reset_noise_std", type=float, default=None,
                    help="After --resume, reset exploration std to this "
                         "value (default 0.3 walk / 0.4 stand; checkpoint "
                         "std would otherwise override init_noise_std).")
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
from x2_stair.env_cfg import (X2FlatEnvCfg, X2StairsEnvCfg,
                               X2StandEnvCfg, X2WalkEnvCfg)  # noqa: E402


def reset_exploration_std(runner, value):
    """Best-effort reset of the policy std parameter after resume.

    rsl_rl versions differ in attribute layout (alg.actor_critic
    vs alg.policy / alg.actor); search defensively and warn loudly
    if not found, because silently keeping checkpoint std defeats
    the Stage A low-noise design.
    """
    alg = getattr(runner, "alg", None)
    candidates = [getattr(alg, name, None) for name in
                  ("actor_critic", "policy", "actor")]
    candidates.append(getattr(runner, "policy", None))
    for module in candidates:
        std = getattr(module, "std", None)
        if std is not None and hasattr(std, "data"):
            with torch.no_grad():
                std.data.fill_(value)
            print(f"[INFO] Exploration std reset to {value}")
            return True
        log_std = getattr(module, "log_std", None)
        if log_std is not None and hasattr(log_std, "data"):
            import math
            with torch.no_grad():
                log_std.data.fill_(math.log(value))
            print(f"[INFO] Exploration log_std reset to log({value})")
            return True
    print("[WARNING] Could not find policy std parameter to reset; "
          "checkpoint exploration noise is still active. Paste this "
          "warning back before long training.")
    return False


def main():
    resume_norm = (args.resume or "").replace("\\", "/").lower()
    if args.task in ("stand", "walk") and "x2_stairs" in resume_norm:
        sys.exit("[ERROR] Stage A/B must not resume a stair checkpoint "
                 "(v10 lunging policy). Stage B resumes Stage A: "
                 "C:\\IsaacLab\\logs\\rsl_rl\\x2_stand\\"
                 "2026-12-15_09-51-57\\model_250.pt")
    if args.task == "walk" and args.resume and "arms" not in resume_norm:
        print("[WARNING] ARMS version (19 DoF/obs 256): resume ONLY a "
              "checkpoint expanded by scripts/surgery_expand_arms.py "
              "(filename should contain 'arms'); a raw 15-DoF "
              "checkpoint will fail shape checks.")
    env_cfg = {"walk": X2WalkEnvCfg, "stand": X2StandEnvCfg,
               "flat": X2FlatEnvCfg,
               "stairs": X2StairsEnvCfg}[args.task]()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device if hasattr(args, "device") else "cuda:0"

    agent_cfg = make_runner_cfg(f"x2_{args.task}_arms" if args.task == "walk" else f"x2_{args.task}", args.max_iterations,
                                stage=args.task)

    log_root = os.path.join(os.getcwd(), "logs", "rsl_rl", f"x2_{args.task}_arms" if args.task == "walk" else f"x2_{args.task}")
    log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")

    env = ManagerBasedRLEnv(cfg=env_cfg)
    try:
        env = RslRlVecEnvWrapper(
            env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    except TypeError:
        print("[WARNING] RslRlVecEnvWrapper has no clip_actions "
              "argument in this Isaac Lab version; actions unclipped.")
        env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir,
                            device=env_cfg.sim.device)
    if args.resume:
        print(f"[INFO] Resuming from {args.resume}")
        runner.load(args.resume, load_optimizer=False)
        reset_std = args.reset_noise_std
        if reset_std is None and args.task in ("stand", "walk"):
            reset_std = 0.25 if args.task == "walk" else 0.4  # v3: was 0.3
        if reset_std is not None:
            reset_exploration_std(runner, reset_std)
    runner.learn(num_learning_iterations=args.max_iterations,
                 init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
