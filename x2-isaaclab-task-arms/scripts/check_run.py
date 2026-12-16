"""Check an X2 flat-training run before starting the stair curriculum.

No Isaac Sim needed. Run in env_isaaclab, e.g.:
  python scripts\\check_run.py C:\\IsaacLab\\logs\\rsl_rl\\x2_flat
  python scripts\\check_run.py C:\\IsaacLab\\logs\\rsl_rl\\x2_flat\\2026-12-11_10-50-00

If given the x2_flat root, the newest run folder containing model_*.pt
is used. Reports the checkpoints found and, from the TensorBoard event
file, the mean episode length / reward trend.

Episode cap in this task: 20 s at 50 Hz = 1000 steps. Early flat
training was ~60 steps (falling on base height). As a rough gate:
  >= 500 steps : flat policy is staying up; stairs resume is sensible
  200-500      : borderline; more flat iterations may pay off first
  < 200        : not ready; do not spend stair iterations yet
This is a heuristic from the training curve, not a proof of walking.
"""
import argparse
import glob
import os
import re
import sys


def checkpoint_number(path):
    m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
    return int(m.group(1)) if m else -1


def find_run(path):
    """Accept a run folder or the x2_flat root; return the run folder."""
    if glob.glob(os.path.join(path, "model_*.pt")):
        return path
    runs = [d for d in glob.glob(os.path.join(path, "*"))
            if os.path.isdir(d) and glob.glob(os.path.join(d, "model_*.pt"))]
    if not runs:
        sys.exit(f"No model_*.pt found in {path} or its subfolders.")
    return max(runs, key=os.path.getmtime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?",
                    default=r"C:\IsaacLab\logs\rsl_rl\x2_flat",
                    help="Run folder, or the x2_flat root (newest run).")
    args = ap.parse_args()

    run = find_run(args.path)
    ckpts = sorted(glob.glob(os.path.join(run, "model_*.pt")),
                   key=checkpoint_number)
    print(f"Run folder : {run}")
    print(f"Checkpoints: {len(ckpts)} "
          f"(first {os.path.basename(ckpts[0])}, "
          f"latest {os.path.basename(ckpts[-1])})")
    print(f"Use latest : {ckpts[-1]}")

    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator)
    except ImportError:
        print("\ntensorboard not importable here; paste the last ~30 lines "
              "of the training output instead (Mean episode length / "
              "Mean reward / Episode_Termination/base_height).")
        return

    acc = EventAccumulator(run)
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    wanted = [t for t in tags if any(k in t for k in
              ("episode_length", "mean_reward", "base_height", "time_out"))]
    if not wanted:
        print(f"\nNo episode-length/reward scalars found. Tags: {tags}")
        return

    last_len = None
    for tag in sorted(wanted):
        events = acc.Scalars(tag)
        if not events:
            continue
        first, last = events[0], events[-1]
        print(f"{tag}: step {first.step} = {first.value:.3f}  ->  "
              f"step {last.step} = {last.value:.3f}")
        if "episode_length" in tag:
            last_len = last.value

    if last_len is not None:
        print()
        if last_len >= 500:
            print(f"Gate: mean episode length {last_len:.0f}/1000 - flat "
                  "policy is staying up. Resuming into stairs from the "
                  "latest checkpoint is sensible.")
        elif last_len >= 200:
            print(f"Gate: mean episode length {last_len:.0f}/1000 - "
                  "borderline. Consider more flat iterations before "
                  "stairs, or resume stairs and watch terrain level.")
        else:
            print(f"Gate: mean episode length {last_len:.0f}/1000 - not "
                  "ready yet. Train flat longer / tune before spending "
                  "stair iterations; paste this output for help.")


if __name__ == "__main__":
    main()
