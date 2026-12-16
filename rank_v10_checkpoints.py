"""Rank X2 v10 stair checkpoints from TensorBoard scalars (no Isaac Sim).

Usage (cmd, env_isaaclab active):
  python rank_v10_checkpoints.py
  python rank_v10_checkpoints.py C:\\IsaacLab\\logs\\rsl_rl\\x2_stairs\\<v10-run>

With no argument it uses the newest run folder under
C:\\IsaacLab\\logs\\rsl_rl\\x2_stairs that contains model_*.pt.
It refuses the known v8 resume run and the invalid v6 run.

For every saved checkpoint it averages each scalar over the logged
points within +/-50 steps of the checkpoint number, then ranks with a
transparent triage score (min-max normalised across checkpoints):
  height_gain 35% + episode_length 20% + undesired_contacts 25%
  + both_airborne 10% + single_support 10%
(higher is better for every term as logged: undesired_contacts and
both_airborne are negative penalties, so closer to 0 scores higher.)

The score only picks candidates for eval_stairs. It does NOT prove
climbing: acceptance still needs eval_stairs actual height gain at
0.10/0.13/0.16 m, MuJoCo flat survival > 5 s, and gait inspection.
Never deploy from this ranking alone.
"""
import argparse
import glob
import os
import re
import sys

DEFAULT_ROOT = r"C:\IsaacLab\logs\rsl_rl\x2_stairs"
REFUSED_RUNS = {
    "2026-12-14_15-09-28": "v8 run (resume source, not v10)",
    "2026-12-11_13-43-15": "invalid v6 run (episode length 1/1000)",
}
# metric -> (tag substrings to match, weight or None if display-only)
METRICS = {
    "height_gain": (("height_gain",), 0.35),
    "episode_length": (("episode_length",), 0.20),
    "undesired_contacts": (("undesired_contacts",), 0.25),
    "both_airborne": (("both_airborne",), 0.10),
    "single_support": (("single_support",), 0.10),
    "mean_reward": (("mean_reward",), None),
    "stair_progress": (("stair_progress",), None),
    "terrain_levels": (("terrain_levels", "terrain_level"), None),
}
EVAL_PY = (r"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab"
           r"\python.exe")
EVAL_SCRIPT = (r"C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing"
               r"\x2-isaaclab-task\scripts\eval_stairs.py")


def checkpoint_number(path):
    m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
    return int(m.group(1)) if m else -1


def find_run(path):
    if glob.glob(os.path.join(path, "model_*.pt")):
        return path
    runs = [d for d in glob.glob(os.path.join(path, "*"))
            if os.path.isdir(d) and glob.glob(os.path.join(d, "model_*.pt"))]
    if not runs:
        sys.exit(f"No model_*.pt found in {path} or its subfolders.")
    return max(runs, key=os.path.getmtime)


def window_mean(events, centre, half=50):
    """Mean of (step, value) events within +/-half of centre.

    Falls back to the nearest event at or before centre+half so a
    checkpoint still gets a value when logging is sparse.
    """
    vals = [v for s, v in events if centre - half <= s <= centre + half]
    if vals:
        return sum(vals) / len(vals)
    before = [(s, v) for s, v in events if s <= centre + half]
    return before[-1][1] if before else None


def normalise(values):
    """Min-max normalise a {key: value-or-None} dict to 0..1."""
    present = [v for v in values.values() if v is not None]
    if not present:
        return {k: None for k in values}
    lo, hi = min(present), max(present)
    if hi == lo:
        return {k: (0.5 if v is not None else None)
                for k, v in values.items()}
    return {k: (None if v is None else (v - lo) / (hi - lo))
            for k, v in values.items()}


def score_rows(rows):
    """rows: {ckpt_number: {metric: value}}. Adds 'score' to each."""
    norms = {}
    for metric, (_, weight) in METRICS.items():
        if weight is None:
            continue
        norms[metric] = normalise({n: r.get(metric)
                                   for n, r in rows.items()})
    for n, row in rows.items():
        total, used = 0.0, 0.0
        for metric, (_, weight) in METRICS.items():
            if weight is None:
                continue
            v = norms[metric].get(n)
            if v is not None:
                total += weight * v
                used += weight
        row["score"] = (total / used) if used else None
    return rows


def fmt(v, digits=4):
    return "  n/a " if v is None else f"{v:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=DEFAULT_ROOT,
                    help="v10 run folder, or x2_stairs root (newest run).")
    ap.add_argument("--top", type=int, default=3,
                    help="How many candidates to print eval commands for.")
    args = ap.parse_args()

    run = find_run(args.path)
    name = os.path.basename(os.path.normpath(run))
    if name in REFUSED_RUNS:
        sys.exit(f"Refusing {run}: {REFUSED_RUNS[name]}. "
                 "Pass the exact v10 run folder.")
    ckpts = sorted(glob.glob(os.path.join(run, "model_*.pt")),
                   key=checkpoint_number)
    print(f"Run folder : {run}")
    print(f"Checkpoints: {len(ckpts)} "
          f"({os.path.basename(ckpts[0])} .. "
          f"{os.path.basename(ckpts[-1])})")

    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator)
    except ImportError:
        sys.exit("tensorboard not importable here; run inside "
                 "env_isaaclab, or paste the last ~30 log lines instead.")

    acc = EventAccumulator(run)
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    series = {}
    for metric, (subs, _) in METRICS.items():
        match = next((t for t in tags
                      if any(s in t for s in subs)), None)
        if match:
            series[metric] = [(e.step, e.value)
                              for e in acc.Scalars(match)]
            print(f"  {metric:<20} <- {match} "
                  f"({len(series[metric])} points)")
        else:
            print(f"  {metric:<20} <- NOT FOUND in TensorBoard tags")
    if "height_gain" not in series:
        print(f"\nAll scalar tags: {tags}")
        sys.exit("height_gain missing; cannot rank. Paste this output.")

    rows = {}
    for ckpt in ckpts:
        n = checkpoint_number(ckpt)
        rows[n] = {m: window_mean(ev, n) for m, ev in series.items()}
    score_rows(rows)

    ranked = sorted(rows.items(),
                    key=lambda kv: (kv[1]["score"] is None,
                                    -(kv[1]["score"] or 0)))
    print("\n ckpt   score  height_gain  ep_len  undesired  both_air"
          "  single  reward  stair_prog  terrain")
    for n, r in ranked:
        print(f"{n:>6}  {fmt(r['score'], 3)}  "
              f"{fmt(r.get('height_gain'))}    "
              f"{fmt(r.get('episode_length'), 1):>7}  "
              f"{fmt(r.get('undesired_contacts'))}  "
              f"{fmt(r.get('both_airborne'))}  "
              f"{fmt(r.get('single_support'))}  "
              f"{fmt(r.get('mean_reward'), 2):>6}  "
              f"{fmt(r.get('stair_progress'))}    "
              f"{fmt(r.get('terrain_levels'), 3)}")

    latest = checkpoint_number(ckpts[-1])
    print(f"\nLatest checkpoint is model_{latest}.pt "
          f"(rank { [n for n, _ in ranked].index(latest) + 1 } "
          f"of {len(ranked)}); do not assume latest is best.")
    print("\nEval commands for the top candidates "
          "(exact .pt path, training must be stopped first):")
    for n, r in ranked[:args.top]:
        if (r.get("height_gain") or 0) <= 0:
            print(f"  model_{n}.pt: height_gain <= 0, skip eval; "
                  "gait constraints may be too strong (see README).")
            continue
        ckpt_path = os.path.join(run, f"model_{n}.pt")
        for riser in ("0.10", "0.13", "0.16"):
            print(f'  "{EVAL_PY}" "{EVAL_SCRIPT}" '
                  f"--checkpoint {ckpt_path} --riser {riser} --headless")
    print("\nScore is triage only. Acceptance: eval_stairs actual "
          "height gain + MuJoCo flat survival > 5 s + gait check. "
          "Do not deploy on ranking alone.")


if __name__ == "__main__":
    main()
