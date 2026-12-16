"""One-shot: write metrics.csv next to this file. Not part of the training."""
import csv
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.normpath(os.path.join(
    HERE, "..", "..", "x2-isaaclab-task-arms", "logs", "rsl_rl",
    "x2_walk_arms", "2026-12-16_16-41-33"))

WANT = [
    "Train/mean_episode_length",
    "Metrics/base_velocity/error_vel_xy",
    "Metrics/base_velocity/error_vel_yaw",
    "Episode_Termination/base_height",
    "Episode_Termination/bad_orientation",
    "Episode_Termination/time_out",
    "Episode_Reward/forward_progress",
    "Episode_Reward/stillness",
    "Episode_Reward/feet_clearance",
    "Episode_Reward/swing_knee",
    "Episode_Reward/pelvis_drop",
    "Episode_Reward/stance_knee",
    "Episode_Reward/com_stance",
    "Episode_Reward/waist_counter",
]


def main():
    ea = EventAccumulator(RUN, size_guidance={"scalars": 0})
    ea.Reload()
    series = {t: {e.step: e.value for e in ea.Scalars(t)} for t in WANT}
    steps = sorted(set().union(*(set(s) for s in series.values())))
    keep = [s for s in steps if s % 50 == 0 or s == steps[-1]]
    out = os.path.join(HERE, "metrics.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iteration"] + WANT)
        for s in keep:
            row = [s]
            for t in WANT:
                v = series[t].get(s)
                row.append("" if v is None else f"{v:.6f}")
            w.writerow(row)
    print(f"wrote {out} rows={len(keep)} last={keep[-1]}")


if __name__ == "__main__":
    main()
