from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.normpath(os.path.join(HERE, "..", "..", "x2-isaaclab-task-arms", "logs", "rsl_rl", "x2_walk_arms", "2026-12-16_18-23-33"))
WANT = [
 "Train/mean_episode_length","Metrics/base_velocity/error_vel_xy","Metrics/base_velocity/error_vel_yaw",
 "Episode_Termination/base_height","Episode_Termination/bad_orientation","Episode_Termination/time_out",
 "Episode_Reward/forward_progress","Episode_Reward/stillness","Episode_Reward/feet_clearance","Episode_Reward/swing_knee","Episode_Reward/pelvis_drop"]
ea = EventAccumulator(RUN, size_guidance={"scalars": 0}); ea.Reload()
series = {t: {e.step: e.value for e in ea.Scalars(t)} for t in WANT}
steps = sorted(set().union(*(set(s) for s in series.values())))
keep = [s for s in steps if s % 50 == 0 or s == steps[-1]]
out = os.path.join(HERE, "metrics.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["iteration"] + WANT)
    for s in keep:
        w.writerow([s] + ["" if series[t].get(s) is None else f"{series[t][s]:.6f}" for t in WANT])
print("rows", len(keep), "last", keep[-1])
