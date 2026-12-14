"""Quasi-static step-to stair-ascent gait for the X2 Ultra-N MuJoCo prototype.

Trajectory: crouch, flat approach step, then per stair cycle --
shift weight over the support foot, lift the lead foot onto the next
step, move the pelvis forward/up in double support, bring the trailing
foot up beside the lead foot. Joint targets come from a two-link leg IK
(sagittal) plus hip-roll for lateral foot placement, tracked by PD +
gravity compensation + ankle/hip balance feedback.

This is a simulation prototype only; nothing here has been tested on
the real robot.
"""
import math

import numpy as np

L1, L2 = 0.320, 0.282  # thigh / shank lengths (m), from the v1.4.0 model
ANKLE_Z = 0.078        # ankle height above the support surface when flat

# Tuned in simulation (see README for measured results):
# pelvis_h, shift, waist_roll, waist_pitch, foot_width, balance_gain,
# bal_hip_roll, bal_hip_pitch, kp_leg, kp_ankle, duration_scale,
# pelvis_x_swing, lift_clearance, arm_back
PARAMS = np.array([0.5721, 0.1593, 0.0152, -0.2442, 0.1547, 2.1602, 1.2829, -0.0647, 593.5763, 315.4993, 0.7063, -0.0157, 0.04, 0.2381])


def leg_ik(pelvis, ankle, side):
    """side=+1 left, -1 right. Returns hip_pitch, hip_roll, knee,
    ankle_pitch, ankle_roll targets (rad)."""
    hip = np.array([pelvis[0], pelvis[1] + side * 0.137, pelvis[2]])
    d = np.array(ankle, float) - hip
    dx, dy, dz = d[0], d[1], -d[2]  # dz positive down
    r = min(math.hypot(dx, dz), L1 + L2 - 0.005)
    cosk = (L1 * L1 + L2 * L2 - r * r) / (2 * L1 * L2)
    kappa = math.pi - math.acos(max(-1.0, min(1.0, cosk)))  # knee flexion
    alpha = math.atan2(dx, dz) + math.atan2(L2 * math.sin(kappa),
                                            L1 + L2 * math.cos(kappa))
    hip_roll = math.atan2(dy, dz)
    return -alpha, hip_roll, kappa, alpha - kappa, -hip_roll


def _smooth(u):
    return u * u * (3 - 2 * u)


class StairGait:
    """Keyframe trajectory: (duration, pelvis, footL, footR, waist_roll)."""

    def __init__(self, riser, cycles=1, params=PARAMS, step_extra=0.0,
                 segmented=False, seg_scale=1.0, hip_roll_limit=None,
                 hip_roll_scale=1.0, hip_roll_bal_scale=1.0,
                 foot_width=None, hip_roll_after=0.0,
                 weight_shift=1.0, settle=0.0, capture_lead=False,
                 forward_shift=0.0):
        self.P = np.asarray(params, float)
        # Outward thigh-flip constraints (user observation: thigh rotates
        # outward when stepping up). hip_roll_limit caps outward hip roll
        # (rad; left positive / right negative is outward), hip_roll_scale
        # scales the IK hip-roll term, hip_roll_bal_scale scales the
        # hip-roll balance-feedback gain, foot_width overrides P[4].
        self.hip_roll_limit = hip_roll_limit
        self.hip_roll_scale = float(hip_roll_scale)
        self.hip_roll_bal_scale = float(hip_roll_bal_scale)
        self.foot_width = foot_width
        # Constraints apply only at/after this time (s); 0 = whole gait.
        # ~14.8 s is where the stair cycle starts (after approach step).
        self.hip_roll_after = float(hip_roll_after)
        # Extra forward foot placement on stair cycles only (m). The
        # approach cycle is unchanged, so this directly deepens where
        # the ankle lands on each tread without changing tread spacing.
        self.step_extra = float(step_extra)
        # Segmented swing (user-suggested sequence): raise thigh first,
        # then fold/raise shank for clearance, then advance and place
        # the foot on the tread; other leg then prepares likewise.
        # Weight transfer to lead foot before trailing lift (user
        # suggestion): weight_shift scales the lateral pelvis shift
        # toward the lead foot on stair cycles, settle adds a hold
        # phase (s, pre-duration-scale) at full shift before the
        # trailing foot lifts, capture_lead makes capture-point
        # feedback reference the lead foot once it is planted on the
        # tread instead of always referencing the trailing foot.
        self.weight_shift = float(weight_shift)
        self.settle = float(settle)
        self.capture_lead = bool(capture_lead)
        self.forward_shift = float(forward_shift)
        self.riser = float(riser)
        self.segmented = bool(segmented)
        self.seg_scale = float(seg_scale)
        self.keys = []
        self.trailing_lift_time = None
        self.lead_plant_time = None
        self._build(riser, cycles)
        self.total = sum(k[0] for k in self.keys)

    def _add(self, dur, p, fl, fr, wr=0.0, offsets=None):
        self.keys.append((dur * self.P[10], np.array(p, float),
                          np.array(fl, float), np.array(fr, float), wr,
                          dict(offsets or {})))

    def _build(self, riser, cycles):
        ph, shift, wr = self.P[0], self.P[1], self.P[2]
        fw = self.P[4] if self.foot_width is None else float(self.foot_width)
        px_swing, lift_clear = self.P[11], self.P[12]
        fl = [-0.02, fw, ANKLE_Z]
        fr = [-0.02, -fw, ANKLE_Z]
        self._add(1.5, [0, 0, 0.68], fl, fr)
        self._add(2.0, [0, 0, ph], fl, fr)
        fx, s = -0.02, 0.0
        pelvis_ex = 0.0  # pelvis forward offset carried from last cycle
        # One flat approach cycle, then one cycle per stair step.
        # Feet advance 0.25 m per cycle, matching the tread. On stair
        # cycles step_extra deepens the ankle landing on the tread
        # (first step face is at x=0.40 m, tread spans 0.40-0.65 m);
        # pelvis targets shift by the same amount once the lead foot
        # is planted, preserving the tuned relative geometry.
        for hh in [0.0] + [riser] * cycles:
            ex = self.step_extra if hh > 0 else 0.0
            land = fx + 0.25 + ex
            self._add(2.0, [fx + px_swing + pelvis_ex, -shift, ph + s],
                      fl, fr, wr)
            lift_z = s + hh + ANKLE_Z + lift_clear
            if self.segmented and hh > 0:
                g = self.seg_scale
                # (a) raise thigh: hip flexion, foot forward/low
                self._add(1.0, [fx + px_swing + pelvis_ex, -shift, ph + s],
                          [fx + pelvis_ex + 0.06, fw, s + ANKLE_Z + 0.06],
                          fr, wr,
                          {'motor_left_hip_pitch_joint': -0.45 * g})
                # (b) raise shank: knee flexion, foot tucked up/back
                self._add(1.0, [fx + px_swing + pelvis_ex, -shift, ph + s],
                          [fx + pelvis_ex, fw, lift_z + 0.05], fr, wr,
                          {'motor_left_hip_pitch_joint': -0.55 * g,
                           'motor_left_knee_joint': 0.70 * g})
                # (c) advance high over the tread
                self._add(1.2, [fx + px_swing + 0.04 + pelvis_ex, -shift,
                                ph + s],
                          [land - 0.02, fw, lift_z + 0.03], fr, wr,
                          {'motor_left_hip_pitch_joint': -0.20 * g,
                           'motor_left_knee_joint': 0.25 * g})
            else:
                self._add(1.2, [fx + px_swing + pelvis_ex, -shift, ph + s],
                          [fx + pelvis_ex, fw, lift_z], fr, wr)
                self._add(1.8, [fx + px_swing + 0.04 + pelvis_ex, -shift,
                                ph + s],
                          [land, fw, lift_z], fr, wr)
            self._add(1.2, [fx + 0.06 + ex, -shift * 0.7,
                            ph + s + 0.2 * hh],
                      [land, fw, s + hh + ANKLE_Z], fr, wr * 0.5)
            fl = [land, fw, s + hh + ANKLE_Z]
            if hh > 0 and self.lead_plant_time is None:
                self.lead_plant_time = sum(k[0] for k in self.keys)
            ws = self.weight_shift if hh > 0 else 1.0
            fs = self.forward_shift if hh > 0 else 0.0
            self._add(2.5, [fx + 0.17 + ex + fs, 0, ph + s + 0.45 * hh], fl, fr)
            self._add(2.0, [fx + 0.19 + ex + fs, shift * ws,
                            ph + s + 0.55 * hh], fl, fr, -wr)
            if hh > 0 and self.trailing_lift_time is None:
                # Trailing lift begins after transfer (+settle) keys
                # added below; filled in after settle insertion.
                pass
            if hh > 0 and self.settle > 0:
                # Settle: hold full weight shift over the lead foot
                # before lifting the trailing foot.
                self._add(self.settle, [fx + 0.19 + ex + fs, shift * ws,
                                        ph + s + 0.55 * hh], fl, fr, -wr)
            if hh > 0 and self.trailing_lift_time is None:
                self.trailing_lift_time = sum(k[0] for k in self.keys)
            if self.segmented and hh > 0:
                g = self.seg_scale
                # Other leg prepares: weight already shifted above;
                # (a) raise thigh
                self._add(1.0, [fx + 0.19 + ex + fs, shift * ws, ph + s + 0.55 * hh],
                          fl, [fx + pelvis_ex + 0.06, -fw,
                               s + ANKLE_Z + 0.06], -wr,
                          {'motor_right_hip_pitch_joint': -0.45 * g})
                # (b) raise shank / fold for clearance
                self._add(1.0, [fx + 0.19 + ex + fs, shift * ws, ph + s + 0.55 * hh],
                          fl, [fx + pelvis_ex, -fw, lift_z + 0.05], -wr,
                          {'motor_right_hip_pitch_joint': -0.55 * g,
                           'motor_right_knee_joint': 0.70 * g})
                # (c) advance high over the tread
                self._add(1.2,  [fx + 0.21 + ex + fs, shift * ws,
                                ph + s + 0.65 * hh],
                          fl, [land - 0.02, -fw, lift_z + 0.03], -wr,
                          {'motor_right_hip_pitch_joint': -0.20 * g,
                           'motor_right_knee_joint': 0.25 * g})
            else:
                self._add(1.2, [fx + 0.19 + ex + fs, shift * ws, ph + s + 0.55 * hh],
                          fl, [fx + pelvis_ex, -fw, lift_z], -wr)
                self._add(1.8,  [fx + 0.21 + ex + fs, shift * ws, ph + s + 0.65 * hh],
                          fl, [land, -fw, lift_z], -wr)
            self._add(1.2, [fx + 0.22 + ex + fs, shift * ws * 0.7,
                            ph + s + 0.8 * hh],
                      fl, [land, -fw, s + hh + ANKLE_Z], -wr * 0.5)
            fr = [land, -fw, s + hh + ANKLE_Z]
            self._add(2.5, [fx + 0.23 + ex, 0, ph + s + hh], fl, fr)
            fx += 0.25
            s += hh
            pelvis_ex = ex
        self._add(2.0, [fx - 0.02 + pelvis_ex, 0, ph + 0.04 + s], fl, fr)

    def pose(self, t):
        acc = 0.0
        for i in range(1, len(self.keys)):
            dur = self.keys[i][0]
            if t <= acc + dur:
                u = _smooth((t - acc) / dur)
                a, b = self.keys[i - 1], self.keys[i]
                offs = {k: a[5].get(k, 0.0) + u * (b[5].get(k, 0.0)
                        - a[5].get(k, 0.0))
                        for k in set(a[5]) | set(b[5])}
                return (a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]),
                        a[3] + u * (b[3] - a[3]), a[4] + u * (b[4] - a[4]),
                        offs)
            acc += dur
        k = self.keys[-1]
        return k[1], k[2], k[3], k[4], k[5]

    def joint_targets(self, t, names, idx, pelvis_quat, com=None, pelvis_vel=None):
        """PD joint targets (rad) for all actuators at time t."""
        pelvis, fl, fr, wr, offs = self.pose(min(t, self.total))
        if com is not None and pelvis_vel is not None:
            # Capture-point feedback: shift the desired pelvis opposite
            # the capture-point error relative to the support foot.
            omega = math.sqrt(9.81 / max(float(com[2]), 0.3))
            cap = np.array([com[0] + pelvis_vel[0] / omega,
                            com[1] + pelvis_vel[1] / omega])
            if fl[2] > fr[2] + 0.03:
                # Lead foot higher: while it is still swinging
                # (lift clearance above tread height) support is the
                # trailing foot; once planted on the tread, support
                # for weight transfer is the lead foot itself.
                planted = (abs((fl[2] - fr[2]) - self.riser) < 0.02
                           and self.lead_plant_time is not None
                           and t >= self.lead_plant_time)
                sup = fl if (self.capture_lead and planted) else fr
            elif fr[2] > fl[2] + 0.03:
                sup = fl
            else:
                sup = (fl + fr) / 2
            pelvis = pelvis.copy()
            pelvis[0] -= 1.0 * (cap[0] - (sup[0] + 0.03))
            pelvis[1] -= 1.0 * (cap[1] - sup[1])
        target = np.zeros(len(names))
        constrain = t >= self.hip_roll_after
        for side, foot, prefix in [(1, fl, 'left'), (-1, fr, 'right')]:
            hp, hr, knee, ap, ar = leg_ik(pelvis, foot, side)
            hr = hr * (self.hip_roll_scale if constrain else 1.0)
            if constrain and self.hip_roll_limit is not None:
                # Clamp only the outward direction (left +, right -).
                hr = min(hr, self.hip_roll_limit) if side > 0 \
                    else max(hr, -self.hip_roll_limit)
            target[idx[f'motor_{prefix}_hip_pitch_joint']] = hp
            target[idx[f'motor_{prefix}_hip_roll_joint']] = hr
            target[idx[f'motor_{prefix}_knee_joint']] = knee
            target[idx[f'motor_{prefix}_ankle_pitch_joint']] = ap
            target[idx[f'motor_{prefix}_ankle_roll_joint']] = -hr
            target[idx[f'motor_{prefix}_shoulder_pitch_joint']] = self.P[13]
            target[idx[f'motor_{prefix}_elbow_joint']] = -0.3
        for name, delta in offs.items():
            target[idx[name]] += delta
        target[idx['motor_waist_roll_joint']] = wr
        target[idx['motor_waist_pitch_joint']] = self.P[3]
        # Balance feedback from pelvis orientation.
        w, x, y, z = pelvis_quat
        pitch = math.atan2(2 * (w * y - z * x), 1 - 2 * (y * y + x * x))
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        for n in names:
            if 'ankle_pitch' in n:
                target[idx[n]] += self.P[5] * pitch
            elif 'ankle_roll' in n:
                target[idx[n]] += -self.P[5] * roll
            elif 'hip_roll' in n:
                target[idx[n]] += self.P[6] * (self.hip_roll_bal_scale if constrain else 1.0) * roll
            elif 'hip_pitch' in n:
                target[idx[n]] += self.P[7] * pitch
        if constrain and self.hip_roll_limit is not None:
            # Final outward clamp after balance feedback.
            li = idx['motor_left_hip_roll_joint']
            ri = idx['motor_right_hip_roll_joint']
            target[li] = min(target[li], self.hip_roll_limit)
            target[ri] = max(target[ri], -self.hip_roll_limit)
        return target

    def gains(self, names):
        kp = np.full(len(names), 80.0)
        kd = np.full(len(names), 4.0)
        for i, n in enumerate(names):
            if 'hip' in n or 'knee' in n:
                kp[i], kd[i] = self.P[8], self.P[8] / 20
            elif 'ankle' in n:
                kp[i], kd[i] = self.P[9], self.P[9] / 20
            elif 'waist' in n:
                kp[i], kd[i] = 300.0, 15.0
        return kp, kd
