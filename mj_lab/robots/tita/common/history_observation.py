"""TRAINING_SIM / VALIDATION_SIM: proprioceptive state and policy-tick observation contract."""

import torch

HISTORY_LAGS = (20, 14, 9, 6, 4, 3, 2, 1, 0)
FRAME_DIM = 33
CURRENT_DIM = 15
ACTOR_DIM = FRAME_DIM * len(HISTORY_LAGS) + CURRENT_DIM
PRIVILEGED_DIM = 21
CRITIC_DIM = ACTOR_DIM + PRIVILEGED_DIM
COMMAND_CENTER = (0., 0., 0., 0., .335)
COMMAND_SCALES = (1.5, 3., .524, .262, .085)


def wheel_kinematics(q, dq, projected_gravity, gyro, radius):
    """Flat-ground height and no-slip velocity candidates, one per wheel.

    Joint arrays are left four then right four. Gravity is unitless in the
    body frame, gyro is rad/s and radius is a tensor broadcastable over rows.
    """
    down = projected_gravity / torch.linalg.vector_norm(projected_gravity, dim=-1, keepdim=True).clamp_min(1e-6)
    angles = q.reshape(*q.shape[:-1], 2, 4)
    rates = dq.reshape_as(angles)
    hip, thigh, knee, _ = angles.unbind(-1)
    hip_rate, thigh_rate, knee_rate, wheel_rate = rates.unbind(-1)
    total_angle = thigh + knee
    total_rate = thigh_rate + knee_rate
    side = q.new_tensor([1., -1.])
    cos_hip, sin_hip = hip.cos(), hip.sin()
    zero, one = torch.zeros_like(hip), torch.ones_like(hip)
    axle = torch.stack((zero, cos_hip, sin_hip), -1)
    hip_axis = torch.stack((one, zero, zero), -1)
    x = -.2 * (thigh.sin() + total_angle.sin())
    z = -.2 * (thigh.cos() + total_angle.cos())
    dx = -.2 * (thigh.cos() * thigh_rate + total_angle.cos() * total_rate)
    dz = .2 * (thigh.sin() * thigh_rate + total_angle.sin() * total_rate)
    arm = torch.stack((x, .194 * side * cos_hip - z * sin_hip,
                       .194 * side * sin_hip + z * cos_hip), -1)
    center = arm + torch.stack((zero, .0895 * side * one, zero), -1)
    center_rate = (torch.linalg.cross(hip_axis * hip_rate.unsqueeze(-1), arm) +
                   torch.stack((dx, -dz * sin_hip, dz * cos_hip), -1))
    wheel_angular = (gyro.unsqueeze(-2) + hip_axis * hip_rate.unsqueeze(-1) +
                     axle * (total_rate + wheel_rate).unsqueeze(-1))
    contact = down.unsqueeze(-2) * radius[..., None, None]
    velocity = (-center_rate - torch.linalg.cross(gyro.unsqueeze(-2), center) -
                torch.linalg.cross(wheel_angular, contact))
    height = (center * down.unsqueeze(-2)).sum(-1) + radius.unsqueeze(-1)
    return velocity, height


def fuse_wheels(velocity, height, age_s, previous_vx_height):
    """Use the lower wheel on a flat plane and gate conflicting rolling cues."""
    valid = (torch.isfinite(velocity).all(-1) & torch.isfinite(height) &
             torch.isfinite(age_s) & (age_s >= 0.) & (age_s < .06))
    usable_height = torch.where(valid, height, -1e3)
    height_loss = (usable_height.amax(-1, keepdim=True) - usable_height) / .035
    clean_velocity = torch.where(valid.unsqueeze(-1), velocity, 0.)
    mismatch = torch.linalg.vector_norm(clean_velocity[..., 0, :] - clean_velocity[..., 1, :], dim=-1)
    similar_height = valid.all(-1) & ((usable_height[..., 0] - usable_height[..., 1]).abs() < .012)
    agreement = (1. - mismatch / .35).clamp(0., 1.)
    consistency = torch.where(similar_height, agreement, 1.).unsqueeze(-1)
    freshness = torch.where(valid, (1. - age_s / .06).clamp(0., 1.), 0.)
    confidence = (1. - height_loss).clamp(0., 1.) * consistency * freshness
    total = confidence.sum(-1, keepdim=True)
    candidates = torch.stack((clean_velocity[..., 0], usable_height), -1)
    fused = (candidates * confidence.unsqueeze(-1)).sum(-2) / total.clamp_min(1e-6)
    # A caller can decay the held velocity or trigger a recovery when both wheels
    # become unreliable. The explicit confidence channels are retained in either case.
    return torch.where(total > .05, fused, previous_vx_height), confidence


def scales(values):
    return values.new_tensor(COMMAND_CENTER), values.new_tensor(COMMAND_SCALES)


def policy_frame(gyro, gravity, leg_position_delta, joint_velocity, previous_action, applied):
    """Build a frame O_k from sensors, c_k and the issued normalized a_(k-1)."""
    center, scale = scales(applied)
    return torch.cat((.25 * gyro, gravity, leg_position_delta, .05 * joint_velocity,
                      previous_action, (applied - center) / scale), -1).clamp(-10., 10.)


def current_channels(command_rate, rate_limits, estimate, confidence, mode, anchor_error, valid_ticks):
    velocity_height = (estimate - estimate.new_tensor([0., .335])) / estimate.new_tensor([1.5, .085])
    xy = torch.asinh(anchor_error[..., :2] / .05)
    yaw = torch.atan2(anchor_error[..., 2].sin(), anchor_error[..., 2].cos()) / torch.pi
    return torch.cat((command_rate / rate_limits, velocity_height, confidence, mode, xy,
                      yaw.unsqueeze(-1), (valid_ticks / max(HISTORY_LAGS)).clamp(0., 1.).unsqueeze(-1)), -1)


class PolicyHistory:
    """Per-environment causal ring. Reset seeds only the selected rows."""

    def __init__(self, example):
        num_envs = len(example)
        device = example.device
        self.frames = example.new_empty((num_envs, max(HISTORY_LAGS) + 1, FRAME_DIM))
        self.last_tick = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.start_tick = torch.zeros_like(self.last_tick)
        self.rows = torch.arange(num_envs, device=device)
        self.lags = torch.tensor(HISTORY_LAGS, device=device)

    def reset(self, rows, tick, frame):
        self.frames[rows] = frame.unsqueeze(-2)
        self.last_tick[rows] = tick
        self.start_tick[rows] = tick

    def push(self, rows, tick, frame):
        """Append a consecutive tick for selected rows. Duplicate reads are idempotent."""
        last = self.last_tick[rows]
        if not torch.all((last >= 0) & ((tick == last) | (tick == last + 1))):
            raise ValueError("History ticks must be consecutive within each episode")
        advance = tick != last
        selected = rows[advance]
        self.frames[selected, tick[advance] % self.frames.shape[1]] = frame[advance]
        self.last_tick[selected] = tick[advance]

    def actor(self, current):
        slots = (self.last_tick.unsqueeze(-1) - self.lags) % self.frames.shape[1]
        history = self.frames[self.rows[:, None], slots].flatten(1)
        return torch.cat((history, current), -1).clamp(-10., 10.)

    @property
    def valid_ticks(self):
        return self.last_tick - self.start_tick
