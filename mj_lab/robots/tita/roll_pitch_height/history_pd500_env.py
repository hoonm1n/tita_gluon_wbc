"""TRAINING_SIM / VALIDATION_SIM: 50 Hz observations, 500 Hz ideal PD."""

from dataclasses import dataclass

from .history_velocity_progress_env import TitaHistoryVelocityProgressEnvCfg, VelocityProgressEnv, WEIGHTS

TASK = "flat_history_velocity_progress_pd500"
POLICY_HZ = 50
PD_HZ = 500
PHYSICS_HZ = (1000, 2000, 4000)
MAIN_STEPS = 200_000
DELAY_PD_TICKS = (0, 3, 5, 8, 10)


def configure_clocks(cfg, physics_hz, reward=None):
    if physics_hz not in PHYSICS_HZ:
        raise ValueError(f"Expected one of the TITA physics rates {PHYSICS_HZ}")
    cfg.sim.mujoco.timestep = 1 / physics_hz
    cfg.decimation = physics_hz // POLICY_HZ
    cfg.pd_period_s = 1 / PD_HZ
    for sensor in cfg.scene.sensors:
        if sensor.history_length:
            sensor.history_length = (15 * physics_hz) // 1000
    for motor in cfg.scene.entities["robot"].articulation.actuators:
        if motor.delay_max_lag:
            motor.delay_max_lag = DELAY_PD_TICKS[-1]
    if "randomize_motors" in cfg.events:
        event = cfg.events["randomize_motors"]
        if event.func is not randomize_delayed_motors:
            event.params["randomize"] = event.func
            event.func = randomize_delayed_motors
    for name in ("dof_torques_l2", "dof_acc_l2"):
        cfg.rewards[name].func = last_integration_penalty
    if reward is not None:
        if reward not in ("progress", "no_progress"):
            raise ValueError(f"Unknown reward group {reward}")
        for axis, weight in zip(("vx", "vy", "yaw"), WEIGHTS, strict=True):
            cfg.rewards[f"progress_{axis}"].weight = weight if reward == "progress" else 0.
        cfg.reward_group = reward
    return cfg


def randomize_delayed_motors(env, env_ids, randomize):
    randomize(env, env_ids)
    buffers = {motor._delay_buffer for motor in env.scene["robot"].actuators} - {None}
    for buffer in buffers:
        lags = buffer.current_lags[env_ids]
        buffer.set_lags((5 * lags + 1) // 2, env_ids)


def last_integration_penalty(env, kind):
    return env.integration_penalties[kind]


@dataclass(init=False)
class HistoryPd500EnvCfg(TitaHistoryVelocityProgressEnvCfg):
    pd_period_s: float = 1 / PD_HZ
    reward_group: str = "no_progress"

    def __init__(self, num_envs=4096, play=False, *, physics_hz=1000, reward="no_progress"):
        super().__init__(num_envs, play)
        configure_clocks(self, physics_hz, reward)


class HistoryPd500Env(VelocityProgressEnv):
    def __init__(self, cfg, **kwargs):
        physics_hz = round(1 / cfg.sim.mujoco.timestep)
        if (
            cfg.auto_reset or physics_hz not in PHYSICS_HZ
            or cfg.sim.mujoco.timestep != 1 / physics_hz
            or cfg.decimation != physics_hz // POLICY_HZ or cfg.pd_period_s != 1 / PD_HZ
        ):
            raise ValueError("Invalid clock or reset configuration for 500 Hz PD")
        self.pd_stride = physics_hz // PD_HZ
        self._in_policy_step = False
        super().__init__(cfg, **kwargs)
        self._apply_targets = self.action_manager.apply_action
        self._write_actuators = self.scene.write_data_to_sim
        self._compute_termination = self.termination_manager.compute
        robot = self.scene["robot"]
        self._robot_data = robot.data
        self._actuator_dofs = robot.indexing.joint_v_adr
        self.action_manager.apply_action = self._apply_at_policy_tick
        self.scene.write_data_to_sim = self._write_at_pd_tick
        self.termination_manager.compute = self._terminal_boundary

    def _apply_at_policy_tick(self):
        if (self._sim_step_counter - 1) % self.cfg.decimation == 0:
            self._apply_targets()

    def _write_at_pd_tick(self):
        # The reset path already zeroes ctrl for the reset rows in sim.reset.
        # A scene-wide actuator write there would advance live rows' delay queues.
        if self._in_policy_step and (self._sim_step_counter - 1) % self.pd_stride == 0:
            self._write_actuators()

    def _terminal_boundary(self):
        self.integration_penalties = {
            "joint_torques_l2": self.sim.data.qfrc_actuator[:, self._actuator_dofs].square().sum(1),
            "joint_acc_l2": self._robot_data.joint_acc.square().sum(1),
        }
        # Refresh kinematics at t+20ms before reward, without advancing time or sensors.
        self.sim.forward()
        return self._compute_termination()

    def step(self, action):
        self._in_policy_step = True
        try:
            return super().step(action)
        finally:
            self._in_policy_step = False


def expected_updates(steps, worlds, warmup, n_step, updates_per_step):
    first = (warmup + worlds - 1) // worlds + n_step - 1
    return max(0, steps - first + 1) * updates_per_step
