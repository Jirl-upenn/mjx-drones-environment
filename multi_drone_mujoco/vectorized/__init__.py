"""GPU-Vectorized Drone Environment using MuJoCo MJX (JAX backend).

Enables thousands of parallel drone simulations on GPU for massively
accelerated RL training. Compatible with JAX-based RL libraries
(e.g., PureJaxRL, Brax-style training loops).

Requirements: pip install mujoco-mjx jax[cuda12]

Architecture
------------
- Compiles the MuJoCo drone model to XLA via MJX
- Vectorizes across N_envs using jax.vmap
- All physics + reward + reset logic runs on GPU
- Returns batched observations/rewards as JAX arrays
- Task-specific state is encapsulated in TaskPlugin subclasses;
  adding a new task only requires a new plugin — no changes to
  MJXVectorAviary or MJXState.

Usage
-----
>>> from multi_drone_mujoco.vectorized.mjx_aviary import MJXVectorAviary
>>> env = MJXVectorAviary(num_envs=4096, num_drones=1, task="hover")
>>> state = env.reset(jax.random.PRNGKey(0))
>>> state, obs, reward, done = env.step(state, action)
"""

from __future__ import annotations

import os
from pathlib import Path
import gymnasium as gym
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np

from .plugins import TaskPlugin
from multi_drone_mujoco.utils.mixer import mix_attitude_rpm, mix_ctbr_rpm, mix_rpm_action

# Lazy imports for JAX/MJX (only required at runtime)
_JAX_AVAILABLE = False
_MJX_AVAILABLE = False

try:
    import jax
    import jax.numpy as jnp
    from jax import random, vmap, jit, lax
    _JAX_AVAILABLE = True
except ImportError:
    pass

try:
    import mujoco
    from mujoco import mjx
    _MJX_AVAILABLE = True
except (ImportError, AttributeError):
    try:
        import mujoco
        import mujoco.mjx as mjx
        _MJX_AVAILABLE = True
    except (ImportError, AttributeError):
        pass


def _check_deps():
    if not _JAX_AVAILABLE:
        raise ImportError(
            "JAX is required for GPU-vectorized environments.\n"
            "Install with: pip install 'jax[cuda12]' (GPU) or pip install jax (CPU)"
        )
    if not _MJX_AVAILABLE:
        raise ImportError(
            "MuJoCo MJX is required for GPU-vectorized environments.\n"
            "Install with: pip install mujoco-mjx"
        )


# ---------------------------------------------------------------------------
# Shared state container
# ---------------------------------------------------------------------------

class PhysParams(NamedTuple):
    """Per-env drone dynamics/mixer coefficients — the hand-computed (not
    MuJoCo-model-level) quantities _single_step uses to turn RPM into
    force/torque. Deliberately excludes mass/inertia: those are real MJX
    rigid-body model parameters baked into the compiled model at XML-build
    time, not plain JAX values this module owns, so randomizing them would
    need a batched mjx.Model (vmapped model *and* data), a separate, bigger
    change. This mirrors the scope of the reference domain-randomization
    setup this was modeled on actually randomizes (control/mixer-layer
    coefficients only, no mass/inertia).

    hover_rpm is carried alongside kf rather than recomputed from mass each
    step since mass itself is never randomized here — see
    domain_rand_fn's docstring below for the exact derivation.

    differential_frac only affects mix_attitude_rpm's roll/pitch/yaw_rate
    mixing gain — mix_rpm_action (the "rpm" action_type) commands each motor
    independently and has no equivalent gain, so this field is simply unused
    (not incorrect, just inert) when action_type="rpm".

    motor_tau (first-order motor lag time constant, seconds) is per-env here
    — unlike the other fields, its natural "disabled" nominal is exactly 0.0,
    for which *multiplicatively* scaling around nominal is degenerate (0 *
    anything = 0). domain_rand_fn implementations should sample it as an
    absolute range instead — see race/dynamics.py's motor_tau_range.
    _single_step derives alpha = sim_dt / (motor_tau + sim_dt) fresh from
    this field every step, which already reduces to alpha=1.0 (no lag, the
    old zero-order-hold behavior) exactly when motor_tau=0 — no separate
    branch needed.

    rotor_efficiency is the only (4,)-shaped field: a per-rotor thrust
    multiplier, ones(4) = healthy, 0 = dead rotor. Applied in _single_step
    after the mixer, so the controller still commands all four rotors as if
    healthy and a failed rotor simply delivers less. Body torques are
    derived from the scaled forces, so yaw reaction torque scales with it
    automatically.
    """
    kf: Any
    km: Any
    arm_length: Any
    max_rpm: Any
    hover_rpm: Any
    differential_frac: Any
    motor_tau: Any
    rotor_efficiency: Any
    # Optional (6,) world-frame body wrench [force, torque] added every substep.
    ext_wrench: Any = None


class MJXState(NamedTuple):
    """State container for vectorized simulation.

    ``task_state`` holds a task-specific NamedTuple (e.g. HoverTaskState or
    RaceTaskState).  It is a JAX pytree, so jit/vmap/tree_map all handle it
    transparently without needing to know its concrete type.
    """
    mjx_data: Any           # mjx.Data (batched over num_envs)
    step_count: Any         # jnp.ndarray (num_envs,) int32
    done: Any               # jnp.ndarray (num_envs,) bool
    info: Dict[str, Any]    # additional info
    task_state: Any         # HoverTaskState | RaceTaskState | custom
    phys_params: Any        # PhysParams (batched over num_envs) — see domain_rand_fn
    motor_rpm: Any          # (num_envs, 4) float32 — actual (lagged) per-motor RPM;
                             # see motor_tau in __init__. Equals the commanded RPM
                             # exactly, every substep, when motor_tau=0 (the default).
    # Rate-PID state for action_type="ctbr"; unused (and left at zero) by the
    # open-loop "rpm"/"attitude" mixers. Both are (num_envs, 3) in body frame
    # and persist across control steps — the integral is what cancels a
    # standing torque bias, so resetting it per step would defeat it.
    omega_err_integral: Any = 0.0
    prev_omega_meas: Any = 0.0


# ---------------------------------------------------------------------------
# Aviary
# ---------------------------------------------------------------------------

_BODY_ID = 1  # drone body index in the MJX model

# Diagonal body inertia (kg*m^2) baked into every drone's <inertial> tag in
# _generate_xml below — a real MJX rigid-body model constant, not a plain
# JAX value PhysParams can carry (see PhysParams' own docstring on why
# mass/inertia are excluded from domain randomization here).
_INERTIA_DIAG = (1.4e-5, 1.4e-5, 2.17e-5)

class MJXVectorAviary:
    """GPU-vectorized multi-drone aviary using MuJoCo MJX.

    Runs N_envs independent simulations in parallel on GPU using JAX's
    vmap over MJX compiled physics. All compute stays on device.

    Task-specific logic (observations, rewards, state bookkeeping) is
    delegated to a ``TaskPlugin`` instance so that adding new tasks does
    not require modifying this class.

    Parameters
    ----------
    num_envs : int
        Number of parallel environments (typical: 1024-65536).
    num_drones : int
        Number of drones per environment.
    task : str
        Task name; used only for XML generation and default episode length.
    plugin : TaskPlugin
        Task plugin that supplies obs, reward, and per-env state logic.
    sim_freq : int
        Physics simulation frequency (Hz).
    ctrl_freq : int
        Control frequency (Hz).
    episode_length : int
        Maximum episode steps.
    backend : str
        JAX backend ("gpu", "cpu"). Auto-detected if None.
    reset_fn : callable or None
        Custom JAX reset function ``(data, rng) -> data`` called inside vmap.
        When None a small position-noise reset is used for hover; the plugin
        should supply a reset_fn for tasks that need something different.
    mass, kf, km, arm_length, max_rpm : float
        Nominal drone dynamics constants. Default to the Crazyflie 2.x values
        this module was built around; override to simulate a different
        drone platform without editing this file.
    action_type : {"rpm", "attitude", "ctbr"}
        "rpm": direct per-motor command (mix_rpm_action). "attitude": fixed-gain
        thrust + roll/pitch/yaw_rate differential mixer with no feedback
        (mix_attitude_rpm). "ctbr": thrust + desired body rates through a
        closed-loop rate PID and an inverse mixer over the full motor range
        (mix_ctbr_rpm), ticked once per physics substep.
    domain_rand_fn : callable or None
        ``(rng, nominal: PhysParams) -> PhysParams`` called once per env,
        per episode reset (inside vmap, same as reset_fn but independent of
        it — reset_fn decides where the drone spawns, domain_rand_fn decides
        what its dynamics are this episode). ``nominal`` is built from the
        mass/kf/km/arm_length/max_rpm above. None (default) disables
        randomization — every env always uses the nominal PhysParams
        unchanged. Task packages (e.g. race/dynamics.py) own the actual
        ranges/distribution; this module only owns the mechanism (sampling
        once per reset, threading the result through step()'s force/torque
        computation, preserving it unchanged across steps within an episode).
    motor_tau : float
        Nominal first-order motor/rotor time constant (seconds); 0.15
        (default) matches the real Crazyflie figure reported in "Learning to
        Fly in Seconds" — commanded RPM is integrated toward the actual
        per-motor RPM at the *physics* rate (sim_freq), not the control
        rate, since a real motor's spin-up/spin-down happens continuously
        between control steps, not in one jump at the control boundary. Pass
        0.0 explicitly for instant, zero-order-hold actuation (no lag —
        this module's behavior before motor lag existed). Part of PhysParams
        (like kf/km/etc.) — every env uses this fixed value unless
        domain_rand_fn overrides it per-env (see race/dynamics.py's
        motor_tau_range: an *absolute*, not multiplicative-around-nominal,
        range — 0 is motor_tau's degenerate-but-valid "disabled" value, and
        multiplying 0 by anything is still 0, which is why it's absolute
        rather than scaled around this nominal).

    Example
    -------
    >>> from hover.plugin import HoverPlugin
    >>> plugin = HoverPlugin()
    >>> env = MJXVectorAviary(num_envs=4096, task="hover", plugin=plugin)
    >>> rng = jax.random.PRNGKey(0)
    >>> state = env.reset(rng)
    >>> action = jnp.zeros((4096, 4))
    >>> state, obs, reward, done, info = env.step(state, action)
    """

    def __init__(
        self,
        num_envs: int = 4096,
        num_drones: int = 1,
        task: str = "hover",
        plugin: Optional[TaskPlugin] = None,
        sim_freq: int = 240,
        ctrl_freq: int = 48,
        episode_length: int = 500,
        backend: Optional[str] = None,
        reset_fn=None,
        action_type: str = "rpm",
        bounding_box: Optional[Tuple[float, float, float]] = None,
        bounding_box_center: Optional[Tuple[float, float]] = None,
        mass: float = 0.027,
        kf: float = 3.16e-10,
        km: float = 7.94e-12,
        arm_length: float = 0.0397,
        max_rpm: float = 21714.0,
        domain_rand_fn=None,
        motor_tau: float = 0.15,
        rotor_failure_losses: Optional[Tuple[float, float, float, float]] = None,
        ctbr_thrust_to_weight: float = 3.15,
        ctbr_kp: float = 250.0,
        ctbr_ki: float = 500.0,
        ctbr_kd: float = 2.5,
    ):
        _check_deps()
        if plugin is None:
            raise ValueError(
                "plugin is required. Instantiate a TaskPlugin subclass and pass it as "
                "plugin=... (e.g. from hover.plugin import HoverPlugin; plugin=HoverPlugin())."
            )

        self.num_envs = num_envs
        self.num_drones = num_drones
        self.task = task
        self.sim_freq = sim_freq
        self.ctrl_freq = ctrl_freq
        self.sim_steps_per_ctrl = sim_freq // ctrl_freq

        if action_type not in ("rpm", "attitude", "ctbr"):
            raise ValueError(
                f"action_type must be 'rpm', 'attitude' or 'ctbr', got {action_type!r}"
            )
        self._action_type = action_type
        self._custom_reset_fn = reset_fn
        self._bounding_box = bounding_box
        # World (x, y) the bounding-box half-extents are measured about.
        # None centres the arena on the origin, which is only right for
        # tracks laid out around it.
        self._bounding_box_center = (0.0, 0.0) if bounding_box_center is None \
            else tuple(float(v) for v in bounding_box_center)
        self._domain_rand_fn = domain_rand_fn
        self._motor_tau = motor_tau

        # Physical constants — Crazyflie 2.x by default; pass mass/kf/km/
        # arm_length/max_rpm to simulate a different drone platform.
        self.mass = mass
        self.gravity = 9.81
        self.kf = kf
        self.km = km
        self.arm_length = arm_length
        self.max_rpm = max_rpm
        self.hover_rpm = np.sqrt((self.mass * self.gravity) / (4 * self.kf))
        self.differential_frac = 0.02  # nominal mix_attitude_rpm gain — see PhysParams
        # Pinned per-rotor power loss (0 healthy, 1 dead). Deterministic and
        # per-run, so it belongs on the nominal rather than in domain_rand_fn:
        # it then applies with randomization off too, which is what an eval at
        # nominal physics for a failed-rotor specialist needs. A
        # domain_rand_fn that samples its own rotor failure overrides it.
        if rotor_failure_losses is None:
            self._rotor_efficiency = jnp.ones(4)
        else:
            losses = jnp.asarray(rotor_failure_losses, dtype=jnp.float32)
            if losses.shape != (4,):
                raise ValueError(
                    f"rotor_failure_losses must have length 4, got {losses.shape}"
                )
            self._rotor_efficiency = 1.0 - losses
        self._inertia_diag = jnp.array(_INERTIA_DIAG)

        # Rate-PID constants for action_type="ctbr", carried over unchanged
        # from the retired brax racing env's MotorDynamics. Gains are in
        # angular-acceleration units (the PID output is multiplied by the
        # inertia to get a moment), so they transfer as long as the inertia
        # matches -- it does. Env-level rather than PhysParams fields: the
        # retired env randomized them, but nothing here does yet, and adding
        # them to PhysParams would change that struct for every action type.
        # ctbr_kp/ki/kd are the roll/pitch gains; yaw follows the retired env's
        # own ratios (kp 120/250, ki 16.7/500, kd 0) so the "stiff in roll/pitch,
        # deliberately soft in yaw" split survives any retune. The defaults
        # reproduce that env exactly. Gains must be matched to motor_tau: the
        # rate loop is L(s) = kp/(s(motor_tau s + 1)), so kp = sqrt(2)/motor_tau
        # is the 45-degree phase-margin choice (250 <-> tau 0.005, and the
        # discrete loop additionally needs kp * sim_dt well under 1).
        self._kp_omega = jnp.array([ctbr_kp, ctbr_kp, ctbr_kp * 120.0 / 250.0])
        self._ki_omega = jnp.array([ctbr_ki, ctbr_ki, ctbr_ki * 16.70 / 500.0])
        self._kd_omega = jnp.array([ctbr_kd, ctbr_kd, 0.0])
        self._i_limits = jnp.array([33.3, 33.3, 166.7])
        self._body_rate_scale = jnp.array(
            [100.0 * np.pi / 180.0, 100.0 * np.pi / 180.0, 200.0 * np.pi / 180.0]
        )
        # Collective map for "ctbr": thrust = thrust_scale * (action[0] + 1), so
        # action[0]=0 commands half of ctbr_thrust_to_weight, i.e. well above
        # hover. Deliberately not the hover-centred map the other action types
        # use -- see mix_ctbr_rpm. 3.15 is the retired env's own value, and it
        # exceeds what the motors can deliver (4*kf*max_rpm^2 / weight), so the
        # top of the thrust channel saturates exactly as it did there.
        self._ctbr_thrust_scale = 0.5 * self.mass * self.gravity * ctbr_thrust_to_weight
        # Nominal per-env dynamics — what every env uses when domain_rand_fn
        # is None, and the baseline domain_rand_fn perturbs around otherwise.
        self._nominal_phys = PhysParams(
            kf=self.kf, km=self.km, arm_length=self.arm_length,
            max_rpm=self.max_rpm, hover_rpm=self.hover_rpm,
            differential_frac=self.differential_frac,
            motor_tau=self._motor_tau,
            rotor_efficiency=self._rotor_efficiency,
        )

        # Gate xyz positions — needed only for XML marker generation.
        # Retrieved from the plugin so there's one source of truth.
        self._gates_xyz_np = getattr(plugin, "gate_xyz_np", None)

        # Build MuJoCo model
        self._xml = self._generate_xml(plugin)
        self._mj_model = mujoco.MjModel.from_xml_string(self._xml)
        self._mjx_model = mjx.put_model(self._mj_model)

        if task == "race" and episode_length == 500:
            self.episode_length = 1440
        else:
            self.episode_length = episode_length

        self._task: TaskPlugin = plugin
        self.obs_dim = self._task.obs_dim
        self.act_dim = 4 * num_drones
        # Critic-only privileged features (asymmetric actor-critic) — 0-width
        # (empty) unless the plugin defines get_privileged_obs/privileged_dim
        # (see race/plugin.py + envspecs.observations.ObservationFunction.privileged).
        # Mirrors MultiVectorAviary's identical field.
        self.privileged_dim = getattr(plugin, "privileged_dim", 0)

        # Reward term decomposition (optional — enabled when reward fn exposes compute_terms)
        _reward_fn = getattr(plugin, '_reward_fn', None)
        self._compute_terms_fn = getattr(_reward_fn, 'compute_terms', None)
        self._num_terms: int = len(getattr(_reward_fn, 'term_names', []))

        # Named termination conditions (optional — enabled when plugin exposes termination_names)
        self._num_terminations: int = len(getattr(plugin, 'termination_names', []))

        # Task metric decomposition (optional — enabled when plugin exposes task_metric_names)
        self._num_task_metrics: int = len(getattr(plugin, 'task_metric_names', []))

        # Per-episode task metrics (optional — enabled when plugin exposes task_episode_metric_names)
        self._num_episode_task_metrics: int = len(getattr(plugin, 'task_episode_metric_names', []))

        # Bounding box adds one extra termination flag.
        self._num_bbox_terms: int = 1 if bounding_box is not None else 0

        # Death cost: read from reward fn; grace terminations skip the penalty.
        _reward_fn = getattr(plugin, '_reward_fn', None)
        self._death_cost: float = getattr(_reward_fn, 'death_cost', 0.0)
        _grace_names = {"timeout", "lap_limit"}
        self._grace_indices = [
            i for i, n in enumerate(self.termination_names) if n in _grace_names
        ]

        # JIT-compile core functions
        self._step_fn  = jit(vmap(self._single_step))
        self._reset_fn = jit(vmap(self._single_reset))
        self._reset_pinned_fn = jit(vmap(self._single_reset_pinned))

    @property
    def observation_shape(self) -> Tuple[int, ...]:
        return (self.obs_dim,)

    @property
    def action_shape(self) -> Tuple[int, ...]:
        return (self.act_dim,)

    @property
    def termination_names(self) -> list:
        """Ordered termination condition names matching the last axis of info['terminations']."""
        plugin_names = list(getattr(self._task, 'termination_names', []))
        names = ["timeout"] + plugin_names
        if self._bounding_box is not None:
            names += ["out_of_bounds"]
        return names

    class _Space:
        """Minimal space stand-in that exposes .shape for obs/action dims."""
        def __init__(self, shape: tuple):
            self.shape = shape

    def observation_space(self, params=None) -> "_Space":
        return self._Space((self.obs_dim,))

    def action_space(self, params=None) -> "_Space":
        return self._Space((self.act_dim,))

    def _apply_reset(self, state: MJXState, rngs: Any, params=None) -> MJXState:
        """Reset every env, optionally pinning per-env dynamics.

        params is None (the normal path, dynamics come from domain_rand_fn or
        the nominal) or a PhysParams whose every leaf carries a leading
        num_envs axis, which then replaces the sampled dynamics per env.
        """
        if params is None:
            return self._reset_fn(state, rngs)
        return self._reset_pinned_fn(state, rngs, params)

    def reset(self, keys: Any, params=None) -> Tuple[Any, MJXState]:
        """Reset all environments.  PureJaxRL interface: keys has shape (num_envs, 2).

        params : optional per-env PhysParams override (see _apply_reset). Pass
        the same value to step() so auto-reset keeps the pin.

        Returns
        -------
        (obs, state) : ((num_envs, obs_dim), MJXState)
        """
        rng = keys[0]
        rngs = random.split(rng, self.num_envs)
        mjx_data = mjx.put_data(self._mj_model, mujoco.MjData(self._mj_model))
        batched_data = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (self.num_envs, *x.shape)).copy(),
            mjx_data,
        )
        state = MJXState(
            mjx_data=batched_data,
            step_count=jnp.zeros(self.num_envs, dtype=jnp.int32),
            done=jnp.zeros(self.num_envs, dtype=jnp.bool_),
            info={},
            task_state=self._task.init_task_state(self.num_envs),
            # Placeholders only — _reset_fn (_single_reset) below returns a
            # complete new MJXState, including its own freshly-sampled
            # phys_params/motor_rpm, so these values are never actually read.
            # Broadcast keeps each leaf's own trailing shape, so the (4,)
            # rotor_efficiency lands as (num_envs, 4) like every scalar
            # field lands as (num_envs,).
            phys_params=jax.tree_util.tree_map(
                lambda x: jnp.broadcast_to(x, (self.num_envs,) + jnp.shape(x)),
                self._nominal_phys,
            ),
            motor_rpm=jnp.broadcast_to(self.hover_rpm, (self.num_envs, 4)),
            omega_err_integral=jnp.zeros((self.num_envs, 3)),
            prev_omega_meas=jnp.zeros((self.num_envs, 3)),
        )
        state = self._apply_reset(state, rngs, params)
        obs = vmap(self._task.get_obs)(
            state.mjx_data, state.task_state, motor_rpm=state.motor_rpm, phys_params=state.phys_params
        )
        return obs, state

    def step(self, keys: Any, state: MJXState, action: Any, params=None) -> Tuple[Any, MJXState, Any, Any, Dict]:
        """Step all environments with auto-reset for done envs.

        PureJaxRL interface: keys has shape (num_envs, 2); used as per-env
        reset seeds for environments that terminate this step.

        Returns
        -------
        (obs, state, reward, done, info)
        """
        action = jnp.clip(action, -1.0, 1.0)
        next_state, obs, reward, done = self._step_fn(state, action)
        # Shallow-copied, not mutated in place: next_state.info is about to
        # be fed into self._reset_fn/tree_map below (to build the carried
        # final_state), so it must keep its original key set — the extra
        # "true_final_obs" key only belongs on the dict this method returns.
        info = dict(next_state.info)
        # True post-step observation, before any auto-reset overwrite below —
        # needed so callers can bootstrap a value estimate from the actual
        # state a "done" transition landed in (e.g. an episode-length
        # timeout, which isn't a real terminal state) rather than from the
        # unrelated freshly-reset episode's start state that `obs` itself
        # gets overwritten with further down for done envs. Always present,
        # identical to `obs` itself for envs that didn't reset this step.
        info["true_final_obs"] = obs
        # Same rationale, for an asymmetric/centralized critic's own input
        # (own obs ++ privileged features) — computed from next_state (the
        # true, pre-reset state) rather than the post-reset final_state
        # get_critic_obs() would otherwise be called on. 0-width privileged
        # features (the default) make this identical to true_final_obs.
        info["true_final_critic_obs"] = jnp.concatenate(
            [obs, self.get_critic_obs(next_state)], axis=-1
        )

        if self._death_cost != 0.0:
            terminations = info["terminations"]
            is_grace = jnp.zeros(self.num_envs, dtype=jnp.bool_)
            for idx in self._grace_indices:
                is_grace = is_grace | terminations[:, idx]
            is_crash = done & ~is_grace
            reward = jnp.where(is_crash, reward + self._death_cost, reward)

        # Auto-reset honors the same per-env override reset() was given, so a
        # mid-episode death does not silently re-randomize a pinned env back
        # to a domain_rand_fn draw.
        reset_state = self._apply_reset(next_state, keys, params)
        reset_obs = vmap(self._task.get_obs)(
            reset_state.mjx_data, reset_state.task_state,
            motor_rpm=reset_state.motor_rpm, phys_params=reset_state.phys_params,
        )

        def _select(r, n):
            if not hasattr(r, "ndim") or r.ndim == 0:
                return r
            mask = done.reshape((done.shape[0],) + (1,) * (r.ndim - 1))
            return jnp.where(mask, r, n)

        final_state = jax.tree_util.tree_map(_select, reset_state, next_state)
        final_obs = jnp.where(done[:, None], reset_obs, obs)

        return final_obs, final_state, reward, done, info

    def get_obs(self, state: MJXState) -> Any:
        """Extract observations from a batched state."""
        return vmap(self._task.get_obs)(
            state.mjx_data, state.task_state, motor_rpm=state.motor_rpm, phys_params=state.phys_params
        )

    def get_critic_obs(self, state: MJXState) -> Any:
        """Critic-only privileged features, shape (num_envs, privileged_dim) —
        0-width (empty) unless the plugin's obs_fn defines some (see
        envspecs.observations.ObservationFunction.privileged). Callers
        wanting an asymmetric/centralized critic concatenate this with
        get_obs()'s regular actor observation themselves; mirrors
        MultiVectorAviary's identical method."""
        if not hasattr(self._task, "get_privileged_obs"):
            return jnp.zeros((state.step_count.shape[0], 0))
        return vmap(self._task.get_privileged_obs)(
            state.mjx_data, state.task_state, motor_rpm=state.motor_rpm, phys_params=state.phys_params
        )

    def _single_step(self, state: MJXState, action: Any) -> Tuple[MJXState, Any, Any, Any]:
        """Step a single environment (vmapped over batch)."""
        phys = state.phys_params
        if self._action_type == "attitude":
            rpm_cmd = mix_attitude_rpm(
                jnp, action, phys.hover_rpm, phys.max_rpm,
                differential_frac=phys.differential_frac,
            )
        elif self._action_type == "ctbr":
            # Recomputed inside the substep loop below: the rate PID reads the
            # current body rate, so unlike the open-loop mixers there is no
            # single command to hoist out of the scan.
            rpm_cmd = None
        else:  # "rpm"
            rpm_cmd = mix_rpm_action(jnp, action, phys.hover_rpm, phys.max_rpm)

        data = state.mjx_data
        sim_dt = 1.0 / self.sim_freq
        # alpha = 1.0 (no lag) exactly when phys.motor_tau = 0 — the formula
        # itself reduces to the identity, no separate branch needed. Derived
        # per-env from phys.motor_tau (not a precomputed self.-level
        # constant) so a domain_rand_fn can randomize it — see PhysParams.
        alpha = sim_dt / (phys.motor_tau + sim_dt)

        def _physics_step(carry, _):
            d, motor_rpm, integ, prev_omega = carry
            xmat = d.xmat[_BODY_ID].reshape(3, 3)
            if self._action_type == "ctbr":
                # cvel's angular part is world-frame; the rate loop and the
                # policy's rate command are both body-frame (same convention
                # as the l2f/asymm observation functions).
                omega_b = xmat.T @ d.cvel[_BODY_ID, :3]
                step_rpm_cmd, integ, prev_omega = mix_ctbr_rpm(
                    jnp, action, omega_b, integ, prev_omega, sim_dt,
                    thrust_scale=self._ctbr_thrust_scale, max_rpm=phys.max_rpm,
                    kf=phys.kf, km=phys.km, arm_length=phys.arm_length,
                    inertia_diag=self._inertia_diag,
                    kp=self._kp_omega, ki=self._ki_omega, kd=self._kd_omega,
                    i_limit=self._i_limits, body_rate_scale=self._body_rate_scale,
                )
            else:
                step_rpm_cmd = rpm_cmd

            # First-order motor lag, integrated at the physics rate (not the
            # control rate): a real motor's RPM moves continuously toward
            # whatever was just commanded, it doesn't jump there instantly at
            # the control boundary. alpha=1.0 makes this an identity
            # (motor_rpm := rpm_cmd every substep), exactly the old
            # zero-order-hold behavior — same formula, no branch needed.
            motor_rpm = alpha * step_rpm_cmd + (1.0 - alpha) * motor_rpm

            # Per-rotor failure scales the delivered force, not the command:
            # the mixer above already ran as if every rotor were healthy.
            # tau_x/tau_y/tau_z below all read these scaled forces, so the
            # lost yaw reaction torque comes out automatically.
            forces = phys.kf * motor_rpm ** 2 * phys.rotor_efficiency
            total_thrust = jnp.sum(forces)
            thrust_world = xmat @ jnp.array([0.0, 0.0, total_thrust])

            L, s2 = phys.arm_length, jnp.sqrt(2.0)
            tau_x = (forces[0] + forces[1] - forces[2] - forces[3]) * L / s2
            tau_y = (-forces[0] + forces[1] + forces[2] - forces[3]) * L / s2
            tau_z = (-forces[0] + forces[1] - forces[2] + forces[3]) * phys.km / phys.kf
            torque_world = xmat @ jnp.array([tau_x, tau_y, tau_z])

            xfrc = jnp.zeros_like(d.xfrc_applied)
            xfrc = xfrc.at[_BODY_ID, :3].set(thrust_world)
            xfrc = xfrc.at[_BODY_ID, 3:].set(torque_world)
            if phys.ext_wrench is not None:
                xfrc = xfrc.at[_BODY_ID].add(phys.ext_wrench)
            d = d.replace(xfrc_applied=xfrc)

            d = mjx.step(self._mjx_model, d)
            return (d, motor_rpm, integ, prev_omega), None

        (data, motor_rpm, omega_err_integral, prev_omega_meas), _ = lax.scan(
            _physics_step,
            (data, state.motor_rpm, state.omega_err_integral, state.prev_omega_meas),
            None, length=self.sim_steps_per_ctrl,
        )

        step_count = state.step_count + 1
        new_task_state, obs, reward, extra_done = self._task.step(
            data, action, state.task_state, motor_rpm=motor_rpm, phys_params=phys
        )
        timeout = step_count >= self.episode_length

        # Named termination checks — plugin-defined, resolved at trace time.
        if self._num_terminations > 0:
            plugin_terms = self._task.termination_checks(data, new_task_state)
            extra_done = extra_done | jnp.any(plugin_terms)
        else:
            plugin_terms = jnp.zeros(0, dtype=jnp.bool_)

        # Generic workspace bounding box — resolved at trace time.
        if self._bounding_box is not None:
            pos = data.xpos[_BODY_ID]
            hx, hy, hz = self._bounding_box
            cx, cy = self._bounding_box_center
            out_of_bounds = (
                (jnp.abs(pos[0] - cx) > hx)
                | (jnp.abs(pos[1] - cy) > hy)
                | (pos[2] > hz)
            )
            extra_done = extra_done | out_of_bounds
            bbox_terms = jnp.array([out_of_bounds], dtype=jnp.bool_)
        else:
            bbox_terms = jnp.zeros(0, dtype=jnp.bool_)

        done = timeout | extra_done

        step_info = {}
        if self._num_terms > 0:
            step_info["reward_terms"] = self._compute_terms_fn(data, action, state.task_state)
        if self._num_task_metrics > 0:
            step_info["task_metrics"] = self._task.task_metrics(new_task_state)
        if self._num_episode_task_metrics > 0:
            step_info["episode_task_metrics"] = self._task.task_episode_metrics(new_task_state)
        step_info["terminations"] = jnp.concatenate(
            [jnp.array([timeout], dtype=jnp.bool_), plugin_terms, bbox_terms]
        )

        new_state = MJXState(
            mjx_data=data,
            step_count=step_count,
            done=done,
            info=step_info,
            task_state=new_task_state,
            # Dynamics are fixed for the episode's duration — only resampled
            # at reset (_single_reset), never mid-episode.
            phys_params=phys,
            # The lagged motor state carries forward continuously; unlike
            # phys_params it evolves every step (that's the whole point of
            # modeling lag), so it's *not* reset to a fixed value here.
            motor_rpm=motor_rpm,
            omega_err_integral=omega_err_integral,
            prev_omega_meas=prev_omega_meas,
        )
        return new_state, obs, reward, done

    def _single_reset(self, state: MJXState, rng: Any) -> MJXState:
        """Reset a single environment (vmapped over batch)."""
        data = mjx.put_data(self._mj_model, mujoco.MjData(self._mj_model))
        reset_hint = None
        if self._custom_reset_fn is not None:
            # Split off reset_fn's own key rather than handing it the same
            # `rng` that task_rng/phys_rng are later split from below — the
            # reset_fn consumes rng internally (e.g. via its own further
            # splits), so reusing the same value for a second, independent
            # split afterward would correlate them instead of decorrelating.
            rng, reset_fn_rng = jax.random.split(rng)
            result = self._custom_reset_fn(data, reset_fn_rng, state.task_state)
            if isinstance(result, tuple):
                data, reset_hint = result
            else:
                data = result
        elif self.task == "race":
            qpos = data.qpos.at[:3].set(jnp.array([0.0, 0.0, 0.5]))
            qpos = qpos.at[3:7].set(jnp.array([1.0, 0.0, 0.0, 0.0]))
            data = data.replace(qpos=qpos, qvel=jnp.zeros_like(data.qvel))
        else:
            rng, noise_rng = jax.random.split(rng)
            pos_noise = random.normal(noise_rng, shape=(3,)) * 0.02
            qpos = data.qpos.at[0:3].add(pos_noise)
            data = data.replace(qpos=qpos)

        # Propagate qpos → xpos/xmat/cvel so the initial observation and
        # reset_task_state see the correct post-reset kinematic state.
        data = mjx.forward(self._mjx_model, data)

        rng, task_rng = jax.random.split(rng)
        task_state = self._task.reset_task_state(data, task_rng, reset_hint, state.task_state)

        # Domain randomization — independent of reset_fn (which decides where
        # the drone spawns): resampled fresh every episode reset, never
        # mid-episode (see _single_step, which just carries phys_params
        # through unchanged). None (default) keeps every env on the nominal,
        # un-randomized dynamics.
        rng, phys_rng = jax.random.split(rng)
        phys_params = (
            self._domain_rand_fn(phys_rng, self._nominal_phys)
            if self._domain_rand_fn is not None
            else self._nominal_phys
        )

        reset_info = {}
        if self._num_terms > 0:
            reset_info["reward_terms"] = jnp.zeros(self._num_terms)
        if self._num_task_metrics > 0:
            reset_info["task_metrics"] = jnp.zeros(self._num_task_metrics)
        if self._num_episode_task_metrics > 0:
            reset_info["episode_task_metrics"] = jnp.zeros(self._num_episode_task_metrics)
        reset_info["terminations"] = jnp.zeros(1 + self._num_terminations + self._num_bbox_terms, dtype=jnp.bool_)
        return MJXState(
            mjx_data=data,
            step_count=jnp.int32(0),
            done=jnp.bool_(False),
            info=reset_info,
            task_state=task_state,
            phys_params=phys_params,
            # Start the lagged motor state at this env's (possibly
            # randomized) hover point rather than 0 — "motors already
            # spinning, holding position" is a realistic starting condition;
            # starting from 0 would force every episode through an
            # artificial spin-up ramp before the drone can even support its
            # own weight, which motor_tau > 0 would otherwise make look like
            # a near-guaranteed crash in the first few steps.
            motor_rpm=jnp.full((4,), phys_params.hover_rpm),
            # Fresh episode, so the rate PID starts with no accumulated bias.
            # The zero prev_omega also trips mix_ctbr_rpm's first-tick guard,
            # which is what suppresses the derivative kick on step 1.
            omega_err_integral=jnp.zeros(3),
            prev_omega_meas=jnp.zeros(3),
        )

    def _single_reset_pinned(self, state: MJXState, rng: Any,
                              phys_override: PhysParams) -> MJXState:
        """_single_reset with this env's dynamics pinned to phys_override.

        Replaces the whole PhysParams rather than merging field by field: the
        callers that need this (per-policy eval at a fixed rotor failure) run
        with domain_rand_fn off, so there is no sampled draw worth keeping.
        motor_rpm is re-derived from the override's own hover point.
        """
        reset_state = self._single_reset(state, rng)
        return reset_state._replace(
            phys_params=phys_override,
            motor_rpm=jnp.full((4,), phys_override.hover_rpm),
        )

    def _generate_xml(self, plugin) -> str:
        """Generate minimal MuJoCo XML for MJX compilation."""
        mass = self.mass
        ixx, iyy, izz = _INERTIA_DIAG

        # Arm tip offset along each axis (45° quadrotor X-frame layout).
        a = 0.064

        drones = ""
        for d in range(self.num_drones):
            x_offset = d * 0.5
            drones += f"""
    <body name="drone{d}" pos="{x_offset} 0 0.115">
      <freejoint name="drone{d}_joint"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
      <geom type="cylinder" size="0.04 0.007" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0  {a:.3f}  {a:.3f} 0" size="0.006" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0 -{a:.3f}  {a:.3f} 0" size="0.006" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0  {a:.3f} -{a:.3f} 0" size="0.006" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0 -{a:.3f} -{a:.3f} 0" size="0.006" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos=" {a:.3f}  {a:.3f} 0.008" size="0.025 0.003" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="-{a:.3f}  {a:.3f} 0.008" size="0.025 0.003" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos=" {a:.3f} -{a:.3f} 0.008" size="0.025 0.003" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="-{a:.3f} -{a:.3f} 0.008" size="0.025 0.003" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <site name="drone{d}_center" pos="0 0 0"/>
    </body>"""

        extra_worldbody = plugin.extra_worldbody_xml()

        return f"""<mujoco model="mjx_aviary">
  <option integrator="RK4" timestep="{1.0/self.sim_freq}" gravity="0 0 -{self.gravity}"/>
  <compiler autolimits="true"/>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.72 0.95" rgb2="0.25 0.45 0.80" width="512" height="3072"/>
  </asset>

  <visual>
    <headlight diffuse="0.8 0.8 0.8" ambient="0.5 0.5 0.5" specular="0.2 0.2 0.2"/>
  </visual>

  <worldbody>
    <light pos="0 0 5" dir="0 0 -1" diffuse="1.0 1.0 0.95" specular="0.6 0.6 0.5" directional="true"/>
    <light pos="4 2 4" dir="-1 -0.5 -1" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1" directional="true"/>
    <light pos="-2 4 3" dir="0.5 -1 -1" diffuse="0.35 0.35 0.35" directional="true"/>
    <geom name="floor" size="2 2 0.05" type="plane" rgba="0.15 0.30 0.65 1" contype="0" conaffinity="0"/>
{drones}{extra_worldbody}
  </worldbody>
</mujoco>"""


# ---------------------------------------------------------------------------
# Gymnasium VectorEnv wrapper (unchanged)
# ---------------------------------------------------------------------------

class MJXVecEnvGymWrapper:
    """Gymnasium VectorEnv-compatible wrapper around MJXVectorAviary.

    Bridges the JAX-native interface to numpy-based Gymnasium API
    for compatibility with SB3 and other standard RL libraries.

    Note: This involves GPU→CPU transfers each step. For maximum
    performance, use the JAX-native interface directly.
    """

    def __init__(self, **kwargs):
        _check_deps()
        self._env = MJXVectorAviary(**kwargs)
        self._state = None
        self.num_envs = self._env.num_envs
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=self._env.observation_shape, dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=self._env.action_shape, dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf,
            shape=(self.num_envs, *self._env.observation_shape),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            -1.0, 1.0,
            shape=(self.num_envs, *self._env.action_shape),
            dtype=np.float32,
        )

    def reset(self, seed: int = 0):
        rng = random.PRNGKey(seed)
        self._state = self._env.reset(rng)
        obs = self._env.get_obs(self._state)
        return np.asarray(obs)

    def step(self, action: np.ndarray):
        action_jax = jnp.array(action)
        self._state, obs, reward, done, info = self._env.step(self._state, action_jax)
        return (
            np.asarray(obs),
            np.asarray(reward),
            np.asarray(done),
            info,
        )
