"""Action -> per-motor RPM mixers, shared between the MJX (JAX) vectorized
path and the CPU (numpy) reference path.

These used to be duplicated (once in vectorized/__init__.py, once in
envs/base_aviary.py) and silently drifted apart whenever only one side got
updated — a policy trained under one mapping would have its actions
misinterpreted by the other, producing wildly wrong apparent performance with
no error or warning. Keeping the math in exactly one place removes that whole
class of bug: both callers pass in their own array module (`numpy` for the
CPU path, `jax.numpy` for MJX) since the two implementations otherwise need
no backend-specific behavior — `where`/`array`/`clip` share the same API.
"""

from typing import Any


def mix_rpm_action(xp: Any, action: Any, hover_rpm: float, max_rpm: float) -> Any:
    """Direct per-motor normalized RPM command, each channel in [-1, 1].

    action<=0 -> linear from 0 RPM (at -1) to hover_rpm (at 0).
    action>0  -> linear from hover_rpm (at 0) to max_rpm (at +1).

    Two segments (rather than one line through [-1,1]) because hover_rpm
    isn't the midpoint of [0, max_rpm] — this reaches the true floor/ceiling
    on both sides while keeping action=0 an exact hover.
    """
    return xp.where(
        action <= 0.0,
        (action + 1.0) * hover_rpm,
        hover_rpm + (max_rpm - hover_rpm) * action,
    )


def mix_attitude_rpm(xp: Any, action: Any, hover_rpm: float, max_rpm: float,
                      differential_frac: float = 0.02) -> Any:
    """CTBR-ish attitude mixer: action = [thrust_norm, roll, pitch, yaw_rate],
    each in [-1, 1]. Returns per-motor RPM, shape (4,), clipped to [0, max_rpm].

    Collective reuses mix_rpm_action's two-segment mapping: thrust_norm=0
    reproduces hover_rpm exactly, while each side independently spans its full
    physical range (-1 -> 0 RPM, +1 -> max_rpm). roll/pitch/yaw_rate are
    fixed-scale per-motor RPM differentials (not a closed-loop rate controller —
    there's no feedback from measured angular velocity, so these are direct
    torque-ish commands rather than literal desired body rates).
    """
    thrust_norm, roll, pitch, yaw_rate = action[0], action[1], action[2], action[3]
    collective = mix_rpm_action(xp, thrust_norm, hover_rpm, max_rpm)
    scale = differential_frac * hover_rpm
    rpm = xp.array([
        collective + roll * scale - pitch * scale - yaw_rate * scale,
        collective - roll * scale - pitch * scale + yaw_rate * scale,
        collective - roll * scale + pitch * scale - yaw_rate * scale,
        collective + roll * scale + pitch * scale + yaw_rate * scale,
    ])
    return xp.clip(rpm, 0.0, max_rpm)


def wrench_to_rpm(xp: Any, thrust: Any, moment: Any, kf: float, km: float,
                  arm_length: float, max_rpm: float) -> Any:
    """Inverse of the aviary's force->wrench map: per-motor RPM realizing a
    desired [thrust, tau_x, tau_y, tau_z] in body frame.

    The forward map (see MJXVectorAviary._single_step) is orthogonal up to
    scale, so its inverse is the transpose over 4 -- no matrix solve needed.
    Commands all four rotors as if healthy; rotor_efficiency is applied to the
    delivered force downstream, exactly as the open-loop mixers above.
    """
    a = arm_length / xp.sqrt(2.0)
    tx, ty, tz = moment[0] / a, moment[1] / a, moment[2] / (km / kf)
    f = 0.25 * xp.array([
        thrust + tx - ty - tz,
        thrust + tx + ty + tz,
        thrust - tx + ty - tz,
        thrust - tx - ty + tz,
    ])
    return xp.clip(xp.sqrt(xp.clip(f, 0.0, None) / kf), 0.0, max_rpm)


def mix_ctbr_rpm(xp: Any, action: Any, omega_b: Any, integral: Any,
                 prev_omega: Any, dt: float, *, thrust_scale: float,
                 max_rpm: float, kf: float, km: float, arm_length: float,
                 inertia_diag: Any, kp: Any, ki: Any, kd: Any, i_limit: Any,
                 body_rate_scale: Any, zero_tol: float = 1e-4) -> Any:
    """Collective-thrust + body-rate control: action = [thrust_norm, wx, wy, wz].

    A closed-loop PID on body-rate error produces the desired moment, which
    wrench_to_rpm then realizes across the full motor range -- unlike
    mix_attitude_rpm, whose roll/pitch/yaw are open-loop RPM differentials
    capped at differential_frac*hover_rpm. The integral term is what rejects a
    standing torque bias (e.g. a failed rotor) without the policy having to
    trim it by hand.

    The collective is thrust_scale*(action[0]+1), NOT the two-segment
    hover-centred map the other two mixers use: thrust_scale is half the
    commandable maximum, so action[0]=0 sits well above hover. That offset is
    deliberate -- it is what keeps a failed-rotor drone climbing rather than
    sinking at the near-zero actions an init_actor_scale=0.01 policy starts
    from. Commands past what the motors can deliver simply saturate in
    wrench_to_rpm.

    Returns (rpm, integral, prev_omega); the caller carries the latter two.
    Meant to tick at the physics rate, not the control rate -- kp*dt must stay
    well under 1 for the discrete loop to be stable.
    """
    thrust = thrust_scale * (action[0] + 1.0)

    omega_err = action[1:4] * body_rate_scale - omega_b
    integral = xp.clip(integral + omega_err * dt, -i_limit, i_limit)

    # Derivative on the measurement, not the error, so a step in the commanded
    # rate doesn't spike the moment. The near-zero guard makes the first tick
    # of an episode contribute no derivative rather than a huge one.
    prev = xp.where(xp.abs(prev_omega) < zero_tol, omega_b, prev_omega)
    omega_dot_meas = (omega_b - prev) / dt

    omega_dot_des = kp * omega_err + ki * integral - kd * omega_dot_meas
    moment = inertia_diag * omega_dot_des

    rpm = wrench_to_rpm(xp, thrust, moment, kf, km, arm_length, max_rpm)
    return rpm, integral, omega_b
