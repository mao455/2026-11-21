"""Command-interval encoder evidence, without native contacts or force claims."""
import numpy as np


def interval_feedback(before, after, command_delta):
    q0=np.asarray(before['actual_q'],float);q1=np.asarray(after['actual_q'],float)
    velocity=np.asarray(after['actual_qvel'],float);measured=q1-q0
    result=dict(measured_delta=measured.tolist(),commanded_delta=None,tracking_residual=None,
                fingers={},force_observable=False,interval_steps=[before.get('step'),after.get('step')])
    if command_delta is None:
        result['uncertainty']='command increment unavailable'
        return result
    command=np.asarray(command_delta,float)
    if command.shape!=measured.shape or not np.isfinite(command).all():
        raise ValueError('command delta must match finite measured joint vector')
    result.update(commanded_delta=command.tolist(),tracking_residual=(command-measured).tolist())
    prismatic=set(before.get('prismatic_indices',[]))
    for finger,indices in before['groups'].items():
        units={};active=[]
        for unit,linear in [('rad',False),('m',True)]:
            ids=[int(j)for j in indices if (j in prismatic)==linear]
            if not ids:continue
            epsilon=1e-7 if linear else 1e-6
            driven=[j for j in ids if abs(command[j])>epsilon];active+=driven
            speed=float(np.max(abs(velocity[ids])));settled=speed<(.002 if linear else .06)
            ratio=None if not driven else float(measured[driven]@command[driven]/(command[driven]@command[driven]))
            units[unit]=dict(indices=ids,active_indices=driven,command_increment=command[ids].tolist(),
                measured_increment=measured[ids].tolist(),qvel=velocity[ids].tolist(),
                max_abs_qvel=speed,settled=settled,tracking_ratio=ratio,
                drive_deficit=None if ratio is None else 1.-ratio)
        valid=[r for r in units.values()if r['drive_deficit']is not None]
        settled=all(r['settled']for r in units.values())
        deficit=None if not valid else min(r['drive_deficit']for r in valid)
        state=('information_insufficient_zero_command' if not valid else
               'settled_resistance_proxy' if settled and deficit>=.45 else
               'suspected_lag' if deficit>=.45 else 'following_command')
        result['fingers'][finger]=dict(joint_indices=list(indices),active_joint_indices=active,
            tracking_ratio=None if deficit is None else 1.-deficit,drive_deficit=deficit,
            settled=settled,max_abs_qvel=float(np.max(abs(velocity[list(indices)]))),
            unit_groups=units,evidence_state=state,
            confidence=.6 if state=='settled_resistance_proxy'else .25 if state=='suspected_lag'else 0.,
            contact_confirmed=False)
    result['uncertainty']='same-interval target increment and measured increment; static tracking error is separate; resistance proxy is not contact force'
    return result


def saturated_pd(q_target,q,qvel,kp,kd,effort_limit,target_velocity=None):
    """Sampled force-PD proxy; implicit integration can differ from this sample."""
    q=np.asarray(q,float);v=np.zeros_like(q)if target_velocity is None else np.asarray(target_velocity,float)
    raw=np.asarray(kp)*(np.asarray(q_target)-q)+np.asarray(kd)*(v-np.asarray(qvel))
    limit=np.asarray(effort_limit)
    return np.clip(raw,-limit,limit),abs(raw)>=limit


def matched_extra_effort(loaded,empty,configuration):
    """Subtract only comparable, same-command-direction unloaded responses."""
    q=np.asarray(loaded['q']);eq=np.asarray(empty['q'])
    if (np.max(abs(q-eq))>configuration['pose_tolerance'] or
        np.max(abs(np.asarray(loaded['qvel'])-empty['qvel']))>configuration['speed_tolerance'] or
        not np.array_equal(np.sign(loaded['delta']),np.sign(empty['delta']))):
        return dict(available=False,reason='unmatched_unloaded_response',force_observable=False)
    values=[];saturations=[]
    for row in (loaded,empty):
        torque,saturated=saturated_pd(row['target'],row['q'],row['qvel'],configuration['kp'],configuration['kd'],configuration['effort_limit'])
        values.append(torque);saturations.append(saturated)
    return dict(available=True,extra_joint_effort=(values[0]-values[1]).tolist(),
        saturation=[s.tolist()for s in saturations],force_observable=False,
        uncertainty='sampled implicit force-PD proxy; no fingertip force without a matched contact Jacobian and identifiable normal')


def pad_hold_stability(robot, samples, command, terminal):
    """Bound sampled pad motion during a fresh, unchanged encoder command.

    Some implicit actuators report nonzero instantaneous qvel while measured
    positions remain stationary. Require a contiguous 0.2 s position window
    within the existing 50 um motion resolution; do not infer force/contact.
    The native velocity safety guards remain independent of this estimator.
    """
    command = np.asarray(command, float)
    end = int(terminal['step'])
    window = [terminal]
    previous = end
    covered = False
    for row in reversed(samples or []):
        step = int(row['step'])
        if step > end:
            continue
        target = np.asarray(row['target_q'], float)
        if target.shape != command.shape or not np.allclose(target, command, rtol=0., atol=1e-12):
            break
        if step == end:
            continue
        if not 0 < previous-step <= 6:
            break
        window.append(row)
        previous = step
        if end-step >= 24:
            covered = True
            break
    if not covered:
        return dict(available=False, reason='insufficient_contiguous_fixed_command_window')
    points, normals = [], []
    for row in reversed(window):
        q = np.asarray(row['actual_q'], float)
        if q.shape != command.shape or not np.isfinite(q).all():
            return dict(available=False, reason='invalid_encoder_window')
        p, n, _, poses = robot.tips(q)
        palm = poses[robot.palm_link]
        points.append((p-palm[:3, 3]) @ palm[:3, :3])
        normals.append(n @ palm[:3, :3])
    radius = np.array([p['support_radius_m'] for p in robot.selected_patches])
    span = (np.linalg.norm(np.ptp(points, axis=0), axis=1)
            + radius*np.linalg.norm(np.ptp(normals, axis=0), axis=1))
    return dict(available=True, steps=[previous, end], sample_count=len(window),
        pad_motion_bound_m=span.tolist(), resolution_m=.00005,
        stable=(span <= .00005).tolist(), contact_confirmed=False,
        source='fixed-command public encoder window in palm coordinates')


def held_pad_coupling_guard(motors, fingers, increments, resistance_seen):
    """Stop further probing when it displaces a previously held digit.

    Compare palm-local physical distances, not joint angles or hand IDs.
    This detects loss of tracking under coupled motion; it certifies neither
    contact nor force. Thresholds match the existing pad feedback bands.
    """
    delta=np.asarray(increments,float)
    seen=np.asarray(resistance_seen,bool)
    if delta.shape!=(len(fingers),) or seen.shape!=delta.shape:
        raise ValueError('Coupling evidence must match the selected fingers')
    # The requested next increment is not evidence of a past peer motion.
    # Require a resolved command in the same public encoder interval before
    # attributing displacement to coupling and latching the stop in s5_close.
    observed_probes=[]
    for finger in fingers:
        command=motors.get(finger,{}).get('commanded_pad_increment_m')
        if command is not None and np.isfinite(command) and command>=.00005:
            observed_probes.append(finger)
    witnesses=[]
    if np.any(delta>1e-7):
        for k,finger in enumerate(fingers):
            row=motors.get(finger,{})
            moved=np.asarray(row.get('measured_pad_increment_m',[]),float)
            command=row.get('commanded_pad_increment_m')
            error=row.get('pad_tracking_error_m')
            if (not seen[k] or delta[k]>=1e-7 or moved.shape!=(3,)
                    or command is None or error is None):continue
            peers=[name for name in observed_probes if name!=finger]
            if (peers and np.isfinite(np.r_[moved,command,error]).all()
                    and command<.00005 and np.linalg.norm(moved)>.00005 and error>.0003):
                witnesses.append(dict(finger=finger,observed_peer_probes=peers,commanded_pad_increment_m=float(command),
                    measured_pad_increment_m=float(np.linalg.norm(moved)),
                    pad_tracking_error_m=float(error)))
    return dict(hold_all=bool(witnesses),witnesses=witnesses,
                observed_peer_probes=observed_probes,
                frame='palm local',contact_confirmed=False,force_observable=False,
                reason='other_digit_probe_displaced_previously_held_pad' if witnesses else None)


def pad_interval_feedback(robot, before, after, command_before, command_after,
                          *, hold_samples=None):
    """Encoder/FK evidence in metres in the palm frame, independent of DOF units.

    Removing rigid palm motion prevents wrist compensation from masquerading
    as digit closure. A small/zero commanded pad displacement cannot identify
    resistance. These are kinematic proxies, never contact or force measurements.
    """
    def pads(q):
        points, normals, _, poses = robot.tips(np.asarray(q, float))
        palm = poses[robot.palm_link]
        return ((points-palm[:3, 3]) @ palm[:3, :3], normals @ palm[:3, :3])
    q0, q1 = (np.asarray(row['actual_q'], float) for row in (before, after))
    velocity = np.asarray(after['actual_qvel'], float)
    if not np.isfinite(np.r_[q0, q1, velocity, command_before, command_after]).all():
        raise ValueError('Nonfinite closure feedback')
    p0, _ = pads(q0); p1, _ = pads(q1)
    c0, _ = pads(command_before); c1, _ = pads(command_after)
    dt = 1e-5
    pp, nn = pads(q1+dt*velocity); pm, nm = pads(q1-dt*velocity)
    radius = np.array([p['support_radius_m'] for p in robot.selected_patches])
    speed = np.linalg.norm((pp-pm)/(2*dt), axis=1) + radius*np.linalg.norm((nn-nm)/(2*dt), axis=1)
    window = (pad_hold_stability(robot, hold_samples, command_after, after)
              if hold_samples is not None else dict(available=False))
    rows = {}
    for k, finger in enumerate(robot.finger_names):
        command = c1[k]-c0[k]; distance = float(np.linalg.norm(command))
        ratio = None if distance < .00005 else float((p1[k]-p0[k]) @ command / (distance*distance))
        error = float(np.linalg.norm(c1[k]-p1[k]))
        instantaneous_settled = bool(speed[k] < .002)
        window_stable = bool(window.get('available') and window['stable'][k])
        settled = instantaneous_settled or window_stable
        deficit = None if ratio is None else 1.-ratio
        state = ('information_insufficient_small_pad_command' if ratio is None else
                 'settled_resistance_proxy' if settled and deficit >= .45 and error >= .00005 else
                 'suspected_lag' if deficit >= .45 and error >= .00005 else 'following_command')
        rows[finger] = dict(tracking_ratio=ratio, drive_deficit=deficit,
            settled=settled, instantaneous_settled=instantaneous_settled,
            position_window_stable=window_stable,
            evidence_state=state, pad_speed_m_s=float(speed[k]),
            pad_tracking_error_m=error, commanded_pad_increment_m=distance,
            measured_pad_increment_m=(p1[k]-p0[k]).tolist(),
            contact_confirmed=False, force_observable=False)
    return dict(fingers=rows, hold_window=window, frame='current palm local coordinates',
        source='URDF FK and measured encoders; no native contacts',
        thresholds=dict(min_command_m=.00005, settled_pad_speed_m_s=.002,
                        tracking_band_m=.0003, resistance_deficit=.45))
