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


def pad_interval_feedback(robot, before, after, command_before, command_after):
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
    rows = {}
    for k, finger in enumerate(robot.finger_names):
        command = c1[k]-c0[k]; distance = float(np.linalg.norm(command))
        ratio = None if distance < .00005 else float((p1[k]-p0[k]) @ command / (distance*distance))
        error = float(np.linalg.norm(c1[k]-p1[k]))
        settled = bool(speed[k] < .002)
        deficit = None if ratio is None else 1.-ratio
        state = ('information_insufficient_small_pad_command' if ratio is None else
                 'settled_resistance_proxy' if settled and deficit >= .45 and error >= .00005 else
                 'suspected_lag' if deficit >= .45 and error >= .00005 else 'following_command')
        rows[finger] = dict(tracking_ratio=ratio, drive_deficit=deficit,
            settled=settled, evidence_state=state, pad_speed_m_s=float(speed[k]),
            pad_tracking_error_m=error, commanded_pad_increment_m=distance,
            measured_pad_increment_m=(p1[k]-p0[k]).tolist(),
            contact_confirmed=False, force_observable=False)
    return dict(fingers=rows, frame='current palm local coordinates',
        source='URDF FK and measured encoders; no native contacts',
        thresholds=dict(min_command_m=.00005, settled_pad_speed_m_s=.002,
                        tracking_band_m=.0003, resistance_deficit=.45))
