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


def surface_interval_feedback(robot, before, after, command_before, command_after, inward):
    """Selected surface motion, including palm response, in one measured frame.

    Joint-space tracking can look normal while a compliant palm backs away from
    a resisted pad. Preserve both raw signals; neither certifies object contact.
    """
    q0=np.asarray(before['actual_q'],float);q1=np.asarray(after['actual_q'],float)
    u0=np.asarray(command_before,float);u1=np.asarray(command_after,float)
    p0=robot.tips(q0)[0];p1=robot.tips(q1)[0]
    t0=robot.tips(u0)[0];t1=robot.tips(u1)[0]
    palm=robot.fk(q0)[robot.palm_link];R=palm[:3,:3]
    directions=np.asarray(inward,float)@R
    measured=(p1-p0)@R;command=(t1-t0)@R;error=(t1-p1)@R
    base=np.asarray(robot.base_indices,dtype=int);velocity=np.asarray(after['actual_qvel'])
    palm_settled=bool(np.max(abs(velocity[base[:3]]))<.005 and np.max(abs(velocity[base[3:]]))<.05)
    rows={}
    for k,finger in enumerate(robot.finger_names):
        dc=float(command[k]@directions[k]);dq=float(measured[k]@directions[k])
        deficit=1.-dq/dc if dc>1e-6 else None
        residual=float(error[k]@directions[k])
        rows[finger]=dict(command_increment_palm_m=command[k].tolist(),
            measured_increment_palm_m=measured[k].tolist(),
            command_inward_m=dc,measured_inward_m=dq,
            absolute_tracking_inward_m=residual,drive_deficit=deficit,
            command_valid=bool(dc>1e-6),palm_settled=palm_settled,
            raw_actual_q_before=q0.tolist(),raw_actual_q_after=q1.tolist(),
            frame='measured palm at interval start, same frame for both commands and measurements',
            contact_confirmed=False,force_observable=False)
    return dict(interval_steps=[before['step'],after['step']],fingers=rows,
        source='URDF FK of the selected actual contact surfaces, not object truth')


class ClosureTravel:
    """Separate nominal squeeze accounting from dispatched and measured FK travel.

    Both motions use the measured palm at closure entry and each selected
    inward axis. A held digit keeps its accumulated travel; no counter is
    reset by settling or by a new camera exposure. Diagnostic output only.
    """
    def __init__(self, robot, actual_q, command_q, inward):
        self.robot=robot
        self.rotation=robot.fk(np.asarray(actual_q))[robot.palm_link][:3,:3].copy()
        self.directions=np.asarray(inward)@self.rotation
        self.actual_start=robot.tips(np.asarray(actual_q))[0].copy()
        self.command_start=robot.tips(np.asarray(command_q))[0].copy()
        self.previous_command=self.command_start.copy()
        self.positive_command=np.zeros(len(self.directions))
        self.dispatches=0

    def record(self, command_q):
        points=self.robot.tips(np.asarray(command_q))[0]
        increment=np.sum(((points-self.previous_command)@self.rotation)*self.directions,axis=1)
        self.positive_command+=np.maximum(increment,0.)
        self.previous_command=points.copy()
        self.dispatches+=1

    def report(self, actual_q, command_q, squeeze, cap):
        actual=self.robot.tips(np.asarray(actual_q))[0]
        command=self.robot.tips(np.asarray(command_q))[0]
        return dict(finger_order=list(self.robot.finger_names),
            committed_nominal_target_offset_m=np.asarray(squeeze).tolist(),
            nominal_target_offset_limit_m=float(cap),
            positive_dispatched_surface_advance_m=self.positive_command.tolist(),
            commanded_net_surface_advance_m=np.sum(((command-self.command_start)@self.rotation)*self.directions,axis=1).tolist(),
            measured_net_surface_advance_m=np.sum(((actual-self.actual_start)@self.rotation)*self.directions,axis=1).tolist(),
            dispatches=self.dispatches,frame='measured palm at closure entry; fixed selected inward axes',
            limit_definition='per-digit target offset from nominal grasp FK; not measured travel or force',
            contact_confirmed=False)
