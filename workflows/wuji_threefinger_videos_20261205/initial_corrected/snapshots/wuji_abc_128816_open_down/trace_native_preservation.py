"""Replay public observations through the single-hand ancestor and shared policy.

Reference code is loaded unchanged. No simulator or private object data is read.
Solver evaluations (including finite differences) are retained, not just final cost.
These are numerical diagnostics, not physical grasp success certificates.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import strategy as cross


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


def load_reference(path):
    spec = importlib.util.spec_from_file_location('single_hand_reference', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def public_observation(observation, episode):
    observation = copy.deepcopy(observation)
    for frame in [observation['initial_overhead'], *observation['fingereye'].values()]:
        frame['rgb_path'] = str(episode/'public'/Path(frame['rgb_path']).name)
    return observation


def solver_capture(module, function_name, path):
    original = getattr(module, function_name)
    calls = []

    def wrapped(fun, x0, *args, **kwargs):
        xs, values = [], []

        def evaluate(x):
            value = fun(x)
            xs.append(np.asarray(x).copy())
            values.append(np.asarray(value).copy())
            return value

        result = original(evaluate, x0, *args, **kwargs)
        index = len(calls)
        np.savez_compressed(path.with_name(path.name+f'_{index}.npz'),
                            x=np.asarray(xs), residual=np.asarray(values),
                            lower=kwargs['bounds'][0], upper=kwargs['bounds'][1])
        calls.append(dict(evaluations=len(xs), nfev=result.nfev,
                          first_x=xs[0], first_cost=float(values[0]@values[0]/2),
                          final_x=result.x, final_cost=float(result.cost),
                          actual_residual_cost=float(result.fun@result.fun/2),
                          status=result.status, message=str(result.message)))
        return result

    setattr(module, function_name, wrapped)
    return original, calls


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    reference = load_reference(args.reference)
    initial = json.loads((args.episode/'public/initial.json').read_text())
    description = initial['robot_description']
    cross._ACTIVE_DESCRIPTION = description
    old = reference.Robot(description['urdf_path'])
    old.configure_contacts(2)
    new = cross.Robot()
    names = tuple(description['joint_names'])
    assert names == tuple(reference.NAMES), 'Compare by joint name before tracing'
    pair = tuple(list(new.catalog)[:2])
    new.select_pair(pair)
    first = public_observation(initial['observation'], args.episode)
    old_info, new_info = reference._S3_ESTIMATE(first), cross._S3_ESTIMATE(first)
    plan = None
    for line in (args.episode/'agent_trace.jsonl').open():
        event = json.loads(line)
        if event.get('op') != 'note':
            continue
        try:
            note = json.loads(event['text'])
        except ValueError:
            continue
        if 's5_plan' in note:
            plan = note['s5_plan']
            break
    assert plan is not None
    info = {k: np.asarray(v) if isinstance(v, list) else v for k,v in plan['info'].items()}
    checker = cross.SelfAwareGeometry(new, info)
    new.ik_checker, new.ik_contact_info, new.ik_surface_info = checker, info, None
    primitive = np.asarray(reference.PRIMITIVE['grasp_q'])
    report = dict(reference=str(args.reference),
        reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        cross_sha256=hashlib.sha256(Path(cross.__file__).read_bytes()).hexdigest(),
        episode=str(args.episode), scope='public same-input numerical replay; no physical success claim',
        initial_estimate_delta={k: float(np.max(abs(np.asarray(old_info[k])-np.asarray(new_info[k]))))
                                for k in ('center','half','axes','top_z')},
        contact_point_delta_m=float(np.max(abs(old.contact_points-new.contact_points))),
        contact_normal_delta=float(np.max(abs(old.contact_normals-new.contact_normals))),
        primitive_task_posture=new.grasp_posture(primitive), fk=[], trials=[])
    for label, q in [('initial',np.asarray(first['actual_q'])),('historical_seed',primitive)]:
        a, b = old.fk(q), new.fk(q)
        common = sorted(set(a)&set(b))
        report['fk'].append(dict(state=label, links=len(common),
            max_transform_delta=float(max(np.max(abs(a[k]-b[k])) for k in common)),
            old_vertices=len(old.vertices(a)), new_vertices=len(new.vertices(b)),
            old_min_z_m=float(old.vertices(a)[:,2].min()), new_min_z_m=float(new.vertices(b)[:,2].min())))
    def save():
        (args.output/'report.json').write_text(json.dumps(serial(report),indent=2)+'\n')
    save()
    axis=np.asarray(plan['axis_world'])
    for direction_index, direction in enumerate((axis,np.cross([0.,0.,1.],axis))):
        if direction[0]<0:
            direction=-direction
        tangent=np.cross([0.,0.,1.],direction)
        projected=np.asarray(info['collision_points'])[:,:2]@np.array([direction[:2],tangent[:2]]).T
        low,high=projected.min(0),projected.max(0)
        center=direction*(low[0]+high[0])/2+tangent*(low[1]+high[1])/2
        rotation=Rotation.from_euler('z',np.arctan2(direction[1],direction[0])).as_matrix()
        seed=primitive.copy()
        seed[:3]=rotation@seed[:3]+np.r_[np.asarray(info['center'])[:2],0.]
        seed[3:6]=Rotation.from_matrix(rotation@Rotation.from_euler('ZYX',seed[3:6]).as_matrix()).as_euler('ZYX')
        seed[12:]=0.
        for height in (.4,.6):
            targets=center+np.array([-direction,direction])*((high[0]-low[0])/2+.0003)
            targets[:,2]=float(info['table_z'])+max(.004,height*2*info['half'][2])
            inward=np.array([direction,-direction])
            modes = ('single_unchanged','cross_same_seed_targets') if not args.ablate else ('cross_own_seeds_old_targets','cross_old_seed_facet_targets')
            for mode in modes:
                label=f'{direction_index}_{height}_{mode}'
                module=reference if mode=='single_unchanged' else cross
                robot=old if mode=='single_unchanged' else new
                capture_name='least_squares' if mode=='single_unchanged' else '_UNBOUNDED_LEAST_SQUARES'
                original,calls=solver_capture(module,capture_name,args.output/label)
                new.ik_seed_hints=None if mode=='cross_own_seeds_old_targets' else [seed.copy()]
                new.defer_finite_contact=True
                solve_targets,solve_inward=targets,inward
                solve_prior=seed.copy()
                if mode=='cross_old_seed_facet_targets':
                    contacts=cross._s12_rgb_contact_regions(info,direction,[height]*2,[0.,0.])
                    solve_targets=np.array([c['point_world_m'] for c in contacts])
                    solve_inward=-np.array([c['outward_normal_world'] for c in contacts])
                if mode=='cross_own_seeds_old_targets':
                    for line in (args.episode/'public_responses.jsonl').open():
                        obs=json.loads(line).get('observation',{})
                        if obs.get('step')==plan['step']:
                            solve_prior=np.asarray(obs['actual_q'])
                            break
                start=time.process_time()
                try:
                    q,meta=module.solve_target_ik(robot,solve_prior,solve_targets,solve_inward)
                finally:
                    setattr(module,capture_name,original)
                physical_gate=checker.check(q)
                row=dict(mode=mode,axis=direction, height=height, prior=solve_prior,targets=solve_targets,
                         inward=solve_inward,cpu_s=time.process_time()-start,solver_calls=calls,meta=meta,
                         common_endpoint_geometry=physical_gate,cross_posture=new.grasp_posture(q))
                row['position_normal_pass']=bool(max(meta['per_finger_error_m'])<.0008 and max(meta['normal_error_rad'])<.5)
                row['endpoint_pass']=bool(row['position_normal_pass'] and physical_gate['passed'] and new.grasp_posture(q)['passed'])
                report['trials'].append(row)
                save()
                print(json.dumps(serial(dict(label=label,cpu_s=row['cpu_s'],error_m=meta['per_finger_error_m'],normal=meta['normal_error_rad'],table=meta['table_clearance_m'],endpoint=row['endpoint_pass']))),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--episode',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ablate',action='store_true')
    run(parser.parse_args())
