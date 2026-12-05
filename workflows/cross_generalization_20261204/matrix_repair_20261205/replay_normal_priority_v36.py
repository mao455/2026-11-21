"""Compare normal priorities at identical archived public contact hypotheses."""
from pathlib import Path
import json,sys,time,copy
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from trace_probe_coverage import public_voxel_info

for case in sys.argv[1:]:
    ep=ROOT/case/'episode'
    s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description']
    robot=s.Robot()
    for line in (ep/'agent_trace.jsonl').open():
        event=json.loads(line)
        if event.get('op')!='note':continue
        plan=json.loads(event['text']).get('s5_plan')
        if plan is not None:break
    info,_=public_voxel_info(plan['info']);checker=s.SelfAwareGeometry(robot,info)
    robot.ik_checker=checker;robot.ik_contact_info=info;robot.ik_surface_info=None
    rows=sorted((r for r in plan['rejected'] if r.get('first_rejection')=='per_finger_normal'),
                key=lambda r:max(r['normal_error_rad']))[:3]
    results=[]
    for row in rows:
        for weight in (2.5,12.):
            robot.select_pair(row['contact_fingers'],row['hand_contact_regions'])
            s.apply_contact_geometry(robot,row)
            prior=np.array(row['q']);robot.ik_seed_hints=[prior.copy()]
            started=time.perf_counter()
            q,meta=s.solve_target_ik(robot,prior,np.array(row['original_target_centers']),
                np.array(row['inward']),normal_weight=weight)
            merged=dict(copy.deepcopy(row),**meta)
            for k in ('first_rejection','first_rejection_detail','stage3_reject'):
                merged.pop(k,None)
            passed=s._s12_endpoint_gate(robot,q,merged,checker,prior)
            result=dict(candidate=row.get('candidate_id'),weight=weight,passed=passed,
                before_error=row['error_m'],before_angles=row['normal_error_rad'],
                after_error=meta['error_m'],after_angles=meta['normal_error_rad'],
                rejection=merged.get('first_rejection'),wall_s=time.perf_counter()-started,
                q=q.tolist(),meta=merged)
            results.append(result)
            print(case,json.dumps({k:v for k,v in result.items() if k not in ['q','meta']}),flush=True)
            (ROOT/(case+'_normal_v36.json')).write_text(json.dumps(results,indent=2))
