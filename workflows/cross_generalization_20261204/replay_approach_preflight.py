from pathlib import Path
import sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(SOURCE))
import strategy as s
run=ROOT/'fixed_v4_xhand_56856/episode'
ready=json.loads((run/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=ready['robot_description']
notes=[]
for line in (run/'agent_trace.jsonl').open():
 row=json.loads(line)
 if row['op']=='note':
  try:notes.append(json.loads(row['text']))
  except json.JSONDecodeError:pass
plan=next(n['s5_plan'] for n in notes if 's5_plan' in n)
meta=next(c for c in plan['rejected'] if c.get('approach_search'))
robot=s.Robot();robot.select_pair(meta['contact_fingers'],meta['hand_contact_regions']);s.apply_contact_geometry(robot,meta)
info={k:np.asarray(v) if isinstance(v,list) else v for k,v in plan['info'].items()}
checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker;robot.ik_surface_info=info
q=np.array(meta['q']);points=robot.tips(q)[0];inward=np.array(meta['inward'])
print('closed endpoint',checker.check(q), 'idle joints',robot.unused_finger_indices.tolist(),flush=True)
initial=np.array(next(n['initial_rgb_observation_result']['exposure_q'] for n in notes if 'initial_rgb_observation_result' in n))
started=time.perf_counter()
acts=s._S3_APPROACH(robot,q,points,inward,initial)
report=dict(elapsed_s=time.perf_counter()-started,search=robot.approach_search,returned_path=s._s12_path_gate(robot,checker,initial,acts))
(ROOT/'approach_preflight_replay.json').write_text(json.dumps(report,indent=2))
print('elapsed',report['elapsed_s'],'selected',any(a.get('selected') for a in robot.approach_search),flush=True)
for a in robot.approach_search:print(a['opening_m'],a['palm_rise_m'],a.get('approach_suffix',{}).get('first_rejection'),flush=True)
