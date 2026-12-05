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
reports=[]
for opening,rise in [(o,h) for h in (.0225,.045) for o in (.003,.006,.0015)]:
 started=time.perf_counter();curve=s.coupled_opening_curve(robot,q,points,inward,opening,rise)
 opened=s.clear_unused_digits(robot,curve[0]);ids=robot.unused_finger_indices
 for mode in ['constant_idle','interpolated_idle','original_idle']:
  nodes=[a.copy() for a in curve]
  for i,node in enumerate(nodes):
   if mode=='constant_idle':node[ids]=opened[ids]
   elif mode=='interpolated_idle':node[ids]=opened[ids]+(q[ids]-opened[ids])*i/(len(nodes)-1)
  acts=[]
  for a,b in zip(nodes,nodes[1:]):acts+=s.smooth_segment(a,b,s._s3_steps(b-a,24,.04,.65),'route_close')
  report=s._s12_path_gate(robot,checker,nodes[0],acts)
  row=dict(opening=opening,rise=rise,mode=mode,elapsed=time.perf_counter()-started,audit=report)
  reports.append(row);print(json.dumps(row),flush=True)
(ROOT/'approach_curve_comparison.json').write_text(json.dumps(reports,indent=2))
