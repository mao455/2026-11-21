from pathlib import Path
from types import SimpleNamespace
import copy,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(SOURCE))
import strategy as s
run=ROOT/'fixed_v7_xhand_56856/episode'
ready=json.loads((run/'public/initial.json').read_text())
s._ACTIVE_DESCRIPTION=ready['robot_description'];s.CAMERAS=tuple(s._ACTIVE_DESCRIPTION['fingereye_calibration']);s.STAGE3_SUPPORT_CAMERAS=s.CAMERAS
robot=s.Robot();info=s._S3_ESTIMATE(ready['observation'])
volume=s._S3_VOLUME(robot,s._ACTIVE_DESCRIPTION['fingereye_calibration'],info)
notes=[];initial_steps=[];step=0;lastphase='';commands={}
for line in (run/'agent_trace.jsonl').open():
 row=json.loads(line)
 if row['op']=='step':
  if row['phase']=='observe_parallax' and lastphase!='observe_parallax' and not initial_steps:initial_steps.append(step)
  step+=row['steps'];commands[step]=row['target_q'];lastphase=row['phase']
 elif row['op']=='note':
  try:n=json.loads(row['text'])
  except ValueError:continue
  notes.append((step,n))
  if 'initial_rgb_active_view' in n:initial_steps.append(n['initial_rgb_active_view']['step'])
  if 'initial_rgb_observation_result' in n:initial_end=n['initial_rgb_observation_result']['step']
observations={}
for line in (run/'public_responses.jsonl').open():
 obs=json.loads(line).get('observation',{})
 if 'step' in obs:observations[obs['step']]=obs
for step in dict.fromkeys(initial_steps+[initial_end]):report=volume.carve(observations[step],fuse=True)
state=dict(robot=robot,info=info,volume=volume,obs=observations[initial_end],attempt=1,actual_grasps=0)
refined,_=s.s5_rgb_envelope(state,report);state['info']=refined
plan=next(n['s5_plan'] for _,n in notes if 's5_plan' in n)
base=plan['candidates'][0]
updates=[(step,n['selected_surface_update']) for step,n in notes if 'selected_surface_update' in n]
old_repair=next(n['local_rgb_repair'] for _,n in notes if 'local_rgb_repair' in n)
bindings=[(step,n['s12_candidate_command_binding']) for step,n in notes if 's12_candidate_command_binding' in n]
results=[]
for number,(rgb_step,update) in enumerate(updates[:1]):
 report=volume.carve(observations[rgb_step],fuse=True)
 assert report['valid'],report
 state['obs']=observations[rgb_step];refined,_=s.s5_rgb_envelope(state,report)
 actual_step=7128 if number==0 else rgb_step
 state.update(info=refined,checker=s.SelfAwareGeometry(robot,refined),obs=observations[actual_step],last=np.array(commands[actual_step]))
 binding=max((item for item in bindings if item[0]<actual_step),key=lambda item:item[0])[1]
 candidate=copy.deepcopy(base);candidate['q']=np.array(binding['planned_q'])
 candidate['meta']['targets']=update['previous_targets_m'];candidate['meta']['candidate_id']=binding['candidate_id']
 candidate['inward']=-np.array(update['previous_normals'])
 robot.select_pair(candidate['meta']['contact_fingers'],candidate['meta']['hand_contact_regions']);s.apply_contact_geometry(robot,candidate['meta'])
 candidate['points']=robot.tips(candidate['q'])[0];state['c']=candidate
 emitted=[];state['ctx']=SimpleNamespace(note=lambda text:emitted.append(json.loads(text)))

 robot.ik_checker=state['checker'];robot.ik_contact_info=refined;robot.ik_surface_info=None
 robot.ik_seed_hints=[candidate['q']];robot.surface_search_start_cpu=time.process_time();robot.candidate_cpu_budget_s=12.
 inward=-np.array(update['updated_normals']);targets=np.array(update['updated_targets_m'])
 q,meta=s.solve_target_ik(robot,np.array(state['obs']['actual_q']),targets,inward)
 robot.ik_seed_hints=None
 for key in ['contact_fingers','hand_contact_regions','hand_contact_points_local_m','hand_contact_cells_local_m','contact_regions']:
  if key in candidate['meta']:meta[key]=candidate['meta'][key]
 assert s._s12_endpoint_gate(robot,q,meta,state['checker'],np.array(state['obs']['actual_q']),True)
 points=robot.tips(q)[0];actual=np.array(state['obs']['actual_q']);last=state['last']
 results=[]
 for opening,rise in [(.003,.0225),(.006,.0225),(.0015,.0225),(.003,0.)]:
  started=time.process_time()
  curve=s.coupled_opening_curve(robot,q,points,inward,opening,rise) if rise else None
  opened=curve[0] if curve else s.close_ik(robot,q,points-inward*opening)
  opened=s.clear_unused_digits(robot,opened)
  prefix=s._s5_motion_path(last,actual,24,'s5_local_rgb_sync')+s._s5_motion_path(actual,opened,s._s3_steps(opened-actual,minimum=48),'descend')
  if curve is not None:
   ids=robot.unused_finger_indices
   for index,node in enumerate(curve):
    fraction=index/(len(curve)-1);node[ids]=opened[ids]+fraction*(q[ids]-opened[ids])
   for a,b in zip(curve,curve[1:]):prefix+=s.smooth_segment(a,b,s._s3_steps(b-a,24,.04,.65),'route_close')
  trial_meta=dict(meta)
  c=s._s12_complete_candidate(robot,state['checker'],last,q,inward,trial_meta,True,command_prefix=prefix)
  row=dict(opening_m=opening,rise_m=rise,passed=c is not None,cpu_s=time.process_time()-started,first_rejection=trial_meta.get('first_rejection'),detail=trial_meta.get('first_rejection_detail'),opened=opened.tolist())
  results.append(row);print(json.dumps(row),flush=True)
  (ROOT/'probe_local_coupled.json').write_text(json.dumps(results,indent=2))
  if c is not None:break
