from pathlib import Path
from types import SimpleNamespace
import copy,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
if '--before' in sys.argv:SOURCE=ROOT/'master_cross_trace/cross_v11'
sys.path.insert(0,str(SOURCE))
import strategy as s
run=ROOT/'master_cross_trace/cross_v11_15836/episode'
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
print('base',base['meta'].get('contact_target_method'),flush=True)
updates=[(step,n['selected_surface_update']) for step,n in notes if 'selected_surface_update' in n]
old_repair=next(n['local_rgb_repair'] for _,n in notes if 'local_rgb_repair' in n)
bindings=[(step,n['s12_candidate_command_binding']) for step,n in notes if 's12_candidate_command_binding' in n]
results=[]
for number,(rgb_step,update) in enumerate(updates[:2]):
 report=volume.carve(observations[rgb_step],fuse=True)
 assert report['valid'],report
 state['obs']=observations[rgb_step];refined,_=s.s5_rgb_envelope(state,report)
 actual_step=8100 if number==0 else rgb_step
 state.update(info=refined,checker=s.SelfAwareGeometry(robot,refined),obs=observations[actual_step],last=np.array(commands[actual_step]))
 binding=max((item for item in bindings if item[0]<actual_step),key=lambda item:item[0])[1]
 candidate=copy.deepcopy(base);candidate['q']=np.array(binding['planned_q'])
 candidate['meta']['targets']=update['previous_targets_m'];candidate['meta']['candidate_id']=binding['candidate_id']
 candidate['inward']=-np.array(update['previous_normals'])
 robot.select_pair(candidate['meta']['contact_fingers'],candidate['meta']['hand_contact_regions']);s.apply_contact_geometry(robot,candidate['meta'])
 candidate['points']=robot.tips(candidate['q'])[0];state['c']=candidate
 emitted=[];state['ctx']=SimpleNamespace(note=lambda text:emitted.append(json.loads(text)))
 start=time.process_time();passed=s._s5_local_rgb_repair(state,update)
 row=dict(checkpoint='early' if number==0 else 'near',rgb_step=rgb_step,actual_step=actual_step,passed=passed,cpu_s=time.process_time()-start,
          previous_cpu_s=old_repair['cpu_s'] if number==0 else None,
          repair=next(n['local_rgb_repair'] for n in emitted if 'local_rgb_repair' in n),
          scope='archived public RGB, measured q and commands; no private object geometry or pose')
 results.append(row);print(json.dumps({k:v for k,v in row.items() if k!='repair'}),flush=True);print('rejection',row['repair'].get('first_rejection'),row['repair'].get('path',{}).get('first_rejection'),flush=True)
 if passed:base=copy.deepcopy(state['c'])
 (ROOT/('master_cross_trace/replay_local_rgb_exact_before.json' if '--before' in sys.argv else 'master_cross_trace/replay_local_rgb_exact_after.json')).write_text(json.dumps(results,indent=2))
