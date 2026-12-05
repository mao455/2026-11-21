from pathlib import Path
import sys,json
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
results=[]
for name in ['fixed_v4_xhand_cylinder','fixed_v5_xhand_56856']:
 run=root/name/'episode';ready=json.loads((run/'public/initial.json').read_text())
 s._ACTIVE_DESCRIPTION=ready['robot_description'];s.CAMERAS=tuple(ready['robot_description']['fingereye_calibration'])
 robot=s.Robot();info=s._S3_ESTIMATE(ready['observation'])
 volume=s._S3_VOLUME(robot,ready['robot_description']['fingereye_calibration'],info)
 initial_steps=[];checkpoints={};events=[];step=0;lastphase='';initial_end=None
 for line in (run/'agent_trace.jsonl').open():
  a=json.loads(line)
  if a['op']=='step':
   phase=a['phase']
   if phase=='observe_parallax' and lastphase!='observe_parallax' and not initial_steps:initial_steps.append(step)
   events.append((step,0,a['target_q']));step+=a['steps'];lastphase=phase
   if phase in ['s5_early_rgb_settle','s5_near_rgb_settle']:checkpoints.setdefault(phase,step)
  elif a['op']=='note':
   try:n=json.loads(a['text'])
   except json.JSONDecodeError:continue
   if 'initial_rgb_active_view' in n:initial_steps.append(n['initial_rgb_active_view']['step'])
   if 'initial_rgb_observation_result' in n:initial_end=n['initial_rgb_observation_result']['step']
 observations={}
 for line in (run/'public_responses.jsonl').open():
  a=json.loads(line);obs=a.get('observation',{})
  if 'step' in obs:
   observations[obs['step']]=obs;events.append((obs['step'],1,obs['actual_q']))
 for step in dict.fromkeys(initial_steps+[initial_end]):
  report=volume.carve(observations[step],fuse=True)
 state=dict(info=info,volume=volume,obs=observations[initial_end],actual_grasps=0,robot=robot)
 refined,_=s.s5_rgb_envelope(state,report);state['info']=refined
 state.update(checker=s.SelfAwareGeometry(robot,refined),rgb_static_fusion_open=True,rgb_static_fusion_floor=float(np.asarray(refined['collision_points'])[:,2].max())+.001)
 previous=initial_end;closed=None
 for phase,end in checkpoints.items():
  for step,kind,q in sorted(events,key=lambda row:row[:2]):
   if previous<=step<=end:
    s._s5_track_static_fusion_clearance(state,q)
    if not state['rgb_static_fusion_open'] and closed is None:closed=(step,kind)
  obs=observations[end];allowed=s._s5_static_rgb_fusion_allowed(state,phase,s.s9_exposure(obs))
  row=dict(case=name,phase=phase,step=end,allowed=allowed,first_closed=closed)
  if allowed:
   report=volume.carve(obs,fuse=True);row['carve']={k:report.get(k) for k in ['valid','reason','occupied_voxels','fused_frames']}
   if report.get('valid'):
    state['obs']=obs;refined,_=s.s5_rgb_envelope(state,report);state['info']=refined;state['checker']=s.SelfAwareGeometry(robot,refined)
    row['height_m']=float(np.ptp(volume.points[:,2]));_,registration=s.register_rgb_rigid(volume,obs,refined)
    row['registration']=registration
  results.append(row);print(json.dumps(row),flush=True);previous=end+1
(root/'replay_clearance_fusion.json').write_text(json.dumps(results,indent=2))
