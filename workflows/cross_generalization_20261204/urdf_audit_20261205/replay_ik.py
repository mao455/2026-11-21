exec(open(__file__.replace('replay_ik.py','probe.py')).read().split('out={}')[0])
import time
from types import SimpleNamespace
reports=[]
for label in ['threefinger_15836','wuji_15836']:
 ep=ROOT/'other_hands_v13'/label/'episode';initial=json.loads((ep/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=initial['robot_description'];robot=s.Robot();notes=[]
 for line in (ep/'agent_trace.jsonl').open():
  row=json.loads(line)
  if row.get('op')=='note':notes.append(json.loads(row['text']))
 plan=next(n['s5_plan']for n in notes if 's5_plan' in n);info={k:np.array(v)if isinstance(v,list)else v for k,v in plan['info'].items()}
 cases=[]
 if label=='threefinger_15836':
  for r in plan['rejected']:
   if r.get('first_rejection')=='per_finger_position' and max(r['per_finger_error_m'])<.005 and max(r['normal_error_rad'])<.5:cases.append(r)
 else:
  # Rebuild the exact updated public RGB hull from the archived exposures.
  observations={}
  for line in (ep/'public_responses.jsonl').open():
   ob=json.loads(line).get('observation',{})
   if 'step' in ob:observations[ob['step']]=ob
  volume=s._S3_VOLUME(robot,initial['robot_description']['fingereye_calibration'],s._S3_ESTIMATE(initial['observation']))
  views=[];step=0;first_parallax=True
  for line in (ep/'agent_trace.jsonl').open():
   row=json.loads(line)
   if row.get('op')=='step':
    if row['phase']=='observe_parallax' and first_parallax:views.append(step);first_parallax=False
    step+=row['steps']
   if row.get('op')=='note':
    n=json.loads(row['text'])
    if 'initial_rgb_active_view' in n:views.append(n['initial_rgb_active_view']['step'])
    if 'initial_rgb_observation_result' in n:views.append(n['initial_rgb_observation_result']['step'])
    if 's5_early_rgb_checkpoint' in n:views.append(n['s5_early_rgb_checkpoint']['step']);break
  views=list(dict.fromkeys(views))
  for step in views: report=volume.carve(observations[step],fuse=True)
  state=dict(robot=robot,info=info,volume=volume,obs=observations[views[-1]])
  new_info,_=s.s5_rgb_envelope(state,report)
  if new_info is not None:info=new_info
  update=next(n['selected_surface_update']for n in notes if 'selected_surface_update'in n)
  r=dict(plan['candidates'][0]['meta']);r['q']=plan['candidates'][0]['q'];r['targets']=update['updated_targets_m'];r['inward']=(-np.array(update['updated_normals'])).tolist();cases=[r]
 for index,r in enumerate(cases[:5]):
  robot.select_pair(r['contact_fingers'],r['hand_contact_regions']);s.apply_contact_geometry(robot,r);robot.ik_checker=s.SelfAwareGeometry(robot,info);robot.ik_call_deadline=time.process_time()+30;robot.surface_search_start_cpu=time.process_time();robot.candidate_cpu_budget_s=30
  target=np.array(r['targets']);normal=np.array(r['inward']);seed=np.array(r['q']);intent=None if r.get('contact_target_method')=='precontact_opposition'else s.ContactIntent(robot,target,normal,info)
  start=time.process_time();q,result=s.polish_contact_feasibility(robot,seed,target,normal,intent)
  row=dict(label=label,index=index,old_error_mm=(np.array(r['per_finger_error_m'])*1000).tolist(),result=result,cpu_s=time.process_time()-start);reports.append(row);print(json.dumps(row),flush=True)
(Path(__file__).parent/'ik_replay.json').write_text(json.dumps(reports,indent=2))
