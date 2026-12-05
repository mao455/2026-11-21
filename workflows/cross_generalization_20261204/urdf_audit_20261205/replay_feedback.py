exec(open(__file__.replace('replay_feedback.py','probe.py')).read().split('out={}')[0])
from motor_feedback import pad_interval_feedback
report=[]
for label in ['wuji_56856','threefinger_cylinder','wuji_cylinder']:
 ep=ROOT/'other_hands_v13'/label/'episode';ready=json.loads((ep/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=ready['robot_description'];robot=s.Robot();observations={}
 for line in (ep/'public_responses.jsonl').open():
  ob=json.loads(line).get('observation',{})
  if 'step'in ob:observations[ob['step']]=ob
 step=0;commands={0:ready['observation']['actual_q']}
 rows=[]
 for line in (ep/'agent_trace.jsonl').open():
  r=json.loads(line)
  if r.get('op')=='step':step+=r['steps'];commands[step]=r['target_q']
  if r.get('op')!='note':continue
  d=json.loads(r['text'])
  if 's12_candidate_command_binding'in d:
   patches=d['s12_candidate_command_binding']['selected_patches'];robot.select_pair([p['finger']for p in patches]);robot.contact_points=np.array([p['point_m']for p in patches]);robot.contact_normals=np.array([p['outward_normal']for p in patches]);robot.selected_patches=patches
  if 's5_closure_response'not in d:continue
  v=d['s5_closure_response'];e=v['features'];b,a=e['step_before'],e['step_after']
  if b not in observations or a not in observations:continue
  task=pad_interval_feedback(robot,observations[b],observations[a],commands[b],commands[a])
  old={f:{k:m.get(k)for k in ['settled','drive_deficit','tracking_ratio','max_abs_qvel','evidence_state']}for f,m in e['motor']['fingers'].items()}
  rows.append(dict(step=a,round=v['round'],old=old,new=task))
 report.append(dict(label=label,intervals=rows))
 print(label,'intervals',len(rows),'old_resistance',sum(m.get('evidence_state')=='settled_resistance_proxy'for row in rows for m in row['old'].values()),'new_resistance',sum(m['evidence_state']=='settled_resistance_proxy'for row in rows for m in row['new']['fingers'].values()),flush=True)
(Path(__file__).parent/'feedback_replay.json').write_text(json.dumps(report,indent=2))
