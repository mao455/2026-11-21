exec(open(__file__.replace('replay_reserve.py','probe.py')).read().split('out={}')[0])
import time
results=[]
for label in ['threefinger_cylinder','wuji_56856']:
 ep=ROOT/'other_hands_v13'/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
 for line in (ep/'agent_trace.jsonl').open():
  r=json.loads(line)
  if r.get('op')!='note':continue
  d=json.loads(r['text'])
  if 's5_plan' in d:plan=d['s5_plan'];break
 info={k:np.array(v)if isinstance(v,list)else v for k,v in plan['info'].items()}
 for c in plan['candidates'][:3]:
  m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m);robot.ik_checker=s.SelfAwareGeometry(robot,info)
  q=np.array(c['q']);p=np.array(c['points']);n=np.array(c['inward']);rows=[]
  for amount in [.0005,.001,.002,.003,.0055,.0075]:
   target=s.close_ik(robot,q,p+n*amount);row=s.closure_target_report(robot,target,p,n,amount)
   delta=np.minimum(target-robot.lo,robot.hi-target)
   row['saturated_joint_names']=[robot.names[i]for i in robot.active_finger_indices if delta[i]<1e-5]
   rows.append(row)
  result=dict(label=label,candidate=m['candidate_id'],old_claimed_reserve_m=m['lift_tail_audits']['servo']['achievable_squeeze_m'],trials=rows);results.append(result)
  print(label,m['candidate_id'],[(r['requested_squeeze_m'][0],r['passed'],r['commanded_squeeze_m'])for r in rows],flush=True)
(Path(__file__).parent/'reserve_replay.json').write_text(json.dumps(results,indent=2))
