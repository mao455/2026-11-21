from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
out={}
for label in ['v28_wuji_15836','v27_xhand_15836']:
 ep=ROOT/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();plan=None;binding=None
 for line in (ep/'agent_trace.jsonl').open():
  d=json.loads(line)
  if d.get('op')!='note':continue
  n=json.loads(d['text'])
  if 's5_plan'in n:plan=n['s5_plan']
  if 's12_candidate_command_binding'in n:binding=n['s12_candidate_command_binding']
  if 's11_close_begin'in n:begin=n['s11_close_begin'];break
 c=max((c for c in plan['candidates']if binding['candidate_id'].startswith(c['meta']['candidate_id'])),key=lambda c:len(c['meta']['candidate_id']));m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
 start=begin['step'];steps={};contacts={};last_contact={};first_contact={}
 for line in (ep/'steps.jsonl').open():
  d=json.loads(line)
  if d['step']>=start and d['step']<=10200:steps[d['step']]=d
 for line in (ep/'all_hand_object_contacts.jsonl').open():
  d=json.loads(line);step=d['step'];rows=[]
  if step<start or step>10200:continue
  for con in d['contacts']:
   f=np.asarray(con['normal_forces_n']);norm=np.asarray(con['normals_world']);pts=np.asarray(con['points_world_m']);total=float(f.sum())
   if total>1e-5:
    last_contact[con['link']]=step;first_contact.setdefault(con['link'],step)
    rows.append(dict(link=con['link'],normal_force_n=total,weighted_normal=(f@norm/total).tolist(),point_z_mm=(pts[:,2]*1000).tolist(),minimum_separation_mm=1000*con['minimum_separation_m']))
  contacts[step]=rows
 wanted=sorted(set([s for s in steps if s%120==0 and s>=9200]+[min(last_contact.values())-1,max(last_contact.values())-1]))
 rows=[]
 for step in wanted:
  if step not in steps:continue
  d=steps[step];actual=np.asarray(d['actual_q']);cmd=np.asarray(d['target_q']);ap=robot.tips(actual)[0];cp=robot.tips(cmd)[0]
  rows.append(dict(step=step,phase=d['phase'],object_z_mm=1000*d['object_pose'][2],actual_tips_mm=(ap*1000).tolist(),command_tips_mm=(cp*1000).tolist(),span_actual_mm=1000*float(np.linalg.norm(ap[0]-ap[1])),span_command_mm=1000*float(np.linalg.norm(cp[0]-cp[1])),contacts=contacts.get(step+1,[])))
 out[label]=dict(candidate=m['candidate_id'],contact_links=robot.contact_links,inward=c['inward'],first_force_step=first_contact,last_force_step=last_contact,rows=rows)
 print(label,'first',first_contact,'last',last_contact)
 for row in rows:
  print(json.dumps({k:v for k,v in row.items()if k!='command_tips_mm'}),flush=True)
(ROOT/'lift_contact_trace_v30.json').write_text(json.dumps(dict(scope='OFFLINE private contact/object diagnosis joined to public encoder FK; never policy inputs',cases=out),indent=2))
