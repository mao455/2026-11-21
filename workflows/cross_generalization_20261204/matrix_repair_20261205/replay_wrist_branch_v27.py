from pathlib import Path
import json,sys,numpy as np,time
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
EP=ROOT/'v23_threefinger_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 's5_plan'in d:plan=d['s5_plan'];break
for line in (EP/'public_responses.jsonl').open():
 o=json.loads(line).get('observation',{})
 if o.get('step')==plan['step']:initial=np.array(o['actual_q']);break
c=plan['candidates'][0];m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()};checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
q=np.array(c['q']);b=robot.base_indices[3:];alt=q.copy();alt[b]=[q[b[0]]+np.pi,np.pi-q[b[1]],q[b[2]]+np.pi];alt[b]=(alt[b]+np.pi)%(2*np.pi)-np.pi
import copy
robot.surface_search_start_cpu=time.process_time();robot.candidate_cpu_budget_s=90.
robot.closure_preview_cap=s.S5_FIRST_CAP
meta=copy.deepcopy(m)
candidate=s._s12_complete_candidate(robot,checker,initial,q,np.array(c['inward']),meta,True)
row=dict(scope='actual candidate wrapper public replay; full path and nominal closure, no physics success claim',complete=candidate is not None)
if candidate is not None:
 row.update(selected_q=candidate['q'].tolist(),choice=meta.get('wrist_coordinate_choice'),path=meta['path_audit'],closure=meta['lift_tail_audits']['servo'],approach_steps=sum(n for _,n,_ in candidate['prefix']),contact_delta_m=float(np.linalg.norm(candidate['points']-np.array(c['points']),axis=1).max()))
else:row['rejection']=meta.get('first_rejection_detail')
(ROOT/'wrist_branch_wrapper_v27.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
