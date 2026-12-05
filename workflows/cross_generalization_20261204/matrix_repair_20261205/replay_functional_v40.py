from pathlib import Path
import sys,json,time,itertools
import numpy as np
M=Path(__file__).resolve().parent;sys.path.insert(0,str(M/'source_v40functional'))
import strategy as s
from trace_probe_coverage import public_voxel_info
from kinematic_candidates import KinematicCandidateBank
results=[]
for case in ('v35init_wuji_15836','v35init_threefinger_15836'):
 ep=M/case/'episode';d=json.loads((ep/'public/initial.json').read_text())['robot_description'];hand='v35init_wuji_cylinder' if 'wuji'in case else case
 new=json.loads((M/'integration_v40'/hand/'description.json').read_text());d['pads']=new['pads'];s._ACTIVE_DESCRIPTION=d;robot=s.Robot();prior=np.array(d['initial_q'])
 for x in map(json.loads,(ep/'agent_trace.jsonl').read_text().splitlines()):
  if x['op']!='note':continue
  plan=json.loads(x['text']).get('s5_plan')
  if plan:break
 info,_=public_voxel_info(plan['info']);checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker;robot.ik_contact_info=None;robot.ik_surface_info=None
 bank=KinematicCandidateBank(robot,prior,checker);proposals=[]
 for group in itertools.combinations(robot.catalog,2):
  robot.select_pair(group)
  for axis in ([1,0,0],[-1,0,0],[0,1,0],[0,-1,0]):
   for height in (.35,.55):
    contacts=s._s12_precontact_opposition(info,axis,height)
    if not contacts:continue
    goals=np.array([c['point_world_m']for c in contacts]);inward=-np.array([c['outward_normal_world']for c in contacts]);score,hints=bank.rank(goals,inward);proposals.append((score,group,goals,inward,hints))
 proposals.sort(key=lambda r:r[0]);seen=set();chosen=[]
 for row in proposals:
  if row[1]not in seen:chosen.append(row);seen.add(row[1])
 for rank,(score,group,goals,inward,hints)in enumerate(chosen[:5]):
  robot.select_pair(group);robot.ik_seed_hints=hints;start=time.perf_counter();q,meta=s.solve_target_ik(robot,prior,goals,inward)
  row=dict(case=case,group=group,coarse_score=score,position_error_m=meta['per_finger_error_m'],normal_error_rad=meta['normal_error_rad'],solver_feasible=meta.get('feasible'),geometric_gate=meta.get('source_clearance',{}).get('passed'),q=q.tolist(),wall_s=time.perf_counter()-start)
  results.append(row);print(json.dumps(row),flush=True);(M/'functional_ik_replay_v40.json').write_text(json.dumps(results,indent=2))
