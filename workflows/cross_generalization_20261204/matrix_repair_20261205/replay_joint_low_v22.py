from pathlib import Path
import sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source_v22'))
import strategy as s
from kinematic_candidates import KinematicCandidateBank,joint_region_proposals
EP=ROOT/'v20_threefinger_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  n=json.loads(r['text'])
  if 's5_plan'in n:plan=n['s5_plan'];break
for line in (EP/'public_responses.jsonl').open():
 o=json.loads(line).get('observation',{})
 if o.get('step')==plan['step']:obs=o
info={k:np.array(v)if isinstance(v,list)else v for k,v in plan['info'].items()}
cloud=info['collision_points'];n=len(cloud)//8;points=cloud[:n]+.0005
rebuilt=np.concatenate([points+[a,b,c]for a in [-.0005,.0005]for b in [-.0005,.0005]for c in [-.0005,.0005]])
np.testing.assert_allclose(rebuilt,cloud,atol=1e-12)
info['rgb_occupied_points']=points;info['rgb_voxel_m']=.001
q=np.array(obs['actual_q']);checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
bank=KinematicCandidateBank(robot,q,checker)
import itertools
axis=np.array(plan['axis_world']);heights=s.observed_height_fractions(info)
heights=sorted(heights,key=lambda h:abs(info['table_z']+max(.004,2*info['half'][2]*h)-np.mean(points[:,2])))[:1]
rows=[]
for h,direction,sign,group in itertools.product(heights,[axis,np.cross([0.,0.,1.],axis)],(1.,-1.),itertools.combinations(robot.catalog,2)):
 robot.select_pair(group)
 contacts=s._s12_precontact_opposition(info,direction*sign,h)
 goals=np.array([v['point_world_m']for v in contacts]);inward=-np.array([v['outward_normal_world']for v in contacts])
 for row in joint_region_proposals(bank,goals,inward,limit=1):row.update(group=group,goals=goals,inward=inward,height=h);rows.append(row)
print('proposals',len(rows),flush=True)
result=dict(scope='CPU diagnostic using public RGB/q and URDF only; no trajectory or physics success claim',rows=[])
for row in sorted(rows,key=lambda row:row['score'])[:5]:
 robot.select_pair(row['group'],row['regions']);robot.ik_surface_info=None;robot.ik_contact_info=None;robot.ik_seed_hints=[row['q']]
 solution,meta=s.solve_target_ik(robot,q,row['goals'],row['inward'])
 summary=dict(group=row['group'],regions=row['regions'],height=row['height'],seed_score=row['score'],error=meta['per_finger_error_m'],normal=meta['normal_error_rad'],geometry=meta['source_clearance']['passed'],points=robot.tips(solution)[0].tolist(),q=solution.tolist())
 result['rows'].append(summary);(ROOT/'joint_low_replay_v22.json').write_text(json.dumps(result,indent=2));print(json.dumps(summary),flush=True)
 if max(summary['error'])<.0008 and max(summary['normal'])<.5 and summary['geometry']:break
