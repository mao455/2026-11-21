from pathlib import Path
import sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source_v21'))
import strategy as s
EP=ROOT/'v18_wuji_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description']
robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  n=json.loads(r['text'])
  if 's5_plan'in n:
   plan=n['s5_plan'];break
info={k:np.array(v)if isinstance(v,list)else v for k,v in plan['info'].items()}
info['rgb_occupied_points']=np.load(ROOT/'carving_replay_v18.npz')['points_1.0']
info['rgb_voxel_m']=.001
robot.ik_checker=s.SelfAwareGeometry(robot,info)
c=plan['candidates'][0];m=c['meta'];q=np.array(c['q']);axis=np.array(c['inward'][0]);axis[2]=0.;axis/=np.linalg.norm(axis)
robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
heights=s.observed_height_fractions(info)
result=dict(scope='CPU replay from public v18 RGB/q/URDF only, not a physical grasp trial',heights=list(heights),original_points=c['points'],rows=[])
for height in sorted(heights,key=lambda h:abs(h*2*info['half'][2]-np.median(info['rgb_occupied_points'][:,2])))[:2]:
 contacts=s._s12_precontact_opposition(info,axis,height)
 goals=np.array([v['point_world_m']for v in contacts]);inward=-np.array([v['outward_normal_world']for v in contacts])
 robot.ik_surface_info=None;robot.ik_contact_info=None;robot.ik_seed_hints=[q.copy()]
 start=time.perf_counter();solution,meta=s.solve_target_ik(robot,q,goals,inward)
 row=dict(height=height,goals=goals.tolist(),points=robot.tips(solution)[0].tolist(),q=solution.tolist(),inward=inward.tolist(),cpu_replay_wall_s=time.perf_counter()-start,meta=meta)
 result['rows'].append(row)
 (ROOT/'height_replay_v21.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(dict(height=height,points=row['points'],error=meta['per_finger_error_m'],normal=meta['normal_error_rad'],geometry=meta['source_clearance']['passed'])),flush=True)
