exec(open(__file__.replace('replay_supported_ik.py','surface_audit.py')).read().split('notes=[]')[0])
r=json.loads((ROOT/'replay_inputs_v17.json').read_text());plan=r['plan'];binding=r['binding'];candidate=next(c for c in plan['candidates']if np.linalg.norm(np.array(c['q'])-binding['planned_q'])<1e-5)
info={k:np.array(v)if isinstance(v,list)else v for k,v in plan['info'].items()};info['rgb_occupied_points']=np.load(ROOT/'carving_replay.npz')['points_1.0'];info['rgb_voxel_m']=.001
meta=candidate['meta'];robot.select_pair(meta['contact_fingers'],meta['hand_contact_regions']);s.apply_contact_geometry(robot,meta);robot.ik_checker=s.SelfAwareGeometry(robot,info);robot.ik_surface_info=info
from contact_intent import ObservedContactSupport
support=ObservedContactSupport(info);old=np.array(candidate['q']);p=robot.tips(old)[0];inward=np.array(candidate['inward']);print('old',support.report(p+inward*.0003),flush=True)
q,new=s.solve_surface_ik(robot,old,np.array(meta['targets']),inward,info)
out=dict(before=support.report(p+inward*.0003),after=new['rgb_contact_support'],before_points=p.tolist(),after_points=robot.tips(q)[0].tolist(),new_meta=new)
(ROOT/'supported_ik_replay_v18.json').write_text(json.dumps(out,indent=2));print('after',new['rgb_contact_support'],new['per_finger_error_m'],new['normal_error_rad'],new['source_clearance']['passed'],flush=True)
