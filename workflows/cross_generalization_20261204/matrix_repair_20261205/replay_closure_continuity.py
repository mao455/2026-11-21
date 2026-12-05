"""Same target/bounds, compare closure solution continuity; no physical command."""
from pathlib import Path
import sys,json,inspect,numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'source_v34'))
import strategy as s
EP=ROOT/'v32_threefinger_cylinder/episode';d=json.loads((EP/'public/initial.json').read_text())['robot_description'];s._ACTIVE_DESCRIPTION=d;robot=s.Robot()
notes=[]
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':notes.append(json.loads(r['text']))
binding=None;point=None;info=None;before=None;old=None;inward=None
for n in notes:
 if 's5_plan'in n:info=n['s5_plan']['info']
 if 's12_candidate_command_binding'in n:binding=n['s12_candidate_command_binding']
 if 'selected_surface_update'in n:inward=-np.array(n['selected_surface_update']['previous_normals'])
 if 's11_close_begin'in n:point=np.array(n['s11_close_begin']['points'])
 if 's11_probe_tracking'in n and n['s11_probe_tracking']['step']==9948:before=np.array(n['s11_probe_tracking']['target_q'])
 if 's5_closure_action'in n and n['s5_closure_action']['step']==9948:old=n['s5_closure_action'];break
patches=binding['selected_patches'];robot.select_pair([p['finger']for p in patches]);robot.selected_patches=patches
robot.contact_links=tuple(p['link']for p in patches);robot.contact_points=np.array([p['point_m']for p in patches]);robot.contact_normals=np.array([p['outward_normal']for p in patches])
info={k:np.array(v)if isinstance(v,list)else v for k,v in info.items()};robot.ik_checker=s.SelfAwareGeometry(robot,info)
reference=np.array(binding['planned_q']);reference[robot.unused_finger_indices]=before[robot.unused_finger_indices]
targets=point+inward*np.array(old['squeeze_m'])[:,None]
assert np.max(np.linalg.norm(robot.tips(reference)[0]-point,axis=1))<1e-8
source=inspect.getsource(s._solve_close_ik_bounded)
source=source.replace('def _solve_close_ik_bounded(', 'def local_solve(').replace('rotation_limit=0.):','rotation_limit=0., movement_reference=None):')
source=source.replace('(cur[selected] - reference[selected]) * .03', '(cur[selected] - movement_reference[selected]) * .03')
ns=dict(s.__dict__);exec(source,ns);solve=ns['local_solve']
previous_points=robot.tips(before)[0]
rows=[]
for label,q in [('recorded',np.array(old['target_q'])),('original_replay',s.close_ik(robot,reference,targets)),('continuation',solve(robot,reference,targets,translation_limit=s.closure_translation_limit(robot,reference,targets),seed=before,movement_reference=before))]:
 p=robot.tips(q)[0]
 path,audit=s._s5_incremental_close_plan(robot,robot.ik_checker,before,before,q,n=60,cpu_deadline=1000.)
 row=dict(label=label,q=q.tolist(),palm_translation_m=float(np.linalg.norm(q[:3]-before[:3])),max_target_error_m=float(np.linalg.norm(p-targets,axis=1).max()),pad_step_m=np.linalg.norm(p-previous_points,axis=1).tolist(),whole_path=audit,point_normal_change=np.linalg.norm(robot.tips(q)[1]-robot.tips(before)[1],axis=1).tolist())
 rows.append(row);print(label,'wrist mm',row['palm_translation_m']*1000,'error um',row['max_target_error_m']*1e6,'pad step mm',np.array(row['pad_step_m'])*1000,'path',audit['passed'],flush=True)
(ROOT/'closure_continuity_replay.json').write_text(json.dumps(dict(scope=__doc__,reference=reference.tolist(),previous_command=before.tolist(),targets=targets.tolist(),rows=rows),indent=2)+'\n')
