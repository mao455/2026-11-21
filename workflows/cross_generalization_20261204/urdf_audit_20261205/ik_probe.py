exec(open(__file__.replace('ik_probe.py','probe.py')).read().split('out={}')[0])
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
label='threefinger_cylinder';ep=ROOT/'other_hands_v13'/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();report=[]
for line in (ep/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')!='note':continue
 d=json.loads(r['text'])
 if 's12_candidate_command_binding' in d:
  binding=d['s12_candidate_command_binding'];patches=binding['selected_patches'];robot.select_pair([p['finger']for p in patches]);robot.contact_points=np.array([p['point_m']for p in patches]);robot.contact_normals=np.array([p['outward_normal']for p in patches]);robot.selected_patches=patches
 if 's11_close_begin' in d:points=np.array(d['s11_close_begin']['points']);q0=np.array(binding['planned_q']);inward=robot.tips(q0)[1]
 if 's5_closure_action' not in d:continue
 a=d['s5_closure_action']
 if a['round'] not in [6,13,20]:continue
 q=np.array(a['target_q']);goals=points+inward*np.array(a['squeeze_m'])[:,None];p,n,_,_=robot.tips(q);R=Rotation.from_euler('ZYX',q[3:6]);ids=np.r_[robot.base_indices,robot.active_finger_indices];lo=robot.lo[ids]+1e-7;hi=robot.hi[ids]-1e-7
 lo[:3]=q0[:3]-.006;hi[:3]=q0[:3]+.006;lo[3:6]=-.12;hi[3:6]=.12
 def decode(x):
  out=q.copy();out[ids]=x;out[3:6]=(Rotation.from_rotvec(x[3:6])*R).as_euler('ZYX');out[3:6]+=2*np.pi*np.round((q[3:6]-out[3:6])/(2*np.pi));return out
 def fun(x):
  v=decode(x);pp,nn,_,_=robot.tips(v);return np.r_[(pp-goals).ravel()*1500,(nn-n).ravel(),x[3:6]*.2,(v[robot.active_finger_indices]-q[robot.active_finger_indices])*.03]
 x=q[ids].copy();x[3:6]=0;fit=least_squares(fun,np.clip(x,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=100,x_scale=np.r_[np.full(3,.01),np.full(len(ids)-3,.3)]);qq=decode(fit.x)
 row=dict(step=a['step'],round=a['round'],before_mm=(1000*np.linalg.norm(p-goals,axis=1)).tolist(),after_mm=(1000*np.linalg.norm(robot.tips(qq)[0]-goals,axis=1)).tolist(),posture=robot.grasp_posture(qq),q=qq.tolist());report.append(row);print({k:v for k,v in row.items()if k!='q'},flush=True)
(Path(__file__).parent/'ik_probe.json').write_text(json.dumps(report,indent=2))
