"""Public RGB-only side-view search; no object assets or part annotations."""
import numpy as np,time
from scipy.spatial.transform import Rotation

def propose(s,robot,volume,info,checker,initial,cpu_s=35.):
    start=time.process_time();b=robot.base_indices;f=robot.all_finger_indices
    center=np.asarray(info['center']);rho=max(2.5*max(info['half'][:2]),.025)
    calibration=volume.calibration;rows=[];cache=[];trials=[]
    for fraction in (None,.25,.5):
      for tilt in (np.pi/3,np.pi/2,np.pi/6):
       for yaw in (0.,np.pi/2,np.pi,-np.pi/2):
        q=np.asarray(initial).copy();q[b[:3]]=0
        if fraction is not None:q[f]=robot.lo[f]+fraction*(robot.hi[f]-robot.lo[f])
        q[b[3:]]=Rotation.from_matrix(Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('y',tilt).as_matrix()@robot.upright_reference).as_euler('ZYX')
        poses=robot.fk(q);vertices=robot.vertices(poses);low=vertices[:,2].min();q[b[2]]=.003-low
        for camera,c in calibration.items():
          T=poses[c['camera_link']];cz=T[2,3]+q[b[2]];dz=cz-center[2]
          if not .002<cz<.035:continue
          forward=-T[:3,2];horizontal=forward[:2]
          if np.linalg.norm(horizontal)<.5:continue
          horizontal/=np.linalg.norm(horizontal);qq=q.copy();qq[b[:2]]=center[:2]-horizontal*rho-T[:2,3]
          if np.any(qq<robot.lo)or np.any(qq>robot.hi):continue
          if any(np.max(abs(qq-x))<1e-5 for x in cache):continue
          cache.append(qq)
          newposes=robot.fk(qq);points=np.array([center,center+[0,0,-info['half'][2]*.7],center+[0,0,info['half'][2]*.7]])
          uv,dist,valid=volume.project(camera,points,newposes[c['camera_link']])
          if not valid.all():continue
          separation=float(np.linalg.norm(uv[2]-uv[1]));elevation=abs(dz)/rho
          if elevation>.7:continue
          rows.append((separation/(1+elevation),qq,camera,separation,elevation))
    rows.sort(key=lambda x:x[0],reverse=True)
    for score,target,camera,separation,elevation in rows:
      if time.process_time()-start>cpu_s:break
      endpoint=checker.check(target)
      if not endpoint['passed']:continue
      poses=robot.fk(target);T=poses[calibration[camera]['camera_link']];points=np.array([center,center+[0,0,-info['half'][2]*.7],center+[0,0,info['half'][2]*.7]])
      rays=points-T[:3,3];dist=np.linalg.norm(rays,axis=1);depth=volume.visibility.depth(poses,{camera:(T,(rays/dist[:,None])@T[:3,:3])})[camera]
      if np.any(dist>=depth-.0005):continue
      raised=np.array(initial).copy();raised[b[2]]=.45
      fingers=raised.copy();fingers[f]=target[f]
      waypoints,orders=s.observation_digit_route(robot,checker,raised,fingers,max_orders=24)
      if waypoints is None:continue
      formed=target.copy();formed[b[:3]]=raised[b[:3]]
      translated=target.copy();translated[b[2]]=raised[b[2]]
      stages=[(raised,'observe_side_raise')]+[(x,'observe_side_fingers')for x in waypoints]+[(formed,'observe_side_orient'),(translated,'observe_side_translate'),(target,'observe_side_down')]
      acts=[];cur=np.array(initial).copy()
      for end,phase in stages:acts+=s.smooth_segment(cur,end,s._s3_steps(end-cur,minimum=48),phase);cur=end
      audit=s._s12_path_gate(robot,checker,initial,acts)
      record=dict(camera=camera,q=target.tolist(),separation_px=separation,elevation=elevation,path_audit=audit)
      trials.append(record)
      if audit['passed']:return dict(passed=True,selected=record,path=acts,trials=trials,candidate_count=len(rows),cpu_s=time.process_time()-start)
    return dict(passed=False,trials=trials,candidate_count=len(rows),cpu_s=time.process_time()-start)

