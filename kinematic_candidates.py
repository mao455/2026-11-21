"""Whole-hand FK ranks regions; exact meshes admit only actual IK/path solutions."""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc


class KinematicCandidateBank:
    def __init__(self, robot, prior, checker):
        self.robot=robot;self.checker=checker;self.prior=np.asarray(prior,float).copy()
        self.last_note=time.monotonic();self.rank_count=0
        active=sorted(robot.all_finger_indices,key=lambda i:robot.names[i])
        self.configs=[self.prior.copy()]
        for fraction in (.15,.4,.7):
            q=self.prior.copy();q[active]=robot.lo[active]+fraction*(robot.hi[active]-robot.lo[active]);self.configs.append(q)
        for values in qmc.Sobol(len(active),scramble=False).random_base2(6):
            q=self.prior.copy();q[active]=robot.lo[active]+values*(robot.hi[active]-robot.lo[active]);self.configs.append(q)
        self.poses=[];self.minimum_z=[];self.self_penalty=[]
        for q in self.configs:
            self.normalize(q);poses=robot.fk(q);self.poses.append(poses)
            low,penalty=self.geometry(poses);self.minimum_z.append(low);self.self_penalty.append(penalty)
            self.heartbeat('whole_hand_FK_seed_bank')
        self.cache={};self.groups={};self.table_z=checker.table_z

    def normalize(self,q):
        r=self.robot;q[:]=np.clip(q,r.lo+1e-7,r.hi-1e-7);q[r.base_indices]=0.

    def heartbeat(self,stage):
        now=time.monotonic()
        if now-self.last_note>=15. and hasattr(self.robot,'planning_note'):
            self.last_note=now
            self.robot.planning_note('planning_progress',dict(stage=stage,process_cpu_s=time.process_time(),observations_requested=False,physics_steps_requested=0))

    def geometry(self,poses):
        r=self.robot;c=self.checker
        low=float((r.vertices(poses)@r.upright_reference.T)[:,2].min())
        penalty=0.
        # Coarse separation is a seed score, never a collision certificate.
        # Full FCL on every random configuration previously consumed the CPU
        # budget before an actual contact candidate had even been optimized.
        if hasattr(c,'hulls') and len(c.pairs):
            bounds=[]
            for name in c.names:
                T=poses[name];vertices=c.hulls[name]@T[:3,:3].T+T[:3,3]
                bounds.append([vertices.min(0),vertices.max(0)])
            bounds=np.asarray(bounds);a,b=c.pairs[:,0],c.pairs[:,1]
            overlap=np.minimum(bounds[a,1],bounds[b,1])-np.maximum(bounds[a,0],bounds[b,0])
            depth=np.maximum(np.min(overlap,axis=1),0.).max(initial=0.)
            penalty=.5*(float(depth)*1000)**2
        return low,penalty

    def group_bank(self):
        r=self.robot;key=tuple(r.finger_names)
        if key not in self.groups:
            configs=list(self.configs);poses=list(self.poses);lows=list(self.minimum_z);penalties=list(self.self_penalty)
            # Keep the measured unused digits whenever they already leave a
            # route. Whole-hand alternatives remain available if parking helps.
            for fraction in (.15,.4,.7):
                q=self.prior.copy();ids=r.active_finger_indices
                q[ids]=r.lo[ids]+fraction*(r.hi[ids]-r.lo[ids]);self.normalize(q)
                fk=r.fk(q);low,penalty=self.geometry(fk)
                configs.append(q);poses.append(fk);lows.append(low);penalties.append(penalty)
            idle=r.unused_finger_indices
            if len(idle):
                motion=.5*np.mean(((np.asarray(configs)[:,idle]-self.prior[idle])/(r.hi[idle]-r.lo[idle]))**2,axis=1)
            else:motion=np.zeros(len(configs))
            self.groups[key]=(configs,poses,np.asarray(lows),np.asarray(penalties)+motion)
        return self.groups[key]

    def rank(self, targets, inward):
        r=self.robot;targets=np.asarray(targets);inward=np.asarray(inward)
        configs,poses,minimum_z,self_penalty=self.group_bank()
        key=(tuple(r.finger_names),tuple(r.contact_links),r.contact_points.tobytes(),r.contact_normals.tobytes())
        if key not in self.cache:
            p=np.array([[fk[link][:3,:3]@point+fk[link][:3,3]for link,point in zip(r.contact_links,r.contact_points)]for fk in poses])@r.upright_reference.T
            n=np.array([[fk[link][:3,:3]@normal for link,normal in zip(r.contact_links,r.contact_normals)]for fk in poses])@r.upright_reference.T
            self.cache[key]=(p,n)
        p,n=self.cache[key];center=p.mean(1);source=p-center[:,None,:];destination=targets-targets.mean(0)
        cosine=1500.**2*np.sum(source[:,:,:2]*destination[None,:,:2],axis=(1,2))+2.5**2*np.sum(n[:,:,:2]*inward[None,:,:2],axis=(1,2))
        sine=1500.**2*np.sum(source[:,:,0]*destination[None,:,1]-source[:,:,1]*destination[None,:,0],axis=1)+2.5**2*np.sum(n[:,:,0]*inward[None,:,1]-n[:,:,1]*inward[None,:,0],axis=1)
        theta=np.arctan2(sine,cosine);c=np.cos(theta);s=np.sin(theta);pp=p.copy();nn=n.copy()
        for a,b in [(pp,p),(nn,n)]:
            a[:,:,0]=c[:,None]*b[:,:,0]-s[:,None]*b[:,:,1]
            a[:,:,1]=s[:,None]*b[:,:,0]+c[:,None]*b[:,:,1]
        translation=targets.mean(0)-pp.mean(1);pp+=translation[:,None,:]
        position=np.sum((pp-targets)**2,axis=(1,2))*1500.**2
        normal=np.sum((nn-inward)**2,axis=(1,2))*2.5**2
        clearance=minimum_z+translation[:,2]-self.table_z
        cost=(position+normal)/len(targets)+.5*(np.minimum(clearance-.001,0.)*5000)**2+self_penalty
        hints=[];selected=np.argsort(cost,kind='stable')[:3]
        for index in selected:
            q=configs[index].copy();rotation=Rotation.from_euler('z',theta[index]).as_matrix()@r.upright_reference
            q[r.base_indices[:3]]=translation[index];q[r.base_indices[3:]]=Rotation.from_matrix(rotation).as_euler('ZYX')
            hints.append(np.clip(q,r.lo+1e-7,r.hi-1e-7))
        self.rank_count+=1
        if self.rank_count%128==0:self.heartbeat('whole_hand_region_proposals')
        return float(cost[selected[0]]),hints



def joint_region_proposals(bank,targets,inward,limit=8):
 r=bank.robot;targets=np.asarray(targets);inward=np.asarray(inward)
 if len(targets)!=2:return []
 configs,poses,_,penalties=bank.group_bank();result=[]
 regions=[np.asarray([x['point']for x in rr])for rr in r.patch_options];normals=[np.asarray([x['normal']for x in rr])for rr in r.patch_options]
 ii,jj=np.meshgrid(np.arange(len(regions[0])),np.arange(len(regions[1])),indexing='ij');ids=np.c_[ii.ravel(),jj.ravel()];dest=targets-targets.mean(0)
 for k,fk in enumerate(poses):
  pp=[];nn=[]
  for link,p,n in zip(r.contact_links,regions,normals):
   T=fk[link];pp.append(p@T[:3,:3].T+T[:3,3]);nn.append(n@T[:3,:3].T)
  p=np.stack([pp[0][ids[:,0]],pp[1][ids[:,1]]],axis=1);n=np.stack([nn[0][ids[:,0]],nn[1][ids[:,1]]],axis=1)
  center=p.mean(1);source=p-center[:,None,:]
  H=np.einsum('nki,kj->nij',source,dest)*1500**2+np.einsum('nki,kj->nij',n,inward)*12**2
  u,_,vt=np.linalg.svd(H);v=vt.transpose(0,2,1);z=np.broadcast_to(np.eye(3),(len(p),3,3)).copy();z[:,2,2]=np.linalg.det(v@u.transpose(0,2,1));rot=v@z@u.transpose(0,2,1)
  world=np.einsum('nij,nkj->nki',rot,source)+targets.mean(0);wn=np.einsum('nij,nkj->nki',rot,n)
  normal=np.arccos(np.clip(np.sum(wn*inward,axis=2),-1,1));err=np.linalg.norm(world-targets,axis=2)
  source_axis=fk[r.palm_link][:3,:3]@r.palm_forward_axis;axis=np.einsum('nij,j->ni',rot,source_axis);tilt=np.arccos(np.clip(-axis[:,2],-1,1))
  tilt_limit=float(getattr(r,"maximum_tilt",np.pi/4))
  costs=np.sum(err**2,axis=1)*1500**2/2+np.sum((wn-inward)**2,axis=(1,2))*12**2/2+penalties[k]+(.2*(1-np.cos(tilt)))**2
  for j in np.argsort(costs,kind='stable')[:5]:
   if tilt[j]>tilt_limit-.005:continue
   T=rot[j];q=configs[k].copy();q[r.base_indices[:3]]=targets.mean(0)-T@center[j];q[r.base_indices[3:]]=Rotation.from_matrix(T).as_euler('ZYX');q=np.clip(q,r.lo+2e-6,r.hi-2e-6)
   fk2=r.fk(q);clear=float(r.vertices(fk2)[:,2].min()-bank.checker.table_z);cost=float(costs[j]+.5*(min(clear-.001,0)*5000)**2)
   result.append(dict(score=cost,regions=tuple(int(i)for i in ids[j]),q=q,normal_error_rad=normal[j].tolist(),position_error_m=err[j].tolist(),table_clearance_m=clear,source='joint source-region SVD with whole-hand measured/Sobol articulation; exact endpoint/path still required'))
 result.sort(key=lambda x:x['score']);chosen=[];seen=set()
 for row in result:
  if row['regions']in seen:continue
  seen.add(row['regions']);chosen.append(row)
  if len(chosen)>=limit:break
 return chosen


def local_joint_region_proposals(r,prior,targets,inward,checker,minimum_radii,different_from,limit=8,iterations=80,deadline=float('inf'),check_jacobian=False):
    """Rank bilateral source regions with bounded articulated local motion.

    Geometric proposals only: the original endpoint/path/coverage admission
    remains mandatory. No measured contact or historical pose enters here.
    """
    started=time.process_time();completed_iterations=0
    if started>=deadline:return []
    prior=np.asarray(prior,float);targets=np.asarray(targets);inward=np.asarray(inward)
    ids=np.array([(i,j)for i,a in enumerate(r.patch_options[0])for j,b in enumerate(r.patch_options[1])
        if i!=different_from[0]and j!=different_from[1]
        and a['radius_m']+1e-12>=minimum_radii[0]and b['radius_m']+1e-12>=minimum_radii[1]],int)
    if not len(ids):return []
    local=np.array([[r.patch_options[k][i]['point']for k,i in enumerate(pair)]for pair in ids])
    local_normals=np.array([[r.patch_options[k][i]['normal']for k,i in enumerate(pair)]for pair in ids])
    selected=np.r_[r.base_indices,r.active_finger_indices];columns={int(v):i for i,v in enumerate(selected)}
    scale=np.where(np.isin(selected,r.base_indices[:3]),.01,.3);count=len(ids);width=len(selected)
    parents={r.description.root:()}
    for a,b,T,axis,kind,index in r.joints:parents[b]=parents[a]+(()if index is None else(index,))
    q=np.broadcast_to(prior,(count,len(prior))).copy();identity=np.eye(width);damping=np.full(count,.001)
    def state(q,jacobian=True):
        poses={r.description.root:np.broadcast_to(np.eye(4),(count,4,4))};axes={};origins={};kinds={}
        for a,b,T,axis,kind,index in r.joints:
            base=poses[a]@T
            if index is not None:
                axes[index]=base[:,:3,:3]@axis;origins[index]=base[:,:3,3];kinds[index]=kind
                moving=np.broadcast_to(np.eye(4),(count,4,4)).copy()
                if kind in ('revolute','continuous'):moving[:,:3,:3]=Rotation.from_rotvec(q[:,index,None]*axis).as_matrix()
                elif kind=='prismatic':moving[:,:3,3]=q[:,index,None]*axis
                poses[b]=base@moving
            else:poses[b]=base
        points=np.stack([np.einsum('nij,nj->ni',poses[link][:,:3,:3],local[:,k])+poses[link][:,:3,3]for k,link in enumerate(r.contact_links)],axis=1)
        normals=np.stack([np.einsum('nij,nj->ni',poses[link][:,:3,:3],local_normals[:,k])for k,link in enumerate(r.contact_links)],axis=1)
        low=np.full(count,np.inf);lowest=np.zeros((count,3));low_link=np.zeros(count,int)
        for k,(link,vertices)in enumerate(r.meshes):
            T=poses[link];z=vertices@T[:,2,:3].T+T[:,2,3];idx=np.argmin(z,axis=0);value=z[idx,np.arange(count)];improve=value<low
            world=np.einsum('nij,nj->ni',T[:,:3,:3],vertices[idx])+T[:,:3,3]
            low[improve]=value[improve];lowest[improve]=world[improve];low_link[improve]=k
        clearance=low-checker.table_z;table=np.minimum(clearance-.001,0.)*5000
        forward=poses[r.palm_link][:,:3,:3]@r.palm_forward_axis
        regularizer=(q[:,selected]-prior[selected])*.08
        residual=np.concatenate([(points-targets).reshape(count,6)*1500,(normals-inward).reshape(count,6)*12,table[:,None],regularizer],axis=1)
        if not jacobian:return residual,points,normals,clearance,forward
        J=np.zeros((count,residual.shape[1],width))
        def derivative(link,point,index):
            if index not in parents[link]:return np.zeros_like(point)
            return axes[index]if kinds[index]=='prismatic'else np.cross(axes[index],point-origins[index])
        for index,column in columns.items():
            for k,link in enumerate(r.contact_links):
                J[:,3*k:3*k+3,column]=derivative(link,points[:,k],index)*1500
                if index in parents[link]and kinds[index]!='prismatic':J[:,6+3*k:9+3*k,column]=np.cross(axes[index],normals[:,k])*12
            for k,(link,_)in enumerate(r.meshes):
                active=(low_link==k)&(clearance<.001)
                if np.any(active):J[active,12,column]=derivative(link,lowest,index)[active,2]*5000
            J[:,13+column,column]=.08
        return residual,J,points,normals,clearance,forward
    initial=state(q)if check_jacobian else None;jacobian_check=None
    for column in range(width)if check_jacobian else ():
        if jacobian_check is None:jacobian_check=0.
        plus=q.copy();minus=q.copy();plus[:,selected[column]]+=1e-6;minus[:,selected[column]]-=1e-6
        numerical=(state(plus,False)[0][:,:12]-state(minus,False)[0][:,:12])/2e-6
        jacobian_check=max(jacobian_check,float(np.max(np.abs(numerical-initial[1][:,:12,column]))))
    for iteration in range(iterations):
        if time.process_time()>=deadline:break
        residual,J,*_=state(q);Js=J*scale;cost=np.sum(residual**2,axis=1)
        gradient=np.einsum('nri,nr->ni',Js,residual)
        blocked=((q[:,selected]<=r.lo[selected]+2e-6)&(gradient>0))|((q[:,selected]>=r.hi[selected]-2e-6)&(gradient<0))
        free=(~blocked).astype(float)
        H=(Js.transpose(0,2,1)@Js)*free[:,:,None]*free[:,None,:]+(damping[:,None]+blocked)[:,:,None]*identity
        step=np.linalg.solve(H,(-gradient*free)[...,None])[...,0]
        step*=np.minimum(1.,.5/np.maximum(np.linalg.norm(step,axis=1),1e-30))[:,None]
        trial=q.copy();trial[:,selected]+=step*scale;trial=np.clip(trial,r.lo+1e-6,r.hi-1e-6)
        new_cost=np.sum(state(trial,False)[0]**2,axis=1);better=new_cost<cost;q[better]=trial[better]
        damping=np.where(better,np.maximum(damping*.5,1e-6),np.minimum(damping*4,1e6))
        completed_iterations+=1
    residual,points,normals,clearance,forward=state(q,False);tilt=np.arccos(np.clip(-forward[:,2],-1,1));cost=np.sum(residual**2,axis=1)/2
    eligible=np.flatnonzero(tilt<=r.maximum_tilt-.005);rows=[]
    near=(np.max(np.linalg.norm(points-targets,axis=2),axis=1)<.0008)&(clearance>=.00065)
    order=sorted(eligible,key=lambda j:(not bool(near[j]),float(cost[j])))
    for j in order[:limit]:
        rows.append(dict(regions=ids[j].tolist(),q=q[j],score=float(cost[j]),normal_error_rad=np.arccos(np.clip(np.sum(normals[j]*inward,axis=1),-1,1)).tolist(),position_error_m=np.linalg.norm(points[j]-targets,axis=1).tolist(),table_clearance_m=float(clearance[j]),source='URDF bounded bilateral articulated Jacobian proposal; full original admission still required',jacobian_max_abs_error=jacobian_check,pairs_examined=count,iteration_limit=iterations,completed_iterations=completed_iterations,ranking_cpu_s=time.process_time()-started))
    return rows
