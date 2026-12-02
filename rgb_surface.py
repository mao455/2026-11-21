"""Calibrated local-patch stereo; no object mesh or depth input.

A/B/C differ only in available pixel channels. All use exactly the same
masks, candidate pixels, exposure cameras, depth samples and validation.
"""
import numpy as np,cv2
from scipy.ndimage import map_coordinates

def channels(frame,mode):
 rgb=frame['rgb'].astype(np.float32)/255.;hsv=cv2.cvtColor(frame['rgb'],cv2.COLOR_RGB2HSV).astype(np.float32)
 hs=np.dstack([np.cos(hsv[...,0]*np.pi/90)*hsv[...,1]/255,np.sin(hsv[...,0]*np.pi/90)*hsv[...,1]/255])
 if mode=='A':return frame['mask'][...,None].astype(float)
 if mode=='B':return np.dstack([frame['mask'].astype(float),hs])
 return np.dstack([frame['mask'].astype(float),hs,cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)])

def rays(volume,name,uv):
 c=volume.calibration[name];xy=(uv+.5)*[c['fisheye_nominal_width']/volume.size[0],c['fisheye_nominal_height']/volume.size[1]]-[c['fisheye_optical_centre_x'],c['fisheye_optical_centre_y']]
 rho=np.linalg.norm(xy,axis=1);angle=np.polynomial.polynomial.polyval(rho,c['fisheye_polynomial']);out=np.c_[np.sin(angle)[:,None]*xy/np.maximum(rho[:,None],1e-12),-np.cos(angle)];out[:,1]*=-1;return out

def sample(ch,uv):
 return np.stack([map_coordinates(ch[...,j],uv[:,::-1].T,order=1,mode='constant',cval=np.nan)for j in range(ch.shape[-1])],axis=-1)

def normalized(patches,mode):
 # Remove a local additive shift and gain per available channel. Low-texture
 # patches remain uninformative instead of acquiring a fabricated match.
 mean=np.nanmean(patches,axis=-2,keepdims=True);a=patches-mean
 a[...,0]=0 # masks certify visibility; contours are not point matches
 norm=np.sqrt(np.nansum(a*a,axis=(-2,-1),keepdims=True));return a/np.maximum(norm,1e-9),norm[...,0,0]

def reconstruct(volume,frames,mode='C',max_source_pixels=100,max_pairs=42):
 if mode=='C':
  from rgb_local import reconstruct as local_reconstruct
  pts,report=local_reconstruct(volume,frames)
  # Adapt the conservative free-ray fusion to the independently tracked points.
  for r in report['points']:
   r['depth_uncertainty_m']=r['uncertainty_m']
  return pts,report
 frames=list(frames);center=np.mean(volume.points,axis=0)if volume.points is not None else np.r_[volume.info['center'][:2],.007]
 ch=[channels(f,mode)for f in frames];pairs=[]
 for i,a in enumerate(frames):
  for j,b in enumerate(frames):
   if j<=i:continue
   baseline=np.linalg.norm(a['camera'][:3,3]-b['camera'][:3,3]);da=center-a['camera'][:3,3];db=center-b['camera'][:3,3];angle=np.arccos(np.clip(da@db/np.linalg.norm(da)/np.linalg.norm(db),-1,1))
   if baseline<.002 or not .025<angle<.7:continue
   area=min(a['mask'].sum(),b['mask'].sum());pairs.append((area*np.sin(angle),i,j))
 pairs=sorted(pairs,reverse=True)[:max_pairs];records=[];attempts=[]
 offset=np.array([(x,y)for y in (-2,-1,0,1,2)for x in (-2,-1,0,1,2)])
 for _,i,j in pairs:
  a,b=frames[i],frames[j];coords=np.argwhere(a['mask']&a['reliable']&(a['mask_distance']>=2.1))[:,::-1]
  if len(coords)<4:continue
  # Identical source pixel schedule in A/B/C, including boundary-adjacent
  # pixels; photometric usability is determined from the available channels.
  if len(coords)>max_source_pixels:coords=coords[np.linspace(0,len(coords)-1,max_source_pixels).astype(int)]
  ca,cb=a['camera'],b['camera'];bear=rays(volume,a['name'],coords)@ca[:3,:3].T
  inv=1/np.where(abs(bear)>1e-9,bear,1e-9);lo=volume.lower;hi=np.array([v[-1]for v in volume.axes]);ta=(lo-ca[:3,3])*inv;tb=(hi-ca[:3,3])*inv
  tmin=np.maximum(np.minimum(ta,tb).max(1),.001);tmax=np.maximum(ta,tb).min(1)
  accepted=0
  for idx,(uv,ray,t0,t1)in enumerate(zip(coords,bear,tmin,tmax)):
   if t1<=t0:continue
   source_uv=uv+offset;raw=sample(ch[i],source_uv)
   if np.min(sample(a['mask'][...,None].astype(float),source_uv))<.9:continue
   feature=raw[:,1:].reshape(5,5,-1)
   if not feature.shape[-1]:continue
   dy,dx=np.gradient(feature,axis=(0,1));gx=dx.reshape(-1);gy=dy.reshape(-1)
   eigen=np.linalg.eigvalsh(np.array([[gx@gx,gx@gy],[gx@gy,gy@gy]])/max(1,len(gx)))
   if eigen[0]<2e-5 or eigen[0]<.04*eigen[1]:continue
   src,norm=normalized(raw[None],mode)
   if norm[0]<.035:continue
   # Actual source camera rays intersect the fronto-parallel tangent plane;
   # target patches rotate/scale according to the calibrated camera pair.
   local_r=rays(volume,a['name'],source_uv);local_center=rays(volume,a['name'],uv[None])[0]
   patch_r=local_r/(local_r@local_center)[:,None];patch_r=patch_r@ca[:3,:3].T
   depths=np.arange(t0,t1+.00006,.000125);world=ca[:3,3]+depths[:,None,None]*patch_r[None]
   dst_uv,dist,valid=volume.project(b['name'],world.reshape(-1,3),cb)
   dst=sample(ch[j],dst_uv).reshape(len(depths),len(offset),-1);desc,dnorm=normalized(dst,mode)
   cost=np.mean((desc-src)**2,axis=(1,2));cost[~np.isfinite(cost)]=np.inf
   mid=world[:,len(offset)//2];proj,dd,vv=volume.project(b['name'],mid,cb)
   visible=vv&(sample(b['mask'][...,None].astype(float),proj)[:,0]>.9)&(dd<sample(b['robot_depth'][...,None],proj)[:,0]-.0005)&(dnorm>.035)
   cost[~visible]=np.inf;k=int(np.argmin(cost));z=depths[k]
   # Reject ambiguous repeated patterns at a genuinely different depth; a
   # shadow edge that only agrees over a plane has no unique raised depth.
   far=abs(depths-z)>.001;second=np.min(cost[far])if far.any()else np.inf
   if not np.isfinite(cost[k])or cost[k]>.012 or second-cost[k]<.0015:continue
   point=mid[k];angle=np.arccos(np.clip(ray@((point-cb[:3,3])/np.linalg.norm(point-cb[:3,3])),-1,1))
   if angle<.04:continue
   # Reproject to a third independent camera. A point must have an
   # unoccluded foreground footprint there; absence is unknown, not support.
   support=[];photo_support=[i,j];contradiction=False
   for l,f in enumerate(frames):
    pp,ds,va=volume.project(f['name'],point[None],f['camera'])
    if not va[0]:continue
    rob=sample(f['robot_depth'][...,None],pp)[0,0];known=sample(f['reliable'][...,None].astype(float),pp)[0,0]>.9
    if ds[0]>=rob-.0005 or not known:continue
    mask=sample(f['mask'][...,None].astype(float),pp)[0,0]
    if mask<.05:contradiction=True;break
    if mask>.9:
     support.append(l)
     view_ray=(point-f['camera'][:3,3]);view_ray/=np.linalg.norm(view_ray)
     view_angle=np.arccos(np.clip(ray@view_ray,-1,1))
     if l not in (i,j) and .03<view_angle<.7:
      pp3,_,valid3=volume.project(f['name'],world[k],f['camera'])
      patch3=sample(ch[l],pp3)[None];desc3,norm3=normalized(patch3,mode)
      err3=np.mean((desc3-src)**2)
      if valid3.all() and norm3[0]>.035 and np.isfinite(err3) and err3<.012:
       photo_support.append(l)
   if contradiction or len(photo_support)<3:continue
   records.append(dict(point=point.tolist(),source=i,target=j,pixel=uv.tolist(),target_pixel=proj[k].tolist(),cost=float(cost[k]),second_cost=float(second),angle_rad=float(angle),support_views=support,photometric_views=photo_support,depth_uncertainty_m=float(.000125+np.linalg.norm(point-ca[:3,3])*.5*np.linalg.norm(rays(volume,a['name'],(uv+[1.,0.])[None])[0]-rays(volume,a['name'],uv[None])[0])/max(np.sin(angle),.05))))
   accepted+=1
  attempts.append(dict(source=i,target=j,pixels=len(coords),accepted=accepted))
 points=np.array([r['point']for r in records]).reshape(-1,3)
 return points,dict(mode=mode,pairs=attempts,points=records,assumptions='static object; exposure FK and calibrated fisheye; uniquely matched local normalized patches; third-view visibility, no mesh truth',unobserved='unknown; no solid fill behind sparse points')


def retain_frames(volume, frames, step):
    """Keep raw RGB and exposure poses; stationary duplicates add no baseline."""
    from scipy.ndimage import distance_transform_edt
    history = volume.__dict__.setdefault('photometric_frames', [])
    added = 0
    for name, frame in frames.items():
        camera = frame['camera']
        same = [old for old in history if old['name'] == name]
        if same and any(np.linalg.norm(old['camera'][:3, 3]-camera[:3, 3]) < .001
                        and np.linalg.norm(old['camera'][:3, :3]-camera[:3, :3]) < .025
                        for old in same):
            continue
        item = dict(frame, name=name, step=int(step), key=str(step)+':'+name,
                    mask_distance=distance_transform_edt(frame['mask']))
        history.append(item)
        added += 1
    # Bounded public image history, discarded at the first actual closure.
    if len(history) > 72:
        del history[:len(history)-72]
    return added


def fuse_evidence(volume, points, mode='C'):
    """Sparse surfaces and conservative free rays, with explicit unknowns.

    A dark line or an isolated correspondence cannot remove occupancy. Two
    distinct exposure cameras must independently clear the same voxel, with
    local depth agreement and three uncertainty radii plus full voxel extent
    before the matched point. A 1.5 mm residual calibration/model floor is
    retained; photometric consistency alone is not a surface certificate.
    No occupancy or support is inferred behind a reconstructed surface point.
    """
    from scipy.spatial import cKDTree
    frames = volume.__dict__.get('photometric_frames', [])
    count = len(frames)
    if count < 3:
        return points, dict(valid=False, reason='insufficient_exposure_baselines')
    cache_key = (mode, tuple((f['key'], int(f['step'])) for f in frames))
    if volume.__dict__.get('photometric_count') != cache_key:
        sparse, evidence = reconstruct(volume, frames, mode)
        volume.photometric_count = cache_key
        volume.photometric_evidence = evidence
        volume.photometric_points = sparse
    else:
        evidence = volume.photometric_evidence
        sparse = volume.photometric_points
    records = evidence['points']
    votes = np.zeros((count, len(points)), dtype=bool)
    supported = []
    if len(sparse):
        tree = cKDTree(sparse)
        for index, record in enumerate(records):
            neighbors = tree.query_ball_point(sparse[index], .001)
            cameras = {records[k]['source'] for k in neighbors}
            cameras.update(records[k]['target'] for k in neighbors)
            if (len(neighbors) < 3 or len(cameras) < 3
                    or record['depth_uncertainty_m'] > .001):
                continue
            supported.append(record)
            for camera_index in (record['source'], record['target']):
                frame = frames[camera_index]
                uv, distance, valid = volume.project(frame['name'], points, frame['camera'])
                projected, depth, _ = volume.project(frame['name'], sparse[index:index+1], frame['camera'])
                free = valid & (np.linalg.norm(uv-projected, axis=1) < .35)
                voxel_extent = np.sqrt(3.) * volume.resolution / 2
                free &= distance < depth[0]-max(.0015, 3*record['depth_uncertainty_m'])-voxel_extent
                free &= sample(frame['reliable'][..., None].astype(float), uv)[:, 0] > .9
                free &= distance < sample(frame['robot_depth'][..., None], uv)[:, 0]-.0005
                votes[camera_index] |= free
    free = votes.sum(axis=0) >= 2
    from rgb_local import local_planes
    volume.local_rgb_report = evidence
    volume.local_rgb_patches = local_planes(sparse, records, np.mean(points,axis=0))
    report = dict(valid=True, mode=mode, raw_exposure_views=count,
                  matched_points=len(records), locally_supported_points=len(supported),
                  removed_voxels=int(free.sum()), surface_side_coverage='uncertified',
                  surface_points_world_m=sparse.tolist(),
                  source='raw RGB local patches; measured exposure FK; calibrated rays',
                  unknown='unseen sides and space behind sparse surface points',
                  truth_inputs=False,
                  free_ray_depth_margin_m=.0015, uncertainty_multiplier=3.,
                  voxel_half_diagonal_m=float(np.sqrt(3.)*volume.resolution/2))
    return points[~free], report
