"""Native RGB corner tracks with calibrated multi-exposure triangulation.

HSV locates a padded ROI, never supplies a point correspondence. Silhouette
occupancy and sparse RGB surface evidence remain separately inspectable.
"""
import numpy as np
import cv2
from scipy.ndimage import binary_dilation, binary_fill_holes
from scipy.spatial import ConvexHull
from rgb_surface import rays, sample


def reconstruct(volume, frames):
    frames=list(frames);records=[];attempts=[]
    options=dict(winSize=(7,7),maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01))
    gray=[cv2.cvtColor(f['rgb'],cv2.COLOR_RGB2GRAY) for f in frames]
    pairs=[]
    for i,a in enumerate(frames):
        for j in range(i+1,len(frames)):
            b=frames[j]
            if a['name']!=b['name']:continue
            baseline=np.linalg.norm(a['camera'][:3,3]-b['camera'][:3,3])
            if .002<baseline<.06:pairs.append((min(a['mask'].sum(),b['mask'].sum())/(abs(baseline-.006)+.002),i,j))
    for _,i,j in sorted(pairs,reverse=True)[:24]:
        a,b=frames[i],frames[j]
        roi=binary_dilation(binary_fill_holes(a['mask']),iterations=2)
        roi &= a['reliable']
        uv=cv2.goodFeaturesToTrack(gray[i],maxCorners=64,qualityLevel=.005,
            minDistance=2,mask=roi.astype('uint8')*255,blockSize=3)
        if uv is None:continue
        dst,status,error=cv2.calcOpticalFlowPyrLK(gray[i],gray[j],uv,None,**options)
        if dst is None:continue
        back,st2,_=cv2.calcOpticalFlowPyrLK(gray[j],gray[i],dst,None,**options)
        if back is None:continue
        ok=(status.ravel()>0)&(st2.ravel()>0)&(error.ravel()<25)
        ok &= np.linalg.norm((back-uv).reshape(-1,2),axis=1)<.4
        source=uv.reshape(-1,2);target=dst.reshape(-1,2)
        accepted=0
        rejected=dict(lk_valid=int(ok.sum()),angle=0,depth=0,ray=0,bounds=0,contradiction=0,third=0)
        for k in np.flatnonzero(ok):
            ca,cb=a['camera'],b['camera']
            ra=rays(volume,a['name'],source[k:k+1])[0]@ca[:3,:3].T
            rb=rays(volume,b['name'],target[k:k+1])[0]@cb[:3,:3].T
            angle=np.arccos(np.clip(ra@rb,-1,1))
            if not .04<angle<.9:rejected['angle']+=1;continue
            depth=np.linalg.lstsq(np.c_[ra,-rb],cb[:3,3]-ca[:3,3],rcond=None)[0]
            if min(depth)<.003:rejected['depth']+=1;continue
            pa=ca[:3,3]+ra*depth[0];pb=cb[:3,3]+rb*depth[1];p=(pa+pb)/2
            if np.linalg.norm(pa-pb)>.0007:rejected['ray']+=1;continue
            if np.any(p<volume.lower) or np.any(p>np.array([v[-1] for v in volume.axes])):rejected['bounds']+=1;continue
            evidence=[];contradicted=False
            for l,f in enumerate(frames):
                pp,dd,v=volume.project(f['name'],p[None],f['camera'])
                if not v[0]:continue
                robot=sample(f['robot_depth'][...,None],pp)[0,0]
                if not np.isfinite(robot) or dd[0]>=robot-.0005:continue
                mask=binary_dilation(binary_fill_holes(f['mask']),iterations=2)
                if sample(mask[...,None].astype(float),pp)[0,0]<.1:
                    contradicted=True;break
                if f['name']!=a['name'] or l in (i,j):continue
                cam_baseline=np.linalg.norm(f['camera'][:3,3]-ca[:3,3])
                if cam_baseline<.002:continue
                third,st,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[l],uv[k:k+1],None,**options)
                if third is None or not st[0,0]:continue
                reproj=float(np.linalg.norm(third.reshape(2)-pp[0]))
                if reproj<.7:evidence.append(dict(view=l,reprojection_px=reproj))
            if contradicted:rejected['contradiction']+=1;continue
            if not evidence:rejected['third']+=1;continue
            # >=3 exposure cameras validate a material feature. Depth error
            # carries a calibration floor and the actual triangulation angle.
            uncertainty=.00025+.5*np.linalg.norm(p-ca[:3,3])*np.linalg.norm(
                rays(volume,a['name'],source[k:k+1]+[1.,0.])[0]-ra@ca[:3,:3])/max(np.sin(angle),.04)
            records.append(dict(point=p.tolist(),source=i,target=j,pixel=source[k].tolist(),
                target_pixel=target[k].tolist(),third_views=evidence,angle_rad=float(angle),
                ray_residual_m=float(np.linalg.norm(pa-pb)),uncertainty_m=float(uncertainty)))
            accepted+=1
        attempts.append(dict(source=i,target=j,corners=len(uv),accepted=accepted,rejected=rejected))
    points=np.array([r['point'] for r in records]).reshape(-1,3)
    return points,dict(method='raw_RGB_LK_multiexposure_triangulation',points=records,pairs=attempts,
        frames=[dict(name=f['name'],step=f['step'],camera=f['camera'].tolist()) for f in frames],
        uncertainty='sparse material points only; missing/occluded sidewalls remain unknown',truth_inputs=False)


def local_planes(points, records, center):
    """Small supported planar patches, without solid fill or global hull."""
    points=np.asarray(points);patches=[]
    if len(points)<4:return patches
    # Deterministic local fits; each patch must span two tangent directions.
    for index,p in enumerate(points):
        ids=np.flatnonzero(np.linalg.norm(points-p,axis=1)<.003)
        if len(ids)<4:continue
        cloud=points[ids];origin=cloud.mean(0)
        _,values,basis=np.linalg.svd(cloud-origin,full_matrices=False)
        if values[1]<.0004 or values[2]>.00045:continue
        normal=basis[2]
        if normal@(origin-center)<0:normal=-normal
        if np.linalg.norm(normal[:2])<.6:continue
        if any(abs(normal@np.asarray(old['normal']))>.98 and abs(normal@(origin-np.asarray(old['origin'])))<.0005 for old in patches):continue
        xy=(cloud-origin)@basis[:2].T
        try:hull=ConvexHull(xy)
        except Exception:continue
        uncertainty=max(.0005,float(np.median([records[k]['uncertainty_m'] for k in ids])))
        if uncertainty>.0015:continue
        vertices=origin+xy[hull.vertices]@basis[:2]
        patches.append(dict(origin=origin.tolist(),normal=normal.tolist(),vertices=vertices.tolist(),
            basis=basis[:2].tolist(),planes=hull.equations.tolist(),uncertainty_m=uncertainty,
            point_indices=ids.tolist(),source='raw_RGB_triangulated_local_plane'))
    return patches


def hit(info, origin, direction):
    hits=[];origin=np.asarray(origin);direction=np.asarray(direction)
    for patch in info.get('rgb_local_patches',[]):
        n=np.asarray(patch['normal']);den=n@direction
        if den<.6:continue
        p=origin+direction*(n@(np.asarray(patch['origin'])-origin))/den
        basis=np.asarray(patch['basis']);xy=(p-np.asarray(patch['origin']))@basis.T
        planes=np.asarray(patch['planes'])
        if np.max(planes[:,:2]@xy+planes[:,2])>.0003:continue
        hits.append(dict(point=p,normal=n,vertices=np.asarray(patch['vertices']),
            source=patch['source'],uncertainty_m=patch['uncertainty_m'],point_indices=patch['point_indices']))
    return min(hits,key=lambda h:np.linalg.norm(h['point']-origin)) if hits else None
