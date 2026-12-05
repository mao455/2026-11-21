"""Static flexion-side contact geometry and task posture, independent of objects.

The major signed range of each terminal hinge identifies its closing direction.
Unlike a tip-centroid average, this distinguishes the palmar side from the back
of a finger and works with negative-angle hinges as well as positive ones.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def unit(v):
    v=np.asarray(v,float)
    if np.linalg.norm(v)<1e-8:raise ValueError('Degenerate anatomical direction')
    return v/np.linalg.norm(v)


def describe(hand,palm_link,pads):
    q=np.clip(np.zeros(len(hand.joint_names)),hand.lower,hand.upper)
    q[[hand.index[n] for n in hand.base_joint_names]]=0.
    poses=hand.fk(q);chains,_=hand.discover_finger_chains();rows={p['finger']:p for p in pads}
    digits=[];directions=[];roots=[];forward=[]
    for chain in chains:
        row=rows[chain['finger']]
        joints=[j for j in hand.joints if j[5] is not None and hand.joint_names[j[5]] in chain['joint_names']]
        parent,child,origin,axis,kind,index=joints[-1]
        if kind not in ('revolute','continuous'):raise ValueError('Terminal hinge required for anatomical contact side')
        distal=unit(poses[row['link']][:3,:3]@row['distal_direction'])
        omega=poses[parent][:3,:3]@origin[:3,:3]@axis
        sign=1. if hand.upper[index]+hand.lower[index]>=0 else -1.
        closing=unit(sign*np.cross(omega,distal))
        root_link=next(j[1] for j in joints if hand.joint_names[j[5]]==chain['finger'])
        root=poses[root_link][:3,3];tip=poses[child][:3,3]
        digits.append(dict(finger=chain['finger'],link=row['link'],root_link=root_link,
            flexion_side_local=(poses[row['link']][:3,:3].T@closing).tolist(),
            flexion_side_in_root=(poses[root_link][:3,:3].T@closing).tolist()))
        directions.append(closing);roots.append(root);forward.append(tip-root)
    coherence=float(np.linalg.norm(np.mean(directions,axis=0)))
    palmar=coherence>.65
    axis=unit(np.median(directions,axis=0)) if palmar else unit(np.mean(forward,axis=0))
    bounds={}
    if not palmar:
        center=np.mean(roots,axis=0)
        for digit in digits:
            j=next(j for j in hand.joints if j[5] is not None and hand.joint_names[j[5]]==digit['finger'])
            parent,child,origin,hinge,kind,index=j
            world_axis=poses[parent][:3,:3]@origin[:3,:3]@hinge
            if kind!='revolute' or abs(world_axis@axis)<.8:continue
            toward=center-poses[child][:3,3];toward-=axis*(toward@axis);toward=unit(toward)
            values=np.linspace(hand.lower[index],hand.upper[index],721)
            scores=[]
            for value in values:
                trial=q.copy();trial[index]=value
                direction=hand.fk(trial)[child][:3,:3]@digit['flexion_side_in_root']
                scores.append(float(direction@toward))
            valid=np.array(scores)>=.2
            anchor=int(np.argmin(abs(values-q[index])))
            if not valid[anchor]:raise ValueError('Neutral digit does not face the palm interior: '+digit['finger'])
            a=b=anchor
            while a>0 and valid[a-1]:a-=1
            while b+1<len(values) and valid[b+1]:b+=1
            bounds[digit['finger']]=[float(values[a]),float(values[b])]
    return dict(version='flexion_side_v1',forward_axis_in_palm=(poses[palm_link][:3,:3].T@axis).tolist(),
        approach_kind='palmar_normal' if palmar else 'finger_cage_axis',flexion_coherence=coherence,
        maximum_tilt_rad=float(np.deg2rad(20)),planning_joint_bounds=bounds,digits=digits,
        source='signed terminal hinge cross distal direction; coherent palmar normals or radial finger-cage axis; swivel bounds keep flexion toward root center')


def restrict_contact_regions(pads,frame):
    digits={r['finger']:r for r in frame['digits']}
    for row in pads:
        normal=np.asarray(digits[row['finger']]['flexion_side_local'])
        original=row['regions']
        keep=[dict(r,anatomical_flexion_cosine=float(np.dot(r['normal'],normal))) for r in original if np.dot(r['normal'],normal)>=.5]
        if not keep:raise ValueError('No mesh-supported flexion-side patch: '+row['finger'])
        # Prefer the distal part of the anatomical finger face, not joint backs.
        distal=np.asarray(row['distal_direction']);points=np.array([r['point'] for r in keep]);length=max(float(np.ptp(points@distal)),1e-5)
        best=max(keep,key=lambda r:r['anatomical_flexion_cosine']+.2*float(np.dot(r['point'],distal))/length)
        row.update(regions=keep,point_m=best['point'],outward_normal=best['normal'],support_radius_m=best['radius_m'],
            anatomical_region_filter=dict(original_count=len(original),kept_count=len(keep),minimum_flexion_cosine=.5),
            selection_source='distal mesh-supported flexion side; exterior/back/hinge-side patches excluded')
        row['contact_model']['support_radius_m']=best['radius_m']


def inter_finger_report(robot,q,targets):
    """Require the planned grasp center inside the projected terminal cage.

    Uses public contact targets and static geometry only. It is an additional
    task gate, never a substitute for the evaluator's lift/contact evidence.
    """
    poses=robot.fk(q);axis=unit(poses[robot.palm_link][:3,:3]@robot.palm_forward_axis)
    u=np.eye(3)[np.argmin(abs(axis))];u=unit(u-axis*(u@axis));basis=np.array([u,np.cross(axis,u)])
    centers=[]
    for row in robot.catalog.values():
        point=row.get('assembly_centroid_local_m',row['point_m'])
        centers.append(poses[row['link']][:3,:3]@point+poses[row['link']][:3,3])
    projected=np.asarray(centers)@basis.T;target=np.mean(targets,axis=0)@basis.T
    if len(centers)<3:return dict(passed=True,available=False,source='fewer than three terminal bodies')
    try:
        hull=ConvexHull(projected);outside=float(np.max(hull.equations[:,:2]@target+hull.equations[:,2]))
    except QhullError:return dict(passed=False,available=False,source='degenerate terminal cage')
    return dict(passed=outside<=.002,available=True,maximum_outside_m=outside,tolerance_m=.002,
        source='public contact-center projection inside all terminal body centers along anatomical approach axis')
