"""Static flexion-side contact geometry and task posture, independent of objects.

The major signed range of each terminal hinge identifies its closing direction.
Unlike a tip-centroid average, this distinguishes the palmar side from the back
of a finger and works with negative-angle hinges as well as positive ones.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def unit(v):
    v=np.asarray(v,float)
    if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-8:raise ValueError('Degenerate anatomical direction')
    return v/np.linalg.norm(v)


def pregrasp_reserve_profiles(robot):
    """Find close terminal/ancestor assemblies from the current URDF.

    These are free-motion precautions, not physical joint limits.  The range
    fractions retain the measured opening reserve (about 30/35 mrad on a
    pi/2 hinge).  They are a shared control calibration, not a claim that URDF
    kinematics predicts actuator dynamics.  Original mesh/path guards still
    decide whether the resulting pose is usable.
    """
    if hasattr(robot, '_pregrasp_reserve_profiles'):
        return robot._pregrasp_reserve_profiles
    import fcl
    hand = robot.description
    neutral = np.clip(np.zeros(len(hand.joint_names)), hand.lower, hand.upper)
    joints = {hand.joint_names[j[5]]: j for j in hand.joints if j[5] is not None}
    models = getattr(robot, '_fcl_surface_models', {}).copy()
    profiles = []
    for finger, row in robot.catalog.items():
        chain = [joints[n] for n in row['joint_names']]
        if len(chain) < 2 or any(j[4] != 'revolute' for j in chain[-2:]):
            continue
        proximal, distal = chain[-2:]
        indices = np.array([proximal[5], distal[5]], dtype=int)
        lower, upper = hand.lower[indices], hand.upper[indices]
        widths = upper - lower
        if not np.isfinite(widths).all() or np.any(widths <= 0.):
            continue
        # Work inward from the endpoint nearest the URDF zero configuration;
        # neither zero-valued limits nor positive-angle flexion is assumed.
        signs = np.where(abs(lower) <= abs(upper), 1., -1.)
        stops = np.where(signs > 0., lower, upper)
        q = neutral.copy(); q[indices] = stops
        poses = hand.fk(q)
        links = (proximal[0], distal[1])
        if any(link not in robot.surfaces for link in links):
            continue
        length = float(np.linalg.norm(poses[proximal[1]][:3, 3] - poses[distal[1]][:3, 3]))
        # Two existing 0.2 mm contact offsets, or 1% of the inter-hinge span.
        # This identifies tightly packed bodies; it does not relax any guard.
        near = max(.0004, .01 * length)
        bounds = []
        for link in links:
            mesh = robot.surfaces[link]
            world = mesh.vertices @ poses[link][:3, :3].T + poses[link][:3, 3]
            bounds.append((world.min(0), world.max(0)))
        separation = np.maximum(np.maximum(bounds[0][0]-bounds[1][1], bounds[1][0]-bounds[0][1]), 0.)
        if np.linalg.norm(separation) > near:
            continue
        objects = []
        for link in links:
            if link not in models:
                mesh = robot.surfaces[link]; model = fcl.BVHModel()
                model.beginModel(len(mesh.vertices), len(mesh.faces))
                model.addSubModel(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
                model.endModel(); models[link] = model
            pose = poses[link]
            objects.append(fcl.CollisionObject(models[link], fcl.Transform(pose[:3, :3], pose[:3, 3])))
        gap = float(fcl.distance(*objects, fcl.DistanceRequest(), fcl.DistanceResult()))
        if not np.isfinite(gap) or gap > near:
            continue
        profiles.append(dict(finger=finger, indices=indices.tolist(), links=list(links),
            joint_names=[hand.joint_names[i] for i in indices], signs=signs.tolist(),
            stops=stops.tolist(), ranges=widths.tolist(), neutral_gap_m=gap,
            inter_hinge_length_m=length, near_gap_m=near,
            reserve_fraction=[.02, .0225], trigger_proximal_fraction=.0065,
            trigger_distal_fraction=[.045, .13]))
    robot._pregrasp_reserve_profiles = profiles
    return profiles


def pregrasp_joint_reserves(robot, q):
    """Selected terminal chains only, expressed in their own legal intervals."""
    active = set(robot.active_finger_indices)
    result = []
    for profile in pregrasp_reserve_profiles(robot):
        indices = np.asarray(profile['indices'], dtype=int)
        if not set(indices).issubset(active):
            continue
        signs = np.asarray(profile['signs']); widths = np.asarray(profile['ranges'])
        stops = np.asarray(profile['stops'])
        fractions = signs * (np.asarray(q)[indices] - stops) / widths
        start, end = profile['trigger_distal_fraction']
        if fractions[0] < profile['trigger_proximal_fraction'] and start < fractions[1] < end:
            for index, sign, stop, width, fraction in zip(indices, signs, stops, widths, profile['reserve_fraction']):
                result.append((int(index), float(sign), float(stop + sign * width * fraction)))
    return result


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
    axis=unit(np.mean(directions,axis=0)) if palmar else unit(np.mean(forward,axis=0))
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
        maximum_tilt_rad=float(np.pi/2),planning_joint_bounds=bounds,digits=digits,
        source='signed terminal hinge cross distal direction; coherent palmar normals or radial finger-cage axis; swivel bounds keep flexion toward root center')


def restrict_contact_regions(pads,frame):
    digits={r['finger']:r for r in frame['digits']}
    for row in pads:
        normal=np.asarray(digits[row['finger']]['flexion_side_local'])
        original=row['regions']
        distal=np.asarray(row['distal_direction'])
        # A fingertip can form an inward contact after flexion. Keep its distal
        # cap, while still excluding dorsal and hinge-axis side faces.
        keep=[dict(r,anatomical_flexion_cosine=float(np.dot(r['normal'],normal))) for r in original
            if np.dot(r['normal'],normal)>=.5 or (np.dot(r['normal'],distal)>=.8 and np.dot(r['normal'],normal)>=-1e-6)]
        if not keep:raise ValueError('No mesh-supported flexion-side patch: '+row['finger'])
        from contact_affordance import preferred_closing_region
        best=keep[preferred_closing_region(keep,normal,distal)]
        eligible_count=len(keep)
        # The original 48-region limit now covers useful faces only. Preserve
        # the functional default before choosing farthest physical coverage.
        if len(keep)>48:
            points=np.asarray([r['point'] for r in keep])
            scale=max(float(2*np.max(np.linalg.norm(points-points.mean(0),axis=1))),1e-6)
            chosen=[best];remaining=[r for r in keep if r is not best]
            while len(chosen)<48 and remaining:
                def separation(candidate):
                    return round(min(np.linalg.norm(np.asarray(candidate['point'])-r['point'])/scale
                        +.5*(1-np.dot(candidate['normal'],r['normal'])) for r in chosen),8)
                index=max(range(len(remaining)),key=lambda i:separation(remaining[i]))
                chosen.append(remaining.pop(index))
            keep=chosen
        row.update(regions=keep,point_m=best['point'],outward_normal=best['normal'],support_radius_m=best['radius_m'],
            anatomical_region_filter=dict(original_count=len(original),eligible_count=eligible_count,
                kept_count=len(keep),maximum_regions=48,minimum_flexion_cosine=.5,distal_cap_cosine=.8),
            selection_source='largest exposed support disc on flexion side, then distal reach; filter before coverage compression')
        row['contact_model']['support_radius_m']=best['radius_m']


def inter_finger_report(robot,q,targets):
    """Require the planned grasp center inside the projected terminal cage.

    Uses public contact targets and static geometry only. It is an additional
    task gate, never a substitute for the evaluator's lift/contact evidence.
    """
    poses=robot.fk(q);axis=unit(poses[robot.palm_link][:3,:3]@robot.palm_forward_axis)
    u=np.eye(3)[np.argmin(abs(axis))];u=unit(u-axis*(u@axis));basis=np.array([u,np.cross(axis,u)])
    if len(robot.catalog)<3:return dict(passed=True,available=False,source='fewer than three terminal bodies')
    if hasattr(robot,'meshes'):
        # Terminal bodies have finite width. Their centers alone form an
        # unjustified inner approximation of the space between real fingers.
        if not hasattr(robot,'_anatomical_envelope_meshes'):
            links={row['link'] for row in robot.catalog.values()}
            joints=getattr(getattr(robot,'description',None),'joints',())
            while True:
                expanded=links|{child for parent,child,_,_,kind,_ in joints if parent in links and kind=='fixed'}
                if expanded==links:break
                links=expanded
            robot._anatomical_envelope_meshes=[(name,vertices) for name,vertices in robot.meshes if name in links]
        parts=robot._anatomical_envelope_meshes
        if not parts:return dict(passed=False,available=False,source='missing terminal assembly geometry')
        points=np.concatenate([np.asarray(vertices)@poses[name][:3,:3].T+poses[name][:3,3] for name,vertices in parts])
        source='public grasp-center projection inside the convex hull of actual terminal assembly meshes; collision gates remain separate'
    else:
        # Synthetic geometry-only callers may explicitly supply point digits.
        points=np.array([poses[row['link']][:3,:3]@row.get('assembly_centroid_local_m',row['point_m'])+poses[row['link']][:3,3] for row in robot.catalog.values()])
        source='point-digit fixture projection; no finite body geometry supplied'
    projected=points@basis.T;target=np.mean(targets,axis=0)@basis.T
    try:
        hull=ConvexHull(projected);outside=float(np.max(hull.equations[:,:2]@target+hull.equations[:,2]))
    except QhullError:return dict(passed=False,available=False,source='degenerate terminal cage')
    return dict(passed=outside<=.002,available=True,maximum_outside_m=outside,tolerance_m=.002,
        source=source)
