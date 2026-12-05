"""Derive a downward, extended and open reset from static URDF geometry only.

No object pose, contact target, hand name, recorded grasp or simulation feedback
enters this initializer. Full authored meshes admit the final posture.
"""
import itertools
import time
import numpy as np
import trimesh
import fcl
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def downward_rotation(world_forward):
    axis=np.asarray(world_forward,float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-8:
        raise ValueError('Finite nonzero anatomical forward axis required')
    return Rotation.align_vectors([[0.,0.,-1.]],[axis/np.linalg.norm(axis)])[0].as_matrix()


def derive_initial_posture(hand, palm_link, base_position=(-.18,0.,.30), minimum_height=.05, task_frame=None):
    started=time.perf_counter()
    base=np.array([hand.index[n] for n in hand.base_joint_names],int)
    if len(base)!=6:raise ValueError('Six declared XYZ/ZYX base coordinates required')
    fingers=np.array([i for i in range(len(hand.joint_names)) if i not in base],int)
    lo=hand.lower[fingers]+1e-6;hi=hand.upper[fingers]-1e-6
    if not np.isfinite(np.r_[lo,hi]).all() or np.any(hi<=lo):
        raise ValueError('Finite ordered finger limits required for open initialization')
    neutral=np.clip(np.zeros(len(hand.joint_names)),hand.lower,hand.upper)
    neutral[fingers]=np.clip(neutral[fingers],lo,hi);neutral[base]=0.
    zero=hand.fk(neutral);chains,paths=hand.discover_finger_chains()
    child={hand.joint_names[i]:c for _,c,_,_,_,i in hand.joints if i is not None}
    groups={}
    for entry in hand.collision_meshes:
        mesh=trimesh.load(entry['path'],force='mesh',process=True)
        mesh.apply_scale(entry['scale']);mesh.apply_transform(entry['origin'])
        groups.setdefault(entry['link'],[]).append(mesh)
    meshes={name:trimesh.util.concatenate(parts) for name,parts in groups.items()}
    features=[]
    for chain in chains:
        terminal=chain['terminal_link'];parts=[]
        for name,mesh in meshes.items():
            if paths[name]!=tuple(chain['joint_names']):continue
            piece=mesh.copy();piece.apply_transform(np.linalg.inv(zero[terminal])@zero[name]);parts.append(piece)
        if not parts:raise ValueError('Terminal assembly has no collision geometry: '+terminal)
        assembly=trimesh.util.concatenate(parts)
        features.append((terminal,assembly.centroid,child[chain['finger']]))
    if len(features)<2:raise ValueError('At least two articulated digits required')
    def points(q):
        poses=hand.fk(q)
        tips=np.array([poses[t][:3,:3]@p+poses[t][:3,3] for t,p,_ in features])
        roots=np.array([poses[root][:3,3] for _,_,root in features])
        return tips,roots
    initial_tips,initial_roots=points(neutral)
    forward=np.mean(initial_tips-initial_roots,axis=0);forward/=np.linalg.norm(forward)
    palm_forward=zero[palm_link][:3,:3].T@forward
    approach=forward if task_frame is None else zero[palm_link][:3,:3]@np.asarray(task_frame['forward_axis_in_palm'])
    palm_forward=zero[palm_link][:3,:3].T@approach
    lengths=np.linalg.norm(initial_tips-initial_roots,axis=1)
    if np.any(lengths<1e-5):raise ValueError('Degenerate finger reach')
    pair=np.array(list(itertools.combinations(range(len(features)),2)))
    scale=float(np.mean(lengths));ranges=hi-lo
    def pack(x):
        q=neutral.copy();q[fingers]=lo+np.asarray(x)*ranges;return q
    def measures(q):
        tips,roots=points(q);reach=np.linalg.norm(tips-roots,axis=1)
        lateral=tips-np.outer(tips@forward,forward)
        squared=np.sum((lateral[pair[:,0]]-lateral[pair[:,1]])**2,axis=1)
        return reach,(tips-roots)@forward,squared
    old_reach,old_forward,old_spread=measures(neutral)
    x0=(neutral[fingers]-lo)/ranges
    desired_distance=np.sqrt(old_spread)+.15*scale
    def objective(x):
        reach,_,spread=measures(pack(x))
        deficit=np.maximum(desired_distance-np.sqrt(np.maximum(spread,0.)),0.)/scale
        return float(np.mean(deficit**2)+.005*np.mean((x-x0)**2)
            +.01*np.mean(np.maximum(1.-reach/lengths,0.)**2))
    def constraints(x):
        reach,axial,spread=measures(pack(x))
        # Keep fingers extended and on the working side of the palm. Opening
        # cannot collapse a previously separated pair of terminal assemblies.
        return np.r_[reach/lengths-.95,
            (axial-np.minimum(old_forward,np.cos(np.pi/4)*lengths))/scale,
            (spread-old_spread)/scale**2]
    candidates=[dict(q=neutral.copy(),origin='legal_neutral',score=objective(x0))]
    for fraction in (None,.1,.3,.6):
        seed=x0 if fraction is None else np.full(len(fingers),fraction)
        fit=minimize(objective,seed,method='SLSQP',bounds=[(0.,1.)]*len(fingers),
            constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=65,ftol=1e-8))
        if np.isfinite(fit.x).all() and constraints(fit.x).min()>=-1e-7:
            candidates.append(dict(q=pack(fit.x),origin='geometry_open',score=float(fit.fun),iterations=int(fit.nit)))
    models={};supports={}
    for name,mesh in meshes.items():
        model=fcl.BVHModel();model.beginModel(len(mesh.vertices),len(mesh.faces))
        model.addSubModel(np.asarray(mesh.vertices,dtype=float),np.asarray(mesh.faces,dtype=np.int32));model.endModel();models[name]=model
        vertices=np.asarray(mesh.vertices)
        try:supports[name]=vertices[ConvexHull(vertices).vertices]
        except QhullError:supports[name]=vertices
    excluded=hand.structural_collision_exclusions(list(meshes))
    rotation=downward_rotation(approach)
    rows=[];selected=None
    for candidate in sorted(candidates,key=lambda x:x['score']):
        q=candidate['q'].copy();q[base[:3]]=base_position;q[base[3:]]=Rotation.from_matrix(rotation).as_euler('ZYX')
        poses=hand.fk(q)
        lowest=min(float((v@poses[n][:3,:3].T+poses[n][:3,3])[:,2].min()) for n,v in supports.items())
        q[base[2]]+=max(0.,minimum_height-lowest)
        # Keep the complete reset hand left of the central observation area.
        # A palm-down hand extends horizontally beyond the old base offset.
        # This static workspace rule uses no object pose or hidden state.
        rightmost=max(float((v@poses[n][:3,:3].T+poses[n][:3,3])[:,0].max()) for n,v in supports.items())
        q[base[0]]-=max(0.,rightmost+.08)
        if np.any(q<hand.lower) or np.any(q>hand.upper):continue
        poses=hand.fk(q);bounds={n:np.array([(v@poses[n][:3,:3].T+poses[n][:3,3]).min(0),(v@poses[n][:3,:3].T+poses[n][:3,3]).max(0)]) for n,v in supports.items()}
        objects={};hits=[]
        for a,b in itertools.combinations(sorted(meshes),2):
            if (a,b) in excluded or np.any(bounds[a][1]<bounds[b][0]) or np.any(bounds[b][1]<bounds[a][0]):continue
            for n in (a,b):
                if n not in objects:objects[n]=fcl.CollisionObject(models[n],fcl.Transform(poses[n][:3,:3],poses[n][:3,3]))
            if fcl.collide(objects[a],objects[b],fcl.CollisionRequest(),fcl.CollisionResult()):hits.append([a,b])
        _,_,spread=measures(candidate['q']);row=dict(origin=candidate['origin'],score=candidate['score'],self_collisions=hits,
            rms_aperture_m=float(np.sqrt(spread.mean())),minimum_terminal_pair_distance_m=float(np.sqrt(spread.min())),
            minimum_world_z_m=min(float(v[0,2]) for v in bounds.values()),q=q.tolist())
        rows.append(row)
        if not hits:selected=row;break
    if selected is None:raise ValueError('No collision-free open initialization within URDF limits')
    return np.asarray(selected['q']),dict(version='urdf_open_down_v1',
        source='URDF terminal rigid assembly centroids, joint limits, FK and authored collision triangles only',
        task_forward_axis_in_palm=palm_forward.tolist(),desired_world_forward=[0.,0.,-1.],
        opening_goal=dict(extra_pair_distance_fraction_of_mean_reach=.15,
            minimum_extension_fraction=.95,working_cone_degrees=45,
            note='retain an anatomical neutral thumb direction if outside the cone'),
        old_forward_world=forward.tolist(),neutral_rms_aperture_m=float(np.sqrt(old_spread.mean())),
        selected=selected,candidates_checked=rows,planning_wall_s=time.perf_counter()-started)
