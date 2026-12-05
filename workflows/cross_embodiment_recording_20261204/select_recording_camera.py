"""CPU-only visibility planning from prior physical evidence; no policy access."""
from pathlib import Path
import json,xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

R=Path(__file__).resolve().parent
def matrix(pose):
    m=np.eye(4);m[:3,:3]=Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix();m[:3,3]=pose[:3];return m
def origin(node):
    m=np.eye(4)
    if node is not None:
        m[:3,3]=np.fromstring(node.get('xyz','0 0 0'),sep=' ')
        m[:3,:3]=Rotation.from_euler('xyz',np.fromstring(node.get('rpy','0 0 0'),sep=' ')).as_matrix()
    return m
def world_meshes(episode,row):
    hand=json.loads((episode/'cross_hand_loaded.json').read_text())
    transforms={n:matrix(p) for n,p in zip(hand['actual_body_names'],row['body_poses'])}
    urdf=ET.parse(hand['urdf_path']).getroot()
    parents={j.find('child').get('link'):(j.find('parent').get('link'),origin(j.find('origin'))) for j in urdf.findall('joint')}
    def transform(name):
        if name not in transforms:
            parent,offset=parents[name];transforms[name]=transform(parent)@offset
        return transforms[name]
    meshes=[]
    for link in urdf.findall('link'):
        for visual in link.findall('visual'):
            g=visual.find('geometry/mesh')
            if g is None:continue
            mesh=trimesh.load(g.get('filename'),force='mesh');mesh.apply_scale(np.fromstring(g.get('scale','1 1 1'),sep=' '))
            mesh.apply_transform(transform(link.get('name'))@origin(visual.find('origin')));meshes.append(mesh)
    scene=json.loads((episode/'scene.json').read_text());obj=trimesh.load(scene['mesh'],force='mesh');obj.apply_transform(matrix(row['object_pose']))
    return trimesh.util.concatenate(meshes),obj
def visible_fraction(hand,obj,eye):
    # Intersect rays aimed at the projected object, then compare the nearest
    # object surface with the hand. Exact source visual triangles are used.
    center=obj.bounds.mean(0);forward=center-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    size=np.max(obj.extents)*.62
    grid=np.linspace(-size,size,27);x,y=np.meshgrid(grid,grid)
    points=center+x.ravel()[:,None]*right+y.ravel()[:,None]*up
    rays=points-eye;rays/=np.linalg.norm(rays,axis=1)[:,None];starts=np.repeat(eye[None],len(rays),axis=0)
    hits,ids,_=obj.ray.intersects_location(starts,rays,multiple_hits=False)
    if len(ids)==0:return 0.
    distances=np.linalg.norm(hits-eye,axis=1)
    hp,hi,_=hand.ray.intersects_location(starts[ids],rays[ids],multiple_hits=False)
    blocked=np.zeros(len(ids),bool)
    if len(hi):blocked[hi]=np.linalg.norm(hp-eye,axis=1)<distances[hi]-.00005
    return float(1-blocked.mean())
def main():
    ep=R/'runs/fast_wuji_video_abc_199784_a00/episode'
    rows=[json.loads(l) for l in (ep/'steps.jsonl').open()]
    indices=sorted(set([int(len(rows)*f) for f in [.48,.62,.78,.94]]+[len(rows)-1]))
    snapshots=[world_meshes(ep,rows[i]) for i in indices]
    candidates=[dict(eye=[.145,-.19,.145],label='old')]
    for z in [.06,.09,.12,.17]:
        for angle in range(0,360,30):
            a=np.deg2rad(angle);candidates.append(dict(eye=[float(.24*np.cos(a)),float(.24*np.sin(a)),z],label=f'az{angle}_z{z}'))
    for c in candidates:
        c['visibility']=[visible_fraction(hand,obj,np.asarray(c['eye'])) for hand,obj in snapshots]
        c['minimum']=min(c['visibility']);c['mean']=float(np.mean(c['visibility']))
    candidates.sort(key=lambda c:(c['minimum'],c['mean']),reverse=True)
    report=dict(source_episode=str(ep),sample_steps=indices,method='CPU ray intersection of physical hand/object visual geometry, for presentation camera selection only',candidates=candidates)
    (R/'camera_visibility_plan.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(best=candidates[:5],old=next(c for c in candidates if c['label']=='old')),indent=2),flush=True)
if __name__=='__main__':main()
