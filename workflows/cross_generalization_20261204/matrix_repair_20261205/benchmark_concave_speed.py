"""Compare exact reference and accelerated audits on recorded native poses."""
import json,sys,time,collections
from pathlib import Path
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(SOURCE))
from hand_description import HandDescription
from nonconvex_object_audit import ConcaveAudit
from concave_acceleration import AcceleratedConcaveAudit
reports=[]
for case in ['v33_wuji_15836','v32_xhand_15836','v27_wuji_56856']:
    episode=ROOT/case/'episode';scene=json.loads((episode/'scene.json').read_text());d=scene['robot_description']
    hand=HandDescription(d['urdf_path'],joint_names=d['joint_names'],base_joint_names=d['base_joint_names'])
    body_names=json.loads((episode/'all_hand_object_contact_manifest.json').read_text())['body_pose_names']
    parent={child:(par,kind) for par,child,_,_,kind,_ in hand.joints}
    zero=hand.fk(np.zeros(len(d['joint_names'])))
    pieces=collections.defaultdict(list)
    for entry in hand.collision_meshes:
        body=entry['link']
        while body not in body_names:
            par,kind=parent[body];assert kind=='fixed',(body,kind);body=par
        mesh=trimesh.load(entry['path'],force='mesh',process=True)
        mesh.apply_scale(entry['scale']);mesh.apply_transform(entry['origin'])
        mesh.apply_transform(np.linalg.inv(zero[body])@zero[entry['link']])
        pieces[body].append(mesh)
    meshes={name:trimesh.util.concatenate(parts) for name,parts in pieces.items()}
    obj=trimesh.load(scene['mesh'],force='mesh',process=True)
    reference=ConcaveAudit(meshes,obj);fast=AcceleratedConcaveAudit(meshes,obj)
    total=json.loads((episode/'summary.json').read_text())['steps']
    indices=set(np.linspace(0,total-1,80,dtype=int));samples=[]
    for line in (episode/'steps.jsonl').open():
        rec=json.loads(line)
        if rec['step'] in indices:samples.append(rec)
    times=dict(reference=0.,accelerated=0.);max_error=0.;failures=0
    for rec in samples:
        poses=dict(zip(body_names,np.asarray(rec['body_poses'])));pose=np.asarray(rec['object_pose'])
        start=time.perf_counter();a=reference.check(poses,pose);times['reference']+=time.perf_counter()-start
        start=time.perf_counter();b=fast.check(poses,pose);times['accelerated']+=time.perf_counter()-start
        for key in a:
            if key in ('hand_table_min_z','object_min_z'):
                error=abs(a[key]-b[key]);max_error=max(max_error,error);assert error<1e-12,(case,rec['step'],key,error)
            else:assert a[key]==b[key],(case,rec['step'],key,a[key],b[key])
        failures+=not a['passed']
    row=dict(case=case,samples=len(samples),reference_failures=failures,seconds=times,
        speedup=times['reference']/times['accelerated'],max_metric_error_m=max_error,
        input_vertices=sum(len(mesh.vertices) for mesh in meshes.values()),
        support_vertices=sum(len(v) for v in fast.supports.values()),mismatches=0)
    reports.append(row);print(json.dumps(row),flush=True)
(ROOT/'concave_speed_equivalence.json').write_text(json.dumps(dict(scope='Offline native pose replay with original URDF fixed-body mesh reconstruction; CPU audit only, not end-to-end episode speed',cases=reports),indent=2))
