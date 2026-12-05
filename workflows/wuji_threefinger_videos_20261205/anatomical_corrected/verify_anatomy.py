from pathlib import Path
from collections import deque
from types import SimpleNamespace
import sys,json,numpy as np,trimesh
from scipy.spatial.transform import Rotation
LIVE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(LIVE))
from hand_description import HandDescription
from anatomical_grasp import inter_finger_report

def verify(episode):
    d=json.loads((episode.parent/'hand_model/description.json').read_text());frame=d['task_frame']
    hand=HandDescription(d['urdf_path'],joint_names=d['joint_names'],base_joint_names=d['base_joint_names'])
    robot=SimpleNamespace(fk=hand.fk,palm_link=d['palm_link'],palm_forward_axis=np.array(frame['forward_axis_in_palm']),catalog={r['finger']:r for r in d['pads']})
    scene=json.loads((episode/'scene.json').read_text());mesh=trimesh.load(scene['mesh'],force='mesh',process=False);center=mesh.bounds.mean(0)
    with (episode/'steps.jsonl').open() as stream:rows=[json.loads(line) for line in deque(stream,maxlen=240)]
    samples=[]
    for row in rows:
        q=np.asarray(row['actual_q']);poses=hand.fk(q);axis=poses[d['palm_link']][:3,:3]@robot.palm_forward_axis
        angle=float(np.arccos(np.clip(-axis[2],-1,1)))
        pose=np.asarray(row['object_pose']);world=Rotation.from_quat(pose[[4,5,6,3]]).apply(center)+pose[:3]
        enclosure=inter_finger_report(robot,q,[world])
        bound_fail=[name for name,(low,high) in frame.get('planning_joint_bounds',{}).items() if not low-.0025<=q[hand.index[name]]<=high+.0025]
        samples.append(dict(step=row['step'],tilt_rad=angle,enclosure=enclosure,bound_failures=bound_fail))
    result=dict(passed=len(samples)==240 and all(s['tilt_rad']<=frame['maximum_tilt_rad']+.0025 and s['enclosure']['passed'] and not s['bound_failures'] for s in samples),samples=len(samples),maximum_tilt_deg=float(np.rad2deg(max(s['tilt_rad'] for s in samples))),maximum_outside_cage_m=max(s['enclosure'].get('maximum_outside_m',float('inf')) for s in samples),source='all final 240 measured joint/object states; unchanged lift evaluator checked independently',details=samples)
    (episode/'anatomical_verification.json').write_text(json.dumps(result,indent=2));return {k:v for k,v in result.items() if k!='details'}

if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1])),indent=2))
