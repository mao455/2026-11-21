exec(open(__file__.replace('fk_invariance.py','probe.py')).read().split('out={}')[0])
from hand_description import HandDescription
rng=np.random.default_rng(91205);report=[]
for label,path in [('wuji',ROOT/'other_hands_v13/wuji_56856/episode'),('threefinger',ROOT/'other_hands_v13/threefinger_cylinder/episode'),('xhand',Path(__file__).parent/'v14_xhand_56856/episode')]:
 data=json.loads((path/'public/initial.json').read_text())['robot_description'];s._ACTIVE_DESCRIPTION=data;robot=s.Robot();original=robot.description;perm=rng.permutation(len(robot.names));names=[robot.names[i]for i in perm]
 moved=HandDescription(data['urdf_path'],joint_names=names,pads=original.pads,base_joint_names=data['base_joint_names'])
 maximum=0.
 for _ in range(12):
  q=robot.lo+(robot.hi-robot.lo)*rng.uniform(.1,.9,len(robot.names));a=original.fk(q);b=moved.fk(q[perm]);maximum=max(maximum,max(float(np.max(abs(a[k]-b[k])))for k in a))
 report.append(dict(hand=label,links=len(a),joints=len(names),states=12,max_transform_error=maximum,scope='same URDF and physical state, permuted command vector; no physical success claim'))
 print(report[-1],flush=True)
(Path(__file__).parent/'fk_invariance.json').write_text(json.dumps(report,indent=2))
