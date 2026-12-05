exec(open(__file__.replace('replay_rgb.py','surface_audit.py')).read().split('notes=[]')[0])
s.CAMERAS=tuple(s._ACTIVE_DESCRIPTION['fingereye_calibration']);s.STAGE3_SUPPORT_CAMERAS=s.CAMERAS
observations={}
for line in (EP/'public_responses.jsonl').open():
 o=json.loads(line).get('observation',{})
 if o.get('step',99999)<=2580:observations[o['step']]=o
 elif o.get('step',0)>2580:break
info=s._S3_ESTIMATE(observations[0]);vol=s._S3_VOLUME(robot,s._ACTIVE_DESCRIPTION['fingereye_calibration'],info)
needed=[]
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')!='note':continue
 d=json.loads(r['text'])
 if 's5_stationary_rgb'in d:
  v=d['s5_stationary_rgb'];step=v['step']
  if step<=2580:needed.append(step)
# Reproduce initial settle carves then two active lateral observations.
first=next(o for st,o in sorted(observations.items())if st>=2334)
print('needed',needed,flush=True)
for st in sorted(set([*needed,2460,2580])):
 if st not in observations:continue
 report=vol.carve(observations[st],fuse=True);print(st,report.get('bounds_world_m'),report.get('occupied_voxels'),flush=True)
np.savez_compressed(ROOT/'rgb_replay.npz',points=vol.points,boundary=vol.boundary)
inputs=json.loads((ROOT/'replay_inputs_v17.json').read_text());p=np.array(inputs['begin']['points']);print('near voxel mm',s.cKDTree(vol.points).query(p)[0]*1000)
for z in [1,3,5,7,9,11,13,17,21]:
 a=vol.points[abs(vol.points[:,2]-z/1000)<.0006];print('z',z,'count',len(a),'bounds',np.round([a.min(0)*1000,a.max(0)*1000],2).tolist()if len(a)else None)
