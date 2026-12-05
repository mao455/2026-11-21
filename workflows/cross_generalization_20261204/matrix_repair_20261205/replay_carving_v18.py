from pathlib import Path
exec(open(str(Path(__file__).parent/'surface_audit.py')).read().split('notes=[]')[0])
EP=ROOT/'v18_wuji_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
s.CAMERAS=tuple(s._ACTIVE_DESCRIPTION['fingereye_calibration'])
obs={}
for line in (EP/'public_responses.jsonl').open():
 o=json.loads(line).get('observation',{})
 if o.get('step',99999)<=2820:obs[o['step']]=o
 elif o.get('step',0)>2820:break
step=0;needed=set();last_descend=0
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')!='step':continue
 step+=r['steps']
 if step>2820:break
 if r['phase']=='observe_descend':last_descend=step
 if r['phase']in ('observe_settle','observe_parallax_settle'):needed.add(step)
needed.update([last_descend,2460,2580,2700,2820]);print('frames',sorted(needed),flush=True)
info=s._S3_ESTIMATE(obs[0]);vol=s._S3_VOLUME(robot,s._ACTIVE_DESCRIPTION['fingereye_calibration'],info)
free={v:np.zeros(len(vol.grid),bool)for v in [0.,.5,1.]};support={v:np.zeros(len(vol.grid),bool)for v in free}
for st in sorted(needed):
 if st not in obs:continue
 poses,frames=vol.frames(obs[st]);ss={v:np.zeros(len(vol.grid),int)for v in free};ff={v:np.zeros(len(vol.grid),int)for v in free}
 for name,f in frames.items():
  uv,dist,valid=vol.project(name,vol.grid,f['camera']);sdf=s.map_coordinates(f['sdf'],uv[:,::-1].T,order=1,mode='constant',cval=100.);depth=s.map_coordinates(f['robot_depth'],uv[:,::-1].T,order=0,mode='constant',cval=0.);visible=valid&(dist<depth-.0005)&s.color_projection_known(f,uv)
  for v in free:ss[v]+=visible&(sdf<=v);ff[v]+=visible&(sdf>v)
 for v in free:free[v]|=ff[v]>0;support[v]|=ss[v]>=2
print('results',flush=True)
result={}
for v in free:
 points=vol.grid[support[v]&~free[v]];print(v,len(points),np.round([points.min(0)*1000,points.max(0)*1000],2),flush=True);result['points_'+str(v)]=points
np.savez_compressed(ROOT/'carving_replay_v18.npz',**result)
