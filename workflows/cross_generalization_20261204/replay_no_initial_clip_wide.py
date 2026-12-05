exec(open('replay_rgb.py').read().split('results=[]')[0])
import inspect
source=inspect.getsource(fixed._S3_VOLUME.carve)
source=source.replace(' & overhead','')
scope={};exec(source.lstrip() if False else __import__('textwrap').dedent(source),fixed.__dict__,scope)
fixed._ACTIVE_DESCRIPTION=ready['robot_description'];fixed.CAMERAS=tuple(ready['robot_description']['fingereye_calibration'])
robot=fixed.Robot()
initial_info=fixed._S3_ESTIMATE(ready['observation'])
volume=fixed._S3_VOLUME(robot,ready['robot_description']['fingereye_calibration'],initial_info)
center=np.asarray(initial_info['center'])[:2]
volume.axes=[np.arange(v-.045,v+.0451,.001) for v in center]+[volume.axes[2]]
volume.shape=tuple(len(a) for a in volume.axes)
volume.grid=np.stack(np.meshgrid(*volume.axes,indexing='ij'),-1).reshape(-1,3)
results=[]
for step in [2064,7530]:
 obs=observations[step];start=time.process_time();report=scope['carve'](volume,obs,fuse=True)
 print('FUSION',step,'cpu_s',time.process_time()-start,json.dumps(report),flush=True)
 if report['valid']:
  state=dict(info=initial_info,volume=volume,obs=obs,actual_grasps=0)
  refined,change=fixed.s5_rgb_envelope(state,report)
  result,registration=fixed.register_rgb_rigid(volume,obs,refined)
  print('REGISTRATION',step,json.dumps(registration),flush=True)
  results.append(dict(step=step,report=report,registration=registration))
(ROOT/'rgb_no_initial_clip_wide.json').write_text(json.dumps(results,indent=2))
