exec(open('replay_rgb.py').read().split('results=[]')[0])
import inspect
source=inspect.getsource(fixed._S3_VOLUME.carve)
source=source.replace(' & overhead','')
scope={};exec(source.lstrip() if False else __import__('textwrap').dedent(source),fixed.__dict__,scope)
fixed._ACTIVE_DESCRIPTION=ready['robot_description'];fixed.CAMERAS=tuple(ready['robot_description']['fingereye_calibration'])
robot=fixed.Robot()
initial_info=fixed._S3_ESTIMATE(ready['observation'])
volume=fixed._S3_VOLUME(robot,ready['robot_description']['fingereye_calibration'],initial_info)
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
(ROOT/'rgb_no_initial_clip.json').write_text(json.dumps(results,indent=2))
