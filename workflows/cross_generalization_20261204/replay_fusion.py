exec(open('replay_rgb.py').read().split('results=[]')[0])
fixed._ACTIVE_DESCRIPTION=ready['robot_description'];fixed.CAMERAS=tuple(ready['robot_description']['fingereye_calibration'])
robot=fixed.Robot();volume=fixed._S3_VOLUME(robot,ready['robot_description']['fingereye_calibration'],info)
for step in [2064,7530,8094]:
 obs=observations[step];start=time.process_time();report=volume.carve(obs,fuse=True)
 print('FUSION',step,'cpu_s',time.process_time()-start,json.dumps(report),flush=True)
 if report['valid']:
  state=dict(info=info,volume=volume,obs=obs,actual_grasps=0)
  refined,change=fixed.s5_rgb_envelope(state,report)
  result,registration=fixed.register_rgb_rigid(volume,obs,refined)
  print('REGISTRATION',step,'change_m',change,json.dumps(registration),flush=True)
