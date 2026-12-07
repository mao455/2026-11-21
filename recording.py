"""Private presentation RGB recorder for all admitted cross-embodiment hands."""
import hashlib,json,queue,threading,time,pickle
import numpy as np
import imageio.v2 as imageio
class Recorder:
    def __init__(self,env,cfg,out,case,enabled=False):
        self.enabled=enabled;self.env=env;self.out=out;self.last=-1;self.count=0;self.error=None;self.encode_s=0.
        if not enabled:return
        from isaaclab.sensors import Camera,CameraCfg
        import isaaclab.sim as sim_utils
        import torch
        camera_cfg=CameraCfg(prim_path='/World/RecordingExternalCamera',update_period=0.,height=720,width=960,data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=25.,horizontal_aperture=20.955,clipping_range=(.005,5.)))
        self.camera=Camera(camera_cfg);self.camera._initialize_impl()
        self.eye=[.30,0.,.37];self.target=[0.,0.,.07]
        self.frame_scene()
        self.q=queue.Queue(maxsize=120);self.stream=(out/'recording_frames.jsonl').open('w',buffering=1048576)
        self.worker=threading.Thread(target=self.encode,daemon=True);self.worker.start()
    def frame_scene(self):
        if not self.enabled:return
        import torch
        from hand_runtime import selected
        names=self.env.hand.body_names
        tips=[names.index(p['link']) for p in selected()['pads'] if p['link'] in names]
        bodies=self.env.hand.data.body_pos_w[0,tips].detach().cpu().numpy()
        obj=self.env.object.data.body_link_pos_w[0].detach().cpu().numpy().reshape(-1,3)
        points=np.vstack([bodies,obj])
        target=(points.min(0)+points.max(0))/2
        elevation=np.deg2rad(25.)
        forward=np.array([-np.cos(elevation),0.,-np.sin(elevation)])
        right=np.array([0.,1.,0.]);up=np.cross(right,forward)
        local=points-target;depth=local@forward
        margin=.040
        distance=max(.30,float(np.max((np.abs(local@right)+margin)/(20.955/50)-depth)),float(np.max((np.abs(local@up)+margin)/(20.955/50*.75)-depth)))*1.08
        if hasattr(self,'frame_target'):
            target=.85*self.frame_target+.15*target
            distance=max(distance,.85*self.frame_distance+.15*distance)
        self.frame_target=target;self.frame_distance=distance
        self.target=target.tolist();self.eye=(target-forward*distance).tolist()
        self.camera.set_world_poses_from_view(torch.tensor([self.eye],dtype=torch.float32,device=self.env.device),torch.tensor([self.target],dtype=torch.float32,device=self.env.device))
    def encode(self):
        writers=[]
        try:
            writers=[imageio.get_writer(self.out/n,fps=30,codec='libx264',quality=8,macro_block_size=2,ffmpeg_params=['-preset','veryfast','-threads','1']) for n in ('external_30fps.mp4','fingereye_30fps.mp4')]
            while True:
                item=self.q.get()
                if item is None:break
                start=time.perf_counter()
                for writer,frame in zip(writers,item):writer.append_data(frame)
                self.encode_s+=time.perf_counter()-start
        except BaseException as exc:self.error=repr(exc)
        finally:
            for writer in writers:writer.close()
    def capture(self,step,phase,frames):
        if not self.enabled or step==self.last:return
        if self.error:raise RuntimeError(self.error)
        from sim_env.camera_recorder import to_uint8_batch
        self.camera.update(0.,force_recompute=True)
        external=to_uint8_batch(self.camera.data.output['rgb'])[0][...,:3].copy()
        names=[n for n in frames if n!='third_view']
        if not names:raise RuntimeError('No FingerEye RGB available')
        tiles=[frames[n][0][...,:3] for n in names]
        tiles.extend(np.zeros_like(tiles[0]) for _ in range((-len(tiles))%3))
        fingers=np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])
        self.q.put((external,fingers.copy()))
        if self.count==0:
            (self.out/'recording_camera.json').write_text(json.dumps(dict(source='live private presentation camera; terminal links and object framed at fixed 25-degree elevation',resolution=[960,720],eye=self.eye,target=self.target,fps=30,physics_hz=120,camera_names=names,policy_access=False,extra_render_products=1,scope='New physical execution; private external view plus exact post-noise policy RGB. No pose playback.'),indent=2))
        self.stream.write(json.dumps(dict(frame=self.count,step=step,time_s=step/120,phase=phase,eye=self.eye,target=self.target,elevation_deg=25,external_rgb_sha256=hashlib.sha256(external.tobytes()).hexdigest(),sha256={n:hashlib.sha256(frames[n][0][...,:3].tobytes()).hexdigest() for n in names}))+'\n')
        if self.count%300==0:imageio.imwrite(self.out/'preview_latest.jpg',external)
        self.count+=1;self.last=step
    def close(self):
        if not self.enabled:return
        if self.worker.is_alive():self.q.put(None)
        self.worker.join();self.stream.close()
        self.save_motion()
        (self.out/'video_timing.json').write_text(json.dumps(dict(encode_worker_s=self.encode_s,frames=self.count,fps=30,duration_s=self.count/30,first_sample_s=0,last_sample_s=self.last/120,error=self.error)))
        if self.error:raise RuntimeError(self.error)

    def save_motion(self):
        """Export named 120 Hz measured states and commands alongside every video."""
        scene=json.loads((self.out/'scene.json').read_text())
        keys=('step','time_s','target_q','actual_q','actual_qvel','object_pose','object_velocity','phase')
        data={k:[] for k in keys}
        for line in (self.out/'steps.jsonl').open():
            row=json.loads(line)
            for k in keys:data[k].append(row[k])
        payload=dict(format='fingereye.recorded_physics_motion.v1',physics_hz=120,
            video_fps=30,joint_names=scene['robot_description']['joint_names'],
            initial_q=scene['robot_description']['initial_q'],scene=scene,
            video_frames=[json.loads(l) for l in (self.out/'recording_frames.jsonl').open()],
            replay_scope='Recorded original physical execution; commands require physics replay, measured poses are diagnostic only',
            **{k:np.asarray(v) if k!='phase' else v for k,v in data.items()})
        pending=self.out/'motion.pkl.partial'
        with pending.open('wb') as stream:pickle.dump(payload,stream,protocol=5)
        pending.replace(self.out/'motion.pkl')
