from pathlib import Path
import json,subprocess,hashlib
import cv2,numpy as np,imageio_ffmpeg
ROOT=Path(__file__).resolve().parent
state=json.loads((ROOT/'state.json').read_text());selected=[]
for row in state['attempts']:
 if not row.get('success'):continue
 name=f"{row['hand']}_{row['object_id']}_45deg"
 out=ROOT/'selected'/f'{name}.mp4';details=out.with_suffix('.json')
 if details.exists():selected.append(json.loads(details.read_text()));continue
 ep=Path(row['session'])/'episode';frames=[json.loads(s) for s in (ep/'recording_frames.jsonl').read_text().splitlines()]
 transitions=[]
 for f in frames:
  if not transitions or f['phase']!=transitions[-1]['phase']:transitions.append({k:f[k] for k in ('frame','time_s','phase')})
 descents=[f for f in transitions if 'descend' in f['phase'] and 'observe' not in f['phase']]
 start=max(0,next((f['frame']/30 for f in transitions if f['phase']=='s5_orient'),descents[0]['frame']/30 if descents else 0)-1)
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-hide_banner','-loglevel','error','-ss',str(start),'-i',row['video'],'-an','-c:v','libx264','-crf','18','-preset','veryfast','-threads','1','-movflags','+faststart',str(out)],check=True)
 cap=cv2.VideoCapture(str(out));fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));samples=[];decoded=0
 ids=set(np.linspace(0,count-1,6,dtype=int).tolist())
 while True:
  ok,im=cap.read()
  if not ok:break
  if decoded in ids:samples.append(cv2.resize(im,(480,360)))
  decoded+=1
 cap.release();assert decoded==count and abs(fps-30)<.01 and decoded>60
 poster=out.with_suffix('.jpg');cv2.imwrite(str(poster),np.vstack([np.hstack(samples[:3]),np.hstack(samples[3:])]))
 data=dict(hand=row['hand'],object_id=row['object_id'],video=str(out),poster=str(poster),source_video=row['video'],source_session=row['session'],trim_start_s=start,duration_s=count/fps,decoded_frames=decoded,three_finger_verified=row['three_finger_verified'],contact_verification=row['finger_contact_verification'],physics=row['physics'],phase_transitions=transitions,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
 details.write_text(json.dumps(data,indent=2));selected.append(data)
(ROOT/'selected/index.json').write_text(json.dumps(selected,indent=2));print(json.dumps([dict(hand=x['hand'],object=x['object_id'],duration=x['duration_s'],three_finger=x['three_finger_verified'],video=x['video']) for x in selected],indent=2))
