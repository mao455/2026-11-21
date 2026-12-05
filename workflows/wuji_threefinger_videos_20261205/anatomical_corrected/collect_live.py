from pathlib import Path
import os,sys,json,time,subprocess,shutil,hashlib,threading,traceback,signal,contextlib
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'snapshots/bootstrap'))
from resources import admission_slot
from verify_contacts import verify
from verify_anatomy import verify as verify_anatomy
from snapshot_live import snapshot,LIVE
import cv2
HANDS={'wuji':str(LIVE/'robots/wuji/hand.urdf'),'threefinger':json.loads((ROOT.parents[1]/'cross_generalization_20261204/other_hands_v13/sources.json').read_text())['hands']['threefinger']['path']}
ORDER=['abc_15836','abc_56856','abc_253893','abc_124373']
lock=threading.RLock();state=json.loads((ROOT/'state.json').read_text());adopted=dict(state['active']);state.update(status='running',source_for_new_runs=str(LIVE),maximum_parallel_recordings=4,host_memory_headroom_mib=5000)
completed_pairs={(a['hand'],a['object_id']) for a in state['attempts'] if a.get('physics',{}).get('steps',0)>0}
active_pairs={(a['hand'],a['object']) for a in state['active'].values()}
queue=[(hand,obj,'auto') for obj in ORDER for hand in ('threefinger','wuji') if (hand,obj) not in completed_pairs|active_pairs]
def save():
 with lock:
  p=ROOT/'state.tmp.json';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'state.json')
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
 except FileNotFoundError:return False
def resources():
 try:gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()[0])
 except Exception:gpu=0
 mem={a.split(':')[0]:int(a.split()[1]) for a in Path('/proc/meminfo').read_text().splitlines()}
 return gpu,mem['MemAvailable']//1024

def trial(hand,obj,mode='auto',adopt=None,new_label=None):
 label=adopt['label'] if adopt else new_label;session=Path(adopt['session']) if adopt else ROOT/'runs'/label;ep=session/'episode'
 row={'hand':hand,'object_id':obj,'session':str(session),'contact_mode':mode}
 try:
  slot=contextlib.nullcontext() if adopt else admission_slot(ROOT/'admission'/label)
  with slot:
   if adopt:pid=adopt['pid'];started=adopt['started_unix'];process=None;log=None
   else:
    src=snapshot(label)
    cmd=[sys.executable,str(src/'run_grasp.py'),'--robot-urdf',HANDS[hand],'--objects',str(ROOT/'objects_available.json'),'--case-file',str(ROOT/'cases'/f'{obj}.json'),'--output',str(session)]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1');log=(ROOT/f'{label}.log').open('w')
    process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);pid=process.pid;started=time.time()
    with lock:state['active'][label].update(status='recording',pid=pid,started_unix=started,source=str(src));save()
    print('START',label,pid,flush=True)
   interrupted=False;trace_offset=0
   while alive(pid) if process is None else process.poll() is None:
    if (ep/'first_failure.json').exists() and not (ep/'summary.json').exists() and time.time()-(ep/'first_failure.json').stat().st_mtime>4 and not interrupted:
     (ep/'recording_skip_reason.json').write_text(json.dumps({'reason':'Skip after original evaluator irreversible geometry failure','time_unix':time.time()}));os.kill(pid,signal.SIGINT);interrupted=True;print('SKIP_GEOMETRY',label,flush=True)
    trace_path=ep/'agent_trace.jsonl'
    if not interrupted and trace_path.exists():
     with trace_path.open() as trace:
      trace.seek(trace_offset)
      while True:
       position=trace.tell();line=trace.readline()
       if not line or not line.endswith('\n'):trace_offset=position;break
       trace_offset=trace.tell()
       try:
        event=json.loads(line)
        note=json.loads(event.get('text','{}')) if event.get('op')=='note' else {}
        recovery=note.get('s13_recovery',{});decision=recovery.get('decision',{})
       except (ValueError,TypeError):continue
       if recovery.get('event')=='failure_decision' and decision.get('action')=='retry' and decision.get('confirmed_empty'):
        (ep/'recording_skip_reason.json').write_text(json.dumps({'reason':'User requested skipping failed grasps; original policy confirmed empty grasp','decision':decision,'time_unix':time.time()},indent=2))
        os.kill(pid,signal.SIGINT);interrupted=True;print('SKIP_CONFIRMED_EMPTY',label,flush=True);break
    time.sleep(2)
   if log:log.close()
   row.update(return_code=process.returncode if process else None,elapsed_s=time.time()-started)
  result=json.loads((ep/'result.json').read_text()) if (ep/'result.json').exists() else {'success':False,'error':'Missing host result after interruption','physics':json.loads((ep/'summary.json').read_text()) if (ep/'summary.json').exists() else {}}
  row.update(success=bool(result.get('success')),error=result.get('error'),physics=result.get('physics',{}))
  if row['success']:
   row['anatomical_verification']=verify_anatomy(ep)
   if not row['anatomical_verification']['passed']:row.update(success=False,error='Measured posture or inter-finger enclosure failed')
  if row['success']:
   contact=verify(ep,ep/'three_finger_verification.json');row.update(finger_contact_verification=contact,three_finger_verified=contact['three_finger_verified'])
   timing=json.loads((ep/'video_timing.json').read_text());video=ep/'external_30fps.mp4';cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));decoded=0
   size=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))];visibility=[]
   while True:
    ok,frame=cap.read()
    if not ok:break
    decoded+=1;b,g,r=cv2.split(frame);mask=(r.astype('int16')>b.astype('int16')+35)&(g.astype('int16')>b.astype('int16')+30)&(r>140)&(g>120);visibility.append(int(mask.sum()))
   cap.release();row['video_check']={'fps':fps,'decoded_frames':decoded,'reported_frames':expected,'recorded_frames':timing['frames'],'resolution':size,'minimum_object_pixels':min(visibility,default=0),'hold_minimum_object_pixels':min(visibility[-60:],default=0)}
   if decoded!=expected or decoded!=timing['frames'] or abs(fps-30)>.01 or size!=[960,720] or timing.get('error'):row.update(success=False,error='Video integrity verification failed')
   else:
    target=ROOT/('videos' if row['three_finger_verified'] else 'fallback_videos')/f'{label}_45deg.mp4';target.parent.mkdir(exist_ok=True);shutil.copy2(video,target)
    row.update(video=str(target),video_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),duration_s=decoded/fps)
 except Exception:row.update(success=False,error=traceback.format_exc())
 with lock:
  state['attempts'].append(row);state['active'].pop(label,None)
  if row['success']:
   state['counts'][hand]+=1
   if row.get('three_finger_verified'):state['preferred_counts'][hand]+=1
  save()
 print('DONE',label,'success',row['success'],'three_finger',row.get('three_finger_verified'),'reason',row.get('error') or row.get('physics',{}).get('failure'),flush=True)
 return row

save();pending={};last_status=0
with ThreadPoolExecutor(max_workers=4) as pool:
 for label,job in adopted.items():
  job=dict(job,label=label);pending[pool.submit(trial,job['hand'],job['object'],'auto',job)]=label
 while queue or pending:
  with lock:queue=[j for j in queue if state['counts'][j[0]]<2]
  free,ram=resources();now=time.time()
  with lock:
   fresh=[a for a in state['active'].values() if now-a['reserved_unix']<90]
   reserved=sum(4096 for a in fresh);reserved_ram=sum(22000 if a['hand']=='threefinger' else 9000 for a in fresh)
   state.update(gpu_free_mib=free,host_available_mib=ram,startup_reservation_mib=reserved);save()
  if queue and len(pending)<4 and free-reserved>=7168:
   waiting_three=any(h=='threefinger' for h,o,m in queue)
   active_three=sum(a['hand']=='threefinger' for a in state['active'].values())
   active_wuji=sum(a['hand']=='wuji' for a in state['active'].values())
   chosen=next((i for i,(h,o,m) in enumerate(queue) if ram-reserved_ram>=(22000 if h=='threefinger' else 9000)+5000 and not (h=='wuji' and waiting_three and active_three==0 and active_wuji>=2)),None)
   if chosen is not None:
    hand,obj,mode=queue.pop(chosen);label=f'{hand}_{obj}_anatomical';retry=0
    while (ROOT/'runs'/label).exists() or (ROOT/'snapshots'/label).exists():
     retry+=1;label=f'{hand}_{obj}_anatomical_retry{retry}'
    with lock:state['active'][label]={'hand':hand,'object':obj,'status':'launching','reserved_unix':now,'session':str(ROOT/'runs'/label)};save()
    pending[pool.submit(trial,hand,obj,mode,None,label)]=label;continue
  if pending:
   done,_=wait(pending,timeout=3,return_when=FIRST_COMPLETED)
   for future in done:future.result();pending.pop(future)
  else:time.sleep(3)
  if now-last_status>45:
   print('STATUS',json.dumps({'counts':state['counts'],'preferred':state['preferred_counts'],'active':list(state['active']),'gpu_free_mib':free,'host_available_mib':ram,'remaining':len(queue)}),flush=True);last_status=now
state.update(status='complete' if all(v>=2 for v in state['counts'].values()) else 'candidates_exhausted',finished_unix=time.time());save();print('FINISHED',state['counts'],flush=True)
