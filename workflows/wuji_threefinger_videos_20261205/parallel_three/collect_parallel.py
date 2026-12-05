from pathlib import Path
import os,sys,json,time,subprocess,shutil,hashlib,threading,traceback,signal
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
ROOT=Path(__file__).resolve().parent;SRC=ROOT/'source';sys.path.insert(0,str(SRC))
from resources import admission_slot
from verify_contacts import verify
import cv2
HANDS={'wuji':str(SRC/'robots/wuji/hand.urdf'),'threefinger':json.loads((ROOT.parents[1]/'cross_generalization_20261204/other_hands_v13/sources.json').read_text())['hands']['threefinger']['path']}
ORDER=['abc_15836','abc_56856','abc_124373','abc_128816','abc_253893','abc_712698','abc_480016','abc_300071','abc_899222','abc_161250','abc_960932','abc_300857','abc_917706','abc_384833','abc_654832','abc_237551','abc_252028','abc_151730','abc_302686']
queue=[(hand,obj) for obj in ORDER for hand in ('threefinger','wuji')]
lock=threading.RLock()
state={'status':'running','target_per_hand':2,'preferred_counts':dict.fromkeys(HANDS,0),'counts':dict.fromkeys(HANDS,0),'active':{},'attempts':[],'started_unix':time.time(),'source':str(SRC),'maximum_parallel_recordings':4,'gpu_headroom_mib':3072,'contact_mode':'three','priority_objects':ORDER[:2]}
def save():
    with lock:
        p=ROOT/'state.tmp.json';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'state.json')
def gpu_free():
    try:return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()[0])
    except Exception:return 0

def trial(hand,obj):
    label=f'{hand}_{obj}';session=ROOT/'runs'/label;ep=session/'episode';row={'hand':hand,'object_id':obj,'session':str(session)}
    try:
        with admission_slot(ROOT/'admission'/label):
            cmd=[sys.executable,str(SRC/'run_grasp.py'),'--robot-urdf',HANDS[hand],'--objects',str(ROOT/'objects.json'),'--case-file',str(ROOT/'cases'/f'{obj}.json'),'--output',str(session)]
            started=time.time();env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            with (ROOT/f'{label}.log').open('w') as log:
                p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                with lock:state['active'][label].update(status='recording',pid=p.pid,started_unix=started);save()
                print('START',label,p.pid,flush=True);interrupted=False
                while p.poll() is None:
                    failure=ep/'first_failure.json'
                    if failure.exists() and not interrupted:
                        reason={'reason':'Skip after original evaluator irreversible geometry failure','time_unix':time.time()}
                        (ep/'recording_skip_reason.json').write_text(json.dumps(reason,indent=2));os.kill(p.pid,signal.SIGINT);interrupted=True
                        print('SKIP_GEOMETRY',label,flush=True)
                    time.sleep(2)
                row.update(return_code=p.returncode,elapsed_s=time.time()-started)
        result=json.loads((ep/'result.json').read_text()) if (ep/'result.json').exists() else {}
        row.update(success=bool(result.get('success')),error=result.get('error'),physics=result.get('physics',{}))
        if row['success']:
            contact=verify(ep,ep/'three_finger_verification.json');row.update(finger_contact_verification=contact,three_finger_verified=contact['three_finger_verified'])
            timing=json.loads((ep/'video_timing.json').read_text());video=ep/'external_30fps.mp4';cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));decoded=0
            size=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))];visibility=[]
            while True:
                ok,frame=cap.read()
                if not ok:break
                decoded+=1
                b,g,r=cv2.split(frame);mask=(r.astype('int16')>b.astype('int16')+35)&(g.astype('int16')>b.astype('int16')+30)&(r>140)&(g>120);visibility.append(int(mask.sum()))
            cap.release();row['video_check']={'fps':fps,'decoded_frames':decoded,'reported_frames':expected,'recorded_frames':timing['frames'],'resolution':size,'minimum_object_pixels':min(visibility,default=0),'hold_minimum_object_pixels':min(visibility[-60:],default=0)}
            if decoded!=expected or decoded!=timing['frames'] or abs(fps-30)>.01 or size!=[960,720] or timing.get('error'):row.update(success=False,error='Video integrity verification failed')
            else:
                target=ROOT/('videos' if row['three_finger_verified'] else 'fallback_videos')/f'{label}_45deg.mp4';shutil.copy2(video,target)
                row.update(video=str(target),video_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),duration_s=decoded/fps)
    except Exception:row.update(success=False,error=traceback.format_exc())
    with lock:
        state['attempts'].append(row);state['active'].pop(label,None)
        if row['success']:
            state['counts'][hand]+=1
            if row.get('three_finger_verified'):state['preferred_counts'][hand]+=1
        save()
    print('DONE',label,'success',row['success'],'three_finger',row.get('three_finger_verified'),'reason',row.get('physics',{}).get('failure',row.get('error')),flush=True)
    return row

save();pending={};last_gpu_poll=0
with ThreadPoolExecutor(max_workers=4) as pool:
    while queue or pending:
        with lock:queue=[j for j in queue if state['preferred_counts'][j[0]]<2]
        free=gpu_free();now=time.time()
        with lock:
            reserved=sum(4096 for a in state['active'].values() if now-a['reserved_unix']<60)
            state['gpu_free_mib']=free;state['startup_reservation_mib']=reserved;save()
        if queue and len(pending)<4 and free-reserved>=7168:
            hand,obj=queue.pop(0);label=f'{hand}_{obj}'
            with lock:state['active'][label]={'hand':hand,'object':obj,'status':'launching','reserved_unix':time.time(),'session':str(ROOT/'runs'/label)};save()
            pending[pool.submit(trial,hand,obj)]=label
            continue
        if pending:
            done,_=wait(pending,timeout=3,return_when=FIRST_COMPLETED)
            for future in done:future.result();pending.pop(future)
        else:time.sleep(3)
        if now-last_gpu_poll>45:
            print('STATUS',json.dumps({'preferred':state['preferred_counts'],'successes':state['counts'],'active':list(state['active']),'gpu_free_mib':free,'remaining_jobs':len(queue)}),flush=True);last_gpu_poll=now
with lock:
    state['status']='complete' if all(v>=2 for v in state['preferred_counts'].values()) else 'candidates_exhausted';state['finished_unix']=time.time();save()
print('FINISHED',state['preferred_counts'],state['counts'],flush=True)
