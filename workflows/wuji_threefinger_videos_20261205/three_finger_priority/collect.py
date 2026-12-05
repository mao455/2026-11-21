from pathlib import Path
import os, sys, json, time, subprocess, shutil, hashlib, threading, traceback
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source_v33_recording'
sys.path.insert(0,str(SRC))
from resources import admission_slot
import cv2
HANDS={'wuji':str(SRC/'robots/wuji/hand.urdf'),'threefinger':json.loads((ROOT.parents[1]/'cross_generalization_20261204/other_hands_v13/sources.json').read_text())['hands']['threefinger']['path']}
ORDER=['abc_15836','abc_56856','abc_124373','abc_128816','abc_253893','abc_712698','abc_480016','abc_300071','abc_917706','abc_899222','abc_960932','abc_161250','abc_300857','abc_384833','abc_654832','abc_237551','abc_252028','abc_151730','abc_302686']
lock=threading.Lock()
state={'status':'running','target_per_hand':2,'source':str(SRC),'priority_objects':ORDER[:2],'excluded':['box','cylinder'],'counts':{'wuji':0,'threefinger':0},'preferred_counts':{'wuji':0,'threefinger':0},'contact_preference':'three fingers jointly holding the object','active':{},'attempts':[],'started_unix':time.time()}
def save():
    temp=ROOT/'state.tmp.json';temp.write_text(json.dumps(state,indent=2));temp.replace(ROOT/'state.json')
def worker(hand):
    for obj in ORDER:
        with lock:
            if state['preferred_counts'][hand]>=2:break
            label=f'{hand}_{obj}'
            state['active'][hand]={'object':obj,'status':'waiting_for_slot'};save()
        session=ROOT/'runs'/label
        row={'hand':hand,'object_id':obj,'session':str(session)}
        try:
            with admission_slot(ROOT/'admission'/label):
                cmd=[sys.executable,str(SRC/'run_grasp.py'),'--robot-urdf',HANDS[hand],'--objects',str(ROOT/'objects.json'),'--case-file',str(ROOT/'cases'/f'{obj}.json'),'--output',str(session)]
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
                started=time.time()
                with (ROOT/f'{label}.log').open('w') as log:
                    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                    with lock:
                        state['active'][hand]={'object':obj,'status':'recording','pid':proc.pid,'started_unix':started};save()
                    print('START',label,proc.pid,flush=True)
                    row['return_code']=proc.wait()
                row['elapsed_s']=time.time()-started
            ep=session/'episode'
            result=json.loads((ep/'result.json').read_text()) if (ep/'result.json').exists() else {}
            row.update(success=bool(result.get('success')),error=result.get('error'),physics=result.get('physics',{}))
            if row['success']:
                from verify_contacts import verify
                row['finger_contact_verification']=verify(ep)
                row['three_finger_verified']=row['finger_contact_verification']['three_finger_verified']
                timing=json.loads((ep/'video_timing.json').read_text())
                video=ep/'external_30fps.mp4';cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));decoded=0
                size=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
                while True:
                    ok,frame=cap.read()
                    if not ok:break
                    decoded+=1
                cap.release()
                row['video_check']={'fps':fps,'decoded_frames':decoded,'reported_frames':expected,'recorded_frames':timing['frames'],'resolution':size}
                if decoded!=expected or decoded!=timing['frames'] or abs(fps-30)>0.01 or size!=[960,720] or timing.get('error'):
                    row.update(success=False,error='Video integrity verification failed')
                else:
                    target=ROOT/('videos' if row['three_finger_verified'] else 'fallback_videos')/f'{label}_45deg.mp4';shutil.copy2(video,target)
                    row.update(video=str(target),video_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),duration_s=decoded/fps)
        except Exception:
            row.update(success=False,error=traceback.format_exc())
        with lock:
            state['attempts'].append(row)
            if row['success']:
                state['counts'][hand]+=1
                if row.get('three_finger_verified'):state['preferred_counts'][hand]+=1
            state['active'].pop(hand,None);save()
        print('DONE',label,'success',row['success'],'reason',row.get('physics',{}).get('failure',row.get('error')),flush=True)
    with lock:
        state['active'].pop(hand,None);save()
(ROOT/'runs').mkdir(exist_ok=True)
save()
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,HANDS))
with lock:
    state['status']='complete' if all(v>=2 for v in state['counts'].values()) else 'candidates_exhausted'
    state['finished_unix']=time.time();save()
print('FINISHED',state['counts'],flush=True)
