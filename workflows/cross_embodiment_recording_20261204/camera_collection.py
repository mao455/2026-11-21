"""Two-slot collection with physical success and visible-object video gates."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json,time,csv,fcntl,shutil,traceback
import cv2,numpy as np
import camera_trial as t
R=t.ROOT

def adopt(job):
    p=Path(job['session']);result=json.loads((p/'episode/result.json').read_text());receipt=json.loads((p/'budget_receipt.json').read_text());timing=json.loads((p/'episode/video_timing.json').read_text())
    assert result['success'] and result['controller_completed'] and result['evaluator_and_adapter_unchanged'] and not result.get('error')
    assert result['physics']['success'] and result['physics']['geometry_passed'] and receipt['source_unchanged'] and receipt['return_code']==0 and receipt['status']=='completed' and not receipt['leftover_descendants'] and not timing.get('error')
    video=p/'episode/external_30fps.mp4';cap=cv2.VideoCapture(str(video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);size=(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)));pixels=[]
    while True:
        ok,frame=cap.read()
        if not ok:break
        b,g,red=cv2.split(frame);pixels.append(int(((g>100)&(red>100)&(b.astype(float)<.6*np.minimum(g,red))).sum()))
    cap.release();assert len(pixels)==n==timing['frames'] and size==(960,720) and abs(fps-30)<1e-6
    assert min(pixels)>=200 and min(pixels[-60:])>=400
    target=Path(job.get('export_video',t.EXPORT/f"{job['hand']}_{job['object_id']}_{job['label']}_{p.name.split('_')[-1]}.mp4"))
    if not target.exists():shutil.copy2(video,target)
    report=dict(job,success=True,return_code=0,receipt_status='completed',physics=result['physics'],recording=timing,result_sha256=t.sha(p/'episode/result.json'),export_video=str(target),video_sha256=t.sha(target),video_frames=n,video_duration_s=n/fps,wall_s=receipt['actual_host_elapsed_s'],visibility=dict(method='yellow object pixels in every decoded RGB frame',minimum_pixels=min(pixels),final_hold_minimum_pixels=min(pixels[-60:]),frames=n,required_minimum_pixels=200,required_hold_minimum_pixels=400))
    t.atomic(p/'selection_result.json',report);return report

def main():
    lease=(R/'camera_collection.lock').open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=[];active={};started=time.time();indices=Counter();archived=False
    for name in ['rerecord_threefinger_cylinder_p00','bounded_threefinger_cylinder_b00']:
        rows.append(adopt(json.loads((R/'runs'/name/'selection_result.json').read_text())))
    handoff=json.loads((R/'camera_repair_handoff.json').read_text())['state']
    for j in handoff['active']:
        p=Path(j['session'])/'episode/result.json'
        if j['hand']=='threefinger' and p.exists() and json.loads(p.read_text()).get('success'):
            if not any(r['session']==j['session'] for r in rows):rows.append(adopt(j))
    pilots={'wuji':R/'camera_pilot_result.json','threefinger':R/'camera_threefinger_pilot_result.json'}
    completed_pilots=set()
    baseline={r['hand']:r for r in json.loads((R/'rerecord_pilot_results.json').read_text())}
    replacements=[]
    for i in [1,2]:
        b=baseline['wuji'];j={k:b[k] for k in ['hand','object_id','label','case_file','controller','recording_method','manifest'] if k in b};j['session']=str(R/'runs'/f'camera_wuji_cylinder_replace{i:02d}');replacements.append(j)
    def counts():return Counter(r['hand'] for r in rows if r.get('success'))
    def save(status):
        good=[r for r in rows if r.get('success')]
        state=dict(status=status,workers=2,started=started,updated=time.time(),counts=dict(counts()),active=list(active.values()),external_pilots_pending=sorted(set(pilots)-completed_pilots),results=rows)
        t.atomic(R/'camera_collection_state.json',state)
        t.atomic(t.EXPORT/'manifest.json',dict(status=status,target_per_hand=10,counts=dict(counts()),method='Fresh physical recordings, mostly re-executing validated actuator commands from an open pregrasp pose; not new closed-loop planning results. Unchanged physics and collision evaluation, plus an all-frame object-visibility gate.',camera_change='Wuji external camera moved to [0.24,0,0.09], target [0,0,0.05]; original three-finger camera retained after full-video visibility validation.',videos=[{k:r.get(k) for k in ['hand','object_id','label','case_file','session','export_video','video_sha256','video_frames','video_duration_s','recording_method','physics','visibility']} for r in good]))
        with (t.EXPORT/'manifest.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['hand','object_id','video','source_run','method','minimum_hold_lift_mm','minimum_object_pixels','sha256']);w.writeheader()
            for r in good:w.writerow(dict(hand=r['hand'],object_id=r['object_id'],video=Path(r['export_video']).name,source_run=r['session'],method=r.get('recording_method'),minimum_hold_lift_mm=r['physics']['hold_min_lift_m']*1000,minimum_object_pixels=r['visibility']['minimum_pixels'],sha256=r['video_sha256']))
    def pick(hand):
        if hand=='wuji' and replacements:return replacements.pop(0)
        choices=[r for r in rows if r.get('success') and r['hand']==hand and r.get('controller')]
        native=[r for r in choices if r['object_id'].startswith('video_')]
        if native:choices=native
        if not choices:return None
        base=choices[0];key=(hand,base['object_id'])
        while True:
            indices[key]+=1;i=indices[key];session=R/'runs'/f"camera_{hand}_{base['object_id']}_v{i:02d}"
            if not session.exists():break
        case=json.loads(Path(base['case_file']).read_text());offsets=[(.00015,0,.025),(-.00015,0,-.025),(0,.00015,.05),(0,-.00015,-.05),(.0001,.0001,.075),(-.0001,-.0001,-.075),(0,0,0)]
        dx,dy,yaw=offsets[(i-1)%7];case['dx']+=dx;case['dy']+=dy;case['yaw']+=yaw;case['noise_seed']=39000+i
        cp=R/'rerecord_cases'/f"camera_{hand}_{base['object_id']}_v{i:02d}.json";t.atomic(cp,case)
        j={k:base[k] for k in ['hand','object_id','label','controller','recording_method','manifest'] if k in base};j.update(case_file=str(cp),session=str(session));return j
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            for hand,path in pilots.items():
                if hand not in completed_pilots and path.exists():
                    row=json.loads(path.read_text());rows.append(row);completed_pilots.add(hand)
                    if hand=='wuji' and not row.get('success'):save('camera_pilot_failed');return
            if 'wuji' in completed_pilots and not archived:
                archive=R/'occluded_exports';archive.mkdir(exist_ok=True)
                review=json.loads((R/'old_camera_visibility_review.json').read_text())
                for v in review:
                    p=Path(v['video'])
                    if v['occluded'] and p.exists():shutil.move(str(p),str(archive/p.name))
                t.atomic(archive/'visibility_review.json',review);archived=True
            for hand in t.HANDS:
                if hand not in completed_pilots or counts()[hand]>=10 or any(j['hand']==hand for j in active.values()):continue
                if sum(r['hand']==hand for r in rows)>=40:continue
                job=pick(hand)
                if job is not None:active[pool.submit(t.run,job)]=job
            save('running')
            if not active and len(completed_pilots)==len(pilots):break
            if not active:time.sleep(10);continue
            done,_=wait(active,timeout=20,return_when=FIRST_COMPLETED)
            for future in done:
                job=active.pop(future)
                try:row=future.result()
                except Exception as exc:row=dict(job,success=False,exception=repr(exc),traceback=traceback.format_exc())
                rows.append(row);print(json.dumps(dict(event='progress',counts=dict(counts()),last=Path(job['session']).name,success=row.get('success'))),flush=True)
    save('complete' if all(counts()[h]==10 for h in t.HANDS) else 'needs_review')
if __name__=='__main__':main()
