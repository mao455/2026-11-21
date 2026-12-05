"""Record independent physical trials and retain only evaluator-passed videos."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,os,shutil,subprocess,sys,threading,time
ROOT=Path(__file__).resolve().parent
E=ROOT/'camera_source/FingerEyeLab/experiments/rax_dexbin_tinyobj'
EXPORT=Path('/home/CNS2025331827/docs/grasp_small_obj/FingerEyeLab/exports/cross_embodiment_success20_20261204')
HANDS={'wuji':Path('/home/CNS2025331827/docs/for_feixin/models/wuji_left/xarm7_wuji_left_description/wuji_left_w_fingereye_6dof_floating_joint.urdf'),'threefinger':Path('/home/CNS2025331827/docs/urdf_整手总装-1113-带相机-修正零位与限位.SLDASM/urdf/urdf_整手总装-1113-带相机-修正零位与限位.SLDASM.urdf')}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def run(job):
 session=Path(job['session']);name=session.name
 if session.exists():raise FileExistsError(session)
 command=[sys.executable,str(E/'run_rerecord.py'),'--session',str(session),'--robot-urdf',str(HANDS[job['hand']]),'--controller',job['controller'],'--registry-manifest',str(Path(job.get('manifest',ROOT/'convex_objects_v2.json'))),'--case-file',job['case_file'],'--evaluation-mode','inline','--mode','full','--fingers','auto','--max-attempts','3','--no-preload','--phase','explore','--profile','fast','--color-mode','hs','--light-multiplier','1.0']
 budget=[sys.executable,str(E/'round2_evidence/budget_run.py'),'--host-timeout-s','1800','--receipt',str(session/'budget_receipt.json'),'--cwd',str(E)]
 for path in [Path(job['controller']),E/'run_rerecord.py',E/'mainline/strategy.py',E/'evaluator.py',E/'cross_hand_runtime.py',E/'stage9_recording.py']:budget+=['--fingerprint-file',str(path)]
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 print(json.dumps(dict(event='start',job=name)),flush=True)
 started=time.time()
 with (ROOT/'runs'/f'{name}.log').open('x') as log:rc=subprocess.call(budget+['--']+command,cwd=E,env=env,stdout=log,stderr=subprocess.STDOUT)
 receipt=json.loads((session/'budget_receipt.json').read_text());result_path=session/'episode/result.json'
 result=json.loads(result_path.read_text()) if result_path.exists() else {}
 physics=result.get('physics',{})
 timing_path=session/'episode/video_timing.json';timing=json.loads(timing_path.read_text()) if timing_path.exists() else {}
 passed=(result.get('success') is True and result.get('evaluator_and_adapter_unchanged') is True and rc==0 and receipt.get('source_unchanged') is True and not receipt.get('leftover_descendants') and result.get('controller_completed') is True and not result.get('error') and physics.get('success') is True and physics.get('geometry_passed') is True and timing.get('error') is None and timing.get('frames',0)>60)
 report=dict(**job,argv=command,return_code=rc,wall_s=time.time()-started,success=passed,receipt_status=receipt.get('status'),physics=physics,result_sha256=sha(result_path) if result_path.exists() else None,recording=timing)
 if passed:
  import cv2
  video=session/'episode/external_30fps.mp4';cap=cv2.VideoCapture(str(video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));decoded=0; visible_pixels=[]
  while True:
   ok,frame=cap.read()
   if not ok:break
   decoded+=1
   b,g,red=cv2.split(frame); visible_pixels.append(int(((g>100)&(red>100)&(b.astype(float)<.6*__import__('numpy').minimum(g,red))).sum()))
  cap.release()
  report['visibility']=dict(method='yellow object pixel count in every decoded RGB frame',minimum_pixels=min(visible_pixels,default=0),final_hold_minimum_pixels=min(visible_pixels[-60:],default=0),frames=decoded,required_minimum_pixels=200,required_hold_minimum_pixels=400)
  if min(visible_pixels,default=0)<200 or min(visible_pixels[-60:],default=0)<400:
   report.update(success=False,video_error='object visibility below acceptance threshold')
  elif decoded!=n or n!=timing['frames'] or abs(fps-30)>1e-3 or (width,height)!=(960,720):
   report.update(success=False,video_error=dict(decoded=decoded,reported=n,expected=timing['frames'],fps=fps,resolution=[width,height]))
  else:
   EXPORT.mkdir(parents=True,exist_ok=True)
   target=EXPORT/f"{job['hand']}_{job['object_id']}_{job['label']}_{name.split('_')[-1]}.mp4"
   if target.exists():raise FileExistsError(target)
   shutil.copy2(video,target)
   report.update(export_video=str(target),video_sha256=sha(target),video_frames=n,video_duration_s=n/fps)
 atomic(session/'selection_result.json',report)
 print(json.dumps(dict(event='complete',job=name,success=report['success'],wall_s=report['wall_s'])),flush=True)
 return report

def main():
 p=argparse.ArgumentParser();p.add_argument('--max-objects',type=int,default=2);p.add_argument('--skip-objects',type=int,default=0);p.add_argument('--wait-smoke',action='store_true');p.add_argument('--install-recorder',action='store_true');a=p.parse_args()
 if a.wait_smoke:
  while True:
   states=[]
   for hand in HANDS:
    path=ROOT/'runs'/f'{hand}_cylinder_smoke/budget_receipt.json'
    states.append(json.loads(path.read_text()).get('status') if path.exists() else 'starting')
   if all(s not in ['running','starting'] for s in states):break
   time.sleep(5)
 if a.install_recorder:shutil.copy2(ROOT/'recorder_next.py',E/'stage9_recording.py')
 jobs=json.loads((ROOT/'convex_jobs_v2.json').read_text())[a.skip_objects*2:(a.skip_objects+a.max_objects)*2]
 rows=[];lock=threading.Lock();state_path=ROOT/f'convex_v2_queue_{a.skip_objects}_{a.max_objects}.json'
 atomic(state_path,dict(jobs=jobs,results=rows,status='running'))
 def worker(hand):
  for job in [j for j in jobs if j['hand']==hand]:
   result=run(job)
   with lock:
    rows.append(result);atomic(state_path,dict(jobs=jobs,results=rows,status='running'))
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for f in [pool.submit(worker,hand) for hand in HANDS]:f.result()
 atomic(state_path,dict(jobs=jobs,results=rows,status='complete'))
if __name__=='__main__':main()
