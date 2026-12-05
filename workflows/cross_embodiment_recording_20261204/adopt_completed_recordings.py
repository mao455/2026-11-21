from pathlib import Path
import json,hashlib,shutil
import cv2
import bounded_trial as t
R=t.ROOT
for hand in ['wuji','threefinger']:
 p=R/'runs'/f'bounded_{hand}_cylinder_b00'
 if (p/'selection_result.json').exists():continue
 result=json.loads((p/'episode/result.json').read_text());receipt=json.loads((p/'budget_receipt.json').read_text());timing=json.loads((p/'episode/video_timing.json').read_text())
 assert result['success'] and result['controller_completed'] and result['evaluator_and_adapter_unchanged'] and result['physics']['geometry_passed']
 assert receipt['status']=='completed' and receipt['source_unchanged'] and receipt['return_code']==0 and not receipt['leftover_descendants']
 v=p/'episode/external_30fps.mp4';cap=cv2.VideoCapture(str(v));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);size=(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)));decoded=0
 while True:
  ok,frame=cap.read()
  if not ok:break
  decoded+=1
 cap.release();assert size==(960,720) and abs(fps-30)<1e-6 and decoded==count==timing['frames'] and not timing['error']
 cfg=json.loads((p/'stage9_configuration.json').read_text());identity=cfg['case']['object_id'];out=t.EXPORT/f'{hand}_{identity}_slender_cylinder_b00.mp4'
 if not out.exists():shutil.copy2(v,out)
 row=dict(hand=hand,object_id=identity,label='slender_cylinder',session=str(p),success=True,return_code=0,receipt_status='completed',physics=result['physics'],recording=timing,export_video=str(out),video_sha256=t.sha(out),video_frames=count,video_duration_s=count/fps,wall_s=receipt['actual_host_elapsed_s'],recording_method='fresh closed-loop perception, planning and execution')
 t.atomic(p/'selection_result.json',row);print('adopted',hand,count,'frames')
