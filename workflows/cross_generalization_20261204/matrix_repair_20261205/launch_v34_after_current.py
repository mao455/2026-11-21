"""Wait for our existing episodes; then validate with one matrix worker."""
import os,sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
while True:
 active=[]
 for f in ROOT.glob('v33_*_process.json'):
  label=f.name.removesuffix('_process.json')
  if (ROOT/(label+'_receipt.json')).exists():continue
  r=json.loads(f.read_text());proc=Path('/proc')/str(r['pid'])/'cmdline'
  if proc.exists() and str(ROOT/label).encode() in proc.read_bytes():active.append(label)
 if not active:break
 time.sleep(5)
os.environ['CROSS_MATRIX_WORKERS']='1'
os.environ['CROSS_MATRIX_DEFER_TO_RECORDING']='1'
cmd=[sys.executable,str(ROOT/'run_matrix.py'),'v34','wuji_15836','threefinger_cylinder','xhand_15836','wuji_cylinder','xhand_cylinder','threefinger_15836','threefinger_56856','xhand_56856','wuji_56856','xhand_box','wuji_box','threefinger_box']
(ROOT/'dispatcher_v34_process.json').write_text(json.dumps(dict(pid=os.getpid(),command=cmd,start_unix=time.time(),workers=1,global_simulator_cap=2),indent=2)+'\n')
os.execv(sys.executable,cmd)
