"""Finish the current v34 simulation before resuming the same policy."""
import os,sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
while True:
    active=[]
    for f in ROOT.glob('v34_*_process.json'):
        label=f.name.removesuffix('_process.json')
        if (ROOT/(label+'_receipt.json')).exists():continue
        row=json.loads(f.read_text());p=Path('/proc')/str(row['pid'])/'cmdline'
        try:command=p.read_bytes()
        except FileNotFoundError:continue
        if str(ROOT/label).encode() in command:active.append(label)
    if not active:break
    time.sleep(3)
os.environ.update(CROSS_MATRIX_WORKERS='1',CROSS_MATRIX_RESOURCE_AWARE='1',
    FINGEREYE_RESOURCE_SLOTS='5',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
labels=['threefinger_cylinder','xhand_15836','wuji_cylinder','xhand_cylinder',
    'threefinger_15836','threefinger_56856','xhand_56856','wuji_56856','xhand_box','wuji_box','threefinger_box']
cmd=[sys.executable,str(ROOT/'run_matrix.py'),'v34speed',*labels]
(ROOT/'dispatcher_v34speed_process.json').write_text(json.dumps(dict(pid=os.getpid(),
    command=cmd,start_unix=time.time(),workers=1,maximum_total_backends=5,
    free_memory_reserve_mib=6144,recording_processes_unchanged=True),indent=2))
os.execv(sys.executable,cmd)
