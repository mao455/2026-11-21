from pathlib import Path
import json,time,os,signal
ROOT=Path(__file__).resolve().parent
sent=set();last_status=0
while True:
    state=json.loads((ROOT/'state.json').read_text())
    for hand,a in state['active'].items():
        if a.get('status')!='recording':continue
        ep=ROOT/'runs'/f"{hand}_{a['object']}"/'episode'
        failure=ep/'first_failure.json';pid=a['pid']
        if failure.exists() and pid not in sent:
            try:
                cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                if str(ep.parent) not in cmdline:raise RuntimeError('Process identity mismatch')
                row=json.loads(failure.read_text())
                (ep/'recording_skip_reason.json').write_text(json.dumps({'reason':'Original evaluator reports irreversible geometry failure; user requested skipping failed attempts','step':row.get('step'),'pid':pid,'time_unix':time.time()},indent=2))
                os.kill(pid,signal.SIGINT);sent.add(pid)
                print('SKIP',hand,a['object'],'geometry failure at step',row.get('step'),flush=True)
            except ProcessLookupError:sent.add(pid)
    if time.time()-last_status>=45:
        statuses=[]
        for hand,a in state['active'].items():
            row=dict(hand=hand,**a)
            if a.get('status')=='recording':
                row['elapsed_s']=round(time.time()-a['started_unix'])
                p=ROOT/'runs'/f"{hand}_{a['object']}"/'episode/steps.jsonl'
                if p.exists():
                    with p.open('rb') as f:
                        f.seek(max(0,p.stat().st_size-100000));lines=f.read().splitlines()
                    for line in reversed(lines):
                        try:
                            rec=json.loads(line);row.update(step=rec['step'],phase=rec['phase']);break
                        except Exception:pass
            statuses.append(row)
        print(json.dumps({'status':state['status'],'counts':state['counts'],'active':statuses,'completed_attempts':len(state['attempts'])}),flush=True)
        last_status=time.time()
    if state['status']!='running':break
    time.sleep(2)
