from pathlib import Path
import json,shutil,hashlib,ast
R=Path(__file__).resolve().parent
old=R/'bounded_source/FingerEyeLab';lab=R/'rerecord_source/FingerEyeLab';e=lab/'experiments/rax_dexbin_tinyobj'
lab.mkdir(parents=True,exist_ok=True);e.parent.mkdir(exist_ok=True)
for name in ['assets','scripts','source']:
 p=lab/name
 if not p.exists():p.symlink_to((old/name).resolve(),target_is_directory=True)
p=e.parent/'rax_tinyobj_round1'
if not p.exists():p.symlink_to((old/'experiments/rax_tinyobj_round1').resolve(),target_is_directory=True)
p=lab.parent/'fingereye_camera_cfg.py'
if not p.exists():p.symlink_to((old.parent/'fingereye_camera_cfg.py').resolve())
shutil.copytree(old/'experiments/rax_dexbin_tinyobj',e,ignore=shutil.ignore_patterns('__pycache__'))
controllers=R/'rerecord_controllers';controllers.mkdir(exist_ok=True)
provenance={}
for hand in ['wuji','threefinger']:
 ep=R/'runs'/f'{hand}_cylinder_smoke'/'episode'
 result=json.loads((ep/'result.json').read_text());assert result['success'] and result['physics']['geometry_passed']
 commands=[d for line in (ep/'agent_trace.jsonl').open() if (d:=json.loads(line))['op']=='step']
 close=next(i for i,d in enumerate(commands) if d['phase']=='s5_close')
 translates=[i for i in range(close) if commands[i]['phase']=='s5_translate' and (i==0 or commands[i-1]['phase']!='s5_translate')]
 cut=translates[-1];initial=commands[cut-1]['target_q']
 assert initial[2]>.3
 chosen=[{k:d[k] for k in ['target_q','steps','phase']} for d in commands[cut:]]
 info=dict(source_episode=str(ep),source_success=True,source_result_sha256=hashlib.sha256((ep/'result.json').read_bytes()).hexdigest(),source_commands_sha256=hashlib.sha256((ep/'agent_trace.jsonl').read_bytes()).hexdigest(),first_source_command=cut,initial_q=initial,physics_seconds=1+sum(c['steps'] for c in chosen)/120,method='fresh physical execution from a validated open pregrasp configuration using recorded actuator targets; no fresh perception/planning claim; no object or hand state writes after initialization')
 code='''"""Presentation re-recording by fresh dynamics and unchanged independent scoring.
Commands come from an evaluator-passed source trial. This is not a new planning result.
"""\n'''
 code+='S17_COLOR_MODE = "hs"\nS5_ATTEMPTS = 3\nS15_PRELOAD = False\nS11_CONFIG = {"fingers": "auto"}\n'
 code+='RECORD_INITIAL_Q = '+repr(initial)+'\nRECORD_PROVENANCE = '+repr(info)+'\nCOMMANDS = '+repr(chosen)+'\n'
 code+='''def main(ctx):
    import json
    ctx.note(json.dumps({"recording_execution": RECORD_PROVENANCE}))
    for _ in range(20):
        ctx.step(RECORD_INITIAL_Q, steps=6, phase="rerecord_initial_hold")
    for command in COMMANDS:
        ctx.step(command["target_q"], steps=command["steps"], phase=command["phase"])
'''
 path=controllers/f'{hand}_commands.py';path.write_text(code);ast.parse(code);provenance[hand]=info
source=(e/'run_stage17.py').read_text()
anchor="    hand['contact_mode']=a.fingers"
replacement='''    controller_for_setup=a.controller.resolve() if a.controller else HERE/'mainline/strategy.py'
    recording_literals={}
    for node in ast.parse(controller_for_setup.read_text()).body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ('RECORD_INITIAL_Q','RECORD_PROVENANCE'):
                    recording_literals[target.id]=ast.literal_eval(node.value)
    if set(recording_literals)!=set(('RECORD_INITIAL_Q','RECORD_PROVENANCE')):
        raise RuntimeError('Rerecording requires explicit initial pose and source provenance')
    initial=recording_literals['RECORD_INITIAL_Q']
    if len(initial)!=len(hand['joint_names']) or not all(lo<=q<=hi for q,(lo,hi) in zip(initial,hand['joint_limits'])):
        raise RuntimeError('Rerecording initial joint configuration violates limits')
    hand['initial_q']=initial
    (a.session/'rerecording_setup.json').write_text(json.dumps(recording_literals,indent=2)+'\\n')
    hand['contact_mode']=a.fingers'''
assert source.count(anchor)==1;source=source.replace(anchor,replacement).replace("entry='run_stage17.py'","entry='run_rerecord.py'")
(e/'run_rerecord.py').write_text(source)
code=(R/'bounded_trial.py').read_text().replace("ROOT/'bounded_source/FingerEyeLab/experiments/rax_dexbin_tinyobj'","ROOT/'rerecord_source/FingerEyeLab/experiments/rax_dexbin_tinyobj'")
code=code.replace("str(E/'run_stage17.py')","str(E/'run_rerecord.py')").replace("str(E/'mainline/strategy.py'),'--registry-manifest'","job['controller'],'--registry-manifest'")
code=code.replace("for path in [E/'mainline/strategy.py'","for path in [Path(job['controller']),E/'run_rerecord.py',E/'mainline/strategy.py'")
(R/'rerecord_trial.py').write_text(code)
(R/'rerecord_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
for h,d in provenance.items():print(h,'recording physics seconds',d['physics_seconds'],'source command',d['first_source_command'])
