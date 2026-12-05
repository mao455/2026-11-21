from pathlib import Path
from collections import Counter
import json,hashlib,subprocess,sys
ROOT=Path(__file__).resolve().parent
E=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
SHA='61a36b4b56c9480d17c396b0f5cdc08f03c42a9b5395745e777599a27602d221'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
subprocess.run([sys.executable,str(ROOT/'analyze.py')],check=True,stdout=subprocess.DEVNULL)
d=read(ROOT/'analysis.json')
expected={h+'_'+o for h in ('wuji','threefinger') for o in ('15836','56856','cylinder')}
assert set(d['trials'])==expected,(expected-set(d['trials']))
assert sha(E/'strategy.py')==SHA
rows=[]
for label,trial in d['trials'].items():
 ep=Path(trial['episode']);r=trial['result'];physics=r['physics']
 assert sha(ep/'program/controller.py')==SHA
 assert r['controller_sha256']==SHA
 assert r['evaluator_and_adapter_unchanged']
 receipt=read(ROOT/(label+'_receipt.json'));process=read(ROOT/(label+'_process.json'))
 trial['reproduction_command']=process['command'];trial['receipt']=receipt
 steps=sum(1 for line in (ep/'steps.jsonl').open())
 trial['private_scored_states']=steps
 assert steps==r['requested_control_steps']==physics['steps'],(label,steps,r['requested_control_steps'],physics['steps'])
 end=[e['data']for e in trial['events']if e['event']=='s13_recovery' and e['data'].get('event')=='stopped']
 row=dict(hand=receipt['hand'],object=receipt['object'],success=r['success'],controller_completed=r['controller_completed'],error=r['error'],geometry_passed=physics['geometry_passed'],minimum_lift_mm=1000*physics['hold_min_lift_m'],hold_s=physics.get('hold_duration_s'),elapsed_s=r['elapsed_s'],last_stop=end[-1]if end else None,evidence=str(ep/'result.json'))
 row['status']='success' if r['success'] else ('incomplete' if not r['controller_completed'] or r['error'] else 'failed')
 lease=read(ep/'stage14_simulator_lease.json')
 row['simulator_wait_s']=lease['wait_s']
 row['elapsed_excluding_simulator_wait_s']=r['elapsed_s']-lease['wait_s']
 row['actual_closures']=max((e['data'].get('actual_grasps',0) for e in trial['events'] if e['event']=='s13_recovery'),default=0)
 row['last_commanded_phase']=trial['last_commanded_phase']
 rows.append(row)
d.update(summary=rows,tests=dict(discovered=57,passed=56,skipped=1,skip_reason='optional original asset absent',log=str(ROOT/'cpu_tests.log')),
 initial_v12_failure=dict(evidence=str(ROOT.parent/'other_hands_v12/wuji_15836/episode/result.json'),reason='KeyError in joint-region fallback: cache gained a task-family key, fallback still used old key; no grasp dispatched',cancelled_unscored_runs=['threefinger_15836','wuji_56856']),
 patch=dict(base_commit='c86c13d924808f3f21d2b9c38d318447f635794e',change='Use the explicit surface-family cache key in the existing joint-region fallback. No hand or object ID branching, tuning, seed injection, or gate changes.',regression='test_precontact_opposition.ApproachIntentTests.test_rejected_direct_candidates_reach_surface_region_fallback fails with the exact KeyError before the fix and passes after.'),
 xhand_scope=read(ROOT/'xhand_scope.json'),limitations=['One fixed scene per object and hand, not an estimated success rate.','Historical videos are command executions, not evidence for this autonomous policy.','XHand physical successes retain their v12 version; v13 changes only a fallback branch absent from those traces.'])
(E/'validation/other_hands_20261204.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
lines=['其他两只手：共享策略 v13 固定场景验证','',d['scope'],'策略 SHA256: '+SHA,'']
for r in rows:
 lines.append(f"{r['hand']} / {r['object']}: status={r['status']}, success={r['success']}, geometry={r['geometry_passed']}, lift_min={r['minimum_lift_mm']:.4f} mm, elapsed={r['elapsed_s']:.2f} s, error={r['error']}")
 lines.append('  result: '+r['evidence'])
 if r['last_stop']:lines.append('  stop: '+r['last_stop'].get('reason','unknown'))
lines.extend(['','v12 在 Wuji15836 后备搜索发生缓存键 KeyError；v13 仅补齐 surface 类型键，测试已覆盖直接候选全部拒绝后的真实后备调用。其余未完成的 v12 运行主动取消，不计抓取失败或成功。','57 项 CPU 回归：56 通过、1 跳过。所有六例使用相同 v13 策略；每一物理步评分数量与命令步数一致。','XHand 15836、56856、圆柱成功结果来自 v12；其轨迹均未进入本次修复的后备分支，不冒充另跑过 v13。','每格仅一个固定初态；不据此声称整体成功率。历史成功录像不是本次自主规划成绩。','超时行标记 incomplete；其中的低抬升值不是已经完成试抬的证据。宿主 2400 秒墙钟预算包括等待仿真名额，另列等待时间及扣除等待后的耗时。'])
(E/'validation/other_hands_20261204.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps(rows,ensure_ascii=False,indent=2))
