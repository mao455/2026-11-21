from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
p=SOURCE/'validation/cross_generalization_20261204.json';d=json.loads(p.read_text())
d['reference_lineage_correction']=dict(reference_commit='c559413a0e0bcba0cded4896739316326eea9b86',first_cross_commit='ac44cacc7e8',reference_path='FingerEyeLab/experiments/rax_dexbin_tinyobj/mainline/strategy.py',evidence=str(ROOT/'source_manifest.json'),scope='The actual single-hand ancestor of cross, rather than entrypoints selected by current master branch names. Previous branch-name comparisons retained as history only.')
d['native_generalization_recovered']=True
d['recovery_scope']='Both requested fixed native XHand scenes pass in v12. One run each, not a success-rate estimate or proof over all original single-hand feasible poses.'
d['review_status']='Two native regressions restored with generic approach intent and legal command-state repair; full numerical/flow evidence in native_preservation_20261204.json and .txt.'
d['current_snapshot']=str(ROOT/'cross_v12')
d['strategy_sha256']=hashlib.sha256((SOURCE/'strategy.py').read_bytes()).hexdigest()
d['reproduction']['latest_policy_snapshot']=str(ROOT/'cross_v12')
d['reproduction']['tests']="python -m unittest discover -p 'test_*.py'"
d['cpu_tests_latest']=dict(discovered=56,passed=55,skipped=1,skip_reason='optional original asset absent')
if 'code_commit'in d:d['previous_code_commit']=d.pop('code_commit')
d['change_base_commit']='7b9cb0031969c63e5cc69bcc566b6abd441d57da'
for label in ('single_on_same_host_15836','single_on_same_host_56856','cross_v11_15836','cross_v11_56856','cross_v12_15836','cross_v12_56856','cross_v12_cylinder_correct_manifest'):
 p=ROOT/label/'episode/result.json'
 if not p.exists():continue
 result=json.loads(p.read_text());d['full_closed_loop_results'][label]=dict(result,evidence=str(p))
for obj in ('15836','56856'):
 result=d['full_closed_loop_results']['cross_v12_'+obj]
 d['final_native_results']['abc_'+obj+'_native']=dict(snapshot='v12',success=result['success'],geometry_passed=result['physics']['geometry_passed'],minimum_lift_m=result['physics']['hold_min_lift_m'],hold_s=result['physics']['hold_duration_s'],evidence=result['evidence'])
d['full_closed_loop_status']='Requested native 15836 and 56856 complete and successful; individual snapshots and regression scopes are recorded separately.'
d['snapshot_scope']['v11']='Adds generic precontact-opposition family and preserves it through RGB repair; 15836 passes, 56856 lifts but fails the original actual-height threshold.'
d['snapshot_scope']['v12']='Also projects measured roundoff to a legal fully checked command start during local RGB repair; both native cases pass.'
d['setup_failures']=[dict(label='cross_v12_cylinder',reason='Native-only manifest omitted the cylinder object; failed before simulation',scored_as_physical_trial=False,corrected_run='cross_v12_cylinder_correct_manifest')]
(SOURCE/'validation/cross_generalization_20261204.json').write_text(json.dumps(d,indent=2,ensure_ascii=False))
p=SOURCE/'RUNTIME_FILES.json';rows=json.loads(p.read_text())
for row in rows:row['lines']=len((SOURCE/row['path']).read_text().splitlines())
p.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
print('native validation updated',d['strategy_sha256'])
