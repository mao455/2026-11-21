from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
record=json.loads((SOURCE/'validation/cross_generalization_20261204.json').read_text())
additions=[dict(kind='discarded_global_route_during_local_rgb_repair',detail='Local RGB correction computed a full raised RRT approach and discarded its global prefix. Final v10 rechecks the local bridge, original opening/stand-off and coupled close route through the same path and closure/lift gates. The intermediate zero-opening shortcut was removed after v8 lost near-view registration. Empty prefixes refuse; failed local bridges retain full-replan fallback.'),dict(kind='region_ranking_exceeds_group_allocation',detail='Preferred-static ranking allowed90 CPU seconds inside a9 second group budget on a five-digit hand. A recorded three-digit group spent90.01 seconds ranking and admitted no IK. Ranking now receives at most half of its group allocation, capped by the global deadline; no feasibility guard changed.')]
known={r['kind'] for r in record['findings']}
replacement={r['kind']:r for r in additions}
record['findings']=[replacement.get(r['kind'],r) for r in record['findings']]
record['findings'] += [r for r in additions if r['kind'] not in known]
record['cpu_tests']=dict(total=50,passed=49,skipped=1,skip_reason='optional native DAgger268985 asset absent',log=str(ROOT/'cpu_tests_v10.log'))
for name in ['fixed_v7_xhand_cylinder','fixed_v7_xhand_56856','fixed_v7_xhand_15836','fixed_v8_xhand_cylinder','fixed_v8_xhand_56856','fixed_v9_xhand_15836','fixed_v10_xhand_56856']:
 p=ROOT/name/'episode/result.json'
 if (ROOT/(name+'_superseded.json')).exists():
  record['full_closed_loop_results'][name]=json.loads((ROOT/(name+'_superseded.json')).read_text())
  continue
 if not p.exists():
  record['full_closed_loop_results'][name]=dict(status='waiting_or_running',scored_as_completed_trial=False)
  continue
 r=json.loads(p.read_text());ph=r.get('physics',{})
 record['full_closed_loop_results'][name]=dict(success=r['success'],controller_completed=r['controller_completed'],error=r['error'],elapsed_s=r['elapsed_s'],controller_sha256=r.get('controller_sha256'),physics={k:ph.get(k) for k in ['steps','geometry_passed','hold_physics_passed','hold_min_lift_m','commanded_lift_m','hold_min_table_clearance_m','continuous_physics_evidence']},evidence=str(p))
record['full_closed_loop_results']['fixed_v4_xhand_cylinder']['limitation']='600 CPU second worker budget exhausted; no grasp executed. Matched original cylinder later succeeded, as did frozen v7 after repairs.'
record['full_closed_loop_results']['fixed_v7_xhand_56856']['limitation']='600 CPU second worker budget exhausted during repeated local RGB repair; no grasp executed. This exposed the discarded-global-route defect.'
record['full_closed_loop_results']['fixed_v7_xhand_15836']['limitation']='Completed with no admitted grasp candidate. Forty-two direct and additional expanded candidates failed original endpoint gates; completion is not grasp success.'
record['local_rgb_repair_replay']=[{k:r[k] for k in ['checkpoint','rgb_step','actual_step','passed','cpu_s','previous_cpu_s','scope']} for r in json.loads((ROOT/'replay_local_rgb_repair_v10.json').read_text())]
probe=json.loads((ROOT/'probe_15836_seeds.json').read_text())
record['native_15836_seed_diagnostic']=dict(candidates=len(probe),endpoint_passes=sum(r['passed'] for r in probe),cpu_s=sum(r['cpu_s'] for r in probe),scope='Public RGB envelope only. Whole-hand FK seeds and extra sampled heights did not pass original gates; no seed-bank change promoted.',evidence=str(ROOT/'probe_15836_seeds.json'))
record['full_closed_loop_status']='Matched original and fixed v7 cylinder succeeded. Native v7 56856 and15836 failed. v8/v9 intermediate and v10 final results are listed individually below; pending entries are not successes.'
record['region_budget_replay']={'cpu_s': 63.5040138, 'accepted': 0, 'rejected': 3, 'events': [{'stage': 'cross_region_reachability', 'group': ['left_hand_thumb_joint1', 'left_hand_index_spread_joint'], 'cpu_s': 4.3971045250000005, 'accepted': None}, {'stage': 'cross_region_search', 'group': ['left_hand_thumb_joint1', 'left_hand_index_spread_joint'], 'cpu_s': 21.452277725, 'accepted': 0}, {'stage': 'cross_region_reachability', 'group': ['left_hand_thumb_joint1', 'left_hand_index_spread_joint', 'left_hand_middle_joint1'], 'cpu_s': 4.324749473000001, 'accepted': None}, {'stage': 'cross_region_search', 'group': ['left_hand_thumb_joint1', 'left_hand_index_spread_joint', 'left_hand_middle_joint1'], 'cpu_s': 20.683661827, 'accepted': 0}, {'stage': 'cross_region_reachability', 'group': ['left_hand_thumb_joint1', 'left_hand_middle_joint1'], 'cpu_s': 4.497868212999997, 'accepted': None}, {'stage': 'cross_region_search', 'group': ['left_hand_thumb_joint1', 'left_hand_middle_joint1'], 'cpu_s': 21.35207044199999, 'accepted': 0}], 'scope': 'Public RGB replay. Former90s ranking now4.3s and an IK solve is admitted. Per-solve costs can still exceed the nominal9s group slice; this is not a hard real-time bound.'}
record['native_generalization_recovered']=False
record['review_status']='Confirmed logic repairs and CPU regression coverage. Native generalization has not been demonstrated; recorded command executions are separate from full perception/planning evaluation.'
record['reproduction']['tests']='python -m unittest test_region_search_budget test_local_rgb_repair test_approach_preflight test_object_geometry test_nonconvex_object_audit test_closure_idle_collision test_strategy_support test_rgb_registration'
record['reproduction']['latest_policy_snapshot']=str(ROOT/'fixed_v10')
record['current_snapshot']=str(ROOT/'fixed_v10')
record['final_guard_validation']='Nested-solid and precontact separation regressions pass. Frozen v7 cylinder completes the original physical lift and final2s protocol; later full trial outcomes are recorded individually.'
record['snapshot_scope']={'v8':'local RGB repair, tested on56856 and cylinder','v9':'v8 plus ranking-budget repair, tested on15836; other v8 physics results retain their v8 hash','v10':'local repair preserves the previous opening, stand-off and coupled close route; tested on56856'}
record['full_closed_loop_status']='Final native trials completed: v10 56856 failed after near RGB shape update invalidated the approach and the planning CPU reserve was reached; v9 15836 failed with no admitted grasp candidate. Both have complete geometry scoring. Matched original and fixed v7 cylinder succeeded. Intermediate v8 cylinder was superseded before completion and is not scored.'
record['full_closed_loop_results']['fixed_v9_xhand_15836']['diagnostic']=json.loads((ROOT/'fixed_v9_xhand_15836/episode/failure_summary.json').read_text())
record['full_closed_loop_results']['fixed_v10_xhand_56856']['diagnostic']=dict(reason='near_rgb_no_full_approach_from_actual, then planning_cpu_reserve',near_rgb_extent_change_m=.0035286616638459823,local_repair_cpu_s=[50.838789872999996,21.09040111799993],executed_grasps=0,scope='Fresh near RGB is valid; the revised full-hand approach cannot be certified within the original budget. No contact/velocity/collision threshold relaxed.')
record['full_closed_loop_results']['fixed_v8_xhand_56856']['limitation']='Intermediate direct local shortcut passed geometry but reached near observation after the static-fusion buffer closed; near RGB became invalid. Final v10 preserves the previous stand-off and coupled descent.'
record['final_native_results']=dict(abc_56856_native=dict(snapshot='v10',success=False,geometry_passed=True,executed_grasps=0),abc_15836_native=dict(snapshot='v9',success=False,geometry_passed=True,executed_grasps=0,version_scope='v10 differs only in local RGB repair, which the v9 15836 trial never reached; no separate v10 15836 run claimed'))
record['code_commit']='b3b44ad6e24'
record['native_generalization_recovered']=False
record['review_status']='Audit and confirmed logic repairs complete. The user-reported native grasp failures remain unresolved; do not describe this patch as a recovered cross-embodiment success rate.'
for target in [SOURCE/'validation/cross_generalization_20261204.json',ROOT/'audit_findings.json']:
 target.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
manifest=json.loads((SOURCE/'RELEASE_MANIFEST.json').read_text())
for name in manifest['files']:manifest['files'][name]=hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
(SOURCE/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print('validation and release hashes updated')
