from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parent
VERSION=sys.argv[1] if len(sys.argv)>1 else "v27"
core_objects=['cylinder','box','56856','15836']
extra_objects=['128816','124373'] if VERSION in ('v22','v23','v24','v25','v26','v27') else []
expected=[(h,o)for h in ['xhand','wuji','threefinger']for o in core_objects+extra_objects]
rows=[]
for hand,obj in expected:
 label=VERSION+'_'+hand+'_'+obj;out=ROOT/label;ep=out/'episode';result_path=ep/'result.json'
 row=dict(hand=hand,object=obj,label=label,status='queued',success=None,required=obj in core_objects)
 if (ROOT/('stop_'+VERSION)).exists():row['status']='not_run_superseded'
 if out.exists():row['status']='running'
 if result_path.exists():
  result=json.loads(result_path.read_text());physics=result.get('physics')or{}
  row.update(status='completed',success=result.get('success',False),controller_completed=result.get('controller_completed'),error=result.get('error'))
  row.update({k:physics.get(k)for k in ['geometry_passed','hold_min_lift_m','commanded_lift_m','failure','steps']})
 interruption=ROOT/(label+'_interrupted.json')
 if interruption.exists():
  row.update(status='interrupted',success=None,interruption=json.loads(interruption.read_text()))
 mismatches=[];checked=[]
 if (ep/'program').exists():
  for p in (ep/'program').glob('*.py'):
   name='strategy.py'if p.name=='controller.py'else p.name;source=ROOT/('source_'+VERSION)/name
   if not source.exists():mismatches.append(name+' missing frozen source');continue
   checked.append(name)
   if hashlib.sha256(p.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():mismatches.append(name)
  row.update(runtime_modules_checked=checked,runtime_source_matches=not mismatches,runtime_source_mismatches=mismatches)
 receipt=ROOT/(label+'_receipt.json')
 if receipt.exists():row['receipt']=json.loads(receipt.read_text())
 rows.append(row)
required=[r for r in rows if r['required']]
report=dict(version=VERSION,expected=len(rows),required_cases=12,required_successful=sum(r['success'] is True for r in required),completed=sum(r['status']=='completed'for r in rows),successful=sum(r['success']is True for r in rows),all_targets_successful=all(r['success']is True for r in required),cases=rows)
(ROOT/('matrix_'+VERSION+'.json')).write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items()if k!='cases'}))
for row in rows:
 if row['status'] not in ('queued','not_run_superseded'):print(row['label'],row['status'],row['success'],'runtime_source_matches',row.get('runtime_source_matches'))
