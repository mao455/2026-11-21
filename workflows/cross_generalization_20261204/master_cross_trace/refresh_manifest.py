from pathlib import Path
import json,hashlib
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
p=SOURCE/'RELEASE_MANIFEST.json';d=json.loads(p.read_text())
new_files=['test_precontact_opposition.py','test_local_rgb_legal_start.py','trace_native_preservation.py','validation/native_preservation_20261204.json','validation/native_preservation_20261204.txt']
for name in sorted(set(d['files'])|set(new_files)):
 file=SOURCE/name
 if not file.is_file():raise RuntimeError('Missing manifest file: '+name)
 d['files'][name]=hashlib.sha256(file.read_bytes()).hexdigest()
d['runtime_files']=len(json.loads((SOURCE/'RUNTIME_FILES.json').read_text()))
d['local_fix_snapshot']='v12: generic precontact opposition plus checked legal command start for local RGB repair'
d['local_fix_base']='7b9cb0031969c63e5cc69bcc566b6abd441d57da'
d['validation_report']='validation/native_preservation_20261204.json'
p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
assert d['files']['strategy.py']=='cff380547c1fc2a78b377aaf3ddd5522d6ad2121a515d81d81b06cd8d2b8c402'
print('manifest verified',len(d['files']),'files')
