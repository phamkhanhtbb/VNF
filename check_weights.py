"""Check released weights against their manifests using only the standard library."""
import hashlib,json
from pathlib import Path
root = Path(__file__).resolve().parent
v = root/'validation_20261219'
g = v/'groups_20261220'
frozen = root/'frozen_experiment_bundle'
def read(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))
def check(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Hash mismatch: {path}')
for path,expected in [(v/'audit_files.json',20),(g/'verified.json',50)]:
    files={v/name.replace(chr(92),'/'):value for name,value in read(path)['sha256'].items() if name.endswith('.pth')}
    if len(files)!=expected:
        raise ValueError(path)
    for name,value in files.items():
        check(name,value)
    print(path.name,len(files),'OK')
for seed in (42,123,456,789,999):
    ck=frozen/f'ExpBv2_lr1.5_seed{seed}_500k.pth'
    check(ck,read(frozen/'manifest.json')[ck.name]['sha256'])
    ck=root/f'ExpBv2_lr1.5_seed{seed}_1m.pth'
    check(ck,read(root/'weights-1m.json')[ck.name])
print('Original and diagnostic weights: 5 + 5 OK')
