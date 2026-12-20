import sys,os,ctypes,time,msvcrt,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'groups_20261220'
slot=int(sys.argv[1])
assert slot in (2,3)
lock=(out/f'helper{slot}.lock').open('a+b');lock.seek(0)
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def free():
    a=(ctypes.c_ulonglong*8)()
    a[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a))
    return a[2]//1048576
if slot==3:
    while len(list((out/'controls').glob('*.json')))<40:time.sleep(45)
    if free()<2800:print('SKIP RAM',free());sys.exit()
elif free()<2550:print('SKIP RAM',free());sys.exit()
assert hashlib.sha256((root/'groupstudy.py').read_bytes()).hexdigest()=='b3b1933b13301fbded1bd54b6bd55353b4417c3f181a8ef6d05d86ce26122bfe'
import groupstudy as g
stage=out/f'stage{slot}'
stage.mkdir(exist_ok=True)
g.here=stage
queue=[(a,s) for s in g.seeds for a in g.arms]
def pending(k):
    a,s=queue[k]
    return not (out/f'{a}_{s}'/'test_500000.json').exists()
print('HELPER',slot,g.torch.cuda.get_device_name(),free(),flush=True)
for k in range(26-slot,1,-2):
    a,s=queue[k];name=f'{a}_{s}'
    if not pending(k):continue
    if (out/name).exists():break
    gap=sum(pending(t) for t in range(k%2,k,2))
    if gap<2 or free()<1150:
        print('YIELD',name,gap,free(),flush=True);break
    print('TAKE',name,gap,free(),flush=True)
    for n in (50000,500000):
        g.run(a,s,n)
        f=stage/name/f'test_{n}.json'
        assert len(json.loads(f.read_text()))==(50 if n==50000 else 140)
    assert not (out/name).exists()
    os.rename(stage/name,out/name)
    print('PUBLISHED',name,free(),flush=True)
print('FINISHED',slot,flush=True)

