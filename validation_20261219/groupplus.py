import sys,os,ctypes,time,msvcrt,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'groups_20261220'
slot=int(sys.argv[1])
assert slot in (4,5)
lock=(out/f'helper{slot}.lock').open('a+b');lock.seek(0)
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def free():
    a=(ctypes.c_ulonglong*8)()
    a[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a))
    return a[2]//1048576
while free()<1750:
    print('WAIT RAM',free(),flush=True);time.sleep(90)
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
def other(k):
    a,s=queue[k]
    return any((folder/f'{a}_{s}').exists() for folder in [out,out/'stage2',out/'stage3'])
for k in [12+slot-4,10+slot-4,14+slot-4,8+slot-4,16+slot-4,18+slot-4]:
    a,s=queue[k];name=f'{a}_{s}'
    if not pending(k):continue
    if other(k):continue
    left=sum(pending(t) and not other(t) for t in range(k%2,k,2))
    right=sum(pending(t) and not other(t) for t in range(k+2,len(queue),2))
    gap=min(left,right)
    if gap<2:continue
    if free()<750:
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

