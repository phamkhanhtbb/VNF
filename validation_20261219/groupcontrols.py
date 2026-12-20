from groupstudy import *
import msvcrt
lock=(here/'controls.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
out=here/'controls';out.mkdir(exist_ok=True)
audit=json.loads((root/'audit_files.json').read_text())
class Control:
    def _get_obs(self):
        o=super()._get_obs()
        if arm=='zero':o['obs'][51:71]=0
        a=int(self.prev_action)
        if mode in ('reverse','both') and 9<=a<=16:o['mask'][a+4 if a<=12 else a-4]=0
        if mode in ('floor','both') and self.vnf_cpu[3]<=1.5:o['mask'][8]=0
        self.current_mask=o['mask'].copy()
        return o
with torch.inference_mode():
 for mode in ('plain','both','reverse','floor'):
  for s in seeds:
   for arm in ('full','zero'):
    dest=out/f'{mode}_{arm}_{s}.json'
    if dest.exists():continue
    ck=root/f'{arm}_{s}'/'500000.pth'
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==audit['sha256'][ck.parent.name+chr(92)+ck.name]
    base.NFVEnv=type('OldEnv',(Control,original),{})
    base.StressNFVEnv=type('OldStress',(Control,stress),{})
    p=base.load_policy(ck,device='cuda')
    rows=[]
    for scale,loads in [(1,range(34000,34100)),(2,range(35000,35020)),(3,range(35000,35020))]:
     for w in loads:
      r=base.run_single_episode(w,policy=p,traffic_scale=float(scale))
      assert not r['masked_interventions']
      rows.append(dict(load=w,scale=scale,**r))
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(dest)
    print('DONE',dest.name,flush=True)
print('CONTROLS COMPLETE')

