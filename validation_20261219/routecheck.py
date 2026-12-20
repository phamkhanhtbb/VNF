from pathlib import Path
import os,sys,time,ctypes,msvcrt,json,hashlib
root=Path(__file__).resolve().parent
out=root/'groups_20261220'
dest=out/'routes'
dest.mkdir(exist_ok=True)
lock=(out/'routes.lock').open('a+b');lock.seek(0)
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def free():
 a=(ctypes.c_ulonglong*8)();a[0]=64
 assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a))
 return a[2]//1048576
def jobs():
 for s in [42,123,456,789,999]:
  for arm in ['full','zero']:
   p=out/f'{arm}_{s}'
   if (p/'test_500000.json').exists() and not (dest/f'{arm}_{s}.json').exists():yield arm,s,p
if __name__=='__main__':
 while len(list(dest.glob('*_*.json')))<10:
  if next(jobs(),None) is not None and free()>=1900 and len(list((out/'controls').glob('*.json')))==40:break
  time.sleep(90)
 else:sys.exit()
from groupstudy import base,select,torch,np
def one(p,arm,w,case,mode):
 e=base.StressNFVEnv(seed=w,domain_randomization=True,enable_latency_reward=True,enable_safety_guard_scaledown=True,lambda_l=2.,lambda_r=1.5)
 if case=='swap':e.sfc_chains=[[0,1,2],[0,3],[0,2]]
 if case=='extend':e.sfc_chains=[[0,1,2],[0,2],[0,2,3]]
 e.R.fill(0)
 for c,chain in enumerate(e.sfc_chains):e.R[chain,c]=1
 e.stress_multiplier=1.
 o,_=e.reset(seed=w)
 ctrl=base.StandardDynamicThresholdController(num_vnfs=4,num_sfcs=3,q_high=.70,rho_high=.65,q_low=.40,rho_low=.30,cooldown_up=1,cooldown_down=4)
 ctrl.reset()
 active=False;hi=lo=starts=steps=0
 ev=[];lat=[];cost=loss=flap=rc=0.;traffic=hashlib.sha256()
 for t in range(1,101):
  rho=float(np.max(e.vnf_traffic/(e.vnf_replicas*e.vnf_cpu*e.proc_unit_rate)))
  hi=hi+1 if rho>=.75 else 0
  lo=lo+1 if rho<.55 else 0
  if mode=='mix':
   if not active and hi>=2:active=True;starts+=1
   if active and lo>=5:active=False
  if active or mode=='c2':
   steps+=1
   state=e.np_random.bit_generator.state
   a=ctrl.select_action(e,current_step=t-1)
   e.np_random.bit_generator.state=state
  else:
   a=int(p(base.Batch(obs=base.Batch(obs=o['obs'][None,:],mask=o['mask'][None,:]),info={})).act[0])
  e.stress_multiplier=3. if case=='pulse' and 31<=t<=65 else 1.
  o,_,done,trunc,i=e.step(a)
  assert i['is_masked']==0
  traffic.update(e.sfc_traffic.tobytes())
  ev.append(int(i['sla_violations']));lat.append(i['sfc_e2e_latency'].copy())
  cost+=float(i['resource_cost']);loss=max(loss,float(i['p_loss_max']))
  flap+=float(i['c_flapping']);rc+=float(i['c_action'])
 assert done or trunc
 recovery=next((j for j in range(31) if sum(ev[65+j:70+j])==0),-1)
 return dict(load=w,case=case,mode=mode,traffic=traffic.hexdigest(),p95=float(np.percentile(lat,95)),p99s3=float(np.percentile(np.array(lat)[:,2],99)),cost=cost,loss=loss,flap=flap,reconfig=rc,events=sum(ev),bad=int(sum(ev)>0),after=sum(ev[65:]),recover=recovery,starts=starts,c2steps=steps)
if __name__=='__main__':
 with torch.inference_mode():
  while len(list(dest.glob('*_*.json')))<10:
   task=next(jobs(),None)
   if task is None or free()<650:time.sleep(60);continue
   arm,s,p=task;select(arm)
   policy=base.load_policy(p/'500000.pth',device='cpu')
   for mode in (['c2','rl','mix'] if arm=='full' else ['rl']):
    f=dest/('c2.json' if mode=='c2' else f'{arm}_{s}.{mode}')
    if f.exists():continue
    rows=[one(policy,arm,w,c,mode) for c in ['normal','pulse','swap','extend'] for w in range(36000,36020)]
    temp=dest/'tmp';temp.write_text(json.dumps(rows,allow_nan=False));temp.replace(f)
   z=[r for k in (['rl','mix'] if arm=='full' else ['rl']) for r in json.loads((dest/f'{arm}_{s}.{k}').read_text())]
   temp=dest/'tmp';temp.write_text(json.dumps(z,allow_nan=False));temp.replace(dest/f'{arm}_{s}.json')
   print('DONE',arm,s,len(z),flush=True)
 print('ROUTES COMPLETE')

