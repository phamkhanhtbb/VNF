from pathlib import Path
import json,sys,hashlib,csv,gzip,time
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root.parent))
import run_confirmatory_proactive_and_loss as b
import numpy as np, torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
audit=json.loads((root/'audit_files.json').read_text())
groups={'share':(51,55),'flow':(55,67),'risk':(67,71)}
def trial(p,arm,s,w,mode,trace):
 e=b.NFVEnv(seed=w,domain_randomization=True,enable_latency_reward=True,enable_safety_guard_scaledown=True,lambda_l=2.,lambda_r=1.5)
 o,_=e.reset(seed=w)
 cap={'cap105':10.5,'cap10':10.,'cap11':11.}.get(mode,999)
 lat=[];res=rec=flap=events=bind=mig=rev=near=0
 counts=np.zeros(21,int); traffic=hashlib.sha256()
 for t in range(100):
  x=o['obs'].copy();m=o['mask'].copy()
  if arm=='zero':x[51:71]=0
  elif mode in groups:x[slice(*groups[mode])]=0
  if cap<999:
   used=sum(e.vnf_cpu*e.vnf_replicas)
   m[1:5]*=(used+0.5*e.vnf_replicas<=cap)
   m[9:13]*=(used+e.vnf_cpu<=cap)
   bind+=int(np.any(m!=o['mask']))
  if mode=='nomig':m[17:21]=0
  if mode=='noreverse' and 9<=e.prev_action<=16:m[e.prev_action+(4 if e.prev_action<=12 else -4)]=0
  a=int(p(b.Batch(obs=b.Batch(obs=x[None,:],mask=m[None,:]),info={})).act[0])
  o,_,done,trunc,i=e.step(a)
  traffic.update(e.sfc_traffic.tobytes())
  assert i['action_executed']==a and m[a] and i['allocated_cpu_cores']<=cap and i['resource_cost']<=cap*.25+1e-6
  counts[a]+=1
  res+=i['resource_cost'];rec+=i['c_action'];flap+=i['c_flapping'];events+=i['sla_violations']
  lat.append(i['sfc_e2e_latency'].copy())
  mig+=int(a>=17);rev+=int(i['c_flapping']==1);near+=int(i['allocated_cpu_cores']==cap)
  if trace is not None:trace.writerow([arm,s,w,t+1,a,i['c_flapping'],i['sla_violations'],*lat[-1],i['resource_cost'],*e.vnf_cpu,*e.vnf_replicas,*e.vnf_host,*e.sfc_traffic,*e.vnf_traffic])
 assert done or trunc
 return dict(arm=arm,seed=s,load=w,mode=mode,traffic=traffic.hexdigest(),overall_p95=np.percentile(lat,95),sfc3_p99=np.percentile(np.array(lat)[:,2],99),resource_cost=res,reconfig_cost=rec,flapping_cost=flap,sla_violation_events=int(events),violating_episode=int(events>0),bind=bind,at_cap=near,migrate=mig,reverse=rev,**{f'a{k}':int(v) for k,v in enumerate(counts)})
@torch.inference_mode()
def main(job):
 for mode in {'budget':['cap105','cap10','cap11'],'groups':['share','flow','risk'],'trace':['base','nomig','noreverse']}[job]:
  for s in ([456,999] if job=='trace' else [42,123,456,789,999]):
   for arm in (['full'] if job=='groups' else ['full','zero']):
    folder=root/f'{arm}_{s}';ck=folder/'500000.pth'
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==audit['sha256'][folder.name+chr(92)+ck.name]
    dest=here/f'{mode}_{arm}_{s}.csv'
    if dest.exists():continue
    p=b.load_policy(ck)
    tr=None
    if mode=='base':
     f=gzip.open(dest.with_suffix('.gz'),'wt',newline='');tr=csv.writer(f)
     tr.writerow('arm seed load step action flap events l1 l2 l3 cost cpu0 cpu1 cpu2 cpu3 rep0 rep1 rep2 rep3 h0 h1 h2 h3 t1 t2 t3 v0 v1 v2 v3'.split())
    rows=[trial(p,arm,s,w,mode,tr) for w in range(32000,32050)]
    if tr:f.close()
    with dest.with_suffix('.tmp').open('w',newline='') as out:
     c=csv.DictWriter(out,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
    dest.with_suffix('.tmp').replace(dest)
    print(dest.name,round(np.mean([r['overall_p95'] for r in rows]),4),flush=True)
 print('DONE',job)
if __name__=='__main__':main(sys.argv[1])

