"""Controlled feature ablation. Run one worker per arm; checkpoints never overwrite originals."""
from pathlib import Path
import sys,os,json,math,time,random,hashlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import run_confirmatory_proactive_and_loss as base
import numpy as np,torch
from tianshou.env import DummyVectorEnv
from tianshou.data import VectorReplayBuffer,Collector
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
original=base.NFVEnv
class ZeroRelations(original):
    def _get_obs(self):
        o=super()._get_obs()
        assert o["obs"].shape==(71,)
        o["obs"][51:71]=0.
        return o
def env(seed):
    e=base.NFVEnv(seed=seed,domain_randomization=True,enable_latency_reward=True,
                  enable_safety_guard_scaledown=True,lambda_l=2.,lambda_r=1.5)
    e.action_space.seed(seed)
    return e
def benchmark(device,arm):
    seed=42
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device=='cuda':
        assert torch.cuda.is_available()
        print('GPU',torch.cuda.get_device_name(0),flush=True)
    print('runtime',torch.__version__,device,arm,flush=True)
    def stamp():
        if device=='cuda':torch.cuda.synchronize()
        return time.perf_counter()
    base.NFVEnv=original if arm=='full' else ZeroRelations
    envs=DummyVectorEnv([lambda i=i:env(seed+100*i) for i in range(8)])
    envs.seed([seed+i*100 for i in range(8)])
    ref=env(seed)
    net=Net(71,21,hidden_sizes=[256,256,128],device=device).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    pol=DQNPolicy(model=net,optim=opt,discount_factor=.99,estimation_step=3,target_update_freq=500,
                  action_space=ref.action_space,clip_loss_grad=True,is_double=True).to(device)
    src=here/f'{arm}_42'/'50000.pth'
    sha=hashlib.sha256(src.read_bytes()).hexdigest()
    pol.load_state_dict(torch.load(src,map_location=device,weights_only=True))
    assert next(pol.model.parameters()).device.type==device
    buf=VectorReplayBuffer(total_size=100000,buffer_num=8)
    collector=Collector(pol,envs,buf,exploration_noise=True)
    pol.set_eps(.05)
    collector.collect(n_step=2000,random=False)
    count=0;records=[]
    for it in range(22):
        t=stamp()
        frac=count/450000
        pol.set_eps(.05-.04*frac)
        opt.param_groups[0]['lr']=1e-4*(.1+.45*(1+math.cos(math.pi*frac)))
        n=496 if it%2==0 else 504
        result=collector.collect(n_step=n)
        assert result['n/st']==n
        count+=n
        tc=stamp()
        for _ in range(125):loss=pol.update(sample_size=256,buffer=buf)['loss']
        tu=stamp()
        assert np.isfinite(loss)
        if it>=2:records.append([tc-t,tu-tc])
        if it%2: print('steps',count,'measured',round(np.sum(records),3),flush=True)
    envs.close()
    collect,update=np.sum(records,axis=0)
    res=dict(device=device,arm=arm,seed=seed,torch=torch.__version__,sha=sha,steps=10000,updates=2500,collect=collect,update=update,total=collect+update,rate=10000/(collect+update),blocks=np.array(records).reshape(5,4,2).sum(axis=(1,2)).tolist())
    print(json.dumps(res),flush=True)
    (here/(sys.argv[3]+'.json')).write_text(json.dumps(res))
if __name__=='__main__':benchmark(sys.argv[1],sys.argv[2])
