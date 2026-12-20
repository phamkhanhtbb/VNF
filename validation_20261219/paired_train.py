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
def run(arm,seed,phase):
    folder=here/f"{arm}_{seed}"
    folder.mkdir(exist_ok=True)
    def checkpoint(n):return folder/f"{n}.pth"
    dest=folder/f"test_{phase}.json"
    if dest.exists():return
    start=time.time()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    base.NFVEnv=original if arm=="full" else ZeroRelations
    envs=DummyVectorEnv([lambda i=i:env(seed+100*i) for i in range(8)])
    envs.seed([seed+i*100 for i in range(8)])
    ref=env(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=Net(71,21,hidden_sizes=[256,256,128],device=device).to(device)
    init_hash=hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in net.parameters())).hexdigest()
    (folder/'init.txt').write_text(init_hash)
    first=phase==50000
    start_n=0 if first else 50000
    lr=3e-4 if first else 1e-4
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    pol=DQNPolicy(model=net,optim=opt,discount_factor=.99,estimation_step=3,target_update_freq=500,
                  action_space=ref.action_space,clip_loss_grad=True,is_double=True).to(device)
    if not first:pol.load_state_dict(torch.load(checkpoint(50000),map_location=device,weights_only=True))
    if not checkpoint(phase).exists():
        buf=VectorReplayBuffer(total_size=50000 if first else 100000,buffer_num=8)
        collector=Collector(pol,envs,buf,exploration_noise=True)
        pol.set_eps(1. if first else .05)
        collector.collect(n_step=1000 if first else 2000,random=first)
        count=start_n
        print('START',arm,seed,phase,init_hash,flush=True)
        for it in range((phase-start_n)//500):
            frac=(count-start_n)/(phase-start_n)
            pol.set_eps(max(.05,1.-count*.95/35000) if first else .05-.04*frac)
            opt.param_groups[0]['lr']=lr*(.1+.45*(1+math.cos(math.pi*frac)))
            n=496 if it%2==0 else 504
            result=collector.collect(n_step=n)
            assert result['n/st']==n
            count+=n
            for _ in range(125):loss=pol.update(sample_size=256,buffer=buf)['loss']
            if not np.isfinite(loss):raise ArithmeticError(loss)
            if count%5000==0 or it==1:
                print('TRAIN',arm,seed,count,'seconds',round(time.time()-start,2),'loss',loss,flush=True)
            if count in (10000,50000,100000,200000,350000,500000):
                tmp=folder/'state.tmp'
                torch.save({k:v.cpu() for k,v in pol.state_dict().items()},tmp);tmp.replace(checkpoint(count))
        assert count==phase
        del collector,buf
    envs.close()
    pol.load_state_dict(torch.load(checkpoint(phase),map_location=device,weights_only=True))
    pol.eval();pol.set_eps(0.)
    with torch.inference_mode():
        data=[dict(load=i,**base.run_single_episode(i,policy=pol)) for i in range(32000,32050)]
    tmp=folder/'test.tmp';tmp.write_text(json.dumps(data));tmp.replace(dest)
    print('TEST',arm,seed,phase,base.summarize_records(data),flush=True)
if __name__=='__main__':
    arm=sys.argv[1];assert arm in ('full','zero')
    for phase in (50000,500000):
        for seed in (42,123,456,789,999):run(arm,seed,phase)
    print('DONE',arm)
