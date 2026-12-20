from windows_eval import base,here,change,torch,json
def evaluate():
    models={s:base.load_policy(base.FROZEN/f'ExpBv2_lr1.5_seed{s}_500k.pth') for s in [42,123,456,789,999]}
    original=(base.NFVEnv,base.StressNFVEnv)
    single=tuple(change(c,1) for c in original)
    c2=base.StandardDynamicThresholdController(num_vnfs=4,num_sfcs=3,q_high=.70,rho_high=.65,q_low=.40,rho_low=.30,cooldown_up=1,cooldown_down=4)
    with torch.inference_mode(),(here/'current.jsonl').open('x') as f:
        for k in range(31000,31020):
            for factor in [3,2,1]:
                base.NFVEnv,base.StressNFVEnv=original
                v=base.run_single_episode(k,heuristic=c2,traffic_scale=factor)
                f.write(json.dumps(dict(seed=-1,scale=factor,window=-1,load=k,**v))+'\n')
                base.NFVEnv,base.StressNFVEnv=single
                for s,m in models.items():
                    v=base.run_single_episode(k,policy=m,enable_safety_guard=True,traffic_scale=factor)
                    f.write(json.dumps(dict(seed=s,scale=factor,window=1,load=k,**v))+'\n')
                f.flush()
            print(k,flush=True)
    print('DONE')
if __name__=='__main__':evaluate()
