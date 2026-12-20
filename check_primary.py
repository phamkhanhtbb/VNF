"""Re-evaluate the primary endpoint on CPU, with no changes to the training code."""
from pathlib import Path
import csv, math, statistics
import run_confirmatory_proactive_and_loss as b
b.torch.set_num_threads(1)
ctrl=b.StandardDynamicThresholdController(num_vnfs=4,num_sfcs=3,q_high=.70,rho_high=.65,q_low=.40,rho_low=.30,cooldown_up=1,cooldown_down=4)
ref={w:b.run_single_episode(w,heuristic=ctrl)["sfc3_p99"] for w in b.CONF_SEEDS}
rows=[]
means=[]
for seed in b.TRAINING_SEEDS:
    policy=b.load_policy(b.FROZEN/f"ExpBv2_lr1.5_seed{seed}_500k.pth")
    pairs=[(seed,w,b.run_single_episode(w,policy=policy)["sfc3_p99"],ref[w]) for w in b.CONF_SEEDS]
    rows.extend(pairs)
    means.append(statistics.mean(x-y for _,_,x,y in pairs))
    print(seed,means[-1],flush=True)
n=sum(x!=0 for x in means)
k=min(sum(x>0 for x in means),sum(x<0 for x in means))
print("RL - C2",statistics.mean(means),"sign p",min(1.,2*sum(math.comb(n,i) for i in range(k+1))/2**n))
with Path("primary_p99.csv").open("w",encoding="utf8",newline="") as f:
    w=csv.writer(f)
    w.writerow(["seed","load","rl_ms","c2_ms"])
    w.writerows(rows)
