"""Run a single 100-step workload with the original policy and C2."""
import argparse
from hashlib import sha256
import json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, choices=[42,123,456,789,999], default=42)
    ap.add_argument('--load', type=int, choices=range(30000,30100), metavar='30000..30099', default=30000)
    args = ap.parse_args()
    import run_confirmatory_proactive_and_loss as b
    b.torch.set_num_threads(1)
    ck = b.FROZEN / f'ExpBv2_lr1.5_seed{args.seed}_500k.pth'
    manifest = json.loads((b.FROZEN/'manifest.json').read_text(encoding='utf-8-sig'))
    if sha256(ck.read_bytes()).hexdigest() != manifest[ck.name]['sha256']:
        raise ValueError('Unexpected checkpoint hash')
    c2 = b.StandardDynamicThresholdController(num_vnfs=4,num_sfcs=3,q_high=.70,rho_high=.65,
        q_low=.40,rho_low=.30,cooldown_up=1,cooldown_down=4)
    print(f'Policy seed {args.seed}, workload {args.load}, 100 steps')
    for name, kwargs in [('RL',dict(policy=b.load_policy(ck))),('C2',dict(heuristic=c2))]:
        result = b.run_single_episode(args.load, **kwargs)
        print(name, {k:round(result[k],5) for k in ('sfc3_p99','overall_p95','resource_cost','reconfig_cost','sla_violation_events')})
if __name__ == '__main__':
    main()
